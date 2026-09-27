"""Portable, checksummed molecular inputs. Importing this module does not need PySCF."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.operators.tensor_ordering import IndexType, to_physicist_ordering

from utils import SectorReference, get_sector_reference

SCHEMA_VERSION = 1
UNITS = {"energy": "Eh", "geometry": "angstrom"}
ORDERING = "alpha block, then beta block; q0 is least significant"


def content_digest(content: dict) -> str:
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False)
    return sha256(canonical.encode("ascii")).hexdigest()


def _unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate molecular-problem key: {key!r}.")
        result[key] = value
    return result


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


@dataclass
class MolecularProblem:
    content: dict
    digest: str
    hamiltonian: SparsePauliOp
    initial_circuit: QuantumCircuit
    reference: SectorReference

    @property
    def model(self) -> dict:
        return self.content["model"]

    @classmethod
    def from_content(cls, content: dict) -> "MolecularProblem":
        """Validate semantics and independently recompute the mapped sector reference."""
        required = {"schema_version", "model", "hamiltonian", "initial_bitstring",
                    "integrals", "provenance", "validation"}
        if not isinstance(content, dict) or set(content) != required:
            raise ValueError(f"Molecular problem must contain exactly {sorted(required)}.")
        if type(content["schema_version"]) is not int or content["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported molecular-problem schema version.")
        digest = content_digest(content)
        model = content["model"]
        if model["units"] != UNITS or model["mapper"] != "JordanWignerMapper":
            raise ValueError("Schema v1 supports angstrom/Eh units and Jordan-Wigner only.")
        if model["spin_orbital_order"] != ORDERING:
            raise ValueError("Unsupported spin-orbital ordering.")
        n = model["num_spatial_orbitals"]
        particles = model["num_particles"]
        if type(n) is not int or n < 1:
            raise ValueError("num_spatial_orbitals must be a positive integer.")
        if (not isinstance(particles, list) or len(particles) != 2
                or any(type(p) is not int or not 0 <= p <= n for p in particles)):
            raise ValueError("Invalid active (N_alpha, N_beta) populations.")
        active = model["active_orbitals"]
        if (not isinstance(active, list) or len(active) != n
                or any(type(i) is not int or i < 0 for i in active)
                or sorted(set(active)) != active):
            raise ValueError("active_orbitals must list distinct ascending spatial indices.")
        if not isinstance(model["geometry"], str) or not model["geometry"].strip():
            raise ValueError("A nonempty geometry is required.")
        if not isinstance(model["basis"], str) or not model["basis"]:
            raise ValueError("A basis name is required.")
        terms = content["hamiltonian"]
        if not isinstance(terms, list) or not terms:
            raise ValueError("An ordered nonempty list of Pauli terms is required.")
        checked = []
        for term in terms:
            if not isinstance(term, list) or len(term) != 2:
                raise ValueError("Each Hamiltonian term must be [label, real_coefficient].")
            label, coefficient = term
            if not isinstance(label, str) or len(label) != 2 * n or set(label) - set("IXYZ"):
                raise ValueError("Invalid Pauli label or register size.")
            checked.append((label, _finite_number(coefficient, "Pauli coefficient")))
        H = SparsePauliOp.from_list(checked)
        bitstring = content["initial_bitstring"]
        if not isinstance(bitstring, str) or len(bitstring) != 2 * n or set(bitstring) - {"0", "1"}:
            raise ValueError("Expected a computational-basis initial bitstring.")
        circuit = QuantumCircuit(2 * n)
        for i, bit in enumerate(reversed(bitstring)):
            if bit == "1":
                circuit.x(i)
        reference = get_sector_reference(H, n, tuple(particles), JordanWignerMapper())
        if reference.populations(Statevector(circuit))[0] > 1e-10:
            raise ValueError("Initial state is outside the specified particle sector.")

        integrals = content["integrals"]
        if integrals["two_body_order"] != "chemist (pq|rs)":
            raise ValueError("Unsupported two-electron integral convention.")
        tensors = {}
        for key, shape in (("one_body_Eh", (n, n)), ("two_body_Eh", (n, n, n, n))):
            array = np.asarray(integrals[key], dtype=float)
            if array.shape != shape or not np.all(np.isfinite(array)):
                raise ValueError(f"Invalid {key} tensor.")
            tensors[key] = array
        offset = _finite_number(integrals["constant_Eh"], "constant_Eh")
        constants = model["energy_offsets_Eh"]
        if not isinstance(constants, dict) or not constants:
            raise ValueError("Named energy offsets are required.")
        offset_sum = sum(_finite_number(v, k) for k, v in constants.items())
        validation = content["validation"]
        tolerance = _finite_number(validation["energy_tolerance_Eh"], "energy_tolerance_Eh")
        if not 0 < tolerance <= 1e-6:
            raise ValueError("Reference-validation tolerance must be in (0, 1e-6] Eh.")
        if abs(offset_sum - offset) > tolerance:
            raise ValueError("Integral constant disagrees with the named energy offsets.")
        reconstructed = ElectronicEnergy.from_raw_integrals(
            tensors["one_body_Eh"],
            to_physicist_ordering(tensors["two_body_Eh"], index_order=IndexType.CHEMIST),
            auto_index_order=False,
        )
        H_from_integrals = JordanWignerMapper().map(reconstructed.second_q_op()).to_matrix()
        H_from_integrals += offset * np.eye(2 ** (2 * n))
        if not np.allclose(H.to_matrix(), H_from_integrals, atol=tolerance, rtol=0):
            raise ValueError("Pauli Hamiltonian disagrees with the independent active-space integrals.")
        for key in ("scf_converged", "casci_converged"):
            if validation[key] is not True:
                raise ValueError(f"Chemistry calculation is not converged: {key}.")
        cas_energy = _finite_number(validation["casci_total_energy_Eh"], "CASCI energy")
        mapped_energy = _finite_number(validation["mapped_sector_energy_Eh"], "mapped energy")
        if max(abs(reference.energy - cas_energy), abs(reference.energy - mapped_energy)) > tolerance:
            raise ValueError("Mapped sector energy disagrees with the validated CASCI reference.")
        hf_energy = _finite_number(validation["mapped_hf_energy_Eh"], "mapped HF energy")
        if abs(Statevector(circuit).expectation_value(H).real - hf_energy) > tolerance:
            raise ValueError("Initial-state energy disagrees with the recorded HF reference.")
        if abs(hf_energy - _finite_number(validation["scf_total_energy_Eh"], "SCF energy")) > tolerance:
            raise ValueError("Mapped HF and SCF energies disagree.")
        fci_residual = _finite_number(validation["fci_residual_Eh"], "FCI residual")
        if not 0 <= fci_residual <= tolerance:
            raise ValueError("FCI residual exceeds the validation tolerance.")
        if not isinstance(content["provenance"]["packages"], dict):
            raise ValueError("Generation package versions are required.")
        return cls(content, digest, H, circuit, reference)

    def save(self, path: str | Path) -> None:
        if content_digest(self.content) != self.digest:
            raise ValueError("Molecular problem changed after validation.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"sha256": self.digest, "content": self.content}
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_molecular_problem(path: str | Path) -> MolecularProblem:
    record = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(record, dict) or set(record) != {"sha256", "content"}:
        raise ValueError("Expected a molecular-problem envelope with content and sha256.")
    if content_digest(record["content"]) != record["sha256"]:
        raise ValueError("Molecular-problem checksum mismatch.")
    try:
        return MolecularProblem.from_content(record["content"])
    except KeyError as exc:
        raise ValueError(f"Missing molecular-problem field: {exc.args[0]}.") from exc
