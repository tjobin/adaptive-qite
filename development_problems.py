"""Small, explicit development problems, normalized without using the ground energy."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from molecular_problem import MolecularProblem, content_digest, load_molecular_problem
from utils import SectorReference, get_sector_reference
from qiskit_nature.second_q.mappers import JordanWignerMapper


@dataclass
class DevelopmentProblem:
    digest: str
    hamiltonian: SparsePauliOp
    initial_circuit: QuantumCircuit
    reference: SectorReference
    model: dict


def _normalized(H: SparsePauliOp) -> tuple[SparsePauliOp, float, float]:
    coefficients = {}
    for label, value in H.to_list():
        coefficients[label] = coefficients.get(label, 0j) + value
    if any(not np.isfinite(v) or abs(v.imag) > 1e-12 for v in coefficients.values()):
        raise ValueError("Expected finite real Pauli coefficients.")
    identity = "I" * H.num_qubits
    shift = float(coefficients.get(identity, 0j).real)
    terms = [(label, float(value.real)) for label, value in coefficients.items()
             if label != identity and value != 0]
    scale = float(sum(abs(value) for _, value in terms))
    if not terms or scale <= 0 or not np.isfinite(scale):
        raise ValueError("A nontrivial finite Hamiltonian is required.")
    return SparsePauliOp.from_list([(label, value / scale) for label, value in terms]), scale, shift


def normalized_molecule(problem: MolecularProblem) -> DevelopmentProblem:
    H, scale, shift = _normalized(problem.hamiltonian)
    model = {**problem.model, "kind": "normalized_molecule",
             "energy_unit": "original nonidentity Pauli L1 scale",
             "time_unit": "s=Lambda*tau", "normalization_scale": scale,
             "identity_shift": shift, "parent_sha256": problem.digest}
    reference = get_sector_reference(H, model["num_spatial_orbitals"],
                                     tuple(model["num_particles"]), JordanWignerMapper())
    return DevelopmentProblem(problem.digest, H, problem.initial_circuit, reference, model)


def pauli_problem(content: dict) -> DevelopmentProblem:
    required = {"problem_version", "name", "family", "hamiltonian", "initial", "role"}
    if not isinstance(content, dict) or set(content) != required or content["problem_version"] != 1:
        raise ValueError("Invalid Pauli development problem.")
    digest = content_digest(content)
    terms = content["hamiltonian"]
    if not isinstance(terms, list) or not terms:
        raise ValueError("Expected a nonempty ordered Pauli Hamiltonian.")
    n = len(terms[0][0])
    if n < 1 or n > 4:
        raise ValueError("Development suite supports one through four qubits.")
    for label, value in terms:
        if len(label) != n or set(label) - set("IXYZ") or isinstance(value, bool):
            raise ValueError("Invalid Pauli term.")
    raw = SparsePauliOp.from_list(terms)
    H, scale, shift = _normalized(raw)
    initial = content["initial"]
    qc = QuantumCircuit(n)
    if set(initial) == {"bitstring"}:
        bits = initial["bitstring"]
        if len(bits) != n or set(bits) - {"0", "1"}:
            raise ValueError("Invalid initial bitstring.")
        for q, bit in enumerate(reversed(bits)):
            if bit == "1":
                qc.x(q)
    elif set(initial) == {"ry_angles"}:
        angles = initial["ry_angles"]
        if len(angles) != n or not np.all(np.isfinite(angles)):
            raise ValueError("Invalid initial RY angles.")
        for q, angle in enumerate(angles):
            qc.ry(angle, q)
    else:
        raise ValueError("Specify an initial bitstring or RY angle for each qubit.")
    values, vectors = np.linalg.eigh(H.to_matrix())
    ground = vectors[:, values - values[0] <= 1e-10]
    reference = SectorReference(float(values[0]), np.eye(2**n), ground, None)
    _, initial_population = reference.populations(Statevector(qc))
    gaps = values[values - values[0] > 1e-10] - values[0]
    model = {
        "name": content["name"], "family": content["family"], "role": content["role"],
        "kind": "normalized_pauli", "num_qubits": n,
        "energy_unit": "original nonidentity Pauli L1 scale", "time_unit": "s=Lambda*tau",
        "normalization_scale": scale, "identity_shift": shift,
        "reference_sector": "full Hilbert space (no particle-sector restriction)",
        "initial_ground_population": initial_population,
        "spectral_gap_normalized": float(gaps[0]) if len(gaps) else None,
        "ground_space_dimension": ground.shape[1],
    }
    return DevelopmentProblem(digest, H, qc, reference, model)


def load_development_problem(path: Path, kind: str) -> DevelopmentProblem:
    if kind == "molecule":
        return normalized_molecule(load_molecular_problem(path))
    if kind != "pauli":
        raise ValueError(f"Unknown development problem type: {kind!r}.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if set(record) != {"sha256", "content"} or content_digest(record["content"]) != record["sha256"]:
        raise ValueError("Development problem checksum mismatch.")
    return pauli_problem(record["content"])
