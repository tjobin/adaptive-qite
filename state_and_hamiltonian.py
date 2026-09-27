"""Converged closed-shell chemistry generation; PySCF is imported only when called."""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import platform
from typing import TYPE_CHECKING

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import JordanWignerMapper, QubitMapper
from qiskit_nature.second_q.operators.tensor_ordering import IndexType, to_physicist_ordering
from qiskit_nature.second_q.problems import ElectronicBasis, ElectronicStructureProblem
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

from molecular_problem import MolecularProblem, ORDERING, SCHEMA_VERSION, UNITS
from utils import get_sector_reference

if TYPE_CHECKING:
    from pyscf.scf.hf import RHF


@dataclass
class _PreparedChemistry:
    mean_field: "RHF"
    problem: ElectronicStructureProblem
    active_orbitals: list[int]
    state: QuantumCircuit
    hamiltonian: SparsePauliOp


def _prepare_chemistry(
    geometry: str, basis_set: str, n_elec: int | tuple[int, int],
    n_activeorbs: int, mapper: QubitMapper, charge: int, spin: int,
    scf_tolerance: float, scf_max_cycles: int,
) -> _PreparedChemistry:
    from pyscf import ao2mo, gto, scf

    if spin != 0:
        raise ValueError("Chemistry generation currently supports closed-shell RHF (spin=0) only.")
    if isinstance(n_elec, int):
        if n_elec < 0 or n_elec % 2:
            raise ValueError("Closed-shell active electron count must be nonnegative and even.")
        particles = (n_elec // 2, n_elec // 2)
    else:
        particles = n_elec
    if (len(particles) != 2 or particles[0] != particles[1]
            or any(type(p) is not int or p < 0 for p in particles)):
        raise ValueError("Specify equal nonnegative integer active spin populations.")
    if type(n_activeorbs) is not int or n_activeorbs < max(1, particles[0]):
        raise ValueError("Active orbital count cannot hold the specified electrons.")
    if not np.isfinite(scf_tolerance) or not 0 < scf_tolerance <= 1e-8:
        raise ValueError("scf_tolerance must be in (0, 1e-8].")
    if type(scf_max_cycles) is not int or scf_max_cycles < 1:
        raise ValueError("scf_max_cycles must be a positive integer.")
    mol = gto.M(atom=geometry, basis=basis_set, charge=charge, spin=spin,
                unit="Angstrom", symmetry=False, cart=False, verbose=0)
    core_electrons = mol.nelectron - sum(particles)
    if core_electrons < 0 or core_electrons % 2:
        raise ValueError("Active electrons must leave an even nonnegative frozen core.")
    ncore = core_electrons // 2
    if ncore + n_activeorbs > mol.nao_nr():
        raise ValueError("The requested active space exceeds the orbital basis.")
    mean_field = scf.RHF(mol)
    mean_field.conv_tol = scf_tolerance
    mean_field.conv_tol_grad = np.sqrt(scf_tolerance)
    mean_field.max_cycle = scf_max_cycles
    mean_field.init_guess = "minao"
    mean_field.kernel()
    if not mean_field.converged or not np.isfinite(mean_field.e_tot):
        raise RuntimeError(f"RHF did not converge in {scf_max_cycles} cycles; no problem exported.")
    # Fix each real orbital's sign without changing the canonical orbital ordering.
    mo = mean_field.mo_coeff
    pivots = np.argmax(np.abs(mo), axis=0)
    mo *= np.where(mo[pivots, np.arange(mo.shape[1])] < 0, -1, 1)
    h1 = mo.T @ mean_field.get_hcore() @ mo
    h2 = ao2mo.restore(1, ao2mo.kernel(mol, mo), mo.shape[1])
    energy = ElectronicEnergy.from_raw_integrals(
        h1, to_physicist_ordering(h2, index_order=IndexType.CHEMIST),
        auto_index_order=False,
    )
    energy.nuclear_repulsion_energy = float(mol.energy_nuc())
    full = ElectronicStructureProblem(energy)
    full.basis = ElectronicBasis.MO
    full.num_particles = mol.nelec
    full.num_spatial_orbitals = mo.shape[1]
    full.reference_energy = float(mean_field.e_tot)
    full.orbital_energies = mean_field.mo_energy
    full.orbital_occupations = mean_field.mo_occ / 2
    full.orbital_occupations_b = mean_field.mo_occ / 2
    active = list(range(ncore, ncore + n_activeorbs))
    problem = ActiveSpaceTransformer(
        num_electrons=particles, num_spatial_orbitals=n_activeorbs,
        active_orbitals=active,
    ).transform(full)
    state = HartreeFock(n_activeorbs, particles, mapper).decompose()
    H = mapper.map(problem.hamiltonian.second_q_op())
    offset = sum(problem.hamiltonian.constants.values())
    if not np.isfinite(offset) or abs(complex(offset).imag) > 1e-12:
        raise ValueError("Non-finite or non-real molecular energy offset.")
    H += SparsePauliOp("I" * H.num_qubits, coeffs=[complex(offset).real])
    return _PreparedChemistry(mean_field, problem, active, state, H)


def build_hamiltonian_and_state(
    geometry: str, basis_set: str, n_elec: int | tuple[int, int],
    n_activeorbs: int, mapper: QubitMapper | None = None, *,
    charge: int = 0, spin: int = 0, scf_tolerance: float = 1e-12,
    scf_max_cycles: int = 100,
) -> tuple[QuantumCircuit, SparsePauliOp]:
    """Build a converged RHF active-space problem without the CASCI validation step.

    Geometry is in angstroms, energy in Eh. The closed-shell active space is a
    contiguous window above the frozen core. For a validated export use
    generate_molecular_problem instead.
    """
    prepared = _prepare_chemistry(
        geometry, basis_set, n_elec, n_activeorbs,
        mapper if mapper is not None else JordanWignerMapper(),
        charge, spin, scf_tolerance, scf_max_cycles,
    )
    return prepared.state, prepared.hamiltonian


def generate_molecular_problem(
    geometry: str, basis_set: str = "sto-3g", n_elec: int | tuple[int, int] = (1, 1),
    n_activeorbs: int = 2, *, charge: int = 0, spin: int = 0,
    scf_tolerance: float = 1e-12, scf_max_cycles: int = 100,
    fci_tolerance: float = 1e-12, fci_max_cycles: int = 200,
    energy_tolerance: float = 1e-9,
) -> MolecularProblem:
    """Export only after independent PySCF CASCI and mapped-sector checks pass."""
    from pyscf import ao2mo, lib, mcscf

    if not np.isfinite(fci_tolerance) or not 0 < fci_tolerance <= 1e-8:
        raise ValueError("fci_tolerance must be in (0, 1e-8].")
    if type(fci_max_cycles) is not int or fci_max_cycles < 1:
        raise ValueError("fci_max_cycles must be a positive integer.")
    if not np.isfinite(energy_tolerance) or not 0 < energy_tolerance <= 1e-6:
        raise ValueError("energy_tolerance must be in (0, 1e-6] Eh.")
    prepared = _prepare_chemistry(
        geometry, basis_set, n_elec, n_activeorbs, JordanWignerMapper(),
        charge, spin, scf_tolerance, scf_max_cycles,
    )
    mf, problem, H = prepared.mean_field, prepared.problem, prepared.hamiltonian
    particles = problem.num_particles
    cas = mcscf.CASCI(mf, n_activeorbs, particles)
    cas.canonicalization = False
    cas.fcisolver.conv_tol = fci_tolerance
    cas.fcisolver.max_cycle = fci_max_cycles
    cas_mo = cas.sort_mo(prepared.active_orbitals, base=0)
    cas.kernel(cas_mo)
    if not cas.converged or not cas.fcisolver.converged or not np.isfinite(cas.e_tot):
        raise RuntimeError("PySCF CASCI/FCI did not converge; no problem exported.")
    # CASCI obtains its frozen-core integrals independently of ActiveSpaceTransformer.
    h1, constant = cas.get_h1eff(cas_mo)
    h2 = ao2mo.restore(1, cas.get_h2eff(cas_mo), n_activeorbs)
    effective = cas.fcisolver.absorb_h1e(h1, h2, n_activeorbs, particles, 0.5)
    h_ci = cas.fcisolver.contract_2e(effective, cas.ci, n_activeorbs, particles)
    fci_residual = float(np.linalg.norm(np.asarray(h_ci) - cas.e_cas * np.asarray(cas.ci)))
    if fci_residual > energy_tolerance:
        raise RuntimeError(f"CASCI residual {fci_residual:.3e} Eh exceeds validation tolerance.")
    reference = get_sector_reference(H, n_activeorbs, particles, JordanWignerMapper())
    state = Statevector(prepared.state)
    hf_energy = float(state.expectation_value(H).real)
    offsets = {key: float(value) for key, value in problem.hamiltonian.constants.items()}
    errors = {
        "mapped_vs_casci_Eh": abs(reference.energy - cas.e_tot),
        "hf_vs_scf_Eh": abs(hf_energy - mf.e_tot),
        "constant_vs_casci_Eh": abs(sum(offsets.values()) - constant),
    }
    if max(errors.values()) > energy_tolerance:
        raise RuntimeError(f"Independent chemistry validation failed: {errors}.")
    bit_index = int(np.argmax(abs(state.data)))
    if abs(abs(state.data[bit_index]) - 1) > 1e-12:
        raise ValueError("The generated initial state is not a computational-basis determinant.")
    content = {
        "schema_version": SCHEMA_VERSION,
        "model": {
            "geometry": geometry, "basis": basis_set, "units": UNITS.copy(),
            "charge": charge, "spin": spin, "num_particles": list(particles),
            "num_spatial_orbitals": n_activeorbs,
            "active_orbitals": prepared.active_orbitals,
            "frozen_core_orbitals": list(range(cas.ncore)),
            "mapper": "JordanWignerMapper", "spin_orbital_order": ORDERING,
            "energy_offsets_Eh": offsets,
        },
        "hamiltonian": [[label, float(value.real)] for label, value in H.to_list()],
        "initial_bitstring": format(bit_index, f"0{H.num_qubits}b"),
        "integrals": {
            "one_body_Eh": h1.tolist(), "two_body_Eh": h2.tolist(),
            "two_body_order": "chemist (pq|rs)", "constant_Eh": float(constant),
        },
        "provenance": {
            "generator": "state_and_hamiltonian.generate_molecular_problem",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "system": platform.system(),
            "architecture": platform.machine(), "threads": lib.num_threads(),
            "packages": {name: version(name) for name in
                         ("numpy", "scipy", "qiskit", "qiskit-nature", "pyscf")},
            "scf": {"method": "RHF", "initial_guess": "minao",
                    "conv_tol": scf_tolerance, "conv_tol_grad": float(np.sqrt(scf_tolerance)),
                    "max_cycle": scf_max_cycles, "symmetry": False, "cart": False},
            "casci": {"solver": "direct_spin1", "conv_tol": fci_tolerance,
                      "max_cycle": fci_max_cycles, "canonicalization": False},
            "orbitals": {
                "coefficients_ao_to_mo": mf.mo_coeff.tolist(),
                "energies_Eh": mf.mo_energy.tolist(),
                "occupations": mf.mo_occ.tolist(),
                "phase_convention": "largest-magnitude real AO coefficient positive",
            },
        },
        "validation": {
            "scf_converged": True, "casci_converged": True,
            "scf_total_energy_Eh": float(mf.e_tot),
            "casci_total_energy_Eh": float(cas.e_tot),
            "casci_electronic_active_energy_Eh": float(cas.e_cas),
            "mapped_sector_energy_Eh": reference.energy, "mapped_hf_energy_Eh": hf_energy,
            "fci_residual_Eh": fci_residual, "energy_tolerance_Eh": energy_tolerance,
            "absolute_errors": {key: float(value) for key, value in errors.items()},
        },
    }
    return MolecularProblem.from_content(content)
