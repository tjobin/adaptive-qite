"""Molecular active-space Hamiltonians and explicit Hartree-Fock circuits."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper, QubitMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.units import DistanceUnit


# Adapted from IBM's "Hamiltonians for Quantum Chemistry" course.
def build_hamiltonian_and_state(
    geometry: str,
    basis_set: str,
    n_elec: int | tuple[int, int],
    n_activeorbs: int,
    mapper: QubitMapper | None = None,
    *,
    charge: int = 0,
    spin: int = 0,
) -> tuple[QuantumCircuit, SparsePauliOp]:
    """Return HF circuit and active-space Hamiltonian including constant offsets.

    Geometry is in angstroms, energy in Eh; spin is N_alpha - N_beta (not S).
    A tuple n_elec explicitly selects the active (N_alpha, N_beta) populations.
    """
    if mapper is None:
        mapper = JordanWignerMapper()
    driver = PySCFDriver(atom=geometry, basis=basis_set, charge=charge, spin=spin,
                         unit=DistanceUnit.ANGSTROM)
    problem = ActiveSpaceTransformer(
        num_electrons=n_elec, num_spatial_orbitals=n_activeorbs,
    ).transform(driver.run())
    state = HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
    )
    hamiltonian = mapper.map(problem.hamiltonian.second_q_op())
    # Nuclear repulsion and inactive-orbital energies live in the constants map.
    offset = sum(problem.hamiltonian.constants.values())
    if not np.isfinite(offset) or abs(complex(offset).imag) > 1e-12:
        raise ValueError("Non-finite or non-real molecular energy offset.")
    hamiltonian += SparsePauliOp("I" * hamiltonian.num_qubits,
                                coeffs=[complex(offset).real])
    return state, hamiltonian
