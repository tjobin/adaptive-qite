from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector

if TYPE_CHECKING:
    from qiskit_nature.second_q.mappers import QubitMapper


geometries = {
    "LiH": "Li 0 0 0; H 0 0 1.595",
    "H2": "H 0 0 0; H 0 0 0.741",
    "BeH2": "Be 0 0 0; H 0 0 1.339; H 0 0 -1.339",
}


def make_geometry(atomic_symbol: str) -> str:
    return geometries[atomic_symbol]


def _hermitian_matrix(hamiltonian: SparsePauliOp) -> np.ndarray:
    H = hamiltonian.to_matrix()
    if not np.all(np.isfinite(H)) or not np.allclose(H, H.conj().T, atol=1e-12, rtol=0):
        raise ValueError("The reference Hamiltonian must be finite and Hermitian.")
    return H


def get_exact_ground_energy(hamiltonian: SparsePauliOp) -> float:
    """Unrestricted qubit ground energy; this is not a particle-sector FCI reference."""
    return float(np.linalg.eigvalsh(_hermitian_matrix(hamiltonian))[0])


@dataclass
class SectorReference:
    energy: float
    sector_basis: np.ndarray
    ground_states: np.ndarray
    num_particles: tuple[int, int] | None

    def populations(self, state: Statevector) -> tuple[float, float]:
        """Return sector leakage and unconditioned ground-space population."""
        if len(state) != len(self.sector_basis) or not state.is_valid():
            raise ValueError("Expected a normalized state matching the reference register.")
        sector_population = float(np.linalg.norm(self.sector_basis.conj().T @ state.data) ** 2)
        ground_population = float(np.linalg.norm(self.ground_states.conj().T @ state.data) ** 2)
        return float(np.clip(1 - sector_population, 0, 1)), float(np.clip(ground_population, 0, 1))


def get_sector_reference(
    hamiltonian: SparsePauliOp,
    num_spatial_orbitals: int,
    num_particles: tuple[int, int],
    mapper: "QubitMapper",
    *,
    tolerance: float = 1e-10,
) -> SectorReference:
    """Diagonalize in the mapped (N_alpha, N_beta) sector, not all Fock sectors.

    Qiskit Nature orders all alpha spin orbitals before all beta spin orbitals.
    N_alpha and N_beta fix N and S_z, not total spin S^2.
    """
    from qiskit_nature.second_q.operators import FermionicOp

    if not isinstance(num_spatial_orbitals, int) or num_spatial_orbitals < 1:
        raise ValueError("num_spatial_orbitals must be a positive integer.")
    if len(num_particles) != 2 or any(
        not isinstance(n, int) or not 0 <= n <= num_spatial_orbitals
        for n in num_particles
    ):
        raise ValueError("Specify valid (N_alpha, N_beta) particle counts.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite.")
    H = _hermitian_matrix(hamiltonian)
    identity = np.eye(len(H))
    penalty = np.zeros_like(H)
    for spin, number in enumerate(num_particles):
        start = spin * num_spatial_orbitals
        op = FermionicOp(
            {f"+_{i} -_{i}": 1.0 for i in range(start, start + num_spatial_orbitals)},
            num_spin_orbitals=2 * num_spatial_orbitals,
        )
        N = mapper.map(op).to_matrix()
        if N.shape != H.shape:
            raise ValueError("The mapper/register does not match the Hamiltonian.")
        if np.linalg.norm(H @ N - N @ H) > tolerance * max(1.0, np.linalg.norm(H)):
            raise ValueError("Hamiltonian does not conserve the requested spin populations.")
        centered = N - number * identity
        penalty += centered @ centered
    values, vectors = np.linalg.eigh(penalty)
    basis = vectors[:, np.abs(values) <= tolerance]
    if basis.shape[1] == 0:
        raise ValueError("The requested particle sector is absent from this register.")
    energies, states = np.linalg.eigh(basis.conj().T @ H @ basis)
    ground = basis @ states[:, energies - energies[0] <= tolerance]
    return SectorReference(float(energies[0]), basis, ground, num_particles)
