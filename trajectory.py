"""Dense, phase-invariant trajectory diagnostics; never used as a ground-state oracle."""

import math

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.linalg import eigh, norm


def projective_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Fubini-Study angle, using phase-aligned chords for accuracy near zero."""
    left, right = np.asarray(left, dtype=complex), np.asarray(right, dtype=complex)
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("Expected state vectors of the same dimension.")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("State vectors must be finite.")
    nl, nr = norm(left), norm(right)
    if not np.isclose(nl, 1, atol=1e-8, rtol=0) or not np.isclose(nr, 1, atol=1e-8, rtol=0):
        raise ValueError("Projective distances require normalized states.")
    left, right = left / nl, right / nr
    overlap = np.vdot(left, right)
    right = right * np.exp(-1j * np.angle(overlap))
    return float(2 * np.arctan2(norm(left - right), norm(left + right)))


class ExactImaginaryTime:
    """Spectral normalized exp(-time H); shifts and rescales to avoid overflow."""

    def __init__(self, matrix: np.ndarray):
        matrix = np.asarray(matrix, dtype=complex)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not np.all(np.isfinite(matrix))
                or not np.allclose(matrix, matrix.conj().T, atol=1e-12, rtol=0)):
            raise ValueError("Expected a finite Hermitian Hamiltonian matrix.")
        self.values, self.vectors = eigh(matrix)

    def evolve(self, state: np.ndarray, time: float) -> np.ndarray:
        if not np.isfinite(time) or time < 0:
            raise ValueError("Imaginary time must be finite and nonnegative.")
        state = np.asarray(state, dtype=complex)
        if (state.shape != self.values.shape or not np.all(np.isfinite(state))
                or not np.isclose(norm(state), 1, atol=1e-8, rtol=0)):
            raise ValueError("Expected a normalized state matching the Hamiltonian.")
        if time == 0:
            return state.copy()
        coefficients = self.vectors.conj().T @ state
        supported = np.flatnonzero(np.abs(coefficients) > 0)
        c = coefficients[supported]
        with np.errstate(over="ignore"):
            log_weights = np.log(np.abs(c)) - time * (
                self.values[supported] - self.values[supported[0]])
        weights = np.exp(log_weights - np.max(log_weights)) * (c / np.abs(c))
        evolved = self.vectors[:, supported] @ weights
        return evolved / norm(evolved)


class TrajectoryReferences:
    """Exact ITE and exact sequential Pauli splitting on the accepted QITE schedule."""

    def __init__(self, H: SparsePauliOp, initial: Statevector):
        if not initial.is_valid() or initial.num_qubits != H.num_qubits:
            raise ValueError("Expected a normalized initial state matching H.")
        if not np.all(np.isfinite(H.coeffs)) or np.any(np.abs(H.coeffs.imag) > 1e-12):
            raise ValueError("Reference Hamiltonian needs finite real Pauli coefficients.")
        self.initial = initial.data.copy()
        self.split_state = self.initial.copy()
        self.exact = ExactImaginaryTime(H.to_matrix())
        self.applied_dts: list[float] = []
        self.last_time = 0.0
        self.split_terms = [
            ExactImaginaryTime(term.to_matrix()) for term in H
            if term.coeffs[0] != 0 and set(term.paulis[0].to_label()) != {"I"}
        ]

    def advance(self, time: float, sweep_dts: list[float], state: Statevector) -> dict:
        """Evaluate only accepted endpoints; each dt is one applied QITE sweep."""
        if not np.isfinite(time) or time < self.last_time:
            raise ValueError("Reference times must be finite and nondecreasing.")
        if any(not np.isfinite(dt) or dt <= 0 for dt in sweep_dts):
            raise ValueError("Applied sweep intervals must be positive and finite.")
        cumulative = math.fsum([*self.applied_dts, *sweep_dts])
        if abs(cumulative - time) > 2 * max(math.ulp(cumulative), math.ulp(time)):
            raise ValueError("Reference time disagrees with the applied splitting schedule.")
        for dt in sweep_dts:
            for term in self.split_terms:
                self.split_state = term.evolve(self.split_state, dt)
        self.applied_dts.extend(sweep_dts)
        self.last_time = time
        exact_state = self.exact.evolve(self.initial, time)
        distances = {
            "qite_vs_exact": projective_distance(state.data, exact_state),
            "qite_vs_split": projective_distance(state.data, self.split_state),
            "split_vs_exact": projective_distance(self.split_state, exact_state),
        }
        return {
            "time": time,
            **{f"{key}_fs_distance": value for key, value in distances.items()},
            **{f"{key}_infidelity": float(np.sin(value) ** 2)
               for key, value in distances.items()},
        }
