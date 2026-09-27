"""Noiseless, dense local QITE. Energies are in Eh and imaginary times in 1/Eh."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import SparsePauliOp, Statevector, partial_trace

Controller = Literal["fixed", "backtracking", "coefficient", "fubini_study"]
CONTROLLERS = ("fixed", "backtracking", "coefficient", "fubini_study")


@dataclass
class SolveDiagnostics:
    dimension: int
    rank: int
    cutoff: float
    retained_condition_number: float | None
    eigenvalues: list[float]
    force_residual_norm: float
    tangent_residual_norm: float


@dataclass
class LinearSolution:
    coefficients: np.ndarray
    diagnostics: SolveDiagnostics


@dataclass
class SweepResult:
    circuit: QuantumCircuit
    state: Statevector
    max_coefficient: float
    max_fs_speed: float
    fs_path_length: float
    domain_sizes: list[int]
    solves: list[SolveDiagnostics]


@dataclass
class Snapshot:
    time: float
    dt: float
    energy: float
    residual_norm: float
    attempted_sweeps: int
    linear_solves: int
    evaluated_blocks: int
    accepted_blocks: int


@dataclass
class Trial:
    time: float
    dt: float
    accepted: bool
    reason: str
    energy: float
    residual_norm: float
    energy_change: float
    max_coefficient: float
    max_fs_speed: float
    max_substep_fs_path_length: float
    sweep_fs_path_length: float
    sweep_fs_distance: float
    evaluated_blocks: int
    domain_sizes: list[int]
    solves: list[SolveDiagnostics]


@dataclass
class QITEResult:
    circuit: QuantumCircuit
    state: Statevector
    history: list[Snapshot]
    trials: list[Trial]
    status: str
    config: dict

    @property
    def energies(self) -> list[float]:
        return [point.energy for point in self.history]

    def to_dict(self) -> dict:
        """Serialize measured work, including rejected trials, not hardware cost."""
        return {
            "config": self.config,
            "status": self.status,
            "accepted_steps": len(self.history) - 1,
            "attempted_sweeps": len(self.trials),
            "energy_evaluations": len(self.trials) + 1,
            "linear_solves": sum(len(trial.solves) for trial in self.trials),
            "evaluated_blocks": sum(trial.evaluated_blocks for trial in self.trials),
            "accepted_blocks": self.history[-1].accepted_blocks,
            "history": [asdict(point) for point in self.history],
            "trials": [asdict(trial) for trial in self.trials],
            "final_state_real": self.state.data.real.tolist(),
            "final_state_imag": self.state.data.imag.tolist(),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False),
                        encoding="utf-8")


@lru_cache(maxsize=None)
def get_pauli_basis(num_qubits: int) -> tuple[list[SparsePauliOp], np.ndarray]:
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer.")
    ops = [SparsePauliOp("".join(chars))
           for chars in product("IXYZ", repeat=num_qubits)]
    mats = np.array([op.to_matrix() for op in ops])
    mats.setflags(write=False)
    return ops, mats


def get_active_and_domain_qubits(
    term: SparsePauliOp, total_qubits: int, radius: int = 1,
) -> tuple[list[int], list[int]]:
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("domain_radius must be a nonnegative integer.")
    if len(term) != 1 or term.num_qubits != total_qubits:
        raise ValueError("Expected one Pauli term on total_qubits qubits.")
    active = [i for i, char in enumerate(reversed(term.paulis[0].to_label()))
              if char != "I"]
    domain = sorted({j for i in active
                     for j in range(max(0, i - radius),
                                    min(total_qubits, i + radius + 1))})
    return active, domain


def solve_vectorized(
    basis_mats: np.ndarray,
    h_local_mat: np.ndarray,
    rdm_data: np.ndarray,
    *,
    solver_rtol: float = 1e-10,
    solver_atol: float = 1e-12,
) -> LinearSolution:
    """Solve Re<P_i P_j> a_j = Im<P_i h> by a truncated spectral pseudoinverse."""
    if not (np.isfinite(solver_rtol) and 0 <= solver_rtol < 1):
        raise ValueError("solver_rtol must be finite and in [0, 1).")
    if not (np.isfinite(solver_atol) and solver_atol >= 0):
        raise ValueError("solver_atol must be finite and nonnegative.")
    B, h, rho = basis_mats, h_local_mat, rdm_data
    if B.ndim != 3 or B.shape[1:] != h.shape or h.shape != rho.shape:
        raise ValueError("Pauli basis, local Hamiltonian and density matrix shapes differ.")
    if not all(np.all(np.isfinite(array)) for array in (B, h, rho)):
        raise ValueError("QITE linear-system inputs must be finite.")
    if not np.allclose(h, h.conj().T, atol=1e-12, rtol=0):
        raise ValueError("The local Hamiltonian must be Hermitian.")
    if not np.allclose(rho, rho.conj().T, atol=1e-12, rtol=0):
        raise ValueError("The domain density matrix must be Hermitian.")
    S = np.einsum("pq,iqr,jrp->ij", rho, B, B, optimize=True).real
    S = (S + S.T) / 2
    b = np.einsum("pq,iqr,rp->i", rho, B, h, optimize=True).imag
    values, vectors = scipy.linalg.eigh(S, check_finite=True)
    cutoff = max(solver_atol, solver_rtol * max(0.0, float(values[-1])))
    if values[0] < -max(cutoff, 1e-12 * max(1.0, float(values[-1]))):
        raise ValueError("The QITE Gram matrix is not positive semidefinite.")
    keep = values > cutoff
    coefficients = vectors[:, keep] @ ((vectors[:, keep].T @ b) / values[keep])
    energy = float(np.trace(rho @ h).real)
    centered_h = h - energy * np.eye(len(h))
    variance = float(np.trace(rho @ centered_h @ centered_h).real)
    residual_squared = float(variance - 2 * coefficients @ b
                             + coefficients @ S @ coefficients)
    if residual_squared < -1e-10 * max(1.0, variance):
        raise FloatingPointError("Negative squared McLachlan residual.")
    return LinearSolution(coefficients, SolveDiagnostics(
        dimension=len(b),
        rank=int(np.count_nonzero(keep)),
        cutoff=cutoff,
        retained_condition_number=(
            float(values[keep][-1] / values[keep][0]) if np.any(keep) else None),
        eigenvalues=values.tolist(),
        force_residual_norm=float(np.linalg.norm(S @ coefficients - b)),
        tangent_residual_norm=float(np.sqrt(max(0.0, residual_squared))),
    ))


@dataclass
class _DomainTerm:
    qubits: list[int]
    h: np.ndarray
    basis: np.ndarray


def _prepare_terms(H: SparsePauliOp, radius: int) -> list[_DomainTerm]:
    if not isinstance(H, SparsePauliOp):
        raise TypeError("H must be a SparsePauliOp, not a list of terms.")
    if not np.all(np.isfinite(H.coeffs)) or np.any(np.abs(H.coeffs.imag) > 1e-12):
        raise ValueError("H must have finite, real Pauli coefficients.")
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("domain_radius must be a nonnegative integer.")
    terms = []
    for term in H:
        _, domain = get_active_and_domain_qubits(term, H.num_qubits, radius)
        if not domain or term.coeffs[0] == 0:
            continue  # An identity energy shift does not change normalized ITE.
        label = term.paulis[0].to_label()
        local_label = "".join(label[H.num_qubits - 1 - q] for q in reversed(domain))
        h = SparsePauliOp(local_label, coeffs=[term.coeffs[0].real]).to_matrix()
        terms.append(_DomainTerm(domain, h, get_pauli_basis(len(domain))[1]))
    return terms


def _sweep(
    state: Statevector, terms: list[_DomainTerm], dt: float,
    solver_rtol: float, solver_atol: float,
) -> SweepResult:
    circuit = QuantumCircuit(state.num_qubits)
    max_coefficient = max_fs_speed = path_length = 0.0
    solves, sizes = [], []
    for term in terms:
        traced = [q for q in range(state.num_qubits) if q not in term.qubits]
        rho = partial_trace(state, traced).data
        solution = solve_vectorized(term.basis, term.h, rho,
                                    solver_rtol=solver_rtol, solver_atol=solver_atol)
        a = solution.coefficients
        A = np.einsum("i,ijk->jk", a, term.basis)
        mean_a = float(np.trace(rho @ A).real)
        centered_a = A - mean_a * np.eye(len(A))
        variance_a = float(np.trace(rho @ centered_a @ centered_a).real)
        if variance_a < -1e-10:
            raise FloatingPointError("Negative generator variance.")
        speed = float(np.sqrt(max(0.0, variance_a)))
        max_coefficient = max(max_coefficient, float(np.max(np.abs(a))))
        max_fs_speed = max(max_fs_speed, speed)
        path_length += dt * speed
        solves.append(solution.diagnostics)
        sizes.append(len(term.qubits))
        if np.any(a):
            gate = UnitaryGate(scipy.linalg.expm(-1j * dt * A), label="QITE")
            circuit.append(gate, term.qubits)
            state = state.evolve(gate, qargs=term.qubits)
    return SweepResult(circuit, state, max_coefficient, max_fs_speed,
                       path_length, sizes, solves)


def adaptive_qite_step(
    qc: QuantumCircuit, H: SparsePauliOp, current_delta_tau: float,
    domain_radius: int = 1, *, solver_rtol: float = 1e-10,
    solver_atol: float = 1e-12,
) -> SweepResult:
    """Return a standalone sweep circuit and state; do not mutate the input circuit."""
    if not np.isfinite(current_delta_tau) or current_delta_tau <= 0:
        raise ValueError("current_delta_tau must be positive and finite.")
    if qc.num_qubits != H.num_qubits:
        raise ValueError("Circuit and Hamiltonian qubit counts differ.")
    return _sweep(Statevector(qc), _prepare_terms(H, domain_radius),
                  current_delta_tau, solver_rtol, solver_atol)


def _energy_and_residual(state: Statevector, H: np.ndarray) -> tuple[float, float]:
    hpsi = H @ state.data
    energy = float(np.vdot(state.data, hpsi).real)
    return energy, float(np.linalg.norm(hpsi - energy * state.data))


def run_adaptive_qite(
    H: SparsePauliOp,
    initial_state: QuantumCircuit | Statevector,
    total_time: float,
    max_steps: int = 1000,
    initial_dt: float = 0.1,
    target_rotation: float = 0.1,
    max_dt: float = 0.5,
    min_dt: float = 1e-6,
    domain_radius: int = 1,
    filename: str | Path | None = None,
    *,
    controller: Controller = "coefficient",
    residual_tolerance: float = 1e-6,
    energy_increase_tolerance: float = 1e-10,
    solver_rtol: float = 1e-10,
    solver_atol: float = 1e-12,
) -> QITEResult:
    """Run QITE with explicit termination and complete attempted-work accounting.

    ``coefficient`` retains the historical proposal rule, not a geometric bound.
    ``fubini_study`` additionally bounds every accepted local substep's arc length.
    ``fixed`` never backtracks. ``backtracking`` isolates energy backtracking alone.
    A small full-H residual means stationarity, not certified ground-state preparation.
    """
    positive = {"initial_dt": initial_dt, "min_dt": min_dt, "max_dt": max_dt,
                "target_rotation": target_rotation}
    for name, value in positive.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    for name, value in {"total_time": total_time,
                        "residual_tolerance": residual_tolerance,
                        "energy_increase_tolerance": energy_increase_tolerance}.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not min_dt <= initial_dt <= max_dt:
        raise ValueError("Require min_dt <= initial_dt <= max_dt.")
    if not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller!r}.")
    if not np.isfinite(solver_rtol) or not 0 <= solver_rtol < 1:
        raise ValueError("solver_rtol must be finite and in [0, 1).")
    if not np.isfinite(solver_atol) or solver_atol < 0:
        raise ValueError("solver_atol must be finite and nonnegative.")
    terms = _prepare_terms(H, domain_radius)
    if not isinstance(initial_state, (QuantumCircuit, Statevector)):
        raise TypeError("initial_state must be a QuantumCircuit or Statevector.")
    if initial_state.num_qubits != H.num_qubits:
        raise ValueError("Initial state and Hamiltonian qubit counts differ.")
    if isinstance(initial_state, QuantumCircuit):
        qc, state = initial_state.copy(), Statevector(initial_state)
    elif isinstance(initial_state, Statevector):
        state = initial_state.copy()
        qc = QuantumCircuit(H.num_qubits)
        qc.prepare_state(state)
    if not state.is_valid(atol=1e-10, rtol=1e-10):
        raise ValueError("initial_state must be finite and normalized.")
    h_matrix = H.to_matrix()
    energy, residual = _energy_and_residual(state, h_matrix)
    history = [Snapshot(0.0, 0.0, energy, residual, 0, 0, 0, 0)]
    trials = []
    time, dt = 0.0, initial_dt
    solves = evaluated_blocks = accepted_blocks = 0
    config = {
        "controller": controller, "total_time": total_time, "max_steps": max_steps,
        "initial_dt": initial_dt, "target_rotation": target_rotation,
        "max_dt": max_dt, "min_dt": min_dt, "domain_radius": domain_radius,
        "residual_tolerance": residual_tolerance,
        "energy_increase_tolerance": energy_increase_tolerance,
        "solver_rtol": solver_rtol, "solver_atol": solver_atol,
        "units": {"energy": "Eh", "imaginary_time": "1/Eh", "fs_distance": "rad"},
        "num_qubits": H.num_qubits,
        "domain_sizes": [len(term.qubits) for term in terms],
        "hamiltonian": [(label, float(value.real)) for label, value in H.to_list()],
        "initial_state_real": state.data.real.tolist(),
        "initial_state_imag": state.data.imag.tolist(),
    }
    status = "step_cap"
    while True:
        if time >= total_time:
            status = "total_time"
            break
        if residual <= residual_tolerance:
            status = "stationary"
            break
        if len(history) - 1 >= max_steps:
            break
        remaining = total_time - time
        dt = min(dt, remaining)
        floor = min(min_dt, remaining)
        sweep = _sweep(state, terms, dt, solver_rtol, solver_atol)
        solves += len(sweep.solves)
        evaluated_blocks += len(sweep.circuit.data)
        new_energy, new_residual = _energy_and_residual(sweep.state, h_matrix)
        change = new_energy - energy
        overlap = min(1.0, float(abs(np.vdot(state.data, sweep.state.data))))
        arc = dt * sweep.max_fs_speed
        reason = "accepted"
        if controller == "fubini_study" and arc > target_rotation * (1 + 1e-12):
            reason = "fs_path_bound"
        elif controller != "fixed" and change > energy_increase_tolerance:
            reason = "energy_increase"
        trials.append(Trial(
            time, dt, reason == "accepted", reason, new_energy, new_residual, change,
            sweep.max_coefficient, sweep.max_fs_speed, arc, sweep.fs_path_length,
            float(np.arccos(overlap)), len(sweep.circuit.data), sweep.domain_sizes, sweep.solves,
        ))
        if reason != "accepted":
            if dt <= floor:
                status = "step_underflow"
                break
            dt = max(floor, dt / 2)
            continue
        qc.compose(sweep.circuit, inplace=True)
        state, energy, residual = sweep.state, new_energy, new_residual
        accepted_blocks += len(sweep.circuit.data)
        time = total_time if dt == remaining else time + dt
        history.append(Snapshot(time, dt, energy, residual, len(trials), solves,
                                evaluated_blocks, accepted_blocks))
        if controller == "fixed":
            dt = initial_dt
        elif controller in ("coefficient", "fubini_study"):
            score = (sweep.max_coefficient if controller == "coefficient"
                     else sweep.max_fs_speed)
            suggested = target_rotation / score if score > 0 else max_dt
            dt = float(np.clip(suggested, max(min_dt, dt / 2), min(max_dt, 2 * dt)))
    result = QITEResult(qc, state, history, trials, status, config)
    if filename is not None:
        result.save(filename)
    return result
