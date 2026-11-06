"""Noiseless, dense local QITE. Energies are in Eh and imaginary times in 1/Eh."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import SparsePauliOp, Statevector, partial_trace

from trajectory import projective_distance

Controller = Literal["fixed", "backtracking", "coefficient", "fubini_study", "step_doubling", "growth"]
CONTROLLERS = ("fixed", "backtracking", "coefficient", "fubini_study", "step_doubling", "growth")
AcceptancePolicy = Literal["legacy", "energy", "energy_and_fs"]
ACCEPTANCE_POLICIES = ("legacy", "energy", "energy_and_fs")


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
class ProbeResult:
    """All local generators at one fixed state; no gates are applied."""
    max_coefficient: float
    max_fs_speed: float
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
    attempted_trials: int
    accepted_sweeps: int
    applied_sweep_dts: list[float]


@dataclass
class StepProposal:
    source: str
    dt: float
    unconstrained_dt: float | None
    constraints: list[str]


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
    proposal: StepProposal
    time_constraints: list[str]
    rejection_reasons: list[str]
    evaluated_sweep_dts: list[float]
    candidate_sweep_dts: list[float]
    step_error_estimate: float | None


@dataclass
class QITEResult:
    circuit: QuantumCircuit
    state: Statevector
    history: list[Snapshot]
    trials: list[Trial]
    status: str
    config: dict
    initial_probe: ProbeResult | None = None

    @property
    def energies(self) -> list[float]:
        return [point.energy for point in self.history]

    def to_dict(self, *, include_spectra: bool = True) -> dict:
        """Serialize measured work, including rejected trials, not hardware cost."""
        def serialize_trial(trial: Trial) -> dict:
            values = dict(vars(trial))
            values["proposal"] = asdict(trial.proposal)
            values["solves"] = [
                {key: value for key, value in vars(solve).items()
                 if include_spectra or key != "eigenvalues"}
                for solve in trial.solves
            ]
            return values

        probe = self.initial_probe
        serialized_probe = None
        if probe is not None:
            serialized_probe = dict(vars(probe))
            serialized_probe["solves"] = [
                {key: value for key, value in vars(solve).items()
                 if include_spectra or key != "eigenvalues"}
                for solve in probe.solves
            ]
        values = {
            "result_schema_version": 2,
            "solver_spectra_included": include_spectra,
            "config": self.config,
            "status": self.status,
            "accepted_steps": len(self.history) - 1,
            "attempted_trials": len(self.trials),
            # A probe measures every local generator once, so it is charged as one sweep.
            "attempted_sweeps": (sum(len(t.evaluated_sweep_dts) for t in self.trials)
                                 + (probe is not None)),
            "accepted_sweeps": self.history[-1].accepted_sweeps,
            "energy_evaluations": len(self.trials) + 1,
            "step_error_evaluations": sum(t.step_error_estimate is not None for t in self.trials),
            "linear_solves": (sum(len(trial.solves) for trial in self.trials)
                              + (len(probe.solves) if probe is not None else 0)),
            "evaluated_blocks": sum(trial.evaluated_blocks for trial in self.trials),
            "accepted_blocks": self.history[-1].accepted_blocks,
            "history": [asdict(point) for point in self.history],
            "trials": [serialize_trial(trial) for trial in self.trials],
            "final_state_real": self.state.data.real.tolist(),
            "final_state_imag": self.state.data.imag.tolist(),
        }
        if probe is not None:
            values["initial_probe"] = serialized_probe
        return values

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


def _local_generator(
    state: Statevector, term: _DomainTerm, solver_rtol: float, solver_atol: float,
) -> tuple[np.ndarray, np.ndarray, float, SolveDiagnostics]:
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
    return a, A, float(np.sqrt(max(0.0, variance_a))), solution.diagnostics


def _probe(
    state: Statevector, terms: list[_DomainTerm], solver_rtol: float, solver_atol: float,
) -> ProbeResult:
    """Zero-duration limit of a sweep: every generator is solved at ``state``."""
    max_coefficient = max_fs_speed = 0.0
    solves = []
    for term in terms:
        a, _, speed, diagnostics = _local_generator(state, term, solver_rtol, solver_atol)
        max_coefficient = max(max_coefficient, float(np.max(np.abs(a))))
        max_fs_speed = max(max_fs_speed, speed)
        solves.append(diagnostics)
    return ProbeResult(max_coefficient, max_fs_speed,
                       [len(term.qubits) for term in terms], solves)


def _sweep(
    state: Statevector, terms: list[_DomainTerm], dt: float,
    solver_rtol: float, solver_atol: float,
) -> SweepResult:
    circuit = QuantumCircuit(state.num_qubits)
    max_coefficient = max_fs_speed = path_length = 0.0
    solves, sizes = [], []
    for term in terms:
        a, A, speed, diagnostics = _local_generator(state, term, solver_rtol, solver_atol)
        max_coefficient = max(max_coefficient, float(np.max(np.abs(a))))
        max_fs_speed = max(max_fs_speed, speed)
        path_length += dt * speed
        solves.append(diagnostics)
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


def _endpoint_step(time: float, proposed: float, total: float) -> tuple[float, list[str]]:
    remaining = total - time
    if proposed >= remaining:
        return remaining, ["final_time_clip"] if proposed > remaining else []
    # Only adjust a comparable last step, never round a small positive duration to zero.
    if remaining - proposed <= min(2 * math.ulp(total), proposed / 2):
        return remaining, ["endpoint_roundoff"]
    return proposed, []


def _next_proposal(
    source: str, raw: float, dt: float | None, min_dt: float, max_dt: float | None,
    growth_factor: float | None = 2.0, shrink_factor: float | None = 0.5,
) -> StepProposal:
    """Limit a raw proposal; ``None`` disables the corresponding limit."""
    constraints = []
    value = raw
    relative = (None if dt is None or shrink_factor is None else dt * shrink_factor,
                None if dt is None or growth_factor is None else dt * growth_factor)
    for lower, upper, low_name, high_name in (
        (*relative, "shrink_limit", "growth_limit"),
        (min_dt, max_dt, "min_dt", "max_dt"),
    ):
        if lower is not None and value < lower:
            value = lower
            constraints.append(low_name)
        if upper is not None and value > upper:
            value = upper
            constraints.append(high_name)
    return StepProposal(source, float(value), float(raw) if np.isfinite(raw) else None, constraints)


def run_adaptive_qite(
    H: SparsePauliOp,
    initial_state: QuantumCircuit | Statevector,
    total_time: float,
    max_steps: int = 1000,
    initial_dt: float | None = 0.1,
    target_rotation: float = 0.1,
    max_dt: float | None = 0.5,
    min_dt: float = 1e-6,
    domain_radius: int = 1,
    filename: str | Path | None = None,
    *,
    controller: Controller = "coefficient",
    residual_tolerance: float = 1e-6,
    energy_increase_tolerance: float = 1e-10,
    solver_rtol: float = 1e-10,
    solver_atol: float = 1e-12,
    step_error_tolerance: float = 1e-4,
    max_evaluated_sweeps: int | None = None,
    growth_factor: float | None = 2.0,
    shrink_factor: float | None = 0.5,
    rejection_factor: float | None = 0.5,
    energy_backtracking: bool = True,
    acceptance_policy: AcceptancePolicy = "legacy",
    fs_acceptance_bound: float | None = None,
) -> QITEResult:
    """Run QITE with explicit termination and complete attempted-work accounting.

    ``coefficient`` retains the historical proposal rule, not a geometric bound.
    ``fubini_study`` additionally bounds every accepted local substep's arc length.
    ``fixed`` never backtracks. ``backtracking`` isolates energy backtracking alone.
    ``step_doubling`` compares one full sweep with two halves and accepts the halves.
    ``growth`` grows geometrically with no state-dependent proposal signal.
    ``legacy`` preserves historical acceptance. Explicit policies separate
    coefficient/FS proposals from a shared, independent local FS arc bound.
    A small full-H residual means stationarity, not certified ground-state preparation.

    ``None`` removes a step-size hyperparameter: ``max_dt``, ``growth_factor`` and
    ``shrink_factor`` impose no limit; ``initial_dt`` (coefficient/FS only) is
    ``target_rotation`` divided by the score of a zero-duration probe at the initial
    state; ``rejection_factor`` rescales an FS-bound rejection to the trial's own
    measured arc when that is below bisection, and otherwise bisects.
    """
    positive = {"min_dt": min_dt, "target_rotation": target_rotation,
                "step_error_tolerance": step_error_tolerance}
    if initial_dt is not None:
        positive["initial_dt"] = initial_dt
    if max_dt is not None:
        positive["max_dt"] = max_dt
    for name, value in positive.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    if initial_dt is None and controller not in ("coefficient", "fubini_study"):
        raise ValueError("initial_dt=None requires a coefficient or fubini_study score.")
    if growth_factor is not None and (not np.isfinite(growth_factor) or growth_factor <= 1):
        raise ValueError("growth_factor must be None or finite and greater than one.")
    if growth_factor is None and controller == "growth":
        raise ValueError("The growth ablation requires a finite growth_factor.")
    for name, value in (("shrink_factor", shrink_factor), ("rejection_factor", rejection_factor)):
        if value is not None and (not np.isfinite(value) or not 0 < value < 1):
            raise ValueError(f"{name} must be None or finite and in (0, 1).")
    if type(energy_backtracking) is not bool:
        raise ValueError("energy_backtracking must be a boolean.")
    if acceptance_policy not in ACCEPTANCE_POLICIES:
        raise ValueError("Unknown acceptance policy.")
    if acceptance_policy != "legacy":
        if controller not in ("coefficient", "fubini_study", "fixed", "backtracking", "growth"):
            raise ValueError("Explicit acceptance policies do not apply to step doubling.")
        if not energy_backtracking:
            raise ValueError("Explicit acceptance policies require the shared energy safeguard.")
        if controller == "fixed" and acceptance_policy != "energy":
            raise ValueError("A fixed-step baseline cannot have an adaptive arc safeguard.")
    if acceptance_policy == "energy_and_fs":
        if (fs_acceptance_bound is None or isinstance(fs_acceptance_bound, bool)
                or not np.isfinite(fs_acceptance_bound) or fs_acceptance_bound <= 0):
            raise ValueError("energy_and_fs requires a positive finite fs_acceptance_bound.")
    elif fs_acceptance_bound is not None:
        raise ValueError("Specify fs_acceptance_bound only with energy_and_fs.")
    effective_fs_bound = (
        target_rotation if acceptance_policy == "legacy" and controller == "fubini_study"
        else fs_acceptance_bound if acceptance_policy == "energy_and_fs" else None
    )
    for name, value in {"total_time": total_time,
                        "residual_tolerance": residual_tolerance,
                        "energy_increase_tolerance": energy_increase_tolerance}.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not min_dt <= (min_dt if initial_dt is None else initial_dt) <= (
            math.inf if max_dt is None else max_dt):
        raise ValueError("Require min_dt <= initial_dt <= max_dt.")
    if not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")
    if max_evaluated_sweeps is not None and (
        type(max_evaluated_sweeps) is not int or max_evaluated_sweeps < 0
    ):
        raise ValueError("max_evaluated_sweeps must be a nonnegative integer or None.")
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
    history = [Snapshot(0.0, 0.0, energy, residual, 0, 0, 0, 0, 0, 0, [])]
    trials = []
    time = 0.0
    accepted_dts = []
    proposal = (None if initial_dt is None
                else StepProposal("initial", initial_dt, initial_dt, []))
    probe = None
    solves = evaluated_blocks = accepted_blocks = 0
    attempted_sweeps = accepted_sweeps = 0
    config = {
        "controller": controller, "total_time": total_time, "max_steps": max_steps,
        "initial_dt": initial_dt, "target_rotation": target_rotation,
        "max_dt": max_dt, "min_dt": min_dt, "domain_radius": domain_radius,
        "residual_tolerance": residual_tolerance,
        "energy_increase_tolerance": energy_increase_tolerance,
        "solver_rtol": solver_rtol, "solver_atol": solver_atol,
        "step_error_tolerance": step_error_tolerance,
        "max_evaluated_sweeps": max_evaluated_sweeps,
        "growth_factor": growth_factor, "shrink_factor": shrink_factor,
        "rejection_factor": rejection_factor, "energy_backtracking": energy_backtracking,
        "acceptance_policy": acceptance_policy,
        "fs_acceptance_bound": fs_acceptance_bound, "effective_fs_bound": effective_fs_bound,
        "step_doubling_order": 1, "step_doubling_safety": 0.9,
        "endpoint_policy": "fsum accepted macrosteps; adjust comparable final dt within 2 ulp(T)",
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
        trial_sweeps = 3 if controller == "step_doubling" else 1
        if (max_evaluated_sweeps is not None
                and attempted_sweeps + trial_sweeps + (proposal is None) > max_evaluated_sweeps):
            status = "work_cap"
            break
        if proposal is None:
            probe = _probe(state, terms, solver_rtol, solver_atol)
            solves += len(probe.solves)
            attempted_sweeps += 1
            score = (probe.max_coefficient if controller == "coefficient"
                     else probe.max_fs_speed)
            proposal = _next_proposal("initial_probe",
                                      target_rotation / score if score > 0 else math.inf,
                                      None, min_dt, max_dt)
        remaining = total_time - time
        dt, time_constraints = _endpoint_step(time, proposal.dt, total_time)
        floor = min(min_dt, remaining)
        if (math.fsum([*accepted_dts, dt]) <= time
                or (controller == "step_doubling"
                    and (dt / 2 == 0 or math.fsum([dt / 2, dt / 2]) != dt))):
            status = "time_resolution"
            break
        sweep = _sweep(state, terms, dt, solver_rtol, solver_atol)
        evaluated = [sweep]
        candidate_dts = [dt]
        evaluated_dts = [dt]
        error_estimate = None
        arc = dt * sweep.max_fs_speed
        if controller == "step_doubling":
            first = _sweep(state, terms, dt / 2, solver_rtol, solver_atol)
            second = _sweep(first.state, terms, dt / 2, solver_rtol, solver_atol)
            evaluated.extend([first, second])
            evaluated_dts.extend([dt / 2, dt / 2])
            candidate_dts = [dt / 2, dt / 2]
            error_estimate = projective_distance(sweep.state.data, second.state.data)
            sweep = SweepResult(
                first.circuit.compose(second.circuit), second.state,
                max(first.max_coefficient, second.max_coefficient),
                max(first.max_fs_speed, second.max_fs_speed),
                first.fs_path_length + second.fs_path_length,
                first.domain_sizes + second.domain_sizes, first.solves + second.solves,
            )
            arc = dt / 2 * sweep.max_fs_speed
        trial_solves = [solve for evaluation in evaluated for solve in evaluation.solves]
        trial_blocks = sum(len(evaluation.circuit.data) for evaluation in evaluated)
        trial_domains = [size for evaluation in evaluated for size in evaluation.domain_sizes]
        solves += len(trial_solves)
        evaluated_blocks += trial_blocks
        attempted_sweeps += len(evaluated)
        new_energy, new_residual = _energy_and_residual(sweep.state, h_matrix)
        change = new_energy - energy
        rejections = []
        if effective_fs_bound is not None and arc > effective_fs_bound * (1 + 1e-12):
            rejections.append("fs_path_bound")
        if error_estimate is not None and error_estimate > step_error_tolerance:
            rejections.append("step_error")
        if controller != "fixed" and energy_backtracking and change > energy_increase_tolerance:
            rejections.append("energy_increase")
        reason = rejections[0] if rejections else "accepted"
        trials.append(Trial(
            time, dt, reason == "accepted", reason, new_energy, new_residual, change,
            sweep.max_coefficient, sweep.max_fs_speed, arc, sweep.fs_path_length,
            projective_distance(state.data, sweep.state.data), trial_blocks, trial_domains, trial_solves,
            proposal, time_constraints, rejections, evaluated_dts, candidate_dts, error_estimate,
        ))
        if reason != "accepted":
            if dt <= floor:
                status = "step_underflow"
                break
            factor = 0.5 if rejection_factor is None else rejection_factor
            raw_reduced = dt * factor
            source = "rejection_halving" if factor == 0.5 else "rejection_reduction"
            if rejection_factor is None and "fs_path_bound" in rejections:
                # The trial's own arc predicts the admissible step; never retry above bisection.
                rescaled = dt * effective_fs_bound / arc
                if rescaled < raw_reduced:
                    raw_reduced, source = rescaled, "rejection_rescale"
            reduced = max(floor, raw_reduced)
            if reduced >= dt:
                status = "time_resolution"
                break
            proposal = StepProposal(
                source, reduced, raw_reduced,
                ["min_dt"] if reduced > raw_reduced else [],
            )
            continue
        qc.compose(sweep.circuit, inplace=True)
        state, energy, residual = sweep.state, new_energy, new_residual
        accepted_blocks += len(sweep.circuit.data)
        accepted_sweeps += len(candidate_dts)
        accepted_dts.append(dt)
        time = total_time if dt == remaining else math.fsum(accepted_dts)
        history.append(Snapshot(time, dt, energy, residual, attempted_sweeps, solves,
                                evaluated_blocks, accepted_blocks,
                                len(trials), accepted_sweeps, candidate_dts))
        if controller == "fixed":
            proposal = StepProposal("fixed", initial_dt, initial_dt, [])
        elif controller == "backtracking":
            proposal = StepProposal("backtracking_hold", dt, dt, [])
        elif controller in ("coefficient", "fubini_study"):
            score = (sweep.max_coefficient if controller == "coefficient"
                     else sweep.max_fs_speed)
            suggested = target_rotation / score if score > 0 else math.inf
            proposal = _next_proposal(controller, suggested, dt, min_dt, max_dt,
                                      growth_factor, shrink_factor)
        elif controller == "step_doubling" and error_estimate is not None:
            factor = (0.9 * math.sqrt(step_error_tolerance / error_estimate)
                      if error_estimate > 0 else math.inf)
            proposal = _next_proposal("step_doubling", dt * factor, dt, min_dt, max_dt,
                                      growth_factor, shrink_factor)
        elif controller == "growth":
            proposal = _next_proposal("growth", dt * growth_factor, dt, min_dt, max_dt,
                                      growth_factor, shrink_factor)
    result = QITEResult(qc, state, history, trials, status, config, probe)
    if filename is not None:
        result.save(filename)
    return result
