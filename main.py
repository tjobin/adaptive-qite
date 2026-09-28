"""Run a noiseless QITE benchmark on validated portable problems, without PySCF."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Sequence

import numpy as np
from qiskit.quantum_info import Statevector

from adaptive_qite import ACCEPTANCE_POLICIES, CONTROLLERS, QITEResult, run_adaptive_qite
from molecular_problem import MolecularProblem, load_molecular_problem
from development_problems import DevelopmentProblem
from trajectory import TrajectoryReferences


def collect_trajectory(result: QITEResult, problem: MolecularProblem | DevelopmentProblem) -> list[dict]:
    """Reconstruct accepted states and reference metrics without changing the controller."""
    initial = problem.initial_circuit
    state = Statevector(initial)
    references = TrajectoryReferences(problem.hamiltonian, state)
    consumed = 0
    points = []
    for snapshot in result.history:
        while consumed < snapshot.accepted_blocks:
            instruction = result.circuit.data[len(initial.data) + consumed]
            state = state.evolve(
                instruction.operation,
                qargs=[result.circuit.find_bit(q).index for q in instruction.qubits],
            )
            consumed += 1
        leakage, population = problem.reference.populations(state)
        point = references.advance(snapshot.time, snapshot.applied_sweep_dts, state)
        point.update({
            "energy_error_Eh": snapshot.energy - problem.reference.energy,
            "ground_space_population": population,
            "sector_leakage": leakage,
        })
        if isinstance(problem, DevelopmentProblem):
            point["energy_error"] = point.pop("energy_error_Eh")
        points.append(point)
    return points


def run_benchmark(args: argparse.Namespace) -> list[dict]:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    versions = {name: version(name) for name in
                ("numpy", "scipy", "qiskit", "qiskit-nature")}
    versions["python"] = platform.python_version()
    summaries = []
    for problem_index, path in enumerate(args.problems):
        problem = load_molecular_problem(path)
        initial, H, reference = problem.initial_circuit, problem.hamiltonian, problem.reference
        for dt_index, initial_dt in enumerate(args.initial_dts):
            for controller in args.controllers:
                result = run_adaptive_qite(
                    H, initial, args.total_time, max_steps=args.max_steps,
                    initial_dt=initial_dt, target_rotation=args.target_rotation,
                    min_dt=args.min_dt, max_dt=args.max_dt,
                    domain_radius=args.domain_radius, controller=controller,
                    residual_tolerance=args.residual_tolerance,
                    step_error_tolerance=args.step_error_tolerance,
                    solver_rtol=args.solver_rtol, solver_atol=args.solver_atol,
                    max_evaluated_sweeps=args.max_evaluated_sweeps,
                    acceptance_policy=args.acceptance_policy,
                    fs_acceptance_bound=args.fs_acceptance_bound,
                )
                leakage, population = reference.populations(result.state)
                error = result.energies[-1] - reference.energy
                data = result.to_dict()
                data["environment"] = versions
                data["input_problem"] = {
                    "sha256": problem.digest, "file": Path(path).name,
                    "schema_version": problem.content["schema_version"],
                }
                data["model"] = problem.model
                data["chemistry_provenance"] = problem.content["provenance"]
                data["chemistry_validation"] = problem.content["validation"]
                data["reference"] = {
                    "method": f"exact diagonalization in (N_alpha, N_beta) = {reference.num_particles}",
                    "energy_Eh": reference.energy,
                    "sector_dimension": reference.sector_basis.shape[1],
                    "ground_space_dimension": reference.ground_states.shape[1],
                    "final_sector_leakage": leakage,
                    "final_ground_space_population": population,
                    "energy_error_Eh": error,
                    "energy_error_is_sector_variational": leakage <= args.sector_tolerance,
                }
                trajectory_points = collect_trajectory(result, problem)
                accepted_states = [point["sector_leakage"] for point in trajectory_points]
                trajectory_summary = {
                    f"{aggregation}_{metric}": (
                        max(point[metric] for point in trajectory_points)
                        if aggregation == "sampled_max" else trajectory_points[-1][metric])
                    for aggregation in ("sampled_max", "final")
                    for metric in (
                        "qite_vs_exact_fs_distance", "qite_vs_exact_infidelity",
                        "qite_vs_split_fs_distance", "qite_vs_split_infidelity",
                        "split_vs_exact_fs_distance", "split_vs_exact_infidelity",
                    )
                }
                data["trajectory"] = {
                    "sampling": "accepted macrostep endpoints including the initial state",
                    "split_schedule": "applied_sweep_dts in accepted history, in stored Pauli order",
                    "reference_work": "classical diagnostics, excluded from controller work counts",
                    "points": trajectory_points,
                    "summary": trajectory_summary,
                }
                first_hit = next(
                    (point for point, sector_leakage in zip(result.history, accepted_states)
                     if abs(point.energy - reference.energy) <= args.energy_tolerance
                     and sector_leakage <= args.sector_tolerance), None,
                )
                data["benchmark"] = {
                    "energy_tolerance_Eh": args.energy_tolerance,
                    "sector_tolerance": args.sector_tolerance,
                    "accepted_state_sector_leakage": accepted_states,
                    "first_target_hit": None if first_hit is None else {
                        "time": first_hit.time,
                        "attempted_sweeps": first_hit.attempted_sweeps,
                        "linear_solves": first_hit.linear_solves,
                        "attempted_trials": first_hit.attempted_trials,
                        "accepted_sweeps": first_hit.accepted_sweeps,
                        "energy_evaluations": first_hit.attempted_trials + 1,
                        "evaluated_blocks": first_hit.evaluated_blocks,
                        "accepted_blocks": first_hit.accepted_blocks,
                    },
                }
                name = f"p{problem_index:03d}_{problem.digest[:12]}_dt{dt_index:03d}_{controller}.json"
                (output / name).write_text(
                    json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
                summary = {
                    "problem_sha256": problem.digest, "problem_file": Path(path).name,
                    "geometry": problem.model["geometry"], "initial_dt": initial_dt,
                    "controller": controller, "status": result.status,
                    "energy_Eh": result.energies[-1],
                    "reference_energy_Eh": reference.energy, "energy_error_Eh": error,
                    "residual_norm_Eh": result.history[-1].residual_norm,
                    "sector_leakage": leakage, "ground_space_population": population,
                    "accepted_steps": len(result.history) - 1,
                    "attempted_trials": len(result.trials),
                    "attempted_sweeps": data["attempted_sweeps"],
                    "accepted_sweeps": data["accepted_sweeps"],
                    "step_error_evaluations": data["step_error_evaluations"],
                    "linear_solves": data["linear_solves"],
                    "evaluated_blocks": data["evaluated_blocks"],
                    "accepted_blocks": data["accepted_blocks"],
                    "energy_evaluations": data["energy_evaluations"],
                    "first_target_hit_solves": (
                        first_hit.linear_solves if first_hit is not None else None),
                    "record": name,
                    **trajectory_summary,
                }
                summaries.append(summary)
                print(f"{controller:14s} {Path(path).name} dt0={initial_dt:g}: "
                      f"error={error * 1000:+.6f} mEh, leakage={leakage:.3e}, "
                      f"status={result.status}, solves={data['linear_solves']}")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", type=Path, nargs="+", required=True,
                        help="Validated molecular problem JSON files; generation is a separate command.")
    parser.add_argument("--initial-dts", type=float, nargs="+", default=[0.05])
    parser.add_argument("--controllers", nargs="+", choices=CONTROLLERS,
                        default=["fixed", "backtracking", "coefficient"])
    parser.add_argument("--total-time", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-evaluated-sweeps", type=int, default=None,
                        help="Hard work budget, including rejected trials and step-doubling probes.")
    parser.add_argument("--acceptance-policy", choices=ACCEPTANCE_POLICIES, default="legacy",
                        help="Legacy policy or independent energy/energy-plus-FS acceptance.")
    parser.add_argument("--fs-acceptance-bound", type=float, default=None,
                        help="Independent local arc budget in rad; required only for energy_and_fs.")
    parser.add_argument("--domain-radius", type=int, default=4,
                        help="Index-neighborhood radius; 4 is full-domain for four-qubit H2.")
    parser.add_argument("--target-rotation", type=float, default=0.05)
    parser.add_argument("--min-dt", type=float, default=1e-6)
    parser.add_argument("--max-dt", type=float, default=0.5)
    parser.add_argument("--residual-tolerance", type=float, default=1e-6)
    parser.add_argument("--step-error-tolerance", type=float, default=1e-4,
                        help="Absolute per-macrostep Fubini-Study error estimate budget in radians.")
    parser.add_argument("--solver-rtol", type=float, default=1e-10)
    parser.add_argument("--solver-atol", type=float, default=1e-12)
    parser.add_argument("--energy-tolerance", type=float, default=1.6e-3,
                        help="Benchmark-only absolute error threshold in Eh.")
    parser.add_argument("--sector-tolerance", type=float, default=1e-8)
    parser.add_argument("--output", type=Path, default=Path("out"))
    args = parser.parse_args(argv)
    for name in ("energy_tolerance", "sector_tolerance"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite.")
    return args


if __name__ == "__main__":
    run_benchmark(parse_args())
