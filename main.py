"""Reproducible H2/STO-3G noiseless methodology benchmark."""

import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from typing import Sequence

import numpy as np
from qiskit.quantum_info import Statevector
from qiskit_nature.second_q.mappers import JordanWignerMapper

from adaptive_qite import CONTROLLERS, run_adaptive_qite
from state_and_hamiltonian import build_hamiltonian_and_state
from utils import get_sector_reference


def run_benchmark(args: argparse.Namespace) -> list[dict]:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    mapper = JordanWignerMapper()
    versions = {name: version(name) for name in
                ("numpy", "scipy", "qiskit", "qiskit-nature")}
    versions["python"] = platform.python_version()
    try:
        versions["pyscf"] = version("pyscf")
    except PackageNotFoundError:
        versions["pyscf"] = None
    summaries = []
    for distance_index, distance in enumerate(args.distances):
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Bond distances must be positive and finite, in angstroms.")
        initial, H = build_hamiltonian_and_state(
            f"H 0 0 0; H 0 0 {distance}", "sto-3g", (1, 1), 2, mapper,
        )
        reference = get_sector_reference(H, 2, (1, 1), mapper)
        for dt_index, initial_dt in enumerate(args.initial_dts):
            for controller in args.controllers:
                result = run_adaptive_qite(
                    H, initial, args.total_time, max_steps=args.max_steps,
                    initial_dt=initial_dt, target_rotation=args.target_rotation,
                    min_dt=args.min_dt, max_dt=args.max_dt,
                    domain_radius=args.domain_radius, controller=controller,
                    residual_tolerance=args.residual_tolerance,
                )
                leakage, population = reference.populations(result.state)
                error = result.energies[-1] - reference.energy
                data = result.to_dict()
                data["environment"] = versions
                data["model"] = {
                    "molecule": "H2", "distance_angstrom": distance,
                    "basis": "sto-3g", "num_spatial_orbitals": 2,
                    "num_particles": [1, 1], "charge": 0, "spin": 0,
                    "mapper": "JordanWignerMapper",
                    "spin_orbital_order": "alpha block, then beta block; q0 is least significant",
                }
                data["reference"] = {
                    "method": "exact diagonalization in (N_alpha, N_beta) = (1, 1)",
                    "energy_Eh": reference.energy,
                    "sector_dimension": reference.sector_basis.shape[1],
                    "ground_space_dimension": reference.ground_states.shape[1],
                    "final_sector_leakage": leakage,
                    "final_ground_space_population": population,
                    "energy_error_Eh": error,
                    "energy_error_is_sector_variational": leakage <= args.sector_tolerance,
                }
                # Reconstruct accepted prefixes only for reference diagnostics, not the controller.
                accepted_states = []
                diagnostic_state = Statevector(initial)
                consumed = 0
                for point in result.history:
                    while consumed < point.accepted_blocks:
                        instruction = result.circuit.data[len(initial.data) + consumed]
                        diagnostic_state = diagnostic_state.evolve(
                            instruction.operation,
                            qargs=[result.circuit.find_bit(q).index
                                   for q in instruction.qubits],
                        )
                        consumed += 1
                    accepted_states.append(reference.populations(diagnostic_state)[0])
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
                        "energy_evaluations": first_hit.attempted_sweeps + 1,
                        "evaluated_blocks": first_hit.evaluated_blocks,
                        "accepted_blocks": first_hit.accepted_blocks,
                    },
                }
                name = f"r{distance_index:03d}_dt{dt_index:03d}_{controller}.json"
                (output / name).write_text(
                    json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
                summary = {
                    "distance_angstrom": distance, "initial_dt": initial_dt,
                    "controller": controller, "status": result.status,
                    "energy_Eh": result.energies[-1],
                    "reference_energy_Eh": reference.energy, "energy_error_Eh": error,
                    "residual_norm_Eh": result.history[-1].residual_norm,
                    "sector_leakage": leakage, "ground_space_population": population,
                    "accepted_steps": len(result.history) - 1,
                    "attempted_sweeps": len(result.trials),
                    "linear_solves": data["linear_solves"],
                    "evaluated_blocks": data["evaluated_blocks"],
                    "accepted_blocks": data["accepted_blocks"],
                    "energy_evaluations": data["energy_evaluations"],
                    "first_target_hit_solves": (
                        first_hit.linear_solves if first_hit is not None else None),
                    "record": name,
                }
                summaries.append(summary)
                print(f"{controller:14s} R={distance:g} A dt0={initial_dt:g}: "
                      f"error={error * 1000:+.6f} mEh, leakage={leakage:.3e}, "
                      f"status={result.status}, solves={data['linear_solves']}")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=float, nargs="+", default=[0.741])
    parser.add_argument("--initial-dts", type=float, nargs="+", default=[0.05])
    parser.add_argument("--controllers", nargs="+", choices=CONTROLLERS,
                        default=["fixed", "backtracking", "coefficient"])
    parser.add_argument("--total-time", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--domain-radius", type=int, default=4,
                        help="Index-neighborhood radius; 4 is full-domain for four-qubit H2.")
    parser.add_argument("--target-rotation", type=float, default=0.05)
    parser.add_argument("--min-dt", type=float, default=1e-6)
    parser.add_argument("--max-dt", type=float, default=0.5)
    parser.add_argument("--residual-tolerance", type=float, default=1e-6)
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
