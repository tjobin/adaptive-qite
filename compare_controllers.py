"""Run a frozen controller grid with equal work limits and retrospective accuracy scoring."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import time

from adaptive_qite import CONTROLLERS, run_adaptive_qite
from main import collect_trajectory
from molecular_problem import content_digest, load_molecular_problem
from development_problems import DevelopmentProblem, load_development_problem

SOURCE_FILES = (
    "adaptive_qite.py", "trajectory.py", "molecular_problem.py", "utils.py",
    "main.py", "compare_controllers.py", "development_problems.py",
)


def study_cases(protocol: dict) -> list[dict]:
    if protocol["study_version"] == 3:
        return proposal_acceptance_cases(protocol)
    if protocol["study_version"] == 2:
        return development_cases(protocol)
    if protocol["study_version"] != 1:
        raise ValueError("Unsupported controller-study version.")
    allowed_grid_keys = {
        "fixed": {"initial_dt"}, "backtracking": {"initial_dt"},
        "coefficient": {"initial_dt", "target_rotation"},
        "fubini_study": {"initial_dt", "target_rotation"},
        "step_doubling": {"initial_dt", "step_error_tolerance"},
    }
    cases = []
    for task, settings in protocol["tasks"].items():
        if task not in ("trajectory", "preparation"):
            raise ValueError(f"Unknown study task: {task!r}.")
        for problem in protocol["problems"]:
            for controller, grid in protocol["controllers"].items():
                if controller not in CONTROLLERS or set(grid) != allowed_grid_keys[controller]:
                    raise ValueError(f"Invalid parameter grid for {controller!r}.")
                if any(not values or len(values) != len(set(values)) for values in grid.values()):
                    raise ValueError("Grid dimensions must be nonempty and contain no duplicates.")
                for values in product(*grid.values()):
                    parameters = dict(zip(grid, values))
                    cases.append({
                        "task": task, "problem": problem, "controller": controller,
                        "parameters": parameters, "total_time": settings["total_time"],
                    })
    if not cases:
        raise ValueError("The protocol contains no cases.")
    return cases


def proposal_acceptance_cases(protocol: dict) -> list[dict]:
    """Physical-time molecular factorial; targets and arc rejection are independent."""
    if protocol["time_convention"] != "physical_inverse_hartree":
        raise ValueError("The chemistry factorial must declare physical inverse-Hartree time.")
    for name in ("initial_steps", "proposal_targets", "fs_acceptance_bounds"):
        values = protocol[name]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{name} must be nonempty and unique.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf")
               for v in values):
            raise ValueError(f"{name} must contain positive finite numbers.")
    shared = protocol["shared"]
    if any(not shared["min_dt"] <= h <= shared["max_dt"] for h in protocol["initial_steps"]):
        raise ValueError("Initial-step grid is outside the common step bounds.")
    cases = []
    for problem in protocol["problems"]:
        for controller in ("fixed", "backtracking", "growth"):
            for h in protocol["initial_steps"]:
                cases.append({
                    "task": "preparation", "problem": problem, "controller": controller,
                    "parameters": {"initial_dt": h, "acceptance_policy": "energy"},
                    "total_time": protocol["total_time"], "block": "baseline",
                })
        for controller in ("coefficient", "fubini_study"):
            for h, target, bound in product(protocol["initial_steps"], protocol["proposal_targets"],
                                            [None, *protocol["fs_acceptance_bounds"]]):
                cases.append({
                    "task": "preparation", "problem": problem, "controller": controller,
                    "parameters": {
                        "initial_dt": h, "target_rotation": target,
                        "acceptance_policy": "energy" if bound is None else "energy_and_fs",
                        "fs_acceptance_bound": bound,
                    },
                    "total_time": protocol["total_time"], "block": "proposal_acceptance",
                })
    if not cases or len({content_digest(c) for c in cases}) != len(cases):
        raise ValueError("Empty or duplicate factorial cases.")
    return cases


def development_cases(protocol: dict) -> list[dict]:
    allowed = {"initial_dt", "target_rotation", "step_error_tolerance", "max_dt",
               "growth_factor", "shrink_factor", "rejection_factor", "energy_backtracking"}
    cases = []
    for block in protocol["blocks"]:
        for problem in protocol["problems"]:
            for controller, grid in block["controllers"].items():
                if controller not in CONTROLLERS or set(grid) - allowed:
                    raise ValueError("Invalid development controller grid.")
                if any(not v or len(v) != len(set(v)) for v in grid.values()):
                    raise ValueError("Grid dimensions must be nonempty and unique.")
                settings_list = [dict(zip(grid, values)) for values in product(*grid.values())]
                if block.get("joint_settings"):
                    if grid:
                        raise ValueError("Use either a Cartesian grid or explicit joint settings.")
                    settings_list = block["joint_settings"]
                for settings in settings_list:
                    if set(settings) - allowed:
                        raise ValueError("Invalid joint settings.")
                    merged = {**protocol["shared"], **block.get("shared", {}), **settings}
                    initial = merged["min_dt"] if merged["initial_dt"] is None else merged["initial_dt"]
                    ceiling = math.inf if merged["max_dt"] is None else merged["max_dt"]
                    if not merged["min_dt"] <= initial <= ceiling:
                        raise ValueError("The protocol contains an invalid initial-step/cap combination.")
                    cases.append({
                        "task": block["task"], "problem": problem, "controller": controller,
                        "parameters": {**block.get("shared", {}), **settings},
                        "total_time": block["total_time"], "block": block["id"],
                    })
    if not cases or len({content_digest(case) for case in cases}) != len(cases):
        raise ValueError("Empty or duplicate development cases.")
    return cases


def meets_preparation_target(point: dict, targets: dict, *, energy_only: bool = False) -> bool:
    key = "energy_error" if "energy_error" in point else "energy_error_Eh"
    return (
        abs(point[key]) <= targets[key]
        and point["sector_leakage"] <= targets["sector_leakage"]
        and (energy_only or 1 - point["ground_space_population"] <= targets["ground_space_infidelity"])
    )


def score_result(data: dict, targets: dict, task: str) -> dict:
    points = data["trajectory_points"]
    history = data["history"]
    if len(points) != len(history) or not points:
        raise ValueError("Trajectory and accepted history must have matching nonempty lengths.")
    hits = [i for i, point in enumerate(points) if meets_preparation_target(point, targets)]
    energy_hits = [i for i, point in enumerate(points)
                   if meets_preparation_target(point, targets, energy_only=True)]
    first = hits[0] if hits else None
    last = points[-1]
    # A capped run at an earlier time is not a fixed-time trajectory result.
    completed = data["status"] == "total_time" and last["time"] == data["config"]["total_time"]
    trajectory_success = completed and last["qite_vs_exact_fs_distance"] <= targets["trajectory_fs_distance"]
    normalized = "energy_error" in last
    return {
        "status": data["status"],
        "reached_horizon": completed,
        "final_time": last["time"],
        "preparation_hit": bool(hits),
        "preparation_final_pass": meets_preparation_target(last, targets),
        "preparation_stays_passed_after_hit": (
            all(meets_preparation_target(p, targets) for p in points[first:]) if first is not None else None),
        "energy_only_hit": bool(energy_hits),
        "first_hit_index": first,
        "first_hit_time": history[first]["time"] if first is not None else None,
        "first_hit_linear_solves": history[first]["linear_solves"] if first is not None else None,
        "first_hit_evaluated_sweeps": history[first]["attempted_sweeps"] if first is not None else None,
        "first_hit_energy_evaluations": history[first]["attempted_trials"] + 1 if first is not None else None,
        "trajectory_pass": trajectory_success,
        "trajectory_error_at_horizon": last["qite_vs_exact_fs_distance"] if completed else None,
        "success": bool(hits) if task == "preparation" else trajectory_success,
        "comparison_cost": (
            history[first]["linear_solves"] if task == "preparation" and first is not None
            else data["linear_solves"] if task == "trajectory" and trajectory_success else None),
        ("final_energy_error" if normalized else "final_energy_error_Eh"): last[
            "energy_error" if normalized else "energy_error_Eh"],
        "final_ground_space_infidelity": 1 - last["ground_space_population"],
        "final_sector_leakage": last["sector_leakage"],
        ("final_residual_norm" if normalized else "final_residual_norm_Eh"): history[-1]["residual_norm"],
        "final_trajectory_error_at_actual_time": last["qite_vs_exact_fs_distance"],
    }


def endpoint_score(data: dict, targets: dict, *, energy_only: bool) -> dict:
    """First-hit resource counters for one declared accuracy endpoint, not controller stopping."""
    passing = [meets_preparation_target(p, targets, energy_only=energy_only)
               for p in data["trajectory_points"]]
    first = next((i for i, passed in enumerate(passing) if passed), None)
    point = data["history"][first] if first is not None else None
    return {
        "hit": first is not None, "first_hit_index": first,
        "first_hit_time": point["time"] if point is not None else None,
        "first_hit_linear_solves": point["linear_solves"] if point is not None else None,
        "first_hit_evaluated_sweeps": point["attempted_sweeps"] if point is not None else None,
        "first_hit_evaluated_blocks": point["evaluated_blocks"] if point is not None else None,
        "first_hit_accepted_blocks": point["accepted_blocks"] if point is not None else None,
        "first_hit_energy_evaluations": point["attempted_trials"] + 1 if point is not None else None,
        "final_pass": passing[-1],
        "stays_passed_after_hit": all(passing[first:]) if first is not None else None,
    }


def run_record(case: dict, protocol: dict, problem) -> dict:
    settings = {**protocol["shared"], **case["parameters"],
                "controller": case["controller"], "total_time": case["total_time"]}
    result = run_adaptive_qite(problem.hamiltonian, problem.initial_circuit, **settings)
    data = result.to_dict(include_spectra=False)
    targets = dict(protocol["targets"])
    if isinstance(problem, DevelopmentProblem):
        data["config"]["units"] = {
            "energy": "Lambda (normalized)", "imaginary_time": "s=Lambda*tau", "fs_distance": "rad",
        }
        if problem.model["kind"] == "normalized_molecule":
            targets["energy_error"] = protocol["molecular_energy_tolerance_Eh"] / problem.model["normalization_scale"]
        data["model"] = problem.model
        data["targets"] = targets
    data["trajectory_points"] = collect_trajectory(result, problem)
    data["problem_sha256"] = problem.digest
    data["reference_energy" if isinstance(problem, DevelopmentProblem) else "reference_energy_Eh"] = problem.reference.energy
    data["scores"] = score_result(data, targets, case["task"])
    if protocol["study_version"] == 3:
        data["endpoints"] = {
            "energy": endpoint_score(data, targets, energy_only=True),
            "state": endpoint_score(data, targets, energy_only=False),
        }
        data["model"] = problem.model
        data["targets"] = targets
    data["diagnostic_counts"] = {
        "rejections": dict(Counter(r for t in result.trials for r in t.rejection_reasons)),
        "proposal_constraints": dict(Counter(r for t in result.trials for r in t.proposal.constraints)),
        "time_constraints": dict(Counter(r for t in result.trials for r in t.time_constraints)),
        "proposal_sources": dict(Counter(t.proposal.source for t in result.trials)),
    }
    return data


def environment() -> dict:
    return {
        "python": platform.python_version(), "platform": platform.system(),
        "architecture": platform.machine(),
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "packages": {name: version(name) for name in ("numpy", "scipy", "qiskit", "qiskit-nature")},
        "sources": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in SOURCE_FILES},
    }


def summarize(records: list[dict]) -> dict:
    groups = {}
    for record in records:
        case = record["case"]
        key = (case["task"], case["problem"]["sha256"], case["controller"], case.get("block"))
        groups.setdefault(key, []).append(record)
    rows = []
    for (task, digest, controller, block), group in groups.items():
        costs = [r["scores"]["comparison_cost"] for r in group if r["scores"]["success"]]
        rows.append({
            "task": task, "problem_sha256": digest, "controller": controller,
            "settings": len(group), "successes": len(costs),
            "minimum_successful_cost": min(costs) if costs else None,
            "maximum_successful_cost": max(costs) if costs else None,
            "statuses": dict(Counter(r["status"] for r in group)),
            **({"block": block} if block is not None else {}),
        })
    return {"cases": len(records), "groups": rows,
            "interpretation": "Success counts are deterministic grid coverage, not probabilities. "
            "Minimum successful cost is hindsight tuning on the same cases, not out-of-sample evidence."}


def _slim_record(record: dict) -> dict:
    return {key: value for key, value in record.items()
            if key not in ("history", "trials", "trajectory_points")}


def _case_path(output: Path, index: int, case: dict) -> Path:
    return output / f"{index:03d}_{content_digest(case)[:12]}.json.gz"


def _execute_case(index: int, case: dict, protocol: dict, protocol_path: Path,
                  output: Path, protocol_hash: str) -> dict:
    path = protocol_path.parent / case["problem"]["path"]
    problem = (load_development_problem(path, case["problem"]["kind"])
               if protocol["study_version"] == 2 else load_molecular_problem(path))
    if problem.digest != case["problem"]["sha256"]:
        raise ValueError("Input changed during study execution.")
    record = run_record(case, protocol, problem)
    record.update({"case": case, "case_sha256": content_digest(case), "protocol_sha256": protocol_hash})
    destination = _case_path(output, index, case)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
    temporary.write_bytes(gzip.compress(payload, mtime=0))
    temporary.replace(destination)
    return _slim_record(record)


def _read_case(index: int, case: dict, protocol: dict, output: Path, protocol_hash: str) -> dict:
    path = _case_path(output, index, case)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        record = json.load(handle)
    if (record["case"] != case or record["protocol_sha256"] != protocol_hash
            or record["case_sha256"] != content_digest(case)):
        raise ValueError(f"Conflicting cached case: {path.name}.")
    targets = record.get("targets", protocol["targets"])
    if record["scores"] != score_result(record, targets, case["task"]):
        raise ValueError(f"Inconsistent cached scores: {path.name}.")
    if protocol["study_version"] == 3:
        expected = {"energy": endpoint_score(record, targets, energy_only=True),
                    "state": endpoint_score(record, targets, energy_only=False)}
        if record["endpoints"] != expected:
            raise ValueError(f"Inconsistent cached endpoint scores: {path.name}.")
    return _slim_record(record)


def run_study(protocol_path: Path, output: Path, *, workers: int = 1) -> dict:
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError("workers must be 1 or 2; larger shared-machine loads are not supported.")
    protocol_path, output = protocol_path.resolve(), output.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_hash = content_digest(protocol)
    cases = study_cases(protocol)
    problems = {}
    for spec in protocol["problems"]:
        path = protocol_path.parent / spec["path"]
        problem = (load_development_problem(path, spec["kind"]) if protocol["study_version"] == 2
                   else load_molecular_problem(path))
        if problem.digest != spec["sha256"]:
            raise ValueError("A protocol input digest does not match its frozen fixture.")
        problems[problem.digest] = problem
    metadata = {
        "protocol": protocol, "protocol_sha256": protocol_hash, "environment": environment(),
        "expected_cases": len(cases),
        "workers": workers,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Refusing to mix a different protocol, environment or source revision.")
    else:
        if any(output.iterdir()):
            raise ValueError("Study output directory is nonempty without a manifest.")
        manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    records = {}
    pending = []
    started = time.monotonic()

    def accept(index: int, record: dict) -> None:
        records[index] = record
        case = record["case"]
        print(f"{len(records)}/{len(cases)} case={index:04d} {case['task']} {case['controller']} "
              f"{case['parameters']} {Path(case['problem']['path']).name}: "
              f"{record['status']}, success={record['scores']['success']}, "
              f"cost={record['scores']['comparison_cost']}, sweeps={record['attempted_sweeps']}",
              flush=True)
        progress = {"completed": len(records), "expected": len(cases),
                    "elapsed_seconds_this_launch": time.monotonic() - started,
                    "protocol_sha256": protocol_hash, "complete": len(records) == len(cases)}
        temporary = output / "progress.json.tmp"
        temporary.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "progress.json")

    for index, case in enumerate(cases):
        if _case_path(output, index, case).exists():
            accept(index, _read_case(index, case, protocol, output, protocol_hash))
        else:
            pending.append((index, case))
    if workers == 1:
        for index, case in pending:
            accept(index, _execute_case(index, case, protocol, protocol_path, output, protocol_hash))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(_execute_case, index, case, protocol, protocol_path,
                                        output, protocol_hash): index for index, case in pending}
            try:
                for future in as_completed(futures):
                    accept(futures[future], future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    ordered = [records[index] for index in range(len(cases))]
    aggregate = summarize(ordered)
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    rows = [{
        "task": r["case"]["task"], "problem": Path(r["case"]["problem"]["path"]).name,
        **({"block": r["case"]["block"]} if "block" in r["case"] else {}),
        "controller": r["case"]["controller"],
        "parameters": json.dumps(r["case"]["parameters"], sort_keys=True),
        "case_sha256": r["case_sha256"], **r["scores"],
        **{key: r[key] for key in ("attempted_trials", "attempted_sweeps", "accepted_steps",
                                   "accepted_sweeps", "linear_solves", "energy_evaluations",
                                   "evaluated_blocks", "accepted_blocks", "step_error_evaluations")},
        **{f"{endpoint}_{key}": value for endpoint, score in r.get("endpoints", {}).items()
           for key, value in score.items()},
    } for r in ordered]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return aggregate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("experiments") / "h2_controller_grid.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    run_study(args.protocol, args.output, workers=args.workers)
