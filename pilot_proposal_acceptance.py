"""Time representative chemistry workloads; never select accuracy/overhead targets from outcomes."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import statistics
import time

from compare_controllers import environment, run_record
from molecular_problem import content_digest, load_molecular_problem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweeps", type=int, default=24)
    args = parser.parse_args()
    if args.sweeps < 1:
        parser.error("--sweeps must be positive.")
    root = Path(__file__).resolve().parent
    protocol = json.loads((root / "experiments" / "proposal_acceptance_h2.json").read_text())
    protocol["shared"]["max_evaluated_sweeps"] = args.sweeps
    protocol["shared"]["max_steps"] = args.sweeps
    problem_spec = protocol["problems"][1]
    problem = load_molecular_problem(root / "experiments" / problem_spec["path"])
    settings = [
        ("fixed", 0.0001, "energy", None),
        ("growth", 1.0, "energy", None),
        ("coefficient", 0.03, "energy", None),
        ("fubini_study", 0.03, "energy", None),
        ("coefficient", 0.03, "energy_and_fs", 0.01),
        ("fubini_study", 0.03, "energy_and_fs", 0.01),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Refusing to overwrite an existing pilot.")
    timings = []
    for index, (controller, initial, policy, bound) in enumerate(settings):
        case = {
            "task": "preparation", "total_time": 8, "problem": problem_spec,
            "controller": controller, "block": "runtime_pilot",
            "parameters": {"initial_dt": initial, "target_rotation": 0.03,
                           "acceptance_policy": policy, "fs_acceptance_bound": bound},
        }
        started = time.perf_counter()
        record = run_record(case, protocol, problem)
        elapsed = time.perf_counter() - started
        record["case"] = case
        raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode()
        (args.output / f"{index:02d}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        timing = {"case": case, "seconds": elapsed,
                  "evaluated_sweeps": record["attempted_sweeps"],
                  "seconds_per_evaluated_sweep": elapsed / record["attempted_sweeps"]}
        timings.append(timing)
        print(json.dumps(timing), flush=True)
    slowest = max(t["seconds_per_evaluated_sweep"] for t in timings)
    median = statistics.median(t["seconds_per_evaluated_sweep"] for t in timings)
    summary = {
        "purpose": "Runtime sizing only; not part of the factorial and not used to choose targets.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(), "timings": timings,
        "median_seconds_per_sweep": median, "slowest_seconds_per_sweep": slowest,
        "planned_main_cases": 1593, "planned_main_max_sweeps": 240,
        "two_worker_median_extrapolation_hours": 1593 * 240 * median / 7200,
        "two_worker_slowest_extrapolation_hours": 1593 * 240 * slowest / 7200,
        "caveat": "Extrapolation assumes concurrent throughput; not a runtime guarantee.",
        "pilot_protocol_sha256": content_digest(protocol),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("timings", "environment")}), flush=True)


if __name__ == "__main__":
    main()
