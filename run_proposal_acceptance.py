"""Run/resume the overnight factorial, then audit and generate its complete-case analysis."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

from analyze_proposal_acceptance import analyze_study
from compare_controllers import run_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("experiments") / "proposal_acceptance_h2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--primary-overhead-ratio", type=float,
        help="Post hoc primary ratio override used only after the trajectories are complete.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    # Keep launcher metadata outside the study directory so its manifest remains authoritative.
    status_path = output.with_name(output.name + "_launch.json")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "state": "running",
        "protocol": str(args.protocol), "output": str(args.output), "workers": args.workers,
        "primary_overhead_ratio": args.primary_overhead_ratio,
        "completed_utc": None,
    }

    def save_status() -> None:
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        temporary.replace(status_path)

    save_status()
    try:
        run_study(args.protocol, output, workers=args.workers)
        status["state"] = "auditing"
        save_status()
        analysis = analyze_study(
            args.protocol, output,
            primary_overhead_ratio=args.primary_overhead_ratio,
        )
    except Exception as exc:
        status.update(state="failed", exception_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
        save_status()
        raise
    status.update(state="complete", audited_cases=analysis["audited_cases"],
                  completed_utc=datetime.now(timezone.utc).isoformat())
    save_status()


if __name__ == "__main__":
    main()
