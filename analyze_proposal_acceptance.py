"""Paired chemistry overhead analysis; success-only ratios never replace censored outcomes."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from compare_controllers import endpoint_score, score_result, study_cases
from molecular_problem import content_digest

ENDPOINTS = ("energy", "state")
CATEGORIES = ("paired_within_overhead", "paired_overhead_exceeded", "adaptive_only",
              "fixed_only", "neither")


def effective_analysis_policy(protocol: dict, primary_overhead_ratio: float | None = None) -> dict:
    policy = deepcopy(protocol["analysis_policy"])
    if primary_overhead_ratio is not None:
        if (isinstance(primary_overhead_ratio, bool)
                or not isinstance(primary_overhead_ratio, (int, float))
                or not math.isfinite(primary_overhead_ratio)
                or primary_overhead_ratio <= 0):
            raise ValueError("The primary overhead ratio must be positive and finite.")
        policy["primary_overhead_ratio"] = float(primary_overhead_ratio)
    primary = policy["primary_overhead_ratio"]
    secondary = policy["secondary_overhead_ratio"]
    if not 0 < primary < secondary:
        raise ValueError("Require primary_overhead_ratio < secondary_overhead_ratio.")
    return policy


def paired_outcome(adaptive: dict, fixed: dict, overhead_ratio: float) -> dict:
    if adaptive["hit"] and fixed["hit"]:
        ca, cf = adaptive["first_hit_linear_solves"], fixed["first_hit_linear_solves"]
        ratio = ca / cf if cf > 0 else 1.0 if ca == 0 else None
        within = ca <= overhead_ratio * cf
        return {"category": "paired_within_overhead" if within else "paired_overhead_exceeded",
                "cost_ratio": ratio}
    if adaptive["hit"]:
        return {"category": "adaptive_only", "cost_ratio": None}
    return {"category": "fixed_only" if fixed["hit"] else "neither", "cost_ratio": None}


def audit_record(record: dict, case: dict, protocol: dict, protocol_hash: str) -> None:
    if (record["case"] != case or record["case_sha256"] != content_digest(case)
            or record["problem_sha256"] != case["problem"]["sha256"]
            or record["protocol_sha256"] != protocol_hash):
        raise ValueError("Record case/protocol/input identity mismatch.")
    settings = {**protocol["shared"], **case["parameters"], "controller": case["controller"],
                "total_time": case["total_time"]}
    if any(record["config"].get(k) != v for k, v in settings.items()):
        raise ValueError("Record settings differ from the frozen case.")
    if record["config"]["units"]["imaginary_time"] != "1/Eh":
        raise ValueError("The chemistry factorial must use physical imaginary-time units.")
    trials, history, points = record["trials"], record["history"], record["trajectory_points"]
    if (len(history) != len(points) or len(history) != record["accepted_steps"] + 1
            or len(trials) != record["attempted_trials"]):
        raise ValueError("Record history/trial shape mismatch.")
    if record["attempted_sweeps"] != sum(len(t["evaluated_sweep_dts"]) for t in trials):
        raise ValueError("Incorrect evaluated sweep count.")
    if record["linear_solves"] != 14 * record["attempted_sweeps"]:
        raise ValueError("Unexpected full-domain H2 local-solve count.")
    if (record["linear_solves"] != sum(len(t["solves"]) for t in trials)
            or record["attempted_sweeps"] > protocol["shared"]["max_evaluated_sweeps"]
            or record["energy_evaluations"] != len(trials) + 1):
        raise ValueError("Record work budget/accounting mismatch.")
    if record["evaluated_blocks"] != sum(t["evaluated_blocks"] for t in trials):
        raise ValueError("Incorrect block work.")
    if record["accepted_steps"] != sum(t["accepted"] for t in trials):
        raise ValueError("Incorrect accepted steps.")
    for snapshot, point in zip(history, points):
        if snapshot["time"] != point["time"]:
            raise ValueError("Trajectory does not match accepted time grid.")
    for trial in trials:
        if not trial["accepted"]:
            continue
        bound = record["config"]["effective_fs_bound"]
        if bound is not None and trial["max_substep_fs_path_length"] > bound * (1 + 1e-12):
            raise ValueError("Accepted FS arc bound violation.")
        if case["controller"] != "fixed" and trial["energy_change"] > settings["energy_increase_tolerance"]:
            raise ValueError("Accepted adaptive energy safeguard violation.")
    for name in ENDPOINTS:
        if record["endpoints"][name] != endpoint_score(record, protocol["targets"], energy_only=name == "energy"):
            raise ValueError("Incorrect endpoint scoring.")
    if record["scores"] != score_result(record, protocol["targets"], case["task"]):
        raise ValueError("Incorrect state/trajectory scoring.")


def extract_row(record: dict) -> dict:
    row = {key: record[key] for key in ("case", "case_sha256", "status", "endpoints",
                                      "scores", "attempted_sweeps", "linear_solves")}
    row["windows"] = {}
    for endpoint in ENDPOINTS:
        hit = record["endpoints"][endpoint]["first_hit_index"]
        limit = record["history"][hit]["attempted_trials"] if hit is not None else len(record["trials"])
        trials = record["trials"][:limit]
        row["windows"][endpoint] = {
            "trials": len(trials),
            "unclipped_state_proposals": sum(
                t["proposal"]["source"] in ("coefficient", "fubini_study")
                and not t["proposal"]["constraints"] and not t["time_constraints"] for t in trials),
            "constraints": dict(Counter(c for t in trials for c in t["proposal"]["constraints"])),
            "rejections": dict(Counter(c for t in trials for c in t["rejection_reasons"])),
        }
    return row


def analyze_rows(rows: list[dict], protocol: dict, analysis_policy: dict | None = None) -> dict:
    baseline = {(r["case"]["problem"]["sha256"], r["case"]["parameters"]["initial_dt"]): r
                for r in rows if r["case"]["controller"] == "fixed"}
    groups = defaultdict(list)
    for row in rows:
        case, p = row["case"], row["case"]["parameters"]
        if case["controller"] in ("coefficient", "fubini_study"):
            groups[(case["problem"]["sha256"], case["controller"], p["target_rotation"],
                    p["acceptance_policy"], p["fs_acceptance_bound"])].append(row)
    result = []
    pair_rows = []
    policy = analysis_policy or effective_analysis_policy(protocol)
    thresholds = [policy["primary_overhead_ratio"], policy["secondary_overhead_ratio"]]
    for (problem, policy, target, acceptance, bound), group in groups.items():
        group.sort(key=lambda r: r["case"]["parameters"]["initial_dt"])
        if len(group) != len(protocol["initial_steps"]):
            raise ValueError("Incomplete hyperparameter row; do not report partial-region coverage.")
        for endpoint in ENDPOINTS:
            for threshold in thresholds:
                comparisons = []
                for row in group:
                    h = row["case"]["parameters"]["initial_dt"]
                    fixed = baseline[(problem, h)]
                    pair = {
                        "problem_sha256": problem, "policy": policy, "proposal_target": target,
                        "acceptance_policy": acceptance, "fs_acceptance_bound": bound,
                        "initial_dt": h, "endpoint": endpoint, "overhead_ratio": threshold,
                        "adaptive_cost": row["endpoints"][endpoint]["first_hit_linear_solves"],
                        "fixed_cost": fixed["endpoints"][endpoint]["first_hit_linear_solves"],
                        **paired_outcome(row["endpoints"][endpoint], fixed["endpoints"][endpoint], threshold),
                    }
                    comparisons.append(pair)
                    pair_rows.append(pair)
                counts = Counter(p["category"] for p in comparisons)
                ratios = [p["cost_ratio"] for p in comparisons if p["cost_ratio"] is not None]
                qualified = counts["paired_within_overhead"] + counts["adaptive_only"]
                result.append({
                    "problem_sha256": problem, "policy": policy, "proposal_target": target,
                    "acceptance_policy": acceptance, "fs_acceptance_bound": bound,
                    "endpoint": endpoint, "overhead_ratio": threshold,
                    "categories": {name: counts[name] for name in CATEGORIES},
                    "adaptive_successes": sum(r["endpoints"][endpoint]["hit"] for r in group),
                    "strict_ratio_coverage": counts["paired_within_overhead"],
                    "budget_relative_coverage": qualified,
                    "all_nine_budget_relative": qualified == len(protocol["initial_steps"]),
                    "at_least_eight_budget_relative": qualified >= 8,
                    "worst_measured_paired_ratio": max(ratios) if ratios else None,
                    "unclipped_state_proposals_through_hit": sum(
                        r["windows"][endpoint]["unclipped_state_proposals"] for r in group),
                    "pre_hit_rejections": dict(sum(
                        (Counter(r["windows"][endpoint]["rejections"]) for r in group), Counter())),
                })
    coverage = []
    for problem in protocol["problems"]:
        digest = problem["sha256"]
        for endpoint in ENDPOINTS:
            for threshold in thresholds:
                for policy in ("coefficient", "fubini_study"):
                    selected = [r for r in result if r["problem_sha256"] == digest
                                and r["endpoint"] == endpoint and r["overhead_ratio"] == threshold
                                and r["policy"] == policy]
                    coverage.append({
                        "problem": Path(problem["path"]).name, "policy": policy,
                        "endpoint": endpoint, "overhead_ratio": threshold,
                        "hyperparameter_rows": len(selected),
                        "all_nine_rows": sum(r["all_nine_budget_relative"] for r in selected),
                        "at_least_eight_rows": sum(r["at_least_eight_budget_relative"] for r in selected),
                    })
    return {
        "hyperparameter_rows": result, "paired_cases": pair_rows, "coverage": coverage,
        "interpretation": (
            "Budget-relative coverage counts measured ratios within threshold plus adaptive-only "
            "successes. It is NOT evidence of a finite ratio when the fixed baseline is censored. "
            "Strict ratio coverage counts only both-successful pairs. Neither-success cases never pass. "
            "Hyperparameters are fixed across nine initial steps within each reported row; no held-out claim."
        ),
    }


def analyze_study(
    protocol_path: Path,
    output: Path,
    *,
    primary_overhead_ratio: float | None = None,
) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["study_version"] != 3:
        raise ValueError("Expected a physical-time proposal/acceptance factorial.")
    analysis_policy = effective_analysis_policy(protocol, primary_overhead_ratio)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != content_digest(protocol) or manifest["protocol"] != protocol:
        raise ValueError("Protocol manifest mismatch.")
    cases = study_cases(protocol)
    if len(list(output.glob("*.json.gz"))) != len(cases):
        raise ValueError("The study is incomplete; no final conclusions can be generated.")
    source_root = Path(__file__).resolve().parent
    for name, digest in manifest["environment"]["sources"].items():
        raw = (source_root / name).read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        if digest not in {sha256(raw).hexdigest(), sha256(lf).hexdigest(),
                          sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"Source differs from the study manifest: {name}.")
    rows = []
    for index, case in enumerate(cases):
        path = output / f"{index:03d}_{content_digest(case)[:12]}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            record = json.load(handle)
        audit_record(record, case, protocol, manifest["protocol_sha256"])
        rows.append(extract_row(record))
    analysis = {
        "protocol_sha256": manifest["protocol_sha256"], "audited_cases": len(rows),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "analysis_policy": analysis_policy,
        "analysis_overrides": (
            {} if primary_overhead_ratio is None else {
                "primary_overhead_ratio": analysis_policy["primary_overhead_ratio"],
                "classification": "post_hoc_stricter_reanalysis",
            }
        ),
        **analyze_rows(rows, protocol, analysis_policy),
    }
    folder = output / "analysis"
    folder.mkdir(exist_ok=True)
    (folder / "paired_overheads.json").write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    lines = [
        "# Proposal/acceptance factorial: complete audited coverage", "",
        analysis["interpretation"], "",
        "| Molecule | Proposal | Endpoint | Allowed ratio | All 9 rows | At least 8 rows | Total rows |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in analysis["coverage"]:
        lines.append(f"| {r['problem']} | {r['policy']} | {r['endpoint']} | {r['overhead_ratio']} | "
                     f"{r['all_nine_rows']} | {r['at_least_eight_rows']} | {r['hyperparameter_rows']} |")
    (folder / "COVERAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audited all {len(rows)} cases; paired overhead analysis saved to {folder}", flush=True)
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("experiments") / "proposal_acceptance_h2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--primary-overhead-ratio", type=float,
        help="Post hoc primary ratio override; raw trajectories and frozen protocol remain unchanged.",
    )
    args = parser.parse_args()
    analyze_study(
        args.protocol, args.output,
        primary_overhead_ratio=args.primary_overhead_ratio,
    )
