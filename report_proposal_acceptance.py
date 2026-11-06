"""Render complete factorial comparisons without selecting a new success threshold."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from analyze_proposal_acceptance import CATEGORIES, ENDPOINTS, extract_row, paired_outcome
from molecular_problem import content_digest


def cross_molecule_regions(analysis: dict, protocol: dict) -> list[dict]:
    grouped = defaultdict(list)
    for row in analysis["hyperparameter_rows"]:
        key = (row["policy"], row["proposal_target"], row["fs_acceptance_bound"],
               row["endpoint"], row["overhead_ratio"])
        grouped[key].append(row)
    expected = len(protocol["problems"])
    result = []
    for (policy, target, bound, endpoint, threshold), rows in grouped.items():
        if len(rows) != expected or len({r["problem_sha256"] for r in rows}) != expected:
            raise ValueError("Incomplete cross-molecule parameter configuration.")
        result.append({
            "policy": policy, "proposal_target": target, "fs_acceptance_bound": bound,
            "endpoint": endpoint, "overhead_ratio": threshold,
            "molecules": expected,
            "all_molecules_all_nine": all(r["all_nine_budget_relative"] for r in rows),
            "all_molecules_at_least_eight": all(r["at_least_eight_budget_relative"] for r in rows),
            "worst_molecule_coverage": min(r["budget_relative_coverage"] for r in rows),
            "strict_measured_pairs": sum(r["strict_ratio_coverage"] for r in rows),
            "adaptive_only_pairs": sum(r["categories"]["adaptive_only"] for r in rows),
            "unresolved_pairs": sum(r["categories"]["neither"] for r in rows),
        })
    return result


def compare_endpoints(left: dict, right: dict) -> dict:
    """Compare two fully specified policies, preserving both-failure outcomes."""
    if left["hit"] and right["hit"]:
        a, b = left["first_hit_linear_solves"], right["first_hit_linear_solves"]
        return {"outcome": "left_cheaper" if a < b else "right_cheaper" if a > b else "equal",
                "ratio_left_over_right": a / b if b > 0 else None}
    return {"outcome": "left_only" if left["hit"] else "right_only" if right["hit"] else "neither",
            "ratio_left_over_right": None}


def paired_effects(rows: list[dict], protocol: dict) -> list[dict]:
    """Proposal contrast holds acceptance fixed; acceptance contrast holds proposal fixed."""
    index = {}
    for row in rows:
        case, p = row["case"], row["case"]["parameters"]
        if case["controller"] not in ("coefficient", "fubini_study"):
            continue
        key = (case["problem"]["sha256"], case["controller"], p["initial_dt"],
               p["target_rotation"], p["fs_acceptance_bound"])
        if key in index:
            raise ValueError("Duplicate policy/setting record.")
        index[key] = row
    result = []
    for spec in protocol["problems"]:
        digest = spec["sha256"]
        for endpoint in ENDPOINTS:
            for bound in [None, *protocol["fs_acceptance_bounds"]]:
                pairs = [
                    compare_endpoints(
                        index[(digest, "coefficient", h, target, bound)]["endpoints"][endpoint],
                        index[(digest, "fubini_study", h, target, bound)]["endpoints"][endpoint])
                    for h in protocol["initial_steps"] for target in protocol["proposal_targets"]
                ]
                ratios = [p["ratio_left_over_right"] for p in pairs if p["ratio_left_over_right"] is not None]
                result.append({
                    "contrast": "proposal", "left": "coefficient", "right": "fubini_study",
                    "problem_sha256": digest, "endpoint": endpoint, "fs_acceptance_bound": bound,
                    "pairs": len(pairs), "outcomes": dict(Counter(p["outcome"] for p in pairs)),
                    "median_ratio_both_hit": float(np.median(ratios)) if ratios else None,
                    "minimum_ratio_both_hit": min(ratios) if ratios else None,
                    "maximum_ratio_both_hit": max(ratios) if ratios else None,
                })
            for policy in ("coefficient", "fubini_study"):
                for bound in protocol["fs_acceptance_bounds"]:
                    pairs = [
                        compare_endpoints(
                            index[(digest, policy, h, target, None)]["endpoints"][endpoint],
                            index[(digest, policy, h, target, bound)]["endpoints"][endpoint])
                        for h in protocol["initial_steps"] for target in protocol["proposal_targets"]
                    ]
                    ratios = [p["ratio_left_over_right"] for p in pairs if p["ratio_left_over_right"] is not None]
                    result.append({
                        "contrast": "acceptance", "left": "energy_only", "right": "energy_and_fs",
                        "policy": policy, "problem_sha256": digest, "endpoint": endpoint,
                        "fs_acceptance_bound": bound, "pairs": len(pairs),
                        "outcomes": dict(Counter(p["outcome"] for p in pairs)),
                        "median_ratio_both_hit": float(np.median(ratios)) if ratios else None,
                    })
    return result


def baseline_table(rows: list[dict], protocol: dict) -> list[dict]:
    result = []
    for spec in protocol["problems"]:
        for policy in ("fixed", "backtracking", "growth"):
            selected = [r for r in rows if r["case"]["problem"]["sha256"] == spec["sha256"]
                        and r["case"]["controller"] == policy]
            if len(selected) != len(protocol["initial_steps"]):
                raise ValueError("Incomplete baseline grid.")
            for endpoint in ENDPOINTS:
                successful = [r for r in selected if r["endpoints"][endpoint]["hit"]]
                costs = [r["endpoints"][endpoint]["first_hit_linear_solves"] for r in successful]
                result.append({
                    "problem": Path(spec["path"]).name, "policy": policy, "endpoint": endpoint,
                    "successes": len(successful), "settings": len(selected),
                    "minimum_successful_solves": min(costs) if costs else None,
                    "maximum_successful_solves": max(costs) if costs else None,
                    "failed_initial_steps": [r["case"]["parameters"]["initial_dt"] for r in selected
                                             if not r["endpoints"][endpoint]["hit"]],
                })
    return result


def growth_contrasts(rows: list[dict], protocol: dict) -> list[dict]:
    """Check whether an apparent robust region merely reproduces the growth baseline."""
    growth = {
        (r["case"]["problem"]["sha256"], r["case"]["parameters"]["initial_dt"]): r
        for r in rows if r["case"]["controller"] == "growth"
    }
    groups = defaultdict(list)
    for row in rows:
        c, p = row["case"], row["case"]["parameters"]
        if c["controller"] in ("coefficient", "fubini_study"):
            groups[(c["controller"], p["target_rotation"], p["fs_acceptance_bound"])].append(row)
    summaries = []
    for (policy, target, bound), group in groups.items():
        if len(group) != len(protocol["problems"]) * len(protocol["initial_steps"]):
            raise ValueError("Incomplete adaptive-versus-growth comparison.")
        for endpoint in ENDPOINTS:
            comparisons = []
            same = 0
            for row in group:
                c, p = row["case"], row["case"]["parameters"]
                comparator = growth[(c["problem"]["sha256"], p["initial_dt"])]
                comparisons.append(compare_endpoints(row["endpoints"][endpoint], comparator["endpoints"][endpoint]))
                if row["endpoints"][endpoint]["hit"] and comparator["endpoints"][endpoint]["hit"]:
                    left = row["pre_hit_schedules"][endpoint]
                    right = comparator["pre_hit_schedules"][endpoint]
                    same += (len(left) == len(right)
                             and all(a[1:] == b[1:] and np.isclose(a[0], b[0], rtol=1e-11, atol=1e-14)
                                     for a, b in zip(left, right)))
            summaries.append({
                "policy": policy, "proposal_target": target, "fs_acceptance_bound": bound,
                "endpoint": endpoint, "pairs": len(group),
                "outcomes_vs_growth": dict(Counter(c["outcome"] for c in comparisons)),
                "same_pre_hit_schedule": same,
                "pre_hit_unclipped_state_proposals": sum(
                    r["windows"][endpoint]["unclipped_state_proposals"] for r in group),
                "pre_hit_rejections": dict(sum(
                    (Counter(r["windows"][endpoint]["rejections"]) for r in group), Counter())),
            })
    return summaries


def save_svg(fig, path: Path) -> None:
    fig.savefig(path)
    text = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n",
                    encoding="utf-8", newline="\n")
    plt.close(fig)


def recategorize_pairs(paired_cases: list[dict], ratio: float) -> list[dict]:
    """Re-score stored paired costs at a new allowed ratio; endpoints and costs are unchanged."""
    source = paired_cases[0]["overhead_ratio"]
    result = []
    for pair in paired_cases:
        if pair["overhead_ratio"] != source:
            continue
        adaptive = {"hit": pair["adaptive_cost"] is not None,
                    "first_hit_linear_solves": pair["adaptive_cost"]}
        fixed = {"hit": pair["fixed_cost"] is not None, "first_hit_linear_solves": pair["fixed_cost"]}
        if paired_outcome(adaptive, fixed, source)["category"] != pair["category"]:
            raise ValueError("Stored paired costs do not reproduce the stored categories.")
        result.append({**pair, "overhead_ratio": ratio, **paired_outcome(adaptive, fixed, ratio)})
    return result


def render_maps(analysis: dict, protocol: dict, folder: Path,
                thresholds: list[float] | None = None, post_hoc: bool = False) -> None:
    category_labels = [
        "Both hit: within overhead", "Both hit: overhead exceeded",
        "Adaptive only: ratio unknown", "Fixed only", "Neither: unresolved",
    ]
    colors = ["#2a9d8f", "#e9c46a", "#457b9d", "#e76f51", "#dddddd"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 5.5), cmap.N)
    targets = protocol["proposal_targets"]
    bounds = [None, *protocol["fs_acceptance_bounds"]]
    columns = protocol["initial_steps"]
    settings = [(bound, target) for bound in bounds for target in targets]
    if thresholds is None:
        thresholds = [protocol["analysis_policy"]["primary_overhead_ratio"],
                      protocol["analysis_policy"]["secondary_overhead_ratio"]]
    for endpoint in ENDPOINTS:
        for threshold in thresholds:
            fig, axes = plt.subplots(2, len(protocol["problems"]), figsize=(16, 13))
            for i, policy in enumerate(("coefficient", "fubini_study")):
                for j, spec in enumerate(protocol["problems"]):
                    ax = axes[i, j]
                    pairs = [r for r in analysis["paired_cases"] if r["problem_sha256"] == spec["sha256"]
                             and r["policy"] == policy and r["endpoint"] == endpoint
                             and r["overhead_ratio"] == threshold]
                    cells = np.full((len(settings), len(columns)), -1)
                    for pair in pairs:
                        y = settings.index((pair["fs_acceptance_bound"], pair["proposal_target"]))
                        x = columns.index(pair["initial_dt"])
                        cells[y, x] = CATEGORIES.index(pair["category"])
                    if np.any(cells < 0):
                        raise ValueError("Incomplete comparison grid; cannot draw a final map.")
                    ax.imshow(cells, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
                    ax.set_xticks(range(len(columns)), [f"{h:.1g}" for h in columns], rotation=55)
                    ax.set_yticks(range(len(settings)), [
                        f"{'off' if b is None else f'{b:g}'} / {t:g}" for b, t in settings], fontsize=7)
                    for y in range(len(targets), len(settings), len(targets)):
                        ax.axhline(y - 0.5, color="black", linewidth=1)
                    ax.set_title(f"{Path(spec['path']).stem}\n{policy}")
                    ax.set_xlabel("Initial physical step [1/Eh]")
                    ax.set_ylabel("Acceptance arc bound / proposal target")
            qualifier = " (post hoc, not preregistered)" if post_hoc else ""
            fig.suptitle(f"{endpoint.capitalize()} endpoint: matched fixed-step comparisons at ratio "
                         f"{threshold:g}{qualifier}\n"
                         "Blue is budget coverage only, not a measured speedup; gray is unresolved")
            fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, category_labels)],
                       loc="lower center", ncol=3)
            fig.tight_layout(rect=(0, 0.06, 1, 0.94))
            save_svg(fig, folder / f"{endpoint}_overhead_{threshold:g}.svg")


def write_report(protocol_path: Path, output: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    analysis_path = output / "analysis" / "paired_overheads.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if analysis["protocol_sha256"] != content_digest(protocol):
        raise ValueError("Final analysis does not match the protocol.")
    rows = []
    from compare_controllers import study_cases
    cases = study_cases(protocol)
    if analysis["audited_cases"] != len(cases) or len(list(output.glob("*.json.gz"))) != len(cases):
        raise ValueError("Cannot report an incomplete study.")
    for i, case in enumerate(cases):
        with gzip.open(output / f"{i:03d}_{content_digest(case)[:12]}.json.gz", "rt", encoding="utf-8") as handle:
            record = json.load(handle)
        row = extract_row(record)
        row["pre_hit_schedules"] = {}
        for endpoint in ENDPOINTS:
            hit = record["endpoints"][endpoint]["first_hit_index"]
            limit = record["history"][hit]["attempted_trials"] if hit is not None else len(record["trials"])
            row["pre_hit_schedules"][endpoint] = [
                (t["dt"], t["accepted"], t["reason"]) for t in record["trials"][:limit]]
        rows.append(row)
    result = {
        "protocol_sha256": content_digest(protocol),
        "postprocessing_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cross_molecule_regions": cross_molecule_regions(analysis, protocol),
        "paired_effects": paired_effects(rows, protocol),
        "baselines": baseline_table(rows, protocol),
        "growth_contrasts": growth_contrasts(rows, protocol),
        "note": "Contrasts hold recorded settings fixed; no new tuning or significance thresholds. "
                "Conditional cost ratios exclude one/both-failure pairs, which are separately counted.",
    }
    folder = output / "analysis"
    (folder / "mechanism_contrasts.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    with (folder / "paired_cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(analysis["paired_cases"][0]))
        writer.writeheader()
        writer.writerows(analysis["paired_cases"])
    render_maps(analysis, protocol, folder)
    lines = ["# Independent proposal/acceptance: comparative results", "",
             "Ratios are measured only where both policies reach the same endpoint. "
             "Adaptive-only success is budget-relative coverage, not a finite ratio.", "",
             "## Baselines", "",
             "| Molecule | Policy | Endpoint | Successes / settings | Successful solve range |",
             "|---|---|---|---:|---|"]
    for r in result["baselines"]:
        lines.append(f"| {r['problem']} | {r['policy']} | {r['endpoint']} | "
                     f"{r['successes']}/{r['settings']} | "
                     f"{r['minimum_successful_solves']} - {r['maximum_successful_solves']} |")
    lines += ["", "## Same configuration across all molecules", "",
              "| Proposal | Endpoint | Ratio | Configs meeting all 9 at every molecule | At least 8 |",
              "|---|---|---:|---:|---:|"]
    for policy in ("coefficient", "fubini_study"):
        for endpoint in ENDPOINTS:
            for ratio in (1.25, 1.5):
                group = [r for r in result["cross_molecule_regions"] if r["policy"] == policy
                         and r["endpoint"] == endpoint and r["overhead_ratio"] == ratio]
                lines.append(f"| {policy} | {endpoint} | {ratio} | "
                             f"{sum(r['all_molecules_all_nine'] for r in group)}/{len(group)} | "
                             f"{sum(r['all_molecules_at_least_eight'] for r in group)}/{len(group)} |")
    lines += ["", "These counts use budget-relative coverage, which includes adaptive-only successes. "
              "Consult the strict measured-pair and unresolved counts in the JSON before making "
              "an overhead claim. All configurations are development data, not held-out validation."]
    lines += ["", "## Identical pre-target behavior to growth-only", "",
              "The following rows reproduce the growth-only pre-hit trial schedules on all "
              "27 molecule/initial-step pairs. Their broad successful region is not evidence "
              "that the state-dependent proposal is doing useful work before target attainment.", "",
              "| Proposal | Proposal target | Acceptance bound | Endpoint | Equal schedules / pairs | Unclipped state proposals |",
              "|---|---:|---|---|---:|---:|"]
    for row in result["growth_contrasts"]:
        if row["same_pre_hit_schedule"] == row["pairs"]:
            lines.append(f"| {row['policy']} | {row['proposal_target']} | "
                         f"{row['fs_acceptance_bound']} | {row['endpoint']} | "
                         f"{row['same_pre_hit_schedule']}/{row['pairs']} | "
                         f"{row['pre_hit_unclipped_state_proposals']} |")
    (folder / "COMPARISONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rendered complete comparison tables and four category maps in {folder}")
    return result


def render_post_hoc_maps(protocol_path: Path, output: Path, ratios: list[float]) -> None:
    """Draw extra-ratio maps from stored paired costs without rewriting the frozen analysis."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    analysis = json.loads((output / "analysis" / "paired_overheads.json").read_text(encoding="utf-8"))
    if analysis["protocol_sha256"] != content_digest(protocol):
        raise ValueError("Final analysis does not match the protocol.")
    for ratio in ratios:
        if not np.isfinite(ratio) or ratio < 1:
            raise ValueError("Overhead ratios must be finite and at least one.")
        pairs = recategorize_pairs(analysis["paired_cases"], ratio)
        render_maps({"paired_cases": pairs}, protocol, output / "analysis", [ratio], post_hoc=True)
        print(f"Rendered post hoc ratio {ratio:g} maps in {output / 'analysis'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("experiments") / "proposal_acceptance_h2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--post-hoc-ratios", type=float, nargs="+",
                        help="Only render extra category maps at these allowed cost ratios.")
    args = parser.parse_args()
    if args.post_hoc_ratios:
        render_post_hoc_maps(args.protocol, args.output, args.post_hoc_ratios)
    else:
        write_report(args.protocol, args.output)
