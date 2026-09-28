"""Audit and summarize the frozen development studies, retaining censored failures."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from compare_controllers import study_cases, score_result
from molecular_problem import content_digest
from trajectory import projective_distance

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "experiments" / "development"
POLICIES = ("fixed", "backtracking", "growth", "coefficient", "fubini_study", "step_doubling")


def read_study(name: str, directory: str) -> list[dict]:
    protocol = json.loads((DEV / f"{name}.json").read_text(encoding="utf-8"))
    output = DEV / "results" / directory
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != content_digest(protocol):
        raise ValueError("Protocol/manifest mismatch.")
    with ZipFile(ROOT / "experiments" / "sources" / "development_v1.zip") as archive:
        for source_name, expected in manifest["environment"]["sources"].items():
            raw = archive.read(source_name)
            lf = raw.replace(b"\r\n", b"\n")
            candidates = {sha256(raw).hexdigest(), sha256(lf).hexdigest(),
                          sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
            if expected not in candidates:
                raise ValueError(f"Historical source archive mismatch: {source_name}.")
    cases = study_cases(protocol)
    if len(list(output.glob("*.json.gz"))) != len(cases):
        raise ValueError(f"Incomplete {name} study.")
    rows = []
    for i, case in enumerate(cases):
        digest = content_digest(case)
        with gzip.open(output / f"{i:03d}_{digest[:12]}.json.gz", "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        if (data["case"] != case or data["case_sha256"] != digest
                or data["protocol_sha256"] != manifest["protocol_sha256"]):
            raise ValueError(f"Inconsistent case identity in {name}.")
        if data["scores"] != score_result(data, data["targets"], case["task"]):
            raise ValueError(f"Inconsistent score in {name}.")
        if data["attempted_sweeps"] != sum(len(t["evaluated_sweep_dts"]) for t in data["trials"]):
            raise ValueError("Incorrect evaluated work.")
        if data["attempted_sweeps"] > protocol["shared"]["max_evaluated_sweeps"]:
            raise ValueError("Work budget exceeded.")
        if data["energy_evaluations"] != data["attempted_trials"] + 1:
            raise ValueError("Incorrect energy-evaluation count.")
        if data["linear_solves"] != sum(len(t["solves"]) for t in data["trials"]):
            raise ValueError("Incorrect local-solve count.")
        if data["accepted_steps"] != sum(t["accepted"] for t in data["trials"]):
            raise ValueError("Incorrect accepted-step count.")
        if len(data["trajectory_points"]) != len(data["history"]):
            raise ValueError("Mismatched trajectory/history lengths.")
        if any(point["time"] != snapshot["time"]
               for point, snapshot in zip(data["trajectory_points"], data["history"])):
            raise ValueError("Mismatched trajectory/history times.")
        for trial in data["trials"]:
            if trial["accepted"]:
                if case["controller"] == "fubini_study" and (
                    trial["max_substep_fs_path_length"] > data["config"]["target_rotation"] * (1 + 1e-12)
                ):
                    raise ValueError("Accepted geometric budget violation.")
                if case["controller"] == "step_doubling" and (
                    trial["step_error_estimate"] > data["config"]["step_error_tolerance"]
                ):
                    raise ValueError("Accepted error-budget violation.")
        row = {
            "problem": Path(case["problem"]["path"]).stem,
            "policy": case["controller"], "block": case["block"],
            "parameters": case["parameters"], "scores": data["scores"],
            "config": data["config"], "model": data["model"],
            "attempted_sweeps": data["attempted_sweeps"],
            "linear_solves": data["linear_solves"],
            "diagnostic_counts": data["diagnostic_counts"],
        }
        hit_index = data["scores"]["first_hit_index"]
        window_end = (data["history"][hit_index]["attempted_trials"]
                      if hit_index is not None else len(data["trials"]))
        window = data["trials"][:window_end]
        row["preparation_window"] = {
            "trials": window_end,
            "rejections": dict(Counter(r for t in window for r in t["rejection_reasons"])),
            "proposal_constraints": dict(Counter(r for t in window for r in t["proposal"]["constraints"])),
            "unclipped_state_based_proposals": sum(
                t["proposal"]["source"] in ("coefficient", "fubini_study")
                and not t["proposal"]["constraints"] and not t["time_constraints"]
                and t["proposal"]["unconstrained_dt"] is not None for t in window),
        }
        if name == "mechanisms":
            row["state"] = np.array(data["final_state_real"]) + 1j * np.array(data["final_state_imag"])
            row["schedule"] = [(t["dt"], t["accepted"], t["reason"]) for t in data["trials"]]
        rows.append(row)
    return rows


def finite_summary(rows: list[dict]) -> dict:
    costs = [r["scores"]["first_hit_evaluated_sweeps"] for r in rows if r["scores"]["preparation_hit"]]
    return {
        "cases": len(rows), "successes": len(costs), "failures": len(rows) - len(costs),
        "minimum_success_cost_sweeps": min(costs) if costs else None,
        "median_success_cost_sweeps": float(np.median(costs)) if costs else None,
        "maximum_success_cost_sweeps": max(costs) if costs else None,
        "budget_coverage": {str(b): sum(c <= b for c in costs) for b in (15, 30, 60, 120)},
        "statuses": dict(Counter(r["scores"]["status"] for r in rows)),
        "preparation_window_constraints": dict(sum(
            (Counter(r.get("preparation_window", {}).get("proposal_constraints", {})) for r in rows),
            Counter())),
        "preparation_window_rejections": dict(sum(
            (Counter(r.get("preparation_window", {}).get("rejections", {})) for r in rows), Counter())),
        "unclipped_state_based_proposals": sum(
            r.get("preparation_window", {}).get("unclipped_state_based_proposals", 0) for r in rows),
    }


def contiguous_intervals(values: list[float], useful: list[bool]) -> list[dict]:
    regions = []
    start = None
    for i, passed in enumerate([*useful, False]):
        if passed and start is None:
            start = i
        if not passed and start is not None:
            regions.append({"lower": values[start], "upper": values[i - 1],
                            "multiplicative_span": values[i - 1] / values[start],
                            "sampled_points": i - start})
            start = None
    return regions


def summarize_initial(rows: list[dict]) -> dict:
    per_problem = []
    for problem in sorted({r["problem"] for r in rows}):
        for policy in POLICIES:
            subset = sorted((r for r in rows if r["problem"] == problem and r["policy"] == policy),
                            key=lambda r: r["parameters"]["initial_dt"])
            values = [r["parameters"]["initial_dt"] for r in subset]
            per_problem.append({
                "problem": problem, "policy": policy, **finite_summary(subset),
                "successful_initial_intervals": contiguous_intervals(
                    values, [r["scores"]["preparation_hit"] for r in subset]),
            })
    return {"per_problem": per_problem,
            "per_policy": {policy: finite_summary([r for r in rows if r["policy"] == policy])
                           for policy in POLICIES}}


def summarize_maps(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["block"], row["policy"])].append(row)
    blocks = []
    target_regions = []
    for (block, policy), group in groups.items():
        blocks.append({"block": block, "policy": policy, **finite_summary(group)})
        if block == "target_initial":
            targets = sorted({r["parameters"]["target_rotation"] for r in group})
            for problem in sorted({r["problem"] for r in group}):
                subset = [r for r in group if r["problem"] == problem]
                baseline = {}
                for row in subset:
                    initial = row["parameters"]["initial_dt"]
                    cost = row["scores"]["first_hit_evaluated_sweeps"]
                    if cost is not None:
                        baseline[initial] = min(baseline.get(initial, float("inf")), cost)
                target_rows = []
                for target in targets:
                    cells = [r for r in subset if r["parameters"]["target_rotation"] == target]
                    near_best = sum(
                        r["scores"]["preparation_hit"]
                        and r["scores"]["first_hit_evaluated_sweeps"] <= 2 * baseline[r["parameters"]["initial_dt"]]
                        for r in cells
                    )
                    target_rows.append({"target": target, "near_best_cells": near_best,
                                        "cells": len(cells), "useful": near_best / len(cells) >= 0.8})
                target_regions.append({
                    "problem": problem, "policy": policy, "target_cells": target_rows,
                    "useful_intervals": contiguous_intervals(targets, [t["useful"] for t in target_rows]),
                })
    joint = []
    for policy in ("coefficient", "fubini_study"):
        group = [r for r in rows if r["block"] == "joint_perturbations" and r["policy"] == policy]
        vectors = defaultdict(list)
        baseline = {}
        for row in group:
            vectors[content_digest(row["parameters"])].append(row)
            cost = row["scores"]["first_hit_evaluated_sweeps"]
            if cost is not None:
                baseline[row["problem"]] = min(baseline.get(row["problem"], float("inf")), cost)
        entries = []
        for vector in vectors.values():
            near_best = sum(
                r["scores"]["preparation_hit"] and
                r["scores"]["first_hit_evaluated_sweeps"] <= 2 * baseline[r["problem"]]
                for r in vector
            )
            entries.append({"parameters": vector[0]["parameters"],
                            "successful_problems": sum(r["scores"]["preparation_hit"] for r in vector),
                            "near_best_problems": near_best, "problems": len(vector),
                            "useful": near_best / len(vector) >= 0.8})
        joint.append({"policy": policy, "vectors": entries,
                      "useful_vectors": sum(v["useful"] for v in entries)})
    return {"blocks": blocks, "target_regions": target_regions, "joint_regions": joint,
            "interpretation": "Useful means at least 80% success within 2x best observed paired "
            "development cost. In a three-cell group this requires all three. "
            "Intervals connect sampled log-grid points only; interiors are untested. "
            "No best comparator is defined when every paired setting fails; those cells fail."}


def summarize_mechanisms(rows: list[dict]) -> dict:
    index = {(r["problem"], r["policy"], r["parameters"]["initial_dt"]): r for r in rows}
    pairs = []
    for anchor in ("tilted_one", "ising_two"):
        for policy in POLICIES:
            for initial in (0.03, 2.0):
                base = index[(anchor + "_base", policy, initial)]
                for transform in ("shift", "scale", "reverse", "spectator"):
                    altered = index[(anchor + "_" + transform, policy, initial)]
                    equal_time = abs(base["scores"]["final_time"] - altered["scores"]["final_time"]) <= 1e-12
                    other = altered["state"]
                    spectator_leakage = None
                    if transform == "spectator":
                        dimension = len(base["state"])
                        spectator_leakage = float(np.linalg.norm(other[dimension:]) ** 2)
                        other = other[:dimension]
                    same_schedule = (
                        len(base["schedule"]) == len(altered["schedule"])
                        and all(a[1:] == b[1:] and np.isclose(a[0], b[0], atol=1e-12, rtol=1e-10)
                                for a, b in zip(base["schedule"], altered["schedule"]))
                    )
                    pairs.append({
                        "anchor": anchor, "policy": policy, "initial_dt": initial,
                        "transformation": transform, "same_schedule": same_schedule,
                        "same_final_time": equal_time,
                        "final_distance": projective_distance(base["state"], other) if equal_time else None,
                        "spectator_leakage": spectator_leakage,
                    })
    return {"pairs": pairs,
            "stationarity_controls": [{
                "problem": r["problem"], "policy": r["policy"], "initial_dt": r["parameters"]["initial_dt"],
                "status": r["scores"]["status"], "preparation_hit": r["scores"]["preparation_hit"],
                "evaluated_sweeps": r["attempted_sweeps"],
            } for r in rows if r["problem"] in ("zero_overlap", "already_ground")]}


def plot_initial(rows: list[dict], output: Path) -> None:
    problems = sorted({r["problem"] for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    colors = plt.get_cmap("tab10").colors
    for ax, problem in zip(axes.flat, problems):
        for policy, color in zip(POLICIES, colors):
            group = sorted((r for r in rows if r["problem"] == problem and r["policy"] == policy),
                           key=lambda r: r["parameters"]["initial_dt"])
            xs = [r["parameters"]["initial_dt"] for r in group]
            ys = [r["scores"]["first_hit_evaluated_sweeps"]
                  if r["scores"]["preparation_hit"] else np.nan for r in group]
            ax.plot(xs, ys, marker="o", markersize=3, color=color, label=policy)
            failures = [r["parameters"]["initial_dt"] for r in group if not r["scores"]["preparation_hit"]]
            ax.scatter(failures, [145 + 9 * POLICIES.index(policy)] * len(failures),
                       marker="x", color=color, s=15)
        ax.axhline(120, color="gray", linestyle="--", linewidth=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(problem)
        ax.set_xlabel("Initial step in s = Lambda tau")
        ax.set_ylabel("Evaluated sweeps to first joint-target hit")
        ax.grid(alpha=0.2)
    fig.suptitle("Matched development scans; crosses above 120 denote failures, not measured costs")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(output / "matched_initial_steps.svg")
    plt.close(fig)


def plot_target_maps(rows: list[dict], output: Path) -> None:
    subset = [r for r in rows if r["block"] == "target_initial"]
    problems = sorted({r["problem"] for r in subset})
    fig, axes = plt.subplots(len(problems), 2, figsize=(9, 10), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    for i, problem in enumerate(problems):
        for j, policy in enumerate(("coefficient", "fubini_study")):
            ax = axes[i, j]
            cells = [r for r in subset if r["problem"] == problem and r["policy"] == policy]
            xs = sorted({r["parameters"]["initial_dt"] for r in cells})
            ys = sorted({r["parameters"]["target_rotation"] for r in cells})
            values = np.full((len(ys), len(xs)), np.nan)
            for r in cells:
                if r["scores"]["preparation_hit"]:
                    values[ys.index(r["parameters"]["target_rotation"]),
                           xs.index(r["parameters"]["initial_dt"])] = r["scores"]["first_hit_evaluated_sweeps"]
            image = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap, norm=LogNorm(1, 120))
            for y in range(len(ys)):
                for x in range(len(xs)):
                    v = values[y, x]
                    ax.text(x, y, "fail" if np.isnan(v) else str(int(v)), ha="center", va="center",
                            fontsize=8, color="black" if np.isnan(v) or v > 30 else "white")
            ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
            ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
            ax.set_xlabel("Initial normalized step")
            ax.set_ylabel("Coefficient scale / FS arc budget")
            ax.set_title(f"{problem}: {policy}")
    fig.colorbar(image, ax=axes, label="Evaluated sweeps to joint-target hit")
    fig.suptitle("Development target/initial-step maps; gray cells fail within budget")
    fig.savefig(output / "target_initial_maps.svg")
    plt.close(fig)


def main() -> None:
    mechanisms = read_study("mechanisms", "mechanisms_v1")
    initial = read_study("matched_initial_steps", "matched_initial_v1")
    maps = read_study("parameter_maps", "parameter_maps_v1")
    output = DEV / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    data = {
        "analysis_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "mechanisms": summarize_mechanisms(mechanisms),
        "initial_steps": summarize_initial(initial),
        "parameter_maps": summarize_maps(maps),
        "notes": {
            "conditional_costs": "Cost quantiles exclude failed/censored cases; coverage includes them.",
            "stage": "Development only; no held-out instance or policy selection performed.",
        },
    }
    (output / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_initial(initial, output)
    plot_target_maps(maps, output)
    print("Verified and summarized", len(mechanisms) + len(initial) + len(maps), "development cases.")
    print(json.dumps(data["initial_steps"]["per_policy"], indent=2))


if __name__ == "__main__":
    main()
