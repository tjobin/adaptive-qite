"""Deterministically freeze development inputs/grids before inspecting their outcomes."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from molecular_problem import content_digest
from development_problems import pauli_problem

ROOT = Path(__file__).resolve().parent
CONTROLLERS = ("fixed", "backtracking", "growth", "coefficient", "fubini_study", "step_doubling")


def write_frozen(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != data:
        raise ValueError(f"Refusing to overwrite a different frozen protocol/input: {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def model(name, family, terms, initial, role="development_performance"):
    return {"problem_version": 1, "name": name, "family": family,
            "hamiltonian": terms, "initial": initial, "role": role}


def build_protocols() -> dict:
    output = ROOT / "experiments" / "development"
    models = [
        model("tilted_one", "one_qubit", [["X", 1], ["Z", 0.3]], {"bitstring": "0"}),
        model("weak_mixing", "small_initial_overlap", [["Z", 1], ["X", 0.05]], {"bitstring": "0"}),
        model("ising_two", "ising", [["ZZ", -1], ["IX", -0.7], ["XI", -0.7], ["ZI", 0.13]],
              {"bitstring": "00"}),
        model("ising_three", "inhomogeneous_ising",
              [["ZZI", -1], ["IZZ", -1], ["XII", -0.8], ["IXI", -1.1], ["IIX", -0.6], ["ZII", 0.17]],
              {"bitstring": "000"}),
        model("xxz_triangle", "frustrated_xxz",
              [["XXI", 1], ["YYI", 1], ["ZZI", 0.6], ["IXX", 0.7], ["IYY", 0.7], ["IZZ", 0.42],
               ["XIX", 0.4], ["YIY", 0.4], ["ZIZ", 0.24], ["ZII", 0.17], ["IIX", 0.11]],
              {"ry_angles": [0.4, 1.1, -0.7]}),
    ]
    specs = {}
    diagnostics = {}
    for content in models:
        problem = pauli_problem(content)
        name = content["name"]
        write_frozen(output / "problems" / f"{name}.json", {"sha256": problem.digest, "content": content})
        specs[name] = {"path": f"problems/{name}.json", "sha256": problem.digest, "kind": "pauli"}
        diagnostics[name] = problem.model
    molecule_path = ROOT / "tests" / "fixtures" / "h2_sto3g_r2_001.json"
    molecule = json.loads(molecule_path.read_text(encoding="utf-8"))
    specs["h2_stretched"] = {"path": "../../tests/fixtures/h2_sto3g_r2_001.json",
                             "sha256": molecule["sha256"], "kind": "molecule"}
    shared = {
        "initial_dt": 0.03, "target_rotation": 0.03, "step_error_tolerance": 1e-4,
        "min_dt": 1e-8, "max_dt": 10.0, "growth_factor": 2.0, "shrink_factor": 0.5,
        "rejection_factor": 0.5, "energy_backtracking": True,
        "domain_radius": 4, "max_steps": 120, "max_evaluated_sweeps": 120,
        "residual_tolerance": 0.0, "energy_increase_tolerance": 1e-10,
        "solver_rtol": 1e-10, "solver_atol": 1e-12,
    }
    base = {
        "study_version": 2, "description": "Development data only; no held-out confirmation.",
        "normalization": "(H-cI)/Lambda, Lambda=sum of absolute merged nonidentity Pauli coefficients",
        "shared": shared,
        "targets": {"energy_error": 1e-3, "ground_space_infidelity": 1e-3,
                    "sector_leakage": 1e-8, "trajectory_fs_distance": 1e-3},
        "molecular_energy_tolerance_Eh": 0.0016,
        "analysis_policy": {
            "budgets_evaluated_sweeps": [15, 30, 60, 120],
            "useful_coverage": 0.8, "useful_cost_inflation": 2.0,
            "joint_seed": 20260927,
            "population": "finite deterministic development grid; not a probability distribution",
            "cost_ratios": "paired within each problem, never pool raw solve counts across dimensions",
        },
    }

    initial_steps = [float(value) for value in np.logspace(-4, 1, 11)]
    scans = {**deepcopy(base), "problems": list(specs.values()), "blocks": [{
        "id": "matched_initial", "task": "preparation", "total_time": 128.0,
        "controllers": {controller: {"initial_dt": initial_steps} for controller in CONTROLLERS},
    }]}
    write_frozen(output / "matched_initial_steps.json", scans)

    mechanism_specs = []
    for anchor_name in ("tilted_one", "ising_two"):
        anchor = next(m for m in models if m["name"] == anchor_name)
        for transform in ("base", "shift", "scale", "reverse", "spectator"):
            content = deepcopy(anchor)
            content["name"] = f"{anchor_name}_{transform}"
            content["role"] = f"mechanism_{transform}"
            terms = content["hamiltonian"]
            n = len(terms[0][0])
            if transform == "shift":
                terms.append(["I" * n, 7.0])
            elif transform == "scale":
                content["hamiltonian"] = [[label, 10 * value] for label, value in terms]
            elif transform == "reverse":
                content["hamiltonian"] = list(reversed(terms))
            elif transform == "spectator":
                content["hamiltonian"] = [["I" + label, value] for label, value in terms]
                content["initial"] = {"bitstring": "0" + content["initial"]["bitstring"]}
            digest = content_digest(content)
            write_frozen(output / "problems" / f"{content['name']}.json", {"sha256": digest, "content": content})
            mechanism_specs.append({"path": f"problems/{content['name']}.json", "sha256": digest, "kind": "pauli"})
    for name, bitstring in (("zero_overlap", "0"), ("already_ground", "1")):
        content = model(name, "stationarity_controls", [["Z", 1]], {"bitstring": bitstring}, name)
        digest = content_digest(content)
        write_frozen(output / "problems" / f"{name}.json", {"sha256": digest, "content": content})
        mechanism_specs.append({"path": f"problems/{name}.json", "sha256": digest, "kind": "pauli"})
    mechanisms = {**deepcopy(base), "problems": mechanism_specs, "blocks": [{
        "id": "mechanisms", "task": "trajectory", "total_time": 2.0,
        "controllers": {c: {"initial_dt": [0.03, 2.0]} for c in CONTROLLERS},
    }]}
    write_frozen(output / "mechanisms.json", mechanisms)

    maps = {**deepcopy(base),
            "problems": [specs[k] for k in ("tilted_one", "ising_two", "xxz_triangle")], "blocks": []}
    adaptive = ("coefficient", "fubini_study")

    def block(name, controllers):
        maps["blocks"].append({"id": name, "task": "preparation", "total_time": 128.0,
                               "controllers": controllers})

    block("target_initial", {c: {"initial_dt": [0.001, 0.03, 1.0],
                                  "target_rotation": [0.0001, 0.001, 0.01, 0.1, 1.0]} for c in adaptive})
    block("error_initial", {"step_doubling": {"initial_dt": [0.001, 0.03, 1.0],
                                               "step_error_tolerance": [1e-6, 1e-5, 1e-4, 1e-3]}})
    for name, parameter, values in (
        ("target_ceiling", "max_dt", [0.1, 1.0, 10.0]),
        ("target_growth", "growth_factor", [1.25, 2.0, 4.0]),
        ("target_rejection", "rejection_factor", [0.25, 0.5, 0.75]),
    ):
        block(name, {c: {"target_rotation": [0.001, 0.01, 0.1], parameter: values} for c in adaptive})
    block("initial_growth", {c: {"initial_dt": [0.001, 0.03, 1.0],
                                  "growth_factor": [1.25, 2.0, 4.0]} for c in (*adaptive, "growth")})
    block("shrink_scan", {c: {"shrink_factor": [0.1, 0.25, 0.5, 0.75]} for c in adaptive})
    block("energy_safeguard", {c: {"initial_dt": [0.03, 1.0, 10.0],
                                    "energy_backtracking": [True, False]} for c in (*adaptive, "growth")})
    rng = np.random.default_rng(base["analysis_policy"]["joint_seed"])
    joint = []
    # Stratified log-target and log-ceiling coordinates; other coordinates are seeded uniform draws.
    target_coordinates = (rng.permutation(12) + rng.random(12)) / 12
    ceiling_coordinates = (rng.permutation(12) + rng.random(12)) / 12
    for target, ceiling in zip(target_coordinates, ceiling_coordinates):
        joint.append({
            "initial_dt": 0.03, "target_rotation": float(10 ** (-3.5 + 3 * target)),
            "max_dt": float(10 ** (-0.5 + 1.5 * ceiling)),
            "growth_factor": float(rng.uniform(1.25, 4)),
            "shrink_factor": float(rng.uniform(0.2, 0.8)),
            "rejection_factor": float(rng.uniform(0.25, 0.75)),
        })
    maps["blocks"].append({
        "id": "joint_perturbations", "task": "preparation", "total_time": 128.0,
        "controllers": {c: {} for c in adaptive}, "joint_settings": joint,
    })
    write_frozen(output / "parameter_maps.json", maps)
    write_frozen(output / "input_diagnostics.json", diagnostics)
    from compare_controllers import study_cases
    counts = {name: len(study_cases(protocol)) for name, protocol in
              (("mechanisms", mechanisms), ("matched_initial_steps", scans), ("parameter_maps", maps))}
    print(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    build_protocols()
