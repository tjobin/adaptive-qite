from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from qiskit.quantum_info import SparsePauliOp, Statevector

from adaptive_qite import run_adaptive_qite
from compare_controllers import meets_preparation_target, run_study, score_result, study_cases, summarize

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "h2_controller_grid.json"


class WorkBudgetTests(unittest.TestCase):
    def test_budget_counts_rejected_trials_and_never_exceeds_limit(self):
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 2,
            initial_dt=2, max_dt=2, controller="backtracking", max_evaluated_sweeps=1,
        )
        self.assertEqual(result.status, "work_cap")
        self.assertEqual(result.to_dict()["attempted_sweeps"], 1)
        self.assertEqual(result.history[-1].time, 0)
        self.assertFalse(result.trials[0].accepted)

    def test_step_doubling_trial_is_not_partially_evaluated(self):
        for cap, sweeps in ((0, 0), (2, 0), (3, 3), (4, 3)):
            with self.subTest(cap=cap):
                result = run_adaptive_qite(
                    SparsePauliOp("X"), Statevector.from_label("0"), 1,
                    controller="step_doubling", max_evaluated_sweeps=cap,
                )
                self.assertEqual(result.status, "work_cap")
                self.assertEqual(result.to_dict()["attempted_sweeps"], sweeps)

    def test_completed_horizon_takes_precedence_over_budget(self):
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 0.1,
            initial_dt=0.1, controller="fixed", max_evaluated_sweeps=1,
        )
        self.assertEqual(result.status, "total_time")

    def test_invalid_work_budget_raises(self):
        for cap in (-1, 0.5, True):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"),
                                  1, max_evaluated_sweeps=cap)

    def test_compact_serialization_changes_no_metric_or_original_diagnostics(self):
        result = run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"), 0.1)
        full = result.to_dict()
        compact = result.to_dict(include_spectra=False)
        self.assertFalse(compact["solver_spectra_included"])
        self.assertTrue(full["solver_spectra_included"])
        self.assertNotIn("eigenvalues", compact["trials"][0]["solves"][0])
        self.assertIn("eigenvalues", full["trials"][0]["solves"][0])
        self.assertEqual(compact["history"], full["history"])
        self.assertEqual(compact["linear_solves"], full["linear_solves"])
        self.assertEqual(len(result.trials[0].solves[0].eigenvalues), 4)


class ComparisonScoringTests(unittest.TestCase):
    targets = {"energy_error_Eh": 0.0016, "ground_space_infidelity": 0.001,
               "sector_leakage": 1e-8, "trajectory_fs_distance": 0.001}

    def point(self, **kwargs):
        return {"time": 1.0, "energy_error_Eh": 0.001, "ground_space_population": 0.9995,
                "sector_leakage": 0, "qite_vs_exact_fs_distance": 0.0001, **kwargs}

    def record(self):
        return {
            "status": "total_time", "config": {"total_time": 1.0}, "linear_solves": 42,
            "trajectory_points": [self.point(time=0, energy_error_Eh=0.1),
                                  self.point()],
            "history": [
                {"time": 0, "residual_norm": 1, "linear_solves": 0,
                 "attempted_sweeps": 0, "attempted_trials": 0},
                {"time": 1, "residual_norm": 0.01, "linear_solves": 42,
                 "attempted_sweeps": 3, "attempted_trials": 1},
            ],
        }

    def test_primary_target_requires_energy_population_and_sector(self):
        self.assertTrue(meets_preparation_target(self.point(), self.targets))
        for kwargs in ({"energy_error_Eh": 0.002}, {"energy_error_Eh": -0.002},
                       {"ground_space_population": 0.99}, {"sector_leakage": 1e-6}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(meets_preparation_target(self.point(**kwargs), self.targets))
        self.assertTrue(meets_preparation_target(
            self.point(ground_space_population=0.99), self.targets, energy_only=True))

    def test_equal_accuracy_cost_includes_discarded_probes(self):
        score = score_result(self.record(), self.targets, "preparation")
        self.assertTrue(score["success"])
        self.assertEqual(score["comparison_cost"], 42)
        self.assertEqual(score["first_hit_evaluated_sweeps"], 3)
        self.assertEqual(score["first_hit_energy_evaluations"], 2)

    def test_cap_before_horizon_is_not_a_trajectory_result(self):
        data = self.record()
        data["status"] = "work_cap"
        score = score_result(data, self.targets, "trajectory")
        self.assertFalse(score["success"])
        self.assertIsNone(score["comparison_cost"])
        self.assertIsNone(score["trajectory_error_at_horizon"])
        self.assertTrue(score_result(data, self.targets, "preparation")["success"])

    def test_transient_hits_are_not_reported_as_sustained(self):
        data = self.record()
        data["trajectory_points"].append(self.point(time=1.5, energy_error_Eh=0.1))
        data["history"].append({**data["history"][-1], "time": 1.5, "linear_solves": 84})
        data["config"]["total_time"] = 1.5
        score = score_result(data, self.targets, "preparation")
        self.assertTrue(score["success"])
        self.assertFalse(score["preparation_final_pass"])
        self.assertFalse(score["preparation_stays_passed_after_hit"])
        self.assertEqual(score["comparison_cost"], 42)

    def test_failure_is_retained_in_aggregate_denominator(self):
        case = {"task": "preparation", "problem": {"sha256": "test"}, "controller": "fixed"}
        success = {"case": case, "status": "total_time", "scores": {"success": True, "comparison_cost": 42}}
        failure = {"case": case, "status": "work_cap", "scores": {"success": False, "comparison_cost": None}}
        group = summarize([success, failure])["groups"][0]
        self.assertEqual(group["settings"], 2)
        self.assertEqual(group["successes"], 1)
        self.assertEqual(group["minimum_successful_cost"], 42)


class FrozenStudyTests(unittest.TestCase):
    def test_grid_is_complete_and_balanced(self):
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        cases = study_cases(protocol)
        self.assertEqual(len(cases), 120)
        counts = Counter((c["task"], c["problem"]["sha256"], c["controller"]) for c in cases)
        self.assertEqual(set(counts.values()), {4})
        self.assertEqual(len(counts), 30)

    def test_run_resume_and_source_manifest_protection(self):
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        protocol["problems"] = [deepcopy(protocol["problems"][0])]
        protocol["problems"][0]["path"] = str((PROTOCOL.parent / protocol["problems"][0]["path"]).resolve())
        protocol["tasks"] = {"preparation": {"total_time": 0.05}}
        protocol["controllers"] = {"fixed": {"initial_dt": [0.05]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol), encoding="utf-8")
            output = root / "results"
            aggregate = run_study(path, output)
            self.assertEqual(aggregate["cases"], 1)
            record_path = next(output.glob("*.json.gz"))
            before = record_path.read_bytes()
            with gzip.open(record_path, "rt", encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertFalse(record["solver_spectra_included"])
            self.assertFalse(record["scores"]["success"])
            self.assertEqual(run_study(path, output), aggregate)
            self.assertEqual(record_path.read_bytes(), before)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            manifest["environment"]["sources"]["main.py"] = "modified"
            (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different protocol"):
                run_study(path, output)


if __name__ == "__main__":
    unittest.main()
