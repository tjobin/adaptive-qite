from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector

from adaptive_qite import run_adaptive_qite
from analyze_proposal_acceptance import (
    analyze_rows, analyze_study, effective_analysis_policy, paired_outcome,
)
from compare_controllers import endpoint_score, run_study, study_cases

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments" / "proposal_acceptance_h2.json"


class IndependentAcceptanceTests(unittest.TestCase):
    def run_x(self, controller, **kwargs):
        return run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"),
                                 total_time=0.1, initial_dt=0.1, controller=controller, **kwargs)

    def test_explicit_legacy_reproduces_default(self):
        for controller in ("coefficient", "fubini_study"):
            a = self.run_x(controller)
            b = self.run_x(controller, acceptance_policy="legacy")
            self.assertEqual(a.to_dict(), b.to_dict())

    def test_both_proposals_use_identical_energy_only_acceptance(self):
        a = self.run_x("coefficient", target_rotation=0.0001, acceptance_policy="energy")
        b = self.run_x("fubini_study", target_rotation=0.0001, acceptance_policy="energy")
        self.assertEqual(len(a.trials), 1)
        self.assertEqual(len(b.trials), 1)
        self.assertTrue(b.trials[0].accepted)
        self.assertGreater(b.trials[0].max_substep_fs_path_length, 0.0001)
        np.testing.assert_allclose(a.state.data, b.state.data, atol=1e-14)
        self.assertIsNone(b.config["effective_fs_bound"])

    def test_common_arc_bound_applies_to_either_proposal(self):
        for controller in ("coefficient", "fubini_study"):
            r = self.run_x(controller, target_rotation=0.3, acceptance_policy="energy_and_fs",
                           fs_acceptance_bound=0.01)
            self.assertEqual(r.trials[0].reason, "fs_path_bound")
            self.assertTrue(any(t.accepted for t in r.trials))
            self.assertTrue(all(t.max_substep_fs_path_length <= 0.01 * (1 + 1e-12)
                                for t in r.trials if t.accepted))
            self.assertEqual(r.config["target_rotation"], 0.3)
            self.assertEqual(r.config["effective_fs_bound"], 0.01)

    def test_target_changes_proposal_not_independent_acceptance(self):
        for controller in ("coefficient", "fubini_study"):
            a = self.run_x(controller, target_rotation=0.001, acceptance_policy="energy_and_fs",
                           fs_acceptance_bound=0.02, max_steps=1)
            b = self.run_x(controller, target_rotation=1, acceptance_policy="energy_and_fs",
                           fs_acceptance_bound=0.02, max_steps=1)
            self.assertEqual([t.dt for t in a.trials], [t.dt for t in b.trials])
            self.assertEqual([t.reason for t in a.trials], [t.reason for t in b.trials])

    def test_matched_one_qubit_signal_and_acceptance_give_same_schedule(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.3)])
        for policy, bound in (("energy", None), ("energy_and_fs", 0.03)):
            settings = dict(total_time=0.5, initial_dt=0.03, acceptance_policy=policy,
                            fs_acceptance_bound=bound, target_rotation=0.03)
            a = run_adaptive_qite(H, Statevector.from_label("0"), controller="coefficient", **settings)
            b = run_adaptive_qite(H, Statevector.from_label("0"), controller="fubini_study", **settings)
            self.assertEqual(len(a.trials), len(b.trials))
            np.testing.assert_allclose([t.dt for t in a.trials], [t.dt for t in b.trials], atol=1e-12)
            np.testing.assert_allclose(a.state.data, b.state.data, atol=1e-12)

    def test_no_silent_ignored_or_coupled_acceptance_parameters(self):
        for kwargs in (
            {"acceptance_policy": "bad"}, {"acceptance_policy": "energy", "fs_acceptance_bound": 0.1},
            {"fs_acceptance_bound": 0.1}, {"acceptance_policy": "energy_and_fs"},
            {"acceptance_policy": "energy_and_fs", "fs_acceptance_bound": -1},
            {"acceptance_policy": "energy_and_fs", "fs_acceptance_bound": float("nan")},
            {"acceptance_policy": "energy", "energy_backtracking": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_x("coefficient", **kwargs)
        with self.assertRaises(ValueError):
            self.run_x("fixed", acceptance_policy="energy_and_fs", fs_acceptance_bound=0.1)
        with self.assertRaises(ValueError):
            self.run_x("step_doubling", acceptance_policy="energy")


class EndpointAndOverheadTests(unittest.TestCase):
    def hit(self, cost):
        return {"hit": cost is not None, "first_hit_linear_solves": cost}

    def test_primary_ratio_override_is_stricter_and_does_not_mutate_protocol(self):
        protocol = json.loads(PROTOCOL.read_text())
        policy = effective_analysis_policy(protocol, 1.1)
        self.assertEqual(policy["primary_overhead_ratio"], 1.1)
        self.assertEqual(policy["secondary_overhead_ratio"], 1.5)
        self.assertEqual(protocol["analysis_policy"]["primary_overhead_ratio"], 1.25)
        self.assertEqual(paired_outcome(self.hit(111), self.hit(100), 1.1)["category"],
                         "paired_overhead_exceeded")
        self.assertEqual(paired_outcome(self.hit(110), self.hit(100), 1.1)["category"],
                         "paired_within_overhead")

    def test_primary_ratio_override_is_validated(self):
        protocol = json.loads(PROTOCOL.read_text())
        for value in (0, -1, float("nan"), float("inf"), 1.5, 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                effective_analysis_policy(protocol, value)

    def test_25_and_50_percent_thresholds_reanalyze_the_same_costs(self):
        self.assertEqual(paired_outcome(self.hit(140), self.hit(100), 1.25),
                         {"category": "paired_overhead_exceeded", "cost_ratio": 1.4})
        self.assertEqual(paired_outcome(self.hit(140), self.hit(100), 1.5),
                         {"category": "paired_within_overhead", "cost_ratio": 1.4})
        self.assertEqual(paired_outcome(self.hit(125), self.hit(100), 1.25)["category"],
                         "paired_within_overhead")

    def test_censoring_never_produces_finite_ratios(self):
        for a, b, expected in ((None, None, "neither"), (10, None, "adaptive_only"),
                               (None, 10, "fixed_only")):
            result = paired_outcome(self.hit(a), self.hit(b), 1.25)
            self.assertEqual(result["category"], expected)
            self.assertIsNone(result["cost_ratio"])

    def test_zero_cost_endpoint_does_not_divide_by_zero(self):
        self.assertEqual(paired_outcome(self.hit(0), self.hit(0), 1.25)["cost_ratio"], 1)
        self.assertEqual(paired_outcome(self.hit(1), self.hit(0), 1.25)["category"],
                         "paired_overhead_exceeded")

    def test_endpoint_first_hit_costs_remain_distinct(self):
        target = {"energy_error_Eh": 0.0016, "ground_space_infidelity": 0.001, "sector_leakage": 1e-8}
        data = {
            "history": [{"time": i, "linear_solves": 14*i, "attempted_sweeps": i,
                         "attempted_trials": i, "accepted_blocks": i, "evaluated_blocks": i}
                        for i in range(3)],
            "trajectory_points": [
                {"energy_error_Eh": .1, "ground_space_population": .9, "sector_leakage": 0},
                {"energy_error_Eh": .001, "ground_space_population": .998, "sector_leakage": 0},
                {"energy_error_Eh": .0001, "ground_space_population": .9999, "sector_leakage": 0},
            ],
        }
        self.assertEqual(endpoint_score(data, target, energy_only=True)["first_hit_linear_solves"], 14)
        self.assertEqual(endpoint_score(data, target, energy_only=False)["first_hit_linear_solves"], 28)

    def test_neither_success_cannot_qualify_a_hyperparameter_row(self):
        protocol = json.loads(PROTOCOL.read_text())
        problem = protocol["problems"][0]
        protocol["problems"] = [problem]
        rows = []
        for h in protocol["initial_steps"]:
            for controller in ("fixed", "coefficient"):
                params = {"initial_dt": h}
                if controller == "coefficient":
                    params.update(target_rotation=.03, acceptance_policy="energy", fs_acceptance_bound=None)
                rows.append({
                    "case": {"controller": controller, "problem": problem, "parameters": params},
                    "endpoints": {e: self.hit(None) for e in ("energy", "state")},
                    "windows": {e: {"unclipped_state_proposals": 0, "rejections": {}} for e in ("energy", "state")},
                })
        result = analyze_rows(rows, protocol)
        for row in result["hyperparameter_rows"]:
            self.assertEqual(row["categories"]["neither"], 9)
            self.assertEqual(row["budget_relative_coverage"], 0)
            self.assertFalse(row["at_least_eight_budget_relative"])


class FactorialProtocolTests(unittest.TestCase):
    def test_exact_grid_shape_and_physical_units(self):
        protocol = json.loads(PROTOCOL.read_text())
        cases = study_cases(protocol)
        self.assertEqual(len(cases), 1593)
        self.assertEqual(sum(c["block"] == "baseline" for c in cases), 81)
        self.assertEqual(sum(c["block"] == "proposal_acceptance" for c in cases), 1512)
        self.assertEqual(protocol["initial_steps"][0], 1e-4)
        self.assertEqual(protocol["initial_steps"][-1], 1)
        self.assertEqual(protocol["analysis_policy"]["primary_overhead_ratio"], 1.25)
        self.assertEqual(protocol["analysis_policy"]["secondary_overhead_ratio"], 1.5)

    def small_protocol(self):
        protocol = json.loads(PROTOCOL.read_text())
        protocol["problems"] = [protocol["problems"][0]]
        protocol["problems"][0]["path"] = str((PROTOCOL.parent / protocol["problems"][0]["path"]).resolve())
        protocol["initial_steps"] = [0.05]
        protocol["proposal_targets"] = [0.03]
        protocol["fs_acceptance_bounds"] = [0.01]
        protocol["total_time"] = 0.05
        return protocol

    def test_parallel_execution_resume_and_audit(self):
        protocol = self.small_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol))
            output = root / "result"
            aggregate = run_study(path, output, workers=2)
            self.assertEqual(aggregate["cases"], 7)
            self.assertEqual(len(list(output.glob("*.json.gz"))), 7)
            self.assertEqual(run_study(path, output, workers=2), aggregate)
            analysis = analyze_study(path, output)
            self.assertEqual(analysis["audited_cases"], 7)
            progress = json.loads((output / "progress.json").read_text())
            self.assertTrue(progress["complete"])
            self.assertEqual(progress["completed"], 7)
            with self.assertRaisesRegex(ValueError, "different protocol"):
                run_study(path, output, workers=1)

    def test_wrong_units_and_invalid_launch_grid_rejected(self):
        protocol = self.small_protocol()
        protocol["time_convention"] = "normalized"
        with self.assertRaises(ValueError):
            study_cases(protocol)
        protocol = self.small_protocol()
        protocol["initial_steps"] = [0.05, 2]
        with self.assertRaises(ValueError):
            study_cases(protocol)


if __name__ == "__main__":
    unittest.main()
