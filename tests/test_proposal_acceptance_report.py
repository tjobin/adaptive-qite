from copy import deepcopy
import unittest

from report_proposal_acceptance import (compare_endpoints, cross_molecule_regions, growth_contrasts,
                                        recategorize_pairs)


class FactorialReportTests(unittest.TestCase):
    def test_post_hoc_ratio_rescores_stored_costs_only(self):
        def pair(a, f, category, ratio=1.25):
            return {"adaptive_cost": a, "fixed_cost": f, "category": category,
                    "overhead_ratio": ratio, "cost_ratio": None}
        stored = [pair(120, 100, "paired_within_overhead"), pair(14, None, "adaptive_only"),
                  pair(None, 14, "fixed_only"), pair(None, None, "neither"),
                  pair(120, 100, "paired_within_overhead", ratio=1.5)]
        result = recategorize_pairs(stored, 1.1)
        self.assertEqual([p["category"] for p in result],
                         ["paired_overhead_exceeded", "adaptive_only", "fixed_only", "neither"])
        self.assertTrue(all(p["overhead_ratio"] == 1.1 for p in result))
        with self.assertRaises(ValueError):
            recategorize_pairs([pair(200, 100, "paired_within_overhead")], 1.1)

    def test_matched_policy_comparison_preserves_failure_categories(self):
        def endpoint(cost):
            return {"hit": cost is not None, "first_hit_linear_solves": cost}
        for a, b, category in (
            (14, 28, "left_cheaper"), (28, 14, "right_cheaper"),
            (14, 14, "equal"), (14, None, "left_only"),
            (None, 14, "right_only"), (None, None, "neither"),
        ):
            with self.subTest(a=a, b=b):
                result = compare_endpoints(endpoint(a), endpoint(b))
                self.assertEqual(result["outcome"], category)
                if a is None or b is None:
                    self.assertIsNone(result["ratio_left_over_right"])

    def test_joint_region_requires_same_configuration_on_every_molecule(self):
        template = {
            "policy": "coefficient", "proposal_target": 0.03, "fs_acceptance_bound": None,
            "endpoint": "energy", "overhead_ratio": 1.25,
            "all_nine_budget_relative": True, "at_least_eight_budget_relative": True,
            "budget_relative_coverage": 9, "strict_ratio_coverage": 3,
            "categories": {"adaptive_only": 6, "neither": 0},
        }
        rows = [{**deepcopy(template), "problem_sha256": f"p{i}"} for i in range(3)]
        rows[-1].update(all_nine_budget_relative=False, budget_relative_coverage=8)
        result = cross_molecule_regions({"hyperparameter_rows": rows}, {"problems": [1, 2, 3]})[0]
        self.assertFalse(result["all_molecules_all_nine"])
        self.assertTrue(result["all_molecules_at_least_eight"])
        self.assertEqual(result["strict_measured_pairs"], 9)
        self.assertEqual(result["adaptive_only_pairs"], 18)

    def test_incomplete_cross_molecule_region_rejected(self):
        row = {
            "policy": "coefficient", "proposal_target": 0.03,
            "fs_acceptance_bound": None, "endpoint": "state", "overhead_ratio": 1.25,
            "problem_sha256": "p0",
        }
        with self.assertRaises(ValueError):
            cross_molecule_regions({"hyperparameter_rows": [row]}, {"problems": [1, 2, 3]})

    def test_equal_cost_is_not_automatically_equal_growth_schedule(self):
        def row(policy, schedule):
            params = {"initial_dt": 0.1}
            if policy != "growth":
                params.update(target_rotation=0.1, fs_acceptance_bound=None)
            return {
                "case": {"controller": policy, "parameters": params, "problem": {"sha256": "p"}},
                "endpoints": {e: {"hit": True, "first_hit_linear_solves": 28} for e in ("energy", "state")},
                "pre_hit_schedules": {e: schedule for e in ("energy", "state")},
                "windows": {e: {"unclipped_state_proposals": 0, "rejections": {}} for e in ("energy", "state")},
            }
        a = row("coefficient", [(0.1, True, "accepted"), (0.15, True, "accepted")])
        b = row("growth", [(0.1, True, "accepted"), (0.2, True, "accepted")])
        result = growth_contrasts([a, b], {"problems": [1], "initial_steps": [0.1]})
        self.assertEqual(result[0]["outcomes_vs_growth"], {"equal": 1})
        self.assertEqual(result[0]["same_pre_hit_schedule"], 0)
        a["pre_hit_schedules"] = b["pre_hit_schedules"]
        self.assertEqual(growth_contrasts([a, b], {"problems": [1], "initial_steps": [0.1]})[0]
                         ["same_pre_hit_schedule"], 1)


if __name__ == "__main__":
    unittest.main()
