import unittest

from analyze_development import contiguous_intervals, finite_summary, summarize_maps


def row(problem, target, initial, cost):
    return {
        "block": "target_initial", "problem": problem, "policy": "coefficient",
        "parameters": {"target_rotation": target, "initial_dt": initial},
        "scores": {"preparation_hit": cost is not None, "first_hit_evaluated_sweeps": cost,
                   "status": "work_cap"},
    }


class DevelopmentAnalysisTests(unittest.TestCase):
    def test_failure_censoring_and_budget_coverage(self):
        summary = finite_summary([row("p", 1, 1, 10), row("p", 1, 1, 60), row("p", 1, 1, None)])
        self.assertEqual(summary["successes"], 2)
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["budget_coverage"], {"15": 1, "30": 1, "60": 2, "120": 2})
        self.assertEqual(summary["median_success_cost_sweeps"], 35)

    def test_intervals_do_not_bridge_failure_gaps(self):
        intervals = contiguous_intervals([0.001, 0.01, 0.1, 1, 10], [True, True, False, True, True])
        self.assertEqual([(x["lower"], x["upper"]) for x in intervals], [(0.001, 0.01), (1, 10)])
        self.assertEqual([x["multiplicative_span"] for x in intervals], [10, 10])
        self.assertEqual(contiguous_intervals([1, 2], [False, False]), [])

    def test_useful_region_requires_success_and_paired_cost_not_success_alone(self):
        rows = [row("p", target, initial, cost) for target, cost in ((0.001, None), (0.01, 10), (0.1, 30))
                for initial in (0.001, 0.03, 1)]
        region = summarize_maps(rows)["target_regions"][0]
        self.assertEqual([x["useful"] for x in region["target_cells"]], [False, True, False])
        self.assertEqual(region["useful_intervals"][0]["lower"], 0.01)
        self.assertEqual(region["useful_intervals"][0]["upper"], 0.01)

    def test_every_setting_failing_has_no_finite_useful_baseline(self):
        result = summarize_maps([row("p", target, initial, None)
                                 for target in (0.01, 0.1) for initial in (0.001, 0.03, 1)])
        self.assertEqual(result["target_regions"][0]["useful_intervals"], [])


if __name__ == "__main__":
    unittest.main()
