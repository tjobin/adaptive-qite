"""Audit the completed factorial; intentionally not included in the fast unit-test suite."""

import csv
import gzip
import json
from pathlib import Path
import unittest

from analyze_proposal_acceptance import analyze_rows, audit_record, extract_row
from compare_controllers import study_cases
from molecular_problem import content_digest

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments" / "results" / "proposal_acceptance_h2_v1"


class CompletedFactorialRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((ROOT / "experiments" / "proposal_acceptance_h2.json").read_text())
        cls.manifest = json.loads((OUTPUT / "manifest.json").read_text())
        cls.analysis = json.loads((OUTPUT / "analysis" / "paired_overheads.json").read_text())
        cls.cases = study_cases(cls.protocol)
        cls.rows = []
        for i, case in enumerate(cls.cases):
            path = OUTPUT / f"{i:03d}_{content_digest(case)[:12]}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                record = json.load(handle)
            audit_record(record, case, cls.protocol, content_digest(cls.protocol))
            cls.rows.append(extract_row(record))

    def test_complete_case_counts_and_launch_state(self):
        self.assertEqual(len(self.cases), 1593)
        self.assertEqual(len(list(OUTPUT.glob("*.json.gz"))), 1593)
        self.assertFalse(list(OUTPUT.glob("*.tmp")))
        self.assertEqual(self.analysis["audited_cases"], 1593)
        progress = json.loads((OUTPUT / "progress.json").read_text())
        self.assertTrue(progress["complete"])
        self.assertEqual(progress["completed"], 1593)
        launch = json.loads(OUTPUT.with_name(OUTPUT.name + "_launch.json").read_text())
        self.assertEqual(launch["state"], "complete")

    def test_full_analysis_is_reproducible_from_records(self):
        recomputed = analyze_rows(self.rows, self.protocol, self.analysis["analysis_policy"])
        for key, value in recomputed.items():
            self.assertEqual(self.analysis[key], value)
        self.assertEqual(len(self.analysis["paired_cases"]), 1512 * 2 * 2)
        self.assertEqual(len(self.analysis["hyperparameter_rows"]), 3 * 2 * 7 * 4 * 2 * 2)

    def test_overhead_relaxation_cannot_reduce_coverage_or_change_outcomes(self):
        group = {}
        for row in self.analysis["hyperparameter_rows"]:
            key = (row["problem_sha256"], row["policy"], row["proposal_target"],
                   row["fs_acceptance_bound"], row["endpoint"])
            group.setdefault(key, {})[row["overhead_ratio"]] = row
        for pair in group.values():
            strict, relaxed = pair[1.1], pair[1.5]
            self.assertLessEqual(strict["budget_relative_coverage"], relaxed["budget_relative_coverage"])
            self.assertLessEqual(strict["strict_ratio_coverage"], relaxed["strict_ratio_coverage"])
            self.assertEqual(strict["adaptive_successes"], relaxed["adaptive_successes"])
            for category in ("adaptive_only", "fixed_only", "neither"):
                self.assertEqual(strict["categories"][category], relaxed["categories"][category])

    def test_state_endpoint_cannot_precede_energy_endpoint(self):
        for row in self.rows:
            energy, state = row["endpoints"]["energy"], row["endpoints"]["state"]
            if state["hit"]:
                self.assertTrue(energy["hit"])
                self.assertLessEqual(energy["first_hit_index"], state["first_hit_index"])
                self.assertLessEqual(energy["first_hit_linear_solves"], state["first_hit_linear_solves"])

    def test_censored_pairs_never_have_a_measured_ratio(self):
        for pair in self.analysis["paired_cases"]:
            if pair["category"] in ("adaptive_only", "fixed_only", "neither"):
                self.assertIsNone(pair["cost_ratio"])
            elif pair["fixed_cost"] > 0:
                self.assertAlmostEqual(pair["cost_ratio"], pair["adaptive_cost"] / pair["fixed_cost"])
        with (OUTPUT / "summary.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1593)
        self.assertEqual({r["case_sha256"] for r in rows}, {content_digest(c) for c in self.cases})


if __name__ == "__main__":
    unittest.main()
