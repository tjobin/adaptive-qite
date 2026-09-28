"""Audit saved studies without rerunning the expensive controller trajectories."""

from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import unittest
from zipfile import ZipFile

from compare_controllers import score_result, study_cases, summarize
from molecular_problem import content_digest

ROOT = Path(__file__).resolve().parents[2]


class RecordedStudyTests(unittest.TestCase):
    def test_complete_studies_have_consistent_work_scores_and_provenance(self):
        for protocol_name, result_name, count in (
            ("h2_controller_grid.json", "h2_controller_grid_v1", 120),
            ("h2_fixed_ceiling_check.json", "h2_fixed_ceiling_v1", 6),
        ):
            with self.subTest(study=result_name):
                protocol = json.loads((ROOT / "experiments" / protocol_name).read_text(encoding="utf-8"))
                output = ROOT / "experiments" / "results" / result_name
                manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["protocol"], protocol)
                self.assertEqual(manifest["protocol_sha256"], content_digest(protocol))
                self.assertEqual(manifest["expected_cases"], count)
                cases = study_cases(protocol)
                self.assertEqual(len(cases), count)
                paths = sorted(output.glob("*.json.gz"))
                self.assertEqual(len(paths), count)
                self.assertFalse(list(output.glob("*.tmp")))
                with (output / "summary.csv").open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), count)
                records = []
                for index, (case, row) in enumerate(zip(cases, rows)):
                    digest = content_digest(case)
                    path = output / f"{index:03d}_{digest[:12]}.json.gz"
                    with gzip.open(path, "rt", encoding="utf-8") as handle:
                        record = json.load(handle)
                    self.assertEqual(record["case"], case)
                    self.assertEqual(record["case_sha256"], digest)
                    self.assertEqual(row["case_sha256"], digest)
                    self.assertEqual(record["problem_sha256"], case["problem"]["sha256"])
                    self.assertEqual(record["protocol_sha256"], manifest["protocol_sha256"])
                    self.assertEqual(record["scores"], score_result(record, protocol["targets"], case["task"]))
                    self.assertEqual(row["success"], str(record["scores"]["success"]))
                    self.assertEqual(row["status"], record["status"])
                    self.assertFalse(record["solver_spectra_included"])
                    trials, history, points = record["trials"], record["history"], record["trajectory_points"]
                    self.assertEqual(len(history), len(points))
                    self.assertEqual(len(trials), record["attempted_trials"])
                    self.assertEqual(record["accepted_steps"], len(history) - 1)
                    self.assertEqual(record["accepted_steps"], sum(t["accepted"] for t in trials))
                    self.assertEqual(record["attempted_sweeps"],
                                     sum(len(t["evaluated_sweep_dts"]) for t in trials))
                    self.assertLessEqual(record["attempted_sweeps"], protocol["shared"]["max_evaluated_sweeps"])
                    self.assertEqual(record["linear_solves"], 14 * record["attempted_sweeps"])
                    self.assertEqual(record["linear_solves"], sum(len(t["solves"]) for t in trials))
                    self.assertEqual(record["energy_evaluations"], 1 + len(trials))
                    self.assertEqual(record["evaluated_blocks"], sum(t["evaluated_blocks"] for t in trials))
                    self.assertEqual(record["diagnostic_counts"]["rejections"],
                                     dict(Counter(reason for t in trials for reason in t["rejection_reasons"])))
                    self.assertLessEqual(history[-1]["time"], case["total_time"])
                    self.assertLessEqual(abs(math.fsum(p["dt"] for p in history) - history[-1]["time"]),
                                         2 * math.ulp(case["total_time"]))
                    for snapshot, point in zip(history, points):
                        self.assertEqual(snapshot["time"], point["time"])
                        self.assertAlmostEqual(snapshot["energy"] - record["reference_energy_Eh"],
                                               point["energy_error_Eh"])
                    for trial in trials:
                        self.assertTrue(all("eigenvalues" not in s for s in trial["solves"]))
                        if trial["accepted"] and case["controller"] == "fubini_study":
                            self.assertLessEqual(trial["max_substep_fs_path_length"],
                                                 record["config"]["target_rotation"] * (1 + 1e-12))
                        if trial["accepted"] and case["controller"] == "step_doubling":
                            self.assertLessEqual(trial["step_error_estimate"],
                                                 record["config"]["step_error_tolerance"])
                    records.append({key: record[key] for key in ("case", "scores", "status")})
                aggregate = json.loads((output / "aggregate.json").read_text(encoding="utf-8"))
                self.assertEqual(aggregate, summarize(records))

    def test_recorded_source_hashes_match_up_to_checkout_line_endings(self):
        output = ROOT / "experiments" / "results" / "h2_controller_grid_v1"
        metadata = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        with ZipFile(ROOT / "experiments" / "sources" / "h2_controller_grid_v1.zip") as archive:
            for name, expected in metadata["environment"]["sources"].items():
                raw = archive.read(name)
                lf = raw.replace(b"\r\n", b"\n")
                candidates = {sha256(raw).hexdigest(), sha256(lf).hexdigest(),
                              sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
                self.assertIn(expected, candidates, name)


if __name__ == "__main__":
    unittest.main()
