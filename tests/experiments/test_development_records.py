import json
from pathlib import Path
import unittest

from analyze_development import read_study, summarize_initial, summarize_maps, summarize_mechanisms

DEV = Path(__file__).resolve().parents[2] / "experiments" / "development"


class DevelopmentRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mechanisms = read_study("mechanisms", "mechanisms_v1")
        cls.initial = read_study("matched_initial_steps", "matched_initial_v1")
        cls.maps = read_study("parameter_maps", "parameter_maps_v1")

    def test_complete_frozen_case_counts(self):
        self.assertEqual(len(self.mechanisms), 144)
        self.assertEqual(len(self.initial), 396)
        self.assertEqual(len(self.maps), 519)
        self.assertTrue(all("state" in row and "schedule" in row for row in self.mechanisms))

    def test_transformation_and_stationarity_controls(self):
        data = summarize_mechanisms(self.mechanisms)
        for pair in data["pairs"]:
            if pair["transformation"] in ("shift", "scale"):
                self.assertTrue(pair["same_schedule"])
                self.assertTrue(pair["same_final_time"])
                self.assertLess(pair["final_distance"], 1e-10)
            if pair["transformation"] == "spectator":
                self.assertLess(pair["spectator_leakage"], 1e-12)
        for control in data["stationarity_controls"]:
            self.assertEqual(control["status"], "stationary")
            self.assertEqual(control["evaluated_sweeps"], 0)
            self.assertEqual(control["preparation_hit"], control["problem"] == "already_ground")

    def test_analysis_matches_frozen_records(self):
        summary = json.loads((DEV / "analysis" / "summary.json").read_text(encoding="utf-8"))
        mechanisms = summarize_mechanisms(self.mechanisms)
        self.assertEqual(summary["mechanisms"]["stationarity_controls"], mechanisms["stationarity_controls"])
        self.assertEqual(len(summary["mechanisms"]["pairs"]), len(mechanisms["pairs"]))
        for stored, recomputed in zip(summary["mechanisms"]["pairs"], mechanisms["pairs"]):
            for key in stored:
                if key in ("final_distance", "spectator_leakage") and stored[key] is not None:
                    self.assertAlmostEqual(stored[key], recomputed[key], delta=1e-12)
                else:
                    self.assertEqual(stored[key], recomputed[key])
        self.assertEqual(summary["initial_steps"], summarize_initial(self.initial))
        self.assertEqual(summary["parameter_maps"], summarize_maps(self.maps))


if __name__ == "__main__":
    unittest.main()
