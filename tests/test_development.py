from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector

from adaptive_qite import run_adaptive_qite
from build_development_protocols import model
from compare_controllers import run_record, run_study, study_cases
from development_problems import load_development_problem, pauli_problem
from molecular_problem import content_digest
from trajectory import ExactImaginaryTime

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "experiments" / "development"


class DevelopmentModelTests(unittest.TestCase):
    def test_pauli_normalization_merges_duplicates_and_removes_identity(self):
        content = model("test", "test", [["X", 1], ["Z", 0.3], ["X", 1], ["I", 5]], {"bitstring": "0"})
        problem = pauli_problem(content)
        self.assertEqual(problem.model["identity_shift"], 5)
        self.assertAlmostEqual(problem.model["normalization_scale"], 2.3)
        self.assertAlmostEqual(sum(abs(c) for c in problem.hamiltonian.coeffs), 1)
        self.assertEqual(problem.hamiltonian.paulis.to_labels(), ["X", "Z"])
        self.assertIsNone(problem.reference.num_particles)

    def test_shift_and_scale_preserve_normalized_operator(self):
        base = model("test", "test", [["X", 1], ["Z", 0.3]], {"bitstring": "0"})
        shifted = deepcopy(base)
        shifted["hamiltonian"].append(["I", 7])
        scaled = deepcopy(base)
        scaled["hamiltonian"] = [[label, 10 * c] for label, c in base["hamiltonian"]]
        for transformed in (shifted, scaled):
            np.testing.assert_allclose(pauli_problem(base).hamiltonian.to_matrix(),
                                       pauli_problem(transformed).hamiltonian.to_matrix(), atol=1e-15)

    def test_registered_performance_inputs_have_nonzero_nontarget_overlap(self):
        protocol = json.loads((DEV / "matched_initial_steps.json").read_text())
        for spec in protocol["problems"]:
            problem = load_development_problem(DEV / spec["path"], spec["kind"])
            leakage, population = problem.reference.populations(Statevector(problem.initial_circuit))
            self.assertLess(leakage, 1e-12)
            self.assertGreater(population, 0)
            self.assertLess(population, 0.999)

    def test_exact_ite_can_reach_the_target_by_the_declared_horizon(self):
        protocol = json.loads((DEV / "matched_initial_steps.json").read_text())
        for spec in protocol["problems"]:
            with self.subTest(problem=spec["path"]):
                problem = load_development_problem(DEV / spec["path"], spec["kind"])
                state = Statevector(problem.initial_circuit)
                target = Statevector(ExactImaginaryTime(problem.hamiltonian.to_matrix()).evolve(state.data, 128))
                self.assertLess(1 - problem.reference.populations(target)[1], 1e-3)

    def test_molecular_threshold_is_transformed_not_reinterpreted(self):
        protocol = json.loads((DEV / "matched_initial_steps.json").read_text())
        spec = protocol["problems"][-1]
        problem = load_development_problem(DEV / spec["path"], spec["kind"])
        case = {"controller": "fixed", "parameters": {"initial_dt": 0.03},
                "total_time": 0.03, "task": "preparation"}
        record = run_record(case, protocol, problem)
        self.assertAlmostEqual(record["targets"]["energy_error"] * problem.model["normalization_scale"], 0.0016)
        self.assertNotIn("reference_energy_Eh", record)
        self.assertNotIn("energy_error_Eh", record["trajectory_points"][0])
        self.assertNotIn("final_energy_error_Eh", record["scores"])
        self.assertEqual(record["config"]["units"]["energy"], "Lambda (normalized)")

    def test_malformed_development_inputs_are_rejected(self):
        for terms in ([["I", 1]], [["X", float("nan")]], [["AB", 1]], [["XXXXX", 1]]):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                pauli_problem(model("bad", "bad", terms, {"bitstring": "0"}))
        with self.assertRaises(ValueError):
            pauli_problem(model("bad", "bad", [["XX", 1]], {"ry_angles": [0.1]}))


class ControllerFactorTests(unittest.TestCase):
    def test_explicit_original_factors_preserve_default_trajectory(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.3)])
        for controller in ("fixed", "backtracking", "coefficient", "fubini_study", "step_doubling"):
            with self.subTest(controller=controller):
                a = run_adaptive_qite(H, Statevector.from_label("0"), 0.2, controller=controller)
                b = run_adaptive_qite(H, Statevector.from_label("0"), 0.2, controller=controller,
                                      growth_factor=2, shrink_factor=0.5, rejection_factor=0.5,
                                      energy_backtracking=True)
                np.testing.assert_allclose(a.state.data, b.state.data, atol=0, rtol=0)
                self.assertEqual(a.to_dict()["history"], b.to_dict()["history"])

    def test_growth_only_matches_inactive_coefficient_rule(self):
        H = SparsePauliOp("X")
        kwargs = dict(total_time=0.1, initial_dt=0.001, max_dt=1, target_rotation=10,
                      growth_factor=3)
        a = run_adaptive_qite(H, Statevector.from_label("0"), controller="growth", **kwargs)
        b = run_adaptive_qite(H, Statevector.from_label("0"), controller="coefficient", **kwargs)
        self.assertEqual([p.dt for p in a.history], [p.dt for p in b.history])
        np.testing.assert_allclose(a.state.data, b.state.data, atol=1e-14)

    def test_custom_rejection_factor_and_energy_ablation(self):
        H = SparsePauliOp("X")
        a = run_adaptive_qite(H, Statevector.from_label("0"), 2, initial_dt=2, max_dt=2,
                              controller="growth", rejection_factor=0.25, max_steps=1)
        self.assertFalse(a.trials[0].accepted)
        self.assertAlmostEqual(a.trials[1].dt, 0.5)
        self.assertEqual(a.trials[1].proposal.source, "rejection_reduction")
        b = run_adaptive_qite(H, Statevector.from_label("0"), 2, initial_dt=2, max_dt=2,
                              controller="growth", energy_backtracking=False)
        self.assertTrue(b.trials[0].accepted)
        self.assertGreater(b.trials[0].energy_change, 0)

    def test_physical_energy_rescaling_with_corresponding_time_units(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.3)])
        for controller in ("fixed", "backtracking", "growth", "coefficient", "fubini_study", "step_doubling"):
            with self.subTest(controller=controller):
                a = run_adaptive_qite(H, Statevector.from_label("0"), 0.3, initial_dt=0.05,
                                      controller=controller, residual_tolerance=0)
                b = run_adaptive_qite(10 * H, Statevector.from_label("0"), 0.03,
                                      initial_dt=0.005, min_dt=1e-7, max_dt=0.05,
                                      controller=controller, residual_tolerance=0,
                                      energy_increase_tolerance=1e-9)
                np.testing.assert_allclose(a.state.data, b.state.data, atol=1e-10)
                np.testing.assert_allclose([p.time for p in a.history],
                                           [10 * p.time for p in b.history], atol=1e-10)

    def test_energy_ablation_does_not_disable_geometric_or_error_bounds(self):
        for controller, kwargs in (("fubini_study", {"target_rotation": 1e-5}),
                                   ("step_doubling", {"step_error_tolerance": 1e-10})):
            result = run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"),
                                       0.5, initial_dt=0.5, min_dt=0.5,
                                       controller=controller, energy_backtracking=False, **kwargs)
            self.assertFalse(result.trials[0].accepted)
            self.assertEqual(result.status, "step_underflow")

    def test_invalid_factors_raise(self):
        for kwargs in ({"growth_factor": 1}, {"growth_factor": float("inf")},
                       {"shrink_factor": 0}, {"shrink_factor": 1},
                       {"rejection_factor": -1}, {"rejection_factor": 1},
                       {"energy_backtracking": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"), 0.1, **kwargs)


class DevelopmentProtocolTests(unittest.TestCase):
    def test_counts_and_matching_initial_grid(self):
        for filename, count in (("mechanisms", 144), ("matched_initial_steps", 396), ("parameter_maps", 519)):
            protocol = json.loads((DEV / f"{filename}.json").read_text())
            cases = study_cases(protocol)
            self.assertEqual(len(cases), count)
            self.assertEqual(len({content_digest(case) for case in cases}), count)
            if filename == "matched_initial_steps":
                grids = [g["initial_dt"] for g in protocol["blocks"][0]["controllers"].values()]
                self.assertEqual(len(grids), 6)
                self.assertTrue(all(grid == grids[0] for grid in grids))
                self.assertEqual(grids[0][0], 0.0001)
                self.assertEqual(grids[0][-1], 10)

    def test_invalid_initial_cap_combination_is_not_silently_clipped(self):
        protocol = json.loads((DEV / "matched_initial_steps.json").read_text())
        protocol["shared"]["max_dt"] = 1
        with self.assertRaisesRegex(ValueError, "initial-step"):
            study_cases(protocol)

    def test_development_resume_and_generic_units(self):
        protocol = json.loads((DEV / "matched_initial_steps.json").read_text())
        protocol["problems"] = [protocol["problems"][0]]
        protocol["problems"][0]["path"] = str((DEV / protocol["problems"][0]["path"]).resolve())
        protocol["blocks"] = [{"id": "small", "task": "preparation", "total_time": 0.03,
                               "controllers": {"growth": {"initial_dt": [0.03]}}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            path.write_text(json.dumps(protocol))
            output = Path(tmp) / "out"
            result = run_study(path, output)
            self.assertEqual(run_study(path, output), result)
            with gzip.open(next(output.glob("*.json.gz")), "rt") as f:
                record = json.load(f)
            self.assertEqual(record["case"]["block"], "small")
            self.assertIn("final_energy_error", record["scores"])
            self.assertEqual(record["targets"]["energy_error"], 1e-3)


if __name__ == "__main__":
    unittest.main()
