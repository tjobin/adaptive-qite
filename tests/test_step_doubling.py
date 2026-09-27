import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from adaptive_qite import adaptive_qite_step, run_adaptive_qite
from trajectory import ExactImaginaryTime, projective_distance


class StepDoublingTests(unittest.TestCase):
    def setUp(self):
        self.H = SparsePauliOp.from_list([("X", 0.7), ("Z", 0.3)])
        self.initial = QuantumCircuit(1)
        self.initial.ry(0.6, 0)

    def run_one(self, dt, **kwargs):
        return run_adaptive_qite(
            self.H, self.initial, 1.0, initial_dt=dt, max_steps=1,
            controller="step_doubling", **kwargs,
        )

    def test_accepts_two_halves_and_counts_discarded_full_sweep(self):
        result = self.run_one(0.1, step_error_tolerance=1)
        first = adaptive_qite_step(self.initial, self.H, 0.05)
        second = adaptive_qite_step(self.initial.compose(first.circuit), self.H, 0.05)
        np.testing.assert_allclose(result.state.data, second.state.data, atol=1e-12)
        np.testing.assert_allclose(Statevector(result.circuit).data, result.state.data, atol=1e-12)
        data = result.to_dict()
        self.assertEqual(data["attempted_trials"], 1)
        self.assertEqual(data["attempted_sweeps"], 3)
        self.assertEqual(data["accepted_steps"], 1)
        self.assertEqual(data["accepted_sweeps"], 2)
        self.assertEqual(data["linear_solves"], 6)
        self.assertEqual(data["evaluated_blocks"], 6)
        self.assertEqual(data["accepted_blocks"], 4)
        self.assertEqual(data["energy_evaluations"], 2)
        self.assertEqual(data["step_error_evaluations"], 1)
        self.assertEqual(result.trials[0].evaluated_sweep_dts, [0.1, 0.05, 0.05])
        self.assertEqual(result.history[-1].applied_sweep_dts, [0.05, 0.05])
        self.assertEqual(result.history[-1].attempted_sweeps, 3)

    def test_error_rejection_does_not_apply_probe_circuits(self):
        result = self.run_one(0.1, min_dt=0.1, step_error_tolerance=1e-12)
        self.assertEqual(result.status, "step_underflow")
        self.assertEqual(result.trials[0].reason, "step_error")
        self.assertEqual(result.history[-1].time, 0)
        self.assertEqual(result.to_dict()["accepted_sweeps"], 0)
        self.assertEqual(result.to_dict()["evaluated_blocks"], 6)
        np.testing.assert_allclose(result.state.data, Statevector(self.initial).data)

    def test_every_accepted_estimate_meets_budget_and_work_is_complete(self):
        result = run_adaptive_qite(
            self.H, self.initial, 0.6, initial_dt=0.3, controller="step_doubling",
            step_error_tolerance=1e-5,
        )
        self.assertEqual(result.status, "total_time")
        self.assertTrue(any(not t.accepted for t in result.trials))
        for trial in result.trials:
            if trial.accepted:
                self.assertLessEqual(trial.step_error_estimate, 1e-5)
        data = result.to_dict()
        self.assertEqual(data["attempted_sweeps"], 3 * len(result.trials))
        self.assertEqual(data["linear_solves"], 6 * len(result.trials))
        self.assertEqual(data["accepted_sweeps"], 2 * (len(result.history) - 1))
        self.assertTrue(any(t.proposal.source == "rejection_halving" for t in result.trials))

    def test_first_order_local_estimate_scales_quadratically(self):
        errors = [self.run_one(dt, step_error_tolerance=1).trials[0].step_error_estimate
                  for dt in (0.08, 0.04, 0.02)]
        self.assertTrue(all(error > 0 for error in errors))
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(fine / coarse, 0.20)
            self.assertLess(fine / coarse, 0.30)

    def test_estimate_matches_fine_local_error_in_smooth_small_step_limit(self):
        result = self.run_one(0.001, step_error_tolerance=1)
        exact = ExactImaginaryTime(self.H.to_matrix()).evolve(Statevector(self.initial).data, 0.001)
        actual = projective_distance(result.state.data, exact)
        ratio = result.trials[0].step_error_estimate / actual
        self.assertGreater(ratio, 0.95)
        self.assertLess(ratio, 1.05)

    def test_tighter_tolerance_improves_trajectory_on_smooth_example(self):
        exact = ExactImaginaryTime(self.H.to_matrix()).evolve(Statevector(self.initial).data, 0.5)
        errors, costs = [], []
        for tolerance in (1e-3, 1e-5):
            result = run_adaptive_qite(
                self.H, self.initial, 0.5, initial_dt=0.2,
                controller="step_doubling", step_error_tolerance=tolerance,
            )
            errors.append(projective_distance(result.state.data, exact))
            costs.append(result.to_dict()["linear_solves"])
        self.assertLess(errors[1], errors[0])
        self.assertGreater(costs[1], costs[0])

    def test_zero_estimate_does_not_certify_projection_accuracy(self):
        bell = QuantumCircuit(2)
        bell.h(0)
        bell.cx(0, 1)
        result = run_adaptive_qite(
            SparsePauliOp("IZ"), bell, 0.1, domain_radius=0,
            controller="step_doubling", step_error_tolerance=1e-8,
        )
        self.assertEqual(result.trials[0].step_error_estimate, 0)
        self.assertAlmostEqual(result.history[-1].residual_norm, 1)
        exact = ExactImaginaryTime(SparsePauliOp("IZ").to_matrix()).evolve(Statevector(bell).data, 0.1)
        self.assertGreater(projective_distance(result.state.data, exact), 0.09)

    def test_proposal_constraints_explain_nonbinding_geometric_budget(self):
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 0.5,
            initial_dt=0.01, max_dt=0.02, target_rotation=1,
            controller="fubini_study", max_steps=3,
        )
        self.assertEqual(result.trials[0].proposal.source, "initial")
        self.assertEqual(result.trials[1].proposal.constraints, ["growth_limit"])
        self.assertEqual(result.trials[2].proposal.constraints, ["growth_limit", "max_dt"])
        self.assertTrue(all(t.max_substep_fs_path_length < 1 for t in result.trials))

    def test_invalid_tolerance_is_rejected(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_one(0.1, step_error_tolerance=value)

    def test_energy_safeguard_still_checks_fine_candidate(self):
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 6,
            initial_dt=6, min_dt=6, max_dt=6, controller="step_doubling",
            step_error_tolerance=1,
        )
        self.assertEqual(result.status, "step_underflow")
        self.assertEqual(result.trials[0].rejection_reasons, ["energy_increase"])
        self.assertLess(result.trials[0].step_error_estimate, 1)
        self.assertGreater(result.trials[0].energy_change, 0)
        np.testing.assert_allclose(result.state.data, [1, 0])


if __name__ == "__main__":
    unittest.main()
