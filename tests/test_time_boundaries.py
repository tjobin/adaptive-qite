import math
import unittest
from unittest.mock import patch

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector

from adaptive_qite import _endpoint_step, run_adaptive_qite
import adaptive_qite


class TimeBoundaryTests(unittest.TestCase):
    def check_fixed(self, total, dt, steps, *, min_dt=1e-6, max_steps=2000):
        result = run_adaptive_qite(
            SparsePauliOp("X", coeffs=[0.01]), Statevector.from_label("0"),
            total, initial_dt=dt, min_dt=min_dt, max_dt=max(0.5, dt),
            max_steps=max_steps, controller="fixed", residual_tolerance=0,
        )
        self.assertEqual(result.status, "total_time")
        self.assertEqual(len(result.trials), steps)
        self.assertEqual(result.history[-1].time, total)
        dts = [point.dt for point in result.history[1:]]
        self.assertLessEqual(abs(math.fsum(dts) - total), 2 * math.ulp(total))
        self.assertTrue(all(point.dt > 0 for point in result.history[1:]))
        self.assertTrue(all(b.time > a.time for a, b in zip(result.history, result.history[1:])))
        angle = 0.0
        for h in dts:
            angle += 0.01 * h * np.cos(2 * angle)
        np.testing.assert_allclose(result.state.data, [np.cos(angle), -np.sin(angle)], atol=1e-12)
        np.testing.assert_allclose(Statevector(result.circuit).data, result.state.data, atol=1e-12)
        work = result.to_dict()
        self.assertEqual(work["attempted_trials"], steps)
        self.assertEqual(work["attempted_sweeps"], steps)
        self.assertEqual(work["linear_solves"], steps)
        self.assertEqual(work["energy_evaluations"], steps + 1)
        self.assertEqual(work["accepted_blocks"], steps)
        return result

    def test_exact_binary_intervals(self):
        self.check_fixed(0.5, 0.125, 4)

    def test_decimal_accumulation_does_not_create_a_remainder_sweep(self):
        for total, dt, steps in ((0.5, 0.05, 10), (50, 0.05, 1000), (0.3, 0.1, 3)):
            with self.subTest(total=total, dt=dt):
                self.check_fixed(total, dt, steps)

    def test_genuine_remainder_is_evolved(self):
        result = self.check_fixed(0.53, 0.05, 11)
        self.assertAlmostEqual(result.history[-1].dt, 0.03)
        self.assertIn("final_time_clip", result.trials[-1].time_constraints)

    def test_remainder_smaller_than_minimum(self):
        result = self.check_fixed(0.15, 0.1, 2, min_dt=0.1)
        self.assertAlmostEqual(result.history[-1].dt, 0.05)

    def test_zero_time_performs_no_work(self):
        self.check_fixed(0, 0.1, 0)

    def test_small_positive_time_is_not_discarded(self):
        for time in (1e-20, 1e-100, 1e-300):
            with self.subTest(time=time):
                result = self.check_fixed(time, 0.1, 1)
                self.assertNotEqual(result.state.data[1], 0)

    def test_adjacent_endpoints_adjust_the_evolved_last_step(self):
        for total in (np.nextafter(0.5, 0), np.nextafter(0.5, 1)):
            with self.subTest(total=total):
                result = self.check_fixed(total, 0.125, 4)
                self.assertEqual(result.history[-1].dt, total - 0.375)
        result = self.check_fixed(np.nextafter(0.5, 1), 0.125, 4)
        self.assertIn("endpoint_roundoff", result.trials[-1].time_constraints)

    def test_resolvable_remainder_is_not_snapped_away(self):
        total = 0.5 + 32 * math.ulp(0.5)
        result = self.check_fixed(total, 0.125, 5)
        self.assertEqual(result.history[-1].dt, total - 0.5)
        dt, _ = _endpoint_step(np.nextafter(0.5, 0), 1e-20, 0.5)
        self.assertEqual(dt, 1e-20)

    def test_total_time_wins_when_reached_exactly_at_step_cap(self):
        self.check_fixed(0.5, 0.05, 10, max_steps=10)
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 0.5,
            initial_dt=0.05, max_steps=9, controller="fixed", residual_tolerance=0,
        )
        self.assertEqual(result.status, "step_cap")
        self.assertAlmostEqual(result.history[-1].time, 0.45)
        self.assertEqual(len(result.trials), 9)

    def test_rejecting_endpoint_trial_does_not_advance_state_or_time(self):
        result = run_adaptive_qite(
            SparsePauliOp("X"), Statevector.from_label("0"), 0.08,
            initial_dt=0.1, controller="fubini_study", target_rotation=0.02,
            residual_tolerance=0,
        )
        self.assertEqual(result.status, "total_time")
        self.assertFalse(result.trials[0].accepted)
        self.assertEqual(result.trials[0].dt, 0.08)
        for trial in result.trials[:3]:
            self.assertEqual(trial.time, 0)
        self.assertEqual(result.history[-1].time, 0.08)
        self.assertEqual(result.to_dict()["linear_solves"], len(result.trials))
        self.assertGreater(len(result.trials), len(result.history) - 1)
        angle = 0.0
        for point in result.history[1:]:
            angle += point.dt * np.cos(2 * angle)
        np.testing.assert_allclose(result.state.data, [np.cos(angle), -np.sin(angle)], atol=1e-12)

    def test_unrepresentable_halves_are_an_explicit_failure(self):
        tiny = float(np.nextafter(0, 1))
        for total in (tiny, 3 * tiny):
            with self.subTest(total=total):
                result = run_adaptive_qite(
                    SparsePauliOp("X"), Statevector.from_label("0"), total,
                    initial_dt=total, min_dt=tiny, controller="step_doubling",
                )
                self.assertEqual(result.status, "time_resolution")
                self.assertEqual(result.trials, [])
                self.assertEqual(result.history[-1].time, 0)

    def test_nonadvancing_clock_stops_before_another_sweep(self):
        original = adaptive_qite._sweep

        def force_shrinking_proposals(*args, **kwargs):
            sweep = original(*args, **kwargs)
            sweep.max_coefficient = 1e100
            return sweep

        with patch.object(adaptive_qite, "_sweep", side_effect=force_shrinking_proposals) as sweep:
            result = run_adaptive_qite(
                SparsePauliOp("X", coeffs=[0.01]), Statevector.from_label("0"), 3,
                initial_dt=1, max_dt=1, min_dt=1e-100, residual_tolerance=0,
                max_steps=100, controller="coefficient",
            )
        self.assertEqual(result.status, "time_resolution")
        self.assertLess(result.history[-1].time, 3)
        self.assertLess(len(result.trials), 100)
        self.assertEqual(sweep.call_count, len(result.trials))
        self.assertTrue(all(b.time > a.time for a, b in zip(result.history, result.history[1:])))
        np.testing.assert_allclose(Statevector(result.circuit).data, result.state.data, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
