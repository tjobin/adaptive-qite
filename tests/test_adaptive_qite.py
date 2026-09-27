import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.linalg import expm

from adaptive_qite import (
    adaptive_qite_step, get_active_and_domain_qubits, get_pauli_basis,
    run_adaptive_qite, solve_vectorized,
)


class LinearSystemTests(unittest.TestCase):
    def solve(self, state, H, **kwargs):
        rho = np.outer(state.data, state.data.conj())
        return solve_vectorized(get_pauli_basis(state.num_qubits)[1],
                                H.to_matrix(), rho, **kwargs)

    def test_factor_and_sign(self):
        solution = self.solve(Statevector.from_label("0"), SparsePauliOp("X"))
        np.testing.assert_allclose(solution.coefficients, [0, 0, -1, 0], atol=1e-12)
        self.assertEqual(solution.diagnostics.rank, 3)
        self.assertLess(solution.diagnostics.force_residual_norm, 1e-12)
        self.assertLess(solution.diagnostics.tangent_residual_norm, 1e-7)

    def test_full_domain_complex_tangent(self):
        rng = np.random.default_rng(7)
        data = rng.normal(size=4) + 1j * rng.normal(size=4)
        state = Statevector(data / np.linalg.norm(data))
        H = SparsePauliOp.from_list([("XY", 0.7), ("ZI", -0.3), ("II", 2)])
        solution = self.solve(state, H)
        A = np.einsum("i,ijk->jk", solution.coefficients, get_pauli_basis(2)[1])
        target = -(H.to_matrix() @ state.data - state.expectation_value(H) * state.data)
        np.testing.assert_allclose(-1j * A @ state.data, target, atol=1e-12)

    def test_pure_four_qubit_rank(self):
        state = Statevector.from_label("0000")
        solution = self.solve(state, SparsePauliOp("IIIX"))
        self.assertEqual(solution.diagnostics.rank, 31)
        self.assertEqual(solution.diagnostics.dimension, 256)
        self.assertAlmostEqual(solution.diagnostics.retained_condition_number, 2)

    def test_cutoff_and_mixed_domain_residual_are_visible(self):
        solution = solve_vectorized(get_pauli_basis(1)[1],
                                    SparsePauliOp("X").to_matrix(),
                                    np.diag([0.7, 0.3]))
        self.assertEqual(solution.diagnostics.rank, 4)
        self.assertAlmostEqual(solution.diagnostics.tangent_residual_norm, np.sqrt(0.84))
        truncated = self.solve(Statevector.from_label("0"), SparsePauliOp("X"),
                               solver_atol=3)
        self.assertEqual(truncated.diagnostics.rank, 0)
        self.assertIsNone(truncated.diagnostics.retained_condition_number)
        self.assertAlmostEqual(truncated.diagnostics.tangent_residual_norm, 1)

    def test_bad_shapes_and_cutoffs_raise(self):
        with self.assertRaises(ValueError):
            solve_vectorized(get_pauli_basis(1)[1], np.eye(2), np.eye(4))
        with self.assertRaises(ValueError):
            self.solve(Statevector.from_label("0"), SparsePauliOp("X"), solver_rtol=-1)
        with self.assertRaises(ValueError):
            self.solve(Statevector.from_label("0"), SparsePauliOp("X", coeffs=[np.nan]))


class SweepTests(unittest.TestCase):
    def test_correct_small_step_and_no_input_mutation(self):
        qc = QuantumCircuit(1)
        sweep = adaptive_qite_step(qc, SparsePauliOp("X"), 1e-6)
        np.testing.assert_allclose((sweep.state.data - [1, 0]) / 1e-6,
                                   [0, -1], atol=1e-6)
        self.assertEqual(len(qc.data), 0)
        np.testing.assert_allclose(Statevector(sweep.circuit).data, sweep.state.data)

    def test_coefficient_is_not_projective_speed(self):
        single = adaptive_qite_step(QuantumCircuit(1), SparsePauliOp("X"), 0.1)
        spectator = adaptive_qite_step(QuantumCircuit(2), SparsePauliOp("IX"), 0.1)
        self.assertAlmostEqual(single.max_fs_speed, 1)
        self.assertAlmostEqual(spectator.max_fs_speed, 1)
        self.assertAlmostEqual(single.max_coefficient, 1)
        self.assertAlmostEqual(spectator.max_coefficient, 0.5)

    def test_noncontiguous_qubits_and_little_endian_order(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.h(1)
        qc.ry(0.2, 2)
        H = SparsePauliOp("ZIX")
        state = Statevector(qc).data
        exact = expm(-1e-5 * H.to_matrix()) @ state
        exact /= np.linalg.norm(exact)
        sweep = adaptive_qite_step(qc, H, 1e-5, domain_radius=0)
        self.assertEqual(sweep.domain_sizes, [2])
        np.testing.assert_allclose(sweep.state.data, exact, atol=1e-9)
        active, domain = get_active_and_domain_qubits(H, 3, 0)
        self.assertEqual(active, [0, 2])
        self.assertEqual(domain, [0, 2])


class EvolutionTests(unittest.TestCase):
    def run_x(self, **kwargs):
        return run_adaptive_qite(SparsePauliOp("X"), Statevector.from_label("0"),
                                 **kwargs)

    def test_stationary_does_not_mean_ground_state(self):
        result = run_adaptive_qite(SparsePauliOp("Z"), Statevector.from_label("0"), 1)
        self.assertEqual(result.status, "stationary")
        self.assertEqual(result.energies, [1])
        self.assertEqual(result.trials, [])

    def test_small_energy_decrease_is_not_false_convergence(self):
        result = self.run_x(total_time=1, initial_dt=1e-7, min_dt=1e-9, max_steps=1)
        self.assertEqual(result.status, "step_cap")
        self.assertEqual(len(result.history), 2)
        self.assertGreater(result.trials[0].energy_change, -1e-5)
        self.assertGreater(result.history[-1].residual_norm, 0.99)

    def test_projection_stall_is_not_stationarity(self):
        state = QuantumCircuit(2)
        state.h(0)
        state.cx(0, 1)
        result = run_adaptive_qite(SparsePauliOp("IZ"), state, 1,
                                   max_steps=2, domain_radius=0)
        self.assertEqual(result.status, "step_cap")
        self.assertAlmostEqual(result.history[-1].residual_norm, 1)
        self.assertAlmostEqual(result.trials[0].solves[0].tangent_residual_norm, 1)

    def test_coefficient_controller_retains_delayed_smoothed_proposal(self):
        result = self.run_x(total_time=0.5, initial_dt=0.2, max_steps=2,
                            target_rotation=0.01, controller="coefficient")
        np.testing.assert_allclose([point.dt for point in result.history], [0, 0.2, 0.1])
        self.assertTrue(result.trials[0].accepted)
        self.assertGreater(result.trials[0].max_substep_fs_path_length, 0.01)

    def test_final_remainder_may_be_below_min_dt(self):
        result = self.run_x(total_time=0.15, initial_dt=0.1, min_dt=0.1,
                            max_dt=0.1, controller="fixed")
        self.assertEqual(result.status, "total_time")
        np.testing.assert_allclose([p.dt for p in result.history], [0, 0.1, 0.05])
        self.assertEqual(result.history[-1].time, 0.15)

    def test_fixed_step_is_really_fixed_even_when_energy_increases(self):
        result = self.run_x(total_time=2, initial_dt=2, max_dt=2, controller="fixed")
        self.assertEqual(len(result.trials), 1)
        self.assertTrue(result.trials[0].accepted)
        self.assertGreater(result.trials[0].energy_change, 0)

    def test_backtracking_accounts_for_rejected_work(self):
        result = self.run_x(total_time=2, initial_dt=2, max_dt=2,
                            max_steps=1, controller="backtracking")
        self.assertFalse(result.trials[0].accepted)
        self.assertEqual(result.trials[0].reason, "energy_increase")
        self.assertEqual(len(result.trials), 2)
        self.assertEqual(result.history[-1].linear_solves, 2)
        self.assertEqual(result.to_dict()["evaluated_blocks"], 2)
        self.assertEqual(result.to_dict()["accepted_blocks"], 1)
        self.assertEqual(result.to_dict()["energy_evaluations"], 3)
        np.testing.assert_allclose(Statevector(result.circuit).data, result.state.data)

    def test_underflow_is_not_convergence_and_rejected_state_is_not_applied(self):
        result = self.run_x(total_time=1, initial_dt=0.5, min_dt=0.5, max_dt=0.5,
                            target_rotation=1e-6, controller="fubini_study")
        self.assertEqual(result.status, "step_underflow")
        self.assertEqual(len(result.history), 1)
        self.assertEqual(result.to_dict()["linear_solves"], 1)
        self.assertEqual(result.to_dict()["evaluated_blocks"], 1)
        self.assertEqual(result.to_dict()["accepted_blocks"], 0)
        np.testing.assert_allclose(result.state.data, [1, 0])

    def test_fs_bound_applies_to_every_accepted_substep(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.3)])
        result = run_adaptive_qite(H, Statevector.from_label("0"), 0.6,
                                   initial_dt=0.5, controller="fubini_study",
                                   target_rotation=0.03)
        self.assertTrue(any(not t.accepted for t in result.trials))
        for trial in result.trials:
            if trial.accepted:
                self.assertLessEqual(trial.max_substep_fs_path_length, 0.03 * (1 + 1e-12))
            self.assertLessEqual(trial.sweep_fs_distance, trial.sweep_fs_path_length + 1e-7)

    def test_identity_shift_invariance(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.2)])
        shifted = H + SparsePauliOp("I", coeffs=[4])
        state = Statevector.from_label("0")
        a = run_adaptive_qite(H, state, 0.4, controller="fubini_study")
        b = run_adaptive_qite(shifted, state, 0.4, controller="fubini_study")
        np.testing.assert_allclose(a.state.data, b.state.data, atol=1e-12)
        np.testing.assert_allclose(np.array(b.energies) - a.energies, 4, atol=1e-12)

    def test_first_order_convergence_to_normalized_ite(self):
        H = SparsePauliOp.from_list([("X", 1), ("Z", 0.7)])
        state = Statevector.from_label("0")
        exact = expm(-0.4 * H.to_matrix()) @ state.data
        exact /= np.linalg.norm(exact)
        errors = []
        for dt in (0.1, 0.05, 0.025):
            result = run_adaptive_qite(H, state, 0.4, controller="fixed", initial_dt=dt)
            errors.append(np.linalg.norm(result.state.data - exact))
        self.assertLess(errors[1], 0.6 * errors[0])
        self.assertLess(errors[2], 0.6 * errors[1])

    def test_save_records_all_parameters_and_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new" / "run.json"
            result = self.run_x(total_time=0.2, filename=path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], result.status)
            self.assertEqual(data["config"]["units"]["imaginary_time"], "1/Eh")
            self.assertEqual(data["history"][0]["dt"], 0)
            self.assertEqual(len(data["trials"]), len(result.trials))

    def test_invalid_inputs_raise(self):
        for kwargs in ({"initial_dt": 0}, {"min_dt": -1}, {"max_steps": 0},
                       {"controller": "unknown"}, {"domain_radius": -1},
                       {"solver_atol": float("nan")}, {"residual_tolerance": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_x(total_time=1, **kwargs)
        with self.assertRaises(ValueError):
            run_adaptive_qite(SparsePauliOp("X", coeffs=[1j]),
                              Statevector.from_label("0"), 1)


if __name__ == "__main__":
    unittest.main()
