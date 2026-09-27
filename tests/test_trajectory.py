import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.linalg import expm

from adaptive_qite import run_adaptive_qite
from trajectory import ExactImaginaryTime, TrajectoryReferences, projective_distance


class TrajectoryTests(unittest.TestCase):
    def test_projective_metric_phase_and_small_angles(self):
        state = np.array([1., 0.], dtype=complex)
        for angle in (0, 1e-12, 1e-7, 0.4, np.pi / 2):
            other = np.exp(0.3j) * np.array([np.cos(angle), np.sin(angle)])
            self.assertAlmostEqual(projective_distance(state, other), angle, delta=5e-16)
        with self.assertRaises(ValueError):
            projective_distance(state, 2 * state)

    def test_exact_reference_matches_dense_exponential_and_energy_shift(self):
        H = SparsePauliOp.from_list([("X", 0.7), ("Z", 0.3)]).to_matrix()
        state = np.array([1, 1j]) / np.sqrt(2)
        reference = ExactImaginaryTime(H)
        for time in (0, 0.01, 1):
            exact = expm(-time * H) @ state
            exact /= np.linalg.norm(exact)
            np.testing.assert_allclose(reference.evolve(state, time), exact, atol=1e-12)
            shifted = ExactImaginaryTime(H + 2000 * np.eye(2)).evolve(state, time)
            self.assertLess(projective_distance(shifted, exact), 1e-12)
        self.assertAlmostEqual(np.linalg.norm(reference.evolve(state, 1e6)), 1)

    def test_exact_reference_preserves_excited_eigenstate_without_ground_overlap(self):
        state = np.array([1, 0])
        reference = ExactImaginaryTime(np.diag([1., -1.]))
        np.testing.assert_allclose(reference.evolve(state, 1e6), state)

    def test_exact_trajectory_is_not_the_ground_state_at_finite_time(self):
        H = SparsePauliOp("Z")
        initial = Statevector.from_label("+")
        references = TrajectoryReferences(H, initial)
        state = Statevector(references.exact.evolve(initial.data, 0.1))
        point = references.advance(0.1, [0.1], state)
        self.assertLess(point["qite_vs_exact_fs_distance"], 1e-15)
        self.assertGreater(state.expectation_value(H).real - (-1), 0.5)

    def test_split_reference_uses_stored_order_and_variable_intervals(self):
        H = SparsePauliOp.from_list([("X", 0.7), ("Z", 0.3), ("I", 3)])
        initial = Statevector.from_label("0")
        references = TrajectoryReferences(H, initial)
        manual = initial.data.copy()
        time = 0.0
        for dt in (0.1, 0.03, 0.08):
            time += dt
            for term in H:
                manual = expm(-dt * term.to_matrix()) @ manual
                manual /= np.linalg.norm(manual)
            point = references.advance(time, [dt], Statevector(manual))
            self.assertLess(point["qite_vs_split_fs_distance"], 1e-14)
            self.assertAlmostEqual(point["qite_vs_exact_fs_distance"],
                                   point["split_vs_exact_fs_distance"], delta=1e-14)
        reversed_terms = SparsePauliOp.from_list(list(reversed(H.to_list())))
        reversed_ref = TrajectoryReferences(reversed_terms, initial)
        reversed_ref.advance(time, [0.1, 0.03, 0.08], initial)
        self.assertGreater(projective_distance(references.split_state, reversed_ref.split_state), 1e-4)

    def test_split_error_decreases_with_step_and_commuting_split_is_exact(self):
        initial = Statevector.from_label("0")
        H = SparsePauliOp.from_list([("X", 0.7), ("Z", 0.3)])
        errors = []
        for n in (4, 8, 16):
            refs = TrajectoryReferences(H, initial)
            point = refs.advance(0.4, [0.4 / n] * n, initial)
            errors.append(point["split_vs_exact_fs_distance"])
        self.assertLess(errors[1], 0.6 * errors[0])
        self.assertLess(errors[2], 0.6 * errors[1])
        refs = TrajectoryReferences(SparsePauliOp.from_list([("X", 0.7), ("X", 0.3)]), initial)
        point = refs.advance(0.4, [0.1, 0.3], initial)
        self.assertLess(point["split_vs_exact_fs_distance"], 1e-14)

    def test_full_and_restricted_domain_errors_are_distinguishable(self):
        initial = QuantumCircuit(2)
        initial.h(0)
        initial.cx(0, 1)
        H = SparsePauliOp("IZ")
        errors = []
        for radius in (0, 2):
            result = run_adaptive_qite(H, initial, 0.1, initial_dt=0.01,
                                       domain_radius=radius, controller="fixed")
            refs = TrajectoryReferences(H, Statevector(initial))
            point = refs.advance(result.history[-1].time,
                                 [p.dt for p in result.history[1:]], result.state)
            errors.append(point["qite_vs_exact_fs_distance"])
            self.assertLess(point["split_vs_exact_fs_distance"], 1e-14)
        self.assertGreater(errors[0], 0.09)
        self.assertLess(errors[1], 1e-3)

    def test_reference_validation(self):
        with self.assertRaises(ValueError):
            ExactImaginaryTime(np.array([[0, 1j], [1j, 0]]))
        ref = ExactImaginaryTime(np.eye(2))
        for time in (-1, float("nan")):
            with self.assertRaises(ValueError):
                ref.evolve(np.array([1., 0.]), time)
        refs = TrajectoryReferences(SparsePauliOp("X"), Statevector.from_label("0"))
        with self.assertRaisesRegex(ValueError, "schedule"):
            refs.advance(0.2, [0.1], Statevector.from_label("0"))


if __name__ == "__main__":
    unittest.main()
