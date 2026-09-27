"""Explicit Linux/PySCF integration suite; never replaced with synthetic chemistry."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pyscf import lib, mcscf
from qiskit.quantum_info import Statevector

from molecular_problem import load_molecular_problem
from state_and_hamiltonian import generate_molecular_problem

lib.num_threads(1)
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class RealChemistryTests(unittest.TestCase):
    def test_h2_equilibrium_and_stretched_bonds(self):
        for distance, filename in ((0.741, "h2_sto3g_r0.741_000.json"),
                                   (2.0, "h2_sto3g_r2_001.json"),
                                   (3.0, "h2_sto3g_r3_002.json")):
            with self.subTest(distance=distance):
                problem = generate_molecular_problem(f"H 0 0 0; H 0 0 {distance}")
                fixture = load_molecular_problem(FIXTURES / filename)
                self.assertAlmostEqual(problem.reference.energy, fixture.reference.energy, places=9)
                validation = problem.content["validation"]
                self.assertTrue(validation["scf_converged"])
                self.assertTrue(validation["casci_converged"])
                self.assertLess(max(validation["absolute_errors"].values()), 1e-9)
                self.assertLess(validation["fci_residual_Eh"], 1e-9)
                np.testing.assert_allclose(problem.hamiltonian.to_matrix(),
                                           fixture.hamiltonian.to_matrix(), atol=1e-9, rtol=0)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "problem.json"
                    problem.save(path)
                    self.assertEqual(load_molecular_problem(path).digest, problem.digest)

    def test_frozen_core_lih_offsets_and_active_space(self):
        problem = generate_molecular_problem("Li 0 0 0; H 0 0 1.595",
                                             n_elec=(1, 1), n_activeorbs=2)
        self.assertEqual(problem.model["active_orbitals"], [1, 2])
        self.assertEqual(problem.model["frozen_core_orbitals"], [0])
        self.assertGreater(abs(problem.model["energy_offsets_Eh"]["ActiveSpaceTransformer"]), 1)
        self.assertLess(max(problem.content["validation"]["absolute_errors"].values()), 1e-9)
        self.assertLess(problem.reference.populations(Statevector(problem.initial_circuit))[0], 1e-12)

    def test_actual_scf_nonconvergence_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "RHF did not converge"):
            generate_molecular_problem("Li 0 0 0; H 0 0 1.595", scf_max_cycles=1)

    def test_unconverged_casci_is_rejected(self):
        original = mcscf.casci.CASCI.kernel

        def mark_unconverged(cas, *args, **kwargs):
            result = original(cas, *args, **kwargs)
            cas.converged = False
            return result

        with patch.object(mcscf.casci.CASCI, "kernel", mark_unconverged):
            with self.assertRaisesRegex(RuntimeError, "CASCI/FCI did not converge"):
                generate_molecular_problem("H 0 0 0; H 0 0 0.741")

    def test_invalid_chemistry_settings_raise(self):
        for kwargs in ({"spin": 1}, {"n_elec": 3}, {"n_activeorbs": 10},
                       {"scf_tolerance": float("nan")}, {"fci_tolerance": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_molecular_problem("H 0 0 0; H 0 0 0.741", **kwargs)


if __name__ == "__main__":
    unittest.main()
