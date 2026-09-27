from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from adaptive_qite import run_adaptive_qite
from molecular_problem import content_digest, load_molecular_problem

FIXTURES = Path(__file__).parent / "fixtures"
EQUILIBRIUM = FIXTURES / "h2_sto3g_r0.741_000.json"


class PortableProblemTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(EQUILIBRIUM.read_text(encoding="utf-8"))

    def load_changed(self, record, resign=False):
        if resign:
            record["sha256"] = content_digest(record["content"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "problem.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            return load_molecular_problem(path)

    def test_roundtrip_preserves_term_order_and_digest(self):
        original = load_molecular_problem(EQUILIBRIUM)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new" / "problem.json"
            original.save(path)
            loaded = load_molecular_problem(path)
        self.assertEqual(original.digest, loaded.digest)
        self.assertEqual(original.content, loaded.content)
        self.assertEqual(original.hamiltonian.to_list(), loaded.hamiltonian.to_list())

    def test_all_real_fixtures_revalidate_without_pyscf(self):
        energies = [-1.1372744055294395, -0.948641112176, -0.933631844558]
        files = sorted(FIXTURES.glob("*.json"))
        self.assertEqual(len(files), 3)
        for path, energy in zip(files, energies):
            with self.subTest(path=path):
                problem = load_molecular_problem(path)
                self.assertAlmostEqual(problem.reference.energy, energy, places=10)
                validation = problem.content["validation"]
                self.assertLess(validation["absolute_errors"]["mapped_vs_casci_Eh"], 1e-9)
                self.assertLess(validation["fci_residual_Eh"], 1e-9)

    def test_tampering_is_rejected(self):
        self.record["content"]["hamiltonian"][0][1] += 0.1
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load_changed(self.record)

    def test_schema_units_and_mapping_are_not_silently_guessed(self):
        record = deepcopy(self.record)
        record["content"]["schema_version"] = 2
        with self.assertRaises(ValueError):
            self.load_changed(record, resign=True)
        for field, value in (("units", {"energy": "eV", "geometry": "angstrom"}),
                             ("mapper", "ParityMapper"), ("spin_orbital_order", "interleaved"),
                             ("num_particles", [2, 1]), ("active_orbitals", [0, 0])):
            record = deepcopy(self.record)
            record["content"]["model"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load_changed(record, resign=True)

    def test_invalid_initial_state_and_complex_or_nonfinite_hamiltonian(self):
        for bitstring in ("0000", "010", "XYXY"):
            record = deepcopy(self.record)
            record["content"]["initial_bitstring"] = bitstring
            with self.assertRaises(ValueError):
                self.load_changed(record, resign=True)
        for coefficient in (float("nan"), "0.5", [0.5, 0.1]):
            record = deepcopy(self.record)
            record["content"]["hamiltonian"][0][1] = coefficient
            with self.assertRaises(ValueError):
                self.load_changed(record, resign=True)

    def test_false_validation_or_mismatched_integrals_are_rejected(self):
        for key, value in (("scf_converged", False), ("casci_converged", False),
                           ("casci_total_energy_Eh", 0), ("fci_residual_Eh", 1),
                           ("energy_tolerance_Eh", 1)):
            record = deepcopy(self.record)
            record["content"]["validation"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load_changed(record, resign=True)
        self.record["content"]["integrals"]["one_body_Eh"][0][0] += 0.01
        with self.assertRaisesRegex(ValueError, "integrals"):
            self.load_changed(self.record, resign=True)

    def test_missing_and_duplicate_keys_are_errors(self):
        del self.record["content"]["model"]["units"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.load_changed(self.record, resign=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "problem.json"
            path.write_text('{"sha256": "a", "sha256": "b"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_molecular_problem(path)

    def test_mutation_after_validation_cannot_be_saved(self):
        problem = load_molecular_problem(EQUILIBRIUM)
        problem.content["model"]["geometry"] = "changed"
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "changed"):
            problem.save(Path(tmp) / "problem.json")

    def test_runtime_never_imports_pyscf(self):
        script = """
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'pyscf' or name.startswith('pyscf.'):
        raise AssertionError('Runtime imported PySCF')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from main import parse_args, run_benchmark
run_benchmark(parse_args(['--problems', sys.argv[1], '--total-time', '0.05',
                         '--controllers', 'fixed', '--output', sys.argv[2]]))
assert not any(n == 'pyscf' or n.startswith('pyscf.') for n in sys.modules)
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-c", script, str(EQUILIBRIUM.resolve()), tmp],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_real_h2_qite_approaches_exact_ite_as_step_decreases(self):
        problem = load_molecular_problem(EQUILIBRIUM)
        state = Statevector(problem.initial_circuit).data
        target = expm(-0.2 * problem.hamiltonian.to_matrix()) @ state
        target /= np.linalg.norm(target)
        errors = []
        for dt in (0.02, 0.01):
            result = run_adaptive_qite(problem.hamiltonian, problem.initial_circuit,
                                       0.2, initial_dt=dt, controller="fixed", domain_radius=4)
            phase = np.vdot(target, result.state.data)
            aligned = result.state.data * np.exp(-1j * np.angle(phase))
            errors.append(np.linalg.norm(aligned - target))
        self.assertLess(errors[1], 0.6 * errors[0])


if __name__ == "__main__":
    unittest.main()
