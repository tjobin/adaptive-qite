import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper, JordanWignerMapper, ParityMapper,
)
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.problems import ElectronicBasis, ElectronicStructureProblem

from main import parse_args, run_benchmark
from state_and_hamiltonian import build_hamiltonian_and_state
from utils import get_exact_ground_energy, get_sector_reference


def model_problem():
    energy = ElectronicEnergy.from_raw_integrals(
        np.array([[-1.0, 0.2], [0.2, 0.3]]), np.zeros((2, 2, 2, 2)),
    )
    energy.nuclear_repulsion_energy = 0.7
    energy.constants["test_offset"] = 0.2
    problem = ElectronicStructureProblem(energy)
    problem.basis = ElectronicBasis.MO
    problem.num_particles = (1, 1)
    problem.num_spatial_orbitals = 2
    problem.orbital_occupations = np.array([1.0, 0.0])
    problem.orbital_occupations_b = np.array([1.0, 0.0])
    return problem


class SectorReferenceTests(unittest.TestCase):
    def test_unrestricted_and_particle_sector_minima_differ(self):
        mapper = JordanWignerMapper()
        H = mapper.map(FermionicOp({"+_0 -_0": -1, "+_1 -_1": -1},
                                  num_spin_orbitals=2))
        self.assertAlmostEqual(get_exact_ground_energy(H), -2)
        reference = get_sector_reference(H, 1, (1, 0), mapper)
        self.assertAlmostEqual(reference.energy, -1)
        self.assertEqual(reference.sector_basis.shape, (4, 1))
        np.testing.assert_allclose(reference.populations(Statevector.from_label("01")), [0, 1])
        np.testing.assert_allclose(reference.populations(Statevector.from_label("11")), [1, 0])

    def test_mapping_independence(self):
        problem = model_problem()
        energies = []
        for mapper in (JordanWignerMapper(), BravyiKitaevMapper(), ParityMapper((1, 1))):
            H = mapper.map(problem.hamiltonian.second_q_op())
            reference = get_sector_reference(H, 2, (1, 1), mapper)
            energies.append(reference.energy)
        np.testing.assert_allclose(energies, energies[0], atol=1e-12)

    def test_degenerate_ground_space_population(self):
        reference = get_sector_reference(SparsePauliOp("IIII", coeffs=[0]),
                                         2, (1, 0), JordanWignerMapper())
        self.assertEqual(reference.ground_states.shape[1], 2)
        np.testing.assert_allclose(reference.populations(Statevector.from_label("0010")), [0, 1])

    def test_nonconserving_hamiltonian_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not conserve"):
            get_sector_reference(SparsePauliOp("IX"), 1, (1, 0), JordanWignerMapper())

    def test_impossible_sector_is_rejected(self):
        with self.assertRaises(ValueError):
            get_sector_reference(SparsePauliOp("II"), 1, (2, 0), JordanWignerMapper())

    def test_leakage_is_not_postselected_away(self):
        H = SparsePauliOp.from_list([("IZ", 0.5), ("ZI", 0.5)])
        reference = get_sector_reference(H, 1, (1, 0), JordanWignerMapper())
        state = Statevector([0, np.sqrt(0.7), 0, np.sqrt(0.3)])
        leakage, population = reference.populations(state)
        self.assertAlmostEqual(leakage, 0.3)
        self.assertAlmostEqual(population, 0.7)


class MolecularPipelineTests(unittest.TestCase):
    def build_model(self):
        with patch("state_and_hamiltonian.PySCFDriver") as driver:
            driver.return_value.run.return_value = model_problem()
            state, H = build_hamiltonian_and_state("unused", "sto-3g", (1, 1), 2)
        return state, H

    def test_builder_preserves_hf_circuit_and_all_offsets(self):
        state, H = self.build_model()
        self.assertIsInstance(state, QuantumCircuit)
        np.testing.assert_allclose(Statevector(state).data, Statevector.from_label("0101").data)
        raw = JordanWignerMapper().map(model_problem().hamiltonian.second_q_op())
        np.testing.assert_allclose(H.to_matrix() - raw.to_matrix(), 0.9 * np.eye(16),
                                   atol=1e-12)

    def test_benchmark_saves_distinct_complete_records(self):
        state, H = self.build_model()
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--distances", "0.7", "0.8", "--total-time", "0.05",
                               "--controllers", "fixed", "fubini_study",
                               "--energy-tolerance", "1", "--output", tmp])
            with patch("main.build_hamiltonian_and_state", return_value=(state, H)):
                summaries = run_benchmark(args)
            self.assertEqual(len(summaries), 4)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 4)
            self.assertTrue((Path(tmp) / "summary.csv").exists())
            for summary in summaries:
                data = json.loads((Path(tmp) / summary["record"]).read_text(encoding="utf-8"))
                self.assertEqual(data["reference"]["sector_dimension"], 4)
                self.assertEqual(data["benchmark"]["first_target_hit"]["linear_solves"], 0)
                self.assertEqual(data["model"]["num_particles"], [1, 1])
                self.assertEqual(data["config"]["controller"], summary["controller"])
                self.assertNotIn("circuit_depth", data)
                self.assertEqual(data["energy_evaluations"], len(data["trials"]) + 1)
                self.assertAlmostEqual(data["benchmark"]["accepted_state_sector_leakage"][-1],
                                       data["reference"]["final_sector_leakage"])

    def test_missing_accuracy_target_is_reported_as_missing(self):
        state, H = self.build_model()
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--total-time", "0.05", "--controllers", "fixed",
                               "--energy-tolerance", "1e-12", "--output", tmp])
            with patch("main.build_hamiltonian_and_state", return_value=(state, H)):
                summaries = run_benchmark(args)
            data = json.loads((Path(tmp) / summaries[0]["record"]).read_text(encoding="utf-8"))
            self.assertIsNone(data["benchmark"]["first_target_hit"])
            self.assertIsNone(summaries[0]["first_target_hit_solves"])


if __name__ == "__main__":
    unittest.main()
