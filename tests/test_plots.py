import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate

from _plots import (
    make_energy_vs_qite_blocks_plot, make_entropy_plot, make_pes_plots_per_param,
)


class PlotSemanticsTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    @patch("_plots.plt.savefig")
    def test_counts_qite_blocks_not_arbitrary_circuit_depth(self, save):
        qc = QuantumCircuit(1)
        qc.x(0)
        qc.append(UnitaryGate(np.eye(2), label="QITE"), [0])
        qc.z(0)
        make_energy_vs_qite_blocks_plot([[qc]], [[-0.9]], [0.1], -1.0,
                                        labels=["Coefficient-adaptive QITE"],
                                        markers=["o"], filename="test")
        ax = plt.gca()
        self.assertIn("not hardware gates", ax.get_xlabel())
        self.assertEqual(ax.lines[-1].get_xdata()[0], 1)
        save.assert_called_once()

    @patch("_plots.plt.savefig")
    def test_single_adaptive_pes_is_not_labeled_fixed(self, save):
        make_pes_plots_per_param([0.7, 0.8], [[[-1.0, -0.9]]], [0.1], None,
                                 [-1.1, -1.0], filename="test")
        labels = [line.get_label() for line in plt.gca().lines]
        self.assertEqual(labels, ["Coefficient-adaptive QITE", "Reference energy"])
        save.assert_called_once()

    @patch("_plots.plt.close")
    @patch("_plots.plt.savefig")
    def test_entropy_names_partition_and_units(self, save, close):
        make_entropy_plot([0.7], [QuantumCircuit(4)], filename="test")
        self.assertIn("[bits]", plt.gca().get_ylabel())
        self.assertIn(r"\{0,2\}", plt.gca().get_ylabel())
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
