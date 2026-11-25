import unittest

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from baseline import LookaheadRouter, baseline_pass_manager
from calibration_demo import MANILA, RING, compare


class CalibrationTests(unittest.TestCase):
    def test_extra_swap_avoids_noisy_links(self):
        hop, calibrated = compare(RING, (0, 2))
        self.assertEqual([len(hop[1]), len(calibrated[1])], [1, 2])
        self.assertAlmostEqual(hop[3], .92**4)
        self.assertAlmostEqual(calibrated[3], .995**7)
        circuit = QuantumCircuit(5)
        circuit.h(0)
        circuit.cx(0, 2)
        for _, swaps, native, _ in (hop, calibrated):
            for edge in reversed(swaps):
                native.swap(*edge)
            self.assertTrue(Operator(native).equiv(Operator(circuit)))

    def test_snapshot_changes_choice_at_equal_swap_count(self):
        hop, calibrated = compare(MANILA, (1, 3))
        self.assertEqual(hop[1], [(1, 2)])
        self.assertEqual(calibrated[1], [(2, 3)])
        self.assertGreater(calibrated[3], hop[3])

    def test_greedy_pipeline_preserves_layout_and_unitary(self):
        circuit = QuantumCircuit(5)
        for a in range(5):
            circuit.h(a)
            for b in range(a + 1, 5):
                circuit.cx(a, b)
        line = CouplingMap.from_line(5)
        hop = baseline_pass_manager(line).run(circuit)
        calibrated = baseline_pass_manager(line, errors=MANILA).run(circuit)
        self.assertEqual(hop.layout.initial_index_layout(), calibrated.layout.initial_index_layout())
        self.assertTrue(Operator.from_circuit(calibrated).equiv(Operator(circuit)))
        for item in calibrated.data:
            if len(item.qubits) == 2:
                edge = tuple(sorted(calibrated.find_bit(q).index for q in item.qubits))
                self.assertIn(edge, MANILA)

    def test_invalid_snapshots_rejected(self):
        for errors in ({}, {(0, 1): float("nan")}, {(0, 1): 1}, {(0, 1): -.1}):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                LookaheadRouter(CouplingMap.from_line(2), errors=errors)
