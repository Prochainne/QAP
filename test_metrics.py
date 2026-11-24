import unittest

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

from demo import compile_case
from metrics import estimated_success


class GoalOneTests(unittest.TestCase):
    def test_routed_metrics_match_hand_calculation(self):
        circuit = QuantumCircuit(3)
        circuit.cx(0, 2)
        errors = {(0, 1): 0.08, (1, 2): 0.005}
        routed, swaps = compile_case(circuit, errors, weighted=False)
        self.assertEqual(swaps, [(0, 1)])
        native = transpile(routed, basis_gates=["u", "cx"], optimization_level=0)
        self.assertEqual(native.count_ops()["cx"], 4)
        self.assertEqual(native.depth(), 4)
        self.assertAlmostEqual(estimated_success(native, errors), 0.77479456)

    def test_link_errors_change_route_and_preserve_computation(self):
        circuit = QuantumCircuit(4)
        circuit.h(0)
        circuit.cx(0, 2)
        for clean, noisy in [(1, 3), (3, 1)]:
            with self.subTest(clean=clean):
                errors = {tuple(sorted((endpoint, middle))): error
                          for endpoint in (0, 2)
                          for middle, error in [(clean, 0.005), (noisy, 0.08)]}
                routed, swaps = compile_case(circuit, errors, weighted=True)
                self.assertEqual(len(swaps), 1)
                self.assertIn(clean, swaps[0])
                routed.swap(*swaps[0])
                self.assertTrue(Operator(routed).equiv(Operator(circuit)))
