import unittest

import numpy as np
from qiskit import QuantumCircuit

from benchmark import probabilities


class BenchmarkTests(unittest.TestCase):
    def test_measurement_survives_physical_wire_reuse(self):
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.measure(0, 1)
        circuit.swap(0, 1)
        circuit.x(1)
        circuit.measure(1, 0)
        np.testing.assert_allclose(probabilities(circuit), [0, .5, .5, 0], atol=1e-12)
