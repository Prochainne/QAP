import random
import unittest

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, PassManager
from qiskit_aer import AerSimulator

from baseline import LookaheadRouter, baseline_pass_manager


class BaselineTests(unittest.TestCase):
    def test_future_gate_breaks_tie(self):
        circuit = QuantumCircuit(4)
        circuit.cx(1, 3)
        circuit.cx(0, 1)
        line = CouplingMap.from_line(4)
        for window, expected in [(0, [(1, 2), (0, 1)]), (8, [(2, 3)])]:
            manager = PassManager([LookaheadRouter(line, window)])
            routed = manager.run(circuit)
            self.assertEqual(manager.property_set["routing_swaps"], expected)
            for edge in reversed(expected):
                routed.swap(*edge)
            self.assertTrue(Operator(routed).equiv(Operator(circuit)))

    def test_greedy_placement_avoids_swap(self):
        circuit = QuantumCircuit(4)
        circuit.cx(1, 3)
        circuit.cx(0, 1)
        manager = baseline_pass_manager(CouplingMap.from_line(4))
        result = manager.run(circuit)
        self.assertEqual(result.layout.initial_index_layout(), [2, 1, 3, 0])
        self.assertEqual(manager.property_set["routing_swaps"], [])
        self.assertTrue(Operator.from_circuit(result).equiv(Operator(circuit)))

    def test_random_circuits_respect_layout_and_edges(self):
        for coupling in (CouplingMap.from_line(5), CouplingMap.from_ring(5)):
            manager = baseline_pass_manager(coupling)
            for seed in range(12):
                rng = random.Random(seed)
                circuit = QuantumCircuit(5)
                for _ in range(20):
                    a, b = rng.sample(range(5), 2)
                    circuit.ry(rng.random(), a)
                    circuit.cx(a, b)
                routed = manager.run(circuit)
                self.assertTrue(Operator.from_circuit(routed).equiv(Operator(circuit)))
                for instruction in routed.data:
                    if len(instruction.qubits) == 2:
                        sites = tuple(routed.find_bit(q).index for q in instruction.qubits)
                        self.assertIn(sites, coupling.get_edges())

    def test_half_adder_with_spare_site_and_measurements(self):
        manager = baseline_pass_manager(CouplingMap.from_line(4))
        simulator = AerSimulator()
        for a in (0, 1):
            for b in (0, 1):
                circuit = QuantumCircuit(3, 2)
                if a:
                    circuit.x(0)
                if b:
                    circuit.x(1)
                circuit.ccx(0, 1, 2)
                circuit.cx(0, 1)
                circuit.barrier()
                circuit.measure([1, 2], [0, 1])
                routed = manager.run(circuit)
                self.assertEqual(routed.num_qubits, 4)
                counts = simulator.run(routed, shots=32, seed_simulator=19).result().get_counts()
                self.assertEqual(counts, {format(a + b, "02b"): 32})


if __name__ == "__main__":
    unittest.main()
