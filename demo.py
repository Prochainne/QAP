"""Run deterministic routing checks and a seeded noisy half-adder comparison."""

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from metrics import estimated_success
from routing import LinkRouter


def compile_case(circuit, errors, weighted):
    manager = PassManager([LinkRouter(errors, weighted)])
    routed = manager.run(circuit)
    for item in routed.data:
        if len(item.qubits) == 2:
            edge = tuple(sorted(routed.find_bit(bit).index for bit in item.qubits))
            assert edge in errors
    return routed, manager.property_set["routing_swaps"]


def check_route(errors, endpoint, weighted):
    circuit = QuantumCircuit(len({q for edge in errors for q in edge}))
    circuit.h(0)
    circuit.cx(0, endpoint)
    routed, swaps = compile_case(circuit, errors, weighted)
    restored = routed.copy()
    for edge in reversed(swaps):
        restored.swap(*edge)
    assert Operator(restored).equiv(Operator(circuit))
    return swaps


def half_adder(errors):
    noise = NoiseModel()
    for (a, b), error in errors.items():
        # For dimension four, average infidelity is 3/4 of depolarizing strength.
        channel = depolarizing_error(4 * error / 3, 2)
        for direction in ([a, b], [b, a]):
            noise.add_quantum_error(channel, "cx", direction)
    simulator = AerSimulator(noise_model=noise)
    for weighted in (False, True):
        successes = 0
        estimates = []
        for a in (0, 1):
            for b in (0, 1):
                circuit = QuantumCircuit(4, 2)
                if a:
                    circuit.x(0)
                if b:
                    circuit.x(2)
                circuit.ccx(0, 2, 3)
                circuit.cx(0, 2)
                circuit.measure([2, 3], [0, 1])
                basis = ["cx", "u"]
                simple = transpile(circuit, basis_gates=basis, optimization_level=0)
                routed, swaps = compile_case(simple, errors, weighted)
                native = transpile(routed, basis_gates=basis, optimization_level=0)
                estimates.append(estimated_success(native, errors))
                expected = format(a + b, "02b")
                ideal = AerSimulator().run(native, shots=32, seed_simulator=11).result()
                assert ideal.get_counts() == {expected: 32}
                result = simulator.run(native, shots=4096, seed_simulator=11+2*a+b).result()
                successes += result.get_counts().get(expected, 0)
        print("weighted" if weighted else "hop", "swaps", swaps, "CX", native.count_ops()["cx"],
              "depth (1+1)", native.depth(), "mean estimated success", f"{sum(estimates)/len(estimates):.4%}",
              "correct", successes, "/", 4*4096)


if __name__ == "__main__":
    square = {(0, 1): .08, (1, 2): .08, (0, 3): .005, (2, 3): .005}
    first = check_route(square, 2, True)
    reversed_errors = {edge: .005 if value == .08 else .08 for edge, value in square.items()}
    second = check_route(reversed_errors, 2, True)
    assert first != second
    print("Square with reversed link qualities:", first, second)
    ring = {(0, 1): .08, (1, 2): .08, (0, 4): .005, (3, 4): .005, (2, 3): .005}
    short, clean = (check_route(ring, 2, mode) for mode in (False, True))
    assert len(short) == 1 and len(clean) == 2
    print("Ring, shortest and cleaner routes:", short, clean)
    half_adder(square)
