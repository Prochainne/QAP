"""Run the G4 paired benchmark and save per-run measurements."""

import json
from math import pi
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import AnalysisPass, CouplingMap, InstructionProperties, PassManager
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler.passes import ApplyLayout, EnlargeWithAncilla, FullAncillaAllocation, SabreSwap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from baseline import GreedyLayout, baseline_pass_manager
from calibration_demo import MANILA
from metrics import estimated_success


LIMA = {(0, 1): .00833967486923662, (1, 2): .00596182830816361,
        (1, 3): .00979977593973402, (3, 4): .020434930120135}
SEEDS = (11, 23, 47)
SHOTS = 4096
BASIS = ["u", "cx"]


def circuits():
    # In-place modular addition |3,3> -> |3,2>, exercising a carry.
    adder = QuantumCircuit(4, 4)
    adder.x(range(4))
    adder.ccx(0, 2, 3)
    adder.cx(1, 3)
    adder.cx(0, 2)
    adder.measure(range(4), range(4))
    yield "adder", adder, 11, 1.0

    # Fourier input has phase exp(-2*pi*i*3*x/16), so forward QFT returns 3.
    qft = QuantumCircuit(4, 4)
    for j in range(4):
        qft.h(j)
        qft.p(-2*pi*3*(2**j)/16, j)
    qft.append(QFTGate(4), range(4))
    qft.measure(range(4), range(4))
    yield "qft", qft, 3, 1.0

    qpe = QuantumCircuit(4, 3)
    qpe.x(3)
    for j in range(3):
        qpe.h(j)
        qpe.cp(2*pi*3*(2**j)/8, j, 3)
    qpe.append(QFTGate(3).inverse(), range(3))
    qpe.measure(range(3), range(3))
    yield "qpe", qpe, 3, 1.0

    dj = QuantumCircuit(4, 3)
    dj.x(3)
    dj.h(range(4))
    dj.cx(0, 3)
    dj.cx(2, 3)
    dj.h(range(3))
    dj.measure(range(3), range(3))
    yield "deutsch_jozsa", dj, 5, 1.0

    grover = QuantumCircuit(3, 3)
    grover.h(range(3))
    for _ in range(2):
        # Mark 111, then reflect about the uniform superposition.
        grover.h(2)
        grover.ccx(0, 1, 2)
        grover.h(2)
        grover.h(range(3))
        grover.x(range(3))
        grover.h(2)
        grover.ccx(0, 1, 2)
        grover.h(2)
        grover.x(range(3))
        grover.h(range(3))
    grover.measure(range(3), range(3))
    yield "grover", grover, 7, 121/128


class CountRoutingSwaps(AnalysisPass):
    def run(self, dag):
        self.property_set["benchmark_swaps"] = dag.count_ops().get("swap", 0)


def device(errors):
    coupling = CouplingMap([direction for edge in errors for direction in (edge, edge[::-1])])
    backend = GenericBackendV2(coupling.size(), BASIS.copy(), coupling_map=coupling,
                               seed=11, noise_info=False)
    noise = NoiseModel()
    for edge, error in errors.items():
        channel = depolarizing_error(4*error/3, 2)
        for direction in (edge, edge[::-1]):
            backend.target.update_instruction_properties("cx", direction, InstructionProperties(error=error))
            noise.add_quantum_error(channel, "cx", direction)
    return coupling, backend, AerSimulator(noise_model=noise, max_parallel_threads=1)


def compilations(circuit, coupling, backend, errors, seed):
    for name, calibration in [("hop", None), ("calibrated", errors)]:
        manager = baseline_pass_manager(coupling, errors=calibration)
        output = manager.run(circuit)
        yield name, transpile(output, basis_gates=BASIS, optimization_level=0), len(manager.property_set["routing_swaps"])

    sabre = PassManager([GreedyLayout(coupling), FullAncillaAllocation(coupling), EnlargeWithAncilla(),
                         ApplyLayout(), SabreSwap(coupling, heuristic="lookahead", seed=seed, trials=1),
                         CountRoutingSwaps()])
    output = sabre.run(circuit)
    yield "sabre", transpile(output, basis_gates=BASIS, optimization_level=0), sabre.property_set["benchmark_swaps"]

    for level in range(4):
        manager = generate_preset_pass_manager(level, backend, seed_transpiler=seed)
        manager.pre_translation = PassManager([CountRoutingSwaps()])
        yield f"preset_{level}", manager.run(circuit), manager.property_set["benchmark_swaps"]


def probabilities(circuit):
    # Copy measured values into separate record qubits at their actual position
    # in the instruction stream. Routing may reuse a physical wire after readout.
    n = circuit.num_qubits
    deferred = QuantumCircuit(n + circuit.num_clbits)
    for item in circuit.data:
        wires = [circuit.find_bit(q).index for q in item.qubits]
        if item.operation.name == "measure":
            deferred.cx(wires[0], n + circuit.find_bit(item.clbits[0]).index)
        else:
            deferred.append(item.operation, wires)
    return Statevector.from_instruction(deferred).probabilities(list(range(n, deferred.num_qubits)))


def run():
    rows = []
    for name, errors in [("Manila", MANILA), ("Lima", LIMA)]:
        coupling, backend, simulator = device(errors)
        for family, original, answer, ideal_success in circuits():
            reference = probabilities(original)
            np.testing.assert_allclose(reference[answer], ideal_success, atol=1e-10)
            circuit = transpile(original, basis_gates=BASIS, optimization_level=0)
            for seed in SEEDS:
                for method, native, swaps in compilations(circuit, coupling, backend, errors, seed):
                    np.testing.assert_allclose(probabilities(native), reference, atol=1e-9)
                    estimate = estimated_success(native, errors)
                    counts = simulator.run(native, shots=SHOTS, seed_simulator=seed).result().get_counts()
                    marked = format(answer, f"0{native.num_clbits}b")
                    observed = np.array([counts.get(format(i, f"0{native.num_clbits}b"), 0)
                                         for i in range(len(reference))]) / SHOTS
                    rows.append(dict(device=name, family=family, method=method, seed=seed,
                                     swaps=swaps, cx=native.count_ops().get("cx", 0), depth=native.depth(),
                                     estimated_success=estimate, ideal_answer_probability=ideal_success,
                                     correct_shots=counts.get(marked, 0), shots=SHOTS,
                                     total_variation=float(abs(reference-observed).sum()/2)))
            print(name, family, "verified", flush=True)
    path = Path(__file__).with_name("benchmark_results.json")
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {path.name}")


if __name__ == "__main__":
    run()
