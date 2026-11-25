"""Compare two scoring modes with identical placement, circuit and look-ahead."""

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap, PassManager

from baseline import LookaheadRouter
from metrics import estimated_success


# Symmetric CX gate_error values, ibmq_manila snapshot, 2024-05-27.
# https://github.com/Qiskit/qiskit-ibm-runtime/blob/0.29.0/qiskit_ibm_runtime/fake_provider/backends/manila/props_manila.json
MANILA = {(0, 1): 0.00882771207062913, (1, 2): 0.0139403858087938,
          (2, 3): 0.0113541228391938, (3, 4): 0.00569627546862431}
RING = {(0, 1): .08, (1, 2): .08, (0, 4): .005, (3, 4): .005, (2, 3): .005}


def compare(errors, operands):
    edges = [direction for edge in errors for direction in (edge, edge[::-1])]
    coupling = CouplingMap(edges)
    circuit = QuantumCircuit(coupling.size())
    circuit.h(operands[0])
    circuit.cx(*operands)
    for mode in ("hop", "calibrated"):
        router = LookaheadRouter(coupling, errors=errors if mode == "calibrated" else None)
        manager = PassManager([router])
        output = manager.run(circuit)
        native = transpile(output, basis_gates=["u", "cx"], optimization_level=0)
        yield mode, manager.property_set["routing_swaps"], native, estimated_success(native, errors)


if __name__ == "__main__":
    for name, errors, pair in [("Synthetic ring", RING, (0, 2)), ("IBM Manila", MANILA, (1, 3))]:
        print(name)
        for mode, swaps, native, estimate in compare(errors, pair):
            print(f"{mode:12} swaps={swaps} CX={native.count_ops()['cx']} "
                  f"depth={native.depth()} estimated_success={estimate:.4%}")
