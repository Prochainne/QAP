"""Routing pass for static one- and two-qubit circuits on symmetric CX devices."""

from collections import deque
from math import log1p

from qiskit.circuit.library import SwapGate
from qiskit.transpiler import Layout, TransformationPass, TranspilerError


class LinkRouter(TransformationPass):
    """Evaluate simple paths for each blocked gate on small hardware graphs."""

    def __init__(self, errors, weighted):
        super().__init__()
        self.errors = {tuple(sorted(edge)): value for edge, value in errors.items()}
        self.weighted = weighted
        self.neighbors = {}
        for a, b in self.errors:
            self.neighbors.setdefault(a, []).append(b)
            self.neighbors.setdefault(b, []).append(a)

    def paths(self, start, end):
        pending = deque([(start,)])
        while pending:
            path = pending.popleft()
            if path[-1] == end:
                yield path
                continue
            for neighbor in sorted(self.neighbors[path[-1]]):
                if neighbor not in path:
                    pending.append(path + (neighbor,))

    def cost(self, a, b):
        error = self.errors[tuple(sorted((a, b)))]
        return -log1p(-error) if self.weighted else 1

    def run(self, dag):
        out = dag.copy_empty_like()
        position = list(range(len(dag.qubits)))
        if set(position) != set(self.neighbors):
            raise TranspilerError("Input wires must cover the hardware graph.")
        trace = []
        for node in dag.topological_op_nodes():
            logical = [dag.find_bit(bit).index for bit in node.qargs]
            if len(logical) > 2 and node.op.name != "barrier":
                raise TranspilerError("Decompose multi-qubit gates before routing.")
            if len(logical) == 2 and node.op.name != "barrier":
                a, b = (position[i] for i in logical)
                if b not in self.neighbors[a]:
                    options = []
                    for path in self.paths(a, b):
                        for order in (path, path[::-1]):
                            edges = list(zip(order, order[1:]))
                            swaps = edges[:-1]
                            score = 3 * sum(self.cost(*edge) for edge in swaps)
                            options.append((score + self.cost(*edges[-1]), len(swaps), swaps))
                    if not options:
                        raise TranspilerError("No route between gate operands.")
                    for src, dst in min(options)[2]:
                        out.apply_operation_back(SwapGate(), [out.qubits[src], out.qubits[dst]])
                        left, right = position.index(src), position.index(dst)
                        position[left], position[right] = dst, src
                        trace.append((src, dst))
            out.apply_operation_back(node.op, [out.qubits[position[i]] for i in logical], node.cargs)
        self.property_set["routing_swaps"] = trace
        layout = Layout(dict(zip(dag.qubits, position)))
        previous = self.property_set["final_layout"]
        self.property_set["final_layout"] = layout if previous is None else previous.compose(layout, dag.qubits)
        return out
