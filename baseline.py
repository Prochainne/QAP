"""Greedy initial layout and deterministic SABRE-style routing for static circuits."""

from collections import Counter
from heapq import heapify, heappop, heappush
from math import log1p

from qiskit.circuit import ControlFlowOp
from qiskit.circuit.library import SwapGate
from qiskit.transpiler import AnalysisPass, Layout, PassManager, TransformationPass, TranspilerError
from qiskit.transpiler.passes import ApplyLayout, EnlargeWithAncilla, FullAncillaAllocation, Unroll3qOrMore


def interaction(node):
    return len(node.qargs) == 2 and node.op.name != "barrier"


class GreedyLayout(AnalysisPass):
    """Place frequent interaction partners close together on a connected device."""

    def __init__(self, coupling):
        super().__init__()
        self.coupling = coupling

    def run(self, dag):
        available = set(self.coupling.physical_qubits)
        if len(dag.qubits) > len(available) or not self.coupling.is_connected():
            raise TranspilerError("Use a connected device with enough physical qubits.")
        partners = {q: Counter() for q in dag.qubits}
        for node in dag.op_nodes():
            if interaction(node):
                a, b = node.qargs
                partners[a][b] += 1
                partners[b][a] += 1
        distance = self.coupling.distance
        centrality = {a: sum(distance(a, b) for b in available) for a in available}
        placement = {}
        remaining = list(dag.qubits)
        while remaining:
            def priority(q):
                return sum(partners[q][p] for p in placement), partners[q].total()

            logical = max(remaining, key=priority)
            def cost(site):
                separation = sum(count * distance(site, placement[p])
                                 for p, count in partners[logical].items() if p in placement)
                return separation, centrality[site], site

            site = min(available, key=cost)
            placement[logical] = site
            available.remove(site)
            remaining.remove(logical)
        self.property_set["layout"] = Layout(placement)


class LookaheadRouter(TransformationPass):
    """Route dependency-ready gates with front-layer and near-future hop distances."""

    def __init__(self, coupling, window=8, errors=None):
        super().__init__()
        if window < 0:
            raise ValueError("Look-ahead window must be nonnegative.")
        self.coupling = coupling
        self.window = window
        self.swap_cost = {}
        self.pair_cost = None
        if errors is not None:
            self.pair_cost = self._calibrated_distances(errors)

    def _calibrated_distances(self, errors):
        """Minimum remaining log cost to bring two operands together and apply CX."""
        edges = {tuple(sorted(edge)) for edge in self.coupling.get_edges()}
        if not self.coupling.is_symmetric or set(errors) != edges:
            raise ValueError("Supply one symmetric CX error per undirected hardware edge.")
        if any(not 0 <= error < 1 for error in errors.values()):
            raise ValueError("CX errors must be finite probabilities in [0, 1).")
        costs = {edge: -log1p(-errors[edge]) for edge in edges}
        self.swap_cost = {edge: 3 * cost for edge, cost in costs.items()}
        # Multi-source Dijkstra search backwards from legal CX pairs. Adjacent
        # states are terminal because the forward router executes a ready CX.
        queue = [(cost, edge) for edge, cost in costs.items()]
        heapify(queue)
        while queue:
            cost, pair = heappop(queue)
            if cost != costs[pair]:
                continue
            for moving, fixed in (pair, pair[::-1]):
                for neighbor in self.coupling.neighbors(moving):
                    if neighbor == fixed:
                        continue
                    prior = tuple(sorted((neighbor, fixed)))
                    if prior in edges:
                        continue
                    swap_edge = tuple(sorted((moving, neighbor)))
                    candidate = cost + self.swap_cost[swap_edge]
                    if candidate < costs.get(prior, float("inf")):
                        costs[prior] = candidate
                        heappush(queue, (candidate, prior))
        return costs

    def run(self, dag):
        n = self.coupling.size()
        if len(dag.qubits) != n or not self.coupling.is_connected():
            raise TranspilerError("Apply layout on a connected device before routing.")
        nodes = list(dag.topological_op_nodes())
        if self.pair_cost is not None and any(interaction(node) and node.op.name != "cx" for node in nodes):
            raise TranspilerError("Translate two-qubit gates to CX before calibrated routing.")
        if any(isinstance(node.op, ControlFlowOp) or
               (len(node.qargs) > 2 and node.op.name != "barrier") for node in nodes):
            raise TranspilerError("Route a static circuit with decomposed gates.")
        index = {node: i for i, node in enumerate(nodes)}
        children = [sorted(index[c] for c in set(dag.op_successors(node))) for node in nodes]
        pending = [len(set(dag.op_predecessors(node))) for node in nodes]
        ready = {i for i, count in enumerate(pending) if count == 0}
        operands = [[dag.find_bit(q).index for q in node.qargs] for node in nodes]
        position = list(range(n))
        out = dag.copy_empty_like()
        trace = []
        edges = sorted({tuple(sorted(edge)) for edge in self.coupling.get_edges()})
        distance = self.coupling.distance

        def swap(a, b):
            out.apply_operation_back(SwapGate(), [out.qubits[a], out.qubits[b]])
            left, right = position.index(a), position.index(b)
            position[left], position[right] = b, a
            trace.append((a, b))

        since_gate = 0
        while ready:
            executable = []
            for i in sorted(ready):
                sites = [position[q] for q in operands[i]]
                if not interaction(nodes[i]) or distance(*sites) == 1:
                    executable.append(i)
            if executable:
                for i in executable:
                    out.apply_operation_back(nodes[i].op, [out.qubits[position[q]] for q in operands[i]],
                                             nodes[i].cargs)
                    ready.remove(i)
                    for child in children[i]:
                        pending[child] -= 1
                        if pending[child] == 0:
                            ready.add(child)
                since_gate = 0
                continue

            if since_gate >= 2 * n:
                a, b = (position[q] for q in operands[min(ready)])
                path = list(self.coupling.shortest_undirected_path(a, b))
                for a, b in zip(path[:-2], path[1:-1]):
                    swap(a, b)
                continue

            # Collect descendant interactions breadth-first, including dependencies
            # through single-qubit gates and barriers.
            layer = sorted(ready)
            seen = set(layer)
            future = []
            while layer and len(future) < self.window:
                layer = sorted({c for i in layer for c in children[i]} - seen)
                seen.update(layer)
                future.extend(i for i in layer if interaction(nodes[i]))
            future = future[:self.window]
            active = {position[q] for i in ready for q in operands[i]}

            def score(edge):
                a, b = edge
                moved = {a: b, b: a}
                def gap(i):
                    x, y = (position[q] for q in operands[i])
                    x, y = moved.get(x, x), moved.get(y, y)
                    if self.pair_cost is not None:
                        return self.pair_cost[tuple(sorted((x, y)))]
                    return distance(x, y)

                value = sum(gap(i) for i in ready) / len(ready)
                if future:
                    value += 0.5 * sum(gap(i) for i in future) / len(future)
                return value + self.swap_cost.get(edge, 0), edge

            candidates = (edge for edge in edges if active.intersection(edge))
            swap(*min(candidates, key=score))
            since_gate += 1

        self.property_set["routing_swaps"] = trace
        permutation = Layout(dict(zip(dag.qubits, position)))
        previous = self.property_set["final_layout"]
        self.property_set["final_layout"] = permutation if previous is None else previous.compose(permutation, dag.qubits)
        return out


def baseline_pass_manager(coupling, window=8, errors=None):
    """Compile onto a connected symmetric device, allocating idle sites as ancillas."""
    if not coupling.is_symmetric:
        raise ValueError("The baseline requires a bidirectional coupling map.")
    return PassManager([Unroll3qOrMore(), GreedyLayout(coupling), FullAncillaAllocation(coupling),
                        EnlargeWithAncilla(), ApplyLayout(), LookaheadRouter(coupling, window, errors)])
