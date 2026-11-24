# Hardware-aware qubit routing

The first experiment isolates the effect of link quality by holding the initial placement fixed. Both routers visit gates in dependency order. When a gate is blocked, they consider paths between its operands and try moving either operand until the pair becomes adjacent. The hop baseline charges one unit per native CX. The weighted mode charges `-log(1 - error)` for a CX on each link. Each SWAP costs three CX gates in this symmetric model.

## G1 problem formulation

**Circuit.** The input is a static quantum circuit decomposed to one-qubit gates and CNOTs (CX), with final measurements where required. Qiskit's directed acyclic graph orders operations by their dependencies along quantum and classical wires. Gates on disjoint wires may execute in parallel when their predecessors have finished. The pass visits operation nodes in topological order.

**Hardware and placement.** The vertices of an undirected graph represent physical qubits. An edge permits a CX in either direction and carries an average two-qubit gate error, shared by both directions. A placement maps each logical qubit to a distinct physical qubit. A CX is legal when its two mapped vertices share an edge. An inserted SWAP exchanges the occupants of two adjacent vertices and updates the placement for every subsequent operation. A feasible output respects the hardware edges and preserves the logical computation when interpreted through the final placement.

**Objectives.** For a fixed input and device, compare feasible outputs by minimizing depth, CNOT count and inserted SWAP count, and maximizing estimated success. These metrics can favor different routes. The prototype chooses routes by hop cost or weighted CX cost and records the four metrics for evaluation.

| Metric | Definition and measurement point |
|---|---|
| Circuit depth | Number of operation layers on the longest dependency path in the native circuit, using Qiskit's default depth calculation. Final measurements count and barriers are excluded. This measures layers rather than elapsed device time. |
| CNOT count | Number of CX instructions after decomposition to the native basis. Includes algorithmic CX gates and all three CX gates for each decomposed SWAP in this model. |
| Inserted SWAP count | Number of exchanges the router adds, taken from its routing trace before decomposition. An exchange already present in the logical algorithm makes no contribution to this count. |
| Estimated success | For each native CX occurrence on physical edge *e*, multiply the current estimate by (1 − error on *e*). Start at 1. Repeated uses of a link contribute repeated factors. |

**Reliability assumption.** The estimate treats each average CX error as an independent failure probability. It omits single-qubit errors, idle noise and readout errors. Maximizing the product is equivalent to minimizing the sum of the negative logarithms of its factors. That relationship connects the router's local cost to the circuit-level objective. The benchmark measures a different quantity directly by counting shots with the correct arithmetic output. A physical error can leave that output unchanged.

**Worked check.** A SWAP on a link with 8% error followed by a CX on a link with 0.5% error contributes four native CX gates. The estimator gives 0.92³ × 0.995 = 0.77479456, matching the hand calculation.

### Half-adder verification

Both modes used the same square graph, initial placement and synthetic errors. Resource counts below are for the 1 + 1 input. The estimated success is the mean across the four inputs, weighted equally. Measured success pools 4,096 noisy shots per input.

| Router | Inserted SWAPs | Native CX | Depth | Estimated success | Correct sums in simulation |
|---|---:|---:|---:|---:|---:|
| Hop-based | 1 | 10 | 16 | 59.43% | 12,228 / 16,384 (74.63%) |
| Error-weighted | 1 | 10 | 16 | 95.11% | 15,660 / 16,384 (95.58%) |

Both approaches selected routes with the same gate counts and depth on this input. The error-weighted route used cleaner links. The estimator ranked the routes in the same order as the simulator, but underestimated the hop-based router's correct-sum rate by about 15 percentage points.

## G2 baseline compiler

The baseline targets static circuits on a connected, bidirectional coupling map. The pass manager decomposes gates acting on three or more qubits, computes a placement, allocates unused sites as ancillas and routes the resulting physical circuit. The output layout records the final permutation so downstream code can recover the logical qubit order.

**Greedy placement.** Count the two-qubit gates between each pair of logical qubits. Place the busiest logical qubit first, choosing the physical site with the smallest sum of distances to all sites. At each subsequent step, prioritize the logical qubit with the most interactions with placed partners, breaking ties by total interaction count and then circuit wire order. Choose the free site that minimizes the interaction-weighted sum of hop distances to placed partners. Ties favor central sites, then the lower site index.

**Look-ahead routing.** Execute dependency-ready gates until every ready operation is a blocked two-qubit gate. Consider each hardware edge touching a blocked operand. For its hypothetical SWAP, compute the mean operand distance across ready gates plus half the mean distance across the next eight two-qubit interactions found by traversing their DAG descendants breadth-first. Choose the lowest score, breaking ties by edge indices. With the window set to zero only the ready gates contribute. After twice the device width in consecutive SWAPs without executing a gate, route one ready pair along a shortest path to guarantee progress. This deterministic SABRE-style baseline uses forward routing and greedy placement.

**Worked example.** On the line 0–1–2–3 with identity placement, apply CX(1,3) followed by CX(0,1). Looking only at the first gate, SWAP(1,2) wins the tie but separates the second gate's operands. It takes another SWAP to execute that gate. Looking ahead chooses SWAP(2,3), which enables the first gate and keeps the second pair adjacent. With greedy placement enabled, the initial logical-to-physical mapping [2, 1, 3, 0] makes both CX gates legal immediately.

```python
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap
from baseline import baseline_pass_manager

circuit = QuantumCircuit(4)
circuit.cx(1, 3)
circuit.cx(0, 1)
manager = baseline_pass_manager(CouplingMap.from_line(4))
compiled = manager.run(circuit)
print(compiled.layout.initial_index_layout(), manager.property_set["routing_swaps"])
```

## Run the experiments on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python demo.py
.\.venv\Scripts\python -m unittest -v test_baseline
```

The square and ring cases check noiseless unitary equivalence after undoing the final permutation. The half-adder measures carry and sum for each of the four inputs. Each input gets 4,096 noisy shots plus a separate noiseless check. The printed SWAP trace, CX count and depth describe the 1 + 1 circuit. The success count pools the four equally weighted inputs.

The G1 demo uses synthetic CX errors and enumerates simple paths on small graphs. The G2 tests exercise the greedy placement and look-ahead router, including unitary equivalence on 24 seeded circuits and half-adder measurements with an extra physical site. Upcoming experiments will add calibration-aware scoring to the G2 router and compare it with Qiskit on the full benchmark suite.
