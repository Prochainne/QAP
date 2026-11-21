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

## Run the experiment on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python demo.py
```

The square and ring cases check noiseless unitary equivalence after undoing the final permutation. The half-adder measures carry and sum for each of the four inputs. Each input gets 4,096 noisy shots plus a separate noiseless check. The printed SWAP trace, CX count and depth describe the 1 + 1 circuit. The success count pools the four equally weighted inputs.

The link errors are synthetic. Only CX gates experience simulated noise. Exhaustive simple-path enumeration is suitable for these small examples. The full assignment will also need greedy placement, look-ahead across pending gates, device calibration data, Qiskit baselines and the larger benchmark suite.
