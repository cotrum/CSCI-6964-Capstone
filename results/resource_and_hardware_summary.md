# Hardware Experiments and Ancilla-Circuit Resource Benchmarks

## 1. Scope

This report summarizes two complementary parts of the capstone project:

1. A 20-site, 40-system-qubit Hubbard experiment executed on IBM Quantum hardware.
2. Four-site, nine-qubit ancilla-assisted filtered-jump circuit-synthesis benchmarks.

These experiments address different questions. The hardware experiment demonstrates the execution of a Hubbard Hamiltonian-evolution circuit on 40 system qubits. The four-site benchmarks investigate the circuit cost and approximation accuracy of ancilla-assisted dissipative channels. The 40-qubit hardware experiment should not be interpreted as a demonstration of 40-qubit dissipative ground-state preparation.

---

## 2. Hardware experiment: 20-site Hubbard chain

### 2.1 Experimental setup

The hardware experiment used an open 20-site Hubbard chain with 40 system qubits, corresponding to spin-up and spin-down orbitals at each site.

The parameters were:

| Parameter | Value |
|---|---:|
| Backend | `ibm_rensselaer` |
| Number of sites | 20 |
| System qubits | 40 |
| Hopping parameter, \(t\) | 1.0 |
| On-site interaction, \(U\) | 4.0 |
| Evolution time step, \(\Delta t\) | 0.05 |
| Initial spin-up particles | 10 |
| Initial spin-down particles | 10 |
| Requested shots | 4,096 |

The evolution circuit was transpiled using optimization level 3. Its transpiled depth was 925, with 266 CZ gates, 573 SX gates, and 508 RZ gates. All 40 system qubits were active.

### 2.2 Initial-state control

A separate control experiment prepared and measured the initial occupation state without applying the Hubbard evolution circuit.

| Metric | Control result |
|---|---:|
| Circuit depth | 2 |
| X gates | 20 |
| Measurement operations | 40 |
| Shots | 4,096 |
| Mean spin-up population | 10.0173 |
| Mean spin-down population | 9.7791 |
| Mean total particle number | 19.7964 |
| Average double occupancy | 0.01268 |
| Double-occupancy standard error | 0.000383 |

The control circuit was shallow and contained no entangling gates.

### 2.3 Hubbard evolution result

The Hubbard evolution circuit was executed using the same backend and shot count.

| Metric | Evolution result |
|---|---:|
| Circuit depth | 925 |
| CZ gates | 266 |
| SX gates | 573 |
| RZ gates | 508 |
| Active physical qubits | 40 |
| Shots | 4,096 |
| Mean spin-up population | 9.2993 |
| Mean spin-down population | 8.9280 |
| Mean total particle number | 18.2273 |
| Average double occupancy | 0.16998 |
| Double-occupancy standard error | 0.001286 |

### 2.4 Comparison and interpretation

The measured mean total particle number decreased from approximately 19.80 in the control experiment to 18.23 after the evolution circuit. The average double occupancy increased from approximately 0.01268 to 0.16998.

These measurements provide evidence that the hardware circuit produced a measurable change in the occupation statistics relative to the initial-state control.

However, the results should be interpreted with care. Particle-number drift can arise from hardware noise and imperfect gates, and the observed change in double occupancy alone does not establish convergence toward the ground state. This experiment demonstrates 40-qubit Hamiltonian evolution, not dissipative cooling.

---

## 3. Four-site ancilla-assisted circuit synthesis

### 3.1 Model and circuit setup

The circuit-synthesis study considered a four-site, half-filled Hubbard chain.

| Parameter | Value |
|---|---:|
| Number of sites | 4 |
| System qubits | 8 |
| Ancilla qubits | 1 |
| Total circuit qubits | 9 |
| Fixed-particle-sector dimension | 36 |
| Hopping parameter, \(t\) | 1.0 |
| On-site interaction, \(U\) | 4.0 |
| Time step, \(\Delta t\) | 0.5 |
| Trotter repetitions | 4 |
| Trotter method | First-order Lie-Trotter |

Two representative filtered-jump couplings were investigated:

- **Candidate A:** site-0 spin-up occupation coupling, \(n_{0,\uparrow}\).
- **Candidate B:** nearest-neighbor spin-up bond-hopping coupling between sites 0 and 1.

The circuits were transpiled into the basis gates RZ, SX, X, and CX using Qiskit 2.6.2, optimization level 1, and transpiler seed 42.

These benchmarks concern representative channels. They do not represent the synthesis cost of every channel in the complete dissipative protocol.

### 3.2 Generic-unitary synthesis baseline

The generic-unitary implementation produced the following resource counts for both candidates:

| Metric | Candidate A | Candidate B |
|---|---:|---:|
| Circuit depth | 432,649 | 432,649 |
| Total gates | 708,448 | 708,448 |
| CX gates | 119,383 | 119,383 |
| Active qubits | 9 | 9 |
| SWAP gates | 0 | 0 |

The generic-unitary representation provides a useful baseline, but its transpiled circuits are extremely large.

The sampled validation errors were small. For Candidate A, the maximum sampled state error was approximately \(4.5\times10^{-13}\), and the sampled channel trace distance for a coherent sector input was approximately \(4.3\times10^{-13}\). Candidate B had a maximum sampled state error of approximately \(2.0\times10^{-5}\) and a sampled channel trace distance of approximately \(1.0\times10^{-5}\).

These are sampled-input validation results, not global operator-norm or worst-case channel-error bounds.

### 3.3 Exact Pauli decomposition and commuting-group synthesis

The ancilla-assisted generators were also represented as Pauli sums and implemented using first-order Lie-Trotter circuits.

The exact decompositions contained 2,112 Pauli terms for Candidate A and 3,968 terms for Candidate B.

| Synthesis method | Candidate | Pauli terms | Depth | Total gates | CX gates |
|---|---|---:|---:|---:|---:|
| Ungrouped Pauli | A | 2,112 | 77,916 | 116,963 | 34,812 |
| Ungrouped Pauli | B | 3,968 | 145,809 | 201,584 | 62,310 |
| Fully commuting groups | A | 2,112 | 41,583 | 61,566 | 17,864 |
| Fully commuting groups | B | 3,968 | 64,716 | 92,670 | 33,626 |

Grouping commuting Pauli terms reduced the CX count:

- Candidate A: 34,812 to 17,864, a reduction of approximately 48.7%.
- Candidate B: 62,310 to 33,626, a reduction of approximately 46.0%.

It also reduced circuit depth and total gate count for both candidates.

The Pauli decompositions themselves are exact representations of the generators. The implemented circuits use a finite first-order Trotter approximation, so their channel errors are not zero. For the coherent-sector test input, the measured channel trace distances were approximately 0.00424 for Candidate A and 0.01235 for Candidate B in the fully commuting-group implementation.

This distinction is important: exact representation of a generator does not imply exact implementation of its exponential by a finite-step product formula.

### 3.4 Coefficient-threshold approximation

A further experiment investigated whether small Pauli coefficients could be discarded to reduce circuit resources.

The following results are for Candidate A:

| Coefficient threshold | Retained terms | Circuit depth | CX gates | Coherent-sector channel trace distance |
|---:|---:|---:|---:|---:|
| 0.0001 | 1,516 | 56,818 | 26,280 | 0.00416 |
| 0.001 | 448 | 14,309 | 6,732 | 0.01161 |
| 0.01 | 36 | 444 | 184 | 0.04733 |

Increasing the coefficient threshold substantially reduced the number of retained terms and the resulting circuit cost. However, it also increased the measured channel error.

For example, increasing the threshold from 0.0001 to 0.01 reduced the retained Pauli terms from 1,516 to 36 and the CX count from 26,280 to 184. The coherent-sector channel trace distance increased from approximately 0.00416 to 0.04733.

This illustrates a clear resource-accuracy trade-off. Aggressive coefficient truncation can produce much smaller circuits, but the resulting channel may deviate more significantly from the target channel.

The reported channel errors were evaluated on specified input states, including a coherent-sector state. They are not worst-case channel-distance bounds.

---

## 4. Main findings

The combined hardware and synthesis studies support four conclusions.

1. **Hardware execution at 40 system qubits was achieved.** The 20-site Hubbard evolution circuit was executed on IBM hardware using 40 active physical qubits and 4,096 shots. The resulting occupation statistics differed from those of the initial-state control.

2. **Generic-unitary synthesis is expensive.** The nine-qubit generic-unitary baseline required a circuit depth of 432,649 and 119,383 CX gates.

3. **Commuting-group Pauli synthesis reduces circuit resources.** Grouping commuting terms reduced the CX count by approximately 48.7% for Candidate A and 46.0% for Candidate B compared with the ungrouped Pauli implementations.

4. **Pauli coefficient truncation creates a resource-accuracy trade-off.** Retaining fewer terms substantially reduced circuit depth and CX count, but increased the measured channel error on the tested inputs.

---

## 5. Limitations and scope

The results should be presented with the following limitations.

- The 40-qubit IBM experiment implements Hubbard Hamiltonian evolution. It does not implement the complete ancilla-assisted dissipative ground-state preparation protocol.
- The ancilla-assisted synthesis benchmarks use a four-site model with eight system qubits and one ancilla. Their resource counts should not be extrapolated directly to the 20-site hardware experiment.
- The synthesis study benchmarks representative filtered-jump channels rather than every channel in the full protocol.
- First-order Lie-Trotter circuits introduce approximation error even when the underlying Pauli decomposition is exact.
- Channel trace distances reported for approximate circuits are evaluated on selected deterministic inputs. They are not worst-case channel-error guarantees.
- The synthesis benchmarks do not include a device-specific coupling map or hardware noise model. Their gate counts and depths therefore describe transpiled logical circuits under the stated basis, not measured device performance.
- A small number of Pauli terms does not automatically imply a shallow circuit. Gate connectivity, Pauli-string structure, ordering, and synthesis strategy also affect circuit cost.

## 6. Overall project interpretation

The project combines classical validation of the dissipative dynamics, analysis of coupling-operator structure, ancilla-assisted circuit synthesis, and hardware execution of a larger Hubbard evolution circuit.

The four-site study investigates how coupling design and Pauli-synthesis strategy affect the resources and accuracy of ancilla-assisted channels. The 20-site hardware experiment provides a separate demonstration of Hubbard evolution on a larger quantum processor.

Together, these results provide a foundation for evaluating the feasibility and scaling challenges of single-ancilla dissipative ground-state preparation, while keeping the distinction between demonstrated hardware results and smaller-scale circuit-synthesis benchmarks explicit.
