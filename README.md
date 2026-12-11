# Scaling and Experimental Evaluation of Single-Ancilla Dissipative Ground-State Preparation

**Participants:** Muhammad Talha Aziz and Mary Cotrupi
**Course:** CSCI-6964 Capstone Project
**Institution:** Rensselaer Polytechnic Institute

## Project Overview

This project investigates single-ancilla dissipative ground-state preparation for the fermionic Hubbard model. The central idea is to use a reusable ancilla qubit, unitary interactions, measurement, and reset operations to construct dissipative dynamics that drive a quantum system toward its ground state.

The project has two complementary components:

1. **Dissipative ground-state preparation:** Construction, mathematical validation, simulation, and analysis of single-ancilla dissipative dynamics.
2. **Quantum hardware evaluation:** Investigation of Hubbard-model dynamics on IBM quantum hardware, including circuit synthesis, transpilation, hardware execution, and resource analysis.

The original project notebook develops the single-ancilla cooling protocol and studies its behavior using exact diagonalization, density-matrix simulations, and Qiskit circuit validation. A subsequent modular implementation extends the mathematical analysis, jump-operator construction, circuit synthesis, and hardware experiments.

## Repository Structure

```text
CSCI-6964-Capstone/
├── README.md
├── Project-Proposal.pdf
├── project.ipynb
├── hubbard_dissipation/
├── scripts/
├── tests/
├── results/
├── requirements.txt
└── requirements-dev.txt
```

### Main components

- `project.ipynb`: Original project development, including the single-ancilla cooling protocol, density-matrix simulations, convergence studies, scaling analysis, and Qiskit circuit validation.
- `hubbard_dissipation/`: Modular implementation of fermionic operators, Hubbard Hamiltonians, symmetry sectors, jump operators, dissipative channels, simulations, circuit construction, and resource estimation.
- `scripts/`: Standalone scripts for mathematical validation, dissipative analysis, circuit synthesis, benchmarking, and hardware experiments.
- `tests/`: Automated tests for mathematical identities and Qiskit-related functionality.
- `results/`: Generated numerical results, circuit-synthesis benchmarks, jump-structure analyses, and hardware experiment data.

## Methodology and Implemented Work

### 1. Mathematical construction and validation

The fermionic Hubbard Hamiltonian is constructed using second-quantized creation and annihilation operators. Small-system calculations are used to validate operator conventions, Hamiltonian Hermiticity, symmetry sectors, and exact reference energies.

The modular implementation also constructs dissipative jump operators and examines their action on the ground state and excited states.

### 2. Dissipative dynamics and dark-state analysis

The dissipative preparation mechanism is analyzed through jump operators and their common dark spaces. In particular, the analysis investigates whether the ground state is dark and whether additional dark states or stationary operators prevent convergence to a unique ground state.

Four-site calculations compare different coupling constructions, including site-number couplings and additional nearest-neighbor bond-hopping couplings.

### 3. Quantum circuit construction and synthesis

Qiskit is used to construct and validate quantum circuits associated with the Hubbard model and dissipative dynamics.

The implementation includes Pauli-based Hamiltonian representations, circuit synthesis, approximation-error validation, and resource benchmarks. Circuit depth, gate counts, and synthesis accuracy are examined for different circuit constructions.

### 4. IBM quantum hardware experiments

A 20-site one-dimensional Hubbard Hamiltonian was encoded using 40 spin-orbital qubits and executed on IBM quantum hardware.

The experiment investigated Hamiltonian evolution and measured observables including particle populations and average double occupancy. A corresponding initial-state control experiment was also performed to help assess hardware-related deviations.

**Important scope distinction:** This 40-active-qubit experiment implements Hamiltonian evolution, not 40-qubit dissipative ground-state preparation. The original proposal's 40-qubit dissipative preparation objective remains future work.

## Validation and Reproducibility

The repository includes automated tests and standalone validation scripts.

Activate an environment with the required dependencies and run the test suite from the repository root:

```bash
PYTHONPATH=. pytest -q
```

The development environment used for the current implementation includes:

- Python 3.12
- Qiskit 2.6.2
- Qiskit IBM Runtime 0.52.1
- NumPy 2.5.4
- SciPy 1.18.1
- pytest

Install the development dependencies using:

```bash
pip install -r requirements-dev.txt
```

Hardware submission scripts require appropriate IBM Quantum account access and backend availability. They should not be run without checking the backend configuration and account credentials.
### Reproducing validation results

Run the following commands from the repository root:

```bash
# Two-site mathematical validation
python -m scripts.validation.validate_two_site

# Four-site mathematical validation
python -m scripts.validation.validate_four_site

# Continuous Lindblad comparison
python -m scripts.validation.compare_lindblad

# Discrete versus continuous dynamics
python -m scripts.validation.compare_discrete_continuous

# Four-site dissipative analysis
python -m scripts.analysis.analyze_four_site_dissipation
```
## Current Scope and Future Work

The project establishes a validated small-system dissipative framework, investigates the mathematical conditions for ground-state convergence, and develops a modular circuit and hardware-evaluation workflow.

Several original objectives remain open:

- Extending dissipative preparation to larger physical-qubit registers.
- Demonstrating dissipative ground-state preparation on at least 40 active hardware qubits.
- Comparing CNOT-ladder implementations with constant-depth dynamic circuits.
- Further investigating hardware noise, particle-number conservation, and measurement effects.
- Improving circuit efficiency and assessing scalability.

These directions provide a basis for further development of single-ancilla dissipative algorithms on superconducting quantum hardware.

## References

1. Z. Ding, C.-F. Chen, and L. Lin, "Single-ancilla ground state preparation via Lindbladians," *Physical Review Research* **6**, 033147 (2024).
2. H.-E. Li, Y. Zhan, and L. Lin, "Dissipative ground state preparation in ab initio electronic structure theory," *npj Quantum Information* **11** (2025). https://doi.org/10.1038/s41534-025-01124-8
3. I. Moflic and A. Paler, "On the constant depth implementation of Pauli exponentials," *npj Quantum Information* **12**, 82 (2026).
