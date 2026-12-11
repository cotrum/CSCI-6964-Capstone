# Dissipative ground-state preparation on RPI’s quantum computer

Muhammad Talha Aziz and Mary Cotrupi · CSCI-6964 · Fall 2026

The [nine-page IEEE conference report](report/capstone-report.pdf) presents five completed IBM hardware jobs, the one- versus two-bath tests, and the dynamic Pauli decomposition experiment. The largest circuit used 40 system orbitals and two bath qubits on a connected 20-site Fermi–Hubbard chain. All 40 system wires participate in the Hamiltonian evolution and energy measurement. [Job IDs and timings](results/jobs.csv) · [Hardware energies and shot uncertainties](results/chain_observables.csv) · [Native resource counts](results/resources.csv)

The dimer’s four-round ground-state frequency was 0.588 with one bath and 0.371 with two. On 40 orbitals the structured two-bath implementation returned a lower energy than sequential reuse, 17.63 versus 19.41 in hopping units. Both exceeded the Néel input energy of zero. The report analyzes these observations against matched ideal evolution, the paper’s smooth filter, a finite time grid, sector leakage, and gate costs. [Original single-ancilla paper](https://doi.org/10.1103/PhysRevResearch.6.033147) · [Cotrupi’s dynamic-circuit implementation](https://github.com/cotrum/quantum_chemistry_optimization/tree/333bb271a021bda14957ebc5bc6ff977de1b620d)

## Install

The tested platform is x86-64 Linux under WSL with CPython 3.14.8. From the project root, use that interpreter to create a virtual environment. The pinned Python wheels include Aer. The CPU experiments run from the command line. To rebuild the report, install pdfLaTeX and BibTeX with the IEEEtran class, the ieeetr bibliography style, and the LaTeX packages used in the preamble. On Ubuntu these are provided by `texlive-publishers texlive-science texlive-latex-extra texlive-fonts-recommended` and their dependencies.

```sh
python --version
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
```

## Reproduce the paper’s four-site Hubbard benchmark

From the project root, run `python -m capstone.reproduce_hubbard4`. This CPU simulation checks all four panels of Figure 6 of Ding, Chen and Lin. It starts in the noninteracting ground state with its interacting ground-state component projected out. The authors’ notebook uses the unshifted Hamiltonian for the plotted energy and filter bandwidth. In the half-filled four-site sector its ground energy is −1.953145 and its norm is 9.953145. The centered Hamiltonian in the article shifts every energy down by four hopping units. [Published Figure 6](https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.6.033147#page=10) · [Authors’ reference notebook](https://github.com/lin-lin/oneancillaground/blob/9bb53fddfc7cfb1284ad1c201698fa6870e5707d/PRR_2024/Simulation_Hubbard_4.ipynb)

The benchmark integrates the master equation using the spectral filter. For each single-ancilla run it builds the symmetric product over 293 quadrature nodes, samples the bath outcome each round, and starts the next round with the bath in its ground state. Each circuit result averages 100 trajectories using the authors’ seed. At Lindblad time 100 the master equation gives ground-state population 0.99845, the small-step circuit (step 0.025, one segment) gives 0.99743, and the discrete circuit (step 0.5, two segments) gives 0.99670. The capstone’s separate filter study uses Néel and projected bond-singlet inputs.

The largest discrepancies across 43 figure checkpoints are 0.00398 hopping units in energy and 0.00031 in ground-state population. The comparison interpolates the authors’ plotted lines on their linear Lindblad-time and logarithmic Hamiltonian-time axes. The command checks tolerances of 0.01 and 0.002 respectively, about one point on the original PDFs’ vertical axes. The Hamiltonian-time column uses the authors’ simulation-time counter. The SE columns give standard errors across sampled trajectories. [Overlay](results/paper_hubbard4/figure6.pdf) · [Point-by-point comparison](results/paper_hubbard4/comparison.csv) · [Full simulation traces](results/paper_hubbard4/trajectories.csv) · [Run parameters](results/paper_hubbard4/parameters.json)

The figure checkpoints are included for offline use. To extract them again, install PyMuPDF and run `python capstone/reference/extract_figure6.py /path/to/PRR_2024/figures` on the authors’ pinned figure files. [Reference CSV](capstone/reference/figure6.csv) · [Source figures](https://github.com/lin-lin/oneancillaground/tree/9bb53fddfc7cfb1284ad1c201698fa6870e5707d/PRR_2024/figures)

## Reproduce the report offline

For Overleaf, upload the report-only archive `capstone-ieee-source.zip` and set `capstone.tex` as the main file using pdfLaTeX. It includes the bibliography, vector figures, and generated tables. A local build can also use pdfLaTeX, BibTeX, and two more pdfLaTeX passes from the `report/` directory.

The full project archive contains the device shots, compiled circuits, dimer calibration snapshot and classical reference data. From the project root run the following commands to verify the dimer and dynamic channels, regenerate the CSVs and plots, and typeset the PDF.

```sh
python -m capstone.validate
python -m capstone.analyze
python -m capstone.figures
python report/build.py
```

To repeat the classical calculations, first run `python -m capstone.simulate`, then run the four commands above. This recomputes the exact references for two and four sites, the simulation study from 8 through 20 orbitals, and the 40-orbital matrix-product-state references. The run rewrites `results/small.json` and `results/simulation.json`. CPU times and peak resident memory reflect the machine used. Each size runs in a separate process. Purification adds one simulator-only wire for the reused-bath reset. For the longest echo the MPS bond cap is 96 and the convergence check uses 64. Baseline and finite-size observables are also checked against an independently implemented particle-sector evolution through 20 orbitals.

## Construct, submit and retrieve circuits

Use `capstone.circuits.build` to construct the measured logical circuits offline. The following example constructs the 42-wire comparison circuit. Each suite’s exact submitted native circuits can also be read with `qiskit.qpy.load` on its gzip stream, without a backend connection.

```python
from capstone.circuits import Case, build
qc = build(Case("chain", 20, "joint", 1, "Z"))
print(qc.num_qubits, qc.depth(), qc.count_ops())
```

Live IBM commands use a locally saved Qiskit Runtime account with access to the class instance `CSCI-4620-dedicated` and backend `ibm_rensselaer`. A nondefault saved account can be selected by its local name in `QISKIT_ACCOUNT`. The runner resolves the class CRN through the service and tags every job `qcog-f26-lindblad-cotrum-azizm2`. The submitted settings include fixed layouts, transpiler seed 6964, optimization level 2, 4,096 shots per circuit, and disabled twirling and dynamical decoupling.

```sh
python -m capstone.hardware status all
python -m capstone.hardware collect all
```

For a **new hardware replicate**, choose a new label. The first command below consumes class QPU time. The collector waits for the results. Reusing a label recovers the same submission, and results for a new label are kept under `results/repeats/LABEL/`.

```sh
python -m capstone.hardware submit all --repeat-id replicate-01
python -m capstone.hardware collect all --repeat-id replicate-01
```

Use a suite name in place of `all` to run only that experiment. The published figures read the original five suites.

| Suite | Hardware experiment | Circuits |
| --- | --- | ---: |
| `dimer` | Encoded two-site sector, rounds 0, 1, 2, 4, 5, shared round zero | 9 |
| `chain` | Coherent control and collective two-tap bath at 4, 6, 8, 10 and 20 sites | 30 |
| `width` | Reused and joint baths at 4, 10 and 20 sites | 18 |
| `dynamic` | Same four-site collective bath with ladder or measured compact rotations | 6 |
| `quadrature` | Nine-node paper filter and fine coherent control at 4, 10 and 20 sites | 18 |

## Data and implementation

- Each suite under `results/` contains `manifest.json` (ordered circuit list, logical and native costs, initial/final layouts, versions and job ID), `isa.qpy.gz`, `execution.json` (IBM timestamps and usage), and `shots.npz` (ordered packed bytes for each returned classical register). The simulator, validation and analysis commands run offline against these files.
- In each NPZ key, the circuit name precedes `__data`, `__bath` or `__mid`. Qiskit packs bit zero into the least significant bit of the last byte. The loader preserves shot order and drops leading padding. The compact circuit reuses its four mid-circuit bits after feedforward. Their final values represent the last gadget. Raw bath bits for the reused protocol describe the final collision.
- `chain_observables.csv` includes basis-combined energies, shot SE, ideal and readout-model values, Z-setting sector and bath frequencies, and disjoint-block statistics. `dimer_observables.csv` contains energy and ground-state frequency. `local_occupations.csv` contains site-resolved double occupancy. Prefixes use 64, 256, 1,024 and 4,096 ordered shots per basis.
- `capstone/model.py`, `circuits.py` and `simulate.py` implement the particle-sector Hamiltonian, dilations, filter quadratures, Qiskit circuits and CPU benchmarks. `validate.py` checks channel equivalence and implements the calibration-based dimer noise model. `hardware.py` handles native compilation, submission and retrieval. `analyze.py` and `figures.py` produce report inputs.
- The original [proposal](Project-Proposal.pdf) and [project notebook](project.ipynb) provide the small-system development history. [Report source](report/capstone.tex) and standalone vector figures are in `report/`. The submission archive contains the code, report and complete measurement records.
