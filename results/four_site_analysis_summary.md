# Four-Site Dissipative Ground-State Preparation

## Model

We study an open four-site Fermi-Hubbard chain at half filling,
with two spin-up and two spin-down particles. The parameters are
t = 1 and U = 4.

The fixed-particle-number Hilbert-space dimension is

    C(4,2)^2 = 36.

The full occupation encoding uses eight system qubits, together
with one ancilla for the ancilla-assisted interaction.

The exact ground-state energy is

    E0 = -1.9531453086845496.

## Coupling designs

We compare three energy-lowering coupling designs:

1. Original site-0 occupation operators.
2. Occupation operators on all four sites.
3. Original occupation operators supplemented with bond-hopping operators.

## Numerical results

| Quantity | Original | All-site | Bond hopping |
|---|---:|---:|---:|
| Number of couplings | 2 | 8 | 8 |
| Common dark dimension | 2 | 1 | 1 |
| Dissipator-only stationary nullity | 4 | 1 | 1 |
| Full Lindblad stationary nullity | 1 | 1 | 1 |
| Spectral gap | 0.0101502 | 0.0337966 | 0.1320501 |
| First recorded time to 99% ground population | 260 | 80 | 30 |

The convergence results were obtained using three initial states:
an occupation-basis state, a superposition of occupation-basis
states, and the highest-energy eigenstate.

All three designs reached at least 99% ground-state population
for all three initial states.

## Interpretation

The original coupling design has a two-dimensional common dark
space and a dissipator-only stationary nullity of four. However,
the full Lindblad generator, which includes Hamiltonian evolution,
has stationary nullity one.

This distinction is important: a state annihilated by every
jump operator need not be stationary under the complete
Hamiltonian-plus-dissipator dynamics.

Adding occupation couplings on all sites increases the spectral
gap by approximately 3.33 times relative to the original design.
Adding bond-hopping couplings increases it by approximately
13.01 times.

The first recorded 99% convergence times are 260, 80, and 30,
respectively. These are checkpoint-based estimates using a
time spacing of 10, not exact threshold-crossing times.

The spectral-gap ordering agrees with the convergence ordering.
The ratios are not identical because finite-time convergence
also depends on the initial state's overlap with the different
decaying modes.

## Limitations

These results concern a four-site system and three selected
initial states. They do not establish how the spectral gap,
convergence time, or resource requirements scale with system
size.

The additional coupling operators may increase circuit depth,
gate count, and implementation overhead. Therefore, faster
classical convergence alone does not establish that a coupling
design is better for quantum hardware.

The 40-spin-orbital-qubit hardware experiment documented
elsewhere in this project concerns Hamiltonian evolution,
not dissipative ground-state preparation.

## Output files

- four_site_dark_state_analysis.json
- four_site_convergence.csv
- four_site_full_lindblad_convergence.csv
