"""Reproduce the Hubbard-4 experiment in Ding, Chen & Lin, PRR 6, Fig. 6."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from .model import filter_quadrature, first_bond, paper_filter, sector


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference" / "figure6.csv"
STOP = 100
TRAJECTORIES = 100
SEED = 1
SCHEMES = {"small_step": (.025, 1), "discrete": (.5, 2)}
OBSERVABLES = ("energy", "ground_population")
# About one point on each ordinate in the authors' original vector figures.
FIGURE_TOLERANCE = {"energy": .01, "ground_population": .002}
PAPER_CODE_REVISION = "9bb53fddfc7cfb1284ad1c201698fa6870e5707d"


def benchmark_inputs():
    hamiltonian, _, _, masks = sector(4)
    H = hamiltonian.toarray()
    energies, basis = np.linalg.eigh(H)
    # At U=0 the hopping terms are the entire Hamiltonian. The projection
    # and subsequent propagation are performed in the interacting energy basis.
    _, free_basis = np.linalg.eigh(H - np.diag(H.diagonal()))
    initial = basis.conj().T @ free_basis[:, 0]
    initial[0] = 0
    initial /= np.linalg.norm(initial)
    coupling = basis.conj().T @ first_bond(masks) @ basis
    return energies, coupling, initial


def paper_grid(energies):
    bandwidth = max(abs(energies))
    gap = energies[1] - energies[0]
    cutoff = 5/gap
    half_intervals = int(cutoff / (np.pi / (5*bandwidth)))
    return filter_quadrature(bandwidth, gap, half_intervals, cutoff/half_intervals)


def master_equation(energies, coupling, initial):
    """Integrate the continuous Lindblad equation using the spectral filter."""
    gaps = energies[:, None] - energies
    jump = paper_filter(gaps, max(abs(energies)), energies[1] - energies[0]) * coupling
    adjoint = jump.conj().T
    rate = adjoint @ jump

    def derivative(t, flat):
        rho = flat.reshape(jump.shape)
        gain = jump @ rho @ adjoint
        return (-1j * gaps * rho + gain - .5 * (rate @ rho + rho @ rate)).ravel()

    times = np.linspace(0, STOP, 2*STOP + 1)
    rho0 = np.outer(initial, initial.conj()).astype(complex)
    sol = solve_ivp(derivative, (0, STOP), rho0.ravel(), t_eval=times,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    states = sol.y.T.reshape(-1, *rho0.shape)
    populations = states.diagonal(axis1=1, axis2=2).real
    np.testing.assert_allclose(populations.sum(axis=1), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(states, states.conj().transpose(0, 2, 1), rtol=0, atol=1e-10)
    if np.linalg.eigvalsh(states).min() < -1e-9:
        raise ValueError("Master-equation solution lost positivity.")
    return pd.DataFrame(dict(method="exact", time=times, energy=populations @ energies,
                             ground_population=populations[:, 0]))


def ancilla_step(energies, coupling, nodes, weights, step, segments):
    """Two Kraus blocks of one complete single-ancilla step in the energy basis."""
    d = len(energies)
    eigenvalues, vectors = np.linalg.eigh(coupling)
    sweep = np.eye(2*d, dtype=complex)
    # Each quadrature node couples A(s) to Re(w) X + Im(w) Y on the bath.
    # Wrapping the later nodes gives the symmetric forward/backward product.
    for time, weight in zip(nodes[::-1], weights[::-1], strict=True):
        rotated = np.exp(1j*time*energies)[:, None] * vectors
        angles = np.sqrt(step) * abs(weight) * eigenvalues / (2*segments)
        cosine = (rotated * np.cos(angles)) @ rotated.conj().T
        sine = (rotated * (-1j*np.sin(angles))) @ rotated.conj().T
        phase = np.exp(1j*np.angle(weight))
        node = np.block([[cosine, phase.conjugate()*sine], [phase*sine, cosine]])
        sweep = node @ sweep @ node
    # The reference notebook applies the coherent evolution before each sweep.
    # Input bath |0> selects the first d columns. Its two output values give
    # the measurement branches. Each new round starts with a fresh |0>.
    columns = np.linalg.matrix_power(sweep, segments)[:, :d] * np.exp(-1j*step*energies)
    keep, flip = np.split(columns, 2)
    complete = keep.conj().T @ keep + flip.conj().T @ flip
    residual = np.linalg.norm(complete - np.eye(d), ord=2)
    if residual > 1e-10:
        raise ValueError(f"Single-ancilla channel violates trace preservation by {residual:g}")
    return keep, flip, residual


def sample_trajectories(method, energies, coupling, initial, nodes, weights):
    step, segments = SCHEMES[method]
    keep, flip, residual = ancilla_step(energies, coupling, nodes, weights, step, segments)
    # MT19937 and its reset between schemes match the authors' simulation.
    rng = np.random.RandomState(SEED)
    states = np.repeat(initial[:, None], TRAJECTORIES, axis=1)
    records = []
    for n in range(round(STOP/step) + 1):
        if n:
            excited = flip @ states
            p_excited = (abs(excited)**2).sum(axis=0)
            outcome = rng.random_sample(TRAJECTORIES) < p_excited
            states = np.where(outcome, excited, keep @ states)
            states /= np.linalg.norm(states, axis=0)
        probabilities = abs(states)**2
        energy = energies @ probabilities
        ground = probabilities[0]
        # Fig. 6(c,d) uses this accumulated time counter from the notebook.
        h_time = n * (step + 2*segments*nodes[-1])
        records.append((method, n*step, h_time, energy.mean(), ground.mean(),
                        energy.std(ddof=1)/np.sqrt(TRAJECTORIES),
                        ground.std(ddof=1)/np.sqrt(TRAJECTORIES)))
    return pd.DataFrame(records, columns=["method", "time", "hamiltonian_time", *OBSERVABLES,
                                         "energy_se", "ground_population_se"]), residual


def compare(traces):
    reference = pd.read_csv(REFERENCE)
    records = []
    for (axis, method), points in reference.groupby(["axis", "method"], sort=False):
        run = traces.loc[traces.method == method]
        x = run[axis].to_numpy()
        probes = points.coordinate.to_numpy()
        if axis == "hamiltonian_time":
            # Both the original plot and our overlay join points on a log axis.
            run = run.loc[x > 0]
            x, probes = np.log10(run[axis]), np.log10(probes)
        if probes.min() < np.min(x) or probes.max() > np.max(x):
            raise ValueError(f"Reference extends beyond simulated {axis} for {method}")
        rows = points.rename(columns={q: f"paper_{q}" for q in OBSERVABLES}).copy()
        for q in OBSERVABLES:
            rows[q] = np.interp(probes, x, run[q])
            rows[f"{q}_error"] = rows[q] - rows[f"paper_{q}"]
        records.append(rows)
    return pd.concat(records, ignore_index=True)


def plot(traces, comparison, ground_energy, path):
    colors = {"exact": "#252525", "small_step": "#166b9c", "discrete": "#b34421"}
    labels = {"exact": "Master equation", "small_step": r"$\tau=0.025$, $r=1$",
              "discrete": r"$\tau=0.5$, $r=2$"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for row, axis in enumerate(("time", "hamiltonian_time")):
        for ax, q in zip(axes[row], OBSERVABLES, strict=True):
            for method, points in comparison.loc[comparison.axis == axis].groupby("method", sort=False):
                run = traces.loc[traces.method == method]
                if axis == "hamiltonian_time":
                    run = run.loc[run[axis] > 0]
                    ax.set_xscale("log")
                ax.plot(run[axis], run[q], color=colors[method], lw=1.25, label=labels[method])
                ax.scatter(points.coordinate, points[f"paper_{q}"], facecolor="none",
                           edgecolor=colors[method], linewidth=.8, s=29, zorder=3)
            ax.set_xlabel("Lindblad simulation time" if row == 0 else "Hamiltonian simulation time")
            ax.grid(alpha=.2)
        axes[row, 0].axhline(ground_energy, color="#777777", lw=.9, ls=":",
                             label=f"Ground energy {ground_energy:.3f}")
        axes[row, 0].set_ylabel("Energy (hopping units)")
        axes[row, 1].set_ylabel("Ground-state population")
    axes[0, 0].scatter([], [], facecolor="none", edgecolor="#444444", label="Published figure")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Four-site Hubbard model · single-ancilla reproduction of Figure 6")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def reproduce(output):
    energies, coupling, initial = benchmark_inputs()
    gap = energies[1] - energies[0]
    bandwidth = max(abs(energies))
    nodes, weights = paper_grid(energies)
    cutoff = nodes[-1]
    runs = [master_equation(energies, coupling, initial)]
    channel_residuals = {}
    for method in SCHEMES:
        run, channel_residuals[method] = sample_trajectories(
            method, energies, coupling, initial, nodes, weights)
        runs.append(run)
    traces = pd.concat(runs, ignore_index=True)
    if not np.isfinite(traces[list(OBSERVABLES)].to_numpy()).all():
        raise ValueError("Simulation produced a nonfinite observable.")
    comparison = compare(traces)
    for q, tolerance in FIGURE_TOLERANCE.items():
        worst = comparison.loc[comparison[f"{q}_error"].abs().idxmax()]
        if abs(worst[f"{q}_error"]) > tolerance:
            raise ValueError(f"{q} disagrees with Fig. 6 at {worst.method}, "
                             f"{worst.axis}={worst.coordinate:g}: {worst[f'{q}_error']:+.6g}")
    output.mkdir(exist_ok=True, parents=True)
    traces.to_csv(output / "trajectories.csv", index=False, float_format="%.12g")
    comparison.to_csv(output / "comparison.csv", index=False, float_format="%.12g")
    metadata = dict(doi="10.1103/PhysRevResearch.6.033147", figure=6,
                    source_code_revision=PAPER_CODE_REVISION, sites=4, particles=[2, 2],
                    initial_state="U=0 ground state projected orthogonal to the U=4 ground state",
                    hamiltonian="open chain, unshifted on-site interaction U n_up n_down",
                    hopping=1, interaction=4, ground_energy=energies[0],
                    spectral_gap=gap, bandwidth=bandwidth, filter_cutoff=cutoff, filter_nodes=len(nodes),
                    filter_spacing=nodes[len(nodes)//2+1], stopping_time=STOP,
                    schemes={k: dict(step=v[0], segments=v[1]) for k, v in SCHEMES.items()},
                    trajectories_per_scheme=TRAJECTORIES, seed=SEED,
                    kraus_completeness_residual=channel_residuals, figure_tolerances=FIGURE_TOLERANCE)
    (output / "parameters.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    plot(traces, comparison, energies[0], output / "figure6.pdf")
    print(traces.loc[traces.time == STOP, ["method", *OBSERVABLES]].to_string(index=False))
    print(f"{len(comparison)} figure checkpoints passed. Largest absolute differences:")
    print(comparison[["energy_error", "ground_population_error"]].abs().max().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "paper_hubbard4")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        reproduce(args.output)
