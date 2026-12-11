"""Compare 1–3 simultaneous bath qubits and two Pauli decompositions on Hubbard-4."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit_aer import AerSimulator
from threadpoolctl import threadpool_limits

from .circuits import SEED
from .multibath_circuits import (GADGET_REVISION, RATE_MODES, SEGMENTS, STEP, SYNTHESIS,
                                 build_multibath, coupling_scale, fock_system, gadget,
                                 logical_pulses, rotation_angle)
from .reproduce_hubbard4 import (HERE, PAPER_CODE_REVISION, STOP, ancilla_step,
                                 benchmark_inputs, paper_grid)


def node_bath_operators(pulses, angle, phase, baths):
    """Bath matrices conditional on the five eigenvalues of the spin-summed hop."""
    c, s = np.cos(angle), np.sin(angle)
    xx, yy = [c*pulses[p][0] + s*pulses[p][1] for p in ("XXX", "YYX")]
    # On one spin bond, |00>, (|01>-|10>)/√2, (|01>+|10>)/√2, |11>
    # have hopping eigenvalues 0, -1, 1, 0. The bath is the high Qiskit bit.
    bond = np.eye(4)
    bond[1:3, 1:3] = np.array([[1, 1], [-1, 1]])/np.sqrt(2)
    change = np.kron(np.eye(2), bond)
    pair = (change.T @ yy @ xx @ change).reshape(2, 4, 2, 4)
    blocks = np.einsum("aibi->iab", pair)
    np.testing.assert_allclose(pair, np.einsum("iab,ij->aibj", blocks, np.eye(4)), atol=1e-12)
    zero, minus, plus, other_zero = blocks
    np.testing.assert_allclose(other_zero, zero, atol=1e-12)
    np.testing.assert_allclose(plus @ minus, zero @ zero, atol=1e-12)
    # The two spin bonds commute. A given eigenvalue of their sum determines
    # the single-bath pulse. Each of the physical baths receives its own pulse.
    per_bath = [minus @ minus, zero @ minus, zero @ zero, zero @ plus, plus @ plus]
    z = np.array([1, np.exp(1j*phase)])
    joint = []
    for op in per_bath:
        op = z[:, None] * op * z.conj()
        product = op
        for _ in range(1, baths):
            product = np.kron(product, op)
        joint.append(product)
    return np.stack(joint)


def joint_channel(energies, coupling, grid, baths, rate, pulses):
    """Kraus block for each of the 2**b bath readouts, including coherent evolution."""
    nodes, weights = grid
    scale = coupling_scale(baths, rate)
    hops, vectors = np.linalg.eigh(coupling)
    hop_index = np.rint(hops).astype(int) + 2
    np.testing.assert_allclose(hops, hop_index-2, atol=1e-12)
    frames, operators = [], []
    for time, weight in zip(nodes, weights, strict=True):
        frames.append(np.exp(1j*time*energies)[:, None] * vectors)
        ops = node_bath_operators(pulses, rotation_angle(weight, scale), np.angle(weight), baths)
        operators.append(ops[hop_index])
    d = len(energies)
    columns = np.zeros((2**baths, d, d), dtype=complex)
    columns[0] = np.diag(np.exp(-1j*STEP*energies))
    order = [*range(len(nodes)), *reversed(range(len(nodes)))]
    for _ in range(SEGMENTS):
        for j in order:
            in_frame = (frames[j].conj().T @ columns).swapaxes(0, 1)
            columns = frames[j] @ (operators[j] @ in_frame).swapaxes(0, 1)
    completeness = (columns.conj().transpose(0, 2, 1) @ columns).sum(axis=0)
    residual = np.linalg.norm(completeness - np.eye(d), ord=2)
    if residual > 1e-9:
        raise ValueError(f"Bath instrument lost trace preservation: {residual:g}")
    return columns, residual


def cooling(blocks, energies, initial, baths):
    """Exact ensemble average. Sum the bath outcomes and reset all baths every round."""
    rho = np.outer(initial, initial.conj())
    adjoint = blocks.conj().transpose(0, 2, 1)
    occupied = ((np.arange(2**baths)[:, None] >> np.arange(baths)) & 1).astype(bool)
    weights = occupied.sum(axis=1)
    probs = np.zeros(len(blocks))
    probs[0] = 1
    records = []
    for n in range(round(STOP/STEP)+1):
        if n:
            outcomes = blocks @ rho @ adjoint
            probs = outcomes.trace(axis1=1, axis2=2).real
            rho = outcomes.sum(axis=0)
        populations = rho.diagonal().real
        record = dict(round=n, time=n*STEP, energy=energies @ populations,
                      ground_population=populations[0], p_two_or_more=probs[weights >= 2].sum(),
                      p_all_excited=probs[-1], mean_bath_excitations=probs @ weights)
        for b, p_b in enumerate(probs @ occupied):
            record[f"p_bath_{b+1}"] = p_b
        records.append(record)
        np.testing.assert_allclose(probs.sum(), 1, rtol=0, atol=3e-8)
        if probs.min() < -1e-10:
            raise ValueError("Negative bath outcome probability")
    np.testing.assert_allclose(rho, rho.conj().T, rtol=0, atol=1e-10)
    if np.linalg.eigvalsh(rho).min() < -1e-10:
        raise ValueError("Final system density matrix lost positivity")
    return pd.DataFrame(records)


def aer_check(baths, synthesis, grid, blocks, initial):
    """Independently run two physical eight-orbital rounds on a three-node window."""
    qc = build_multibath(baths, synthesis, rounds=2, grid=grid)
    qc.save_statevector(pershot=True)
    sim = AerSimulator(method="statevector", max_parallel_threads=1)
    compiled = transpile(qc, sim, optimization_level=0, num_processes=1, seed_transpiler=SEED)
    shots = 4
    result = sim.run(compiled, shots=shots, seed_simulator=SEED, memory=True).result()
    if not result.success:
        raise RuntimeError(result.status)
    data = result.data()
    previous = next(reg for reg in compiled.cregs if reg.name == "previous_bath")
    positions = [compiled.find_bit(bit).index for bit in previous]
    states = data["statevector"]
    if len(states) != shots or len(data["memory"]) != shots:
        raise ValueError("Missing per-shot state or previous bath readout")
    indices, basis, _, _ = fock_system()
    worst = 0.
    for memory, state in zip(data["memory"], states, strict=True):
        word = int(memory, 16)
        outcome = sum(((word >> bit) & 1) << b for b, bit in enumerate(positions))
        after_reset = blocks[outcome] @ initial
        after_reset /= np.linalg.norm(after_reset)
        second = (blocks @ after_reset) @ basis.T
        expected = np.zeros((4 if synthesis == "compact" else 1, 2**baths, 256), dtype=complex)
        expected[0][:, indices] = second
        expected = expected.ravel()
        actual = np.asarray(state)
        phase = np.angle(np.vdot(expected, actual))
        worst = max(worst, np.linalg.norm(actual - np.exp(1j*phase)*expected))
    if worst > 1e-8:
        raise ValueError(f"Aer and the sector channel disagree for {baths} baths, {synthesis}: {worst:g}")
    return dict(baths=baths, synthesis=synthesis, nodes=len(grid[0]), rounds=2, shots=shots,
                logical_qubits=qc.num_qubits, max_statevector_residual=worst)


def summarize(trace, baths, synthesis, node_count):
    end = trace.iloc[-1]
    rotations = 2 * SEGMENTS * node_count * 4 * baths
    counts = gadget("XXX", .1, synthesis).count_ops()
    row = dict(final_energy=end.energy, final_ground_population=end.ground_population,
               logical_qubits=8+baths+2*(synthesis == "compact"),
               link_helpers=2*(synthesis == "compact"), bath_rotations_per_round=rotations,
               bath_rotation_cx_per_round=rotations*counts.get("cx", 0),
               link_measurements_per_round=rotations*counts.get("measure", 0),
               first_round_p_all_excited=trace.p_all_excited.iloc[1])
    for threshold in (.9, .99):
        crossed = trace.loc[trace.ground_population >= threshold, "time"]
        row[f"first_time_p{round(100*threshold)}"] = crossed.iloc[0] if len(crossed) else np.nan
    return row


def plot(traces, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.9), layout="constrained", sharex=True)
    colors = ("#245789", "#ac5016", "#197259")
    for j, (rate, title) in enumerate(zip(RATE_MODES, ("Fixed total coupling rate", "Fixed rate per bath"))):
        axes[0, j].set_title(title)
        sel = traces.loc[traces.rate == rate]
        for ax, q in zip(axes[:, j], ("ground_population", "energy")):
            for b, color in enumerate(colors, 1):
                rows = sel.loc[sel.baths == b]
                ladder = rows.loc[rows.synthesis == "ladder"]
                compact = rows.loc[(rows.synthesis == "compact") &
                                   rows["round"].isin([2, 6, 12, 24, 48, 80, 140, 200])]
                ax.plot(ladder.time, ladder[q], color=color, lw=1.5)
                ax.scatter(compact.time, compact[q], facecolors="none", edgecolors=color,
                           s=28, lw=.9, zorder=3)
            ax.grid(alpha=.2)
        axes[1, j].set_xlabel("Lindblad simulation time")
    axes[0, 0].set_ylabel("Ground-state population")
    axes[1, 0].set_ylabel("Energy (hopping units)")
    legend = [Line2D([], [], color=c, label=f"{b} bath" + ("s" if b > 1 else ""))
              for b, c in enumerate(colors, 1)]
    legend.extend([Line2D([], [], color="#333333", label="CNOT ladder"),
                   Line2D([], [], color="#333333", ls="", marker="o", mfc="none", label="Compact dynamic")])
    fig.legend(handles=legend, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle("Hubbard-4 cooling with simultaneous bath qubits")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def run(output):
    energies, coupling, initial = benchmark_inputs()
    grid = paper_grid(energies)
    mid = len(grid[0])//2
    short_grid = tuple(values[mid-1:mid+2] for values in grid)
    paper = np.stack(ancilla_step(energies, coupling, *grid, STEP, SEGMENTS)[:2])
    all_traces, summary, aer = [], [], []
    branch_errors, completeness, paper_errors = {}, {}, {}
    for synthesis in SYNTHESIS:
        pulses, branch_errors[synthesis] = logical_pulses(synthesis)
        for baths in (1, 2, 3):
            short, _ = joint_channel(energies, coupling, short_grid, baths, "fixed_total", pulses)
            aer.append(aer_check(baths, synthesis, short_grid, short, initial))
            for rate in RATE_MODES:
                if baths > 1 or rate == "fixed_total":
                    blocks, error = joint_channel(energies, coupling, grid, baths, rate, pulses)
                    trace = cooling(blocks, energies, initial, baths)
                # Both rate conventions define exactly the same one-bath baseline.
                completeness[f"{synthesis}_{baths}_{rate}"] = error
                if baths == 1:
                    paper_errors[synthesis] = abs(blocks-paper).max()
                    np.testing.assert_allclose(blocks, paper, rtol=0, atol=1e-9)
                case = dict(rate=rate, baths=baths, synthesis=synthesis)
                all_traces.append(trace.assign(**case))
                summary.append({**case, **summarize(trace, baths, synthesis, len(grid[0]))})
            print(f"Simulated {baths} bath(s), {synthesis}", flush=True)
    traces = pd.concat(all_traces, ignore_index=True)
    wide = traces.pivot(index=["rate", "baths", "round"], columns="synthesis",
                        values=["energy", "ground_population"])
    differences = (wide.xs("ladder", level=1, axis=1) - wide.xs("compact", level=1, axis=1)).abs()
    if differences.to_numpy().max() > 1e-7:
        raise ValueError("Ladder and compact cooling trajectories disagree")
    validation = dict(system_orbitals=8, sector_particles=[2, 2], ground_energy=energies[0],
                      filter_nodes=len(grid[0]), step=STEP, segments=SEGMENTS, rounds=round(STOP/STEP),
                      paper_revision=PAPER_CODE_REVISION, compact_revision=GADGET_REVISION,
                      max_pauli_branch_error=branch_errors, max_one_bath_paper_block_error=paper_errors,
                      max_kraus_completeness_error=completeness,
                      max_decomposition_difference=differences.max().to_dict(), aer_checks=aer)
    output.mkdir(exist_ok=True, parents=True)
    summary = pd.DataFrame(summary)
    traces.to_csv(output / "trajectories.csv", index=False, float_format="%.12g")
    summary.to_csv(output / "summary.csv", index=False, float_format="%.12g")
    (output / "validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
    plot(traces, output / "comparison.pdf")
    print(summary.loc[summary.synthesis == "ladder", ["rate", "baths", "first_time_p90",
              "final_ground_population", "final_energy"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "multibath")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)
