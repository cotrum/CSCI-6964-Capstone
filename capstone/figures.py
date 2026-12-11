"""Draw the report figures from the saved experiment results.

Figures are drawn at their printed size (3.5 in for one IEEE column, 7.16 in for
both) in Times New Roman, so text in the plots matches the body of the report.
If Times New Roman is not installed, a metrically similar serif is used.
"""
import glob
import json
import os
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .circuits import Case, FILTER_TIME, U
from .hardware import RESULTS, placement
from .model import paper_filter, quadrature_weights

FIG = Path(__file__).resolve().parents[1] / "report" / "figures"
COLUMN, PAGE = 3.5, 7.16

# Categorical slots, always in this order: blue, orange, aqua. Gray is reserved
# for controls and references, never for a data series of its own.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00a383"
GRAY, INK, MUTED, RULE = "#8a8a8a", "#191919", "#555555", "#d9d9d9"


def _register_times():
    """Make Times New Roman visible to matplotlib, including the Windows copy under WSL."""
    patterns = [os.path.expanduser("~/.fonts/times*.ttf"), os.path.expanduser("~/.local/share/fonts/times*.ttf"),
                "/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf", "/mnt/c/Windows/Fonts/times*.ttf",
                "/Library/Fonts/Times New Roman*.ttf", "C:/Windows/Fonts/times*.ttf"]
    for pattern in patterns:
        for path in glob.glob(pattern):
            try:
                font_manager.fontManager.addfont(path)
            except (OSError, RuntimeError):
                pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"):
        if name in names:
            return name
    return "serif"


FONT = _register_times()
plt.rcParams.update({
    "font.family": "serif", "font.serif": [FONT, "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.minor.width": .4, "ytick.minor.width": .4, "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": .3,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=RULE, lw=.5)
    ax.set_axisbelow(True)


def tag(ax, letter, title=None):
    """Panel letter and short title above the axes, left aligned."""
    ax.set_title(f"({letter})" + (f"  {title}" if title else ""), fontweight="normal", loc="left")


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None},
                bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


# --------------------------------------------------------------------------- ideal algorithm
def filters(small):
    """What the filter is supposed to do, and what it does to a four-site chain when nothing is noisy."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(PAGE, 2.05), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.05]})
    w = np.linspace(-10, 10, 801)
    dt, c = quadrature_weights()
    fgrid = sum(cj * np.exp(1j * j * dt * w) for j, cj in zip(range(-4, 5), c))
    curves = [("Smooth (Ding et al.)", paper_filter(w, small["paper_bandwidth"], small["paper_gap"]), BLUE, "-"),
              ("Nine-node grid", fgrid, AQUA, "-"),
              ("Two-tap", (1 + 1j * np.exp(1j * FILTER_TIME * w)) / 2, ORANGE, "-")]
    ax.axvspan(-10, 0, color="#eef4fc", lw=0, zorder=0)
    ax.axvspan(0, 10, color="#fdf0e9", lw=0, zorder=0)
    ax.text(-5, 1.56, "energy-lowering\ntransitions (passed)", va="top", ha="center", fontsize=7.2, color="#1d5fab",
            style="italic")
    ax.text(5, 1.56, "energy-raising\ntransitions (suppressed)", va="top", ha="center", fontsize=7.2,
            color="#b4501d", style="italic")
    for name, f, color, ls in curves:
        ax.plot(w, np.abs(f) ** 2, color=color, ls=ls, label=name)
    ax.axvline(0, color="#444", lw=.6)
    ax.set(xlabel=r"Energy change of a transition, $\omega/t$", ylabel=r"Filter weight $|\hat f(\omega)|^2$",
           xlim=(-10, 10), ylim=(-.03, 1.62), yticks=[0, .5, 1, 1.5])
    ax.legend(loc="center right", bbox_to_anchor=(1, .55), handlelength=1.4)
    tag(ax, "a", "Filter responses")

    profiles = pd.DataFrame(small["profiles"])
    for name, color in [("paper_erf", BLUE), ("paper_grid", AQUA), ("two_tap", ORANGE)]:
        for prep, ls, mk in [("orthogonal_singlet", "-", "o"), ("neel", "--", None)]:
            r = profiles[(profiles.name == name) & (profiles.initial == prep)]
            bx.plot(r.rounds, r.fidelity, ls, color=color, marker=mk, ms=3, lw=1.3 if ls == "-" else 1.1)
    bx.axhline(1 / 3, color=GRAY, lw=.7, ls=":")
    bx.text(203, 1 / 3, "Néel bound 1/3", va="center", fontsize=7, color=MUTED)
    bx.text(203, .9987, "0.999", va="center", fontsize=7, color=BLUE)
    bx.text(203, .784, "0.784", va="center", fontsize=7, color="#007a62")
    bx.text(203, .309, "0.309", va="top", fontsize=7, color="#b4501d")
    bx.set(xlabel=r"Exact dissipative rounds ($h=0.5$)", ylabel="Ground-state population",
           ylim=(-.02, 1.05), xlim=(-4, 200), yticks=[0, .25, .5, .75, 1])
    grid(bx)
    bx.legend(handles=[Line2D([], [], color=INK, marker="o", ms=3, label="Initial: bond singlets, ground removed"),
                       Line2D([], [], color=INK, ls="--", lw=1.1, label="Initial: Néel state")],
              loc="center right", bbox_to_anchor=(.98, .6))
    tag(bx, "b", "Noiseless dynamics, four sites")
    save(fig, "filters")


# --------------------------------------------------------------------------- dimer
def dimer_plot(small):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COLUMN, 4.35), layout="constrained",
                                 gridspec_kw={"height_ratios": [1.1, 1]})
    d = pd.read_csv(RESULTS / "dimer_observables.csv").query("shots == 4096")
    ideal = pd.DataFrame(small["series"]).query("sites == 2 and rounds <= 5")
    noise = {r["key"]: r for r in json.loads((RESULTS / "validation.json").read_text())["noisy_dimer"]}
    for width, protocol, color, mk, name in [(1, "reused", BLUE, "o", "One bath (reuse)"),
                                             (2, "joint", ORANGE, "s", "Two baths (joint)")]:
        r = ideal[ideal.width == width]
        h = d[d.protocol == protocol]
        if width == 2:
            h = pd.concat([d[d.rounds == 0], h])
        ax.plot(r.rounds, r.fidelity, color=color, ls="--", lw=1.1)
        ax.plot(h.rounds, [noise[k]["fidelity"] for k in h.key], color=color, ls=":", lw=1.3)
        ax.errorbar(h.rounds, h.fidelity, yerr=1.96 * h.fidelity_se, fmt=mk + "-", color=color, ms=4.5,
                    mec="white", mew=.6, capsize=0, label=name)
    ax.annotate("ideal: 95% reached\nat round 4\u20135", xy=(4, .945), xytext=(2.75, .75), fontsize=7,
                color=MUTED, ha="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=.6, shrinkB=2))
    ax.text(5.12, .588, "58.8%", va="center", fontsize=7, color=BLUE)
    ax.text(5.12, .323, "32.3%", va="center", fontsize=7, color="#b4501d")
    ax.set(xlabel="Dissipative rounds", ylabel="Ground-state frequency", ylim=(.2, 1.02), xlim=(-.2, 5.65),
           xticks=range(6))
    grid(ax)
    h1 = ax.legend(loc="lower left", bbox_to_anchor=(0, .0), ncol=1)
    ax.add_artist(h1)
    ax.legend(handles=[Line2D([], [], color=GRAY, marker="o", ms=3.5, label="QPU (95% CI)"),
                       Line2D([], [], color=GRAY, ls="--", lw=1.1, label="Ideal channel"),
                       Line2D([], [], color=GRAY, ls=":", lw=1.3, label="CZ and readout noise model")],
              loc="lower right", bbox_to_anchor=(1, .0))
    ax.set_ylim(.05, 1.02)
    tag(ax, "a", "Encoded dimer, 4,096 shots per point")

    z = np.load(RESULTS / "dimer" / "shots.npz")
    rows = [("Initial state", "dimer_2_reused_0_energy_ladder")]
    rows += [(f"Reuse, round {n}", f"dimer_2_reused_{n}_energy_ladder") for n in (1, 2, 4, 5)]
    rows += [(f"Joint, round {n}", f"dimer_2_joint_{n}_energy_ladder") for n in (1, 2, 4, 5)]
    levels = [(r"ground, $-0.83t$", BLUE), (r"$0$", "#c9c9c9"), (r"$4t$", "#f6a679"), (r"$4.83t$", "#c4501b")]
    y = np.array([0, 1.4, 2.4, 3.4, 4.4, 5.8, 6.8, 7.8, 8.8])
    for (label, key), yy in zip(rows, y):
        counts = np.bincount(z[key + "__data"][:, -1], minlength=4) / 4096
        left = 0
        for p, (_, color) in zip(counts, levels):
            bx.barh(yy, p, left=left, height=.78, color=color, edgecolor="white", lw=.8)
            left += p
        bx.text(counts[0] - .015, yy, f"{100*counts[0]:.0f}%",
                ha="right", va="center", fontsize=6.8, color="white", fontweight="bold")
    bx.set_yticks(y, [r[0] for r in rows])
    bx.set(xlim=(0, 1), ylim=(9.4, -.6), xlabel="Fraction of shots in each energy level")
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.legend(handles=[Patch(color=c, label=l) for l, c in levels], ncol=4, loc="lower center",
              bbox_to_anchor=(.42, 1.0), handlelength=1, columnspacing=.9, fontsize=6.9)
    tag(bx, "b", "")
    bx.title.set_position((-.27, 1))
    save(fig, "dimer")


# --------------------------------------------------------------------------- layout
def layout_figure():
    case = Case("chain", 20, "joint", 1, "Z")
    physical = placement(case, 42)
    fig, ax = plt.subplots(figsize=(PAGE, 1.95), layout="constrained")

    def xy(q):
        return q % 10, -(q // 10)

    for i in range(20):
        (x1, y1), (x2, y2) = xy(physical[i]), xy(physical[20 + i])
        ax.plot([x1, x2], [y1, y2], color="#9a9a9a", lw=2.2, zorder=0, solid_capstyle="round")
    for spin, color in [(0, BLUE), (1, ORANGE)]:
        rail = physical[20 * spin:20 * (spin + 1)]
        for u, v in zip(rail, rail[1:]):
            (x, y), (xx, yy) = xy(u), xy(v)
            if x == xx and abs(yy - y) > 1:
                bend = .32 if x == 8 else -.32
                bend += .1 * np.sign(bend) * spin
                ax.plot([x, x + bend, xx + bend, xx], [y, y, yy, yy], ls=(0, (1.2, 1.2)), color=color, lw=1.1)
            else:
                ax.plot([x, xx], [y, yy], color=color, lw=1.6)
        for i, q in enumerate(rail):
            x, y = xy(q)
            ax.scatter(x, y, s=96, color=color, zorder=2, edgecolors="white", linewidths=.8)
            ax.text(x, y - .02, str(i + 1), color="white", ha="center", va="center", fontsize=6.6, zorder=3,
                    fontweight="bold")
        xb, yb = xy(physical[40 + spin])
        ax.plot([xb, 1], [yb, yb], color=AQUA, ls="--", lw=1.2)
        ax.scatter(xb, yb, marker="s", s=105, color=AQUA, zorder=2, edgecolors="white", linewidths=.8)
        ax.text(xb, yb - .02, ("a", "b")[spin], ha="center", va="center", color="white", fontsize=7.5,
                fontweight="bold", zorder=3)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=6, lw=1.6, label="Spin-up orbital"),
                       Line2D([], [], color=ORANGE, marker="o", ms=6, lw=1.6, label="Spin-down orbital"),
                       Line2D([], [], color="#9a9a9a", lw=2.2, label=r"On-site repulsion $U$"),
                       Line2D([], [], color=AQUA, marker="s", ms=6, ls="--", label="Bath qubit"),
                       Line2D([], [], color=GRAY, ls=(0, (1.2, 1.2)), label="Routed bond")],
              loc="center left", bbox_to_anchor=(4.75, -7.45), bbox_transform=ax.transData, ncol=3,
              fontsize=7.2, columnspacing=1.2, handlelength=2.2)
    ax.axis("off")
    ax.set_xlim(-.6, 9.7)
    ax.set_ylim(-8.45, -2.6)
    ax.set_aspect(.62)
    save(fig, "layout")


# --------------------------------------------------------------------------- chain results
def _chain_table():
    obs = pd.read_csv(RESULTS / "chain_observables.csv").query("shots_per_basis == 4096")
    res = pd.read_csv(RESULTS / "resources.csv").query("basis == 'Z'")
    m = obs.merge(res[["suite", "sites", "protocol", "synthesis", "isa_cz", "isa_depth"]],
                  on=["suite", "sites", "protocol", "synthesis"])
    hot = U / 4  # energy per site of a uniformly random bit string: <n_up n_dn> = 1/4, hopping averages to 0
    m["scramble"] = (m.per_site - m.ideal / m.sites) / (hot - m.ideal / m.sites)
    return m


def noise_budget():
    """Hero figure: how far each circuit's measured energy moved toward random bit strings."""
    m = _chain_table()
    fig, ax = plt.subplots(figsize=(COLUMN, 3.0), layout="constrained")
    groups = [("Coherent controls (no bath)", m.protocol.isin(["coherent", "fine_control"]), GRAY, "o"),
              ("Two-tap filter, 1 or 2 baths", m.protocol.isin(["collective", "reused", "joint"]), BLUE, "s"),
              ("Nine-node filter", m.protocol == "paper_grid", AQUA, "D"),
              ("Two-tap, dynamic decomposition", m.synthesis == "compact", ORANGE, "^")]
    for label, sel, color, mk in groups:
        d = m[sel & ~((m.synthesis == "compact") & (label != groups[3][0]))]
        big = d.sites == 20
        ax.scatter(d.isa_cz[~big], d.scramble[~big], s=24, marker=mk, color=color, edgecolors="white",
                   linewidths=.6, zorder=3, label=label)
        ax.scatter(d.isa_cz[big], d.scramble[big], s=42, marker=mk, color=color, edgecolors=INK,
                   linewidths=.8, zorder=4)
    x = np.log(m.isa_cz)
    slope, icept = np.polyfit(x, m.scramble.clip(upper=1), 1)
    xs = np.geomspace(25, 3500, 50)
    ax.plot(xs, np.clip(icept + slope * np.log(xs), 0, 1), color=RULE, lw=4, zorder=1, solid_capstyle="round")
    ax.axhline(1, color=INK, lw=.7, ls="--")
    ax.axhline(0, color=INK, lw=.7)
    ax.text(27, 1.035, r"uniformly random bit strings ($\Gamma=1$)", fontsize=6.9, color=MUTED)
    ax.text(27, -.075, r"noiseless simulation ($\Gamma=0$)", fontsize=6.9, color=MUTED, va="top")
    r20 = m[(m.sites == 20)].set_index("protocol")
    for p, text, dx, dy in [("paper_grid", "40 qubits, nine-node", -14, 9),
                            ("reused", "40 qubits, reuse", 12, 5), ("joint", "40 qubits, joint", 12, 2)]:
        ax.annotate(text, (r20.loc[p, "isa_cz"], r20.loc[p, "scramble"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.8, ha="right" if dx < 0 else "left", color=INK,
                    arrowprops=dict(arrowstyle="-", lw=.5, color=MUTED, shrinkA=0, shrinkB=3))
    ax.set(xscale="log", xlim=(25, 4000), ylim=(-.17, 1.2), xlabel="Native CZ gates after routing (Z setting)",
           ylabel="Normalized deviation, $\\Gamma$")
    grid(ax, "both")
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="none", ms=6.5, mfc="white", mec=INK, mew=.8))
    l.append("Outlined: 40 system qubits")
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=6.8, handletextpad=.3,
              labelspacing=.3, columnspacing=.8)
    save(fig, "budget")
    return slope, icept, np.corrcoef(x, m.scramble)[0, 1]


def energies():
    """Simulation vs hardware as the chain grows, plus survival of the particle-number sector."""
    m = _chain_table()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(PAGE, 2.45), layout="constrained")
    series = [("chain", "coherent", GRAY, "o", "Coarse control"), ("chain", "collective", BLUE, "s", "Two-tap filter"),
              ("quadrature", "fine_control", "#4d4d4d", "v", "Fine control"),
              ("quadrature", "paper_grid", AQUA, "D", "Nine-node filter")]
    for suite, p, color, mk, label in series:
        d = m[(m.suite == suite) & (m.protocol == p)].sort_values("sites")
        q = 2 * d.sites
        ax.plot(q, d.ideal / d.sites, ls="--", color=color, lw=1.1)
        ax.errorbar(q, d.per_site, yerr=1.96 * d.per_site_se, fmt=mk + "-", color=color, ms=4.3, mec="white",
                    mew=.6, label=label)
        bx.plot(q, 100 * d.sector, mk + "-", color=color, ms=4.3, mec="white", mew=.6, label=label)
    ax.axhline(1, color=INK, lw=.7, ls="--")
    ax.axhline(0, color=INK, lw=.7)
    ax.text(41, 1.0, "random\nstrings", fontsize=6.8, color=MUTED, va="center")
    ax.text(41, 0, "Néel\nstate", fontsize=6.8, color=MUTED, va="center")
    ax.set(xlabel="System qubits", ylabel=r"Energy per site, $E/(Lt)$", xticks=[8, 12, 16, 20, 40],
           xlim=(6, 47), ylim=(-.12, 1.18))
    grid(ax)
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=GRAY, marker="o", ms=3.5, label="QPU, 95% CI"),
          Line2D([], [], color=GRAY, ls="--", lw=1.1, label="Matched simulation")]
    fig.legend(handles=h, loc="outside lower center", ncol=6, fontsize=7.2, columnspacing=1.4)
    tag(ax, "a", "Energy per site")

    L = np.arange(3, 21)
    bx.plot(4 * np.array([1]), [100], alpha=0)
    rand = 100 * np.array([(comb(l, l // 2) / 2 ** l) ** 2 for l in L])
    bx.plot(2 * L[L % 2 == 0], rand[L % 2 == 0], color=INK, ls="--", lw=.8)
    bx.text(41, rand[-1], "random\nstrings", fontsize=6.8, color=MUTED, va="center")
    bx.axhline(100, color=INK, lw=.7)
    bx.text(41, 100, "ideal", fontsize=6.8, color=MUTED, va="bottom")
    bx.set(yscale="log", xlabel="System qubits", ylabel="Shots with correct particle\nnumber in each spin (%)",
           xticks=[8, 12, 16, 20, 40], xlim=(6, 47), ylim=(2, 140))
    bx.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    bx.minorticks_off()
    grid(bx)
    tag(bx, "b", "Particle-number retention (Z basis)")
    save(fig, "energy")


def shots(allrows):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(PAGE, 2.05), layout="constrained")
    n = np.array([64, 256, 1024, 4096])
    for l, color, mk in [(4, ORANGE, "o"), (20, BLUE, "s")]:
        d = allrows.query("suite == 'chain' and protocol == 'collective' and sites == @l").sort_values("shots_per_basis")
        ideal = d.ideal.iloc[0]
        ax.fill_between(d.shots_per_basis, d.energy - 1.96 * d.se - ideal, d.energy + 1.96 * d.se - ideal,
                        color=color, alpha=.14, lw=0)
        ax.plot(d.shots_per_basis, d.energy - ideal, mk + "-", color=color, mec="white", mew=.6,
                label=f"{2*l} qubits")
        bx.loglog(d.shots_per_basis, d.se, mk + "-", color=color, mec="white", mew=.6, label=f"{2*l} qubits, shot SE")
        b = d.dropna(subset=["block_sd"])
        bx.loglog(b.shots_per_basis, b.block_sd, mk, ms=7, mfc="none", color=color, mew=1)
        bx.loglog(n, d.se.iloc[0] * np.sqrt(64 / n), ":", color=color, lw=1)
    ax.axhline(0, color=INK, lw=.7)
    ax.text(4000, -.15, "noiseless simulation", fontsize=6.8, color=MUTED, va="top", ha="right")
    ax.set(xscale="log", xlabel="Shots per measurement basis", ylabel=r"Measured $-$ simulated energy ($t$)",
           ylim=(-.8, 7))
    ax.set_xticks(n, ["64", "256", "1,024", "4,096"])
    ax.minorticks_off()
    grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, .9))
    tag(ax, "a", "Deviation from simulation (shaded: 95% CI)")
    bx.set(xlabel="Shots per measurement basis", ylabel=r"Uncertainty in total energy ($t$)")
    bx.set_xticks(n, ["64", "256", "1,024", "4,096"])
    bx.minorticks_off()
    bx.set_yticks([.05, .1, .2, .5, 1], ["0.05", "0.1", "0.2", "0.5", "1"])
    grid(bx, "both")
    h, _ = bx.get_legend_handles_labels()
    bx.legend(handles=h + [Line2D([], [], color=GRAY, marker="o", ls="none", mfc="none", ms=6, label="SD of disjoint blocks"),
                           Line2D([], [], color=GRAY, ls=":", label=r"$1/\sqrt{N}$ from 64 shots")],
              loc="lower left")
    tag(bx, "b", "Statistical uncertainty")
    save(fig, "shots")


def scaling(cpu):
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.95), layout="constrained")
    ax, bx, cx, dx = axes
    res = pd.read_csv(RESULTS / "resources.csv").query("basis == 'Z'")
    for p, suite, color, mk, label in [("collective", "chain", BLUE, "s", "Two-tap"),
                                       ("paper_grid", "quadrature", AQUA, "D", "Nine-node")]:
        d = res[(res.protocol == p) & (res.suite == suite)].sort_values("sites")
        q = 2 * d.sites
        ax.plot(q, d.isa_cz, mk + "-", color=color, mec="white", mew=.6, label=label)
        ax.plot(q, d.logical_2q, "--", color=color, lw=1.1)
        bx.plot(q, d.isa_depth, mk + "-", color=color, mec="white", mew=.6)
        bx.plot(q, d.logical_depth, "--", color=color, lw=1.1)
    for a, lab, title in [(ax, "Two-qubit gates", "Entangling gates"), (bx, "Circuit depth", "Depth")]:
        a.set(yscale="log", xlabel="System qubits", ylabel=lab, xticks=[8, 20, 40])
        grid(a)
    ax.set_ylim(50, 5000)
    bx.set_ylim(5, 3000)
    ax.legend(loc="upper left", handlelength=1.4)
    bx.legend(handles=[Line2D([], [], color=GRAY, marker="o", ms=3.5, label="Native (routed)"),
                       Line2D([], [], color=GRAY, ls="--", lw=1.1, label="Logical")],
              loc="lower right", handlelength=1.4)
    tag(ax, "a")
    tag(bx, "b")

    q = np.arange(4, 42, 2)
    dense = 16 * np.array([comb(k // 2, k // 4) ** 2 for k in q]) / 2 ** 20
    full = 16 * 2.0 ** q / 2 ** 20
    cx.semilogy(q, full, color=ORANGE, lw=1.2, label=r"State vector, $2^n$")
    cx.semilogy(q, dense, color=ORANGE, ls="--", lw=1.2, label="Fixed-$N$ sector")
    sizes = [2 * s["sites"] for s in cpu]
    cx.semilogy(sizes, [s["peak_rss_mib"] for s in cpu], "o-", color=BLUE, mec="white", mew=.6,
                label="MPS (measured)")
    cx.plot([40], [509 * 1024], "o", color=ORANGE, ms=4)
    cx.set(xlabel="System qubits", ylabel="Memory (MiB)", xticks=[8, 20, 40], ylim=(1e-3, 1e8))
    cx.set_yticks([1e-2, 1, 1e2, 1e4, 1e6, 1e8])
    cx.minorticks_off()
    grid(cx)
    cx.legend(loc="upper left", fontsize=6.5, handlelength=1.4, labelspacing=.25)
    tag(cx, "c")

    for col, color, mk, label in [("mps_cpu_s", BLUE, "o", "MPS (Aer)"), ("sector_cpu_s", ORANGE, "s", "Exact sector")]:
        pts = sorted((2 * s["sites"], r[col]) for s in cpu for r in s["results"]
                     if r["protocol"] == "collective" and col in r)
        x, y = zip(*pts)
        dx.semilogy(x, y, mk + "-", color=color, mec="white", mew=.6, label=label)
    dx.text(38.5, .004, "40-qubit sector:\n509 GiB per vector", fontsize=6.4, color="#b4501d", ha="right")
    dx.set(xlabel="System qubits", ylabel="CPU seconds per circuit", xticks=[8, 20, 40], ylim=(1e-3, 1))
    dx.minorticks_off()
    grid(dx)
    dx.legend(loc="upper left", handlelength=1.4)
    tag(dx, "d")
    save(fig, "scaling")


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    for old in ("dynamic.pdf",):
        (FIG / old).unlink(missing_ok=True)
    small = json.loads((RESULTS / "small.json").read_text())
    filters(small)
    dimer_plot(small)
    layout_figure()
    df = pd.read_csv(RESULTS / "chain_observables.csv")
    energies()
    fit = noise_budget()
    shots(df)
    scaling(json.loads((RESULTS / "simulation.json").read_text())["sizes"])
    print(f"Figures in {FIG} use font {FONT}. Gamma vs ln(CZ): slope {fit[0]:.3f}, r = {fit[2]:.2f}")


if __name__ == "__main__":
    main()
