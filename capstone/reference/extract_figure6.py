"""Read Figure 6 checkpoints from the authors' four vector PDFs.

Usage: python capstone/reference/extract_figure6.py /path/to/PRR_2024/figures
Only regeneration of the reference CSV requires PyMuPDF.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pymupdf


COLORS = {(0., .5, 0.): "exact", (0., 0., 1.): "small_step", (1., 0., 0.): "discrete"}


def read_panel(pdf, x_ticks, y_ticks):
    with pymupdf.open(pdf) as doc:
        paths = doc[0].get_drawings()
    # Major tick marks in the authors' Matplotlib PDFs are 3.5 points long.
    x_marks, y_marks = [], []
    curves = {}
    for path in paths:
        items = path["items"]
        if len(items) == 1 and items[0][0] == "l" and path["type"] == "fs":
            _, start, end = items[0]
            if np.isclose(end.y - start.y, 3.5):
                x_marks.append(start.x)
            if np.isclose(start.x - end.x, 3.5):
                y_marks.append(start.y)
        if path["type"] == "s" and path["color"] in COLORS and len(items) > 10:
            name = COLORS[path["color"]]
            if name in curves or any(item[0] != "l" for item in items):
                raise ValueError(f"Unexpected curve in {pdf}")
            curves[name] = np.array([items[0][1]] + [item[2] for item in items])
    x_map = np.polynomial.Polynomial.fit(x_marks, x_ticks, 1)
    y_map = np.polynomial.Polynomial.fit(y_marks, y_ticks, 1)
    return {name: (x_map(points[:, 0]), y_map(points[:, 1])) for name, points in curves.items()}


def extract(folder):
    rows = []
    for axis, suffix, ticks, probes in (
        ("time", "time", [0, 20, 40, 60, 80, 100], [0, .5, 2, 5, 10, 20, 40, 60, 80, 100]),
        ("hamiltonian_time", "H_time", [2, 3, 4, 5], [100, 300, 1000, 3000, 6000, 10000, 30000, 60000]),
    ):
        energies = read_panel(folder / f"Hubbard_4_energy_{suffix}.pdf", ticks, range(-2, 4))
        populations = read_panel(folder / f"Hubbard_4_overlap_{suffix}.pdf", ticks, np.arange(6)/5)
        methods = ["small_step", "discrete"] if axis == "hamiltonian_time" else list(COLORS.values())
        for name in methods:
            for value in probes:
                x = np.log10(value) if axis == "hamiltonian_time" else value
                xe, energy = energies[name]
                xp, population = populations[name]
                if x > min(xe[-1], xp[-1]) + 1e-5:
                    continue
                rows.append((axis, name, value, f"{np.interp(x, xe, energy):.6f}",
                             f"{np.interp(x, xp, population):.6f}"))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    rows = extract(args.figures)
    with Path(__file__).with_name("figure6.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["axis", "method", "coordinate", "energy", "ground_population"])
        writer.writerows(rows)
