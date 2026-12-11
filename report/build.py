"""Refresh the report tables, then build the IEEEtran PDF with pdfLaTeX and BibTeX."""
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"


def read_rows(name):
    with (RESULTS / name).open(newline="") as file:
        return list(csv.DictReader(file))


def write_table(name, rows):
    directory = REPORT / "tables"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.tex").write_text(
        "% Generated from the archived experiment CSV files by build.py.\n"
        + "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    )


def refresh_tables():
    obs = read_rows("chain_observables.csv")
    costs = {(r["sites"], r["protocol"]): r["isa_cz"] for r in read_rows("resources.csv")
             if r["suite"] == "width" and r["basis"] == "Z"}
    width = {(r["sites"], r["protocol"]): r for r in obs
             if r["suite"] == "width" and r["shots_per_basis"] == "4096"}

    def estimate(mean, se):
        return "$" + rf"{float(mean):.3f}\pm{float(se):.3f}" + "$"

    rows = []
    for sites in ("4", "10", "20"):
        a, b = width[sites, "reused"], width[sites, "joint"]
        diff = float(b["energy"]) - float(a["energy"])
        se = math.hypot(float(a["se"]), float(b["se"]))
        rows.append((2 * int(sites), estimate(a["energy"], a["se"]), estimate(b["energy"], b["se"]),
                     estimate(diff, se), f'{costs[sites, "reused"]} / {costs[sites, "joint"]}'))
    write_table("width", rows)
    write_table("shots", [(r["shots_per_basis"], f'{float(r["energy"]):.3f}', f'{float(r["se"]):.3f}',
                           f'{float(r["block_sd"]):.3f}' if r["block_sd"] else "---", r["block_count"])
                          for r in obs if (r["suite"], r["sites"], r["protocol"]) == ("chain", "20", "collective")])
    lookup = {(r["suite"], r["protocol"]): r for r in read_rows("resources.csv")
              if r["sites"] == "20" and r["basis"] == "Z"}
    names = {"coherent": ("Coarse control", 0), "collective": ("Collective two-tap", 1),
             "reused": ("Sequential two-tap", 1), "joint": ("Joint two-tap", 2),
             "fine_control": ("Fine control", 0), "paper_grid": ("Nine-node filter", 1)}
    rows = []
    for r in obs:
        if r["sites"] == "20" and r["shots_per_basis"] == "4096":
            native = lookup[r["suite"], r["protocol"]]
            title, baths = names[r["protocol"]]
            rows.append((title, baths, f'{float(r["ideal"]):.3f}', estimate(r["energy"], r["se"]),
                         native["isa_cz"], native["isa_depth"], f'{100 * float(r["sector"]):.2f}'))
    write_table("forty", rows)
    write_table("jobs", [(r["suite"].capitalize(), r"\texttt{" + r["job"] + "}", r["pubs"],
                          f'{float(r["wait_s"]):.1f}', f'{float(r["running_wall_s"]):.1f}',
                          f'{float(r["circuit_execution_s"]):.2f}', r["qpu_charge_s"])
                         for r in read_rows("jobs.csv")])


def build():
    refresh_tables()
    for name in ("pdflatex", "bibtex"):
        if not shutil.which(name):
            raise SystemExit(f"Install {name} and IEEEtran as described in README.md.")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy2(REPORT / "references.bib", work)
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
                   f"-output-directory={work}", "capstone.tex"]
        for args, cwd in [(command, REPORT), (["bibtex", "capstone"], work),
                          (command, REPORT), (command, REPORT)]:
            run = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
            if run.returncode:
                raise SystemExit((run.stdout + run.stderr)[-4500:])
        log = (work / "capstone.log").read_text(errors="replace")
        if "undefined references" in log or "undefined citations" in log:
            raise SystemExit("Unresolved references in the final LaTeX pass.")
        destination = REPORT / "capstone-report.pdf"
        with tempfile.NamedTemporaryFile(dir=REPORT, suffix=".pdf", delete=False) as f:
            f.write((work / "capstone.pdf").read_bytes())
        os.replace(f.name, destination)
        print(f"Built {destination}")


if __name__ == "__main__":
    build()
