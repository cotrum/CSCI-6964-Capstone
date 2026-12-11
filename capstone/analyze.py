"""Turn packed, ordered IBM shot records into energies and sampling errors."""
from collections import defaultdict
import csv
from datetime import datetime
import json

import numpy as np

from .circuits import dimer_data
from .hardware import RESULTS, SUITES
from .model import U

SHOTS = (64, 256, 1024, 4096)


def csv_write(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bit_columns(packed, width):
    return np.unpackbits(packed, axis=-1)[:, ::-1][:, :width].astype(np.int8)


def mean_se(samples):
    return float(np.mean(samples)), float(np.std(samples, ddof=1) / np.sqrt(len(samples)))


def chain_samples(pubs, sites):
    n = 2*sites
    groups = {}
    for basis in "XYZ":
        data = bit_columns(pubs[basis]["data"], n)
        if basis == "Z":
            # Count locally on each shot. The within-basis covariance matters.
            groups[basis] = U * (data[:, :sites] * data[:, sites:]).sum(axis=1)
            good = (data[:, :sites].sum(axis=1) == sites//2) & (data[:, sites:].sum(axis=1) == sites//2)
            doublons = data[:, :sites] * data[:, sites:]
        else:
            signs = 1 - 2 * data
            pairs = signs[:, :-1] * signs[:, 1:]
            groups[basis] = -.5 * (pairs.sum(axis=1) - pairs[:, sites-1])
    return groups, good, doublons


def analyze():
    chain, dimer, job_rows, resource_rows, sites_rows = [], [], [], [], []
    ideal = json.loads((RESULTS / "simulation.json").read_text())["sizes"]
    refs = {(s["sites"], r["protocol"]): (r, s["ground"]) for s in ideal for r in s["results"]}
    for suite in SUITES:
        path = RESULTS / suite
        rec = json.loads((path / "manifest.json").read_text())
        execution = json.loads((path / "execution.json").read_text())
        times = {k: datetime.fromisoformat(v) for k,v in execution["timestamps"].items()}
        assert execution["status"] == "DONE" and execution["job_id"] == rec["job_id"]
        job_rows.append(dict(suite=suite, job=rec["job_id"], backend=rec["backend"], shots=rec["shots"],
                             pubs=len(rec["circuits"]), created=times["created"].isoformat(),
                             running=times["running"].isoformat(), finished=times["finished"].isoformat(),
                             wait_s=(times["running"]-times["created"]).total_seconds(),
                             running_wall_s=(times["finished"]-times["running"]).total_seconds(),
                             circuit_execution_s=execution["circuits_execution_time_ns"]/1e9,
                             qpu_charge_s=execution["usage"]["qpu_charge_time_seconds"]))
        grouped = defaultdict(dict)
        with np.load(path / "shots.npz", allow_pickle=False) as arrays:
            for row in rec["circuits"]:
                key, c = row["key"], row["case"]
                bits = {k: arrays[key+"__"+k] for k in ("data","bath","mid") if key+"__"+k in arrays}
                assert bits["data"].shape[0] == rec["shots"]
                pre, post = row["logical"], row["isa"]
                resource_rows.append(dict(suite=suite, key=key, sites=c["sites"], protocol=c["protocol"],
                     basis=c["basis"], synthesis=c["synthesis"], logical_width=row["logical_width"],
                     logical_support=len(pre["entangling_support"]), isa_support=len(post["entangling_support"]),
                     logical_2q=pre["two_qubit"], logical_multiqubit=pre["multi_qubit"],
                     logical_depth=pre["depth"], isa_cz=post["operations"].get("cz",0),
                     isa_depth=post["depth"], isa_measure=post["operations"].get("measure",0),
                     isa_reset=post["operations"].get("reset",0), isa_if=post["operations"].get("if_else",0),
                     compile_cpu_s=row["compile_cpu_s"], compile_wall_s=row["compile_wall_s"]))
                if suite == "dimer":
                    E = dimer_data(1)[1]
                    outcomes = bits["data"][:, -1]
                    assert np.all(outcomes < 4)
                    for shots in SHOTS:
                        mean, se = mean_se(E[outcomes[:shots]])
                        fidelity, fse = mean_se(outcomes[:shots] == 0)
                        dimer.append(dict(key=key, protocol=c["protocol"], rounds=c["rounds"],
                                     shots=shots, energy=mean, energy_se=se, energy_error=mean-E[0],
                                     fidelity=fidelity, fidelity_se=fse))
                else:
                    grouped[(c["sites"], c["protocol"], c["synthesis"])][c["basis"]] = bits
        for (l,p,s), pubs in grouped.items():
            model, ground = refs[l,p]
            groups, good, doublons = chain_samples(pubs, l)
            for i in range(l):
                obs, se = mean_se(doublons[:, i])
                sites_rows.append(dict(suite=suite, sites=l, protocol=p, synthesis=s, site=i,
                                       doublon=obs, se=se, ideal=model["local_doublons"][i]))
            for shots in SHOTS:
                estimates = [mean_se(g[:shots]) for g in groups.values()]
                energy = sum(v for v, _ in estimates)
                se = np.sqrt(sum(e*e for _, e in estimates))
                sector, sector_se = mean_se(good[:shots])
                bath = bit_columns(pubs["Z"]["bath"], 2 if p == "joint" else 1) if "bath" in pubs["Z"] else None
                b, bse = mean_se(bath[:shots].any(axis=1)) if bath is not None else (None,None)
                # Independent, disjoint shot blocks give an empirical check on the
                # model-based SE. Align the within-basis block indices by convention.
                blocks = sum(g.reshape(-1, shots).mean(axis=1) for g in groups.values())
                block_sd = np.std(blocks, ddof=1) if len(blocks)>1 else None
                chain.append(dict(suite=suite, sites=l, protocol=p, synthesis=s, shots_per_basis=shots,
                                energy=energy, se=se, per_site=energy/l, per_site_se=se/l,
                                ideal=model["energy"], readout_model=model["noisy_readout_energy"],
                                ground=ground, sector=sector, sector_se=sector_se, bath=b, bath_se=bse,
                                ideal_bath=model["bath_nonzero"], kinetic=estimates[0][0]+estimates[1][0],
                                interaction=estimates[2][0], block_count=len(blocks), block_sd=block_sd))
    csv_write("chain_observables.csv", chain)
    csv_write("local_occupations.csv", sites_rows)
    csv_write("dimer_observables.csv", dimer)
    csv_write("resources.csv", resource_rows)
    csv_write("jobs.csv", job_rows)


if __name__ == "__main__":
    analyze()
