"""Submit named, tagged hardware batches once, or collect their ordered shots."""
import argparse
import fcntl
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import importlib.metadata as metadata
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from qiskit import qpy, transpile
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.executor_sampler import Sampler

from .circuits import SEED, build, cases

TAG = "qcog-f26-lindblad-cotrum-azizm2"
INSTANCE = "CSCI-4620-dedicated"
BACKEND = "ibm_rensselaer"
SUITES = ("dimer", "chain", "width", "dynamic", "quadrature")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def connect():
    service = QiskitRuntimeService(name=os.environ.get("QISKIT_ACCOUNT"))
    matching = [i["crn"] for i in service.instances() if i.get("name") == INSTANCE]
    if len(matching) != 1:
        raise RuntimeError(f"Select a saved IBM account with access to {INSTANCE}.")
    return service, service.backend(BACKEND, instance=matching[0]), matching[0]


def placement(case, n):
    if case.family == "dimer":
        return [31, 41, 30, 40][:n]
    up, down = [], []
    for i in range(case.sites):
        band, col = divmod(i, 8)
        col = 1 + (7-col if band % 2 else col)
        up.append(10*(3+2*band)+col)
        down.append(up[-1]+10)
    width = {"joint": 2, "collective": 1, "reused": 1, "coherent": 0, "paper_grid": 1, "fine_control": 0}[case.protocol]
    return up + down + [30, 40][:width] + ([20, 21] if case.synthesis == "compact" else [])


def resources(qc):
    counts = Counter()
    interaction_qubits = set()
    for item in qc.data:
        op = item.operation
        counts[op.name] += 1
        if hasattr(op, "blocks"):
            # All conditional branches in the compact protocol are one-qubit gates.
            continue
        if op.num_qubits > 1 and op.name != "barrier":
            interaction_qubits.update(qc.find_bit(q).index for q in item.qubits)
    return dict(depth=qc.depth(), operations=dict(counts),
                two_qubit=sum(len(x.qubits) == 2 and not hasattr(x.operation, "blocks")
                              and x.operation.name != "barrier" for x in qc.data),
                entangling_support=sorted(interaction_qubits),
                multi_qubit=sum(len(x.qubits) > 2 and not hasattr(x.operation, "blocks")
                                for x in qc.data))


def submit(service, backend, instance, suite, root=RESULTS, run_id=None):
    folder = root / suite
    folder.mkdir(parents=True, exist_ok=True)
    # Serialize submissions that share a local manifest (including retry after a disconnect).
    lock = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        submit_locked(service, backend, instance, suite, folder, run_id)
    finally:
        os.close(lock)


def submit_locked(service, backend, instance, suite, folder, run_id):
    manifest_path = folder / "manifest.json"
    group_tag = "-".join(x for x in (TAG, suite, run_id) if x)
    existing = service.jobs(limit=5, instance=instance, backend_name=BACKEND, job_tags=[group_tag])
    if manifest_path.exists() and existing:
        record = json.loads(manifest_path.read_text())
        ids = [j.job_id() for j in existing]
        if record.get("job_id") and record["job_id"] not in ids:
            raise RuntimeError("Saved job does not match the tagged history.")
        if not record.get("job_id"):
            if len(ids) != 1:
                raise RuntimeError("Ambiguous tagged submission history.")
            record["job_id"] = ids[0]
            save_json(manifest_path, record)
        print(suite, record["job_id"], "already submitted", flush=True)
        return
    if existing or (manifest_path.exists() and json.loads(manifest_path.read_text()).get("job_id")):
        raise RuntimeError("Inconsistent local and IBM job history. Check before submitting.")
    rows, circuits = [], []
    for case in cases(suite):
        start, wall = process_time(), perf_counter()
        raw = build(case)
        layout = placement(case, raw.num_qubits)
        isa = transpile(raw, backend, optimization_level=2, seed_transpiler=SEED,
                        initial_layout=layout, num_processes=1)
        cpu, elapsed = process_time()-start, perf_counter()-wall
        before, after = resources(raw), resources(isa)
        if case.sites == 20:
            # Audit before readout: all 40 system wires participate in interactions.
            assert set(range(40)).issubset(before["entangling_support"])
            assert len(after["entangling_support"]) >= 40
        rows.append(dict(case=asdict(case), key=case.key, logical_width=raw.num_qubits,
                         initial_layout=layout, final_layout=isa.layout.final_index_layout(),
                         logical=before, isa=after, compile_cpu_s=cpu, compile_wall_s=elapsed))
        circuits.append(isa)
    with gzip.open(folder / "isa.qpy.gz", "wb") as f:
        qpy.dump(circuits, f)
    shots = 4096
    opts = dict(environment=dict(job_tags=[TAG, group_tag]), twirling=dict(enable_gates=False,
                enable_measure=False), dynamical_decoupling=dict(enable=False))
    rec = dict(backend=BACKEND, instance_name=INSTANCE, tags=[TAG, group_tag], shots=shots,
               suite=suite, seed=SEED, optimization_level=2, options=opts,
               versions={p: metadata.version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime")},
               prepared_utc=datetime.now(timezone.utc).isoformat(), circuits=rows)
    save_json(manifest_path, rec)
    job = Sampler(mode=backend, options=opts).run(circuits, shots=shots)
    rec["job_id"] = job.job_id()
    save_json(manifest_path, rec)
    print(suite, job.job_id(), len(circuits), "circuits", flush=True)


def collect(service, suite, root=RESULTS):
    folder = root / suite
    path = folder / "manifest.json"
    record = json.loads(path.read_text())
    job = service.job(record["job_id"])
    print(suite, job.job_id(), job.status(), flush=True)
    if job.status() in ("ERROR", "CANCELLED"):
        raise RuntimeError(job.error_message() or job.status())
    pubs = job.result()
    if len(pubs) != len(record["circuits"]):
        raise ValueError("Unexpected number of hardware results")
    arrays = {}
    for row, pub in zip(record["circuits"], pubs, strict=True):
        for register in pub.data.keys():
            bits = getattr(pub.data, register)
            if bits.num_shots != record["shots"]:
                raise ValueError("Incomplete hardware result")
            # Qiskit packs little-endian qubit indices into big-endian byte strings.
            arrays[row["key"] + "__" + register] = bits.array
    with (folder / "shots.npz.tmp").open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(folder / "shots.npz.tmp", folder / "shots.npz")
    metrics = job.metrics()
    timing = getattr(pubs.metadata.get("executor"), "chunk_timing", None)
    spans = [dict(start=t.start.isoformat(), stop=t.stop.isoformat()) for t in (timing or [])]
    save_json(folder / "execution.json", dict(job_id=job.job_id(), backend=job.backend().name,
              status=job.status(), tags=job.tags, timestamps=metrics.get("timestamps"),
              usage=metrics.get("usage"), num_circuits=len(pubs),
              circuits_execution_time_ns=metrics.get("circuits_execution_time_ns"), chunk_spans=spans))
    print(suite, "collected", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("submit", "collect", "status"))
    p.add_argument("suite", choices=(*SUITES, "all"))
    p.add_argument("--repeat-id", help="Fresh replicate label. Its data go under results/repeats/LABEL.")
    args = p.parse_args()
    if args.repeat_id and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", args.repeat_id):
        p.error("Use 1–24 lowercase letters, digits or hyphens for the replicate label.")
    root = RESULTS / "repeats" / args.repeat_id if args.repeat_id else RESULTS
    service, backend, instance = connect()
    for suite in SUITES if args.suite == "all" else [args.suite]:
        if args.action == "submit":
            submit(service, backend, instance, suite, root, args.repeat_id)
        elif args.action == "collect":
            collect(service, suite, root)
        else:
            path = root / suite / "manifest.json"
            if path.exists():
                jid = json.loads(path.read_text()).get("job_id")
                print(suite, jid, service.job(jid).status() if jid else "prepared")


if __name__ == "__main__":
    main()
