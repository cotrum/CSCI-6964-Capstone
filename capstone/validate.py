"""Independent channel checks and a calibrated dimer sensitivity calculation."""
import argparse
import gzip
from itertools import product
import json

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, qpy
from qiskit.circuit.classical import expr
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, Statevector, partial_trace
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from .circuits import Case, build, dimer_data, pauli_rotation
from .hardware import RESULTS, connect, save_json
from .model import trajectory


def decision(condition, bits):
    if isinstance(condition, tuple):
        bit, value = condition
        return bits[bit] == value
    if isinstance(condition, expr.Var):
        return bits[condition.var]
    if isinstance(condition, expr.Binary) and condition.op == expr.Binary.Op.BIT_XOR:
        return decision(condition.left, bits) ^ decision(condition.right, bits)
    raise ValueError(f"Unsupported condition {condition!r}")


def compact_branch_matrices(axes, angle):
    """Logical Kraus matrix for each of the compact gadget's 16 outcomes."""
    q = QuantumCircuit(8)
    mid = ClassicalRegister(4, "mid")
    q.add_register(mid)
    pauli_rotation(q, axes, [0, 1, 2], angle, [3, 4], mid)
    prep = QuantumCircuit(8)
    for i in range(3):
        prep.h(i)
        prep.cx(i, 5+i)
    bell = Statevector(prep)
    branches = []
    for outcomes in product((0, 1), repeat=4):
        state, bits, measurements = bell.copy(), {}, iter(outcomes)
        for item in q.data:
            op = item.operation
            qubits = [q.find_bit(a).index for a in item.qubits]
            if op.name == "measure":
                bit = next(measurements)
                bits[item.clbits[0]] = bit
                state = state.evolve(Operator(np.diag([1-bit, bit])), qubits)
            elif op.name == "if_else":
                branch = int(not decision(op.condition, bits))
                if branch < len(op.blocks):
                    state = state.evolve(op.blocks[branch], qubits)
            else:
                state = state.evolve(op, qubits)
        # Axes are reference, helpers, logical output. All corrected branches
        # must leave the two link helpers in |00> for the next rotation.
        choi = state.data.reshape(8, 4, 8)
        np.testing.assert_allclose(choi[:, 1:, :], 0, atol=1e-13)
        branches.append(np.sqrt(8) * choi[:, 0, :].T)
    return np.stack(branches)


def check_gadget():
    worst, probabilities = 0., []
    for axes, angle in (("XXX", .23), ("YYX", -.31), ("XXY", .27), ("YYY", .41), ("XYZ", -.37)):
        U = np.cos(angle)*np.eye(8) - 1j*np.sin(angle)*Pauli(axes[::-1]).to_matrix()
        branches = compact_branch_matrices(axes, angle)
        probs = (abs(branches)**2).sum(axis=(1, 2))/8
        amplitudes = np.einsum("ij,bij->b", U.conj(), branches)/8
        probabilities.extend(probs)
        worst = max(worst, max(abs(1 - abs(amplitudes)**2/probs)))
        np.testing.assert_allclose(probs.sum(), 1, atol=1e-13)
    assert worst < 1e-12
    return dict(branches=len(probabilities), max_choi_infidelity=worst,
                min_probability=min(probabilities), max_probability=max(probabilities))


def check_dimer():
    residuals = []
    for width, protocol in ((1,"reused"), (2,"joint")):
        _, _, V, _, initial, W, coherent = dimer_data(width)
        target = trajectory(initial, W, coherent, 2)[-1]
        qc = build(Case("dimer", 2, protocol, 2, "energy")).remove_final_measurements(inplace=False)
        measured = partial_trace(DensityMatrix(qc), list(range(2, 2+width))).data
        residuals.append(float(abs(measured - V.conj().T @ target @ V).max()))
    assert max(residuals) < 1e-11
    return residuals


def dimer_inputs():
    folder = RESULTS / "dimer"
    with gzip.open(folder / "isa.qpy.gz", "rb") as f:
        circuits = qpy.load(f)
    return json.loads((folder / "manifest.json").read_text()), circuits


def calibration():
    record, circuits = dimer_inputs()
    service, _, _ = connect()
    props = service.job(record["job_id"]).properties()
    edges, qubits = set(), set()
    for qc in circuits:
        for it in qc.data:
            ids = tuple(qc.find_bit(q).index for q in it.qubits)
            qubits.update(ids)
            if it.operation.name == "cz":
                edges.add(ids)
    data = dict(job_id=record["job_id"], last_update=props.last_update_date.isoformat(),
                assignment={}, cz_error={})
    for q in sorted(qubits):
        prop = props.qubit_property(q)
        data["assignment"][str(q)] = [prop[k][0] for k in ("prob_meas1_prep0", "prob_meas0_prep1")]
    for a, b in sorted(edges):
        data["cz_error"][f"{a},{b}"] = props.gate_error("cz", [a,b])
    save_json(RESULTS / "dimer" / "calibration.json", data)


def noisy_dimer():
    record, circuits = dimer_inputs()
    cal = json.loads((RESULTS / "dimer" / "calibration.json").read_text())
    rows = []
    for row, qc in zip(record["circuits"], circuits, strict=True):
        used = sorted({qc.find_bit(q).index for it in qc.data for q in it.qubits})
        actual = QuantumCircuit(len(used))
        noise = NoiseModel()
        for edge, rate in cal["cz_error"].items():
            a, b = map(int, edge.split(","))
            if a in used and b in used:
                noise.add_quantum_error(depolarizing_error(4*rate/3, 2), "cz", [used.index(a), used.index(b)])
        readout = {}
        for it in qc.data:
            ids = [qc.find_bit(q).index for q in it.qubits]
            if it.operation.name == "measure":
                readout[qc.find_bit(it.clbits[0]).index] = ids[0]
            else:
                actual.append(it.operation, [used.index(q) for q in ids])
        actual.save_probabilities([used.index(readout[c]) for c in (0,1)])
        sim = AerSimulator(method="density_matrix", noise_model=noise, max_parallel_threads=1)
        probs = sim.run(actual, shots=1).result().data()["probabilities"]
        assignments = []
        for c in (1,0):
            false_one, false_zero = cal["assignment"][str(readout[c])]
            assignments.append([[1-false_one, false_zero], [false_one, 1-false_zero]])
        observed = np.kron(*assignments) @ probs
        rows.append(dict(key=row["key"], probabilities=observed.tolist(),
                         energy=float(observed @ dimer_data(1)[1]), fidelity=observed[0]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch-calibration", action="store_true", help="Download the dimer job's calibration snapshot.")
    args = p.parse_args()
    if args.fetch_calibration:
        calibration()
    save_json(RESULTS / "validation.json", dict(compact=check_gadget(),
              dimer_matrix_residual=check_dimer(), noisy_dimer=noisy_dimer()))
    print("Exact dimer and compact-channel checks passed.")


if __name__ == "__main__":
    main()
