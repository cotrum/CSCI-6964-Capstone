"""CPU references. Run each scale in a fresh process to isolate peak RSS."""
import argparse
import json
import platform
import resource
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

from .circuits import Case, FILTER_TIME, SEED, STEP, build
from .hardware import RESULTS, save_json
from .model import U, collision, filtered_jump, first_bond, paper_filter, quadrature_weights, sector, small_model, trajectory


def exact_small():
    series, refinements = [], []
    for l in (2, 4):
        for width in (1, 2):
            H, E, V, jumps, neel, W, coherent = small_model(l, width, 2.)
            states = trajectory(neel, W, coherent, 12)
            for r, rho in enumerate(states):
                series.append(dict(sites=l, width=width, rounds=r,
                                   energy=np.trace(H @ rho).real, ground=E[0],
                                   fidelity=np.vdot(V[:, 0], rho @ V[:, 0]).real))
            if l != 2:
                continue
            rates = [K.conj().T @ K for K in jumps]

            def rhs(t, flat):
                x = flat.reshape(H.shape)
                dx = -1j * (H @ x - x @ H)
                for K, rate in zip(jumps, rates):
                    dx += K @ x @ K.conj().T - (rate @ x + x @ rate)/2
                return dx.ravel()

            exact = solve_ivp(rhs, (0, 4), states[0].ravel(), rtol=1e-11, atol=1e-13)
            assert exact.success
            target = exact.y[:, -1].reshape(H.shape)
            for h in (2., 1., .5, .25, .125):
                *_, matrices, evolution = small_model(l, width, h)
                final = trajectory(neel, matrices, evolution, round(4/h))[-1]
                d = np.abs(np.linalg.eigvalsh(final-target)).sum()/2
                refinements.append(dict(width=width, step=h, trace_distance=d))
    # Original Hubbard-4 bond operator and paper filter, separately from the
    # two density jumps used by the notebooks. Evolve both from the same Neel state.
    Hs, _, neel, masks = sector(4)
    H = Hs.toarray()
    E, V = np.linalg.eigh(H)
    A = first_bond(masks)
    gaps = E[:, None] - E[None, :]
    gap = E[1]-E[0]
    # The paper centers U(n_up-1/2)(n_dn-1/2): subtract U*L/4 at half filling.
    # Use the operator norm of that Hamiltonian restricted to our sector.
    bandwidth = max(abs(E-U*4/4))
    reference = lambda w: paper_filter(w, bandwidth, gap)
    def two_tap(w):
        return (1 + 1j*np.exp(1j*FILTER_TIME*w))/2
    singlet = np.zeros(len(E))
    for i, up in enumerate(masks):
        if int(up & 3).bit_count() == 1:
            j = list(masks).index(15 ^ int(up))
            singlet[i*len(masks)+j] = .5
    singlet -= np.vdot(V[:, 0], singlet)*V[:, 0]
    singlet /= np.linalg.norm(singlet)
    filters, profiles = [], []
    dt, w = quadrature_weights()
    def grid(gaps):
        return sum(c*np.exp(1j*j*dt*gaps) for j, c in zip(range(-4,5), w))

    for name, f in (("sharp", lambda w: w < -1e-10), ("paper_erf", reference), ("two_tap", two_tap), ("paper_grid", grid)):
        K = filtered_jump(E, V, A, f)
        dark_leak = np.linalg.norm((np.eye(len(E))-np.outer(V[:, 0], V[:, 0])) @ K @ V[:, 0])**2
        weight = np.abs((V.conj().T @ K @ V))**2
        filters.append(dict(name=name, ground_excitation_rate=dark_leak,
                       uphill_fraction=weight[gaps>1e-10].sum()/weight.sum()))
        W, coherent = collision([K], STEP), expm(-1j * STEP * H)
        for prep, initial in (("neel", neel), ("orthogonal_singlet", singlet)):
            states = trajectory(initial, [W], coherent, 200)
            for r in (0, 1, 2, 4, 8, 16, 32, 64, 100, 200):
                rho = states[r]
                profiles.append(dict(name=name, initial=prep, rounds=r, energy=np.trace(rho @ H).real,
                                     fidelity=np.vdot(V[:, 0], rho @ V[:, 0]).real))
    return dict(series=series, refinement=refinements, filters=filters, profiles=profiles,
                paper_bandwidth=bandwidth, paper_gap=gap)


def mps_circuit(l, protocol):
    """Purify one round. Interleave tensor axes for short-range contractions."""
    raw = build(Case("chain", l, protocol, 1, "Z"))
    n = 2*l
    nb = {"coherent": 0, "reused": 2, "joint": 2, "collective": 1, "paper_grid": 1, "fine_control": 0}[protocol]
    qc = QuantumCircuit(n+nb)
    system = [nb+2*i for i in range(l)] + [nb+2*i+1 for i in range(l)]
    mapping = system + list(range(nb))
    for instr in raw.data:
        name = instr.operation.name
        if name == "measure":
            continue
        if name == "reset":
            if protocol != "reused":
                raise ValueError("Purification here handles one reused-bath reset.")
            mapping[n] = 1
            continue
        qc.append(instr.operation, [mapping[raw.find_bit(q).index] for q in instr.qubits])
    bonds = [(q, q+1) for q in range(n-1) if q != l-1]
    for j, (left, right) in enumerate(bonds):
        for axis in "XY":
            qc.save_expectation_value(Pauli(axis * 2), [system[left], system[right]], f"{axis}{j}")
    for i in range(l):
        qc.save_probabilities([system[i], system[l+i]], label=f"occ{i}")
    if nb:
        qc.save_probabilities([mapping[n]] if protocol != "joint" else [0, 1], label="bath")
    return qc, len(bonds)


def mps_reference(l, protocol, threshold=1e-16, bond_cap=None):
    qc, bonds = mps_circuit(l, protocol)
    sim = AerSimulator(method="matrix_product_state", max_parallel_threads=1,
                       matrix_product_state_truncation_threshold=threshold,
                       matrix_product_state_max_bond_dimension=bond_cap)
    if bond_cap is not None:
        # Aer 0.18's pessimistic preflight for the long echo ignores the MPS
        # bond cap. The state tensors are bounded by 2*n*bond_cap**2 entries.
        sim.set_options(max_memory_mb=-1)
    qc = transpile(qc, sim, optimization_level=0, num_processes=1, seed_transpiler=SEED)
    result = sim.run(qc, shots=1, seed_simulator=SEED).result()
    if not result.success:
        raise RuntimeError(result.status)
    saved = result.data()
    kinetic = -0.5 * sum(saved[f"{axis}{j}"] for axis in "XY" for j in range(bonds))
    occ = np.stack([saved[f"occ{i}"] for i in range(l)])
    doublons = occ[:, 3].sum()
    p = .02
    # Independent symmetric readout flips in each measurement basis.
    noisy_d = ((1-p)**2*occ[:, 3] + p*(1-p)*(occ[:, 1]+occ[:, 2]) + p*p*occ[:, 0]).sum()
    return dict(sites=l, protocol=protocol, kinetic=kinetic, doublons=doublons,
                energy=kinetic+U*doublons, noisy_readout_energy=(1-2*p)**2*kinetic+U*noisy_d,
                bath_nonzero=1-saved["bath"][0] if "bath" in saved else None,
                local_doublons=occ[:, 3].tolist())


def sector_reference(l, protocol):
    """Independent sector propagation with full (unpruned) Heisenberg evolution.

    Arrays have axes [environment, up-occupation index, down-occupation index].
    Hopping is a direct two-level rotation on unequal adjacent occupation bits.
    """
    H, _, neel, masks = sector(l)
    k = len(masks)
    index = {int(mask): i for i, mask in enumerate(masks)}
    moves = []
    for j in range(l-1):
        yes = np.where((((masks >> j) ^ (masks >> (j+1))) & 1) != 0)[0]
        perm = [index[int(masks[i]) ^ (3 << j)] for i in yes]
        moves.append((yes, perm))
    doub = np.bitwise_count(masks[:, None] & masks)

    def rotate(a, spin, site, angle, axis=None, bath_index=0):
        view = a if spin == 0 else a.swapaxes(1, 2)
        yes, perm = moves[site]
        incoming = view[:, perm, :]
        if axis is not None:
            b = np.arange(len(view))
            incoming = incoming[b ^ (1 << bath_index)]
            if axis == "Y":
                incoming *= np.where(b & (1 << bath_index), 1j, -1j)[:, None, None]
            elif axis != "X":
                sign = np.where(b & (1 << bath_index), 1, -1)
                incoming *= np.exp(1j * float(axis) * sign)[:, None, None]
        view[:, yes, :] = np.cos(angle)*view[:, yes, :] - 1j*np.sin(angle)*incoming

    def propagate(a, dt, symmetric, inverse=False):
        layers = [("even", 1), ("odd", 1), ("U", 1)]
        if symmetric:
            layers = [("U", .5), ("even", .5), ("odd", 1), ("even", .5), ("U", .5)]
        for layer, frac in reversed(layers) if inverse else layers:
            h = dt * frac * (-1 if inverse else 1)
            if layer == "U":
                a *= np.exp(-1j*U*h*doub)
            else:
                for j in range(int(layer == "odd"), l-1, 2):
                    for spin in (0, 1):
                        rotate(a, spin, j, -h)

    wave = np.zeros((k, k), complex)
    wave.flat[neel] = 1
    states = [wave]
    groups = [[0], [1]] if protocol == "reused" else [[0, 1]]
    width = 2 if protocol == "joint" else 1
    bath_prob = None
    if protocol in ("paper_grid", "fine_control"):
        if protocol == "paper_grid":
            dt, coefficients = quadrature_weights()
            joint = np.stack((wave, np.zeros_like(wave)))
            for _ in range(len(coefficients)//2):
                propagate(joint, dt, True, inverse=True)
            for i, coeff in enumerate(coefficients):
                if i:
                    propagate(joint, dt, True)
                for spin in (0, 1):
                    rotate(joint, spin, 0, np.sqrt(.125)*abs(coeff), np.angle(coeff))
            for _ in range(len(coefficients)//2):
                propagate(joint, dt, True, inverse=True)
            bath_prob = np.sum(abs(joint)**2, axis=(1, 2))
            states = list(joint)
    elif protocol != "coherent":
        for group in groups:
            outgoing = []
            bath_prob = np.zeros(1 << width)
            for state in states:
                joint = np.zeros((1 << width, k, k), complex)
                joint[0] = state
                for axis, frac in (("X", .5), ("Y", 1), ("X", .5)):
                    if axis == "Y":
                        propagate(joint, FILTER_TIME, False)
                    for spin in group:
                        rotate(joint, spin, 0, np.sqrt(STEP)*frac/2, axis,
                               spin if protocol == "joint" else 0)
                    if axis == "Y":
                        propagate(joint, FILTER_TIME, False, inverse=True)
                bath_prob += np.sum(abs(joint)**2, axis=(1, 2))
                outgoing.extend(joint)
            states = outgoing
    states = np.stack(states)
    if protocol in ("paper_grid", "fine_control"):
        for _ in range(2):
            propagate(states, .125/2, True)
    else:
        propagate(states, STEP, True)
    weights = np.sum(abs(states)**2, axis=0)
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-11)
    energy = sum(np.vdot(x.ravel(), H @ x.ravel()).real for x in states)
    return dict(energy=float(energy), doublons=float((weights*doub).sum()),
                bath_nonzero=None if bath_prob is None else float(1-bath_prob[0]))


def local_worker(l):
    start, wall = process_time(), perf_counter()
    rows = []
    protocols = ["coherent", "collective", "reused", "joint"]
    if l in (4, 10, 20):
        protocols += ["fine_control", "paper_grid"]
    for p in protocols:
        cpu, t = process_time(), perf_counter()
        bounded = p == "paper_grid" and l == 20
        row = mps_reference(l, p, bond_cap=96 if bounded else None)
        row["bond_cap"] = 96 if bounded else None
        row.update(mps_cpu_s=process_time()-cpu, mps_wall_s=perf_counter()-t)
        if l <= 10:
            cpu, t = process_time(), perf_counter()
            independent = sector_reference(l, p)
            row.update(sector_cpu_s=process_time()-cpu, sector_wall_s=perf_counter()-t)
            for key, val in independent.items():
                if val is not None:
                    np.testing.assert_allclose(row[key], val, atol=2e-8, rtol=0)
            row["sector_energy"] = independent["energy"]
        else:
            check = mps_reference(l, p, threshold=1e-13, bond_cap=64 if bounded else None)
            row["threshold_energy_change"] = float(abs(check["energy"]-row["energy"]))
            assert row["threshold_energy_change"] < (1e-5 if bounded else 1e-7)
        rows.append(row)
    e0, residual = None, None
    if l <= 10:
        H, *_ = sector(l)
        E, V = eigsh(H, k=1, which="SA", tol=1e-11, v0=np.random.default_rng(SEED).normal(size=H.shape[0]))
        e0, residual = E[0], np.linalg.norm(H @ V[:, 0]-E[0]*V[:, 0])
    return dict(sites=l, results=rows, ground=e0, eigen_residual=residual,
                total_cpu_s=process_time()-start, total_wall_s=perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        with threadpool_limits(limits=1):
            print(json.dumps(local_worker(args.worker)))
        return
    RESULTS.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        save_json(RESULTS / "small.json", exact_small())
    rows = []
    for l in (4, 6, 8, 10, 20):
        worker = subprocess.run([sys.executable, "-m", "capstone.simulate", "--worker", str(l)],
                                capture_output=True, text=True)
        if worker.returncode:
            raise RuntimeError(worker.stderr)
        rows.append(json.loads(worker.stdout))
        print(l, "sites checked", flush=True)
    save_json(RESULTS / "simulation.json", dict(cpu=platform.machine(), python=platform.python_version(),
              platform=platform.system(), gpu_used=False, readout_flip=.02, sizes=rows))


if __name__ == "__main__":
    main()
