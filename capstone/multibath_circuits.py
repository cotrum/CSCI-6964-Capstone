"""Logical Hubbard-4 circuits with one to three simultaneous, resettable baths."""
from functools import lru_cache

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Pauli, SparsePauliOp

from .circuits import pauli_rotation
from .model import U, sector
from .reproduce_hubbard4 import SCHEMES, benchmark_inputs, paper_grid
from .validate import compact_branch_matrices


STEP, SEGMENTS = SCHEMES["discrete"]
SYNTHESIS = ("ladder", "compact")
RATE_MODES = ("fixed_total", "fixed_per_bath")
GADGET_REVISION = "333bb271a021bda14957ebc5bc6ff977de1b620d"


def coupling_scale(baths, rate):
    if baths not in (1, 2, 3) or rate not in RATE_MODES:
        raise ValueError("Choose 1, 2 or 3 baths and a supported rate convention.")
    return 1/np.sqrt(baths) if rate == "fixed_total" else 1.


def rotation_angle(weight, scale):
    # Half-sweep, r segments, and A_spin = (XX + YY)/2.
    return np.sqrt(STEP) * abs(weight) * scale / (4*SEGMENTS)


def gadget(axes, angle, synthesis):
    if synthesis not in SYNTHESIS:
        raise ValueError(f"Unknown decomposition {synthesis!r}")
    compact = synthesis == "compact"
    qc = QuantumCircuit(5 if compact else 3)
    mid = ClassicalRegister(4, "mid") if compact else None
    if compact:
        qc.add_register(mid)
    pauli_rotation(qc, axes, [0, 1, 2], angle, [3, 4] if compact else [], mid)
    return qc


def logical_pulses(synthesis):
    """Compile each actual three-qubit rotation to its corrected logical map.

    On a fixed measurement branch the only angle-dependent gate is Rz(±2θ).
    Consequently the exact branch matrix is cos(θ)B(0) + sin(θ)B(π/2).
    The same branch scalar must factor out at both angles for helper reuse.
    """
    pulses, worst = {}, 0.
    for axes in ("XXX", "YYX"):
        def branches(theta):
            if synthesis == "compact":
                return compact_branch_matrices(axes, theta)
            return Operator(gadget(axes, theta, synthesis)).data[None, :, :]

        zero, quarter = branches(0.), branches(np.pi/2)
        scalars = zero.trace(axis1=1, axis2=2)/8
        prob = np.vdot(scalars, scalars).real
        target = -1j * Pauli(axes[::-1]).to_matrix()
        worst = max(worst, abs(prob-1), abs(zero - scalars[:, None, None]*np.eye(8)).max(),
                    abs(quarter - scalars[:, None, None]*target).max())
        pulses[axes] = tuple(np.einsum("b,bij->ij", scalars.conj(), arr)/prob
                             for arr in (zero, quarter))
    if worst > 1e-12:
        raise ValueError(f"{synthesis} Pauli rotation failed the branch check: {worst:g}")
    return pulses, worst


@lru_cache(maxsize=1)
def fock_system():
    """Full eight-orbital Hamiltonian and the embedding of the 36-state sector."""
    terms = []
    for first in (0, 4):
        for i in range(first, first+3):
            terms.extend((axis*2, [i, i+1], -.5) for axis in "XY")
    for i in range(4):
        terms.extend([("II", [i, i+4], U/4), ("Z", [i], -U/4), ("Z", [i+4], -U/4),
                      ("ZZ", [i, i+4], U/4)])
    full = SparsePauliOp.from_sparse_list(terms, num_qubits=8).to_matrix()
    H, _, _, masks = sector(4)
    indices = (masks[:, None] | (masks[None, :] << 4)).ravel().astype(int)
    np.testing.assert_allclose(full[np.ix_(indices, indices)], H.toarray(), atol=1e-13)
    _, basis = np.linalg.eigh(H.toarray())
    eig, vectors = np.linalg.eigh(full)
    return indices, basis, eig, vectors


def build_multibath(baths, synthesis, rate="fixed_total", rounds=1, *, grid=None):
    """Build the paper-grid circuit, leaving the final joint state available.

    Each round after the first starts with all baths reset. The previous bath
    outcomes are kept in a reusable classical register. The two compact link
    qubits are restored by feedforward within each individual Pauli rotation.
    """
    scale = coupling_scale(baths, rate)
    if synthesis not in SYNTHESIS or not isinstance(rounds, int) or rounds < 0:
        raise ValueError("Choose a supported decomposition and nonnegative integer rounds.")
    energies, _, initial = benchmark_inputs()
    nodes, weights = paper_grid(energies) if grid is None else grid
    center = len(nodes)//2
    if len(nodes) != len(weights) or len(nodes) < 3 or len(nodes) % 2 != 1:
        raise ValueError("Expected an odd, centered quadrature grid with at least three nodes.")
    spacing = nodes[center+1]
    np.testing.assert_allclose(nodes, spacing*np.arange(-center, center+1), atol=1e-12)
    data, bath = QuantumRegister(8, "system"), QuantumRegister(baths, "bath")
    qc = QuantumCircuit(data, bath, name=f"hubbard4_{baths}bath_{synthesis}")
    links, mid = [], None
    if synthesis == "compact":
        links, mid = QuantumRegister(2, "link"), ClassicalRegister(4, "mid")
        qc.add_register(links, mid)
    previous_bath = ClassicalRegister(baths, "previous_bath") if rounds > 1 else None
    if previous_bath is not None:
        qc.add_register(previous_bath)
    indices, basis, spectrum, vectors = fock_system()
    state = np.zeros(256, dtype=complex)
    state[indices] = basis @ initial
    qc.prepare_state(state, data)
    if rounds == 0:
        return qc

    @lru_cache(maxsize=None)
    def evolution(time):
        U_t = (vectors * np.exp(-1j*time*spectrum)) @ vectors.conj().T
        return UnitaryGate(U_t, label=f"H({time:.4g})", check_input=False)

    cycle = qc.copy_empty_like()
    cycle.append(evolution(STEP), data)
    order = [*range(len(nodes)), *reversed(range(len(nodes)))]
    prev = center
    for _ in range(SEGMENTS):
        for j in order:
            if j != prev:
                cycle.append(evolution((j-prev)*spacing), data)
            angle, phase = rotation_angle(weights[j], scale), np.angle(weights[j])
            for sink in bath:
                cycle.rz(-phase, sink)
                for start in (0, 4):
                    for axis in "XY":
                        pauli_rotation(cycle, axis+axis+"X", [data[start+1], data[start], sink],
                                       angle, links, mid)
                cycle.rz(phase, sink)
            prev = j
    cycle.append(evolution((center-prev)*spacing), data)
    if rounds > 1:
        reuse = cycle.copy()
        reuse.measure(bath, previous_bath)
        reuse.reset(bath)
        qc.for_loop(range(rounds-1), None, reuse, qc.qubits, qc.clbits)
    qc.compose(cycle, inplace=True)
    return qc
