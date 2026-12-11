"""Qiskit circuits used on RPI. All angles are in radians, t = 1."""
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XXPlusYYGate

from .model import U, quadrature_weights, small_model

STEP = 0.5
FILTER_TIME = np.pi / (2 * U)
SEED = 6964


@dataclass(frozen=True)
class Case:
    family: str
    sites: int
    protocol: str
    rounds: int
    basis: str
    synthesis: str = "ladder"

    @property
    def key(self):
        return "_".join(str(v) for v in asdict(self).values())


def cases(suite):
    if suite == "dimer":
        return [Case("dimer", 2, p, r, "energy") for p in ("reused", "joint")
                for r in (0, 1, 2, 4, 5) if r or p == "reused"]
    if suite == "chain":
        return [Case("chain", l, p, 1, b) for l in (4, 6, 8, 10, 20)
                for p in ("coherent", "collective") for b in "XYZ"]
    if suite == "width":
        return [Case("chain", l, p, 1, b) for l in (4, 10, 20)
                for p in ("reused", "joint") for b in "XYZ"]
    if suite == "quadrature":
        return [Case("chain", l, p, 1, b) for l in (4, 10, 20)
                for p in ("fine_control", "paper_grid") for b in "XYZ"]
    if suite == "dynamic":
        return [Case("chain", 4, "collective", 1, b, s)
                for s in ("ladder", "compact") for b in "XYZ"]
    raise ValueError(f"Unknown suite {suite}")


def basis_change(qc, axes, qubits, undo=False):
    for axis, q in zip(axes, qubits, strict=True):
        if axis == "Y" and not undo:
            qc.sdg(q)
        if axis in "XY":
            qc.h(q)
        if axis == "Y" and undo:
            qc.s(q)


def parity_condition(bits):
    condition = expr.lift(bits[0])
    for bit in bits[1:]:
        condition = expr.bit_xor(condition, bit)
    return condition


def pauli_rotation(qc, axes, qubits, theta, helpers=(), mid=None):
    """exp(-i theta P). Dynamic branch adapts Cotrupi's NISQ-compact gadget.

    All link measurements receive physical feedforward before the next
    non-Clifford term. 'mid' can be reused after all conditions are consumed.
    """
    basis_change(qc, axes, qubits)
    links = list(zip(qubits[:-1], qubits[1:]))
    if not helpers:
        for left, right in links:
            qc.cx(left, right)
        qc.rz(2 * theta, qubits[-1])
        for left, right in reversed(links):
            qc.cx(left, right)
    else:
        if len(helpers) != len(links) or len(mid) != 2 * len(links):
            raise ValueError("Each compact link needs a helper and two classical bits.")
        for (_, right), a in zip(links, helpers):
            qc.h(right)
            qc.cx(right, a)
            qc.h(a)
            qc.h(right)
        for i, ((left, _), a) in enumerate(zip(links, helpers)):
            qc.cx(left, a)
            qc.measure(a, mid[i])
            qc.cx(left, a)
        with qc.if_test(parity_condition(mid[:len(links)])) as otherwise:
            qc.rz(-2 * theta, qubits[-1])
        with otherwise:
            qc.rz(2 * theta, qubits[-1])
        for i, ((_, right), a) in enumerate(zip(links, helpers)):
            qc.h(a)
            qc.h(right)
            qc.cx(right, a)
            qc.measure(a, mid[len(links) + i])
            qc.h(right)
            with qc.if_test((mid[len(links) + i], 1)):
                qc.x(a)
        for i, (left, _) in enumerate(links):
            with qc.if_test(parity_condition(mid[len(links) + i:])):
                qc.z(left)
    basis_change(qc, axes, qubits, undo=True)


def evolution_ops(l, time, symmetric):
    even = [(i, i+1) for spin in (0, l) for i in range(spin, spin+l-1, 2)]
    odd = [(i, i+1) for spin in (0, l) for i in range(spin+1, spin+l-1, 2)]
    onsite = [(i, i+l) for i in range(l)]
    if symmetric:
        layers = [("interaction", onsite, 0.5), ("hop", even, 0.5), ("hop", odd, 1),
                  ("hop", even, 0.5), ("interaction", onsite, 0.5)]
    else:
        layers = [("hop", even, 1), ("hop", odd, 1), ("interaction", onsite, 1)]
    return [(gate, q, fraction * time) for gate, pairs, fraction in layers for q in pairs]


def past_cone(ops, support):
    """Only gates in the backwards cone survive V† exp(-i A) V."""
    cone, keep = set(support), []
    for op in reversed(ops):
        if cone.intersection(op[1]):
            keep.append(op)
            cone.update(op[1])
    return list(reversed(keep))


def evolution(qc, ops, inverse=False):
    for gate, (u, v), dt in reversed(ops) if inverse else ops:
        dt = -dt if inverse else dt
        if gate == "hop":
            qc.append(XXPlusYYGate(-2 * dt), [u, v])
        else:
            qc.cp(-U * dt, u, v)


@lru_cache(maxsize=2)
def dimer_data(width):
    return small_model(2, width, 2.0)


def quadrature_round(qc, l, use_bath):
    """Nine filter nodes, one Lie sweep. Cancel adjacent powers of the same S.

    In time order apply S^-M, B_-M, S, ..., B_M, S^-M. The interpolation
    uses S, a symmetric Hubbard step at dt; B_m couples the bath along
    Re(w_m) X + Im(w_m) Y. End with a refined coherent step.
    """
    h = .125
    if use_bath:
        dt, weights = quadrature_weights()
        M = len(weights)//2
        ops = evolution_ops(l, dt, symmetric=True)
        for _ in range(M):
            evolution(qc, ops, inverse=True)
        bath = 2*l
        for i, weight in enumerate(weights):
            if i:
                evolution(qc, ops)
            phase = np.angle(weight)
            qc.rz(-phase, bath)
            for start in (0, l):
                for p in "XY":
                    pauli_rotation(qc, p+p+"X", [start+1, start, bath], np.sqrt(h)*abs(weight)/2)
            qc.rz(phase, bath)
        for _ in range(M):
            evolution(qc, ops, inverse=True)
    for _ in range(2):
        evolution(qc, evolution_ops(l, h/2, symmetric=True))


def build(case):
    if case.family == "dimer":
        width = 2 if case.protocol == "joint" else 1
        _, _, V, _, neel, collisions, coherent = dimer_data(width)
        qc = QuantumCircuit(2 + width, name=case.key)
        out = ClassicalRegister(2, "data")
        qc.add_register(out)
        qc.x(int(np.log2(neel)))
        for r in range(case.rounds):
            for i, W in enumerate(collisions):
                if r or i:
                    qc.reset(range(2, 2+width))
                qc.unitary(W, range(2+width), label="collision")
            qc.unitary(coherent, [0, 1], label="H")
        qc.unitary(V.conj().T, [0, 1], label="energy basis")
        qc.measure([0, 1], out)
        return qc

    l, protocol = case.sites, case.protocol
    width = {"coherent": 0, "fine_control": 0, "paper_grid": 1, "collective": 1, "reused": 1, "joint": 2}[protocol]
    n = 2 * l
    helpers = [n+width, n+width+1] if case.synthesis == "compact" else []
    qc = QuantumCircuit(QuantumRegister(n+width+len(helpers), "q"), name=case.key)
    data = ClassicalRegister(n, "data")
    qc.add_register(data)
    mid = ClassicalRegister(4, "mid") if helpers else None
    if mid is not None:
        qc.add_register(mid)
    bath = ClassicalRegister(width, "bath") if width else None
    if bath is not None:
        qc.add_register(bath)
    for i in range(l):
        qc.x(i if i % 2 == 0 else l+i)
    filter_ops = evolution_ops(l, FILTER_TIME, symmetric=False)
    full_step = evolution_ops(l, STEP, symmetric=True)
    # Each tuple names a spin's first bond and the bath that receives its jump.
    labels = [(0, n), (l, n + (protocol == "joint"))]
    groups = [[p] for p in labels] if protocol == "reused" else [labels]

    def pulse(group, axis, fraction):
        # A_spin = (XX+YY)/2; each filter coefficient has magnitude 1/2.
        angle = np.sqrt(STEP) * fraction / 4
        for start, bath_q in group:
            for p in "XY":
                pauli_rotation(qc, p + p + axis, [start+1, start, bath_q], angle, helpers, mid)

    for r in range(case.rounds):
        if protocol in ("fine_control", "paper_grid"):
            if r and width:
                qc.reset(n)
            quadrature_round(qc, l, use_bath=bool(width))
            continue
        if width:
            for g, group in enumerate(groups):
                if r or g:
                    qc.reset(list(range(n, n+width)))
                support = [q for start, _ in group for q in (start, start+1)]
                lightcone = past_cone(filter_ops, support)
                pulse(group, "X", 0.5)
                evolution(qc, lightcone)
                pulse(group, "Y", 1.0)
                evolution(qc, lightcone, inverse=True)
                pulse(group, "X", 0.5)
        evolution(qc, full_step)
    if width:
        qc.measure(range(n, n+width), bath)
    basis_change(qc, case.basis * n, range(n))
    qc.measure(range(n), data)
    return qc
