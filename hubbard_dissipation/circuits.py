"""Qiskit circuit helpers for power-of-two full-system jump operators."""

from __future__ import annotations

import numpy as np

from .channels import sparse_ancilla_dilation


def pauli_evolution_for_jump(jump: np.ndarray, dt: float, repetitions: int = 1):
    """Create a first-order Trotter PauliEvolutionGate for a full-space jump.

    This helper requires a power-of-two system dimension. A fixed-number-sector
    jump such as a 36x36 four-site matrix is not directly a qubit operator and
    must not be padded implicitly.
    """

    if jump.ndim != 2 or jump.shape[0] != jump.shape[1]:
        raise ValueError("jump must be square")
    if jump.shape[0] & (jump.shape[0] - 1):
        raise ValueError("jump dimension must be a power of two")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")

    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import LieTrotter

    pauli_operator = pauli_decomposition_for_jump(jump)
    return PauliEvolutionGate(
        pauli_operator,
        time=np.sqrt(dt),
        synthesis=LieTrotter(reps=repetitions),
    )


def pauli_decomposition_for_jump(jump: np.ndarray, atol: float = 1e-10):
    """Decompose a full-space jump dilation into a simplified Pauli sum.

    The return value is Qiskit's ``SparsePauliOp``. The input jump uses the
    system computational basis; the resulting Pauli operator acts on the
    system plus ancilla, with ancilla as the most-significant register qubit.
    ``atol`` is an absolute coefficient cutoff; relative cutoff is explicitly
    disabled in both conversion and simplification so small coefficients are
    not silently discarded relative to the largest term. Matrix-to-Pauli
    conversion can grow exponentially in qubit count.
    """

    if jump.ndim != 2 or jump.shape[0] != jump.shape[1]:
        raise ValueError("jump must be square")
    if jump.shape[0] & (jump.shape[0] - 1):
        raise ValueError("jump dimension must be a power of two")

    from qiskit.quantum_info import Operator, SparsePauliOp

    dilation_sparse = sparse_ancilla_dilation(jump)
    pauli_operator = SparsePauliOp.from_operator(
        Operator(dilation_sparse.toarray()), atol=atol, rtol=0.0
    )
    return pauli_operator.simplify(atol=atol, rtol=0.0)


def unitary_gate_for_matrix(unitary: np.ndarray, label: str | None = None):
    """Wrap a validated power-of-two unitary matrix in a Qiskit UnitaryGate."""

    if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
        raise ValueError("unitary must be square")
    if unitary.shape[0] & (unitary.shape[0] - 1):
        raise ValueError("unitary dimension must be a power of two")
    from qiskit.circuit.library import UnitaryGate

    return UnitaryGate(unitary, label=label)


def build_repeated_channel_circuit(
    system_qubits: int,
    evolution_gates: tuple[object, ...] | list[object],
    steps: int,
    initial_state: np.ndarray | None = None,
):
    """Build repeated ancilla evolution, measure/reset, and final system readout."""

    if system_qubits < 1 or steps < 1 or not evolution_gates:
        raise ValueError("Need system qubits, steps, and at least one evolution gate")
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation

    ancilla = system_qubits
    n_channel_measurements = steps * len(evolution_gates)
    circuit = QuantumCircuit(system_qubits + 1, n_channel_measurements + system_qubits)
    if initial_state is not None:
        if len(initial_state) != 1 << system_qubits:
            raise ValueError("initial_state length must equal 2**system_qubits")
        circuit.append(StatePreparation(initial_state), list(range(system_qubits)))

    for step in range(steps):
        for channel_index, evolution in enumerate(evolution_gates):
            circuit.append(evolution, list(range(system_qubits + 1)))
            classical_bit = step * len(evolution_gates) + channel_index
            circuit.measure(ancilla, classical_bit)
            circuit.reset(ancilla)

    for qubit in range(system_qubits):
        circuit.measure(qubit, n_channel_measurements + qubit)
    return circuit
