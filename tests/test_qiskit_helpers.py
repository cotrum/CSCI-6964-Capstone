"""Small ideal circuit/resource helper checks; no backend is contacted."""

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import LieTrotter
from hubbard_dissipation.circuits import (
    build_repeated_channel_circuit,
    pauli_decomposition_for_jump,
    pauli_evolution_for_jump,
    unitary_gate_for_matrix,
)
from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
    sparse_ancilla_dilation,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import filtered_jump_from_occupation, occupation_coupling
from hubbard_dissipation.resources import circuit_resource_metrics, transpile_circuit
from hubbard_dissipation.representations import threshold_pauli_coefficients
from hubbard_dissipation.sectors import embed_sector_operator, fixed_particle_sector
from scripts.synthesis.benchmark_four_site_synthesis import _validate_circuit_samples


def test_sector_matrix_is_not_implicitly_padded_for_circuits():
    with pytest.raises(ValueError, match="power of two"):
        pauli_evolution_for_jump(np.zeros((36, 36), dtype=complex), dt=0.5)


def test_circuit_builder_and_active_qubit_metrics():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    evolution = pauli_evolution_for_jump(jump, dt=0.1, repetitions=1)
    circuit = build_repeated_channel_circuit(
        system_qubits=1,
        evolution_gates=[evolution],
        steps=1,
        initial_state=np.array([0, 1], dtype=complex),
    )
    compiled = transpile_circuit(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=1,
        seed_transpiler=42,
    )
    metrics = circuit_resource_metrics(compiled)
    assert metrics["active_qubits"] == 2
    assert metrics["width"] == 2
    assert metrics["total_gates"] > 0


def test_unitary_gate_preserves_system_ancilla_ordering():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    target = ancilla_assisted_unitary(jump, dt=0.23)
    gate = unitary_gate_for_matrix(target, label="small_dilation")
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])  # system q0, ancilla q1 (most significant)
    np.testing.assert_allclose(Operator(circuit).data, target, atol=1e-12)


def test_pauli_decomposition_reconstructs_small_dilation_generator():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    pauli_operator = pauli_decomposition_for_jump(jump)
    target = sparse_ancilla_dilation(jump).toarray()
    np.testing.assert_allclose(pauli_operator.to_matrix(), target, atol=1e-12)


def test_pauli_threshold_keeps_exact_terms_and_drops_only_requested_terms():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    pauli_operator = pauli_decomposition_for_jump(jump)
    exact = threshold_pauli_coefficients(pauli_operator, threshold=0.0)
    np.testing.assert_allclose(
        exact.to_matrix(), pauli_operator.to_matrix(), atol=1e-12
    )
    empty = threshold_pauli_coefficients(pauli_operator, threshold=2.0)
    np.testing.assert_allclose(empty.to_matrix(), np.zeros((4, 4)), atol=1e-12)


def test_pauli_conversion_uses_absolute_not_relative_tolerance():
    jump = np.array([[0.0, 1.0], [1e-6, 0.0]], dtype=complex)
    pauli_operator = pauli_decomposition_for_jump(jump, atol=1e-12)
    np.testing.assert_allclose(
        pauli_operator.to_matrix(),
        sparse_ancilla_dilation(jump).toarray(),
        atol=1e-12,
        rtol=0.0,
    )


def test_transpile_helper_accepts_explicit_approximation_degree():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    compiled = transpile_circuit(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=1,
        seed_transpiler=42,
        approximation_degree=1.0,
    )
    np.testing.assert_allclose(
        Operator(compiled).data, Operator(circuit).data, atol=1e-12
    )


def test_small_pauli_evolution_unitary_error_is_bounded():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    target = ancilla_assisted_unitary(jump, dt=0.01)
    gate = pauli_evolution_for_jump(jump, dt=0.01, repetitions=4)
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    actual = Operator(circuit).data
    phase = np.vdot(target.ravel(), actual.ravel())
    aligned = actual * np.exp(-1j * np.angle(phase))
    assert np.linalg.norm(aligned - target, ord=2) < 1e-5


def test_sampled_synthesis_validation_checks_sector_channel_and_ordering():
    jump = np.zeros((4, 4), dtype=complex)
    jump[1, 2] = 1.0
    jump = jump.astype(complex)
    target = ancilla_assisted_unitary(jump, dt=0.23)
    circuit = QuantumCircuit(3)
    circuit.append(unitary_gate_for_matrix(target), [0, 1, 2])
    result = _validate_circuit_samples(circuit, target, (1, 2))
    assert result["sampled_column_max_l2_error"] < 1e-12
    assert result["channel_trace_distance"] < 1e-12
    assert result["sector_leakage_norm_for_coherent_input"] < 1e-12


def test_two_site_exact_commuting_group_evolution_matches_exact_channel():
    sector = fixed_particle_sector(2, 1, 1)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors = dense_diagonalization(hamiltonian)
    coupling = occupation_coupling(sector, site=0, spin="up")
    _, jump_sector = filtered_jump_from_occupation(coupling, energies, vectors)
    jump_full = embed_sector_operator(jump_sector, sector)
    exact_unitary = embed_sector_ancilla_unitary(
        ancilla_assisted_unitary(jump_sector, dt=0.01), sector
    ).toarray()
    pauli_operator = pauli_decomposition_for_jump(jump_full.toarray(), atol=1e-12)
    commuting_groups = pauli_operator.group_commuting(qubit_wise=False)
    evolution = PauliEvolutionGate(
        commuting_groups,
        time=np.sqrt(0.01),
        synthesis=LieTrotter(reps=4),
    )
    circuit = QuantumCircuit(5)
    circuit.append(evolution, list(range(5)))
    compiled = transpile_circuit(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=1,
        seed_transpiler=42,
        approximation_degree=1.0,
    )
    actual = Operator(compiled).data
    overlap = np.vdot(exact_unitary.reshape(-1), actual.reshape(-1))
    phase = np.angle(overlap) if abs(overlap) else 0.0
    assert np.linalg.norm(actual - np.exp(1j * phase) * exact_unitary, ord=2) < 1e-4
