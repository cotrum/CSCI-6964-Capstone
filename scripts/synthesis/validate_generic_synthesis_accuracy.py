"""Recheck generic nine-qubit unitary synthesis on deterministic input states.

This reproduces the two-site and four-site targets from shared mathematical
functions and uses statevector inputs rather than constructing the full
transpiled circuit matrix.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import (
    bond_hopping_coupling,
    filtered_jump_from_occupation,
    occupation_coupling,
)
from hubbard_dissipation.resources import circuit_resource_metrics, transpile_circuit
from hubbard_dissipation.sectors import fixed_particle_sector


DT = 0.5
BASIS_GATES = ["rz", "sx", "x", "cx"]
OPTIMIZATION_LEVEL = 1
SEED = 42
APPROXIMATION_DEGREE = 1.0


def _construct_target(n_sites: int, particles_per_spin: int, candidate: str):
    sector = fixed_particle_sector(n_sites, particles_per_spin, particles_per_spin)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    energies, eigenvectors = dense_diagonalization(hamiltonian)
    coupling = (
        occupation_coupling(sector, 0, "up")
        if candidate == "A"
        else bond_hopping_coupling(sector, 0, 1, "up")
    )
    _, jump = filtered_jump_from_occupation(coupling, energies, eigenvectors)
    unitary_sector = ancilla_assisted_unitary(jump, DT)
    unitary_full = embed_sector_ancilla_unitary(unitary_sector, sector).toarray()
    return sector, jump, unitary_sector, unitary_full


def _inputs(sector, system_qubits: int) -> dict[str, np.ndarray]:
    system_dimension = 1 << system_qubits
    sector_indices = np.asarray(sector.states)
    complement = np.setdiff1d(np.arange(system_dimension), sector_indices)
    rng = np.random.default_rng(20261209 + sector.n_sites)
    random_sector = rng.normal(size=sector.dimension) + 1j * rng.normal(size=sector.dimension)
    random_sector /= np.linalg.norm(random_sector)
    inputs = {}
    for label, ancilla, system_state in (
        ("sector_basis_ancilla_zero", 0, np.eye(sector.dimension, dtype=complex)[:, 0]),
        ("sector_basis_ancilla_one", 1, np.eye(sector.dimension, dtype=complex)[:, sector.dimension // 2]),
        ("sector_coherent_ancilla_zero", 0, random_sector),
        ("sector_coherent_ancilla_one", 1, random_sector),
    ):
        full_system = np.zeros(system_dimension, dtype=complex)
        full_system[sector_indices] = system_state
        state = np.concatenate((full_system, np.zeros(system_dimension, complex)))
        if ancilla:
            state = np.concatenate((np.zeros(system_dimension, complex), full_system))
        inputs[label] = state
    for label, ancilla, index in (
        ("outside_sector_ancilla_zero", 0, int(complement[0])),
        ("outside_sector_ancilla_one", 1, int(complement[-1])),
    ):
        state = np.zeros(2 * system_dimension, dtype=complex)
        state[ancilla * system_dimension + index] = 1.0
        inputs[label] = state
    return inputs


def _output_state(circuit, input_state: np.ndarray) -> np.ndarray:
    return Statevector(input_state).evolve(circuit).data


def _channel_from_output(output: np.ndarray) -> np.ndarray:
    system_dimension = output.size // 2
    blocks = output.reshape(2, system_dimension)
    return sum(np.outer(block, block.conj()) for block in blocks)


def analyze_case(n_sites: int, particles_per_spin: int, candidate: str) -> dict:
    sector, jump, unitary_sector, target = _construct_target(
        n_sites, particles_per_spin, candidate
    )
    system_qubits = 2 * n_sites
    inputs = _inputs(sector, system_qubits)

    # First validate the matrix-to-gate registration before transpilation.
    from hubbard_dissipation.circuits import unitary_gate_for_matrix

    gate = unitary_gate_for_matrix(target, label="exact_filtered_jump_dilation")
    logical = QuantumCircuit(system_qubits + 1)
    logical.append(gate, list(range(system_qubits + 1)))
    direct_errors = {
        name: float(np.linalg.norm(_output_state(logical, vector) - target @ vector))
        for name, vector in inputs.items()
    }

    started = time.perf_counter()
    compiled = transpile_circuit(
        logical,
        basis_gates=BASIS_GATES,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=SEED,
        approximation_degree=APPROXIMATION_DEGREE,
    )
    transpilation_seconds = time.perf_counter() - started

    actual_outputs = {name: _output_state(compiled, vector) for name, vector in inputs.items()}
    overlaps = sum(np.vdot(target @ inputs[name], actual_outputs[name]) for name in inputs)
    common_phase = np.angle(overlaps) if abs(overlaps) else 0.0
    common_phase_errors = {}
    per_input_phase_errors = {}
    for name, vector in inputs.items():
        exact_output = target @ vector
        actual_output = actual_outputs[name]
        common_phase_errors[name] = float(
            np.linalg.norm(actual_output - np.exp(1j * common_phase) * exact_output)
        )
        phase_overlap = np.vdot(exact_output, actual_output)
        phase = np.angle(phase_overlap) if abs(phase_overlap) else 0.0
        per_input_phase_errors[name] = float(
            np.linalg.norm(actual_output - np.exp(1j * phase) * exact_output)
        )

    channel_tests = {}
    for name in ("sector_coherent_ancilla_zero",):
        exact_output = target @ inputs[name]
        actual_output = actual_outputs[name]
        exact_channel = _channel_from_output(exact_output)
        actual_channel = _channel_from_output(actual_output)
        channel_tests[name] = float(
            0.5 * np.linalg.svd(actual_channel - exact_channel, compute_uv=False).sum()
        )

    metrics = circuit_resource_metrics(compiled)
    return {
        "n_sites": n_sites,
        "candidate": candidate,
        "basis_order": "occupation integers; q0 is least-significant system qubit; ancilla is q(2L), most significant",
        "target_unitarity_frobenius_residual_sector": float(
            np.linalg.norm(unitary_sector.conj().T @ unitary_sector - np.eye(unitary_sector.shape[0]), "fro")
        ),
        "target_matrix_dtype": str(target.dtype),
        "target_full_matrix_column_ordering_check_max_error": max(direct_errors.values()),
        "direct_gate_errors_before_transpilation": direct_errors,
        "transpiler_settings": {
            "qiskit_version": __import__("qiskit").__version__,
            "basis_gates": BASIS_GATES,
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": SEED,
            "approximation_degree": APPROXIMATION_DEGREE,
            "unitary_synthesis_method": "default",
        },
        "transpilation_seconds": transpilation_seconds,
        "resources": metrics,
        "common_global_phase_radians": float(common_phase),
        "max_sampled_state_error_with_one_common_global_phase": max(common_phase_errors.values()),
        "max_sampled_state_error_phase_aligned_per_input": max(per_input_phase_errors.values()),
        "sampled_state_errors_common_phase": common_phase_errors,
        "sampled_state_errors_per_input_phase": per_input_phase_errors,
        "sampled_channel_trace_distances": channel_tests,
        "sample_definition": "two sector basis inputs (ancilla 0 and 1), coherent sector inputs (ancilla 0 and 1), and out-of-sector basis inputs (ancilla 0 and 1)",
        "not_a_global_operator_norm_bound": True,
    }


def analyze_synthesis_variant(optimization_level: int, seed: int) -> dict:
    """Check candidate B under one changed transpiler setting at a time."""
    from hubbard_dissipation.circuits import unitary_gate_for_matrix

    sector, _, _, target = _construct_target(4, 2, "B")
    n_qubits = 9
    gate = unitary_gate_for_matrix(target, label="candidate_b_variant")
    circuit = QuantumCircuit(n_qubits)
    circuit.append(gate, list(range(n_qubits)))
    started = time.perf_counter()
    compiled = transpile_circuit(
        circuit,
        basis_gates=BASIS_GATES,
        optimization_level=optimization_level,
        seed_transpiler=seed,
        approximation_degree=APPROXIMATION_DEGREE,
    )
    transpilation_seconds = time.perf_counter() - started
    system_dimension = 256
    coherent = np.arange(1, sector.dimension + 1, dtype=float).astype(complex)
    coherent /= np.linalg.norm(coherent)
    embedded = np.zeros(system_dimension, dtype=complex)
    embedded[np.asarray(sector.states)] = coherent
    outside = int(np.setdiff1d(np.arange(system_dimension), np.asarray(sector.states))[0])
    vectors = {
        "sector_basis_ancilla_one": np.concatenate(
            (np.zeros(system_dimension, complex), np.eye(system_dimension, dtype=complex)[:, sector.states[len(sector.states) // 2]])
        ),
        "sector_coherent_ancilla_zero": np.concatenate((embedded, np.zeros(system_dimension, complex))),
        "outside_sector_ancilla_zero": np.eye(2 * system_dimension, dtype=complex)[:, outside],
    }
    outputs = {name: _output_state(compiled, state) for name, state in vectors.items()}
    exact = {name: target @ state for name, state in vectors.items()}
    overlap = sum(np.vdot(exact[name], outputs[name]) for name in vectors)
    phase = np.angle(overlap) if abs(overlap) else 0.0
    errors = {
        name: float(np.linalg.norm(outputs[name] - np.exp(1j * phase) * exact[name]))
        for name in vectors
    }
    channel_exact = _channel_from_output(exact["sector_coherent_ancilla_zero"])
    channel_actual = _channel_from_output(outputs["sector_coherent_ancilla_zero"])
    return {
        "candidate": "B",
        "optimization_level": optimization_level,
        "seed_transpiler": seed,
        "approximation_degree": APPROXIMATION_DEGREE,
        "transpilation_seconds": transpilation_seconds,
        "resources": circuit_resource_metrics(compiled),
        "sampled_errors_with_one_common_phase": errors,
        "channel_trace_distance_coherent_sector_input": float(
            0.5 * np.linalg.svd(channel_actual - channel_exact, compute_uv=False).sum()
        ),
        "not_a_global_operator_norm_bound": True,
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--variants-only":
        result = {
            "experiment": "candidate B generic synthesis sensitivity to transpiler settings",
            "qiskit_version": __import__("qiskit").__version__,
            "basis_gates": BASIS_GATES,
            "variants": [
                analyze_synthesis_variant(0, SEED),
                analyze_synthesis_variant(OPTIMIZATION_LEVEL, SEED + 1),
            ],
        }
        output_directory = Path("results") / "jump_structure"
        output_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = output_directory / f"generic_synthesis_variants_{timestamp}.json"
        path.write_text(json.dumps(result, indent=2))
        print(f"Saved {path}")
        for variant in result["variants"]:
            print(
                f"opt={variant['optimization_level']} seed={variant['seed_transpiler']}: "
                f"max sampled error={max(variant['sampled_errors_with_one_common_phase'].values()):.6g}"
            )
        return
    result = {
        "experiment": "deterministic generic unitary synthesis accuracy audit",
        "dt": DT,
        "cases": [
            analyze_case(4, 2, candidate)
            for candidate in ("A", "B")
        ],
    }
    output_directory = Path("results") / "jump_structure"
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_directory / f"generic_accuracy_{timestamp}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Saved {path}")
    for item in result["cases"]:
        print(
            f"Candidate {item['candidate']}: max common-phase sampled error="
            f"{item['max_sampled_state_error_with_one_common_global_phase']:.6g}; "
            f"channel TD={item['sampled_channel_trace_distances']['sector_coherent_ancilla_zero']:.6g}"
        )


if __name__ == "__main__":
    main()
