"""Synthesize thresholded Pauli representations of exact four-site jumps.

Each approximation is an explicit coefficient truncation of the exact
ancilla generator followed by the same four-repetition first-order product
formula used by the prior benchmark. Exact filtered jumps remain unchanged.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector
from qiskit.synthesis import LieTrotter

from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
    sparse_ancilla_dilation,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import (
    bond_hopping_coupling,
    filtered_jump_from_occupation,
    occupation_coupling,
)
from hubbard_dissipation.resources import circuit_resource_metrics, transpile_circuit
from hubbard_dissipation.sectors import embed_sector_operator, fixed_particle_sector
from hubbard_dissipation.representations import threshold_pauli_coefficients


DT = 0.5
REPETITIONS = 4
BASIS_GATES = ["rz", "sx", "x", "cx"]
OPTIMIZATION_LEVEL = 1
SEED = 42
APPROXIMATION_DEGREE = 1.0
EXPERIMENTS = (
    ("A", 1e-4),
    ("A", 1e-3),
    ("A", 1e-2),
    ("B", 1e-4),
    ("B", 1e-3),
    ("B", 1e-2),
)
GROUPED_EXACT_CANDIDATES = ("A", "B")
UNGROUPED_EXACT_CANDIDATES = ("A", "B")


class RssSampler:
    """Sample current-process RSS during the compile and simulation."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.baseline_mb = self.process.memory_info().rss / (1024**2)
        self.peak_mb = self.baseline_mb
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(0.025):
            self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / (1024**2))

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join()
        self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / (1024**2))


def _trace_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(0.5 * np.linalg.svd(left - right, compute_uv=False).sum())


def _channel(output: np.ndarray) -> np.ndarray:
    dimension = output.size // 2
    blocks = output.reshape(2, dimension)
    return sum(np.outer(block, block.conj()) for block in blocks)


def _case_data(candidate: str):
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    energies, vectors = dense_diagonalization(hamiltonian)
    coupling = (
        occupation_coupling(sector, 0, "up")
        if candidate == "A"
        else bond_hopping_coupling(sector, 0, 1, "up")
    )
    _, jump = filtered_jump_from_occupation(coupling, energies, vectors)
    full_jump = embed_sector_operator(jump, sector)
    exact_dilation = sparse_ancilla_dilation(full_jump)
    exact_sector_unitary = ancilla_assisted_unitary(jump, DT)
    exact_full_unitary = embed_sector_ancilla_unitary(exact_sector_unitary, sector)
    from hubbard_dissipation.circuits import pauli_decomposition_for_jump

    pauli = pauli_decomposition_for_jump(full_jump.toarray(), atol=1e-12)
    return sector, jump, vectors[:, 0], exact_dilation, exact_full_unitary, pauli


def _run(
    candidate: str,
    threshold: float | None,
    *,
    grouped_exact: bool = False,
    ungrouped_exact: bool = False,
) -> dict:
    sector, jump, ground, exact_generator, exact_full_unitary, exact_pauli = _case_data(candidate)
    sampler = RssSampler()
    sampler.start()
    threshold_started = time.perf_counter()
    if grouped_exact or ungrouped_exact:
        approximate_pauli = exact_pauli
        commuting_groups = (
            exact_pauli.group_commuting(qubit_wise=False) if grouped_exact else None
        )
    else:
        approximate_pauli = threshold_pauli_coefficients(exact_pauli, float(threshold))
        commuting_groups = None
    threshold_seconds = time.perf_counter() - threshold_started
    approximate_generator = approximate_pauli.to_matrix()
    generator_difference = exact_generator.toarray() - approximate_generator

    evolution_operator = commuting_groups if grouped_exact else approximate_pauli
    gate = PauliEvolutionGate(
        evolution_operator, time=np.sqrt(DT), synthesis=LieTrotter(reps=REPETITIONS)
    )
    circuit = QuantumCircuit(9)
    circuit.append(gate, list(range(9)))
    transpile_started = time.perf_counter()
    compiled = transpile_circuit(
        circuit,
        basis_gates=BASIS_GATES,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=SEED,
        approximation_degree=APPROXIMATION_DEGREE,
    )
    transpilation_seconds = time.perf_counter() - transpile_started

    system_dimension = 256
    coherent = np.arange(1, sector.dimension + 1, dtype=float).astype(complex)
    coherent /= np.linalg.norm(coherent)
    inputs = {}
    for label, system_state in (
        ("coherent_sector", coherent),
        ("first_occupation_basis_state", np.eye(sector.dimension, dtype=complex)[:, 0]),
        ("ground_state", ground),
    ):
        embedded = np.zeros(system_dimension, dtype=complex)
        embedded[np.asarray(sector.states)] = system_state
        inputs[label] = np.concatenate((embedded, np.zeros(system_dimension, complex)))

    validation_started = time.perf_counter()
    state_validation = {}
    for label, initial in inputs.items():
        exact_output = exact_full_unitary @ initial
        approximate_output = Statevector(initial).evolve(compiled).data
        exact_density = _channel(exact_output)
        approximate_density = _channel(approximate_output)
        blocks = approximate_output.reshape(2, system_dimension)
        outside = np.ones(system_dimension, dtype=bool)
        outside[np.asarray(sector.states)] = False
        state_validation[label] = {
            "output_vector_l2_error": float(np.linalg.norm(approximate_output - exact_output)),
            "channel_trace_distance": _trace_distance(approximate_density, exact_density),
            "sector_leakage_norm": float(np.linalg.norm(blocks[:, outside])),
        }
    validation_seconds = time.perf_counter() - validation_started
    metrics = circuit_resource_metrics(compiled)
    sampler.stop()
    result = {
        "candidate": candidate,
        "coupling": "n_(0,up)" if candidate == "A" else "bond hopping (0,1), spin up",
        "threshold": threshold,
        "method": (
            "exact fully-commuting-group Lie-Trotter"
            if grouped_exact
            else "exact ungrouped Pauli Lie-Trotter"
            if ungrouped_exact
            else "coefficient-threshold Pauli Lie-Trotter"
        ),
        "exact_pauli_terms": int(len(exact_pauli)),
        "retained_pauli_terms": int(len(approximate_pauli)),
        "fully_commuting_group_count": int(len(commuting_groups)) if grouped_exact else None,
        "discarded_pauli_terms": int(len(exact_pauli) - len(approximate_pauli)),
        "generator_dilation_frobenius_error": float(np.linalg.norm(generator_difference, "fro")),
        "generator_dilation_spectral_error": float(np.linalg.norm(generator_difference, 2)),
        "dt": DT,
        "trotter_repetitions": REPETITIONS,
        "transpiler_settings": {
            "qiskit_version": __import__("qiskit").__version__,
            "basis_gates": BASIS_GATES,
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": SEED,
            "approximation_degree": APPROXIMATION_DEGREE,
            "coupling_map": None,
        },
        "resources": metrics,
        "thresholding_seconds": threshold_seconds,
        "transpilation_seconds": transpilation_seconds,
        "validation_seconds": validation_seconds,
        "rss_baseline_mb": sampler.baseline_mb,
        "rss_sampled_peak_mb": sampler.peak_mb,
        "state_validation": state_validation,
        "additional_ancillas": 0,
    }
    return result


def main() -> None:
    attempts = []
    for candidate, threshold in EXPERIMENTS:
        print(f"Synthesize Candidate {candidate}, threshold={threshold:g}", flush=True)
        attempts.append(_run(candidate, threshold))
    for candidate in GROUPED_EXACT_CANDIDATES:
        print(f"Synthesize Candidate {candidate}, exact commuting groups", flush=True)
        attempts.append(_run(candidate, None, grouped_exact=True))
    for candidate in UNGROUPED_EXACT_CANDIDATES:
        print(f"Synthesize Candidate {candidate}, exact ungrouped Pauli sum", flush=True)
        attempts.append(_run(candidate, None, ungrouped_exact=True))
    result = {
        "experiment": "four-site thresholded Pauli jump synthesis",
        "reference": "exact energy-filtered jump, exact sector ancilla unitary, and exact sparse identity extension",
        "attempts": attempts,
        "limitations": [
            "Channel errors are evaluated on three deterministic inputs and are not worst-case channel bounds.",
            "No device connectivity or hardware noise is included.",
            "Low term counts do not imply low state-preparation or circuit depth for all representations.",
        ],
    }
    directory = Path("results") / "jump_structure"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"pauli_threshold_synthesis_{timestamp}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Saved {path}")
    for attempt in attempts:
        print(
            f"{attempt['candidate']} {attempt['method']}: "
            f"terms={attempt['retained_pauli_terms']}, CX={attempt['resources']['cx']}, "
            f"depth={attempt['resources']['depth']}"
        )


if __name__ == "__main__":
    main()
