"""Bounded circuit-synthesis study for representative four-site filtered jumps.

Run from the repository root with
``python -m scripts.synthesis.benchmark_four_site_synthesis``. Each method/candidate
attempt runs in an isolated process with a 120-second wall-time limit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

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

DT = 0.5
TROTTER_REPETITIONS = 4
TIME_LIMIT_SECONDS = 60
MAX_PAULI_TERMS = 5000
PAULI_ABSOLUTE_CUTOFF = 1e-10
BASIS_GATES = ["rz", "sx", "x", "cx"]
OPTIMIZATION_LEVEL = 1
TRANSPILE_SEED = 42

CANDIDATE_DESCRIPTIONS = {
    "candidate_a_all_site_numbers": "site-0 spin-up number coupling n_(0,up)",
    "candidate_b_original_plus_bonds": "nearest-neighbor (0,1) spin-up bond hopping coupling",
}


def build_representative_jump(candidate: str):
    """Build one declared candidate coupling and filtered jump via shared APIs."""

    sector = fixed_particle_sector(n_sites=4, n_up=2, n_down=2)
    parameters = HubbardParameters(t=1.0, U=4.0)
    hamiltonian = sector_hubbard_hamiltonian(sector, parameters)
    energies, eigenvectors = dense_diagonalization(hamiltonian)

    if candidate == "candidate_a_all_site_numbers":
        coupling = occupation_coupling(sector, site=0, spin="up")
    elif candidate == "candidate_b_original_plus_bonds":
        coupling = bond_hopping_coupling(sector, left_site=0, right_site=1, spin="up")
    else:
        raise ValueError(f"Unknown candidate: {candidate}")

    jump_energy, jump_occupation = filtered_jump_from_occupation(
        coupling, energies, eigenvectors
    )
    return sector, hamiltonian, energies, eigenvectors, jump_energy, jump_occupation


class PeakRssMonitor:
    """Sample current process RSS during one isolated synthesis attempt."""

    def __init__(self) -> None:
        try:
            import psutil

            self._process = psutil.Process()
            self.baseline_mb = self._process.memory_info().rss / (1024**2)
        except Exception:
            self._process = None
            self.baseline_mb = None
        self.peak_mb = self.baseline_mb
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        if self._process is None:
            return

        def sample() -> None:
            while not self._stop.wait(0.025):
                rss = self._process.memory_info().rss / (1024**2)
                self.peak_mb = max(self.peak_mb or 0.0, rss)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._process is not None:
            rss = self._process.memory_info().rss / (1024**2)
            self.peak_mb = max(self.peak_mb or 0.0, rss)


def _phase_aligned_vector_error(target: np.ndarray, actual: np.ndarray) -> float:
    overlap = np.vdot(target, actual)
    phase = np.angle(overlap) if abs(overlap) else 0.0
    return float(np.linalg.norm(actual - np.exp(1j * phase) * target))


def _validate_circuit_samples(
    compiled, target: np.ndarray, sector_states: tuple[int, ...]
):
    """Compare sampled unitary columns and a sector-supported channel input."""
    from qiskit.quantum_info import Statevector

    dimension = target.shape[0] // 2
    sector_array = np.asarray(sector_states, dtype=int)
    outside_system = np.setdiff1d(np.arange(dimension), sector_array)
    column_errors = []
    sample_columns = (
        (1, int(sector_array[len(sector_array) // 2])),  # ancilla=1 block
        (0, int(outside_system[0])),  # identity extension outside sector
    )
    for ancilla, system_index in sample_columns:
        input_state = np.zeros(2 * dimension, dtype=complex)
        input_state[ancilla * dimension + system_index] = 1.0
        actual_state = Statevector(input_state).evolve(compiled).data
        column_errors.append(
            _phase_aligned_vector_error(target @ input_state, actual_state)
        )

    # A coherent occupation-basis superposition probes the induced channel.
    psi = np.zeros(dimension, dtype=complex)
    amplitudes = np.arange(1, len(sector_array) + 1, dtype=float)
    amplitudes /= np.linalg.norm(amplitudes)
    psi[sector_array] = amplitudes
    input_state = np.concatenate((psi, np.zeros(dimension, dtype=complex)))
    actual_state = Statevector(input_state).evolve(compiled).data
    exact_state = target @ input_state
    actual_blocks = actual_state.reshape(2, dimension)
    exact_blocks = exact_state.reshape(2, dimension)
    actual_channel = sum(np.outer(block, block.conj()) for block in actual_blocks)
    exact_channel = sum(np.outer(block, block.conj()) for block in exact_blocks)
    channel_difference = actual_channel - exact_channel
    channel_trace_distance = float(
        0.5 * np.sum(np.linalg.svd(channel_difference, compute_uv=False))
    )

    sector_mask = np.zeros(dimension, dtype=bool)
    sector_mask[sector_array] = True
    leakage = float(np.linalg.norm(actual_blocks[:, ~sector_mask]))
    return {
        "sampled_column_max_l2_error": float(max(column_errors)),
        "channel_trace_distance": channel_trace_distance,
        "sector_leakage_norm_for_coherent_input": leakage,
    }


def run_worker(method: str, candidate: str) -> dict:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import LieTrotter

    prep_started = time.perf_counter()
    sector, _, _, _, jump_energy, jump_sector = build_representative_jump(candidate)
    sector_unitary = ancilla_assisted_unitary(jump_sector, DT)
    target_sparse = embed_sector_ancilla_unitary(sector_unitary, sector)
    target = target_sparse.toarray()
    full_jump = embed_sector_operator(jump_sector, sector)
    preparation_seconds = time.perf_counter() - prep_started
    print("STAGE: target_prepared", file=sys.stderr, flush=True)

    monitor = PeakRssMonitor()
    monitor.start()
    synthesis_seconds = None
    pauli_terms = None
    max_imaginary_coefficient = None

    try:
        if method == "generic_unitary_gate":
            from hubbard_dissipation.circuits import unitary_gate_for_matrix

            synthesis_started = time.perf_counter()
            gate = unitary_gate_for_matrix(target, label="four_site_jump_unitary")
            synthesis_seconds = time.perf_counter() - synthesis_started
            print("STAGE: generic_gate_created", file=sys.stderr, flush=True)
        elif method == "pauli_lie_trotter":
            from hubbard_dissipation.circuits import pauli_decomposition_for_jump

            synthesis_started = time.perf_counter()
            print("STAGE: pauli_decomposition_started", file=sys.stderr, flush=True)
            pauli_operator = pauli_decomposition_for_jump(
                full_jump.toarray(), atol=PAULI_ABSOLUTE_CUTOFF
            )
            synthesis_seconds = time.perf_counter() - synthesis_started
            pauli_terms = len(pauli_operator)
            print(
                f"STAGE: pauli_decomposition_complete terms={pauli_terms}",
                file=sys.stderr,
                flush=True,
            )
            max_imaginary_coefficient = float(
                np.max(np.abs(np.imag(pauli_operator.coeffs)), initial=0.0)
            )
            if pauli_terms > MAX_PAULI_TERMS:
                monitor.stop()
                return {
                    "status": "not_attempted_term_limit",
                    "method": method,
                    "candidate": candidate,
                    "candidate_jump": CANDIDATE_DESCRIPTIONS[candidate],
                    "pauli_terms": pauli_terms,
                    "pauli_term_limit": MAX_PAULI_TERMS,
                    "preparation_seconds": preparation_seconds,
                    "synthesis_seconds": synthesis_seconds,
                    "transpilation_seconds": None,
                    "peak_rss_mb": monitor.peak_mb,
                    "baseline_rss_mb": monitor.baseline_mb,
                    "reason": "Predeclared term limit avoids launching an oversized product-formula circuit.",
                }
            gate = PauliEvolutionGate(
                pauli_operator,
                time=np.sqrt(DT),
                synthesis=LieTrotter(reps=TROTTER_REPETITIONS),
            )
        else:
            raise ValueError(f"Unknown synthesis method {method}")

        circuit = QuantumCircuit(9)
        circuit.append(gate, list(range(9)))
        transpile_started = time.perf_counter()
        print("STAGE: transpilation_started", file=sys.stderr, flush=True)
        compiled = transpile_circuit(
            circuit,
            basis_gates=BASIS_GATES,
            optimization_level=OPTIMIZATION_LEVEL,
            seed_transpiler=TRANSPILE_SEED,
        )
        transpilation_seconds = time.perf_counter() - transpile_started
        print("STAGE: transpilation_complete", file=sys.stderr, flush=True)

        metrics = circuit_resource_metrics(compiled)
        two_qubit_gates = sum(
            1
            for instruction in compiled.data
            if instruction.operation.name != "barrier" and len(instruction.qubits) == 2
        )
        partial_metrics = {
            "logical_qubits": 9,
            "active_qubits": metrics["active_qubits"],
            "transpiled_width": metrics["width"],
            "depth": metrics["depth"],
            "total_gates": metrics["total_gates"],
            "two_qubit_gates": two_qubit_gates,
            "gate_counts": metrics["operation_counts"],
            "swap_count": metrics["swap"],
            "transpilation_seconds": transpilation_seconds,
            "peak_rss_mb": monitor.peak_mb,
            "pauli_terms": pauli_terms,
        }
        print(
            "METRICS: " + json.dumps(partial_metrics, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )

        validation_started = time.perf_counter()
        print("STAGE: validation_started", file=sys.stderr, flush=True)
        validation_metrics = _validate_circuit_samples(compiled, target, sector.states)
        validation_seconds = time.perf_counter() - validation_started
        print("STAGE: validation_complete", file=sys.stderr, flush=True)
        monitor.stop()
        partial_metrics["peak_rss_mb"] = monitor.peak_mb

        return {
            "status": "success",
            "method": method,
            "candidate": candidate,
            "candidate_jump": CANDIDATE_DESCRIPTIONS[candidate],
            **partial_metrics,
            "pauli_terms": pauli_terms,
            "max_imaginary_pauli_coefficient": max_imaginary_coefficient,
            "preparation_seconds": preparation_seconds,
            "synthesis_seconds": synthesis_seconds,
            "validation_seconds": validation_seconds,
            "baseline_rss_mb": monitor.baseline_mb,
            "peak_rss_delta_mb": (
                monitor.peak_mb - monitor.baseline_mb
                if monitor.peak_mb is not None and monitor.baseline_mb is not None
                else None
            ),
            **validation_metrics,
            "qiskit_version": __import__("qiskit").__version__,
        }
    finally:
        monitor.stop()


def _worker_main(method: str, candidate: str) -> int:
    try:
        result = run_worker(method, candidate)
    except Exception as exc:
        result = {
            "status": "failed",
            "method": method,
            "candidate": candidate,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


def _run_isolated(method: str, candidate: str) -> dict:
    root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    command = [
        sys.executable,
        "-m",
        "scripts.synthesis.benchmark_four_site_synthesis",
        "--worker",
        method,
        candidate,
    ]
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_rss_mb = None
    try:
        import psutil

        monitored_process = psutil.Process(process.pid)
    except Exception:
        monitored_process = None

    timed_out = False
    while process.poll() is None:
        if monitored_process is not None:
            try:
                rss = monitored_process.memory_info().rss
                rss += sum(
                    child.memory_info().rss
                    for child in monitored_process.children(recursive=True)
                )
                peak_rss_mb = max(peak_rss_mb or 0.0, rss / (1024**2))
            except Exception:
                pass
        if time.perf_counter() - started >= TIME_LIMIT_SECONDS:
            timed_out = True
            process.kill()
            break
        time.sleep(0.05)
    stdout, stderr = process.communicate()
    elapsed = time.perf_counter() - started
    if monitored_process is not None and process.returncode == 0:
        try:
            peak_rss_mb = max(
                peak_rss_mb or 0.0,
                monitored_process.memory_info().rss / (1024**2),
            )
        except Exception:
            pass

    if timed_out:
        stages = [line for line in stderr.splitlines() if line.startswith("STAGE:")]
        metrics_lines = [
            line for line in stderr.splitlines() if line.startswith("METRICS: ")
        ]
        partial_metrics = (
            json.loads(metrics_lines[-1][len("METRICS: ") :]) if metrics_lines else None
        )
        return {
            "status": "timeout",
            "method": method,
            "candidate": candidate,
            "wall_time_limit_seconds": TIME_LIMIT_SECONDS,
            "elapsed_seconds": elapsed,
            "last_reported_stage": stages[-1] if stages else None,
            "peak_rss_mb_observed": peak_rss_mb,
            "partial_resource_metrics": partial_metrics,
            "stderr_tail": stderr[-2000:],
            "reason": "Isolated synthesis worker exceeded the declared wall-time limit.",
        }

    if process.returncode != 0:
        return {
            "status": "failed",
            "method": method,
            "candidate": candidate,
            "elapsed_seconds": elapsed,
            "return_code": process.returncode,
            "stderr_tail": stderr[-2000:],
        }
    try:
        result = json.loads(stdout.strip().splitlines()[-1])
    except Exception:
        return {
            "status": "failed_to_parse_worker_result",
            "method": method,
            "candidate": candidate,
            "elapsed_seconds": elapsed,
            "stdout_tail": stdout[-1000:],
            "stderr_tail": stderr[-1000:],
        }
    result["worker_wall_seconds"] = elapsed
    if peak_rss_mb is not None:
        result["peak_rss_mb_observed_by_parent"] = peak_rss_mb
    if stderr.strip():
        result["worker_stderr_tail"] = stderr[-1000:]
    return result


def main() -> None:
    candidates = list(CANDIDATE_DESCRIPTIONS)
    methods = ["generic_unitary_gate", "pauli_lie_trotter"]
    attempts = []
    for candidate in candidates:
        for method in methods:
            print(f"Starting bounded attempt: {candidate} / {method}", flush=True)
            result = _run_isolated(method, candidate)
            attempts.append(result)
            print(
                f"Finished: status={result['status']}, "
                f"worker wall time={result.get('worker_wall_seconds', result.get('elapsed_seconds'))}",
                flush=True,
            )

    result_directory = Path("results") / "circuit_synthesis"
    result_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_path = result_directory / f"four_site_synthesis_{timestamp}.json"
    report = {
        "experiment": "four-site representative filtered-jump circuit synthesis",
        "model": {
            "n_sites": 4,
            "n_system_qubits": 8,
            "n_ancilla_qubits": 1,
            "n_up": 2,
            "n_down": 2,
            "t": 1.0,
            "U": 4.0,
            "dt": DT,
        },
        "settings": {
            "qiskit_version": __import__("qiskit").__version__,
            "basis_gates": BASIS_GATES,
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": TRANSPILE_SEED,
            "trotter_method": "first-order Lie-Trotter",
            "trotter_repetitions": TROTTER_REPETITIONS,
            "worker_wall_time_limit_seconds": TIME_LIMIT_SECONDS,
            "pauli_term_limit": MAX_PAULI_TERMS,
            "pauli_absolute_coefficient_cutoff": PAULI_ABSOLUTE_CUTOFF,
            "pauli_relative_coefficient_cutoff": 0.0,
            "representatives": CANDIDATE_DESCRIPTIONS,
            "register_order": "system q0..q7, ancilla q8 (most significant block index)",
        },
        "attempts": attempts,
        "scope_note": "One representative jump per coupling candidate; not every channel was synthesized.",
    }
    result_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {result_path}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        raise SystemExit(_worker_main(sys.argv[2], sys.argv[3]))
    main()
