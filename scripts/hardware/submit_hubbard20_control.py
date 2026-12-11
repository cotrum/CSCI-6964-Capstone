import json
from datetime import datetime, timezone
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from scripts.hardware.build_hubbard20_hardware import (
    N_SITES,
    N_QUBITS,
    PHYSICAL_PATH,
)
from scripts.hardware.submit_hubbard20_hardware import analyze_counts

SHOTS = 4096
TAGS = [
    "CSCI-6964",
    "hubbard20-hardware-capstone",
    "hubbard20-control",
]


def main():
    # Prepare the same initial state, without Hubbard evolution.
    circuit = QuantumCircuit(N_QUBITS, N_QUBITS)

    occupied = []
    for site in range(N_SITES):
        if site % 2 == 0:
            occupied.append(2 * site)
        else:
            occupied.append(2 * site + 1)

    for qubit in occupied:
        circuit.x(qubit)

    circuit.measure(range(N_QUBITS), range(N_QUBITS))

    print("Initial-state control circuit")
    print("Logical qubits:", N_QUBITS)
    print("Occupied orbitals:", len(occupied))
    print("Initial spin-up:", sum(q % 2 == 0 for q in occupied))
    print("Initial spin-down:", sum(q % 2 == 1 for q in occupied))
    print("Logical depth:", circuit.depth())

    service = QiskitRuntimeService()
    backend = service.backend("ibm_rensselaer")

    if not backend.status().operational:
        raise RuntimeError("Backend is not operational.")

    compiled = transpile(
        circuit,
        backend=backend,
        initial_layout=PHYSICAL_PATH,
        optimization_level=3,
        seed_transpiler=42,
    )

    print("\nControl circuit transpiled")
    print("Backend:", backend.name)
    print("Depth:", compiled.depth())
    print("Operations:", dict(compiled.count_ops()))

    print("\nSubmitting control experiment...")
    sampler = SamplerV2(mode=backend)
    sampler.options.environment.job_tags = TAGS

    job = sampler.run([compiled], shots=SHOTS)
    job_id = job.job_id()

    print("CONTROL JOB ID:", job_id)

    output_dir = Path("results/hardware")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "course": "CSCI-6964",
        "project_tag": "hubbard20-hardware-capstone",
        "experiment": "initial-state-control",
        "backend": backend.name,
        "job_id": job_id,
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
        "shots_requested": SHOTS,
        "n_sites": N_SITES,
        "n_system_qubits": N_QUBITS,
        "initial_spin_up": 10,
        "initial_spin_down": 10,
        "physical_path": PHYSICAL_PATH,
        "transpiled_depth": compiled.depth(),
        "transpiled_operations": dict(compiled.count_ops()),
        "transpiler_seed": 42,
    }

    metadata_path = output_dir / f"{job_id}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("Waiting for results...")
    result = job.result()
    counts = result[0].data.c.get_counts()
    analysis = analyze_counts(counts)

    output = {
        "metadata": metadata,
        "analysis": analysis,
    }

    result_path = output_dir / f"{job_id}_results.json"
    result_path.write_text(json.dumps(output, indent=2))

    print("\nCONTROL RESULTS")
    print("Shots:", analysis["shots"])
    print("Average spin-up:", analysis["mean_spin_up"])
    print("Average spin-down:", analysis["mean_spin_down"])
    print("Average total particles:", analysis["mean_total_particles"])
    print("Average double occupancy:", analysis["average_double_occupancy"])
    print("Double occupancy standard error:",
          analysis["double_occupancy_standard_error"])
    print("Results saved:", result_path)


if __name__ == "__main__":
    main()
