import json
import time
from datetime import datetime, timezone
from pathlib import Path

from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from scripts.hardware.build_hubbard20_hardware import (
    build_circuit,
    PHYSICAL_PATH,
    N_QUBITS,
    DT,
)

SHOTS = 4096
TAGS = [
    "CSCI-6964",
    "hubbard20-hardware-capstone",
]


def analyze_counts(counts):
    total_shots = sum(counts.values())

    total_double_occupancy = 0
    total_up = 0
    total_down = 0
    total_particles = 0
    sum_d_squared = 0.0
    particle_sectors = {}

    for bitstring, count in counts.items():
        bits = int(bitstring.replace(" ", ""), 2)

        n_up = sum((bits >> (2 * i)) & 1 for i in range(20))
        n_down = sum((bits >> (2 * i + 1)) & 1 for i in range(20))

        doubles = sum(
            ((bits >> (2 * i)) & 1) * ((bits >> (2 * i + 1)) & 1) for i in range(20)
        )

        total_up += n_up * count
        total_down += n_down * count
        total_particles += (n_up + n_down) * count
        total_double_occupancy += doubles * count

        d_per_shot = doubles / 20
        sum_d_squared += count * d_per_shot**2

        sector = f"({n_up},{n_down})"
        particle_sectors[sector] = particle_sectors.get(sector, 0) + count

    mean_d = total_double_occupancy / (20 * total_shots)
    mean_d_squared = sum_d_squared / total_shots

    variance = max(0.0, mean_d_squared - mean_d**2)
    standard_error = (variance / total_shots) ** 0.5

    return {
        "shots": total_shots,
        "mean_spin_up": total_up / total_shots,
        "mean_spin_down": total_down / total_shots,
        "mean_total_particles": total_particles / total_shots,
        "average_double_occupancy": mean_d,
        "double_occupancy_standard_error": standard_error,
        "particle_number_sectors": particle_sectors,
        "raw_counts": counts,
    }


def main():
    print("Connecting to IBM Quantum...")
    service = QiskitRuntimeService()
    backend = service.backend("ibm_rensselaer")

    if not backend.status().operational:
        raise RuntimeError("The backend is not operational.")

    logical, occupied = build_circuit()

    print("Transpiling the 40-qubit Hubbard circuit...")
    compiled = transpile(
        logical,
        backend=backend,
        initial_layout=PHYSICAL_PATH,
        optimization_level=3,
        seed_transpiler=42,
    )

    active_qubits = sorted(
        {
            compiled.find_bit(q).index
            for instruction in compiled.data
            if instruction.operation.name != "measure"
            for q in instruction.qubits
        }
    )

    print("Backend:", backend.name)
    print("Active circuit qubits:", len(active_qubits))
    print("Depth:", compiled.depth())
    print("Operations:", dict(compiled.count_ops()))
    print("Shots:", SHOTS)
    print("Job tags:", TAGS)

    if len(active_qubits) != N_QUBITS:
        raise RuntimeError(
            f"Expected {N_QUBITS} active qubits, got {len(active_qubits)}"
        )

    print("\nSubmitting hardware job...")
    sampler = SamplerV2(mode=backend)
    sampler.options.environment.job_tags = TAGS
    job = sampler.run([compiled], shots=SHOTS)

    job_id = job.job_id()
    print("\nJOB SUBMITTED")
    print("Job ID:", job_id)
    print("Save this ID for your report.")

    metadata = {
        "course": "CSCI-6964",
        "project_tag": "hubbard20-hardware-capstone",
        "backend": backend.name,
        "job_id": job_id,
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
        "shots_requested": SHOTS,
        "n_sites": 20,
        "n_system_qubits": N_QUBITS,
        "t": 1.0,
        "U": 4.0,
        "dt": DT,
        "initial_particles": 20,
        "initial_spin_up": 10,
        "initial_spin_down": 10,
        "transpiled_depth": compiled.depth(),
        "transpiled_operations": dict(compiled.count_ops()),
        "active_physical_qubits": len(active_qubits),
        "physical_path": PHYSICAL_PATH,
        "transpilation_level": 3,
        "transpiler_seed": 42,
    }

    output_dir = Path("results/hardware")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / f"{job_id}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("Metadata saved to:", metadata_path)

    print("\nWaiting for hardware results...")
    result = job.result()

    counts = result[0].data.c.get_counts()
    analysis = analyze_counts(counts)

    output = {
        "metadata": metadata,
        "analysis": analysis,
    }

    result_path = output_dir / f"{job_id}_results.json"
    result_path.write_text(json.dumps(output, indent=2))

    print("\nHARDWARE RESULTS")
    print("Shots:", analysis["shots"])
    print("Average spin-up particles:", analysis["mean_spin_up"])
    print("Average spin-down particles:", analysis["mean_spin_down"])
    print("Average total particles:", analysis["mean_total_particles"])
    print(
        "Average double occupancy:",
        analysis["average_double_occupancy"],
    )
    print(
        "Double occupancy standard error:",
        analysis["double_occupancy_standard_error"],
    )
    print("Particle-number sectors:", analysis["particle_number_sectors"])
    print("Results saved to:", result_path)


if __name__ == "__main__":
    main()
