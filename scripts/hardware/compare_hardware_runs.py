import json
from pathlib import Path

job_ids = {
    "Hubbard evolution": "dccpq3ko4aoc73fgg7kg",
    "Initial-state control": "dccpsl0290vc7395vlug",
}

for name, job_id in job_ids.items():
    path = Path("results/hardware") / f"{job_id}_results.json"
    data = json.loads(path.read_text())
    a = data["analysis"]

    print(f"\n{name}")
    print("-" * 40)
    print("Job ID:", job_id)
    print("Shots:", a["shots"])
    print("Spin-up:", a["mean_spin_up"])
    print("Spin-down:", a["mean_spin_down"])
    print("Total particles:", a["mean_total_particles"])
    print("Double occupancy:", a["average_double_occupancy"])
    print("Double occupancy SE:",
          a["double_occupancy_standard_error"])
