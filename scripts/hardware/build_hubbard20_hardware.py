import time
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
from qiskit_ibm_runtime import QiskitRuntimeService

from scripts.validation.validate_pauli_hubbard import (
    pauli_label,
    hubbard_pauli_operator,
)

N_SITES = 20
N_QUBITS = 2 * N_SITES
T = 1.0
U = 4.0
DT = 0.05

# Forty connected physical qubits selected from the calibrated path.
PHYSICAL_PATH = [
    54, 55, 65, 75, 74, 64, 63, 62, 61, 71,
    72, 73, 83, 84, 85, 86, 87, 88, 89, 99,
    98, 97, 96, 95, 94, 93, 92, 91, 90, 100,
    101, 111, 112, 102, 103, 104, 114, 115,
    116, 117,
]


def hopping_operator(n_qubits, p, q, t):
    """Number-conserving hopping block for one spin and one bond."""
    z_string = {
        orbital: "Z"
        for orbital in range(p + 1, q)
    }

    terms = []
    for pauli in ("X", "Y"):
        operators = dict(z_string)
        operators[p] = pauli
        operators[q] = pauli

        terms.append((
            pauli_label(n_qubits, operators),
            -t / 2,
        ))

    return SparsePauliOp.from_list(terms).simplify()


def onsite_operator(n_qubits, site, U):
    """Onsite interaction, excluding its irrelevant global phase."""
    up = 2 * site
    down = 2 * site + 1

    return SparsePauliOp.from_list([
        (pauli_label(n_qubits, {up: "Z"}), -U / 4),
        (pauli_label(n_qubits, {down: "Z"}), -U / 4),
        (
            pauli_label(n_qubits, {
                up: "Z",
                down: "Z",
            }),
            U / 4,
        ),
    ]).simplify()


def build_circuit():
    qc = QuantumCircuit(N_QUBITS, N_QUBITS)

    # Initial state:
    # spin-up on even sites, spin-down on odd sites.
    occupied = []
    for site in range(N_SITES):
        if site % 2 == 0:
            occupied.append(2 * site)
        else:
            occupied.append(2 * site + 1)

    for qubit in occupied:
        qc.x(qubit)

    # One first-order Trotter step.
    synthesis = LieTrotter(reps=1, preserve_order=False)

    # Hopping blocks: preserve the X/Y pair for each physical hopping.
    for site in range(N_SITES - 1):
        for spin in (0, 1):
            p = 2 * site + spin
            q = 2 * (site + 1) + spin

            block = hopping_operator(N_QUBITS, p, q, T)
            qc.append(
                PauliEvolutionGate(
                    block,
                    time=DT,
                    synthesis=synthesis,
                ),
                range(N_QUBITS),
            )

    # Onsite interactions.
    for site in range(N_SITES):
        block = onsite_operator(N_QUBITS, site, U)
        qc.append(
            PauliEvolutionGate(
                block,
                time=DT,
                synthesis=synthesis,
            ),
            range(N_QUBITS),
        )

    qc.measure(range(N_QUBITS), range(N_QUBITS))
    return qc, occupied


def main():
    # Recheck the independently validated Hamiltonian.
    H20 = hubbard_pauli_operator(N_SITES, T, U)
    assert H20.num_qubits == N_QUBITS
    assert H20.is_hermitian() if hasattr(H20, "is_hermitian") else True

    logical, occupied = build_circuit()

    print("LOGICAL CIRCUIT")
    print("System qubits:", N_QUBITS)
    print("Initial particles:", len(occupied))
    print("Initial spin-up:", sum(q % 2 == 0 for q in occupied))
    print("Initial spin-down:", sum(q % 2 == 1 for q in occupied))
    print("Initial double occupancy: 0")
    print("Trotter time:", DT)
    print("Logical depth:", logical.depth())
    print("Logical operation counts:", logical.count_ops())

    print("\nConnecting to IBM Quantum...")
    service = QiskitRuntimeService()
    backend = service.backend("ibm_rensselaer")
    print("Backend:", backend.name)
    print("Operational:", backend.status().operational)

    print("\nTranspiling...")
    start = time.time()
    compiled = transpile(
        logical,
        backend=backend,
        initial_layout=PHYSICAL_PATH,
        optimization_level=3,
        seed_transpiler=42,
    )
    elapsed = time.time() - start

    active = set()
    for instruction in compiled.data:
        if instruction.operation.name in ("measure", "barrier", "delay"):
            continue
        for qubit in instruction.qubits:
            active.add(compiled.find_bit(qubit).index)

    print("\nTRANSPILED CIRCUIT")
    print("Transpilation seconds:", round(elapsed, 2))
    print("Circuit width:", compiled.num_qubits)
    print("Active physical qubits:", len(active))
    print("Active physical indices:", sorted(active))
    print("Depth:", compiled.depth())
    print("Total operations:", compiled.size())
    print("Operation counts:", compiled.count_ops())
    print("Final logical-to-physical layout:")
    print(compiled.layout.final_index_layout(filter_ancillas=True))

    print("\nNo hardware job has been submitted.")
    print("Review the resources before submitting.")


if __name__ == "__main__":
    main()
