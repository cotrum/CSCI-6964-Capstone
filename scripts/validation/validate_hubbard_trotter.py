import numpy as np
from scipy.linalg import expm

from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit.synthesis import LieTrotter

from hubbard_dissipation.hubbard import (
    HubbardParameters,
    full_hubbard_hamiltonian,
)
from scripts.validation.validate_pauli_hubbard import pauli_label

N_SITES = 2
N_QUBITS = 4
T = 1.0
U = 4.0


def hopping_operator(p, q):
    z_string = {orbital: "Z" for orbital in range(p + 1, q)}

    terms = []
    for pauli in ("X", "Y"):
        operators = dict(z_string)
        operators[p] = pauli
        operators[q] = pauli
        terms.append((pauli_label(N_QUBITS, operators), -T / 2))

    return SparsePauliOp.from_list(terms).simplify()


def onsite_operator(site):
    up = 2 * site
    down = 2 * site + 1

    return SparsePauliOp.from_list(
        [
            (pauli_label(N_QUBITS, {up: "Z"}), -U / 4),
            (pauli_label(N_QUBITS, {down: "Z"}), -U / 4),
            (pauli_label(N_QUBITS, {up: "Z", down: "Z"}), U / 4),
        ]
    ).simplify()


def build_trotter_state(dt):
    circuit = QuantumCircuit(N_QUBITS)

    # Same initial state as the 20-site experiment:
    # site 0 spin-up, site 1 spin-down.
    circuit.x(0)
    circuit.x(3)

    synthesis = LieTrotter(reps=1, preserve_order=False)

    # Nearest-neighbor hopping, both spin species.
    for spin in (0, 1):
        p = spin
        q = 2 + spin
        block = hopping_operator(p, q)
        circuit.append(
            PauliEvolutionGate(block, time=dt, synthesis=synthesis),
            range(N_QUBITS),
        )

    # Onsite interactions.
    for site in range(N_SITES):
        block = onsite_operator(site)
        circuit.append(
            PauliEvolutionGate(block, time=dt, synthesis=synthesis),
            range(N_QUBITS),
        )

    return Statevector.from_instruction(circuit).data


def observables(state, H):
    probabilities = np.abs(state) ** 2

    n_up = 0.0
    n_down = 0.0
    double_occupancy = 0.0

    for basis, probability in enumerate(probabilities):
        up0 = (basis >> 0) & 1
        down0 = (basis >> 1) & 1
        up1 = (basis >> 2) & 1
        down1 = (basis >> 3) & 1

        n_up += probability * (up0 + up1)
        n_down += probability * (down0 + down1)

        double_occupancy += probability * (up0 * down0 + up1 * down1)

    energy = np.real(np.vdot(state, H @ state))

    return {
        "energy": energy,
        "N_up": n_up,
        "N_down": n_down,
        "double_occupancy_per_site": double_occupancy / N_SITES,
    }


def main():
    parameters = HubbardParameters(t=T, U=U)
    H = full_hubbard_hamiltonian(
        n_sites=N_SITES,
        parameters=parameters,
    )

    if hasattr(H, "toarray"):
        H = H.toarray()
    else:
        H = np.asarray(H)

    # Initial occupation: q0 and q3 are occupied.
    initial_state = np.zeros(2**N_QUBITS, dtype=complex)
    initial_state[(1 << 0) | (1 << 3)] = 1.0

    print("TWO-SITE HUBBARD: EXACT VS TROTTER")
    print("Sites:", N_SITES)
    print("Qubits:", N_QUBITS)
    print("t:", T)
    print("U:", U)
    print("Initial particles: N_up=1, N_down=1")
    print()

    for dt in (0.05, 0.10, 0.20):
        exact_state = expm(-1j * H * dt) @ initial_state
        trotter_state = build_trotter_state(dt)

        fidelity = abs(np.vdot(exact_state, trotter_state)) ** 2

        exact_obs = observables(exact_state, H)
        trotter_obs = observables(trotter_state, H)

        print(f"TIME STEP dt={dt}")
        print("State fidelity:", fidelity)
        print("Energy exact:", exact_obs["energy"])
        print("Energy Trotter:", trotter_obs["energy"])
        print("Energy difference:", abs(exact_obs["energy"] - trotter_obs["energy"]))
        print("N_up exact / Trotter:", exact_obs["N_up"], "/", trotter_obs["N_up"])
        print(
            "N_down exact / Trotter:", exact_obs["N_down"], "/", trotter_obs["N_down"]
        )
        print("Double occupancy exact:", exact_obs["double_occupancy_per_site"])
        print("Double occupancy Trotter:", trotter_obs["double_occupancy_per_site"])
        print()


if __name__ == "__main__":
    main()
