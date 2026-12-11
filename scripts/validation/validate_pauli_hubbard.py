import numpy as np
from qiskit.quantum_info import SparsePauliOp

from hubbard_dissipation.hubbard import full_hubbard_hamiltonian


def pauli_label(n_qubits, operators):
    """Convert logical qubit indices to a Qiskit Pauli label."""
    label = ["I"] * n_qubits

    for qubit, pauli in operators.items():
        label[n_qubits - 1 - qubit] = pauli

    return "".join(label)


def hubbard_pauli_operator(n_sites, t=1.0, U=4.0):
    """Construct the 1D Hubbard Hamiltonian using Jordan-Wigner."""
    n_qubits = 2 * n_sites
    terms = []

    # Nearest-neighbor hopping
    for site in range(n_sites - 1):
        for spin in (0, 1):
            p = 2 * site + spin
            q = 2 * (site + 1) + spin

            z_string = {orbital: "Z" for orbital in range(p + 1, q)}

            for pauli in ("X", "Y"):
                operators = dict(z_string)
                operators[p] = pauli
                operators[q] = pauli

                label = pauli_label(n_qubits, operators)
                terms.append((label, -t / 2))

    # Onsite interaction
    for site in range(n_sites):
        up = 2 * site
        down = 2 * site + 1

        terms.append(("I" * n_qubits, U / 4))

        terms.append(
            (
                pauli_label(n_qubits, {up: "Z"}),
                -U / 4,
            )
        )

        terms.append(
            (
                pauli_label(n_qubits, {down: "Z"}),
                -U / 4,
            )
        )

        terms.append(
            (
                pauli_label(
                    n_qubits,
                    {
                        up: "Z",
                        down: "Z",
                    },
                ),
                U / 4,
            )
        )

    return SparsePauliOp.from_list(terms).simplify()


def main():
    # Small-system comparison: two sites, four qubits.
    H_pauli = hubbard_pauli_operator(2, t=1.0, U=4.0)
    H_fermionic = full_hubbard_hamiltonian(2)

    difference = np.max(np.abs(H_pauli.to_matrix() - H_fermionic))

    print("TWO-SITE VALIDATION")
    print("Number of qubits:", H_pauli.num_qubits)
    print("Number of Pauli terms:", len(H_pauli))
    print("Maximum matrix difference:", difference)

    assert difference < 1e-10, "Pauli Hamiltonian does not match fermionic Hamiltonian"

    print("VALIDATION PASSED")

    # Construct the larger model, without creating its dense matrix.
    H20 = hubbard_pauli_operator(
        n_sites=20,
        t=1.0,
        U=4.0,
    )

    print("\n20-SITE HAMILTONIAN")
    print("Number of system qubits:", H20.num_qubits)
    print("Number of Pauli terms:", len(H20))
    print("Hermitian:", np.max(np.abs(H20.coeffs.imag)) < 1e-12)


if __name__ == "__main__":
    main()
