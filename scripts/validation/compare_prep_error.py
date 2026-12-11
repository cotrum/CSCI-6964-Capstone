import numpy as np
from scipy.linalg import expm

from hubbard_dissipation.sectors import fixed_particle_sector
from hubbard_dissipation.hubbard import (
    HubbardParameters,
    sector_hubbard_hamiltonian,
)
from hubbard_dissipation.jumps import (
    occupation_coupling,
    energy_filtered_jump,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    kraus_completeness_error,
)


def kraus_from_ancilla_mixture(unitary, prep_error):
    """Kraus operators for an ancilla with preparation error."""

    if not 0.0 <= prep_error <= 1.0:
        raise ValueError("prep_error must be between 0 and 1")

    dimension = unitary.shape[0] // 2
    blocks = unitary.reshape(2, dimension, 2, dimension)

    probabilities = (1.0 - prep_error, prep_error)

    kraus = tuple(
        np.sqrt(probability) * blocks[out, :, start, :]
        for start, probability in enumerate(probabilities)
        if probability > 0
        for out in (0, 1)
    )

    return kraus


# --------------------------------------------------
# 1. Construct the two-site Hubbard model
# --------------------------------------------------

sector = fixed_particle_sector(
    n_sites=2,
    n_up=1,
    n_down=1,
)

H_package = sector_hubbard_hamiltonian(
    sector,
    HubbardParameters(t=1.0, U=4.0),
)

energies, V = dense_diagonalization(H_package)

print("Package Hamiltonian:")
print(H_package)
print("\nEigenvalues:")
print(energies)


# --------------------------------------------------
# 2. Construct the two occupation couplings
# --------------------------------------------------

couplings = [
    occupation_coupling(sector, site=0, spin="up"),
    occupation_coupling(sector, site=0, spin="down"),
]

# Transform each coupling into the energy basis,
# filter uphill transitions, and transform back.

jumps = []

for A in couplings:
    A_energy = V.conj().T @ A @ V

    K_energy = energy_filtered_jump(
        A_energy,
        energies,
        tolerance=1e-10,
    )

    K = V @ K_energy @ V.conj().T
    jumps.append(K)


# --------------------------------------------------
# 3. Define the basis transformation to Mary's basis
# --------------------------------------------------

p = np.array([0, 2, 1, 3])

D = np.diag([1.0, -1.0, 1.0, 1.0])

# Package -> Mary's basis.
# This is the inverse of:
# H_package = D @ H_mary[np.ix_(p,p)] @ D.conj().T

p_inverse = np.argsort(p)


def package_to_mary(A):
    unphased = D.conj().T @ A @ D
    return unphased[np.ix_(p_inverse, p_inverse)]


def mary_to_package(A):
    return D @ A[np.ix_(p, p)] @ D.conj().T


# --------------------------------------------------
# 4. Compare the preparation-error Kraus operators
# --------------------------------------------------

dt = 2.0
prep_error = 0.02

for index, K_package in enumerate(jumps):

    # Package construction
    W_package = ancilla_assisted_unitary(K_package, dt)

    kraus_package = kraus_from_ancilla_mixture(
        W_package,
        prep_error,
    )

    # Independent reconstruction in Mary's basis
    K_mary = package_to_mary(K_package)

    zero = np.zeros_like(K_mary, dtype=complex)

    dilation = np.block(
        [
            [zero, K_mary.conj().T],
            [K_mary, zero],
        ]
    )

    W_mary = expm(-1j * np.sqrt(dt) * dilation)

    blocks = W_mary.reshape(2, 4, 2, 4)

    probabilities = (1.0 - prep_error, prep_error)

    kraus_mary = tuple(
        np.sqrt(probability) * blocks[out, :, start, :]
        for start, probability in enumerate(probabilities)
        if probability > 0
        for out in (0, 1)
    )

    # Transform Mary's Kraus operators into package basis
    kraus_mary_package_basis = tuple(mary_to_package(M) for M in kraus_mary)
    # Diagnostic 1: Check basis transformation round trip
    print(
        "Basis round-trip error:",
        np.linalg.norm(mary_to_package(package_to_mary(K_package)) - K_package),
    )

    # Diagnostic 2: Compare the two dilation unitaries
    W_mary_package_basis = np.block(
        [
            [
                mary_to_package(W_mary[:4, :4]),
                mary_to_package(W_mary[:4, 4:]),
            ],
            [
                mary_to_package(W_mary[4:, :4]),
                mary_to_package(W_mary[4:, 4:]),
            ],
        ]
    )

    print(
        "Dilation unitary difference:",
        np.linalg.norm(W_package - W_mary_package_basis),
    )
    differences = [
        np.linalg.norm(A - B) for A, B in zip(kraus_package, kraus_mary_package_basis)
    ]

    print(f"\nJump {index + 1}")
    print("Number of Kraus operators:", len(kraus_package))
    print("Individual Kraus differences:", differences)
    print("Maximum Kraus difference:", max(differences))
    print(
        "Package completeness error:",
        kraus_completeness_error(kraus_package),
    )
    print(
        "Mary completeness error:",
        kraus_completeness_error(kraus_mary),
    )

    # --------------------------------------------------
    # 5. Compare complete 12-round cooling trajectories
    #    with 2% ancilla preparation error
    # --------------------------------------------------

    def apply_channel(rho, kraus):
        """Apply a nonselective quantum channel."""
        return sum(M @ rho @ M.conj().T for M in kraus)

    # Simulation parameters
    rounds = 12
    dt = 2.0
    prep_error = 0.02

    # Transform Hamiltonian and jumps into Mary's basis
    H_mary = package_to_mary(H_package)

    jumps_mary = [package_to_mary(K) for K in jumps]

    # Construct the coherent evolution operators
    U_package = expm(-1j * dt * H_package)
    U_mary = expm(-1j * dt * H_mary)

    # Construct the four-Kraus channels in both bases
    channels_package = []
    channels_mary = []

    for K_package, K_mary in zip(jumps, jumps_mary):

        W_package = ancilla_assisted_unitary(K_package, dt)
        W_mary = ancilla_assisted_unitary(K_mary, dt)

        channels_package.append(kraus_from_ancilla_mixture(W_package, prep_error))

        channels_mary.append(kraus_from_ancilla_mixture(W_mary, prep_error))

    # Initial states:
    # Mary's initial determinant is index 1.
    # The corresponding package determinant is index 2.

    rho_package = np.zeros((4, 4), dtype=complex)
    rho_package[2, 2] = 1.0

    rho_mary = np.zeros((4, 4), dtype=complex)
    rho_mary[1, 1] = 1.0

    print("\nCOMPLETE COOLING TRAJECTORY")
    print("Preparation error:", prep_error)
    print("Time step:", dt)
    print("Number of rounds:", rounds)

    print("\nRound | Density matrix difference | Energy difference")

    for step in range(1, rounds + 1):

        # Package evolution: spin-up, spin-down, then Hubbard evolution
        for kraus in channels_package:
            rho_package = apply_channel(rho_package, kraus)

        rho_package = U_package @ rho_package @ U_package.conj().T

        # Mary's independent evolution in Mary's basis
        for kraus in channels_mary:
            rho_mary = apply_channel(rho_mary, kraus)

        rho_mary = U_mary @ rho_mary @ U_mary.conj().T

        # Convert Mary's density matrix into package basis
        rho_mary_package_basis = mary_to_package(rho_mary)

        # Compare density matrices
        density_difference = np.linalg.norm(rho_package - rho_mary_package_basis)

        # Compare energies
        energy_package = np.trace(H_package @ rho_package).real
        energy_mary = np.trace(H_mary @ rho_mary).real

        energy_difference = abs(energy_package - energy_mary)

        print(f"{step:5d} | " f"{density_difference:.3e} | " f"{energy_difference:.3e}")

    # Final physical diagnostics
    eigenvalues = np.linalg.eigvalsh(rho_package)

    print("\nFINAL PACKAGE DIAGNOSTICS")
    print("Trace:", np.trace(rho_package))
    print("Hermitian:", np.allclose(rho_package, rho_package.conj().T))
    print("Minimum eigenvalue:", eigenvalues.min())
