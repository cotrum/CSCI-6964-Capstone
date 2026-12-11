import numpy as np
from scipy.integrate import solve_ivp

from hubbard_dissipation.simulation import (
    dissipator_superoperator,
    evolve_with_generator,
)

# --------------------------------------------------
# 1. Reconstruct the two-site model and jumps
# --------------------------------------------------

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

sector = fixed_particle_sector(2, 1, 1)

H_package = sector_hubbard_hamiltonian(
    sector,
    HubbardParameters(t=1.0, U=4.0),
)

energies, V = dense_diagonalization(H_package)

couplings = [
    occupation_coupling(sector, 0, "up"),
    occupation_coupling(sector, 0, "down"),
]

jumps_package = []

for A in couplings:
    A_energy = V.conj().T @ A @ V
    K_energy = energy_filtered_jump(A_energy, energies)
    jumps_package.append(V @ K_energy @ V.conj().T)


# --------------------------------------------------
# 2. Basis transformation to Mary's basis
# --------------------------------------------------

p = np.array([0, 2, 1, 3])
p_inverse = np.argsort(p)
D = np.diag([1.0, -1.0, 1.0, 1.0])


def package_to_mary(A):
    unphased = D.conj().T @ A @ D
    return unphased[np.ix_(p_inverse, p_inverse)]


def mary_to_package(A):
    return D @ A[np.ix_(p, p)] @ D.conj().T


H_mary = package_to_mary(H_package)

jumps_mary = [package_to_mary(K) for K in jumps_package]


# --------------------------------------------------
# 3. Construct the complete package Lindblad generator
# --------------------------------------------------

dimension = H_package.shape[0]
identity = np.eye(dimension, dtype=complex)

# Hamiltonian contribution in column-major convention
L_H = -1j * (np.kron(identity, H_package) - np.kron(H_package.T, identity))

# Dissipative contribution
L_D = dissipator_superoperator(jumps_package)

# Complete generator
L_package = L_H + L_D


# --------------------------------------------------
# 4. Initial density matrices
# --------------------------------------------------

rho_package_initial = np.zeros((dimension, dimension), dtype=complex)
rho_package_initial[2, 2] = 1.0

rho_mary_initial = np.zeros((dimension, dimension), dtype=complex)
rho_mary_initial[1, 1] = 1.0


# --------------------------------------------------
# 5. Evolve using the package
# --------------------------------------------------

total_time = 24.0

rho_package_final = evolve_with_generator(
    rho_package_initial,
    L_package,
    total_time,
)


# --------------------------------------------------
# 6. Evolve independently using Mary's Lindblad RHS
# --------------------------------------------------


def mary_lindblad_rhs(time, flat_state):

    # Mary's original notebook uses default C-order reshape.
    rho = flat_state.reshape(dimension, dimension)

    change = -1j * (H_mary @ rho - rho @ H_mary)

    for K in jumps_mary:
        rate = K.conj().T @ K

        change += K @ rho @ K.conj().T - 0.5 * (rate @ rho + rho @ rate)

    return change.ravel()


solution = solve_ivp(
    mary_lindblad_rhs,
    (0.0, total_time),
    rho_mary_initial.ravel(),
    method="DOP853",
    rtol=1e-11,
    atol=1e-13,
)

if not solution.success:
    raise RuntimeError(solution.message)

rho_mary_final = solution.y[:, -1].reshape(dimension, dimension)


# --------------------------------------------------
# 7. Compare the final density matrices
# --------------------------------------------------

rho_mary_package_basis = mary_to_package(rho_mary_final)

density_difference = np.linalg.norm(rho_package_final - rho_mary_package_basis)

energy_package = np.trace(H_package @ rho_package_final).real

energy_mary = np.trace(H_mary @ rho_mary_final).real

print("\nCONTINUOUS LINDBLAD COMPARISON")
print("Total evolution time:", total_time)
print("Density matrix difference:", density_difference)
print("Energy difference:", abs(energy_package - energy_mary))

print("\nPACKAGE DIAGNOSTICS")
print("Trace:", np.trace(rho_package_final))
print(
    "Hermitian:",
    np.allclose(
        rho_package_final,
        rho_package_final.conj().T,
        atol=1e-10,
    ),
)
print(
    "Minimum eigenvalue:",
    np.linalg.eigvalsh(rho_package_final).min(),
)
