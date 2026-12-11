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
from hubbard_dissipation.simulation import (
    evolve_ancilla_jumps,
    dissipator_superoperator,
    evolve_with_generator,
)

# --------------------------------------------------
# 1. Construct the two-site Hubbard model
# --------------------------------------------------

sector = fixed_particle_sector(2, 1, 1)

H = sector_hubbard_hamiltonian(
    sector,
    HubbardParameters(t=1.0, U=4.0),
)

energies, V = dense_diagonalization(H)

# Construct the two left-site occupation couplings.
couplings = [
    occupation_coupling(sector, 0, "up"),
    occupation_coupling(sector, 0, "down"),
]

# Construct downhill energy-filtered jump operators.
jumps = []

for A in couplings:
    A_energy = V.conj().T @ A @ V
    K_energy = energy_filtered_jump(A_energy, energies)
    K = V @ K_energy @ V.conj().T
    jumps.append(K)


# --------------------------------------------------
# 2. Construct the complete continuous generator
# --------------------------------------------------

dimension = H.shape[0]
identity = np.eye(dimension, dtype=complex)

L_H = -1j * (np.kron(identity, H) - np.kron(H.T, identity))

L_D = dissipator_superoperator(jumps)

L = L_H + L_D


# --------------------------------------------------
# 3. Initial state
# --------------------------------------------------

rho_initial = np.zeros((dimension, dimension), dtype=complex)
rho_initial[2, 2] = 1.0


# --------------------------------------------------
# 4. Set total evolution time and time steps
# --------------------------------------------------

total_time = 2.0

time_steps = [0.2, 0.1, 0.05, 0.025]

# Continuous reference: evolve once for the full time.
rho_continuous = evolve_with_generator(
    rho_initial,
    L,
    total_time,
)


# --------------------------------------------------
# 5. Compare discrete and continuous evolution
# --------------------------------------------------

print("\nDISCRETE VS CONTINUOUS LINDBLAD EVOLUTION")
print("Total physical evolution time:", total_time)

print(f"\n{'dt':>10} {'steps':>10} " f"{'density error':>20} {'energy error':>20}")

errors = []

for dt in time_steps:

    steps = round(total_time / dt)

    # Start from the same initial state.
    rho_discrete = rho_initial.copy()

    # One coherent Hubbard evolution per round.
    U = expm(-1j * dt * H)

    for _ in range(steps):

        # Apply the sequential ancilla channels.
        rho_discrete = evolve_ancilla_jumps(
            rho_discrete,
            jumps,
            dt,
            steps=1,
        )

        # Apply coherent Hubbard evolution.
        rho_discrete = U @ rho_discrete @ U.conj().T

    # Compare final density matrices.
    density_error = np.linalg.norm(rho_discrete - rho_continuous)

    # Compare final energies.
    energy_discrete = np.trace(H @ rho_discrete).real
    energy_continuous = np.trace(H @ rho_continuous).real

    energy_error = abs(energy_discrete - energy_continuous)

    errors.append(density_error)

    print(f"{dt:10.4f} {steps:10d} " f"{density_error:20.10e} {energy_error:20.10e}")

    # Basic physical diagnostics.
    print(
        " " * 12,
        "Trace:",
        np.trace(rho_discrete).real,
        "Minimum eigenvalue:",
        np.linalg.eigvalsh(rho_discrete).min(),
    )


# --------------------------------------------------
# 6. Estimate convergence ratios
# --------------------------------------------------

print("\nCONVERGENCE RATIOS")

for i in range(len(errors) - 1):
    ratio = errors[i] / errors[i + 1]
    print(
        f"dt={time_steps[i]:.4f} -> "
        f"dt={time_steps[i+1]:.4f}: "
        f"error ratio = {ratio:.6f}"
    )
