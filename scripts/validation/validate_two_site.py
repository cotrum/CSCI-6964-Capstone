"""Reproduce the two-site fixed-sector regression from the repository root."""

import numpy as np

from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.sectors import fixed_particle_sector


def main() -> None:
    parameters = HubbardParameters(t=1.0, U=4.0)
    sector = fixed_particle_sector(n_sites=2, n_up=1, n_down=1)
    hamiltonian = sector_hubbard_hamiltonian(sector, parameters)
    energies, _ = dense_diagonalization(hamiltonian)

    legacy_sector_reference = np.array(
        [
            [4, 1, -1, 0],
            [1, 0, 0, 1],
            [-1, 0, 0, -1],
            [0, 1, -1, 4],
        ],
        dtype=complex,
    )
    reference_energies = np.array(
        [-0.8284271247461901, 0.0, 4.0, 4.82842712474619]
    )

    print(f"Sector states (ascending integer order): {sector.states}")
    print("Matrix element max difference:", np.max(np.abs(hamiltonian - legacy_sector_reference)))
    print("Eigenvalues:", energies)
    print("Eigenvalue max difference:", np.max(np.abs(energies - reference_energies)))
    print("Ground-state energy:", energies[0])
    print("Hermitian:", np.allclose(hamiltonian, hamiltonian.conj().T))


if __name__ == "__main__":
    main()
