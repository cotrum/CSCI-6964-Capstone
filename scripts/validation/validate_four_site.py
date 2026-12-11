"""Reproduce the four-site sector Hamiltonian and jump construction."""

import numpy as np

from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import filtered_jump_from_occupation, occupation_coupling
from hubbard_dissipation.sectors import fixed_particle_sector


def main() -> None:
    parameters = HubbardParameters(t=1.0, U=4.0)
    sector = fixed_particle_sector(n_sites=4, n_up=2, n_down=2)
    hamiltonian_occupation = sector_hubbard_hamiltonian(sector, parameters)
    energies, eigenvectors_occupation_columns = dense_diagonalization(
        hamiltonian_occupation
    )

    coupling_operators = [
        occupation_coupling(sector, site=0, spin="up"),
        occupation_coupling(sector, site=0, spin="down"),
    ]
    jumps = []
    for coupling_occupation in coupling_operators:
        jump_energy, jump_occupation = filtered_jump_from_occupation(
            coupling_occupation, energies, eigenvectors_occupation_columns
        )
        jumps.append((jump_energy, jump_occupation))

    print("Sites / system qubits / ancilla:", 4, 8, 1)
    print("Sector basis ordering: ascending integer occupation-state value")
    print("Sector basis:", sector.states)
    print("Sector dimension:", sector.dimension)
    print("Hamiltonian Hermitian:", np.allclose(hamiltonian_occupation, hamiltonian_occupation.conj().T))
    print("Sector eigenvalues:", np.round(energies, 10))
    print("Ground-state energy:", energies[0])
    for index, (jump_energy, jump_occupation) in enumerate(jumps, start=1):
        print(
            f"K{index}: energy-basis shape={jump_energy.shape}, "
            f"occupation-basis shape={jump_occupation.shape}, "
            f"finite={np.isfinite(jump_energy).all() and np.isfinite(jump_occupation).all()}, "
            f"nonzero energy transitions={np.count_nonzero(np.abs(jump_energy) > 1e-12)}, "
            f"occupation-basis Frobenius norm={np.linalg.norm(jump_occupation):.12g}"
        )
    print("No full 256x256 jump or ancilla unitary was constructed.")


if __name__ == "__main__":
    main()
