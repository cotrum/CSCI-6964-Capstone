"""Sector coupling operators and energy-filtered jump construction."""

from __future__ import annotations

import numpy as np

from .fermions import hopping
from .sectors import FixedParticleSector


def occupation_coupling(
    sector: FixedParticleSector, site: int, spin: str
) -> np.ndarray:
    """Return ``n_(site,spin)`` in occupation-basis sector ordering."""

    if not 0 <= site < sector.n_sites:
        raise ValueError("site is outside this sector")
    if spin not in {"up", "down"}:
        raise ValueError("spin must be 'up' or 'down'")
    spin_offset = 0 if spin == "up" else 1
    orbital = 2 * site + spin_offset
    occupations = [((state >> orbital) & 1) for state in sector.states]
    return np.diag(occupations).astype(complex)


def bond_hopping_coupling(
    sector: FixedParticleSector, left_site: int, right_site: int, spin: str
) -> np.ndarray:
    """Return Hermitian ``a†_left a_right + h.c.`` in sector occupation basis."""

    if not (0 <= left_site < sector.n_sites and 0 <= right_site < sector.n_sites):
        raise ValueError("Bond endpoints are outside this sector")
    if left_site == right_site:
        raise ValueError("A hopping bond must connect distinct sites")
    if spin not in {"up", "down"}:
        raise ValueError("spin must be 'up' or 'down'")
    spin_offset = 0 if spin == "up" else 1
    left_orbital = 2 * left_site + spin_offset
    right_orbital = 2 * right_site + spin_offset
    basis_index = sector.index
    coupling = np.zeros((sector.dimension, sector.dimension), dtype=complex)
    for column, state in enumerate(sector.states):
        for destination, source in (
            (left_orbital, right_orbital),
            (right_orbital, left_orbital),
        ):
            final_state, sign = hopping(state, destination, source)
            if final_state is not None:
                coupling[basis_index[final_state], column] += sign
    return coupling


def to_energy_basis(
    operator_occupation: np.ndarray, eigenvectors_occupation_columns: np.ndarray
) -> np.ndarray:
    """Transform O from occupation basis to energy basis: ``V† O V``."""

    _validate_transform_shapes(operator_occupation, eigenvectors_occupation_columns)
    return eigenvectors_occupation_columns.conj().T @ operator_occupation @ eigenvectors_occupation_columns


def to_occupation_basis(
    operator_energy: np.ndarray, eigenvectors_occupation_columns: np.ndarray
) -> np.ndarray:
    """Transform O from energy basis to occupation basis: ``V O V†``."""

    _validate_transform_shapes(operator_energy, eigenvectors_occupation_columns)
    return eigenvectors_occupation_columns @ operator_energy @ eigenvectors_occupation_columns.conj().T


def _validate_transform_shapes(operator: np.ndarray, eigenvectors: np.ndarray) -> None:
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("Operator must be square")
    if eigenvectors.shape != operator.shape:
        raise ValueError("Eigenvector matrix and operator dimensions must match")


def energy_filtered_jump(
    coupling_energy: np.ndarray, energies: np.ndarray, tolerance: float = 1e-10
) -> np.ndarray:
    """Keep only matrix elements with destination energy below source energy.

    Input and output matrices are represented in the energy eigenbasis; row i
    is the destination state and column j is the source state.
    """

    if coupling_energy.shape != (len(energies), len(energies)):
        raise ValueError("Coupling dimension must match the energy list")
    downward = energies[:, None] < energies[None, :] - tolerance
    return np.where(downward, coupling_energy, 0.0)


def jump_singular_values(jump: np.ndarray) -> np.ndarray:
    """Return singular values in descending order for a sector jump."""

    return np.linalg.svd(jump, compute_uv=False)


def common_dark_space(
    jumps: tuple[np.ndarray, ...] | list[np.ndarray], tolerance: float = 1e-10
) -> tuple[np.ndarray, int]:
    """Return an orthonormal column basis for the intersection of jump kernels.

    A common dark vector ``psi`` obeys ``K_alpha @ psi == 0`` for every jump.
    The returned vectors use the same basis as the input jumps.
    """

    if not jumps:
        raise ValueError("At least one jump operator is required")
    dimension = jumps[0].shape[1]
    if any(jump.ndim != 2 or jump.shape[1] != dimension for jump in jumps):
        raise ValueError("Jump operators must have equal input dimensions")
    stacked = np.vstack(jumps)
    _, singular_values, right_vectors = np.linalg.svd(stacked, full_matrices=True)
    threshold = tolerance * max(float(singular_values[0]) if singular_values.size else 0.0, 1.0)
    rank = int(np.count_nonzero(singular_values > threshold))
    return right_vectors[rank:, :].conj().T, rank


def filtered_jump_from_occupation(
    coupling_occupation: np.ndarray,
    energies: np.ndarray,
    eigenvectors_occupation_columns: np.ndarray,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the energy-basis filtered jump and its occupation-basis form."""

    coupling_energy = to_energy_basis(coupling_occupation, eigenvectors_occupation_columns)
    jump_energy = energy_filtered_jump(coupling_energy, energies, tolerance)
    jump_occupation = to_occupation_basis(jump_energy, eigenvectors_occupation_columns)
    return jump_energy, jump_occupation
