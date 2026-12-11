"""Fixed-particle-number occupation bases and their explicit ordering."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .fermions import particle_counts


@dataclass(frozen=True)
class FixedParticleSector:
    """Sector basis, ordered by ascending integer occupation-state value."""

    n_sites: int
    n_up: int
    n_down: int
    states: tuple[int, ...]

    @property
    def dimension(self) -> int:
        """Number of occupation states in the sector."""

        return len(self.states)

    @property
    def index(self) -> dict[int, int]:
        """Map occupation-state integer to its basis row/column index."""

        return {state: position for position, state in enumerate(self.states)}

    def validate(self) -> bool:
        """Check uniqueness, ordering, bit width, and particle counts."""

        if tuple(sorted(set(self.states))) != self.states:
            return False
        return all(
            particle_counts(state, self.n_sites) == (self.n_up, self.n_down)
            for state in self.states
        )


def fixed_particle_sector(n_sites: int, n_up: int, n_down: int) -> FixedParticleSector:
    """Generate only states with the requested up/down occupations."""

    if n_sites < 1 or not (0 <= n_up <= n_sites) or not (0 <= n_down <= n_sites):
        raise ValueError("Particle counts must lie between zero and n_sites")

    states = []
    for up_sites in combinations(range(n_sites), n_up):
        for down_sites in combinations(range(n_sites), n_down):
            state = sum(1 << (2 * site) for site in up_sites)
            state |= sum(1 << (2 * site + 1) for site in down_sites)
            states.append(state)

    sector = FixedParticleSector(n_sites, n_up, n_down, tuple(sorted(states)))
    if not sector.validate():
        raise AssertionError("Generated sector basis failed validation")
    return sector


def sector_projector_indices(sector: FixedParticleSector) -> np.ndarray:
    """Return the full computational-basis indices in sector ordering."""

    return np.asarray(sector.states, dtype=int)


def embed_sector_operator(
    operator_sector: np.ndarray, sector: FixedParticleSector
) -> csr_matrix:
    """Embed an operator with zeros outside the sector in the full Fock space.

    The input rows and columns follow ``sector.states`` order. The output is a
    sparse ``2**(2*n_sites)`` square matrix using the occupation-state integers
    as full-space row and column indices.
    """

    if operator_sector.shape != (sector.dimension, sector.dimension):
        raise ValueError("Operator dimension must match the supplied sector")
    indices = sector_projector_indices(sector)
    row_indices, column_indices = np.nonzero(operator_sector)
    return coo_matrix(
        (
            operator_sector[row_indices, column_indices],
            (indices[row_indices], indices[column_indices]),
        ),
        shape=(1 << (2 * sector.n_sites),) * 2,
        dtype=complex,
    ).tocsr()
