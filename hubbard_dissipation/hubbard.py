"""Fermi-Hubbard Hamiltonians for explicitly specified lattice edges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .fermions import hopping
from .sectors import FixedParticleSector

Edge = tuple[int, int]


@dataclass(frozen=True)
class HubbardParameters:
    """Hubbard parameters: positive ``t`` gives hopping coefficient ``-t``."""

    t: float = 1.0
    U: float = 4.0


def open_chain_edges(n_sites: int) -> tuple[Edge, ...]:
    """Nearest-neighbor edges of an open one-dimensional chain."""

    if n_sites < 1:
        raise ValueError("n_sites must be positive")
    return tuple((site, site + 1) for site in range(n_sites - 1))


def _validated_edges(n_sites: int, edges: Iterable[Edge] | None) -> tuple[Edge, ...]:
    selected = open_chain_edges(n_sites) if edges is None else tuple(edges)
    normalized = []
    for left, right in selected:
        if left == right or min(left, right) < 0 or max(left, right) >= n_sites:
            raise ValueError(f"Invalid lattice edge {(left, right)}")
        edge = tuple(sorted((left, right)))
        if edge in normalized:
            raise ValueError(f"Duplicate lattice edge {edge}")
        normalized.append(edge)
    return tuple(normalized)


def sector_hubbard_hamiltonian(
    sector: FixedParticleSector,
    parameters: HubbardParameters = HubbardParameters(),
    edges: Iterable[Edge] | None = None,
) -> np.ndarray:
    """Build dense ``H_sector``; rows/columns follow ``sector.states`` order."""

    lattice_edges = _validated_edges(sector.n_sites, edges)
    basis_index = sector.index
    hamiltonian = np.zeros((sector.dimension, sector.dimension), dtype=complex)

    for column, state in enumerate(sector.states):
        for left_site, right_site in lattice_edges:
            for spin in (0, 1):
                left_orbital = 2 * left_site + spin
                right_orbital = 2 * right_site + spin
                for destination, source in (
                    (left_orbital, right_orbital),
                    (right_orbital, left_orbital),
                ):
                    final_state, sign = hopping(state, destination, source)
                    if final_state is not None:
                        try:
                            row = basis_index[final_state]
                        except KeyError as exc:
                            raise AssertionError("Hopping violated sector conservation") from exc
                        hamiltonian[row, column] += -parameters.t * sign

        for site in range(sector.n_sites):
            up = (state >> (2 * site)) & 1
            down = (state >> (2 * site + 1)) & 1
            hamiltonian[column, column] += parameters.U * up * down

    return hamiltonian


def full_hubbard_hamiltonian(
    n_sites: int,
    parameters: HubbardParameters = HubbardParameters(),
    edges: Iterable[Edge] | None = None,
    *,
    sparse: bool = False,
) -> np.ndarray | csr_matrix:
    """Build the full Fock-space Hamiltonian, dense or CSR sparse.

    The dense option scales exponentially and is intended for small validation
    systems. ``sparse=True`` stores only nonzero matrix elements.
    """

    lattice_edges = _validated_edges(n_sites, edges)
    dimension = 1 << (2 * n_sites)
    if sparse:
        rows: list[int] = []
        columns: list[int] = []
        values: list[complex] = []
        for column in range(dimension):
            for left_site, right_site in lattice_edges:
                for spin in (0, 1):
                    left_orbital = 2 * left_site + spin
                    right_orbital = 2 * right_site + spin
                    for destination, source in (
                        (left_orbital, right_orbital),
                        (right_orbital, left_orbital),
                    ):
                        final_state, sign = hopping(column, destination, source)
                        if final_state is not None:
                            rows.append(final_state)
                            columns.append(column)
                            values.append(-parameters.t * sign)
            onsite = sum(
                parameters.U
                * ((column >> (2 * site)) & 1)
                * ((column >> (2 * site + 1)) & 1)
                for site in range(n_sites)
            )
            if onsite:
                rows.append(column)
                columns.append(column)
                values.append(onsite)
        return coo_matrix((values, (rows, columns)), shape=(dimension, dimension)).tocsr()

    hamiltonian = np.zeros((dimension, dimension), dtype=complex)
    for column in range(dimension):
        for left_site, right_site in lattice_edges:
            for spin in (0, 1):
                left_orbital = 2 * left_site + spin
                right_orbital = 2 * right_site + spin
                for destination, source in (
                    (left_orbital, right_orbital),
                    (right_orbital, left_orbital),
                ):
                    final_state, sign = hopping(column, destination, source)
                    if final_state is not None:
                        hamiltonian[final_state, column] += -parameters.t * sign
        hamiltonian[column, column] += sum(
            parameters.U
            * ((column >> (2 * site)) & 1)
            * ((column >> (2 * site + 1)) & 1)
            for site in range(n_sites)
        )
    return hamiltonian
