"""Ancilla-assisted unitary dilation and Kraus-channel checks."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.sparse import bmat, csr_matrix, eye, issparse

from .sectors import FixedParticleSector, embed_sector_operator


def ancilla_assisted_unitary(jump: np.ndarray, dt: float) -> np.ndarray:
    """Build ``exp(-i sqrt(dt) [[0,K†],[K,0]])`` for ancilla-major blocks."""

    if jump.ndim != 2 or jump.shape[0] != jump.shape[1]:
        raise ValueError("Jump operator must be square")
    if dt < 0:
        raise ValueError("dt must be non-negative")
    zero = np.zeros_like(jump, dtype=complex)
    dilation = np.block([[zero, jump.conj().T], [jump, zero]])
    return expm(-1j * np.sqrt(dt) * dilation)


def sparse_ancilla_dilation(jump) -> csr_matrix:
    """Return sparse ``[[0,K†],[K,0]]`` for a dense or sparse jump matrix."""

    jump_sparse = jump.tocsr() if issparse(jump) else csr_matrix(jump)
    zero = csr_matrix(jump_sparse.shape, dtype=complex)
    return bmat([[zero, jump_sparse.getH()], [jump_sparse, zero]], format="csr")


def embed_sector_ancilla_unitary(
    unitary_sector: np.ndarray, sector: FixedParticleSector
) -> csr_matrix:
    """Sparse full-register dilation, identity outside the selected sector.

    The input unitary is ancilla-major with two sector-sized ancilla blocks.
    The returned matrix has dimension ``2 * 2**(2*n_sites)`` and is sparse;
    it embeds the sector unitary and assigns identity evolution to all
    out-of-sector system states.
    """

    d = sector.dimension
    if unitary_sector.shape != (2 * d, 2 * d):
        raise ValueError("Sector dilation must have shape (2*d, 2*d)")
    full_dimension = 1 << (2 * sector.n_sites)
    complement = np.ones(full_dimension, dtype=bool)
    complement[np.asarray(sector.states, dtype=int)] = False
    outside_identity = eye(full_dimension, dtype=complex, format="csr")
    outside_identity = outside_identity.multiply(complement[:, None]).tocsr()

    blocks = []
    for ancilla_row in range(2):
        row = []
        for ancilla_column in range(2):
            sector_block = unitary_sector[
                ancilla_row * d : (ancilla_row + 1) * d,
                ancilla_column * d : (ancilla_column + 1) * d,
            ]
            full_block = embed_sector_operator(sector_block, sector)
            if ancilla_row == ancilla_column:
                full_block = full_block + outside_identity
            row.append(full_block)
        blocks.append(row)
    return bmat(blocks, format="csr")


def embed_sector_kraus(
    kraus_sector: tuple[np.ndarray, np.ndarray], sector: FixedParticleSector
) -> tuple[csr_matrix, csr_matrix]:
    """Extend sector Kraus operators to full space with identity/zero outside.

    This is the ancilla-zero channel induced by the sparse dilation extension:
    the zero-outcome Kraus operator is identity off-sector and the one-outcome
    Kraus operator vanishes off-sector.
    """

    m0_sector, m1_sector = kraus_sector
    dimension = 1 << (2 * sector.n_sites)
    complement = np.ones(dimension, dtype=bool)
    complement[np.asarray(sector.states, dtype=int)] = False
    m0 = embed_sector_operator(m0_sector, sector)
    m0 += eye(dimension, dtype=complex, format="csr").multiply(complement[:, None])
    m1 = embed_sector_operator(m1_sector, sector)
    return m0.tocsr(), m1.tocsr()


def kraus_operators_from_ancilla_zero(unitary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract system Kraus operators for ancilla initialized in ``|0>``."""

    if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1] or unitary.shape[0] % 2:
        raise ValueError("Dilation unitary must be square with even dimension")
    dimension = unitary.shape[0] // 2
    return unitary[:dimension, :dimension], unitary[dimension:, :dimension]


def kraus_completeness_error(kraus: tuple[np.ndarray, ...]) -> float:
    """Return ``||sum_a M_a† M_a - I||_F``."""

    if not kraus or any(operator.shape != kraus[0].shape for operator in kraus):
        raise ValueError("Kraus operators must be a non-empty, equal-sized sequence")
    dimension = kraus[0].shape[1]
    total = sum((operator.conj().T @ operator for operator in kraus), np.zeros((dimension, dimension), complex))
    return float(np.linalg.norm(total - np.eye(dimension), ord="fro"))
