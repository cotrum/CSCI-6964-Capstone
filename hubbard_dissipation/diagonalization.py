"""Dense and iterative Hermitian eigensolver interfaces."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse.linalg import eigsh


def dense_diagonalization(hamiltonian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return all eigenvalues and column eigenvectors of a dense Hermitian matrix."""

    if hamiltonian.ndim != 2 or hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("Hamiltonian must be square")
    return np.linalg.eigh(hamiltonian)


def sparse_eigenpairs(
    hamiltonian: Any,
    k: int = 1,
    *,
    which: str = "SA",
    tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute selected eigenpairs of a sparse Hermitian operator with ARPACK."""

    dimension = hamiltonian.shape[0]
    if hamiltonian.shape != (dimension, dimension):
        raise ValueError("Hamiltonian must be square")
    if not 0 < k < dimension:
        raise ValueError("k must be between 1 and dimension - 1")
    values, vectors = eigsh(hamiltonian, k=k, which=which, tol=tol)
    order = np.argsort(values)
    return values[order], vectors[:, order]
