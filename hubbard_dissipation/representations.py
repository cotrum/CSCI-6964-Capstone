"""Approximate matrix representations used in synthesis studies.

These helpers do not change the physical jump definition. They expose common
factorizations so experiments can compare approximations against that exact
reference.
"""

from __future__ import annotations

import numpy as np


def truncated_svd(operator: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the rank-``rank`` SVD approximation and full singular spectrum.

    Matrix rows and columns retain the basis ordering of ``operator``. The
    approximation is optimal in both Frobenius and spectral norm among
    matrices of the requested rank (Eckart–Young theorem).
    """

    if operator.ndim != 2:
        raise ValueError("operator must be a matrix")
    if not 0 <= rank <= min(operator.shape):
        raise ValueError("rank must lie between zero and min(operator.shape)")
    left, singular_values, right = np.linalg.svd(operator, full_matrices=False)
    approximation = (left[:, :rank] * singular_values[:rank]) @ right[:rank, :]
    return approximation, singular_values


def operator_schmidt_singular_values(
    operator: np.ndarray, n_qubits: int, left_qubits: int
) -> np.ndarray:
    """Return operator-Schmidt singular values across a register cut.

    The input matrix uses the conventional binary basis index, with the most
    significant qubit as the leftmost tensor axis. ``left_qubits`` therefore
    counts most-significant register qubits on the left of the cut.
    """

    if n_qubits < 2 or not 1 <= left_qubits < n_qubits:
        raise ValueError("cut must split a register of at least two qubits")
    dimension = 1 << n_qubits
    if operator.shape != (dimension, dimension):
        raise ValueError("operator shape must equal (2**n_qubits, 2**n_qubits)")

    tensor = operator.reshape((2,) * (2 * n_qubits))
    row_axes = list(range(n_qubits))
    column_axes = list(range(n_qubits, 2 * n_qubits))
    permutation = (
        row_axes[:left_qubits]
        + column_axes[:left_qubits]
        + row_axes[left_qubits:]
        + column_axes[left_qubits:]
    )
    matrix = tensor.transpose(permutation).reshape(
        4**left_qubits, 4 ** (n_qubits - left_qubits)
    )
    return np.linalg.svd(matrix, compute_uv=False)


def threshold_pauli_coefficients(pauli_operator, threshold: float):
    """Drop Pauli terms whose coefficient magnitude is at most ``threshold``.

    The input and output use Qiskit's ``SparsePauliOp`` representation. This is
    an explicit approximation to the same matrix operator; ``threshold=0``
    only removes exact zero coefficients.
    """

    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    import numpy as np

    keep = np.abs(pauli_operator.coeffs) > threshold
    from qiskit.quantum_info import SparsePauliOp

    if not np.any(keep):
        return SparsePauliOp.from_list([("I" * pauli_operator.num_qubits, 0.0)])
    return SparsePauliOp(pauli_operator.paulis[keep], pauli_operator.coeffs[keep])
