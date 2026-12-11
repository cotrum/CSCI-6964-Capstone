"""Ideal continuous and discrete dissipative evolution and state diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.linalg import svd, svdvals
from scipy.sparse.linalg import expm_multiply

from .channels import kraus_operators_from_ancilla_zero, ancilla_assisted_unitary


def apply_kraus_channel(
    density_matrix: np.ndarray, kraus: tuple[np.ndarray, ...]
) -> np.ndarray:
    """Apply a nonselective channel ``sum_a M_a rho M_a†``."""

    return sum(
        (operator @ density_matrix @ operator.conj().T for operator in kraus),
        np.zeros_like(density_matrix, dtype=complex),
    )


def evolve_discrete_channels(
    density_matrix: np.ndarray,
    channel_sequence: tuple[tuple[np.ndarray, ...], ...] | list[tuple[np.ndarray, ...]],
    repetitions: int = 1,
) -> np.ndarray:
    """Apply a sequence of nonselective channels repeatedly."""

    result = np.asarray(density_matrix, dtype=complex).copy()
    for _ in range(repetitions):
        for kraus in channel_sequence:
            result = apply_kraus_channel(result, kraus)
    return result


def evolve_ancilla_jumps(
    density_matrix: np.ndarray, jumps: tuple[np.ndarray, ...] | list[np.ndarray], dt: float, steps: int
) -> np.ndarray:
    """Evolve with sequential ancilla channels, resetting the ancilla each time."""

    channels = []
    for jump in jumps:
        unitary = ancilla_assisted_unitary(jump, dt)
        channels.append(kraus_operators_from_ancilla_zero(unitary))
    return evolve_discrete_channels(density_matrix, channels, repetitions=steps)


def dissipator_superoperator(jumps: tuple[np.ndarray, ...] | list[np.ndarray]) -> np.ndarray:
    """Build the dissipative-only Lindblad generator in column-major convention."""

    if not jumps:
        raise ValueError("At least one jump operator is required")
    dimension = jumps[0].shape[0]
    identity = np.eye(dimension, dtype=complex)
    generator = np.zeros((dimension**2, dimension**2), dtype=complex)
    for jump in jumps:
        if jump.shape != (dimension, dimension):
            raise ValueError("All jumps must have the same square dimension")
        jump_dagger_jump = jump.conj().T @ jump
        generator += np.kron(jump.conj(), jump)
        generator -= 0.5 * np.kron(identity, jump_dagger_jump)
        generator -= 0.5 * np.kron(jump_dagger_jump.T, identity)
    return generator


def stationary_space_analysis(
    jumps: tuple[np.ndarray, ...] | list[np.ndarray], tolerance: float = 1e-10
) -> tuple[int, np.ndarray]:
    """Return numerical nullity and singular values of the Lindblad generator.

    Nullity is the complex dimension of the linear stationary-operator space;
    it is distinct from the common dark-vector dimension.
    """

    singular_values = svdvals(dissipator_superoperator(jumps), check_finite=False)
    threshold = tolerance * max(float(singular_values[0]), 1.0)
    nullity = int(np.count_nonzero(singular_values <= threshold))
    return nullity, singular_values


def stationary_asymptote(
    density_matrix: np.ndarray,
    jumps: tuple[np.ndarray, ...] | list[np.ndarray],
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Project a state onto the generator's zero-eigenvalue manifold.

    This gives the infinite-time limit when all nonzero generator modes decay
    and the zero eigenvalue is semisimple. The returned matrix is a numerical
    diagnostic and should be checked for trace, Hermiticity, and positivity.
    """

    generator = dissipator_superoperator(jumps)
    left_vectors, singular_values, right_adjoint = svd(
        generator, full_matrices=False, check_finite=False
    )
    threshold = tolerance * max(float(singular_values[0]), 1.0)
    rank = int(np.count_nonzero(singular_values > threshold))
    right_null = right_adjoint[rank:, :].conj().T
    left_null = left_vectors[:, rank:]
    overlap = left_null.conj().T @ right_null
    initial = density_matrix.reshape(-1, order="F")
    coefficients = np.linalg.solve(overlap, left_null.conj().T @ initial)
    stationary = right_null @ coefficients
    dimension = density_matrix.shape[0]
    return stationary.reshape((dimension, dimension), order="F")


def evolve_continuous_dissipative(
    density_matrix: np.ndarray, jumps: tuple[np.ndarray, ...] | list[np.ndarray], time: float
) -> np.ndarray:
    """Apply the exact matrix-exponential dissipator (no Hamiltonian term)."""

    generator = dissipator_superoperator(jumps)
    return evolve_with_generator(density_matrix, generator, time)


def evolve_with_generator(
    density_matrix: np.ndarray, generator: np.ndarray, time: float
) -> np.ndarray:
    """Apply ``exp(time * generator)`` to a state without forming the exponential."""

    dimension = density_matrix.shape[0]
    if generator.shape != (dimension**2, dimension**2):
        raise ValueError("Generator dimension must equal density_matrix dimension squared")
    vector = density_matrix.reshape(dimension**2, order="F")
    evolved = expm_multiply(time * generator, vector)
    return evolved.reshape((dimension, dimension), order="F")


def density_matrix_diagnostics(density_matrix: np.ndarray) -> dict[str, float]:
    """Return trace, Hermiticity, and positivity diagnostics."""

    hermitian_part = 0.5 * (density_matrix + density_matrix.conj().T)
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(hermitian_part)))
    return {
        "trace_error": float(abs(np.trace(density_matrix) - 1.0)),
        "hermiticity_error": float(
            np.linalg.norm(density_matrix - density_matrix.conj().T, ord="fro")
        ),
        "minimum_eigenvalue": minimum_eigenvalue,
    }
