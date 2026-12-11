"""Analyze exact and approximate representations of two filtered Hubbard jumps.

Run from the repository root with ``python -m scripts.analysis.analyze_jump_structure``.
All approximation diagnostics are compared with the unchanged exact energy
filtering definition from :mod:`hubbard_dissipation.jumps`.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply
from qiskit.quantum_info import Operator

from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
    sparse_ancilla_dilation,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import (
    bond_hopping_coupling,
    filtered_jump_from_occupation,
    occupation_coupling,
)
from hubbard_dissipation.representations import (
    operator_schmidt_singular_values,
    threshold_pauli_coefficients,
    truncated_svd,
)
from hubbard_dissipation.sectors import embed_sector_operator, fixed_particle_sector

DT = 0.5
SVD_RELATIVE_TOLERANCE = 1e-10
SUPPORT_TOLERANCE = 1e-12
PAULI_ATOL = 1e-12
PAULI_THRESHOLDS_FOUR_SITE = (1e-4, 1e-3, 1e-2)
PAULI_THRESHOLDS_TWO_SITE = (0.02, 0.05, 0.1)


def _permute_sector_states(
    sector, site_map: tuple[int, ...], spin_swap: bool = False
) -> np.ndarray:
    """Represent reflection or spin exchange with the existing Fock sign convention."""

    permutation = np.zeros((sector.dimension, sector.dimension), dtype=complex)
    basis_index = sector.index
    for column, state in enumerate(sector.states):
        occupied_orbitals = [p for p in range(2 * sector.n_sites) if (state >> p) & 1]
        mapped = []
        for orbital in occupied_orbitals:
            site, spin = divmod(orbital, 2)
            if spin_swap:
                spin = 1 - spin
            mapped.append(2 * site_map[site] + spin)
        inversions = sum(
            mapped[left] > mapped[right]
            for left in range(len(mapped))
            for right in range(left + 1, len(mapped))
        )
        destination = sum(1 << orbital for orbital in mapped)
        if destination not in basis_index:
            raise ValueError("Symmetry permutation does not preserve this sector")
        permutation[basis_index[destination], column] = -1 if inversions % 2 else 1
    return permutation


def _trace_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(0.5 * np.linalg.svd(left - right, compute_uv=False).sum())


def _channel(unitary: np.ndarray, rho: np.ndarray) -> np.ndarray:
    dimension = rho.shape[0]
    m0, m1 = unitary[:dimension, :dimension], unitary[dimension:, :dimension]
    return m0 @ rho @ m0.conj().T + m1 @ rho @ m1.conj().T


def _sector_test_states(sector, ground_state: np.ndarray) -> dict[str, np.ndarray]:
    dimension = sector.dimension
    basis_state = np.eye(dimension, dtype=complex)[:, 0]
    coherent = np.arange(1, dimension + 1, dtype=float).astype(complex)
    coherent /= np.linalg.norm(coherent)
    return {
        "first_occupation_basis_state": np.outer(basis_state, basis_state.conj()),
        "ground_eigenstate": np.outer(ground_state, ground_state.conj()),
        "coherent_sector_superposition": np.outer(coherent, coherent.conj()),
    }


def _pauli_statistics(
    jump: np.ndarray, sector, n_sites: int
) -> tuple[dict, object, np.ndarray]:
    from hubbard_dissipation.circuits import pauli_decomposition_for_jump

    jump_full = embed_sector_operator(jump, sector)
    dilation = sparse_ancilla_dilation(jump_full)
    pauli = pauli_decomposition_for_jump(jump_full.toarray(), atol=PAULI_ATOL)
    coefficients = np.abs(pauli.coeffs)
    significant_thresholds = (
        1e-8,
        1e-6,
        1e-5,
        1e-4,
        1e-3,
        1e-2,
    )
    groups_commuting = pauli.group_commuting(qubit_wise=False)
    groups_qubitwise = pauli.group_commuting(qubit_wise=True)
    stats = {
        "n_qubits_including_ancilla": 2 * n_sites + 1,
        "exact_terms_after_1e-12_simplification": int(len(pauli)),
        "coefficient_abs_min_max_and_quantiles": {
            str(q): float(np.quantile(coefficients, q))
            for q in (0, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
        },
        "significant_terms_by_absolute_threshold": {
            str(threshold): int(np.count_nonzero(coefficients > threshold))
            for threshold in significant_thresholds
        },
        "fully_commuting_groups": int(len(groups_commuting)),
        "qubitwise_commuting_groups": int(len(groups_qubitwise)),
        "pauli_coefficient_imaginary_max": float(
            np.max(np.abs(pauli.coeffs.imag), initial=0.0)
        ),
    }
    return stats, pauli, dilation.toarray()


def _pauli_threshold_analysis(
    pauli, exact_dilation_sparse, exact_unitary_sparse, sector, ground_state, thresholds
) -> list[dict]:
    results = []
    system_dimension = 1 << (2 * sector.n_sites)
    exact_dilation = exact_dilation_sparse.toarray()
    exact_unitary = exact_unitary_sparse.toarray()
    state_vectors = {
        "ground_sector_state": ground_state,
        "coherent_sector_state": np.arange(1, sector.dimension + 1, dtype=float).astype(
            complex
        ),
    }
    state_vectors["coherent_sector_state"] /= np.linalg.norm(
        state_vectors["coherent_sector_state"]
    )
    for threshold in thresholds:
        approximate_pauli = threshold_pauli_coefficients(pauli, threshold)
        approximate_dilation = approximate_pauli.to_matrix()
        difference = exact_dilation - approximate_dilation
        item = {
            "absolute_coefficient_threshold": float(threshold),
            "retained_terms": int(len(approximate_pauli)),
            "generator_dilation_frobenius_error": float(
                np.linalg.norm(difference, "fro")
            ),
            "generator_dilation_spectral_error": float(np.linalg.norm(difference, 2)),
            "tested_state_channel_trace_distances": {},
            "tested_state_unitary_output_errors": {},
            "tested_state_sector_leakage": {},
        }
        for label, state in state_vectors.items():
            system_state = np.zeros(system_dimension, dtype=complex)
            system_state[np.asarray(sector.states)] = state
            ancilla_zero_state = np.concatenate(
                (system_state, np.zeros(system_dimension, complex))
            )
            exact_output = exact_unitary @ ancilla_zero_state
            approximate_output = expm_multiply(
                -1j * np.sqrt(DT) * approximate_dilation, ancilla_zero_state
            )
            exact_blocks = exact_output.reshape(2, system_dimension)
            approximate_blocks = approximate_output.reshape(2, system_dimension)
            exact_channel = sum(np.outer(block, block.conj()) for block in exact_blocks)
            approximate_channel = sum(
                np.outer(block, block.conj()) for block in approximate_blocks
            )
            item["tested_state_unitary_output_errors"][label] = float(
                np.linalg.norm(exact_output - approximate_output)
            )
            item["tested_state_channel_trace_distances"][label] = _trace_distance(
                exact_channel, approximate_channel
            )
            mask = np.ones(system_dimension, dtype=bool)
            mask[np.asarray(sector.states)] = False
            item["tested_state_sector_leakage"][label] = float(
                np.linalg.norm(approximate_blocks[:, mask])
            )
        results.append(item)
    return results


def analyze_case(n_sites: int, particles_per_spin: int, candidate: str) -> dict:
    sector = fixed_particle_sector(n_sites, particles_per_spin, particles_per_spin)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(t=1.0, U=4.0))
    energies, eigenvectors = dense_diagonalization(hamiltonian)
    coupling = (
        occupation_coupling(sector, site=0, spin="up")
        if candidate == "A"
        else bond_hopping_coupling(sector, left_site=0, right_site=1, spin="up")
    )
    jump_energy, jump = filtered_jump_from_occupation(coupling, energies, eigenvectors)

    singular_values = np.linalg.svd(jump, compute_uv=False)
    rank_tolerance = SVD_RELATIVE_TOLERANCE * max(float(singular_values[0]), 1.0)
    numerical_rank = int(np.count_nonzero(singular_values > rank_tolerance))
    support = np.abs(jump) > SUPPORT_TOLERANCE
    adjacency = (support | support.T).astype(np.int8)
    from scipy.sparse.csgraph import connected_components

    component_count, labels = connected_components(adjacency, directed=False)
    machine_nonzero_magnitudes = np.abs(jump[np.nonzero(jump)])
    significant_magnitudes = np.abs(jump[support])
    sub_tolerance_magnitudes = np.abs(jump[~support])
    lower_triangle = np.tril_indices(sector.dimension)

    site_reflection = _permute_sector_states(
        sector,
        tuple(
            reversed(range(n_sites)),
        ),
        spin_swap=False,
    )
    spin_exchange = _permute_sector_states(
        sector, tuple(range(n_sites)), spin_swap=True
    )
    up_counts = np.diag(
        [
            sum((state >> (2 * site)) & 1 for site in range(n_sites))
            for state in sector.states
        ]
    )
    down_counts = np.diag(
        [
            sum((state >> (2 * site + 1)) & 1 for site in range(n_sites))
            for state in sector.states
        ]
    )
    exact_unitary_sector = ancilla_assisted_unitary(jump, DT)
    exact_unitary_full = embed_sector_ancilla_unitary(exact_unitary_sector, sector)
    pauli_stats, pauli_operator, exact_dilation = _pauli_statistics(
        jump, sector, n_sites
    )
    test_states = _sector_test_states(sector, eigenvectors[:, 0])

    rank_values = (1, 2) if n_sites == 2 else (8, 16, 24, 30, 32)
    low_rank_results = []
    exact_dilation_sector = sparse_ancilla_dilation(jump).toarray()
    for rank in rank_values:
        approximation, _ = truncated_svd(jump, rank)
        delta = approximation - jump
        approximate_dilation = sparse_ancilla_dilation(approximation).toarray()
        approximate_unitary = ancilla_assisted_unitary(approximation, DT)
        item = {
            "retained_rank": rank,
            "jump_frobenius_error": float(np.linalg.norm(delta, "fro")),
            "jump_spectral_error": float(np.linalg.norm(delta, 2)),
            "dilation_frobenius_error": float(
                np.linalg.norm(approximate_dilation - exact_dilation_sector, "fro")
            ),
            "dilation_spectral_error": float(
                np.linalg.norm(approximate_dilation - exact_dilation_sector, 2)
            ),
            "unitary_spectral_error": float(
                np.linalg.norm(approximate_unitary - exact_unitary_sector, 2)
            ),
            "channel_trace_distance_by_input": {},
        }
        for label, rho in test_states.items():
            item["channel_trace_distance_by_input"][label] = _trace_distance(
                _channel(exact_unitary_sector, rho), _channel(approximate_unitary, rho)
            )
        low_rank_results.append(item)

    thresholds = (
        PAULI_THRESHOLDS_TWO_SITE if n_sites == 2 else PAULI_THRESHOLDS_FOUR_SITE
    )
    pauli_approximation_results = _pauli_threshold_analysis(
        pauli_operator,
        sparse_ancilla_dilation(embed_sector_operator(jump, sector)),
        exact_unitary_full,
        sector,
        eigenvectors[:, 0],
        thresholds,
    )

    symmetry = {
        "commutator_frobenius_with_N_up": float(
            np.linalg.norm(jump @ up_counts - up_counts @ jump, "fro")
        ),
        "commutator_frobenius_with_N_down": float(
            np.linalg.norm(jump @ down_counts - down_counts @ jump, "fro")
        ),
        "commutator_frobenius_with_spatial_reflection": float(
            np.linalg.norm(jump @ site_reflection - site_reflection @ jump, "fro")
        ),
        "commutator_frobenius_with_spin_exchange": float(
            np.linalg.norm(jump @ spin_exchange - spin_exchange @ jump, "fro")
        ),
        "occupation_support_connected_components": int(component_count),
        "occupation_support_component_sizes": np.bincount(labels).tolist(),
        "energy_basis_strict_lower_triangle_max_abs": float(
            np.max(np.abs(jump_energy[lower_triangle]), initial=0.0)
        ),
        "jump_squared_frobenius_norm": float(np.linalg.norm(jump @ jump, "fro")),
    }
    structural = {
        "matrix_shape": list(jump.shape),
        "machine_nonzero_count_ieee": int(np.count_nonzero(jump)),
        "entries_above_support_tolerance": int(np.count_nonzero(support)),
        "entries_at_or_below_support_tolerance": int(
            jump.size - np.count_nonzero(support)
        ),
        "exact_ieee_zero_count": int(jump.size - np.count_nonzero(jump)),
        "support_tolerance": SUPPORT_TOLERANCE,
        "minimum_significant_magnitude": float(
            significant_magnitudes.min(initial=np.inf)
        ),
        "maximum_sub_tolerance_magnitude": float(
            sub_tolerance_magnitudes.max(initial=0.0)
        ),
        "significant_magnitude_quantiles": {
            str(q): float(np.quantile(significant_magnitudes, q))
            for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
        },
        "machine_nonzero_magnitude_minimum_for_roundoff_context": float(
            machine_nonzero_magnitudes.min(initial=np.inf)
        ),
        "rank_tolerance": rank_tolerance,
        "rank_tolerance_definition": "1e-10 * max(largest singular value, 1)",
        "numerical_rank": numerical_rank,
        "nullity": int(sector.dimension - numerical_rank),
        "singular_values": singular_values.tolist(),
        "frobenius_norm": float(np.linalg.norm(jump, "fro")),
        "spectral_norm": float(singular_values[0]),
        "basis": "occupation basis, ascending integer occupation state",
        "candidate": candidate,
        "coupling": (
            "n_(site0,up)" if candidate == "A" else "a†_(site0,up)a_(site1,up)+h.c."
        ),
    }

    tensor_ranks = None
    if n_sites == 4:
        full_dilation = exact_dilation
        tensor_ranks = []
        for cut in range(1, 2 * n_sites + 1):
            schmidt_values = operator_schmidt_singular_values(
                full_dilation, 2 * n_sites + 1, cut
            )
            threshold = SVD_RELATIVE_TOLERANCE * max(float(schmidt_values[0]), 1.0)
            relative_frobenius_ranks = {}
            total_norm = np.linalg.norm(schmidt_values)
            for relative_error in (1e-2, 1e-3):
                for retained_rank in range(1, len(schmidt_values) + 1):
                    discarded_norm = np.linalg.norm(schmidt_values[retained_rank:])
                    if discarded_norm / total_norm <= relative_error:
                        relative_frobenius_ranks[str(relative_error)] = retained_rank
                        break
            tensor_ranks.append(
                {
                    "left_most_significant_qubits": cut,
                    "numerical_operator_schmidt_rank": int(
                        np.count_nonzero(schmidt_values > threshold)
                    ),
                    "rank_tolerance": threshold,
                    "minimum_ranks_for_relative_frobenius_errors": relative_frobenius_ranks,
                    "largest_singular_values": schmidt_values[:8].tolist(),
                }
            )

    return {
        "n_sites": n_sites,
        "system_qubits": 2 * n_sites,
        "ancilla_qubits": 1,
        "sector_dimension": sector.dimension,
        "dt": DT,
        "model": {
            "boundary": "open",
            "t": 1.0,
            "U": 4.0,
            "n_up": particles_per_spin,
            "n_down": particles_per_spin,
        },
        "exact_jump_structure": structural,
        "symmetry_and_blocks": symmetry,
        "pauli_structure": pauli_stats,
        "low_rank_approximations": low_rank_results,
        "pauli_threshold_approximations": pauli_approximation_results,
        "operator_schmidt_structure_of_ancilla_generator": tensor_ranks,
    }


def main() -> None:
    result = {
        "experiment": "filtered-jump structure and approximation diagnostics",
        "exact_reference": "shared energy_filtered_jump with E_destination < E_source - 1e-10",
        "matrix_convention": "row=output, column=input; ancilla-major blocks; ancilla is most-significant qubit",
        "svd_approximation": "occupation-basis truncated SVD; exact jump is unchanged reference",
        "pauli_approximation": "absolute coefficient threshold applied to exact 9/5-qubit ancilla dilation",
        "cases": [analyze_case(2, 1, candidate) for candidate in ("A", "B")]
        + [analyze_case(4, 2, candidate) for candidate in ("A", "B")],
        "limitations": [
            "Low matrix rank does not itself specify a low-depth circuit.",
            "Pauli threshold channel errors are measured on stated input states, not worst-case channel distance.",
            "Operator-Schmidt ranks are mathematical diagnostics, not a tensor-network circuit resource estimate.",
        ],
    }
    output_directory = Path("results") / "jump_structure"
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_directory / f"jump_structure_{timestamp}.json"
    output_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {output_path}")
    for case in result["cases"]:
        info = case["exact_jump_structure"]
        print(
            f"L={case['n_sites']} Candidate {info['candidate']}: "
            f"rank={info['numerical_rank']}/{case['sector_dimension']}, "
            f"nnz={info['entries_above_support_tolerance']}, "
            f"Pauli terms={case['pauli_structure']['exact_terms_after_1e-12_simplification']}"
        )


if __name__ == "__main__":
    main()
