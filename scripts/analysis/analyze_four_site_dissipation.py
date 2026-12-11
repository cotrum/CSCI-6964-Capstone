"""Analyze four-site dark states, dissipative convergence, and sparse embedding.

Run from the repository root with `python -m scripts.analysis.analyze_four_site_dissipation'.
The script performs ideal classical calculations only and writes JSON/CSV
artifacts beneath ``results/``. It does not construct a dense 512x512 unitary.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import eigs, expm_multiply
from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
    embed_sector_kraus,
    kraus_completeness_error,
    kraus_operators_from_ancilla_zero,
    sparse_ancilla_dilation,
)
from hubbard_dissipation.diagonalization import dense_diagonalization
from hubbard_dissipation.hubbard import HubbardParameters, sector_hubbard_hamiltonian
from hubbard_dissipation.jumps import (
    bond_hopping_coupling,
    common_dark_space,
    energy_filtered_jump,
    jump_singular_values,
    occupation_coupling,
    to_energy_basis,
    to_occupation_basis,
)
from hubbard_dissipation.sectors import embed_sector_operator, fixed_particle_sector
from hubbard_dissipation.simulation import (
    density_matrix_diagnostics,
    dissipator_superoperator,
    evolve_with_generator,
    stationary_asymptote,
    stationary_space_analysis,
)


def _filtered_jumps(couplings, energies, eigenvectors):
    """Return energy- and occupation-basis jumps for an operator list."""

    energy_jumps = []
    occupation_jumps = []
    for coupling in couplings:
        coupling_energy = to_energy_basis(coupling, eigenvectors)
        jump_energy = energy_filtered_jump(coupling_energy, energies)
        energy_jumps.append(jump_energy)
        occupation_jumps.append(to_occupation_basis(jump_energy, eigenvectors))
    return energy_jumps, occupation_jumps


def _state_metrics(rho, ground_projector, hamiltonian):
    diagnostics = density_matrix_diagnostics(rho)
    diagnostics.update(
        {
            "ground_population": float(np.real(np.trace(ground_projector @ rho))),
            "energy": float(np.real(np.trace(hamiltonian @ rho))),
            "trace_distance_to_ground": float(
                0.5 * np.sum(np.linalg.svd(rho - ground_projector, compute_uv=False))
            ),
        }
    )
    return diagnostics


def main() -> None:
    output_directory = Path("results")
    output_directory.mkdir(exist_ok=True)

    sector = fixed_particle_sector(n_sites=4, n_up=2, n_down=2)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(t=1.0, U=4.0))
    energies, eigenvectors = dense_diagonalization(hamiltonian)
    ground = eigenvectors[:, 0]
    ground_projector = np.outer(ground, ground.conj())
    ground_energy_state = np.diag(energies)

    # Preserve the original two couplings and construct explicit candidates.
    all_number_couplings = [
        occupation_coupling(sector, site, spin)
        for site in range(4)
        for spin in ("up", "down")
    ]
    bond_couplings = [
        bond_hopping_coupling(sector, site, site + 1, spin)
        for site in range(3)
        for spin in ("up", "down")
    ]
    coupling_sets = {
        "original_site0_numbers": all_number_couplings[:2],
        "all_site_number_operators": all_number_couplings,
        "original_plus_bond_hopping": all_number_couplings[:2] + bond_couplings,
    }
    full_generators = {}
    coupling_analysis = {}
    jumps_by_set = {}
    for set_name, couplings in coupling_sets.items():
        energy_jumps, occupation_jumps = _filtered_jumps(
            couplings, energies, eigenvectors
        )
        jumps_by_set[set_name] = occupation_jumps
        dark_basis_energy, stacked_rank = common_dark_space(energy_jumps)
        stationary_nullity, liouvillian_singular_values = stationary_space_analysis(
            occupation_jumps
        )
        # Full Lindblad generator: Hamiltonian + dissipators.
        dimension = hamiltonian.shape[0]
        identity = np.eye(dimension, dtype=complex)

        hamiltonian_generator = -1j * (
            np.kron(identity, hamiltonian) - np.kron(hamiltonian.T, identity)
        )

        dissipative_generator = dissipator_superoperator(occupation_jumps)

        full_generator = hamiltonian_generator + dissipative_generator
        full_generators[set_name] = full_generator

        if "original_site0_numbers" in full_generators:
            reference = full_generators["original_site0_numbers"]

            difference = np.linalg.norm(full_generator - reference)
            relative_difference = difference / max(np.linalg.norm(reference), 1e-15)

            print(f"  Generator difference from original: {difference:.10e}")
            print(f"  Relative generator difference: {relative_difference:.10e}")

        # Calculate eigenvalues separately for each coupling design.
        eigenvalues, _ = eigs(
            full_generator,
            k=8,
            which="LR",
            tol=1e-9,
            maxiter=20000,
        )
        # Remove the stationary eigenvalue near zero.
        nonstationary = eigenvalues[np.abs(eigenvalues) > 1e-7]

        if len(nonstationary) == 0:
            raise RuntimeError(f"No nonstationary eigenvalues found for {set_name}")

        # The eigenvalue with the largest remaining real part
        # determines the asymptotic spectral gap.
        slowest_eigenvalue = nonstationary[np.argmax(nonstationary.real)]
        spectral_gap = float(-slowest_eigenvalue.real)

        print(f"\n{set_name}")
        print("  Eigenvalues with largest real parts:")

        for value in sorted(
            eigenvalues,
            key=lambda z: z.real,
            reverse=True,
        ):
            print(f"    {value.real:+.10e} {value.imag:+.10e}j")

        print(f"  Slowest nonstationary eigenvalue: {slowest_eigenvalue}")
        print(f"  Spectral gap: {spectral_gap:.10e}")
        full_singular_values = np.linalg.svd(full_generator, compute_uv=False)

        tolerance = 1e-10
        threshold = tolerance * max(float(full_singular_values[0]), 1.0)

        full_stationary_nullity = int(
            np.count_nonzero(full_singular_values <= threshold)
        )
        per_jump = []
        for jump in energy_jumps:
            singular_values = jump_singular_values(jump)
            threshold = 1e-10 * max(float(singular_values[0]), 1.0)
            per_jump.append(
                {
                    "rank": int(np.count_nonzero(singular_values > threshold)),
                    "nullity": int(
                        jump.shape[1] - np.count_nonzero(singular_values > threshold)
                    ),
                    "singular_values_descending": singular_values.tolist(),
                    "ground_annihilation_norm": float(np.linalg.norm(jump[:, 0])),
                }
            )

        eigenstate_dark_indices = []
        for eigenstate_index in range(len(energies)):
            if all(
                np.linalg.norm(jump[:, eigenstate_index]) < 1e-10
                for jump in energy_jumps
            ):
                eigenstate_dark_indices.append(eigenstate_index)

        coupling_analysis[set_name] = {
            "dissipator_only_stationary_nullity": stationary_nullity,
            "full_lindblad_stationary_nullity": full_stationary_nullity,
            "number_of_couplings": len(couplings),
            "common_dark_dimension": int(dark_basis_energy.shape[1]),
            "stacked_jump_rank": stacked_rank,
            "per_jump": per_jump,
            "common_dark_eigenstate_indices": eigenstate_dark_indices,
            "liouvillian_smallest_singular_values": liouvillian_singular_values[
                -8:
            ].tolist(),
            "target_ground_is_stationary": all(
                np.linalg.norm(jump @ ground) < 1e-10 for jump in occupation_jumps
            ),
        }

    # Construct a deterministic excited dark vector orthogonal to the ground.
    original_dark_basis, _ = common_dark_space(
        _filtered_jumps(
            coupling_sets["original_site0_numbers"], energies, eigenvectors
        )[0]
    )
    dark_projector_energy = original_dark_basis @ original_dark_basis.conj().T
    ground_energy_vector = np.eye(sector.dimension, dtype=complex)[:, 0]
    excited_dark = None
    for column in range(sector.dimension):
        candidate = dark_projector_energy[:, column]
        candidate = candidate - ground_energy_vector * np.vdot(
            ground_energy_vector, candidate
        )
        candidate_norm = np.linalg.norm(candidate)
        if candidate_norm > 1e-8:
            excited_dark = candidate / candidate_norm
            break
    if excited_dark is None:
        raise AssertionError(
            "Expected a second common dark vector for the original set"
        )
    phase_pivot = np.argmax(np.abs(excited_dark))
    excited_dark *= np.exp(-1j * np.angle(excited_dark[phase_pivot]))
    excited_dark_state = eigenvectors @ excited_dark
    excited_dark_projector = np.outer(excited_dark_state, excited_dark_state.conj())
    original_jumps = jumps_by_set["original_site0_numbers"]
    original_generator = dissipator_superoperator(original_jumps)
    excited_dark_generator_residual = float(
        np.linalg.norm(
            original_generator @ excited_dark_projector.reshape(-1, order="F")
        )
    )

    coupling_analysis["original_site0_numbers"]["excited_common_dark_state"] = {
        "energy_expectation": float(
            np.real(np.trace(hamiltonian @ excited_dark_projector))
        ),
        "energy_variance": float(
            np.real(
                np.trace(hamiltonian @ hamiltonian @ excited_dark_projector)
                - np.trace(hamiltonian @ excited_dark_projector) ** 2
            )
        ),
        "energy_eigenstate_probabilities": (np.abs(excited_dark) ** 2).tolist(),
        "jump_residuals": [
            float(np.linalg.norm(jump @ excited_dark_state)) for jump in original_jumps
        ],
        "stationary_generator_residual": excited_dark_generator_residual,
    }

    # Time evolution from fixed-sector occupation states and an excited eigenstate.
    state_15 = np.eye(sector.dimension, dtype=complex)[:, sector.index[15]]
    state_240 = np.eye(sector.dimension, dtype=complex)[:, sector.index[240]]
    initial_states = {
        "occupation_state_15": state_15,
        "occupation_superposition_15_240": (state_15 + state_240) / np.sqrt(2.0),
        "highest_energy_eigenstate": eigenvectors[:, -1],
    }
    checkpoints = tuple(float(t) for t in range(0, 501, 10))
    convergence_rows = []
    asymptotic_results = {}
    for set_name, jumps in jumps_by_set.items():
        generator = dissipator_superoperator(jumps)
        for initial_name, state in initial_states.items():
            rho_initial = np.outer(state, state.conj())
            for time in checkpoints:
                rho = (
                    rho_initial
                    if time == 0
                    else evolve_with_generator(rho_initial, generator, time)
                )
                row = {
                    "coupling_set": set_name,
                    "initial_state": initial_name,
                    "time": time,
                    **_state_metrics(rho, ground_projector, hamiltonian),
                }
                convergence_rows.append(row)

            if set_name == "original_site0_numbers":
                rho_limit = stationary_asymptote(rho_initial, jumps)
                asymptotic_results[initial_name] = {
                    **_state_metrics(rho_limit, ground_projector, hamiltonian),
                    "stationary_residual": float(
                        np.linalg.norm(generator @ rho_limit.reshape(-1, order="F"))
                    ),
                }
        # Full Lindblad time evolution: Hamiltonian + dissipators.
    full_convergence_rows = []

    for set_name, full_generator in full_generators.items():
        for initial_name, state in initial_states.items():
            rho_initial = np.outer(state, state.conj())

            for time in checkpoints:
                rho = (
                    rho_initial
                    if time == 0
                    else evolve_with_generator(
                        rho_initial,
                        full_generator,
                        time,
                    )
                )

                row = {
                    "coupling_set": set_name,
                    "initial_state": initial_name,
                    "time": time,
                    **_state_metrics(rho, ground_projector, hamiltonian),
                }

                full_convergence_rows.append(row)
    # Structured sector-to-full-space embedding check at dt = 0.5.
    dt = 0.5
    jump_sector = original_jumps[0]
    jump_full_sparse = embed_sector_operator(jump_sector, sector)
    indices = np.asarray(sector.states, dtype=int)
    embedded_block = jump_full_sparse[indices, :][:, indices].toarray()
    sector_indicator = np.zeros(256)
    sector_indicator[indices] = 1.0
    outside_projector = eye(256, format="csr") - diags(sector_indicator, format="csr")
    outside_jump = (outside_projector @ jump_full_sparse @ outside_projector).tocsr()
    outside_jump.eliminate_zeros()

    unitary_sector = ancilla_assisted_unitary(jump_sector, dt)
    unitary_full_sparse = embed_sector_ancilla_unitary(unitary_sector, sector)
    unitarity_residual = unitary_full_sparse.getH() @ unitary_full_sparse - eye(
        512, format="csr"
    )
    enlarged_generator = sparse_ancilla_dilation(jump_full_sparse)
    comparison_input = np.linspace(1.0, 2.0, 512, dtype=complex)
    comparison_input /= np.linalg.norm(comparison_input)
    exponential_action = expm_multiply(
        -1j * np.sqrt(dt) * enlarged_generator, comparison_input
    )
    embedded_unitary_action = unitary_full_sparse @ comparison_input
    kraus_sector = kraus_operators_from_ancilla_zero(unitary_sector)
    kraus_full = embed_sector_kraus(kraus_sector, sector)
    full_kraus_completeness = (
        kraus_full[0].getH() @ kraus_full[0]
        + kraus_full[1].getH() @ kraus_full[1]
        - eye(256, format="csr")
    )

    comparison_vector = np.arange(1, sector.dimension + 1, dtype=complex)
    comparison_vector /= np.linalg.norm(comparison_vector)
    rho_sector = np.outer(comparison_vector, comparison_vector.conj())
    rho_full = np.zeros((256, 256), dtype=complex)
    rho_full[np.ix_(indices, indices)] = rho_sector
    rho_sector_after = sum(
        (m @ rho_sector @ m.conj().T for m in kraus_sector),
        np.zeros_like(rho_sector),
    )
    rho_full_after = sum(
        (m @ rho_full @ m.getH() for m in kraus_full),
        np.zeros_like(rho_full),
    )
    full_sector_channel_difference = float(
        np.linalg.norm(rho_full_after[np.ix_(indices, indices)] - rho_sector_after)
    )

    embedding_results = {
        "sector_jump_shape": list(jump_sector.shape),
        "full_sparse_jump_shape": list(jump_full_sparse.shape),
        "embedded_sector_matrix_max_difference": float(
            np.max(np.abs(embedded_block - jump_sector))
        ),
        "nonzeros_outside_sector": int(outside_jump.nnz),
        "sparse_enlarged_generator_shape": list(enlarged_generator.shape),
        "enlarged_generator_hermiticity_max_error": float(
            np.max(
                np.abs((enlarged_generator - enlarged_generator.getH()).data),
                initial=0.0,
            )
        ),
        "sector_unitary_shape": list(unitary_sector.shape),
        "sector_unitarity_frobenius_error": float(
            np.linalg.norm(unitary_sector.conj().T @ unitary_sector - np.eye(72))
        ),
        "sparse_full_unitary_shape": list(unitary_full_sparse.shape),
        "sparse_full_unitary_nonzeros": int(unitary_full_sparse.nnz),
        "sparse_full_unitarity_max_error": float(
            np.max(np.abs(unitarity_residual.data), initial=0.0)
        ),
        "sparse_full_exponential_action_difference": float(
            np.linalg.norm(exponential_action - embedded_unitary_action)
        ),
        "sector_kraus_completeness_error": kraus_completeness_error(kraus_sector),
        "full_kraus_completeness_max_error": float(
            np.max(np.abs(full_kraus_completeness.data), initial=0.0)
        ),
        "sector_vs_full_channel_frobenius_difference": full_sector_channel_difference,
        "dense_512_unitary_constructed": False,
    }

    dark_results = {
        "model": {
            "n_sites": 4,
            "n_system_qubits": 8,
            "ancilla_qubits": 1,
            "n_up": 2,
            "n_down": 2,
            "sector_dimension": sector.dimension,
            "t": 1.0,
            "U": 4.0,
            "ground_energy": float(energies[0]),
        },
        "coupling_sets": coupling_analysis,
        "asymptotic_stationary_states_original_jumps": asymptotic_results,
        "embedding_validation": embedding_results,
        "convergence_checkpoints": checkpoints,
    }

    with (output_directory / "four_site_dark_state_analysis.json").open("w") as file:
        json.dump(dark_results, file, indent=2)
    with (output_directory / "four_site_convergence.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(convergence_rows[0]))
        writer.writeheader()
        writer.writerows(convergence_rows)
    with (output_directory / "four_site_full_lindblad_convergence.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(full_convergence_rows[0]))
        writer.writeheader()
        writer.writerows(full_convergence_rows)

    print(
        "Original jumps: common dark dimension =",
        coupling_analysis["original_site0_numbers"]["common_dark_dimension"],
    )
    print(
        "Original jumps: dissipator-only stationary nullity =",
        coupling_analysis["original_site0_numbers"][
            "dissipator_only_stationary_nullity"
        ],
    )
    print(
        "Excited dark-state energy =",
        coupling_analysis["original_site0_numbers"]["excited_common_dark_state"][
            "energy_expectation"
        ],
    )
    for set_name, analysis in coupling_analysis.items():
        print(
            f"{set_name}: dark dimension={analysis['common_dark_dimension']}, "
            f"dissipator nullity={analysis['dissipator_only_stationary_nullity']}, "
            f"full Lindblad nullity={analysis['full_lindblad_stationary_nullity']}"
        )
    print("Embedding checks:", json.dumps(embedding_results, sort_keys=True))
    print("Saved results/four_site_dark_state_analysis.json")
    print("Saved results/four_site_convergence.csv")
    print("Saved results/four_site_full_lindblad_convergence.csv")


if __name__ == "__main__":
    main()
