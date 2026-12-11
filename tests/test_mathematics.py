"""Automated regression and invariance tests for shared math components."""

import numpy as np
import pytest
from scipy.sparse import diags, eye
from scipy.sparse.linalg import expm_multiply

from hubbard_dissipation.channels import (
    ancilla_assisted_unitary,
    embed_sector_ancilla_unitary,
    embed_sector_kraus,
    kraus_completeness_error,
    kraus_operators_from_ancilla_zero,
    sparse_ancilla_dilation,
)
from hubbard_dissipation.diagonalization import dense_diagonalization, sparse_eigenpairs
from hubbard_dissipation.fermions import annihilation, creation, hopping, particle_counts
from hubbard_dissipation.hubbard import (
    HubbardParameters,
    full_hubbard_hamiltonian,
    sector_hubbard_hamiltonian,
)
from hubbard_dissipation.jumps import (
    bond_hopping_coupling,
    common_dark_space,
    energy_filtered_jump,
    filtered_jump_from_occupation,
    jump_singular_values,
    occupation_coupling,
    to_energy_basis,
    to_occupation_basis,
)
from hubbard_dissipation.sectors import embed_sector_operator, fixed_particle_sector
from hubbard_dissipation.representations import (
    operator_schmidt_singular_values,
    truncated_svd,
)
from hubbard_dissipation.simulation import (
    apply_kraus_channel,
    density_matrix_diagnostics,
    dissipator_superoperator,
    evolve_continuous_dissipative,
    stationary_asymptote,
    stationary_space_analysis,
)


TWO_SITE_REFERENCE = np.array(
    [[4, 1, -1, 0], [1, 0, 0, 1], [-1, 0, 0, -1], [0, 1, -1, 4]],
    dtype=complex,
)


def test_fermionic_creation_annihilation_and_hopping_signs():
    result, sign = annihilation(0b1010, 3)
    assert (result, sign) == (0b0010, -1)
    result, sign = creation(0b1010, 0)
    assert (result, sign) == (0b1011, 1)
    result, sign = hopping(0b1010, 0, 3)
    assert (result, sign) == (0b0011, -1)
    assert annihilation(0b0010, 3) == (None, 0)
    assert creation(0b0010, 1) == (None, 0)


def test_two_site_hamiltonian_regression_and_spectrum():
    sector = fixed_particle_sector(2, 1, 1)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    energies, _ = dense_diagonalization(hamiltonian)
    np.testing.assert_array_equal(sector.states, [3, 6, 9, 12])
    np.testing.assert_allclose(hamiltonian, TWO_SITE_REFERENCE, atol=0, rtol=0)
    np.testing.assert_allclose(
        energies, [-0.8284271247461901, 0, 4, 4.82842712474619], atol=1e-14
    )
    assert np.allclose(hamiltonian, hamiltonian.conj().T)


def test_four_site_sector_hamiltonian_and_particle_conservation():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    assert sector.dimension == 36
    assert sector.validate()
    assert np.allclose(hamiltonian, hamiltonian.conj().T)

    full_sparse = full_hubbard_hamiltonian(4, HubbardParameters(1.0, 4.0), sparse=True)
    projected = full_sparse[np.asarray(sector.states), :][:, np.asarray(sector.states)]
    np.testing.assert_allclose(projected.toarray(), hamiltonian, atol=0, rtol=0)

    states = np.arange(1 << 8)
    n_up = np.array([particle_counts(int(state), 4)[0] for state in states])
    n_down = np.array([particle_counts(int(state), 4)[1] for state in states])
    h_up = diags(n_up, dtype=complex) @ full_sparse - full_sparse @ diags(
        n_up, dtype=complex
    )
    h_down = diags(n_down, dtype=complex) @ full_sparse - full_sparse @ diags(
        n_down, dtype=complex
    )
    assert h_up.nnz == 0
    assert h_down.nnz == 0


def test_sparse_eigenpairs_match_dense_ground_state():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    dense_values, _ = dense_diagonalization(hamiltonian)
    sparse_values, _ = sparse_eigenpairs(full_hubbard_hamiltonian(4, sparse=True)[np.asarray(sector.states), :][:, np.asarray(sector.states)], k=2)
    np.testing.assert_allclose(sparse_values[0], dense_values[0], atol=1e-10)


def test_couplings_transformations_and_downward_filter():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors_occupation_columns = dense_diagonalization(hamiltonian)
    coupling_occupation = occupation_coupling(sector, site=0, spin="up")
    assert coupling_occupation.shape == (36, 36)
    assert np.allclose(coupling_occupation, coupling_occupation.conj().T)

    coupling_energy = to_energy_basis(coupling_occupation, vectors_occupation_columns)
    np.testing.assert_allclose(
        to_occupation_basis(coupling_energy, vectors_occupation_columns),
        coupling_occupation,
        atol=1e-12,
    )
    jump_energy = energy_filtered_jump(coupling_energy, energies)
    assert jump_energy.shape == (36, 36)
    assert np.isfinite(jump_energy).all()
    for destination, source in zip(*np.nonzero(np.abs(jump_energy) > 1e-12)):
        assert energies[destination] < energies[source] - 1e-10

    jump_occupation = to_occupation_basis(jump_energy, vectors_occupation_columns)
    assert jump_occupation.shape == (36, 36)
    assert np.isfinite(jump_occupation).all()
    assert not np.allclose(jump_occupation, jump_occupation.conj().T)


def test_sector_jump_dimensions_and_basis_round_trip():
    sector = fixed_particle_sector(2, 1, 1)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors = dense_diagonalization(hamiltonian)
    coupling = occupation_coupling(sector, site=0, spin="up")
    coupling_energy = to_energy_basis(coupling, vectors)
    jump_energy = energy_filtered_jump(coupling_energy, energies)
    jump_occupation = to_occupation_basis(jump_energy, vectors)
    assert jump_energy.shape == jump_occupation.shape == (4, 4)
    assert np.isfinite(jump_occupation).all()


def test_two_site_filtered_jump_has_exact_rank_two_svd_representation():
    sector = fixed_particle_sector(2, 1, 1)
    hamiltonian = sector_hubbard_hamiltonian(sector, HubbardParameters(1.0, 4.0))
    energies, vectors = dense_diagonalization(hamiltonian)
    coupling = occupation_coupling(sector, 0, "up")
    _, jump = filtered_jump_from_occupation(coupling, energies, vectors)
    rank_two, _ = truncated_svd(jump, 2)
    np.testing.assert_allclose(rank_two, jump, atol=1e-12, rtol=0.0)


def test_ancilla_kraus_completeness_and_density_diagnostics():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    unitary = ancilla_assisted_unitary(jump, dt=0.1)
    kraus = kraus_operators_from_ancilla_zero(unitary)
    assert kraus_completeness_error(kraus) < 1e-12
    rho = np.diag([0.0, 1.0]).astype(complex)
    evolved = apply_kraus_channel(rho, kraus)
    diagnostics = density_matrix_diagnostics(evolved)
    assert diagnostics["trace_error"] < 1e-12
    assert diagnostics["hermiticity_error"] < 1e-12
    assert diagnostics["minimum_eigenvalue"] > -1e-12


def test_dissipative_continuous_evolution_preserves_trace_and_hermiticity():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    rho = np.diag([0.0, 1.0]).astype(complex)
    evolved = evolve_continuous_dissipative(rho, [jump], time=0.1)
    diagnostics = density_matrix_diagnostics(evolved)
    assert diagnostics["trace_error"] < 1e-12
    assert diagnostics["hermiticity_error"] < 1e-12


def test_original_four_site_jumps_have_common_dark_subspace():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors = dense_diagonalization(hamiltonian)
    jumps_energy = []
    jumps_occupation = []
    for spin in ("up", "down"):
        coupling = occupation_coupling(sector, site=0, spin=spin)
        coupling_energy = to_energy_basis(coupling, vectors)
        jump_energy = energy_filtered_jump(coupling_energy, energies)
        jumps_energy.append(jump_energy)
        jumps_occupation.append(to_occupation_basis(jump_energy, vectors))

    dark_basis, rank = common_dark_space(jumps_energy)
    assert rank == 34
    assert dark_basis.shape == (36, 2)
    for jump in jumps_energy:
        singular_values = jump_singular_values(jump)
        assert np.count_nonzero(singular_values > 1e-10) == 32
        assert np.count_nonzero(singular_values <= 1e-10) == 4
    np.testing.assert_allclose(jumps_energy[0] @ np.eye(36)[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(jumps_energy[1] @ np.eye(36)[:, 0], 0, atol=1e-12)
    jointly_dark_eigenstates = [
        index
        for index in range(36)
        if all(np.linalg.norm(jump[:, index]) < 1e-10 for jump in jumps_energy)
    ]
    assert jointly_dark_eigenstates == [0]

    # The second common dark vector is not an energy eigenstate.
    dark_projector = dark_basis @ dark_basis.conj().T
    assert np.linalg.norm(dark_projector[1:, 1:]) > 0
    stationary_nullity, _ = stationary_space_analysis(jumps_occupation)
    assert stationary_nullity == 4

    excited_dark = dark_basis[:, 1]
    rho_dark_energy = np.outer(excited_dark, excited_dark.conj())
    rho_dark_occupation = vectors @ rho_dark_energy @ vectors.conj().T
    generator = dissipator_superoperator(jumps_occupation)
    assert np.linalg.norm(
        generator @ rho_dark_occupation.reshape(-1, order="F")
    ) < 1e-10


def test_all_local_number_couplings_remove_extra_stationary_states():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors = dense_diagonalization(hamiltonian)
    jumps_energy = []
    jumps_occupation = []
    for site in range(4):
        for spin in ("up", "down"):
            coupling = occupation_coupling(sector, site, spin)
            coupling_energy = to_energy_basis(coupling, vectors)
            jump_energy = energy_filtered_jump(coupling_energy, energies)
            jumps_energy.append(jump_energy)
            jumps_occupation.append(to_occupation_basis(jump_energy, vectors))

    dark_basis, rank = common_dark_space(jumps_energy)
    assert rank == 35
    assert dark_basis.shape == (36, 1)
    stationary_nullity, _ = stationary_space_analysis(jumps_occupation)
    assert stationary_nullity == 1
    ground = vectors[:, 0]
    assert all(np.linalg.norm(jump @ ground) < 1e-12 for jump in jumps_occupation)


def test_bond_hopping_couplings_are_hermitian_and_sector_preserving():
    sector = fixed_particle_sector(4, 2, 2)
    for spin in ("up", "down"):
        coupling = bond_hopping_coupling(sector, 1, 2, spin)
        assert coupling.shape == (36, 36)
        assert np.allclose(coupling, coupling.conj().T)


def test_truncated_svd_and_operator_schmidt_conventions():
    matrix = np.diag([4.0, 3.0, 1.0, 0.0]).astype(complex)
    approximation, singular_values = truncated_svd(matrix, rank=2)
    np.testing.assert_allclose(singular_values, [4, 3, 1, 0])
    np.testing.assert_allclose(approximation, np.diag([4, 3, 0, 0]))
    assert np.linalg.norm(matrix - approximation, ord="fro") == pytest.approx(1.0)

    product_operator = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    schmidt_values = operator_schmidt_singular_values(product_operator, 2, 1)
    assert schmidt_values[0] == pytest.approx(2.0)
    assert np.count_nonzero(schmidt_values > 1e-12) == 1


def test_sparse_full_space_embedding_and_channel_agreement():
    sector = fixed_particle_sector(4, 2, 2)
    hamiltonian = sector_hubbard_hamiltonian(sector)
    energies, vectors = dense_diagonalization(hamiltonian)
    coupling = occupation_coupling(sector, site=0, spin="up")
    coupling_energy = to_energy_basis(coupling, vectors)
    jump_energy = energy_filtered_jump(coupling_energy, energies)
    jump_sector = to_occupation_basis(jump_energy, vectors)

    jump_full = embed_sector_operator(jump_sector, sector)
    indices = np.asarray(sector.states)
    np.testing.assert_allclose(jump_full[indices, :][:, indices].toarray(), jump_sector)
    assert jump_full.shape == (256, 256)
    assert jump_full.nnz == np.count_nonzero(jump_sector)

    dt = 0.2
    unitary_sector = ancilla_assisted_unitary(jump_sector, dt)
    unitary_full_sparse = embed_sector_ancilla_unitary(unitary_sector, sector)
    assert unitary_full_sparse.shape == (512, 512)
    unitarity_residual = (
        unitary_full_sparse.getH() @ unitary_full_sparse
        - eye(512, format="csr")
    )
    assert np.max(np.abs(unitarity_residual.data), initial=0.0) < 1e-12

    dilation_full = sparse_ancilla_dilation(jump_full)
    assert dilation_full.shape == (512, 512)
    assert (dilation_full - dilation_full.getH()).nnz == 0
    input_vector = np.linspace(1.0, 2.0, 512, dtype=complex)
    input_vector /= np.linalg.norm(input_vector)
    np.testing.assert_allclose(
        expm_multiply(-1j * np.sqrt(dt) * dilation_full, input_vector),
        unitary_full_sparse @ input_vector,
        atol=1e-12,
    )

    kraus_sector = kraus_operators_from_ancilla_zero(unitary_sector)
    kraus_full = embed_sector_kraus(kraus_sector, sector)
    assert kraus_completeness_error(kraus_sector) < 1e-12
    full_completeness = kraus_full[0].getH() @ kraus_full[0] + kraus_full[1].getH() @ kraus_full[1]
    assert np.max(np.abs((full_completeness - eye(256, format="csr")).data), initial=0.0) < 1e-12

    vector = np.arange(1, 37, dtype=complex)
    vector /= np.linalg.norm(vector)
    rho_sector = np.outer(vector, vector.conj())
    rho_full = np.zeros((256, 256), dtype=complex)
    rho_full[np.ix_(indices, indices)] = rho_sector
    rho_sector_after = apply_kraus_channel(rho_sector, kraus_sector)
    rho_full_after = apply_kraus_channel(rho_full, kraus_full)
    np.testing.assert_allclose(rho_full_after[np.ix_(indices, indices)], rho_sector_after, atol=1e-12)
    assert np.linalg.norm(rho_full_after) == pytest.approx(np.linalg.norm(rho_sector_after))


def test_stationary_asymptote_projects_amplitude_damping_to_ground():
    jump = np.array([[0, 1], [0, 0]], dtype=complex)
    excited = np.diag([0.0, 1.0]).astype(complex)
    asymptote = stationary_asymptote(excited, [jump])
    np.testing.assert_allclose(asymptote, np.diag([1.0, 0.0]), atol=1e-12)

