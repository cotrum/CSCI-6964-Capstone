"""Exact sector references and the small-system collision model."""
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.linalg import expm
from scipy.special import erf

U = 4.0


def sector(sites):
    """Spin-blocked modes. Increasing site tuples match the original notebooks."""
    if sites < 2 or sites % 2:
        raise ValueError("Half filling here requires an even number of sites.")
    masks = [sum(1 << i for i in occupied) for occupied in combinations(range(sites), sites // 2)]
    index = {mask: i for i, mask in enumerate(masks)}
    rows, cols = [], []
    for j, mask in enumerate(masks):
        for i in range(sites - 1):
            if ((mask >> i) ^ (mask >> (i + 1))) & 1:
                rows.append(index[mask ^ (3 << i)])
                cols.append(j)
    hop = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(masks),) * 2)
    unit = sparse.eye(len(masks), format="csr")
    m = np.asarray(masks, dtype=np.uint64)
    doublons = np.bitwise_count(m[:, None] & m).ravel()
    H = -sparse.kron(hop, unit) - sparse.kron(unit, hop) + sparse.diags(U * doublons)
    left = sparse.diags(m & 1, dtype=float)
    densities = [sparse.kron(left, unit), sparse.kron(unit, left)]
    even = sum(1 << i for i in range(0, sites, 2))
    odd = (1 << sites) - 1 - even
    neel = index[even] * len(m) + index[odd]
    return H.tocsr(), densities, neel, m


def filtered_jump(energies, vectors, A, response=None):
    gaps = energies[:, None] - energies[None, :]
    weights = (gaps < -1e-10) if response is None else response(gaps)
    return vectors @ (weights * (vectors.conj().T @ A @ vectors)) @ vectors.conj().T


def first_bond(masks):
    """Spin-summed Hermitian hopping on sites 1 and 2 in the sector basis."""
    unequal = ((masks & 3) == 1) | ((masks & 3) == 2)
    hop = ((masks[:, None] ^ masks) == 3) & unequal
    identity = np.eye(len(masks))
    return np.kron(hop, identity) + np.kron(identity, hop)


def paper_filter(gaps, bandwidth, gap):
    """Ding, Chen & Lin Eq. (21), with their numerical parameter convention."""
    return (erf((gaps + 2.5 * bandwidth) / (0.5 * bandwidth))
            - erf((gaps + gap) / gap)) / 2


def collision(jumps, step):
    d = jumps[0].shape[0]
    bath_dim = 1 << len(jumps)
    generator = np.zeros((d * bath_dim, d * bath_dim), dtype=complex)
    for a, K in enumerate(jumps):
        for b in range(bath_dim):
            if b & (1 << a):
                continue
            out = b | (1 << a)
            generator[out*d:(out+1)*d, b*d:(b+1)*d] += K
    return expm(-1j * np.sqrt(step) * (generator + generator.conj().T))


def small_model(sites, width, step):
    H, densities, neel, _ = sector(sites)
    H = H.toarray()
    energies, V = np.linalg.eigh(H)
    jumps = [filtered_jump(energies, V, A.toarray()) for A in densities]
    collisions = [collision(jumps[i:i+width], step) for i in range(0, len(jumps), width)]
    return H, energies, V, jumps, neel, collisions, expm(-1j * step * H)


def trajectory(initial, matrices, coherent, rounds):
    d = coherent.shape[0]
    rho = np.zeros((d, d), dtype=complex)
    if np.isscalar(initial):
        rho[initial, initial] = 1
    else:
        rho = np.outer(initial, np.asarray(initial).conj())
    channels = [W[:, :d].reshape(-1, d, d) for W in matrices]
    for blocks in channels:
        np.testing.assert_allclose(sum(B.conj().T @ B for B in blocks), np.eye(d), atol=1e-11)
    states = [rho]
    for _ in range(rounds):
        for blocks in channels:
            rho = sum(B @ rho @ B.conj().T for B in blocks)
        rho = coherent @ rho @ coherent.conj().T
        states.append(rho)
    return np.asarray(states)


def filter_quadrature(bandwidth, gap, M, dt):
    """Time nodes and complex trapezoid weights for Ding et al. Eq. (22)."""
    a, da = 2.5*bandwidth, .5*bandwidth
    b = db = gap
    s = dt * np.arange(-M, M+1)
    weight = np.full(len(s), (a-b)/(2*np.pi), dtype=complex)
    x = s[s != 0]
    weight[s != 0] = (np.exp(-(da*x/2)**2+1j*a*x) - np.exp(-(db*x/2)**2+1j*b*x))/(2j*np.pi*x)
    weight *= dt
    weight[[0, -1]] *= .5
    return s, weight


def quadrature_weights(M=4):
    """Capstone circuit grid, frozen at the centered four-site sector values."""
    H, *_ = sector(4)
    E = np.linalg.eigvalsh(H.toarray())
    bandwidth = max(abs(E-U))
    dt = np.pi/(5*bandwidth)
    _, weight = filter_quadrature(bandwidth, E[1]-E[0], M, dt)
    return dt, weight
