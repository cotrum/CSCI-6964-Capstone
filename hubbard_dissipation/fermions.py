"""Fermionic occupation-bit utilities using interleaved spin orbitals.

Orbital ``2 * site`` is spin up and ``2 * site + 1`` is spin down.
Occupation states are non-negative integers, with orbital zero in the
least-significant bit. Operator matrix elements use row=output, column=input.
"""

from __future__ import annotations


def annihilation(state: int, orbital: int) -> tuple[int | None, int]:
    """Apply ``a_orbital``; return the resulting state and fermionic sign."""

    if state < 0 or orbital < 0:
        raise ValueError("State and orbital must be non-negative")
    if not (state >> orbital) & 1:
        return None, 0
    sign = -1 if ((state & ((1 << orbital) - 1)).bit_count() % 2) else 1
    return state ^ (1 << orbital), sign


def creation(state: int, orbital: int) -> tuple[int | None, int]:
    """Apply ``a_orbital†``; return the resulting state and fermionic sign."""

    if state < 0 or orbital < 0:
        raise ValueError("State and orbital must be non-negative")
    if (state >> orbital) & 1:
        return None, 0
    sign = -1 if ((state & ((1 << orbital) - 1)).bit_count() % 2) else 1
    return state | (1 << orbital), sign


def hopping(state: int, destination: int, source: int) -> tuple[int | None, int]:
    """Apply ``a_destination† a_source`` in right-to-left operator order."""

    intermediate, sign_annihilation = annihilation(state, source)
    if intermediate is None:
        return None, 0
    final, sign_creation = creation(intermediate, destination)
    if final is None:
        return None, 0
    return final, sign_annihilation * sign_creation


def particle_counts(state: int, n_sites: int) -> tuple[int, int]:
    """Return ``(N_up, N_down)`` for the interleaved occupation bitstring."""

    if n_sites < 0 or state < 0 or state >= (1 << (2 * n_sites)):
        raise ValueError("State does not fit the requested number of sites")
    n_up = sum((state >> (2 * site)) & 1 for site in range(n_sites))
    n_down = sum((state >> (2 * site + 1)) & 1 for site in range(n_sites))
    return n_up, n_down
