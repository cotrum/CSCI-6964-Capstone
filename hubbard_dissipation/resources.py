"""Circuit transpilation and resource metrics, including active-qubit counts."""

from __future__ import annotations

from typing import Any


def transpile_circuit(
    circuit: Any,
    *,
    basis_gates: list[str] | None = None,
    backend: Any | None = None,
    optimization_level: int = 3,
    seed_transpiler: int = 42,
    initial_layout: list[int] | None = None,
    approximation_degree: float | None = 1.0,
):
    """Transpile with a basis/backend target and optional approximation dial."""

    from qiskit import transpile

    if (basis_gates is None) == (backend is None):
        raise ValueError("Specify exactly one of basis_gates or backend")
    return transpile(
        circuit,
        basis_gates=basis_gates,
        backend=backend,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        initial_layout=initial_layout,
        approximation_degree=approximation_degree,
    )


def circuit_resource_metrics(circuit: Any) -> dict[str, Any]:
    """Count operations and wires used by non-barrier instructions.

    For backend-transpiled circuits, active physical qubits are counted from
    the physical wire indices carrying actual instructions, not circuit width.
    """

    operation_counts: dict[str, int] = {}
    active_qubits: set[int] = set()
    for instruction in circuit.data:
        if instruction.operation.name == "barrier":
            continue
        name = instruction.operation.name
        operation_counts[name] = operation_counts.get(name, 0) + 1
        active_qubits.update(circuit.find_bit(qubit).index for qubit in instruction.qubits)

    return {
        "depth": circuit.depth(),
        "total_gates": sum(operation_counts.values()),
        "cz": operation_counts.get("cz", 0),
        "cx": operation_counts.get("cx", 0),
        "swap": operation_counts.get("swap", 0),
        "active_qubits": len(active_qubits),
        "width": circuit.num_qubits,
        "operation_counts": operation_counts,
    }
