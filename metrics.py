"""Circuit-level reliability estimate for the symmetric CX hardware model."""

from math import prod


def estimated_success(native, errors):
    """Multiply one survival factor per native CX, including those from SWAPs."""
    factors = []
    for instruction in native.data:
        if len(instruction.qubits) < 2 or instruction.operation.name == "barrier":
            continue
        if instruction.operation.name != "cx":
            raise ValueError("Decompose the circuit to the CX basis before scoring.")
        a, b = (native.find_bit(bit).index for bit in instruction.qubits)
        edge = tuple(sorted((a, b)))
        if edge not in errors:
            raise ValueError(f"No symmetric CX calibration for edge {edge}.")
        error = errors[edge]
        if not 0 <= error <= 1:
            raise ValueError(f"Invalid CX error {error} for edge {edge}.")
        factors.append(1 - error)
    return prod(factors, start=1.0)
