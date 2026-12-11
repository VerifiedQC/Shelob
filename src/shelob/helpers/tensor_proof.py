"""Gold-standard verification: our edited ZX diagram vs the QASM circuit itself.

The pipeline's routine check (``assert_semantically_equivalent``) compares
``full_reduce`` normal forms, falling back to reducing ``a^dagger . b`` to the
identity -- fast, but it trusts pyzx's reducer.
This module does the strongest check available instead: build the circuit's
unitary **gate by gate** straight from the QASM (no ZX rewriting anywhere in
that path), build the matrix of our final diagram, and compare them entrywise up
to a global scalar.  If those agree, the whole chain -- the pyzx reduction,
``flatten_hadamard_edges``, and every ShelobZX edit pass -- provably preserved
the operator for that circuit.

Exponential by nature (a 2^n x 2^n matrix, contracted through the diagram), so
it is opt-in via ``--tensor_proof`` and guarded by hard limits: over them it
RAISES rather than exhausting memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyzx as zx
from pyzx.utils import VertexType

from shelob.translation.qasm_to_zx import load_qasm_circuit

# Limits chosen so the dense matrix stays small (10 qubits -> 1024x1024) and the
# diagram contraction stays tractable. Exceeding either raises TensorProofTooLarge.
MAX_QUBITS = 10
MAX_VERTICES = 200
_ATOL = 1e-8


class TensorProofTooLarge(RuntimeError):
    """The circuit/diagram is beyond the size this exact check can handle."""


class TensorProofFailed(AssertionError):
    """The edited diagram does NOT implement the circuit's unitary."""


def graph_unitary(graph: "zx.BaseGraph") -> np.ndarray:
    """Dense matrix of a ZX diagram (H_BOXes converted out of hypergraph form)."""
    working = graph.copy()
    if any(working.type(v) == VertexType.H_BOX for v in working.vertices()):
        zx.hsimplify.from_hypergraph_form(working)
    return working.to_matrix()


def same_up_to_global_phase(a: np.ndarray, b: np.ndarray) -> tuple[bool, complex]:
    """``(equal, scale)`` where ``b ~= scale * a`` entrywise.

    A global scalar is physically unobservable, and pyzx's own
    ``compare_tensors`` ignores it by default; ``scale`` is returned so callers
    can report it (our edit passes hold it at exactly 1, ``full_reduce`` does not).
    The check is exact, entrywise at ``_ATOL``.
    """
    if a.shape != b.shape:
        return False, 0j
    index = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    if abs(a[index]) < _ATOL:
        return bool(np.allclose(b, 0, atol=_ATOL)), 0j
    scale = b[index] / a[index]
    if scale == 0:
        # b vanishes where a is largest: not a multiple of a (a zero map is no unitary)
        return False, scale
    # entrywise, with b brought back to a's scale: an absolute tolerance on ``a * scale``
    # would accept any b once the scale is small enough
    return bool(np.allclose(a, b / scale, atol=_ATOL * max(1.0, abs(a[index])))), scale


def prove_tensor_equivalence(
    qasm_path: Path,
    graph: "zx.BaseGraph",
    *,
    max_qubits: int = MAX_QUBITS,
    max_vertices: int = MAX_VERTICES,
) -> dict:
    """Prove ``graph`` implements ``qasm_path``'s unitary; raise if it does not.

    Returns a summary dict on success.  Raises :class:`TensorProofTooLarge` when
    the circuit or diagram exceeds the limits (never silently skips), and
    :class:`TensorProofFailed` when the operators genuinely differ.
    """
    circuit = load_qasm_circuit(qasm_path)
    if circuit.qubits > max_qubits:
        raise TensorProofTooLarge(
            f"--tensor_proof: {qasm_path.name} has {circuit.qubits} qubits "
            f"(limit {max_qubits}); a 2^{circuit.qubits} matrix is impractical. "
            f"Raise helpers.tensor_proof.MAX_QUBITS only if you have the memory."
        )
    if graph.num_vertices() > max_vertices:
        raise TensorProofTooLarge(
            f"--tensor_proof: edited diagram has {graph.num_vertices()} vertices "
            f"(limit {max_vertices}); contracting it would exhaust memory. "
            f"Raise helpers.tensor_proof.MAX_VERTICES at your own risk."
        )

    circuit_matrix = circuit.to_matrix()  # gate by gate -- no ZX rewriting
    diagram_matrix = graph_unitary(graph)
    equal, scale = same_up_to_global_phase(circuit_matrix, diagram_matrix)
    if not equal:
        raise TensorProofFailed(
            f"{qasm_path.name}: the edited ZX diagram does NOT implement the "
            f"circuit's unitary (circuit {circuit_matrix.shape} from "
            f"{len(circuit.gates)} gates vs diagram {diagram_matrix.shape} from "
            f"{graph.num_vertices()} vertices)"
        )
    return {
        "circuit": qasm_path.name,
        "qubits": circuit.qubits,
        "gates": len(circuit.gates),
        "vertices": graph.num_vertices(),
        "dimension": circuit_matrix.shape[0],
        "global_scale": abs(scale),
    }


def format_proof(summary: dict) -> str:
    """One line of proof, plus its exact scope (wire pruning always runs).

    The proof runs on the un-pruned edited model (see run_depth_pipeline), but
    the IR that gets routed is built from the PRUNED model, so the proven
    object and the routed object differ by exactly the pruned wires. Saying so
    on every proof line keeps the claim honest; hiding it would let the line
    read as a proof of the routed schedule, which it is not.
    """
    line = (
        f"TENSOR PROOF: {summary['circuit']} -- {summary['gates']} gates on "
        f"{summary['qubits']} qubits == our {summary['vertices']}-vertex diagram "
        f"({summary['dimension']}x{summary['dimension']} unitary, "
        f"global scale {summary['global_scale']:.6f})"
    )
    line += (
        "\n  proven on the UN-PRUNED edited model, before remove_zero_node_wires;"
        "\n  the routed IR is the pruned model -- pruned wires are not covered"
        " by this proof."
    )
    return line
