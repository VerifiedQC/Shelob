"""Pauli-flow ordering for magic-state injections (``--pauli-flow focused|nonfocused``).

A T gate is one measurement against a magic state. Its outcome-dependent Pauli
byproduct shifts the angle of any later measurement it touches, so those
measurements must wait for it. The pipeline does not model the corrections
themselves; this module computes the order the measurements owe each other.

Takes the pre-flatten graph-like diagram and knows nothing about :class:`ShelobZX`,
so it is testable on its own; ``walk_layering`` maps the vertices onto scheduled ops.

Traps:

1. ``pauli=True`` is mandatory. Plain ``gflow`` returns ``None`` on any diagram that
   keeps a phase gadget (``--zx-simp full`` does; the ``teleport`` default usually
   does not, so dropping it would silently change the flow only on some circuits).
   ``tests/test_pauli_flow.py`` pins this under ``--zx-simp full``.
2. ``reverse`` swaps the roles of inputs and outputs. It is pinned ``False`` and
   recorded in the IR.
3. A dependency has two halves: measuring ``v`` applies X on ``g(v)`` and Z on
   ``Odd(g(v))``. Both shift later angles, so both are edges.
4. The relation is direct, not transitive: a corrected angle depends on raw earlier
   outcomes. The full relation is cyclic on reduced diagrams, so its closure is not
   an order at all.
5. Sources are unrestricted; only the target must be non-Clifford. A byproduct from a
   Clifford-measured vertex still shifts a later angle (the strict MBQC reading).

The order is a choice, not a property of the diagram: gflow is not unique.
``focused`` grows each correction set until its odd neighbourhood is self-contained;
``nonfocused`` keeps small sets. Both are valid, but they give different, generally
non-nested orders, and a schedule ordered for one is wrong under a control layer that
applies the other's corrections. The layer function does not reliably tell them apart,
so the variant is recorded with a digest of the EDGE SET wherever the order is used.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import pyzx as zx
# pyzx.gflow.gflow, bit-identical but ~O(n^3) instead of ~O(n^5) (shelob.flow.fast_gflow);
# SHELOB_GFLOW=pyzx switches back to pyzx's own implementation.
from shelob.flow.fast_gflow import CLIFFORD_PHASES, gflow, gflow_with_odd, odd_neighbourhood
from pyzx.utils import vertex_is_zx

#: The two orders a caller may ask for.  ``None`` means the feature is off.
PHASE_FLOW_VARIANTS = ("focused", "nonfocused")


class PauliFlowError(RuntimeError):
    """The diagram admits no usable order, or breaks a property this module relies on."""


def is_non_clifford(phase: Any) -> bool:
    """True when ``phase`` needs a magic state and a byproduct would change its angle.

    Under the walk ``--no-arbitrary-rotations`` is refused, so this set includes
    ARBITRARY-ANGLE rotations, not just T.

    REFUSES an unreadable phase rather than guessing.  This function is the PRODUCER --
    its answer shapes the schedule -- so a wrong guess here is not caught downstream:
    returning False says "no injection at this vertex", the scheduler then emits an
    order that silently omits it, and the omission looks exactly like a vertex that
    needed no ordering.  Returning True instead would over-constrain and cost timesteps
    for a phase nobody can read.  Neither is honest, so this raises.

    (``postprocess.flow_order``, the independent CHECKER, treats an unreadable phase as
    NON-Clifford -- correct for a checker, whose failure mode must be a false alarm.  A
    producer that fails open and a checker that fails closed would disagree precisely on
    the vertices nobody can read, which is the worst place to disagree.)

    The benchmark corpora contain no unreadable phase; the exposure is symbolic angles
    (pyzx ``Poly``) or a missing record field.
    """
    try:
        return (Fraction(phase) % 2) not in CLIFFORD_PHASES
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise PauliFlowError(
            f"phase {phase!r} cannot be read as a multiple of pi, so whether this vertex "
            f"needs a magic state is unknown; refusing rather than scheduling an order "
            f"that silently omits it"
        ) from exc



def phase_dependencies(graph_like: Any, *, focus: bool) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """``u``'s measurement must be STRICTLY later than ``v``'s, GROUPED BY PRODUCER:
    ``((v, (u, ...)), ...)`` sorted by ``v``, each run ascending -- the sorted ``(v, u)``
    pairs, without a tuple per pair (see :mod:`shelob.shelob_zx.flow_record`).

    ``graph_like`` is the PRE-FLATTEN graph, so these are pre-flatten vertex ids --
    ``flatten_hadamard_edges`` preserves every one of them (it only recolours spiders and
    ADDS H_BOX nodes), which is what lets the caller join them to scheduled objects.

    Raises :class:`PauliFlowError` rather than returning a partial order, because a
    silently-empty order reads downstream as "nothing to enforce".
    """
    result = gflow_with_odd(graph_like, pauli=True, focus=focus, reverse=False)
    if result is None:
        raise PauliFlowError(
            "no Pauli flow: this diagram admits no deterministic measurement order, so "
            "no ordering claim can be made about it (pauli=True is already set, so this "
            "is not the gadget case -- do not 'fix' it by changing the gflow arguments)"
        )
    layer, corrections, odd = result

    boundary = set(graph_like.inputs()) | set(graph_like.outputs())
    targets = {
        v for v in graph_like.vertices()
        if v not in boundary and is_non_clifford(graph_like.phase(v))
    }
    if odd is not None:
        # the solver's odd neighbourhoods cover the ZX vertices only; every target is one
        # on a graph-like diagram, and a target that is not falls back to counting
        ty = graph_like.types()
        if not all(vertex_is_zx(ty[v]) for v in targets):
            odd = None

    # Built already sorted -- by v, then u -- instead of as one set sorted at the end:
    # a long Clifford+T circuit has ~10^7 of these pairs (hhl_indep_8: 12.7M), and the
    # global sort, the per-edge forward check and the walk of each correction set for
    # its odd neighbourhood were most of --pauli-flow's time.  Same pairs, same order.
    grouped: list[tuple[int, tuple[int, ...]]] = []
    for v in sorted((v for v in corrections if v not in boundary), key=int):
        correction = corrections[v]
        odd_v = odd[v] if odd is not None else odd_neighbourhood(graph_like, correction)
        # Trap 3: X on g(v), Z on Odd(g(v)).  Trap 5: v itself is unrestricted.
        touched = (set(correction) | odd_v) & targets
        touched.discard(v)
        if not touched:
            continue
        _assert_forward_from(v, touched, layer)
        grouped.append((int(v), tuple(sorted(int(u) for u in touched))))
    return tuple(grouped)


def _assert_forward_from(v: Any, touched: set, layer: dict) -> None:
    """:func:`_assert_forward` for the edges out of one ``v``: one comparison against the
    lowest target layer instead of one per edge."""
    lv = layer.get(v)
    try:
        low = min(layer[u] for u in touched)
    except KeyError:
        low = None
    if lv is None or low is None:
        missing = v if lv is None else next(u for u in touched if u not in layer)
        raise PauliFlowError(
            f"dependency {v} -> {missing} touches a vertex with no gflow layer; the flow "
            "does not cover the diagram it was computed on"
        )
    if low <= lv:
        u = next(u for u in touched if layer[u] <= lv)
        raise PauliFlowError(
            f"dependency {v} -> {u} is not forward in the gflow layering "
            f"(layer {lv} -> {layer[u]}); measurement order is ASCENDING layer, "
            "so this order is not the one the flow licenses"
        )


def _phase_dependencies_reference(graph_like: Any, *, focus: bool) -> tuple[tuple[int, int], ...]:
    """The original :func:`phase_dependencies` (counted odd neighbourhoods, one set
    sorted at the end), kept for the equivalence test."""
    result = gflow(graph_like, pauli=True, focus=focus, reverse=False)
    if result is None:
        raise PauliFlowError("no Pauli flow")
    layer, corrections = result
    boundary = set(graph_like.inputs()) | set(graph_like.outputs())
    targets = {
        v for v in graph_like.vertices()
        if v not in boundary and is_non_clifford(graph_like.phase(v))
    }
    edges: set[tuple[int, int]] = set()
    for v, correction in corrections.items():
        if v in boundary:
            continue
        touched = (set(correction) | odd_neighbourhood(graph_like, correction)) & targets
        for u in touched - {v}:
            edges.add((int(v), int(u)))
    _assert_forward(edges, layer)
    return tuple(sorted(edges))


def _assert_forward(edges: set[tuple[int, int]], layer: dict) -> None:
    """Every dependency must point to a STRICTLY higher gflow layer.

    pyzx returns ``{v: k - i - 1}``, inverting its internal layer, so measurement order is
    ASCENDING -- anything written against the usual "measure in decreasing layer"
    convention is backwards.  A violation means that assumption has broken, and the order
    must not be used.
    """
    for v, u in edges:
        if v not in layer or u not in layer:
            raise PauliFlowError(
                f"dependency {v} -> {u} touches a vertex with no gflow layer; the flow "
                "does not cover the diagram it was computed on"
            )
        if layer[u] <= layer[v]:
            raise PauliFlowError(
                f"dependency {v} -> {u} is not forward in the gflow layering "
                f"(layer {layer[v]} -> {layer[u]}); measurement order is ASCENDING layer, "
                "so this order is not the one the flow licenses"
            )


def variant_args(variant: str) -> dict[str, Any]:
    """The exact gflow arguments a variant names, for recording alongside the order.

    Recorded so a reader of an artifact can reproduce the call, and so a future pyzx
    default change is visible rather than silent.
    """
    if variant not in PHASE_FLOW_VARIANTS:
        raise ValueError(
            f"phase flow variant must be one of {PHASE_FLOW_VARIANTS}, got {variant!r}"
        )
    return {"pauli": True, "focus": variant == "focused", "reverse": False}


def dependencies_for(graph_like: Any, variant: str) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """``phase_dependencies`` by variant name, with the name validated."""
    return phase_dependencies(graph_like, focus=variant_args(variant)["focus"])


def pyzx_version() -> str:
    """Stamped beside a recorded order: routes differ between pyzx versions."""
    return str(getattr(zx, "__version__", "unknown"))
