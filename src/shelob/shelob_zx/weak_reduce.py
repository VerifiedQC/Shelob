"""Weak reduction: full T-count reduction without the long gadget arms.

``full_reduce`` is greedy and has no spatial cost model, so it optimises vertex
count and T-count while freely destroying circuit locality.  Its ``lcomp`` and
``pivot`` rules complement whole neighbourhoods, and -- more importantly on
circuit-derived graphs -- its fusion merges spiders whose neighbours sit far
apart in circuit time.  A merged spider carries ``N(v) u N(w)``, so fusing a
spider whose neighbours are at layer 10 with one whose neighbours are at layer
90 creates an 80-layer arm, and every phase gadget hanging off it inherits that
span.  Long arms become long-lived ancilla wires, and peak concurrent ancillae
are what set the chip size.

Weak reduction splits the two jobs ``full_reduce`` conflates:

* ``teleport_reduce`` (pyzx) captures **100% of full_reduce's T-count
  reduction** while leaving the graph structurally identical -- it runs
  ``full_reduce`` internally purely to discover where phases can move, then
  applies only the phase relocations.  Magic-state count is therefore exactly
  ``full_reduce``'s.
* :func:`capped_spider_simp` then recovers the spider-count reduction, refusing
  any fusion whose merged neighbourhood would span more than ``cap`` layers.

The gadget-forming passes (``pivot_gadget_simp``, ``gadget_simp``) never run, so
the result carries no phase gadgets of its own: the walk absorbs a one-qubit
rotation into a phase measurement on that qubit's patch, and
``split_phase_gadget_spines`` builds any multi-contact gadget.

``--zx-simp teleport`` (the default) is this front end with an infinite cap.

**Verification.**  ``pyzx_bridge.assert_semantically_equivalent`` compares
``full_reduce`` normal forms (with an adjoint-composition fallback), and
``full_reduce`` is not confluent, so it can reject correct weakly-reduced output.
``run_depth_pipeline`` therefore refuses ``--zx-simp weak`` with that check; use
``--no-verify --tensor_proof`` (``helpers.tensor_proof``).
"""

from __future__ import annotations

import pyzx as zx
from pyzx.rewrite_rules import check_fuse, unsafe_fuse
from pyzx.simplify import id_simp, to_gh
from pyzx.utils import VertexType

#: Default layer span a fusion may create.  Measured flat over caps 2..25 on
#: qft_indep_16 (routed spacetime 20592 / 20449 / 20449), so this needs no
#: per-circuit tuning.
DEFAULT_FUSE_CAP = 10


# --------------------------------------------------------------------------
# Front end: teleport_reduce + layer-capped fusion
# --------------------------------------------------------------------------


def _span(graph, vertices) -> float:
    if not vertices:
        return 0.0
    # circuit time: pyzx ``row`` IS gate time on a circuit graph, and survives
    # fusion/lcomp/pivot for every surviving vertex
    rows = [float(graph.row(v)) for v in vertices]
    return max(rows) - min(rows)


def fuse_arm(graph, v, w) -> float:
    """Layer span of the neighbourhood the spider merged from ``v``/``w`` carries.

    Boundaries are excluded: they carry no layer of their own, and an output
    parked at the far edge of the diagram would veto every fusion on its wire.
    """
    neighbours = [
        n
        for n in list(graph.neighbors(v)) + list(graph.neighbors(w))
        if n not in (v, w) and graph.type(n) != VertexType.BOUNDARY
    ]
    return _span(graph, neighbours)


def capped_spider_simp(graph, cap: float, blocked: dict | None = None) -> bool:
    """``spider_simp``, refusing any fusion with a merged arm longer than ``cap``.

    Every fusion that DOES fire is pyzx's own ``unsafe_fuse``, so the rewrite is
    exact regardless of the cap -- the cap can only stop work early, never
    corrupt.  Termination is likewise free: each fusion removes a vertex.
    """
    applied = False
    while True:
        fired = 0
        for v in list(graph.vertices()):
            if v not in graph.vertices():
                continue
            for w in list(graph.neighbors(v)):
                if v == w or v not in graph.vertices() or w not in graph.vertices():
                    continue
                if not check_fuse(graph, v, w):
                    continue
                if fuse_arm(graph, v, w) > cap:
                    if blocked is not None:
                        blocked["fuse"] = blocked.get("fuse", 0) + 1
                    continue
                unsafe_fuse(graph, v, w)
                fired += 1
                applied = True
                break  # v may be gone; restart its scan
        if fired == 0:
            return applied


def weak_reduce(graph, cap: float = DEFAULT_FUSE_CAP) -> dict:
    """``teleport_reduce`` then layer-capped fusion.  Returns a small report.

    ``graph`` is NOT modified; ``teleport_reduce`` returns its own graph, which
    is what this reduces and what the caller must use.  The report carries the
    reduced graph under ``"graph"``.
    """
    reduced = zx.simplify.teleport_reduce(graph)
    blocked: dict = {"fuse": 0}
    to_gh(reduced)
    while True:
        fused = capped_spider_simp(reduced, cap, blocked)
        removed = id_simp(reduced)
        if not (fused or removed):
            break
    return {
        "graph": reduced,
        "cap": cap,
        "fusions_blocked": blocked["fuse"],
        "vertices": reduced.num_vertices(),
        "edges": reduced.num_edges(),
    }
