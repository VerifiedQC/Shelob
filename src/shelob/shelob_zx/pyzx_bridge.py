"""Lossless conversion between a ``pyzx`` graph and :class:`ShelobZX`.

Kept separate from :mod:`shelob_zx.graph` so the core model never imports
``pyzx``.  The round-trip ``pyzx -> ShelobZX -> pyzx`` is bit-exact: vertex ids
are preserved via ``add_vertex_indexed`` (which also keeps ``vdata`` pointers
such as ``source_vertex`` valid), and type / qubit / row / phase / ground /
vdata / edges / inputs / outputs / scalar are all carried across.
:func:`assert_pyzx_equivalent` verifies that exhaustively and raises loudly on
the first divergence rather than papering over a lost field.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

import pyzx as zx
from shelob.helpers import pyzx_simp_patch as _pyzx_simp_patch  # noqa: F401 (per-round simp clean-up)
from pyzx.graph.scalar import Scalar
from pyzx.utils import EdgeType, VertexType

from shelob.shelob_zx.graph import EdgeKind, NodeType, ShelobZX
from shelob.shelob_zx.roles import assign_roles


def from_pyzx(graph: "zx.BaseGraph") -> ShelobZX:
    """Import a ``pyzx`` graph into a fresh :class:`ShelobZX` (topology + wires)."""
    model = ShelobZX()
    for vertex in graph.vertices():
        raw_type = int(graph.type(vertex))
        try:
            node_type = NodeType(raw_type)
        except ValueError as exc:
            raise ValueError(
                f"vertex {vertex}: pyzx VertexType {raw_type} has no ShelobZX mapping"
            ) from exc
        if node_type in (NodeType.W_INPUT, NodeType.W_OUTPUT):
            # A W pair is ONE generator (the W state |100>+|010>+|001>), split across
            # two vertices only because it is asymmetric -- exactly one distinguished
            # input leg -- and a graph vertex cannot mark one of its edges as special.
            # Nothing downstream reasons about that: the classifier assigns no role,
            # the router realises only spider-spider edges and H_BOX bridges, and
            # to_layered_ir would drop the pair SILENTLY. The equivalence proof runs on
            # the model, where the W node still exists, so it would not catch the drop.
            # Refuse at the door instead. (Our QASM -> to_graph -> pyzx reduction front end
            # emits none; this fires only for a ZXW-calculus source.)
            raise ValueError(
                f"vertex {vertex}: W nodes are not supported. A "
                f"{node_type.name} is half of one W generator joined by a W_IO edge; "
                f"Shelob has no lattice-surgery realization for it, and the IR would "
                f"drop the pair silently. Supply a diagram without W generators."
            )
        vdata = {key: graph.vdata(vertex, key) for key in graph.vdata_keys(vertex)}
        model.ingest_node(
            int(vertex),
            node_type,
            phase=graph.phase(vertex),
            ground=bool(graph.is_ground(vertex)),
            vdata=vdata,
            qubit=graph.qubit(vertex),
            row=graph.row(vertex),
        )
    for edge in graph.edges():
        s, t = graph.edge_st(edge)
        raw_kind = int(graph.edge_type(edge))
        try:
            kind = EdgeKind(raw_kind)
        except ValueError as exc:
            raise ValueError(
                f"edge {(s, t)}: pyzx EdgeType {raw_kind} has no ShelobZX mapping"
            ) from exc
        if kind == EdgeKind.W_IO:
            # Structural glue binding the two halves of one W generator, NOT a wire:
            # it carries no state, so it has no merge to route. Unreachable while the
            # W vertex guard above stands; kept so the pair is refused even if a future
            # ingest path admits the vertices.
            raise ValueError(
                f"edge {(s, t)}: W_IO edges are not supported -- this is the internal "
                f"link of one W generator, not a routable wire"
            )
        model.ingest_edge(int(s), int(t), kind)
    model.set_inputs(int(v) for v in graph.inputs())
    model.set_outputs(int(v) for v in graph.outputs())
    model.set_grounds(int(v) for v in graph.grounds())
    model.set_scalar_blob(graph.scalar.to_json())
    assign_roles(model)  # classify (placement-based) and store each spider's role
    model.rebuild_wires()  # the single derivation: data by track, infra by component
    model.assert_invariants()
    return model


def to_pyzx(model: ShelobZX) -> "zx.BaseGraph":
    """Rebuild a ``pyzx`` graph from a :class:`ShelobZX`, preserving vertex ids."""
    graph = zx.Graph()
    for node_id in model.node_ids():
        node = model.node(node_id)
        graph.add_vertex_indexed(node_id)
        graph.set_type(node_id, VertexType(int(node.type)))
        qubit, row = model.placement(node_id)
        graph.set_qubit(node_id, qubit)
        graph.set_row(node_id, row)
        graph.set_phase(node_id, node.phase)
        if node.ground:
            graph.set_ground(node_id, True)
        for key, value in node.vdata.items():
            graph.set_vdata(node_id, key, value)
    for (u, v), kind in model.edge_items():
        graph.add_edge((u, v), EdgeType(int(kind)))
    graph.set_inputs(tuple(model.inputs()))
    graph.set_outputs(tuple(model.outputs()))
    graph.scalar = Scalar.from_json(model.scalar_blob())
    return graph



def assert_pyzx_equivalent(a: "zx.BaseGraph", b: "zx.BaseGraph") -> None:
    """Raise ``ValueError`` on the first difference between two pyzx graphs."""
    va, vb = set(a.vertices()), set(b.vertices())
    if va != vb:
        raise ValueError(
            f"vertex sets differ: only-in-a={sorted(va - vb)} only-in-b={sorted(vb - va)}"
        )
    for v in sorted(va):
        if int(a.type(v)) != int(b.type(v)):
            raise ValueError(f"vertex {v}: type {int(a.type(v))} != {int(b.type(v))}")
        if a.qubit(v) != b.qubit(v):
            raise ValueError(f"vertex {v}: qubit {a.qubit(v)!r} != {b.qubit(v)!r}")
        if a.row(v) != b.row(v):
            raise ValueError(f"vertex {v}: row {a.row(v)!r} != {b.row(v)!r}")
        if Fraction(a.phase(v)) != Fraction(b.phase(v)):
            raise ValueError(f"vertex {v}: phase {a.phase(v)!r} != {b.phase(v)!r}")
        if bool(a.is_ground(v)) != bool(b.is_ground(v)):
            raise ValueError(f"vertex {v}: ground flag differs")
        vda = {k: a.vdata(v, k) for k in a.vdata_keys(v)}
        vdb = {k: b.vdata(v, k) for k in b.vdata_keys(v)}
        if vda != vdb:
            raise ValueError(f"vertex {v}: vdata {vda!r} != {vdb!r}")
    ea = {(tuple(sorted(a.edge_st(e))), int(a.edge_type(e))) for e in a.edges()}
    eb = {(tuple(sorted(b.edge_st(e))), int(b.edge_type(e))) for e in b.edges()}
    if ea != eb:
        raise ValueError(
            f"edges differ: only-in-a={sorted(ea - eb)} only-in-b={sorted(eb - ea)}"
        )
    if tuple(a.inputs()) != tuple(b.inputs()):
        raise ValueError(f"inputs differ: {tuple(a.inputs())} != {tuple(b.inputs())}")
    if tuple(a.outputs()) != tuple(b.outputs()):
        raise ValueError(f"outputs differ: {tuple(a.outputs())} != {tuple(b.outputs())}")
    if set(a.grounds()) != set(b.grounds()):
        raise ValueError(f"grounds differ: {set(a.grounds())} != {set(b.grounds())}")
    if a.scalar.to_dict() != b.scalar.to_dict():
        raise ValueError(f"scalar differs: {a.scalar.to_dict()} != {b.scalar.to_dict()}")


def reduce_to_normal_form(graph: "zx.BaseGraph") -> "zx.BaseGraph":
    """A copy reduced to pyzx ``full_reduce`` normal form.

    ``full_reduce`` rejects the explicit H-boxes that ``flatten_hadamard_edges``
    leaves in our graphs, so we first convert back out of hypergraph (ZH) form.
    Semantics-preserving edits (e.g. split-out-phases) reduce to the *same*
    normal form as the graph they came from.
    """
    reduced = graph.copy()
    zx.hsimplify.from_hypergraph_form(reduced)
    zx.full_reduce(reduced)
    return reduced


def _boundary_labels(graph: "zx.BaseGraph") -> dict[int, tuple[str, int]]:
    """``vertex -> ("in", i)`` / ``("out", j)``: each boundary's position in the register."""
    labels: dict[int, tuple[str, int]] = {}
    for side, bounds in (("in", graph.inputs()), ("out", graph.outputs())):
        for index, v in enumerate(bounds):
            labels[v] = (side, index)
    return labels


def _normal_form_fingerprint(graph: "zx.BaseGraph") -> tuple:
    """Relabel-invariant structural signature of a (reduced) graph.

    Vertex ``(type, phase)`` multiset, edge multiset over endpoint signatures,
    and a one-hop neighbourhood signature per vertex. Independent of vertex ids,
    so a benign relabel by ``full_reduce`` compares equal while any real change
    to types / phases / connectivity does not.  Each boundary carries its register
    position, so a permuted wire or a gate moved to another qubit changes it.

    A CHEAP FILTER ONLY: equal fingerprints do not prove the graphs isomorphic, so
    :func:`assert_semantically_equivalent` never passes on a fingerprint alone.
    """
    labels = _boundary_labels(graph)

    def sig(v: int) -> tuple:
        return int(graph.type(v)), str(Fraction(graph.phase(v))), labels.get(v, ("", -1))

    vertices = Counter(sig(v) for v in graph.vertices())
    edges = Counter(
        (tuple(sorted((sig(a), sig(b)))), int(graph.edge_type(graph.edge(a, b))))
        for a, b in graph.edges()
    )
    neighbourhoods = Counter(
        (sig(v), tuple(sorted(sig(n) for n in graph.neighbors(v))))
        for v in graph.vertices()
    )
    return (
        graph.num_vertices(),
        graph.num_edges(),
        tuple(sorted(vertices.items())),
        tuple(sorted(edges.items())),
        tuple(sorted(neighbourhoods.items())),
    )


def _labelled_isomorphism_proves_equal(a: "zx.BaseGraph", b: "zx.BaseGraph") -> tuple[bool, str]:
    """Decide ``a`` proportional to ``b`` by an explicit isomorphism that fixes the register.

    Two ZX diagrams related by a bijection of vertices that keeps every type, phase and
    edge type, and sends input ``i`` to input ``i`` and output ``j`` to output ``j``,
    denote the same linear map up to their scalars; both scalars nonzero then gives
    ``a = c * b`` with ``c != 0``.  The bijection is found by colour refinement seeded
    with ``(type, phase)`` and the register positions, run on both graphs with one
    shared palette, and accepted only when every colour class is a single vertex in
    each graph; every edge is then checked under it.  Sound in one direction only: a
    True is a proof, a False is "not established" (symmetric diagrams can leave a class
    of size > 1) and the caller must not pass.
    """
    if a.num_vertices() != b.num_vertices() or a.num_edges() != b.num_edges():
        return False, f"sizes differ (a: {a.num_vertices()}v/{a.num_edges()}e, b: {b.num_vertices()}v/{b.num_edges()}e)"
    if len(a.inputs()) != len(b.inputs()) or len(a.outputs()) != len(b.outputs()):
        return False, "register sizes differ"
    if a.scalar.is_zero or b.scalar.is_zero:
        return False, "a scalar is zero"
    graphs = (a, b)
    labels = tuple(_boundary_labels(g) for g in graphs)
    palette: dict[tuple, int] = {}

    def paint(key: tuple) -> int:
        return palette.setdefault(key, len(palette))

    colour = [
        {v: paint((int(g.type(v)), str(Fraction(g.phase(v))), lab.get(v, ("", -1)))) for v in g.vertices()}
        for g, lab in zip(graphs, labels)
    ]
    classes = len(set(colour[0].values()) | set(colour[1].values()))
    while True:
        palette = {}
        refined = [
            {
                v: paint((col[v], tuple(sorted((col[n], int(g.edge_type(g.edge(v, n)))) for n in g.neighbors(v)))))
                for v in g.vertices()
            }
            for g, col in zip(graphs, colour)
        ]
        count = len(set(refined[0].values()) | set(refined[1].values()))
        colour = refined
        if count == classes:
            break
        classes = count
    if Counter(colour[0].values()) != Counter(colour[1].values()):
        return False, "colour refinement separates the two graphs"
    by_colour_b = {c: v for v, c in colour[1].items()}
    if len(by_colour_b) != b.num_vertices() or len(set(colour[0].values())) != a.num_vertices():
        return False, "colour refinement left a class of several vertices (symmetric diagram)"
    match = {v: by_colour_b[c] for v, c in colour[0].items()}
    for u, v in a.edges():
        mu, mv = match[u], match[v]
        if not b.connected(mu, mv) or a.edge_type(a.edge(u, v)) != b.edge_type(b.edge(mu, mv)):
            return False, f"edge {u}-{v} has no matching edge in b"
    return True, "the normal forms are isomorphic with the register fixed and nonzero scalars"


def _reduces_to_identity(graph: "zx.BaseGraph") -> bool:
    """True only when ``full_reduce`` leaves bare in-order identity wires.

    pyzx's ``is_id`` checks wire count and order but NOT the edge type (a Hadamard
    edge from input i to output i passes it) and NOT the scalar (a zero map whose
    graph collapses to wires passes it), so both are checked here.
    """
    zx.full_reduce(graph)
    return (
        graph.is_id()
        and not graph.scalar.is_zero
        and all(graph.edge_type(e) == EdgeType.SIMPLE for e in graph.edges())
    )


def _adjoint_composition_proves_equal(a: "zx.BaseGraph", b: "zx.BaseGraph") -> tuple[bool, str]:
    """Decide ``a`` proportional to ``b`` by reducing ``a^dagger . b`` to the identity.

    ``b . a^dagger`` proportional to I gives ``b`` proportional to ``a`` only when
    ``a`` is unitary up to a scalar, so that is proven the same way (``a . a^dagger``
    reduces to the identity) rather than assumed.  Sound in one direction only: a
    True is a proof, a False is "not established" and the caller must not pass.
    """
    a = a.copy()
    b = b.copy()
    zx.hsimplify.from_hypergraph_form(a)
    zx.hsimplify.from_hypergraph_form(b)
    arity = {len(a.inputs()), len(a.outputs()), len(b.inputs()), len(b.outputs())}
    if len(arity) != 1:
        return False, (
            f"arity differs (a: {len(a.inputs())}->{len(a.outputs())}, "
            f"b: {len(b.inputs())}->{len(b.outputs())})"
        )
    unitary = a.adjoint()
    unitary.compose(a)
    if not _reduces_to_identity(unitary):
        return False, "a^dagger.a did not reduce to the identity, so a is not proven unitary"
    composed = a.adjoint()
    composed.compose(b)
    if not _reduces_to_identity(composed):
        return False, "a^dagger.b did not reduce to the identity"
    return True, "a^dagger.b reduces to the identity"


def assert_semantically_equivalent(a: "zx.BaseGraph", b: "zx.BaseGraph") -> None:
    """Raise ``ValueError`` unless ``a`` and ``b`` are proven to be the same map.

    This is the "simplify our returned graph back down to the original" check:
    an edit that only adds fusible nodes reduces to the same diagram it started
    from.  Tensor comparison is the gold standard but ``tensorfy`` does not scale
    past a couple dozen spiders, so we compare reduced-form structure instead.

    ``full_reduce`` is not confluent, so two diagrams of the same map can land on
    different normal forms (e.g. the same pi/4 on a one-leg leaf in one and on a
    three-leg spider in the other).  Equal normal forms pass only when an explicit
    isomorphism fixing the register is found (:func:`_labelled_isomorphism_proves_equal`);
    the fingerprint just decides whether that search is worth running.  Anything else
    falls back to the adjoint composition, which is a proof when it succeeds; otherwise
    this raises.
    """
    na, nb = reduce_to_normal_form(a), reduce_to_normal_form(b)
    fa, fb = _normal_form_fingerprint(na), _normal_form_fingerprint(nb)
    if fa == fb and _labelled_isomorphism_proves_equal(na, nb)[0]:
        return
    try:
        proven, why = _adjoint_composition_proves_equal(a, b)
    except Exception as exc:  # noqa: BLE001 - a fallback that cannot run proves nothing
        proven, why = False, f"adjoint composition raised {type(exc).__name__}: {exc}"
    if not proven:
        raise ValueError(
            "graphs are not semantically equivalent: full_reduce normal forms "
            f"not proven equal (a: {fa[0]}v/{fa[1]}e, b: {fb[0]}v/{fb[1]}e) and {why}"
        )


def roundtrip_report(graph: "zx.BaseGraph") -> str:
    """Round-trip ``graph`` through the model and return a one-line PASS report."""
    model = from_pyzx(graph)
    rebuilt = to_pyzx(model)
    assert_pyzx_equivalent(graph, rebuilt)
    return (
        f"PASS: {graph.num_vertices()} vertices, {graph.num_edges()} edges, "
        f"{sum(1 for _ in model.wires())} wire(s) -- pyzx round-trip is bit-exact"
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from shelob.translation.qasm_to_zx import qasm_to_zx

    qasm = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / "example.qasm"
    simplified = qasm_to_zx(qasm, simplify=True)
    print(f"{qasm.name}: {roundtrip_report(simplified)}")
