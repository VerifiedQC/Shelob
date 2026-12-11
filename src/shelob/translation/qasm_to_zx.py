from __future__ import annotations

import re
from collections import deque
from fractions import Fraction
from pathlib import Path

import pyzx as zx
from shelob.helpers import pyzx_simp_patch as _pyzx_simp_patch  # noqa: F401 (per-round simp clean-up)
from pyzx.graph.base import EdgeType, VertexType

from shelob.shelob_zx.weak_reduce import DEFAULT_FUSE_CAP
from shelob.shelob_zx.weak_reduce import weak_reduce as _weak_reduce


_WHOLE_FLOAT_RE = re.compile(r"(\d+)\.0+(?![0-9])")
_GATE_ANGLE_RE = re.compile(r"^(\s*\w+\s*\()([^)]*)(\).*)$")

#Normalize decimal whole-number angles in gate parameters (not OPENQASM headers).
def normalize_qasm_angles(qasm_text: str) -> str:
    lines: list[str] = []
    for line in qasm_text.splitlines():
        match = _GATE_ANGLE_RE.match(line)
        if match is None:
            lines.append(line)
            continue
        prefix, angles, suffix = match.groups()
        normalized = _WHOLE_FLOAT_RE.sub(r"\1", angles)
        lines.append(f"{prefix}{normalized}{suffix}")
    ends_nl = bool(qasm_text) and qasm_text.endswith(("\n", "\r\n"))
    body = "\n".join(lines)
    return body + ("\n" if ends_nl else "")


class MeasuredClassicalRegisterError(ValueError):
    """A circuit measures into a classical register -- refused, see below."""


def _qasm_statements(qasm_text: str) -> list[str]:
    """Source lines with ``//`` comments stripped, so keywords are real code."""
    return [line.split("//", 1)[0] for line in qasm_text.splitlines()]


def _drop_unmeasured_cregs(lines: list[str]) -> tuple[list[str], list[str]]:
    """Remove ``creg`` declarations nothing measures into.

    pyzx materialises EVERY bit of a ``creg`` as a full quantum wire, so
    ``creg c[16]`` on a 16-qubit circuit yields a 32-wire graph while
    ``circuit.qubits`` still reports 16 -- silently doubling qubit count, chip
    area and spacetime volume for registers the circuit never writes to.
    Dropping them changes nothing the diagram computes.

    A MEASURED creg is a different problem entirely and is refused upstream by
    ``assert_no_measured_classical_register`` -- that circuit is non-unitary and
    unprovable, so it must fail loud rather than be quietly cleaned into
    something routable.
    """
    if any(re.match(r"\s*measure\b", stmt) for stmt in _qasm_statements("\n".join(lines))):
        return lines, []  # measured: upstream refuses it; never clean it away
    kept: list[str] = []
    dropped: list[str] = []
    for line in lines:
        statement = line.split("//", 1)[0]  # a creg named only in a comment stays
        if re.match(r"\s*creg\b", statement):
            dropped.append(statement.strip())
            continue
        kept.append(line)
    if not dropped:
        return lines, []
    return kept, [
        f"dropped {len(dropped)} unmeasured creg declaration"
        f"{'s' if len(dropped) > 1 else ''} ({', '.join(dropped)}) -- pyzx would "
        f"have materialised every bit as a full quantum wire"
    ]


#: Source-level fixes applied to QASM text BEFORE it becomes a circuit, in
#: order. Each takes the source lines and returns ``(lines, notes)``; a note is
#: a human-readable sentence describing what it changed, printed so a cleaned
#: run never looks like an untouched one. Add a rule here to extend cleaning.
_QASM_CLEANING_RULES = (_drop_unmeasured_cregs,)


def clean_qasm_source(
    qasm_text: str, *, source: Path | None = None, announce: bool = True
) -> tuple[str, list[str]]:
    """Apply the source-level cleaning rules; returns ``(text, notes)``.

    Runs on raw text before ``zx.Circuit.from_qasm``, so every downstream stage
    -- circuit, ZX graph, model, IR, routing -- sees only the cleaned form and
    no stage needs to know cleaning happened.  Cleaning is announced rather than
    silent: a run whose input was modified must say so, or a surprising qubit
    count has no visible cause.
    """
    lines = qasm_text.splitlines()
    notes: list[str] = []
    for rule in _QASM_CLEANING_RULES:
        lines, rule_notes = rule(lines)
        notes.extend(rule_notes)
    if not notes:
        return qasm_text, []
    if announce:
        where = f"{source.name}: " if source is not None else ""
        for note in notes:
            print(f"cleaned {where}{note}")
    trailing = "\n" if qasm_text.endswith("\n") else ""
    return "\n".join(lines) + trailing, notes


def assert_no_measured_classical_register(qasm_text: str, source: Path | None = None) -> None:
    """Fail loud on a circuit that MEASURES.

    ``measure`` makes the diagram non-unitary (``to_graph()`` emits fewer outputs
    than inputs), and both equivalence proofs -- the full_reduce normal-form check
    and ``helpers.tensor_proof`` -- assume a unitary, so the schedule could not be
    proved correct. An unmeasured ``creg`` is harmless and is dropped by
    ``clean_qasm_source`` instead (pyzx would otherwise make every bit a wire).
    """
    if not any(re.match(r"\s*measure\b", line) for line in _qasm_statements(qasm_text)):
        return
    has_creg = any(re.match(r"\s*creg\b", line) for line in _qasm_statements(qasm_text))
    where = f"{source.name}: " if source is not None else ""
    raise MeasuredClassicalRegisterError(
        f"{where}circuit measures into a classical register"
        f"{' (creg declared)' if has_creg else ' (no creg declared)'}; "
        f"mid-circuit/terminal measurement makes the ZX diagram non-unitary, so "
        f"neither the full_reduce equivalence check nor the tensor proof can "
        f"validate the result. Refusing rather than routing an unprovable "
        f"schedule. Strip the measurements to compile the unitary part."
    )


def load_qasm_circuit(qasm_path: Path) -> zx.Circuit:
    #needed to normalize angles from qasm (i.e. 2.0 vs 2)
    qasm_text = normalize_qasm_angles(qasm_path.read_text(encoding="utf-8"))
    # Refuse FIRST, clean second: a measured creg is unprovable and must fail
    # loud, so cleaning must never get the chance to turn it into something
    # that merely routes.
    assert_no_measured_classical_register(qasm_text, source=qasm_path)
    qasm_text, _ = clean_qasm_source(qasm_text, source=qasm_path)
    return zx.Circuit.from_qasm(qasm_text)


#removes all hadamard edges and replaces them with h_box nodes
def flatten_hadamard_edges(graph: zx.Graph) -> int:
    """Remove every Hadamard edge, returning the number of explicit H nodes added.

    Hybrid of the two valid moves for getting rid of Hadamard edges:

    1. **Recolour (free).** Flipping a spider Z<->X (phase kept, since
       ``H Z(a) H = X(a)``) toggles every incident edge between Hadamard and plain
       -- a semantics-preserving rewrite. We pick flips along a spanning forest
       (anchored at the un-recolourable boundaries) so every tree edge becomes
       plain. Only cycle-closing edges can survive, and no new nodes are added.
    2. **Node-ify the rest.** Each Hadamard edge that recolouring could not absorb
       is replaced by ``u --[H_BOX]-- v`` with two plain edges. This always works,
       so the result is guaranteed Hadamard-edge-free.

    The graph is mutated in place. Returns how many H_BOX nodes were inserted (0
    when the diagram was bipartite-consistent, e.g. CNOT-style circuits).
    """
    def is_h(u: int, v: int) -> int:
        return 1 if graph.edge_type(graph.edge(u, v)) == EdgeType.HADAMARD else 0

    # Phase 1: spanning-forest recolour. flip[v]=1 means "recolour spider v".
    # Boundaries are pinned to 0 (can't be recoloured) and used as forest roots so
    # they stay leaves; remaining components are anchored arbitrarily at 0.
    flip: dict[int, int] = {}
    queue: deque[int] = deque()

    def grow_forest() -> None:
        while queue:
            u = queue.popleft()
            for w in graph.neighbors(u):
                if w not in flip:
                    flip[w] = flip[u] ^ is_h(u, w)
                    queue.append(w)

    for v in graph.vertices():
        if graph.type(v) == VertexType.BOUNDARY:
            flip[v] = 0
            queue.append(v)
    grow_forest()
    for v in graph.vertices():
        if v not in flip:
            flip[v] = 0
            queue.append(v)
            grow_forest()

    for v in graph.vertices():
        if flip.get(v, 0) == 1 and graph.type(v) != VertexType.BOUNDARY:
            graph.set_type(v, VertexType.X if graph.type(v) == VertexType.Z else VertexType.Z)
    # Recompute each edge: final = original XOR flip(u) XOR flip(v). Tree edges
    # cancel to plain; only cycle-closing / boundary-frustrated edges stay Hadamard.
    for u, v in list(graph.edges()):
        final = is_h(u, v) ^ flip.get(u, 0) ^ flip.get(v, 0)
        graph.set_edge_type(graph.edge(u, v), EdgeType.HADAMARD if final else EdgeType.SIMPLE)

    # Phase 2: realise the residual Hadamard edges as explicit H nodes.
    added = 0
    for u, v in list(graph.edges()):
        if graph.edge_type(graph.edge(u, v)) == EdgeType.HADAMARD:
            graph.remove_edge((u, v))
            mid_q = (graph.qubit(u) + graph.qubit(v)) / 2
            mid_r = (graph.row(u) + graph.row(v)) / 2
            h = graph.add_vertex(VertexType.H_BOX, mid_q, mid_r)
            graph.add_edge((u, h), EdgeType.SIMPLE)
            graph.add_edge((h, v), EdgeType.SIMPLE)
            added += 1
    return added

#: --zx-simp: which pyzx reduction the front end runs. Ordered weakest -> strongest.
#: Every arm must hand the rest of the pipeline a GRAPH-LIKE diagram (Z spiders
#: only, Hadamard edges), because ``flatten_hadamard_edges`` and
#: ``shelob_zx.walk_layering`` both read that form.
ZX_SIMP_CHOICES = ("none", "basic", "interior-clifford", "clifford", "weak", "teleport", "full")

#: ``teleport_reduce`` reaches full_reduce's exact magic-state count while keeping
#: the circuit's graph structure, which is what the walk layering wants: about
#: 0.4x the routed spacetime volume of ``full`` on circuits with non-Clifford phases.
DEFAULT_ZX_SIMP = "teleport"


def _graph_like_without_fusing(graph: zx.Graph) -> int:
    """Restore graph-like form after a reduction that deliberately left spiders unfused.

    pyzx's ``to_graph_like`` is ``to_gh`` + ``spider_simp`` + boundary repairs; the
    ``spider_simp`` step fuses every plain Z--Z edge, which is exactly what the
    weak-reduce cap refused to do.  This does the same repairs WITHOUT fusing: a
    plain edge between two Z spiders becomes ``Z --H-- Z(0) --H-- Z`` (a zero-phase
    degree-2 Z spider is the identity, and two Hadamard edges in series cancel, so
    the rewrite is exact), and the boundary rules of ``to_graph_like`` are applied
    verbatim.  Returns the number of spiders inserted; raises if the result is not
    strictly graph-like (``pyzx.simplify.is_graph_like(strict=True)``).
    """
    Z, B = VertexType.Z, VertexType.BOUNDARY
    added = 0

    def mid(u, v):
        return (graph.qubit(u) + graph.qubit(v)) / 2, (graph.row(u) + graph.row(v)) / 2

    # 1. every plain Z--Z edge gets an identity spider instead of a fusion
    for e in list(graph.edges()):
        u, v = graph.edge_st(e)
        if graph.type(u) == Z and graph.type(v) == Z and graph.edge_type(e) == EdgeType.SIMPLE:
            if u == v:
                raise ValueError(f"weak reduce: self-loop on spider {u}")
            q, r = mid(u, v)
            graph.remove_edge(e)
            w = graph.add_vertex(Z, qubit=q, row=r)
            graph.add_edge((u, w), EdgeType.HADAMARD)
            graph.add_edge((w, v), EdgeType.HADAMARD)
            added += 1
    # 2. every boundary is wired to a Z spider by a PLAIN edge (to_graph_like's rule,
    #    plus the Hadamard boundary edge ``to_gh`` can leave behind)
    for b in [v for v in graph.vertices() if graph.type(v) == B]:
        for n in list(graph.neighbors(b)):
            e = graph.edge(b, n)
            if graph.type(n) == Z and graph.edge_type(e) == EdgeType.SIMPLE:
                continue
            q, r = mid(b, n)
            graph.remove_edge(e)
            if graph.type(n) == Z:  # Hadamard edge to a spider
                w = graph.add_vertex(Z, qubit=q, row=r)
                graph.add_edge((b, w), EdgeType.SIMPLE)
                graph.add_edge((w, n), EdgeType.HADAMARD)
                added += 1
            elif graph.type(n) == B:  # boundary wired to boundary
                z1 = graph.add_vertex(Z, qubit=q, row=r - 0.25)
                z2 = graph.add_vertex(Z, qubit=q, row=r)
                z3 = graph.add_vertex(Z, qubit=q, row=r + 0.25)
                graph.add_edge((b, z1), EdgeType.SIMPLE)
                graph.add_edge((z1, z2), EdgeType.HADAMARD)
                graph.add_edge((z2, z3), EdgeType.HADAMARD)
                graph.add_edge((z3, n), EdgeType.SIMPLE)
                added += 3
            else:
                raise ValueError(f"weak reduce: boundary {b} is wired to a {graph.type(n)} vertex")
    # 3. at most one boundary per Z spider (to_graph_like's rule, verbatim)
    for v in list(graph.vertices()):
        if graph.type(v) != Z:
            continue
        bs = [n for n in graph.neighbors(v) if graph.type(n) == B]
        for b in bs[:-1]:
            e = graph.edge(v, b)
            q, r = mid(v, b)
            graph.remove_edge(e)
            z1 = graph.add_vertex(Z, qubit=q, row=r - 0.25)
            z2 = graph.add_vertex(Z, qubit=q, row=r + 0.25)
            graph.add_edge((b, z1), EdgeType.SIMPLE)
            graph.add_edge((z1, z2), EdgeType.HADAMARD)
            graph.add_edge((z2, v), EdgeType.HADAMARD)
            added += 2
    if not zx.simplify.is_graph_like(graph, strict=True):
        raise ValueError("weak reduce: the diagram is not graph-like after the no-fusion repair")
    return added


def _apply_zx_simp(graph: zx.Graph, zx_simp: str, *, fuse_cap: float | None = None) -> zx.Graph:
    """Run one pyzx reduction and return the graph-like result.

    ``weak`` (``--zx-simp weak``, or its alias ``--weak-reduce``) is
    ``shelob_zx.weak_reduce``: ``teleport_reduce`` then layer-CAPPED fusion
    (``fuse_cap``, default ``DEFAULT_FUSE_CAP``), so it keeps full_reduce's exact
    magic-state count while refusing fusions that stretch a spider's neighbourhood
    across circuit time.  ``teleport`` is the same front end with an infinite cap
    (``to_graph_like`` fuses everything).  Because the cap leaves plain Z--Z edges
    behind, ``weak`` is normalised with ``_graph_like_without_fusing`` instead of
    ``to_graph_like``.  It runs on the walk like any other arm.

    ``full`` is bare ``zx.simplify.full_reduce``, with nothing before or after it.

    Every other arm needs normalising before the pipeline can read it.
    ``clifford_simp`` / ``interior_clifford_simp`` / ``basic_simp`` each call
    ``to_gh`` themselves but stop at their own fixpoint; ``teleport_reduce``
    deliberately preserves the CIRCUIT's graph structure (it only moves phases)
    and so returns a diagram that is not graph-like at all; ``none`` is the raw
    circuit. ``to_graph_like`` is what closes that gap -- it recolours, fuses,
    and enforces the one-boundary-per-spider invariant that ``full_reduce``
    reaches on its own. ``remove_isolated_vertices`` matches ``full_reduce``'s
    own final line.

    Returns the graph because ``teleport_reduce`` builds a NEW one rather than
    rewriting in place; the callers must rebind.
    """
    if zx_simp == "full":
        zx.simplify.full_reduce(graph)
        return graph
    if fuse_cap is not None and zx_simp != "weak":
        raise ValueError(f"fuse_cap (--fuse-cap) only means something with zx_simp='weak', got {zx_simp!r}")
    if zx_simp == "weak":
        #returns a fresh graph (teleport_reduce builds one) -- do not assume in-place
        graph = _weak_reduce(graph, DEFAULT_FUSE_CAP if fuse_cap is None else fuse_cap)["graph"]
        _graph_like_without_fusing(graph)
        graph.remove_isolated_vertices()
        return graph
    if zx_simp == "teleport":
        #returns the master graph, a fresh object -- do not assume in-place
        graph = zx.simplify.teleport_reduce(graph)
    elif zx_simp == "clifford":
        zx.simplify.clifford_simp(graph)
    elif zx_simp == "interior-clifford":
        zx.simplify.interior_clifford_simp(graph)
    elif zx_simp == "basic":
        zx.simplify.basic_simp(graph)
    elif zx_simp != "none":
        raise ValueError(f"unknown --zx-simp {zx_simp!r}; choose from {ZX_SIMP_CHOICES}")
    zx.simplify.to_graph_like(graph)
    graph.remove_isolated_vertices()
    return graph


#: vdata key (``--track-pauli-phases``): 1 when the vertex's phase is its recorded phase
#: PLUS pi.  Every routing stage reads only the recorded phase, so a pi costs nothing to
#: route; the bit rides the model, the IR's ``pauli_frame`` and the routed schedule's
#: ``io`` block so the schedule still rebuilds the circuit's diagram (``verify_zx``).
PAULI_PI_KEY = "pauli_pi"


def pauli_pi(graph: zx.Graph, v) -> int:
    """The vertex's carried pi (``PAULI_PI_KEY``): 0 or 1."""
    return int(graph.vdata(v, PAULI_PI_KEY, 0) or 0) % 2


def _flip_pauli_pi(graph: zx.Graph, v) -> None:
    graph.set_vdata(v, PAULI_PI_KEY, 1 - pauli_pi(graph, v))


def _track_pi_phases(graph: zx.Graph) -> int:
    """Move every pi phase of a Z spider onto its ``PAULI_PI_KEY`` bit; how many moved."""
    moved = 0
    for v in list(graph.vertices()):
        if graph.type(v) == VertexType.Z and isinstance(graph.phase(v), Fraction) and graph.phase(v) % 2 == 1:
            graph.set_phase(v, 0)
            _flip_pauli_pi(graph, v)
            moved += 1
    return moved


def track_pauli_phases(graph: zx.Graph) -> dict:
    """``--track-pauli-phases``: carry every pi phase beside the phase, not in it, in place.

    A Z spider of phase pi is a Pauli; in a measurement-based execution it needs no
    magic state and no routing -- it only flips the meaning of later outcomes, which
    the classical frame absorbs.  Its phase is set to 0 and the pi kept as the
    vertex's ``PAULI_PI_KEY`` bit, so no later stage emits (or routes) a phase
    measurement for it, yet the diagram with the bits added back is still the
    circuit's.  ``remove_identity_spiders`` moves the bits exactly when it fuses;
    ``pauli_frame_of`` reads the final frame.  Returns how many pi phases moved.
    """
    return {"tracked": _track_pi_phases(graph)}


def pauli_frame_of(graph: zx.Graph) -> dict:
    """The IR's ``pauli_frame``: the vertices carrying a pi bit, and how many by degree."""
    frame = sorted(int(v) for v in graph.vertices() if pauli_pi(graph, v))
    by_degree: dict[str, int] = {}
    for v in frame:
        d = str(graph.vertex_degree(v))
        by_degree[d] = by_degree.get(d, 0) + 1
    return {"vertices": frame, "by_degree": by_degree}


#: vdata keys on a BOUNDARY vertex (``--track-pauli-phases``): an X / Z Pauli on the
#: register wire right at that boundary, where a pushed pi bit left the diagram.
PAULI_X_KEY, PAULI_Z_KEY = "pauli_x", "pauli_z"


def _x_pushable(graph: zx.Graph, n, v) -> bool:
    """An X on the wire from ``v`` into ``n`` can be pushed through ``n``: every other leg
    of ``n`` is a Hadamard edge to a Z spider, or a boundary (which records it)."""
    return all(
        graph.type(x) == VertexType.BOUNDARY
        or (graph.type(x) == VertexType.Z and graph.edge_type(graph.edge(n, x)) == EdgeType.HADAMARD)
        for x in graph.neighbors(n) if x != v
    )


def _push_x(graph: zx.Graph, n, v) -> list:
    """Push an X on the wire from ``v`` through Z spider ``n`` (``_x_pushable``): ``n``'s
    phase negated, an X onto each other leg -- a pi bit on a spider across its Hadamard
    edge, an X (plain edge) or Z (Hadamard edge) on a boundary.  Returns the spiders
    that took a bit."""
    graph.set_phase(n, -graph.phase(n))
    hit = []
    for x in graph.neighbors(n):
        if x == v:
            continue
        if graph.type(x) == VertexType.BOUNDARY:
            key = PAULI_Z_KEY if graph.edge_type(graph.edge(n, x)) == EdgeType.HADAMARD else PAULI_X_KEY
            graph.set_vdata(x, key, 1 - int(graph.vdata(x, key, 0) or 0) % 2)
        else:
            _flip_pauli_pi(graph, x)
            hit.append(x)
    return hit


def _realised(graph: zx.Graph, v) -> bool:
    """A spider some routed record measures: a phase or three or more legs.  A phase-free
    degree-2 spider is a bare wire node no record names, so a pi bit cannot stay there."""
    return graph.type(v) == VertexType.Z and (graph.phase(v) != 0 or graph.vertex_degree(v) >= 3)


def settle_pauli_bits(graph: zx.Graph) -> int:
    """Move every pi bit off a phase-free degree-2 spider (``_realised``), in place.

    Such a spider ``v`` with its pi is a Z on the wire; across a Hadamard edge into a
    neighbour ``n`` it is an X there, which pushes through ``n`` exactly: ``n``'s phase
    negated, a pi bit onto each of ``n``'s other neighbours (``_push_x``; a boundary
    records the Pauli on its wire).  A bare node beside a boundary hands its bit to
    that register wire instead.  A bit that lands on another bare node moves on the same way, never
    back through the spider it came from, so it walks along a chain of bare wire nodes
    until every bit sits on a realised spider.  Routing-neutral: the phases the router
    reads change only in sign.  Returns how many bits stay on bare nodes (no way on) --
    ``verify_zx`` refuses a schedule that cannot place one.
    """
    work = [(v, None) for v in sorted(graph.vertices())]
    budget = 8 * graph.num_vertices() + 8
    while work and budget:
        budget -= 1
        v, came = work.pop()
        if not pauli_pi(graph, v) or graph.type(v) != VertexType.Z or _realised(graph, v):
            continue
        end = next((b for b in sorted(graph.neighbors(v)) if graph.type(b) == VertexType.BOUNDARY), None)
        if end is not None:
            # beside a boundary the Z is a Pauli on that register wire: an X across a
            # Hadamard edge, a Z across a plain one
            key = PAULI_X_KEY if graph.edge_type(graph.edge(v, end)) == EdgeType.HADAMARD else PAULI_Z_KEY
            graph.set_vdata(end, key, 1 - int(graph.vdata(end, key, 0) or 0) % 2)
            graph.set_vdata(v, PAULI_PI_KEY, 0)
            continue
        via = next((
            n for n in sorted(graph.neighbors(v))
            if n != came and graph.type(n) == VertexType.Z
            and graph.edge_type(graph.edge(v, n)) == EdgeType.HADAMARD and _x_pushable(graph, n, v)
        ), None)
        if via is None:
            continue
        graph.set_vdata(v, PAULI_PI_KEY, 0)
        work.extend((x, via) for x in _push_x(graph, via, v))
    return sum(1 for v in graph.vertices() if pauli_pi(graph, v) and not _realised(graph, v))


def _fuse_pauli_bits(graph: zx.Graph) -> None:
    """Before ``to_graph_like`` fuses the plain Z--Z edges a round left: give every member
    of each group that will fuse the group's XOR, so whichever vertex pyzx keeps holds it
    (pyzx's fusion drops the other vertices' vdata)."""
    Z = VertexType.Z
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in graph.edges():
        a, b = graph.edge_st(e)
        if graph.type(a) == Z and graph.type(b) == Z and graph.edge_type(e) == EdgeType.SIMPLE:
            parent[find(a)] = find(b)
    groups: dict = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    for members in groups.values():
        total = sum(pauli_pi(graph, x) for x in members) % 2
        for x in members:
            if pauli_pi(graph, x) != total:
                graph.set_vdata(x, PAULI_PI_KEY, total)


def remove_identity_spiders(graph: zx.Graph, *, chain_only: bool = False, track_pi: bool = False) -> dict:
    """``--remove-identity-spiders`` (experiment): delete interior identity spiders, in place.

    An interior degree-2 Z spider of phase 0 is the identity; removing it and fusing
    its two neighbours (which a Hadamard pair leaves joined by a plain edge) is the
    exact ``id_simp`` rule.  Spiders wired to a boundary are kept: graph-like form needs
    one there.  So is an identity whose two neighbours each hold a boundary: fusing them
    would put two boundaries on one spider, and ``to_graph_like`` would put it back.

    ``chain_only`` (``--remove-identity-spiders chain``): remove an identity only if one
    of its neighbours has degree 2.  The fused spider then has exactly the other
    neighbour's degree, so removal shortens chains but never piles more partners onto
    one spider -- the concentration that turned qft_indep_32's lone big stars into many
    concurrent joint measurements per layer.  A fusion can leave a new identity (two phases summing to 0), so this
    runs to a fixpoint.  Graph-like on return; returns counts for the IR.

    ``PAULI_PI_KEY`` bits (``--track-pauli-phases``) move exactly: a removed identity
    with a pi bit between two Hadamard edges is an X on the wire it leaves, pushed
    through one neighbour (that neighbour's phase negated, a pi bit onto each of its
    other neighbours, a boundary recording the Pauli) before it goes; an identity with
    no such neighbour is kept (counted ``kept_pi``); the bits of spiders that fuse are
    XORed.  ``track_pi`` also moves any pi a fusion creates onto the bit.
    """
    Z, B = VertexType.Z, VertexType.BOUNDARY
    removed = rounds = kept_pi = 0
    while True:
        before = graph.num_vertices()
        hit = 0
        for v in list(graph.vertices()):
            if v not in graph.vertex_set() or graph.type(v) != Z or graph.vertex_degree(v) != 2:
                continue
            if graph.phase(v) != 0:
                continue
            u, w = graph.neighbors(v)
            if graph.type(u) != Z or graph.type(w) != Z:
                continue
            if all(any(graph.type(x) == B for x in graph.neighbors(n)) for n in (u, w)):
                continue  # fusing u, w would put two boundaries on one spider; this identity separates them
            if chain_only and min(graph.vertex_degree(u), graph.vertex_degree(w)) != 2:
                continue  # fusing two hubs would raise a degree: not a chain identity
            hadamards = sum(graph.edge_type(graph.edge(v, n)) == EdgeType.HADAMARD for n in (u, w))
            if pauli_pi(graph, v):
                if hadamards == 2:
                    # H Z(pi) H is an X on the u--w wire: push it through one neighbour
                    via = next((n for n in (w, u) if _x_pushable(graph, n, v)), None)
                    if via is None:
                        kept_pi += 1
                        continue
                    _push_x(graph, via, v)
                else:
                    # a Z(pi) on a plain leg fuses into that neighbour
                    n = next(n for n in (u, w) if graph.edge_type(graph.edge(v, n)) == EdgeType.SIMPLE)
                    _flip_pauli_pi(graph, n)
            graph.remove_vertex(v)
            # add_edge merges a parallel edge correctly (Hopf / fusion-type rules)
            graph.add_edge((u, w), EdgeType.HADAMARD if hadamards == 1 else EdgeType.SIMPLE)
            hit += 1
        if not hit:
            break
        removed += hit
        rounds += 1
        _fuse_pauli_bits(graph)
        zx.simplify.to_graph_like(graph)  # fuse the plain Z--Z edges the removals left
        graph.remove_isolated_vertices()
        if track_pi:
            _track_pi_phases(graph)  # a fusion's Hopf self-loop may have made a pi
        if graph.num_vertices() >= before:
            raise RuntimeError("--remove-identity-spiders: a round made no net progress")
    out = {"removed": removed, "rounds": rounds}
    if track_pi:
        out["kept_pi"] = kept_pi
    return out


def qasm_to_zx(
    qasm_path: Path,
    simplify: bool = False,
    *,
    zx_simp: str = DEFAULT_ZX_SIMP,
) -> zx.Graph:
    """QASM -> ZX graph; ``simplify`` runs the reduction front-end.

    The front-end is deliberately SLIM: the ``--zx-simp`` reduction
    (``_apply_zx_simp``, default ``teleport``) then ``flatten_hadamard_edges``,
    nothing else.  Phase splitting belongs to the
    model's pass 1 (``shelob_zx.passes.split_out_phases``), which never removes
    edges, so
    the class of bug where a cross-track boundary edge was silently dropped
    (sf_276 input 5) cannot occur.

    ``zx_simp`` picks the reduction (``_apply_zx_simp``); the ``weak`` arm's fusion
    cap (``--fuse-cap``) is taken only by :func:`qasm_to_zx_with_graph_like`.
    """
    circuit = load_qasm_circuit(qasm_path)
    graph = circuit.to_graph()
    if simplify:
        graph = _apply_zx_simp(graph, zx_simp)
        #every arm yields graph-like form (all Z + Hadamard edges); remove the
        #Hadamard edges (recolour where possible, explicit H nodes for the rest)
        #so routing sees native X/Z bases
        flatten_hadamard_edges(graph)
    return graph


def qasm_to_zx_with_graph_like(
    qasm_path: Path, *, zx_simp: str = DEFAULT_ZX_SIMP,
    fuse_cap: float | None = None,
    pauli_frame: dict | None = None,
    identity_stats: dict | None = None,
) -> tuple[zx.Graph, zx.Graph]:
    """``qasm_to_zx(simplify=True)``, plus the graph-like diagram it flattened.

    The walk layering (``shelob_zx.walk_layering``) walks the reduced graph-like
    diagram BEFORE ``flatten_hadamard_edges`` recolours it, then lays out the model
    built from the flattened one, so the two must share vertex ids.  pyzx's
    ``clone`` keeps them; checked here, fail loud.

    ``pauli_frame`` (``--track-pauli-phases``): pass a dict and ``track_pauli_phases``
    runs right after the reduction (before identity removal, so a pi spider of degree 2
    is removed as the identity it is up to its carried pi); the frame is written into
    the dict after identity removal has moved the bits.

    ``identity_stats`` (``--remove-identity-spiders``): pass ``{"mode": "all"|"chain"}``
    and ``remove_identity_spiders`` runs between the reduction and everything else; its
    counts are written into the dict.
    """
    graph = load_qasm_circuit(qasm_path).to_graph()
    graph = _apply_zx_simp(graph, zx_simp, fuse_cap=fuse_cap)
    if pauli_frame is not None:
        pauli_frame.update(track_pauli_phases(graph))
    if identity_stats is not None:
        if zx_simp == "weak":
            raise ValueError(
                "--remove-identity-spiders fuses the spiders either side of each removal, "
                "which the weak arm's fusion cap forbids"
            )
        identity_stats.update(remove_identity_spiders(
            graph, chain_only=identity_stats.pop("mode", "all") == "chain",
            track_pi=pauli_frame is not None))
    if pauli_frame is not None:
        unsettled = settle_pauli_bits(graph)
        pauli_frame.update(pauli_frame_of(graph))
        pauli_frame["unsettled"] = unsettled
    graph_like = graph.clone()
    if sorted(map(int, graph_like.vertices())) != sorted(map(int, graph.vertices())):
        raise RuntimeError(f"{qasm_path.name}: pyzx clone() renumbered the vertices")
    flatten_hadamard_edges(graph)
    return graph, graph_like
