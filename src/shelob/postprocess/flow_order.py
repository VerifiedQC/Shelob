"""Ordering check: does a routed schedule measure every outcome a magic-state
injection depends on before that injection?

``verify_zx`` proves a schedule computes the right circuit, and the router's own
checks cover patch availability and basis anticommutation. Neither checks causal
order. Through a Clifford that is fine: a Pauli byproduct stays Pauli and the frame
defers it. At a T it is not: a Pauli pushed through pi/4 becomes an S, so every
outcome feeding that byproduct must already be known.

The dependencies come from the diagram's Pauli flow (``gflow(pauli=True)``) on the
SAVED model. :func:`prepare` makes that model readable by gflow (tiers below) and
refuses rather than checking a subset. :func:`dependency_edges` is the relation the
gate uses; :func:`build_order` (the T->T relation) is kept for its invariant checks
and layer map.

A zero-violation verdict is also what a blind check returns, so every verdict ships
with its :class:`Coverage`, a PASS from an empty relation says VACUOUS, and
``tests/test_flow_order.py`` carries a negative control that must FAIL.

WHEN an outcome is known: a vertex is dated by its records (:func:`schedule_spans`), and
a patch life's end-of-life readout -- which has no record -- by the life's last record,
never by the next life's ``reinit`` (:func:`readout_dates`, the readout-timing rule; every
verdict names it as an ``A-GFLOW`` assumption).

This module never changes a route or an exit status; ``verify_zx`` decides what to do
with the returned :class:`FlowCheck`.

``shelob_zx/pauli_flow.py`` is the PRODUCER (it feeds the walk's scheduler); this is
the CHECKER, written separately on purpose -- a verifier that reads the order from
the thing it judges proves nothing. Two differences: the producer reads the
pre-flatten graph-like diagram, this reads the saved post-flatten model; and the
producer refuses an unreadable phase, while this counts it as non-Clifford.

``gflow`` dominates the cost (the focused solve is a sparse elimination, ``flow.fast_gflow``:
seconds up to ~13k vertices, minutes on the long Clifford+T circuits);
``verify_zx.FLOW_MAX_VERTICES`` caps the model size it is run on.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Mapping

import pyzx as zx
# pyzx.gflow.gflow, bit-identical but ~O(n^3) instead of ~O(n^5) (shelob.flow.fast_gflow);
# SHELOB_GFLOW=pyzx switches back to pyzx's own implementation.
from shelob.flow.fast_gflow import CLIFFORD_PHASES, gflow, odd_neighbourhood
from pyzx.hsimplify import from_hypergraph_form
from pyzx.simplify import to_gh
from pyzx.utils import EdgeType, VertexType

from shelob.routing.record_names import corridor_owner, record_base
from shelob.translation.joint_meas_parse import legs_from_raw
from shelob.translation.lives import life_events
from shelob.translation.seams import CORRIDOR_KIND, op_name

#: which pyzx answered; flows and reductions can differ between pyzx versions.
PYZX_VERSION = zx.__version__


#: :func:`classify_phase` outcomes.  ``UNKNOWN`` is treated as non-Clifford everywhere --
#: the fail-loud direction.
CLIFFORD = "clifford"
NON_CLIFFORD = "non_clifford"
UNKNOWN = "unknown"

#: preparation tiers, most to least faithful.  Tier 1 and 2 both PRESERVE the model's
#: vertex ids; tier 3 is a refusal, never a quiet subset.
TIER_RECOLOUR = "tier1/recolour"
TIER_FUSE = "tier2/fuse"
TIER_REFUSE = "tier3/refuse"

#: verdicts.  ``verify_zx`` owns the canonical spelling of these strings; they are
#: repeated here so this module stays importable without it (and without a cycle).
PASS = "PASS"
FAIL_FLOW = "FAIL/flow"
INCONCLUSIVE_UNSUPPORTED = "INCONCLUSIVE/unsupported"
#: a PASS whose only violations are RECORDED SAME-STEP (:data:`FLOW_SAME_STEP`): no
#: injection is scheduled before an outcome it depends on, but some share that outcome's
#: slice, and each such injection's phase record names the outcome's bit in
#: ``fixup_reads`` (``translation.fixup_reads``), so its own fix-up (S, or R(2a)
#: repeat-until-success) XORs the bit in.  The concluding merge's TARGET-side bit is recorded as
#: ``readout``.  The same
#: rule is gen_zx_verify's ``RESPECTS-same-slot``.
PASS_SAME_STEP = "PASS/same-step"

#: categories of a FAIL/flow violation, worst first.  Every one still FAILS; the category
#: says what it would take to make it sound.
#: EARLY: the injection starts BEFORE the slice its producer's outcome lands in -- the
#: angle (and its fix-up) is decided without the bit.
FLOW_EARLY = "early"
#: CO-MEASURED: producer and consumer share one record (a gadget tip and its own leg).
FLOW_CO_MEASURED = "co-measured"
#: SAME-STEP-UNRECORDED: the outcome lands in the injection's own slice and the
#: injection's phase record does not name its bit in ``fixup_reads`` (or the bit is not
#: a concluding merge's, the only kind the record can name).  Nothing says the fix-up reads it.
FLOW_SAME_STEP_UNRECORDED = "same-step-unrecorded"
#: SAME-STEP: the outcome lands in the injection's own slice, every record that lands it
#: there is a concluding merge -- its ``hub_flip`` on the hub (:data:`VIA_HUB`) or its
#: ``target_flip`` on a target (:data:`VIA_TARGET`) -- and the injection's ``fixup_reads``
#: names each one's bit (:data:`SAME_STEP_ROLE`: ``merge_bit`` for the hub, ``readout``
#: for a target).  The only category that does not FAIL (:data:`PASS_SAME_STEP`).
FLOW_SAME_STEP = "same-step"
FLOW_CATEGORIES: tuple[str, ...] = (FLOW_EARLY, FLOW_CO_MEASURED, FLOW_SAME_STEP_UNRECORDED,
                                    FLOW_SAME_STEP)

#: the ``phase_meas`` key ``translation.fixup_reads`` writes; repeated so this module does
#: not import its producer
FIXUP_READS_KEY = "fixup_reads"
#: how a record touches a vertex (:attr:`Span.last_touches`): a concluding merge's hub flip, a
#: concluding merge's own ``zx_legs`` entry (its TARGET, flipped by the kept cell's readout), any
#: other record's ``zx_legs`` entry, a gadget tip
VIA_HUB, VIA_TARGET, VIA_LEG, VIA_TIP = "hub", "target", "leg", "tip"
#: the bit (``frame_contract.ROLES``) a same-step consumer's ``fixup_reads`` must name for
#: each kind of concluding-merge touch, as ``(concluding merge record, role)``.  A touch of any other
#: kind has no entry: no fix-up record can name it, so it is never a recorded same-step.
#: ``readout`` is the one RECORDED driver of ``target_flip`` that lands in the concluding merge's
#: slice; ``corridor_release`` lands there too on a leg with a non-empty corridor and has
#: no bit id (``frame_contract.UNRECORDED_DRIVERS``), so a target-side pass carries an
#: ``A-GFLOW`` assumption saying so.
SAME_STEP_ROLE: dict[str, str] = {VIA_HUB: "merge_bit", VIA_TARGET: "readout"}
#: a patch life's END-OF-LIFE readout landing on its last measuring vertex LATER than any
#: record of that vertex (:func:`readout_dates`).  It has no record and no bit id, so it
#: has no entry in :data:`SAME_STEP_ROLE`: no fix-up record can name it.
VIA_LIFE_END = "life-end"

#: the correction-set arm.  Both are valid gflows (see :func:`compare_variants`); the
#: verdict can depend on the arm, so it is always named.
ARM_PAULI = "pauli"
ARM_PAULI_FOCUS = "pauli+focus"


class FlowError(RuntimeError):
    """The diagram has no usable order, or breaks a property this module relies on."""


# ---------------------------------------------------------------- the discriminator


def classify_phase(phase: Any) -> str:
    """``CLIFFORD`` / ``NON_CLIFFORD`` / ``UNKNOWN`` for one phase, as a multiple of pi.

    ``UNKNOWN`` is for a phase that cannot be read as an exact ``Fraction`` at all --
    a symbolic ``Poly``, ``None``, a parametrised angle.  Callers must treat it as
    non-Clifford; :func:`not_known_clifford` does.
    """
    try:
        p = Fraction(phase) % 2
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return UNKNOWN
    return CLIFFORD if p in CLIFFORD_PHASES else NON_CLIFFORD


def not_known_clifford(phase: Any) -> bool:
    """Whether a correction CANNOT be pushed through this phase for free.

    "Not known to be Clifford" counts as non-Clifford: a phase we cannot read is one we
    cannot clear.  (Unlike ``pauli_flow.is_non_clifford``, which raises.)
    """
    return classify_phase(phase) is not CLIFFORD


def record_angle_vertex(op: Mapping[str, Any]) -> int | None:
    """The model vertex that CARRIES a phase record's angle, or ``None``.

    A gadget's angle sits on its TIP (``tip_vertex``), which has no ``zx_legs`` entry of
    its own, so a map built from ``zx_legs`` alone misses every T tip.  A leaf phase sits
    on the measured vertex itself, ``zx_legs[0][3]``.
    """
    if str(op.get("kind")) != "phase_meas":
        return None
    if op.get("angle_basis"):
        tip = op.get("tip_vertex")
        if tip is None:
            raise FlowError(f"{op.get('name')!r}: a gadget phase record with no tip_vertex")
        return int(tip)
    legs = op.get("zx_legs") or ()
    if len(legs) != 1:
        raise FlowError(f"{op.get('name')!r}: a leaf phase record with {len(legs)} zx_legs, not 1")
    return int(legs[0][3])


def record_class(op: Mapping[str, Any], model: "zx.BaseGraph") -> str:
    """Classify one phase record by the AUTHORITATIVE angle -- the model's, not the raw.

    The record's ``raw`` text carries an angle too, but the saved model is what the
    equivalence proof covered, so the model's ``Fraction`` is the one that decides.  A
    record naming a vertex the model does not have is ``UNKNOWN``, not Clifford.
    """
    v = record_angle_vertex(op)
    if v is None:
        return CLIFFORD  # not a phase record: it realises no rotation at all
    if v not in model.vertex_set():
        return UNKNOWN
    return classify_phase(model.phase(v))


# ---------------------------------------------------------------- preparation (tiers)


@dataclass(frozen=True)
class Prepared:
    """A gflow-ready graph plus exactly what it cost to get there."""

    graph: Any
    tier: str
    #: the ``(layer, corrections)`` gflow already found, so no caller recomputes it
    flow: Any
    #: every non-boundary vertex the saved model had
    original: frozenset[int]
    #: originals still present, by their ORIGINAL ids
    kept: frozenset[int]
    #: ``fused-away id -> the id it now lives in``, fully compressed.  Tier 1 leaves this
    #: empty.  Every original is either in ``kept``, a key here, or in ``lost``.
    survivors: dict[int, int]
    #: originals the preparation consumed outright.  Only ever H_BOXes, which
    #: ``from_hypergraph_form`` folds into Hadamard edges, and never one the schedule
    #: names -- :func:`prepare` refuses in either other case.
    lost: frozenset[int]
    notes: tuple[str, ...] = ()

    def root(self, v: int) -> int:
        """Where model vertex ``v`` lives in the prepared graph."""
        return self.survivors.get(v, v)


def _recolour(model_graph: "zx.BaseGraph") -> Any:
    """Tier 1: ``clone`` -> ``from_hypergraph_form`` -> ``to_gh``.  Preserves vertex ids.

    Use ``clone()``, never ``copy()``: pyzx's ``copy()`` renumbers to consecutive ids,
    and saved models have gaps in their ids, so every ``zx_legs`` vertex would silently
    name the wrong spider.
    """
    g = model_graph.clone()
    # H_BOXes fold into Hadamard edges; X spiders recolour to Z with their edges toggled.
    # Neither deletes a vertex that carries a phase, so ids survive.
    from_hypergraph_form(g)
    to_gh(g)
    return g


def _plain_internal_edges(g: "zx.BaseGraph") -> int:
    """How many SIMPLE edges join two non-boundary vertices.

    gflow reads ADJACENCY only, never edge types: on a diagram with a plain edge between
    two spiders it returns the flow of a DIFFERENT diagram (one where that wire is a
    Hadamard edge), which can be a flow with fewer dependencies, or a flow at all where
    the real diagram has none.  Tier 1 therefore stands only when this is zero.
    """
    boundary = set(g.inputs()) | set(g.outputs())
    n = 0
    for e in g.edges():
        a, b = g.edge_st(e)
        if a in boundary or b in boundary:
            continue
        if g.edge_type(e) == EdgeType.SIMPLE:
            n += 1
    return n


def _fuse_to_graph_like(g: "zx.BaseGraph") -> dict[int, int]:
    """Tier 2: fuse the diagram into graph-like form, RECORDING where each id went.

    After tier 1 every interior vertex is Z; what blocks gflow is SIMPLE edges where
    graph-like form wants Hadamard ones.  A simple edge between two Z spiders means they
    ARE one spider (on a Shelob model, mostly pieces ``passes.py`` split apart), so
    fusing loses nothing.

    Returns ``{fused-away id: surviving id}``, fully compressed; the smaller id always
    survives, so the map is stable.  The caller lifts the schedule's spans through it: a
    group's outcome is known after its LAST member's last record and its basis is needed
    at its FIRST member's first.

    Do not expand instead (``Z -H- (0) -H- Z``): the inserted spiders are extra measured
    vertices, so gflow would return the flow of a different pattern.
    """
    survivors: dict[int, int] = {}
    boundary = set(g.inputs()) | set(g.outputs())

    def root(v: int) -> int:
        while v in survivors:
            v = survivors[v]
        return v

    def partner(v: int) -> int | None:
        """A fusable neighbour of ``v``, or None."""
        if v in boundary or g.type(v) != VertexType.Z:
            return None
        for e in g.incident_edges(v):
            if g.edge_type(e) != EdgeType.SIMPLE:
                continue
            a, b = g.edge_st(e)
            other = b if a == v else a
            if other == v or other in boundary or g.type(other) != VertexType.Z:
                continue
            return other
        return None

    # A worklist, not a rescan: a fusion can only create new fusable edges at the
    # survivor.  Each simple-Z-Z component collapses to its minimum id either way.
    work = [v for v in g.vertices() if v not in boundary]
    while work:
        v = work.pop()
        if v not in g.vertex_set():
            continue
        other = partner(v)
        if other is None:
            continue
        keep, drop = (v, other) if v < other else (other, v)
        g.set_phase(keep, (g.phase(keep) + g.phase(drop)) % 2)
        # rewire drop's other edges onto keep through pyzx's own edge table, which
        # applies the Hopf and spider laws to the parallel edges this creates
        etab: dict[tuple[int, int], list[int]] = {}
        for inc in list(g.incident_edges(drop)):
            a, b = g.edge_st(inc)
            end = b if a == drop else a
            if end in (drop, keep):
                continue  # the fusing edge itself, and any self-loop, are scalars here
            key = (keep, end) if keep < end else (end, keep)
            slot = etab.setdefault(key, [0, 0])
            slot[0 if g.edge_type(inc) == EdgeType.SIMPLE else 1] += 1
        g.remove_vertex(drop)
        g.add_edge_table({k: (n[0], n[1]) for k, n in etab.items()})
        survivors[drop] = keep
        work.append(keep)
    return {v: root(v) for v in survivors}


def assert_injections_survive(g: Any, survivors: Mapping[int, int],
                              injections: Iterable[int]) -> None:
    """Refuse unless every injection still has its own non-Clifford home after fusing.

    Two injections sharing a home would ADD (T + T = S) and vanish from the order; an
    injection fused into a cancelling phase (T into 7/4) is the same failure seen from
    the angle side.
    """
    homes: dict[int, list[int]] = {}
    for v in sorted(int(x) for x in injections):
        homes.setdefault(survivors.get(v, v), []).append(v)
    merged = {home: vs for home, vs in homes.items() if len(vs) > 1}
    if merged:
        home, vs = sorted(merged.items())[0]
        raise FlowError(
            f"fusing merged {sum(len(v) for v in merged.values())} injections into "
            f"{len(merged)} vertices (e.g. {vs} -> {home}); their angles would add and "
            "the order could no longer tell them apart"
        )
    present = g.vertex_set()
    for home, vs in homes.items():
        if home not in present or not not_known_clifford(g.phase(home)):
            raise FlowError(
                f"injection {vs[0]} is no longer non-Clifford after fusing (it lives in "
                f"{home}); its magic state would be invisible to the order"
            )


def prepare(model_graph: "zx.BaseGraph", *, focus: bool = False, required: Iterable[int] = (),
            injections: Iterable[int] = ()) -> Prepared:
    """Tier the saved model into something gflow can read, or refuse.

    Tier 1 (``TIER_RECOLOUR``) is used wherever the recoloured diagram is already
    graph-like (no plain edge between two spiders, :func:`_plain_internal_edges`) AND
    yields a Pauli flow; tier 2 (``TIER_FUSE``) fuses into graph-like form, recording the
    id map; tier 3 (``TIER_REFUSE``) raises :class:`FlowError`.  Never a quiet subset.
    The graph-like guard is what keeps tier 1 honest: gflow ignores edge types, so on a
    diagram with plain spider-spider edges it would silently judge another diagram.

    ``required`` is the set of vertices the SCHEDULE names; ``injections`` the subset
    that carry a non-Clifford angle.  Tier 2 refuses on a lost vertex that is not an
    H_BOX (``from_hypergraph_form`` folds H_BOXes into Hadamard edges), a schedule-named
    H_BOX, or a failed :func:`assert_injections_survive`.
    """
    boundary = set(model_graph.inputs()) | set(model_graph.outputs())
    original = frozenset(v for v in model_graph.vertices() if v not in boundary)
    hboxes = frozenset(v for v in original if model_graph.type(v) == VertexType.H_BOX)
    need = frozenset(int(v) for v in required)
    tees = frozenset(int(v) for v in injections)
    notes: list[str] = []

    def _folded(tier: str, g: Any, survivors: Mapping[int, int]) -> frozenset[int]:
        lost = frozenset(original - set(g.vertices()) - set(survivors))
        strays = lost - hboxes
        if strays:
            raise FlowError(
                f"{tier} lost {len(strays)} model vertices that are not H_BOXes "
                f"({sorted(strays)[:8]}); the namespace no longer matches the schedule, "
                "so no ordering claim is made"
            )
        scheduled = lost & need
        if scheduled:
            raise FlowError(
                f"{tier} folded {len(scheduled)} H_BOX(es) the schedule names "
                f"({sorted(scheduled)[:8]}); those events would be invisible to the "
                "order, and a subset must never be checked quietly"
            )
        return lost

    g = _recolour(model_graph)
    folded = _folded(TIER_RECOLOUR, g, {})
    if folded:
        notes.append(f"tier 1 folded {len(folded)} H_BOX(es) into Hadamard edges")
    kept = original - folded
    plain = _plain_internal_edges(g)
    if plain == 0:
        found = gflow(g, pauli=True, focus=focus)
        if found is not None:
            return Prepared(g, TIER_RECOLOUR, found, original, kept, {}, folded, tuple(notes))
    else:
        notes.append(
            f"tier 1 skipped: {plain} plain edge(s) between spiders remain after "
            "recolouring, and gflow would read them as Hadamard edges"
        )
    g = _recolour(model_graph)
    survivors = _fuse_to_graph_like(g)
    notes.append(
        f"tier 2 fused {len(survivors)} spiders into their neighbours to reach "
        "graph-like form; the schedule's spans are lifted through the survivor map"
    )
    folded = _folded(TIER_FUSE, g, survivors)
    assert_injections_survive(g, survivors, tees)
    kept = original - folded - set(survivors)
    left = _plain_internal_edges(g)
    if left:
        raise FlowError(
            f"{left} plain edge(s) between spiders survive fusion; the diagram is not "
            "graph-like and its flow would be misread, so no ordering claim is made"
        )
    found = gflow(g, pauli=True, focus=focus)
    if found is None:
        raise FlowError(
            f"no Pauli flow after tier 2 ({len(survivors)} spiders fused): this diagram "
            "admits no deterministic measurement order, so no ordering claim can be made "
            "about it"
        )
    return Prepared(g, TIER_FUSE, found, original, kept, dict(survivors), folded,
                    tuple(notes))


# ---------------------------------------------------------------- the order (ported)


def build_order(g: Any, *, focus: bool = False, non_clifford: Iterable[int] | None = None,
                ignore: Iterable[int] = (), flow: Any = None,
                keep_edges: bool = False) -> dict[str, Any]:
    """The T->T dependency DAG for one diagram, with its invariants checked.

    ``pyzx.gflow.gflow(g, pauli=True)`` returns ``(layer, corrections)``.  ``pauli=True``
    is required: plain gflow returns None on a diagram with phase gadgets.  The ``layer``
    function alone is not a time order -- Pauli flow exempts Pauli-measured vertices, so
    correction sets point both ways.

    What binds is the sub-relation between NON-CLIFFORD vertices: measuring ``v``
    applies X on ``g(v)`` and Z on ``Odd(g(v))``, and either one landing on a later
    non-Clifford vertex shifts its angle.  The relation is direct (angles depend on RAW
    outcomes), so no transitive closure is taken.  This fails loud if the relation is
    ever cyclic or not directed toward higher layers.

    ``focus`` selects focused Pauli flow, a different, equally valid order (see
    :func:`compare_variants`).  A verdict means "respects the order of THIS flow", and is
    only sound if the control layer applies that flow's corrections.

    Restricting both ends to non-Clifford vertices leaves this relation nearly empty on
    gadget-form diagrams (every T is a tip hanging off a Clifford hub), so it is NOT the
    gate; :func:`dependency_edges` is.

    ``non_clifford`` overrides the set derived from ``g.phase`` (the saved model is the
    authority on an angle).  ``flow`` reuses an already computed ``(layer, corrections)``.

    ``keep_edges``: return the edge list (``"edges"``) and successor sets; otherwise only
    ``"edge_count"`` -- a long Clifford+T circuit has ~10^7 T->T edges (n^2: the order is
    nearly total), and the gate never reads them.  Acyclicity needs no successor map when
    every edge points to a strictly higher layer (checked per edge below); only an edge
    with an unlayered endpoint falls back to building one.  The transitive closure is no
    longer kept (it was n^2/2 set entries and only :func:`violations` read it).

    NOTE: not proved -- that Pauli flow's handling of Pauli-measured vertices never
    absorbs a dependency counted here.  A stabilizer-level simulation would settle it.
    """
    res = flow if flow is not None else gflow(g, pauli=True, focus=focus)
    if res is None:
        raise FlowError(
            "no Pauli flow: this diagram admits no deterministic measurement order, "
            "so no ordering claim can be made about it"
        )
    layer, corr = res
    boundary = set(g.inputs()) | set(g.outputs())
    if non_clifford is None:
        nonclif = {v for v in g.vertices() if v not in boundary and not_known_clifford(g.phase(v))}
    else:
        present = g.vertex_set()
        nonclif = {v for v in non_clifford if v not in boundary and v in present}
    measured = {v for v in g.vertices() if v not in boundary} - set(ignore)
    targets = nonclif

    edges: list[tuple[Any, Any]] | None = [] if keep_edges else None
    edge_count = wrong_way = ties = unlayered = 0
    for v in nonclif:
        # Measuring v applies X on g(v) AND Z on Odd(g(v)); both shift a later
        # non-Clifford angle -- (-1)^sx * alpha + sz * pi -- so both are dependencies.
        gv = corr.get(v, set())
        lv = layer.get(v)
        for u in ((gv | odd_neighbourhood(g, gv)) & targets) - {v}:
            edge_count += 1
            if edges is not None:
                edges.append((v, u))
            lu = layer.get(u)
            if lu is None or lv is None:
                unlayered += 1
            elif lu < lv:
                wrong_way += 1
            elif lu == lv:
                ties += 1
    if wrong_way or ties:
        # If this ever breaks, the order is not what this module claims and must not
        # be used to accuse a schedule.
        raise FlowError(
            f"the non-Clifford correction relation is not consistently directed "
            f"({wrong_way} toward lower layers, {ties} ties); the ordering assumption "
            "this check rests on does not hold for this diagram"
        )

    succ: dict[Any, set] | None = None
    if keep_edges or unlayered:
        # every layered edge points strictly up, so only an unlayered one can close a
        # cycle; then (or when asked for the edges) build the successor map and check
        succ = {}
        for v in nonclif:
            gv = corr.get(v, set())
            for u in ((gv | odd_neighbourhood(g, gv)) & targets) - {v}:
                succ.setdefault(v, set()).add(u)
        _assert_acyclic(succ)
    return {
        "layer": layer,
        "successors": succ,
        "non_clifford": nonclif,
        "targets": targets,
        "edges": edges,
        "edge_count": edge_count,
        "measured": measured,
        "corrections": corr,
        "wrong_way": wrong_way,
        "ties": ties,
        "arm": ARM_PAULI_FOCUS if focus else ARM_PAULI,
        "pyzx": PYZX_VERSION,
    }


@dataclass(frozen=True)
class Dependencies:
    """Which raw outcomes each measured vertex's corrected angle is a function of.

    The relation the gate uses.  In the measurement calculus ``v`` is measured at

        alpha'_v = (-1)^(s^x_v) * alpha_v + s^z_v * pi,
        s^x_v = XOR of s_u over { u : v in g(u) },
        s^z_v = XOR of s_u over { u : v in Odd(g(u)) }

    -- sums of RAW outcomes, so there is no transitive closure.  The TARGET must be
    non-Clifford (a Pauli on a Clifford measurement is absorbed by the frame); the
    SOURCE need not be, since a Clifford vertex's outcome shifts a later T's angle just
    the same.  This matters because the router may place a Clifford merge after a T
    that depends on it.

    ``to_injection`` maps a non-Clifford target to the outcomes it waits on -- these
    FAIL when the schedule does not separate them.  ``to_clifford`` does the same for
    Clifford targets (the "Clifford stretch"), counted and printed, never failed.
    """

    to_injection: dict[int, set[int]]
    to_clifford: dict[int, set[int]]
    sources: int
    non_clifford: frozenset[int]

    @property
    def edges_injection(self) -> int:
        return sum(len(s) for s in self.to_injection.values())

    @property
    def edges_clifford(self) -> int:
        return sum(len(s) for s in self.to_clifford.values())


def dependency_edges(g: Any, flow: Any, *, non_clifford: Iterable[int]) -> Dependencies:
    """Build :class:`Dependencies` from one ``(layer, corrections)`` gflow.

    ``g`` is the PREPARED graph and ``non_clifford`` its non-Clifford vertices by
    prepared id (the caller lifts the saved model's set through
    :attr:`Prepared.survivors`).  Tier 1 keeps the vertex set and tier 2 only fuses, so
    every vertex here is a real measurement.
    """
    _layer, corr = flow
    boundary = set(g.inputs()) | set(g.outputs())
    measured = {v for v in g.vertices() if v not in boundary}
    nonclif = {v for v in non_clifford if v in measured}

    to_injection: dict[int, set[int]] = {}
    to_clifford: dict[int, set[int]] = {}
    for u in measured:
        gu = corr.get(u, set())
        if not gu:
            continue
        if _is_identity(g, u):
            continue
        # X on g(u), Z on Odd(g(u)): both shift a later angle, so both are dependencies.
        for v in ((gu | odd_neighbourhood(g, gu)) & measured) - {u}:
            (to_injection if v in nonclif else to_clifford).setdefault(v, set()).add(u)
    return Dependencies(to_injection, to_clifford, len(measured), frozenset(nonclif))


def _is_identity(g: Any, v: int) -> bool:
    """A phase-free degree-2 spider: a WIRE, so it has no outcome and is not a producer.

    gflow gives every non-output vertex a correction set, but in lattice surgery a
    degree-2 phase-free spider (``H.H = I``) is routed straight through and nothing is
    measured.  Skipping these makes ``Coverage.untimed_dependencies`` 0 by construction,
    so a non-zero value is a real unrecorded outcome.  An identity can still be a
    consumer target (counted as Clifford stretch).
    """
    return g.phase(v) == 0 and len(list(g.neighbors(v))) == 2



def _assert_acyclic(succ: dict[Any, set]) -> None:
    colour: dict[Any, int] = {}
    stack: list[tuple[Any, Iterable]] = []
    for root in list(succ):
        if colour.get(root):
            continue
        stack.append((root, iter(succ.get(root, ()))))
        colour[root] = 1
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                colour[node] = 2
                stack.pop()
                continue
            if colour.get(nxt) == 1:
                raise FlowError(
                    f"the non-Clifford dependency relation has a cycle through {nxt}; "
                    "it cannot be a schedule order"
                )
            if colour.get(nxt) is None:
                colour[nxt] = 1
                stack.append((nxt, iter(succ.get(nxt, ()))))


def _transitive(succ: dict[Any, set], nodes: set) -> dict[Any, set]:
    """Full reachability, so "same timestep" can be tested for indirect dependence too."""
    out: dict[Any, set] = {}

    def walk(n):
        if n in out:
            return out[n]
        seen: set = set()
        out[n] = seen  # placed before recursion; the graph is acyclic
        for m in succ.get(n, ()):
            seen.add(m)
            seen |= walk(m)
        return seen

    for n in nodes:
        walk(n)
    return out


def violations(order: dict[str, Any], slots: dict[int, list]) -> list[dict]:
    """Pairs scheduled together that the order says must be separated.

    ``slots`` maps a timestep to the non-Clifford vertices measured in it.  A pair is a
    violation when one is reachable from the other.  The gate uses
    :func:`violations_over_time` instead, which also catches a producer scheduled AFTER
    its consumer.
    """
    succ = order.get("successors")
    if succ is None:
        raise ValueError("violations() needs build_order(..., keep_edges=True)")
    reach = _transitive(succ, set(order["non_clifford"]) | set(order["targets"]))
    out = []
    for t, vs in sorted(slots.items()):
        vs = list(vs)
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                if b in reach.get(a, ()):
                    out.append({"timestep": t, "before": a, "after": b})
                elif a in reach.get(b, ()):
                    out.append({"timestep": t, "before": b, "after": a})
    return out


def compare_variants(g: Any, *, non_clifford: Iterable[int] | None = None) -> dict[str, Any]:
    """Build the order BOTH ways and report what actually differs.

    The two results have the same shape, and often the same layer function; only the
    correction sets differ, so the difference has to be computed deliberately.

    Neither is more correct: each is valid provided the control applies THAT flow's
    corrections.  Non-focused keeps small correction sets whose odd neighbourhood
    splashes onto other measured vertices (cascading corrections); focused enlarges each
    set until it is self-contained.  Dependency counts differ in both directions, and so
    can the verdict on a routed schedule, which is why the arm is named on every verdict
    (see :func:`_other_arm`).
    """
    out: dict[str, Any] = {}
    for tag, kw in ((ARM_PAULI, {}), (ARM_PAULI_FOCUS, {"focus": True})):
        try:
            out[tag] = build_order(g, non_clifford=non_clifford, keep_edges=True, **kw)
        except FlowError as exc:
            out[tag] = {"error": str(exc)}
    a, b = out[ARM_PAULI], out[ARM_PAULI_FOCUS]
    if "error" in a or "error" in b:
        return out
    ea, eb = set(a["edges"]), set(b["edges"])
    out["difference"] = {
        "edges_pauli": len(ea),
        "edges_focus": len(eb),
        "shared": len(ea & eb),
        "only_pauli": len(ea - eb),
        "only_focus": len(eb - ea),
        "layers_identical": a["layer"] == b["layer"],
        # The safe order when the correction strategy is not yet chosen.
        "both_respect_layer_order": True,
    }
    return out


# ---------------------------------------------------------------- the schedule side


@dataclass(frozen=True)
class Span:
    """When a model vertex is measured: its first touch and its last.

    A spider split across timesteps (``_pN`` partials) is realised by several records.
    Its OUTCOME is known after the LAST (``last``); its BASIS is fixed at the FIRST
    (``first``).  So ``v -> u`` is respected only when ``last(v) < first(u)``.  A
    two-step leg's concluding merge is one of its HUB's records: the concluding merge's bit decides
    the hub's correction (``hub_flip``), so the hub's outcome lands with it.
    """

    first: int
    last: int
    #: the BASE names of the records that realise it (``_pN``/``_cQ`` stripped), so two
    #: partials of one spider read as one record rather than two
    records: tuple[str, ...]
    #: ``(full record name, via)`` for every touch in the ``last`` slice (``VIA_*``): what
    #: a same-step consumer's ``fixup_reads`` has to name
    last_touches: tuple[tuple[str, str], ...] = ()
    #: the slice a patch life's end-of-life readout lands on this vertex
    #: (:func:`readout_dates`), ``None`` when no life ends on it.  Never later than ``last``.
    life_end: int | None = None


def readout_dates(doc: Mapping[str, Any]) -> dict[int, tuple[int, str]] | None:
    """``model vertex -> (slice, record)``: where every end-of-life readout lands, or
    ``None`` for a document with no ``lives`` block.

    THE READOUT-TIMING RULE.  A patch life that ends in a readout (``lives[*].end``,
    kind ``readout``) is read out in the slice of its LAST RECORD, ``end.t``: a
    single-patch readout takes no timestep, so its bit is known when that operation
    finishes, like a merge outcome of that slice.  It is NOT dated at the next life's
    ``reinit``, which only says where the fresh patch is prepared.  The bit lands on the
    life's last MEASURING vertex in wire order (``translation.lives``: the readout fuses
    into that merge's spider).

    The slice is read off the RECORDS (the life's last one), not copied from ``end.t``:
    the block only says which lives end in a readout.  On a valid document the two are
    equal (``validate_routed`` refuses a stale block; ``tests/test_flow_order.py`` pins the
    equality on the fixtures), and a document whose slices were moved is still dated by
    where its records now are.  ``record`` is that last record's name.
    """
    lives = doc.get("lives")
    if lives is None:
        return None
    events = life_events([step["operations"] for step in doc["timesteps"]])
    out: dict[int, tuple[int, str]] = {}
    for life in lives:
        end = life["end"]
        if end.get("kind") != "readout":
            continue
        key = (int(life["q"]), str(life["line"]), int(life["life"]))
        where = f"q{key[0]} {key[1]} life {key[2]}"
        mine = sorted(events.get(key, ()), key=lambda e: e[0])
        if not mine:
            raise FlowError(f"{where} ends in a readout but no record touches it")
        t, name = mine[-1][0], mine[-1][1]
        measured = [e for e in sorted(mine, key=lambda e: e[4]) if e[3] is not None]
        if not measured:
            raise FlowError(f"{where} ends in a readout but no leg of it measures, so the "
                            "readout has no basis and no vertex to land on")
        vertex = int(measured[-1][2])
        if vertex not in out or t > out[vertex][0]:
            out[vertex] = (t, str(name))
    return out


def schedule_spans(doc: Mapping[str, Any]) -> tuple[dict[int, Span], Counter]:
    """``model vertex -> Span`` for every vertex the schedule measures, plus a census.

    Walks EVERY record: each ``zx_legs`` entry names a measured vertex, and a gadget's
    ``phase_meas`` also names its ``tip_vertex``.  Timesteps are
    ``enumerate(doc["timesteps"])`` indices, never ``step["timestep"]`` (as in
    ``verify_zx``).

    A split spider's hub is re-listed on each continuation record, so records are deduped
    on ``(record_base, q, line, life, vertex)``: the span still stretches over every
    partial, but the vertex is counted once.

    A ``concluding_merge`` (a two-step leg's concluding merge) names only its TARGET in
    ``zx_legs``, yet its merge bit flips the HUB.  So it also touches the hub vertex of
    its owner record (the owner's first ``raw`` leg, the star centre): the hub's span
    ends at its last concluding merge, not at the hub merge.  Without this a T injected on the
    hub's patch in the concluding merge's slice (or before it) reads as strictly later.  Its
    own ``zx_legs`` entries (one target, or every target of a ``--group-cross-legs``
    group) are touched :data:`VIA_TARGET`: the kept cell's readout flips them.

    A patch life's END-OF-LIFE readout has no record; :func:`readout_dates` dates it at
    the life's last record and names the vertex it lands on (``Span.life_end``).  Where
    that is later than every record of the vertex -- another vertex's concluding merge landed on
    the patch after it -- the vertex's ``last`` moves to the readout, touched
    :data:`VIA_LIFE_END`.  Census: ``readout_vertices``, ``readout_later_than_records``,
    and ``lives_block_missing`` for a document that cannot say.
    """
    seen: set[tuple[str, int, str, int, int]] = set()
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    records: dict[int, list[str]] = {}
    last_touches: dict[int, set[tuple[str, str]]] = {}
    census: Counter = Counter()
    # record name -> that record, for a concluding merge to find its owner's hub.  Collected
    # first: a concluding merge's date does not depend on where its owner sits in the walk.
    owners: dict[str, Mapping[str, Any]] = {
        op_name(op): op
        for step in doc["timesteps"]
        for op in step["operations"]
        if str(op.get("kind")) != CORRIDOR_KIND
    }

    def touch(v: int, t: int, name: str, via: str) -> None:
        first[v] = t if v not in first else min(first[v], t)
        if v not in last or t > last[v]:
            last_touches[v] = set()
        last[v] = t if v not in last else max(last[v], t)
        if t == last[v]:
            last_touches[v].add((name, via))
        records.setdefault(v, []).append(record_base(name))

    def owner_hub(name: str) -> int:
        """The model vertex of the hub of ``name``'s owner record."""
        owner_name, _q = corridor_owner(name)
        owner = owners.get(owner_name)
        if owner is None:
            raise FlowError(f"{name}: concluding merge without its owner record {owner_name!r}")
        legs = legs_from_raw(str(owner.get("raw") or ""))
        if not legs:
            raise FlowError(f"{owner_name}: owner of {name} has no raw legs, so its hub is unknown")
        hub_q = int(legs[0][0])
        hubs = {int(leg[3]) for leg in owner.get("zx_legs") or () if int(leg[0]) == hub_q}
        if len(hubs) != 1:
            raise FlowError(
                f"{owner_name}: hub q{hub_q} of concluding merge {name} names {len(hubs)} model "
                f"vertices in zx_legs, not 1"
            )
        return hubs.pop()

    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            name = op_name(op)
            base = record_base(name)
            is_concluding = str(op.get("kind")) == CORRIDOR_KIND
            if is_concluding:
                census["concluding_merge_hubs"] += 1
                touch(owner_hub(name), t, name, VIA_HUB)
            # a concluding merge's own legs are its targets; any other record's are plain legs
            via = VIA_TARGET if is_concluding else VIA_LEG
            for leg in op.get("zx_legs") or ():
                q, line, life, vertex = int(leg[0]), str(leg[1]), int(leg[2]), int(leg[3])
                census["legs"] += 1
                key = (base, q, line, life, vertex)
                if key in seen:
                    census["legs_deduped"] += 1
                    # still widen the span: the outcome lands at the LAST partial
                    touch(vertex, t, name, via)
                    continue
                seen.add(key)
                touch(vertex, t, name, via)
            tip = record_angle_vertex(op)
            if tip is not None and str(op.get("kind")) == "phase_meas" and op.get("angle_basis"):
                census["tips"] += 1
                key = (base, -1, "tip", -1, tip)
                if key in seen:
                    census["tips_deduped"] += 1
                else:
                    seen.add(key)
                touch(tip, t, name, VIA_TIP)

    # end-of-life readouts: dated at the life's last record (the readout-timing rule)
    readouts = readout_dates(doc)
    life_end: dict[int, int] = {}
    if readouts is None:
        census["lives_block_missing"] = 1
    else:
        for v, (t, name) in readouts.items():
            if v not in last:
                raise FlowError(f"a life's readout lands on vertex {v}, which no record measures")
            census["readout_vertices"] += 1
            life_end[v] = t
            if t > last[v]:
                # not ``touch``: the record belongs to another vertex of the patch, and
                # listing it here would read as a co-measurement
                census["readout_later_than_records"] += 1
                last[v] = t
                last_touches[v] = {(name, VIA_LIFE_END)}

    census["vertices"] = len(first)
    return (
        {v: Span(first[v], last[v], tuple(records[v]), tuple(sorted(last_touches[v])),
                 life_end.get(v))
         for v in first},
        census,
    )


def lift_spans(spans: Mapping[int, Span],
               survivors: Mapping[int, int]) -> tuple[dict[int, Span], dict[int, set[int]]]:
    """Move the schedule's spans onto the PREPARED graph's vertices.

    Tier 2 fuses pieces of one logical spider into one prepared vertex; the group's
    outcome is known after its LAST member's last record, its basis is needed at its
    FIRST member's first.

    Returns the lifted spans and ``{prepared vertex: {model vertices it now holds}}``, so
    the collapse is reportable rather than silent.
    """
    groups: dict[int, set[int]] = {}
    for v in spans:
        groups.setdefault(survivors.get(v, v), set()).add(v)
    lifted = {}
    for home, members in groups.items():
        last = max(spans[m].last for m in members)
        lifted[home] = Span(
            min(spans[m].first for m in members),
            last,
            tuple(sorted({r for m in members for r in spans[m].records})),
            tuple(sorted({x for m in members if spans[m].last == last
                          for x in spans[m].last_touches})),
            max((spans[m].life_end for m in members if spans[m].life_end is not None),
                default=None),
        )
    return lifted, groups


def schedule_injections(doc: Mapping[str, Any], model: "zx.BaseGraph") -> dict[int, str]:
    """``vertex -> classification`` for every phase record the schedule carries.

    ``NON_CLIFFORD`` and ``UNKNOWN`` entries are the injections -- the places a Pauli
    byproduct becomes a real S and the frame must already be known.  ``UNKNOWN`` is in
    there on purpose: an angle we cannot read is one we cannot clear.
    """
    out: dict[int, str] = {}
    for step in doc["timesteps"]:
        for op in step["operations"]:
            if str(op.get("kind")) != "phase_meas":
                continue
            v = record_angle_vertex(op)
            if v is None:
                continue
            klass = record_class(op, model)
            prev = out.get(v)
            # two records on one tip: keep the stricter reading
            out[v] = klass if prev is None or prev is CLIFFORD else prev
    return out


def schedule_fixup_reads(doc: Mapping[str, Any]) -> dict[int, set[tuple[str, str]]]:
    """``angle vertex -> {(record name, role)}``: the bits each injection's fix-up reads,
    from its ``phase_meas`` records' ``fixup_reads`` (``translation.fixup_reads``)."""
    out: dict[int, set[tuple[str, str]]] = {}
    for step in doc["timesteps"]:
        for op in step["operations"]:
            reads = op.get(FIXUP_READS_KEY)
            if not reads:
                continue
            v = record_angle_vertex(op)
            if v is None:
                raise FlowError(f"{op_name(op)}: {FIXUP_READS_KEY} on a record that is not a phase record")
            out.setdefault(v, set()).update((str(name), str(role)) for name, role in reads)
    return out


def recorded_same_step(failures: Iterable[dict], spans: Mapping[int, Span],
                       reads: Mapping[int, set[tuple[str, str]]]) -> list[dict]:
    """``failures`` with each SAME-STEP one checked against its consumer's record.

    ``reads`` is keyed by the consumer as ``failures`` names it.  A same-step dependency
    stays :data:`FLOW_SAME_STEP` only when every record that lands the producer's
    outcome in that slice is a concluding merge -- flipping its hub or one of its targets -- and
    the consumer's ``fixup_reads`` names that concluding merge's bit for that side
    (:data:`SAME_STEP_ROLE`: ``merge_bit`` for the hub, ``readout`` for a target);
    anything else is :data:`FLOW_SAME_STEP_UNRECORDED`, which FAILS.  The two sides are
    not interchangeable: a record naming only ``merge_bit`` does not cover a target.
    """
    out: list[dict] = []
    for v in failures:
        if v["category"] != FLOW_SAME_STEP:
            out.append(v)
            continue
        touches = spans[v["producer"]].last_touches
        named = reads.get(v["consumer"], set())
        missing = sorted(name for name, via in touches
                         if via not in SAME_STEP_ROLE or (name, SAME_STEP_ROLE[via]) not in named)
        ok = bool(touches) and not missing
        out.append(dict(v, category=FLOW_SAME_STEP if ok else FLOW_SAME_STEP_UNRECORDED,
                        landed_by=[list(x) for x in touches], unrecorded=missing))
    return out


def phase_record_spans(doc: Mapping[str, Any]) -> dict[int, Span]:
    """``angle vertex -> Span`` over its ``phase_meas`` records ONLY.

    An injection's angle is applied when its phase record measures it, so that is where
    its corrected angle has to be known.  Other records on the same vertex (a joint that
    realises a CZ into it, e.g. a layer cut's leg into a predecessor's phase node) are
    Pauli measurements: a byproduct landing in or before them stays Pauli and the frame
    carries it to the phase record.  Dating the injection by its FIRST touch would report
    those as violations that do not exist.
    """
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    records: dict[int, list[str]] = {}
    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            v = record_angle_vertex(op)
            if v is None:
                continue
            first[v] = min(first.get(v, t), t)
            last[v] = max(last.get(v, t), t)
            records.setdefault(v, []).append(record_base(op_name(op)))
    return {v: Span(first[v], last[v], tuple(records[v])) for v in first}


def consumer_dates(spans: Mapping[int, Span], prepared: "Prepared",
                   injections: Iterable[int],
                   phase_spans: Mapping[int, Span] | None = None) -> dict[int, Span]:
    """Lifted spans with each INJECTION re-dated to its OWN phase record.

    ``phase_spans`` (:func:`phase_record_spans`) dates it by the phase record alone;
    without it the vertex's whole span is used, which starts at its first touch.
    Shared by the gate and the negative control, so both judge the same dates.
    """
    lifted, _groups = lift_spans(spans, prepared.survivors)
    out = dict(lifted)
    for v in injections:
        own = (phase_spans or {}).get(v) or spans.get(v)
        if own is not None:
            out[prepared.root(v)] = own
    return out


def violations_over_time(book: Mapping[int, set], spans: Mapping[int, Span],
                         *, consumer_spans: Mapping[int, Span] | None = None) -> list[dict]:
    """Every dependency in ``book`` that the schedule did not separate in time.

    ``book`` is ``consumer -> {producers}``.  A dependency is respected exactly when
    ``spans[producer].last < spans[consumer].first``; same slice is a violation (an
    outcome is not available to classical control within its own slice).  A vertex the
    schedule never measures has no span and is skipped -- :class:`Coverage` counts it.

    ``consumer_spans`` dates the consumer by its own measurement: after tier 2 fusing, an
    injection shares a home with other pieces whose records start earlier, and dating it
    by the group would report violations that do not exist.  A producer still dates by
    its group's LAST record.
    """
    out: list[dict] = []
    for consumer, producers in book.items():
        sc = (consumer_spans or spans).get(consumer)
        if sc is None:
            continue
        for producer in producers:
            sp = spans.get(producer)
            if sp is None:
                continue
            if sc.first <= sp.last:
                same_slice = sc.first == sp.last
                # A gadget's tip and its own leg share one ``phase_meas`` record: a
                # structural co-measurement, not a routing choice.  Still a
                # violation; reported apart.
                same_record = bool(set(sp.records) & set(sc.records))
                out.append({
                    "producer": producer,
                    "consumer": consumer,
                    "producer_last": sp.last,
                    "consumer_first": sc.first,
                    "same_slice": same_slice,
                    "same_record": same_record,
                    "category": (FLOW_CO_MEASURED if same_record
                                 else FLOW_SAME_STEP if same_slice else FLOW_EARLY),
                })
    out.sort(key=lambda d: (d["consumer_first"], d["producer"], d["consumer"]))
    return out


# ---------------------------------------------------------------- the verdict


@dataclass(frozen=True)
class Coverage:
    """What the check could SEE.  Ships with every verdict: a verdict without it is
    unreadable."""

    tier: str
    pyzx: str
    model_vertices: int
    model_checked: int
    schedule_vertices: int
    schedule_checked: int
    injections: int
    injections_checked: int
    non_clifford_in_order: int
    records: int
    records_deduped: int
    #: dependencies into an injection whose PRODUCER the schedule never measures, so they
    #: could not be timed at all.  See :attr:`untimed_note`.
    untimed_dependencies: int = 0
    timed_dependencies: int = 0

    def line(self) -> str:
        return (
            f"coverage: {self.tier} (pyzx {self.pyzx}); "
            f"checked {self.schedule_checked} of {self.schedule_vertices} schedule vertices, "
            f"{self.injections_checked} of {self.injections} injections, "
            f"{self.non_clifford_in_order} non-Clifford in the order; "
            f"{self.timed_dependencies} of "
            f"{self.timed_dependencies + self.untimed_dependencies} dependencies timed; "
            f"{self.records_deduped} of {self.records} records deduped as fission partials"
        )

    @property
    def untimed_note(self) -> str:
        """A dependency the schedule could not time.  Should be 0.

        Wires are not producers (:func:`_is_identity`), so a non-zero value means a model
        vertex that should have been measured and was not.
        """
        return (
            f"{self.untimed_dependencies} dependency(ies) into injections have a producer "
            "the schedule records no outcome for, and are NOT covered by the verdict -- "
            "ANOMALOUS, when wires stopped being producers (every untimed "
            "producer measured before that was a phase-free degree-2 spider)"
        )

    @property
    def blind(self) -> bool:
        """Whether the verdict rests on less than it names.

        Any injection, or any scheduled vertex, that is not in the prepared diagram makes
        the verdict a statement about a SUBSET.  A blind check refuses instead.
        """
        return (self.injections_checked < self.injections
                or self.schedule_checked < self.schedule_vertices)


@dataclass(frozen=True)
class FlowCheck:
    """The ordering layer's answer, with everything it rests on."""

    verdict: str
    detail: str
    coverage: Coverage
    #: violations whose CONSUMER is an injection.  These FAIL, except that a set made
    #: only of recorded SAME-STEP ones gives :data:`PASS_SAME_STEP`.
    failures: tuple[dict, ...] = ()
    #: violations whose consumer is a CLIFFORD measurement.  Counted, printed, never
    #: failed -- a Pauli landing on a Clifford measurement is absorbed by the frame.
    clifford_stretch: int = 0
    #: ``A-GFLOW: ...`` assumptions, in ``verify_zx``'s "text before the first colon" form
    assumptions: tuple[str, ...] = ()
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def category(self) -> str | None:
        """The worst violation category present (:data:`FLOW_CATEGORIES`); ``None`` when
        no dependency was violated.  ``same-step`` is the category of every
        :data:`PASS_SAME_STEP`: no injection is scheduled before its outcome exists."""
        return next((cat for cat in FLOW_CATEGORIES
                     if any(v["category"] == cat for v in self.failures)), None)

    def summary_lines(self) -> list[str]:
        # a FAIL names its worst category; PASS/same-step already says it
        tag = f" [{self.category}]" if self.category and self.verdict == FAIL_FLOW else ""
        lines = [f"flow: {self.verdict}{tag} -- {self.detail}", "  " + self.coverage.line()]
        if self.coverage.untimed_dependencies:
            lines.append("  " + self.coverage.untimed_note)
        if self.clifford_stretch:
            lines.append(
                f"  {self.clifford_stretch} Clifford-stretch violation(s) (informational: a "
                "Pauli landing on a Clifford measurement is absorbed by the frame)"
            )
        arm = self.stats.get("arm")
        if arm:
            lines.append(
                f"  correction sets: {self.stats.get('dependency_edges', 0)} edges into "
                f"injections, {self.stats.get('clifford_edges', 0)} into Clifford "
                f"measurements, {self.stats.get('t_to_t_edges', 0)} direct T->T, under "
                f"the {arm} arm (informational; the LAYER MAP, which decides the order, "
                "is focus-independent)"
            )
        other = self.stats.get("other_arm")
        if other and "error" not in other:
            lines.append(
                f"  the {other['arm']} arm would flag "
                f"{other.get('injections_flagged', 0)} injection(s) from "
                f"{other.get('dependency_edges', 0)} edges"
            )
        co = sum(1 for v in self.failures if v["same_record"])
        if co:
            lines.append(
                f"  of those, {co} are CO-MEASUREMENTS -- producer and consumer share one "
                "record (a gadget tip and its own leg), structural rather than a slot the "
                "router chose"
            )
        for v in self.failures[:6]:
            how = "co-measured with" if v["same_record"] else "depends on"
            label = "FAIL" if v["category"] != FLOW_SAME_STEP else "SAME-STEP"
            lines.append(
                f"  {label} [{v['category']}] vertex {v['consumer']} (injection) starts at "
                f"t{v['consumer_first']} but {how} vertex {v['producer']}, measured through "
                f"t{v['producer_last']}"
            )
        if len(self.failures) > 6:
            lines.append(f"  ... and {len(self.failures) - 6} more")
        return lines


def _other_arm(model: "zx.BaseGraph", spans: Mapping[int, Span],
               authoritative: Iterable[int], *, focus: bool) -> dict[str, Any]:
    """What the OTHER gflow arm would have said, so the arm-dependence is never silent.

    The two arms usually agree on the layer map but not on the dependency sets, and on a
    routed schedule (which is not ordered by layer) that can change the verdict.  Which
    producers a T names is arm-dependent, so the verdict is too; this makes the
    counterfactual printable beside it.
    """
    out: dict[str, Any] = {"arm": ARM_PAULI_FOCUS if focus else ARM_PAULI}
    tees = {v for v in authoritative if v in spans}
    try:
        other = prepare(model, focus=focus, required=set(spans), injections=tees)
    except FlowError as exc:
        out["error"] = str(exc)[:200]
        return out
    lifted, _groups = lift_spans(spans, other.survivors)
    deps = dependency_edges(
        other.graph, other.flow,
        non_clifford={other.root(v) for v in authoritative},
    )
    found = violations_over_time(deps.to_injection, lifted)
    out["tier"] = other.tier
    out["dependency_edges"] = deps.edges_injection
    out["violations_injection"] = len(found)
    out["injections_flagged"] = len({v["consumer"] for v in found})
    return out


def stamped_focus(doc: Mapping[str, Any]) -> bool:
    """The arm the router stamped into ``doc`` (``--pauli-flow nonfocused`` -> False); FOCUSED
    when it stamped none (``--pauli-flow off``).  ``check_flow``'s default, and
    ``verify_zx``'s name for that arm."""
    return str((doc.get("pauli_flow") or {}).get("variant") or "") != "nonfocused"


def check_flow(doc: Mapping[str, Any], model: "zx.BaseGraph", *,
               focus: bool | None = None, labels: Mapping[int, int | None] | None = None,
               compare: bool = False) -> FlowCheck:
    """Does this schedule measure every injection's dependencies before the injection?

    ``model`` is the SAVED model as a pyzx graph (``model_store.pruned_graph``); this
    function clones it.  ``labels`` (optional, ``verify_zx._Diagram.label``: D-vertex ->
    model vertex) is a TRIPWIRE: a model vertex ``verify_zx``'s diagram names that this
    walk did not reach makes the check refuse.

    Returns ``INCONCLUSIVE/unsupported`` with a reason for every named failure (no flow,
    a namespace mismatch, a lost vertex, a broken ordering assumption).  Unnamed failures
    propagate: a verdict invented from a traceback would be worse.
    """
    # WHICH ARM: judge a schedule against the arm it was routed for.  The router stamps
    # it into the schedule; an explicit ``focus=`` still wins.
    if focus is None:
        focus = stamped_focus(doc)
    spans, census = schedule_spans(doc)
    injections = schedule_injections(doc, model)
    injection_vs = {v for v, k in injections.items() if k is not CLIFFORD}
    boundary = set(model.inputs()) | set(model.outputs())
    model_vs = {v for v in model.vertices() if v not in boundary}

    def coverage(tier: str, checked: set[int], in_order: int,
                 timed: int = 0, untimed: int = 0) -> Coverage:
        return Coverage(
            tier=tier,
            pyzx=PYZX_VERSION,
            model_vertices=len(model_vs),
            model_checked=len(checked & model_vs),
            schedule_vertices=len(spans),
            schedule_checked=len(set(spans) & checked),
            injections=len(injection_vs),
            injections_checked=len(injection_vs & checked),
            non_clifford_in_order=in_order,
            records=int(census["legs"] + census["tips"]),
            records_deduped=int(census["legs_deduped"] + census["tips_deduped"]),
            timed_dependencies=timed,
            untimed_dependencies=untimed,
        )

    stray = set(spans) - model_vs
    if stray:
        # The IR and the model share ONE namespace, id for id.  A record naming a vertex
        # the model does not have means the two have come apart (a stale model file).
        return FlowCheck(
            INCONCLUSIVE_UNSUPPORTED,
            f"{len(stray)} scheduled vertices are not in the saved model "
            f"(e.g. {sorted(stray)[:6]}); the schedule and the model do not share a "
            "namespace, so no ordering claim is made",
            coverage(TIER_REFUSE, set(), 0),
        )

    if labels is not None:
        named = {int(v) for v in labels.values() if v is not None}
        missed = named - set(spans)
        if missed:
            return FlowCheck(
                INCONCLUSIVE_UNSUPPORTED,
                f"E1's diagram names {len(missed)} model vertices this walk never reached "
                f"(e.g. {sorted(missed)[:6]}); refusing rather than checking a subset",
                coverage(TIER_REFUSE, set(), 0),
            )

    # The AUTHORITATIVE non-Clifford set is the saved model's, read before any
    # preparation touched a phase -- the model is what the equivalence proof covered.
    authoritative = {v for v in model_vs if not_known_clifford(model.phase(v))}
    try:
        prepared = prepare(model, focus=focus, required=set(spans),
                           injections=injection_vs | (authoritative & set(spans)))
    except FlowError as exc:
        return FlowCheck(
            INCONCLUSIVE_UNSUPPORTED, f"{TIER_REFUSE}: {exc}",
            coverage(TIER_REFUSE, set(), 0),
        )

    # Everything from here on lives in the PREPARED graph's namespace: tier 2 fuses, so a
    # model vertex may share a home with others.  ``kept`` plus the survivor map covers
    # every original, which is what keeps coverage honest across the lift.
    lifted, groups = lift_spans(spans, prepared.survivors)
    nonclif_prepared = {prepared.root(v) for v in authoritative}
    try:
        order = build_order(prepared.graph, focus=focus, non_clifford=nonclif_prepared,
                            flow=prepared.flow)
    except FlowError as exc:
        return FlowCheck(
            INCONCLUSIVE_UNSUPPORTED, f"{prepared.tier}: {exc}",
            coverage(prepared.tier, set(prepared.kept), 0),
        )
    except RecursionError:
        # ``_transitive`` recurses once per chain link; a very deep T->T chain outruns
        # the interpreter's stack.  Named rather than left to look like a crash.
        return FlowCheck(
            INCONCLUSIVE_UNSUPPORTED,
            f"{prepared.tier}: the non-Clifford chain is deeper than the interpreter's "
            "recursion limit, so its transitive closure could not be built",
            coverage(prepared.tier, set(prepared.kept), 0),
        )
    deps = dependency_edges(prepared.graph, prepared.flow,
                            non_clifford=nonclif_prepared)

    timed = untimed = 0
    for consumer, producers in deps.to_injection.items():
        if consumer not in lifted:
            untimed += len(producers)
            continue
        for producer in producers:
            if producer in lifted:
                timed += 1
            else:
                untimed += 1

    # A model vertex is CHECKED when it has a home in the prepared graph -- itself, or the
    # vertex it fused into.  Only an H_BOX fold loses one, and ``prepare`` has already
    # refused if the schedule named it.
    checked = set(prepared.kept) | set(prepared.survivors)
    cov = coverage(prepared.tier, checked, len(deps.non_clifford), timed, untimed)
    collapsed = sum(1 for members in groups.values() if len(members) > 1)
    stats: dict[str, Any] = {
        "arm": order["arm"],
        "dependency_edges": deps.edges_injection,
        "clifford_edges": deps.edges_clifford,
        "t_to_t_edges": order["edge_count"],
        "layers": (max(order["layer"].values()) + 1) if order["layer"] else 0,
        "tier": prepared.tier,
        "fused_away": len(prepared.survivors),
        "schedule_groups": len(groups),
        "collapsed_groups": collapsed,
        "pyzx": PYZX_VERSION,
        "notes": list(prepared.notes),
    }
    if compare:
        stats["variants"] = compare_variants(
            prepared.graph, non_clifford=nonclif_prepared).get("difference")
        stats["other_arm"] = _other_arm(model, spans, authoritative, focus=not focus)

    assumptions = [
        "A-GFLOW: the order is the one implied by "
        f"{'focussed ' if focus else 'non-focussed '}Pauli flow; a schedule clean here "
        "could violate under the other arm, and soundness needs the control layer to "
        "apply THAT flow's corrections",
    ]
    # THE READOUT-TIMING RULE (``readout_dates``), named on every verdict
    stats["readout_vertices"] = int(census["readout_vertices"])
    stats["readout_later_than_records"] = int(census["readout_later_than_records"])
    if census["lives_block_missing"]:
        assumptions.append(
            "A-GFLOW: the schedule has no lives block, so no end-of-life readout is dated; "
            "every vertex is dated by its records alone"
        )
    else:
        assumptions.append(
            "A-GFLOW: a patch life that ends in a readout is read out in the slice of its "
            "last record (lives end.t; a single-patch readout takes no timestep), NOT at "
            f"the next life's reinit; {stats['readout_vertices']} vertices carry such a "
            f"readout, {stats['readout_later_than_records']} of them dated by it later "
            "than by their own records"
        )
    if untimed:
        assumptions.append(
            f"A-GFLOW: {untimed} dependency(ies) into injections could not be timed -- "
            "their producer is a model vertex the schedule records no outcome for "
            "(frame_contract.UNRECORDED_DRIVERS names two such drivers that have no "
            "record at all).  The verdict does not cover them"
        )
    if prepared.tier == TIER_FUSE:
        assumptions.append(
            f"A-GFLOW: the order was read off a FUSED diagram -- {len(prepared.survivors)} "
            f"spiders fused into their neighbours, collapsing {len(spans)} scheduled "
            f"vertices into {len(groups)} ({collapsed} groups hold more than one).  Each "
            "group is one ZX spider the layout cut into pieces, and its span runs from "
            "the first piece's first record to the last piece's last; no injection shares "
            "a group (prepare refuses that)"
        )

    if cov.blind:
        return FlowCheck(
            INCONCLUSIVE_UNSUPPORTED,
            f"{cov.injections - cov.injections_checked} of {cov.injections} injections "
            "are not in the prepared diagram; refusing rather than reporting a clean "
            "subset",
            cov, assumptions=tuple(assumptions), stats=stats,
        )

    # The gate: a violation whose consumer is an injection.  A violation whose consumer
    # is a Clifford measurement is counted, printed and never failed -- its byproduct
    # stays Pauli and the frame defers it.
    # An injection is dated by ITS OWN phase record, not by the fused group it shares a
    # prepared home with (see ``violations_over_time``).  ``prepare`` has already refused
    # any fuse that puts two injections in one home, so this is one span per home.
    own = consumer_dates(spans, prepared, authoritative, phase_record_spans(doc))
    # SAME-STEP is sound only where the consumer's record says its fix-up reads the bit
    reads_by_home = {prepared.root(v): r for v, r in schedule_fixup_reads(doc).items()}
    failures = tuple(recorded_same_step(
        violations_over_time(deps.to_injection, lifted, consumer_spans=own),
        lifted, reads_by_home))
    stretch = len(violations_over_time(deps.to_clifford, lifted))
    stats["violations_injection"] = len(failures)
    stats["violations_clifford"] = stretch
    stats["violations_co_measured"] = sum(1 for v in failures if v["same_record"])
    by_category = Counter(v["category"] for v in failures)
    for cat in FLOW_CATEGORIES:
        stats[f"violations_{cat.replace('-', '_')}"] = by_category[cat]
    # the worst category present names the verdict's category; None on a clean PASS
    stats["category"] = next((cat for cat in FLOW_CATEGORIES if by_category[cat]), None)

    # A recorded same-step dependency landed (also) by a concluding merge's TARGET side: the
    # record names the kept cell's ``readout``, the one target-flip driver with a bit id.
    target_side = sum(1 for v in failures if v["category"] == FLOW_SAME_STEP
                      and any(via == VIA_TARGET for _name, via in v["landed_by"]))
    stats["violations_same_step_target_side"] = target_side
    if target_side:
        assumptions.append(
            f"A-GFLOW: {target_side} same-step dependency(ies) land through a concluding merge's "
            f"TARGET, and the injection's {FIXUP_READS_KEY} names that concluding merge's readout. "
            "On a leg with a non-empty corridor the corridor's release lands in the same "
            "slice and also drives the target's flip, but no record carries it "
            "(frame_contract.UNRECORDED_DRIVERS: corridor_release), so the fix-up reading "
            "it is assumed, not recorded"
        )
    # A recorded same-step dependency whose producer is ALSO read out in that slice: the
    # end-of-life readout is a second bit on the producer and has no bit id at all.
    at_life_end = sum(1 for v in failures if v["category"] == FLOW_SAME_STEP
                      and lifted[v["producer"]].life_end == v["producer_last"])
    stats["violations_same_step_at_life_end"] = at_life_end
    if at_life_end:
        assumptions.append(
            f"A-GFLOW: {at_life_end} same-step dependency(ies) have a producer whose patch "
            "life is read out in that same slice.  The readout's bit also lands on the "
            "producer and no record carries it (it has no bit id), so the fix-up reading "
            "it is assumed, not recorded"
        )

    if failures and by_category[FLOW_SAME_STEP] == len(failures):
        consumers = len({v["consumer"] for v in failures})
        verdict, detail = PASS_SAME_STEP, (
            f"no injection is scheduled before an outcome it depends on, but {consumers} "
            f"share that outcome's slice ({len(failures)} same-step dependencies, of "
            f"{deps.edges_injection} into injections in all); each such injection's phase "
            f"record names the concluding merge's bit in {FIXUP_READS_KEY}, so its fix-up reads it"
        )
    elif failures:
        consumers = len({v["consumer"] for v in failures})
        verdict, detail = FAIL_FLOW, (
            f"{consumers} injection(s) are scheduled no later than an outcome their "
            f"corrected angle depends on ({len(failures)} such dependencies, of "
            f"{deps.edges_injection} into injections in all): "
            f"{by_category[FLOW_EARLY]} early (injected BEFORE the outcome's slice), "
            f"{by_category[FLOW_SAME_STEP_UNRECORDED]} same-step with no record that the "
            f"fix-up reads the bit, {by_category[FLOW_SAME_STEP]} same-step and recorded "
            f"(the outcome lands in the injection's own slice), "
            f"{by_category[FLOW_CO_MEASURED]} co-measured"
        )
    elif cov.injections == 0:
        verdict, detail = PASS, (
            "no injections in this schedule: there is nothing a Pauli byproduct cannot "
            "be pushed through, so any order is sound"
        )
    elif deps.edges_injection == 0:
        # A PASS from an EMPTY relation can be real, but it is also what a blind check
        # returns, and coverage alone does not tell them apart.  Say so in the verdict.
        verdict, detail = PASS, (
            f"VACUOUS: {cov.injections_checked} injections are in view and the relation "
            "has NO dependencies into any of them, so nothing could have been violated. "
            "Real for a diagram whose T's genuinely do not correct each other; also the "
            "shape a blind check returns -- read the coverage line before trusting it"
        )
    else:
        verdict, detail = PASS, (
            f"all {cov.injections_checked} injections are preceded by every outcome they "
            f"depend on ({deps.edges_injection} dependency edges into injections)"
        )
    if untimed and verdict in (PASS, PASS_SAME_STEP):
        # A dependency with no recorded producer outcome (or no consumer phase record) was
        # never compared, so a PASS would cover less than it names.  A FAIL still stands:
        # the timed dependencies already disprove the order.
        verdict, detail = INCONCLUSIVE_UNSUPPORTED, (
            f"{untimed} dependency(ies) into injections could not be timed (no recorded "
            "outcome for the producer, or no phase record for the consumer), so this "
            f"schedule is NOT fully judged; on the {timed} timed ones: {verdict} -- {detail}"
        )
    return FlowCheck(verdict, detail, cov, failures, stretch, tuple(assumptions), stats)
