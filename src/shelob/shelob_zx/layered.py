"""Depth-based layering of a :class:`ShelobZX` model into a layered IR.

Groups operations by a *star cover* of the model's cross-wire edges.  It needs no
diagonal-cutting machinery, because the edit passes already did the hard part:

* every node sits at its layer -- ``layer_of`` = wire ``start_layer`` + counted
  depth -- so the layer is *read off*, never recomputed from float rows;
* every cross-wire edge is vertical (the walk layering guarantees it --
  ``walk_layering.assert_no_diagonals``), so every operation's legs share one
  layer -- no ``part1``/``part2``, no placeholder legs, no noop-fitting, no wire
  cutting.

Grouping: each spider's
*cross-wire* spider neighbours are its joint partners.  Same-wire neighbours are
the qubit's own timeline, not joints -- which is honest only for CONSECUTIVE
counted nodes (relaxed by pass 1's benign leaf splices); a same-wire edge
between non-consecutive nodes is a chord that persistence cannot realise; the
walk never emits one (``walk_layering.assert_no_same_wire_chords``) and
``assert_every_edge_realized`` fails loud if one ever reaches the IR.  A
spider of cross-degree >= 2 becomes a star centre owning a ``joint_meas`` with
its immediate partners as legs; leftover lone edges become 2-leg ``joint_meas``.  A node may be a leg in several ops -- it
keeps its single X/Z measurement basis (its colour) in all of them, so the
reused stabiliser is consistent.  Phase-bearing spiders are their own rotated
``meas`` and stay out of the cover; ``noop`` fillers emit ``no_op``.

Wires are timelines only SEGMENT-WISE: a wire is a pyzx-coordinate grouping, and
the reduction can permute coordinates, so one
coordinate wire can hold consecutive spiders that share no edge.  Each connected
run (``ShelobZX.wire_timeline_segments``) is one patch life; between two runs
the later life's first operation carries a ``reinit`` leg annotation -- the
earlier life's terminal measurement and the fresh life's initialisation
(``timeline_breaks``) -- so patch persistence never fabricates an identity the
diagram does not contain.  It is an annotation, not an operation: a readout
plus a preparation take no routing timestep, the router
only waits for the old life's cap to settle, and the schedules record where it
happened.  ``assert_wire_timelines_realized`` fails loud if a break reaches the
IR without its annotation.
"""

from __future__ import annotations

import re
from collections import defaultdict
from fractions import Fraction

from shelob.shelob_zx.graph import EdgeKind, NodeType, Role, ShelobZX
from shelob.translation.seams import conjugate
from shelob.shelob_zx.passes import (
    RENAMED_OUTPUT_FROM,
    assert_no_boundary_terminal_fanout,
    boundary_edge_faithful,
    resolve_boundary_partner,
)
from shelob.shelob_zx.walk_layering import PHASE_JOINT_KEY, REJOIN_SIDE_KEY, TEMPORARY_HOME_KEY
from shelob.shelob_zx.tracks import (
    DEFAULT_RESET_GAP,
    assert_tracks_disjoint,
    assign_shared_tracks,
    input_pinned_lines,
    live_ranges,
    output_pinned_lines,
    residency_ranges,
)

SPLIT_PHASE_DATA_HUB_KIND = "split_phase_data_hub"
SPLIT_PHASE_PHASE_HUB_KIND = "split_phase_phase_hub"
_NOOP_KINDS = frozenset(
    {
        "split_phase_layer_noop",
        "layer_align_noop",
    }
)
_SKIP_LINE_TYPES = frozenset({NodeType.BOUNDARY, NodeType.H_BOX})
# A ``<base>_part1`` / ``_part2`` multi-part suffix. Nothing may emit it -- see the
# guard in ``to_layered_ir``.
_LEGACY_PART_RE = re.compile(r"_part\d+$")
#: Leg-record key carrying a wire timeline break (``timeline_breaks``): the
#: patch is measured out (``terminal``: the earlier life's last spider and its
#: readout basis) and prepared fresh (``init``: this spider and its preparation
#: basis) right before the operation the leg belongs to.
REINIT_KEY = "reinit"


def assert_no_legacy_part_operations(op_records: list[dict]) -> None:
    """Fail loud on any multi-part (``_partN``) operation.

    Every operation's legs share one layer, so a ``_partN`` name here means a pass or
    the emitter regressed; the router has no machinery for a split operation.

    Distinct from the router's own ``<name>_p1`` partial-commit labels, which are
    a routing-time artefact of splitting one spider across timesteps and never
    appear in the IR.
    """
    parted = sorted(op["name"] for op in op_records if _LEGACY_PART_RE.search(op["name"]))
    if parted:
        raise ValueError(
            f"layered IR emitted legacy multi-part operation(s) {parted[:8]}; the "
            f"depth flow has no part1/part2 handoff -- every operation is whole "
            f"and single-layer. This means an edit pass or the emitter regressed."
        )


def assert_every_edge_realized(
    model: ShelobZX, op_records: list[dict], hub_of_tip: dict
) -> None:
    """Fail loud unless every model edge is realised by the emitted IR.

    The IR is a projection of the model, and an edge no operation accounts for
    is silently lost physics.  Every model edge, with spider--H_BOX--spider
    bridges resolved to their true endpoint pair (an H_BOX is a basis flip on the
    leg that carries it -- see ``to_layered_ir`` -- not an operation of its own),
    must be one of:

    1. STAR-COVERED: endpoints appear as (centre, leg) of one emitted joint
       measurement.  Centre--leg pairs only -- two legs of one star are never
       measured against EACH OTHER, so an op must not vouch for leg--leg edges.
    2. TIMELINE: wire-consecutive counted nodes (the relaxed adjacency of
       ``ShelobZX.counted_consecutive_on_wire`` -- THE shared definition with
       ``find_same_wire_chords``, so check and guard cannot drift), directly
       or through one inline H_BOX; patch persistence realises these.
    3. ABSORBED GADGET TIP: the (tip, phase-hub) pair of ``hub_of_tip`` -- the
       spine's phase measurement carries the tip.
    4. BOUNDARY: an input/output landing in its own wire's terminal spider
       cluster (input -> first, output -> last; fusion makes every member of
       the terminal cluster equivalent), a bare input--output identity wire,
       or a cross-wire boundary edge routed onto a diagonal/chord ancilla
       anchor at the boundary's own layer (the ``boundary_links`` path).
       Judged by ``passes.boundary_edge_faithful`` -- THE shared definition
       with ``find_same_wire_chords`` and ``model_diagonal_edges``, so guard
       and passes cannot drift.

    Per-edge realization is necessary but not sufficient once outputs may be
    renamed onto another wire (``rename_diagonal_output_boundaries``): two
    outputs could each be individually faithful on ONE wire's terminal cluster
    and one of them would still be silently lost, since a patch holds one state.
    ``assert_no_boundary_terminal_fanout`` sweeps the whole model for that.

    Reset operations are patch handovers with no model edge behind them, so
    they contribute nothing to the covered set.  This guards the DROP side of
    wire-path normalization only: nothing the model says may go missing.  The
    FABRICATE side -- consecutive wire segments with NO connecting edge, where
    patch persistence would invent an identity -- is normalised by
    ``timeline_breaks`` (the IR ends the earlier segment's patch with a terminal
    measurement and starts the later one fresh) and guarded by
    ``assert_wire_timelines_realized``, which fails loud on any break the IR
    left unrealised.  The two guards together are the whole normalization.
    """
    assert_no_boundary_terminal_fanout(model)
    covered: set[frozenset] = set()
    for op in op_records:
        if op["type"] != "joint":
            continue  # phase/noop/reset records carry one leg: no edge realised
        legs = op["legs"]
        centre = legs[0]["vertex"]
        for leg in legs[1:]:
            covered.add(frozenset((centre, leg["vertex"])))
    absorbed = {frozenset(pair) for pair in hub_of_tip.items()}
    inputs, outputs = set(model.inputs()), set(model.outputs())

    def boundary_ok(boundary: int, partner: int) -> bool:
        if boundary in inputs:
            side = "input"
        elif boundary in outputs:
            side = "output"
        else:
            return False  # a BOUNDARY node in neither register is unaccounted
        if RENAMED_OUTPUT_FROM in model.node(boundary).vdata:
            # ``rename_diagonal_output_boundaries`` only ever moves an OUTPUT, and
            # only onto the wire whose terminal patch already holds its state. A
            # marker anywhere else means the stamp and the register disagree, and
            # the IR would name a delivering patch for a qubit that is not being
            # delivered -- which no edge-level check downstream could notice.
            if side != "output":
                raise ValueError(
                    f"boundary {boundary} carries the renamed-output marker but is "
                    f"an {side} boundary; only outputs may be renamed onto another "
                    f"wire's patch"
                )
        return boundary_edge_faithful(model, boundary, partner, side)

    def realized(a: int, b: int) -> bool:
        pair = frozenset((a, b))
        if pair in covered or pair in absorbed:
            return True
        if model.node(a).is_boundary() or model.node(b).is_boundary():
            return any(
                model.node(x).is_boundary() and boundary_ok(x, y)
                for x, y in ((a, b), (b, a))
            )
        if model.wire_of(a) == model.wire_of(b):
            return model.counted_consecutive_on_wire(a, b)
        return False

    def describe(a: int, b: int, via: int | None) -> str:
        bridge = f" via H_BOX {via}" if via is not None else ""
        return (
            f"{a} ({model.node(a).type.name}, wire {model.wire_of(a)!r}, "
            f"layer {model.layer_of(a)}) -- {b} ({model.node(b).type.name}, "
            f"wire {model.wire_of(b)!r}, layer {model.layer_of(b)}){bridge}"
        )

    offenders: list[str] = []
    for (u, v), _kind in model.edge_items():
        if model.node(u).type == NodeType.H_BOX or model.node(v).type == NodeType.H_BOX:
            continue  # judged below at the bridge level, endpoints resolved
        if not realized(u, v):
            offenders.append(describe(u, v, None))
    for node in model.nodes():
        if node.type != NodeType.H_BOX:
            continue
        neighbours = sorted(model.neighbors(node.id))
        if len(neighbours) != 2 or any(
            model.node(x).type == NodeType.H_BOX for x in neighbours
        ):
            offenders.append(
                f"H_BOX {node.id} with neighbours {neighbours} is not a plain "
                f"two-ended bridge, so its edges realise nothing"
            )
            continue
        a, b = neighbours
        if not realized(a, b):
            offenders.append(describe(a, b, node.id))
    if offenders:
        tail = f"; +{len(offenders) - 10} more" if len(offenders) > 10 else ""
        raise ValueError(
            f"layered IR does not realise {len(offenders)} model edge(s) -- "
            f"each must be star-covered, wire-consecutive (timeline), an "
            f"absorbed gadget tip, or an anchored boundary: "
            + "; ".join(offenders[:10])
            + tail
        )


def assert_single_basis_per_vertex_per_layer(op_records: list[dict]) -> None:
    """Fail loud if one vertex is measured in BOTH bases within one layer.

    A patch is measured in ONE basis per layer.  Under the
    pipe-wall reading of Hadamards (``to_layered_ir``) every appearance of a
    vertex is its own frame-tracked colour -- an H_BOX on a leg changes the pipe,
    never the patch -- so this can never trip by design; two same-basis contacts
    are fine (a patch has two ports per basis).  If it fires, the emitter
    regressed; it is an invariant, not a case to accommodate.
    """
    by_layer: dict[int, dict[int, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for op in op_records:
        for leg in op["legs"]:
            if leg["basis"] in ("X", "Z"):
                by_layer[op["layer"]][leg["vertex"]][leg["basis"]].append(op["name"])
    offenders: list[str] = []
    for layer in sorted(by_layer):
        for vertex in sorted(by_layer[layer]):
            bases = by_layer[layer][vertex]
            if len(bases) > 1:
                detail = "; ".join(f"{b} in {sorted(ops)}" for b, ops in sorted(bases.items()))
                offenders.append(f"vertex {vertex} (layer {layer}): {detail}")
    if offenders:
        tail = f"; +{len(offenders) - 8} more" if len(offenders) > 8 else ""
        raise ValueError(
            f"{len(offenders)} vertex/layer pair(s) are measured in both X and Z by "
            f"different operations -- a frustrated spider's mixed contact, which the "
            f"router would realise as sequential anticommuting measurements; refused "
            f"until that realisation is proven faithful: "
            + "; ".join(offenders[:8])
            + tail
        )


def timeline_breaks(model: ShelobZX) -> list[dict]:
    """Every point where a wire stops being ONE patch's timeline; fail loud on
    any wire whose segments cannot be ordered.

    A wire's spiders fall into connected runs (``ShelobZX.wire_timeline_segments``).
    Within a run the patch persists from node to node; between two runs there is
    no edge, so the physics is two patch lives on one chip track:

    * the EARLIER run's last spider ``a`` has no successor on the wire -- its
      state leaves entirely through the legs the IR already realises (joint
      measurements, or nothing at all).  In ZX terms the spider is missing its
      "wire-out" leg, and the diagram closes a leg of a spider with the one-leg
      effect of the SAME colour: ``<+|`` (a Z spider) or ``<0|`` (an X spider),
      each up to a Pauli the outcome records.  ``<+|`` is an X-basis readout,
      ``<0|`` a Z-basis one, so the patch is measured out in the CONJUGATE of
      ``a``'s (frame-tracked) colour: an X readout completes a Z fan-out.
    * the LATER run's first spider ``b`` has no predecessor -- its state is
      created by the legs.  The missing "wire-in" leg is the one-leg STATE of
      ``b``'s colour, ``|+>`` (Z) or ``|0>`` (X), so a fresh patch is prepared in
      the conjugate basis of ``b``'s (frame-tracked) colour.

    Both bases are frame-tracked exactly like a leg basis: an inline Hadamard
    before ``a`` flips its readout, and the fresh patch starts with parity 0
    (``inline_hadamard_parity`` restarts the frame at every segment), which is
    what makes two gauges of one diagram (two recolourings of it) agree.

    ORDER.  The segments are taken in wire order (pyzx ``row``), which is also
    what ``layer_of`` is built from and what every cross edge is vertical
    against, so the order is baked into the geometry; a wire is
    refused when its topology contradicts it: a same-wire INPUT boundary must
    land in the first segment and a same-wire OUTPUT boundary in the last
    (anything else says the state enters or leaves in the middle of the track,
    i.e. the coordinate order is not a timeline at all), and the later segment
    must sit at a strictly later layer.  Cross-wire boundary links (an input fed
    through an anchor on another wire, an output delivered from one) are
    ordinary legs of the segment they touch and constrain nothing here.

    Returns one record per break, wire by wire::

        {"wire": key, "after": a, "before": b, "earlier": [...], "later": [...]}
    """
    inputs, outputs = set(model.inputs()), set(model.outputs())
    breaks: list[dict] = []
    for wire in model.wires():
        segments = model.wire_timeline_segments(wire.key)
        if len(segments) <= 1:
            continue
        segment_of = {n: k for k, seg in enumerate(segments) for n in seg}
        for boundary in wire.nodes():
            if not model.node(boundary).is_boundary():
                continue
            if boundary in inputs:
                side, expected = "input", 0
            elif boundary in outputs:
                side, expected = "output", len(segments) - 1
            else:
                raise ValueError(
                    f"boundary {boundary} on wire {wire.key!r} is neither an input "
                    f"nor an output; its segment cannot be ordered"
                )
            partner, _via = resolve_boundary_partner(model, boundary)
            if partner not in segment_of:
                continue  # cross-wire (anchored) link, or a bare identity wire
            if segment_of[partner] != expected:
                raise ValueError(
                    f"wire {wire.key!r} cannot be ordered as a timeline: its "
                    f"{side} boundary {boundary} lands on spider {partner} in "
                    f"segment {segment_of[partner]} of {len(segments)} "
                    f"(segments {segments}), so the state would "
                    f"{'enter' if side == 'input' else 'leave'} in the middle of "
                    f"the track; the coordinate order contradicts the topology"
                )
        for earlier, later in zip(segments, segments[1:]):
            a, b = earlier[-1], later[0]
            if model.layer_of(b) <= model.layer_of(a):
                raise ValueError(
                    f"wire {wire.key!r} cannot be ordered as a timeline: segment "
                    f"{later} (layer {model.layer_of(b)}) does not follow segment "
                    f"{earlier} (layer {model.layer_of(a)})"
                )
            breaks.append(
                {
                    "wire": wire.key,
                    "after": a,
                    "before": b,
                    "earlier": list(earlier),
                    "later": list(later),
                }
            )
    return breaks


def _op_layers_by_vertex(op_records: list[dict]) -> dict[int, set[int]]:
    """``{vertex: layers of the non-reset operations it is a leg of}``.

    Built ONCE per caller and reused, because ``_segment_op_layers`` is asked the
    same question for every timeline break: rescanning every record per break is
    O(breaks x records x legs), which on rd53_130 was 6.9M membership tests and
    69% of the whole IR build.
    """
    index: dict[int, set[int]] = defaultdict(set)
    for op in op_records:
        if op["type"] == "reset":
            continue
        layer = op["layer"]
        for leg in op["legs"]:
            index[leg["vertex"]].add(layer)
    return index


def _op_names_by_layer_vertex(op_records: list[dict]) -> dict[tuple[int, int], set[str]]:
    """``(layer, vertex) -> names`` of the non-reset records with a leg on ``vertex``
    at ``layer``.

    Built once per ``assert_wire_timelines_realized``, so the per-break question
    "which operations at this layer touch this vertex" is a lookup, not a rescan.
    """
    index: dict[tuple[int, int], set[str]] = defaultdict(set)
    for op in op_records:
        if op["type"] == "reset":
            continue
        for leg in op["legs"]:
            index[(op["layer"], leg["vertex"])].add(op["name"])
    return index


def _segment_op_layers(
    op_records: list[dict], members: list[int], index: dict | None = None
) -> list[int]:
    """Final layers of every non-reset record with a leg on one of ``members``.

    De-duplicated: two operations sharing a layer contribute it once.  Every
    caller reads only ``[0]``, ``[-1]`` or emptiness, never a count, so this is
    the same answer -- and it lets the reverse index above replace the rescan.
    """
    lookup = _op_layers_by_vertex(op_records) if index is None else index
    layers: set[int] = set()
    for member in members:
        layers |= lookup.get(member, frozenset())
    return sorted(layers)


def assert_wire_timelines_realized(model: ShelobZX, op_records: list[dict]) -> None:
    """Fail loud unless every wire timeline break is realised by ``reinit``
    annotations on exactly the legs of the later segment's first-layer
    operations, that layer lying after the earlier segment's last operation --
    the FABRICATE half of wire-path normalization (see
    ``assert_every_edge_realized``).

    Independent of the emitter's own bookkeeping: breaks are recomputed from
    the model and matched to annotations by their ``terminal`` / ``init``
    vertices, so a break the emitter skipped, an annotation it invented, or one
    on the wrong operation is caught here rather than routed as a persisting
    patch.
    """
    expected = {(brk["after"], brk["before"]): brk for brk in timeline_breaks(model)}
    seen: dict[tuple[int, int], list[dict]] = {}
    for op in op_records:
        for leg in op["legs"]:
            note = leg.get(REINIT_KEY)
            if note is None:
                continue
            key = (note["terminal"]["vertex"], note["init"]["vertex"])
            if key not in expected:
                raise ValueError(
                    f"{op['name']} carries a reinit for break {key}, which the model "
                    f"does not have; a re-initialisation with no break behind it "
                    f"would measure out a live patch"
                )
            if leg["vertex"] != key[1]:
                raise ValueError(
                    f"{op['name']}: reinit for break {key} sits on the leg of vertex "
                    f"{leg['vertex']}, not on the fresh life's first spider"
                )
            seen.setdefault(key, []).append(op)
    op_layers = _op_layers_by_vertex(op_records)
    first_ops = _op_names_by_layer_vertex(op_records)
    for key, brk in expected.items():
        ops = seen.get(key, [])
        later = _segment_op_layers(op_records, brk["later"], op_layers)
        earlier = _segment_op_layers(op_records, brk["earlier"], op_layers)
        if not ops:
            raise ValueError(
                f"layered IR leaves the wire timeline break {key[0]} -/- {key[1]} on "
                f"wire {brk['wire']!r} unrealised -- patch persistence would fabricate "
                f"an identity between two disconnected spiders"
            )
        layers = {op["layer"] for op in ops}
        if layers != {later[0]}:
            raise ValueError(
                f"reinit for break {key} is on operations at layers {sorted(layers)}; "
                f"it belongs on every first-layer operation of segment "
                f"{brk['later']} (layer {later[0]}) and nowhere else"
            )
        first_layer_ops = first_ops.get((later[0], key[1]), frozenset())
        if {op["name"] for op in ops} != first_layer_ops:
            raise ValueError(
                f"reinit for break {key} is on {sorted(op['name'] for op in ops)} but "
                f"the fresh life's first-layer operations are {sorted(first_layer_ops)}"
            )
        if earlier and later[0] <= earlier[-1]:
            raise ValueError(
                f"break {key}: the fresh life first operates at layer {later[0]}, not "
                f"after the earlier life's last operation (layer {earlier[-1]})"
            )


def _color(model: ShelobZX, vertex: int) -> str:
    return "Z" if model.node(vertex).type == NodeType.Z else "X"


def hbox_bridging(model: ShelobZX, u: int, v: int) -> int | None:
    """The H_BOX that bridges spiders ``u`` and ``v`` (``u -- H_BOX -- v``), else None.

    Two H_BOXes between one pair cannot occur in a graph-like diagram (they would
    cancel), so the first match is the only match.
    """
    for h in model.neighbors(u):
        if model.node(h).type == NodeType.H_BOX and v in model.neighbors(h):
            return h
    return None


def inline_hadamard_parity(
    model: ShelobZX, *, pinned: frozenset[int] | set[int] = frozenset()
) -> dict[int, int]:
    """Per counted vertex: parity (0/1) of the INLINE H_BOXes before it on its wire.

    An H_BOX is inline when BOTH its neighbours sit on the wire it rides (a
    boundary neighbour included) -- that is a Hadamard GATE on the patch's
    timeline, realised by Clifford frame tracking: every later measurement on that
    wire is taken in the physically opposite basis and the wire's final parity is
    recorded in the IR's ``hadamard_frame``.  An
    H_BOX that rides a wire but bridges to ANOTHER wire is a wall on that leg's pipe, tagged per joint operation by ``hbox_bridging`` --
    it must not count here, or the patch's basis would wrongly change.  An H_BOX
    between a boundary and another wire's spider (a cross-wire boundary edge) is
    a readout-frame entry, not counted here.

    The frame RESTARTS at every timeline segment (``timeline_breaks``): a wire
    that holds two disconnected spider runs holds two patch lives, and the
    second is a freshly prepared patch with no Hadamard history (one frame for the
    whole wire would leak the earlier life's parity into the later one).  An inline H_BOX must sit inside the segment it bridges, or
    the wire order is inconsistent and this fails loud.

    A fresh life's STARTING frame is either pinned or free:

    * PINNED when the life starts from an input state -- its first spider is
      fed by an input boundary (directly or through one H_BOX; the boundary may
      sit on another wire, that is a cross-wire link anchored on this spider) --
      or when the spider owns no patch at all (``pinned``: absorbed gadget tips,
      which ride their spine's phase measurement).  The frame is then whatever
      the input carried: 0, plus the input-side Hadamard.
    * FREE otherwise: the first spider has no wire-in leg, so its patch is
      PREPARED fresh, and a fresh patch can be prepared in either basis.  The
      choice is a gauge of the diagram, not physics -- an X spider prepared in
      ``|0>`` with plain merges is the same program as a Z spider prepared in
      ``|+>`` whose merges go through walls -- and a recolouring of the flattening
      (``flatten_hadamard_edges``) moves diagrams between exactly such gauges across
      cross edges, which no wire-local frame can absorb.  So the emitter must choose,
      and choose from gauge INVARIANTS only, or two gauges of one diagram
      compile to two programs.  The choice is the frame that leaves the
      fewest WALLS on the life's legs against the lives already settled
      (Z on a tie):

      - every leg's wall is ``J XOR B_u XOR B_v`` where ``B`` is a patch's
        recorded basis and ``J = bridged XOR colour(u) XOR colour(v)`` is the
        edge's own Hadamard-ness in colour terms -- pushing an H through either
        endpoint flips its colour and the bridge together, so ``J`` is a
        gauge invariant of the edge (this is the wall formula in
        ``to_layered_ir.leg`` read per edge);
      - a life's one free bit shifts ``B`` of every spider in it together
        (interior parity is inline-H count from the start, itself invariant),
        so each leg to a SETTLED partner votes for the bit that makes it
        wall-free; lives settle in start-layer order, pinned lives first, and
        legs to a life that is still unsettled (a free life starting at the
        same or a later layer) abstain.  Cross edges are vertical, so the
        order is layers only -- no id-dependent tie-break, hence invariant.

      Recording "Z always" would also be invariant but costs far more walls
      (every fresh CNOT target and ancilla span would merge through one); this
      vote reproduces the plain merges the
      diagram already has and is what makes two gauges of one diagram compile
      to one program (the gauge-covariance regression in
      ``tests/test_wire_timelines.py``).
    """
    input_h, _output_h = _boundary_h_counts(model)
    inputs = set(model.inputs())

    def fed_by_input(vertex: int) -> bool:
        for x in model.neighbors(vertex):
            if x in inputs:
                return True
            if model.node(x).type == NodeType.H_BOX and any(
                y in inputs for y in model.neighbors(x)
            ):
                return True
        return False

    # Pass 1: parity RELATIVE to each life's start (inline H_BOXes and the
    # input-side H), and the lives themselves.
    relative: dict[int, int] = {}
    life_of: dict[int, tuple] = {}  # spider -> (wire key, segment index)
    members: dict[tuple, list[int]] = {}
    for wire in model.wires():
        segment_of = {
            n: k for k, seg in enumerate(model.wire_timeline_segments(wire.key)) for n in seg
        }
        p = 0
        current = -1
        for n in wire.nodes():
            node = model.node(n)
            if node.type == NodeType.H_BOX:
                if _inline_on(model, n, wire.key):
                    stray = [x for x in model.neighbors(n) if segment_of.get(x) != current]
                    if stray:
                        raise ValueError(
                            f"inline H_BOX {n} on wire {wire.key!r} sits in wire order "
                            f"outside the timeline segment of its neighbours "
                            f"{sorted(model.neighbors(n))}; its frame flip cannot "
                            f"be attributed to a patch life"
                        )
                    p ^= 1
                continue
            if node.is_spider() and segment_of[n] != current:
                # a new patch life: no Hadamard history
                current = segment_of[n]
                p = 0
                members[(wire.key, current)] = []
            # A Hadamard on the edge from an INPUT boundary into this spider is a
            # Hadamard gate at the start of the patch's timeline: it flips the
            # frame from this spider on. The boundary may sit on another wire
            # (the reduction permutes pyzx qubit coordinates, so a patch is often fed
            # by a cross-wire boundary link); attributing the H to the boundary's
            # wire would break gauge covariance.
            p ^= input_h.get(n, 0) & 1
            relative[n] = p
            if node.is_spider():
                life_of[n] = (wire.key, current)
                members[(wire.key, current)].append(n)

    # Pass 2: each life's starting frame. Pinned: 0. Free: the wall-minimising
    # vote of the docstring, lives settled in start-layer order.
    colour_bit = {v: 1 if _color(model, v) == "X" else 0 for v in life_of}
    base: dict[tuple, int] = {}
    free: list[tuple] = []
    for life, spiders in members.items():
        start = spiders[0]
        if start in pinned or fed_by_input(start):
            base[life] = 0
        else:
            free.append(life)
    free.sort(key=lambda life: model.layer_of(members[life][0]))
    settled_layer = -1
    settling: list[tuple] = []
    for life in [*free, None]:
        layer = None if life is None else model.layer_of(members[life][0])
        if layer != settled_layer:
            # every free life of the previous layer is decided -- only now do
            # they count as settled, so same-layer lives never see each other
            base.update(settling)
            settling = []
            settled_layer = layer
        if life is None:
            break
        votes = 0  # +1 = frame bit 1 is wall-free for this leg, -1 = bit 0 is
        for v in members[life]:
            for w in model.cross_wire_spider_contacts(v):
                if w in pinned:
                    continue  # an absorbed tip owns no patch: no wall, no vote
                partner = base.get(life_of[w])
                if partner is None:
                    continue  # unsettled partner: abstains
                bridged = hbox_bridging(model, v, w) is not None
                # wall = bridged ^ p(v) ^ p(w) with p(v) = bit ^ relative[v] and
                # p(w) = partner ^ relative[w]: wall-free for exactly one bit
                wall_free_bit = int(bridged) ^ relative[v] ^ partner ^ relative[w]
                votes += 1 if wall_free_bit else -1
        start = members[life][0]
        if votes > 0:
            bit = 1
        elif votes < 0:
            bit = 0
        else:
            bit = colour_bit[start]  # tie: record the start as Z
        settling.append((life, bit))

    return {v: base[life_of[v]] ^ relative[v] for v in life_of}


def _inline_on(model: ShelobZX, hbox: int, wire_key) -> bool:
    """An H_BOX is inline on ``wire_key`` when both neighbours are SPIDERS on that
    wire.  Boundary-adjacent H_BOXes are handled by ``_boundary_h_counts``."""
    nb = sorted(model.neighbors(hbox))
    return (
        len(nb) == 2
        and all(model.node(x).is_spider() for x in nb)
        and all(model.wire_of(x) == wire_key for x in nb)
    )


def _boundary_h_counts(model: ShelobZX) -> tuple[dict[int, int], dict[int, int]]:
    """``(input_h, output_h)``: per spider, how many H_BOXes sit between it and an
    input / an output boundary (whatever wire that boundary sits on).  Each is a
    Hadamard gate on that spider's patch: before it (input) or after it (output)."""
    inputs, outputs = set(model.inputs()), set(model.outputs())
    input_h: dict[int, int] = {}
    output_h: dict[int, int] = {}
    for node in model.nodes():
        if node.type != NodeType.H_BOX:
            continue
        nb = sorted(model.neighbors(node.id))
        if len(nb) != 2:
            continue
        for b, s in ((nb[0], nb[1]), (nb[1], nb[0])):
            if model.node(b).type == NodeType.BOUNDARY and model.node(s).is_spider():
                if b in inputs:
                    input_h[s] = input_h.get(s, 0) + 1
                elif b in outputs:
                    output_h[s] = output_h.get(s, 0) + 1
                else:
                    raise ValueError(f"boundary {b} next to H_BOX {node.id} is neither input nor output")
    return input_h, output_h


def hadamard_frame(
    model: ShelobZX,
    labels: dict,
    *,
    outputs: dict[str, int | None],
    operated: set[int] | frozenset[int] = frozenset(),
    parity: dict[int, int] | None = None,
) -> dict:
    """The Hadamards no operation realises: what a readout table must still apply.

    ``lines``: every line that DELIVERS a circuit output -- ``outputs``, the IR's
    recorded output links, line label -> the spider the output boundary attaches
    to (``None`` for a bare identity wire) -- whose frame parity AT THAT SPIDER is
    odd: the patch's logical X/Z are swapped relative to the circuit's frame at
    readout.  Read at the attachment, not at the line's last spider: a cross-wire
    output's anchor can sit before an inline H_BOX on its own line (square_root_7
    ``a8`` = [7290 anchor, H_BOX, 7291]), and the parity after that H is the next
    spider's frame, not the output's.  A line with no output link is not listed
    whatever its role: a data line whose output the reduction moved onto another
    wire delivers nothing (tof_3 ``q4``, delivered by ``a5``), and an input-only
    link line is measured out like any ancilla.  Ancilla lines
    are measured out by their own last operation, which is already emitted in
    the flipped basis, so an odd parity there needs nothing at readout and is
    deliberately NOT listed (a split diagonal with an H_BOX puts that H_BOX
    between two timeline nodes of its ancilla span -- the span's second half is
    the flipped pipe).
    ``boundary``: always empty now -- an H_BOX between a boundary and a spider is a
    Hadamard gate on that spider's patch (before it for an input, after it for an
    output, whatever wire the boundary node sits on) and is folded into ``lines``.
    Recorded, like ``permutations``, for a consumer that does not exist yet; the
    standard schedule carries it through.

    Only a wire's LAST timeline segment (``timeline_breaks``) counts: an earlier
    patch life ends in a terminal measurement whose recorded basis already
    absorbed that life's parity, and the delivered patch is the last life.  The
    parity is read off ``inline_hadamard_parity`` (``parity``; computed here
    when not given) so that a life's starting frame -- pinned by its input, or
    the canonical frame of a free life -- has ONE definition, and only the
    output-side boundary Hadamard is added on top.
    """
    _input_h, output_h = _boundary_h_counts(model)
    if parity is None:
        parity = inline_hadamard_parity(model)
    key_of = {label: key for key, label in labels.items()}
    lines: dict[str, int] = {}
    for label, vertex in sorted(outputs.items()):
        key = key_of[label]
        if vertex is None:
            # bare identity wire: the patch holds its input untouched, so the only
            # frame is a Hadamard ON the edge between its two boundaries -- read off
            # that edge, never off every H_BOX riding the wire's row: qasm_to_zx places
            # a bridge between two OTHER wires' spiders at their midpoint, which can be
            # an untouched qubit's row, and that bridge is no gate on this patch
            ends = [b for b in model.outputs() if model.wire_of(b) == key]
            if len(ends) != 1:
                raise ValueError(
                    f"line {label!r} records a bare output (no attachment spider) but its "
                    f"wire carries {len(ends)} output boundaries"
                )
            partner, via = resolve_boundary_partner(model, ends[0])
            if partner not in set(model.inputs()) or model.wire_of(partner) != key:
                raise ValueError(
                    f"line {label!r} records a bare output (no attachment spider) but output "
                    f"{ends[0]} connects to {partner}, not to this wire's own input"
                )
            p = 0 if via is None else 1
        else:
            if model.wire_of(vertex) != key:
                raise ValueError(
                    f"line {label!r} records output spider {vertex}, which rides wire "
                    f"{model.wire_of(vertex)!r}, not the line's own wire {key!r}"
                )
            segments = model.wire_timeline_segments(key)
            last = segments[-1] if segments else []
            if vertex not in last:
                raise ValueError(
                    f"line {label!r} delivers its output from spider {vertex}, which is not "
                    f"in the line's LAST patch life {last[:6]}; an earlier life ends in a "
                    f"terminal measurement, so the output would be destroyed"
                )
            # The patch is read out after its LAST spider, so every OPERATED spider
            # from the attachment on must be the SAME fused spider in the recorded
            # frame (recorded basis = colour XOR parity): an operation in the other
            # basis acts on the patch after the output left it, and the delivered
            # state is not the output.  No-op fillers and unoperated spiders are
            # identities and carry no basis (dj_indep_16 ``a0`` = [anchor 210, noop
            # 212, H_BOX, noop 213, 211]: only 211 is operated -- one spider, and
            # the delivery is exact, tensor-checked on dj_indep_4/6).
            recorded = lambda s: (1 if _color(model, s) == "X" else 0) ^ parity[s]  # noqa: E731
            acting = [s for s in last[last.index(vertex):] if s in operated]
            moved = [s for s in acting if recorded(s) != recorded(acting[0])]
            if moved:
                raise ValueError(
                    f"line {label!r} delivers its output from spider {vertex}, but operated "
                    f"spider(s) {moved[:6]} after it on the same patch are recorded in the other "
                    f"basis from {acting[0]}; the patch no longer holds the output's state at readout"
                )
            # the frame at the attachment, then the output-side Hadamard
            p = (parity[vertex] ^ output_h.get(vertex, 0)) & 1
        if p:
            lines[label] = p
    # Every boundary-adjacent H_BOX is attributed to its spider's wire above, so
    # nothing is left for a separate list; the key stays for schema stability.
    return {"lines": lines, "boundary": []}


def _meas_name(color: str, hadamard: bool) -> str:
    """``meas_Z``/``meas_X`` from a spider colour and whether its input flips it.

    Mirrors ``zx_translate._meas_name``: a Hadamard on the incoming wire swaps
    the basis.  ``flatten_hadamard_edges`` leaves no Hadamard *edges* (they are
    H_BOX nodes), so in practice ``hadamard`` is ``False`` and this returns the
    spider colour -- ``to_layered_ir`` then applies the inline-H frame
    (``inline_hadamard_parity``) and tags bridged legs (``hbox_bridging``) as
    walls on the pipe without changing their basis.
    """
    if color == "Z":
        return "meas_X" if hadamard else "meas_Z"
    return "meas_Z" if hadamard else "meas_X"


def _basis(model: ShelobZX, vertex: int) -> str:
    """The X/Z measurement basis of a spider (its colour, flipped by an input H)."""
    neighbors = list(model.neighbors(vertex))
    hadamard = False
    if neighbors:
        incoming = min(neighbors, key=lambda n: model.layer_of(n))
        hadamard = model.edge_kind(vertex, incoming) == EdgeKind.HADAMARD
    meas = _meas_name(_color(model, vertex), hadamard)
    return "Z" if meas == "meas_Z" else "X"


def _role_name(role: Role) -> str:
    return {
        Role.DATA: "data",
        Role.INFRA_HUB: "infra",
        Role.INFRA_TIP: "infra",
        Role.PHASE_HUB: "spine",
        Role.PHASE_TIP: "tip",
    }.get(role, "off")


def _line_labels(model: ShelobZX) -> dict:
    """A clean, stable label per wire, tied to its role: ``q<n>`` data, ``a<n>``
    infra/ancilla, ``s<n>`` gadget spine, ``t<n>`` gadget tip, ``o<n>`` other."""
    prefix = {
        Role.DATA: "q",
        Role.INFRA_HUB: "a",
        Role.INFRA_TIP: "a",
        Role.PHASE_HUB: "s",
        Role.PHASE_TIP: "t",
    }
    labels: dict = {}
    counters: dict = defaultdict(int)
    for wire in model.wires():
        if wire.role is Role.DATA:
            labels[wire.key] = f"q{int(wire.key[1])}"
            continue
        pre = prefix.get(wire.role, "o")
        labels[wire.key] = f"{pre}{counters[pre]}"
        counters[pre] += 1
    return labels


def to_layered_ir(model: ShelobZX) -> dict:
    """Layer ``model`` into the clean layered IR (see the module docstring).

    Tracks are always shared first-fit, data lines never share, nothing is pruned by
    a pass, and every Hadamard is honoured.

    Hadamards: every H_BOX left by
    ``flatten_hadamard_edges`` is honoured.  A ``spider -- H_BOX -- spider``
    bridge covered by a joint operation keeps THAT leg in the far patch's own
    colour and tags it ``"hadamard": true``: the Hadamard is a domain wall on the
    PIPE (the ancilla), which flips the ancilla's second contact so the pipe
    arrives at the patch's own-colour side through a wall seam -- Z--H--Z is a
    CZ (X_a Z_t after the wall) where Z--X plain is a CNOT (X_a X_t); the patch's
    Pauli is its colour either way.  The router keeps a wall-carrying leg's cap
    for the second timestep like any cross-basis leg (``same_basis_leg_qubits``)
    and exports the wall cell as the H block.  An H_BOX inline on a wire is a
    Hadamard gate on that patch and is realised by Clifford frame tracking
    (``inline_hadamard_parity``): every later leg on the wire is measured in the
    opposite physical basis.  What no operation realises -- odd final parity,
    boundary-adjacent H_BOXes -- is recorded in ``hadamard_frame``.

    Wire timelines: where a wire holds two spider
    runs with no edge between them (``timeline_breaks``), every leg of the
    later run's first spider in its first operation layer carries a ``reinit``
    annotation: ``terminal`` (the earlier run's last spider and the basis its
    patch is measured out in) and ``init`` (this spider and the basis the
    fresh patch is prepared in), both the conjugate of the spider's
    frame-tracked colour.  It is not an operation (a readout plus a preparation
    take no routing timestep): the router applies
    it right before the first of those operations commits, waits only for the
    earlier life's concluding cap to settle, and records it on that op in the
    routed document (``reinit``) and the standard schedule (``reinits``, the
    preparation only).  WHEN the earlier life is read out is not this op's slice:
    it is the slice of that life's last record (``lives[*].end.t``, the standard
    schedule's ``readouts``; ``flow_order.readout_dates``).
    ``assert_wire_timelines_realized`` proves every break got one.

    Track sharing (``tracks.assign_shared_tracks``, first-fit) covers every
    non-data line (ancilla, gadget spine, tip), which is safe because those are
    measured out by the computation itself.  A DATA line never shares:
    ``tracks.residency_ranges`` pins it to the whole run, because a data wire ends
    at an output boundary and freeing its patch when its last OPERATION completes
    discards a qubit the circuit is contracted to deliver.  A data line that
    sharing could legitimately release is the terminal-measurement mode's seam:
    an early-released data qubit gets a REAL measurement at its release layer and
    a classical-frame entry.
    """
    return _to_layered_ir(model)


def _to_layered_ir(model: ShelobZX):
    """The body of ``to_layered_ir`` (see its docstring)."""
    labels = _line_labels(model)

    spiders = [node.id for node in model.nodes() if node.is_spider()]
    is_phase = {v: Fraction(model.node(v).phase) != 0 for v in spiders}
    is_noop = {v: model.node(v).vdata.get("kind") in _NOOP_KINDS for v in spiders}

    # A phase-gadget tip is absorbed into a NORMAL phase measurement on its
    # spine: the spine's data hubs already carried the parity, so by the trailing
    # phase_hub the spine wire holds the accumulated parity and one rotated
    # measurement there is the whole gadget.  The tip contributes the angle
    # (annotated with the tip's own colour) and takes no line of its own.
    # The measurement is taken in the SPINE hub's colour, with the tip's colour
    # carried on the angle (meas[meas_<spine>[s<n>], meas_<tip>[<angle>]]); tip and hub
    # are opposite colours in practice.
    hub_of_tip = _gadget_hubs(model, spiders, is_phase)
    # Only a SPINE phase hub leaves the star cover. A hub measures inside its
    # phase op and owns no joint measurement, so excluding it is right -- but the
    # hub-free path maps a tip straight onto its DATA spider, and that spider is
    # a normal cover member with joint measurements of its own. Excluding it
    # would drop those edges from both ends (the exclusion below is symmetric),
    # which is exactly how qft_indep_4 lost edges 4--6 and 12--81.
    gadget_hubs = {
        h
        for h in hub_of_tip.values()
        if model.node(h).vdata.get("kind") == SPLIT_PHASE_PHASE_HUB_KIND
    }

    # Hadamard handling -- see the docstring. ``parity`` is the frame flip per
    # vertex; ``bridged`` says whether the centre--leg edge passes through an
    # H_BOX.  An absorbed tip owns no patch, so its frame is pinned, never
    # canonicalised.
    parity: dict[int, int] = inline_hadamard_parity(model, pinned=set(hub_of_tip))

    def bridged(centre: int, vertex: int) -> bool:
        return hbox_bridging(model, centre, vertex) is not None

    def basis_of(model_: ShelobZX, vertex: int) -> str:
        """Frame-tracked basis of a spider: its colour, flipped by the inline
        Hadamards before it on its wire.  Same signature as ``_basis``."""
        basis = _basis(model_, vertex)
        return conjugate(basis) if parity.get(vertex, 0) else basis

    def leg(vertex: int, centre: int | None = None) -> dict:
        """A leg record; ``centre`` is the joint operation's hub for a non-hub leg.

        The basis is the patch's OWN colour (frame-tracked) whether or not the
        edge to the hub passes through an H_BOX: the Hadamard acts on the PIPE
        (a domain wall that flips the ancilla's second contact, so the pipe
        arrives at the patch's own-colour side through a wall seam), never on
        the patch.  ``"hadamard": true`` records the wall for the router (cap
        lifetime, H block cell) and the schedule.
        """
        record = _leg(model, line, vertex, basis=basis_of(model, vertex))
        # The wall is on the edge, so it is a GAUGE quantity: an inline-H frame
        # flip recolours its spider and puts a Hadamard on every incident edge,
        # the cross edges included. The physical wall on this leg's pipe is
        # therefore bridged XOR parity(hub) XOR parity(leg) -- that is what keeps
        # two gauges of one diagram (two recolourings of it) compiling to
        # the same (basis, wall) per leg.
        if centre is not None and (
            bridged(centre, vertex) != (parity.get(centre, 0) != parity.get(vertex, 0))
        ):
            record["hadamard"] = True
        return record

    def line(vertex: int) -> str:
        return labels[model.wire_of(vertex)]

    # Cross-wire joint partners, excluding phase/noop nodes and gadget phase_hubs
    # (all of which measure inside a phase op, not the star-cover).  A --cut-lives
    # phase->CZ merge's phase node (``PHASE_JOINT_KEY``) is the exception: its patch
    # takes the cut CZ's leg and its phase op in one layer, both in its own basis,
    # so the two commute; the router orders the readout after the joint.
    excluded = {
        v for v in spiders
        if (is_phase[v] and not model.node(v).vdata.get(PHASE_JOINT_KEY)) or is_noop[v]
    } | gadget_hubs
    cross: dict[int, set[int]] = {}
    for v in spiders:
        if v in excluded:
            cross[v] = set()
            continue
        cross[v] = {w for w in model.cross_wire_spider_contacts(v) if w not in excluded}
    degree = {v: len(cross[v]) for v in spiders}

    ops = _star_cover(model, spiders, cross, degree)

    op_records: list[dict] = []
    for name, members, center in ops:
        joint_legs = [leg(v, None if v == center else center) for v in members]
        # Every joint leg is CROSS-class: ``(leg basis == hub basis) XOR wall`` is
        # false.  The front end is graph-like, so every spider--spider edge carries
        # one Hadamard ((colours differ) XOR H_BOX = 1 after flattening), and the
        # frame parities above cancel in this test.  The router realises only
        # cross-class (horsman) legs, so a fusion-class one is a front-end bug.
        hub_basis = joint_legs[members.index(center)]["basis"]
        fusion = [
            (v, rec["line"]) for v, rec in zip(members, joint_legs)
            if v != center and (rec["basis"] == hub_basis) != bool(rec.get("hadamard", False))
        ]
        # The one admitted fusion-class leg: a --cut-lives rejoin, the identity edge
        # from a spider's copy on its temporary patch R (the hub) to its copy on the
        # home patch D.  D is freshly prepared (its line's ``reinit``), so the merge
        # moves the spider onto D and R is read out at the release (a ``direct`` leg).
        for v, rec in zip(members, joint_legs):
            if (v != center and _is_rejoin_pair(model, center, v)
                    and (v, rec["line"]) in fusion):
                # A wall here is a frame choice, not physics: the home life is a FREE
                # life whose frame vote (``inline_hadamard_parity``) may flip it, and the
                # one-step leg then carries its wall on its own port (an H block).
                rec["rejoin"] = "direct"
                fusion.remove((v, rec["line"]))
        if fusion:
            raise RuntimeError(
                f"{name}: fusion-class joint leg(s) {fusion} against hub {center} "
                f"(leg basis == hub basis XOR wall); the graph-like front end should make "
                f"every spider--spider edge cross-class"
            )
        op_records.append(
            {
                "name": name,
                "type": "joint",
                "layer": model.layer_of(center),
                "legs": joint_legs,
            }
        )
    for v in spiders:
        if is_phase[v]:
            record = {
                "name": f"phase_{v}",
                "type": "phase",
                "angle": str(Fraction(model.node(v).phase)),
            }
            if v in hub_of_tip:  # gadget tip -> a normal phase meas ON THE SPINE
                hub = hub_of_tip[v]
                record["layer"] = model.layer_of(hub)
                record["legs"] = [leg(hub)]
                # tip colour rides the angle -- frame-tracked on the tip's own
                # wire, and flipped once more if the tip--hub edge is H-bridged.
                # A tip is a degree-1 leaf, and an H on a leaf's only edge is
                # absorbable into the leaf's colour, so this
                # flip is the one place a bridge changes a recorded basis.
                tip_basis = basis_of(model, v)  # includes the tip wire's own parity
                # ... and the hub's frame parity puts an H on the tip edge too.
                flip_tip = bridged(hub, v) != bool(parity.get(hub, 0))
                record["angle_basis"] = conjugate(tip_basis) if flip_tip else tip_basis
                record["tip_vertex"] = v
            else:
                record["layer"] = model.layer_of(v)
                record["legs"] = [leg(v)]
            op_records.append(record)
        elif is_noop[v]:
            op_records.append(
                {
                    "name": f"noop_{v}",
                    "type": "noop",
                    "layer": model.layer_of(v),
                    "legs": [_leg(model, line, v, basis="noop")],
                }
            )

    # A patch is touched in ONE basis per layer.
    assert_single_basis_per_vertex_per_layer(op_records)

    # Boundary diagonals: a boundary edge is only a chronological input/output if
    # its partner is on the SAME wire.  Every cross-wire boundary edge must reach an
    # anchor at the boundary's own layer; here we (a) fail loud if one does not,
    # (b) record which ancilla line carries which input/output, and (c) emit a
    # boundary-side anchor with no joint op as occupancy so its layer is visible.
    placed_vertices = {leg["vertex"] for op in op_records for leg in op["legs"]}
    boundary_links: dict[str, list] = {}
    for side, group in (("input", model.inputs()), ("output", model.outputs())):
        for b in group:
            for neighbour in model.neighbors(b):
                # Resolve THROUGH an H_BOX: the bridge itself is never the partner,
                # and it lives on its own ('off', x.5) track whenever its endpoints
                # are not on one wire, so its own wire says nothing.
                if model.node(neighbour).type == NodeType.H_BOX:
                    through = [x for x in model.neighbors(neighbour) if x != b]
                    if len(through) != 1:
                        raise ValueError(
                            f"boundary {b} ({side}) touches H_BOX {neighbour} with "
                            f"unexpected neighbours {sorted(model.neighbors(neighbour))}"
                        )
                    n = through[0]
                else:
                    n = neighbour
                if model.wire_of(n) == model.wire_of(b):
                    origin = model.node(b).vdata.get(RENAMED_OUTPUT_FROM)
                    if origin is None:
                        # genuine chronological input/output on its wire. RECORDED
                        # like every other attachment: a data line does not always
                        # hold its own input (the reduction can move a boundary onto
                        # another wire). A bare identity wire attaches to no spider
                        # (vertex None).
                        boundary_links.setdefault(line(b), []).append(
                            {
                                "side": side,
                                "data_line": line(b),
                                "vertex": n if model.node(n).is_spider() else None,
                            }
                        )
                        continue
                    # A RENAMED output: ``rename_diagonal_output_boundaries``
                    # moved it onto the wire whose terminal patch already holds
                    # its state, so it now reads same-wire -- but it still has to
                    # be RECORDED, or the IR would not say which patch delivers
                    # source qubit ``origin`` and the router would deallocate it.
                    # Prove the move rather than trust the marker: the stamp is
                    # vdata, and vdata survives edits that could invalidate it.
                    if side != "output":
                        raise ValueError(
                            f"boundary {b} carries the renamed-output marker "
                            f"(from q{origin}) but sits in the {side} register; "
                            f"only outputs may be delivered from another patch"
                        )
                    clusters = model.wire_spider_clusters(model.wire_of(b))
                    if not clusters or n not in clusters[-1]:
                        raise ValueError(
                            f"renamed output {b} (from q{origin}) sits on wire "
                            f"{model.wire_of(b)!r} but its partner {n} is not in "
                            f"that wire's LAST spider cluster; the delivering "
                            f"patch does not hold the state at readout"
                        )
                    boundary_links.setdefault(line(b), []).append(
                        {"side": side, "data_line": f"q{int(origin)}", "vertex": n}
                    )
                    continue
                # Cross-wire: ``boundary_edge_faithful`` reduces here to the
                # vertical-anchor test (one shared definition, so this cannot drift
                # from the passes).
                if not boundary_edge_faithful(model, b, n, side):
                    bridge = (
                        f" through H_BOX {neighbour}" if neighbour != n else ""
                    )
                    raise ValueError(
                        f"boundary {b} ({side}) connects cross-wire to {n}{bridge} "
                        f"without a vertical ancilla anchor; the wire permutation "
                        f"would be lost in the IR"
                    )
                # a permutation span carries an input at one end and an output
                # at the other, so a line can hold more than one link
                boundary_links.setdefault(line(n), []).append(
                    {"side": side, "data_line": line(b), "vertex": n}
                )
                if n not in placed_vertices:
                    op_records.append(
                        {
                            "name": f"noop_{n}",
                            "type": "noop",
                            "layer": model.layer_of(n),
                            "legs": [_leg(model, line, n, basis="noop")],
                        }
                    )
                    placed_vertices.add(n)

    # A line may carry ONE input link and ONE output link (that is a permutation
    # span: the state enters at one end and leaves at the other). Two OUTPUT
    # links on one line is a patch delivering two logical qubits, which it
    # cannot -- and each link would still look individually well-formed, so
    # nothing else downstream would notice.
    for label, links in sorted(boundary_links.items()):
        delivered = [link["data_line"] for link in links if link["side"] == "output"]
        if len(delivered) > 1:
            raise ValueError(
                f"line {label!r} carries {len(delivered)} output boundary links "
                f"({sorted(delivered)}); one patch holds one state at readout, so "
                f"all but one of those qubits would be silently lost"
            )
    # ... and the converse: ONE place per circuit input and per circuit output. Every
    # attachment is recorded now (same-wire ones included), so a register slot named
    # by two links is two patches claiming one state -- the shape the reader's old
    # "every data line holds its input" rule produced silently.
    claimed: dict[tuple[str, str], list[str]] = {}
    for label, links in sorted(boundary_links.items()):
        for link in links:
            claimed.setdefault((link["side"], link["data_line"]), []).append(label)
    doubled = {key: holders for key, holders in claimed.items() if len(holders) > 1}
    if doubled:
        raise ValueError(
            f"circuit register slot(s) delivered by more than one line: "
            f"{sorted(doubled.items())[:6]}; a qubit's input (output) lands on ONE patch"
        )
    # Every ``data_line`` a link names must be a real line of THIS IR. A renamed
    # output rebuilds its label from the stamped source qubit index, so a source
    # wire that was pruned (or a stale marker) would otherwise name a line the
    # reader cannot resolve and the output would have no traceable origin.
    known_lines = set(labels.values())
    for label, links in sorted(boundary_links.items()):
        for link in links:
            if link["data_line"] not in known_lines:
                raise ValueError(
                    f"line {label!r} carries a {link['side']} boundary link for "
                    f"{link['data_line']!r}, which is not a line of this IR "
                    f"(lines: {sorted(known_lines)[:12]}...)"
                )

    # Renumber layers to contiguous 0-based (drops the boundary-only layer 0 and
    # any globally-empty layer). Operation semantics are unchanged.
    used = sorted({op["layer"] for op in op_records})
    renumber = {raw: i for i, raw in enumerate(used)}
    for op in op_records:
        op["layer"] = renumber[op["layer"]]

    assert_no_legacy_part_operations(op_records)

    # Patch reuse: wires whose live ranges are disjoint share one chip track, so
    # a two-layer ancilla stops holding a patch for the whole run. This has to run
    # HERE -- after renumbering, because the gap between two occupants is measured
    # in final layers, and before _build_layers, because each handover emits a
    # real reset operation (which also stops the gap layer from being dropped as
    # globally empty on a future renumber).
    n_layers = len(used)
    # Data patches are placed POSITIONALLY, so they take the first dense block of
    # chip indices -- by their original qubit order, but packed. They are not
    # ``q<n> -> n`` any more: ``remove_zero_node_wires`` can delete a data wire
    # that carries no operation, and grover_6 then keeps q0,q1,q2,q5 which must
    # still land on chip 0,1,2,3. The label keeps the SOURCE qubit number so the
    # IR stays traceable back to the QASM; ``track`` is where it actually sits.
    #
    # An IDLE data line holds nothing all run: no spider rides its wire and no
    # boundary lands on it -- the reduction moved BOTH its input and its output onto
    # other wires, whose anchors carry the recorded links (dj_indep_4 q3, the
    # oracle ancilla). ``remove_zero_node_wires`` keeps such a wire on purpose (its
    # boundary vertices are the far ends of those links, and the register slots the
    # equivalence proof covers), but a patch for it is pure waste: it is a register
    # SLOT, not a patch. So it gets no track, and the lines entry says so (``idle``).
    idle_data_lines = {
        labels[wire.key]
        for wire in model.wires()
        if wire.role is Role.DATA
        and not any(model.node(n).is_spider() for n in wire.nodes())
        and labels[wire.key] not in boundary_links
    }
    data_lines = {
        labels[wire.key]: index
        for index, wire in enumerate(
            sorted(
                (
                    w for w in model.wires()
                    if w.role is Role.DATA and labels[w.key] not in idle_data_lines
                ),
                key=lambda w: int(w.key[1]),
            )
        )
    }
    ranges = live_ranges(op_records)
    extend_to_end = output_pinned_lines(boundary_links)
    # A DATA line owns its patch from its input boundary to its output boundary, not
    # merely across its operations -- see ``residency_ranges``. Computed for BOTH
    # branches below (not just the sharing one) so the invariant holds by
    # construction: on the default path data lines are exempt from packing anyway, so
    # widening them changes nothing, and it lets the ``full_run_lines`` guard run
    # unconditionally instead of only where the bug happened to be reachable.
    # A line a circuit input lands on owns its patch from layer 0 -- the input exists
    # from the start of the run -- so it is always its track's first occupant.
    input_pinned = input_pinned_lines(boundary_links)
    resident = residency_ranges(
        ranges, data_lines=set(data_lines), input_lines=input_pinned, n_layers=n_layers
    )
    # --cut-lives temporary lines (``walk_layering.TEMPORARY_HOME_KEY`` on their first
    # node) hold NO track: the router births each on a free cell of the chip at its
    # first operation and reads it out after its rejoin, so the chip is sized from
    # the packed tracks alone.  Each gets a private chip index past the packed block.
    temporary_home = {}
    for wire in model.wires():
        first = next((n for n in wire.nodes() if model.node(n).is_spider()), None)
        home = None if first is None else model.node(first).vdata.get(TEMPORARY_HOME_KEY)
        if home is not None:
            temporary_home[labels[wire.key]] = labels[tuple(home)]
    resident = {label: rng for label, rng in resident.items() if label not in temporary_home}
    # Every data line is exempt from packing (positional chip index).
    exempt = data_lines
    track_gap = DEFAULT_RESET_GAP
    line_to_track, handovers = assign_shared_tracks(
        resident,
        data_lines=exempt,
        extend_to_end=extend_to_end,
        n_layers=n_layers,
        gap=track_gap,
    )
    assert_tracks_disjoint(
        line_to_track,
        resident,
        extend_to_end=extend_to_end,
        full_run_lines=frozenset(data_lines),
        input_lines=frozenset(input_pinned),
        n_layers=n_layers,
        data_lines=frozenset(exempt),
        gap=track_gap,
    )
    packed = len(set(line_to_track.values()))
    for i, label in enumerate(sorted(temporary_home, key=lambda l: (ranges[l][0], l))):
        line_to_track[label] = packed + i
    # A data line spans the whole run, so it can never be either half of a handover.
    # Cheap to check and it is exactly the event this residency rule forbids: a
    # handover naming a data line as the OUTGOING occupant is the output loss itself,
    # and as the INCOMING one it is a data patch that did not exist from the start.
    for track, outgoing, incoming, reset_layer in handovers:
        for role, label in (("outgoing", outgoing), ("incoming", incoming)):
            if label in data_lines:
                raise ValueError(
                    f"track {track}: data line {label} appears as the {role} occupant "
                    f"of a handover at layer {reset_layer}; a data wire runs input "
                    f"boundary -> output boundary and owns its patch for the whole run"
                )
        # the same event for a boundary on an ancilla: a reset INTO a line an input lands
        # on prepares a fresh patch over that input, and one OUT of a line delivering an
        # output reads it out before it is delivered
        if incoming in input_pinned:
            raise ValueError(
                f"track {track}: {incoming} receives a circuit input but is the incoming "
                f"occupant of a handover at layer {reset_layer}; the input exists from the "
                f"start of the run, and the handover's reset would prepare a patch over it"
            )
        if outgoing in extend_to_end:
            raise ValueError(
                f"track {track}: {outgoing} delivers a circuit output but is the outgoing "
                f"occupant of a handover at layer {reset_layer}; the reset would read it out "
                f"before the output is delivered"
            )
    # A line that delivers an output MUST own a chip patch. A line earns a track
    # by being operated (or by being a data line, which is pre-placed); a line
    # with no track is one the router never allocates, so an output link on it
    # would name a patch that does not exist -- readout from nowhere. This is the
    # backstop for a PHASE_TIP delivering wire (an absorbed gadget tip is
    # measured inside its spine's phase op and takes no line of its own), which
    # ``rename_diagonal_output_boundaries`` also refuses up front.
    untracked_delivery = sorted(l for l in extend_to_end if l not in line_to_track)
    if untracked_delivery:
        raise ValueError(
            f"line(s) {untracked_delivery} carry an output boundary link but own "
            f"no chip track; no operation names them, so the router allocates no "
            f"patch and the delivered output would be read from nowhere"
        )
    first_node = {
        labels[wire.key]: next(
            (n for n in wire.nodes() if model.node(n).type not in _SKIP_LINE_TYPES),
            None,
        )
        for wire in model.wires()
    }
    for _track, outgoing, incoming, reset_layer in handovers:
        # A handover target with no non-skip node would emit "vertex": null.
        # Impossible by construction (a line only earns a track by being operated, and an
        # operated line has spider nodes), so a null here means the model or the
        # packing regressed -- fail loud at emit time instead of writing null.
        if first_node[incoming] is None:
            raise ValueError(
                f"reset target line {incoming!r} (handover from {outgoing!r} at "
                f"layer {reset_layer}) has no non-skip node to anchor the reset "
                f"leg on; its wire holds only BOUNDARY/H_BOX nodes, so it should "
                f"never have earned a shared track"
            )
        op_records.append(
            {
                "name": f"reset_{outgoing}_to_{incoming}",
                "type": "reset",
                "layer": reset_layer,
                "legs": [
                    {
                        "line": incoming,
                        "vertex": first_node[incoming],
                        "basis": "reset",
                        "kind": "patch_reset",
                    }
                ],
                "outgoing_line": outgoing,
                "incoming_line": incoming,
            }
        )
    # Wire timeline breaks: two disconnected spider runs on one wire are two
    # patch lives on one track. End the first with a terminal measurement and
    # start the second fresh: a ``reinit`` annotation on every leg of the later
    # run's first spider in its first operation layer (see the docstring and
    # ``timeline_breaks``). Annotated AFTER the handover resets so a handover
    # record is never mistaken for a first-layer operation.
    segments_of: dict = {}
    op_layers = _op_layers_by_vertex(op_records)
    for brk in timeline_breaks(model):
        label = labels[brk["wire"]]
        a, b = brk["after"], brk["before"]
        segments_of.setdefault(brk["wire"], model.wire_timeline_segments(brk["wire"]))
        earlier_layers = _segment_op_layers(op_records, brk["earlier"], op_layers)
        later_layers = _segment_op_layers(op_records, brk["later"], op_layers)
        if not later_layers:
            # No operation names the later run, so there is no operation to
            # prepare the fresh patch before: it would be a state made and
            # delivered by nothing. Refuse rather than invent one.
            raise ValueError(
                f"wire {brk['wire']!r} (line {label}): timeline segment "
                f"{brk['later']} after the break at {a} -/- {b} carries no "
                f"operation, so its fresh patch has nothing to be initialised for"
            )
        first_layer = later_layers[0]
        if earlier_layers and first_layer <= earlier_layers[-1]:
            raise ValueError(
                f"wire {brk['wire']!r} (line {label}): the later segment "
                f"{brk['later']} first operates at layer {first_layer}, not after "
                f"the earlier segment {brk['earlier']}'s last operation (layer "
                f"{earlier_layers[-1]}); the segments cannot be ordered"
            )
        # the earlier life's readout: the conjugate of its last spider's
        # frame-tracked colour (an X readout completes a Z fan-out); the fresh
        # life's preparation likewise (a fresh X spider is |0>)
        note = {
            "terminal": {"vertex": a, "basis": conjugate(basis_of(model, a))},
            "init": {"vertex": b, "basis": conjugate(basis_of(model, b))},
        }
        annotated = 0
        for op in op_records:
            if op["type"] == "reset" or op["layer"] != first_layer:
                continue
            for leg_record in op["legs"]:
                if leg_record["vertex"] == b:
                    leg_record[REINIT_KEY] = dict(note)
                    annotated += 1
        if not annotated:
            raise ValueError(
                f"wire {brk['wire']!r} (line {label}): no operation at layer "
                f"{first_layer} carries a leg of spider {b}, so the break at "
                f"{a} -/- {b} has nothing to annotate"
            )

    # ``wire.alias`` is the model's own "physical chip qubit, once resolved" hook;
    # populate it so the depth display can draw co-track wires on one line.
    for wire in model.wires():
        wire.alias = line_to_track.get(labels[wire.key])

    # The IR is complete (joints, phases, noops, boundary occupancy, resets) --
    # now prove it faithfully projects the model: every model edge must be
    # realised by an operation, the timeline, a gadget absorption or a boundary
    # anchor, and every timeline break by its reset.  A green run MUST mean
    # nothing was silently dropped and nothing was fabricated.
    assert_every_edge_realized(model, op_records, hub_of_tip)
    assert_wire_timelines_realized(model, op_records)

    layers = _build_layers(op_records)
    lines = {}
    for wire in model.wires():
        label = labels[wire.key]
        entry: dict = {
            "role": _role_name(wire.role),
            "nodes": [n for n in wire.nodes() if model.node(n).type not in _SKIP_LINE_TYPES],
        }
        if label in idle_data_lines:
            # a register slot with no patch (see ``idle_data_lines``): nothing may have
            # given it a track, a node or a boundary since it was classified
            if label in line_to_track or entry["nodes"] or label in boundary_links:
                raise ValueError(
                    f"idle data line {label!r} was given a track, a node or a boundary "
                    f"link after it was classified as holding nothing"
                )
            entry["idle"] = True
        if label in line_to_track:  # the chip patch this line occupies (shared)
            entry["track"] = line_to_track[label]
        if label in temporary_home:  # --cut-lives: born on a free cell, rejoins home_line
            entry["temporary"] = True
            entry["home_line"] = temporary_home[label]
        if label in boundary_links:  # which circuit input/output lands on this line's patch
            entry["boundary"] = boundary_links[label]
        if wire.key in segments_of:  # more than one patch life on this track
            entry["segments"] = [list(seg) for seg in segments_of[wire.key]]
        lines[label] = entry
    operation_legs = {op["name"]: op["legs"] for op in op_records}
    # Absorbed gadget tips: the tip vertex + its colour, keyed by the phase op
    # that measures its spine (the tip has no line/leg of its own in the IR).
    gadgets = {
        op["name"]: {
            "tip_vertex": op["tip_vertex"],
            "angle_basis": op["angle_basis"],
            "spine_vertex": op["legs"][0]["vertex"],
        }
        for op in op_records
        if "tip_vertex" in op
    }
    ir = {
        "layers": layers,
        "lines": lines,
        "operation_legs": operation_legs,
        "gadgets": gadgets,
        # Which sharing modes produced this track assignment. The reader needs
        # ``data_qubits`` because data lines only occupy the first dense block
        # of chip indices when they are EXEMPT from packing (always).
        # ``tracks`` / ``data_qubits`` / ``packing`` are constant.  ``renamed_outputs`` is read off the MODEL: on a circuit
        # that has no clean-class output (tof_3) nothing moves, so this records
        # what happened, not what was asked for.
        "sharing": {
            "tracks": True,
            "data_qubits": False,
            "packing": "first_fit",
            "renamed_outputs": any(
                RENAMED_OUTPUT_FROM in model.node(b).vdata for b in model.outputs()
            ),
        },
    }
    # The Hadamards no operation realises (odd final wire parity, boundary-
    # adjacent H_BOXes): recorded for a readout table, like ``permutations``.
    ir["hadamard_frame"] = hadamard_frame(
        model,
        labels,
        outputs={
            label: link["vertex"]
            for label, links in boundary_links.items()
            for link in links
            if link["side"] == "output"
        },
        # spiders an operation actually measures: joint legs and phase legs
        operated={
            leg["vertex"]
            for op in op_records
            if op["type"] in ("joint", "phase")
            for leg in op["legs"]
        },
        parity=parity,
    )
    return ir


def _leg(model: ShelobZX, line, vertex: int, *, basis: str | None = None) -> dict:
    return {
        "line": line(vertex),
        "vertex": vertex,
        "basis": basis if basis is not None else _basis(model, vertex),
        "kind": model.node(vertex).vdata.get("kind"),
    }


def _gadget_hubs(model, spiders, is_phase) -> dict:
    """Map each phase-gadget tip to its single spine ``phase_hub`` neighbour.

    Fails loud if a tip has anything but exactly one phase_hub, or if two tips
    share one hub (which would put two measurements on the spine in one layer)."""
    hub_of_tip: dict = {}
    for v in spiders:
        if not (is_phase[v] and model.node(v).role is Role.PHASE_TIP):
            continue
        hubs = [
            w
            for w in model.cross_wire_spider_contacts(v)
            if model.node(w).vdata.get("kind") == SPLIT_PHASE_PHASE_HUB_KIND
        ]
        if not hubs:
            # HUB-FREE single-qubit rotation (weak_reduce --hub-free-rotations):
            # the tip hangs DIRECTLY off its data spider, with no spine between
            # them, because in the edge-injection model the magic state is
            # prepared at the chip boundary rather than on an interior spine --
            # so a rotation touching one data qubit needs no ancilla track at
            # all. That data spider is then the line the rotation measures, and
            # the (tip, spider) pair is what ``assert_every_edge_realized``
            # accepts as an absorbed tip. A MULTI-contact rotation still needs
            # its hub, which is what joins several data qubits to one angle, so
            # this only fires when the tip has exactly one zero-phase contact.
            direct = [
                w
                for w in model.cross_wire_spider_contacts(v)
                if model.node(w).is_spider() and Fraction(model.node(w).phase) == 0
            ]
            if len(direct) == 1:
                hub_of_tip[v] = direct[0]
                continue
        if len(hubs) != 1:
            detail = [
                (n, model.node(n).vdata.get("kind"), str(model.node(n).role))
                for n in sorted(model.cross_wire_spider_contacts(v))
            ]
            raise ValueError(
                f"phase tip {v} (phase {model.node(v).phase}) expected exactly one "
                f"phase-hub neighbour, got {sorted(hubs)}; contacts={detail} -- a "
                f"tip without a spine phase_hub means its gadget's spine was never "
                f"built (e.g. hub with no data contacts) or the tip-hub link broke"
            )
        hub_of_tip[v] = hubs[0]
    if len(set(hub_of_tip.values())) != len(hub_of_tip):
        raise ValueError("two phase tips share one phase_hub; its spine layer would carry two ops")
    return hub_of_tip


def _is_rejoin_pair(model, hub: int, leg: int) -> bool:
    """``hub`` is the temporary-patch copy and ``leg`` the home copy of one rejoin
    unfusion (``walk_layering.REJOIN_SIDE_KEY``), joined by their identity edge."""
    return (
        model.node(hub).vdata.get(REJOIN_SIDE_KEY) == "R"
        and model.node(leg).vdata.get(REJOIN_SIDE_KEY) == "D"
        and leg in model.neighbors(hub)
    )


def _star_cover(model, spiders, cross, degree):
    """Cover every cross-wire edge once: degree>=2 spiders are star centres, then
    lone edges. Split-phase hubs are ordered last so real data spiders own their
    incident edges (the hub then becomes a shared leg with one consistent basis).
    A rejoin's temporary-patch copy (``_is_rejoin_pair``) is the hub of its rejoin
    edge and comes first, so its joint measurement at that layer carries the move."""

    def is_rejoin_hub(v):
        return model.node(v).vdata.get(REJOIN_SIDE_KEY) == "R"

    def priority(v):
        split = 1 if model.node(v).vdata.get("kind") == SPLIT_PHASE_DATA_HUB_KIND else 0
        return (split, not is_rejoin_hub(v), model.layer_of(v), float(model.placement(v)[0]), v)

    def leg_order(v):
        return (model.layer_of(v), float(model.placement(v)[0]), v)

    consumed: set[frozenset] = set()
    ops: list[tuple] = []
    for center in sorted((v for v in spiders if degree[v] >= 2), key=priority):
        targets = [
            t
            for t in sorted(cross[center], key=leg_order)
            if frozenset((center, t)) not in consumed
        ]
        if not targets:
            continue
        members = [center, *targets]
        for t in targets:
            consumed.add(frozenset((center, t)))
        if len(members) == 2:
            name = f"spider_{min(center, targets[0])}_{max(center, targets[0])}"
        else:
            name = f"spider_{center}"
        ops.append((name, members, center))

    edges = {frozenset((v, w)) for v in spiders for w in cross[v]}
    for edge in sorted(edges, key=lambda e: sorted(e)):
        if edge in consumed:
            continue
        u, w = sorted(edge)
        consumed.add(edge)
        hub = w if is_rejoin_hub(w) else u
        ops.append((f"spider_{u}_{w}", [hub, w if hub == u else u], hub))
    return ops


def _build_layers(op_records: list[dict]) -> list[dict]:
    """Group ops by layer; within a layer emit joint_meas, then no_op, then reset,
    then phase; build the per-line ``slots`` map."""
    type_order = {"joint": 0, "noop": 1, "reset": 2, "phase": 3}
    by_layer: dict[int, list[dict]] = defaultdict(list)
    for op in op_records:
        by_layer[op["layer"]].append(op)

    layers: list[dict] = []
    for layer in sorted(by_layer):
        group = sorted(by_layer[layer], key=lambda o: (type_order[o["type"]], o["name"]))
        slots: dict[str, str] = {}
        operations: list[str] = []
        for op in group:
            if op["type"] == "joint":
                legs = ", ".join(f"meas_{leg['basis']}[{leg['line']}]" for leg in op["legs"])
                operations.append(f"{op['name']}: joint_meas[{legs}]")
                for leg in op["legs"]:
                    slots[leg["line"]] = f"meas_{leg['basis']}"
            elif op["type"] == "phase":
                leg = op["legs"][0]
                if "angle_basis" in op:  # gadget: tip colour annotates the angle
                    angle = f"meas_{op['angle_basis']}[{op['angle']}]"
                else:
                    angle = op["angle"]
                operations.append(
                    f"{op['name']}: meas[meas_{leg['basis']}[{leg['line']}], {angle}]"
                )
                slots[leg["line"]] = f"meas_{leg['basis']}"
            elif op["type"] == "reset":
                # patch handover: the outgoing occupant was measured out, the
                # incoming one is initialised here, on the same chip track
                operations.append(
                    f"{op['name']}: reset[{op['outgoing_line']} -> {op['incoming_line']}]"
                )
                slots[op["incoming_line"]] = "reset"
            else:  # noop
                leg = op["legs"][0]
                operations.append(f"{op['name']}: no_op[{leg['line']}]")
                slots[leg["line"]] = "no_op"
        layers.append({"layer": layer, "slots": slots, "operations": operations})
    return layers
