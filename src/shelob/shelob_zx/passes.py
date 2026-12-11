"""Semantics-preserving edit passes on the :class:`ShelobZX` model.

Pure model transforms -- no ``pyzx`` import.  Each pass returns a summary of
what it changed.  The walk layering (``pipeline.apply_walk_passes``) runs
``split_out_phases``, ``split_phase_gadget_spines`` and output renaming.  Also
here: the shared boundary judgement and the chord / diagonal finders that the
walk's fail-loud assertions and the schedule -> ZX verifier read.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

from shelob.shelob_zx.graph import EdgeKind, NodeType, Role, ShelobZX, TrackKey
from shelob.shelob_zx.roles import identify_phase_gadgets

# vdata "kind" strings for the phase-gadget spine (stable IR vocabulary).
SPLIT_PHASE_DATA_HUB_KIND = "split_phase_data_hub"
SPLIT_PHASE_LAYER_NOOP_KIND = "split_phase_layer_noop"
SPLIT_PHASE_PHASE_HUB_KIND = "split_phase_phase_hub"
_SPLIT_PHASE_KINDS = frozenset(
    {SPLIT_PHASE_DATA_HUB_KIND, SPLIT_PHASE_LAYER_NOOP_KIND, SPLIT_PHASE_PHASE_HUB_KIND}
)
# Off-line spine tracks, spaced so each gadget gets its own hub/tip wire.
_GADGET_TRACK_SPACING = 100

#: ``--split-phases``: which phased multi-leg spiders ``split_out_phases`` splits
#: onto a leaf.  ``contact`` (default): only those with a cross-wire contact or a
#: phase-gadget hub involved.  ``all``: every one.
SPLIT_PHASES_CHOICES = ("contact", "all")
DEFAULT_SPLIT_PHASES = "contact"

# vdata "kind" strings (stable IR vocabulary).
SPLIT_MULTI_LEG_PHASE_KIND = "split_multi_leg_phase"
# No live pass mints this kind; the boundary judgement still reads it in older
# model documents (verify_zx re-reads saved model files).
DIAGONAL_ANCILLA_KIND = "diagonal_ancilla"
# Idle spacer kind, minted by the walk layering (``walk_layering.WALK_IDLE_KIND``
# aliases it).  The string is on-disk IR vocabulary, so it keeps its value until
# the next IR version bump.
LAYER_ALIGN_NOOP_KIND = "layer_align_noop"
_PROTECTED_KINDS = frozenset(
    {
        "noop",
        "split_phase_data_hub",
        "split_phase_layer_noop",
        "split_phase_phase_hub",
        "data_wire_noop",
        LAYER_ALIGN_NOOP_KIND,
        SPLIT_MULTI_LEG_PHASE_KIND,
    }
)
# Kinds ``walk_layering.assert_no_same_wire_fission_needed`` skips.
_REPEATED_CONTACT_PROTECTED_KINDS = frozenset(
    {
        "split_phase_data_hub",
        "split_phase_layer_noop",
        "split_phase_phase_hub",
        "data_wire_noop",
        LAYER_ALIGN_NOOP_KIND,
        SPLIT_MULTI_LEG_PHASE_KIND,
    }
)


def split_out_phases(model: ShelobZX, *, mode: str = DEFAULT_SPLIT_PHASES) -> list[dict]:
    """Move the phase of each phased multi-leg spider onto its own one-leg leaf.

    ``mode="contact"`` (default) splits only spiders with a cross-wire contact or
    a phase-gadget hub involved; ``mode="all"`` splits every one.  The spider
    stays as a zero-phase connectivity node keeping every edge, and a same-colour
    phase leaf joins it by one SIMPLE edge, spliced in right after it on the same
    wire.  The pair fuses back under spider fusion, so the rewrite is
    semantics-preserving.  Mutates ``model`` in place.

    Why only on contact.  The IR lowering (``layered._to_layered_ir``) emits every
    phased spider as a one-leg ``phase`` op, outside the joint-measurement cover,
    so a phased spider with a cross-wire edge would leave that edge unrealised
    (``assert_every_edge_realized`` fails loud).  Splitting makes it a legal joint
    hub, its leaf the magic-state / S leg.  A phased spider whose neighbours are
    all on its own wire is already a one-leg ``phase_<v>`` op; splitting it would
    only cost the walk one extra layer per leaf.

    INVARIANT: an unsplit phased spider carries only timeline edges.  Two
    mechanisms keep it:

    1. Gadget hubs.  Contact is judged on the current (pre-walk) wires, but a
       phase-gadget hub always counts as a cross-wire contact and a phased hub is
       always split.  The reduced diagram puts a hub on a data row beside its
       contacts, so the row test says "same wire"; ``split_phase_gadget_spines``
       later relocates the hub onto an infra wire, and an unsplit phased hub
       would then gain a cross-wire edge.  ``_own_phase_leaf`` carries a hub's
       own leaf onto the tip wire.
    2. Death floor.  The walk can land a CZ on a phased spider's death node, so
       ``walk_layering._list_schedule`` floors an unsplit phased spider's death
       one layer past its last item: the node keeps only its timeline edges and
       its phase.

    Anything else that attaches a cross-wire edge to an unsplit phased spider
    trips ``assert_every_edge_realized``; it never yields a silent schedule.
    """
    if mode not in SPLIT_PHASES_CHOICES:
        raise ValueError(f"split_out_phases: mode must be one of {SPLIT_PHASES_CHOICES}, got {mode!r}")
    hubs = {g["hub"] for g in identify_phase_gadgets(model) if g["hub"] is not None}

    def touches_hub(node_id: int) -> bool:
        return node_id in hubs or any(
            contact in hubs for contact in _spider_contacts_any_wire(model, node_id)
        )

    def wanted(node_id: int) -> bool:
        if mode == "all":
            return True
        return bool(model.cross_wire_spider_contacts(node_id)) or touches_hub(node_id)

    candidates = [
        node.id
        for node in model.nodes()
        if node.is_spider()
        and Fraction(node.phase) != 0
        and len(model.neighbors(node.id)) > 1
        and node.vdata.get("kind") not in _PROTECTED_KINDS
        and wanted(node.id)
    ]
    # Deterministic order: sort by (row, qubit, vertex).
    candidates.sort(
        key=lambda nid: (float(model.placement(nid)[1]), float(model.placement(nid)[0]), nid)
    )

    summaries: list[dict] = []
    for parent_id in candidates:
        parent = model.node(parent_id)
        phase = parent.phase
        qubit, parent_row = model.placement(parent_id)
        successor = model.wire(parent_id).successor(parent_id)
        leaf_row = _leaf_row(parent_row, model, successor)
        leaf_id = model.add_node(
            parent.type,
            phase=phase,
            vdata={"kind": SPLIT_MULTI_LEG_PHASE_KIND, "source_vertex": parent_id},
            qubit=qubit,
            row=leaf_row,
            after=parent_id,
        )
        model.set_phase(parent_id, 0)
        model.add_edge(parent_id, leaf_id)
        summaries.append(
            {
                "connectivity_node": parent_id,
                "phase_node": leaf_id,
                "phase": str(Fraction(phase)),
                "wire": model.wire_of(parent_id),
            }
        )
    return summaries


def _spider_contacts_any_wire(model: ShelobZX, node_id: int) -> set[int]:
    """Spider neighbours of ``node_id`` on ANY wire, H_BOX bridges resolved to the
    spider behind them.  ``cross_wire_spider_contacts`` minus its wire test."""
    out: set[int] = set()
    for n in model.neighbors(node_id):
        node = model.node(n)
        if node.type == NodeType.H_BOX:
            out.update(m for m in model.neighbors(n) if m != node_id and model.node(m).is_spider())
        elif node.is_spider():
            out.add(n)
    return out


def _leaf_row(parent_row: object, model: ShelobZX, successor: int | None) -> float:
    """A placement row strictly between the parent and its old wire successor.

    Keeps the placement table consistent with the wire order so a later
    ``rebuild_wires`` would reproduce the same sequence.
    """
    base = float(parent_row)
    if successor is None:
        return base + 0.5
    succ_row = float(model.placement(successor)[1])
    return (base + succ_row) / 2 if succ_row > base else base + 0.5


# --------------------------------------------------------------------------
# Same-wire double contacts.  The walk never produces one, and
# ``walk_layering.assert_no_same_wire_fission_needed`` reads this finder to
# fail loud if that stops being true.
# --------------------------------------------------------------------------


def _repeated_same_wire_contacts(
    model: ShelobZX, center: int
) -> dict[int, list[int]]:
    """Other-wire data lines the center's joint legs reach more than once.

    A spider's joint legs are its cross-wire contacts; same-wire neighbours are
    its timeline (or a chord, which ``find_same_wire_chords`` checks for), never a
    repeated contact.  Only genuine cross-wire double contacts count here.
    """
    contacts_by_wire: dict[int, list[int]] = {}
    # spiders on other wires, reached directly or through H_BOX bridges
    for contact in model.cross_wire_spider_contacts(center):
        qubit = model.data_qubit_of(contact)
        if qubit is None:
            continue  # off-line contact: the spine pass's business
        if not _can_move_contact(model, contact, center):
            raise ValueError(
                f"same-wire double contact: spider {center} reaches contact "
                f"{contact} on data wire q{qubit} only through a multi-H_BOX chain, "
                f"so its leg cannot be relocated and a same-wire double contact would "
                f"survive. This should be unreachable after full_reduce + "
                f"flatten_hadamard_edges (two chained Hadamards reduce to identity); "
                f"the input diagram is malformed."
            )
        contacts_by_wire.setdefault(qubit, []).append(contact)

    repeated: dict[int, list[int]] = {}
    for qubit, contacts in contacts_by_wire.items():
        contacts = list(dict.fromkeys(contacts))
        if len(contacts) > 1:
            repeated[qubit] = sorted(
                contacts, key=lambda c: (float(model.placement(c)[1]), c)
            )
    return repeated


def _can_move_contact(model: ShelobZX, contact: int, center: int) -> bool:
    if center in model.neighbors(contact):
        return True
    return any(
        model.node(bridge).type == NodeType.H_BOX and center in model.neighbors(bridge)
        for bridge in model.neighbors(contact)
    )


# --------------------------------------------------------------------------
# Split phase gadgets into spines.
# --------------------------------------------------------------------------


def split_phase_gadget_spines(model: ShelobZX) -> list[dict]:
    """Rewrite each phase gadget's diagonal fan-out into a q-1 spine + vertical drops.

    A phase gadget is a zero-phase q-1 hub reaching on-chip data contacts (at
    various layers) plus a q-2 non-Clifford phase tip.  This lays a contiguous
    spine of zero-phase q-1 hubs along a private off-line track -- one data hub
    per layer that has a contact, filler noops for the gaps, and a trailing phase
    hub -- so each contact is reached by a horizontal spine step plus a vertical
    (same-layer) drop instead of a diagonal.  The spine's wire ``start_layer`` is
    the earliest contact layer.  The whole spine is zero-phase spiders joined by
    simple edges, so it fuses back to the original hub under ZX spider fusion and
    the rewrite is semantics-preserving.

    Off-line non-tip contacts are treated like data qubits (grouped by layer and
    dropped to that layer's spine hub), so a gadget whose hub reaches only
    off-line contacts still gets a spine and its tip still gets a phase hub.
    """
    gadgets = [
        gadget
        for gadget in identify_phase_gadgets(model)
        if gadget["hub"] is not None and _gadget_spine_contacts(model, gadget)
    ]
    summaries: list[dict] = []
    for index, gadget in enumerate(gadgets):
        # Each gadget builds its spine/tip wires incrementally, so later gadgets'
        # contact/layer queries already see earlier spine nodes on their wires --
        # no re-derivation needed.
        summaries.append(_build_one_spine(model, gadget, index))
    model.assert_invariants()
    return summaries


def _own_phase_leaf(model: ShelobZX, hub: int) -> list[int]:
    """The hub's OWN ``split_out_phases`` leaf -- the angle it carried inline.

    A reduction that does not gadgetise can leave a PHASED spider as a gadget
    hub; ``split_out_phases`` hoists that phase onto a leaf on the hub's own
    wire, and that leaf is this gadget's angle tip.  ``_gadget_spine_contacts``
    cannot see it (same wire as the hub), so without this the hub's move to its
    spine would leave the leaf edge as a cross-wire layer gap.  Returned here, the
    leaf joins the tip wire, vertical on a trailing phase hub; moving the leg
    along the spine is a no-op after fusion.
    """
    return [
        n
        for n in sorted(model.neighbors(hub))
        if model.node(n).vdata.get("kind") == SPLIT_MULTI_LEG_PHASE_KIND
        and model.node(n).vdata.get("source_vertex") == hub
        and Fraction(model.node(n).phase) != 0
    ]


def _build_one_spine(model: ShelobZX, gadget: dict, index: int) -> dict:
    hub = gadget["hub"]
    # Spine spiders must share the hub's colour: a same-colour SIMPLE-edge chain
    # fuses back to the original hub, whereas mixing Z/X would change the operator
    # (a differently-coloured phase tip would fuse where it previously did not).
    hub_color = model.node(hub).type
    phase_tips = [t for t in gadget["tips"] if Fraction(model.node(t).phase) != 0]
    phase_tips += [t for t in _own_phase_leaf(model, hub) if t not in phase_tips]
    # Fully private tracks, offset well below the raw -1..-4 off-line tracks so a
    # gadget's spine/tip wires never share a wire with leftover raw-track nodes.
    hub_track = float(-_GADGET_TRACK_SPACING * (index + 1))
    tip_track = hub_track - 1.0

    # Contacts = on-chip data PLUS off-line non-tip contacts, treated the same:
    # each is grouped by its layer and dropped vertically to that layer's hub.
    contacts = _gadget_spine_contacts(model, gadget)
    by_layer: dict[int, list[int]] = defaultdict(list)
    for contact, layer in contacts:
        by_layer[layer].append(contact)
    sort_key = _contact_sort_key(model)
    for group in by_layer.values():
        group.sort(key=sort_key)
    first_layer = min(by_layer)
    last_layer = max(by_layer)

    # The spine is its own first-class wire (built incrementally -- nodes are
    # assigned to it as they are minted, never re-derived from placement).
    spine_key: TrackKey = ("off", hub_track)
    model.new_wire(spine_key, Role.PHASE_HUB, start_layer=first_layer)

    # Contiguous spine: a node at every layer first..last (data hub or noop),
    # then a trailing phase hub. The original hub is MOVED to become the first.
    layer_to_hub: dict[int, int] = {}
    spine_nodes: list[int] = []
    noops: list[int] = []
    previous: int | None = None
    for layer in range(first_layer, last_layer + 1):
        row = float(layer)
        if layer in by_layer:
            if layer == first_layer:
                node = hub
                model.set_placement(hub, (hub_track, row))
                model.set_phase(hub, 0)
                model.set_vdata(hub, "kind", SPLIT_PHASE_DATA_HUB_KIND)
                model.set_vdata(hub, "source_hub", hub)
                model.set_vdata(hub, "phase_gadget_index", index)
                model.assign_to_wire(hub, wire=spine_key)  # move onto the spine
            else:
                node = model.add_node(
                    hub_color,
                    phase=0,
                    vdata={
                        "kind": SPLIT_PHASE_DATA_HUB_KIND,
                        "source_hub": hub,
                        "phase_gadget_index": index,
                    },
                    qubit=hub_track,
                    row=row,
                    wire=spine_key,
                    after=previous,
                )
            layer_to_hub[layer] = node
        else:
            node = model.add_node(
                hub_color,
                phase=0,
                vdata={
                    "kind": SPLIT_PHASE_LAYER_NOOP_KIND,
                    "source_hub": hub,
                    "phase_gadget_index": index,
                },
                qubit=hub_track,
                row=row,
                wire=spine_key,
                after=previous,
            )
            noops.append(node)
        spine_nodes.append(node)
        previous = node

    # One trailing phase hub per phase tip (one when there is none): tip i sits
    # at layer ``last_layer + 1 + i``, so each tip needs its own hub to be
    # vertical on.  Which spine spider a tip hangs off is immaterial after fusion.
    phase_hubs: list[int] = []
    for offset in range(max(1, len(phase_tips))):
        node = model.add_node(
            hub_color,
            phase=0,
            vdata={
                "kind": SPLIT_PHASE_PHASE_HUB_KIND,
                "source_hub": hub,
                "phase_gadget_index": index,
            },
            qubit=hub_track,
            row=float(last_layer + 1 + offset),
            wire=spine_key,
            after=previous,
        )
        phase_hubs.append(node)
        spine_nodes.append(node)
        previous = node
    phase_hub = phase_hubs[0]

    for left, right in zip(spine_nodes, spine_nodes[1:]):
        if right not in model.neighbors(left):
            model.add_edge(left, right, EdgeKind.SIMPLE)

    # Vertical drops: move each contact's leg to its layer's data hub.
    moved_contacts: dict[int, int] = {}
    for layer, verts in by_layer.items():
        target_hub = layer_to_hub[layer]
        for v in verts:
            if target_hub == hub:
                continue  # already attached to the relocated original hub
            if _move_gadget_leg(model, hub, target_hub, v, align_row=float(layer)):
                moved_contacts[v] = target_hub

    # The phase tip is MOVED onto its own private tip wire and re-legged to the
    # trailing phase hub. That wire "starts late" at the phase hub's layer.
    # Tip i sits at ``last_layer + 1 + i`` (its counted depth on the tip wire), so
    # it is re-legged to the i-th trailing hub -- which is the one at that layer.
    tip_key: TrackKey = ("off", tip_track)
    moved_tips: dict[int, int] = {}
    if phase_tips:
        model.new_wire(tip_key, Role.PHASE_TIP, start_layer=last_layer + 1)
    for offset, tip in enumerate(phase_tips):
        model.set_placement(tip, (tip_track, float(last_layer + 1 + offset)))
        model.assign_to_wire(tip, wire=tip_key)
        if _move_gadget_leg(model, hub, phase_hubs[offset], tip):
            moved_tips[tip] = phase_hubs[offset]

    return {
        "source_hub": hub,
        "gadget_index": index,
        "spine_key": ("off", hub_track),
        "tip_key": ("off", tip_track),
        "first_layer": first_layer,
        "last_layer": last_layer,
        "data_hubs": [layer_to_hub[layer] for layer in sorted(layer_to_hub)],
        "noops": noops,
        "phase_hub": phase_hub,
        "phase_hubs": phase_hubs,
        "spine_nodes": spine_nodes,
        "moved_contacts": moved_contacts,
        "moved_tips": moved_tips,
    }


def _move_gadget_leg(
    model: ShelobZX,
    old_hub: int,
    new_hub: int,
    target: int,
    *,
    align_row: float | None = None,
) -> bool:
    """Move one hub-target leg (direct or H_BOX-bridged) from ``old_hub`` to ``new_hub``."""
    if old_hub == new_hub:
        return True
    if target in model.neighbors(old_hub):
        kind = model.edge_kind(old_hub, target)
        model.remove_edge(old_hub, target)
        if new_hub not in model.neighbors(target):
            model.add_edge(new_hub, target, kind)
        return True
    for bridge in model.neighbors(old_hub):
        if model.node(bridge).type != NodeType.H_BOX:
            continue
        if target not in model.neighbors(bridge):
            continue
        kind = model.edge_kind(old_hub, bridge)
        model.remove_edge(old_hub, bridge)
        if align_row is not None:
            model.set_placement(bridge, (model.placement(bridge)[0], align_row))
        if new_hub not in model.neighbors(bridge):
            model.add_edge(new_hub, bridge, kind)
        return True
    return False


# --- off-line non-tip contacts (treated like data qubits) ------------------


def _gadget_spine_contacts(model: ShelobZX, gadget: dict) -> list[tuple[int, int]]:
    """(contact, layer) for every data + off-line-non-tip contact of the hub.

    Every contact is grouped by its own layer (``layer_of`` = wire
    ``start_layer`` + counted depth) and dropped vertically to that layer's spine
    hub.  Two vertices of one wire never share a layer, so no spine hub can get a
    double contact (``assert_no_repeated_infra_wire_hub_contacts`` checks this).
    """
    hub = gadget["hub"]
    tips = set(gadget["tips"])
    out: list[tuple[int, int]] = []
    for contact in model.cross_wire_spider_contacts(hub):
        if model.data_qubit_of(contact) is not None or _is_offline_spine_contact(
            model, contact, tips
        ):
            out.append((contact, model.layer_of(contact)))
    return out


def _is_offline_spine_contact(model: ShelobZX, contact: int, tips: set[int]) -> bool:
    # contact is already known non-data (wire kind, not placement); an off-line
    # spine contact is any zero-phase non-tip spider that is not spine machinery.
    node = model.node(contact)
    return (
        contact not in tips
        and node.vdata.get("kind") not in _SPLIT_PHASE_KINDS
        and Fraction(node.phase) == 0
    )


def _contact_sort_key(model: ShelobZX):
    def key(contact: int) -> tuple[int, int, int]:
        qubit = model.data_qubit_of(contact)
        return (0, qubit, contact) if qubit is not None else (1, 0, contact)

    return key


# --------------------------------------------------------------------------
# Invariant: a spine data hub never double-contacts a wire.
# --------------------------------------------------------------------------


def assert_no_repeated_infra_wire_hub_contacts(model: ShelobZX) -> None:
    """Fail loud if any split-phase data hub contacts one wire at two vertices,
    or a gadget tip is not vertical on its phase hub.

    With per-vertex contact layers (see ``_gadget_spine_contacts``) neither can
    happen, and nothing shifts a spine after it is built.  If this fires, the
    layer bookkeeping is broken: fix it at the source, never splice around it.
    """
    for node in model.nodes():
        if node.vdata.get("kind") != SPLIT_PHASE_DATA_HUB_KIND:
            continue
        by_wire: dict[TrackKey, list[int]] = defaultdict(list)
        for contact in model.cross_wire_spider_contacts(node.id):
            by_wire[model.wire_of(contact)].append(contact)
        for wire_key, contacts in by_wire.items():
            if len(contacts) > 1:
                raise ValueError(
                    f"spine data hub {node.id} contacts wire {wire_key!r} at "
                    f"vertices {sorted(contacts)}; one operation may touch a "
                    f"wire only once -- contact-layer bookkeeping is broken"
                )
    for wire in model.wires():
        if wire.role is not Role.PHASE_TIP:
            continue
        for tip in wire.nodes():
            for hub in model.cross_wire_spider_contacts(tip):
                if (
                    model.node(hub).vdata.get("kind") == SPLIT_PHASE_PHASE_HUB_KIND
                    and model.layer_of(hub) != model.layer_of(tip)
                ):
                    raise ValueError(
                        f"gadget tip {tip} (layer {model.layer_of(tip)}) is not "
                        f"vertical on its phase hub {hub} (layer {model.layer_of(hub)})"
                    )


# --------------------------------------------------------------------------
# Shared boundary judgement: one definition for every caller.
# --------------------------------------------------------------------------


def boundary_edge_faithful(
    model: ShelobZX, boundary: int, partner: int, side: str
) -> bool:
    """True when a boundary's single connection is one the chip can actually deliver.

    An input/output is a *place on a patch*, not an operation, so its edge is
    realisable in exactly three shapes:

    * SAME WIRE, spider partner -- the partner lies in the wire's TERMINAL
      spider cluster (first cluster for an input, last for an output).  Fusion
      contracts a cluster to one spider, so which member vertex carries the leg
      is immaterial; a partner in an EARLIER cluster is a chord the patch would
      have to bypass.
    * SAME WIRE, boundary partner -- a bare identity wire, faithful only when
      nothing counted sits between the two.
    * CROSS WIRE -- the boundary sits vertically on a ``diagonal_ancilla``
      anchor at its own layer (only older model documents carry one).

    ``find_same_wire_chords``, ``model_diagonal_edges`` and the IR's
    ``assert_every_edge_realized`` all ask this question, so they share this
    one definition.

    Callers MUST resolve a one-H_BOX bridge to its far endpoint before calling:
    the H_BOX is a Hadamard marker, not a partner, and it rides its own
    ``('off', x.5)`` track whenever its two endpoints sit on different wires.
    """
    if side not in ("input", "output"):
        raise ValueError(f"boundary side must be 'input' or 'output', got {side!r}")
    if model.wire_of(partner) == model.wire_of(boundary):
        partner_node = model.node(partner)
        if partner_node.is_boundary():
            # bare identity wire; anything counted between makes it a chord
            return model.counted_consecutive_on_wire(boundary, partner)
        if not partner_node.is_spider():
            return False
        clusters = model.wire_spider_clusters(model.wire_of(boundary))
        terminal = clusters[0] if side == "input" else clusters[-1]
        return partner in terminal
    return (
        model.node(partner).vdata.get("kind") == DIAGONAL_ANCILLA_KIND
        and model.layer_of(partner) == model.layer_of(boundary)
    )


def resolve_boundary_partner(model: ShelobZX, boundary: int) -> tuple[int, int | None]:
    """``(partner, bridging H_BOX or None)`` for a degree-1 boundary; fail loud.

    A boundary carries exactly one edge -- that is what makes it a boundary --
    and at most one Hadamard marker sits on it (``flatten_hadamard_edges``
    leaves H_BOX nodes, and ``full_reduce`` never chains two: they would cancel).
    Anything else is a shape no caller here may guess at.
    """
    neighbours = sorted(model.neighbors(boundary))
    if len(neighbours) != 1:
        raise ValueError(
            f"boundary {boundary} has degree {len(neighbours)} (neighbours "
            f"{neighbours}); a boundary carries exactly one edge, so the diagram "
            f"is malformed"
        )
    partner, via = neighbours[0], None
    if model.node(partner).type == NodeType.H_BOX:
        ends = sorted(model.neighbors(partner))
        if len(ends) != 2:
            raise ValueError(
                f"boundary {boundary} touches H_BOX {partner} with neighbours "
                f"{ends}; a Hadamard marker on a boundary bridges exactly two "
                f"ends, so this is not a plain bridge"
            )
        via = partner
        partner = ends[0] if ends[1] == boundary else ends[1]
    return partner, via


def assert_no_boundary_terminal_fanout(model: ShelobZX) -> None:
    """Fail loud when one wire's terminal cluster is claimed by two same-side boundaries.

    A wire delivers at most ONE logical qubit's output and receives at most one
    input: its terminal fused spider holds a single patch state, so two outputs
    reading it would deliver the same qubit twice and lose the other -- silently,
    because both edges are individually "faithful".  Not seen in reduced
    diagrams; the guard exists because ``rename_diagonal_output_boundaries``
    moves outputs onto other wires, which could create one.
    """
    claims: dict[tuple, list[int]] = {}
    for side, group in (("input", model.inputs()), ("output", model.outputs())):
        for b in group:
            for neighbour in sorted(model.neighbors(b)):
                partner = neighbour
                if model.node(neighbour).type == NodeType.H_BOX:
                    ends = [x for x in model.neighbors(neighbour) if x != b]
                    if len(ends) != 1:
                        continue  # not a plain bridge: other guards own that
                    partner = ends[0]
                if not model.node(partner).is_spider():
                    continue
                key = model.wire_of(partner)
                clusters = model.wire_spider_clusters(key)
                if not clusters:
                    continue
                terminal = clusters[0] if side == "input" else clusters[-1]
                if partner in terminal:
                    claims.setdefault((key, side), []).append(b)
    for (key, side), members in sorted(claims.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if len(members) > 1:
            raise ValueError(
                f"wire {key!r} has its terminal spider cluster claimed by "
                f"{len(members)} {side} boundaries {sorted(members)}; one patch "
                f"state cannot deliver two logical qubits, so one of them would "
                f"be silently lost"
            )


# --------------------------------------------------------------------------
# Same-wire chords.  The walk never emits a chord, and
# ``walk_layering.assert_no_same_wire_chords`` reads this finder to fail loud.
# --------------------------------------------------------------------------


def find_same_wire_chords(model: ShelobZX) -> dict[str, list[tuple]]:
    """Every same-wire connection that patch persistence cannot realise.

    Three shapes, all judged with the model's own relaxed wire adjacency
    (``ShelobZX.counted_consecutive_on_wire`` -- ONE shared definition with the
    IR's ``assert_every_edge_realized``, so finder and assertion cannot drift):

    * ``direct``: a spider--spider model edge whose endpoints sit on one wire
      but are not (relaxed-)consecutive in counted order;
    * ``hbox``: the same shape reached through a single degree-2 H_BOX bridge
      (the H_BOX itself may sit on any wire; its two spider neighbours are the
      true endpoints);
    * ``boundary``: an input/output whose same-wire edge (direct or through one
      H_BOX bridge) lands outside the wire's terminal spider cluster -- first
      cluster for an input, last for an output, fusion making every member
      vertex of the terminal cluster equivalent -- or on the opposite boundary
      ACROSS intervening operations.  A bare identity wire (input--output with
      nothing counted between) is not a chord.

    Cross-wire shapes are deliberately not this finder's business: they are
    ``model_diagonal_edges``'.  Returns ``{"direct": [(u, v)],
    "hbox": [(hbox, u, v)], "boundary": [(b, partner, via, side)]}``.
    """
    direct: list[tuple[int, int]] = []
    for (u, v), _kind in model.edge_items():
        if not (model.node(u).is_spider() and model.node(v).is_spider()):
            continue
        if model.wire_of(u) != model.wire_of(v):
            continue
        if not model.counted_consecutive_on_wire(u, v):
            direct.append((u, v))

    hbox: list[tuple[int, int, int]] = []
    for h in sorted(n.id for n in model.nodes() if n.type == NodeType.H_BOX):
        pair = hbox_bridge_endpoints(model, h)
        if pair is None:
            continue
        u, v = pair
        if model.wire_of(u) != model.wire_of(v):
            continue
        if not model.counted_consecutive_on_wire(u, v):
            hbox.append((h, u, v))

    boundary: list[tuple[int, int, int | None, str]] = []
    seen_boundary_pairs: set[frozenset] = set()
    boundaries = set(model.inputs()) | set(model.outputs())
    for b in sorted(boundaries):
        side = "input" if b in model.inputs() else "output"
        for neighbour in sorted(model.neighbors(b)):
            partner, via = neighbour, None
            if model.node(neighbour).type == NodeType.H_BOX:
                others = [x for x in model.neighbors(neighbour) if x != b]
                if len(others) != 1:
                    raise ValueError(
                        f"boundary {b} touches H_BOX {neighbour} with unexpected "
                        f"neighbours {sorted(model.neighbors(neighbour))}"
                    )
                partner, via = others[0], neighbour
            if model.wire_of(partner) != model.wire_of(b):
                continue  # cross-wire boundary edges are model_diagonal_edges' business
            if model.node(partner).is_boundary():
                # input--output on ONE wire: an identity wire when nothing
                # counted sits between them; a chord (the edge would bypass the
                # wire's own operations) otherwise.
                if model.counted_consecutive_on_wire(b, partner):
                    continue
                key = frozenset((b, partner))
                if key in seen_boundary_pairs:
                    continue  # one rewrite per edge, not one per endpoint
                seen_boundary_pairs.add(key)
                boundary.append((b, partner, via, side))
                continue
            if not model.node(partner).is_spider():
                raise ValueError(
                    f"boundary {b} connects on its own wire to {partner} "
                    f"({model.node(partner).type.name}), which is neither a "
                    f"spider nor a boundary -- unrepresentable shape"
                )
            if boundary_edge_faithful(model, b, partner, side):
                continue  # lands in the wire's terminal cluster: not a chord
            boundary.append((b, partner, via, side))
    return {"direct": direct, "hbox": hbox, "boundary": boundary}


# --------------------------------------------------------------------------
# Deliver a cross-wire output by renaming, not routing.  Always runs under the
# walk (``pipeline.apply_walk_passes``), after the spine pass.
# --------------------------------------------------------------------------

#: vdata key on an output boundary this pass moved: the INT source qubit index
#: of the data wire it used to end.  An int, not the ``("data", k)`` wire key,
#: so the IR can rebuild the label as ``f"q{origin}"`` deterministically and the
#: provenance survives the source wire being pruned later.
RENAMED_OUTPUT_FROM = "renamed_output_from"

#: Wire roles that may DELIVER a renamed output.  Every one of these earns a
#: chip patch of its own, so "the output is read from this patch" is a statement
#: about something that exists.  PHASE_TIP is deliberately absent -- see the
#: pass docstring.
_RENAME_DELIVERY_ROLES = frozenset(
    {Role.DATA, Role.INFRA_HUB, Role.INFRA_TIP, Role.PHASE_HUB, Role.OFF_LINE}
)


def rename_diagonal_output_boundaries(model: ShelobZX) -> list[dict]:
    """Deliver a cross-wire output from the patch that ALREADY holds it.

    A logical qubit's identity is which patch holds it, so when an output's state
    already sits on another wire's terminal patch, delivering it is a classical
    relabelling.  This pass appends such an output boundary to the wire that holds
    its state (an output belongs at the end; ``wire_spider_clusters`` skips
    non-spiders, so no cluster changes) and stamps it with
    :data:`RENAMED_OUTPUT_FROM`.  No placement changes, so ``to_pyzx`` (which
    never reads the wire overlay) yields a byte-identical graph.

    After resolving one H_BOX bridge, each cross-wire output is classified by
    where its partner sits in its own wire's spider clusters:

    * ``perm``     -- partner is a boundary (an input at the wire's head);
      appending would make a chord.  Skipped.
    * ``anchored`` -- partner is a ``diagonal_ancilla`` at the boundary's own
      layer (older documents only).  Skipped: already vertical.
    * ``clean``    -- partner is in the wire's last cluster.  RENAMED.
    * ``move``     -- partner's cluster joins onward to the next one: the state
      moves after this point.  Skipped.
    * ``split``    -- partner's cluster is non-terminal and detached.  Skipped.

    NOTE: under the walk a skipped ``perm`` / ``move`` / ``split`` output stays
    cross-wire, so ``walk_layering.assert_no_diagonals`` rejects it.

    Plan, then execute: renames can chain (one wire both loses an output and
    delivers another), so validating as you go would make the "boundary is
    ``last()`` on its own wire" check depend on visiting order.  A rename changes
    no cluster membership, so every judgement on the pristine state stays true.

    Fails loud on: a malformed boundary or bridge; a partner that is neither
    spider nor boundary, or in no cluster; a source wire that is not
    ``("data", k)``; a source boundary that is not ``last()`` on its wire
    (moving it would shift later nodes); two same-side boundaries claiming one
    terminal cluster; and a PHASE_TIP delivering wire, which has no IR line or
    chip track to read from.

    Returns one summary per cross-wire output boundary, renamed or not.
    """
    before_layers = {
        node.id: model.layer_of(node.id) for node in model.nodes() if node.is_spider()
    }
    assert_no_boundary_terminal_fanout(model)

    plan: list[dict] = []
    summaries: list[dict] = []
    for b in sorted(model.outputs()):
        partner, via = resolve_boundary_partner(model, b)
        if model.wire_of(partner) == model.wire_of(b):
            continue  # chronological output on its own wire: nothing to rename
        source_key = model.wire_of(b)
        record: dict = {
            "boundary": b,
            "partner": partner,
            "via": via,
            "source_wire": source_key,
            "delivering_wire": model.wire_of(partner),
            "class": _classify_output_boundary(model, b, partner),
            "renamed": False,
        }
        summaries.append(record)
        if record["class"] != "clean":
            continue
        if source_key[0] != "data":
            raise ValueError(
                f"output boundary {b} sits on wire {source_key!r}, not a "
                f"('data', k) qubit line; only a data qubit's output can be "
                f"renamed onto another patch -- there is no source label for "
                f"anything else"
            )
        if model.wire_by_key(source_key).last() != b:
            raise ValueError(
                f"output boundary {b} is not the last node of its own wire "
                f"{source_key!r} (last is {model.wire_by_key(source_key).last()}); "
                f"moving it off the middle of a wire would shift every node after "
                f"it one layer earlier"
            )
        delivering = model.wire_by_key(record["delivering_wire"])
        if delivering.role is Role.PHASE_TIP:
            raise ValueError(
                f"output boundary {b} would be delivered by PHASE_TIP wire "
                f"{delivering.key!r}: an absorbed gadget tip is measured inside "
                f"its spine's phase operation, so it takes no IR line and no chip "
                f"track -- the output would be read from a patch that does not exist"
            )
        if delivering.role not in _RENAME_DELIVERY_ROLES:
            raise ValueError(
                f"output boundary {b} would be delivered by wire "
                f"{delivering.key!r} with unhandled role {delivering.role.name}; "
                f"only {sorted(r.name for r in _RENAME_DELIVERY_ROLES)} are known "
                f"to earn a chip patch of their own"
            )
        record["renamed"] = True
        record["origin_qubit"] = int(source_key[1])
        plan.append(record)

    # EXECUTE: every entry was validated on the pristine state, so order does not
    # matter.  The bridging H_BOX moves too; left behind, it would keep an empty
    # ('off', x.5) wire that ``remove_zero_node_wires`` cannot drop.
    for entry in plan:
        b = entry["boundary"]
        model.assign_to_wire(b, wire=entry["delivering_wire"])
        if entry["via"] is not None:
            model.assign_to_wire(entry["via"], wire=entry["delivering_wire"], before=b)
        model.set_vdata(b, RENAMED_OUTPUT_FROM, entry["origin_qubit"])

    model.assert_invariants()
    assert_no_boundary_terminal_fanout(model)
    drifted = sorted(
        v for v, layer in before_layers.items() if model.layer_of(v) != layer
    )
    if drifted:
        raise ValueError(
            f"rename_diagonal_output_boundaries moved {len(drifted)} spider(s) to a "
            f"different layer: {drifted[:8]}. Only BOUNDARY and H_BOX nodes may be "
            f"relocated, and only by appending to the END of a wire, so any layer "
            f"drift means an append landed mid-wire and every downstream operation "
            f"silently rescheduled"
        )
    return summaries


def _classify_output_boundary(model: ShelobZX, boundary: int, partner: int) -> str:
    """``perm`` / ``anchored`` / ``clean`` / ``move`` / ``split`` -- see the pass docstring."""
    node = model.node(partner)
    if node.is_boundary():
        return "perm"
    if not node.is_spider():
        raise ValueError(
            f"output boundary {boundary} connects cross-wire to {partner} "
            f"({node.type.name}), which is neither a spider nor a boundary -- an "
            f"unrepresentable shape this pass must not guess a class for"
        )
    wire_key = model.wire_of(partner)
    clusters = model.wire_spider_clusters(wire_key)
    index = next((i for i, group in enumerate(clusters) if partner in group), None)
    if index is None:
        raise ValueError(
            f"output boundary {boundary}'s partner {partner} lies in no spider "
            f"cluster of its own wire {wire_key!r}; wire_spider_clusters covers "
            f"every counted spider on a wire, so the wire overlay is corrupt"
        )
    # Checked BEFORE the terminal-cluster test: a one-node ancilla span IS its
    # wire's last cluster, so an already-anchored output would otherwise read as
    # "clean" and be renamed onto the very span that already carries it.
    if (
        node.vdata.get("kind") == DIAGONAL_ANCILLA_KIND
        and model.layer_of(partner) == model.layer_of(boundary)
    ):
        return "anchored"
    if index == len(clusters) - 1:
        return "clean"
    if _clusters_joined(model, clusters[index], clusters[index + 1]):
        return "move"
    return "split"


def _clusters_joined(model: ShelobZX, left: list[int], right: list[int]) -> bool:
    """True when two consecutive spider clusters are still connected onward.

    Cluster membership is same-colour SIMPLE edges only, so two clusters that are
    joined by a HADAMARD edge or across a colour change are separate entities
    that nevertheless pass the state onward -- the ``move`` class.  A shared
    H_BOX neighbour is that Hadamard link in node form.
    """
    tail, head = left[-1], right[0]
    if head in model.neighbors(tail):
        return True
    return any(
        model.node(bridge).type == NodeType.H_BOX and head in model.neighbors(bridge)
        for bridge in model.neighbors(tail)
    )


def _is_cross_wire_layer_gap(model: ShelobZX, u: int, v: int) -> bool:
    """True when ``u`` and ``v`` are on different wires at different layers."""
    return model.wire_of(u) != model.wire_of(v) and model.layer_of(u) != model.layer_of(v)


def hbox_bridge_endpoints(model: ShelobZX, hbox: int) -> tuple[int, int] | None:
    """The two spider endpoints of a degree-2 H_BOX bridge, or ``None``."""
    neighbors = list(model.neighbors(hbox))
    if len(neighbors) != 2:
        return None
    u, v = sorted(neighbors)
    if model.node(u).is_spider() and model.node(v).is_spider():
        return u, v
    return None


def model_diagonal_edges(model: ShelobZX) -> list[tuple]:
    """Every remaining cross-wire layer-gap connection (direct or H_BOX-bridged)."""
    diagonals: list[tuple] = []
    for node in model.nodes():
        if node.type != NodeType.H_BOX:
            continue
        pair = hbox_bridge_endpoints(model, node.id)
        if pair and _is_cross_wire_layer_gap(model, *pair):
            diagonals.append(("hbox", node.id, *pair))
    for (u, v), _kind in model.edge_items():
        if (
            model.node(u).is_spider()
            and model.node(v).is_spider()
            and _is_cross_wire_layer_gap(model, u, v)
        ):
            diagonals.append(("edge", u, v))
    # A boundary edge counts unless ``boundary_edge_faithful`` accepts it.  The
    # H_BOX bridge is resolved first: it rides its own ('off', x.5) track, so the
    # raw neighbour would always read as cross-wire.
    inputs = set(model.inputs())
    for b in sorted(inputs | set(model.outputs())):
        side = "input" if b in inputs else "output"
        for n in sorted(model.neighbors(b)):
            target = n
            if model.node(n).type == NodeType.H_BOX:
                others = [x for x in model.neighbors(n) if x != b]
                if len(others) == 1:
                    target = others[0]  # judge the far side of the bridge
            if not boundary_edge_faithful(model, b, target, side):
                diagonals.append(("boundary", b, target))
    return diagonals


def remove_zero_node_wires(model: ShelobZX) -> list[TrackKey]:
    """Drop wires that carry no operation at all; returns the removed wire keys.

    A wire whose nodes are only BOUNDARY and H_BOX has nothing for the compiler
    to do: ``counted_depth_on_wire`` skips H_BOX, so it contributes no layer, no
    operation and no leg, yet would claim a chip patch for the whole run.

    Eligibility is "no spiders on the wire", stronger than "does not interact":
    a wire with a phase spider is kept even if it joins nothing, so a
    non-Clifford angle is never dropped, and a removable wire carries only
    Hadamards (pure Clifford, so recoverable in software).

    Not semantics-preserving on its own.  The removed wire's
    H^k acts on a qubit of the input/output register, so the pruned graph fails
    ``assert_semantically_equivalent`` (``run_depth_pipeline`` verifies before
    pruning).  The output register is missing exactly these qubits; the saved
    model records them (``pruned``) and the consumer must reapply their Hadamards.
    """
    removable: list[TrackKey] = []
    for wire in model.wires():
        nodes = wire.nodes()
        if any(model.node(n).is_spider() for n in nodes):
            continue
        # unknown node type on the wire: this pipeline only ever produces
        # spiders, BOUNDARY and H_BOX, so W_INPUT/W_OUTPUT/Z_BOX/DUMMY here is
        # model corruption -- fail loud instead of quietly keeping the wire.
        unexpected = sorted(
            {
                model.node(n).type.name
                for n in nodes
                if model.node(n).type not in (NodeType.BOUNDARY, NodeType.H_BOX)
            }
        )
        if unexpected:
            raise ValueError(
                f"wire {wire.key!r} carries unexpected node type(s) "
                f"{unexpected} on a spider-free wire; this pipeline only "
                f"produces BOUNDARY/H_BOX there, so the model is corrupt"
            )
        # Never drop a wire that carries someone else's edge: a boundary here may
        # be the far end of another wire's permutation link.
        if any(
            model.wire_of(neighbour) != wire.key
            for n in nodes
            for neighbour in model.neighbors(n)
        ):
            continue
        removable.append(wire.key)
    for key in removable:
        model.remove_wire(key)
    return removable
