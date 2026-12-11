"""Semantic role classification for :class:`ShelobZX` nodes.

Pure model logic -- no pyzx.

After reduction many simplified spiders are parked on coarse off-line
tracks ``q=-1`` (hub) and ``q=-2`` (line).  Shelob reserves ``-1`` / ``-2`` for
non-Clifford PHASE gadgets (hubs and their angle tips); everything else off-line
is INFRA (``-3`` hub track / ``-4`` line track).
"""

from __future__ import annotations

from fractions import Fraction

from shelob.shelob_zx.graph import NodeType, Role, ShelobZX

# Alias kept for readers: a node's classification uses the same enum wires carry.
NodeRole = Role

# Out-of-range INTEGER pyzx tracks (q=-1, q=-2) are the phase hub/tip parking tracks.
# FRACTIONAL coordinates (q=3.5) are unrelated: ``flatten_hadamard_edges`` puts H_BOX
# nodes at edge midpoints, and the IR snaps a fractional spider via ``int(round(q))``.
_PHASE_HUB_TRACK = -1
_PHASE_TIP_TRACK = -2
_DIAGONAL_KINDS = frozenset({"diagonal_ancilla", "diagonal_ancilla_noop"})
_FRAC_EPS = 1e-6


def _is_clifford_phase(phase: object) -> bool:
    """True for multiples of pi/2 (including zero)."""
    p = Fraction(phase)
    if p == 0:
        return True
    doubled = p * 2
    return doubled == int(doubled)


def _parking_track(model: ShelobZX, node_id: int) -> int:
    """Coarse pyzx off-line track: ``round(qubit)``."""
    return round(float(model.placement(node_id)[0]))


def _cross_track_spider_contacts(model: ShelobZX, node_id: int) -> set[int]:
    """Spiders on a different track (by placement), through H_BOX bridges.

    Placement-based twin of ``ShelobZX.cross_wire_spider_contacts`` -- it works
    before the wire overlay exists, so classification can run at import without a
    preliminary wire pass.  On a track-derived overlay the two agree exactly.
    """
    own = round(float(model.placement(node_id)[0]), 6)
    found: set[int] = set()
    seen = {node_id}
    stack = [node_id]
    while stack:
        current = stack.pop()
        for neighbor in model.neighbors(current):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            node = model.node(neighbor)
            if node.type == NodeType.H_BOX:
                stack.append(neighbor)
            elif node.is_spider() and round(float(model.placement(neighbor)[0]), 6) != own:
                found.add(neighbor)
    return found


def _is_off_qubit_line(model: ShelobZX, node_id: int, num_qubits: int) -> bool:
    node = model.node(node_id)
    if node.vdata.get("kind") in _DIAGONAL_KINDS:
        return True
    q = float(model.placement(node_id)[0])
    if abs(q - round(q)) > _FRAC_EPS:  # fractional / between lines
        return True
    rounded = round(q)
    return rounded < 0 or rounded >= num_qubits


def classify_phase_gadget_nodes(model: ShelobZX) -> frozenset[int]:
    """Node ids belonging to a non-Clifford phase gadget (hubs + angle tips)."""
    num_qubits = len(model.inputs())
    spiders = [node.id for node in model.nodes() if node.is_spider()]
    off_line = {v for v in spiders if _is_off_qubit_line(model, v, num_qubits)}
    if not off_line:
        return frozenset()

    full_cross = {v: _cross_track_spider_contacts(model, v) for v in off_line}
    cross = {v: full_cross[v] & off_line for v in off_line}
    # TOTAL spider degree, chip contacts included: a genuine angle tip is a leaf of
    # the whole diagram.  Counting only off-line contacts would seed a shared gadget
    # bus (one hub leg plus data legs) as a PHASE_TIP, and the spine pass would then
    # leave its leg on the original hub.  Counted this way the bus is INFRA.
    degree = {v: len(full_cross[v]) for v in off_line}

    seeds = {
        v
        for v in off_line
        if not _is_clifford_phase(model.node(v).phase)
        and _parking_track(model, v) == _PHASE_TIP_TRACK
        and degree[v] == 1
    }
    phase_gadget = set(seeds)

    for v in off_line:
        if _parking_track(model, v) != _PHASE_HUB_TRACK:
            continue
        if any(n in seeds for n in cross[v]):
            phase_gadget.add(v)
            continue
        has_chip = any(
            not _is_off_qubit_line(model, n, num_qubits) for n in full_cross[v]
        )
        if has_chip and any(
            not _is_clifford_phase(model.node(n).phase) for n in cross[v]
        ):
            phase_gadget.add(v)

    phase_hubs = {v for v in phase_gadget if _parking_track(model, v) == _PHASE_HUB_TRACK}
    for hub in phase_hubs:
        for leaf in cross[hub]:
            # A true LEAF of the diagram, not just of the off-line neighbourhood:
            # the walk holds a spider as a chain of copies on the source's parking
            # track, so each copy has cross-track degree 1 but is not a tip.  Taken
            # as a tip, the spine pass would drop it and leave its leg on the hub.
            if degree[leaf] == 1 and len(model.neighbors(leaf)) == 1:
                phase_gadget.add(leaf)

    return frozenset(phase_gadget)


def classify_roles(model: ShelobZX) -> dict[int, NodeRole]:
    """Return ``node id -> semantic role`` for every spider in ``model``."""
    num_qubits = len(model.inputs())
    gadget = classify_phase_gadget_nodes(model)
    roles: dict[int, NodeRole] = {}
    for node in model.nodes():
        if not node.is_spider():
            continue
        v = node.id
        if not _is_off_qubit_line(model, v, num_qubits):
            roles[v] = NodeRole.DATA
            continue
        if node.vdata.get("kind") in _DIAGONAL_KINDS:
            roles[v] = NodeRole.INFRA_TIP
            continue
        on_hub_track = _parking_track(model, v) == _PHASE_HUB_TRACK
        if v in gadget:
            roles[v] = NodeRole.PHASE_HUB if on_hub_track else NodeRole.PHASE_TIP
        else:
            roles[v] = NodeRole.INFRA_HUB if on_hub_track else NodeRole.INFRA_TIP
    return roles


def assign_roles(model: ShelobZX) -> None:
    """Classify once and store each spider's semantic role on its node (in place).

    The gadget/infra heuristic is only valid on the fresh simplified graph, so this
    runs once at import; wire derivation then reads the stored roles and never
    re-classifies.
    """
    for node_id, role in classify_roles(model).items():
        model.node(node_id).role = role


def identify_phase_gadgets(model: ShelobZX) -> list[dict]:
    """Group phase-gadget structures: a hub, its angle tips, its data contacts.

    A trailing entry with ``hub=None`` is a non-Clifford tip not attached to any hub.
    """
    roles = classify_roles(model)
    hubs = sorted(v for v, role in roles.items() if role is NodeRole.PHASE_HUB)
    tips = sorted(v for v, role in roles.items() if role is NodeRole.PHASE_TIP)

    gadgets: list[dict] = []
    assigned_tips: set[int] = set()
    for hub in hubs:
        neighbors = model.cross_wire_spider_contacts(hub)
        hub_tips = sorted(tip for tip in tips if tip in neighbors)
        assigned_tips.update(hub_tips)
        data_vertices = sorted(
            v for v in neighbors if model.data_qubit_of(v) is not None
        )
        gadgets.append(
            {
                "hub": hub,
                "tips": hub_tips,
                "attached_data": data_vertices,
                "attached_data_qubits": {
                    v: model.data_qubit_of(v) for v in data_vertices
                },
            }
        )

    for tip in tips:
        if tip in assigned_tips:
            continue
        if _is_clifford_phase(model.node(tip).phase):
            continue
        gadgets.append(
            {
                "hub": None,
                "tips": [tip],
                "attached_data": [],
                "attached_data_qubits": {},
            }
        )
    return gadgets
