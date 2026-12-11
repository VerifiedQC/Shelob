"""
Route a ZX "spider" (one joint measurement), by default as a two-step merge per leg.

A leg is a ``horsman`` leg unless it is kinked (``--kinked-legs``) or a ``direct``
rejoin (``--cut-lives``); see ``routing.leg_mechanism``.  Slice t: the ancilla
region starts at the hub's port (the neighbour cell on its ``X_side`` / ``Z_side``)
and grows a dangling trunk whose tip face is prepared hub-coloured
(``bfs_route._assign_kept_cells``); each leg keeps one trunk cell, cut on two
opposite faces, and every other region cell is released after the hub merge.
Slice t+1 or later: each kept cell concluding-merges with its target through a corridor
leaving a wall face (``_route_pending_corridors``, recorded as ``concluding_merge``)
and is read out in the hub basis.  Qubit cells are never part of a region, and a
target is reached only on its own basis face.

Input is a ``zx_joint_meas`` line, e.g.::

    spider_5: joint_meas[meas_Z[q0], meas_X[q1], meas_X[q2]]

Leg order is preserved; the first leg is treated as the hub (central node).

Scheduling
----------
:func:`route_spiders_until_done` is the routing loop.  Two spiders conflict only
if they touch a shared qubit with *different* meas types (X vs Z), which
anticommute; spiders sharing a qubit with the *same* meas type commute and may
co-schedule on different ports, with cell collisions resolved by reservation and
partial deferral.  Program order decides which of two conflicting spiders waits
(:func:`first_schedule_timestep`).  A spider that cannot connect all its legs in
one timestep connects what it can; at timestep end the connected part commits as
a partial (``<name>_pN``) or the whole corridor is RELEASED -- a partial never
holds chip area between timesteps (``SpiderProgress`` in ``spider_partials.py``).
"""

from __future__ import annotations

import io
from shelob import settings as _settings
from dataclasses import replace
import sys
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import TextIO

from shelob.helpers.chip_object import (
    ChipGrid,
    claim_patch,
    inferred_patch_owner,
    release_patch_owner,
    require_patch_claim,
    validate_patch_ownership,
)
from shelob.helpers.chip_maintenance import (
    planned_cap_cells,
    clear_spider_markings as _clear_spider_markings,
    has_unexpired_concluding as _has_unexpired_concluding,
    mark_concluding as _mark_concluding,
    mark_phase_meas as _mark_phase_meas,
    mark_s_patch as _mark_s_patch,
    mark_spider as _mark_spider,
    phase_waits_for_cap as _phase_waits_for_cap,
    qubits_with_concluding_patches as _qubits_with_concluding_patches,
)
from shelob.helpers.routing_helper import (
    leg_ports,
    patch_basis_axis as _patch_basis_axis,
    qubit_cell_map,
    routing_blocked,
    side_neighbors,
)
from shelob.routing.cell_tags import noop_block_tag, noop_role, phase_edge_partial_tag, reset_role
from shelob.routing.bfs_route import (
    chip_edge_goal_cells as _chip_edge_goal_cells,
    bfs_dedicated_path,
    grow_spider_region,
    kept_contact_block as _kept_contact_block,
    kept_exit_faces as _kept_exit_faces,
    route_cross_tree,
)
from shelob.routing.births import allocate_patch, birth_cell, unallocate_patch
from shelob.helpers.initialize_chip import patch_sides_at
from shelob.routing.concluding_merge_plan import DEFAULT_CONCLUDING_MERGE_PLAN, ConcludingMergePlanner
from shelob.routing.leg_mechanism import TWO_STEP_MECHANISMS as _TWO_STEP_MECHANISMS, leg_mechanisms
from shelob.routing.record_names import partial_label, partial_root, record_base, split_root_name
from shelob.routing.routing_schedule import Operation, RoutingSchedule, h_blocks_for
from shelob.translation.seams import assert_wall_cells_are_whole_tiles as _assert_wall_cells, op_name
from shelob.routing.spider_batching import (
    ChipReadView as _ChipReadView,
    DEFAULT_ROUTE_LAYERING,
    PendingOps,
    ROUTE_LAYERING_MODES,
    assert_no_anticommuting_connection as _assert_no_anticommuting_connection,
    concluding_blocks_batch as _concluding_blocks_batch,
    first_schedule_timestep,
    item_blocked_by_earlier_remaining as _item_blocked_by_earlier_remaining,
    leg_blocked_by_other_ops as _leg_blocked_by_other_ops,
    partial_connectable_qubits as _partial_connectable_qubits,
    phase_leg as _phase_leg,
    progress_qubit_meas as _progress_qubit_meas,
    schedule_item_qubit_meas as _schedule_item_qubit_meas,
    schedule_items_conflict as _schedule_items_conflict,
    schedule_meas_dicts_conflict as _schedule_meas_dicts_conflict,
    skip_qubits_for_spider as _skip_qubits_for_spider,
    stale_life_legs as _stale_life_legs_of,
)
from shelob.routing.spider_deallocation import (
    deallocate_completed_last_use_qubits as _deallocate_completed_last_use_qubits,
)
from shelob.routing.spider_partials import (
    SpiderProgress as _SpiderProgress,
    assert_joint_region_connected as _assert_joint_region_connected,
    chip_legs as _chip_legs,
    partial_split_is_valid_fission as _partial_split_is_valid_fission,
    split_incomplete_partials as _split_incomplete_partials,
    PhaseEdgeProgress as _PhaseEdgeProgress,
    route_phase_edge_step as _route_phase_edge_step,
)
from shelob.routing.spider_schedule import (
    ConcludingCorridor as _ConcludingCorridor,
    NoOpBlock,
    PatchReset,
    PartialRoutingScope as _PartialRoutingScope,
    PhaseMeas,
    ScheduleItem,
    Spider,
    SpiderLeg,
    is_s_gate_phase,
    leg_basis as _leg_basis,
    phase_basis as _phase_basis,
)
from shelob.translation.joint_meas_parse import legs_from_raw

Coord = tuple[int, int]
# face -> unit step, for the kept cell's cut / wall faces (matches ``seams``)
_FACE_STEP: dict[str, Coord] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}


class RoutingIncompleteError(RuntimeError):
    """Routing stopped with work outstanding (stagnation or ``max_timesteps``).

    The routed schedule does not implement the circuit, so it is a failure, not a
    return value.  The stop narration is attached as ``diagnostics`` so a raise
    does not lose it.  NOTE: the "no conflict-free batch" stop still returns a
    non-empty ``leftover`` instead of raising.

    ``str(exc)`` MUST STAY ONE LINE and never carry the diagnostics: ``main`` writes
    it into a tab-separated failure log parsed one line per failure.
    """

    def __init__(self, message: str, *, diagnostics: str = "") -> None:
        self.diagnostics = diagnostics
        super().__init__(" ".join(message.split()))


class _Tee:
    """Write to the router's narration stream AND capture a copy for the exception.

    The narration is normally an ``io.StringIO`` the caller shows the tail of, so the
    diagnostics still have to reach it; but a raise unwinds past that handling, so the
    exception needs its own copy or the explanation is lost.
    """

    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, text: str) -> int:
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self._streams:
            flush = getattr(stream, "flush", None)
            if flush is not None:
                flush()


def _hard_edge_note(chip: ChipGrid) -> str:
    """Name the routing region when one is in force, so a failure is attributable.

    A hard region never clears, so a leg it blocks is a geometry limit, not
    contention.  A chip with no region gets an empty note.
    """
    region = chip.region
    if region is None:
        return ""
    return (
        f" (hard chip edges: routable region rows {region.row_lo}..{region.row_hi}, "
        f"cols {region.col_lo}..{region.col_hi} of a {chip.rows}x{chip.cols} grid; "
        f"this boundary is static and never clears, so a leg it blocks is a geometry "
        f"limit, not contention)"
    )

def _revert_failed_partial_attempt(
    chip: ChipGrid,
    added: Sequence[Coord],
    *,
    reserved: set[Coord] | None = None,
) -> None:
    """Rollback a same-layer partial attempt that did not make useful progress."""
    _revert_ancilla_growth(chip, added)
    if reserved is not None:
        reserved.difference_update(set(added))


def _revert_ancilla_growth(chip: ChipGrid, coords: Sequence[Coord]) -> None:
    """Clear transient ancilla cells after a failed whole-gadget attempt."""
    for r, c in coords:
        cell = chip.cell(r, c)
        if cell.meta.get("qubit_id") is not None:
            continue
        release_patch_owner(chip, (r, c), kinds=frozenset({"pathing"}))
        cell.status = "·"
        cell.meta.pop("pathing", None)
        cell.meta.pop("path_route", None)
        cell.meta.pop("spider", None)
        cell.meta.pop("partial", None)


def claim_s_patch_cell(
    chip: ChipGrid,
    item: PhaseMeas,
    reserved: set[Coord] | frozenset[Coord],
) -> Coord | None:
    """The first free basis-side neighbour of the qubit patch, or None.

    Candidates are tried in deterministic order, which is also the contention
    rule: two qubits can never claim one shared cell in a timestep, because the
    second op sees the first's cell reserved and takes its opposite same-basis
    cell -- and defers to the next timestep when both are blocked.
    """
    qmap = qubit_cell_map(chip)
    q_cell = qmap.get(item.qubit)
    if q_cell is None:
        raise ValueError(f"{item.name}: qubit q{item.qubit} is not placed on the chip")
    side_key = f"{_phase_basis(item)}_side"
    blocked = routing_blocked(chip, reserved)
    for cand in sorted(side_neighbors(chip, q_cell, side_key)):
        if cand in blocked or inferred_patch_owner(chip[cand]) is not None:
            continue
        return cand
    return None


#Essentially route from given qubit to the nearest reachable chip-edge cell
def route_phase_meas(chip: ChipGrid, phase: PhaseMeas, *, reserved: set[Coord] | frozenset[Coord] = frozenset()) -> list[Coord]:
    """BFS from the qubit's meas-side port to the nearest reachable chip-edge cell."""
    qmap = qubit_cell_map(chip)
    q_cell = qmap.get(phase.qubit)
    if q_cell is None:
        raise ValueError(f"{phase.name}: qubit q{phase.qubit} is not placed on the chip")

    route_blocked = routing_blocked(chip, reserved)
    start_ports = leg_ports(chip, q_cell, phase.meas, route_blocked)
    if not start_ports:
        raise ValueError(f"{phase.name}: no open port on q{phase.qubit}")

    edge_goals = _chip_edge_goal_cells(chip, route_blocked)
    if not edge_goals:
        raise ValueError(f"{phase.name}: no reachable chip-edge goals")

    best: list[Coord] | None = None
    #route using BFS from the start port to the nearest reachable chip-edge cell
    #not including blocked cells 
    for start in start_ports:
        path = bfs_dedicated_path(start, edge_goals, chip.rows, chip.cols, route_blocked, region=chip.region)
        if path is not None and (best is None or len(path) < len(best)):
            best = path
    if best is None:
        raise ValueError(f"{phase.name}: no BFS path from q{phase.qubit} to chip edge")
    return best


def _resolve_noop_block_coord(
    chip: ChipGrid,
    noop: NoOpBlock,
    *,
    reserved: set[Coord] | frozenset[Coord],
    qmap: dict[int, Coord] | None = None,
) -> Coord | None:
    """Where ``noop``'s patch IS right now, re-read from the chip.

    ``qmap`` lets a caller resolving many markers on an UNCHANGED chip build
    ``qubit_cell_map`` once instead of per marker (a whole-chip scan each time).
    Pass it ONLY where nothing between the calls writes ``qubit_id`` -- the same
    read-only condition ``ChipReadView`` rests on, checked at the hoisted site."""
    if qmap is None:
        qmap = qubit_cell_map(chip)
    return qmap.get(noop.qubit)


def _mark_noop_block(chip: ChipGrid, noop: NoOpBlock, coord: Coord) -> bool:
    cell = chip[coord]
    if cell.meta.get("qubit_id") is not None:
        cell.meta["noop_block"] = noop.name
        cell.meta["schedule_role"] = noop_role(noop.name)
        return True
    if not claim_patch(chip, coord, "pathing", noop.name):
        return False
    cell.meta["noop_block"] = noop.name
    cell.meta["schedule_role"] = noop_role(noop.name)
    cell.status = f"pathing_{noop.name}"
    cell.meta["pathing"] = noop.name
    cell.meta["path_route"] = noop_block_tag(noop.name)
    return True


def _spider_operation(spider: Spider, region: Sequence[Coord] = (), ports=None, *, cap_blocks: dict[int, set[Coord]] | None = None, tips: dict[Coord, str] | None = None) -> Operation:
    """An :class:`Operation` for schedule export: one joint measurement = one spider.

    ``region`` is the ancilla region that realized the merge, captured here because
    the corridor is released right after the commit.  ``cap_blocks`` (the planned
    ``leg_concluding_blocks``) give the record its per-leg ``caps`` through the same
    ``planned_cap_cells`` rule ``mark_concluding`` stamps with; ``mechanisms`` come
    from ``leg_mechanisms`` over the exported legs.
    """
    legs = list(spider.legs)
    ports = dict(ports or {})
    parts = ", ".join(f"{leg.meas}[q{leg.qubit}]" for leg in legs)
    from shelob.routing import kink as _kink

    # the per-leg mechanism (hub = the star centre, legs[0]) over the EXPORTED legs
    # so they agree with ``raw``
    mechanisms = tuple(
        (int(q), m)
        for q, m in leg_mechanisms(spider, spider.legs[0], legs).items()
    )
    kinked = _kink.chosen_for(spider.name) if _kink.enabled() else None
    kinked_here = bool(kinked) and any(q == kinked[0] for q, m in mechanisms if m == "kink")
    # ``--kinked-legs`` (``routing.kink_route``): the kinked leg's slice-t cells are two
    # runs, hub side and leg side, joined only through slice t-1
    route = _kink.route_for(spider.name) if kinked_here else None
    joined = list(region) + ([node[:2] for node, _c in route.path if node[2] == -1] if route is not None else [])
    # Same invariant as the partial-commit path: every leg has to merge through one
    # shared corridor, and this is the last place the realizing geometry is in hand.
    _assert_joint_region_connected(spider.name, joined, ports)
    # A two-step leg has no port on this record (its concluding merge is a later
    # ``concluding_merge``), so its H block -- if walled -- rides that corridor; an
    # oriented kink's H block sits on its dip or rise (``kink_hadamard``), not on a tile.
    deferred = frozenset(int(q) for q, m in mechanisms if m in _TWO_STEP_MECHANISMS)
    if route is not None:
        deferred |= {int(kinked[0])}
    h_blocks = h_blocks_for(legs, ports or {}, deferred=deferred)
    # Every H block must be a whole tile of this region: the wall is then the
    # tile's closed boundary (twist-free by construction). Last place the
    # realizing geometry is in hand; validate_routed re-checks the document.
    _assert_wall_cells(spider.name, region, h_blocks)
    # per-leg cap cells over the EXPORTED legs (a two-step leg's cap is its kept
    # trunk cell, ``_assign_kept_cells``)
    from shelob.routing import kink as _kink_caps

    _nosettle = _kink_caps.no_settle_qubit(spider.name)
    caps = tuple(
        (int(q), int(r), int(c))
        for q, cells in planned_cap_cells(legs, ports or {}, cap_blocks).items()
        if q != _nosettle
        for r, c in sorted(cells)
    )
    deferred_walls = tuple(sorted(
        int(leg.qubit) for leg in legs
        if leg.qubit in deferred and getattr(leg, "hadamard", False)
        and not (route is not None and leg.qubit == kinked[0])
    ))
    kink_cells = tuple((int(kinked[0]), int(r), int(c)) for r, c in kinked[1]) if kinked_here else ()
    kink_path = tuple(
        (int(r), int(c), int(sl), "".join(cube)) for (r, c, sl), cube in route.path
    ) if route is not None else ()
    kink_h = -1 if route is None or route.hadamard_at is None else int(route.hadamard_at)
    return Operation(kink=kink_cells, kink_path=kink_path, kink_hadamard=kink_h, name="joint_meas", qubits=tuple(sorted({leg.qubit for leg in legs})), ancillas=(spider.name,), raw=f"{spider.name}: joint_meas[{parts}]", region=tuple(region), ports=tuple((int(_q), int(_rc[0]), int(_rc[1])) for _q, _rc in (ports or {}).items()), h_blocks=h_blocks, mechanisms=mechanisms, caps=caps, deferred_walls=deferred_walls, tips=tuple((int(r), int(c), str(f)) for (r, c), f in sorted((tips or {}).items())))


def _measured_qubit_bases(completed_ops: Sequence[Operation]) -> dict[int, str]:
    """Qubit -> basis for every leg committed in ``completed_ops`` this timestep."""
    bases: dict[int, str] = {}
    # One parser for every record shape (``joint_meas_parse``): a phase line
    # "name: meas[meas_X[q3], ...]" has one leg; a concluding-merge corridor
    # "spider_17_c4: concluding_merge[meas_X[q4]]" is the concluding merge of one two-step
    # leg, in that leg's own basis; a no_op / reset line has no leg.
    for op in completed_ops:
        for q, basis in legs_from_raw(op.raw):
            bases[int(q)] = basis
    return bases


def _scheduled_qubit_use_counts(schedule: Sequence[ScheduleItem]) -> dict[int, int]:
    """Number of remaining scheduled operations that touch each chip qubit."""
    counts: dict[int, int] = defaultdict(int)
    for item in schedule:
        for q in _schedule_item_qubit_meas(item):
            counts[q] += 1
    return counts


def _active_partial_reservations(
    chip: ChipGrid,
    active: Sequence[_SpiderProgress],
) -> set[Coord]:
    """Cells that active partials keep unavailable during the current timestep.

    Only the corridor each partial is holding.  PLANNED caps are deliberately not
    reserved: a partial writes its caps with ``mark_concluding`` when it COMMITS, and
    reserving a not-yet-written cap would give those cells a claim that never
    expires (``leg_merge_ports`` persists across timesteps), which can deadlock
    neighbours that need those ports.
    """
    reserved: set[Coord] = set()
    for prog in active:
        reserved |= prog.region_set
    return reserved


def _end_timestep_cleanup(
    chip: ChipGrid,
    *,
    completed_ops: Sequence[Operation],
    remaining_qubit_uses: dict[int, int],
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence[_SpiderProgress],
    output_tracks: frozenset[int] = frozenset(),
    pending_targets: frozenset[int] = frozenset(),
    touched_extra: frozenset[int] = frozenset(),
) -> set[int]:
    """Release no-longer-live resources after all routing for a timestep settles.

    ``pending_targets``: targets of two-step legs whose concluding merge has not happened
    yet; they stay alive until it does.  ``touched_extra``: the
    targets whose concluding merge happened THIS slice, so the ordinary last-use test
    runs on them now."""
    freed_qubits = _deallocate_completed_last_use_qubits(
        chip, completed_ops, remaining_qubit_uses, remaining, active,
        protected=output_tracks, pending_targets=pending_targets, touched_extra=touched_extra,
    )
    return freed_qubits


def _two_step_targets(completed_ops: Sequence[Operation]) -> frozenset[int]:
    """The targets of every two-step leg committed in ``completed_ops``.

    Their concluding merge lands in a later slice, so the patch must not be deallocated at
    the commit slice."""
    out: set[int] = set()
    for op in completed_ops:
        if op.name != "joint_meas":
            continue
        for q, m in op.mechanisms:
            if m in _TWO_STEP_MECHANISMS:
                out.add(int(q))
    return frozenset(out)


def _schedule_layer_for_item(item: ScheduleItem | _SpiderProgress) -> int | None:
    if isinstance(item, _PhaseEdgeProgress):
        schedule_item = item.phase
    else:
        schedule_item = item.spider if hasattr(item, "spider") else item
    layer = getattr(schedule_item, "schedule_layer", None)
    return int(layer) if layer is not None else None


def _defer_past_open_layers(
    batch: Sequence[ScheduleItem], pending_corridors: Sequence[_ConcludingCorridor],
) -> tuple[list[ScheduleItem], list[ScheduleItem]]:
    """The one-step overlap's re-check: ``(kept, deferred)`` split of this slice's
    batch once the concluding merges have routed.  A concluding merge still pending keeps its
    owner's layer open, so every batch item of a LATER layer waits (deferred, not
    started); unlayered items and the open layer's own items go ahead.  The batch
    was chosen assuming each concluding merge due this slice lands in it, so this only
    bites on a lost replay.  ``--route_layering overlap`` only: ``strict``'s batch
    never holds a later layer, and ``relaxed`` never holds one back."""
    open_layers = [
        int(item.schedule_layer) for item in pending_corridors
        if item.schedule_layer is not None
    ]
    if not open_layers or not batch:
        return list(batch), []
    open_layer = min(open_layers)
    kept: list[ScheduleItem] = []
    deferred: list[ScheduleItem] = []
    for item in batch:
        layer = _schedule_layer_for_item(item)
        (kept if layer is None or layer <= open_layer else deferred).append(item)
    return kept, deferred


def _front_schedule_layer(
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence[_SpiderProgress | _PhaseEdgeProgress] = (),
) -> int | None:
    """Earliest schedule layer among remaining operations and active partials."""
    if isinstance(remaining, PendingOps):
        # incremental min from the queue; only the (small) active set is walked
        layers = [
            layer
            for item in active
            if (layer := _schedule_layer_for_item(item)) is not None
        ]
        queued = remaining.min_layer()
        if queued is not None:
            layers.append(queued)
        return min(layers) if layers else None
    layers = [
        layer
        for item in (*remaining, *active)
        if (layer := _schedule_layer_for_item(item)) is not None
    ]
    if not layers:
        return None
    return min(layers)


def _remaining_at_next_schedule_layer(
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence[_SpiderProgress | _PhaseEdgeProgress] = (),
) -> tuple[int | None, list[ScheduleItem]]:
    """Earliest front ``schedule_layer`` and remaining operations in that layer."""
    next_layer = _front_schedule_layer(remaining, active)
    if next_layer is None:
        return None, list(remaining)
    if isinstance(remaining, PendingOps):
        return next_layer, remaining.items_at_layer(next_layer)
    return next_layer, [
        item
        for item in remaining
        if getattr(item, "schedule_layer", None) == next_layer
    ]


def _why_item_skipped_for_batch(
    item: ScheduleItem,
    seq: Sequence[ScheduleItem],
    index: int,
    *,
    active: Sequence["_SpiderProgress"],
    chip: ChipGrid | None,
    partial_scope: _PartialRoutingScope,
) -> str:
    """Best-effort reason ``first_schedule_timestep`` did not pick this item.

    MIRRORS the conditions in ``spider_batching.first_schedule_timestep`` -- the
    two are parallel implementations of one rule and drift silently, so any
    change to the gate belongs here too.
    """
    # the barrier IS the batcher's rule, so ask it directly
    if _item_blocked_by_earlier_remaining(item, index, seq):
        return "awaiting earlier op on same qubit/gadget line"
    concluding_qubits = _qubits_with_concluding_patches(chip) if chip is not None else set()
    active_held_qubits = {q for p in active for q in _progress_qubit_meas(p)}
    if partial_scope.item_allows_partial(item) and chip is not None:
        if not _partial_connectable_qubits(item, active, chip):
            return "no qubits connectable (concluding patch or blocked port)"
        return "basis/qubit conflict with an earlier batch candidate"
    if isinstance(item, NoOpBlock):
        if any(item.qubit in _schedule_item_qubit_meas(seq[k]) for k in range(index)):
            return f"q{item.qubit} used earlier in schedule"
        if item.qubit in active_held_qubits:
            return f"q{item.qubit} held by active partial"
        if item.qubit in concluding_qubits:
            return f"q{item.qubit} blocked by concluding patch"
        return "not selected this timestep (ordering or noop block conflict)"
    if isinstance(item, PatchReset):
        # Mirror the batcher's PatchReset wait conditions: a patch whose cap (kept
        # cell) has not concluding-merged yet must not be re-initialised, so the handover
        # waits for the cap to clear rather than erroring.
        if item.qubit in concluding_qubits:
            return (
                f"waiting for concluding cap on q{item.qubit} to clear "
                f"(settling merge on outgoing line {item.outgoing_line!r} before "
                f"handover to {item.incoming_line!r})"
            )
        if item.qubit in active_held_qubits:
            return f"q{item.qubit} held by active partial"
        if any(
            item.qubit in _schedule_item_qubit_meas(seq[k])
            for k in range(index)
        ):
            return f"q{item.qubit} used earlier in schedule"
    if isinstance(item, PhaseMeas):
        qubit = item.qubit
        if any(
            qubit in _schedule_item_qubit_meas(seq[k])
            for k in range(index)
        ):
            return f"q{qubit} used earlier in schedule"
        if qubit in active_held_qubits:
            return f"q{qubit} held by active partial"
        if qubit in concluding_qubits and _phase_waits_for_cap(
                chip, qubit, _phase_basis(item), pending_only=True):
            if item.reinit is not None:
                # wire timeline break: the readout before the fresh preparation
                # waits for the old life's cap whatever its basis
                return (
                    f"q{qubit} blocked by concluding patch (the earlier patch life "
                    f"must settle before it is measured out and re-initialised)"
                )
            return f"q{qubit} blocked by concluding patch"
    if any(_schedule_items_conflict(item, seq[k]) for k in range(index)):
        return "basis conflict with earlier schedule item"
    if isinstance(item, Spider) and any(
        _schedule_meas_dicts_conflict(
            _schedule_item_qubit_meas(item),
            _progress_qubit_meas(prog),
        )
        for prog in active
    ):
        return "basis conflict with active partial"
    return "not selected this timestep (ordering or batch conflict)"


def _probe_routing_failure(
    item: ScheduleItem,
    chip: ChipGrid,
    *,
    reserved: set[Coord] | frozenset[Coord],
    active: Sequence["_SpiderProgress"],
    partial_scope: _PartialRoutingScope,
) -> str:
    """Why an item in this timestep's batch would defer (read-only where possible).

    ``reserved`` is the LIVE reservation set from the routing loop; a locally
    rebuilt approximation misdiagnoses defers as "unexpected".
    """
    if isinstance(item, PhaseMeas):
        # The loop's cap gate runs before either route below (the PhaseMeas
        # branch of ``route_spiders_until_done``), so a phase op it deferred must
        # not be reported as "unexpected defer" here.
        if _leg_blocked_by_other_ops(
            _phase_leg(item), active=active, self_spider=None, chip=chip, measured_bases={},
        ):
            return (
                f"settling gate: q{item.qubit} carries a live cap or opposite-basis hold "
                f"this meas_{_phase_basis(item)} phase op may not share "
                f"(leg_blocked_by_other_ops)"
            )
        if is_s_gate_phase(item):
            if claim_s_patch_cell(chip.copy(), item, frozenset(reserved)) is None:
                side = _phase_basis(item)
                return (
                    f"both {side}-side cells of q{item.qubit} are blocked "
                    f"for the S patch"
                )
            return "S patch cell available (unexpected defer)"
        try:
            route_phase_meas(chip.copy(), item, reserved=frozenset(reserved))
        except ValueError as exc:
            return str(exc)
        return "edge path found (unexpected defer)"
    if isinstance(item, NoOpBlock):
        chip_probe = chip.copy()
        reserved_probe: set[Coord] = set(reserved)
        coord = _resolve_noop_block_coord(
            chip_probe, item, reserved=reserved_probe
        )
        if coord is None:
            return "no-op block has no physical patch"
        if coord in reserved_probe:
            return f"no-op patch {coord} is reserved"
        owner = inferred_patch_owner(chip_probe[coord])
        if owner is not None and owner != ("qubit", f"q{item.qubit}"):
            return f"no-op patch {coord} is occupied by {owner[0]}:{owner[1]}"
        if not _mark_noop_block(chip_probe, item, coord):
            return f"no-op patch {coord} is occupied"
        return "no-op patch available (unexpected defer)"
    if isinstance(item, PatchReset):
        # A handover has no legs, so the spider probes below do not apply.  Its only
        # legitimate waits are the outgoing occupant's cap and a patch reservation.
        # Read-only: no chip mutation, no claims.
        if item.qubit in _qubits_with_concluding_patches(chip):
            return (
                f"waiting for concluding cap on q{item.qubit} to clear "
                f"(outgoing line {item.outgoing_line!r} is still settling its "
                f"final merge before handover to {item.incoming_line!r})"
            )
        coord = qubit_cell_map(chip).get(item.qubit)
        if coord is None:
            return (
                f"chip qubit q{item.qubit} (track shared by "
                f"{item.outgoing_line!r} -> {item.incoming_line!r}) has no patch "
                f"to reset"
            )
        if coord in reserved:
            return f"patch {coord} is reserved this timestep"
        return "patch handover pending"
    spider = item
    chip_probe = chip.copy()
    reserved_probe: set[Coord] = set(reserved)
    skip = _skip_qubits_for_spider(spider, active, chip_probe, {})
    grow_kw: dict = {
        "reserved": reserved_probe,
        "skip_qubits": skip,
    }
    try:
        added, connected, _, leg_merge_ports, leg_concluding_blocks = grow_spider_region(
            chip_probe,
            spider,
            **grow_kw,
        )
    except ValueError as exc:
        return str(exc)
    if not connected:
        return "no legs connectable (congestion or blocked ports)"
    target_qubits = {
        leg.qubit
        for leg in _chip_legs(
            spider,
            declared=partial_scope.declared_qubits or None,
        )
    }
    if not target_qubits <= connected:
        return f"partial only ({len(connected)}/{len(target_qubits)} leg(s) connectable)"
    if not added:
        return "no region growth (congestion)"
    return "routing probe succeeded (unexpected defer)"


def _print_routing_stop_diagnostics(
    chip: ChipGrid,
    out: TextIO,
    *,
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence["_SpiderProgress"],
    partial_scope: _PartialRoutingScope,
    reserved: set[Coord] | frozenset[Coord] = frozenset(),
    noop_defer_reasons: dict[str, str] | None = None,
    timestep: int | None = None,
    active_phase_edges: Sequence[_PhaseEdgeProgress] = (),
    pending_corridors: Sequence[_ConcludingCorridor] = (),
    route_layering: str = DEFAULT_ROUTE_LAYERING,
) -> None:
    """Chip layout plus the next schedule layer's blocked / failing operations.

    ``pending_corridors`` / ``route_layering`` mirror the live batch rule, so a
    layer held by a pending concluding merge reads as held here too."""
    shown_limit = 40  # items listed per section before "... and N more"
    # Diagnostics must not mutate live routing state: operate on a copy of the
    # chip.
    chip = chip.copy()
    _print_chip_on_routing_stop(chip, out, timestep=timestep)
    if noop_defer_reasons:
        out.write(f"No-op defer reasons ({len(noop_defer_reasons)}):\n")
        for name in sorted(noop_defer_reasons):
            out.write(f"  {name}: {noop_defer_reasons[name]}\n")
        out.write("\n")

    if active:
        out.write(f"Active partials ({len(active)}):\n")
        for prog in active[:shown_limit]:
            out.write(
                f"  {prog.spider.name}: connected {len(prog.connected)}"
                f"/{len(prog.qubits)} leg(s)\n"
            )
        if len(active) > shown_limit:
            out.write(f"  ... and {len(active) - shown_limit} more\n")
        out.write("\n")
    if active_phase_edges:
        out.write(f"Active phase-edge partials ({len(active_phase_edges)}):\n")
        for prog in active_phase_edges[:shown_limit]:
            out.write(f"  {prog.phase.name}: frontier {prog.frontier}\n")
        if len(active_phase_edges) > shown_limit:
            out.write(f"  ... and {len(active_phase_edges) - shown_limit} more\n")
        out.write("\n")

    if not remaining:
        return

    next_layer, layer_items = _remaining_at_next_schedule_layer(
        remaining, [*active, *active_phase_edges]
    )
    if active_phase_edges:
        batch = []
    else:
        batch = first_schedule_timestep(
            remaining,
            active=active,
            chip=chip,
            partial_scope=partial_scope,
            pending_corridors=() if route_layering == "relaxed" else pending_corridors,
            slice=timestep if route_layering == "overlap" else None,
        )
    batch_ids = {id(item) for item in batch}
    layer_item_ids = {id(item) for item in layer_items}
    seq = list(remaining)
    layer_label = (
        f"schedule layer {next_layer}"
        if next_layer is not None
        else "front of remaining queue"
    )
    out.write(
        f"Next {layer_label}: {len(layer_items)} operation(s) not yet routed\n"
    )
    active_at_layer = [
        prog
        for prog in active
        if _schedule_layer_for_item(prog) == next_layer
    ]
    if active_at_layer:
        out.write(
            f"  Active partial(s) holding this layer ({len(active_at_layer)}): "
            + ", ".join(prog.spider.name for prog in active_at_layer[:shown_limit])
            + ("\n" if len(active_at_layer) <= shown_limit else "\n")
        )
    if batch:
        batch_at_layer = [item for item in batch if id(item) in layer_item_ids]
        if batch_at_layer:
            out.write(
                f"  Eligible this timestep but failing ({len(batch_at_layer)}):\n"
            )
            for item in batch_at_layer[:shown_limit]:
                reason = _probe_routing_failure(
                    item,
                    chip,
                    reserved=reserved,
                    active=active,
                    partial_scope=partial_scope,
                )
                out.write(f"    {item.name}: {reason}\n")
            if len(batch_at_layer) > shown_limit:
                out.write(
                    f"    ... and {len(batch_at_layer) - shown_limit} more\n"
                )
    else:
        out.write("  No conflict-free batch selected this timestep.\n")

    blocked = [item for item in layer_items if id(item) not in batch_ids]
    if blocked:
        out.write(f"  Schedule-blocked at this layer ({len(blocked)}):\n")
        for item in blocked[:shown_limit]:
            index = next(i for i, candidate in enumerate(seq) if candidate is item)
            reason = _why_item_skipped_for_batch(
                item,
                seq,
                index,
                active=active,
                chip=chip,
                partial_scope=partial_scope,
            )
            out.write(f"    {item.name}: {reason}\n")
        if len(blocked) > shown_limit:
            out.write(f"    ... and {len(blocked) - shown_limit} more\n")
    out.write("\n")


def _print_chip_on_routing_stop(
    chip: ChipGrid,
    out: TextIO,
    *,
    timestep: int | None = None,
) -> None:
    """Dump chip layout when routing stops early (always, not only per-timestep debug)."""
    if timestep is not None:
        out.write(f"\nChip at stop (timestep {timestep}, {chip}):\n")
    else:
        out.write(f"\nChip at stop ({chip}):\n")
    chip.pretty_print_status(stream=out)
    out.write("\n")


#: Routing ceiling (``--max-timesteps``).  Exceeding it is a FAILURE
#: (RoutingIncompleteError), never a silently truncated route.
DEFAULT_MAX_TIMESTEPS = 10000
#: Concluding-merge deferral cap (``--concluding-max-wait``): stalled rounds a two-step
#: leg's concluding-merge corridor may wait before the route fails loud.
DEFAULT_CONCLUDING_MAX_WAIT = 6

#: ``--split-stars``: the largest star (legs besides the hub) tried as two regions.
#: 2: a split is kept only when every part has a one-step leg (a kink or a ``direct``
#: leg), and the hub-plus-rest part of a 3-leg star has two two-step legs and no
#: ``direct`` leg (that goes first), so it can neither kink (R1) nor rejoin -- every
#: 3-leg trial was grown and undone.  Keeping such a split when only one
#: part is one-step saved 2 timesteps over 16 mqt / e8 circuits (qft -1 each,
#: multiplier_8 +1): its other legs still conclude at t+1, which the layer waits on.
#: (Before the one-step rule: 3, 4 and 6 tied on the e8 adders, 2 cost
#: vbe_19 two timesteps, and splitting every star cost modular_20 six.)
SPLIT_STARS_MAX_LEGS = 2
#: ``--cut-lives``: slices a ``direct`` rejoin may wait behind its op's unroutable
#: two-step legs before it routes alone (below the stagnation limit of 5)
REJOIN_FIRST_AFTER = 3


def split_star_parts(item: ScheduleItem) -> list[Spider] | None:
    """``--split-stars``: the two parts a joint measurement may be routed as, or
    ``None`` when it is not a candidate.

    A spider with two to ``SPLIT_STARS_MAX_LEGS`` (now 2) legs besides its hub is split into
    the hub plus its first leg (``<name>_p<k>``, continuing the spider's partial
    numbering) and the hub plus the others (``<name>``)
    -- one per face of the hub patch in that basis (a patch has two), each with its
    own one-step leg.  A legal fission (``spider_partials.partial_split_is_valid_fission``:
    the parts share the hub), named as the router names partial commits, so every
    reader treats them as one.  A ``direct`` (rejoin) leg goes first.  A larger star
    stays whole: one region serves all its legs, where two leave one face for the
    rest (modular_adder_indep_20's 19-leg star: +6 timesteps when split).  A spider
    with a phase-hub leg stays whole, as for a partial commit."""
    if (not isinstance(item, Spider) or not 3 <= len(item.legs) <= SPLIT_STARS_MAX_LEGS + 1
            or any(leg.edit_kind == "split_phase_phase_hub" for leg in item.legs)):
        return None
    hub, others = item.legs[0], list(item.legs[1:])
    others.sort(key=lambda leg: not getattr(leg, "direct", False))
    # continue the spider's partial numbering: a remainder the router requeued after
    # committing ``<name>_p1`` must not reuse that label
    k = int(getattr(item, "split_part", 0) or 0) + 1
    return [
        replace(item, name=partial_label(item.name, k), legs=[hub, others[0]], split_part=k),
        replace(item, legs=[hub, *others[1:]], split_part=k),
    ]


def route_spiders_until_done(chip: ChipGrid, schedule: Sequence[ScheduleItem], *, declared_qubits: frozenset[int] | None = None, max_timesteps: int = DEFAULT_MAX_TIMESTEPS, stagnant_limit: int = 5, stream: TextIO | None = None, schedule_tracker: RoutingSchedule | None = None, output_tracks: frozenset[int] = frozenset(), concluding_max_wait: int = DEFAULT_CONCLUDING_MAX_WAIT, concluding_merge_plan: str = DEFAULT_CONCLUDING_MERGE_PLAN, group_cross_legs: bool = False, route_layering: str = DEFAULT_ROUTE_LAYERING, temporary_tracks: dict[int, int] | None = None, split_stars: bool = False) -> tuple[ChipGrid, list[ScheduleItem]]:
    """
    Route every spider across timesteps until done.

    Each timestep :func:`first_schedule_timestep` picks a conflict-free batch (the
    front-layer barrier is the only batching rule), and a spider connects as many
    legs as it can.  A spider not fully routed by the end of a timestep commits its
    connected legs as a ``joint_meas`` (``<name>_p1``, ...), releases its corridor,
    and re-queues the hub plus the unconnected legs as a NEW spider.

    If ``schedule_tracker`` is given, a chip snapshot is recorded at timestep 0 and
    after every timestep, for ``compute_schedule_stats``.

    ``concluding_max_wait`` (``--concluding-max-wait``): how many timesteps a
    two-step leg's concluding-merge corridor (``ConcludingCorridor``) may be deferred when
    no path from its kept cell to its target exists; past that the route fails loud.
    The hub is not held meanwhile: the kept cell holds the logical state.

    ``concluding_merge_plan`` (``--concluding-merge-plan``, ``off`` / ``on`` / ``strict``): plan
    each two-step leg's concluding merge when its op commits and REPLAY it at t+1 -- see
    :mod:`shelob.routing.concluding_merge_plan`.

    ``route_layering`` (``--route_layering``, ``spider_batching.ROUTE_LAYERING_MODES``):
    when a layer counts as done with respect to its two-step legs' concluding merges.  A
    concluding merge measures the bit that fixes its hub's Pauli frame, and the next
    layer's injection on that patch depends on it.  ``relaxed``: the
    concluding merges sit outside the front-layer barrier and the
    next layer may start while they are pending, so an injection can share or
    precede the slice that measures its bit (``postprocess.flow_order``: same-step
    / early).  ``overlap`` (the default): the next layer may start in the slice a
    concluding merge lands in, never before it (``PASS/same-step``; +1.3% timesteps on
    the 36-circuit smoke test).  ``strict``:
    the next layer starts the slice after the last concluding merge lands (``PASS``;
    about +28% timesteps on the mqt adders).

    ``temporary_tracks`` (``--cut-lives``): ``{chip qubit: home chip qubit}`` for the
    temporary lines, which have no cell at placement and are born on a free cell at
    their first operation (``routing.births``).

    Returns ``(chip, leftover)`` where ``leftover`` is the spiders never started
    (empty on success).
    """
    out = stream or sys.stdout
    # the IR's own ops: the schedule -> ZX records resolve every part through them
    ir_schedule = schedule
    temporary_tracks = dict(temporary_tracks or {})
    #: spider name -> slices its ``direct`` rejoin was held with nothing else routable
    rejoin_waits: dict[str, int] = {}
    split_star_count = [0]  # --split-stars: stars routed as two regions
    # this slice's tentative births {q: cell}; confirmed or taken back at its end
    births_now: dict[int, Coord] = {}
    births_rotated: set[int] = set()  # this slice's births prepared rotated
    # ``group_cross_legs`` (``--group-cross-legs``, default off): a hub's plain
    # cross-basis legs share ONE kept cell and ONE concluding-merge tree measuring
    # X_K (x) X_T1 ... (x) X_Tk (``bfs_route.route_cross_tree``).  A group is served
    # only with a tree planned at its commit, so it needs the concluding-merge planner.
    if group_cross_legs and concluding_merge_plan == "off":
        raise ValueError("group_cross_legs plans one tree per group, so it needs concluding_merge_plan 'on' or 'strict'")
    # Concluding-merge corridors awaiting their timestep (never queued in ``remaining``;
    # served first every timestep by ``_route_pending_corridors``).
    if route_layering not in ROUTE_LAYERING_MODES:
        raise ValueError(
            f"route_layering={route_layering!r}: expected one of {ROUTE_LAYERING_MODES}"
        )
    pending_corridors: list[_ConcludingCorridor] = []
    # Why each still-pending corridor failed in the CURRENT timestep; read at the end
    # of the slice, where a round with no progress anywhere counts as a wait
    corridor_failures: dict[str, str] = {}
    # Targets of two-step legs committed in the previous slice: alive through this
    # slice for their concluding merge, tested for freeing at this slice's end
    concluding_merge_targets: frozenset[int] = frozenset()

    def _pending_corridor_targets() -> frozenset[int]:
        """Targets of every pending corridor, plus the patch of every phase edge still
        walking (it is neither in ``remaining`` nor an active spider partial) -- live
        references the deallocator must not free."""
        return frozenset(q for item in pending_corridors for q in item.targets) | frozenset(
            pe.phase.qubit for pe in active_phase_edges
        )

    def _corridor_items_for(
        op: Operation, spider: Spider, committed_slice: int,
        concluding_plans: dict[int, "ConcludingPlan"] | None = None,
    ) -> list[_ConcludingCorridor]:
        """One ``ConcludingCorridor`` per two-step leg of a just-committed op.

        Everything is read off the record: the kept cell is the leg's ``caps`` cell;
        its CUT faces face RELEASED cells of the op's region (region minus every kept
        cell), and the concluding merge leaves through a wall (exit) face.

        ``concluding_plans`` (``--concluding-merge-plan``): the concluding-merge corridor the kept-cell
        chooser found for each leg.  It is stamped on the item only when it still
        matches this record's cell and exit (a partial re-derives its own mechanisms);
        an unstamped item searches at t+1."""
        items: list[_ConcludingCorridor] = []
        two_step = {int(q): m for q, m in op.mechanisms if m in _TWO_STEP_MECHANISMS}
        if not two_step:
            return items
        legs = {leg.qubit: leg for leg in spider.legs}
        qmap = qubit_cell_map(chip)
        hub_leg = spider.legs[0]
        hub_port = next(((int(r), int(c)) for pq, r, c in op.ports if int(pq) == hub_leg.qubit), None)
        region = {(int(r), int(c)) for r, c in op.region}
        kept_all = {(int(r), int(c)) for q, r, c in op.caps if int(q) in two_step}
        released = region - kept_all
        # a dangling trunk's tip face is prepared hub-coloured, so it is red like a cut face
        tip_faces = {(int(r), int(c)): str(f) for r, c, f in op.tips}
        hub_basis = hub_leg.meas[-1].upper()
        # ``--concluding-merge-plan``: every cap this record stamps outlives the commit
        # slice, so no concluding-merge corridor may plan through one.  ``planned_here``
        # keeps this op's own corridors disjoint.
        commit_blocked: set[Coord] = set()
        op_caps = {(int(r), int(c)) for _q, r, c in op.caps}
        planned_here: set[Coord] = set()
        if planner is not None:
            commit_blocked = planner.next_slice_blocked(chip) | op_caps
        # ``--group-cross-legs``: two-step legs that SHARE a kept cell are one cross-basis
        # group (``bfs_route._assign_kept_cells`` made it) -- one item, one tree, one record
        kept_of: dict[int, Coord] = {}
        for q in two_step:
            cells = [(int(r), int(c)) for kq, r, c in op.caps if int(kq) == q]
            if len(cells) != 1:
                raise ValueError(
                    f"{op.ancillas[0]}: two-step leg q{q} has {len(cells)} kept cell(s); the "
                    f"two-section router keeps exactly one"
                )
            kept_of[q] = cells[0]
        sharers: dict[Coord, list[int]] = {}
        for q, cell in kept_of.items():
            sharers.setdefault(cell, []).append(q)
        leg_order = {leg.qubit: i for i, leg in enumerate(spider.legs)}
        grouped: set[int] = set()
        for cell, qs in sharers.items():
            if len(qs) < 2:
                continue
            bad = [q for q in qs if bool(getattr(legs[q], "hadamard", False))]
            if bad or cell == hub_port:
                raise ValueError(
                    f"{op.ancillas[0]}: kept cell {cell} is shared by {sorted(qs)}; only PLAIN cross-basis "
                    f"legs may share one (not {bad}), and never on the hub's port"
                )
            qs = sorted(qs, key=lambda q: leg_order[q])
            chooser = next(
                ((concluding_plans or {}).get(int(q)) for q in qs if (concluding_plans or {}).get(int(q)) is not None), None
            )
            lead = qs[0]
            if chooser is not None:
                lead = next(q for q in qs if (concluding_plans or {}).get(int(q)) is chooser)
            qs = [lead] + [q for q in qs if q != lead]
            _cuts, exits = _kept_exit_faces(cell, released=released, tip_face=tip_faces.get(cell))
            exit_faces = frozenset(exits)
            tq = [(int(q), qmap.get(int(q)), legs[q].meas) for q in qs]
            gplan = chooser
            if gplan is not None and (
                not gplan.ports
                or gplan.kept != cell
                or gplan.exit_face not in exit_faces
                or gplan.planned_slice != committed_slice + 1
                or {int(pq) for pq, _r, _c in gplan.ports} != set(qs)
                # judged WITHOUT its own chooser hold (promises are pairwise disjoint)
                or set(gplan.path) & (
                    planner.next_slice_blocked(chip, exclude=gplan.path) | op_caps | planned_here
                )
            ):
                gplan = None
            if gplan is None and planner is not None and all(t[1] is not None for t in tq):
                # re-plan on this record's chip, excluding a rejected chooser tree's own
                # (now dead) hold -- but only if THIS slice's planner held it: a stale
                # tree was never held here, and subtracting its cells could unmask
                # another op's promise (``exclude`` is exact only for our own hold)
                dead = (
                    chooser.path
                    if chooser is not None and chooser.planned_slice == committed_slice + 1
                    else ()
                )
                gplan = planner.plan_group(
                    chip, cell, exit_faces, tq,
                    planner.next_slice_blocked(chip, exclude=dead) | op_caps | planned_here,
                )
            if gplan is not None:
                planner.hold(gplan)
                planned_here |= set(gplan.path)
                if schedule_tracker is not None:
                    schedule_tracker.counters.concluding_planned += 1
            items.append(
                _ConcludingCorridor(
                    owner_op=op.ancillas[0],
                    owner_base=partial_root(op.ancillas[0]),
                    qubit=int(lead),
                    meas=legs[lead].meas,
                    hub_basis=hub_basis,
                    kept_cell=cell,
                    exit_faces=exit_faces,
                    hadamard=False,
                    committed_slice=committed_slice,
                    schedule_layer=getattr(spider, "schedule_layer", None),
                    planned_path=None if gplan is None else gplan.path,
                    planned_exit=None if gplan is None else gplan.exit_face,
                    planned_slice=None if gplan is None else gplan.planned_slice,
                    group_qubits=tuple(int(q) for q in qs[1:]),
                    group_meas=tuple(legs[q].meas for q in qs[1:]),
                    planned_ports=None if gplan is None else gplan.ports,
                )
            )
            grouped |= set(qs)
        for q in two_step:
            if q in grouped:
                continue
            kept = kept_of[q]
            if kept == hub_port:
                raise ValueError(
                    f"{op.ancillas[0]}: leg q{q} keeps the hub's own port {kept}; a horsman corridor "
                    f"on one of its wall faces would seam half of the hub+cell face (the R9 grown "
                    f"hub is retired)"
                )
            _cuts, exits = _kept_exit_faces(kept, released=released, tip_face=tip_faces.get(kept))
            exit_faces = frozenset(exits)
            leg = legs[q]
            # ``--concluding-merge-plan``: the chooser's plan made this cell ELIGIBLE; it is
            # reused only if still valid at this commit.  A continuation grows over
            # several slices, so its chooser plan can predate this chip entirely.
            plan = (concluding_plans or {}).get(int(q))
            target = qmap.get(int(q))
            if plan is not None and (
                plan.kept != kept
                or plan.exit_face not in exit_faces
                # made in an EARLIER slice
                or plan.planned_slice != committed_slice + 1
                # judged WITHOUT the plan's own chooser hold, or every non-empty plan
                # would collide with itself (``next_slice_blocked``'s ``exclude``)
                or set(plan.path) & (
                    planner.next_slice_blocked(chip, exclude=plan.path) | op_caps | planned_here
                )
            ):
                plan = None
            if plan is None and planner is not None and target is not None:
                # no usable chooser plan (a continuation, a partial whose record
                # re-derived its exits): plan from this record, on this chip
                plan = planner.plan_leg(
                    chip, kept, exit_faces, target, leg.meas,
                    bool(getattr(leg, "hadamard", False)),
                    commit_blocked | planned_here,
                )
            if plan is not None:
                planner.hold(plan)
                planned_here |= set(plan.path)
                if schedule_tracker is not None:
                    schedule_tracker.counters.concluding_planned += 1
            items.append(
                _ConcludingCorridor(
                    owner_op=op.ancillas[0],
                    owner_base=partial_root(op.ancillas[0]),
                    qubit=int(q),
                    meas=leg.meas,
                    hub_basis=hub_basis,
                    kept_cell=kept,
                    exit_faces=exit_faces,
                    hadamard=bool(getattr(leg, "hadamard", False)),
                    committed_slice=committed_slice,
                    schedule_layer=getattr(spider, "schedule_layer", None),
                    planned_path=None if plan is None else plan.path,
                    planned_exit=None if plan is None else plan.exit_face,
                    planned_slice=None if plan is None else plan.planned_slice,
                )
            )
        return items

    def _route_group_corridor(
        item: _ConcludingCorridor, reserved: set[Coord], timestep: int, held: frozenset[int], qmap
    ) -> Operation | None:
        """``--group-cross-legs``: a cross-basis GROUP's concluding merge -- ONE thin tree from the
        kept cell to every target (``bfs_route.route_cross_tree``), one window measuring
        X_K (x) X_T1 ... (x) X_Tk.  All targets land in this slice or the group waits whole,
        under the same held / replay / strict / wait rules as a one-leg corridor.  Returns
        the record, or ``None`` after noting why in ``corridor_failures``.  ``reserved``
        grows in place."""
        targets = item.targets
        meas_of = {item.qubit: item.meas, **dict(zip(item.group_qubits, item.group_meas))}
        busy = [q for q in targets if q in held]
        if busy:
            corridor_failures[item.name] = (
                f"{item.name} (group targets {list(targets)}) waits for another op to release q{busy[0]}"
            )
            return None
        cells = {q: qmap.get(q) for q in targets}
        gone = [q for q, c in cells.items() if c is None]
        if gone:
            raise ValueError(
                f"timestep {timestep}: {item.name} concluding-merges q{gone[0]} but the patch is no longer on "
                f"the chip (the deallocator must keep every group target alive)"
            )
        kept = item.kept_cell
        found = None
        # The chip's own blocks, scanned ONCE: nothing below writes to the chip before the
        # tree is marked, and the two judgements differ only in the reserved set unioned
        # in (``routing_blocked(chip, R) == routing_blocked(chip, frozenset()) | set(R)``).
        chip_blocked = routing_blocked(chip, frozenset())
        # a missed replay's own hold -- the fallback below must not route around it
        missed_hold: set[Coord] = set()
        if item.planned_slice == timestep and item.planned_path is not None:
            planned = [(int(r), int(c)) for r, c in item.planned_path]
            # judged against everything but THIS tree's own hold, as a one-leg replay is
            replay_blocked = chip_blocked | (set(reserved) - set(planned)) | {kept}
            lost = [c for c in planned if c in replay_blocked]
            ports_ok = all(
                (int(r), int(c)) in set(leg_ports(chip, cells[int(q)], meas_of[int(q)], frozenset()))
                for q, r, c in (item.planned_ports or ())
            )
            if not lost and ports_ok:
                found = (item.planned_exit, planned, {int(q): (int(r), int(c)) for q, r, c in item.planned_ports})
                if schedule_tracker is not None:
                    schedule_tracker.counters.concluding_replayed += 1
            else:
                if schedule_tracker is not None:
                    schedule_tracker.counters.concluding_replanned += 1
                if concluding_merge_plan == "strict":
                    raise RoutingIncompleteError(
                        f"timestep {timestep}: group {item.name} planned its tree at commit "
                        f"t{item.committed_slice} and cannot replay it (lost {lost[:3]}, ports_ok={ports_ok}) "
                        f"(--concluding-merge-plan strict)",
                        diagnostics="",
                    )
                item.planned_path = None
                item.planned_exit = None
                item.planned_slice = None
                item.planned_ports = None
                missed_hold = set(planned)
        if found is None:
            blocked = chip_blocked | (set(reserved) - missed_hold) | {kept}
            cands = [(q, cells[q], leg_ports(chip, cells[q], meas_of[q], blocked)) for q in targets]
            found = route_cross_tree(kept, item.exit_faces, cands, chip.rows, chip.cols, blocked, region=chip.region)
        if found is None:
            corridor_failures[item.name] = (
                f"{item.name} (kept cell {kept}, group targets {list(targets)} at "
                f"{[cells[q] for q in targets]}) found no tree; exit faces {sorted(item.exit_faces)}"
            )
            return None
        exit_face, tree, ports = found
        # the kept cell is region material with no port: only the root may touch it
        dr, dc = _FACE_STEP[str(exit_face)]
        root = (kept[0] + dr, kept[1] + dc)
        touching = sorted((set(tree) & _kept_contact_block(kept, root)) | ({kept} & set(tree)))
        if touching:
            raise ValueError(
                f"timestep {timestep}: {item.name} tree contacts its kept cell {kept} at {touching}, "
                f"not only across its exit face {exit_face}"
            )
        for coord in tree:
            require_patch_claim(chip, coord, "pathing", item.name)
        group_spider = Spider(item.name, [SpiderLeg(q, meas_of[q]) for q in targets])
        _mark_spider(chip, group_spider, tree, partial=False, connected=set(targets))
        legs_raw = ", ".join(f"{meas_of[q]}[q{q}]" for q in targets)
        op = Operation(
            name="concluding_merge",
            qubits=tuple(int(q) for q in targets),
            ancillas=(item.name,),
            raw=f"{item.name}: concluding_merge[{legs_raw}]",
            region=tuple(tree),
            ports=tuple((int(q), int(ports[q][0]), int(ports[q][1])) for q in targets),
            h_blocks=(),
            kept=tuple((int(q), int(kept[0]), int(kept[1])) for q in targets),
            group_targets=tuple(int(q) for q in targets),
            # a cross-basis concluding merge: the kept cell is read out in the HUB basis
            readout_basis=item.hub_basis,
            exit_face=str(exit_face),
            slice_offset=int(timestep - item.committed_slice),
        )
        _assert_joint_region_connected(item.name, list(tree) + [kept], {q: ports[q] for q in targets})
        # the kept cell has served: it ages out at the next clear like any cap
        kcell = chip[kept]
        kcell.meta.pop("kept_pending", None)
        kcell.meta["concluding_age"] = 1
        kcell.meta["concluding_expire"] = True
        reserved |= set(tree)
        return op

    def _route_pending_corridors(
        reserved: set[Coord], timestep: int, held: frozenset[int] = frozenset()
    ) -> list[Operation]:
        """Route every pending concluding merge: a corridor from the kept cell (leaving an exit
        face) to its target, committed as a ``concluding_merge`` record with the kept
        cell read out in the hub basis.  Due replays go first, then commit order.

        A corridor that cannot be routed waits (its kept cell and target stay).  A wait
        is charged only for a round in which NOTHING else committed either, and past
        ``concluding_max_wait`` such rounds the route fails loud
        (``_charge_corridor_waits``, end of slice).

        ``held``: patches another op touches THIS slice (an active partial's connected
        legs, a phase edge in flight, anything already measured).  A concluding merge on one
        would join two regions through the patch, and one connected region delivers
        only one parity bit, so the corridor waits a slice instead."""
        if not pending_corridors:
            return []
        out_ops: list[Operation] = []
        qmap = qubit_cell_map(chip)
        rows, cols = chip.rows, chip.cols
        # ``--concluding-merge-plan``: a corridor due to replay THIS slice goes first, so a
        # searching corridor cannot take one of its promised cells.
        pending_corridors.sort(
            key=lambda it: (
                it.planned_slice != timestep or it.planned_path is None,
                it.committed_slice,
                it.qubit,
            )
        )
        still: list[_ConcludingCorridor] = []
        corridor_failures.clear()
        for item in pending_corridors:
            if item.group_qubits:
                # ``--group-cross-legs``: one tree to every target, or the group waits whole
                gop = _route_group_corridor(item, reserved, timestep, held, qmap)
                if gop is None:
                    still.append(item)
                else:
                    out_ops.append(gop)
                continue
            if item.qubit in held:
                corridor_failures[item.name] = (
                    f"{item.name} (target q{item.qubit}) waits for another op to release its patch"
                )
                still.append(item)
                continue
            target = qmap.get(item.qubit)
            if target is None:
                raise ValueError(
                    f"timestep {timestep}: {item.name} concluding-merges q{item.qubit} but the patch is "
                    f"no longer on the chip (the deallocator must keep a two-step target alive)"
                )
            # The chip's own blocks, scanned ONCE per corridor: the replay judgement below
            # differs only in the reserved set, and nothing writes to the chip in between.
            chip_blocked = routing_blocked(chip, frozenset())
            blocked = chip_blocked | set(reserved) | {item.kept_cell}
            kept = item.kept_cell
            # ``--concluding-merge-plan``: replay the corridor planned at commit.  A miss means
            # something the t+1 model does not cover took a cell: ``strict`` raises,
            # ``on`` falls back to the search below.
            replay: list[Coord] | None = None
            if item.planned_slice == timestep and item.planned_path is not None:
                planned = [(int(r), int(c)) for r, c in item.planned_path]
                # Judge the path against everything but THIS corridor's own hold (the
                # slice reserved these cells for it at the top of the timestep).
                own_hold = set(planned)
                replay_blocked = chip_blocked | (set(reserved) - own_hold) | {item.kept_cell}
                lost = [c for c in planned if c in replay_blocked]
                port_ok = (
                    not planned
                    or planned[-1] in set(leg_ports(chip, target, item.meas, frozenset()))
                )
                if not lost and port_ok:
                    replay = planned
                    if schedule_tracker is not None:
                        schedule_tracker.counters.concluding_replayed += 1
                else:
                    if schedule_tracker is not None:
                        schedule_tracker.counters.concluding_replanned += 1
                    if concluding_merge_plan == "strict":
                        why = (
                            f"cell {lost[0]} taken by {chip[lost[0]].status!r}" if lost
                            else f"port {planned[-1] if planned else kept} is no longer a merge face of q{item.qubit}"
                        )
                        raise RoutingIncompleteError(
                            f"timestep {timestep}: {item.name} planned its concluding merge "
                            f"{planned} at commit t{item.committed_slice} and cannot replay it: {why} "
                            f"(--concluding-merge-plan strict)",
                            diagnostics="",
                        )
                    item.planned_path = None
                    item.planned_exit = None
                    item.planned_slice = None
                    # the search below must not be walled in by this corridor's own
                    # hold either (reserved for it at the top of the timestep)
                    blocked = replay_blocked
            starts = []
            for face in sorted(item.exit_faces):
                dr, dc = _FACE_STEP[face]
                nb = (kept[0] + dr, kept[1] + dc)
                if 0 <= nb[0] < rows and 0 <= nb[1] < cols and (chip.region is None or chip.region.contains(nb)):
                    starts.append((face, nb))
            corridor: list[Coord] | None = None
            exit_face: str | None = None
            if replay is not None:
                # a replayed length-0 plan is an empty corridor, exactly like the
                # length-0 case below: falsy, but not ``None``, so the searches skip
                corridor, exit_face = replay, item.planned_exit
            else:
                # length-0: the target lies directly across an exit face of the right colour
                for face, nb in starts:
                    if nb == target and not item.hadamard:
                        axis = "ns" if face in "ns" else "ew"
                        if _patch_basis_axis(chip, target, item.meas[-1].upper()) == axis:
                            corridor, exit_face = [], face
                            break
            if corridor is None:
                goals = set(leg_ports(chip, target, item.meas, blocked))
                best: tuple[int, str, list[Coord]] | None = None
                for face, nb in starts:
                    if nb in blocked:
                        continue
                    # only the cell across the exit face may touch the kept cell
                    # (``bfs_route.kept_contact_block``: a second contact merges it twice)
                    path = bfs_dedicated_path(
                        nb, goals, rows, cols, blocked | _kept_contact_block(kept, nb), region=chip.region
                    )
                    if path is None:
                        continue
                    if best is None or len(path) < best[0]:
                        best = (len(path), face, path)
                if best is not None:
                    _, exit_face, corridor = best
            if corridor is None:
                goals = sorted(leg_ports(chip, target, item.meas, frozenset()))
                start_state = {
                    f"{face}->{nb}": (
                        "target" if nb == target else
                        f"blocked ({chip[nb].status}, qubit={chip[nb].meta.get('qubit_id')})" if nb in blocked else "free"
                    )
                    for face, nb in starts
                }
                goal_state = {str(g): ("blocked (" + str(chip[g].status) + ")" if g in blocked else "free") for g in goals}
                r0, r1 = sorted((kept[0], target[0])); c0, c1 = sorted((kept[1], target[1]))
                box_blocked = {
                    str((r, c)): str(chip[r, c].status)
                    for r in range(max(0, r0 - 1), min(rows, r1 + 2))
                    for c in range(max(0, c0 - 1), min(cols, c1 + 2))
                    if (r, c) in blocked and (r, c) != kept
                }
                corridor_failures[item.name] = (
                    f"{item.name} (kept cell {kept}, target q{item.qubit} at "
                    f"{target}, horsman, {item.meas}, hadamard={item.hadamard}) found no corridor; "
                    f"exit faces {sorted(item.exit_faces)}; starts {start_state}; "
                    f"target ports {goal_state}; blocked cells between them {box_blocked}; "
                    f"the kept cell's other neighbours are closed to the corridor; "
                    f"routing region {chip.region}"
                )
                still.append(item)
                continue
            port = corridor[-1] if corridor else kept
            if corridor:
                # the kept cell is region material with no port: every corridor cell
                # against it is a merge, so only the one across the exit face may be
                # there.  Both searches (here and ``plan_leg``) block the rest.
                dr, dc = _FACE_STEP[str(exit_face)]
                touching = sorted(
                    (set(corridor) & _kept_contact_block(kept, (kept[0] + dr, kept[1] + dc))) | ({kept} & set(corridor))
                )
                if touching:
                    raise ValueError(
                        f"timestep {timestep}: {item.name} corridor {corridor} contacts its kept cell "
                        f"{kept} at {touching}, not only across its exit face {exit_face}"
                    )
            # the kept cell is read out conjugate to the merge it just made: the hub
            # basis for a ``horsman`` leg
            readout = item.hub_basis
            one_leg = Spider(item.name, [SpiderLeg(item.qubit, item.meas, hadamard=item.hadamard)])
            for coord in corridor:
                require_patch_claim(chip, coord, "pathing", item.name)
            _mark_spider(chip, one_leg, corridor, partial=False, connected={item.qubit})
            h_blocks = ((item.qubit, int(port[0]), int(port[1])),) if item.hadamard and corridor else ()
            legs_raw = f"{item.meas}[q{item.qubit}]"
            qubits: tuple[int, ...] = (item.qubit,)
            # ``patch_lives`` are stamped by ``_with_reinit`` at record time, from the
            # owner's base name (the corridor suffix is stripped like a part label)
            op = Operation(
                name="concluding_merge",
                qubits=qubits,
                ancillas=(item.name,),
                raw=f"{item.name}: concluding_merge[{legs_raw}]",
                region=tuple(corridor),
                ports=((int(item.qubit), int(port[0]), int(port[1])),),
                h_blocks=h_blocks,
                kept=((int(item.qubit), int(kept[0]), int(kept[1])),),
                readout_basis=readout,
                exit_face=str(exit_face),
                slice_offset=int(timestep - item.committed_slice),
            )
            _assert_joint_region_connected(item.name, list(corridor) + [kept], {item.qubit: port})
            # the kept cell has served: it ages out at the next clear like any cap
            kcell = chip[kept]
            kcell.meta.pop("kept_pending", None)
            kcell.meta["concluding_age"] = 1
            kcell.meta["concluding_expire"] = True
            reserved |= set(corridor)
            out_ops.append(op)
        pending_corridors[:] = still
        return out_ops

    def _charge_corridor_waits(timestep: int, progressed: bool) -> None:
        """End of slice: a pending corridor that failed this round is charged one wait
        only if the round made no progress at all; over ``concluding_max_wait`` such
        rounds the two-step leg cannot complete and the route fails loud with the
        round's diagnostic."""
        if progressed:
            return
        for item in pending_corridors:
            why = corridor_failures.get(item.name)
            if why is None:
                continue
            item.waited += 1
            if item.waited > concluding_max_wait:
                raise RoutingIncompleteError(
                    f"timestep {timestep}: {why}; {item.waited} round(s) without any progress "
                    f"(--concluding-max-wait {concluding_max_wait}); the two-step leg cannot complete",
                    diagnostics="",
                )

    partial_scope = _PartialRoutingScope(
        declared_qubits=declared_qubits or frozenset(),
    )
    chip_done_qubits = declared_qubits if declared_qubits else partial_scope.declared_qubits
    # Not a list: the pending set is asked the same questions every timestep
    # (front layer, front batch, per-qubit liveness) and a list would walk
    # everything still pending each time.  PendingOps answers them incrementally
    # with the same order and objects.
    remaining = PendingOps(schedule)
    active: list[_SpiderProgress] = []
    # --cut-lives phase->CZ merges: a phase op whose vertex is also a joint leg in the
    # same layer (its patch takes the joint and the phase measurement in one layer).
    # The readout is destructive, so the phase op waits until every joint leg on that
    # vertex has committed and no concluding merge still targets the patch.
    _phase_vertices = {
        (it.node_id, it.schedule_layer) for it in schedule if isinstance(it, PhaseMeas)
    }
    phase_joint = {
        (leg.node_id, it.schedule_layer) for it in schedule if isinstance(it, Spider)
        for leg in it.legs if (leg.node_id, it.schedule_layer) in _phase_vertices
    }

    # the merged phase ops and, per (vertex, layer), the joints with a leg there --
    # listed once, so no per-slice scan of the whole pending schedule (quadratic on
    # deep circuits); ``ever_started`` = every op started in an earlier slice
    pj_phases = [it for it in schedule if isinstance(it, PhaseMeas)
                 and (it.node_id, it.schedule_layer) in phase_joint]
    pj_joints: dict = defaultdict(list)

    def _note_pj_joints(items) -> None:
        for it in items:
            if isinstance(it, Spider):
                for leg in it.legs:
                    if (leg.node_id, it.schedule_layer) in phase_joint:
                        pj_joints[(leg.node_id, it.schedule_layer)].append(it)

    _note_pj_joints(schedule)
    ever_started: set[int] = set()

    def _joint_leg_pending(phase: PhaseMeas, started: set[int], partials) -> bool:
        key = (phase.node_id, phase.schedule_layer)
        if key not in phase_joint:
            return False
        def on_vertex(sp) -> bool:
            return sp.schedule_layer == phase.schedule_layer and any(
                leg.node_id == phase.node_id for leg in sp.legs)
        if any(id(it) not in started and id(it) not in ever_started for it in pj_joints.get(key, ())):
            return True
        if any(on_vertex(p.spider) and phase.qubit not in p.connected for p in partials):
            return True
        return phase.qubit in _pending_corridor_targets()
    completed_total = 0
    # Recent progress snapshots, not just the previous one: a period-k oscillation
    # (A->B->A->B) never equals its direct predecessor.  Any snapshot revisited
    # within this window counts as stagnation.
    recent_snapshots: deque[tuple] = deque(maxlen=8)
    stagnant = 0
    remaining_qubit_uses = _scheduled_qubit_use_counts(schedule)

    # Wire timeline breaks (shelob_zx.layered.timeline_breaks): base name ->
    # [(chip qubit, readout basis of the earlier life, preparation basis of the
    # fresh one, the earlier life's last vertex)].  A readout plus a preparation
    # take no timestep: nothing is routed, the batcher only makes the leg wait for
    # the old life's cap, and the FIRST committed record naming that patch records
    # the event (``Operation.reinits``).  Every op of the fresh life's first layer
    # carries the same note, so ownership is keyed by the full record name (a split
    # spider keeps its hub in every part, and only ``_p1`` may claim it);
    # re-annotating that record is idempotent.
    reinit_by_op: dict[str, list[tuple[int, str, str, int]]] = {}
    for item in ir_schedule:
        notes: list[tuple[int, dict]] = []
        if isinstance(item, Spider):
            notes = [(leg.qubit, leg.reinit) for leg in item.legs if leg.reinit is not None]
        elif isinstance(item, (PhaseMeas, NoOpBlock)) and item.reinit is not None:
            notes = [(item.qubit, item.reinit)]
        for q, note in notes:
            reinit_by_op.setdefault(item.name, []).append(
                (
                    int(q),
                    str(note["terminal"]["basis"]),
                    str(note["init"]["basis"]),
                    int(note["terminal"]["vertex"]),
                )
            )
    # Which patch life each op's legs sit on, by base name -> [(chip qubit, life
    # index)] (``SpiderLeg.patch_life``).  Only legs on a line that BREAKS carry
    # one.  Unlike ``reinit_by_op`` this is not the break event but which side of
    # the break an op is on.
    life_by_op: dict[str, list[tuple[int, int]]] = {}
    for item in ir_schedule:
        parts = item.legs if isinstance(item, Spider) else [item]
        for part in parts:
            life = getattr(part, "patch_life", None)
            if life is None:
                continue
            entry = (int(part.qubit), int(life))
            bucket = life_by_op.setdefault(item.name, [])
            if entry not in bucket:
                bucket.append(entry)
    # Schedule -> ZX records: the ZX vertex every leg realises, by base name ->
    # [(chip qubit, line, patch life, vertex, basis, position on the line)] in leg
    # order (``Operation.zx_legs``), and a gadget phase's tip colour and tip vertex.
    # An unmarked ``patch_life`` IS life 0 (``depth_schedule._mark_patch_lives``
    # marks every vertex of a breaking line or raises).  Items built without IR
    # lines (tests) get no record.
    zx_by_op: dict[str, list[tuple[int, str, int, int, str | None, int]]] = {}
    gadget_by_op: dict[str, tuple[str, int | None]] = {}
    for item in ir_schedule:
        if isinstance(item, Spider):
            parts = [(leg, _leg_basis(leg)) for leg in item.legs]
        elif isinstance(item, PhaseMeas):
            parts = [(item, _phase_basis(item))]
        else:
            parts = [(item, None)]  # NoOpBlock / PatchReset: a patch, no measurement
        # a leg is named when it carries all three -- the parser sets them together; a
        # hand-built test item may carry some and is left unrecorded
        named = [
            (part, basis) for part, basis in parts
            if all(getattr(part, key, None) is not None for key in ("line_label", "node_id", "node_order"))
        ]
        if not named:
            continue
        if len(named) != len(parts):
            raise ValueError(
                f"{item.name}: every leg must name an IR line, a vertex and its position on "
                f"the line, or none may"
            )
        legs = [
            (int(part.qubit), str(part.line_label), int(getattr(part, "patch_life", None) or 0),
             int(part.node_id), basis, int(part.node_order))
            for part, basis in named
        ]
        if len({leg[0] for leg in legs}) != len(legs):
            raise ValueError(f"{item.name}: two legs on one chip qubit: {legs}")
        zx_by_op[item.name] = legs
        if isinstance(item, PhaseMeas) and item.angle_basis is not None:
            gadget_by_op[item.name] = (str(item.angle_basis), item.tip_vertex)

    def _zx_fields(op: Operation, record: str, base: str) -> dict:
        """``op``'s schedule -> ZX fields: the legs it connects, and a gadget's tip."""
        legs = zx_by_op.get(base)
        if legs is None:
            return {}  # e.g. a schedule without IR lines
        # a no_op record names no qubit; every other record the legs it connects
        chosen = tuple(leg for leg in legs if op.name == "no_op" or leg[0] in op.qubits)
        stray = sorted(set(op.qubits) - {leg[0] for leg in chosen})
        if stray or not chosen:
            raise ValueError(
                f"{record}: record qubits {list(op.qubits)} do not match the legs of "
                f"{base} ({[leg[0] for leg in legs]}); no ZX vertex for q{stray}"
            )
        fields: dict = {"zx_legs": chosen}
        gadget = gadget_by_op.get(base)
        if gadget is not None:
            fields["angle_basis"], fields["tip_vertex"] = gadget
        return fields
    recorded_reinits: dict[tuple[int, int], str] = {}

    def _stale_life_legs(item: ScheduleItem, stale_life: dict[int, str], connected=()) -> dict[int, str]:
        """Legs of ``item`` that start a fresh patch life (``reinit``) on a patch an
        EARLIER life was still measured on in this very slice -> the record that did it.

        ``stale_life`` is this slice's concluding merges (qubit -> record), routed after the
        batch was chosen.  The batcher's reinit gate reads live caps only; for partial
        Spiders and PhaseMeas a concluding-merge target's cap already holds the leg, but
        NON-partial Spiders and a no-op starting a fresh life need this check.  A
        readout cannot share a slice with the merge it reads out after, so the leg
        waits one slice.  A concluding merge owned by an op of the SAME fresh life does not
        hold the leg.
        """
        return _stale_life_legs_of(partial_root(item.name), reinit_by_op, stale_life, connected)

    def _with_reinit(op: Operation) -> Operation:
        """``op`` with the wire timeline breaks it starts, if any (see above).

        ``reinits`` is the EVENT, deduped by ``recorded_reinits`` so the break is
        realised exactly once in the document (``validate_routed._check_reinits``).
        ``patch_lives`` is IDENTITY: which life each leg is on, not deduped, on every
        op of a breaking line, because comparing two sides of a break needs both
        sides marked.

        The schedule -> ZX fields (``zx_legs``, a gadget's ``angle_basis`` /
        ``tip_vertex``) ride this funnel too, since every record passes through it.
        """
        record = op_name(op)
        base = record_base(record)
        op = replace(op, **_zx_fields(op, record, base))
        # Patch lives go on EVERY op of a breaking line, old life and fresh, so
        # they are not folded into the reinit branch below.
        lives = tuple(
            (q, life)
            for q, life in life_by_op.get(base, ())
            if op.name == "no_op" or q in op.qubits
        )
        entries = reinit_by_op.get(base)
        if not entries:
            return replace(op, patch_lives=lives) if lives else op
        found: list[tuple[int, str, str]] = []
        for q, terminal, init, vertex in entries:
            if op.name != "no_op" and q not in op.qubits:
                continue  # this partial commit did not connect that leg
            if recorded_reinits.setdefault((q, vertex), record) == record:
                found.append((q, terminal, init))
        return replace(op, reinits=tuple(found), patch_lives=lives)
    active_phase_edges: list[_PhaseEdgeProgress] = []
    # Live data-cell no-op idle markers: name -> (noop, patch coord). Each is
    # committed exactly once when its layer becomes the front layer, then
    # re-marked and reserved every timestep until the front schedule layer
    # advances past its layer (a schedule layer may span many timesteps).
    live_noops: dict[str, tuple[NoOpBlock, Coord]] = {}

    # Why a no-op could not commit, for stop diagnostics.
    noop_defer_reasons: dict[str, str] = {}
    # Live reservation set of the most recent timestep (also consumed by the
    # post-loop stop diagnostics).
    reserved: set[Coord] = set()

    if schedule_tracker is not None:
        schedule_tracker.begin(chip)
        # --detailed-log: the layers this route walks.  Items without a schedule
        # layer (hand-built test schedules) have none to count; the depth flow sets
        # it on every item, and compute_detailed_stats refuses an empty set.
        schedule_tracker.counters.schedule_layers.update(
            int(item.schedule_layer)
            for item in schedule
            if item.schedule_layer is not None
        )

    def _record_slice(ops: list[Operation]) -> None:
        """Every record_after_timestep goes through here (drain ticks included)."""
        ops = [_with_reinit(op) for op in ops]
        schedule_tracker.record_after_timestep(chip, ops, births=[
            (q, r, c, 1) if q in births_rotated else (q, r, c) for q, (r, c) in sorted(births_now.items())])
        # ``--kinked-legs`` (routing.kink): a kinked leg's t-1 cells belong to the slice BEFORE
        # this one -- tag them there, in the snapshot already recorded, failing loud if
        # that slice had used any of them.
        for op in ops:
            if not op.kink:
                continue
            prev_grid = schedule_tracker.snapshots[-2]
            owner = op.ancillas[0] if op.ancillas else op.name
            for _q, r, c in op.kink:
                cell = prev_grid[(r, c)]
                if cell.meta.get("qubit_id") is not None or cell.meta.get("path_route"):
                    raise ValueError(
                        f"{owner}: kink cell {(r, c)} was not free in the previous slice "
                        f"({cell.meta.get('path_route') or 'patch'})"
                    )
                cell.meta["path_route"] = f"kink {owner}"

    _FACE = {"n": (-1, 0), "s": (1, 0), "e": (0, 1), "w": (0, -1)}

    def _concluding_merges_reachable() -> frozenset[str]:
        """Pending concluding merges that still have SOME corridor on the chip as it stands
        (patches, kept cells and illegal cells block; this slice's routing does not):
        a birth must not wall one in for good, which ``--concluding-max-wait`` would
        turn into a failed route."""
        qmap = qubit_cell_map(chip)
        # what outlives this slice: patches, kept cells pending their concluding merge, illegal
        # cells -- not this slice's corridors, which release at its end
        blocked = set(chip.illegal_cells)
        for rc, cell in chip.iter_cells():
            if cell.meta.get("qubit_id") is not None or (
                    cell.meta.get("concluding") is not None and cell.meta.get("kept_pending")):
                blocked.add(rc)
        ok: set[str] = set()
        for item in pending_corridors:
            kept = item.kept_cell
            starts = [
                (kept[0] + dr, kept[1] + dc) for f, (dr, dc) in _FACE.items() if f in item.exit_faces
                if 0 <= kept[0] + dr < chip.rows and 0 <= kept[1] + dc < chip.cols
            ]
            reach = True
            for q in item.targets:
                cell = qmap.get(q)
                if cell is None:
                    continue
                goals = set(leg_ports(chip, cell, item.meas, blocked)) | (
                    {cell} if any(st == cell for st in starts) else set())
                if not any(
                    st not in blocked and bfs_dedicated_path(
                        st, goals, chip.rows, chip.cols,
                        set(blocked) | _kept_contact_block(kept, st), region=chip.region) is not None
                    for st in starts
                ):
                    reach = False
                    break
            if reach:
                ok.add(item.name)
        return frozenset(ok)

    def _birth_temporaries(spider: Spider, reserved_now: set[Coord]) -> bool:
        """Birth every temporary leg of ``spider`` that has no cell yet; False (and
        nothing born for it) when one finds no free cell this slice."""
        qmap = qubit_cell_map(chip)
        unborn = [leg for leg in spider.legs if leg.qubit in temporary_tracks and leg.qubit not in qmap]
        if not unborn:
            return True
        blocked = set(reserved_now)
        if planner is not None:
            blocked |= planner.future_reserved
        # a phase->CZ merge's joint carries the merged phase spider's leg; any other
        # temporary birth is an exact merge's / Clifford-move cut's
        birth_kind = "pc" if any(
            (o.node_id, spider.schedule_layer) in phase_joint for o in spider.legs) else "clifford"
        done: list[int] = []
        for leg in unborn:
            home = qmap.get(temporary_tracks[leg.qubit])
            if home is None:
                raise ValueError(f"{spider.name}: home q{temporary_tracks[leg.qubit]} of temporary q{leg.qubit} has no cell")
            partners = [qmap[o.qubit] for o in spider.legs if o.qubit in qmap and o.qubit != leg.qubit]
            bases = [_leg_basis(o) for o in temporary_bases.get(leg.qubit, [leg])]
            later = [qmap[o] for o in temporary_partners.get(leg.qubit, ()) if o in qmap]
            # never a cell that walls in a pending concluding merge (it would wait forever)
            reachable = _concluding_merges_reachable() if pending_corridors else frozenset()
            rejected: set[Coord] = set()
            while True:
                cell = birth_cell(chip, home=home, partners=partners, bases=bases,
                                  reserved=blocked | rejected, later=later,
                                  prev_free=_kink.prev_free() if _kink.enabled() else frozenset(),
                                  two_sided=temporary_phase_bases.get(leg.qubit, ()),
                                  kind=birth_kind)
                if cell is None or not reachable:
                    if _settings.current().debug and pending_corridors:
                        print(f"debug t{t} guard q{leg.qubit}: nothing reachable to protect "
                              f"({[c.name for c in pending_corridors]})")
                    break
                allocate_patch(chip, leg.qubit, cell, line_label=leg.line_label or f"q{leg.qubit}")
                walled = reachable - _concluding_merges_reachable()
                if _settings.current().debug:
                    print(f"debug t{t} guard q{leg.qubit} at {cell}: reachable before {sorted(reachable)}, walled {sorted(walled)}")
                unallocate_patch(chip, leg.qubit)
                if not walled:
                    break
                rejected.add(cell)
            if cell is None:
                for q in done:
                    unallocate_patch(chip, q)
                    del births_now[q]
                    births_rotated.discard(q)
                return False
            allocate_patch(chip, leg.qubit, cell, line_label=leg.line_label or f"q{leg.qubit}")
            if _settings.current().debug:
                print(f"debug t{t} birth q{leg.qubit} ({leg.line_label}) at {cell} for {spider.name}; "
                      f"pending concluding merges {[c.name for c in pending_corridors]}")
            births_now[leg.qubit] = cell
            done.append(leg.qubit)
            qmap[leg.qubit] = cell
        if _settings.current().birth_orient:
            _orient_births(spider, done, blocked)
        return True

    def _growth_score(spider: Spider, reserved_now: set[Coord]) -> tuple[int, int]:
        """How well ``spider`` grows on the chip as it stands -- (legs connected, of
        those the one-step ones) -- by the real region growth, A* kinks included, on a
        copy; the kink state is restored, so the probe leaves no trace."""
        snap = _kink.snapshot()
        try:
            skip = _skip_qubits_for_spider(spider, still_active, chip, measured_bases) | frozenset(_stale)
            _added, connected, _failed, _ports, blocks = grow_spider_region(
                chip.copy(), spider, reserved=set(reserved_now), skip_qubits=skip,
                group_cross_legs=group_cross_legs,
            )
        except (ValueError, RuntimeError):
            return (-1, -1)
        finally:
            _kink.restore(snap)
        two_step = {q for q, cells in blocks.items() if cells}
        return (len(connected), len(set(connected) - two_step))

    def _orient_births(spider: Spider, born: list[int], reserved_now: set[Coord]) -> None:
        """A fresh patch can be prepared either way round: keep each birth rotated only
        when ``spider`` -- the op it is born for -- grows strictly better from it."""
        qmap = qubit_cell_map(chip)
        for q in born:
            cell = qmap[q]
            label = chip[cell].meta.get("line_label") or f"q{q}"
            bases = [_leg_basis(o) for o in temporary_bases.get(q, ())]
            sides = patch_sides_at(chip, cell, True)
            if any(not (sides[0] if b == "X" else sides[1]) for b in bases):
                continue  # rotated, it would lose its only port of a basis it needs
            plain = _growth_score(spider, reserved_now)
            unallocate_patch(chip, q)
            allocate_patch(chip, q, cell, line_label=label, rotated=True)
            turned = _growth_score(spider, reserved_now)
            if _settings.current().debug:
                print(f"debug t{t} orient q{q} at {cell} for {spider.name}: unrotated {plain} rotated {turned}")
            if turned > plain:
                births_rotated.add(q)
                continue
            unallocate_patch(chip, q)
            allocate_patch(chip, q, cell, line_label=label)

    # every leg naming a temporary qubit, so its birth cell offers each basis a port;
    # and every patch it will merge with, so it is born clear of them all
    temporary_bases: dict[int, list] = defaultdict(list)
    temporary_partners: dict[int, set] = defaultdict(set)
    # the bases a temporary line takes phase measurements in (``birth_cell(two_sided=)``)
    temporary_phase_bases: dict[int, set] = defaultdict(set)
    for _item in schedule:
        if isinstance(_item, PhaseMeas) and _item.qubit in temporary_tracks:
            temporary_phase_bases[_item.qubit].add(_phase_basis(_item))
        _legs = getattr(_item, "legs", ()) or ()
        for _leg in _legs:
            if _leg.qubit in temporary_tracks:
                temporary_bases[_leg.qubit].append(_leg)
                temporary_partners[_leg.qubit].update(o.qubit for o in _legs if o.qubit != _leg.qubit)

    # ``--concluding-merge-plan`` helpers, defined once.  They close over the slice's
    # ``pool`` / ``phase_pool`` / ``still_active`` / ``still_phase_edges``, read at
    # CALL time, and are only called inside a slice after the loop rebinds them.
    def _concluding_plan_held_next(grown: _SpiderProgress | None = None) -> frozenset[int]:
        """``--concluding-merge-plan``: the planner's ``held_next`` for one growth.

        Every continuation's and walking phase edge's patches EXCEPT those of
        ``grown``: its plans replay only if it commits this slice, and then it holds
        nothing at t+1.  ``None`` = the slice-top set."""
        return frozenset(
            {q for _p in pool if _p is not grown for q in _p.qubits}
            | {pe.phase.qubit for pe in phase_pool}
        )

    def _concluding_plan_persist() -> frozenset[Coord]:
        """``--concluding-merge-plan``: cells that will be occupied at t+1 but are not on
        the chip yet -- the caps every LIVE progress stamps when it commits or is
        split at the end of this slice.

        Recomputed per growth: a partial connects more legs as the slice runs, so a
        cell that is only a corridor cell when one op plans can be a cap by the end."""
        out: set[Coord] = set()
        for _p in (*pool, *still_active):
            for _cells in planned_cap_cells(
                _p.spider.legs, _p.leg_merge_ports, _p.leg_concluding_blocks
            ).values():
                out |= set(_cells)
        # A walking phase edge re-claims its whole corridor every slice until it
        # reaches its target, so those cells outlive this slice too.
        for _pe in (*phase_pool, *still_phase_edges):
            out |= set(_pe.region_set)
            out.add(_pe.frontier)
        return frozenset(out)

    from shelob.routing import kink as _kink

    _kink_on = _kink.enabled()
    if _kink_on:
        _kink.reset()
    _kink_prev_patches: set[Coord] = set()
    _kink_prev_used: set[Coord] = set()  # cells the previous slice's ops used (see below)
    exit_held_once: set[str] = set()  # merged phase ops that have held their exit
    for t in range(1, max_timesteps + 1):

        #ending case for the routing
        if not remaining and not active and not active_phase_edges and not pending_corridors:
            # Everything is routed, but a cap not yet marked expiring gets one more
            # slice before exit.
            # NOTE: every cap is now a kept cell, pending (with a corridor queued) or
            # expiring after its concluding merge, so this drain branch may be unreachable.
            if _has_unexpired_concluding(chip):
                _clear_spider_markings(chip)
                out.write(
                    f"\n--- Timestep {t}: concluding patches (no new routing)\n"
                )
                # targets of the previous slice's concluding merges are free to go now
                _end_timestep_cleanup(
                    chip, completed_ops=[], remaining_qubit_uses=remaining_qubit_uses,
                    remaining=remaining, active=active, output_tracks=output_tracks,
                    touched_extra=concluding_merge_targets,
                )
                concluding_merge_targets = frozenset()
                if schedule_tracker is not None:
                    _record_slice([])
                continue
            return chip, []

        if _kink_on:
            # ``--kinked-legs`` (routing.kink): what slice t-1 left free, read before its
            # markings are cleared; its patch cells are the ones held at its start.
            _kink.begin_slice(
                _kink.free_cells_now(chip, _kink_prev_patches | _kink_prev_used) if t > 1 else frozenset(), t
            )
            _kink_prev_patches = set(qubit_cell_map(chip).values())
        _clear_spider_markings(chip)

        # Re-mark live no-op idle markers (their cell tags were cleared just
        # above) while their schedule layer is still the front layer; release
        # them once the front layer has advanced past their layer.
        front_layer_now = _front_schedule_layer(
            remaining, [*active, *active_phase_edges]
        )
        # ONE map for every marker in this loop: nothing in the body writes
        # ``qubit_id`` (``_mark_noop_block`` writes only marker fields and may claim
        # ``pathing``), so the qubit -> cell map is invariant across it.
        noop_qmap = qubit_cell_map(chip) if live_noops else {}
        for name in list(live_noops):
            live_noop, live_coord = live_noops[name]
            noop_front = front_layer_now
            if noop_front is None or int(live_noop.schedule_layer) < noop_front:
                del live_noops[name]
                continue
            # The marker names the patch's CURRENT cell, so RE-RESOLVE it from the chip
            # instead of trusting the cached coordinate; a stale one would reserve a
            # cell the patch no longer occupies.
            resolved = _resolve_noop_block_coord(
                chip, live_noop, reserved=frozenset(), qmap=noop_qmap
            )
            if resolved is None:
                # the patch is gone (consumed).  An idle marker for a patch that does not
                # exist has nothing to hold.
                del live_noops[name]
                continue
            live_coord = resolved
            live_noops[name] = (live_noop, live_coord)
            if not _mark_noop_block(chip, live_noop, live_coord):
                raise ValueError(
                    f"{name}: live no-op idle marker lost patch {live_coord} "
                    f"(line {live_noop.line_label!r}, chip qubit "
                    f"q{live_noop.qubit}, schedule layer "
                    f"{live_noop.schedule_layer}); patch now owned by "
                    f"{inferred_patch_owner(chip[live_coord])}"
                )

        births_now.clear()
        births_rotated.clear()
        completed_names: list[str] = []
        completed_ops: list[Operation] = []
        advanced_names: list[str] = []
        deferred_names: list[str] = []
        started_ids: set[int] = set()
        walking_progress = False
        measured_bases: dict[int, str] = {}
        pool: list[_SpiderProgress] = list(active)
        phase_pool: list[_PhaseEdgeProgress] = list(active_phase_edges)

        if active_phase_edges:
            batch = []
        else:
            batch = first_schedule_timestep(
                remaining,
                active=active,
                chip=chip,
                partial_scope=partial_scope,
                # ``--route_layering``: pending concluding merges hold their layer's front
                # (overlap, strict); under overlap one due this slice is exempt
                pending_corridors=() if route_layering == "relaxed" else pending_corridors,
                slice=t if route_layering == "overlap" else None,
            )
        # a slice with only concluding-merge corridors to route is not a stop: they are
        # served below (``_route_pending_corridors``)
        if not batch and not active and not active_phase_edges and not pending_corridors:
            front_layer, front_items = _remaining_at_next_schedule_layer(
                remaining, [*active, *active_phase_edges]
            )
            if front_layer is not None and front_items:
                # The IR layer is the dependency boundary: a current-layer item
                # whose ports are temporarily blocked is attempted/deferred in this
                # layer and retried next timestep, not reported as "no
                # conflict-free batch".
                batch = list(front_items)
        #This is a fail state (not while concluding-merge corridors are pending)
        if not batch and not active and not active_phase_edges and not pending_corridors:
            if remaining and _concluding_blocks_batch(
                remaining, active=active, chip=chip, partial_scope=partial_scope,
            ):
                out.write(
                    f"\n--- Timestep {t}: concluding patches blocking "
                    f"{len(remaining)} op(s)\n"
                )
                if schedule_tracker is not None:
                    _record_slice([])
                stagnant = 0
                continue
            out.write(
                f"\nStopped at timestep {t}: no conflict-free batch "
                f"({len(remaining)} op(s) left)." + _hard_edge_note(chip) + "\n"
            )
            # This stop fires before this timestep's reservation set is built,
            # so assemble the live equivalent for the diagnostics probes.
            stop_reserved = _active_partial_reservations(chip, active)
            for phase_prog in active_phase_edges:
                stop_reserved |= phase_prog.region_set
                stop_reserved.add(phase_prog.frontier)
            for _live_noop, live_coord in live_noops.values():
                stop_reserved.add(live_coord)
            _print_routing_stop_diagnostics(
                chip,
                out,
                remaining=remaining,
                active=active,
                partial_scope=partial_scope,
                reserved=stop_reserved,
                noop_defer_reasons=noop_defer_reasons,
                timestep=t,
                active_phase_edges=active_phase_edges,
                pending_corridors=pending_corridors,
                route_layering=route_layering,
            )
            return chip, list(remaining) + [p.spider for p in active] + [p.phase for p in active_phase_edges]

        batch_total = len(batch)

        reserved = _active_partial_reservations(chip, pool)
        # ``--concluding-merge-plan``: the corridors THIS slice is due to replay were promised
        # when their owners committed; hold them so nothing routed earlier in the slice
        # (a phase-edge walk, a fresh region) takes a cell out from under one.
        for _item in pending_corridors:
            if _item.planned_slice == t and _item.planned_path:
                reserved |= set(_item.planned_path)
        for phase_prog in phase_pool:
            reserved |= phase_prog.region_set
            reserved.add(phase_prog.frontier)
        # ``--concluding-merge-plan``: one planner per slice.  ``extra_persist`` and
        # ``held_next`` are recomputed per growth (``_concluding_plan_persist`` /
        # ``_concluding_plan_held_next``, above the loop).
        planner = None
        if concluding_merge_plan != "off":
            planner = ConcludingMergePlanner(
                mode=concluding_merge_plan,
                slice=t,
                held_next=_concluding_plan_held_next(),
                counters=schedule_tracker.counters if schedule_tracker is not None else None,
            )
            if phase_joint:
                # merged phase spiders due now or next keep their faces clear of concluding merges
                _front = _front_schedule_layer(remaining, active)
                _qm = qubit_cell_map(chip)
                planner.avoid = frozenset(
                    nb for _it in pj_phases
                    if id(_it) not in ever_started and _front is not None
                    and _it.schedule_layer is not None and _it.schedule_layer <= _front + 1
                    and (_it.node_id, _it.schedule_layer) in phase_joint and _it.qubit in _qm
                    for nb in side_neighbors(chip, _qm[_it.qubit], f"{_phase_basis(_it)}_side")
                )
        # Live no-op idle markers hold their patch for every timestep of their
        # schedule layer, not just the timestep they committed in.
        for _live_noop, live_coord in live_noops.values():
            reserved.add(live_coord)

        still_active: list[_SpiderProgress] = []
        still_phase_edges: list[_PhaseEdgeProgress] = []

        # 0) Continue phase measurements that are walking toward the chip edge.
        for phase_prog in phase_pool:
            own = set(phase_prog.region_set) | {phase_prog.frontier}
            path, reached = _route_phase_edge_step(
                chip,
                phase_prog.phase,
                starts={phase_prog.frontier},
                reserved=reserved - own,
            )
            if path is None:
                still_phase_edges.append(phase_prog)
                # No step this timestep, but the corridor is still this walk's
                # live state: re-claim it like the not-yet-reached branch below,
                # since the start-of-timestep clear released the cells.
                for coord in phase_prog.region_set:
                    if chip[coord].meta.get("qubit_id") is None:
                        require_patch_claim(chip, coord, "pathing", phase_prog.phase.name)
                        chip[coord].status = f"partial_{phase_prog.phase.name}"
                        chip[coord].meta["pathing"] = phase_prog.phase.name
                        chip[coord].meta["path_route"] = phase_edge_partial_tag(phase_prog.phase.name)
                continue
            corridor = [coord for coord in path if chip[coord].meta.get("qubit_id") is None]
            phase_prog.region_set |= set(corridor)
            phase_prog.frontier = path[-1]
            reserved |= set(corridor)
            walking_progress = True
            if reached:
                started_ids.add(id(phase_prog.phase))
                _mark_phase_meas(chip, phase_prog.phase, list(phase_prog.region_set))
                completed_total += 1
                completed_names.append(phase_prog.phase.name)
                op = Operation(
                    name="phase_meas",
                    qubits=(phase_prog.phase.qubit,),
                    ancillas=(phase_prog.phase.name,),
                    raw=(
                        f"{phase_prog.phase.name}: meas["
                        f"{phase_prog.phase.meas}[q{phase_prog.phase.qubit}], "
                        f"{phase_prog.phase.phase}]"
                    ),
                    region=tuple(phase_prog.region_set),
                )
                completed_ops.append(op)
                measured_bases.update(_measured_qubit_bases([op]))
            else:
                still_phase_edges.append(phase_prog)
                for coord in phase_prog.region_set:
                    if chip[coord].meta.get("qubit_id") is None:
                        require_patch_claim(chip, coord, "pathing", phase_prog.phase.name)
                        chip[coord].status = f"partial_{phase_prog.phase.name}"
                        chip[coord].meta["pathing"] = phase_prog.phase.name
                        chip[coord].meta["path_route"] = phase_edge_partial_tag(phase_prog.phase.name)

        if _settings.current().debug and pending_corridors:
            _r = _concluding_merges_reachable()
            print(f"debug t{t} concluding merges statically unreachable: "
                  f"{sorted(c.name for c in pending_corridors if c.name not in _r)}; reserved at slice top: "
                  f"{len(reserved)} cells")
        # 0.5) Concluding merges of two-step legs committed in earlier timesteps go first,
        # so this timestep's continuations and fresh spiders route around them.
        # Patches an in-flight partial or phase edge holds are off limits.
        _held_now = frozenset(measured_bases) | frozenset(
            q for p in pool for q in p.qubits
        ) | frozenset(pe.phase.qubit for pe in phase_pool)
        # patches a concluding merge of THIS slice measured (-> its record): a fresh patch
        # life may not start on one before the next slice (``_stale_life_legs``)
        stale_life: dict[int, str] = {}
        _corr = list(_route_pending_corridors(reserved, t, _held_now))
        if _settings.current().debug:
            for _c in pending_corridors:
                if _c.name in corridor_failures and _c.waited:
                    print(f"debug t{t} concluding merge {_c.name} waits ({_c.waited}): {corridor_failures[_c.name][:300]}")
        for op in _corr:
            completed_total += 1
            completed_names.append(op.ancillas[0])
            completed_ops.append(op)
            measured_bases.update(_measured_qubit_bases([op]))
            for _q in _measured_qubit_bases([op]):
                stale_life[_q] = str(op.ancillas[0])
            reserved |= {(int(r), int(c)) for r, c in op.region}
        # ``--route_layering overlap``: a concluding merge due this slice that did NOT land
        # (a lost replay) keeps its layer open, so the later layer's batch items wait.
        if route_layering == "overlap":
            batch, _deferred_past_open = _defer_past_open_layers(batch, pending_corridors)
            for item in _deferred_past_open:
                deferred_names.append(item.name)
            batch_total = len(batch)

        # 0.7) --cut-lives phase->CZ merges: hold each merged phase op's exit -- its
        # route to the chip edge (an S gate: its in-place cell) out of one face of its
        # patch -- before this slice's continuations and fresh spiders route, so they
        # leave it alone; the patch's joint uses its other same-basis face.  AFTER the
        # concluding merges: a hold must never starve a pending concluding merge (the planner keeps
        # concluding merges off these faces instead, ``ConcludingMergePlanner.avoid``).  Taken only
        # while that face is open and no pending cap will make the op wait anyway, and
        # released when the phase op is handled below.
        exit_hold: dict[int, set[Coord]] = {}
        if phase_joint and not active_phase_edges:
            _front = _front_schedule_layer(remaining, active)
            _qmap = qubit_cell_map(chip)
            for _it in pj_phases:
                if id(_it) in ever_started or id(_it) in started_ids or _it.schedule_layer != _front:
                    continue
                if _it.name in exit_held_once:
                    continue  # one slice only: a hold renewed every slice can starve its own joint
                _cell = _qmap.get(_it.qubit)
                _dbg = _settings.current().debug
                if _cell is not None and _phase_waits_for_cap(chip, _it.qubit, _phase_basis(_it)):
                    continue  # it waits this slice regardless: hold nothing
                if _cell is None:
                    if _dbg:
                        print(f"debug t{t} hold {_it.name}: patch not born yet")
                    continue
                if len(leg_ports(chip, _cell, _it.meas, routing_blocked(chip, reserved))) < 2:
                    if _dbg:
                        _nb = []
                        for _d, (_dr, _dc) in {"n": (-1, 0), "s": (1, 0), "e": (0, 1), "w": (0, -1)}.items():
                            _cc = (_cell[0] + _dr, _cell[1] + _dc)
                            if 0 <= _cc[0] < chip.rows and 0 <= _cc[1] < chip.cols:
                                _m = chip[_cc].meta
                                _nb.append(f"{_d}:{'R' if _cc in reserved else ''}{chip[_cc].status}"
                                           f"{'/kept' if _m.get('kept_pending') else ''}")
                        print(f"debug t{t} hold {_it.name}: fewer than 2 open faces ({' '.join(_nb)})")
                    continue  # one open face: the joint needs it first
                try:
                    _path = ([claim_s_patch_cell(chip, _it, reserved)] if is_s_gate_phase(_it)
                             else route_phase_meas(chip, _it, reserved=reserved))
                except ValueError:
                    continue
                if _path and _path[0] is not None:
                    exit_held_once.add(_it.name)
                    exit_hold[id(_it)] = set(_path)
                    reserved |= set(_path)
                    if _settings.current().debug:
                        print(f"debug t{t} hold {_it.name}: {len(_path)} cells")

        # 1) Route continuations — connect any leg whose qubit is not held by others.
        for p in pool:
            skip = _skip_qubits_for_spider(p.spider, pool, chip, measured_bases)
            _stale = _stale_life_legs(p.spider, stale_life, p.connected)
            skip = skip | frozenset(_stale)
            prev_connected = set(p.connected)
            cont_reserved = set(reserved)
            # ``--concluding-merge-plan``: cells already promised to a concluding-merge corridor this
            # slice are off limits to everything the slice routes after the promise.
            if planner is not None:
                cont_reserved = cont_reserved | planner.future_reserved
                planner.extra_persist = _concluding_plan_persist()
                planner.held_next = _concluding_plan_held_next(p)
            added, connected, _, leg_merge_ports, leg_concluding_blocks = grow_spider_region(
                chip,
                p.spider,
                # Subtract this partial's OWN corridor, or a continuation could
                # block itself off its own merge port and never connect.
                reserved=cont_reserved - p.region_set,
                seed_region=p.region,
                connected=p.connected,
                leg_merge_ports=p.leg_merge_ports,
                leg_concluding_blocks=p.leg_concluding_blocks,
                tips=p.tips,
                planner=planner,
                concluding_plans=p.concluding_plans,
                group_cross_legs=group_cross_legs,
                skip_qubits=skip,
            )
            for node in added:
                if node not in p.region_set:
                    p.region_set.add(node)
                    p.region.append(node)
            p.connected = connected
            # Fail-loud backstop: every leg connection registered by this
            # continuation must respect the anticommuting guard (live opposite-
            # basis cap, or opposite-basis hold by another active partial).
            for leg in p.spider.legs:
                if leg.qubit in connected and leg.qubit not in prev_connected:
                    _assert_no_anticommuting_connection(
                        chip,
                        p.spider.name,
                        leg.qubit,
                        leg.meas,
                        active=pool,
                        self_spider=p.spider,
                    )
            p.leg_merge_ports = leg_merge_ports
            p.leg_concluding_blocks = leg_concluding_blocks
            reserved |= p.region_set
            if p.done:
                completed_total += 1
                completed_names.append(p.spider.name)
                op = _spider_operation(
                    p.spider, p.region, p.leg_merge_ports,
                    cap_blocks=p.leg_concluding_blocks, tips=p.tips,
                )
                completed_ops.append(op)
                measured_bases.update(_measured_qubit_bases([op]))
                _mark_spider(chip, p.spider, p.region, partial=False)
                _mark_concluding(chip, p.spider, p.leg_merge_ports, p.leg_concluding_blocks, pending_qubits=_two_step_targets([op]))
                pending_corridors.extend(_corridor_items_for(op, p.spider, t, p.concluding_plans))
                # ``--concluding-merge-plan``: the corridors just promised are off limits to
                # everything the slice routes from here on, including a phase edge
                # that starts later in the batch.
                if planner is not None:
                    reserved |= planner.future_reserved
            else:
                advanced_names.append(p.spider.name)
                still_active.append(p)
                _mark_spider(chip, p.spider, p.region, partial=True, connected=p.connected)

        if _settings.current().debug:
            _in_batch = {id(i) for i in batch}
            for _it in remaining:
                if (isinstance(_it, PhaseMeas) and (_it.node_id, _it.schedule_layer) in phase_joint
                        and id(_it) not in _in_batch and id(_it) not in started_ids):
                    _front = min((i.schedule_layer for i in remaining), default=None)
                    if _it.schedule_layer == _front:
                        print(f"debug t{t} {_it.name} q{_it.qubit}: not batched "
                              f"(held={_it.qubit in {q for p in active for q in _progress_qubit_meas(p)}}, "
                              f"concluding={_it.qubit in _qubits_with_concluding_patches(chip)})")
        def _trial_parts(spider: Spider, parts: list[Spider], stale) -> bool:
            """Route ``parts`` (a ``--split-stars`` split, or the spider itself) as separate
            regions, keeping them only if EVERY part completes this timestep with a one-step
            leg; otherwise give everything back -- cells, kinks, concluding-merge promises."""
            nonlocal reserved, completed_total
            saved_future = None if planner is None else set(planner.future_reserved)
            trial: list[_SpiderProgress] = []
            trial_cells: set[Coord] = set()
            both = True
            for part in parts:
                part_skip = _skip_qubits_for_spider(part, still_active, chip, measured_bases) | frozenset(stale)
                if part_skip & {leg.qubit for leg in part.legs}:
                    both = False
                    _kink.trace(part.name, -1, "split: a leg's patch is held this timestep")
                    break
                part_extra: dict = {"tips": {}, "planner": planner, "concluding_plans": {},
                                    "group_cross_legs": group_cross_legs}
                part_reserved = set(reserved) | trial_cells
                if planner is not None:
                    part_reserved |= planner.future_reserved
                    planner.extra_persist = _concluding_plan_persist()
                    planner.held_next = _concluding_plan_held_next()
                _kink.set_context("split")
                try:
                    added_p, conn_p, _f, ports_p, blocks_p = grow_spider_region(
                        chip, part, reserved=part_reserved, skip_qubits=part_skip, **part_extra,
                    )
                except ValueError:
                    both = False
                    _kink.trace(part.name, -1, "split: the part's region did not grow")
                    break
                finally:
                    _kink.set_context("")
                _kink.trace(part.name, -2, __import__("json").dumps({"region": sorted(added_p), "ports": {
                    str(k): v for k, v in ports_p.items()}, "connected": sorted(conn_p),
                    "kink_path": [list(n) + ["".join(cube)] for n, cube in getattr(_kink.route_for(part.name), "path", ())]}))
                prog_p = _SpiderProgress(
                    spider=part, region=list(added_p), region_set=set(added_p),
                    connected=set(conn_p), split_part=part.split_part,
                    leg_merge_ports=ports_p, leg_concluding_blocks=blocks_p,
                    tips=part_extra["tips"], concluding_plans=part_extra["concluding_plans"],
                    declared_qubits=chip_done_qubits,
                )
                trial.append(prog_p)
                trial_cells |= set(added_p)
                if not prog_p.done:
                    both = False
                    _kink.trace(part.name, -1, "split: the part did not complete this timestep")
                    break
                # a part with no one-step leg gains nothing over one region and
                # costs a second one: then route the star whole
                one_step = any(getattr(leg, "direct", False) for leg in part.legs[1:]) or (
                    _kink.enabled() and _kink.chosen_now(part.name))
                if not one_step:
                    both = False
                    _kink.trace(part.name, -1, "split: the part has no one-step leg")
                    break
            if both:
                started_ids.add(id(spider))
                split_star_count[0] += len(parts) > 1
                for prog_p in trial:
                    part = prog_p.spider
                    reserved |= prog_p.region_set
                    completed_total += 1
                    completed_names.append(part.name)
                    op = _spider_operation(
                        part, prog_p.region, prog_p.leg_merge_ports,
                        cap_blocks=prog_p.leg_concluding_blocks, tips=prog_p.tips,
                    )
                    completed_ops.append(op)
                    measured_bases.update(_measured_qubit_bases([op]))
                    _mark_spider(chip, part, prog_p.region, partial=False)
                    _mark_concluding(chip, part, prog_p.leg_merge_ports, prog_p.leg_concluding_blocks,
                                     pending_qubits=_two_step_targets([op]))
                    pending_corridors.extend(_corridor_items_for(op, part, t, prog_p.concluding_plans))
                if planner is not None:
                    reserved |= planner.future_reserved
                return True
            for prog_p in trial:
                _revert_failed_partial_attempt(chip, prog_p.region, reserved=None)
                _kink.unchoose(prog_p.spider.name)
            if planner is not None and saved_future is not None:
                planner.future_reserved = saved_future
            return False

        # 2) Start fresh spiders / phase measurements from this timestep's batch.
        for item in batch:
            if id(item) in started_ids:
                continue
            _stale = _stale_life_legs(item, stale_life) if not isinstance(item, PatchReset) else {}
            if _stale and not isinstance(item, Spider):
                # a fresh patch life cannot start in the slice an earlier life's concluding
                # merge measured the patch in; a partial spider skips the leg instead
                _q, _record = next(iter(sorted(_stale.items())))
                noop_defer_reasons[f"{item.name} (fresh life)"] = (
                    f"fresh patch life on q{_q} waits a slice: {_record} measured the "
                    f"earlier life at t{t} (schedule layer {item.schedule_layer})"
                )
                deferred_names.append(item.name)
                continue
            noop_defer_reasons.pop(f"{item.name} (fresh life)", None)
            if isinstance(item, PatchReset):
                # Patch handover: the outgoing wire has been measured out and the
                # incoming one is initialised in the same patch. Nothing is routed
                # -- the whole operation is "this track changes hands".
                coord = qubit_cell_map(chip).get(item.qubit)
                if coord is None:
                    raise ValueError(
                        f"{item.name}: chip qubit q{item.qubit} (track shared by "
                        f"{item.outgoing_line!r} -> {item.incoming_line!r}) has no "
                        f"patch to reset"
                    )
                # A patch whose cap (kept cell) has not concluding-merged yet must not be
                # re-initialised.  The cap clears after its concluding merge, so this is a
                # wait, not an error.
                if item.qubit in _qubits_with_concluding_patches(chip):
                    noop_defer_reasons[item.name] = (
                        f"outgoing line {item.outgoing_line!r} still has an unexpired "
                        f"concluding cap on q{item.qubit} (schedule layer "
                        f"{item.schedule_layer})"
                    )
                    deferred_names.append(item.name)
                    continue
                if coord in reserved:
                    noop_defer_reasons[item.name] = (
                        f"patch {coord} is reserved this timestep (schedule layer "
                        f"{item.schedule_layer})"
                    )
                    deferred_names.append(item.name)
                    continue
                cell = chip[coord]
                cell.meta["line_label"] = item.incoming_line
                cell.meta["schedule_role"] = reset_role(item.outgoing_line, item.incoming_line)
                # the incoming wire starts clean: no inherited measurement basis
                measured_bases.pop(item.qubit, None)
                noop_defer_reasons.pop(item.name, None)
                started_ids.add(id(item))
                completed_total += 1
                completed_names.append(item.name)
                completed_ops.append(
                    Operation(
                        name="reset",
                        qubits=(item.qubit,),
                        ancillas=(item.name,),
                        raw=f"{item.name}: reset[{item.outgoing_line} -> {item.incoming_line}]",
                        region=(coord,),
                    )
                )
                reserved.add(coord)
                continue
            if isinstance(item, NoOpBlock):
                coord = _resolve_noop_block_coord(
                    chip, item, reserved=reserved
                )
                # A data-cell no-op is an IDLE MARKER holding a preplaced patch.
                # A missing or double-booked patch is corrupted routing state,
                # never a legitimate wait, so raise.
                if coord is None:
                    raise ValueError(
                        f"{item.name}: no-op line {item.line_label!r} "
                        f"(chip qubit q{item.qubit}, schedule layer "
                        f"{item.schedule_layer}) has no chip patch to hold"
                    )
                if coord in reserved:
                    raise ValueError(
                        f"{item.name}: no-op patch {coord} for line "
                        f"{item.line_label!r} (chip qubit q{item.qubit}, "
                        f"schedule layer {item.schedule_layer}) is "
                        f"double-booked this timestep"
                    )
                if not _mark_noop_block(chip, item, coord):
                    raise ValueError(
                        f"{item.name}: no-op patch {coord} for line "
                        f"{item.line_label!r} (chip qubit q{item.qubit}, "
                        f"schedule layer {item.schedule_layer}) is occupied "
                        f"by {inferred_patch_owner(chip[coord])}"
                    )
                noop_defer_reasons.pop(item.name, None)
                started_ids.add(id(item))
                completed_total += 1
                completed_names.append(item.name)
                op = Operation(
                    name="no_op",
                    qubits=(),
                    ancillas=(item.name,),
                    raw=f"{item.name}: no_op[{item.line_label}]",
                    region=(coord,),
                )
                completed_ops.append(op)
                reserved.add(coord)
                if item.schedule_layer is not None:
                    # Idle marker: keep the patch marked and reserved every
                    # timestep until the front schedule layer advances past
                    # this no-op's layer (a layer may span many timesteps).
                    live_noops[item.name] = (item, coord)
                continue
            if isinstance(item, PhaseMeas) and id(item) in exit_hold:
                reserved -= exit_hold.pop(id(item))  # its held exit is its own again
            if isinstance(item, PhaseMeas) and _phase_waits_for_cap(chip, item.qubit, _phase_basis(item)):
                # live cap check, after this slice's concluding merges: a same-basis cap whose
                # concluding merge has routed shares the timestep with the readout
                noop_defer_reasons[item.name] = (
                    f"q{item.qubit} still has a concluding cap pending its concluding merge or in "
                    f"the other basis (schedule layer {item.schedule_layer})"
                )
                if _settings.current().debug and (item.node_id, item.schedule_layer) in phase_joint:
                    print(f"debug t{t} {item.name} q{item.qubit}: cap pending/other basis")
                deferred_names.append(item.name)
                continue
            if isinstance(item, PhaseMeas) and _joint_leg_pending(
                    item, started_ids, [*pool, *still_active]):
                noop_defer_reasons[item.name] = (
                    f"its patch q{item.qubit} still owes this layer's joint on vertex "
                    f"{item.node_id} (schedule layer {item.schedule_layer})"
                )
                if _settings.current().debug:
                    print(f"debug t{t} {item.name} q{item.qubit}: gate: {noop_defer_reasons[item.name]} "
                          f"(corridor={item.qubit in _pending_corridor_targets()}, "
                          f"concluding={item.qubit in _qubits_with_concluding_patches(chip)})")
                deferred_names.append(item.name)
                continue
            if isinstance(item, PhaseMeas):
                # The batcher's cap gate, re-applied on the LIVE chip: the empty-batch
                # fallback above re-admits every front-layer item, including a phase
                # op ``first_schedule_timestep`` refused, and neither the S-patch
                # claim nor the corridor route below looks at caps.  Same live holds
                # as the fresh-spider path.  It is a WAIT: the op retries next
                # timestep.
                _view = _ChipReadView(chip)
                if _leg_blocked_by_other_ops(
                    _phase_leg(item), active=still_active, self_spider=None,
                    chip=chip, measured_bases=measured_bases, view=_view,
                ):
                    _cap = _view.cap_basis_by_qubit.get(item.qubit)
                    _basis = _phase_basis(item)
                    if _cap is not None and _cap != _basis:
                        _why = f"an anticommuting {_cap}-basis cap is still settling on q{item.qubit}"
                    elif _cap is not None and item.reinit is not None:
                        _why = (
                            f"fresh patch life on q{item.qubit} waits for the earlier "
                            f"life's {_cap}-basis cap to settle"
                        )
                    else:
                        _why = (
                            f"q{item.qubit} is held in the other basis this slice, or "
                            f"has no free {_basis}-side port"
                        )
                    noop_defer_reasons[item.name] = (
                        f"{_why} (schedule layer {item.schedule_layer})"
                    )
                    if _settings.current().debug and (item.node_id, item.schedule_layer) in phase_joint:
                        print(f"debug t{t} {item.name} q{item.qubit}: cap gate: {_why}")
                    deferred_names.append(item.name)
                    continue
                noop_defer_reasons.pop(item.name, None)
                if is_s_gate_phase(item):
                    # S / S-dagger: realized IN PLACE by occupying one free
                    # basis-side neighbour of the data patch for this timestep
                    # (Clifford: no corridor, no chip edge, no magic state).  The S
                    # cell releases with the timestep; it gets no concluding cap.
                    s_cell = claim_s_patch_cell(chip, item, reserved)
                    if s_cell is None:
                        side = _phase_basis(item)
                        noop_defer_reasons[item.name] = (
                            f"both {side}-side cells of q{item.qubit} are blocked "
                            f"for the S patch (schedule layer {item.schedule_layer})"
                        )
                        deferred_names.append(item.name)
                        continue
                    started_ids.add(id(item))
                    completed_total += 1
                    completed_names.append(item.name)
                    op = Operation(
                        name="phase_meas",
                        qubits=(item.qubit,),
                        ancillas=(item.name,),
                        raw=f"{item.name}: meas[{item.meas}[q{item.qubit}], {item.phase}]",
                        region=(s_cell,),
                        ports=((item.qubit, s_cell[0], s_cell[1]),),
                    )
                    completed_ops.append(op)
                    measured_bases.update(_measured_qubit_bases([op]))
                    _mark_s_patch(chip, item, s_cell)
                    reserved.add(s_cell)
                    noop_defer_reasons.pop(item.name, None)
                    continue
                try:
                    path = route_phase_meas(chip, item, reserved=reserved)
                except ValueError:
                    qmap = qubit_cell_map(chip)
                    q_cell = qmap.get(item.qubit)
                    start_ports = (
                        set(leg_ports(chip, q_cell, item.meas, routing_blocked(chip, reserved)))
                        if q_cell is not None
                        else set()
                    )
                    partial_path, reached = (
                        _route_phase_edge_step(
                            chip,
                            item,
                            starts=start_ports,
                            reserved=reserved,
                        )
                        if start_ports
                        else (None, False)
                    )
                    if partial_path is None:
                        if _settings.current().debug and (item.node_id, item.schedule_layer) in phase_joint:
                            _side = chip[q_cell].meta.get(f"{_phase_basis(item)}_side") if q_cell else None
                            _nb = {"n": (-1, 0), "s": (1, 0), "e": (0, 1), "w": (0, -1)}
                            _why_ports = []
                            for _d, (_dr, _dc) in _nb.items():
                                if q_cell is None:
                                    break
                                _cc = (q_cell[0] + _dr, q_cell[1] + _dc)
                                if not (0 <= _cc[0] < chip.rows and 0 <= _cc[1] < chip.cols):
                                    _why_ports.append(f"{_d}:off-chip")
                                    continue
                                _m = chip[_cc].meta
                                _why_ports.append(
                                    f"{_d}:{'R' if _cc in reserved else ''}"
                                    f"{'P' if _m.get('qubit_id') is not None else ''}"
                                    f"{_m.get('pathing') or _m.get('concluding') or chip[_cc].status}")
                            print(f"debug t{t} {item.name} q{item.qubit}: no route to the edge "
                                  f"(open {item.meas} ports: {len(start_ports)}; {_phase_basis(item)} sides "
                                  f"{_side!r}; neighbours {' '.join(_why_ports)})")
                        deferred_names.append(item.name)
                        continue
                    corridor = [
                        coord
                        for coord in partial_path
                        if chip[coord].meta.get("qubit_id") is None
                    ]
                    if reached:
                        path = corridor
                    else:
                        prog = _PhaseEdgeProgress(
                            phase=item,
                            frontier=partial_path[-1],
                            region_set=set(corridor),
                        )
                        started_ids.add(id(item))
                        still_phase_edges.append(prog)
                        reserved |= set(corridor)
                        walking_progress = True
                        advanced_names.append(item.name)
                        for coord in corridor:
                            require_patch_claim(chip, coord, "pathing", item.name)
                            chip[coord].status = f"partial_{item.name}"
                            chip[coord].meta["pathing"] = item.name
                            chip[coord].meta["path_route"] = phase_edge_partial_tag(item.name)
                        continue
                if not path:
                    continue
                started_ids.add(id(item))
                _mark_phase_meas(chip, item, path)
                completed_total += 1
                completed_names.append(item.name)
                op = Operation(
                    name="phase_meas",
                    qubits=(item.qubit,),
                    ancillas=(item.name,),
                    raw=f"{item.name}: meas[{item.meas}[q{item.qubit}], {item.phase}]",
                    region=tuple(path),
                )
                completed_ops.append(op)
                measured_bases.update(_measured_qubit_bases([op]))
                reserved |= set(path)
                continue

            spider = item

            if temporary_tracks and not _birth_temporaries(spider, reserved):
                deferred_names.append(spider.name)  # no free cell for its temporary patch yet
                continue

            # ``--split-stars`` (adaptive): try the star as two regions, one per face of
            # the hub patch, each with its own one-step leg.  Kept only if BOTH parts
            # complete in this timestep; otherwise the attempt is given back -- cells,
            # kinks, concluding-merge promises -- and the star routes whole below.
            split_parts = split_star_parts(spider) if split_stars else None
            if split_parts is not None and _trial_parts(spider, split_parts, _stale):
                continue

            skip = _skip_qubits_for_spider(spider, still_active, chip, measured_bases)

            skip = skip | frozenset(_stale)
            # A ``direct`` rejoin waits for its op's two-step legs (one region, one parity:
            # ``bfs_route.grow_spider_region``).  When those legs stay unroutable for
            # REJOIN_FIRST_AFTER slices, route the rejoin ALONE instead: its part commits
            # (``<name>_pN``, a fission sharing the hub, as ``--split-stars`` makes) and
            # the hub plus the two-step legs requeue, the temporary patch still alive as
            # their hub (a patch is released only when no remaining op names it).
            rejoin_first = False
            if rejoin_waits.get(spider.name, 0) >= REJOIN_FIRST_AFTER:
                two_step_legs = frozenset(
                    leg.qubit for leg in spider.legs[1:] if not getattr(leg, "direct", False))
                if any(getattr(leg, "direct", False) for leg in spider.legs[1:]) and two_step_legs:
                    skip = skip | two_step_legs
                    rejoin_first = True
                    if schedule_tracker is not None:
                        schedule_tracker.counters.rejoin_first += 1
            grow_extra: dict = {}
            # the kept-cell chooser reports a dangling trunk's hub-coloured tip
            # faces here; they ride the progress to the record
            grow_extra["tips"] = {}
            # ``--concluding-merge-plan``: the chooser reports each two-step leg's concluding-merge
            # corridor here; it rides the progress to the commit like ``tips``.
            grow_extra["planner"] = planner
            grow_extra["concluding_plans"] = {}
            # ``--group-cross-legs``: a hub's plain cross legs share one kept cell + one tree
            grow_extra["group_cross_legs"] = group_cross_legs
            grow_reserved = set(reserved)
            # ``--concluding-merge-plan``: see the continuation path above.
            if planner is not None:
                grow_reserved = grow_reserved | planner.future_reserved
                planner.extra_persist = _concluding_plan_persist()
                planner.held_next = _concluding_plan_held_next()
            added, connected, _, leg_merge_ports, leg_concluding_blocks = grow_spider_region(
                chip,
                spider,
                reserved=grow_reserved,
                skip_qubits=skip,
                **grow_extra,
            )
            connected = set(connected)
            if not connected or (
                    any(getattr(leg, "direct", False) for leg in spider.legs[1:])
                    and connected <= {spider.legs[0].qubit} and not rejoin_first):
                # nothing but the hub: a rejoin held behind its two-step legs counts a wait
                if any(getattr(leg, "direct", False) for leg in spider.legs[1:]):
                    rejoin_waits[spider.name] = rejoin_waits.get(spider.name, 0) + 1
                if not connected:
                    _revert_failed_partial_attempt(
                        chip,
                        added,
                        reserved=reserved,
                    )
                    deferred_names.append(spider.name)
                    continue
            prog = _SpiderProgress(
                spider=spider,
                region=list(added),
                region_set=set(added),
                connected=set(connected),
                # Carried on the Spider, not the progress: a split remainder is
                # re-queued, so the part counter has to survive on the schedule item.
                split_part=getattr(spider, "split_part", 0),
                leg_merge_ports=leg_merge_ports,
                leg_concluding_blocks=leg_concluding_blocks,
                tips=grow_extra["tips"],
                concluding_plans=grow_extra["concluding_plans"],
                declared_qubits=chip_done_qubits,
            )
            connected = set(prog.connected)
            # Fail-loud backstop: every leg connection this fresh attempt just
            # registered must respect the anticommuting guard (live opposite-
            # basis cap, or opposite-basis hold by another active partial).
            for leg in spider.legs:
                if leg.qubit in prog.connected:
                    _assert_no_anticommuting_connection(
                        chip,
                        spider.name,
                        leg.qubit,
                        leg.meas,
                        active=still_active,
                        self_spider=spider,
                    )
            reserved |= prog.region_set
            if prog.done:
                started_ids.add(id(spider))
                completed_total += 1
                completed_names.append(spider.name)
                op = _spider_operation(
                    spider, prog.region, prog.leg_merge_ports,
                    cap_blocks=prog.leg_concluding_blocks, tips=prog.tips,
                )
                completed_ops.append(op)
                measured_bases.update(_measured_qubit_bases([op]))
                _mark_spider(chip, spider, prog.region, partial=False)
                _mark_concluding(chip, spider, prog.leg_merge_ports, prog.leg_concluding_blocks, pending_qubits=_two_step_targets([op]))
                pending_corridors.extend(_corridor_items_for(op, spider, t, prog.concluding_plans))
                if planner is not None:  # see the continuation path above
                    reserved |= planner.future_reserved
            else:
                # (no leg of the spider connected in this layer's attempt)
                if not any(leg.qubit in connected for leg in spider.legs) or not (
                    _partial_split_is_valid_fission(spider, set(connected))
                ):
                    # Either nothing real attached, or what did attach cannot be
                    # committed as a partial (no shared hub leg to join the two
                    # parts).  Give the whole attempt back and retry next timestep,
                    # still inside this layer (the front-layer barrier mins over
                    # remaining AND actives).
                    _revert_failed_partial_attempt(
                        chip,
                        added,
                        reserved=reserved,
                    )
                    deferred_names.append(spider.name)
                    continue
                started_ids.add(id(spider))
                still_active.append(prog)
                _mark_spider(chip, spider, prog.region, partial=True, connected=prog.connected)

        # end of the slice's routing; cleanup follows
        split_ops: list[Operation] = []
        partial_still = list(still_active)
        _before_split = {p.spider.name: p.spider for p in partial_still}
        # ``--concluding-merge-plan``: the part keeps the plans its progress made;
        # ``_corridor_items_for`` drops any that no longer match its record.
        _plans_before_split = {p.spider.name: dict(p.concluding_plans) for p in partial_still}
        partial_still, split_ops, requeued = _split_incomplete_partials(
            chip,
            partial_still,
        )
        # a part's two-step legs need corridor items too; the part label is
        # ``<name>_p<k>``, its spider is the one that was active before the split
        split_spider_of = {op.ancillas[0]: _before_split.get(partial_root(op.ancillas[0])) for op in split_ops}
        still_active = partial_still
        # A split spider's remainder is an ORDINARY spider: it goes back on the
        # queue like one that has not started.  ``started_ids`` keys on id(), so the
        # fresh object survives the ``remaining`` filter below, and
        # ``schedule_layer`` is preserved so the front-layer barrier keeps it in
        # its own layer.
        remaining.extend(requeued)
        _note_pj_joints(requeued)
        for op in split_ops:
            completed_total += 1
            label = op.ancillas[0]
            _owner = split_spider_of.get(label)
            if _owner is not None:
                pending_corridors.extend(_corridor_items_for(op, _owner, t, _plans_before_split.get(partial_root(label))))
                if planner is not None:  # see the continuation path above
                    reserved |= planner.future_reserved
            if schedule_tracker is not None:
                # --detailed-log: each partial is one spider that could not join
                # all of its legs in the timestep it started.
                schedule_tracker.counters.split_commits += 1
                schedule_tracker.counters.split_spider_names.add(
                    split_root_name(label)
                )
            completed_ops.append(op)
            completed_names.append(label)

        active = still_active
        active_phase_edges = still_phase_edges
        ever_started |= started_ids
        remaining.remove_started(started_ids)

        if births_now:
            # a birth stands only if a record of this slice, or a spider still growing,
            # names the qubit; any other was for a spider that made no progress
            named = {q for op in completed_ops for q in op.qubits}
            named |= {q for p in still_active for q in p.connected}
            for q in sorted(set(births_now) - named):
                unallocate_patch(chip, q)
                del births_now[q]
                births_rotated.discard(q)
        new_concluding_merge_targets = _two_step_targets(completed_ops)
        _end_timestep_cleanup(
            chip,
            completed_ops=completed_ops,
            remaining_qubit_uses=remaining_qubit_uses,
            remaining=remaining,
            active=active,
            output_tracks=output_tracks,
            pending_targets=_pending_corridor_targets() | new_concluding_merge_targets,
            touched_extra=concluding_merge_targets,
        )
        concluding_merge_targets = new_concluding_merge_targets

        _charge_corridor_waits(t, bool(completed_names) or bool(advanced_names) or walking_progress)
        out.write(
            f"Timestep {t}: batch={batch_total} completed={len(completed_names)} "
            f"corridors_pending={len(pending_corridors)} "
            f"deferred={len(deferred_names)} remaining={len(remaining)} "
            f"active={len(active)} phase_edge={len(active_phase_edges)}\n"
        )
        validate_patch_ownership(chip)

        if schedule_tracker is not None:
            _record_slice(list(completed_ops))
        # ``--kinked-legs``: every cell an op of this slice used, for the next slice's kinks
        # -- a committed region (a partial commit included) is released at commit, so the
        # chip's markings alone would call its cells free in slice t-1
        _kink_prev_used = {(int(r), int(c)) for op in completed_ops for r, c in (op.region or ())} | {
            (int(r), int(c)) for op in completed_ops for _q, r, c in (op.ports or ())} | {
            (int(r), int(c)) for op in completed_ops for _q, r, c in (getattr(op, "caps", ()) or ())}

        #meaningful progress only: completions, fewer remaining, new legs
        #connected, or genuinely NEW walking positions. Frontier shuffling
        #alone does not reset the stall counter: the walking positions
        #(phase-edge frontiers) are part of the snapshot itself,
        #so a shuffle that revisits a recent configuration counts as
        #stagnation, while a genuine monotone walk changes its coordinates
        #every step and keeps the counter at zero. Comparing against a recent
        #WINDOW (not just the previous snapshot) also catches period-k
        #oscillations; completed_total in the snapshot protects legitimate
        #revisits after real progress.
        snapshot = (
            completed_total,
            len(remaining),
            len(active),
            len(active_phase_edges),
            sum(len(p.connected) for p in active),
            tuple(sorted(p.frontier for p in active_phase_edges)),
            # a deferred concluding-merge corridor waiting another round is not
            # stagnation by itself, but the same wait repeated is
            tuple(sorted((item.name, item.waited) for item in pending_corridors)),
        )
        if snapshot in recent_snapshots:
            stagnant += 1
            if stagnant >= stagnant_limit:
                out.write(
                    f"\nStopped: no progress for {stagnant_limit} rounds "
                    f"({len(remaining)} spider(s) not started, {len(active)} partial, "
                    f"{len(active_phase_edges)} phase-edge partial).\n"
                )
                diag = io.StringIO()
                _print_routing_stop_diagnostics(
                    chip,
                    _Tee(out, diag),
                    remaining=remaining,
                    active=active,
                    partial_scope=partial_scope,
                    reserved=reserved,
                    noop_defer_reasons=noop_defer_reasons,
                    timestep=t,
                    active_phase_edges=active_phase_edges,
                    pending_corridors=pending_corridors,
                    route_layering=route_layering,
                )
                stuck = list(remaining) + [p.spider for p in active] + [p.phase for p in active_phase_edges]
                raise RoutingIncompleteError(
                    f"routing stagnated at timestep {t}: no progress for "
                    f"{stagnant_limit} rounds with {len(stuck)} operation(s) "
                    f"outstanding ({len(remaining)} not started, {len(active)} partial, "
                    f"{len(active_phase_edges)} phase-edge partial)"
                    + _hard_edge_note(chip),
                    diagnostics=diag.getvalue(),
                )
        else:
            stagnant = 0
        recent_snapshots.append(snapshot)

    out.write(f"\nStopped: exceeded max_timesteps={max_timesteps}.\n")
    diag = io.StringIO()
    _print_routing_stop_diagnostics(
        chip,
        _Tee(out, diag),
        remaining=remaining,
        active=active,
        partial_scope=partial_scope,
        reserved=reserved,
        noop_defer_reasons=noop_defer_reasons,
        timestep=max_timesteps,
        active_phase_edges=active_phase_edges,
        pending_corridors=pending_corridors,
        route_layering=route_layering,
    )
    stuck = list(remaining) + [p.spider for p in active] + [p.phase for p in active_phase_edges]
    # Reaching the ceiling is a failure even when `stuck` is empty: the loop can
    # fall out of `range(...)` after its last timestep without passing the
    # success return.
    raise RoutingIncompleteError(
        f"routing exceeded max_timesteps={max_timesteps} with {len(stuck)} "
        f"operation(s) outstanding"
        + _hard_edge_note(chip),
        diagnostics=diag.getvalue(),
    )


if __name__ == "__main__":
    # `python -m routing.spider_router <qasm>` is a thin shim onto the real
    # entry point.
    from shelob.controller.main import main as _controller_main

    print("Delegating to controller.main -- the depth pipeline entry point")
    raise SystemExit(_controller_main(sys.argv[1:]))
