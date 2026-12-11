"""Partial spider progress and split helpers; phase-edge walking state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from shelob.helpers.chip_object import (
    ChipGrid,
    inferred_patch_owner,
    release_patch_owner,
)
from shelob.helpers.chip_maintenance import (
    planned_cap_cells,
    mark_concluding as _mark_concluding,
    mark_spider as _mark_spider,
    release_ancilla_cells as _release_ancilla_cells,
)
from shelob.helpers.routing_helper import (
    connected_components,
    routing_blocked,
)
from shelob.routing.bfs_route import bfs_partial_path, chip_edge_goal_cells
from shelob.routing.concluding_merge_plan import ConcludingPlan
from shelob.routing.leg_mechanism import TWO_STEP_MECHANISMS, leg_mechanisms
from shelob.routing.record_names import partial_label
from shelob.routing.routing_schedule import Operation, h_blocks_for
from shelob.translation.seams import assert_wall_cells_are_whole_tiles
from shelob.routing.spider_schedule import PhaseMeas, Spider, SpiderLeg

Coord = tuple[int, int]


def chip_legs(spider: Spider, *, declared: frozenset[int] | None = None) -> list[SpiderLeg]:
    """On-chip legs that must connect before a joint can complete."""
    legs = list(spider.legs)
    if declared is not None:
        legs = [leg for leg in legs if leg.qubit in declared]
    return legs


def chip_legs_routed(
    spider: Spider,
    connected: set[int],
    leg_merge_ports: dict[int, Coord],
    *,
    declared: frozenset[int] | None = None,
) -> bool:
    for leg in chip_legs(spider, declared=declared):
        if leg.qubit not in connected and leg.qubit not in leg_merge_ports:
            return False
    return True


@dataclass
class SpiderProgress:
    """Mutable state of a spider being routed across one or more timesteps.

    A partial does NOT hold its corridor between timesteps.  At every timestep end
    :func:`split_incomplete_partials` either commits a legal fission (the remainder
    re-queued as a plain spider) or releases the whole corridor and rolls
    ``connected`` back; the next timestep re-grows from the hub.  ``region`` /
    ``region_set`` therefore describe the CURRENT timestep's corridor only, and a
    waiting partial holds no chip area."""

    spider: Spider
    region: list[Coord]
    region_set: set[Coord]
    connected: set[int]
    leg_merge_ports: dict[int, Coord] = field(default_factory=dict)
    leg_concluding_blocks: dict[int, set[Coord]] = field(default_factory=dict)
    #: a dangling trunk's tip faces, prepared hub-coloured, ``{cell: face}``
    #: (``bfs_route._assign_kept_cells``); exported as ``Operation.tips``.
    tips: dict[Coord, str] = field(default_factory=dict)
    #: ``--concluding-merge-plan``: the concluding-merge corridor chosen for each two-step leg while
    #: this progress was grown, carried to the commit so ``_corridor_items_for`` can
    #: stamp it on the leg's ``ConcludingCorridor``.  Empty with ``--concluding-merge-plan off``.
    concluding_plans: dict[int, "ConcludingPlan"] = field(default_factory=dict)
    split_part: int = 0
    declared_qubits: frozenset[int] | None = None

    @property
    def qubits(self) -> set[int]:
        return {leg.qubit for leg in self.spider.legs}

    @property
    def done(self) -> bool:
        declared = getattr(self, "declared_qubits", None)
        return chip_legs_routed(
            self.spider, self.connected, self.leg_merge_ports, declared=declared
        )


def assert_joint_region_connected(
    name: str,
    region: Sequence[Coord],
    ports: dict[int, Coord] | Sequence[tuple[int, int, int]] | None,
) -> None:
    """A joint measurement's cells must form ONE connected region. Fail loud if not.

    Every leg's merge port must be reachable through the one ancilla corridor.  The
    region is authoritative downstream (``translate_spiders`` exports it as is), so a
    disconnected one would silently publish a measurement whose legs are not joined.
    Ports are checked too: a region of a single port cell is trivially connected
    but joins nothing.  Legs with no chip patch (``q-1`` spine, ``q-2`` tip) have no
    port and are ignored.
    """
    cells: set[Coord] = {(int(r), int(c)) for r, c in region}
    if isinstance(ports, dict):
        cells |= {(int(r), int(c)) for r, c in ports.values()}
    elif ports:
        cells |= {(int(p[1]), int(p[2])) for p in ports}
    if len(cells) <= 1:
        return

    # the shared flood fill (routing_helper.connected_components): one patch = one component
    components = connected_components(cells)
    if len(components) == 1:
        return
    seen = set(components[0])

    stranded = sorted(cells - seen)
    raise ValueError(
        f"{name}: joint measurement region is not connected -- "
        f"{len(cells) - len(seen)} of {len(cells)} cell(s) unreachable from the rest "
        f"({stranded[:6]}{'...' if len(stranded) > 6 else ''}). Every leg must merge "
        f"through one shared ancilla corridor; a disconnected region would export a "
        f"measurement whose legs are not actually joined."
    )


def release_partial_progress(chip: ChipGrid, prog: SpiderProgress) -> None:
    """Release a partial's whole corridor and roll back its merged legs.

    A leg is connected only while the geometry that merged it still exists, so
    releasing the corridor un-connects every leg and drops its merge port and
    planned concluding block.  The partial stays active with NO on-chip footprint
    and re-grows from the hub next timestep.
    """
    if prog.region_set:
        _release_ancilla_cells(chip, prog.region_set)
    prog.region = []
    prog.region_set = set()
    prog.connected = set()
    prog.leg_merge_ports.clear()
    prog.leg_concluding_blocks.clear()


def partial_split_is_valid_fission(spider: Spider, connected: set[int]) -> bool:
    """True when committing ``connected`` now leaves a legal spider fission.

    Splitting one spider across timesteps is a ZX spider fission, which preserves
    the diagram only while the two parts stay JOINED by a shared leg.  That hinge
    is the star centre: :func:`commit_partial_spider` re-includes ``legs[0]`` in
    the continuation, and :func:`mark_concluding` caps only ``legs[1:]`` so the
    centre stays free to be re-merged.  ``{q2,q3,q4}`` may therefore commit
    ``{q2,q4}`` and continue ``{q2,q3}`` -- both real spiders sharing q2.

    It is NOT legal when the centre is unrouted: the parts would share nothing, and
    ``{Z q2, X q3}`` split as ``{q3}`` + ``{q2}`` measures two single qubits instead
    of the spider.  A two-leg spider can never satisfy this (any split leaves 1+1),
    so it is deferred whole to a later timestep in the SAME layer instead.
    """
    if spider.legs and spider.legs[0].qubit not in connected:
        return False
    committed = {leg.qubit for leg in spider.legs if leg.qubit in connected}
    return len(committed) >= 2


def partial_requires_atomic_completion(prog: SpiderProgress) -> bool:
    """True for partials that must stay active until logically complete.

    A phase-hub leg (``split_phase_phase_hub``) cannot be partial-committed:
    the logical measurement is not valid until its merge exists.

    The same applies whenever the connected legs would not form a legal spider
    fission (see :func:`partial_split_is_valid_fission`) -- committing then would
    emit a measurement sharing no leg with its own continuation.
    """
    if not partial_split_is_valid_fission(prog.spider, prog.connected):
        return True
    for leg in prog.spider.legs:
        if leg.edit_kind == "split_phase_phase_hub":
            return True
    return False


def commit_partial_spider(
    chip: ChipGrid,
    prog: SpiderProgress,
    *,
    part_label: str,
) -> tuple[Operation, Spider | None]:
    """Commit the connected legs now; hand the rest back as a NEW spider to re-queue."""
    if not prog.connected:
        raise ValueError(f"{prog.spider.name}: cannot commit partial with no connected legs")
    committed = Spider(name=part_label, legs=[leg for leg in prog.spider.legs if leg.qubit in prog.connected])
    from shelob.routing import kink as _kink

    committed_qubits = {leg.qubit for leg in committed.legs}
    part_ports = {q: c for q, c in (prog.leg_merge_ports or {}).items() if q in committed_qubits}
    part_blocks = {q: c for q, c in (prog.leg_concluding_blocks or {}).items() if q in committed_qubits}
    # This part decides its mechanisms over ITS connected legs, against the original
    # hub (``committed`` keeps leg order and the hub is always connected, so
    # ``committed.legs[0]`` is that hub).
    mechanisms = tuple(
        (int(q), m)
        for q, m in leg_mechanisms(committed, prog.spider.legs[0], committed.legs).items()
    )
    kinked = _kink.chosen_for(committed.name) if _kink.enabled() else None
    kinked_here = bool(kinked) and any(q == kinked[0] for q, m in mechanisms if m == "kink")
    # ``--kinked-legs``: the kinked leg's two slice-t runs are joined through slice t-1
    route = _kink.route_for(committed.name) if kinked_here else None
    joined = list(prog.region) + ([node[:2] for node, _c in route.path if node[2] == -1] if route is not None else [])
    # The corridor is released immediately below, so this is the last point at which
    # the geometry that realized the merge can be checked at all.
    assert_joint_region_connected(
        committed.name,
        joined,
        {q: c for q, c in (prog.leg_merge_ports or {}).items() if q in prog.connected},
    )
    # A two-step leg has no port on this part (its concluding merge is a later
    # ``concluding_merge``); a walled one carries its H block on that corridor; an
    # oriented kink's sits on its dip or rise.
    deferred = frozenset(int(q) for q, mech in mechanisms if mech in TWO_STEP_MECHANISMS)
    if route is not None:
        deferred |= {int(kinked[0])}
    h_blocks = h_blocks_for(committed.legs, prog.leg_merge_ports or {}, deferred=deferred)
    # Same twist-free invariant as ``_spider_operation``: every H block is a
    # whole tile of this region, so its wall is a closed boundary.
    assert_wall_cells_are_whole_tiles(committed.name, prog.region, h_blocks)
    _kink_nosettle = _kink.no_settle_qubit(committed.name)
    caps = tuple(
        (int(q), int(r), int(c))
        for q, cells in planned_cap_cells(committed.legs, part_ports, part_blocks).items()
        if q != _kink_nosettle
        for r, c in sorted(cells)
    )
    kink_fields = {}
    if route is not None:
        kink_fields = {
            "kink": tuple((int(kinked[0]), int(r), int(c)) for r, c in kinked[1]),
            "kink_path": tuple((int(r), int(c), int(sl), "".join(cube)) for (r, c, sl), cube in route.path),
            "kink_hadamard": -1 if route.hadamard_at is None else int(route.hadamard_at),
        }
    op = Operation(**kink_fields, name="joint_meas", qubits=tuple(sorted({leg.qubit for leg in committed.legs})), ancillas=(committed.name,), raw=f"{committed.name}: joint_meas[{', '.join(f'{leg.meas}[q{leg.qubit}]' for leg in committed.legs)}]", region=tuple(prog.region), ports=tuple((int(_q), int(_rc[0]), int(_rc[1])) for _q, _rc in (prog.leg_merge_ports or {}).items()), h_blocks=h_blocks, mechanisms=mechanisms, caps=caps, deferred_walls=tuple(sorted(int(leg.qubit) for leg in committed.legs if leg.qubit in deferred and getattr(leg, "hadamard", False) and not (route is not None and leg.qubit == kinked[0]))), tips=tuple((int(r), int(c), str(f)) for (r, c), f in sorted((prog.tips or {}).items())))
    for coord in prog.region_set:
        cell = chip[coord]
        if inferred_patch_owner(cell) != ("pathing", prog.spider.name):
            continue
        release_patch_owner(
            chip,
            coord,
            expected=("pathing", prog.spider.name),
        )
        cell.meta.pop("pathing", None)
        cell.meta.pop("path_route", None)
    _mark_spider(chip, committed, prog.region, partial=False, connected=prog.connected)
    _release_ancilla_cells(chip, prog.region_set)
    # A partial commit IS a measurement: it emits a joint_meas over the connected
    # legs, so those legs get concluding caps exactly like a full completion.
    # Marked AFTER the corridor release (the release would otherwise wipe them),
    # and only for the committed legs.
    _mark_concluding(
        chip,
        committed,
        part_ports,
        part_blocks,
        pending_qubits=frozenset(int(q) for q, mech in mechanisms if mech in TWO_STEP_MECHANISMS),
    )
    remaining = [leg for leg in prog.spider.legs if leg.qubit not in prog.connected]
    if not remaining:
        return op, None
    central_leg = prog.spider.legs[0]
    if all(leg.qubit != central_leg.qubit for leg in remaining):
        remaining = [central_leg, *remaining]
    # The remainder is a NEW spider (same hub plus the unconnected legs), scheduled
    # like any spider that has not started.  No merge port is carried over: the
    # hub's old port may lie far from where the next part grows, so growth must
    # re-earn it.
    return op, Spider(
        name=prog.spider.name,
        legs=remaining,
        schedule_layer=prog.spider.schedule_layer,
        split_part=prog.split_part,
    )


def split_incomplete_partials(
    chip: ChipGrid,
    active: list[SpiderProgress],
) -> tuple[list[SpiderProgress], list[Operation], list[Spider]]:
    """Commit every partial that did not fully route this timestep.

    Returns ``(still_active, ops, requeued)``. ``requeued`` are the
    remainders of split spiders: plain :class:`Spider` objects that go back on the
    caller's ``remaining`` queue and are scheduled like any spider that has not
    started, rather than being held here as live progress.
    """
    out_active: list[SpiderProgress] = []
    ops: list[Operation] = []
    requeued: list[Spider] = []
    for p in active:
        if p.done:
            continue
        if partial_requires_atomic_completion(p):
            # No legal fission yet (2-leg spider, unrouted hub, or a phase-hub
            # leg): release everything and retry the spider WHOLE next timestep.
            release_partial_progress(chip, p)
            out_active.append(p)
            continue
        # (an unconnected partial never reaches here: with its hub unconnected it is
        # not a legal fission, so the atomic branch above took it)
        p.split_part += 1
        label = partial_label(p.spider.name, p.split_part)
        try:
            op, cont = commit_partial_spider(
                chip,
                p,
                part_label=label,
            )
        except ValueError as exc:
            # The atomic guard above already diverted every partial that may
            # not commit, so a failure here is a genuine bug, not a defer.
            raise ValueError(
                f"{p.spider.name}: failed to commit connected partial "
                f"{len(p.connected)}/{len(p.qubits)} leg(s)"
            ) from exc
        ops.append(op)
        if cont is not None:
            requeued.append(cont)
    return out_active, ops, requeued


# Phase-edge walking state: ``PhaseEdgeProgress`` / ``route_phase_edge_step`` carry a
# phase measurement that walks toward the chip edge over multiple timesteps.

@dataclass
class PhaseEdgeProgress:
    """A phase measurement walking toward the chip edge over multiple timesteps."""

    phase: PhaseMeas
    frontier: Coord
    region_set: set[Coord] = field(default_factory=set)

    @property
    def schedule_layer(self) -> int | None:
        return self.phase.schedule_layer

    @property
    def name(self) -> str:
        return self.phase.name


def route_phase_edge_step(
    chip: ChipGrid,
    phase: PhaseMeas,
    *,
    starts: set[Coord],
    reserved: set[Coord],
) -> tuple[list[Coord] | None, bool]:
    """Walk a phase measurement toward any free chip-edge cell."""
    blocked = routing_blocked(chip, reserved)
    # The shared perimeter definition, so the phase-edge walker and the phase-op
    # goals always agree on where the chip edge is.
    goals = chip_edge_goal_cells(chip, blocked)
    if not goals:
        return None, False
    return bfs_partial_path(starts, goals, chip.rows, chip.cols, blocked, region=chip.region)
