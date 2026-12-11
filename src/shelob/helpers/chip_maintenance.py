"""Mark and release spider / phase measurement state on a :class:`ChipGrid`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from shelob.helpers.chip_object import (
    ChipGrid,
    inferred_patch_owner,
    release_patch_owner,
    require_patch_claim,
)
from shelob.helpers.routing_helper import cells_with_meta, qubit_cell_map
from shelob.routing.cell_tags import concluding_tag, meas_role, path_tag, s_patch_tag
from shelob.routing.spider_schedule import meas_basis

if TYPE_CHECKING:
    from shelob.routing.spider_router import PhaseMeas, Spider

Coord = tuple[int, int]

def qubits_with_concluding_patches(chip: ChipGrid) -> set[int]:
    """Qubits that still have a live concluding cap (kept cell) on the chip."""
    qubits: set[int] = set()
    for coord in cells_with_meta(chip, "concluding"):
        qid = chip[coord].meta.get("concluding_qubit")
        if qid is not None:
            qubits.add(int(qid))
        # ``--group-cross-legs``: a kept cell shared by a cross-basis group guards every target
        for gq, _gmeas in chip[coord].meta.get("concluding_group") or ():
            qubits.add(int(gq))
    return qubits


def concluding_basis_by_qubit(chip: ChipGrid) -> dict[int, str]:
    """``{qubit: "X"|"Z"}`` for every qubit with a live concluding cap.

    ``measured_bases`` empties at the next timestep, so this is the durable record of
    which basis each cap holds.  The anticommuting-connection guard
    (``spider_batching.leg_blocked_by_other_ops``) reads it to refuse an opposite-basis
    leg on the patch's other face.  A cap cell missing its ``mark_concluding`` stamps
    is corrupted state and fails loud.
    """
    out: dict[int, str] = {}
    for coord in cells_with_meta(chip, "concluding"):
        meta = chip[coord].meta
        qid = meta.get("concluding_qubit")
        meas = meta.get("concluding_meas")
        if qid is None or meas is None:
            raise ValueError(
                f"concluding cell {coord} (spider {meta.get('concluding')!r}) is "
                f"missing its qubit/basis stamp (qubit={qid!r}, meas={meas!r}); "
                f"mark_concluding writes both, so this cap was not made by it"
            )
        basis = meas_basis(meas)
        for gq, gmeas in meta.get("concluding_group") or ():
            gb = meas_basis(gmeas)
            gprior = out.get(int(gq))
            if gprior is not None and gprior != gb:
                raise ValueError(
                    f"q{gq} holds live concluding caps in BOTH bases ({gprior} and {gb}); two "
                    f"anticommuting merges are settling on one patch"
                )
            out[int(gq)] = gb
        prior = out.get(int(qid))
        if prior is not None and prior != basis:
            raise ValueError(
                f"q{qid} holds live concluding caps in BOTH bases ({prior} and "
                f"{basis}); two anticommuting merges are settling on one patch"
            )
        out[int(qid)] = basis
    return out


def phase_waits_for_cap(chip: ChipGrid, qubit: int, basis: str, *, pending_only: bool = False) -> bool:
    """True while a concluding cap on ``qubit`` still bars a phase measurement of it.

    A cap whose concluding merge is still pending (``kept_pending``) bars it: the patch's
    joint is not done yet, and the readout is destructive.  So does an opposite-basis
    cap: that concluding merge anticommutes with the phase measurement.  A same-basis cap
    whose concluding merge has run (``concluding_expire``) does not: the concluding merge and the
    magic-state injection both measure the patch in ``basis``, so they commute and
    share the timestep, the readout last.  ``pending_only`` checks the basis alone
    (the batcher's view, before this slice's concluding merges have routed)."""
    for coord in cells_with_meta(chip, "concluding"):
        meta = chip[coord].meta
        entries = [(meta.get("concluding_qubit"), meta.get("concluding_meas"))]
        entries += list(meta.get("concluding_group") or ())
        for q, meas in entries:
            if q is None or int(q) != int(qubit):
                continue
            if meas_basis(meas) != basis:
                return True
            if not pending_only and meta.get("kept_pending"):
                return True
    return False


def has_unexpired_concluding(chip: ChipGrid) -> bool:
    """True while any concluding cap on the chip is not yet marked expiring."""
    for r in range(chip.rows):
        for c in range(chip.cols):
            cell = chip[r, c]
            if cell.meta.get("concluding") is not None and not cell.meta.get(
                "concluding_expire"
            ):
                return True
    return False

def planned_cap_cells(
    legs,
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]] | None = None,
) -> dict[int, set[Coord]]:
    """``{qubit: cap cells}`` for every non-hub measured leg of ``legs``.

    The one place the per-leg cap rule lives: :func:`mark_concluding` stamps exactly
    these cells and the router writes the same map into ``Operation.caps``.
    ``legs[0]`` is the hub and is never capped; every other leg's cap is its planned
    kept cell, and a leg with no block (an unconnected leg of a partial) yields nothing.
    A ``direct`` leg (``SpiderLeg.direct``, a ``--cut-lives`` rejoin) is a one-step
    merge and is never capped.  ``leg_merge_ports`` is unused, kept for the callers'
    signature.
    """
    blocks = leg_concluding_blocks or {}
    out: dict[int, set[Coord]] = {}
    for leg in legs[1:]:
        if blocks.get(leg.qubit) and not getattr(leg, "direct", False):
            out[leg.qubit] = set(blocks[leg.qubit])
    return out


def mark_concluding(
    chip: ChipGrid,
    spider: Spider,
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]] | None = None,
    *,
    pending_qubits: frozenset[int] = frozenset(),
) -> set[Coord]:
    """Persist a committed spider's KEPT cells as ``concluding <name>`` caps.

    ``pending_qubits`` are the two-step legs whose concluding merge (a ``ConcludingCorridor``)
    routes in a later timestep; every capped leg must be one, or this fails loud.  Each
    kept cell is stamped ``kept_pending``, so :func:`clear_spider_markings` holds it as a
    hard block until that corridor commits and marks it expiring.
    """
    # Same helper as ``Operation.caps``, so the record and the chip always agree.
    planned = planned_cap_cells(spider.legs, leg_merge_ports, leg_concluding_blocks)
    from shelob.routing import kink as _kink

    _nosettle = _kink.no_settle_qubit(spider.name)
    if _nosettle is not None:
        planned.pop(_nosettle, None)  # --kinked-legs: a kinked leg leaves no settling cap
    marked: set[Coord] = set()
    for leg in spider.legs[1:]:
        coords = planned.get(leg.qubit)
        if not coords:
            continue
        if leg.qubit not in pending_qubits:
            raise ValueError(
                f"{spider.name}: leg q{leg.qubit} has a cap {sorted(coords)} but is not a pending "
                f"two-step leg; every capped leg is a horsman kept cell"
            )
        for coord in coords:
            cell = chip[coord]
            existing = inferred_patch_owner(cell)
            if existing is not None and existing == ("pathing", spider.name):
                release_patch_owner(chip, coord, expected=existing)
                cell.meta.pop("pathing", None)
            prev_q = cell.meta.get("concluding_qubit") if cell.meta.get("concluding") == spider.name else None
            require_patch_claim(chip, coord, "concluding", spider.name)
            if prev_q is not None and int(prev_q) != leg.qubit:
                # ``--group-cross-legs``: two pending legs on one kept cell means a
                # cross-basis group.  The lead stays ``concluding_qubit``; every member is
                # listed so each target is guarded until the group's concluding-merge tree lands.
                group = list(cell.meta.get("concluding_group") or [(int(prev_q), cell.meta.get("concluding_meas"))])
                group.append((leg.qubit, leg.meas))
                cell.meta["concluding_group"] = group
                continue
            cell.status = f"concluding {spider.name}"
            cell.meta["concluding"] = spider.name
            cell.meta["concluding_qubit"] = leg.qubit
            # An opposite-basis merge on the patch's other face anticommutes with this
            # cap, so the guard in spider_batching needs the basis, not just the qubit.
            cell.meta["concluding_meas"] = leg.meas
            cell.meta["path_route"] = concluding_tag(spider.name)
            # A kept cell awaiting its concluding-merge corridor; it does not age until that
            # corridor commits.
            cell.meta["concluding_age"] = 0
            cell.meta.pop("concluding_expire", None)
            cell.meta["kept_pending"] = True
            marked.add(coord)
    return marked


def mark_spider(
    chip: ChipGrid,
    spider: Spider,
    region_cells: list[Coord] | set[Coord],
    *,
    partial: bool,
    connected: set[int] | None = None,
) -> None:
    """Tag connected on-chip qubit cells (``schedule_role``) and ancilla corridor cells.

    Every leg is on the chip: IR tracks are 0..N-1, checked at parse.
    """
    qmap = qubit_cell_map(chip)
    status = f"partial_{spider.name}" if partial else f"pathing_{spider.name}"
    for leg in spider.legs:
        if connected is not None and leg.qubit not in connected:
            continue
        cell = chip[qmap[leg.qubit]]
        cell.meta["schedule_role"] = meas_role(leg.meas, spider.name)
    for coord in region_cells:
        cell = chip[coord]
        if cell.meta.get("qubit_id") is not None:
            continue
        require_patch_claim(chip, coord, "pathing", spider.name)
        cell.status = status
        cell.meta["pathing"] = spider.name
        cell.meta["path_route"] = path_tag(spider.name)

def mark_s_patch(chip: ChipGrid, phase: PhaseMeas, s_cell: Coord) -> None:
    """Tag the data qubit and its single adjacent S patch for a pi/2 rotation.

    An S / S-dagger (angle 1/2 or 3/2) is Clifford: it needs no magic state and
    no chip-edge corridor -- just ONE free basis-side neighbour of the data
    patch, blocking for the timestep.  Never stamps ``phase_edge`` (not an edge
    merge), gets its own ``path_route`` tag for the viewer, and leaves no concluding
    cap: the cell releases with the timestep's other corridors.
    """
    qmap = qubit_cell_map(chip)
    chip[qmap[phase.qubit]].meta["schedule_role"] = meas_role(phase.meas, phase.name)
    require_patch_claim(chip, s_cell, "pathing", phase.name)
    cell = chip[s_cell]
    cell.status = f"pathing_{phase.name}"
    cell.meta["pathing"] = phase.name
    cell.meta["path_route"] = s_patch_tag(phase.name)


def mark_phase_meas(chip: ChipGrid, phase: PhaseMeas, path: list[Coord]) -> None:
    """Tag the data qubit and ancilla corridor for a completed phase measurement."""
    qmap = qubit_cell_map(chip)
    chip[qmap[phase.qubit]].meta["schedule_role"] = meas_role(phase.meas, phase.name)
    for coord in path:
        cell = chip[coord]
        if cell.meta.get("qubit_id") is not None:
            continue
        require_patch_claim(chip, coord, "pathing", phase.name)
        cell.status = f"pathing_{phase.name}"
        cell.meta["pathing"] = phase.name
        cell.meta["path_route"] = path_tag(phase.name)
    if path:
        chip[path[-1]].meta["phase_edge"] = True

def release_ancilla_cells(chip: ChipGrid, coords: set[Coord] | frozenset[Coord]) -> None:
    """Free ancilla corridor cells after a partial commit so later legs can reroute."""
    for coord in coords:
        cell = chip[coord]
        if cell.meta.get("qubit_id") is not None:
            continue
        if inferred_patch_owner(cell) is not None and inferred_patch_owner(cell)[0] != "pathing":
            continue
        release_patch_owner(chip, coord, kinds=frozenset({"pathing"}))
        cell.status = "·"
        cell.meta.pop("pathing", None)
        cell.meta.pop("path_route", None)

def clear_spider_markings(chip: ChipGrid) -> None:
    """Wipe transient spider tags so each timestep print reflects only live state.

    In-progress partial regions are re-marked by the scheduler immediately after.
    """
    for r in range(chip.rows):
        for c in range(chip.cols):
            cell = chip[r, c]
            # A concluding cap is a kept cell: it holds while its concluding merge is pending,
            # and the clear after that concluding merge (which marks it expiring) releases it.
            if cell.meta.get("concluding") is not None:
                if cell.meta.get("kept_pending"):
                    # Still holds the hub's logical until its concluding-merge corridor commits.
                    continue
                if not cell.meta.get("concluding_expire"):
                    raise ValueError(
                        f"concluding cell {(r, c)} ({cell.meta.get('concluding')}) is neither "
                        f"pending its concluding merge nor expiring; every cap is a horsman kept cell"
                    )
                release_patch_owner(chip, (r, c), kinds=frozenset({"concluding"}))
                cell.status = "·"
                cell.meta.pop("concluding", None)
                cell.meta.pop("concluding_qubit", None)
                cell.meta.pop("concluding_meas", None)
                cell.meta.pop("concluding_group", None)
                cell.meta.pop("concluding_expire", None)
                cell.meta.pop("concluding_age", None)
                cell.meta.pop("kept_pending", None)
                cell.meta.pop("pathing", None)
                cell.meta.pop("path_route", None)
                cell.meta.pop("schedule_role", None)
                continue
            st = str(cell.status)
            if (st.startswith("pathing_") or st.startswith("partial_")) and (
                cell.meta.get("qubit_id") is None
            ):
                release_patch_owner(chip, (r, c), kinds=frozenset({"pathing"}))
                cell.status = "·"
            # Idle no-op markers still on the front layer are re-marked right after this
            # clear (``route_spiders_until_done``), so this only releases stale ones.
            cell.meta.pop("noop_block", None)
            cell.meta.pop("pathing", None)
            cell.meta.pop("path_route", None)
            cell.meta.pop("schedule_role", None)
