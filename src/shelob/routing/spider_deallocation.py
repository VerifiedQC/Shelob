"""End-of-timestep data-qubit deallocation for spider routing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol

from shelob.helpers.chip_object import ChipGrid, release_patch_owner
from shelob.helpers.routing_helper import qubit_cell_map
from shelob.routing.routing_schedule import Operation
from shelob.routing.spider_batching import PendingOps, schedule_item_qubit_meas
from shelob.routing.spider_schedule import ScheduleItem, Spider


class ActiveProgressLike(Protocol):
    spider: Spider

    @property
    def qubits(self) -> set[int]: ...


def deallocate_qubit_cell(chip: ChipGrid, q: int) -> bool:
    """Free a data/infra qubit cell after its final scheduled operation."""
    coord = qubit_cell_map(chip).get(q)
    if coord is None:
        return False
    cell = chip[coord]
    if cell.meta.get("qubit_id") != q:
        return False
    release_patch_owner(chip, coord, expected=("qubit", f"q{q}"))
    cell.status = "·"
    for key in (
        "qubit_id",
        "X_side",
        "Z_side",
        "schedule_role",
        "pathing",
        "path_route",
    ):
        cell.meta.pop(key, None)
    return True


def deallocate_completed_last_use_qubits(
    chip: ChipGrid,
    completed_ops: Sequence[Operation],
    remaining_qubit_uses: dict[int, int],
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence[ActiveProgressLike],
    protected: frozenset[int] = frozenset(),
    pending_targets: frozenset[int] = frozenset(),
    touched_extra: frozenset[int] = frozenset(),
) -> set[int]:
    """Release touched qubit cells that no remaining op or active partial references.

    ``pending_targets`` are targets of two-step legs whose concluding merge
    (``ConcludingCorridor``) has not committed yet.  Each counts as one live
    reference, like an active partial's legs, so the target survives until the
    concluding merge touches it.

    ``touched_extra`` are qubits to test this slice although no completed op names
    them (the previous slice's ``pending_targets``); only touched qubits are freed.

    ``protected`` tracks carry the circuit's OUTPUT register and are never freed:
    an output patch has no further operation by definition, so the last-use test
    alone would free it and the routed chip would deliver nothing.
    """
    freed: set[int] = set()
    live_refs: dict[int, int]
    if isinstance(remaining, PendingOps):
        # the queue maintains this count incrementally: same keys, same values
        # as the loop below, without walking every pending item each timestep
        live_refs = defaultdict(int, remaining.qubit_refs())
    else:
        live_refs = defaultdict(int)
        for item in remaining:
            for q in schedule_item_qubit_meas(item):
                live_refs[q] += 1
    for prog in active:
        for q in prog.qubits:
            live_refs[q] += 1
    for q in pending_targets:
        live_refs[q] += 1
    touched = {q for op in completed_ops for q in op.qubits} | set(touched_extra)
    for q in touched:
        if q in protected:
            continue  # holds an output: never freed, however idle it looks
        if live_refs.get(q, 0) > 0:
            remaining_qubit_uses[q] = live_refs[q]
            continue
        remaining_qubit_uses.pop(q, None)
        if deallocate_qubit_cell(chip, q):
            freed.add(q)
    for q in list(remaining_qubit_uses):
        if q in touched:
            continue
        if live_refs.get(q, 0) > 0:
            remaining_qubit_uses[q] = live_refs[q]
        else:
            remaining_qubit_uses.pop(q, None)
    return freed
