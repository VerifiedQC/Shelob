"""``--kinked-legs``: one-step cross-class CZ legs via a kink.

A cross-class leg is normally a two-step horsman leg: the hub's region keeps a trunk
cell at t, and a concluding merge into the target follows at t+1.  Here ONE leg of a
joint measurement may instead attach to its target directly at t -- one region, one
parity bit (rule R1), so at most one such leg per op -- provided the corridor can be
extended one timestep BACK, into cells that were free in slice t-1, to carry the kink
(the change of boundary type a cross-class pipe needs).  Both patches are touched only
at t; the t-1 cells are fresh ancilla.

The kink is an oriented path through slices t-1 and t (``routing.kink_route``): its
t-1 cells must have been free in slice t-1 and not claimed by another kink.  When no
such path exists (or there is no previous slice) the leg stays horsman.  A kinked leg
leaves no settling cap, and its cells
are tagged ``kink <owner>`` in the t-1 snapshot and prepared in the t-1 entry of the
standard schedule.  The physical verifier does not model the kink yet (its windows are
reported unmodelled).

State is per routing slice: the router calls :func:`begin_slice` before it clears the
previous slice's markings; ``grow_spider_region`` reads :func:`prev_free` and records
its choice with :func:`choose`; ``leg_mechanism.leg_mechanisms`` and the record builder
read :func:`chosen_for`.
"""

from __future__ import annotations

import os

Coord = tuple[int, int]

_state: dict = {"enabled": False, "prev_free": frozenset(), "claimed": set(), "chosen": {}, "slice": 0, "stats": {}}


def set_enabled(on: bool) -> None:
    """``--kinked-legs``: set by the router's caller for each route."""
    _state["enabled"] = bool(on)


def enabled() -> bool:
    return bool(_state["enabled"])


def reset() -> None:
    _state.update(prev_free=frozenset(), claimed=set(), chosen={}, routes={}, slice=0,
                  stats={"kinked": 0, "fallback_no_segment": 0, "no_prev_slice": 0})


def snapshot():
    """Start a trial that must leave no trace (``spider_router``'s birth-orientation
    probe): the trial works on copies of the module state, and ``restore`` puts the
    untouched originals back -- the same objects, so even set iteration order, which
    later tie-breaks read, is exactly as before."""
    global _trace
    saved = (dict(_state), _trace)
    for key, value in _state.items():
        if isinstance(value, (set, dict, list)):
            _state[key] = type(value)(value)
    _trace = dict(_trace)
    return saved


def restore(snap) -> None:
    global _trace
    state, trace = snap
    _state.clear()
    _state.update(state)
    _trace = trace


def begin_slice(prev_free: frozenset[Coord], slice_index: int) -> None:
    _state["prev_free"] = frozenset(prev_free)
    _state["claimed"] = set()
    _state["slice"] = slice_index


def prev_free() -> frozenset[Coord]:
    return frozenset(_state["prev_free"]) - _state["claimed"]


def choose(spider_name: str, qubit: int, cells: list[Coord], route=None) -> None:
    """``route``: the oriented path (``kink_route.KinkRoute``, ``--kinked-legs``)."""
    _state["claimed"].update(cells)
    _state["chosen"][spider_name] = (int(qubit), tuple(cells), _state["slice"])
    _state["stats"]["kinked"] = _state["stats"].get("kinked", 0) + 1
    if route is not None:
        _state.setdefault("routes", {})[spider_name] = route
    else:
        _state.setdefault("routes", {}).pop(spider_name, None)


def route_for(spider_name: str):
    """The oriented kink path chosen for this joint measurement (a ``<name>_p<N>`` part
    answers for its parent), or ``None``."""
    import re as _re

    routes = _state.get("routes", {})
    hit = routes.get(spider_name)
    if hit is None:
        m = _re.match(r"^(.*)_p\d+$", spider_name)
        if m:
            hit = routes.get(m.group(1))
    return hit


def chosen_now(spider_name: str) -> bool:
    """True when a kink was chosen in THIS slice under exactly this name."""
    hit = _state["chosen"].get(spider_name)
    return hit is not None and hit[2] == _state["slice"]


def unchoose(spider_name: str) -> None:
    """Take back a kink chosen in THIS slice for an attempt that was discarded
    (``--split-stars``): its cells are free again for the rest of the slice."""
    chosen = _state["chosen"].get(spider_name)
    if chosen is None or chosen[2] != _state["slice"]:
        return
    del _state["chosen"][spider_name]
    # and its oriented path: a later record of the same name (a partial commit labels
    # its part ``<name>_p<N>``, as a split trial does) must not read the stale route
    _state.setdefault("routes", {}).pop(spider_name, None)
    _state["claimed"].difference_update(chosen[1])
    _state["stats"]["kinked"] = _state["stats"].get("kinked", 0) - 1


def note(key: str) -> None:
    _state["stats"][key] = _state["stats"].get(key, 0) + 1


#: Diagnostics (``SHELOB_KINK_TRACE=<path>``): the last outcome per (spider, leg).
_trace: dict = {}


def trace(spider_name: str, qubit: int, reason: str) -> None:
    if os.environ.get("SHELOB_KINK_TRACE"):
        _trace[f"{spider_name}|{int(qubit)}"] = reason
        # every attempt in order, with its slice and context (``set_context``): the
        # last-outcome map above loses a ``--split-stars`` trial under its fallback
        _state.setdefault("events", []).append(
            [_state["slice"], spider_name, int(qubit), reason, _state.get("ctx", "")])


def set_context(ctx: str) -> None:
    """Tag the trace events that follow (``spider_router``: a split-stars trial)."""
    _state["ctx"] = ctx


def _dump_trace() -> None:
    path = os.environ.get("SHELOB_KINK_TRACE")
    if path and _trace:
        import json as _json

        with open(path, "w", encoding="utf-8") as fh:
            _json.dump(_trace, fh)
        with open(f"{path}.events", "w", encoding="utf-8") as fh:
            _json.dump(_state.get("events", []), fh)


import atexit as _atexit

_atexit.register(_dump_trace)


def chosen_for(spider_name: str) -> tuple[int, tuple[Coord, ...]] | None:
    """The kink chosen for this joint measurement; a partial commit's part
    (``<name>_p<N>``) answers for its parent."""
    hit = _state["chosen"].get(spider_name)
    if hit is None:
        import re as _re

        m = _re.match(r"^(.*)_p\d+$", spider_name)
        if m:
            hit = _state["chosen"].get(m.group(1))
    return (hit[0], hit[1]) if hit else None


def stats() -> dict:
    return dict(_state["stats"])


def free_cells_now(chip, exclude: set[Coord]) -> frozenset[Coord]:
    """Cells free in the slice whose markings ``chip`` still carries: legal, not a patch,
    owned by nothing (path, concluding, placeholder, hub), with no path tag, and not in
    ``exclude`` (the patch cells of that slice)."""
    from shelob.helpers.chip_object import inferred_patch_owner

    illegal = set(getattr(chip, "illegal_cells", ()) or ())
    out = set()
    for rc, cell in chip.iter_cells():
        if rc in illegal or rc in exclude:
            continue
        meta = cell.meta
        if meta.get("qubit_id") is not None or meta.get("path_route") or meta.get("kept_pending"):
            continue
        if inferred_patch_owner(cell) is not None:
            continue
        out.add(rc)
    return frozenset(out)


def no_settle_qubit(spider_name: str) -> int | None:
    """The kinked leg of ``spider_name`` leaves NO one-timestep settling cap on its
    target's port (a kinked CZ needs no settling), so an
    anticommuting op may land on that patch at t+1.  ``None`` when kinks are off or
    no leg of this op was kinked.  Two-step legs keep their caps."""
    if not enabled():
        return None
    hit = chosen_for(spider_name)
    return hit[0] if hit else None
