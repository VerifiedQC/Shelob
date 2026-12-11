"""``--concluding-merge-plan``: route a two-step leg's concluding merge at commit time.

A two-step (``horsman``) leg merges the hub with a region holding the leg's KEPT CELL
at slice t; the concluding merge from that kept cell to the target is a ``concluding_merge``
recorded later.  A pending kept cell is a hard block that never ages, so several
spiders committing in one slice can wall each other's concluding merges in permanently.

So at commit each two-step leg's concluding-merge path is planned against a model of the chip
at t+1, stored on the ``ConcludingCorridor``, and held out of the rest of slice t; at
t+1 the corridor REPLAYS those cells instead of searching.  A leg whose concluding merge
cannot be planned is not served (``_assign_kept_cells`` leaves it out of ``served``)
and takes the existing deferral path, so no kept cell is stamped for a concluding merge that
cannot happen.  The planner never changes kept-cell geometry: among the candidates
``can_leave`` allows, it takes the first whose concluding merge is routable.

Modes: ``off`` (this module never runs), ``on`` (default: plan and replay; a replay
that finds a cell taken falls back to a fresh search), ``strict`` (a lost cell raises
instead, which proves on a corpus that the t+1 model is complete).

Hooks elsewhere: ``bfs_route`` (``planner`` / ``own_persist`` / ``concluding_plans`` keywords),
``ConcludingCorridor.planned_*``, ``SpiderProgress.concluding_plans``, ``spider_router`` (the
per-slice planner and the replay in ``_route_pending_corridors``), the four ``concluding_*``
counters, and the flag plumbing in ``controller/main.py`` / ``depth_schedule.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from shelob.helpers.chip_object import ChipGrid
from shelob.routing.cell_tags import PHASE_EDGE_PARTIAL, cell_kind
from shelob.helpers.routing_helper import (
    leg_ports,
    patch_basis_axis,
)
from shelob.routing.bfs_route import bfs_dedicated_path, kept_contact_block, route_cross_tree

if TYPE_CHECKING:  # pragma: no cover - typing only
    from shelob.routing.routing_schedule import RouteCounters

Coord = tuple[int, int]

#: Same compass convention as ``spider_router._FACE_STEP`` / ``bfs_route._FACE_STEP_OF``.
_FACE_STEP: dict[str, Coord] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}

MODES = ("off", "on", "strict")
#: The ``--concluding-merge-plan`` default; every signature and the CLI use it.
DEFAULT_CONCLUDING_MERGE_PLAN = "on"


@dataclass(frozen=True)
class ConcludingPlan:
    """A two-step leg's concluding-merge corridor, decided when its op commits.

    ``path`` is the corridor in order, EXCLUDING the kept cell and ending on the
    target's merge port -- the same ``corridor`` list ``_route_pending_corridors``
    builds, so a replay drops straight into record construction.  Empty for a length-0
    concluding merge (the target lies across an exit face of the right colour); never empty
    for a walled leg, whose H block needs a corridor cell to ride on.
    """

    kept: Coord
    exit_face: str
    path: tuple[Coord, ...]
    planned_slice: int
    #: ``--group-cross-legs``: a GROUP plan's tree ports ``(qubit, row, col)`` -- ``path`` is
    #: then the whole tree in join order.  Empty for a one-leg plan.
    ports: tuple[tuple[int, int, int], ...] = ()


@dataclass
class ConcludingMergePlanner:
    """Plans concluding-merge corridors for one slice, against the chip as it will be at t+1.

    One planner per routing timestep.  ``future_reserved`` accumulates every cell the
    slice has promised to a planned corridor, so no two legs plan through the same
    cell; the router also unions it into the growth ``reserved`` set.

    ``extra_persist``: cells that will be occupied at t+1 but are not on the chip yet
    (kept cells live progresses stamp at commit, walking phase-edge corridors).  ``held_next``:
    target qubits busy at t+1 (an active partial's legs, a walking phase edge); a concluding
    merge onto one would have to wait, so such a leg is refused at plan time.  The
    router resets both before every growth, leaving the grown progress's own legs out.
    """

    mode: str
    slice: int
    future_reserved: set[Coord] = field(default_factory=set)
    extra_persist: frozenset[Coord] = frozenset()
    held_next: frozenset[int] = frozenset()
    counters: "RouteCounters | None" = None
    #: ``--cut-lives`` phase->CZ merges: the port cells of merged phase spiders due
    #: now or next.  A concluding merge is planned around them when it can be, so the phase
    #: op keeps a face for its route out (``spider_router``'s exit hold); a plan that
    #: needs one still takes it.  Its own target's ports are never avoided.
    avoid: frozenset[Coord] = frozenset()

    def _avoiding(self, blocked, *targets: Coord) -> set[Coord]:
        near = {(t[0] + dr, t[1] + dc) for t in targets for dr, dc in _FACE_STEP.values()}
        return set(blocked) | (set(self.avoid) - near)

    def __post_init__(self) -> None:
        if self.mode not in ("on", "strict"):
            # ``off`` never constructs a planner; anything else is a plumbing bug.
            raise ValueError(f"ConcludingMergePlanner: mode {self.mode!r} is not 'on' or 'strict'")

    def next_slice_blocked(
        self, chip: ChipGrid, exclude: tuple[Coord, ...] | frozenset[Coord] = ()
    ) -> set[Coord]:
        """Cells a corridor routed at t+1 may not enter, judged from slice t.

        Like ``routing_blocked`` but modelling t+1:

        * the slice's ``reserved`` set is absent: every corridor routed at t is
          released at its commit, so those cells are free at t+1;
        * a kept cell pending its concluding merge never ages, so it blocks; one whose concluding
          merge landed (``concluding_expire``) is freed by the t+1 clear;
        * data patches, a phase edge's re-claimed corridor and the illegal cells
          persist unconditionally.

        Conservative in one direction only: a cell freed at this slice's cleanup (a
        deallocation, a released target) is treated as blocked, which costs a plan,
        never a wrong route.

        ``exclude``: cells to leave out of the PROMISED part only, so a commit
        re-checking the chooser's plan does not collide with its own hold.  Exact
        because promises are disjoint: each plan is made against all the others' holds.
        """
        # One pass over the chip; the result is a set, so cell order cannot matter.
        blocked: set[Coord] = set()
        for rc, cell in chip.iter_cells():
            meta = cell.meta
            if meta.get("concluding") is not None and meta.get("kept_pending"):
                blocked.add(rc)  # a kept cell pending its concluding merge persists to t+1
            elif (
                meta.get("qubit_id") is not None                    # data patches
                or cell_kind(str(meta.get("path_route") or "")) == PHASE_EDGE_PARTIAL       # see below
            ):
                blocked.add(rc)
        # A phase edge re-claims its WHOLE corridor every slice until it reaches its
        # target, so those cells outlive slice t.  Read them off the CHIP: they are
        # stamped at several router sites, not all from a progress in ``phase_pool`` /
        # ``still_phase_edges``, so ``extra_persist`` alone can miss them.
        return (
            blocked
            | (set(self.future_reserved) - set(exclude))
            | set(self.extra_persist)
            | set(chip.illegal_cells)
        )

    def plan_leg(
        self,
        chip: ChipGrid,
        kept: Coord,
        exits: set[str] | frozenset[str],
        target: Coord,
        meas: str,
        hadamard: bool,
        blocked: set[Coord] | frozenset[Coord],
    ) -> ConcludingPlan | None:
        """The corridor this leg's concluding merge would take, or ``None`` if it has none.

        Deliberately the same search ``_route_pending_corridors`` runs at t+1: starts
        are the in-region neighbours across the kept cell's exit faces, a length-0
        corridor is allowed when the target lies directly across one in the right basis
        axis, else the shortest dedicated path to a target merge port wins.  Keeping
        the two identical makes the replay a replay, not a second opinion.
        """
        rows, cols = chip.rows, chip.cols
        starts: list[tuple[str, Coord]] = []
        for face in sorted(exits):
            dr, dc = _FACE_STEP[face]
            nb = (kept[0] + dr, kept[1] + dc)
            if 0 <= nb[0] < rows and 0 <= nb[1] < cols and (chip.region is None or chip.region.contains(nb)):
                starts.append((face, nb))
        # length-0: the target lies directly across an exit face of the right colour.
        # A walled leg never takes it -- its H block has to ride a corridor cell.
        for face, nb in starts:
            if nb == target and not hadamard:
                axis = "ns" if face in "ns" else "ew"
                if patch_basis_axis(chip, target, meas[-1].upper()) == axis:
                    return ConcludingPlan(kept=kept, exit_face=face, path=(), planned_slice=self.slice + 1)
        if self.avoid:
            soft = self.plan_leg_in(chip, kept, starts, target, meas, self._avoiding(blocked, target))
            if soft is not None:
                return soft
        return self.plan_leg_in(chip, kept, starts, target, meas, blocked)

    def plan_leg_in(self, chip, kept, starts, target, meas, blocked) -> ConcludingPlan | None:
        """:meth:`plan_leg`'s shortest-path search against ``blocked``."""
        rows, cols = chip.rows, chip.cols
        goals = set(leg_ports(chip, target, meas, blocked))
        best: tuple[int, str, list[Coord]] | None = None
        for face, nb in starts:
            if nb in blocked:
                continue
            # only the cell across the exit face may touch the kept cell
            # (``bfs_route.kept_contact_block``: a second contact merges it twice)
            path = bfs_dedicated_path(
                nb, goals, rows, cols, set(blocked) | kept_contact_block(kept, nb), region=chip.region
            )
            if path is None:
                continue
            if best is None or len(path) < best[0]:
                best = (len(path), face, path)
        if best is None:
            return None
        _length, exit_face, corridor = best
        return ConcludingPlan(
            kept=kept, exit_face=exit_face, path=tuple(corridor), planned_slice=self.slice + 1
        )

    def plan_group(
        self,
        chip: ChipGrid,
        kept: Coord,
        exits: set[str] | frozenset[str],
        targets: list[tuple[int, Coord, str]],
        blocked: set[Coord] | frozenset[Coord],
    ) -> ConcludingPlan | None:
        """``--group-cross-legs``: the ONE tree a cross-basis group's concluding merge would take
        at t+1 (the same :func:`bfs_route.route_cross_tree` search), or ``None``.

        ``targets`` = ``[(qubit, patch cell, leg meas)]``; ``blocked`` is the caller's
        t+1 model, every other promise included, so promises stay pairwise disjoint."""
        found = None
        if self.avoid:
            soft = self._avoiding(blocked, *(cell for _q, cell, _m in targets))
            cands = [(q, cell, leg_ports(chip, cell, meas, soft)) for q, cell, meas in targets]
            found = route_cross_tree(kept, exits, cands, chip.rows, chip.cols, soft, region=chip.region)
        if found is None:
            cands = [(q, cell, leg_ports(chip, cell, meas, blocked)) for q, cell, meas in targets]
            found = route_cross_tree(kept, exits, cands, chip.rows, chip.cols, blocked, region=chip.region)
        if found is None:
            return None
        exit_face, tree, ports = found
        return ConcludingPlan(
            kept=kept, exit_face=exit_face, path=tuple(tree), planned_slice=self.slice + 1,
            ports=tuple((int(q), int(p[0]), int(p[1])) for q, p in sorted(ports.items())),
        )

    def hold(self, plan: ConcludingPlan) -> None:
        """Promise ``plan``'s cells to it: no later plan or growth may take them."""
        self.future_reserved |= set(plan.path)

    def count(self, field_name: str) -> None:
        """Bump one ``concluding_*`` tally when the router gave us a counters object."""
        if self.counters is not None:
            setattr(self.counters, field_name, getattr(self.counters, field_name) + 1)


__all__ = ["DEFAULT_CONCLUDING_MERGE_PLAN", "ConcludingMergePlanner", "ConcludingPlan", "MODES"]
