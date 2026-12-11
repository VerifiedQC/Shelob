"""BFS-based Steiner tree route finding on the ancilla grid.

Spider routing calls :func:`grow_spider_region` to connect joint-measurement legs.
Replace or extend this module to swap pathfinding algorithms without touching
scheduling / chip-marking logic in :mod:`routing.spider_router`.
"""

from __future__ import annotations

import os
from collections import deque
from typing import TYPE_CHECKING

from shelob.helpers.chip_object import ChipGrid, RoutingRegion, inferred_patch_owner
from shelob.helpers.chip_maintenance import planned_cap_cells
from shelob.helpers.routing_helper import (
    grid_neighbors,
    leg_ports,
    meas_side_axis,
    patch_basis_axis,
    qubit_cell_map,
    routing_blocked,
    side_neighbors,
    step_axis,
)
from shelob.routing import kink as _kink
from shelob.routing.spider_schedule import leg_basis

if TYPE_CHECKING:
    from shelob.routing.concluding_merge_plan import ConcludingMergePlanner, ConcludingPlan
    from shelob.routing.spider_router import Spider, SpiderLeg

Coord = tuple[int, int]
BFS_DEBUG = os.environ.get("SHELOB_BFS_DEBUG") == "1"


#legs that merge in the same basis as the hub (X-to-X / Z-to-Z)
def same_basis_leg_qubits(spider: Spider, central_leg: SpiderLeg) -> frozenset[int]:
    """Leg qubits whose merge basis MATCHES the hub leg's (X-to-X / Z-to-Z).

    A Hadamard wall on the leg's pipe (``SpiderLeg.hadamard``) flips the ancilla's
    second contact, so a Z-hub / Z-target wall leg is a CZ-type (two-step) merge:
    same-basis means ``(leg basis == hub basis) XOR hadamard``.  The hub leg never
    carries the flag (asserted).  Every leg the router sees is cross-class, so this
    is empty in a real route; ``leg_mechanism`` and ``two_step_promotions`` refuse
    a non-empty answer.
    """
    if getattr(central_leg, "hadamard", False):
        raise ValueError(
            f"{spider.name}: hub leg q{central_leg.qubit} carries a Hadamard wall; "
            f"the emitter tags non-centre legs only"
        )
    hub_basis = leg_basis(central_leg)
    return frozenset(
        leg.qubit
        for leg in spider.legs
        if leg.qubit != central_leg.qubit
        and ((leg_basis(leg) == hub_basis) != bool(getattr(leg, "hadamard", False)))
    )


def direct_leg_qubits(spider: Spider) -> frozenset[int]:
    """Legs marked ``direct`` (``SpiderLeg.direct``): the ``--cut-lives`` rejoin, the
    one fusion-class leg the router realises -- a one-step same-basis merge."""
    return frozenset(leg.qubit for leg in spider.legs if getattr(leg, "direct", False))


def unadmitted_fusion_qubits(spider: Spider, central_leg: SpiderLeg) -> frozenset[int]:
    """Fusion-class legs that are not an admitted ``direct`` rejoin leg (must be empty).
    A ``direct`` leg must itself be fusion-class, or the IR mislabelled it."""
    fusion = same_basis_leg_qubits(spider, central_leg)
    direct = direct_leg_qubits(spider)
    if direct - fusion:
        raise ValueError(
            f"{spider.name}: leg(s) q{sorted(direct - fusion)} are marked direct but are "
            f"cross-class against hub q{central_leg.qubit}"
        )
    if len(direct) > 1:
        raise ValueError(f"{spider.name}: {len(direct)} direct legs; one region yields one bit")
    return fusion - direct


def two_step_promotions(spider: Spider, central_leg: SpiderLeg) -> frozenset[int]:
    """The two-step leg qubits the growth decides for ``spider``: every on-chip
    non-hub leg (each is a cross-class ``horsman`` leg).

    The one place the growth-time rule lives (``grow_spider_region`` reads it).
    Fails loud on a fusion-class leg, as ``leg_mechanism.leg_mechanisms`` does.
    Callers apply it only when the routing centre IS the hub (``legs[0]``, on the chip).
    """
    fusion = unadmitted_fusion_qubits(spider, central_leg)
    if fusion:
        raise ValueError(
            f"{spider.name}: fusion-class leg(s) on q{sorted(fusion)} (leg basis == hub basis "
            f"XOR wall); a graph-like front end never emits one, and the router realises "
            f"every leg as a horsman two-step merge"
        )
    # a ``direct`` rejoin leg is one-step: attached at t through its own port
    return frozenset(leg.qubit for leg in spider.legs[1:]) - direct_leg_qubits(spider)


def wall_leg_qubits(spider: Spider) -> frozenset[int]:
    """Qubits of the legs whose pipe carries a Hadamard wall (``SpiderLeg.hadamard``)."""
    return frozenset(leg.qubit for leg in spider.legs if getattr(leg, "hadamard", False))

#gets the legs that are not connected to the spider
def _pending_legs(
    spider: Spider,
    connected: set[int],
    skip_qubits: frozenset[int],
) -> list[SpiderLeg]:
    return [
        leg
        for leg in spider.legs
        if leg.qubit not in connected
        and leg.qubit not in skip_qubits
    ]


def chip_edge_goal_cells(chip: ChipGrid, blocked: set[Coord] | frozenset[Coord]) -> set[Coord]:
    """Open ancilla cells on the chip perimeter that BFS may terminate on.

    With a routing region, "the perimeter" is the REGION's outer ring, not the grid's:
    grid-ring cells outside the region are blocked, so they would all be filtered out.
    The region ring is the boundary a phase measurement reaches for magic-state
    interaction.
    """
    blocked_set = set(blocked)
    rows, cols = chip.rows, chip.cols
    if chip.region is not None:
        perimeter = sorted(chip.region.perimeter())
    else:
        perimeter = (
            [(0, c) for c in range(cols)]
            + [(rows - 1, c) for c in range(cols)]
            + [(r, 0) for r in range(rows)]
            + [(r, cols - 1) for r in range(rows)]
        )
    goals: set[Coord] = set()
    for coord in perimeter:
        if coord in blocked_set:
            continue
        if chip[coord].meta.get("qubit_id") is not None:
            continue
        goals.add(coord)
    return goals


def bfs_dedicated_path(start: Coord, goals: set[Coord] | frozenset[Coord], rows: int, cols: int, blocked: set[Coord] | frozenset[Coord], *, forbidden_transit: set[Coord] | frozenset[Coord] = frozenset(), region: RoutingRegion | None = None) -> list[Coord] | None:
    """Shortest path using only dedicated patches; never crosses another qubit's merge patch.

    ``region`` is the hard routing boundary (``None`` = none), tested with the grid
    bounds because it IS a bounds test.  It must not be expressed as
    ``forbidden_transit``: goals are exempt from that set, so the boundary would leak
    through every goal cell.
    """
    goals_set = set(goals)
    if start in goals_set:
        return [start]
    blocked_set = set(blocked)
    transit_block = set(forbidden_transit)
    prev: dict[Coord, Coord | None] = {start: None}
    queue: deque[Coord] = deque([start])
    while queue:
        cur = queue.popleft()
        r, c = cur
        for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nb[0] < rows and 0 <= nb[1] < cols):
                continue
            if region is not None and not region.contains(nb):
                continue
            if nb in blocked_set or nb in prev:
                continue
            if nb in transit_block and nb not in goals_set:
                continue
            prev[nb] = cur
            if nb in goals_set:
                path: list[Coord] = []
                walk: Coord | None = nb
                while walk is not None:
                    path.append(walk)
                    walk = prev[walk]
                path.reverse()
                return path
            queue.append(nb)
    return None

#--group-cross-legs: one concluding-merge TREE for a group of cross-basis legs
_TREE_STEP: dict[str, tuple[int, int]] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}


def _four(c: Coord) -> tuple[Coord, Coord, Coord, Coord]:
    r, cc = c
    return ((r - 1, cc), (r + 1, cc), (r, cc - 1), (r, cc + 1))


def route_cross_tree(
    kept: Coord,
    exits: set[str] | frozenset[str],
    targets: list[tuple[int, Coord, list[Coord]]],
    rows: int,
    cols: int,
    blocked: set[Coord] | frozenset[Coord],
    *,
    region: RoutingRegion | None = None,
) -> tuple[str, list[Coord], dict[int, Coord]] | None:
    """One corridor TREE from ``kept`` to every target of a cross-basis group, or None.

    ``targets`` = ``[(qubit, patch cell, merge-port candidates)]``.  The tree is ONE
    region measuring X_K (x) X_T1 ... (x) X_Tk (Litinski's multi-patch product; verified
    at the physical-qubit level by ``tests/test_group_concluding_merge_lattice.py``), and its
    shape stays inside what that test covers:

    * THIN: a branch touches the tree only where it attaches (no cycle, so no hole);
    * ONE contact per patch: each target only at its own recorded port (a tree cell
      against another face of a target is a CLOSED seam); the kept cell is region
      material with no port record, so NO tree cell but the root may touch it;
    * every target is reached through a corridor cell (no length-0 contact).

    Targets are joined nearest-first (Manhattan from the kept cell, qubit tiebreak);
    the root branch is the shortest over the exit faces, each later branch the shortest
    path from any tree cell.  Returns ``(exit face, tree cells in join order,
    {qubit: port})``."""
    group_cells = {kept} | {cell for _q, cell, _p in targets}
    hard = set(blocked) | group_cells

    def inside(c: Coord) -> bool:
        return 0 <= c[0] < rows and 0 <= c[1] < cols and (region is None or region.contains(c))

    order = sorted(targets, key=lambda t: (abs(t[1][0] - kept[0]) + abs(t[1][1] - kept[1]), t[0]))
    # a target's goals only SHRINK as the tree takes cells, so one with no open port now
    # has none later: refuse before growing anything
    if any(not any(inside(p) and p not in hard for p in port_cands) for _q, _cell, port_cands in order):
        return None
    tree: list[Coord] = []
    tree_set: set[Coord] = set()
    ports: dict[int, Coord] = {}
    exit_face: str | None = None
    for q, cell, port_cands in order:
        goals = {p for p in port_cands if inside(p) and p not in hard and p not in tree_set}
        if not goals:
            return None
        if not tree:
            best: tuple[int, str, list[Coord]] | None = None
            for face in sorted(exits):
                dr, dc = _TREE_STEP[face]
                root = (kept[0] + dr, kept[1] + dc)
                if not inside(root) or root in hard:
                    continue
                path = _branch_bfs([root], goals, inside, hard, tree_set, group_cells, cell, root_kept=kept, kept_cell=kept)
                if path is not None and (best is None or len(path) < best[0]):
                    best = (len(path), face, path)
            if best is None:
                return None
            _n, exit_face, path = best
        else:
            path = _branch_bfs(sorted(tree_set), goals, inside, hard, tree_set, group_cells, cell, root_kept=None, kept_cell=kept)
            if path is None:
                return None
        for c in path:
            if c in tree_set:
                raise AssertionError(f"route_cross_tree: branch revisits tree cell {c}")
            tree.append(c)
            tree_set.add(c)
        ports[q] = path[-1]
    if exit_face is None:
        return None
    return exit_face, tree, ports


def _branch_bfs(sources, goals, inside, hard, tree_set, group_cells, own_target, *, root_kept, kept_cell):
    """Shortest branch for one target.

    Root branch (``root_kept`` = the kept cell): ``sources`` is the one root cell, which
    is PART of the returned path and may touch only the kept cell (plus its own target
    if it is itself the port).  Later branch: ``sources`` are tree cells, NOT returned;
    the first new cell touches exactly one tree cell (its parent).  Every other path
    cell touches no tree cell and no group patch, except the port touching its target."""

    def touch_ok(c: Coord, is_root: bool, is_goal: bool) -> bool:
        # A target's contact is its recorded PORT, so any other adjacency to a target is
        # a closed seam.  The kept cell has no port record: it is
        # region MATERIAL, merged with every tree cell it touches -- so only the root
        # (across its exit face) may touch it, or it would be contacted twice.
        return is_root or kept_cell not in _four(c)

    if root_kept is not None:
        root = sources[0]
        if root in goals:
            return [root] if touch_ok(root, True, True) else None
        if not touch_ok(root, True, False):
            return None
    source_set = set(sources)
    prev: dict[Coord, Coord | None] = {s: None for s in sources}
    queue: deque[Coord] = deque(sources)
    while queue:
        cur = queue.popleft()
        for nb in _four(cur):
            if nb in prev or not inside(nb) or nb in hard or nb in tree_set:
                continue
            tree_nbrs = [n for n in _four(nb) if n in tree_set]
            if root_kept is None and cur in source_set:
                if tree_nbrs != [cur]:
                    continue
            elif tree_nbrs:
                continue
            is_goal = nb in goals
            if not touch_ok(nb, False, is_goal):
                continue
            prev[nb] = cur
            if is_goal:
                path = [nb]
                walk = cur
                while walk is not None and (root_kept is not None or walk not in source_set):
                    path.append(walk)
                    walk = prev[walk]
                path.reverse()
                return path
            queue.append(nb)
    return None


class _CrossTreeScreen:
    """Which kept-cell candidates of ONE group can still grow a tree -- decided once for
    all of them (``--group-cross-legs``, ``_assign_kept_cells.serve_group``).

    Every candidate ``c`` runs :func:`route_cross_tree` against ``blocked | {c}``, with
    the ports ``leg_ports`` leaves under that, so both are SUBSETS of what this screen
    sees (``blocked`` alone, ``targets``' ports under ``blocked``).  Every tree cell and
    every port lies in the 4-connected component of the tree's root in the grid the
    search may use, and that grid is a subgraph of this one (the same inside test, with
    ``blocked`` and the target cells closed).  A root whose component here holds no open
    port of some target therefore cannot start a tree, and a candidate with no other root
    is a search that must return ``None``.  Skipping it cannot change which candidate
    wins or its tree.  Components are flooded WHOLE (a partial flood would give a later
    root a wrong verdict), lazily from the roots asked about, and shared by every
    candidate."""

    def __init__(
        self,
        targets: list[tuple[int, Coord, list[Coord]]],
        rows: int,
        cols: int,
        blocked: set[Coord] | frozenset[Coord],
        *,
        region: RoutingRegion | None = None,
    ) -> None:
        self.rows, self.cols, self.region = rows, cols, region
        self.closed = set(blocked) | {cell for _q, cell, _p in targets}
        self.port_owner: dict[Coord, set[int]] = {}
        for i, (_q, _cell, ports) in enumerate(targets):
            for p in ports:
                if self._open(p):
                    self.port_owner.setdefault(p, set()).add(i)
        self.n_targets = len(targets)
        self.comp_of: dict[Coord, int] = {}
        self.reaches_all: list[bool] = []

    def _open(self, c: Coord) -> bool:
        return (
            0 <= c[0] < self.rows and 0 <= c[1] < self.cols and c not in self.closed
            and (self.region is None or self.region.contains(c))
        )

    def _flood(self, start: Coord) -> int:
        label = len(self.reaches_all)
        covered: set[int] = set()
        self.comp_of[start] = label
        queue: deque[Coord] = deque([start])
        while queue:
            cur = queue.popleft()
            owners = self.port_owner.get(cur)
            if owners:
                covered |= owners
            for nb in _four(cur):
                if nb not in self.comp_of and self._open(nb):
                    self.comp_of[nb] = label
                    queue.append(nb)
        self.reaches_all.append(len(covered) == self.n_targets)
        return label

    def may_reach(self, kept: Coord, exits: set[str] | frozenset[str]) -> bool:
        """False only when ``route_cross_tree`` from ``kept`` through ``exits`` must fail."""
        for face in exits:
            dr, dc = _TREE_STEP[face]
            root = (kept[0] + dr, kept[1] + dc)
            if not self._open(root):
                continue  # route_cross_tree refuses this root too (outside, or in ``hard``)
            label = self.comp_of.get(root)
            if label is None:
                label = self._flood(root)
            if self.reaches_all[label]:
                return True
        return False


#finds the shortest path between two cells in the region
#allowing the frontier cell or the final cell to not be the goal
def bfs_partial_path(starts: set[Coord] | frozenset[Coord], goals: set[Coord] | frozenset[Coord], rows: int, cols: int, blocked: set[Coord] | frozenset[Coord], *, region: RoutingRegion | None = None) -> tuple[list[Coord] | None, bool]:
    """Grow a route from any ``starts`` cell toward ``goals``, going *as far as
    possible* when a goal cannot be reached this call.

    Returns ``(path, reached)``:
    * ``reached=True``  — ``path`` ends on a goal (a full connection).
    * ``reached=False`` — ``path`` ends on the reachable cell whose Manhattan
      distance to the nearest goal is smallest (the walking frontier).
    * ``(None, False)`` — no cell beyond ``starts`` is reachable (no progress).

    Multi-source BFS so a walk may launch from any cell of the spider region.
    ``starts`` cells are never returned as a frontier on their own (a frontier
    must be new ground), but a start that already sits on a goal counts as reached.
    """
    starts_set = set(starts)
    goals_set = set(goals)
    if not starts_set or not goals_set:
        return None, False
    blocked_set = set(blocked)

    prev: dict[Coord, Coord | None] = {}
    queue: deque[Coord] = deque()
    for s in starts_set:
        if s in blocked_set:
            continue
        # A seed outside the region would make the whole walk illegal from its first
        # cell, and the frontier it produced would be persisted by the caller.
        if region is not None and not region.contains(s):
            continue
        prev[s] = None
        queue.append(s)
    if not queue:
        return None, False

    reached_goal: Coord | None = None
    while queue:
        cur = queue.popleft()
        if cur in goals_set:
            reached_goal = cur
            break
        r, c = cur
        for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nb[0] < rows and 0 <= nb[1] < cols):
                continue
            if region is not None and not region.contains(nb):
                continue
            if nb in blocked_set or nb in prev:
                continue
            prev[nb] = cur
            queue.append(nb)

    def _dist(cell: Coord) -> int:
        return min(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) for g in goals_set)

    if reached_goal is not None:
        target: Coord = reached_goal
    else:
        frontier = [c for c in prev if c not in starts_set]
        if not frontier:
            return None, False
        target = min(frontier, key=lambda c: (_dist(c), c))

    path: list[Coord] = []
    walk: Coord | None = target
    while walk is not None:
        path.append(walk)
        walk = prev[walk]
    path.reverse()
    if len(path) <= 1 and reached_goal is None:
        return None, False
    return path, reached_goal is not None


def _merge_path_into_region(path: list[Coord], region_set: set[Coord], added: list[Coord]) -> None:
    for node in path:
        if node not in region_set:
            region_set.add(node)
            added.append(node)


def _chip_leg_qubits(spider: "Spider", skip_qubits: frozenset[int]) -> set[int]:
    return {
        leg.qubit
        for leg in spider.legs
        if leg.qubit not in skip_qubits
    }


# --- one-step leg attachment (--kinked-legs: a kinked leg IS a one-step leg) -------

def _debug(message: str) -> None:
    if BFS_DEBUG:
        print(message)


def _register_hub_origin_path(hub_origin_cells: set[Coord], path: list[Coord], *, central_port: Coord, target_port: Coord) -> None:
    """Mark the central merge port and every in-path cell originating from the hub."""
    hub_origin_cells.add(central_port)
    for cell in path:
        if cell != target_port:
            hub_origin_cells.add(cell)


def _hub_axis_neighbor_in(cell: Coord, region: set[Coord] | frozenset[Coord], hub_side_axis: str) -> bool:
    """True if ``cell`` touches ``region`` on the hub compass axis (``ew`` / ``ns``)."""
    return any(
        step_axis(cell, nb) == hub_side_axis and nb in region
        for nb in grid_neighbors(cell)
    )


def _inward_branch_cells(port: Coord, branch: list[Coord]) -> list[Coord]:
    """Cells on ``branch`` from the target merge port back toward the hub."""
    if not branch or port not in branch:
        return []
    if branch[0] == port:
        return branch[1:]
    if branch[-1] == port:
        return list(reversed(branch[:-1]))
    idx = branch.index(port)
    return list(reversed(branch[:idx]))


def _expand_concluding_block(port: Coord, branch: list[Coord], *, hub_side_axis: str, target_side_axis: str | None = None, region_before: set[Coord] | frozenset[Coord] = frozenset(), hub_origin_cells: set[Coord] | frozenset[Coord] = frozenset(), hadamard: bool = False) -> set[Coord]:
    """Build the concluding patch for one target leg.

    The target merge port is always concluding.  Walk the routed branch back
    toward the hub and include only *spoke* cells (steps perpendicular to the
    hub compass axis).  Stop before the first hub-axis trunk cell, before any
    cell already in corridor, and before any cell that touches existing corridor
    on the hub axis.  Hub-origin trunk cells are never concluding.  If the
    target edge uses the same compass axis as the hub edge (X-to-X or Z-to-Z),
    the target merge port alone is the concluding patch -- unless the leg's pipe
    carries a Hadamard wall (``hadamard``), which flips the ancilla's second
    contact and makes the merge cross-type after all (``same_basis_leg_qubits``).
    """
    region_existing = set(region_before)
    hub_origin = set(hub_origin_cells)
    blocked = region_existing | hub_origin

    result: set[Coord] = set()
    if port not in blocked:
        result.add(port)
    if (target_side_axis == hub_side_axis) != bool(hadamard):
        return result

    prior = port
    for cell in _inward_branch_cells(port, branch):
        if cell in blocked:
            break
        step = step_axis(prior, cell)
        if step == hub_side_axis:
            break
        if _hub_axis_neighbor_in(cell, region_existing, hub_side_axis):
            break
        result.add(cell)
        prior = cell

    if port not in blocked:
        result.add(port)
    return result


def _concluding_corridor_attachment_ok(expanded: set[Coord], region_before: set[Coord] | frozenset[Coord], hub_side_axis: str) -> bool:
    """True unless the patch meets existing corridor only on the spoke axis.

    For a ``meas_Z`` hub (``ew``), a concluding cap must not attach to corridor
    across an ``ns`` face only — it must touch existing corridor on the hub
    compass axis, or not touch it yet (the branch will continue on ``ew``).
    """
    region = set(region_before)
    spoke_axis = "ns" if hub_side_axis == "ew" else "ew"
    touches_hub = False
    touches_spoke = False
    for cell in expanded:
        for nb in grid_neighbors(cell):
            if nb not in region:
                continue
            axis = step_axis(cell, nb)
            if axis == hub_side_axis:
                touches_hub = True
            elif axis == spoke_axis:
                touches_spoke = True
    return not (touches_spoke and not touches_hub)


def _region_neighbors(region_set: set[Coord] | frozenset[Coord], coord: Coord) -> set[Coord]:
    """Four-connected ancilla neighbors of ``coord`` that lie in ``region_set``."""
    r, c = coord
    return {
        nb
        for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        if nb in region_set
    }


def _region_shortest_path(region_set: set[Coord] | frozenset[Coord], start: Coord, goal: Coord) -> list[Coord] | None:
    """Shortest path through ``region_set`` only (4-connected)."""
    if start == goal:
        return [start]
    prev: dict[Coord, Coord | None] = {start: None}
    queue: deque[Coord] = deque([start])
    while queue:
        cur = queue.popleft()
        for nb in _region_neighbors(region_set, cur):
            if nb in prev:
                continue
            prev[nb] = cur
            if nb == goal:
                path: list[Coord] = []
                walk: Coord | None = nb
                while walk is not None:
                    path.append(walk)
                    walk = prev[walk]
                path.reverse()
                return path
            queue.append(nb)
    return None


def _on_critical_corridor(coord: Coord, region_set: set[Coord] | frozenset[Coord], leg_merge_ports: dict[int, Coord], leg_qubit: int) -> bool:
    """True if ``coord`` is interior to an existing corridor between two other legs.

    Such a cell is trunk transit — it cannot be claimed as this leg's dedicated
    merge/concluding port.
    """
    others = [(q, p) for q, p in leg_merge_ports.items() if q != leg_qubit]
    for i, (qa, pa) in enumerate(others):
        for qb, pb in others[i + 1 :]:
            path = _region_shortest_path(region_set, pa, pb)
            if path is None:
                continue
            if coord in path[1:-1]:
                return True
    return False


def _can_claim_port_in_region(chip: ChipGrid, leg: SpiderLeg, port: Coord, region_set: set[Coord] | frozenset[Coord], leg_merge_ports: dict[int, Coord]) -> bool:
    """Whether ``port`` may serve as this leg's dedicated merge port when already in-region."""
    owner = inferred_patch_owner(chip[port])
    if owner is not None and owner[0] != "pathing":
        return False
    if any(p == port for q, p in leg_merge_ports.items() if q != leg.qubit):
        return False
    if _on_critical_corridor(port, region_set, leg_merge_ports, leg.qubit):
        return False
    return len(_region_neighbors(region_set, port)) <= 1


def _grow_goals(
    region_set: set[Coord] | frozenset[Coord],
    merge_ports: dict[int, set[Coord]],
    leg_qubit: int,
    central_leg: "SpiderLeg",
    leg_concluding_blocks: dict[int, set[Coord]] | None = None,
    *,
    connected: set[int] | frozenset[int] | None = None,
) -> set[Coord]:
    """Cells in the existing region where a new leg's branch may attach.

    Prefer **junction** cells (degree >= 2 in the region graph) so a branch lands on
    the trunk, not on another target's dedicated merge port.  The central leg's
    merge port is also allowed as a hub attachment.  Merge ports for legs already
    in ``connected`` remain valid trunk goals (e.g. hub-bootstrap data anchor).
    Unconnected legs' merge ports and concluding blocks are never goals.
    """
    central_q = central_leg.qubit
    attached = set(connected or ())
    peripheral_ports: set[Coord] = set()
    for qid, ports in merge_ports.items():
        if qid != leg_qubit and qid != central_q and qid not in attached:
            peripheral_ports |= ports
    for qid, cells in (leg_concluding_blocks or {}).items():
        if qid != leg_qubit and qid != central_q and qid not in attached:
            peripheral_ports |= cells
    candidates = set(region_set) - peripheral_ports
    junctions = {c for c in candidates if len(_region_neighbors(region_set, c)) >= 2}
    hub = merge_ports.get(central_q, set()) & set(region_set)
    goals = junctions | hub
    if goals:
        return goals
    return candidates


def _tracked_merge_ports(leg_merge_ports: dict[int, Coord], leg_concluding_blocks: dict[int, set[Coord]] | None = None) -> dict[int, set[Coord]]:
    """Merge-port and expanded concluding sets for intra-spider blocking."""
    out: dict[int, set[Coord]] = {qid: {coord} for qid, coord in leg_merge_ports.items()}
    for qid, cells in (leg_concluding_blocks or {}).items():
        out.setdefault(qid, set()).update(cells)
    return out


def _find_valid_dedicated_path(start: Coord, goals: set[Coord] | frozenset[Coord], *, rows: int, cols: int, route_blocked: set[Coord] | frozenset[Coord], merge_ports: dict[int, set[Coord]], forbidden_transit: set[Coord] | frozenset[Coord], path_for_qubit: int, hub_side_axis: str | None, central_leg: SpiderLeg | None, target_leg: SpiderLeg | None, region_before: set[Coord] | frozenset[Coord], target_port_end: str, target_side_axis: str | None = None, hub_origin_cells: set[Coord] | frozenset[Coord] = frozenset(), region: RoutingRegion | None = None) -> tuple[list[Coord] | None, set[Coord]]:
    """Shortest dedicated path whose expanded concluding block does not steal corridor."""
    goals_set = set(goals)
    is_target = central_leg is not None and target_leg is not None and target_leg.qubit != central_leg.qubit
    blocked_attempts: set[Coord] = set()
    max_attempts = rows * cols

    for _ in range(max_attempts):
        cand = bfs_dedicated_path(start, goals_set, rows, cols, route_blocked, forbidden_transit=set(forbidden_transit) | blocked_attempts, region=region)
        if cand is None:
            return None, set()
        goal = cand[-1] if target_port_end == "start" else cand[0]
        if not _path_respects_merge_ports(cand, merge_ports, path_for_qubit=path_for_qubit, start=start, goal=goal):
            blocked_attempts |= set(cand)
            continue
        port = cand[-1] if target_port_end == "end" else cand[0]
        trial_hub_origin = set(hub_origin_cells)
        if is_target and target_port_end == "end" and central_leg is not None:
            _register_hub_origin_path(trial_hub_origin, cand, central_port=cand[0], target_port=port)
        if not is_target or hub_side_axis is None:
            return cand, {port}
        expanded = _expand_concluding_block(port, cand, hub_side_axis=hub_side_axis, target_side_axis=target_side_axis, region_before=region_before, hub_origin_cells=trial_hub_origin, hadamard=bool(getattr(target_leg, "hadamard", False)))
        if expanded & set(route_blocked):
            blocked_attempts |= set(cand)
            continue
        if (expanded - {port}) & set(region_before):
            blocked_attempts |= set(cand)
            continue
        if not _concluding_corridor_attachment_ok(expanded, region_before, hub_side_axis):
            blocked_attempts |= set(cand)
            continue
        return cand, expanded
    return None, set()


def _forbidden_merge_ports_on_path(merge_ports: dict[int, set[Coord]], *, path_for_qubit: int, start: Coord, goals: set[Coord] | frozenset[Coord], allow_qubits: set[int] | None = None) -> set[Coord]:
    """
    Merge-patch cells that must not appear on another qubit's corridor.

    The start and goal merge patches are allowed as endpoints only; every other
    qubit's merge patch, and alternate ports on the same qubit, are forbidden transit.
    """
    goals_set = set(goals)
    allow = allow_qubits or {path_for_qubit}
    forbidden: set[Coord] = set()
    for qid, ports in merge_ports.items():
        if qid not in allow:
            forbidden |= ports
    for p in merge_ports.get(path_for_qubit, ()):
        if p != start and p not in goals_set:
            forbidden.add(p)
    for qid in allow:
        if qid == path_for_qubit:
            continue
        forbidden |= merge_ports.get(qid, set())
    return forbidden


def _path_respects_merge_ports(path: list[Coord], merge_ports: dict[int, set[Coord]], *, path_for_qubit: int, start: Coord, goal: Coord | None) -> bool:
    """True if no interior step uses another qubit's merge patch."""
    if len(path) <= 1:
        return True
    goal_coord = goal if goal is not None else path[-1]
    for coord in path[1:-1]:
        if coord in merge_ports.get(path_for_qubit, ()) and coord not in (start, goal_coord):
            return False
        for qid, ports in merge_ports.items():
            if qid != path_for_qubit and coord in ports:
                return False
    return True


def _cap_blocks_leg(
    chip: ChipGrid,
    leg: "SpiderLeg",
    cap_cells: set[Coord] | frozenset[Coord],
    *,
    qmap: dict[int, Coord],
    route_blocked: set[Coord] | frozenset[Coord],
    region_set: set[Coord] | frozenset[Coord],
    rows: int,
    cols: int,
) -> bool:
    """True when THIS cap is what stands between ``leg`` and the region.

    Test: if the cap's cells were free, could the leg reach the region at all?
    If it still cannot (its meas-side ports are gone, or other spiders block the
    way), widening around this cap is pointless -- and every attempt claims
    cells.  Cheap to check and it removes the guesswork the old code did by
    widening around its own caps whatever the real obstruction was.
    """
    cap = set(cap_cells)
    ports = set(leg_ports(chip, qmap[leg.qubit], leg.meas, set(route_blocked) - cap))
    if not ports:
        return False                      # no port even with the cap gone
    if ports & set(region_set):
        return False                      # already touching: nothing to bypass
    relaxed = (set(route_blocked) - cap) | set()
    path, _ = bfs_partial_path(ports, set(region_set), rows, cols, relaxed, region=chip.region)
    if path is None:
        return False                      # unreachable for reasons other than us
    strict, _ = bfs_partial_path(ports, set(region_set), rows, cols, set(route_blocked), region=chip.region)
    return strict is None                 # reachable only once the cap is gone


def _expand_region_around_concluding(
    region_set: set[Coord],
    added: list[Coord],
    block: set[Coord],
    route_blocked: set[Coord] | frozenset[Coord],
    *,
    rows: int,
    cols: int,
) -> bool:
    """Widen the corridor one cell around a concluding cap so legs can bypass it."""
    candidates: list[Coord] = []
    seen: set[Coord] = set()
    for cell in block:
        for nb in grid_neighbors(cell):
            r, c = nb
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            if nb in region_set or nb in block or nb in route_blocked or nb in seen:
                continue
            if not any(n in region_set for n in grid_neighbors(nb)):
                continue
            seen.add(nb)
            candidates.append(nb)
    if not candidates:
        return False
    for cell in candidates:
        region_set.add(cell)
        added.append(cell)
    return True


def _try_attach_leg_branch(
    chip: ChipGrid,
    spider: "Spider",
    leg: "SpiderLeg",
    *,
    qmap: dict[int, Coord],
    rows: int,
    cols: int,
    region_set: set[Coord],
    added: list[Coord],
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]],
    hub_origin_cells: set[Coord],
    central_leg: "SpiderLeg",
    hub_side_axis: str | None,
    route_blocked: set[Coord] | frozenset[Coord],
    connected: set[int] | frozenset[int],
    quiet: bool = False,
) -> list[Coord] | None:
    """Find a dedicated branch for ``leg``, widening the corridor around caps first."""
    max_bypass_rounds = rows + cols
    logged_bypass_attempt = False
    pending_rollback: tuple[set[Coord], int] | None = None
    goals: set[Coord] = set()

    for _ in range(max_bypass_rounds):
        merge_ports = _tracked_merge_ports(leg_merge_ports, leg_concluding_blocks)
        ports = leg_ports(chip, qmap[leg.qubit], leg.meas, route_blocked)
        goals = _grow_goals(
            region_set, merge_ports, leg.qubit, central_leg, leg_concluding_blocks,
            connected=connected,
        )
        if not goals:
            if not quiet:
                _debug(
                    f"{spider.name}: q{leg.qubit} has no corridor attachment goals "
                    f"(region size {len(region_set)})"
                )
            break
        branch: list[Coord] | None = None
        region_before = set(region_set)
        target_side_axis = meas_side_axis(chip, qmap[leg.qubit], leg.meas)
        for p in ports:
            if p in region_set:
                if _can_claim_port_in_region(chip, leg, p, region_set, leg_merge_ports):
                    expanded = {p}
                    if leg.qubit != central_leg.qubit and hub_side_axis is not None:
                        expanded = _expand_concluding_block(
                            p,
                            [p],
                            hub_side_axis=hub_side_axis,
                            target_side_axis=target_side_axis,
                            region_before=region_before,
                            hub_origin_cells=hub_origin_cells,
                            hadamard=bool(getattr(leg, "hadamard", False)),
                        )
                    if expanded & set(route_blocked):
                        continue
                    if not ((expanded - {p}) & region_before) and _concluding_corridor_attachment_ok(
                        expanded, region_before, hub_side_axis
                    ):
                        branch = [p]
                        break
                continue
            forbidden = _forbidden_merge_ports_on_path(
                merge_ports, path_for_qubit=leg.qubit, start=p, goals=goals
            )
            cand, _ = _find_valid_dedicated_path(
                p,
                goals,
                rows=rows,
                cols=cols,
                route_blocked=route_blocked,
                merge_ports=merge_ports,
                forbidden_transit=forbidden,
                path_for_qubit=leg.qubit,
                hub_side_axis=hub_side_axis,
                central_leg=central_leg,
                target_leg=leg,
                region_before=region_before,
                target_port_end="start",
                target_side_axis=target_side_axis,
                hub_origin_cells=hub_origin_cells, region=chip.region)
            if cand is None:
                continue
            if branch is None or len(cand) < len(branch):
                branch = cand
        if branch is not None:
            return branch
        expanded = False
        # Widening only helps if one of OUR OWN planned concluding caps is what
        # actually stands between this leg and the region. Diagnose first: a leg
        # whose meas-side ports are taken by other spiders (or which has none) can
        # never be rescued by widening around our caps, and every attempt claims
        # cells (see the rollback below).
        blocking_caps = {
            qid: cells
            for qid, cells in leg_concluding_blocks.items()
            if qid != leg.qubit and _cap_blocks_leg(chip, leg, cells, qmap=qmap,
                                                    route_blocked=route_blocked,
                                                    region_set=region_set,
                                                    rows=rows, cols=cols)
        }
        if not blocking_caps:
            if not quiet and any(qid != leg.qubit for qid in leg_concluding_blocks):
                _debug(
                    f"{spider.name}: q{leg.qubit} is not blocked by our concluding "
                    f"patch(es); no widening attempted"
                )
            break
        if not quiet and not logged_bypass_attempt:
            blockers = ", ".join(f"q{qid}" for qid in sorted(blocking_caps))
            _debug(
                f"{spider.name}: trying alternate route around concluding patch(s) "
                f"({blockers}) while attaching q{leg.qubit}"
            )
            logged_bypass_attempt = True
        # snapshot so a failed bypass leaves no claimed cells behind
        region_before_widen = set(region_set)
        added_len_before_widen = len(added)
        for qid, cells in blocking_caps.items():
            if _expand_region_around_concluding(
                region_set,
                added,
                set(cells),
                route_blocked,
                rows=rows,
                cols=cols,
            ):
                if not quiet:
                    _debug(
                        f"{spider.name}: widening corridor to bypass concluding "
                        f"patch on q{qid} while attaching q{leg.qubit}"
                    )
                expanded = True
        if not expanded:
            if not quiet and logged_bypass_attempt:
                _debug(
                    f"{spider.name}: concluding bypass exhausted for q{leg.qubit} "
                    f"(goals={sorted(goals)})"
                )
            break
        widened_cells = region_set - region_before_widen
        if widened_cells:
            pending_rollback = (region_before_widen, added_len_before_widen)
    if pending_rollback is not None:
        # This leg never routed: undo every speculative widening cell so it does
        # not stay claimed, block other routes, or count toward spacetime volume.
        region_before_widen, added_len_before_widen = pending_rollback
        dropped = region_set - region_before_widen
        region_set.clear()
        region_set.update(region_before_widen)
        del added[added_len_before_widen:]
        if not quiet and dropped:
            _debug(
                f"{spider.name}: rolled back {len(dropped)} speculative widening "
                f"cell(s) after the bypass failed for q{leg.qubit}"
            )
    if not quiet:
        ports = leg_ports(chip, qmap[leg.qubit], leg.meas, route_blocked)
        if not ports:
            _debug(f"{spider.name}: q{leg.qubit} has no meas-side port available")
        elif not any(
            qid != leg.qubit for qid in leg_concluding_blocks
        ):
            _debug(
                f"{spider.name}: q{leg.qubit} path blocked before any concluding "
                f"patches exist (goals={sorted(goals) if goals else 'none'})"
            )
    return None


def _extend_hub_origin_from_region(chip: ChipGrid, qmap: dict[int, Coord], central_leg: SpiderLeg, hub_origin_cells: set[Coord], region_set: set[Coord] | frozenset[Coord], central_port: Coord | None) -> None:
    """Keep hub-origin set in sync with cells touching the central meas-side port."""
    if central_port is not None:
        hub_origin_cells.add(central_port)
    side_key = f"{leg_basis(central_leg)}_side"
    hub_origin_cells |= side_neighbors(chip, qmap[central_leg.qubit], side_key) & set(region_set)


def _register_bootstrap_concluding_blocks(
    region_set: set[Coord],
    connected: set[int],
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]],
    *,
    central_leg: "SpiderLeg",
    hub_side_axis: str | None,
    hub_origin_cells: set[Coord],
    target_side_axes: dict[int, str] | None = None,
    route_blocked: set[Coord] | frozenset[Coord] = frozenset(),
    wall_qubits: frozenset[int] = frozenset(),
) -> None:
    """After hub-corridor bootstrap, mark the data-anchor spoke as concluding."""
    if hub_side_axis is None:
        return
    hub_port = leg_merge_ports.get(central_leg.qubit)
    if hub_port is None:
        return
    for qid in connected:
        if qid == central_leg.qubit or qid in leg_concluding_blocks:
            continue
        data_port = leg_merge_ports.get(qid)
        if data_port is None:
            continue
        branch = _region_shortest_path(region_set, hub_port, data_port)
        if branch is None:
            continue
        expanded = _expand_concluding_block(
            data_port,
            branch,
            hub_side_axis=hub_side_axis,
            target_side_axis=(target_side_axes or {}).get(qid),
            region_before=set(),
            hub_origin_cells=hub_origin_cells,
            hadamard=qid in wall_qubits,
        )
        if expanded & set(route_blocked):
            continue
        leg_concluding_blocks[qid] = expanded


def _leg_blocked_by_own_corridor(
    chip: ChipGrid,
    spider: "Spider",
    leg: "SpiderLeg",
    *,
    qmap: dict[int, Coord],
    rows: int,
    cols: int,
    region_set: set[Coord],
    added: list[Coord],
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]],
    hub_origin_cells: set[Coord],
    central_leg: "SpiderLeg",
    hub_side_axis: str | None,
    route_blocked: set[Coord] | frozenset[Coord],
    reserved: set[Coord] | frozenset[Coord],
    connected: set[int] | frozenset[int],
) -> bool:
    """True when this leg would attach if not for this spider's corridor/concluding cells."""
    if not leg_concluding_blocks and not (region_set & set(reserved)):
        return False
    if leg_concluding_blocks:
        trial = _try_attach_leg_branch(
            chip,
            spider,
            leg,
            qmap=qmap,
            rows=rows,
            cols=cols,
            region_set=region_set,
            added=added,
            leg_merge_ports=leg_merge_ports,
            leg_concluding_blocks={},
            hub_origin_cells=hub_origin_cells,
            central_leg=central_leg,
            hub_side_axis=hub_side_axis,
            route_blocked=route_blocked,
            connected=connected,
            quiet=True,
        )
        if trial is not None:
            return True
    overlap = region_set & set(reserved)
    if overlap:
        blocked_strict = routing_blocked(
            chip,
            set(reserved),
            leg_concluding_blocks=leg_concluding_blocks,
        )
        ports_strict = leg_ports(chip, qmap[leg.qubit], leg.meas, blocked_strict)
        ports_open = leg_ports(chip, qmap[leg.qubit], leg.meas, route_blocked)
        if ports_open and not ports_strict:
            return True
    return False


def _grow_spider_region_attempt(
    chip: ChipGrid,
    spider: "Spider",
    *,
    reserved: set[Coord] | frozenset[Coord],
    seed_region: set[Coord],
    connected: set[int],
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]],
    central_leg: "SpiderLeg",
    skip_qubits: frozenset[int],
    two_step: frozenset[int] = frozenset(),
    tips: dict[Coord, str] | None = None,
    planner: "ConcludingMergePlanner | None" = None,
    concluding_plans: dict[int, "ConcludingPlan"] | None = None,
    group_cross_legs: bool = False,
) -> tuple[list[Coord], set[int], list[int], dict[int, Coord], dict[int, set[Coord]]]:
    qmap = qubit_cell_map(chip)

    region_set: set[Coord] = set(seed_region)
    connected = set(connected)
    leg_merge_ports = dict(leg_merge_ports)
    leg_concluding_blocks = {k: set(v) for k, v in leg_concluding_blocks.items()}
    added: list[Coord] = []
    failed: list[int] = []

    def _seed_block_exemptions() -> set[Coord]:
        allowed: set[Coord] = set()
        for coord in region_set:
            owner = inferred_patch_owner(chip[coord])
            if owner is None:
                allowed.add(coord)
            elif owner == ("pathing", spider.name):
                allowed.add(coord)
        return allowed

    def _route_blocked_for_grow() -> frozenset[Coord]:
        seed_exempt = _seed_block_exemptions()
        return frozenset(
            routing_blocked(
                chip,
                set(reserved) - seed_exempt,
                leg_concluding_blocks=leg_concluding_blocks,
            )
            - seed_exempt
        )

    pending = _pending_legs(spider, connected, skip_qubits)
    # the port fallback's dry run of the kept-cell search, reused when its inputs match
    dry_kept: tuple | None = None
    dry_inputs: tuple | None = None
    # A two-step leg gets NO corridor and NO port at t.  It
    # is served by a KEPT pass-through trunk cell chosen once the hub's port seeds the
    # region (``_assign_kept_cells``); its concluding merge is routed in a later timestep by
    # the router's ``ConcludingCorridor`` pass.
    two_step_pending = [leg for leg in pending if leg.qubit in two_step]
    hub_pending = [leg for leg in pending if leg.qubit not in two_step]
    # ``--kinked-legs``: the caller holds ONE cross-class leg out of ``two_step`` so it
    # attaches at t through its own port and corridor.  A ``direct`` rejoin leg is the
    # other non-hub one-step leg that reaches here.
    rows, cols = chip.rows, chip.cols
    hub_side_axis: str | None = None
    hub_origin_cells: set[Coord] = set()
    non_hub_one_step = [leg for leg in hub_pending if leg.qubit != central_leg.qubit]
    # a ``direct`` rejoin leg (``--cut-lives``) attaches here with or without
    # ``--kinked-legs``: it is one-step by construction, not a kink
    if any(not getattr(leg, "direct", False) for leg in non_hub_one_step) and not _kink.enabled():
        raise RuntimeError(
            f"{spider.name}: one-step leg(s) on q{[leg.qubit for leg in hub_pending]} "
            f"(hub q{central_leg.qubit}, region of {len(region_set)} cell(s)) would need the "
            f"retired one-step attachment; every non-hub leg must be a two-step leg and the "
            f"hub's port must seed an empty region"
        )
    if hub_pending and not non_hub_one_step and region_set:
        raise RuntimeError(
            f"{spider.name}: the hub's one-step leg on a region of {len(region_set)} cell(s); "
            f"every region cell must be the hub's port or a kept-cell trunk grown from it"
        )

    if non_hub_one_step:
        # the hub plus the one kink candidate; both attach at t
        one_step_pending = list(hub_pending)
        target_side_axes = {
            leg.qubit: meas_side_axis(chip, qmap[leg.qubit], leg.meas)
            for leg in spider.legs
            if leg.qubit in qmap
        }
        walls = wall_leg_qubits(spider)  # legs whose pipe carries a Hadamard wall

        if region_set and connected and hub_side_axis:
            _register_bootstrap_concluding_blocks(
                region_set,
                connected,
                leg_merge_ports,
                leg_concluding_blocks,
                central_leg=central_leg,
                hub_side_axis=hub_side_axis,
                hub_origin_cells=hub_origin_cells,
                target_side_axes=target_side_axes,
                wall_qubits=walls,
                route_blocked=_route_blocked_for_grow(),
            )

        if not region_set and one_step_pending:
            if len(one_step_pending) >= 2:
                first: list[Coord] | None = None
                seed_pair: tuple[SpiderLeg, SpiderLeg] | None = None
                # Seed from the SPIDER'S HUB, not from ``pending[0]``.
                #
                # ``legs[0]`` is the star centre: every other leg connects through it and it
                # is the first qubit named in the joint measurement. ``_pending_legs`` drops
                # skipped legs, so whenever the hub's ports are momentarily occupied
                # (``leg_blocked_by_other_ops`` ends in "no port of this basis is left")
                # ``pending[0]`` is a DIFFERENT leg, and this bootstrap would seed between
                # two non-hub legs -- growing a spider that never touches its own centre.
                #
                # Measured before the fix: 9 of 1150 continuation growths had the hub in
                # skip_qubits, every one of them from transient port occupancy rather than
                # any basis conflict. With the hub as the seed those simply find no path,
                # make no progress this timestep, and are retried -- which is what a spider
                # that cannot route is supposed to do.
                central = next(
                    (leg for leg in one_step_pending if leg.qubit == central_leg.qubit), None
                )
                allow_central = (
                    leg_ports(chip, qmap[central.qubit], central.meas, _route_blocked_for_grow())
                    if central is not None
                    else []
                )
                if allow_central:
                    a = central
                    merge_ports = _tracked_merge_ports(leg_merge_ports, leg_concluding_blocks)
                    for b in (leg for leg in one_step_pending if leg.qubit != central.qubit):
                        allow = {a.qubit, b.qubit}
                        route_blocked = _route_blocked_for_grow()
                        goal_ports = set(
                            leg_ports(chip, qmap[b.qubit], b.meas, route_blocked)
                        )
                        if not goal_ports:
                            continue
                        for sp in leg_ports(chip, qmap[a.qubit], a.meas, route_blocked):
                            # A wall leg's merge port is its H block (the Hadamard-conjugated
                            # ancilla cell), so it must never be the hub's own merge port: on
                            # the pitch-2 lattice the one cell between two neighbouring patches
                            # is a port of BOTH, and bfs_dedicated_path would seed the length-1
                            # path [sp] and hand that cell to both legs -- conjugating it would
                            # flip the hub's seam and every leg branching off it. Plain legs
                            # keep the shared cell (a one-cell pipe is a valid plain merge, and
                            # --legacy-h-handling stays byte-identical).
                            seed_goals = goal_ports - {sp} if b.qubit in walls else goal_ports
                            if not seed_goals:
                                continue
                            forbidden = _forbidden_merge_ports_on_path(
                                merge_ports,
                                path_for_qubit=a.qubit,
                                start=sp,
                                goals=seed_goals,
                                allow_qubits=allow,
                            )
                            region_before = set(region_set)
                            cand, _ = _find_valid_dedicated_path(
                                sp,
                                seed_goals,
                                rows=rows,
                                cols=cols,
                                route_blocked=route_blocked,
                                merge_ports=merge_ports,
                                forbidden_transit=forbidden,
                                path_for_qubit=a.qubit,
                                hub_side_axis=hub_side_axis,
                                central_leg=central_leg,
                                target_leg=b,
                                region_before=region_before,
                                target_port_end="end",
                                target_side_axis=target_side_axes.get(b.qubit),
                                hub_origin_cells=hub_origin_cells, region=chip.region)
                            if cand is None:
                                continue
                            if first is None or len(cand) < len(first):
                                first = cand
                                seed_pair = (a, b)
                if first is None or seed_pair is None:
                    raise ValueError(
                        f"{spider.name}: no dedicated ancilla route from central "
                        f"q{central.qubit} to another leg"
                    )
                _merge_path_into_region(first, region_set, added)
                connected.add(seed_pair[0].qubit)
                connected.add(seed_pair[1].qubit)
                leg_merge_ports[seed_pair[0].qubit] = first[0]
                leg_merge_ports[seed_pair[1].qubit] = first[-1]
                hub_side_axis = meas_side_axis(
                    chip, qmap[central_leg.qubit], central_leg.meas
                )
                _register_hub_origin_path(
                    hub_origin_cells, first, central_port=first[0], target_port=first[-1]
                )
                _extend_hub_origin_from_region(
                    chip, qmap, central_leg, hub_origin_cells, region_set, first[0]
                )
                if seed_pair[1].qubit != seed_pair[0].qubit:
                    leg_concluding_blocks[seed_pair[1].qubit] = _expand_concluding_block(
                        first[-1],
                        first,
                        hub_side_axis=hub_side_axis,
                        target_side_axis=target_side_axes.get(seed_pair[1].qubit),
                        region_before=set(),
                        hub_origin_cells=hub_origin_cells,
                        hadamard=seed_pair[1].qubit in walls,
                    )
            else:
                leg = one_step_pending[0]
                route_blocked = _route_blocked_for_grow()
                ports = leg_ports(chip, qmap[leg.qubit], leg.meas, route_blocked)
                if not ports:
                    raise ValueError(
                        f"{spider.name}: no dedicated port on q{leg.qubit}"
                    )
                _merge_path_into_region([ports[0]], region_set, added)
                connected.add(leg.qubit)
                leg_merge_ports[leg.qubit] = ports[0]
                hub_side_axis = meas_side_axis(
                    chip, qmap[central_leg.qubit], central_leg.meas
                )
                hub_origin_cells.add(ports[0])
                _extend_hub_origin_from_region(
                    chip, qmap, central_leg, hub_origin_cells, region_set, ports[0]
                )
            one_step_pending = [leg for leg in _pending_legs(spider, connected, skip_qubits)
                                if leg.qubit not in two_step]


        for leg in one_step_pending:
            route_blocked = _route_blocked_for_grow()
            branch = _try_attach_leg_branch(
                chip,
                spider,
                leg,
                qmap=qmap,
                rows=rows,
                cols=cols,
                region_set=region_set,
                added=added,
                leg_merge_ports=leg_merge_ports,
                leg_concluding_blocks=leg_concluding_blocks,
                hub_origin_cells=hub_origin_cells,
                central_leg=central_leg,
                hub_side_axis=hub_side_axis,
                route_blocked=route_blocked,
                connected=connected,
            )
            if branch is None:
                if _leg_blocked_by_own_corridor(
                    chip,
                    spider,
                    leg,
                    qmap=qmap,
                    rows=rows,
                    cols=cols,
                    region_set=region_set,
                    added=added,
                    leg_merge_ports=leg_merge_ports,
                    leg_concluding_blocks=leg_concluding_blocks,
                    hub_origin_cells=hub_origin_cells,
                    central_leg=central_leg,
                    hub_side_axis=hub_side_axis,
                    route_blocked=route_blocked,
                    reserved=reserved,
                    connected=connected,
                ):
                    _debug(
                        f"{spider.name}: q{leg.qubit} leg blocked by own "
                        f"corridor/concluding patches"
                    )
                raise ValueError(
                    f"{spider.name}: cannot connect q{leg.qubit} with a dedicated patch"
                )
            region_before = set(region_set) - set(branch)
            _merge_path_into_region(branch, region_set, added)
            connected.add(leg.qubit)
            leg_merge_ports[leg.qubit] = branch[0]
            _extend_hub_origin_from_region(
                chip,
                qmap,
                central_leg,
                hub_origin_cells,
                region_set,
                leg_merge_ports.get(central_leg.qubit),
            )
            if leg.qubit != central_leg.qubit:
                leg_concluding_blocks[leg.qubit] = _expand_concluding_block(
                    branch[0],
                    branch,
                    hub_side_axis=hub_side_axis,
                    target_side_axis=target_side_axes.get(leg.qubit),
                    region_before=region_before,
                    hub_origin_cells=hub_origin_cells,
                    hadamard=leg.qubit in walls,
                )


    elif hub_pending:
        leg = hub_pending[0]
        route_blocked = _route_blocked_for_grow()
        ports = leg_ports(chip, qmap[leg.qubit], leg.meas, route_blocked)
        if not ports:
            return (
                added,
                connected,
                [leg.qubit],
                leg_merge_ports,
                leg_concluding_blocks,
            )
        if two_step_pending and not region_set and len(ports) > 1:
            # The kept-cell trunk grows straight out of the hub's port (or turns once
            # off it), so a port whose run is walled -- a temporary born on a sparse
            # lattice's junction has a data patch on both sides of every port -- serves
            # no two-step leg even when the hub's other face in that basis would.  Keep
            # ``ports[0]`` unless it serves none of them (``_port_serving_most``).
            port, dry_kept, dry_persist = _port_serving_most(
                chip, spider, two_step_pending, ports, qmap=qmap, leg_merge_ports=leg_merge_ports,
                leg_concluding_blocks=leg_concluding_blocks, central_leg=central_leg,
                route_blocked=route_blocked, planner=planner, group_cross_legs=group_cross_legs,
            )
            dry_inputs = (route_blocked, dry_persist)
        else:
            port = ports[0]
        _merge_path_into_region([port], region_set, added)
        connected.add(leg.qubit)
        leg_merge_ports[leg.qubit] = port

    if two_step_pending:
        blocked_now = _route_blocked_for_grow()
        # ``--concluding-merge-plan``: this op's already-planned caps (kept cells of legs
        # connected in an earlier slice) survive into t+1, so a concluding-merge corridor
        # may not plan through them.  Its released region cells are free then.
        own_persist = frozenset(
            cell
            for cells in planned_cap_cells(spider.legs, leg_merge_ports, leg_concluding_blocks).values()
            for cell in cells
        ) if planner is not None else frozenset()
        if dry_kept is not None and dry_inputs == (blocked_now, own_persist):
            # the port fallback already ran this exact search on a scratch region
            # {port}, and planning holds nothing, so its answer is this call's answer
            served, _dangling, tip_faces, plans = dry_kept
            _merge_path_into_region(_dangling, region_set, added)
        else:
            served, _dangling, tip_faces, plans = _assign_kept_cells(
                chip,
                spider,
                two_step_pending,
                qmap=qmap,
                region_set=region_set,
                added=added,
                leg_merge_ports=leg_merge_ports,
                central_leg=central_leg,
                route_blocked=blocked_now,
                planner=planner,
                own_persist=own_persist,
                group_cross_legs=group_cross_legs,
            )
        for leg in two_step_pending:
            cell = served.get(leg.qubit)
            if cell is None:
                failed.append(leg.qubit)
                if planner is not None:
                    # with planning on, a two-step leg is also refused when every
                    # eligible cell's concluding merge is unroutable next slice
                    planner.count("concluding_plan_deferred")
                continue
            connected.add(leg.qubit)
            leg_concluding_blocks[leg.qubit] = {cell}
            if concluding_plans is not None and leg.qubit in plans:
                concluding_plans[leg.qubit] = plans[leg.qubit]
        if tips is not None:
            tips.update(tip_faces)

    return (
        added,
        connected,
        failed,
        leg_merge_ports,
        leg_concluding_blocks,
    )


def _face_toward(a: Coord, b: Coord) -> str | None:
    d = (b[0] - a[0], b[1] - a[1])
    return {(-1, 0): "n", (1, 0): "s", (0, -1): "w", (0, 1): "e"}.get(d)


def _dangling_paths(
    chip: ChipGrid,
    start: Coord,
    first_step: Coord,
    max_len: int,
    route_blocked: frozenset[Coord],
    region_set: set[Coord],
) -> list[list[Coord]]:
    """Simple paths of 1..``max_len`` free cells leaving ``start`` (a region cell)
    through ``first_step``, for a dangling trunk.  A path cell must be
    on the chip, inside the routing region, unblocked, not a patch, and touch no
    region cell and no other path cell except its predecessor and successor -- a
    trunk that brushes the region or itself would cut its cells a third time or
    close a loop.  Depth-first, the direction of travel tried first (straight runs
    come out first); at most ``limit`` paths."""
    limit = 400
    out: list[list[Coord]] = []

    def free(cell: Coord) -> bool:
        return (
            0 <= cell[0] < chip.rows and 0 <= cell[1] < chip.cols
            and (chip.region is None or chip.region.contains(cell))
            and cell not in route_blocked and cell not in region_set
            and chip[cell].meta.get("qubit_id") is None
        )

    def touches(cell: Coord, path: list[Coord]) -> bool:
        """True if ``cell`` has any neighbour but the cell it is being appended to.

        Its ONLY allowed neighbour is its predecessor: a trunk cell touching the
        region (the hub port included) or an earlier path cell anywhere else closes
        a cycle -- the region then encloses cells it does not merge (a hole, k = m -
        1 + h) and the kept cells on it are no longer cut twice across one wire."""
        here = path[-1] if path else start
        for dr, dc in _FACE_STEP_OF.values():
            nb = (cell[0] + dr, cell[1] + dc)
            if nb == here:
                continue
            if nb in region_set or nb in path:
                return True
        return False

    def walk(path: list[Coord], step: Coord) -> None:
        if len(out) >= limit:
            return
        if path:
            out.append(list(path))
        if len(path) >= max_len:
            return
        here = path[-1] if path else start
        for d in (step, (step[1], step[0]), (-step[1], -step[0])):
            nxt = (here[0] + d[0], here[1] + d[1])
            if not free(nxt) or nxt in path or touches(nxt, path):
                continue
            path.append(nxt)
            walk(path, d)
            path.pop()
            if len(out) >= limit:
                return

    first = (start[0] + first_step[0], start[1] + first_step[1])
    if free(first) and not touches(first, []):
        walk([first], first_step)
    return out


def _orthogonal_region_neighbours(cell: Coord, region_cells: set[Coord]) -> set[Coord]:
    """The members of ``region_cells`` ORTHOGONALLY adjacent to ``cell``.

    Built from the four neighbours rather than by scanning ``region_cells``: this
    sits on the inner loop of ``_assign_kept_cells``.
    """
    r, c = cell
    return {nb for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if nb in region_cells}


def _has_local_escape(
    chip: ChipGrid, kept: Coord, exits: set[str] | frozenset[str], blocked: set[Coord]
) -> bool:
    """Does ``kept`` have a way out at t+1 that is not a dead end?

    Depth 2 over the cells that PERSIST into t+1: at least one permitted exit face
    must reach a free neighbour that itself has a free neighbour other than ``kept``.

    This is the wedge ``--concluding-merge-plan`` exists to prevent, stated as a LOCAL rule
    instead of a full corridor proof: e.g. a kept cell on a chip-edge column whose one
    exit opens into a one-cell pocket between two patches.  It only ever REFUSES a
    candidate, so it costs a candidate, never correctness.
    """
    rows, cols = chip.rows, chip.cols

    def free(c: Coord) -> bool:
        return (
            0 <= c[0] < rows
            and 0 <= c[1] < cols
            and (chip.region is None or chip.region.contains(c))
            and c not in blocked
        )

    for face in sorted(exits):
        dr, dc = _FACE_STEP_OF[face]
        nb = (kept[0] + dr, kept[1] + dc)
        if not free(nb):
            continue
        for d2r, d2c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (nb[0] + d2r, nb[1] + d2c)
            if nxt != kept and free(nxt):
                return True
    return False


def _port_serving_most(
    chip: ChipGrid,
    spider: "Spider",
    legs: list["SpiderLeg"],
    ports: list[Coord],
    *,
    qmap: dict[int, Coord],
    leg_merge_ports: dict[int, Coord],
    leg_concluding_blocks: dict[int, set[Coord]],
    central_leg: "SpiderLeg",
    route_blocked: frozenset[Coord],
    planner: "ConcludingMergePlanner | None",
    group_cross_legs: bool,
) -> tuple[Coord, tuple | None, frozenset[Coord]]:
    """``ports[0]`` unless its kept-cell trunk serves NONE of ``legs``; then the first
    other port that serves any (the most, on a scan of all).  A dry run of
    :func:`_assign_kept_cells` per port on a scratch region; nothing is merged or held.
    Returns the port, its dry run's result and the ``own_persist`` it ran with, so
    the caller can reuse the result rather than run the same search again (planning
    holds nothing, so the run is pure).
    Moving off ``ports[0]`` when it serves only some legs was tried and cost timesteps
    (modular_adder_indep_20 +6), so only a port that serves nothing is abandoned."""
    own_persist = frozenset(
        cell
        for cells in planned_cap_cells(spider.legs, leg_merge_ports, leg_concluding_blocks).values()
        for cell in cells
    ) if planner is not None else frozenset()
    best, best_n, best_got = ports[0], -1, None
    for i, cand in enumerate(ports):
        if i and best_n > 0:
            break
        got = _assign_kept_cells(
            chip, spider, legs, qmap=qmap, region_set={cand}, added=[],
            leg_merge_ports={**leg_merge_ports, central_leg.qubit: cand},
            central_leg=central_leg, route_blocked=route_blocked, planner=planner,
            own_persist=own_persist, group_cross_legs=group_cross_legs,
        )
        if len(got[0]) > best_n:
            best, best_n, best_got = cand, len(got[0]), got
        if best_n == len(legs):
            break
    return best, best_got, own_persist


def _assign_kept_cells(
    chip: ChipGrid,
    spider: "Spider",
    legs: list["SpiderLeg"],
    *,
    qmap: dict[int, Coord],
    region_set: set[Coord],
    added: list[Coord],
    leg_merge_ports: dict[int, Coord],
    central_leg: "SpiderLeg",
    route_blocked: frozenset[Coord],
    planner: "ConcludingMergePlanner | None" = None,
    own_persist: frozenset[Coord] = frozenset(),
    group_cross_legs: bool = False,
) -> tuple[dict[int, Coord], list[Coord], dict[Coord, str], dict[int, "ConcludingPlan"]]:
    """One KEPT trunk cell per two-step leg.

    The op's wire is a dangling trunk grown straight from the hub port, alternating
    released / kept outwards (the port itself is released); its last cell is a kept
    cell whose far face is prepared hub-coloured (the tip).  A kept cell must be cut
    on two OPPOSITE faces at the release.  Two kept cells are separate pieces only
    with a released cell between them, so a chosen cell removes its neighbours from
    the pool.  Legs are served in leg order, each taking the free candidate nearest
    its target.  Returns ``({qubit: kept cell}, dangling trunk cells,
    {tip cell: tip face}, {qubit: concluding-merge plan})``; a leg with no cell is absent and
    the caller defers it.

    ``planner`` (``--concluding-merge-plan``) does not change which cells are eligible; it
    only narrows the choice to candidates whose concluding merge is routable next slice and
    hands back that corridor for replay.  ``own_persist`` are this op's cells that
    outlive the commit slice (its already-planned caps), blocked for the planner.
    """
    hub_port = leg_merge_ports.get(central_leg.qubit)
    hub_cell = qmap.get(central_leg.qubit)
    served: dict[int, Coord] = {}
    dangling: list[Coord] = []
    tips: dict[Coord, str] = {}
    no_plans: dict[int, "ConcludingPlan"] = {}
    if hub_port is None or hub_cell is None or hub_port not in region_set:
        return served, dangling, tips, no_plans
    # the hub's port must touch the hub: the trunk direction ``away`` reads this
    # adjacency, and a candidate test further down would quietly drop a broken port
    if abs(hub_port[0] - hub_cell[0]) + abs(hub_port[1] - hub_cell[1]) != 1:
        raise ValueError(f"hub port {hub_port} is not 4-adjacent to its hub cell {hub_cell}")
    walled = wall_leg_qubits(spider)
    # ``--concluding-merge-plan``: what will still occupy a cell NEXT slice.  Computed once per
    # call: it scans the whole chip, and ``greedy`` below runs once per candidate trunk
    # (up to 400 per direction).
    plan_base: set[Coord] = set()
    if planner is not None:
        plan_base = planner.next_slice_blocked(chip) | set(own_persist)
    # ``--group-cross-legs``: this op's PLAIN (unwalled) cross-basis legs share ONE kept
    # cell, and their concluding merge is one tree measuring X_K (x) X_T1 ... (x) X_Tk
    # (``route_cross_tree``).  Walled legs are untouched.  A group is served only with a
    # tree PROVEN routable at t+1 (a group committed without one can deadlock), so
    # without a plan its legs fall back to one kept cell each.
    group_legs: list["SpiderLeg"] = []
    if group_cross_legs and planner is not None:
        group_legs = [
            leg for leg in legs
            if leg.qubit not in walled and qmap.get(leg.qubit) is not None
        ]
        if len(group_legs) < 2:
            group_legs = []

    def exit_faces_for(
        cell: Coord, region_cells: set[Coord], tip_face: str | None
    ) -> set[str] | None:
        """The (wall) faces ``cell``'s concluding-merge corridor may leave through, or ``None``
        when the cell is not cut on exactly two opposite faces.

        Split out of :func:`can_leave` so the concluding-merge planner asks the corridor
        question about exactly the faces the chooser allowed -- one rule, one place."""
        released_nb = _orthogonal_region_neighbours(cell, region_cells)
        # a dangling-trunk cell is the TIP only if the trunk ends at it (its forward
        # face is then the hub-coloured tip); with a successor in the path it is an
        # interior cell and the successor is its second cut
        if tip_face is not None and len(released_nb) >= 2:
            tip_face = None
        # exactly two red (cut) faces on opposite sides: a cell with a third region
        # neighbour (a branch point) would be cut three times
        if cell == hub_port:
            raise ValueError(
                f"{spider.name}: the hub's port {cell} offered as a kept cell; the hub port "
                f"is never a candidate (the R9 grown hub is retired)"
            )
        if len(released_nb) + (1 if tip_face is not None else 0) != 2:
            return None
        cuts, exits = kept_exit_faces(cell, released=released_nb, tip_face=tip_face)
        a, b = sorted(cuts)
        if _OPPOSITE_FACE[a] != b:
            return None  # two red faces on adjacent sides: k = 0, no logical qubit
        return exits

    def can_leave(cell: Coord, leg: "SpiderLeg", target: Coord, region_cells: set[Coord], tip_face: str | None) -> bool:
        """At least one exit face of ``cell`` opens onto a cell a corridor can start
        in -- or onto the target itself through its merge face (a length-0 corridor,
        not for a walled leg: its H block needs a corridor cell).  Kept cells are
        never adjacent, so every region neighbour of a candidate is released.  Only
        PERMANENT blockers count (the chip edge, the routing region, a data patch,
        another leg's port -- a settling cap next slice): this slice's reservations
        and the owner's own released cells are free when the corridor routes."""
        return leave_ok(leave_info(cell, region_cells, tip_face), leg, target)

    def leave_info(
        cell: Coord, region_cells: set[Coord], tip_face: str | None
    ) -> tuple[set[str], bool, list[tuple[Coord, str]]] | None:
        """The leg-independent part of :func:`can_leave`, computed once per cell per
        trunk: ``(exit faces, an exit opens onto a free non-patch cell, [(patch cell an
        exit faces, that exit's axis)])``, or ``None`` when the cell cannot be kept.  A
        target is always a patch cell, so a length-0 concluding merge is one of the last list."""
        exits = exit_faces_for(cell, region_cells, tip_face)
        if exits is None:
            return None
        free_exit = False
        onto: list[tuple[Coord, str]] = []
        for face in exits:
            dr, dc = _FACE_STEP_OF[face]
            nb = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nb[0] < chip.rows and 0 <= nb[1] < chip.cols):
                continue
            if chip.region is not None and not chip.region.contains(nb):
                continue
            if chip[nb].meta.get("qubit_id") is not None:
                onto.append((nb, "ns" if face in "ns" else "ew"))
                continue
            free_exit = True
        return exits, free_exit, onto

    def leave_ok(info, leg: "SpiderLeg", target: Coord) -> bool:
        """:func:`can_leave` from a cell's :func:`leave_info`."""
        if info is None:
            return False
        if info[1]:
            return True
        if leg.qubit in walled:
            return False
        basis = leg_basis(leg)
        return any(nb == target and patch_basis_axis(chip, target, basis) == axis for nb, axis in info[2])

    # ``leave_info`` is a function of the cell, its region neighbours and its tip face
    # alone (the chip is fixed for this call), so it is shared across every candidate
    # trunk: most trunks repeat most of their cells' neighbourhoods
    shared_info: dict[tuple, tuple | None] = {}

    def info_memo(region_cells: set[Coord], tip_face_of):
        """``cell -> leave_info`` for one trunk (its region cells and tip faces fixed)."""
        memo: dict[Coord, tuple | None] = {}

        def get(cell: Coord):
            got = memo.get(cell, memo)
            if got is memo:
                tip = tip_face_of(cell)
                key = (cell, frozenset(_orthogonal_region_neighbours(cell, region_cells)), tip)
                got = shared_info.get(key, shared_info)
                if got is shared_info:
                    got = shared_info[key] = leave_info(cell, region_cells, tip)
                memo[cell] = got
            return got

        return get

    def serve_group(free, region_cells, tip_face_of, plan, taken, out, plans, info) -> Coord | None:
        """``--group-cross-legs``: ONE kept cell for the whole group, or ``None`` (then the
        members are served one cell each below).  ``plan`` False is the trunk-scoring
        pass: the cell is chosen as the one-leg pass would, and only the winning trunk is
        planned."""
        lead = group_legs[0]
        tcells = [qmap[leg.qubit] for leg in group_legs]
        pool = [
            c for c in free
            if c != hub_port and leave_ok(info(c), lead, tcells[0])
        ]
        if not pool:
            return None
        _rank = lambda c: (sum(abs(c[0] - t[0]) + abs(c[1] - t[1]) for t in tcells), c)
        if not plan:
            return min(pool, key=_rank)
        if any(leg.qubit in planner.held_next for leg in group_legs):
            return None  # a target busy next slice: the tree could not land at t+1
        tgt = [(leg.qubit, qmap[leg.qubit], leg.meas) for leg in group_legs]
        # every search's t+1 model is ``blocked`` + its candidate: ``taken`` and ``out``
        # only change when this loop returns
        blocked = plan_base | taken | set(out.values())
        screen: _CrossTreeScreen | None = None
        for cand in sorted(pool, key=_rank):
            if cand in taken:
                continue
            exits = (info(cand) or (None,))[0]
            if exits is None:
                continue
            if screen is not None and not screen.may_reach(cand, exits):
                continue  # its search must return None (``_CrossTreeScreen``)
            gplan = planner.plan_group(chip, cand, exits, tgt, blocked | {cand})
            if gplan is not None:
                plans[lead.qubit] = gplan
                taken |= set(gplan.path)
                return cand
            if screen is None:
                # one tree failed: screen the rest, instead of rebuilding the tree
                # nearest-first from every trunk cell.  The first search runs unscreened --
                # most groups land on it, and flooding would be pure overhead there
                screen = _CrossTreeScreen(
                    [(q, cell, leg_ports(chip, cell, meas, blocked)) for q, cell, meas in tgt],
                    chip.rows, chip.cols, blocked, region=chip.region,
                )
        return None

    def greedy(
        cands: list[Coord], region_cells: set[Coord], tip_face_of, plan: bool = True
    ) -> tuple[dict[int, Coord], dict[int, "ConcludingPlan"]]:
        out: dict[int, Coord] = {}
        plans: dict[int, "ConcludingPlan"] = {}
        free = list(cands)
        base: set[Coord] = plan_base
        taken: set[Coord] = set()
        grouped: set[int] = set()
        # every candidate's exits are leg-independent: computed once here, not per leg
        info = info_memo(region_cells, tip_face_of)
        free_exit: set[Coord] = set()
        onto: dict[Coord, list[tuple[Coord, str]]] = {}
        for c in cands:
            if c == hub_port:
                continue
            got = info(c)
            if got is None:
                continue
            if got[1]:
                free_exit.add(c)
            elif got[2]:
                onto[c] = got[2]
        if group_legs:
            gcell = serve_group(free, region_cells, tip_face_of, plan, taken, out, plans, info)
            if gcell is not None:
                for leg in group_legs:
                    out[leg.qubit] = gcell
                grouped = {leg.qubit for leg in group_legs}
                # kept cells are separate pieces only with a released cell between them
                free = [c for c in free if abs(c[0] - gcell[0]) + abs(c[1] - gcell[1]) > 1]
        for leg in legs:
            if leg.qubit in grouped:
                continue
            target = qmap.get(leg.qubit)
            if target is None:
                continue
            # ``leave_ok`` per cell, from the per-trunk sets: a cell with a free exit
            # serves any leg; one whose exits face only patches serves a plain leg whose
            # target sits across one of them on the target's merge face
            if leg.qubit in walled:
                pool = [c for c in free if c in free_exit]
            else:
                hit = (target, patch_basis_axis(chip, target, leg_basis(leg)))
                pool = [c for c in free if c in free_exit or hit in onto.get(c, ())]
            if not pool:
                continue
            # a pass-through trunk cell, nearest the target first
            _rank = lambda c: (abs(c[0] - target[0]) + abs(c[1] - target[1]), c)
            if planner is None or not plan:
                t0, t1 = target
                best = min((abs(c[0] - t0) + abs(c[1] - t1), c) for c in pool)[1]
            else:
                if leg.qubit in planner.held_next:
                    # its target is busy next slice, so the concluding merge could not land at t+1
                    continue
                # Same order as above, but the first candidate whose concluding merge is
                # actually routable wins: the kept cell is chosen WITH its corridor.
                hadamard = bool(getattr(leg, "hadamard", False))
                chosen: Coord | None = None
                chosen_plan: "ConcludingPlan | None" = None
                for cand in sorted(pool, key=_rank):
                    if cand in taken:
                        # an earlier leg of this op already routes its concluding merge
                        # through here, and a kept cell is a hard block next slice
                        continue
                    exits = (info(cand) or (None,))[0]
                    if exits is None:
                        continue
                    # Bound to ``found``, NOT ``plan`` (greedy's own argument): reusing
                    # ``plan`` would send every later leg down the unplanned branch.
                    found = planner.plan_leg(
                        chip, cand, exits, target, leg.meas, hadamard,
                        # a kept cell is a hard block next slice: this leg's own
                        # candidate, and every cell already kept by this op
                        base | taken | set(out.values()) | {cand},
                    )
                    if found is not None:
                        chosen, chosen_plan = cand, found
                        break
                if chosen is None or chosen_plan is None:
                    # TIER 2 (tier 1 = a proven plan, above).  No candidate's concluding merge
                    # is provably routable.  Deferring the leg would slip its whole
                    # operation a slice, so commit on the best candidate with a LOCAL
                    # ESCAPE and route its corridor at t+1 as with planning off: a kept
                    # cell with no way out at all is the wedge planning exists to prevent.
                    blocked_next = (
                        planner.next_slice_blocked(chip)
                        | base
                        | taken
                        | set(out.values())
                    )
                    for cand in sorted(pool, key=_rank):
                        if cand in taken:
                            continue
                        exits = (info(cand) or (None,))[0]
                        if exits is None:
                            continue
                        if _has_local_escape(chip, cand, exits, blocked_next | {cand}):
                            chosen = cand
                            break
                    if chosen is None:
                        continue  # TIER 3: no escape either -- defer the leg
                    best = chosen  # committed WITHOUT a plan: nothing held, nothing to replay
                else:
                    best = chosen
                    plans[leg.qubit] = chosen_plan
                    taken |= set(chosen_plan.path)
            out[leg.qubit] = best
            # kept cells are separate pieces only with a released cell between them
            free = [c for c in free if abs(c[0] - best[0]) + abs(c[1] - best[1]) > 1]
        return out, plans

    # The dangling trunk.  Try the direction away from the hub
    # first, then the two perpendicular ones; grow the longest free straight run (up
    # to two cells per leg plus slack), choose kept cells on it, and keep the
    # direction that serves the most legs.  The trunk ends at the farthest kept cell
    # (its far face is the hub-coloured tip); cells beyond it are not grown.
    away = (hub_port[0] - hub_cell[0], hub_port[1] - hub_cell[1])
    best: tuple[int, int, list[Coord], dict[int, Coord], list[Coord], dict[Coord, str | None]] | None = None
    for d in (away, (away[1], away[0]), (-away[1], -away[0])):
        for path in _dangling_paths(chip, hub_port, d, 2 * len(legs) + 2, route_blocked, region_set):
            # each cell's forward face is its tip face if the trunk ends there
            fwd = {}
            for i, cell in enumerate(path):
                nxt = path[i + 1] if i + 1 < len(path) else None
                prev = path[i - 1] if i > 0 else hub_port
                fwd[cell] = _face_toward(cell, nxt) if nxt is not None else _face_toward(prev, cell)
            # ``--concluding-merge-plan``: planning is a BFS per candidate cell and this loop
            # runs up to 400 paths per direction, so the trunk is chosen unplanned and
            # only the WINNER is planned.
            choice, _ = greedy(path, region_set | set(path), lambda c, _f=fwd: _f.get(c), plan=False)
            if not choice:
                continue
            last = max(path.index(c) for c in choice.values())
            key = (len(choice), -(last + 1))          # most legs served, then the shortest trunk
            if best is None or key > (best[0], -len(best[2])):
                best = (len(choice), last, path[: last + 1], choice, path, fwd)
            if len(choice) == len(legs) and last + 1 <= 2 * len(legs) - 1:
                break
        if best is not None and best[0] == len(legs):
            break
    if best is None:
        return served, dangling, tips, no_plans
    _n, last, trunk, choice, best_path, best_fwd = best
    choice_plans: dict[int, "ConcludingPlan"] = {}
    if planner is not None:
        # plan on the chosen trunk; a leg with no routable concluding merge is not served,
        # and the caller defers it like any unservable leg
        choice, choice_plans = greedy(
            best_path, region_set | set(best_path), lambda c, _f=best_fwd: _f.get(c), plan=True
        )
        if not choice:
            return served, dangling, tips, no_plans
        last = max(best_path.index(c) for c in choice.values())
        trunk = best_path[: last + 1]
    _merge_path_into_region(trunk, region_set, added)
    dangling = list(trunk)
    prev = trunk[-2] if len(trunk) > 1 else hub_port
    tip_face = _face_toward(prev, trunk[-1])
    if tip_face is None:
        raise ValueError(f"{spider.name}: dangling trunk {trunk} is not a lattice path")
    tips[trunk[-1]] = tip_face
    return choice, dangling, tips, choice_plans


_OPPOSITE_FACE = {"n": "s", "s": "n", "e": "w", "w": "e"}
_FACE_STEP_OF: dict[str, tuple[int, int]] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}


def kept_exit_faces(
    kept: Coord,
    *,
    released: set[Coord] | frozenset[Coord],
    tip_face: str | None,
) -> tuple[set[str], set[str]]:
    """``(red faces, exit faces)`` of one kept cell.

    Red faces are the cuts -- faces toward RELEASED cells of the owner's region --
    plus the recorded hub-coloured tip face.  A ``horsman`` leg's corridor
    (hub-conjugate type) leaves through a wall face -- every other face.  The
    router's item builder and the kept-cell chooser both read this, so the cell a
    leg keeps is always one its corridor can leave."""
    cuts: set[str] = set()
    for face, (dr, dc) in _FACE_STEP_OF.items():
        nb = (kept[0] + dr, kept[1] + dc)
        if nb in released:
            cuts.add(face)
    if tip_face is not None:
        cuts.add(tip_face)
    walls = {f for f in _FACE_STEP_OF if f not in cuts}
    return cuts, walls


def kept_contact_block(kept: Coord, exit_nb: Coord) -> frozenset[Coord]:
    """The cells a concluding-merge corridor leaving ``kept`` through ``exit_nb`` may NOT enter:
    every 4-neighbour of the kept cell except ``exit_nb`` itself.

    The ``concluding_merge`` record carries the kept cell as region MATERIAL with no
    port, so every corridor cell against one of its faces is merged with it.  A second
    such cell (on a cut face, the other wall or the other exit face) contacts the kept
    cell twice, and the window no longer measures the intended product (the lattice
    simulation realises Z_K Z_T only with that seam closed).  Only the corridor's
    first cell, across the exit face, may touch it.

    Both corridor searches -- the router's at t+1 and ``concluding_merge_plan.plan_leg`` --
    add this to their blocked set per start."""
    r, c = kept
    return frozenset(
        nb for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if nb != exit_nb
    )


def grow_spider_region(chip: ChipGrid, spider: Spider, *, reserved: set[Coord] | frozenset[Coord] = frozenset(), seed_region: list[Coord] | set[Coord] | None = None, connected: set[int] | None = None, leg_merge_ports: dict[int, Coord] | None = None, leg_concluding_blocks: dict[int, set[Coord]] | None = None, skip_qubits: frozenset[int] = frozenset(), tips: dict[Coord, str] | None = None, planner: "ConcludingMergePlanner | None" = None, concluding_plans: dict[int, "ConcludingPlan"] | None = None, group_cross_legs: bool = False) -> tuple[list[Coord], set[int], list[int], dict[int, Coord], dict[int, set[Coord]]]:
    """
    Connect (or continue connecting) a spider's legs into one ancilla region.

    The region only ever contains ancilla cells; it touches each qubit at its
    correct-side port (``X_side`` for ``meas_X``, ``Z_side`` for ``meas_Z``).

    * ``reserved`` — cells occupied by other routes (blocked, never entered).
      Cells already in this spider's ``seed_region`` / growing region are excluded.
    * ``seed_region`` — an existing region to grow from (resuming a partial). When
      empty, the hub's first free port seeds it; every other leg is a two-step leg
      served by a kept cell on a dangling trunk grown from that port
      (``_assign_kept_cells``).
    * ``connected`` — qubits already attached (skipped). Updated copy is returned.
    * Legs that cannot be connected this call are returned in ``failed``.
    * ``skip_qubits`` — leg qubits held by other ops this timestep; those legs are
      not connected this call (occupancy-based partial routing).

    Returns ``(added, connected, failed, leg_merge_ports, leg_concluding_blocks)``.
    """
    qmap = qubit_cell_map(chip)
    central_leg = next(
        (leg for leg in spider.legs if leg.qubit in qmap),
        None,
    )
    if central_leg is None:
        raise ValueError(f"{spider.name}: no on-chip leg to seed spider region")

    for leg in spider.legs:
        if leg.qubit not in qmap:
            raise ValueError(f"qubit q{leg.qubit} is not placed on the chip")

    target = _chip_leg_qubits(spider, skip_qubits)
    # Which legs are TWO-STEP (kept cell at t, concluding merge later): all non-hub legs,
    # when the routing centre IS the spider's hub (``legs[0]``, on the chip).  A
    # hand-built spider with an off-chip hub routes only with a single on-chip leg.
    two_step: frozenset[int] = frozenset()
    if spider.legs and central_leg is spider.legs[0]:
        two_step = two_step_promotions(spider, central_leg)
    base_seed = set(seed_region or set())
    base_connected = set(connected or set())
    base_ports = dict(leg_merge_ports or {})
    base_blocks = {k: set(v) for k, v in (leg_concluding_blocks or {}).items()}

    # one region, one parity: a ``direct`` rejoin's seam-on merge and a two-step leg's
    # kept cell must not share a region, or their parities join (``verify_zx.
    # owner_windows`` reads one cycle over hub, rejoin and kept cell).  The hub -- the
    # temporary patch -- is read out at the rejoin's release, so while a two-step leg
    # is pending the rejoin waits: the two-step legs commit first (a partial) and the
    # rejoin routes alone after them.  ``--split-stars`` can still route both in one
    # slice, each part on its own face of the hub.
    direct = direct_leg_qubits(spider)
    if direct and two_step - base_connected - frozenset(skip_qubits):
        skip_qubits = frozenset(skip_qubits) | direct

    if not _pending_legs(spider, base_connected, skip_qubits):
        return (
            [],
            base_connected,
            [],
            base_ports,
            base_blocks,
        )

    def _grow_with(two_step_arg: frozenset[int]):
        attempt_plans: dict[int, "ConcludingPlan"] = {}
        result = _grow_spider_region_attempt(
            chip,
            spider,
            reserved=reserved,
            seed_region=base_seed,
            connected=base_connected,
            leg_merge_ports=base_ports,
            leg_concluding_blocks=base_blocks,
            central_leg=central_leg,
            skip_qubits=skip_qubits,
            two_step=two_step_arg,
            tips=tips,
            planner=planner,
            concluding_plans=attempt_plans,
            group_cross_legs=group_cross_legs,
        )
        # ``--concluding-merge-plan``: only a growth that is RETURNED may promise its cells; a
        # refused one must not leave its concluding-merge corridors reserved for the rest of the
        # slice.
        if planner is not None and concluding_plans is not None:
            concluding_plans.update(attempt_plans)
            for plan in attempt_plans.values():
                planner.hold(plan)
        return result

    def _oriented_kink(q: int, free_prev: frozenset[Coord]):
        """``--kinked-legs`` (``routing.kink_route``): grow the region for every leg but
        ``q``, then route ``q`` as an oriented kinked leg from that region through slices
        t-1 and t.  The growth's result with ``q`` connected, or ``None`` (nothing kept:
        the planner's promises and the trunk tips are restored)."""
        from shelob.routing import kink_route as _kr
        from shelob.translation.seams import conjugate as _conj, patch_face_axis as _pfa

        leg = next(lg for lg in spider.legs if lg.qubit == q)
        saved_plans = None if concluding_plans is None else dict(concluding_plans)
        saved_future = None if planner is None else set(planner.future_reserved)
        saved_tips = None if tips is None else dict(tips)

        def letters(cell: Coord) -> tuple[str, str]:
            # tqec letters (x, y) of a patch: Shelob paints X on n/s, Z on e/w unless rotated
            ns = "X" if _pfa("X", bool(chip[cell].meta.get("rotated"))) == "ns" else "Z"
            return ns, _conj(ns)

        def undo() -> None:
            if concluding_plans is not None and saved_plans is not None:
                for k in set(concluding_plans) - set(saved_plans):
                    concluding_plans.pop(k)
            if planner is not None and saved_future is not None:
                planner.future_reserved = saved_future
            if tips is not None and saved_tips is not None:
                tips.clear()
                tips.update(saved_tips)

        attempt_plans: dict[int, "ConcludingPlan"] = {}
        why = "the region without this leg did not grow"
        try:
            res = _grow_spider_region_attempt(
                chip, spider, reserved=reserved, seed_region=base_seed, connected=base_connected,
                leg_merge_ports=base_ports, leg_concluding_blocks=base_blocks, central_leg=central_leg,
                skip_qubits=skip_qubits | {q}, two_step=two_step - {q}, tips=tips, planner=planner,
                concluding_plans=attempt_plans, group_cross_legs=group_cross_legs,
            )
        except (ValueError, RuntimeError):
            res = None
        route = None
        if res is not None and any(cells for lq, cells in res[4].items() if lq != q):
            # one region, one parity: a kept cell in the kink's region would join the same
            # X spider as the kinked leg, so that two-step leg's edge would land on the
            # kink's parity instead of the hub (tqec reads exactly that) -- each member
            # needs its own cycle with the hub (``verify_zx.owner_windows``).  A star with
            # two-step legs kinks a leg only as its own region (``--split-stars``).
            res = None
            why = "R1: the region keeps cells for another two-step leg"
        if res is not None:
            added, connected_now, failed, ports, blocks = res
            region = set(base_seed) | set(added)
            hub_cell, leg_cell = qmap[central_leg.qubit], qmap[q]
            hub_port = ports.get(central_leg.qubit)
            why = "the region or the hub's port is missing"
            if region and hub_port is not None:
                why = "the leg's patch has no free port"
                blocked = set(routing_blocked(chip, reserved))
                if planner is not None:
                    blocked |= planner.future_reserved
                # when the region is just the hub's port, the port is part of the search --
                # the kink is routed from every free hub port of the hub's basis and the
                # shortest path wins (ties keep the seeded port)
                cands = [hub_port]
                if region == {hub_port} and not base_seed:
                    cands += sorted(p for p in leg_ports(chip, hub_cell, central_leg.meas, blocked)
                                    if p != hub_port)
                best_route = None
                for cand in cands:
                    c_region = {cand} if cand != hub_port else region
                    port_cells = [p for p in leg_ports(chip, leg_cell, leg.meas, blocked) if p not in c_region]
                    if not port_cells:
                        continue
                    leg_axis = _kr.axis_between(port_cells[0], leg_cell)
                    free_t = {
                        (r, c) for r in range(chip.rows) for c in range(chip.cols)
                        if (r, c) not in blocked and (r, c) not in c_region
                        and chip[(r, c)].meta.get("qubit_id") is None
                        and (chip.region is None or chip.region.contains((r, c)))
                    }
                    # kept cells (caps) carry a pass-through boundary, not the region's:
                    # the kink attaches to plain region cells only
                    caps = {cell for cells in blocks.values() for cell in cells}
                    why = "no legal path through t-1"
                    found = _kr.kink_route(
                        region=c_region,
                        attach_from=c_region - caps,
                        region_letters=_kr.region_cube(_kr.axis_between(cand, hub_cell), *letters(hub_cell)),
                        leg_ports={p: _kr.axis_between(p, leg_cell) for p in port_cells},
                        leg_cube=_kr.patch_cube(leg_axis, *letters(leg_cell)),
                        walled=bool(getattr(leg, "hadamard", False)),
                        free_t=free_t,
                        free_prev=free_prev,
                    )
                    if found is not None and (best_route is None or len(found.path) < len(best_route[0].path)):
                        best_route = (found, cand)
                if best_route is not None:
                    route, chosen_port = best_route
                    if chosen_port != hub_port:
                        _kink.note("kink_port_moved")
                        added = [chosen_port if cell == hub_port else cell for cell in added]
                        region = {chosen_port}
                        ports = dict(ports)
                        ports[central_leg.qubit] = chosen_port
                    elif len(cands) > 1:
                        _kink.note("kink_port_kept")
        if route is None:
            undo()
            _kink.trace(spider.name, q, f"oriented kink: {why}")
            return None
        if planner is not None and concluding_plans is not None:
            concluding_plans.update(attempt_plans)
            for plan in attempt_plans.values():
                planner.hold(plan)
        t_cells = [node[:2] for node, _cube in route.path if node[2] == 0]
        prev_cells = [node[:2] for node, _cube in route.path if node[2] == -1]
        added = list(added) + [cell for cell in t_cells if cell not in region]
        ports = dict(ports)
        ports[q] = route.path[-1][0][:2]
        _kink.choose(spider.name, q, prev_cells, route=route)
        _kink.trace(spider.name, q, "kinked (oriented)")
        return added, set(connected_now) | {q}, [f for f in failed if f != q], ports, blocks

    # ``--kinked-legs`` (routing.kink): try ONE two-step leg as a one-step kinked leg --
    # attached at t through its own port -- through an oriented path that dips into slice
    # t-1 (``_oriented_kink``).  Rule R1 allows at most one,
    # since one connected region released at the end of t yields one parity bit.
    # A ``direct`` rejoin leg already holds the op's one seam-on slot (R1): no kink.
    has_direct = bool(direct_leg_qubits(spider))
    if _kink.enabled() and two_step and has_direct:
        for q in two_step:
            _kink.trace(spider.name, q, "R1: the op's direct (rejoin) leg holds the one-step slot")
    elif _kink.enabled() and two_step and skip_qubits & two_step:
        for q in two_step:
            _kink.trace(spider.name, q, "not attempted: a leg's patch is held by another op this slice")
    if _kink.enabled() and two_step and not has_direct and not skip_qubits & two_step:
        free = _kink.prev_free()
        if not free:
            _kink.note("no_prev_slice")
            for q in two_step:
                _kink.trace(spider.name, q, "no previous slice")
        else:
            if len(two_step) > 1:
                # R1 refuses a kink whose region keeps a cell for another two-step leg, and
                # with other two-step legs pending the region almost always does -- after a
                # full trunk search per candidate leg, which on a wide star was most of the
                # routing time.  A wide star's kinks come from its --split-stars parts.
                for q in two_step:
                    _kink.trace(spider.name, q, "R1: the op has other two-step legs (not attempted)")
            else:
                (q,) = two_step
                got = _oriented_kink(q, free)
                if got is not None:
                    return got
            _kink.note("fallback_no_segment")

    try:
        return _grow_with(two_step)
    except ValueError as exc:
        if has_direct and not base_seed:
            # the one-step R--D attach of a rejoin found no corridor this slice (the
            # home patch's ports are momentarily blocked): no progress, retried later
            return [], base_connected, [], base_ports, base_blocks
        # (the message callers report)
        raise ValueError(f"{spider.name}: no dedicated ancilla route from central leg") from exc


__all__ = [
    "bfs_dedicated_path",
    "bfs_partial_path",
    "grow_spider_region",
]
