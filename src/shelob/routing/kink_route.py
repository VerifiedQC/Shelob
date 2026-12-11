"""``--kinked-legs``: a one-step cross-class leg routed as an ORIENTED path through
slices t-1 and t.

A cross-class leg joins regions whose walls do not line up: a CNOT-type leg (Z hub, X
target) needs one boundary-type flip along its pipe, a CZ-type leg (Z hub, Z target, an
H block on the leg) needs one besides its Hadamard.  At slice t alone the pipe is flat
and nothing flips; a pipe that dips into slice t-1 and rises again can flip, but only
along geometry that lattice surgery realises.  Rather than encode those rules as cases,
this searches over CUBE TYPES, after the oriented A* of ``pypediagrams``
(``Lassir.a_star_search`` / ``next_orientation``, sam-jaques/surface-code-pipes):

* a cube is its three wall letters on x (columns, e/w faces), y (rows, n/s faces) and
  z (time) -- tqec's lettering (``postprocess.verify_tqec``: a wall carries its own
  basis, so a face Shelob paints ``X`` is ``Z`` here) -- never all three equal;
* a pipe along an axis has two walls, the cubes' letters on the other two axes: the two
  cubes agree on them (conjugated across a Hadamard) and they differ;
* so a turn needs equal x and y letters, and no cube carries pipes on all three axes --
  no special case encodes either: they fall out of the letters.

The search state is ``(cell, slice, cube, hadamard used)``; a move is a step in the
plane of slice t or t-1, a dip t -> t-1 or a rise t-1 -> t at one cell.  The H block of
a walled leg may sit on any vertical pipe of the kink (a dip or a rise): where it sits
never changes the cells, so it is a flag taken on one vertical move.  The path starts
on a free cell beside the hub's region at t (the region is flat, cubes ``(A, A, C)``)
and ends on a port of the leg's patch at t whose cube meets the patch's face.

Kept out of the path: cells at t that are not free at t, cells at t-1 that were not
free in slice t-1 (they may TOUCH another op's t-1 region -- they need not merge), and
every second contact with the rest of the op.  The routed schedule joins face-adjacent
cells of one op's region, in a slice and on one cell from a slice to the next
(``visualize.pipe_diagram._collect_edges``), so a path cell may touch the hub's region at
t only at its start and may sit under or over a cell of the op only at its own dip or
rise.  The path's OWN cells are joined only along the path (``kink_path`` is its pipe
list), so it may touch itself within a slice: that contact is a closed seam.  Only slices t and t-1 are
used.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count

Coord = tuple[int, int]
Cube = tuple[str, str, str]  # tqec wall letters on x (columns), y (rows), z (time)
#: a node of a kink path: (row, col, slice) with slice 0 = t, -1 = t-1
Node = tuple[int, int, int]

X_AXIS, Y_AXIS, Z_AXIS = 0, 1, 2
_FLIP = {"X": "Z", "Z": "X"}


def valid_cube(cube: Cube) -> bool:
    """No cube carries the same letter on all three axes."""
    return len(set(cube)) > 1


def walls(cube: Cube, axis: int) -> tuple[str, str]:
    """The two wall letters a pipe along ``axis`` takes from ``cube``."""
    return tuple(cube[a] for a in range(3) if a != axis)  # type: ignore[return-value]


def pipe_ok(cube: Cube, axis: int) -> bool:
    """A pipe along ``axis`` may leave ``cube``: its two walls differ."""
    w = walls(cube, axis)
    return w[0] != w[1]


def across(cube: Cube, axis: int, hadamard: bool = False) -> list[Cube]:
    """``across`` from a cache: it depends on at most 12 cubes x 3 axes x 2, and the
    search calls it millions of times.  Callers must not mutate the list."""
    key = (cube, axis, hadamard)
    got = _ACROSS.get(key)
    if got is None:
        got = _ACROSS[key] = _across(cube, axis, hadamard)
    return got


_ACROSS: dict[tuple[Cube, int, bool], list[Cube]] = {}


def _across(cube: Cube, axis: int, hadamard: bool = False) -> list[Cube]:
    """The cubes a pipe along ``axis`` may lead to from ``cube``: same walls (each
    conjugated across a Hadamard), either letter on ``axis`` -- the analogue of
    ``pypediagrams.location.next_orientation``.  Empty if the pipe cannot leave ``cube``."""
    if not pipe_ok(cube, axis):
        return []
    out = []
    for letter in ("X", "Z"):
        nxt = list(cube)
        for a in range(3):
            if a != axis:
                nxt[a] = _FLIP[cube[a]] if hadamard else cube[a]
        nxt[axis] = letter
        if valid_cube(tuple(nxt)):
            out.append(tuple(nxt))
    return out


def patch_cube(face_axis: int, x_letter: str = "X", y_letter: str = "Z") -> Cube:
    """A patch's cube during a merge through a face on ``face_axis`` (``X_AXIS`` = an e/w
    face, ``Y_AXIS`` = n/s): its spatial letters ``(x_letter, y_letter)`` -- an
    unrotated patch is ``(X, Z)`` in tqec letters (Shelob paints X on n/s, Z on e/w) --
    and the time letter that lets the pipe leave it (the walls differ): the y letter for
    a merge along y, the x letter along x."""
    return (x_letter, y_letter, y_letter if face_axis == Y_AXIS else x_letter)


def region_cube(hub_face_axis: int, x_letter: str = "X", y_letter: str = "Z") -> Cube:
    """The flat cube ``(A, A, C)`` of a joint measurement's region at slice t, read off
    the pipe from the hub patch through a face on ``hub_face_axis``: the region shares
    the hub's two walls of that pipe, and is flat (x = y, a turn's letters)."""
    hub = patch_cube(hub_face_axis, x_letter, y_letter)
    w_other, w_time = walls(hub, hub_face_axis)
    return (w_other, w_other, w_time)


def axis_between(a: Coord, b: Coord) -> int:
    """The in-plane axis two face-adjacent cells share a pipe along."""
    if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
        raise ValueError(f"not neighbours: {a} {b}")
    return X_AXIS if a[0] == b[0] else Y_AXIS


def _nbrs(cell: Coord) -> list[Coord]:
    r, c = cell
    return [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]


@dataclass(frozen=True)
class KinkRoute:
    """A kinked leg: the attach cell in the hub's region, the ordered path (each node
    with its cube), and where the H block sits (an index into ``path`` whose pipe FROM
    the previous node is the Hadamard), if any."""

    attach: Coord
    path: tuple[tuple[Node, Cube], ...]
    hadamard_at: int | None

    @property
    def hub_side(self) -> list[Coord]:
        """The path's cells at t before its first dip (region material at t, hub side)."""
        out = []
        for (r, c, s), _cube in self.path:
            if s != 0:
                break
            out.append((r, c))
        return out

    @property
    def leg_side(self) -> list[Coord]:
        """The path's cells at t after its last rise (the leg side of the seam)."""
        out = []
        for (r, c, s), _cube in reversed(self.path):
            if s != 0:
                break
            out.append((r, c))
        return list(reversed(out))

    @property
    def prev_cells(self) -> list[tuple[Coord, str]]:
        """The path's cells at t-1 with their preparation basis (the cube's time
        letter: a closed time face's letter IS its basis)."""
        return [((r, c), cube[Z_AXIS]) for (r, c, s), cube in self.path if s == -1]


def kink_route(
    *,
    region: set[Coord] | frozenset[Coord],
    region_letters: Cube,
    attach_from: set[Coord] | frozenset[Coord] | None = None,
    leg_ports: dict[Coord, int],
    leg_cube: Cube,
    walled: bool,
    free_t: set[Coord] | frozenset[Coord],
    free_prev: set[Coord] | frozenset[Coord],
    max_nodes: int = 24,
    margin: int = 3,
    per_state: int = 6,
) -> KinkRoute | None:
    """The cheapest legal kinked leg (module docstring), or ``None``.

    ``region``: the hub's region cells at t, all of cube ``region_letters`` (no path
    cell at t may touch them); ``attach_from``: the ones it may start beside (default:
    all -- a kept cell, say, has other walls).
    ``leg_ports``: the leg patch's port cells -> the axis of the pipe from that port
    into the patch, whose cube is ``leg_cube``.  ``walled``: the leg carries an H block
    (exactly one Hadamard, on a dip or a rise).  ``free_t`` / ``free_prev``: cells the
    path may use at t / at t-1.  ``max_nodes`` bounds the path, ``margin`` the box
    round the region and the ports it may use."""
    region = frozenset(region)
    goals = {p: ax for p, ax in leg_ports.items() if p in free_t}
    if not goals or not region:
        return None
    # the box round the region and the ports, ``margin`` cells out: a kink never wanders
    # across the chip (``pypediagrams``' ``within_boundaries_by``)
    span = list(region) + list(goals)
    r_lo, r_hi = min(p[0] for p in span) - margin, max(p[0] for p in span) + margin
    c_lo, c_hi = min(p[1] for p in span) - margin, max(p[1] for p in span) + margin
    free_t = {p for p in free_t if r_lo <= p[0] <= r_hi and c_lo <= p[1] <= c_hi}
    free_prev = {p for p in free_prev if r_lo <= p[0] <= r_hi and c_lo <= p[1] <= c_hi}

    goal_list = list(goals)
    dist_memo: dict[Coord, int] = {}

    def h_est(r: int, c: int, s: int) -> int:
        d = dist_memo.get((r, c))
        if d is None:
            d = dist_memo[(r, c)] = min(abs(r - g[0]) + abs(c - g[1]) for g in goal_list)
        return d - s  # s = -1 owes a rise

    def touches_region(cell: Coord) -> int:
        return sum(1 for nb in _nbrs(cell) if nb in region)

    # cells beside the region: a path cell at t may not be one (but its start)
    beside_region = {nb for w in region for nb in _nbrs(w)} - region

    # A search entry carries its whole path: whether a step is legal depends on the
    # path behind it (it may not touch its own earlier cells), so one cheapest path per
    # state could shadow the only legal one.  Up to ``per_state`` paths reach each state
    # (node, cube, hadamard used) -- ``pypediagrams``' ``avoids_path`` makes the same trade.
    reached: dict = {}
    frontier: list = []
    tie = count()
    for w in sorted(region if attach_from is None else set(attach_from) & region):
        for n in _nbrs(w):
            if n in region or n not in free_t or touches_region(n) != 1:
                continue
            for cube in across(region_letters, axis_between(w, n)):
                st = ((n[0], n[1], 0), cube, False)
                heapq.heappush(frontier, (1 + h_est(n[0], n[1], 0), next(tie), w, (st,)))

    def path_ok(states, node: Node) -> bool:
        """``node`` repeats no earlier node of the path and stacks on no earlier node of
        its column but its predecessor (a stack would be an unintended time pipe).  It
        MAY touch an earlier node in its slice: the path's pipes are recorded
        (``kink_path``) and every reader joins the path's own cells only along it, so an
        off-path contact is a closed seam."""
        last = len(states) - 1
        for i, (old, _cube, _used) in enumerate(states):
            if old == node:
                return False
            if i == last:
                continue
            if old[:2] == node[:2]:
                return False  # stacked: an unintended time pipe
        return True

    best = None
    while frontier:
        _f, _i, attach, states = heapq.heappop(frontier)
        st = states[-1]
        if reached.get(st, 0) >= per_state:
            continue
        reached[st] = reached.get(st, 0) + 1
        (r, c, s), cube, used = st
        g = len(states)
        if s == 0 and (r, c) in goals and used == walled:
            ax = goals[(r, c)]
            if pipe_ok(cube, ax) and leg_cube in across(cube, ax):
                best = (attach, states)
                break
        if g >= max_nodes:
            continue
        moves = []
        for n in _nbrs((r, c)):
            moves.append(((n[0], n[1], s), axis_between((r, c), n), False))
        other = -1 if s == 0 else 0
        moves.append(((r, c, other), Z_AXIS, False))
        if walled and not used:
            moves.append(((r, c, other), Z_AXIS, True))
        for node, axis, had in moves:
            nr, nc, ns = node
            cell = (nr, nc)
            if ns == 0:
                if cell not in free_t or cell in region or cell in beside_region:
                    continue
            elif cell not in free_prev or cell in region:
                continue  # under the region at t it would pipe into it
            if not path_ok(states, node):
                continue
            for nxt in across(cube, axis, had):
                nst = (node, nxt, used or had)
                if reached.get(nst, 0) >= per_state:
                    continue
                heapq.heappush(frontier, (g + 1 + h_est(nr, nc, ns), next(tie), attach, states + (nst,)))
    if best is None:
        return None
    attach, states = best
    h_at = next((i for i in range(1, len(states)) if states[i][2] and not states[i - 1][2]), None)
    return KinkRoute(attach=attach, path=tuple((s[0], s[1]) for s in states), hadamard_at=h_at)


def check_route(route: KinkRoute, *, region_letters: Cube, leg_port_axis: int, leg_cube: Cube,
                walled: bool) -> list[str]:
    """Independent re-check of a kinked leg's geometry: every cube valid, every pipe
    (attach -> path -> patch) leaves both cubes with differing walls that the two cubes
    share (conjugated across the one Hadamard, which sits on a vertical pipe), and no
    cube carries pipes on three axes.  Returns the problems found (empty = legal)."""
    problems: list[str] = []
    nodes = [n for n, _c in route.path]
    cubes = [c for _n, c in route.path]
    pipes: list[tuple[Cube, Cube, int, bool, str]] = []
    a0 = axis_between(route.attach, nodes[0][:2])
    pipes.append((region_letters, cubes[0], a0, False, f"attach {route.attach}->{nodes[0]}"))
    for i in range(1, len(nodes)):
        p, q = nodes[i - 1], nodes[i]
        axis = Z_AXIS if p[:2] == q[:2] else axis_between(p[:2], q[:2])
        if p[:2] == q[:2] and abs(p[2] - q[2]) != 1:
            problems.append(f"{p}->{q}: not neighbours")
        pipes.append((cubes[i - 1], cubes[i], axis, route.hadamard_at == i, f"{p}->{q}"))
    pipes.append((cubes[-1], leg_cube, leg_port_axis, False, f"{nodes[-1]}->patch"))
    hadamards = sum(1 for p in pipes if p[3])
    if hadamards != (1 if walled else 0):
        problems.append(f"{hadamards} Hadamard pipe(s), the leg needs {1 if walled else 0}")
    for a, b, axis, had, where in pipes:
        if had and axis != Z_AXIS:
            problems.append(f"{where}: the Hadamard sits on an in-plane pipe")
        if not (pipe_ok(a, axis) and pipe_ok(b, axis)):
            problems.append(f"{where}: a pipe along axis {axis} with equal walls")
        wa, wb = walls(a, axis), walls(b, axis)
        if (tuple(_FLIP[x] for x in wa) if had else wa) != wb:
            problems.append(f"{where}: walls {wa} vs {wb}")
    for i, cube in enumerate(cubes):
        if not valid_cube(cube):
            problems.append(f"{nodes[i]}: cube {cube} has one letter on all axes")
        axes = set()
        if i == 0:
            axes.add(a0)
        else:
            axes.add(Z_AXIS if nodes[i - 1][:2] == nodes[i][:2] else axis_between(nodes[i - 1][:2], nodes[i][:2]))
        if i == len(cubes) - 1:
            axes.add(leg_port_axis)
        else:
            axes.add(Z_AXIS if nodes[i + 1][:2] == nodes[i][:2] else axis_between(nodes[i + 1][:2], nodes[i][:2]))
        if len(axes) == 3:
            problems.append(f"{nodes[i]}: pipes on three axes")
    return problems
