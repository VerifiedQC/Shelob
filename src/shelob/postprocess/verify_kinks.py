"""Geometry check of ORIENTED kinked legs (``--kinked-legs``, ``routing.kink_route``).

A routed ``joint_meas`` record with a ``kink_path`` claims that one of its legs is a
one-step pipe through slices t-1 and t whose cube types are the recorded letters.  This
re-derives everything the path must agree with from the routed schedule alone and checks
it, independently of the router:

* the two ends: the cube the path must leave (the hub's flat region at t, read off the
  hub patch's face and orientation) and the cube it must enter (the leg patch through its
  port's face), and whether the leg is walled (cross-class: a same-basis leg needs the H
  block, ``seams._xor_class_targets``) -- then every cube and pipe of the path
  (``kink_route.check_route``);
* one parity: no other leg of the record is two-step -- its kept cell would join the
  kink's X parity, and that leg's edge would land there instead of on the hub;
* contacts: the routed schedule joins face-adjacent cells of one op's region, in a slice
  and on one cell from a slice to the next (``visualize.pipe_diagram``), so the path
  touches the rest of its region only at its start and stacks only at its dip and rise.
  Its own cells are joined only along the path (``kink_path`` is the pipe list), so two
  path cells touching off the path's order are a closed seam, allowed;
* the path's slices: every node is in slice t (offset 0) or t-1 (offset -1), every step
  is spatial or temporal (never both), and there is at least one dip (t to t-1 on one
  cell), each matched by a rise (t-1 to t on one cell);
* the t-1 cells were free in slice t-1: no patch, and no region, port or cap of any op
  recorded at t-1, and no other kink of the same slice uses them;
* the export (``check_kink_export``): each kink cell prepared and released in its cube's
  time letter, the dip and rise columns carried from t-1 into t, the H block's cell
  listed.

``check_kinks`` / ``check_kink_export`` return the problems found (empty = consistent).
"""

from __future__ import annotations

from typing import Any

from shelob.routing.kink_route import (
    KinkRoute,
    Z_AXIS,
    axis_between,
    check_route,
    patch_cube,
    region_cube,
)
from shelob.translation.joint_meas_parse import legs_from_raw
from shelob.translation.seams import conjugate, leg_mechanisms_of, op_name, patch_face_axis

Coord = tuple[int, int]


def _letters(rotated: bool) -> tuple[str, str]:
    """A patch's tqec letters (x, y): Shelob paints X on n/s, Z on e/w unless rotated,
    and tqec letters a wall with the other basis (``verify_tqec`` CONVENTION)."""
    ns = "X" if patch_face_axis("X", rotated) == "ns" else "Z"
    return ns, conjugate(ns)


def _nbrs(cell: Coord) -> list[Coord]:
    r, c = cell
    return [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]


def _occupied_at(doc: dict[str, Any], t: int, geo) -> set[Coord]:
    """Cells in use in slice ``t``: every op's region, ports and caps, every patch."""
    out: set[Coord] = set()
    step = doc["timesteps"][t]
    for op in step["operations"]:
        out |= {(int(r), int(c)) for r, c in (op.get("region") or ())}
        out |= {(int(p[1]), int(p[2])) for p in (op.get("ports") or ())}
        out |= {(int(p[1]), int(p[2])) for p in (op.get("caps") or ())}
        out |= {(int(p[1]), int(p[2])) for p in (op.get("kept") or ())}
    for q in (step.get("qubit_xy") or {}):
        state = geo.state(int(q), t)
        if state is not None:
            out.add(state[0])
    for key, tag in (step.get("cells") or {}).items():
        if str(tag).startswith("concluding"):
            r, c = key.split("_")
            out.add((int(r), int(c)))
    return out


def check_kinks(doc: dict[str, Any]) -> list[str]:
    """Every oriented kink of a routed schedule document, checked (module docstring)."""
    from shelob.postprocess.verify_zx import _Geometry  # the schedule's patch positions

    geo = _Geometry(doc)
    problems: list[str] = []
    for t, step in enumerate(doc["timesteps"]):
        # two kinks of one slice may not both claim a t-1 cell: each assumes it free
        claimed: dict[Coord, str] = {}
        for op in step["operations"]:
            if not op.get("kink_path"):
                continue
            name = op_name(op)
            where = f"{name} t{t}"
            problems += [f"{where}: {p}" for p in _check_one(doc, op, t, geo)]
            for r, c, s, _cube in op["kink_path"]:
                if int(s) != -1:
                    continue
                cell = (int(r), int(c))
                other = claimed.setdefault(cell, name)
                if other != name:
                    problems.append(f"{where}: t-1 cell {cell} is also a t-1 cell of {other}'s kink in the same slice")
    return problems


def _check_one(doc: dict[str, Any], op: dict[str, Any], t: int, geo) -> list[str]:
    out: list[str] = []
    legs = legs_from_raw(str(op["raw"]))
    hub_q, hub_b = legs[0]
    try:
        mech = leg_mechanisms_of(op)
    except ValueError as exc:
        return [f"the record's legs do not read: {exc}"]
    kinked = [q for q, m in mech.items() if m == "kink"]
    if len(kinked) != 1:
        return [f"a kink_path but {len(kinked)} kinked leg(s)"]
    q = kinked[0]
    leg_b = dict(legs)[q]
    two_step = sorted(lq for lq, m in mech.items() if lq != q and m != "kink")
    if two_step or op.get("caps"):
        # one region, one parity: another leg's kept cell would join the kink's X parity,
        # landing that leg's edge on the parity instead of the hub
        out.append(f"the kink shares its region with two-step leg(s) q{two_step} (their kept cells join "
                   f"the kink's parity; each member needs its own cycle with the hub)")
    path = [((int(r), int(c), int(s)), tuple(str(cube))) for r, c, s, cube in op["kink_path"]]
    nodes = [n for n, _c in path]
    h_at = int(op.get("kink_hadamard", -1))
    walled = leg_b == hub_b  # cross-class: a same-basis leg must carry the H block
    if walled != (h_at >= 0):
        out.append(f"leg q{q} ({leg_b} on a {hub_b} hub) {'needs' if walled else 'must not have'} "
                   f"an H block, kink_hadamard={h_at}")
    if nodes[0][2] != 0 or nodes[-1][2] != 0:
        out.append("the path does not start and end in slice t")
    offsets = sorted({n[2] for n in nodes} - {0, -1})
    if offsets:
        # a kink is one step back in time: anything else is a pipe the lattice never builds
        out.append(f"path node(s) in slice offset(s) {offsets}; a kink uses only t (0) and t-1 (-1)")
    # every step is spatial (one slice) or temporal (one cell), never both at once
    skew = [(a, b) for a, b in zip(nodes, nodes[1:]) if a[:2] != b[:2] and a[2] != b[2]]
    if skew:
        out.append(f"{len(skew)} step(s) change cell and slice at once, e.g. {skew[0]}")
    dips = sum(1 for a, b in zip(nodes, nodes[1:]) if a[:2] == b[:2] and (a[2], b[2]) == (0, -1))
    rises = sum(1 for a, b in zip(nodes, nodes[1:]) if a[:2] == b[:2] and (a[2], b[2]) == (-1, 0))
    # at least one dip, each matched by a rise.  More than one pair is a longer kink the
    # router does build (18 of ~4,000 kinks on the e4 corpus) and tqec realises
    # it (vbe_ripple_carry_adder_indep_16: tqec PASS with two two-dip kinks)
    if dips < 1 or dips != rises:
        out.append(f"{dips} dip(s) and {rises} rise(s); a kink needs at least one dip, each matched by a rise")
    ports: dict[int, list[Coord]] = {}
    for pq, r, c in op.get("ports") or ():
        ports.setdefault(int(pq), []).append((int(r), int(c)))
    hub_state, leg_state = geo.state(hub_q, t), geo.state(q, t)
    if hub_state is None or leg_state is None or len(ports.get(hub_q, ())) != 1 or len(ports.get(q, ())) != 1:
        return out + ["the hub or the leg has no patch, or not exactly one port"]
    (hub_cell, hub_rot), (leg_cell, leg_rot) = hub_state, leg_state
    hub_port, leg_port = ports[hub_q][0], ports[q][0]
    if leg_port != nodes[-1][:2]:
        out.append(f"the leg's port {leg_port} is not the path's last cell {nodes[-1][:2]}")
    try:
        region_letters = region_cube(axis_between(hub_port, hub_cell), *_letters(hub_rot))
        leg_axis = axis_between(leg_port, leg_cell)
    except ValueError as exc:
        return out + [f"a port is not beside its patch: {exc}"]
    leg_cube = patch_cube(leg_axis, *_letters(leg_rot))

    region = {(int(r), int(c)) for r, c in op.get("region") or ()}
    t_cells = [n[:2] for n in nodes if n[2] == 0]
    on_path = set(t_cells)
    if not on_path <= region:
        out.append(f"path cells at t missing from the region: {sorted(on_path - region)}")
    rest = region - on_path
    attach = [w for w in _nbrs(nodes[0][:2]) if w in rest]
    if len(attach) != 1:
        return out + [f"the path's first cell touches {len(attach)} region cell(s), not 1"]
    route = KinkRoute(attach=attach[0], path=tuple(path), hadamard_at=h_at if h_at >= 0 else None)
    out += check_route(route, region_letters=region_letters, leg_port_axis=leg_axis, leg_cube=leg_cube,
                       walled=walled)

    # contacts: one op's adjacent cells merge, in a slice and from one slice to the next
    for i, n in enumerate(nodes):
        if n[2] == 0:
            touch = [w for w in _nbrs(n[:2]) if w in rest and not (i == 0 and w == attach[0])]
            if touch:
                out.append(f"{n} touches the region at {touch} (a second pipe)")
        elif n[:2] in region and not any(m[:2] == n[:2] for j, m in enumerate(nodes) if abs(j - i) == 1):
            out.append(f"{n} lies under the region at t (an unintended time pipe)")
        for j, m in enumerate(nodes):
            if j <= i + 1:
                continue
            # two path cells touching in a slice off the path's order are a closed seam:
            # the kink's pipes are its path (``pipe_diagram`` and ``verify_tqec`` read
            # them from ``kink_path``, never from adjacency)
            if m[:2] == n[:2]:
                out.append(f"{n} and {m} stack but are not a dip or a rise")

    # the t-1 cells were free in slice t-1
    prev = [n[:2] for n in nodes if n[2] == -1]
    if prev:
        if t == 0:
            out.append("a kink at the first timestep has no slice t-1")
        else:
            busy = _occupied_at(doc, t - 1, geo) & set(prev)
            if busy:
                out.append(f"t-1 cells {sorted(busy)} were in use in slice t-1")
            kink_cells = {(int(r), int(c)) for _q, r, c in op.get("kink") or ()}
            if kink_cells != set(prev):
                out.append(f"the record's kink cells {sorted(kink_cells)} are not the path's t-1 cells {sorted(prev)}")
    return out


def check_kink_export(doc: dict[str, Any], std: dict[str, Any]) -> list[str]:
    """The standard schedule prepares and releases every oriented kink cell in its cube's
    time letter: the t-1 cells at t-1 (the dip and rise carried on, the rest measured
    out), the path's other slice-t cells at t, and lists the H block's cell."""
    problems: list[str] = []
    by_t = {int(e["t"]): e for e in std["schedule"]}

    def cells_of(entry: dict[str, Any] | None, key: str, name: str) -> dict[Coord, str]:
        got: dict[Coord, str] = {}
        for p in (entry or {}).get(key) or ():
            if p.get("spider") != name:
                continue
            conj = {tuple(c) for c in p.get("conjugated") or ()}
            for cell in p["cells"]:
                cell = (int(cell[0]), int(cell[1]))
                got[cell] = conjugate(p["basis"]) if cell in conj else str(p["basis"])
        return got

    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            path = op.get("kink_path")
            if not path:
                continue
            name = op_name(op)
            where = f"{name} t{t}"
            columns = {(int(a[0]), int(a[1])) for a, b in zip(path, path[1:]) if (a[0], a[1]) == (b[0], b[1])}
            prev = {(int(r), int(c)): str(cube)[Z_AXIS] for r, c, s, cube in path if int(s) == -1}
            now = {(int(r), int(c)): str(cube)[Z_AXIS] for r, c, s, cube in path if int(s) == 0}
            prep_prev, rel_prev = cells_of(by_t.get(t - 1), "prepare", name), cells_of(by_t.get(t - 1), "release", name)
            prep_now, rel_now = cells_of(by_t.get(t), "prepare", name), cells_of(by_t.get(t), "release", name)
            for cell, letter in prev.items():
                if prep_prev.get(cell) != letter:
                    problems.append(f"{where}: t-1 cell {cell} prepared {prep_prev.get(cell)!r}, its cube says {letter!r}")
                if cell in columns:
                    if cell in rel_prev:
                        problems.append(f"{where}: dip/rise cell {cell} is released at t-1 (it carries on into t)")
                elif rel_prev.get(cell) != letter:
                    problems.append(f"{where}: t-1 cell {cell} released {rel_prev.get(cell)!r}, its cube says {letter!r}")
            for cell, letter in now.items():
                if cell in columns:
                    if cell in prep_now:
                        problems.append(f"{where}: dip/rise cell {cell} is prepared again at t (that cuts the pipe)")
                elif prep_now.get(cell) != letter:
                    problems.append(f"{where}: slice-t cell {cell} prepared {prep_now.get(cell)!r}, its cube says {letter!r}")
                if rel_now.get(cell) != letter:
                    problems.append(f"{where}: slice-t cell {cell} released {rel_now.get(cell)!r}, its cube says {letter!r}")
            h_at = int(op.get("kink_hadamard", -1))
            if h_at >= 0:
                listed = [h for h in (by_t.get(t) or {}).get("kink_hadamards") or () if h.get("spider") == name]
                want = [int(path[h_at][0]), int(path[h_at][1])]
                if [h.get("cell") for h in listed] != [want]:
                    problems.append(f"{where}: kink_hadamards lists {[h.get('cell') for h in listed]}, the path's H is at {want}")
    return problems
