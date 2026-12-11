"""
Export a spider routing schedule to the shared ``standard_schedule.json`` schema.

Each completed spider becomes one measurement group. ``meas`` lists every data
qubit leg plus every ancilla on the routed corridor and any ``concluding <spider>``
merge patches present that timestep. ``meas_infer_xz`` uses geometric X/Z inference
over the full path; it is kept for old readers, but it reads a pass-by corridor as
a merge and cannot see a wall.  ``merges`` / ``concluding_merges`` are the authoritative
seam records, derived from the router's own ports and H blocks (``translation.seams``).

When routing finishes, the drain timestep that only persists concluding patches
(with no new completed ops) exports those patches as separate ``meas`` entries.
The fields are documented in ``docs/ir/01_FIELDS.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from translators.shelob.to_standard.shelob_src.helpers.chip_object import ChipGrid
from translators.shelob.to_standard.shelob_src.helpers.routing_helper import qubit_cell_map
from translators.shelob.to_standard.shelob_src.routing.births import rotated_births
from translators.shelob.to_standard.shelob_src.routing.cell_tags import concluding_tag, path_tag
from translators.shelob.to_standard.shelob_src.routing.record_names import corridor_owner, partial_root
from translators.shelob.to_standard.shelob_src.routing.routing_schedule import RoutingSchedule

from translators.shelob.to_standard.shelob_src.translation.joint_meas_parse import legs_from_raw, parse_phase_raw
from translators.shelob.to_standard.shelob_src.translation.lives import derive_lives
from translators.shelob.to_standard.shelob_src.translation.seams import (
    CORRIDOR_KIND,
    cap_labels,
    caps_by_leg,
    conjugate,
    corridor_kept_until,
    corridor_seam,
    corridor_group_seam,
    cuts_for,
    hub_basis,
    op_name,
    op_seams,
    two_step_target_qubits,
)
_NEIGH = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _build_coord_to_ancilla_index(grid: ChipGrid) -> dict[tuple[int, int], int]:
    """Row-major site index for EVERY cell of the timestep-0 chip.

    Non-qubit cells take the first id block (row-major).  Data-qubit home cells take
    a second block after it: once a qubit is deallocated its freed patch is ordinary
    ancilla space that corridors may route through, and without an id those cells
    would vanish from the meas lines.  Every id, both blocks, is exported in the
    ancillas table.
    """
    out: dict[tuple[int, int], int] = {}
    k = 0
    for r in range(grid.rows):
        for c in range(grid.cols):
            if grid[r, c].meta.get("qubit_id") is None:
                out[(r, c)] = k
                k += 1
    for r in range(grid.rows):
        for c in range(grid.cols):
            if (r, c) not in out:  # data homes: addressable once their qubit frees
                out[(r, c)] = k
                k += 1
    return out


def _init_and_ancillas_from_grid(
    grid0: ChipGrid, aid_at: dict[tuple[int, int], int]
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    init_rows: list[dict[str, int]] = []
    anc_rows: list[dict[str, int]] = []
    for r in range(grid0.rows):
        for c in range(grid0.cols):
            cell = grid0[r, c]
            qid = cell.meta.get("qubit_id")
            if qid is not None:
                init_rows.append({"q": int(qid), "x": int(c), "y": int(r)})
            # every cell is in the ancillas table: a data home's supplementary id
            # is only ever referenced by a meas line after its qubit was freed,
            # but the id->site mapping must exist for that reference to resolve
            anc_rows.append({"i": int(aid_at[(r, c)]), "x": int(c), "y": int(r)})
    init_rows.sort(key=lambda d: (d["q"], d["x"], d["y"]))
    anc_rows.sort(key=lambda d: (d["i"], d["x"], d["y"]))
    return init_rows, anc_rows


def _components_from_undirected_edges(
    edges: set[tuple[tuple[int, int], tuple[int, int]]],
) -> list[set[tuple[int, int]]]:
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(node: tuple[int, int]) -> tuple[int, int]:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for p, q in edges:
        for node in (p, q):
            if node not in parent:
                parent[node] = node
    for p, q in edges:
        rp, rq = find(p), find(q)
        if rp != rq:
            parent[rq] = rp

    groups: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for node in parent:
        root = find(node)
        groups.setdefault(root, set()).add(node)
    return list(groups.values())


def _infer_xz_string(parts: list[tuple[int, int, str, int]]) -> str:
    """
    From participant grid positions, infer ``meas_X`` (north–south adjacency) vs
    ``meas_Z`` (east–west), possibly as a bracketed list of sub-measurements.

    Deprecated, kept for old readers: pure geometry, so a
    corridor passing a patch's face is reported as a merge, participants with
    no in-set neighbour vanish, and a Hadamard wall is invisible.  The
    authoritative record is the timestep's ``merges`` (``translation.seams``).
    """
    pos = {(y, x) for y, x, _, _ in parts}
    labels = ",".join(f"q{pid}" if kind == "q" else f"a{pid}" for _y, _x, kind, pid in parts)
    if len(pos) <= 1:
        return f"meas[{labels}]"

    ns_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    ew_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for y, x, _, _ in parts:
        for dy, dx in _NEIGH:
            ny, nx = y + dy, x + dx
            if (ny, nx) not in pos:
                continue
            p, q = (y, x), (ny, nx)
            if p > q:
                p, q = q, p
            if ny != y:
                ns_edges.add((p, q))
            else:
                ew_edges.add((p, q))

    if not ns_edges and not ew_edges:
        return f"meas[{labels}]"

    subs: list[tuple[str, set[tuple[int, int]]]] = []
    for comp in _components_from_undirected_edges(ns_edges):
        subs.append(("X", comp))
    for comp in _components_from_undirected_edges(ew_edges):
        subs.append(("Z", comp))

    subs.sort(key=lambda item: (min(item[1])[0], min(item[1])[1], len(item[1])))

    inners: list[str] = []
    for kind, comp in subs:
        sub_parts = [p for p in parts if (p[0], p[1]) in comp]
        sub_labels = ",".join(f"q{pid}" if k == "q" else f"a{pid}" for _y, _x, k, pid in sub_parts)
        inners.append(f"meas_{kind}[{sub_labels}]")

    if len(inners) == 1:
        return inners[0]
    return "[" + ", ".join(inners) + "]"



def _spider_route_cells(grid: ChipGrid, spider_name: str) -> list[tuple[int, int]]:
    """Ancilla corridor + concluding merge patches for ``spider_name`` this snapshot."""
    corridor_tag = path_tag(spider_name)
    base = partial_root(spider_name)
    concluding_tags = {concluding_tag(spider_name), concluding_tag(base)}
    cells: list[tuple[int, int]] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            if grid[r, c].meta.get("qubit_id") is not None:
                continue
            pr = grid[r, c].meta.get("path_route")
            if pr == corridor_tag or pr in concluding_tags:
                cells.append((r, c))
    return cells


def _concluding_groups(grid: ChipGrid) -> dict[str, list[tuple[int, int]]]:
    """Group concluding-patch ancilla coords by spider name."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for r in range(grid.rows):
        for c in range(grid.cols):
            cell = grid[r, c]
            if cell.meta.get("qubit_id") is not None:
                continue
            spider = cell.meta.get("concluding")
            if not spider:
                continue
            groups.setdefault(str(spider), []).append((r, c))
    for coords in groups.values():
        coords.sort(key=lambda t: (t[0], t[1]))
    return groups


def _participant_parts(
    grid: ChipGrid,
    *,
    legs: list[tuple[int, str]] | None = None,
    route_coords: list[tuple[int, int]] | None = None,
    aid_at: dict[tuple[int, int], int],
) -> list[tuple[int, int, str, int]]:
    """``(row, col, kind, id)`` participants sorted by ``(y, x)``."""
    parts: list[tuple[int, int, str, int]] = []
    seen: set[tuple[int, int]] = set()
    if legs:
        for q, _basis in legs:
            coord = _qubit_coord(grid, q)
            if coord is not None and coord not in seen:
                seen.add(coord)
                parts.append((coord[0], coord[1], "q", q))
    for coord in route_coords or ():
        if coord in seen:
            continue
        aid = aid_at.get(coord)
        if aid is None:
            continue
        seen.add(coord)
        parts.append((coord[0], coord[1], "a", aid))
    parts.sort(key=lambda t: (t[0], t[1]))
    return parts


def _qubit_coord(grid: ChipGrid, qid: int) -> tuple[int, int] | None:
    for r in range(grid.rows):
        for c in range(grid.cols):
            q = grid[r, c].meta.get("qubit_id")
            if q is not None and int(q) == qid:
                return (r, c)
    return None


def _zx_vertices(op: dict[str, Any]) -> dict[int, int]:
    """Chip qubit -> the ZX vertex that leg realises (``zx_legs``); empty on a
    record without them (a hand-built schedule), whose entries then carry no ``vertex``."""
    return {int(e[0]): int(e[3]) for e in (op.get("zx_legs") or ())}


def _with_vertex(entry: dict[str, Any], vertices: dict[int, int], name: str) -> dict[str, Any]:
    """``entry`` plus the ZX vertex of its patch ``entry["q"]`` (fail loud if unnamed)."""
    if not vertices:
        return entry
    q = int(entry["q"])
    if q not in vertices:
        raise ValueError(f"{name}: q{q} merges but the record's zx_legs name no vertex for it")
    return {**entry, "vertex": vertices[q]}


def _phases_for_timestep(ops_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``phases``: every phase measurement recorded this timestep -- its patch, basis,
    angle (units of pi, as the IR wrote it) and, with ``zx_legs``, the ZX vertex it
    realises; a gadget-form phase adds the absorbed tip's colour (``angle_basis``)
    and vertex (``tip_vertex``).  The ``meas`` lines carry no angle."""
    out: list[dict[str, Any]] = []
    for op in ops_raw:
        if str(op.get("kind") or "") != "phase_meas":
            continue
        name = op_name(op)
        phase = parse_phase_raw(str(op.get("raw", "")))
        if phase is None:
            raise ValueError(f"phase record {name!r}: raw {op.get('raw')!r} is not meas[meas_B[qN], angle]")
        entry: dict[str, Any] = {
            "spider": name,
            "q": phase.q,
            "basis": phase.basis,
            "angle": phase.angle,
        }
        entry = _with_vertex(entry, _zx_vertices(op), name)
        if op.get("angle_basis"):
            entry["angle_basis"] = str(op["angle_basis"])
            entry["tip_vertex"] = op.get("tip_vertex")
        out.append(entry)
    return out


def _spiders_in_ops(ops_raw: list[dict[str, Any]]) -> set[str]:
    """Spider names (and bases) completed via ``ops_raw`` this timestep."""
    names: set[str] = set()
    for op in ops_raw:
        name = op_name(op)
        names.add(name)
        names.add(partial_root(name))
    return names


# Operation kinds that ARE measurement lines vs. the explicit non-measurement
# skip list. Anything outside both sets fails loud: silently dropping an op
# from the standard schedule hides real routed activity from every consumer.
_MEAS_OP_KINDS = frozenset({"joint_meas", "meas", "phase_meas", CORRIDOR_KIND})
#: no ``move``: a document carrying a removed patch-deformation move fails loud as
#: an unknown kind
_NON_MEAS_OP_KINDS = frozenset({"no_op", "reset"})


def _meas_lines_for_timestep(
    grid: ChipGrid,
    ops_raw: list[dict[str, Any]],
    aid_at: dict[tuple[int, int], int],
    measurement_ids: dict[str, int],
    next_id: int,
) -> tuple[list[str], list[str], int]:
    """One ``meas`` / ``meas_infer_xz`` line per spider completed this timestep.

    Participants come from the operation's own commit-time ``region`` (corridors
    are released at commit, so a partial commit's corridor is not in the
    end-of-timestep snapshot), unioned with the snapshot scrape, which contributes
    the ``concluding <spider>`` merge caps.

    ``no_op`` and ``reset`` ops are not measurement lines (a reset is exported as
    a ``reinits`` entry); any other op that yields no measurement legs is a corrupt record
    and fails loud instead of vanishing.
    """
    meas: list[str] = []
    meas_xz: list[str] = []
    for op in ops_raw:
        name = op_name(op)
        kind = str(op.get("kind") or op.get("name") or "")
        if kind in _NON_MEAS_OP_KINDS:
            continue
        if kind not in _MEAS_OP_KINDS:
            raise ValueError(
                f"op {name!r}: kind {kind!r} is neither a measurement kind "
                f"({sorted(_MEAS_OP_KINDS)}) nor on the explicit non-measurement "
                f"skip list ({sorted(_NON_MEAS_OP_KINDS)}) -- refusing to "
                f"silently drop it from the standard schedule"
            )
        legs = legs_from_raw(str(op.get("raw", "")))
        if not legs:
            raise ValueError(
                f"op {name!r} ({kind}): raw {op.get('raw')!r} parsed to zero "
                f"measurement legs -- a measurement op cannot be silently "
                f"dropped from the standard schedule"
            )
        if name in measurement_ids:
            mid = measurement_ids[name]
        else:
            mid = next_id
            measurement_ids[name] = mid
            next_id += 1

        # commit-time corridor (authoritative) + snapshot scrape (concluding caps);
        # a concluding_merge record measures its corridor AND its kept cell (read out
        # this slice), never the owner's other kept cells
        region_coords = [
            (int(rc[0]), int(rc[1])) for rc in (op.get("region") or ())
        ]
        kept_coords = [(int(k[1]), int(k[2])) for k in (op.get("kept") or ())]
        scraped = _spider_route_cells(grid, str(name)) if kind != CORRIDOR_KIND else []
        parts = _participant_parts(
            grid,
            legs=legs,
            route_coords=[*region_coords, *kept_coords, *scraped],
            aid_at=aid_at,
        )
        if not parts:
            continue
        meas.append(f"{mid}: meas[{','.join(f'q{pid}' if kind == 'q' else f'a{pid}' for _y, _x, kind, pid in parts)}]")
        meas_xz.append(f"{mid}: {_infer_xz_string(parts)}")
    return meas, meas_xz, next_id


def _concluding_meas_lines_for_timestep(
    grid: ChipGrid,
    aid_at: dict[tuple[int, int], int],
    measurement_ids: dict[str, int],
    next_id: int,
    *,
    skip_spiders: set[str],
    skip_cells: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[list[str], list[str], int]:
    """Export concluding-only patches when they appear without a matching completed op.

    ``skip_cells``: kept cells served by a ``concluding_merge`` record --
    idle while they wait, read out by that record's own ``meas`` line -- never a
    concluding-only line."""
    meas: list[str] = []
    meas_xz: list[str] = []
    for spider_name, coords in sorted(_concluding_groups(grid).items()):
        if spider_name in skip_spiders or partial_root(spider_name) in skip_spiders:
            continue
        coords = [c for c in coords if c not in skip_cells]
        if not coords:
            continue
        group_key = f"concluding:{spider_name}"
        if group_key in measurement_ids:
            mid = measurement_ids[group_key]
        else:
            mid = next_id
            measurement_ids[group_key] = mid
            next_id += 1
        parts = _participant_parts(grid, route_coords=coords, aid_at=aid_at)
        if not parts:
            continue
        meas.append(f"{mid}: meas[{','.join(f'q{pid}' if kind == 'q' else f'a{pid}' for _y, _x, kind, pid in parts)}]")
        meas_xz.append(f"{mid}: {_infer_xz_string(parts)}")
    return meas, meas_xz, next_id


def _merges_for_timestep(
    grid: ChipGrid,
    ops_raw: list[dict[str, Any]],
    home_of: dict[int, tuple[int, int]],
    rotated_of=None,
) -> list[dict[str, Any]]:
    """``merges``: the authoritative seam records of every measurement op committed
    this timestep (``seams.op_seams``), tagged with the spider.

    ``home_of`` is every patch's LATEST cell as of this timestep (the caller's
    running map, seeded from ``qubit_cell_map(grid0)``), not this snapshot alone: a
    patch deallocated in the timestep its last op commits is already gone from that
    snapshot, and a seam record must not drop its leg.
    """
    out: list[dict[str, Any]] = []
    for op in ops_raw:
        kind = str(op.get("kind") or op.get("name") or "")
        if kind not in _MEAS_OP_KINDS:
            continue
        name = op_name(op)
        vertices = _zx_vertices(op)
        for seam in op_seams(op, home_of.get, rotated_of):
            seam = _with_vertex(seam, vertices, name)
            # the hub's seam fires now, and so does a one-step leg's (``--kinked-legs``
            # kink, ``--cut-lives`` direct rejoin).
            # Every other leg is a two-step horsman leg whose seam is OFF at the commit
            # timestep (its cap sits adjacent, unmerged) and fires in ``concluding_merges`` at t+1
            out.append({"spider": name, **seam,
                        "seam_on": seam["mechanism"] in ("hub", "kink", "direct")})
    return out


def _corridor_concluding_merges_for_timestep(
    grid: ChipGrid,
    ops_raw: list[dict[str, Any]],
    prev_ops: dict[str, dict[str, Any]],
    ops_by_name: dict[str, dict[str, Any]],
    home_of: dict[int, tuple[int, int]],
    kept_until: dict[tuple[str, tuple[int, int]], int],
    k: int,
    rotated_of=None,
) -> list[dict[str, Any]]:
    """``concluding_merges``: one entry per ``concluding_merge`` record committed THIS
    timestep -- the second section of a two-step leg, read off the record
    (``seams.corridor_seam``) and its owner.

    Every ``concluding`` cell tagged now must be either a settling cap of an op
    committed in the previous timestep, or a kept cell whose corridor lands at or
    after this slice (``kept_until``); anything else is a corrupt document.  Besides
    the ``merges`` keys, each entry carries ``kept`` (the pass-through trunk cell),
    ``corridor`` (the fresh cells), ``exit_face``, ``prepare_basis`` (the corridor's
    product state, conjugate of the merge type), ``slice_offset`` (deferral),
    ``grown_hub`` (always False), ``outcomes`` (the three bits: ``split_sign`` from
    the owner's release, ``merge_bit`` from this merge, ``readout`` of the kept cell)
    and ``frame``: hub flip on ``merge_bit`` and ``split_sign``, target flip on
    ``readout``.  ``split_sign`` flips the hub because the release byproduct acts on
    the hub patch (simulated in stim; ``verify_zx`` cannot tell the two sites apart).

    ``target_flip`` is correct but incomplete: the target correction is
    ``hub_merge xor readout xor corridor_release`` and only ``readout`` is a recorded
    bit, so ``target_flip_incomplete`` names the others rather than letting the slot
    read as whole.  They do not resolve through ``frame_contract.bit_ids``.
    """
    out: list[dict[str, Any]] = []
    committed_now = {op_name(op) for op in ops_raw}
    for cap_name, coords in sorted(_concluding_groups(grid).items()):
        if cap_name in committed_now:
            continue
        settling = prev_ops.get(cap_name) is not None or prev_ops.get(partial_root(cap_name)) is not None
        for cell in coords:
            until = kept_until.get((cap_name, cell))
            if until is not None and until >= k:
                continue
            if settling and until is None:
                continue
            raise ValueError(
                f"concluding cell {cell} of {cap_name!r} at timestep {k} is neither a settling cap of "
                f"the previous timestep nor a kept cell awaiting its concluding_merge "
                f"(corridor slice {until})"
            )
    for op in ops_raw:
        if str(op.get("kind") or "") != CORRIDOR_KIND:
            continue
        name = op_name(op)
        owner_name, q = corridor_owner(name)
        owner = ops_by_name.get(owner_name)
        if owner is None:
            raise ValueError(f"{name}: owner record {owner_name!r} was not committed in an earlier timestep")
        if op.get("group_targets"):
            # ``--group-cross-legs``: ONE entry for a cross-basis GROUP -- one tree, one merge bit
            # (X_K (x) X_T1 ... (x) X_Tk).  Frame roles as for one leg: ``readout`` flips every
            # group target jointly and ``split_sign`` is one hub flip.  ``corridor_group_seam``
            # refuses a walled group or one whose targets are not all plain ``horsman``.
            # NOTE: stim never simulated a cross-basis group; this frame carries over the
            # per-leg physics.
            gseam = corridor_group_seam(op, home_of.get, owner, rotated_of)
            targets = two_step_target_qubits(owner)
            caps = caps_by_leg(owner)
            two_step_caps = sorted({cell for tq in targets for cell in caps.get(tq, ())})
            gq = gseam["qs"]
            # the ZX vertex of every target's leg, keyed like ``ports``
            vertices = _zx_vertices(op)
            unnamed = [t for t in gq if vertices and t not in vertices]
            if unnamed:
                raise ValueError(f"{name}: group targets q{unnamed} merge but the record's zx_legs name no vertex for them")
            gincomplete = ["hub_merge"] + (["corridor_release"] if gseam["corridor"] else [])
            out.append(
                {
                    "spider": owner_name,
                    "corridor_op": name,
                    "q": q,
                    "group_targets": gq,
                    "basis": gseam["basis"],
                    "bases": {str(t): gseam["bases"][t] for t in gq},
                    "ports": {str(t): gseam["ports"][t] for t in gq},
                    "faces": {str(t): gseam["faces"][t] for t in gq},
                    **({"vertices": {str(t): vertices[t] for t in gq}} if vertices else {}),
                    "wall": False,
                    "mechanism": "horsman",
                    "cap": [gseam["kept"]],
                    "kept": gseam["kept"],
                    "corridor": gseam["corridor"],
                    "exit_face": gseam["exit_face"],
                    "prepare_basis": conjugate(gseam["basis"]),
                    "h_blocks": [],
                    "slice_offset": gseam["slice_offset"],
                    "grown_hub": False,
                    "readout_basis": gseam["readout_basis"],
                    "outcomes": {
                        "split_sign": f"release of {owner_name} (owner commit slice)",
                        "merge_bit": f"this concluding merge ({name}): the {len(gq) + 1}-body product",
                        "readout": f"kept cell {gseam['kept']} read out in {gseam['readout_basis']}",
                    },
                    "frame": {
                        "recorded_bit": ["merge_bit"],
                        "hub_flip": ["merge_bit", "split_sign"],
                        "target_flip": ["readout"],
                        "target_flip_on": gq,
                        "target_flip_incomplete": gincomplete,
                    },
                    "correction": {
                        "product_of": [[int(r), int(c)] for r, c in two_step_caps],
                        "cuts": [cut["cells"] for cut in cuts_for(owner) if set(gq) & set(cut["legs"])],
                    },
                }
            )
            continue
        seam = corridor_seam(op, home_of.get, owner, rotated_of)
        targets = two_step_target_qubits(owner)
        caps = caps_by_leg(owner)
        two_step_caps = sorted({cell for tq in targets for cell in caps.get(tq, ())})
        incomplete = ["hub_merge"] + (["corridor_release"] if seam["corridor"] else [])
        out.append(_with_vertex(
            {
                "spider": owner_name,
                "corridor_op": name,
                "q": q,
                "basis": seam["basis"],
                "port": seam["port"],
                "face": seam["face"],
                "wall": seam["wall"],
                "mechanism": seam["mechanism"],
                "cap": [seam["kept"]],
                "kept": seam["kept"],
                "corridor": seam["corridor"],
                "exit_face": seam["exit_face"],
                "prepare_basis": seam["basis"] if seam["wall"] else conjugate(seam["basis"]),
                "h_blocks": [[int(r), int(c)] for _q, r, c in (op.get("h_blocks") or ())],
                "slice_offset": seam["slice_offset"],
                "grown_hub": False,  # corridor_seam refuses a grown-hub concluding merge
                "readout_basis": seam["readout_basis"],
                "outcomes": {
                    "split_sign": f"release of {owner_name} (owner commit slice)",
                    "merge_bit": f"this concluding merge ({name})",
                    "readout": f"kept cell {seam['kept']} read out in {seam['readout_basis']}",
                },
                # the target correction has drivers no record names, so the slot says so:
                # ``hub_merge`` is the first-section merge (the "hub" ``merges`` entry) and
                # ``corridor_release`` is the release of a non-empty corridor.  An EMPTY list
                # would claim completeness.
                "frame": {"recorded_bit": ["merge_bit"], "hub_flip": ["merge_bit", "split_sign"],
                          "target_flip": ["readout"], "target_flip_incomplete": incomplete},
                "correction": {
                    "product_of": [[int(r), int(c)] for r, c in two_step_caps],
                    "cuts": [cut["cells"] for cut in cuts_for(owner) if q in cut["legs"]],
                },
            },
            _zx_vertices(op),
            name,
        ))
    return out


def _refuse_pre_phase_b_concluding_merges(
    grid: ChipGrid,
    ops_raw: list[dict[str, Any]],
    prev_ops: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """``concluding_merges`` of a document with NO ``concluding_merge`` record: always empty.

    Every two-step leg's concluding merge is its own ``concluding_merge`` record, so a
    document without one has no two-step leg and no concluding cell outside the
    slice its owner commits in.  Anything else is an older record format (concluding merge
    read off the owner's seams one slice later) or a corrupt document, and fails loud.
    """
    committed_now = {op_name(op) for op in ops_raw}
    for cap_name, coords in sorted(_concluding_groups(grid).items()):
        if cap_name in committed_now:
            continue
        raise ValueError(
            f"concluding cell(s) {coords[:3]} of {cap_name!r} outlive their commit slice, but the "
            f"document has no concluding_merge record (a pre-Phase-B document, not re-verified)"
        )
    for owner in prev_ops.values():
        targets = two_step_target_qubits(owner)
        if targets:
            raise ValueError(
                f"{op_name(owner)}: two-step leg(s) q{sorted(targets)} but the document has no "
                f"concluding_merge record (a pre-Phase-B document, not re-verified)"
            )
    return []


def kink_time_letters(op: dict[str, Any], slice_: int) -> dict[tuple[int, int], str]:
    """An oriented kink's cells in slice ``slice_`` (0 = its record's timestep, -1 the
    one before) -> its cube's time letter (``kink_path``); ``{}`` for any other record."""
    return {
        (int(r), int(c)): str(cube)[2]
        for r, c, sl, cube in (op.get("kink_path") or ()) if int(sl) == slice_
    }


def kink_columns(op: dict[str, Any]) -> set[tuple[int, int]]:
    """An oriented kink's dip and rise cells: the two consecutive path nodes on one cell."""
    path = op.get("kink_path") or ()
    return {
        (int(a[0]), int(a[1])) for a, b in zip(path, path[1:]) if (a[0], a[1]) == (b[0], b[1])
    }


def _prepare_and_release_for_timestep(
    ops_raw: list[dict[str, Any]], home_of: dict[int, tuple[int, int]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Per joint op committed now: the grown region's product-state PREPARATION, its
    RELEASE at the end of the timestep, and the CUTS the release makes between
    neighbouring caps.

    ``prepare``: every region cell, in the hub-conjugate ``basis``; ``conjugated``
    lists the cells prepared in the OTHER basis -- the H blocks (a walled cell is
    Hadamard-conjugated).  ``release``: "measure onto the concluding region" --
    region minus the cells that persist as this op's TWO-STEP caps (horsman legs:
    the per-target kept cells, ``caps_by_leg``), same basis, same ``conjugated``
    rule for released H blocks.  ``cuts``: the seams between two-step caps of
    DIFFERENT legs, measured in the release basis in the same round so those caps
    end the timestep as separate patches (``cuts_for``).  A joint op with a two-step
    leg but no ``caps`` is an older record format and is refused.

    NOTE: the basis is checked for straight corridors only; for bent corridors it
    is the model's statement, not a verified fact."""
    prepare: list[dict[str, Any]] = []
    release: list[dict[str, Any]] = []
    cuts_out: list[dict[str, Any]] = []
    for op in ops_raw:
        kind = str(op.get("kind") or op.get("name") or "")
        name = op_name(op)
        if kind == CORRIDOR_KIND:
            # second section of a two-step leg: the corridor is prepared in the conjugate
            # of the leg's merge type and released with it; the kept cell is read out in
            # ``readout_basis`` (the hub basis), a separate release entry
            legs = legs_from_raw(str(op["raw"]))
            if not legs:
                raise ValueError(f"{name}: concluding_merge raw lists no legs")
            # merge type on the kept side (hub type up to a walled leg's H block)
            merge_type = conjugate(legs[0][1]) if op.get("h_blocks") else legs[0][1]
            cbasis = conjugate(merge_type)
            corridor = [(int(r), int(c)) for r, c in (op.get("region") or ())]
            cwalls = sorted({(int(r), int(c)) for _q, r, c in (op.get("h_blocks") or ())})
            kept_cells = [(int(k[1]), int(k[2])) for k in (op.get("kept") or ())]
            if corridor:
                prepare.append({"spider": name, "cells": [[r, c] for r, c in corridor], "basis": cbasis,
                                "conjugated": [[r, c] for r, c in cwalls]})
                release.append({"spider": name, "cells": [[r, c] for r, c in corridor], "basis": cbasis,
                                "conjugated": [[r, c] for r, c in cwalls]})
            release.append({"spider": name, "cells": [[r, c] for r, c in kept_cells],
                            "basis": str(op.get("readout_basis") or ""), "conjugated": [], "kept": True})
            continue
        if kind != "joint_meas":
            continue
        basis = conjugate(hub_basis(op))
        region = [(int(r), int(c)) for r, c in (op.get("region") or ())]
        region_set = set(region)
        walls = {(int(r), int(c)) for _q, r, c in (op.get("h_blocks") or ())}
        two_step = two_step_target_qubits(op)
        if two_step and "caps" not in op:
            raise ValueError(
                f"{name}: two-step leg(s) q{sorted(two_step)} but no per-leg caps (a pre-Phase-A "
                f"record, not re-verified)"
            )
        caps = caps_by_leg(op)
        kept = {cell for q in two_step for cell in caps.get(q, ())}
        # ``--kinked-legs``: a kinked leg's t-1 cells are prepared in the PREVIOUS
        # timestep's entry (see build_spider_standard_schedule) and carry on into this
        # one as region material, so they are not prepared again here -- that would cut
        # the pipe -- but they are released with the region as usual.
        kink_cells = {(int(r), int(c)) for _q, r, c in (op.get("kink") or ())}
        prep_cells = [cell for cell in region if cell not in kink_cells]
        prep_conj = sorted((walls & region_set) - kink_cells)
        for cell in prep_conj:
            if cell not in prep_cells:
                raise ValueError(f"{name}: conjugated cell {cell} is not a prepared cell")
        # an ORIENTED kink (``kink_path``): each of its slice-t cells is prepared and
        # released in its own cube's time letter (a closed time face's letter IS its
        # basis), which a dip or a rise may change; the rest of the region keeps the
        # hub's conjugate
        own = kink_time_letters(op, 0)
        released = [cell for cell in region if cell not in kept]
        for letter in sorted({own.get(cell, basis) for cell in region}):
            cells = [cell for cell in prep_cells if own.get(cell, basis) == letter]
            if cells or letter == basis:
                prepare.append(
                    {
                        "spider": name,
                        "cells": [[r, c] for r, c in cells],
                        "basis": letter,
                        "conjugated": [[r, c] for r, c in prep_conj if own.get((r, c), basis) == letter],
                    }
                )
            out = [cell for cell in released if own.get(cell, basis) == letter]
            if out or letter == basis:
                release.append(
                    {
                        "spider": name,
                        "cells": [[r, c] for r, c in out],
                        "basis": letter,
                        "conjugated": [[r, c] for r, c in sorted(walls & set(out))],
                    }
                )
        for cut in cuts_for(op):
            cuts_out.append({"spider": name, **cut, "basis": basis})
    return prepare, release, cuts_out


def build_spider_standard_schedule(
    schedule: RoutingSchedule,
    *,
    qasm_file: str | None = None,
    permutations: list[dict[str, Any]] | None = None,
    hadamard_frame: dict[str, Any] | None = None,
    lives: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the standard-schedule JSON document from a spider routing schedule.

    ``lives`` is the ``lives`` block of this schedule's raw document when the caller
    already built it (``RoutingSchedule.build_schedule_document`` derives it with the
    same ``derive_lives`` call over the same records and ``io``); ``None`` derives it
    here.  Only read when the schedule has an ``io`` block.

    ``hadamard_frame`` is the IR's record of the Hadamards no operation realises
    (delivering lines whose inline-H parity ends odd, and H_BOXes adjacent to an
    input/output boundary) -- what a readout table must still apply. Carried
    verbatim, top-level, like the permutations; written only when the IR had it.

    ``permutations`` are the IR's readout relabels (an identity permutation span
    deleted from the IR).  They ride at the TOP of the document because they say
    how the output register maps onto patches for the whole run.  An empty list
    means nothing was relabelled, which a reader must be able to tell apart from
    a schedule too old to carry the field.
    """
    if not schedule.snapshots:
        raise ValueError("RoutingSchedule has no snapshots; call begin(chip) first.")
    if len(schedule.timestep_operations) != len(schedule.snapshots):
        raise RuntimeError("internal mismatch: snapshots vs timestep_operations")

    grid0 = schedule.snapshots[0]
    aid_at = _build_coord_to_ancilla_index(grid0)
    # every patch's LATEST cell, advanced per timestep below: a patch consumed at k is
    # gone from snapshot k but still where it last was
    home_of = qubit_cell_map(grid0)
    init_rows, anc_rows = _init_and_ancillas_from_grid(grid0, aid_at)

    schedule_out: list[dict[str, Any]] = [
        {
            "t": 0, "init": init_rows, "ancillas": anc_rows, "meas": [], "meas_infer_xz": [],
            "merges": [], "concluding_merges": [], "prepare": [], "release": [],
        }
    ]
    w, h = int(grid0.cols), int(grid0.rows)
    measurement_ids: dict[str, int] = {}
    next_id = 1
    # the slices that carry a ``reinits`` entry: each one's old life needs a ``readouts``
    # entry, which only a schedule with an ``io`` block can date (after the loop)
    reinit_slices: list[int] = []
    # the ops committed in the PREVIOUS timestep, by spider name and by
    # base name, so a cap present now can be tied to the op whose second merge
    # it performs (a cap lives at most one slice past its commit -- validate_routed
    # ``_check_caps`` -- so "previous timestep" is exact).
    prev_ops: dict[str, dict[str, Any]] = {}
    # every op by exact record name (owner lookup for corridor records) and how
    # long each kept cell legitimately stays tagged
    ops_by_name: dict[str, dict[str, Any]] = {}
    kept_until = corridor_kept_until(
        (k, op) for k in range(1, len(schedule.snapshots)) for op in schedule.timestep_operations[k]
    )
    has_corridors = bool(kept_until) or any(
        str(op.get("kind") or "") == CORRIDOR_KIND
        for k in range(1, len(schedule.snapshots)) for op in schedule.timestep_operations[k]
    )
    corridor_kept_cells = frozenset(cell for _owner, cell in kept_until)
    # a rotated birth keeps its orientation for life (``births.rotated_births``)
    _rotated = rotated_births({"births": b} for b in schedule.timestep_births)
    rotated_of = lambda q: int(q) in _rotated  # noqa: E731

    for k in range(1, len(schedule.snapshots)):
        grid = schedule.snapshots[k]
        ops_raw = schedule.timestep_operations[k]
        placed_now = qubit_cell_map(grid)
        home_of = {**home_of, **placed_now}
        meas, meas_xz, next_id = _meas_lines_for_timestep(
            grid,
            ops_raw,
            aid_at,
            measurement_ids,
            next_id,
        )
        extra_meas, extra_xz, next_id = _concluding_meas_lines_for_timestep(
            grid,
            aid_at,
            measurement_ids,
            next_id,
            skip_spiders=_spiders_in_ops(ops_raw),
            skip_cells=corridor_kept_cells,
        )
        meas.extend(extra_meas)
        meas_xz.extend(extra_xz)
        entry: dict[str, Any] = {"t": k, "meas": meas, "meas_infer_xz": meas_xz}
        # the seams the router DECLARED, one record per merged leg: patch, its own
        # Pauli, the port cell and face, whether the seam is a Hadamard wall, and
        # whether it is the hub or a (two-step) leg.  This, not ``meas`` /
        # ``meas_infer_xz``, is what a circuit builder or decoder should consume.
        entry["merges"] = _merges_for_timestep(grid, ops_raw, home_of, rotated_of)
        # ... and the SECOND step of every two-step leg: the concluding merge through the
        # concluding cap (the per-target ancilla) with the target patch, after the
        # commit.  Its readout is the cap's ``meas`` line above.
        entry["concluding_merges"] = (
            _corridor_concluding_merges_for_timestep(grid, ops_raw, prev_ops, ops_by_name, home_of, kept_until, k, rotated_of)
            if has_corridors
            else _refuse_pre_phase_b_concluding_merges(grid, ops_raw, prev_ops)
        )
        # the grown region's preparation, its release/split, and the cuts between
        # neighbouring caps (see helper). ``cuts`` is written only when non-empty.
        entry["prepare"], entry["release"], cuts = _prepare_and_release_for_timestep(ops_raw, home_of)
        if cuts:
            entry["cuts"] = cuts
        # boundary-type labels of every two-step cap after the release and cuts, with
        # whether the cap is a logical qubit with whole cell edges ("whole"), only with
        # mid-edge corners ("mid-edge": distance degraded) or not at all ("impossible").
        # Written only when non-empty.
        labels = [
            {"spider": op_name(op), "background": conjugate(hub_basis(op)), "caps": caps}
            for op in ops_raw
            if str(op.get("kind") or "") == "joint_meas"
            for caps in [cap_labels(op, home_of.get)]
            if caps
        ]
        if labels:
            entry["labels"] = labels
        prev_ops = {}
        for op in ops_raw:
            if str(op.get("kind") or op.get("name") or "") in _MEAS_OP_KINDS:
                name = op_name(op)
                prev_ops[name] = op
                prev_ops.setdefault(partial_root(name), op)
                ops_by_name[name] = op
        # Hadamard walls: a leg whose pipe carries a domain wall keeps its patch's own
        # basis, so the geometry-inferred bases above cannot show it.  The wall cells
        # per spider keep the CZ-vs-CNOT distinction (no qubit or face here;
        # ``merges[*].wall`` carries the seam).  Written only when non-empty.
        walls = [
            [op_name(op), int(r), int(c)]
            for op in ops_raw
            for _q, r, c in (op.get("h_blocks") or ())
        ]
        if walls:
            entry["walls"] = walls
        # Wire timeline breaks: the fresh patch's preparation takes no timestep, so it
        # appears only here, on the op it precedes: [spider, chip qubit, preparation
        # basis of the new patch life].  The OLD life's readout is NOT dated here: it is
        # a ``readouts`` entry in the slice of that life's last record (after the loop).
        # Written only when non-empty.
        reinits = [
            [op_name(op), int(q), str(i_b)]
            for op in ops_raw
            for q, _t_b, i_b in (op.get("reinit") or ())
        ]
        if reinits:
            entry["reinits"] = reinits
            reinit_slices.append(k)
        # the phase measurements and their angles (only when non-empty)
        phases = _phases_for_timestep(ops_raw)
        if phases:
            entry["phases"] = phases
        # ``kept_hadamard``: a walled two-step leg's H block is a transversal H on its kept
        # cell at the start of the concluding merge's slice (between the release and the merge)
        for op in ops_raw:
            if str(op.get("kind") or "") == CORRIDOR_KIND and op.get("kept_hadamard"):
                for _q, r, c in op.get("kept") or ():
                    entry.setdefault("kept_hadamards", []).append({"spider": op_name(op), "cell": [int(r), int(c)]})
        # ``--kinked-legs``: the kink of a leg committed at k is prepared at k-1 -- the
        # pipe dips one timestep back to change its boundary type -- in the region's
        # basis (an H block among them keeps the region's conjugation rule).
        for op in ops_raw:
            kink = op.get("kink") or ()
            if not kink or str(op.get("kind") or "") != "joint_meas":
                continue
            if op.get("kink_path"):
                # an ORIENTED kink (``routing.kink_route``): every t-1 cell is prepared at
                # k-1 in its cube's time letter; the dip and rise columns carry on into k,
                # every other t-1 cell is measured out at the end of k-1 in that letter;
                # the H block, if any, is the time pipe into ``kink_hadamards``' cell
                prev_letters = kink_time_letters(op, -1)
                columns = kink_columns(op)
                for letter in sorted(set(prev_letters.values())):
                    cells = sorted(c for c, x in prev_letters.items() if x == letter)
                    schedule_out[k - 1]["prepare"].append(
                        {"spider": op_name(op), "cells": [[r, c] for r, c in cells], "basis": letter,
                         "conjugated": [], "kink": True}
                    )
                    out = [cell for cell in cells if cell not in columns]
                    if out:
                        schedule_out[k - 1]["release"].append(
                            {"spider": op_name(op), "cells": [[r, c] for r, c in out], "basis": letter,
                             "conjugated": [], "kink": True}
                        )
                h_at = int(op.get("kink_hadamard", -1))
                if h_at >= 0:
                    r, c, sl, _cube = op["kink_path"][h_at]
                    entry.setdefault("kink_hadamards", []).append(
                        {"spider": op_name(op), "cell": [int(r), int(c)],
                         "into": "t" if int(sl) == 0 else "t-1"}
                    )
                continue
            kcells = sorted({(int(r), int(c)) for _q, r, c in kink})
            kwalls = {(int(r), int(c)) for _q, r, c in (op.get("h_blocks") or ())}
            schedule_out[k - 1]["prepare"].append(
                {
                    "spider": op_name(op),
                    "cells": [[r, c] for r, c in kcells],
                    "basis": conjugate(hub_basis(op)),
                    "conjugated": [[r, c] for r, c in kcells if (r, c) in kwalls],
                    "kink": True,
                }
            )
        schedule_out.append(entry)

    # End-of-life readouts.  A patch life that ends in a readout is read out in the slice
    # of its LAST RECORD (``lives[*].end.t``): a single-patch readout takes no timestep,
    # so its bit is known when that operation finishes -- not at the next life's
    # ``reinits`` entry, which carries only the fresh preparation.  One entry per such
    # life, in that slice: the patch, its life, the readout basis, the vertex the bit
    # lands on and the record the readout follows.  Written only when non-empty.
    lives_block: list[dict[str, Any]] | None = None
    if schedule.io is not None:
        lives_block = lives if lives is not None else derive_lives(schedule.timestep_operations, schedule.io)
        for life in lives_block:
            end = life["end"]
            if end["kind"] != "readout":
                continue
            schedule_out[int(end["t"])].setdefault("readouts", []).append(
                {"q": int(life["q"]), "line": str(life["line"]), "life": int(life["life"]),
                 "basis": end["basis"], "vertex": end["vertex"], "after": end["op"]}
            )
    elif reinit_slices:
        raise ValueError(
            f"timestep(s) {reinit_slices} start a fresh patch life (reinit), but the schedule "
            "has no io block, so the old life's readout cannot be dated (its lives cannot "
            "be derived); a standard schedule must not drop a readout"
        )

    doc: dict[str, Any] = {
        "qasm_file": qasm_file if qasm_file else "unknown.qasm",
        # the fields of schema 9 are documented in docs/ir/01_FIELDS.md
        "schema_version": 9,
        "source_tool": "zx_spider",
        # Read this BEFORE the schedule: "q2->q1" means the state written in as
        # input q2 is delivered at output slot q1; the decoder applies the relabel.
        "output_permutation": [
            f"q{r['from_input']}->q{r['delivers_output']}"
            for r in (permutations or [])
            if r.get("from_input") is not None
        ],
        "output_permutation_detail": list(permutations or []),
        "chip": {"l": max(1, w), "w": max(1, h)},
        "time_step_count": len(schedule_out),
        "schedule": schedule_out,
    }
    if hadamard_frame is not None:
        doc["hadamard_frame"] = hadamard_frame
    if getattr(schedule, "zx_equivalence", None) is not None:
        # ZX_FAILED: routing continued past a failed compile-time equivalence proof.
        # The standard schedule is the document that travels, so it carries the marker
        # too: an unproven schedule must not look like a proven one.
        doc["zx_equivalence"] = dict(schedule.zx_equivalence)
    if schedule.io is not None:
        doc["io"] = json.loads(json.dumps(schedule.io))
        doc["lives"] = lives_block
    return doc



def translate_spiders(
    schedule: RoutingSchedule,
    *,
    qasm_file: str | None = None,
    out_path: Path | str | None = None,
    permutations: list[dict[str, Any]] | None = None,
    hadamard_frame: dict[str, Any] | None = None,
    lives: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert a spider routing schedule to standard-schedule JSON (optionally write)."""
    payload = build_spider_standard_schedule(
        schedule, qasm_file=qasm_file, permutations=permutations, hadamard_frame=hadamard_frame,
        lives=lives,
    )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


__all__ = ["translate_spiders", "build_spider_standard_schedule"]
