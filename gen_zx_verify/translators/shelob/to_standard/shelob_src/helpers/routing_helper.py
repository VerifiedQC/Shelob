"""Chip-space helpers for routing: qubit placement, ports, sides, and blocked cells."""

from __future__ import annotations

from translators.shelob.to_standard.shelob_src.helpers.chip_object import ChipGrid
from translators.shelob.to_standard.shelob_src.routing.spider_schedule import meas_basis
from translators.shelob.to_standard.shelob_src.translation.seams import patch_face_axis

Coord = tuple[int, int]

# Grid offset of the neighbour on each compass side.
_SIDE_DELTA: dict[str, tuple[int, int]] = {
    "n": (-1, 0),
    "s": (1, 0),
    "e": (0, 1),
    "w": (0, -1),
}

def _allowed_neighbors(cell: Coord, side_str: str) -> set[Coord]:
    """Coords of grid neighbors reachable from ``cell`` via the listed compass sides."""
    r, c = cell
    out: set[Coord] = set()
    for ch in side_str.lower():
        delta = _SIDE_DELTA.get(ch)
        if delta is None:
            continue
        out.add((r + delta[0], c + delta[1]))
    return out


def qubit_cell_map(chip: ChipGrid) -> dict[int, Coord]:
    """``{qubit id: cell}`` for every data-qubit patch on the chip."""
    out: dict[int, Coord] = {}
    for rc, cell in chip.iter_cells():
        qid = cell.meta.get("qubit_id")
        if qid is not None:
            out[int(qid)] = rc
    return out


def patch_basis_axis(chip: ChipGrid, coord: Coord, basis: str) -> str:
    """``"ns"`` / ``"ew"``: the faces of the patch at ``coord`` that carry its ``basis`` boundary.

    X on n/s and Z on e/w unless ``meta["rotated"]`` is set.  ``X_side``/``Z_side`` cannot
    answer this: they list only the sides that currently have a usable neighbour.
    """
    # ``births.allocate_patch`` sets ``meta["rotated"]`` for a patch born rotated.
    return patch_face_axis(basis, bool(chip[coord].meta.get("rotated")))

def leg_ports(
    chip: ChipGrid,
    cell: Coord,
    meas: str,
    blocked: set[Coord] | frozenset[Coord],
) -> list[Coord]:
    """Free, in-bounds neighbours of ``cell`` on the faces that match ``meas``'s basis."""
    key = f"{meas_basis(meas)}_side"
    side_str = chip[cell].meta.get(key, "") or ""
    ports: list[Coord] = []
    for nb in _allowed_neighbors(cell, side_str):
        r, c = nb
        if not (0 <= r < chip.rows and 0 <= c < chip.cols):
            continue
        if nb in blocked:
            continue
        if chip[nb].meta.get("qubit_id") is not None:
            continue
        ports.append(nb)
    return ports

def side_neighbors(chip: ChipGrid, cell: Coord, side_key: str) -> set[Coord]:
    """Neighbours of ``cell`` on ``side_key``'s sides that routing may actually use.

    Filters by the :class:`RoutingRegion` as well as grid bounds, so a patch on the
    lattice edge never offers a neighbour the region forbids (a port that can never open).
    """
    side_str = chip[cell].meta.get(side_key, "") or ""
    return {
        nb
        for nb in _allowed_neighbors(cell, side_str)
        if 0 <= nb[0] < chip.rows and 0 <= nb[1] < chip.cols
        and nb not in chip.illegal_cells
    }

def cells_with_meta(chip: ChipGrid, key: str) -> set[Coord]:
    """Cells whose ``meta[key]`` is set (present and not None)."""
    return {rc for rc, cell in chip.iter_cells() if cell.meta.get(key) is not None}


def routing_blocked(
    chip: ChipGrid,
    reserved: set[Coord] | frozenset[Coord],
    *,
    leg_concluding_blocks: dict[int, set[Coord]] | None = None,
) -> set[Coord]:
    """Cells pathfinding may not enter.

    Pass-by model: a corridor may run *adjacent* to any data qubit without merging
    it, so we only forbid stepping onto the data-qubit cells themselves and onto
    cells reserved by other spiders' regions. Adjacency to a co-leg's (or any)
    boundary is allowed; the merge is declared only where a leg reaches its own
    correct-side port.

    Concluding caps (on-chip or planned for the current spider) are always hard
    blocks.  ``chip.illegal_cells`` (outside the routing region) is the one static term;
    including it here means every caller that passes this set as ``blocked`` respects
    the region.  The BFS also takes it explicitly, in case a caller forgets.
    """
    planned: set[Coord] = set()
    for block in (leg_concluding_blocks or {}).values():
        planned |= block

    # One grid pass for all per-cell tests: whole-chip rescans dominate routing time
    # on large chips.
    blocked: set[Coord] = set()
    for rc, cell in chip.iter_cells():
        meta = cell.meta
        if meta.get("qubit_id") is not None:          # data qubit cells
            blocked.add(rc)
            continue
        if meta.get("concluding") is not None:        # cells_with_meta(chip, "concluding")
            blocked.add(rc)
            continue

    return blocked | set(reserved) | planned | set(chip.illegal_cells)

# --kinked-legs: a one-step leg's corridor needs the merge-side axis and the axis
# of a grid step.
def step_axis(a: Coord, b: Coord) -> str | None:
    """``ns`` or ``ew`` for an orthogonal grid step; ``None`` if not a neighbor."""
    ar, ac = a
    br, bc = b
    if ar == br and ac != bc:
        return "ew"
    if ac == bc and ar != br:
        return "ns"
    return None


def meas_side_axis(chip: ChipGrid, qubit_coord: Coord, meas: str) -> str:
    """``ns`` or ``ew``: compass axis of this leg's allowed merge side(s)."""
    key = f"{meas_basis(meas)}_side"
    raw = chip[qubit_coord].meta.get(key)
    if raw is None:
        # MISSING is the pre-``initialize_chip`` cell default (``ChipCell`` installs
        # both keys by ``setdefault``), so the convention is the right answer.
        raw = patch_basis_axis(chip, qubit_coord, "X" if key == "X_side" else "Z")
    side_str = str(raw).lower()
    if not side_str:
        # PRESENT but EMPTY is a different thing entirely: ``_coupling_sides`` found no
        # usable neighbour on this axis, so the patch has no port in this basis at all.
        # Falling back to the convention here would hand the router an axis it cannot
        # merge on -- a silent wrong answer exactly where a loud one is wanted.
        # ``validate_layout`` makes this unreachable for any track that declares the
        # basis, so reaching it means the layout is invalid for this circuit.
        raise ValueError(
            f"patch at {qubit_coord} has {key}='' -- it has no port on that axis, so "
            f"{meas} cannot be routed to it; the layout is invalid for this circuit"
        )
    if ("n" in side_str or "s" in side_str) and not ("e" in side_str or "w" in side_str):
        return "ns"
    if ("e" in side_str or "w" in side_str) and not ("n" in side_str or "s" in side_str):
        return "ew"
    return patch_basis_axis(chip, qubit_coord, "X" if key == "X_side" else "Z")


def grid_neighbors(coord: Coord) -> list[Coord]:
    """The four orthogonal neighbours of ``coord`` (not bounds-checked)."""
    r, c = coord
    return [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]


def connected_components(cells) -> list[frozenset[Coord]]:
    """The 4-connected components of ``cells``, largest first, then by smallest cell.

    The shared flood fill for every "is this one patch?" check.  The order is
    deterministic so reports and documents built from it are byte-stable.
    """
    remaining = {(int(r), int(c)) for r, c in cells}
    out: list[frozenset[Coord]] = []
    while remaining:
        seed = min(remaining)
        stack = [seed]
        seen = {seed}
        while stack:
            cur = stack.pop()
            for nb in grid_neighbors(cur):
                if nb in remaining and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        remaining -= seen
        out.append(frozenset(seen))
    out.sort(key=lambda comp: (-len(comp), min(comp)))
    return out
