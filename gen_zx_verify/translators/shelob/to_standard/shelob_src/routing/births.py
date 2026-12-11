"""``--cut-lives`` births: a temporary patch placed on a free cell of the live chip.

A cut life's head starts on a temporary patch R while its predecessor still holds the
home patch D (``shelob_zx.walk_layering._temporary_lives``).  The IR gives each such
line a private chip index past the packed tracks (``lines[label]["temporary"]``), so
the chip is sized and placed exactly as without cuts; R is BORN here, at the line's
first operation, on a cell the chip already has and nothing uses:

* vacant -- no patch, no owner, no route tag, not reserved for this slice;
* not on the chip border and not 4-adjacent to any patch: an interior junction or an
  unused patch slot of the sparse lattice, never a corridor cell beside a patch (that
  would close the patch's port);
* offering a port for every basis the line measures in (``patch_sides_at``).

Among those the cell nearest the home patch is chosen (Manhattan distance), then the
one nearest the op's other legs.  A fresh patch may be prepared either way round: the
router tries both orientations (``rotated``: X on e/w, Z on n/s) and keeps the one its
first op routes better from (``spider_router._birth_temporaries``).  R is read out at
its rejoin and freed by the ordinary last-use deallocation; its index is never reused.

A birth is tentative until the slice ends: the router keeps it only if a record of
that slice, or a spider still growing, names the qubit (``confirm``), and otherwise
takes it back without a trace (``unallocate_patch``).  Kept births are written on
the slice (``births``: ``[q, row, col]``, or ``[q, row, col, 1]`` for a rotated patch) so
the validators can tell a born patch from one appearing out of nowhere, and every
reader knows its orientation (``rotated_births``).
"""

from __future__ import annotations

from collections.abc import Iterable

from translators.shelob.to_standard.shelob_src import settings as _settings
from translators.shelob.to_standard.shelob_src.helpers.chip_object import (
    ChipGrid,
    inferred_patch_owner,
    release_patch_owner,
    require_patch_claim,
)
from translators.shelob.to_standard.shelob_src.helpers.initialize_chip import occupied_patch_cells, patch_sides_at
from translators.shelob.to_standard.shelob_src.helpers.routing_helper import qubit_cell_map

Coord = tuple[int, int]
# The birth distance and free-room preference are run settings (``--birth-min-distance``,
# ``--birth-free-room``; defaults from the adder sweep with one cut per merge
# and a 2-layer rejoin wait), read when a birth is placed.


def _manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _sides_for(basis: str, sides: tuple[str, str]) -> str:
    return sides[0] if basis == "X" else sides[1]


def birth_cell(
    chip: ChipGrid,
    *,
    home: Coord,
    partners: Iterable[Coord],
    bases: Iterable[str],
    reserved: set[Coord] | frozenset[Coord] = frozenset(),
    later: Iterable[Coord] = (),
    prev_free: frozenset[Coord] = frozenset(),
    two_sided: Iterable[str] = (),
    kind: str = "clifford",
) -> Coord | None:
    """The cell to birth a temporary patch on (module docstring), or ``None``.

    ``two_sided``: bases the line takes a PHASE measurement in.  A cell offering both
    faces of such a basis ranks first: a phase->CZ merge's phase spider does its joint
    through one face and routes its phase measurement out of the other in the same
    timestep, and a single face makes the phase op wait."""
    run = _settings.current()
    birth_min, birth_free = run.birth_min_distance, run.birth_free_room
    occupied = occupied_patch_cells(chip)
    partners = list(partners)
    later = list(later)
    two_sided = sorted(set(two_sided))
    bases = sorted(set(bases) | set(two_sided))
    best: tuple | None = None
    for r in range(1, chip.rows - 1):
        for c in range(1, chip.cols - 1):
            coord = (r, c)
            if coord in reserved or coord in chip.illegal_cells or coord in occupied:
                continue
            cell = chip[coord]
            if (cell.meta.get("qubit_id") is not None or inferred_patch_owner(cell) is not None
                    or cell.meta.get("path_route") or cell.meta.get("home") is not None):
                continue
            if any((r + dr, c + dc) in occupied for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                continue
            sides = patch_sides_at(chip, coord, occupied=occupied)
            if any(not _sides_for(b, sides) for b in bases):
                continue
            d_home = _manhattan(coord, home)
            d_near = min([d_home] + [_manhattan(coord, p) for p in partners + later])
            # --birth-min-distance: keep at least this far from the home patch and
            # the op's other patches, so the corridor to each is long enough to kink
            short = max(0, birth_min - d_near)
            # --birth-free-room: prefer room to kink -- cells within two steps
            # that were free in the previous slice
            room = 0
            if birth_free and prev_free:
                room = -sum(1 for dr in range(-2, 3) for dc in range(-2, 3)
                            if abs(dr) + abs(dc) <= 2 and (r + dr, c + dc) in prev_free)
            one_face = sum(1 for b in two_sided if len(_sides_for(b, sides)) < 2)
            key = (one_face, short, room, d_home, sum(_manhattan(coord, p) for p in partners), coord)
            if best is None or key < best:
                best = key
    return None if best is None else best[-1]


def rotated_births(steps: Iterable[dict]) -> frozenset[int]:
    """The chip qubits of a schedule's ROTATED births (``[q, row, col, 1]``).  A born
    patch keeps its orientation for its whole life and its index is never reused, so
    this one set answers ``rotated_of`` for every slice; every other patch is
    unrotated."""
    return frozenset(
        int(b[0]) for step in steps for b in (step.get("births") or ())
        if len(b) > 3 and int(b[3])
    )


def allocate_patch(chip: ChipGrid, q: int, coord: Coord, *, line_label: str, rotated: bool = False) -> None:
    """Put a patch for chip qubit ``q`` on the vacant cell ``coord``: exactly what
    ``initialize_chip`` writes for a placed qubit, sides computed for the chip as it
    is now (``rotated``: X boundary on e/w, Z on n/s).  Fails loud if ``q`` already
    has a patch or the cell is not vacant."""
    if q in qubit_cell_map(chip):
        raise ValueError(f"birth of q{q} ({line_label}): it already has a patch at {qubit_cell_map(chip)[q]}")
    cell = chip[coord]
    owner = inferred_patch_owner(cell)
    if owner is not None or cell.meta.get("path_route") or coord in chip.illegal_cells:
        raise ValueError(f"birth of q{q} ({line_label}): {coord} is not vacant (owner {owner}, status {cell.status!r})")
    require_patch_claim(chip, coord, "qubit", f"q{q}")
    cell.status = f"init: {line_label}"
    cell.meta["qubit_id"] = int(q)
    cell.meta["line_label"] = str(line_label)
    if rotated:
        cell.meta["rotated"] = True
    cell.meta["X_side"], cell.meta["Z_side"] = patch_sides_at(chip, coord, rotated)


def unallocate_patch(chip: ChipGrid, q: int) -> Coord:
    """Take back a birth no record confirmed: the cell is left as a never-used cell."""
    coord = qubit_cell_map(chip).get(q)
    if coord is None:
        raise ValueError(f"cannot revert the birth of q{q}: it has no patch")
    cell = chip[coord]
    release_patch_owner(chip, coord, expected=("qubit", f"q{q}"))
    for key in ("qubit_id", "line_label", "schedule_role", "X_side", "Z_side", "rotated"):
        cell.meta.pop(key, None)
    cell.status = "·"
    return coord
