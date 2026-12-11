
from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Iterator, TextIO, overload


Coord = tuple[int, int]
PatchOwner = dict[str, str]
PATCH_OWNER_KEY = "patch_owner"
LIVE_OWNER_KINDS = frozenset({
    "qubit",
    "pathing",
    "concluding",
})


@dataclass(frozen=True)
class RoutingRegion:
    """The cells routing may use: the qubit lattice's bounding box, grown by a margin.

    The margin is ``initialize_chip._EDGE_CORRIDOR_MARGIN``.  Without this boundary a
    route could wander into any surplus between the lattice and the grid edge (an
    explicit grid larger than the lattice), inflating ``spacetime_volume``, which is
    computed over the used bounding box.

    A rectangle, not a per-patch halo: placement is row-major and truncates, so the
    placed set is a full rectangle plus one partial trailing row, and a halo would leave
    interior holes at the unused slots that block otherwise-routable paths.

    Bounds are inclusive.  ``None`` in place of a region means no boundary (a chip built
    by hand; ``initialize_chip`` always sets one).
    """

    row_lo: int
    row_hi: int
    col_lo: int
    col_hi: int

    def __post_init__(self) -> None:
        if self.row_lo > self.row_hi or self.col_lo > self.col_hi:
            raise ValueError(
                f"empty routing region: rows {self.row_lo}..{self.row_hi}, "
                f"cols {self.col_lo}..{self.col_hi}"
            )

    def contains(self, cell: Coord) -> bool:
        r, c = cell
        return self.row_lo <= r <= self.row_hi and self.col_lo <= c <= self.col_hi

    def perimeter(self) -> set[Coord]:
        """The region's outer ring: what "the chip edge" means under a region.

        Phase measurements route to the chip edge for magic-state interaction; the grid's
        own outer ring could lie outside the region and so be unreachable.
        """
        rows = range(self.row_lo, self.row_hi + 1)
        cols = range(self.col_lo, self.col_hi + 1)
        ring = {(self.row_lo, c) for c in cols} | {(self.row_hi, c) for c in cols}
        return ring | {(r, self.col_lo) for r in rows} | {(r, self.col_hi) for r in rows}

    def illegal_cells(self, rows: int, cols: int) -> frozenset[Coord]:
        """Every grid cell outside the region. Static, so a caller computes it once."""
        return frozenset(
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if not self.contains((r, c))
        )


def _owner(kind: str, name: str) -> PatchOwner:
    if kind not in LIVE_OWNER_KINDS:
        raise ValueError(f"unknown patch owner kind {kind!r}")
    return {"kind": kind, "name": str(name)}


def _owner_tuple(owner: object) -> tuple[str, str] | None:
    if not isinstance(owner, dict):
        return None
    kind = owner.get("kind")
    name = owner.get("name")
    if kind in LIVE_OWNER_KINDS and name is not None:
        return str(kind), str(name)
    return None


def patch_owner(cell: "ChipCell") -> tuple[str, str] | None:
    """Authoritative live physical owner of this patch, if one is claimed."""
    return _owner_tuple(cell.meta.get(PATCH_OWNER_KEY))


def legacy_patch_owner(cell: "ChipCell") -> tuple[str, str] | None:
    """Owner implied by the per-role keys (``concluding``, ``pathing``, ``qubit_id``), ignoring ``patch_owner``."""
    concluding = cell.meta.get("concluding")
    if concluding is not None:
        return "concluding", str(concluding)
    pathing = cell.meta.get("pathing")
    if pathing is not None:
        return "pathing", str(pathing)
    qubit = cell.meta.get("qubit_id")
    if qubit is not None:
        return "qubit", f"q{qubit}"
    return None


def inferred_patch_owner(cell: "ChipCell") -> tuple[str, str] | None:
    """Authoritative owner, falling back to the per-role keys for unclaimed cells."""
    explicit = patch_owner(cell)
    if explicit is not None:
        return explicit
    return legacy_patch_owner(cell)


def claim_patch(
    chip: "ChipGrid",
    coord: Coord,
    kind: str,
    name: str,
) -> bool:
    """Claim one patch for exactly one live physical use."""
    cell = chip[coord]
    new_owner = (kind, str(name))
    existing = inferred_patch_owner(cell)
    if existing is not None and existing != new_owner:
        return False
    cell.meta[PATCH_OWNER_KEY] = _owner(kind, str(name))
    return True


def require_patch_claim(
    chip: "ChipGrid",
    coord: Coord,
    kind: str,
    name: str,
) -> None:
    """Claim a patch or raise with the conflicting live owner."""
    if claim_patch(chip, coord, kind, name):
        return
    existing = inferred_patch_owner(chip[coord])
    raise ValueError(
        f"patch {coord} already holds {existing[0]}:{existing[1]}; "
        f"cannot also hold {kind}:{name}"
    )


def release_patch_owner(
    chip: "ChipGrid",
    coord: Coord,
    *,
    expected: tuple[str, str] | None = None,
    kinds: set[str] | frozenset[str] | None = None,
) -> None:
    """Release the authoritative live owner when it matches the requested scope."""
    cell = chip[coord]
    current = patch_owner(cell)
    if current is None:
        return
    if expected is not None and current != expected:
        return
    if kinds is not None and current[0] not in kinds:
        return
    cell.meta.pop(PATCH_OWNER_KEY, None)


def validate_patch_ownership(chip: "ChipGrid") -> None:
    """Fail if the per-role keys disagree with the single-owner ``patch_owner`` field."""
    for r in range(chip.rows):
        for c in range(chip.cols):
            cell = chip[r, c]
            explicit = patch_owner(cell)
            legacy = legacy_patch_owner(cell)
            if explicit is None or legacy is None or explicit == legacy:
                continue
            raise ValueError(
                f"patch {(r, c)} owner mismatch: patch_owner={explicit}, "
                f"legacy_metadata={legacy}"
            )


@dataclass
class ChipCell:
    """One chip patch: a display ``status`` plus a ``meta`` dict (X/Z boundary sides, roles)."""

    status: str = "·"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.meta.setdefault("X_side", "ns")
        self.meta.setdefault("Z_side", "ew")

class ChipGrid:
    """Dense ``rows × cols`` grid of :class:`ChipCell`."""

    def __init__(
        self,
        rows: int,
        cols: int,
        cell_factory: Callable[[int, int], ChipCell] | None = None,
        *,
        region: RoutingRegion | None = None,
        illegal_cells: frozenset[Coord] | None = None,
    ) -> None:
        if rows < 1 or cols < 1:
            raise ValueError(f"rows and cols must be >= 1, got {rows}×{cols}")
        make = cell_factory or (lambda _r, _c: ChipCell())
        self._grid: list[list[ChipCell]] = [
            [make(r, c) for c in range(cols)] for r in range(rows)
        ]
        # The routing boundary, or None on a hand-built chip.  It is static geometry,
        # so a leg blocked by it is blocked, not waiting for an obstruction to clear.
        self.region: RoutingRegion | None = region
        # A pure function of (region, rows, cols); ``copy()`` passes it in rather than
        # rebuilding it.
        self.illegal_cells: frozenset[Coord] = (
            illegal_cells
            if illegal_cells is not None
            else (region.illegal_cells(rows, cols) if region is not None else frozenset())
        )


    @property
    def rows(self) -> int:
        return len(self._grid)

    @property
    def cols(self) -> int:
        return len(self._grid[0])

    @overload
    def __getitem__(self, row: int) -> list[ChipCell]: ...

    @overload
    def __getitem__(self, row: tuple[int, int]) -> ChipCell: ...

    def __getitem__(self, row: int | tuple[int, int]) -> list[ChipCell] | ChipCell:
        """``grid[r]`` is row ``r``; ``grid[r, c]`` is one cell."""
        if isinstance(row, tuple):
            r, c = row
            return self._grid[r][c]
        return self._grid[row]


    def __setitem__(self, rc: tuple[int, int], cell: ChipCell) -> None:
        r, c = rc
        self._grid[r][c] = cell

    def iter_cells(self) -> "Iterator[tuple[Coord, ChipCell]]":
        """Every ``((r, c), cell)`` in row-major order, without a ``__getitem__`` call per cell.

        Whole-chip scans run many times per route, so the per-cell call overhead matters.
        """
        for r, row in enumerate(self._grid):
            for c, cell in enumerate(row):
                yield (r, c), cell

    def cell(self, row: int, col: int) -> ChipCell:
        """Bounds-checked access."""
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError(f"({row}, {col}) out of bounds for {self.rows}×{self.cols} grid")
        return self._grid[row][col]

    @staticmethod
    def _cell_pretty_label(cell: ChipCell) -> str:
        role = cell.meta.get("schedule_role")
        if isinstance(role, str) and role.strip():
            return role.strip()
        return cell.status

    def _cell_width(self) -> int:
        w = 1
        for row in self._grid:
            for cell in row:
                w = max(w, len(self._cell_pretty_label(cell)))
        return w

    def pretty_print_status(self, *, stream: TextIO | None = None) -> None:
        """Print the grid as an ASCII table of cell labels (``schedule_role`` or status)."""
        if stream is None:
            stream = sys.stdout

        w = self._cell_width()
        inner = w + 2
        horizontal = "+" + "+".join("-" * inner for _ in range(self.cols)) + "+"

        stream.write(horizontal + "\n")
        for row in self._grid:
            parts = [f" {self._cell_pretty_label(cell).center(w)} " for cell in row]
            stream.write("|" + "|".join(parts) + "|\n")
            stream.write(horizontal + "\n")

    def __repr__(self) -> str:
        return f"ChipGrid({self.rows}×{self.cols})"

    def copy(self) -> ChipGrid:
        # The region rides along: dry runs and diagnostics work on a copy and must see
        # the same geometry as the real chip.  illegal_cells is identical by construction.
        out = ChipGrid(self.rows, self.cols, region=self.region,
                       illegal_cells=self.illegal_cells)
        for r in range(self.rows):
            for c in range(self.cols):
                src = self._grid[r][c]
                dst = out._grid[r][c]
                dst.status = src.status
                dst.meta = dict(src.meta)
        return out
