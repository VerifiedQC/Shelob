# initialize_chip creates a chip object with a given width, length and number of qubits.
#Registered placement strategies (--placement / DEFAULT_PLACEMENT_NAME below):
#  qubit_positions        sparse lattice, stride 2 both axes      ~4 cells/patch
#  qubit_positions_paired adjacent pairs along each row
#  compact                3 rows: data/routing/data (DasCot Fig 7b)  ~3 cells/patch

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence


from .chip_object import ChipCell, ChipGrid, RoutingRegion, require_patch_claim

Coord = tuple[int, int]

PlacementStrategy = Callable[[int, int, int], Iterator[Coord]]
ChipDimensions = Callable[[int], tuple[int, int]]

# Chip geometry constants.
#: Placement strategy when the CLI gives no --placement (which is recorded in the log
#: header).  One of: qubit_positions, qubit_positions_paired, compact.
DEFAULT_PLACEMENT_NAME = "qubit_positions"
# Sparse patch lattice spacing: stride 2 on both axes leaves one empty ancilla
# row/column between each qubit row/column.  Changing it changes every route: re-size
# the explicit-dims tests in tests/test_chip_region.py with it.
_SPARSE_ROW_STRIDE = 2
_SPARSE_COL_STRIDE = 2
# Empty grid rows above and below all paired-qubit rows (paired placement only).
_PAIRED_ROW_MARGIN = 1
# Open ancilla band between the chip border and the nearest qubit rows/columns.
# This is a hard routing boundary, not just a placement inset (see region_for_placement).
_EDGE_CORRIDOR_MARGIN = 1

def qubit_positions_modular(num_qubits: int, length: int, width: int) -> Iterator[Coord]:
    margin = _EDGE_CORRIDOR_MARGIN
    row_slots = range(margin, length - margin, _SPARSE_ROW_STRIDE)
    col_slots = range(margin, width - margin, _SPARSE_COL_STRIDE)
    capacity = len(row_slots) * len(col_slots)
    #checking if the chip is too small for the number of qubits we want to place
    if num_qubits > capacity:
        raise ValueError(
            f"chip too small for sparse patch placement: {length}×{width} holds "
            f"{capacity} qubits (edge corridor {margin}, row stride {_SPARSE_ROW_STRIDE}, col stride "
            f"{_SPARSE_COL_STRIDE}); requested {num_qubits}"
        )

    placed = 0
    for r in row_slots:
        for c in col_slots:
            if placed >= num_qubits:
                return
            yield (r, c)
            placed += 1


def qubit_positions_paired(num_qubits: int, length: int, width: int) -> Iterator[Coord]:
    """Place qubits in adjacent pairs along each row: q0,q1 touch; gap; q2,q3 touch; …"""
    margin = max(_PAIRED_ROW_MARGIN, _EDGE_CORRIDOR_MARGIN)
    row_slots = range(margin, length - margin, 2)
    pair_starts = range(margin, width - margin, 3)
    pairs_per_row = sum(1 for c in pair_starts if c + 1 < width - margin)
    capacity = len(row_slots) * pairs_per_row * 2
    if num_qubits > capacity:
        raise ValueError(
            f"chip too small for paired placement: {length}×{width} holds "
            f"{capacity} qubits (edge corridor {margin}, "
            f"{_PAIRED_ROW_MARGIN} empty rows top/bottom, "
            f"stride-3 columns); requested {num_qubits}"
        )

    placed = 0
    for r in row_slots:
        for c in pair_starts:
            if c + 1 >= width - margin:
                continue
            for coord in ((r, c), (r, c + 1)):
                if placed >= num_qubits:
                    return
                yield coord
                placed += 1


def _dims_sparse_square(num_qubits: int) -> tuple[int, int]:
    """Smallest square chip for :func:`qubit_positions`."""
    if num_qubits <= 0:
        return 1, 1
    margin = _EDGE_CORRIDOR_MARGIN
    side = max(_SPARSE_ROW_STRIDE + 1 + 2 * margin, _SPARSE_COL_STRIDE + 1 + 2 * margin)
    while (
        len(range(margin, side - margin, _SPARSE_ROW_STRIDE))
        * len(range(margin, side - margin, _SPARSE_COL_STRIDE))
        < num_qubits
    ):
        side += 1
    return side, side


def _dims_paired(num_qubits: int) -> tuple[int, int]:
    """Minimum-AREA chip for :func:`qubit_positions_paired`.

    Pairing leaves each patch ONE Z port (its partner blocks the other), so Z merges have
    no slack; a single long row of pairs leaves routes no room and deadlocks the router.
    A near-square chip of the same area does not.  ``length * width`` is the objective
    because ``stats.spacetime_volume`` is a rectangle product.
    """
    if num_qubits <= 0:
        return 1, 1
    margin = max(_PAIRED_ROW_MARGIN, _EDGE_CORRIDOR_MARGIN)
    best: tuple[int, int, int] | None = None
    length = 2 * margin + 1
    while length < 10_000:
        row_slots = len(range(margin, length - margin, 2))
        if row_slots:
            # Narrowest width that fits at this length; wider only costs area.
            width = 2 * margin + 3
            while width < 10_000:
                pair_starts = range(margin, width - margin, 3)
                pairs = sum(1 for c in pair_starts if c + 1 < width - margin)
                if row_slots * pairs * 2 >= num_qubits:
                    area = length * width
                    if best is None or (area, length, width) < best:
                        best = (area, length, width)
                    break
                width += 1
        # Past a square-ish grid every further row only adds area, so stop once the
        # length alone would exceed the best area found.
        if best is not None and length * (2 * margin + 3) > best[0]:
            break
        length += 2
    if best is None:
        raise ValueError(f"could not size paired placement for {num_qubits} qubits")
    return best[1], best[2]


#: Rows in the compact architecture: data, routing, data.
_COMPACT_ROWS = 3


def qubit_positions_compact(num_qubits: int, length: int, width: int) -> Iterator[Coord]:
    """The Compact Architecture: two data rows around one central routing row.

    Exactly **three rows**; only the width grows::

        col:     0  1  2  3  4  5  6
        row 0:   q  ·  q  ·  q  ·  q    <- data, even columns
        row 1:   ·  ·  ·  ·  ·  ·  ·    <- the single central routing row
        row 2:   q  ·  q  ·  q  ·  q    <- data, even columns

    This is the layout DasCot names **Compact** (Fig. 7b, its "tight layout": *all data
    qubits arranged in two rows with a single row of ancilla qubits placed between
    them*) and that QMR reuses verbatim as its ``scmr`` evaluation target -- arXiv
    2508.10781 Sec 7.3, Fig. 11 "6-qubit Compact Architecture":

        We target the "Compact Architecture" used in the original evaluation of dascot.
        We choose the Compact Architecture because it represents a challenging case for
        scmr with limited ancilla qubits available for routing.  Logical qubits are
        arranged almost linearly, with a row of logical qubits, a central routing row,
        then another row of logical qubits.  Magic state qubits are available along the
        perimeter of the qpu.

    Note the papers pick it BECAUSE it is ancilla-starved.  A poor routing result here
    is the expected reading of the architecture, not evidence the layout was built wrong.

    Ports.  Data sits on the grid boundary, so row 0 has no north neighbour and row 2 no
    south: an interior patch gets **1 X port and 2 Z ports**, and the two end columns
    give up one Z port as well.  What it gains instead is that every data
    patch lies ON ``RoutingRegion.perimeter()``, so a phase measurement escapes in ZERO
    steps -- and both papers put the magic states on that perimeter.

    Area is ~3 cells per patch.

    Fill is COLUMN-MAJOR (both rows of a column before moving right): tracks are packed by live range, so adjacent chip
    indices are frequently co-live and are better off two cells apart than a row apart.
    """
    data_rows = [r for r in (0, _COMPACT_ROWS - 1) if r < length]
    col_slots = range(0, width, 2)
    capacity = len(data_rows) * len(col_slots)
    if num_qubits > capacity:
        raise ValueError(
            f"chip too small for compact placement: {length}×{width} holds "
            f"{capacity} qubits (data on rows {data_rows or '[]'}, even columns, one "
            f"central routing row); requested {num_qubits}"
        )

    placed = 0
    for c in col_slots:
        for r in data_rows:
            if placed >= num_qubits:
                return
            yield (r, c)
            placed += 1


def _dims_compact(num_qubits: int) -> tuple[int, int]:
    """Three rows always; width sized to the track count.

    No area search, unlike :func:`_dims_paired`: the height is pinned by the
    pattern, so there is no aspect ratio left to choose.

    ``EDGE_CORRIDOR_MARGIN`` is deliberately NOT applied on the vertical axis -- data
    occupies rows 0 and 2, which is the whole point of the architecture and what puts
    every patch on the perimeter where both papers place the magic states.  It is not
    applied horizontally either: DasCot's and QMR's figures show data in the first and
    last columns.  ``region_from_cells`` therefore grows the bbox by the margin and
    clamps straight back to the grid, so the region is the whole chip and no cell is
    wasted.
    """
    if num_qubits <= 0:
        return 1, 1
    columns = -(-num_qubits // 2)  # ceil: two data rows per column
    # Data at columns 0, 2, ... 2*(columns-1). At least two columns, so a single patch
    # still has one east neighbour to use as its Z port -- a 3x1 grid would leave it
    # with no e/w cell at all and validate_layout would (correctly) reject the layout.
    width = max(2 * columns - 1, 2)
    return _COMPACT_ROWS, width


_PLACEMENT_CHIP_DIMENSIONS: dict[PlacementStrategy, ChipDimensions] = {
    qubit_positions_modular: _dims_sparse_square,
    qubit_positions_paired: _dims_paired,
    qubit_positions_compact: _dims_compact,
}

_PLACEMENT_BY_NAME: dict[str, PlacementStrategy] = {
    "qubit_positions": qubit_positions_modular,
    "qubit_positions_paired": qubit_positions_paired,
    "compact": qubit_positions_compact,
}


#: ``interaction_placement``'s SEED rules -- which free cell a qubit takes when it has
#: no already-placed partner to be near (the first qubit, and the first qubit of every
#: later component of the interaction graph).  CLI ``--interaction-placement-seed``.
#: ``"first"`` is the default.
INTERACTION_SEEDS = ("first", "centre")
DEFAULT_INTERACTION_SEED = "first"


def _centre_seed_key(cells: Sequence[Coord]):
    """Rank free cells by distance to the CENTRE of ``cells``' bounding box.

    The centre of the LATTICE, not of the grid: the routable area is the lattice's
    bounding box grown by ``EDGE_CORRIDOR_MARGIN`` (hard edges), so the lattice centre
    is the point with the most corridor in every direction.  Doubled coordinates keep
    an even-sided box's half-integer centre in integer arithmetic, and the metric is
    Manhattan to match the anchored branch it seeds.  Ties break on the cell itself,
    so the choice stays deterministic like every other one in this strategy.
    """
    rows = [r for r, _c in cells]
    cols = [c for _r, c in cells]
    r2, c2 = min(rows) + max(rows), min(cols) + max(cols)
    return lambda cell: (abs(2 * cell[0] - r2) + abs(2 * cell[1] - c2), cell)


def interaction_placement(
    weights: dict[tuple[int, int], int], base: PlacementStrategy, seed: str = DEFAULT_INTERACTION_SEED
) -> PlacementStrategy:
    """A strategy that yields ``base``'s cells, PERMUTED by interaction weight.

    CLI ``--interaction-placement``.  Chip indices are handed out in IR ``track``
    order, which ``shelob_zx.tracks`` packs first-fit by LIVE RANGE -- nothing to
    do with which lines merge with each other -- so partners scatter and their
    merges span the chip.

    ``weights`` is ``{(i, j): count}`` over unordered index pairs: how many
    operations name both.  Qubits are placed heaviest-partner-first, each into
    the free cell minimising its weighted Manhattan distance to already-placed
    partners.

    The 2D search is not an optimisation: the configured lattice is row-major
    with a column stride, so consecutive indices sit 2 apart WITHIN a row but a
    full row-width apart across a wrap (measured: steps of 2 and 12 at n=30).
    A 1D permutation would therefore be wrong at every row boundary.

    ``seed`` (CLI ``--interaction-placement-seed``, :data:`INTERACTION_SEEDS`) picks
    the cell for a qubit with NOTHING placed to be near -- the first qubit, and the
    first qubit of each later component of the interaction graph:

    * ``"first"`` (default): ``min(free)``, which on every
      row-major placement here is the lattice's top-left cell.  The whole heaviest
      component is then grown out of a CORNER, where a route has corridor on two
      sides instead of four.
    * ``"centre"``: the free cell nearest the lattice's centre, so the component
      grows outward from the middle.

    Both seeds place every later qubit identically; only the seed cell differs.

    Yields exactly ``base``'s coordinate set, so chip dimensions are unchanged
    and an A/B against the default compares placement alone, never area.
    Deterministic: every choice breaks ties on (distance, row, col, index).
    """
    if seed not in INTERACTION_SEEDS:
        raise ValueError(
            f"interaction placement seed {seed!r}: expected one of "
            f"{', '.join(INTERACTION_SEEDS)}"
        )

    def strategy(num_qubits: int, length: int, width: int) -> Iterator[Coord]:
        cells = list(base(num_qubits, length, width))[:num_qubits]
        # ``None`` keeps the ``min(free)`` branch below literally the old expression.
        seed_key = _centre_seed_key(cells) if seed == "centre" and cells else None
        partners: dict[int, dict[int, int]] = {i: {} for i in range(num_qubits)}
        for (a, b), w in weights.items():
            if a < num_qubits and b < num_qubits and a != b:
                partners[a][b] = partners[a].get(b, 0) + w
                partners[b][a] = partners[b].get(a, 0) + w
        degree = {i: sum(partners[i].values()) for i in range(num_qubits)}

        placed: dict[int, Coord] = {}
        free = list(cells)
        unplaced = set(range(num_qubits))
        while unplaced:
            # heaviest tie to what is already down; the seed is the heaviest overall
            nxt = max(
                unplaced,
                key=lambda i: (
                    sum(w for j, w in partners[i].items() if j in placed),
                    degree[i],
                    -i,
                ),
            )
            anchored = [(placed[j], w) for j, w in partners[nxt].items() if j in placed]
            if anchored:
                cell = min(
                    free,
                    key=lambda c: (
                        sum(w * (abs(c[0] - p[0]) + abs(c[1] - p[1])) for p, w in anchored),
                        c,
                    ),
                )
            else:
                # nothing to be near yet: keep it deterministic (see ``seed``)
                cell = min(free) if seed_key is None else min(free, key=seed_key)
            placed[nxt] = cell
            free.remove(cell)
            unplaced.discard(nxt)
        for i in range(num_qubits):
            yield placed[i]

    # ``chip_dimensions`` resolves through this: the permutation must not change
    # the grid, or the A/B would be measuring area rather than placement.
    strategy.base_placement = base
    return strategy


def placement_from_name(name: str) -> PlacementStrategy:
    fn = _PLACEMENT_BY_NAME.get(name)
    if fn is None:
        known = ", ".join(sorted(_PLACEMENT_BY_NAME))
        raise ValueError(f"unknown PlacementStrategy {name!r}; expected one of: {known}")
    return fn


DEFAULT_PLACEMENT = placement_from_name(DEFAULT_PLACEMENT_NAME)


def chip_dimensions(num_qubits: int, placement: PlacementStrategy) -> tuple[int, int]:
    """Return ``(length, width)`` — the minimum grid size for ``placement`` and ``num_qubits``."""
    # A strategy may carry its own sizer (when its dimensions depend on data no
    # registry function can see).
    own_sizer = getattr(placement, "chip_dimensions", None)
    if own_sizer is not None:
        return own_sizer(num_qubits)
    sizer = _PLACEMENT_CHIP_DIMENSIONS.get(placement)
    if sizer is None:
        # A wrapper strategy (``interaction_placement``) is a fresh closure each
        # call, so it can never be a registry key. It yields its base's cells
        # permuted, so it needs the base's dimensions BY CONSTRUCTION -- that is
        # what keeps an A/B comparing placement and not chip area.
        base = getattr(placement, "base_placement", None)
        if base is not None:
            return chip_dimensions(num_qubits, base)
        raise ValueError(f"no chip dimension calculator for placement {placement!r}")
    return sizer(num_qubits)


# helper function to ensure we dont try connecting to an edge thats off the chip
def _coupling_sides(
    row: int,
    col: int,
    rows: int,
    cols: int,
    candidate_sides: str,
    *,
    occupied: frozenset[Coord] = frozenset(),
    region: RoutingRegion | None = None,
) -> str:
    """Subset of ``candidate_sides`` whose neighbour is actually usable as a port.

    Usable means three things:

    * IN BOUNDS -- the edge from ``(row, col)`` stays on the grid.
    * UNOCCUPIED -- the neighbour is not another data patch.  A patch cannot serve as
      another patch's routing ancilla, so a side pointing at one is a port that can
      never open.  Matters for layouts with adjacent patches
      (``qubit_positions_paired``).
    * IN REGION -- inside the binding :class:`RoutingRegion` when there is one.
      ``leg_ports`` does not filter on the region, so an out-of-region side would be
      a port the router plans through and then finds unusable.

    A bad side is not a merge that goes WRONG -- ``leg_ports`` drops it and the caller
    either waits (``spider_batching``) or raises ``no open port on qN``.  It is a
    metadata lie that surfaces far from its cause, which is what
    :func:`validate_layout` turns into a build-time failure.

    Emission order is fixed at n,s,w,e: the string is compared and iterated by
    ``_allowed_neighbors``, so stable order keeps golden output identical.
    """
    parts: list[str] = []
    for side, nb in (
        ("n", (row - 1, col)),
        ("s", (row + 1, col)),
        ("w", (row, col - 1)),
        ("e", (row, col + 1)),
    ):
        if side not in candidate_sides:
            continue
        r, c = nb
        if not (0 <= r < rows and 0 <= c < cols):
            continue
        if nb in occupied:
            continue
        if region is not None and not region.contains(nb):
            continue
        parts.append(side)
    return "".join(parts)


def validate_layout(
    chip: ChipGrid,
    required_bases: dict[int, frozenset[str]] | None = None,
) -> None:
    """Raise unless every data patch can be reached in each basis it needs.

    Lattice surgery enters a patch through a port on the side matching the
    measurement basis -- ``meas_X`` -> ``X_side``, ``meas_Z`` -> ``Z_side``
    (``bfs_route`` and ``spider_router`` both key off this).  A patch with no port in
    a basis its wire actually uses can never be merged in that basis.

    ``required_bases`` maps chip index -> the bases that patch really needs.  The
    default (both) is what every layout keeping all
    four neighbours free satisfies.  A layout that deliberately blocks one axis for
    patches that provably never use it passes the narrower requirement instead.

    Fails at CONSTRUCTION, naming the patch, rather than letting the router discover
    it as a wait that never clears.
    """
    for r in range(chip.rows):
        for c in range(chip.cols):
            qid = chip[r, c].meta.get("qubit_id")
            if qid is None:
                continue
            needed = (
                frozenset({"X", "Z"})
                if required_bases is None
                else required_bases.get(int(qid), frozenset({"X", "Z"}))
            )
            for basis in sorted(needed):
                key = f"{basis}_side"
                if str(chip[r, c].meta.get(key) or ""):
                    continue
                axis = "north/south" if basis == "X" else "east/west"
                raise ValueError(
                    f"invalid layout: q{qid} at ({r}, {c}) declares {key}='' but its "
                    f"track needs a meas_{basis} merge; no {axis} neighbour is free "
                    f"(in bounds, unoccupied, and inside the routing region)"
                )


def region_from_cells(
    cells: Sequence[Coord], length: int, width: int, margin: int
) -> RoutingRegion:
    """The routing boundary for an already-materialized patch list.

    Split out of :func:`region_for_placement` so ``initialize_chip`` can reuse the
    coordinates it already holds instead of running the placement generator a second
    time per chip build.
    """
    if margin < 0:
        raise ValueError(f"edge corridor margin must be >= 0, got {margin}")
    if not cells:
        # No patches means no lattice to bound, so nothing to forbid: hand back the
        # whole grid. Raising here would turn a circuit that reduces to zero operations
        # into a crash and pre-empt the empty-compile diagnostic in ``main``
        # ("IR has zero operations -- circuit reduced to nothing or IR is stale"),
        # which is the message that tells the user what happened.
        return RoutingRegion(row_lo=0, row_hi=length - 1, col_lo=0, col_hi=width - 1)
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    return RoutingRegion(
        row_lo=max(0, min(rows) - margin),
        row_hi=min(length - 1, max(rows) + margin),
        col_lo=max(0, min(cols) - margin),
        col_hi=min(width - 1, max(cols) + margin),
    )


def region_for_placement(
    num_qubits: int,
    length: int,
    width: int,
    placement: PlacementStrategy = DEFAULT_PLACEMENT,
    *,
    margin: int | None = None,
) -> RoutingRegion:
    """The hard routing boundary implied by where this placement puts its qubits.

    The lattice's bounding box grown by ``EDGE_CORRIDOR_MARGIN`` and clamped to the
    grid -- i.e. the corridor band the config already promises, made binding.  Derived
    from the placement's own coordinates rather than recomputing the stride arithmetic,
    so a new strategy gets a correct region for free.

    Safe under ``--interaction-placement``: that wrapper yields a PERMUTATION of the
    base strategy's first ``num_qubits`` cells, so the bounding box is identical either
    way.  It is still resolved through ``base_placement`` for clarity.
    """
    if margin is None:
        margin = _EDGE_CORRIDOR_MARGIN
    base = getattr(placement, "base_placement", None) or placement
    cells = [cell for _i, cell in zip(range(num_qubits), base(num_qubits, length, width))]
    return region_from_cells(cells, length, width, margin)


def initialize_chip(
    num_qubits: int,
    *,
    length: int | None = None,
    width: int | None = None,
    placement: PlacementStrategy = DEFAULT_PLACEMENT,
) -> ChipGrid:
    """
    Build a :class:`ChipGrid` with ``num_qubits`` qubits placed via ``placement``.

    If ``length`` and/or ``width`` are omitted, they are chosen as the minimum
    dimensions that fit ``num_qubits`` for the given placement strategy
    (see :func:`chip_dimensions`).

    Each occupied cell has ``status = "init: q<i>"`` and ``meta["qubit_id"] = i``;
    untouched cells keep the empty status ``·``.

    The outer ``_EDGE_CORRIDOR_MARGIN`` rows/columns (module constant) stay qubit-free
    so edge routing has a multi-cell ancilla band before the interior qubit lattice.

    That band is BINDING: the grid carries a :class:`RoutingRegion` and every cell
    outside it is permanently unusable, so no route crosses any surplus between the
    lattice and the grid edge when ``length``/``width`` exceed what the placement needs.
    """
    auto_length, auto_width = chip_dimensions(num_qubits, placement)
    use_length = length if length is not None else auto_length
    use_width = width if width is not None else auto_width

    # Materialized ONCE and reused for the region, the occupancy filter and the
    # placement loop.  A wrapper strategy yields a PERMUTATION of its base's cells, so
    # the bounding box is the same either way.
    coords: list[Coord] = [
        cell
        for _i, cell in zip(range(num_qubits), placement(num_qubits, use_length, use_width))
    ]
    # ``zip`` stops at the SHORTER side, so a strategy that yields fewer cells than
    # asked for would silently drop the tail qubits off the chip -- they would simply
    # not exist, and ``validate_layout`` would not notice because it checks the ports
    # of the patches that ARE placed, never the count. No shipped strategy under-yields;
    # this is the guard for the next one added.
    if len(coords) != num_qubits:
        raise ValueError(
            f"placement strategy {getattr(placement, '__name__', placement)!r} yielded "
            f"{len(coords)} cell(s) for {num_qubits} qubit(s) on a "
            f"{use_length}x{use_width} grid: every qubit must get a patch, and zip() "
            f"would otherwise drop the last {num_qubits - len(coords)} silently"
        )
    if len(set(coords)) != len(coords):
        dupes = sorted({c for c in coords if coords.count(c) > 1})
        raise ValueError(
            f"placement strategy {getattr(placement, '__name__', placement)!r} yielded "
            f"duplicate cell(s) {dupes[:5]}: two qubits cannot share one patch"
        )
    occupied = frozenset(coords)

    region = region_from_cells(coords, use_length, use_width, _EDGE_CORRIDOR_MARGIN)
    grid = ChipGrid(
        use_length,
        use_width,
        cell_factory=lambda _r, _c: ChipCell(status="·"),
        region=region,
    )

    for i, (r, c) in enumerate(coords):
        cell = grid.cell(r, c)
        require_patch_claim(grid, (r, c), "qubit", f"q{i}")
        cell.status = f"init: q{i}"
        cell.meta["qubit_id"] = i
        #initial X and Z side definitions for qubits (north/south and east/west)
        cell.meta["X_side"] = _coupling_sides(
            r, c, grid.rows, grid.cols, "ns", occupied=occupied, region=region
        )
        cell.meta["Z_side"] = _coupling_sides(
            r, c, grid.rows, grid.cols, "ew", occupied=occupied, region=region
        )

    validate_layout(grid)
    return grid


def occupied_patch_cells(chip: ChipGrid) -> frozenset[Coord]:
    """Every cell holding a data patch -- the occupancy ``patch_sides_at`` reads.

    Exposed so a caller asking about patch after patch of an UNCHANGED chip can take
    it once and hand it back, instead of making ``patch_sides_at`` rescan the whole
    grid per candidate cell.
    """
    return frozenset(
        rc for rc, cell in chip.iter_cells() if cell.meta.get("qubit_id") is not None
    )


def patch_sides_at(
    chip: ChipGrid,
    coord: Coord,
    rotated: bool = False,
    *,
    occupied: frozenset[Coord] | None = None,
) -> tuple[str, str]:
    """``(X_side, Z_side)`` for a patch sitting at ``coord`` of a LIVE chip -- what
    ``initialize_chip`` computes once per patch, for a patch put there later.

    Unrotated, the X boundary is offered on n/s and the Z boundary on e/w; ``rotated``
    swaps the two axes.  A side is listed only if its neighbour is usable as a port
    (``_coupling_sides``): in bounds, in the routing region, and not another patch.
    Occupancy is read off the chip as it is NOW, so a side toward a patch that later
    leaves stays unlisted until this is called again -- conservative, never a port
    that cannot open."""
    if occupied is None:
        occupied = occupied_patch_cells(chip)
    # ``occupied`` may include ``coord`` itself and it makes no difference:
    # ``_coupling_sides`` only ever tests the four ORTHOGONAL NEIGHBOURS of
    # ``(row, col)``, and a cell is not its own neighbour. The scan this replaced
    # carried an explicit ``rc != coord`` for the same reason -- it was a no-op --
    # and dropping it is what lets one hoisted set serve every coord in a loop.
    r, c = coord
    x_axis, z_axis = ("ew", "ns") if rotated else ("ns", "ew")
    return (
        _coupling_sides(r, c, chip.rows, chip.cols, x_axis, occupied=occupied, region=chip.region),
        _coupling_sides(r, c, chip.rows, chip.cols, z_axis, occupied=occupied, region=chip.region),
    )
