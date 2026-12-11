"""TQEC-style pipe diagram of a routed schedule: typed cubes, seams, spacing pipes.

The pure-data half of ``shelob-view3d --style pipes`` (the drawing lives in
:mod:`pipe_geometry` and :mod:`schedule_viewer_3d`).  It reads the raw schedule
document (``schedules/spiders_schedule/<stem>.json``), the one artifact that records
every cell each op used, and builds the block graph TQEC / TopoLS draw:

* one unit **cube** per drawn voxel ``(row, col, timestep)``: a patch slice in an op
  (or, with ``show_idle``, any live patch slice), a corridor cell, a concluding cap,
  a Hadamard block, a T/S pickup, a reset handover;
* one **pipe** per face-adjacency between two voxels of the same logical pipe:
  corridor runs, caps persisting into the next slice, the hub's merge seam, a
  two-step leg's concluding-merge seam one slice later, and patch world-lines.  Pipes are
  visual spacing only, as TQEC inserts between lattice points.

Face colours (``X``/``Z``/``H``/``GREY``) follow the TQEC block-graph letters:

* a PATCH has X boundaries on its north/south faces and Z on east/west
  (``translation.seams.patch_face_axis``); its time faces are open ports unless a
  life break closes them.  A fresh life's PREPARATION is the recorded ``reinit`` on
  its first op.  A life's READOUT is in the slice of its last record (the document's
  ``lives`` block, ``end.t``; a single-patch readout takes no timestep): the lid is
  on that slice, and the cell holds no patch from then until the next life starts.
  A document without a ``lives`` block falls back to the ``reinit``'s slice;
* a MERGE REGION (corridor, port and cap cells and the pipes between them) follows
  TQEC's pipe rule: time faces carry the op's hub basis and every spatial face its
  conjugate, whichever way the corridor runs.  A Z merge is ``OXZ`` along x and
  ``XOZ`` after a bend, so the wall types rotate at a bend, which the uniform patch
  orientation would get wrong;
* a two-step leg's kept cell at t+1 is Horsman's per-target ancilla: a live tile
  whose sides follow the release (``_Builder._derive_ancilla``) and whose lid is the
  conjugate of its recorded ``readout_basis``.  The colour change at the region
  cube's top is the split;
* a concluding-merge (``concluding_merge``) corridor, kept cell -> corridor -> port, is
  merge-region material of its merge type (the leg basis, or its conjugate across a
  walled leg's H block; either way the hub's conjugate).  Only the pipe into the
  target is the leg's own merge, with the patch's walls.  A dangling trunk's tip face
  is hub-coloured from the commit slice on;
* a Hadamard-conjugated tile (``op["h_blocks"]``) is all-yellow; a T/S pickup and a
  reset are all-grey.

``continuity_violations`` reports any pipe side that changes colour against the cube
it enters without a release, readout or H block there.  Everything is derived from
the record; the only geometric inference is a T corridor's seam (``phase_meas``
records no port), which fails loud when the region does not pin it down.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from shelob.postprocess.schedule_doc import chip_extent, refuse_retired_keys
from shelob.routing import cell_tags
from shelob.routing.cell_tags import parse_cell_key, xy_rc
from shelob.routing.record_names import corridor_label, corridor_owner, partial_root
from shelob.translation.joint_meas_parse import legs_from_raw
from shelob.translation.seams import (
    CORRIDOR_KIND,
    corridor_kept_until,
    corridor_seam,
    corridor_group_seam,
    assert_wall_cells_are_whole_tiles,
    caps_by_leg,
    conjugate,
    face_between,
    hub_basis,
    op_name,
    op_seams,
    patch_face_axis,
    two_step_target_qubits,
)

Coord = tuple[int, int]
Node = tuple[int, int, int]  # (row, col, timestep)

X, Z, H, GREY, OPEN = "X", "Z", "H", "GREY", "OPEN"

#: the six faces of a cube; ``up``/``down`` are +t / -t
FACES = ("n", "s", "e", "w", "up", "down")
_OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e", "up": "down", "down": "up"}
_STEP_OF_FACE: dict[str, tuple[int, int, int]] = {
    "n": (-1, 0, 0), "s": (1, 0, 0), "w": (0, -1, 0), "e": (0, 1, 0), "down": (0, 0, -1), "up": (0, 0, 1),
}
_FACE_OF_STEP = {step: face for face, step in _STEP_OF_FACE.items()}
#: which faces are lateral to a pipe along each axis
_LATERAL = {"row": ("e", "w", "up", "down"), "col": ("n", "s", "up", "down"), "t": ("n", "s", "e", "w")}
_AXIS_OF_FACE = {"n": "row", "s": "row", "e": "col", "w": "col", "up": "t", "down": "t"}

def _spatial_kinds(rotated: bool = False) -> dict[str, str]:
    """A tile's orientation as face -> boundary type: X on n/s and Z on e/w, the other
    way round when ``rotated`` (``seams.patch_face_axis``)."""
    ns = "X" if patch_face_axis("X", rotated) == "ns" else "Z"
    return {"n": ns, "s": ns, "e": conjugate(ns), "w": conjugate(ns)}


#: the DEFAULT orientation as face -> boundary type (every ancilla tile and patch)
_SPATIAL_KIND = _spatial_kinds()

# Cube kinds and the precedence when one voxel is claimed twice (higher wins).
# An S patch cell is also its op's one-cell region and port, so the pickup must
# outrank the corridor claim; a reset sits on the patch's own cell.
KIND_PATCH, KIND_CORRIDOR, KIND_CAP, KIND_HBLOCK = "patch", "corridor", "cap", "h_block"
KIND_PICKUP_T, KIND_PICKUP_S, KIND_RESET = "pickup_t", "pickup_s", "reset"
#: a two-step leg's cap at t+1: the per-target ancilla tile awaiting its concluding merge
KIND_ANCILLA = "ancilla"
_PRECEDENCE = {
    KIND_PATCH: 1, KIND_RESET: 2, KIND_CORRIDOR: 3, KIND_PICKUP_S: 4, KIND_CAP: 5, KIND_ANCILLA: 5, KIND_HBLOCK: 6,
}
#: painted as merge-region material (TQEC pipe rule); everything else is a tile or grey
_REGION_KINDS = frozenset({KIND_CORRIDOR, KIND_CAP})
_GREY_KINDS = frozenset({KIND_PICKUP_T, KIND_PICKUP_S, KIND_RESET})
#: precedence when two endpoints paint one pipe face (higher wins; two typed
#: kinds that disagree are an error, not a choice)
_PAINT_RANK = {OPEN: 0, GREY: 1, H: 2, X: 3, Z: 3}

# no_op holds a patch and reset hands one over: their region IS the patch cell, not
# merge geometry.  Mirrors schedule_viewer_3d._IDLE_OP_KINDS (that module imports this one).
_IDLE_OP_KINDS = frozenset({"no_op", "reset"})

# Every tag kind in ``routing.cell_tags`` maps to a cube kind; an unmapped kind is an
# import-time error, so a new tag must decide how it is drawn.
_CUBE_KIND_OF_TAG: dict[str, str] = {
    cell_tags.CONCLUDING: KIND_CAP,
    cell_tags.S_PATCH: KIND_PICKUP_S,
    cell_tags.PHASE_EDGE_PARTIAL: KIND_CORRIDOR,
    cell_tags.NOOP_BLOCK: "idle",
    cell_tags.PATH: KIND_CORRIDOR,
}
for _tag_kind in cell_tags.CELL_TAG_KINDS:
    if _tag_kind not in _CUBE_KIND_OF_TAG:
        raise ValueError(f"pipe_diagram: no cube kind for cell tag kind {_tag_kind!r}")


@dataclass(frozen=True)
class Cube:
    node: Node
    kind: str
    owner: str                      # base spider, or ``q<id>`` for a patch
    faces: dict[str, str]           # closed faces only: face -> X/Z/H/GREY


@dataclass(frozen=True)
class Pipe:
    a: Node
    b: Node
    axis: str                       # "row" | "col" | "t"
    faces: dict[str, str]           # the four lateral faces
    seam: bool = False              # a port<->patch or cap<->patch merge seam


@dataclass(frozen=True)
class Stub:
    """Half a time pipe with an open end: ``--hide-idle`` stands in for a hidden world-line."""

    node: Node
    direction: str                  # "up" | "down"
    faces: dict[str, str]


@dataclass(frozen=True)
class WorldLine:
    """One box per maximal run of idle slices of a live patch AT ONE CELL
    (TQEC memory pipe)."""

    q: int
    r: int
    c: int
    t0: int
    t1: int
    faces: dict[str, str]           # n/s/e/w always; up/down only when closed
    join_below: bool                # touches the cube at t0-1
    join_above: bool                # touches the cube at t1+1


@dataclass
class PipeDiagram:
    cubes: dict[Node, Cube]
    pipes: list[Pipe]
    stubs: list[Stub]
    world_lines: list[WorldLine]
    bounds: tuple[int, int]         # (rows, cols) of the chip; pickups sit one cell outside
    n_steps: int
    #: what the record asks the lattice to do that it cannot (a concluding merge joining faces
    #: of different colours, or whose target is gone).  Drawn anyway (the picture is
    #: the record); ``build_pipe_diagram(strict=True)`` refuses instead.
    violations: list[str] = field(default_factory=list)
    #: ``kept_hadamard``: time pipes (a, b) from a kept cell to its Hadamard-conjugated ancilla
    kept_h_pipes: set[tuple[Node, Node]] = field(default_factory=set)


# --------------------------------------------------------------------------- helpers


def positions_of(doc: dict[str, Any]) -> dict[int, list[tuple[int, Coord, bool]]]:
    """``qubit -> [(first timestep, (row, col), rotated), ...]``: the maximal runs of
    where each patch is, off ``qubit_xy``.  ``rotated`` is False but for a rotated birth
    (``--cut-lives``); a document recording patch moves is refused.

    Fails loud if a patch changes cell or first appears after timestep 0 without a
    ``births`` entry.  The op
    record's ``qubit_location`` is not used: it is ``null`` for a patch deallocated in
    the slice its last op commits.
    """
    from shelob.routing.births import rotated_births

    refuse_retired_keys(doc)
    # ``--cut-lives``: a temporary patch is BORN on a later slice's ``births`` list, and
    # a rotated birth keeps its orientation for life (``births.rotated_births``)
    rotated = rotated_births(doc["timesteps"])
    runs: dict[int, list[tuple[int, Coord, bool]]] = {}
    for t, step in enumerate(doc["timesteps"]):
        born = {int(b[0]) for b in (step.get("births") or ())}
        for qid, xy in step["qubit_xy"].items():
            q, rc = int(qid), xy_rc(xy)
            mine = runs.setdefault(q, [])
            if not mine and t > 0 and q not in born:
                raise ValueError(
                    f"timestep {t}: q{q} first appears at {rc}; a patch does not appear from nowhere"
                )
            if mine and mine[-1][1] == rc:
                continue
            if mine:
                raise ValueError(
                    f"timestep {t}: q{q} at {rc} but it was at {mine[-1][1]}; a patch does not teleport"
                )
            mine.append((t, rc, q in rotated))
    return runs


def home_of(doc: dict[str, Any]) -> dict[int, Coord]:
    """``qubit -> (row, col)`` of a document in which NO patch moves (its first and only
    cell).  Fails loud on any other document -- ask :func:`positions_of` instead."""
    home: dict[int, Coord] = {}
    for q, runs in positions_of(doc).items():
        if len(runs) > 1:
            raise ValueError(
                f"timestep {runs[1][0]}: q{q} at {runs[1][1]} but placed at {runs[0][1]}; "
                f"placement is static"
            )
        home[q] = runs[0][1]
    return home


def chip_bounds(doc: dict[str, Any], chip: tuple[int, int] | None) -> tuple[int, int]:
    """``(rows, cols)`` of the lattice: ``--chip`` when given, else the drawn extent.

    The extent covers patches, cells AND op regions/ports (a commit region can
    reach past the snapshot, see ``schedule_viewer_3d._extent``); an explicit
    chip that does not contain it is an error, not a crop.
    """
    rows, cols = chip_extent(doc)
    for step in doc["timesteps"]:
        for op in step.get("operations", []):
            for r, c in op.get("region") or ():
                rows, cols = max(rows, int(r) + 1), max(cols, int(c) + 1)
            for _q, r, c in op.get("ports") or ():
                rows, cols = max(rows, int(r) + 1), max(cols, int(c) + 1)
    if chip is None:
        return rows, cols
    if chip[0] < rows or chip[1] < cols:
        raise ValueError(f"--chip {chip[0]}x{chip[1]} does not contain the schedule's {rows}x{cols} extent")
    return int(chip[0]), int(chip[1])


def classify_cell_tag(value: str) -> tuple[str, str]:
    """``(cube kind, spider name)`` for one ``cells`` value; unknown tags fail loud.

    The name is the EXACT tag name for caps (concluding-merge matching needs the
    ``_pN`` suffix) and the base spider for everything else.
    """
    tagged = cell_tags.cell_owner(value)
    if tagged is None:
        raise ValueError(f"unknown cell tag {value!r}")
    kind, name = _CUBE_KIND_OF_TAG[tagged[0]], tagged[1]
    return kind, (name if kind == KIND_CAP else partial_root(name))


def phase_seam(op: dict[str, Any], patch: Coord, region: set[Coord], basis: str, rotated: bool = False) -> Coord:
    """The corridor cell a T corridor merges through: ``phase_meas`` records no port.

    Candidates are the region cells 4-adjacent to the patch through a face whose
    axis carries ``basis`` (``patch_face_axis``).  One candidate is the seam; with
    several, the corridor wraps the patch and the BFS start (the one candidate of
    corridor degree 1) is the seam; anything else is ambiguous and fails loud.
    """
    axis = patch_face_axis(basis, rotated)
    candidates = []
    for face, (dr, dc, _dt) in _STEP_OF_FACE.items():
        if face in ("up", "down"):
            continue
        cell = (patch[0] + dr, patch[1] + dc)
        if cell in region and _AXIS_OF_FACE[face] == ("row" if axis == "ns" else "col"):
            candidates.append(cell)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            f"{op_name(op)}: no region cell touches patch {patch} through a {axis} face "
            f"(basis {basis}); the T corridor's seam cannot be placed"
        )
    leaves = [cell for cell in candidates if sum(nb in region for nb in _neighbours4(cell)) == 1]
    if len(leaves) == 1:
        return leaves[0]
    raise ValueError(
        f"{op_name(op)}: region touches patch {patch} at {sorted(candidates)} through {axis} faces "
        f"and no single leaf breaks the tie; the T corridor's seam is ambiguous"
    )


def _neighbours4(cell: Coord) -> tuple[Coord, ...]:
    r, c = cell
    return ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))


def pickup_cell(
    op: dict[str, Any], region: set[Coord], seam: Coord, patch: Coord, bounds: tuple[int, int],
) -> tuple[Coord, str]:
    """``(perimeter cell, outward face)`` where a T corridor meets its magic state.

    BFS from the seam inside the region (a region that is not 4-connected fails
    loud); the pickup hangs off the perimeter cell farthest from the seam,
    through the face that leaves the chip.  A corner offers two such faces: the
    one collinear with the corridor's last segment wins; anything else fails
    loud naming the op.
    """
    rows, cols = bounds
    lo_r, hi_r, lo_c, hi_c = (0, rows - 1, 0, cols - 1)
    dist = {seam: 0}
    queue = deque([seam])
    while queue:
        cell = queue.popleft()
        for nb in _neighbours4(cell):
            if nb in region and nb not in dist:
                dist[nb] = dist[cell] + 1
                queue.append(nb)
    if len(dist) != len(region):
        raise ValueError(f"{op_name(op)}: region {sorted(region)} is not 4-connected from its seam {seam}")

    def outward(cell: Coord) -> list[str]:
        faces = []
        if cell[0] == lo_r:
            faces.append("n")
        if cell[0] == hi_r:
            faces.append("s")
        if cell[1] == lo_c:
            faces.append("w")
        if cell[1] == hi_c:
            faces.append("e")
        return faces

    perimeter = [cell for cell in region if outward(cell)]
    if not perimeter:
        raise ValueError(
            f"{op_name(op)}: no region cell lies on the {rows}x{cols} perimeter; a T corridor "
            f"must reach the chip edge for its magic state"
        )
    far = max(dist[cell] for cell in perimeter)
    farthest = [cell for cell in perimeter if dist[cell] == far]
    if len(farthest) != 1:
        raise ValueError(f"{op_name(op)}: perimeter cells {sorted(farthest)} tie at distance {far} from the seam")
    cell = farthest[0]
    faces = outward(cell)
    if len(faces) == 1:
        return cell, faces[0]
    # a corner: continue the corridor's incoming direction
    if dist[cell] == 0:
        incoming = (cell[0] - patch[0], cell[1] - patch[1])
    else:
        prev = [nb for nb in _neighbours4(cell) if nb in dist and dist[nb] == dist[cell] - 1]
        if len(prev) != 1:
            raise ValueError(f"{op_name(op)}: corner pickup cell {cell} has {len(prev)} incoming segments")
        incoming = (cell[0] - prev[0][0], cell[1] - prev[0][1])
    collinear = _FACE_OF_STEP[(incoming[0], incoming[1], 0)]
    if collinear not in faces:
        raise ValueError(
            f"{op_name(op)}: corner pickup cell {cell} leaves the chip through {faces} but the "
            f"corridor arrives heading {collinear}; the pickup face is ambiguous"
        )
    return cell, collinear


# --------------------------------------------------------------------------- build


@dataclass
class _Claim:
    kind: str
    owner: str                       # base spider, or q<id>
    spider: str | None               # base spider whose hub basis paints the time faces
    q: int | None = None             # the patch's qubit for patch/reset cubes
    basis: str | None = None         # ancilla (kept cell): the basis of the concluding merge it serves
    record: str | None = None        # region material: the exact op record that committed it


class _Builder:
    def __init__(self, doc: dict[str, Any], *, chip: tuple[int, int] | None, show_idle: bool) -> None:
        self.steps: list[dict[str, Any]] = doc["timesteps"]
        self.n_steps = len(self.steps)
        self.show_idle = show_idle
        # where each patch is, per slice
        self.runs = positions_of(doc)
        self._run_starts = {q: [t0 for t0, _rc, _rot in runs] for q, runs in self.runs.items()}
        self.bounds = chip_bounds(doc, chip)
        self.ops_at: list[dict[str, dict[str, Any]]] = [
            {op_name(op): op for op in step.get("operations", [])} for step in self.steps
        ]
        # every op by exact record name with its slice (a corridor record may land
        # several slices after its owner), and how long each kept cell stays tagged
        self.op_first: dict[str, tuple[int, dict[str, Any]]] = {}
        for t, ops in enumerate(self.ops_at):
            for name, op in ops.items():
                self.op_first.setdefault(name, (t, op))
        self.kept_until = corridor_kept_until((t, op) for t, ops in enumerate(self.ops_at) for op in ops.values())
        self.spider_basis = self._spider_bases()
        self.claims: dict[Node, _Claim] = {}
        self.pipes: list[Pipe] = []
        # one pipe per box: two coplanar boxes z-fight into stripes, so a second
        # pipe between the same two voxels is a builder bug and fails loud
        self.pipe_boxes: dict[tuple[Node, Node], Pipe] = {}
        # pipes whose lateral faces may legitimately differ from an end cube's, and
        # why: a release between two commit records
        self.exempt_boxes: dict[tuple[Node, Node], str] = {}
        #: ``kept_hadamard``: kept-cell ancilla voxels whose time pipe from below is a Hadamard
        self.kept_h_nodes: set[Node] = set()
        # a dangling trunk's tip faces at its commit slice, prepared hub-coloured:
        # ``(row, col, t) -> (base spider, tip faces)``
        self.commit_tips: dict[Node, tuple[str, set[str]]] = {}
        self.stubs: list[Stub] = []
        self.world_lines: list[WorldLine] = []
        self.covered: dict[Node, set[str]] = {}
        self.violations: list[str] = []
        # a kept cell's spatial faces (see ``_derive_ancilla``) and which leg it
        # belongs to, so same-leg cells join
        self.ancilla_faces: dict[Node, dict[str, str]] = {}
        self.ancilla_leg: dict[Node, tuple[str, int]] = {}
        # patch life bookkeeping
        self.reinit_at: dict[tuple[int, int], tuple[str, str]] = {}   # (q, t) -> (readout, prep)
        self.reset_at: set[tuple[int, int]] = set()
        # THE READOUT-TIMING RULE (``postprocess.flow_order.readout_dates``): a life that
        # ends in a readout is read out in the slice of its last record, ``lives[*].end.t``.
        # ``readout_at``: (q, that slice) -> readout basis.  ``read_out``: every (q, t)
        # after it and before the next life on q starts -- no patch is there.  Both stay
        # empty for a document without a ``lives`` block (then ``reinit_at`` dates it).
        self.has_lives = doc.get("lives") is not None
        self.readout_at: dict[tuple[int, int], str] = {}
        self.read_out: set[tuple[int, int]] = set()
        by_q: dict[int, list[dict[str, Any]]] = {}
        for life in doc.get("lives") or ():
            by_q.setdefault(int(life["q"]), []).append(life)
        for q, lives in by_q.items():
            lives.sort(key=lambda life: int(life["start"]["t"]))
            for i, life in enumerate(lives):
                end = life["end"]
                if end.get("kind") != "readout":
                    continue
                t_end = int(end["t"])
                if end.get("basis") is None:
                    raise ValueError(f"q{q} {life['line']} life {life['life']}: read out at t{t_end} in no basis")
                self.readout_at[(q, t_end)] = str(end["basis"])
                t_next = int(lives[i + 1]["start"]["t"]) if i + 1 < len(lives) else self.n_steps
                self.read_out.update((q, t) for t in range(t_end + 1, t_next))
        # ``--kinked-legs``: an oriented kink's slice-t cells carry RECORDED cube letters
        # (``kink_path``, tqec's lettering), painted here as Shelob paints (every letter
        # flipped, the module's CONVENTION) -- the leg side of a kink is not the hub's
        # region material, so TQEC's pipe rule for the region would mis-colour it
        flip = {"X": "Z", "Z": "X"}
        self.kink_faces: dict[Node, dict[str, str]] = {}
        #: an oriented kink's slice-t cell -> its own other slice-t cells; the kink's pipes
        #: are its PATH (``kink_path``), so two of these touching off the path is a closed
        #: seam, not a pipe (``_collect_edges``)
        self.kink_own: dict[Node, frozenset[Node]] = {}
        for t, ops in enumerate(self.ops_at):
            for op in ops.values():
                at_t = []
                for r, c, sl, cube in op.get("kink_path") or ():
                    if int(sl) != 0:
                        continue
                    x, y, z = (flip[str(letter)] for letter in str(cube))
                    self.kink_faces[(int(r), int(c), t)] = {"e": x, "w": x, "n": y, "s": y, "up": z, "down": z}
                    at_t.append((int(r), int(c), t))
                for node in at_t:
                    self.kink_own[node] = frozenset(at_t)
        #: consecutive slice-t cells of a kink path: the only pipes among its own cells
        self.kink_path_pairs: set[frozenset[Node]] = set()
        for t, ops in enumerate(self.ops_at):
            for op in ops.values():
                path = [(int(r), int(c), t + int(sl)) for r, c, sl, _cube in op.get("kink_path") or ()]
                self.kink_path_pairs |= {frozenset((a, b)) for a, b in zip(path, path[1:])}

    # ---- where a patch is

    def _state(self, q: int, t: int) -> tuple[int, Coord, bool] | None:
        """The run q is in at slice ``t``; a patch consumed earlier stays where it last
        was."""
        runs = self.runs.get(q)
        if not runs:
            return None
        index = bisect_right(self._run_starts[q], t) - 1
        return runs[index] if index >= 0 else None

    def _coord(self, q: int, t: int) -> Coord | None:
        state = self._state(q, t)
        return None if state is None else state[1]

    def _rotated(self, q: int, t: int) -> bool:
        state = self._state(q, t)
        return bool(state is not None and state[2])

    def _coord_of(self, t: int):
        return lambda q: self._coord(int(q), t)

    def _rotated_of(self, t: int):
        return lambda q: self._rotated(int(q), t)

    # ---- op bookkeeping

    def _spider_bases(self) -> dict[str, str]:
        """``base spider -> hub basis`` over every measurement op; parts must agree."""
        out: dict[str, str] = {}
        for t, ops in enumerate(self.ops_at):
            for name, op in ops.items():
                if str(op.get("kind")) in _IDLE_OP_KINDS:
                    continue  # no hub
                base = partial_root(name)
                basis = hub_basis(op)
                if str(op.get("kind")) == CORRIDOR_KIND and op.get("h_blocks"):
                    # a walled leg's corridor is in the CONJUGATE of the leg basis up to its
                    # H block (the port cell); the record's leg basis is the target's
                    basis = conjugate(basis)
                if out.setdefault(base, basis) != basis:
                    raise ValueError(f"timestep {t}: {name} hub basis {basis} but {base} was {out[base]}")
        return out

    def _time_kind(self, spider: str, where: str) -> str:
        basis = self.spider_basis.get(spider)
        if basis is None:
            raise ValueError(f"{where}: {spider!r} has no measurement op anywhere in the document")
        return basis

    def _spatial_kind(self, spider: str, where: str) -> str:
        """Region material: TQEC's pipe rule, the conjugate of the time type on every side."""
        return conjugate(self._time_kind(spider, where))

    def _cap_role(self, cap_name: str, cell: Coord, t: int) -> tuple[str, dict[str, Any]]:
        """``(role, owner op)`` of a ``concluding <cap_name>`` cell at slice ``t``.

        ``commit``: the owner commits this slice (exact name), so region material.
        ``ancilla``: a horsman leg's kept cell, live from its owner's commit to the
        slice its ``concluding_merge`` record lands in.  Any other cap tag past its
        commit is refused.
        """
        own = self.ops_at[t].get(cap_name)
        if own is not None:
            return "commit", own
        until = self.kept_until.get((cap_name, cell))
        if until is None:
            raise ValueError(
                f"timestep {t}: concluding cap {cap_name!r} at {cell} is neither its owner's commit "
                f"nor a kept cell with a concluding_merge record; one-step settling caps and "
                f"corridor-less concluding merges were retired and such a document is refused"
            )
        if t > until:
            raise ValueError(
                f"timestep {t}: kept cell {cell} of {cap_name!r} is still tagged after its "
                f"concluding_merge landed at timestep {until}"
            )
        first = self.op_first.get(cap_name)
        if first is None:
            raise ValueError(f"timestep {t}: kept cell {cell} names {cap_name!r}, which has no record")
        return "ancilla", first[1]

    # ---- claims

    def _claim(self, node: Node, claim: _Claim) -> None:
        held = self.claims.get(node)
        if held is None or _PRECEDENCE[claim.kind] > _PRECEDENCE[held.kind]:
            self.claims[node] = claim
        elif _PRECEDENCE[claim.kind] == _PRECEDENCE[held.kind] and held.owner != claim.owner:
            raise ValueError(f"cell {node[:2]} at timestep {node[2]}: {held.owner} and {claim.owner} both claim it")
        elif _PRECEDENCE[claim.kind] == _PRECEDENCE[held.kind] and claim.record is not None:
            # a cell tag names the spider, the op record names the commit: keep both
            if held.record not in (None, claim.record):
                raise ValueError(f"cell {node[:2]} at timestep {node[2]}: committed by {held.record} and {claim.record}")
            held.record = claim.record

    def _claim_patch(self, q: int, t: int, where: str) -> Node:
        rc = self._coord(q, t)
        if rc is None:
            raise ValueError(f"{where}: q{q} has no chip cell in the document")
        node = (rc[0], rc[1], t)
        self._claim(node, _Claim(KIND_PATCH, f"q{q}", None, q))
        return node

    def _derive_ancilla(self, owner: dict[str, Any], cell: Coord, t: int) -> str:
        """Record ``ancilla_faces`` / ``ancilla_leg`` for a kept cell and return the
        basis of the concluding merge it serves (its time colour).

        Faces: toward a RELEASED cell of the owner's region (region minus every
        two-step leg's kept cells) -> the hub's colour, a cut; toward another kept
        cell of the same leg -> internal; anything else (including the face toward
        the target) -> the hub-conjugate wall it had at t.  The cell is corridor
        material that survived the release, so the patch orientation is not used."""
        targets = two_step_target_qubits(owner)
        hub = hub_basis(owner)
        region = {(int(r), int(c)) for r, c in (owner.get("region") or ())}
        caps = caps_by_leg(owner)
        mine = [q for q in targets if cell in set(caps.get(q, ()))]
        if not mine:
            raise ValueError(f"timestep {t}: kept cell {cell} of {op_name(owner)} belongs to no two-step leg")
        q = mine[0]
        own_cells = set(caps.get(q, ()))
        kept_all = {k for tq in targets for k in caps.get(tq, ())} | own_cells
        released = region - kept_all
        until = self.kept_until[(op_name(owner), cell)]  # ``_cap_role`` proved it is recorded
        # The lid is the conjugate of the kept cell's readout basis (as in
        # ``_patch_time_kind``) and must equal the merge type of the corridor it feeds:
        # for a walled leg, the conjugate of the leg basis, not the target's basis.
        corridor = self.ops_at[until].get(corridor_label(op_name(owner), q))
        if corridor is None:
            # --group-cross-legs: the legs sharing this kept cell concluding-merge through ONE
            # corridor record, named after the group's first leg, whose ``kept`` triples
            # list every leg it serves
            corridor = next(
                (op for k in mine
                 if (op := self.ops_at[until].get(corridor_label(op_name(owner), k))) is not None
                 and any(int(kq) == q and (int(r), int(c)) == cell for kq, r, c in (op.get("kept") or ()))),
                None,
            )
        if corridor is None:
            raise ValueError(f"timestep {t}: kept cell {cell} of {op_name(owner)} q{q} has no corridor at timestep {until}")
        if corridor.get("kept_hadamard"):
            # ``kept_hadamard``: a transversal H on the kept cell between the slices -- from
            # t+1 every side is the conjugate of what the release left
            hub = conjugate(hub)
            self.kept_h_nodes.add((cell[0], cell[1], t))
        # a dangling trunk's recorded tip face is prepared hub-coloured
        tip_face = {(int(r), int(c)): str(f) for r, c, f in (owner.get("tips") or ())}.get(cell)
        faces: dict[str, str] = {}
        for face, (dr, dc, _dt) in _STEP_OF_FACE.items():
            if face in ("up", "down"):
                continue
            nb = (cell[0] + dr, cell[1] + dc)
            if nb in own_cells:
                faces[face] = OPEN
            elif nb in released or tip_face == face:
                faces[face] = hub
            else:
                faces[face] = conjugate(hub)  # the hub-conjugate wall it had at t
        node = (cell[0], cell[1], t)
        self.ancilla_faces[node] = faces
        self.ancilla_leg[node] = (op_name(owner), q)
        lid = conjugate(str(corridor.get("readout_basis") or ""))
        leg_basis = legs_from_raw(str(corridor["raw"]))[0][1]
        merge_type = conjugate(leg_basis) if corridor.get("h_blocks") else leg_basis
        if lid != merge_type:
            raise ValueError(
                f"timestep {until}: {op_name(corridor)} reads its kept cell {cell} out in "
                f"{corridor.get('readout_basis')!r} but feeds a {merge_type} corridor (rules R5/R6)"
            )
        return lid

    def _collect_claims(self) -> None:
        for t, step in enumerate(self.steps):
            for key, value in step.get("cells", {}).items():
                r, c = parse_cell_key(key)
                if str(value).startswith("kink "):
                    # ``--kinked-legs``: a kink's t-1 cells; their geometry lives in the
                    # record's ``kink_path`` (``verify_tqec`` adds those cubes), not here
                    continue
                kind, name = classify_cell_tag(str(value))
                if kind == "idle":
                    continue  # a no-op block is idle time on the patch's own cell
                if kind == KIND_CAP:
                    role, owner = self._cap_role(name, (r, c), t)
                    spider = partial_root(name)
                    if role == "ancilla":
                        kind = KIND_ANCILLA
                        basis = self._derive_ancilla(owner, (r, c), t)
                        self._claim((r, c, t), _Claim(kind, spider, spider, basis=basis))
                    else:
                        self._claim((r, c, t), _Claim(kind, spider, spider, record=name))
                else:
                    self._claim((r, c, t), _Claim(kind, name, name))
            for name, op in self.ops_at[t].items():
                kind = str(op.get("kind"))
                spider = partial_root(name)
                if kind == "reset":
                    for q in op.get("qubits") or ():
                        node = self._claim_patch(int(q), t, name)
                        self._claim(node, _Claim(KIND_RESET, f"q{int(q)}", None, int(q)))
                        self.reset_at.add((int(q), t))
                    continue
                if kind in _IDLE_OP_KINDS:
                    continue
                assert_wall_cells_are_whole_tiles(name, op.get("region") or (), op.get("h_blocks") or ())
                # a corridor record's kept cell is the owner's ancilla (claimed from the
                # cell tag above), never corridor material of the corridor op
                own_kept = {(int(r), int(c)) for _q, r, c in (op.get("kept") or ())}
                for r, c in op.get("region") or ():
                    self._claim((int(r), int(c), t), _Claim(KIND_CORRIDOR, spider, spider, record=name))
                for q, r, c in op.get("ports") or ():
                    if (int(r), int(c)) not in own_kept:
                        self._claim((int(r), int(c), t), _Claim(KIND_CORRIDOR, spider, spider, record=name))
                    self._claim_patch(int(q), t, name)
                for _q, r, c in op.get("h_blocks") or ():
                    self._claim((int(r), int(c), t), _Claim(KIND_HBLOCK, spider, spider, record=name))
                self._collect_tips(op, t)
                for q, readout, prep in op.get("reinit") or ():
                    key = (int(q), t)
                    if key in self.reinit_at and self.reinit_at[key] != (str(readout), str(prep)):
                        raise ValueError(f"timestep {t}: q{q} has two different reinit records")
                    self.reinit_at[key] = (str(readout), str(prep))
                if kind == "phase_meas":
                    for q, _basis in _phase_legs(op):
                        self._claim_patch(q, t, name)
            for qid, role in step["qubits"].items():
                if (parsed := cell_tags.parse_role(str(role))) is not None and parsed.kind == cell_tags.ROLE_MEAS:
                    self._claim_patch(int(qid), t, f"timestep {t} role {role!r}")

    def _collect_tips(self, op: dict[str, Any], t: int) -> None:
        """Record a dangling trunk's tip faces at the commit slice.

        The router prepares a tip face hub-coloured, like a cut face, and
        ``_derive_ancilla`` paints it so from t+1; painting it as an ordinary wall at t
        would flip its colour with no measurement.  A tip lies on the op's region and
        faces away from it; anything else fails loud."""
        tips = op.get("tips") or ()
        if not tips:
            return
        name = op_name(op)
        region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
        for r, c, f in tips:
            cell, face = (int(r), int(c)), str(f)
            if face not in ("n", "s", "e", "w"):
                raise ValueError(f"timestep {t}: {name} tip {cell} names face {face!r}")
            if cell not in region:
                raise ValueError(f"timestep {t}: {name} tip {cell} is not a cell of its region")
            dr, dc, _dt = _STEP_OF_FACE[face]
            if (cell[0] + dr, cell[1] + dc) in region:
                raise ValueError(
                    f"timestep {t}: {name} tip face {face} of {cell} faces its own region; a tip "
                    f"is the outward face of a dangling trunk's last cell"
                )
            spider = partial_root(name)
            held = self.commit_tips.setdefault((cell[0], cell[1], t), (spider, set()))
            if held[0] != spider:
                raise ValueError(f"timestep {t}: tip {cell} recorded by both {held[0]} and {spider}")
            held[1].add(face)

    # ---- edges

    def _add_pipe(
        self, a: Node, b: Node, *, seam: bool = False, grey: bool = False, leg_basis: str | None = None,
        merge_type: str | None = None, rotated: bool = False,
    ) -> None:
        """Join two face-adjacent voxels.  ``grey``: a pickup/S seam.  ``leg_basis``:
        a concluding-merge pipe INTO THE TARGET PATCH, the leg's own merge -- time faces in
        the leg basis, sides the patch's wall types on those axes (``rotated``: that
        patch's orientation).  ``merge_type``: concluding-merge corridor material off the
        patch (kept cell -> corridor -> port), by TQEC's pipe rule: time faces the merge
        type, every side its conjugate."""
        step = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        face = _FACE_OF_STEP.get(step)
        if face is None:
            raise ValueError(f"pipe between non-adjacent voxels {a} and {b}")
        if face not in ("s", "e", "up"):  # keep a < b along the axis: one pipe, one identity
            a, b, face = b, a, _OPPOSITE[face]
        if (a, b) in self.pipe_boxes:
            raise ValueError(f"pipe {a}->{b} is emitted twice; two coplanar boxes would z-fight")
        if leg_basis is not None and merge_type is not None:
            raise ValueError(f"pipe {a}->{b}: leg_basis and merge_type are two paint rules, pass one")
        axis = _AXIS_OF_FACE[face]
        if grey:
            faces = {f: GREY for f in _LATERAL[axis]}
        elif leg_basis is not None:
            walls = _spatial_kinds(rotated)
            faces = {f: (leg_basis if f in ("up", "down") else walls[f]) for f in _LATERAL[axis]}
        elif merge_type is not None:
            faces = _merge_pipe_faces(axis, merge_type)
        else:
            faces = self._pipe_faces(a, b, axis)
        pipe = Pipe(a, b, axis, faces, seam)
        self.pipe_boxes[(a, b)] = pipe
        self.pipes.append(pipe)
        self.covered.setdefault(a, set()).add(face)
        self.covered.setdefault(b, set()).add(_OPPOSITE[face])

    def _pipe_faces(self, a: Node, b: Node, axis: str) -> dict[str, str]:
        """Paint the four lateral faces from both endpoints' would-be face kinds.

        Precedence typed > H > GREY > OPEN; two typed kinds that disagree are an
        error.  A patch contributes only its spatial faces (its time faces are
        ports or life boundaries, not pipe material), so a seam pipe reads as
        the region's colours with the patch's boundary types -- across an H block
        that is the mixed seam.  Where an ancilla tile meets region material the
        tile paints alone: the pipe from a cap cell at t to its ancilla at t+1
        is the ancilla's memory pipe, and the region cube's top is the split.
        """
        donors = [a, b]
        kinds_ab = {self.claims[a].kind, self.claims[b].kind}
        if KIND_ANCILLA in kinds_ab and kinds_ab & _REGION_KINDS:
            donors = [n for n in (a, b) if self.claims[n].kind == KIND_ANCILLA]
            if axis == "t" and any(n in self.kept_h_nodes for n in donors):
                # ``kept_hadamard``: the split AND a transversal H: every side changes colour
                self.exempt_boxes[(a, b)] = "kept_h"
        faces: dict[str, str] = {}
        for face in _LATERAL[axis]:
            kinds = [self._face_kind(node, face, as_pipe_material=True) for node in donors]
            typed = {k for k in kinds if k in (X, Z)}
            if len(typed) > 1 and self._across_release(a, b, axis):
                # every commit's region is released at the end of its slice, so a partial
                # chain's shared cell is re-prepared by the next record: the pipe keeps the
                # earlier record's colours and the change, a release, is exempt
                kinds = kinds[:1]
                self.exempt_boxes[(a, b)] = "release"
            elif len(typed) > 1:
                raise ValueError(f"pipe {a}->{b}: face {face} is {sorted(typed)} at its two ends")
            faces[face] = max(kinds, key=lambda k: _PAINT_RANK[k])
        if any(faces[f] == OPEN for f in faces):
            raise ValueError(f"pipe {a}->{b}: no endpoint paints face(s) {[f for f in faces if faces[f] == OPEN]}")
        return faces

    def _across_release(self, a: Node, b: Node, axis: str) -> bool:
        """A time pipe between region material of two DIFFERENT commit records: the
        earlier one is released (measured out) at the end of its slice."""
        ca, cb = self.claims[a], self.claims[b]
        return (
            axis == "t" and ca.kind in _REGION_KINDS and cb.kind in _REGION_KINDS
            and ca.record is not None and cb.record is not None and ca.record != cb.record
        )

    def _read_out_here(self, node: Node) -> bool:
        """A kept cell is read out (``readout_basis``) at the end of the slice its
        concluding_merge lands in, so no time pipe leaves it."""
        leg = self.ancilla_leg.get(node)
        return leg is not None and self.kept_until.get((leg[0], node[:2])) == node[2]

    def _same_kept_piece(self, a: Node, b: Node) -> bool:
        """Two kept cells of the SAME two-step leg (a multi-cell kept piece) are one
        patch and are joined laterally; kept cells of different legs never are."""
        la, lb = self.ancilla_leg.get(a), self.ancilla_leg.get(b)
        return la is not None and la == lb

    def _face_kind(self, node: Node, face: str, *, as_pipe_material: bool = False) -> str:
        claim = self.claims[node]
        if node in self.kink_faces and claim.kind in _REGION_KINDS:
            return self.kink_faces[node][face]
        if claim.kind == KIND_HBLOCK:
            return H
        if claim.kind in _GREY_KINDS:
            return GREY
        where = f"cell {node[:2]} at timestep {node[2]}"
        if face in ("up", "down"):
            if claim.kind == KIND_PATCH:
                return OPEN if as_pipe_material else self._patch_time_kind(claim.q, node[2], face)
            if claim.kind == KIND_ANCILLA and claim.basis is not None:
                return claim.basis  # the colour of the concluding merge it serves
            return self._time_kind(claim.spider, where)
        if claim.kind == KIND_ANCILLA:
            derived = self.ancilla_faces.get(node)
            if derived is not None:
                return derived[face]
        if claim.kind == KIND_PATCH:
            return _spatial_kinds(self._rotated(claim.q, node[2]))[face]  # a patch: its own orientation
        if claim.kind == KIND_ANCILLA:
            return _SPATIAL_KIND[face]  # an ancilla tile: the default orientation
        tip = self.commit_tips.get(node)
        if tip is not None and face in tip[1]:
            # a dangling trunk's tip face is hub-coloured from t, as ``ancilla_faces``
            # paints it from t+1: no colour flip without a measurement
            if claim.kind not in _REGION_KINDS or claim.spider != tip[0]:
                raise ValueError(f"{where}: {tip[0]} records a tip here but the cube is {claim.kind} of {claim.spider}")
            return self._time_kind(claim.spider, where)
        return self._spatial_kind(claim.spider, where)  # corridor / cap: TQEC's pipe rule

    def _link(self, q: int, t: int) -> bool:
        """Does q's world-line connect slice ``t-1`` to slice ``t``?"""
        if t <= 0 or t >= self.n_steps:
            return False
        if not (self._alive(q, t - 1) and self._alive(q, t)):
            return False
        if (q, t) in self.reinit_at:
            return False
        if (q, t - 1) in self.readout_at or (q, t - 1) in self.read_out or (q, t) in self.read_out:
            return False  # read out at the end of t-1, or no patch on one side
        return (q, t - 1) not in self.reset_at and (q, t) not in self.reset_at

    def _readout_lid(self, q: int, t: int) -> str | None:
        """The colour of the lid that closes q's patch at the END of slice ``t`` (the
        conjugate of its readout basis), or ``None`` when it is not read out there.
        With a ``lives`` block the readout is in the slice of the life's last record;
        without one, in the slice before the next life's ``reinit``."""
        if self.has_lives:
            basis = self.readout_at.get((q, t))
            return None if basis is None else conjugate(basis)
        rec = self.reinit_at.get((q, t + 1))
        return None if rec is None else conjugate(rec[0])

    def _alive(self, q: int, t: int) -> bool:
        if not (0 <= t < self.n_steps):
            return False
        if str(q) in self.steps[t]["qubit_xy"]:
            return True
        rc = self._coord(q, t)
        claim = self.claims.get((rc[0], rc[1], t)) if rc is not None else None
        return claim is not None and claim.q == q

    def _patch_time_kind(self, q: int, t: int, face: str) -> str:
        """A patch time face's colour: the CONJUGATE of the basis it is prepared / read
        out in, i.e. the merge type it serves.  The region follows the same rule
        (prepared hub-conjugate, drawn in the hub's colour)."""
        if face == "down":
            if self._link(q, t):
                return OPEN  # covered by the pipe / world-line below
            rec = self.reinit_at.get((q, t))
            return conjugate(rec[1]) if rec is not None else OPEN  # prepared here, else a port
        if self._link(q, t + 1):
            return OPEN
        lid = self._readout_lid(q, t)
        return lid if lid is not None else OPEN  # read out here, else a port

    def _seam_pipe(self, op: dict[str, Any], seam: dict[str, Any], t: int) -> None:
        q = int(seam["q"])
        port = (int(seam["port"][0]), int(seam["port"][1]), t)
        patch = (*self._coord(q, t), t)
        if port not in self.claims or patch not in self.claims:
            raise ValueError(f"{op_name(op)}: seam q{q} between {port} and {patch} needs both cubes")
        self._add_pipe(port, patch, seam=True)

    def _collect_edges(self) -> None:
        # (a) corridor runs and (b) same-cell persistence, per spider
        for node, claim in self.claims.items():
            if claim.spider is None:
                continue
            r, c, t = node
            for nb in ((r + 1, c, t), (r, c + 1, t), (r, c, t + 1)):
                other = self.claims.get(nb)
                if other is None or other.spider != claim.spider:
                    continue
                if other.kind in _GREY_KINDS or claim.kind in _GREY_KINDS:
                    continue
                if (nb[2] == t and claim.record is not None and other.record is not None
                        and claim.record != other.record):
                    # two RECORDS of one base spider in one slice (``--split-stars`` parts, a
                    # partial and its continuation) are separate joint measurements: their
                    # regions touch without merging, as two ops' regions do
                    continue
                if (nb[2] == t and nb in self.kink_own.get(node, ())
                        and frozenset((node, nb)) not in self.kink_path_pairs):
                    continue  # a kink touching its own path off its order: a closed seam
                if nb[2] == t and KIND_ANCILLA in (claim.kind, other.kind) and not self._same_kept_piece(node, nb):
                    continue  # per-target ancillas are disconnected islands, never one region
                if nb[2] == t + 1 and self._read_out_here(node):
                    # a kept cell read out after its concluding merge joins nothing above it,
                    # even a later record's region on the same cell
                    continue
                self._add_pipe(node, nb)
        for t, ops in enumerate(self.ops_at):
            for name, op in ops.items():
                kind = str(op.get("kind"))
                if kind == "joint_meas":
                    # (c) the hub's seam fires at the commit slice; a two-step leg's
                    # cap sits adjacent, unmerged, until (d)
                    for seam in op_seams(op, self._coord_of(t), self._rotated_of(t)):
                        if seam["step"] == 1:
                            self._seam_pipe(op, seam, t)
                elif kind == "phase_meas":
                    self._phase_edges(op, t)
                elif kind == CORRIDOR_KIND:
                    # (d) the concluding merge is its own record at its own slice
                    self._corridor_edges(op, t)
        self._world_lines()

    def _corridor_edges(self, op: dict[str, Any], t: int) -> None:
        """A two-step leg's concluding merge: kept cell -> corridor -> target at slice ``t``.

        The kept cell's exit face must carry the corridor's colour (a cross-basis leg
        leaves through a hub-conjugate wall); a mismatch is a recoloured wall and is
        recorded as a violation."""
        name = op_name(op)
        owner_name, q = corridor_owner(name)
        first = self.op_first.get(owner_name)
        if first is None:
            raise ValueError(f"{name}: owner {owner_name!r} has no record")
        if op.get("group_targets"):
            self._group_corridor_edges(op, t, first[1])
            return
        seam = corridor_seam(op, self._coord_of(t), first[1], self._rotated_of(t))
        kept = (int(seam["kept"][0]), int(seam["kept"][1]))
        kept_node = (kept[0], kept[1], t)
        if self.claims.get(kept_node) is None or self.claims[kept_node].kind != KIND_ANCILLA:
            raise ValueError(f"timestep {t}: {name}: kept cell {kept} is not a live ancilla here")
        corridor = [(int(r), int(c)) for r, c in seam["corridor"]]
        patch = self._claim_patch(q, t, f"{name} concluding merge")
        if str(q) not in (self.steps[t - 1].get("qubit_xy") or {}):
            self.violations.append(
                f"timestep {t}: {name} concluding-merges q{q} but q{q} was freed before the merge"
            )
        # the pipe of the leg's merge type attaches to a face of the leg's colour:
        # for an X-type merge that is the kept cell's X (blue for a Z hub) face
        exit_face = str(seam["exit_face"])
        mine = self.ancilla_faces.get(kept_node, {}).get(exit_face)
        want = conjugate(str(seam["basis"])) if seam["wall"] else str(seam["basis"])
        if mine is not None and mine != want:
            self.violations.append(
                f"timestep {t}: {name} leaves the kept cell {kept} through its {mine} face but merges in "
                f"{want} -- a wall recoloured with no measurement (R4)"
            )
        chain: list[Node] = [kept_node, *((r, c, t) for r, c in corridor), patch]
        for a, b in zip(chain, chain[1:]):
            if b not in self.claims:
                raise ValueError(f"timestep {t}: {name}: corridor cell {b[:2]} is not claimed")
            if b == patch:
                # the last pipe enters the target: the leg's own merge in the target's
                # basis (beyond a walled leg's H block that is no longer ``want``), whose
                # sides are the patch's walls on that axis
                self._add_pipe(a, b, seam=True, leg_basis=str(seam["basis"]), rotated=self._rotated(q, t))
                continue
            lo, hi = sorted((a, b))
            drawn = self.pipe_boxes.get((lo, hi))
            if drawn is not None:
                # corridor-internal: the region pass in ``_collect_edges`` already drew it
                # from the two corridor claims; it must be the same material, or the two
                # passes disagree about the corridor
                if drawn.faces != _merge_pipe_faces(drawn.axis, want):
                    raise ValueError(
                        f"timestep {t}: {name}: corridor pipe {lo}->{hi} is drawn {drawn.faces} but a "
                        f"{want} merge corridor is {_merge_pipe_faces(drawn.axis, want)}"
                    )
                continue
            self._add_pipe(a, b, seam=True, merge_type=want)

    def _group_corridor_edges(self, op: dict[str, Any], t: int, owner: dict[str, Any]) -> None:
        """``--group-cross-legs``: a cross-basis GROUP's concluding merge -- ONE thin tree from the kept cell
        (through its exit face) to every target's port, one merge of the leg type.  Tree
        edges are exactly the 4-adjacent pairs of tree cells (``corridor_group_seam``
        proved the tree acyclic); the kept cell joins only the root; each port pipes into
        its own target in the target's basis."""
        name = op_name(op)
        gseam = corridor_group_seam(op, self._coord_of(t), owner, self._rotated_of(t))
        kept = (int(gseam["kept"][0]), int(gseam["kept"][1]))
        kept_node = (kept[0], kept[1], t)
        if self.claims.get(kept_node) is None or self.claims[kept_node].kind != KIND_ANCILLA:
            raise ValueError(f"timestep {t}: {name}: kept cell {kept} is not a live ancilla here")
        want = str(gseam["basis"])
        exit_face = str(gseam["exit_face"])
        mine = self.ancilla_faces.get(kept_node, {}).get(exit_face)
        if mine is not None and mine != want:
            self.violations.append(
                f"timestep {t}: {name} leaves the kept cell {kept} through its {mine} face but merges in "
                f"{want} -- a wall recoloured with no measurement (R4)"
            )
        tree = [(int(r), int(c)) for r, c in gseam["corridor"]]
        tset = set(tree)
        step = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}[exit_face]
        root = (kept[0] + step[0], kept[1] + step[1])
        edges = [(kept_node, (root[0], root[1], t))]
        for (r, c) in tree:
            for nb in ((r + 1, c), (r, c + 1)):
                if nb in tset:
                    edges.append(((r, c, t), (nb[0], nb[1], t)))
        for a, b in edges:
            if b not in self.claims:
                raise ValueError(f"timestep {t}: {name}: tree cell {b[:2]} is not claimed")
            lo, hi = sorted((a, b))
            drawn = self.pipe_boxes.get((lo, hi))
            if drawn is not None:
                if drawn.faces != _merge_pipe_faces(drawn.axis, want):
                    raise ValueError(
                        f"timestep {t}: {name}: tree pipe {lo}->{hi} is drawn {drawn.faces} but a "
                        f"{want} merge region is {_merge_pipe_faces(drawn.axis, want)}"
                    )
                continue
            self._add_pipe(a, b, seam=True, merge_type=want)
        for tq in gseam["qs"]:
            patch = self._claim_patch(tq, t, f"{name} concluding merge")
            if str(tq) not in (self.steps[t - 1].get("qubit_xy") or {}):
                self.violations.append(
                    f"timestep {t}: {name} concluding-merges q{tq} but q{tq} was freed before the merge"
                )
            port = (int(gseam["ports"][tq][0]), int(gseam["ports"][tq][1]), t)
            self._add_pipe(port, patch, seam=True, leg_basis=str(gseam["bases"][tq]),
                           rotated=self._rotated(int(tq), t))

    def _phase_edges(self, op: dict[str, Any], t: int) -> None:
        legs = _phase_legs(op)
        if len(legs) != 1:
            raise ValueError(f"{op_name(op)}: a phase measurement has one chip leg, found {legs}")
        q, basis = legs[0]
        patch_rc = self._coord(q, t)
        if patch_rc is None:
            raise ValueError(f"{op_name(op)}: leg q{q} has no chip cell")
        rotated = self._rotated(q, t)
        patch = (*patch_rc, t)
        region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
        ports = [(int(pq), int(r), int(c)) for pq, r, c in (op.get("ports") or ())]
        spider = partial_root(op_name(op))
        if ports:
            # an S / S-dagger: one blocked patch beside the target, no corridor, no
            # magic state -- the record carries the port, the region is that cell
            # and the snapshot tags it ``S patch``
            if len(ports) != 1 or ports[0][0] != q or region != {ports[0][1:]}:
                raise ValueError(f"{op_name(op)}: ports {ports} / region {sorted(region)} are not one S patch on q{q}")
            cell = ports[0][1:]
            claim = self.claims.get((cell[0], cell[1], t))
            if claim is None or claim.kind != KIND_PICKUP_S or claim.owner != spider:
                raise ValueError(f"{op_name(op)}: port {cell} carries no '{spider} S patch' tag at timestep {t}")
            face = face_between(cell, patch_rc)
            axis = "ns" if face in "ns" else "ew"
            if patch_face_axis(basis, rotated) != axis:
                raise ValueError(
                    f"{op_name(op)}: S patch merges in {basis} through the {face} face of {cell}, but a "
                    f"patch's {basis} boundary lies on its {patch_face_axis(basis, rotated)} faces"
                )
            self._add_pipe((cell[0], cell[1], t), patch, seam=True, grey=True)
            return
        if not region:
            raise ValueError(f"{op_name(op)}: phase measurement records neither a port nor a corridor")
        for node, claim in list(self.claims.items()):
            if node[2] == t and claim.owner == spider and claim.kind == KIND_PICKUP_S:
                raise ValueError(f"{op_name(op)}: '{spider} S patch' tag at {node[:2]} but the op records no port")
        seam = phase_seam(op, patch_rc, region, basis, rotated)
        self._add_pipe((seam[0], seam[1], t), patch, seam=True)
        cell, face = pickup_cell(op, region, seam, patch_rc, self.bounds)
        dr, dc, _dt = _STEP_OF_FACE[face]
        outside = (cell[0] + dr, cell[1] + dc, t)
        self._claim(outside, _Claim(KIND_PICKUP_T, spider, spider))
        self._add_pipe((cell[0], cell[1], t), outside, grey=True)

    # ---- world-lines

    def _world_lines(self) -> None:
        for q in sorted(self.runs):
            alive = [t for t in range(self.n_steps) if self._alive(q, t)]
            if not alive:
                raise ValueError(f"q{q} is placed but never alive in any slice")
            if alive != list(range(alive[0], alive[-1] + 1)):
                raise ValueError(f"q{q} is alive in non-contiguous slices {alive}")
            where = lambda t: self._state(q, t)[1:]  # noqa: E731  (cell, rotated) at slice t
            has_cube = lambda t: (*self._coord(q, t), t) in self.claims  # noqa: E731
            # time pipes between consecutive patch/reset cubes AT ONE CELL
            for t in alive[1:]:
                r, c = where(t)[0]
                if self._link(q, t) and has_cube(t - 1) and has_cube(t) and where(t - 1)[0] == (r, c):
                    self._add_pipe((r, c, t - 1), (r, c, t))
            # idle runs: one box per stretch at one cell in one orientation
            t = alive[0]
            while t <= alive[-1]:
                if has_cube(t):
                    if (q, t) in self.read_out:
                        self.violations.append(
                            f"q{q} is used at timestep {t}, after its patch life was read out "
                            "and before the next one starts (the lives block and the records disagree)"
                        )
                    t += 1
                    continue
                if (q, t) in self.read_out:
                    t += 1  # read out earlier (the readout-timing rule): no patch here
                    continue
                t0 = t
                while (t + 1 <= alive[-1] and not has_cube(t + 1) and self._link(q, t + 1)
                       and where(t + 1) == where(t0)):
                    t += 1
                t1 = t
                self._idle_run(q, *where(t0)[0], t0, t1, rotated=where(t0)[1])
                t = t1 + 1

    def _idle_run(self, q: int, r: int, c: int, t0: int, t1: int, *, rotated: bool = False) -> None:
        join_below = self._link(q, t0) and (r, c, t0 - 1) in self.claims
        join_above = self._link(q, t1 + 1) and (r, c, t1 + 1) in self.claims
        if not self.show_idle:
            faces = _spatial_kinds(rotated)
            if join_below:
                self.stubs.append(Stub((r, c, t0 - 1), "up", faces))
                self.covered.setdefault((r, c, t0 - 1), set()).add("up")
            if join_above:
                self.stubs.append(Stub((r, c, t1 + 1), "down", faces))
                self.covered.setdefault((r, c, t1 + 1), set()).add("down")
            return
        faces = _spatial_kinds(rotated)
        if join_below:
            self.covered.setdefault((r, c, t0 - 1), set()).add("up")
        else:
            rec = self.reinit_at.get((q, t0))
            if rec is not None:
                faces["down"] = conjugate(rec[1])  # as _patch_time_kind
        if join_above:
            self.covered.setdefault((r, c, t1 + 1), set()).add("down")
        else:
            lid = self._readout_lid(q, t1)
            if lid is not None:
                faces["up"] = lid  # as _patch_time_kind
        self.world_lines.append(WorldLine(q, r, c, t0, t1, faces, join_below, join_above))

    # ---- assemble

    def build(self) -> PipeDiagram:
        self._collect_claims()
        self._collect_edges()
        cubes: dict[Node, Cube] = {}
        for node, claim in self.claims.items():
            covered = self.covered.get(node, set())
            faces = {}
            for face in FACES:
                if face in covered:
                    continue
                kind = self._face_kind(node, face)
                if kind != OPEN:
                    faces[face] = kind
            cubes[node] = Cube(node, claim.kind, claim.owner, faces)
        self.violations.extend(continuity_violations(cubes, self.pipes, self.stubs, self.world_lines, self.exempt_boxes))
        return PipeDiagram(cubes, self.pipes, self.stubs, self.world_lines, self.bounds, self.n_steps, list(self.violations),
                           {k for k, why in self.exempt_boxes.items() if why == "kept_h"})


def continuity_violations(
    cubes: dict[Node, Cube],
    pipes: list[Pipe],
    stubs: list[Stub],
    world_lines: list[WorldLine],
    exempt_boxes: dict[tuple[Node, Node], str] | None = None,
) -> list[str]:
    """Every place a pipe's lateral face meets a visible, coplanar face of a cube at
    one of its ends in a different colour: a boundary recoloured along a flat
    surface with no measurement.  Two pipes in one box fail loud (they z-fight
    into stripes).

    Exempt, because a measurement or a non-Pauli block sits at the change:
    an H or GREY face (a Hadamard block; a pickup or reset); a patch cube's time
    face (the readout / preparation of a patch life); a pipe in ``exempt_boxes``
    (a release between two commit records).  Anything
    else is the record asking for it or the viewer painting one surface two
    ways -- both are what ``strict`` refuses.
    """
    exempt = exempt_boxes or {}
    out: list[str] = []
    boxes: set[tuple[Node, Node]] = set()
    for pipe in pipes:
        if (pipe.a, pipe.b) in boxes:
            raise ValueError(f"pipe {pipe.a}->{pipe.b} is drawn twice; two coplanar boxes z-fight")
        boxes.add((pipe.a, pipe.b))
        if (pipe.a, pipe.b) in exempt:
            continue
        for end in (pipe.a, pipe.b):
            cube = cubes.get(end)
            if cube is None:
                raise ValueError(f"pipe {pipe.a}->{pipe.b} ends at {end}, which has no cube")
            out.extend(_face_mismatches(f"pipe {pipe.a}->{pipe.b}", pipe.faces, cube))
    for stub in stubs:
        out.extend(_face_mismatches(f"stub {stub.node} {stub.direction}", stub.faces, cubes[stub.node]))
    for line in world_lines:
        spatial = {f: k for f, k in line.faces.items() if f not in ("up", "down")}
        for joined, t in ((line.join_below, line.t0 - 1), (line.join_above, line.t1 + 1)):
            if joined:
                out.extend(_face_mismatches(f"q{line.q} world-line t{line.t0}-t{line.t1}", spatial, cubes[(line.r, line.c, t)]))
    return out


def _face_mismatches(what: str, faces: dict[str, str], cube: Cube) -> list[str]:
    out = []
    for face, kind in faces.items():
        shown = cube.faces.get(face)
        if shown is None or shown == kind or {shown, kind} & {H, GREY}:
            continue
        if cube.kind == KIND_PATCH and face in ("up", "down"):
            continue  # a patch life's readout / preparation
        out.append(
            f"timestep {cube.node[2]}: {what} has a {kind} {face} face but the {cube.kind} cube at "
            f"{cube.node[:2]} shows {shown} there -- a boundary recoloured with no measurement"
        )
    return out


def _merge_pipe_faces(axis: str, merge_type: str) -> dict[str, str]:
    """The lateral faces of a merge-region pipe along ``axis`` (TQEC's pipe rule: time
    faces carry the merge type, every side its conjugate)."""
    return {f: (merge_type if f in ("up", "down") else conjugate(merge_type)) for f in _LATERAL[axis]}


def _phase_legs(op: dict[str, Any]) -> list[tuple[int, str]]:
    """``[(chip qubit, basis)]`` of a ``phase_meas`` record (off-chip legs skipped)."""
    legs = legs_from_raw(str(op["raw"]))
    if not legs:
        raise ValueError(f"{op_name(op)}: phase raw {op['raw']!r} lists no leg")
    return [(int(q), basis) for q, basis in legs if q >= 0]


def build_pipe_diagram(
    doc: dict[str, Any], *, chip: tuple[int, int] | None = None, show_idle: bool = True, strict: bool = False
) -> PipeDiagram:
    """The block graph of one raw schedule document (see the module docstring).

    ``chip`` fixes the lattice size (and so the perimeter T pickups hang off);
    ``show_idle`` draws idle patch slices as world-line boxes, otherwise a patch
    cube whose life continues into a hidden slice gets an open-ended stub.

    ``strict`` refuses a document with any ``PipeDiagram.violations`` (a concluding merge
    joining faces of two colours, or without its target).
    """
    diagram = _Builder(doc, chip=chip, show_idle=show_idle).build()
    if strict and diagram.violations:
        raise ValueError(
            f"{len(diagram.violations)} lattice violation(s) in the record; first: {diagram.violations[0]}"
        )
    return diagram
