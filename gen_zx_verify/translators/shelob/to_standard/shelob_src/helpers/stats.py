"""
Metrics derived from a routing schedule document (``build_schedule_document`` / ``*.json``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from translators.shelob.to_standard.shelob_src.routing.cell_tags import parse_cell_key, xy_rc

if TYPE_CHECKING:  # import cycle: routing_schedule -> chip_object only, but keep stats leaf-level
    from translators.shelob.to_standard.shelob_src.routing.routing_schedule import RouteCounters

# OpenQASM 2: skip structural / non-unitary lines when counting "gates" for throughput.
_QASM_SKIP_FIRST = frozenset(
    {
        "openqasm",
        "include",
        "qreg",
        "creg",
        "barrier",
        "measure",
        "gate",
        "opaque",
        "if",
    }
)

#used for throughput calculation 
def count_qasm_gates(qasm_path: Path) -> int:
    """
    Count gate-application lines in an OpenQASM file (one count per statement ending
    in ``;``), excluding declarations, barriers, measurement, and ``gate``/``opaque``
    definitions.
    """
    if not qasm_path.is_file():
        return 0
    text = qasm_path.read_text(encoding="utf-8")
    n = 0
    for raw in text.splitlines():
        s = raw.split("//", 1)[0].strip()
        if not s:
            continue
        if not s.endswith(";"):
            continue
        head = s[:-1].strip()
        if not head:
            continue
        first = head.split(None, 1)[0].lower()
        if first in _QASM_SKIP_FIRST:
            continue
        n += 1
    return n


def throughput_gates_per_timestep(original_gate_count: int, routing_timesteps: int) -> float | None:
    """``original_gate_count / routing_timesteps``, or ``None`` if undefined."""
    if routing_timesteps <= 0:
        return None
    return original_gate_count / routing_timesteps



#used for active volume calculations 
def active_indexes_timestep(timestep: dict[str, Any]) -> int:
    """
    Active grid sites for one timestep: every listed data qubit (init/meas/…)
    plus every path cell.
    """
    nq = len(timestep.get("qubits", {}))
    nc = len(timestep.get("cells", {}))
    return nq + nc

#sum over all paths and qubits for all timesteps (active volume calculations)
def total_active_indexes(doc: dict[str, Any]) -> int:
    """Sum of :func:`active_indexes_timestep` over all timesteps in ``doc``."""
    steps = doc.get("timesteps", [])
    return sum(active_indexes_timestep(t) for t in steps)


#finds the len(x) and len(y) of the occupied cells for each timestep (spacetime volume calculations)
def occupied_cells(timestep: dict[str, Any]) -> list[tuple[int, int]]:
    """All occupied (row, col) sites for bbox: data qubits + paths + op regions.

    The ONE definition of "occupied": ``spacetime_volume``'s bounding box and the
    viewers' framing (``postprocess.schedule_doc.chip_extent`` / ``global_bbox``) both
    read it, so the drawn chip edge is the measured one.

    ``cells`` is an end-of-timestep snapshot, and corridors are released at
    commit (a partial commit releases its whole region), so the snapshot alone
    misses cells that physically carried a route this timestep. Each operation's
    commit-time ``region`` is the authoritative record of those cells, so it is
    always included.  NOTE the coordinate conventions: ``region`` entries are
    already ``[row, col]`` (do not swap), while ``qubit_xy``/``qubit_location``
    are ``[x, y]`` = ``[col, row]`` and must be flipped.
    """
    out: list[tuple[int, int]] = []
    for key in timestep.get("cells", {}):
        out.append(parse_cell_key(key))
    for op in timestep.get("operations", []):
        for rc in op.get("region") or ():
            if isinstance(rc, (list, tuple)) and len(rc) >= 2:
                out.append((int(rc[0]), int(rc[1])))
    xy_map = timestep.get("qubit_xy")
    if isinstance(xy_map, dict) and xy_map:
        for pair in xy_map.values():
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                out.append(xy_rc(pair))
        return out
    for op in timestep.get("operations", []):
        for loc in op.get("qubit_location") or ():
            if isinstance(loc, (list, tuple)) and len(loc) >= 2:
                out.append(xy_rc(loc))
    return out

#iterates over all timesteps and finds the longest x and y axis of occupied cells
def used_chip_bbox_rows_cols(doc: dict[str, Any]) -> tuple[int, int]:
    """
    Axis-aligned bounding box over **all** timesteps: rows used (height) and
    columns used (width), 1-based span. Returns ``(0, 0)`` if nothing is placed.
    """
    coords: list[tuple[int, int]] = []
    for t in doc.get("timesteps", []):
        coords.extend(occupied_cells(t))
    if not coords:
        return 0, 0
    rows = [r for r, _ in coords]
    cols = [c for _, c in coords]
    return max(rows) - min(rows) + 1, max(cols) - min(cols) + 1


#--detailed-log: percentage of chip cells carrying nothing, per ROUTING timestep
def empty_space_pct_per_timestep(
    doc: dict[str, Any], *, chip_rows: int, chip_cols: int
) -> list[float]:
    """Empty-chip percentage for each routing timestep (index 1..N).

    ``100 * (chip area - occupied cells) / chip area`` where occupied is every
    data patch, path/concluding cell and op region (see ``occupied_cells``).
    Slice 0 is the placement-only state: it never carries a route, so it is
    excluded rather than left to dilute the average. The chip area comes from
    the tracker's grid, not the document (the document does not record it);
    an occupied cell outside that grid means the caller passed the wrong chip
    and is refused.
    """
    if chip_rows <= 0 or chip_cols <= 0:
        raise ValueError(f"chip must be non-empty, got {chip_rows}x{chip_cols}")
    area = chip_rows * chip_cols
    out: list[float] = []
    for step in doc.get("timesteps", [])[1:]:
        # a SET: a cell can appear in ``cells`` and again in an op's commit-time
        # ``region``; it is one cell
        occupied = set(occupied_cells(step))
        for r, c in occupied:
            if not (0 <= r < chip_rows and 0 <= c < chip_cols):
                raise ValueError(
                    f"timestep {step.get('timestep')}: occupied cell ({r}, {c}) lies "
                    f"outside the {chip_rows}x{chip_cols} chip -- wrong chip dimensions"
                )
        out.append(100.0 * (area - len(occupied)) / area)
    return out


def spacetime_volume(doc: dict[str, Any]) -> int:
    """
    ``(used rows) × (used cols) × (number of time slices)`` where the used region
    is the smallest rectangle covering all data qubit and path cells across the
    whole schedule, and time slices include the initial state.
    """
    rows_u, cols_u = used_chip_bbox_rows_cols(doc)
    t = len(doc.get("timesteps", []))
    return rows_u * cols_u * t


@dataclass(frozen=True)
class ScheduleStats:
    routing_timesteps: int
    total_active_indexes: int
    spacetime_volume: int
    throughput: float | None

    def summary_line(self) -> str:
        tp = "n/a" if self.throughput is None else f"{self.throughput:.6g}"
        return (
            f"timesteps={self.routing_timesteps}  "
            f"total_active_indexes={self.total_active_indexes}  "
            f"spacetime_volume={self.spacetime_volume}  "
            f"throughput={tp}"
        )


def compute_schedule_stats(doc: dict[str, Any], *, original_gate_count: int | None) -> ScheduleStats:
    """
    Aggregate metrics for a schedule document (in-memory or loaded from JSON).
    ``original_gate_count`` should be the number of QASM gate lines used for throughput.
    """
    rt = max(0, len(doc.get("timesteps", []))-1)
    tai = total_active_indexes(doc)
    stv = spacetime_volume(doc)
    tp: float | None = None
    if original_gate_count is not None:
        tp = throughput_gates_per_timestep(original_gate_count, rt)
    return ScheduleStats(routing_timesteps=rt, total_active_indexes=tai, spacetime_volume=stv, throughput=tp)


@dataclass(frozen=True)
class DetailedScheduleStats:
    """The ``--detailed-log`` extras, appended after :class:`ScheduleStats`.

    ``empty_pct`` is per routing timestep; the log line carries its mean, min
    and max (a per-timestep list would not fit one line). ``bbox`` is the used
    bounding box over all timesteps (``used_chip_bbox_rows_cols``), ``chip`` the
    full grid.
    """

    chip_rows: int
    chip_cols: int
    bbox_rows: int
    bbox_cols: int
    empty_pct: tuple[float, ...]
    split_commits: int
    split_spiders: int
    layers: int
    timesteps_over_layers: int
    #: ``--concluding-merge-plan`` tallies; all zero with the flag off, so the line a control
    #: arm writes is unchanged.  ``concluding_replanned > 0`` means the next-slice model let a
    #: promised cell be taken -- under ``strict`` the route raises instead.
    concluding_planned: int = 0
    concluding_replayed: int = 0
    concluding_replanned: int = 0
    concluding_plan_deferred: int = 0
    #: ``--cut-lives`` rejoins routed alone ahead of unroutable two-step legs; zero
    #: (and absent from the line) otherwise
    rejoin_first: int = 0

    @property
    def empty_pct_mean(self) -> float:
        return sum(self.empty_pct) / len(self.empty_pct)

    def summary_line(self) -> str:
        return (
            f"chip={self.chip_rows}x{self.chip_cols}  "
            f"bbox={self.bbox_rows}x{self.bbox_cols}  "
            f"bbox_area={self.bbox_rows * self.bbox_cols}  "
            f"empty_pct_mean={self.empty_pct_mean:.2f}  "
            f"empty_pct_min={min(self.empty_pct):.2f}  "
            f"empty_pct_max={max(self.empty_pct):.2f}  "
            f"splits={self.split_commits}  "
            f"split_spiders={self.split_spiders}  "
            f"layers={self.layers}  "
            f"timesteps_over_layers={self.timesteps_over_layers}"
            + (
                f"  concluding_planned={self.concluding_planned}  concluding_replayed={self.concluding_replayed}  "
                f"concluding_replanned={self.concluding_replanned}  concluding_plan_deferred={self.concluding_plan_deferred}"
                if self.concluding_planned or self.concluding_replayed or self.concluding_replanned or self.concluding_plan_deferred
                else ""
            )
            + (f"  rejoin_first={self.rejoin_first}" if self.rejoin_first else "")
        )


def compute_detailed_stats(
    doc: dict[str, Any],
    *,
    chip_rows: int,
    chip_cols: int,
    counters: "RouteCounters",
    routing_timesteps: int,
) -> DetailedScheduleStats:
    """Build the ``--detailed-log`` extras from the document plus router tallies.

    Refuses a route with no recorded layers or no routing timesteps: every
    field below would then be undefined, and a line of zeros would read as a
    real measurement.
    """
    empty = empty_space_pct_per_timestep(doc, chip_rows=chip_rows, chip_cols=chip_cols)
    if not empty:
        raise ValueError("detailed stats need at least one routing timestep")
    layers = len(counters.schedule_layers)
    if layers == 0:
        raise ValueError(
            "detailed stats need the router's schedule layers, but none were "
            "recorded -- the schedule items carried no schedule_layer"
        )
    bbox_rows, bbox_cols = used_chip_bbox_rows_cols(doc)
    return DetailedScheduleStats(
        chip_rows=chip_rows,
        chip_cols=chip_cols,
        bbox_rows=bbox_rows,
        bbox_cols=bbox_cols,
        empty_pct=tuple(empty),
        split_commits=counters.split_commits,
        split_spiders=len(counters.split_spider_names),
        layers=layers,
        timesteps_over_layers=routing_timesteps - layers,
        concluding_planned=counters.concluding_planned,
        concluding_replayed=counters.concluding_replayed,
        concluding_replanned=counters.concluding_replanned,
        concluding_plan_deferred=counters.concluding_plan_deferred,
        rejoin_first=counters.rejoin_first,
    )


def append_route_log_line(log_path: Path, display_name: str, message: str) -> None:
    """Append ``<ISO timestamp>\\t<name>\\t<message>`` to a routing log file."""
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{ts}\t{display_name}\t{message}\n")
