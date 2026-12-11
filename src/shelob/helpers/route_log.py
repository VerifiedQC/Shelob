"""Batch routing logs for the depth flow (``--log``).

Line format is ``<ISO timestamp>\\t<name>\\t<summary>``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from shelob.helpers.stats import (
    append_route_log_line,
    compute_detailed_stats,
    compute_schedule_stats,
    count_qasm_gates,
)
from shelob.routing.routing_schedule import RouteCounters, RoutingSchedule

_SRC_ROOT = Path(__file__).resolve().parents[1]


def code_fingerprint() -> str:
    """Short hash over every ``src/**/*.py`` path + size + mtime.

    Cheap (stats only, no file reads) so it can be recomputed per circuit.  Its
    job is detecting that the compiler CHANGED DURING A BATCH, which a header
    (written once, before the change) cannot catch.
    """
    parts = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        stat = path.stat()
        parts.append(f"{path.relative_to(_SRC_ROOT)}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:8]


def append_run_header(
    log_path: Path, *, flags: str, input_path: Path, fingerprint: str
) -> None:
    """Record WHICH run produced the lines below it.

    ``#``-prefixed so the ``ISO\\tname\\tsummary`` data format is untouched and
    any consumer that splits on tabs can skip it.  Without this a log cannot be
    attributed to the flags that produced it.
    """
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"# {stamp}\tRUN\tflags={flags or '(none)'}\t"
            f"input={input_path}\tcode={fingerprint}\n"
        )


def append_code_changed_marker(log_path: Path, previous: str, current: str) -> None:
    """Mark the point in a log where the compiler changed under the run."""
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"# {stamp}\tCODE-CHANGED\t{previous} -> {current}\t"
            f"(lines below are NOT comparable to lines above)\n"
        )


def append_route_success_line(
    log_path: Path,
    display_name: str,
    tracker: RoutingSchedule,
    *,
    document: dict[str, Any],
    qasm_path: Path | None = None,
    extra_suffix: str = "",
    detailed: bool = False,
    counters: RouteCounters | None = None,
) -> None:
    """Append the routed-run stats line (timesteps, volume, throughput, ...).

    ``document`` is ``tracker``'s schedule document, built once by the caller
    (``RoutingSchedule.build_schedule_document``) and shared with its other consumers.

    ``detailed`` (CLI ``--detailed-log``) appends the ``DetailedScheduleStats``
    fields between the standard metrics and ``extra_suffix``. ``counters`` are
    the ROUTED tracker's tallies, passed explicitly so a tracker rebuilt from a
    document (which carries none of the router's bookkeeping) can be logged too.
    """
    gate_count = count_qasm_gates(qasm_path) if qasm_path is not None else None
    stats = compute_schedule_stats(document, original_gate_count=gate_count)
    detail_suffix = ""
    if detailed:
        if counters is None:
            raise ValueError("detailed log line needs the router's RouteCounters")
        grid0 = tracker.snapshots[0]
        detail = compute_detailed_stats(
            document,
            chip_rows=grid0.rows,
            chip_cols=grid0.cols,
            counters=counters,
            routing_timesteps=stats.routing_timesteps,
        )
        detail_suffix = f"  {detail.summary_line()}"
    append_route_log_line(
        log_path, display_name, f"{stats.summary_line()}{detail_suffix}{extra_suffix}"
    )

