"""Pairwise comparison charts of routing logs (``shelob compare_logs``).

Given a folder of ``--log`` files, chart every pair of logs against each other.
One PNG per pair goes to ``<folder>/charts/``, drawn as two panels:

* top -- every benchmark's metric as one point per log, benchmarks sorted by
  the first log's value, so that series rises smoothly and the other fans away
  from it wherever the two runs disagree;
* bottom -- who won each benchmark (strictly better under the metric's
  direction), with a hatched "no result" extension for benchmarks only one log
  completed (a win by default) and a hatched tie segment for benchmarks neither
  completed.  The bar axis runs to the full attempted count, so solid bars can
  be read as a fraction of the whole benchmark set.

Run as a subcommand of the main entry point::

    shelob compare_logs --folder run_logs/my_batch
    shelob compare_logs --folder run_logs/my_batch --metric throughput

Unlike ``shelob-chart`` (a leave-one-out sweep with one control arm), this tool
compares ARBITRARY logs -- typically the same benchmark folder compiled before
and after a code change -- so differing ``code=`` fingerprints are the expected
case, not an error.  Provenance is still surfaced everywhere: each log's flags
and fingerprints are printed, both fingerprints land in the chart footer, and a
``CODE-CHANGED`` marker inside a log (its own lines are not comparable to each
other) is called out loudly in both places.

Both the log grammar and the chart itself are owned by
:mod:`shelob.helpers.visualize_optimization_data` (the grammar is pinned by
``tests/test_log_provenance.py``; the sweep charter draws its per-arm scatters
with the same :func:`draw_pair`) -- this module is the folder-pairwise CLI over
them.  ``<stem>_failed.log`` twins are never treated as logs to compare -- they
hold failure messages, not metrics -- but their circuit names feed the
attempted set, which is what lets the chart say "no result" instead of silently
shrinking the benchmark count.
"""

from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

from shelob.helpers.visualize_optimization_data import (
    METRICS,
    LogFile,
    Metric,
    PairOutcome,
    _deviation,
    _split_by_outcome,
    draw_pair,
    geo_mean_ratio,
    pair_outcomes,
    parse_failed_log,
    parse_failed_names,
    parse_success_log,
)

#: ``flags=`` value of a RUN header (tab-delimited; data-line flags trail the
#: line and are per-circuit, so only header lines are read for attribution).
_HEADER_FLAGS = re.compile(r"\tflags=([^\t]*)")


def _header_flags(path: Path) -> tuple[str, ...]:
    """Distinct ``flags=`` values from the RUN headers, in first-seen order."""
    seen: dict[str, None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not (line.startswith("#") and "\tRUN\t" in line):
            continue
        match = _HEADER_FLAGS.search(line)
        if match is not None:
            seen.setdefault(match.group(1))
    return tuple(seen)


def load_logs(folder: Path) -> list[LogFile]:
    """Every comparable log in ``folder`` (non-recursive), sorted by name.

    Needs at least two: one log has nothing to be paired with.
    """
    paths = sorted(
        p for p in folder.glob("*.log") if not p.name.endswith("_failed.log")
    )
    if len(paths) < 2:
        raise SystemExit(
            f"error: {folder} holds {len(paths)} log file(s); pairwise "
            "comparison needs at least two (\"*_failed.log\" twins do not count)"
        )
    logs: list[LogFile] = []
    for path in paths:
        records, codes, code_changed = parse_success_log(path)
        twin = path.with_name(f"{path.stem}_failed{path.suffix}")
        timeouts, errors = parse_failed_log(twin)
        logs.append(
            LogFile(
                path=path,
                records=records,
                codes=frozenset(codes),
                code_changed=code_changed,
                flags=_header_flags(path),
                failed_names=parse_failed_names(twin),
                timeouts=timeouts,
                errors=errors,
            )
        )
    return logs



def print_pair_summary(
    a: LogFile, b: LogFile, metric: Metric, outcome: PairOutcome
) -> None:
    """The pair's numbers as text -- the terminal view of the chart."""
    values = outcome.values
    worse, better, equal = _split_by_outcome(values, metric)
    gm, gm_n = geo_mean_ratio(values)
    # Rank movers on one basis for the whole list: ratios when every pair is
    # positive, differences the moment any zero appears.
    use_log = all(va > 0 and vb > 0 for _n, va, vb in values)

    print(f"\n{a.name} vs {b.name} — {metric.label}")
    print(
        f"  in both: {len(values)}   only in {a.name}: {len(outcome.only_a)}   "
        f"only in {b.name}: {len(outcome.only_b)}   neither: {len(outcome.no_result)}   "
        f"(attempted: {outcome.attempted})"
    )
    if outcome.only_a or outcome.only_b or outcome.no_result:
        # A circuit missing from one side is usually sitting in that side's
        # _failed twin (timeout or error); say so instead of dropping silently.
        print(
            f"  (failed twins hold "
            f"{a.name}: {a.timeouts} timeout(s)/{a.errors} error(s), "
            f"{b.name}: {b.timeouts} timeout(s)/{b.errors} error(s))"
        )
    gm_text = f"{gm:.4g} over {gm_n} circuit(s)" if gm is not None else "n/a"
    print(
        f"  geo-mean {b.name}/{a.name} = {gm_text}   "
        f"({b.name} worse on {len(worse)}, better on {len(better)}, "
        f"unchanged on {len(equal)})"
    )
    for title, group in (("top regressions", worse), ("top improvements", better)):
        if not group:
            continue
        ranked = sorted(group, key=lambda item: _deviation(item, use_log=use_log), reverse=True)
        print(f"  {title} in {b.name}:")
        for name, va, vb in ranked[:5]:
            ratio = f"{vb / va:.3g}x" if va > 0 else "n/a"
            print(f"    {name:<40} {va:>10g} -> {vb:<10g} ({ratio})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shelob compare_logs",
        description=(
            "Compare shelob --log files pairwise: for every pair of *.log files in a "
            "folder, chart each log's per-circuit values for one metric and count which "
            "log wins on each circuit. Charts are saved as PNGs."
        ),
    )
    ap.add_argument(
        "--folder",
        type=Path,
        required=True,
        metavar="DIR",
        help="Folder holding at least two shelob --log files. Each *_failed.log is counted as that log's failures, not compared as a log.",
    )
    ap.add_argument(
        "--metric",
        choices=[metric.name for metric in METRICS],
        default="spacetime_volume",
        help="Per-circuit metric to compare (default: %(default)s).",
    )
    ap.add_argument(
        "--save",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for the chart PNGs (default: <folder>/charts).",
    )
    args = ap.parse_args(argv)

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"error: no such folder: {folder}")
    save_dir = args.save.expanduser().resolve() if args.save else folder / "charts"
    metric = next(m for m in METRICS if m.name == args.metric)

    logs = load_logs(folder)
    print(f"{len(logs)} log(s) in {folder}")
    for log in logs:
        changed = "  CODE-CHANGED inside!" if log.code_changed else ""
        print(
            f"  {log.name:<32} circuits={len(log.records):<5} "
            f"timeouts={log.timeouts:<4} errors={log.errors:<4} "
            f"code={log.code_label}{changed}"
        )
    for log in logs:
        for flags in log.flags or ("(no RUN header)",):
            print(f"  flags [{log.name}]: {flags}")

    written: list[Path] = []
    for a, b in combinations(logs, 2):
        outcome = pair_outcomes(a, b, metric)
        if not outcome.plottable:
            print(
                f"\n{a.name} vs {b.name}: no circuit reports "
                f"{metric.name} in either log — skipped"
            )
            continue
        print_pair_summary(a, b, metric, outcome)
        written.append(
            draw_pair(
                a, b, metric, outcome,
                out_path=save_dir / f"{a.name}_vs_{b.name}.{metric.name}.png",
                set_name=folder.name,
            )
        )

    if not written:
        raise SystemExit(
            f"error: no log in {folder} reports {metric.name} for any circuit; "
            "nothing was charted"
        )
    print(f"\nwrote {len(written)} chart(s) to {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
