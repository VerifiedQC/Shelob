"""Placement-strategy sweep over a benchmark corpus.

Runs the compiler once per ``--placement`` strategy, every arm carrying the
optimization sweep's control flags, and compares each to a baseline placement
(default ``qubit_positions``).  The baseline is passed explicitly, so the sweep
does not depend on the compiler's default.  Strategies are discovered from
``initialize_chip._PLACEMENT_BY_NAME``; ``--dry-run`` shows the arms.

Every arm logs into one ``placement_logs_<timeout>s_<date>_<n>`` folder, charted
when all arms finish (``--no-charts`` to skip, ``--chart-only`` to re-chart).

Run from ``src/`` (or anywhere as ``shelob-placement-sweep`` once installed)::

    python -m shelob.helpers.run_placement_tests ../benchmarks/mqt --timeout 300 --jobs 4
    python -m shelob.helpers.run_placement_tests ../ab_demos --timeout 60 --dry-run
    python -m shelob.helpers.run_placement_tests --chart-only <sweep-folder>

Each arm has its own ``--ir-dir``, so ``--jobs`` > 1 runs arms concurrently
(:func:`helpers.run_optimization_tests.run_arm`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shlex
import sys
import time
from pathlib import Path

from shelob.helpers import visualize_optimization_data as viz
from shelob.helpers.initialize_chip import _PLACEMENT_BY_NAME
from shelob.helpers.run_optimization_tests import (
    _data_line_count,
    arm_command,
    assert_flags_disjoint,
    assert_flags_known,
    control_flags,
    next_log_dir,
    run_arm,
)

#: CWD-relative on purpose: the harness may run from an installed package, whose
#: own directory is not a place to write sweep folders.
_DEFAULT_OUT_ROOT = Path("run_logs")

#: The reference arm every other placement is ratioed against: the field-standard
#: sparse layout (EDPC's; DasCot's Square Sparse).
DEFAULT_BASELINE = "qubit_positions"

#: Log-stem prefixes.  The baseline log embeds its placement name
#: (``baseline_qubit_positions.log``) so ``--chart-only`` can find the reference.
_BASELINE_PREFIX = "baseline_"
_ARM_PREFIX = "placement_"


def placement_names() -> tuple[str, ...]:
    """Every ``--placement`` value the CLI accepts, discovered at call time."""
    return tuple(sorted(_PLACEMENT_BY_NAME))


def sweep_flags() -> list[str]:
    """The shared fully-optimized flag set every arm carries.

    Refuses if the optimization registry pins a ``--placement``: the flag would
    be passed twice and argparse keeps the last, so every arm would measure one.
    """
    flags = control_flags()
    if "--placement" in flags:
        raise SystemExit(
            "error: run_optimization_tests.OPTIMIZATIONS now pins --placement "
            "in its control flags; this sweep would pass it twice. Drop it "
            "there or rework this sweep before running either."
        )
    return flags


def _flags_for(name: str, base: list[str]) -> list[str]:
    """The shared flag set plus ``--placement name``."""
    return [*list(base), "--placement", name]


def arm_specs(baseline: str) -> list[tuple[str, list[str]]]:
    """``(arm name, flags)`` -- baseline first, then one arm per placement.

    Every arm names its placement explicitly, the baseline included, so no arm
    depends on the configured default.
    """
    base = sweep_flags()
    specs = [(f"{_BASELINE_PREFIX}{baseline}", _flags_for(baseline, base))]
    specs.extend(
        (f"{_ARM_PREFIX}{name}", _flags_for(name, base))
        for name in placement_names()
        if name != baseline
    )
    return specs


def _label(arm: str) -> str:
    """Chart/table label: the bare placement name behind either prefix."""
    for prefix in (_BASELINE_PREFIX, _ARM_PREFIX):
        if arm.startswith(prefix):
            return arm[len(prefix) :]
    return arm


def load_placement_arms(log_dir: Path) -> list[viz.ArmLog]:
    """Every arm in a sweep folder, baseline first.

    Exactly one ``baseline_*.log`` must exist: with none the ratios have no
    reference, and two mean the folder mixes two sweeps.
    """
    baselines = [
        p
        for p in sorted(log_dir.glob(f"{_BASELINE_PREFIX}*.log"))
        if not p.name.endswith("_failed.log")
    ]
    if len(baselines) != 1:
        raise SystemExit(
            f"error: {log_dir} has {len(baselines)} {_BASELINE_PREFIX}*.log "
            "file(s); a placement sweep folder needs exactly one"
        )
    paths = baselines + [
        p
        for p in sorted(log_dir.glob(f"{_ARM_PREFIX}*.log"))
        if not p.name.endswith("_failed.log")
    ]
    arms: list[viz.ArmLog] = []
    for path in paths:
        records, codes, code_changed = viz.parse_success_log(path)
        timeouts, errors = viz.parse_failed_log(
            path.with_name(f"{path.stem}_failed{path.suffix}")
        )
        arms.append(
            viz.ArmLog(
                arm=path.stem,
                records=records,
                codes=codes,
                code_changed=code_changed,
                timeouts=timeouts,
                errors=errors,
            )
        )
    if len(arms) < 2:
        raise SystemExit(
            f"error: {log_dir} has only the baseline arm; nothing to compare"
        )
    return arms



def chart(log_dir: Path, save_dir: Path | None, *, allow_mismatch: bool) -> int:
    """Tables plus two charts per lattice metric: geo-mean bars (every circuit
    weighted equally) and the per-circuit ratio spread.

    Reuses the optimization sweep's comparison math with the baseline placement
    as the reference arm; positive means worse.
    """
    arms = load_placement_arms(log_dir)
    viz.check_provenance(arms, allow_mismatch=allow_mismatch)
    baseline, others = arms[0], arms[1:]
    baseline_label = _label(baseline.arm)
    out = save_dir if save_dir is not None else log_dir / "charts"

    print(f"sweep {log_dir.name}  (baseline: {baseline_label})")
    for arm in arms:
        print(
            f"  {_label(arm.arm):<26} routed={len(arm.records):<5} "
            f"timeouts={arm.timeouts:<5} errors={arm.errors}"
        )

    written: list[Path] = []
    for metric in viz.METRICS:
        circuits = viz.common_circuits(arms, metric.name)
        if not circuits:
            print(f"\n{metric.label}: no circuit reported it in every arm -- skipped")
            continue
        dropped = len(baseline.records) - len(circuits)
        if dropped:
            print(
                f"\nnote: {dropped} circuit(s) in the baseline are missing "
                f"{metric.name} in at least one other arm and are excluded"
            )
        costs = [
            (_label(arm.arm), viz.removal_cost(baseline, arm, metric, circuits))
            for arm in others
        ]
        geo_costs = {
            _label(arm.arm): viz.removal_cost_geomean(baseline, arm, metric, circuits)
            for arm in others
        }
        viz.print_table(
            metric, costs, geo_costs, len(circuits),
            arm_header="placement", cost_header="% worse (sum-weighted)",
            note=f"positive = worse than {baseline_label}",
        )
        if metric.name not in viz._CHARTED_METRICS:
            continue
        geo_bars = [
            (label, cost) for label, cost in geo_costs.items() if cost is not None
        ]
        if geo_bars:
            written.append(
                viz.draw_metric(
                    metric,
                    geo_bars,
                    out_path=out / f"{metric.name}_geomean.png",
                    circuit_count=len(circuits),
                    sweep=log_dir.name,
                    xlabel=(
                        f"geo-mean % worse than {baseline_label} per circuit  "
                        f"({metric.label})"
                    ),
                    title=(
                        f"Placement cost vs {baseline_label}, every circuit "
                        f"weighted equally -- {metric.label}\n"
                        f"geo-mean of per-circuit placement/baseline ratios over "
                        f"{len(circuits)} circuit(s)   |   {log_dir.name}"
                    ),
                )
            )
        spread_rows = [
            (_label(arm.arm), viz._cost_ratios(baseline, arm, metric, circuits))
            for arm in others
        ]
        spread_rows = [(label, ratios) for label, ratios in spread_rows if ratios]
        if spread_rows:
            written.append(
                viz.draw_ratio_spread(
                    metric,
                    spread_rows,
                    out_path=out / f"{metric.name}_ratio_spread.png",
                    circuit_count=len(circuits),
                    sweep=log_dir.name,
                    xlabel=(
                        f"per-circuit ratio vs {baseline_label}  "
                        f"({metric.label}, log scale; >1 is worse)"
                    ),
                    title=(
                        f"Spread of placement cost across circuits -- {metric.label}\n"
                        f"{len(circuits)} circuit(s) routed in every arm   |   "
                        f"{log_dir.name}"
                    ),
                )
            )

    if not written:
        raise SystemExit("error: no metric was comparable across every arm")
    print(f"\nwrote {len(written)} chart(s) to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shelob-placement-sweep",
        description=(
            "Placement sweep: compile a benchmark set once per --placement layout ("
            + ", ".join(placement_names())
            + "; one 'arm' per layout), with the same optimizations on in every arm, "
            "and chart each layout "
            "against a baseline layout. The input is one .qasm file or a directory of "
            "them; with --chart-only, an existing sweep folder instead."
        )
    )
    ap.add_argument(
        "benchmarks",
        type=Path,
        nargs="?",
        default=None,
        help="OpenQASM file or directory of .qasm files to compile in every arm. Required unless --chart-only is given.",
    )
    ap.add_argument(
        "--chart-only",
        type=Path,
        default=None,
        metavar="DIR",
        help="Chart the existing sweep folder DIR and exit without running anything.",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Wall-clock limit per circuit, in seconds; also part of the sweep folder's "
            "name. Required when running a sweep."
        ),
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Number of arms to run at the same time (default 1). Each arm writes to its own directories.",
    )
    ap.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        metavar="NAME",
        help=(
            "Placement that every other arm is compared against (default: "
            "%(default)s). It is passed to every run explicitly."
        ),
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=_DEFAULT_OUT_ROOT,
        metavar="PATH",
        help=(
            "Directory in which the new sweep folder <PATH>/placement_logs_<timeout>s_<date>_<n> "
            "is created (default: %(default)s, relative to the current directory)."
        ),
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Use this existing sweep folder instead of creating a new one, to resume "
            "an interrupted sweep with --skip-existing or --skip-logged."
        ),
    )
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="PLACEMENT",
        help=(
            "Run only this placement; repeatable. Charting needs the baseline arm's "
            "log, so include the baseline unless it has already run."
        ),
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip every arm whose log already exists and is non-empty.",
    )
    ap.add_argument(
        "--skip-logged",
        action="store_true",
        help=(
            "Resume per circuit: each arm re-runs with shelob --skip-logged, so "
            "circuits already recorded in its log (routed, failed or timed out) are "
            "not run again. Requires --log-dir; cannot be combined with --skip-existing."
        ),
    )
    ap.add_argument(
        "--keep-artifacts",
        action="store_true",
        help=(
            "Keep each arm's ir/<arm>/ folder (IR and schedules) after the arm "
            "finishes. By default it is deleted; the logs and charts do not need it."
        ),
    )
    ap.add_argument(
        "--no-charts",
        action="store_true",
        help="Do not chart the sweep folder when the arms finish (chart it later with --chart-only).",
    )
    ap.add_argument(
        "--allow-code-mismatch",
        action="store_true",
        help="Chart the arms even if their logs were produced by different versions of the code.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print each arm's exact command and exit without running anything.",
    )
    args = ap.parse_args(argv)

    if args.chart_only is not None:
        if args.benchmarks is not None:
            ap.error("--chart-only takes no benchmark path")
        folder = args.chart_only.expanduser().resolve()
        if not folder.is_dir():
            raise SystemExit(f"error: no such sweep folder: {folder}")
        return chart(folder, None, allow_mismatch=args.allow_code_mismatch)

    if args.benchmarks is None:
        ap.error("a benchmark path is required (or --chart-only DIR)")
    if args.timeout is None:
        ap.error("--timeout is required when running a sweep")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    # --skip-logged (per circuit) needs an existing folder to resume, and
    # --skip-existing (per arm) would drop a half-finished arm before it could.
    if args.skip_logged and args.log_dir is None:
        ap.error("--skip-logged resumes an existing sweep folder and requires --log-dir")
    if args.skip_logged and args.skip_existing:
        ap.error(
            "--skip-existing skips a half-finished arm wholesale, which defeats "
            "--skip-logged's per-circuit resume of exactly that arm; pass one or "
            "the other"
        )

    # This sweep reuses the optimization sweep's control flags, so check its registry.
    assert_flags_known()
    assert_flags_disjoint()

    known = placement_names()
    if args.baseline not in known:
        raise SystemExit(
            f"error: unknown baseline placement '{args.baseline}'; "
            f"choose from: {', '.join(known)}"
        )

    benchmarks = args.benchmarks.expanduser().resolve()
    if not benchmarks.exists():
        raise SystemExit(f"error: no such benchmark path: {benchmarks}")

    specs = arm_specs(args.baseline)
    if args.skip_logged:
        # Not a behaviour flag, so resumed lines carry the same flags= as the
        # interrupted run's.
        specs = [(arm, [*flags, "--skip-logged"]) for arm, flags in specs]
    if args.only:
        by_placement = {_label(arm): (arm, flags) for arm, flags in specs}
        unknown = sorted(set(args.only) - set(by_placement))
        if unknown:
            raise SystemExit(
                f"error: unknown placement(s) {', '.join(unknown)}; "
                f"choose from: {', '.join(sorted(by_placement))}"
            )
        wanted = set(args.only)
        specs = [(arm, flags) for arm, flags in specs if _label(arm) in wanted]

    log_dir = (
        args.log_dir.expanduser().resolve()
        if args.log_dir is not None
        else next_log_dir(args.out_root.expanduser().resolve(), args.timeout, prefix="placement_logs")
    )

    if args.dry_run:
        print(f"would write to {log_dir}\n")
        for arm, flags in specs:
            cmd = arm_command(
                arm,
                flags,
                benchmarks=benchmarks,
                log_dir=log_dir,
                timeout=args.timeout,
            )
            print(f"{arm}:\n  {shlex.join(cmd)}\n")
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[str, list[str]]] = []
    for arm, flags in specs:
        log_path = log_dir / f"{arm}.log"
        if args.skip_existing and log_path.is_file() and log_path.stat().st_size:
            print(f"skip {arm} (log already exists)")
            continue
        pending.append((arm, flags))

    print(
        f"{len(pending)} arm(s) over {benchmarks} "
        f"(timeout {args.timeout:g}s, jobs {args.jobs}, "
        f"baseline {args.baseline}) -> {log_dir}"
    )
    for arm, flags in pending:
        print(f"  {arm}: {' '.join(flags)}")
    print()

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                run_arm,
                arm,
                flags,
                benchmarks=benchmarks,
                log_dir=log_dir,
                timeout=args.timeout,
                discard_artifacts=not args.keep_artifacts,
            )
            for arm, flags in pending
        ]
        for future in concurrent.futures.as_completed(futures):
            arm, code, elapsed = future.result()
            routed = _data_line_count(log_dir / f"{arm}.log")
            failed = _data_line_count(log_dir / f"{arm}_failed.log")
            # A nonzero code is normal: controller.main returns 1 whenever any
            # circuit in the batch failed or timed out.
            print(
                f"done {arm}: routed={routed} failed={failed} "
                f"({elapsed / 60:.1f} min, exit {code})"
            )

    print(f"\nsweep finished in {(time.monotonic() - started) / 60:.1f} min")
    print(f"wrote {len(pending)} arm(s) to {log_dir}")

    if args.no_charts:
        print(
            "charts skipped (--no-charts); draw them with:\n"
            f"  shelob-placement-sweep --chart-only {log_dir}"
        )
        return 0

    print(f"\ncharting {log_dir.name}\n")
    try:
        return chart(log_dir, None, allow_mismatch=args.allow_code_mismatch)
    except SystemExit as exc:
        # The sweep finished but could not be charted (e.g. --only ran one arm, or
        # the arms straddle a compiler change); say so and leave the logs alone.
        print(f"\n{exc}", file=sys.stderr)
        print(
            "the sweep itself is intact -- chart it once the missing arm(s) run:\n"
            f"  shelob-placement-sweep --chart-only {log_dir}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
