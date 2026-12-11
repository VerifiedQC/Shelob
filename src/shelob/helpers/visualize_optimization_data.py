"""Chart an ablation sweep produced by ``run_optimization_tests``.

Reads one sweep folder -- leave-one-out (``control.log`` plus a
``testing_<name>.log`` per optimization, each with that one removed) or
add-one-in (``baseline.log`` plus an ``adding_<name>.log`` per optimization,
each with that one added) -- and draws, for each lattice metric (routing
timesteps, total active indexes, spacetime volume), how much WORSE the compiler
is WITHOUT each optimization than with it -- two charts per metric, six in all.
In both modes a positive number is what the optimization buys; only the other
optimizations around it differ (all on vs all off):

* ``<metric>_geomean.png`` -- removal-cost bars as the GEOMETRIC MEAN of each
  circuit's own removed/control ratio, so every circuit weighs the same.  A
  positive bar is what that optimization buys the typical circuit.
* ``<metric>_ratio_spread.png`` -- each arm's full distribution of per-circuit
  ratios (one point per circuit, log axis), which tells a uniform cost from a
  few blowups behind the same mean.

The SUM-weighted costs (totals ratioed, which the biggest circuits dominate)
and throughput are printed in the tables but not charted.  The paired-log
chart machinery (:class:`LogFile`, :func:`pair_outcomes`, :func:`draw_pair`)
lives here alongside the grammar parsers -- ``shelob compare_logs`` is the CLI
over it.

Run from ``src/``::

    shelob-chart run_logs/logs_300s_<date>_1

Several sweep folders of the same design (e.g. one per benchmark suite) chart as
ONE combined sweep: their arms are merged by name, so every chart and table
covers all their circuits together (``--save`` is then required)::

    shelob-chart run_logs/a/logs_600s_<date>_1 run_logs/b/logs_600s_<date>_1 --save DIR

Only circuits that ROUTED IN EVERY ARM are compared, so a circuit that timed out
in one arm cannot skew the ratios; the dropped count is reported.

Log grammar (written by :mod:`helpers.route_log` / :mod:`helpers.stats`)::

    # <ISO>\tRUN\tflags=...\tinput=...\tcode=<hash>      header
    # <ISO>\tCODE-CHANGED\t<old> -> <new>\t...           compiler changed mid-run
    <ISO>\t<circuit.qasm>\t<message>                     one result

A success message is ``timesteps=N  total_active_indexes=N  spacetime_volume=N
throughput=X`` followed by the run's ``flags=``.  Failures live in the
``<arm>_failed.log`` twin.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

#: The only lines that are results. Same discriminator the log-provenance test
#: pins (``tests/test_log_provenance.py``), so headers can never be mistaken for
#: data no matter what a failure message contains.
DATA_LINE = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:+\-]+\t\S+\t")
#: Metrics are read by NAME, never by splitting the message: the trailing
#: ``flags=`` value contains spaces.
METRIC = re.compile(
    r"\b(timesteps|total_active_indexes|spacetime_volume|throughput)=(\S+)"
)
_HEADER_CODE = re.compile(r"\bcode=(\S+)")

#: Sweep kinds, and the log names that identify each in a sweep folder.  The sweep
#: driver (``run_optimization_tests``) writes with these same names.
LEAVE_ONE_OUT = "leave-one-out"
ADD_ONE_IN = "add-one-in"
MODES = (LEAVE_ONE_OUT, ADD_ONE_IN)
REFERENCE_ARM = {LEAVE_ONE_OUT: "control", ADD_ONE_IN: "baseline"}
ARM_PREFIX = {LEAVE_ONE_OUT: "testing_", ADD_ONE_IN: "adding_"}

_BAR_COST = "#c0504d"  # removing the optimization HURT (the usual case)
_BAR_GAIN = "#4f81bd"  # removing it helped -- the optimization cost us
_GRID = "#d5d5dd"

# Paired-log charts color by LOG IDENTITY, not polarity: first-named log
# orange, second blue, ties gray -- the same assignment in the point series,
# the win-tally bars, and the legend.
_COLOR_A = "#ff7f0e"
_COLOR_B = "#1f77b4"
_TIE = "#b0b0b8"


@dataclass(frozen=True)
class Metric:
    name: str
    lower_is_better: bool
    label: str


#: Written by ``ScheduleStats.summary_line`` (``helpers/stats.py``).
METRICS = (
    Metric("timesteps", True, "routing timesteps"),
    Metric("spacetime_volume", True, "spacetime volume"),
    Metric("total_active_indexes", True, "total active indexes"),
    Metric("throughput", False, "throughput (gates/timestep)"),
)

#: The metrics that get charts (geo-mean bars + ratio spread).  Throughput is derived from
#: timesteps and the gate count, so it stays table-only.
_CHARTED_METRICS = ("timesteps", "total_active_indexes", "spacetime_volume")


@dataclass
class ArmLog:
    """One arm's parsed logs."""

    arm: str
    records: dict[str, dict[str, float]] = field(default_factory=dict)
    codes: set[str] = field(default_factory=set)
    code_changed: bool = False
    timeouts: int = 0
    errors: int = 0

    @property
    def label(self) -> str:
        for prefix in ARM_PREFIX.values():
            if self.arm.startswith(prefix):
                return self.arm[len(prefix) :]
        return self.arm


def parse_success_log(path: Path) -> tuple[dict[str, dict[str, float]], set[str], bool]:
    """``({circuit: {metric: value}}, {code fingerprints}, saw CODE-CHANGED)``.

    A circuit listed twice keeps its LAST line: ``controller.main`` appends to a
    log, so re-running one circuit into the same file is a legitimate rerun.
    ``throughput=n/a`` (no gate count, or zero timesteps) parses to ``None`` and
    is dropped rather than guessed.
    """
    records: dict[str, dict[str, float]] = {}
    codes: set[str] = set()
    code_changed = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if "CODE-CHANGED" in line:
                code_changed = True
            match = _HEADER_CODE.search(line)
            if match is not None:
                codes.add(match.group(1))
            continue
        if not DATA_LINE.match(line):
            continue
        # maxsplit: a failure message may itself contain a tab from str(exc)
        _stamp, name, message = line.split("\t", 2)
        values: dict[str, float] = {}
        for key, raw in METRIC.findall(message):
            if raw == "n/a":
                continue
            values[key] = float(raw)
        if values:
            records[name] = values
    return records, codes, code_changed


def parse_failed_log(path: Path) -> tuple[int, int]:
    """``(timeouts, other failures)`` in an ``<arm>_failed.log`` twin."""
    if not path.is_file():
        return 0, 0
    timeouts = 0
    errors = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not DATA_LINE.match(line):
            continue
        _stamp, _name, message = line.split("\t", 2)
        if message.startswith("timeout after"):
            timeouts += 1
        else:
            errors += 1
    return timeouts, errors


def parse_failed_names(path: Path) -> frozenset[str]:
    """Circuit names in a ``_failed`` twin -- attempted, but with no metrics."""
    if not path.is_file():
        return frozenset()
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not DATA_LINE.match(line):
            continue
        _stamp, name, _message = line.split("\t", 2)
        names.add(name)
    return frozenset(names)


@dataclass(frozen=True)
class LogFile:
    """One parsed success log plus its ``_failed`` twin's contents.

    The unit the paired-log charts (:func:`draw_pair`) compare -- built from a
    plain log folder by ``compare_logs.load_logs``, or adapted from a sweep's
    :class:`ArmLog` by :func:`_as_logfile`.  ``label`` overrides the filename
    stem purely for display (a sweep arm reads better as ``no_share`` than
    ``testing_no_share``).
    """

    path: Path
    records: dict[str, dict[str, float]]
    codes: frozenset[str]
    code_changed: bool
    flags: tuple[str, ...]
    failed_names: frozenset[str]
    timeouts: int
    errors: int
    label: str | None = None

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def name(self) -> str:
        return self.label or self.path.stem

    @property
    def code_label(self) -> str:
        return "/".join(sorted(self.codes)) or "?"


@dataclass(frozen=True)
class PairOutcome:
    """One pair's benchmarks, bucketed by which log produced the metric."""

    values: list[tuple[str, float, float]]  # (circuit, in_a, in_b)
    only_a: list[tuple[str, float]]
    only_b: list[tuple[str, float]]
    no_result: list[str]  # attempted (a failed twin names it) but neither log reports it

    @property
    def attempted(self) -> int:
        return len(self.values) + len(self.only_a) + len(self.only_b) + len(self.no_result)

    @property
    def plottable(self) -> bool:
        return bool(self.values or self.only_a or self.only_b)


def pair_outcomes(a: LogFile, b: LogFile, metric: Metric) -> PairOutcome:
    """Bucket the union of both logs' benchmarks by who reported ``metric``.

    The union includes each side's failed-twin names: a circuit that timed out
    everywhere belongs in the attempted count as "no result", not nowhere.
    """
    attempted = set(a.records) | set(b.records) | a.failed_names | b.failed_names
    values, only_a, only_b, no_result = [], [], [], []
    for name in sorted(attempted):
        va = a.records.get(name, {}).get(metric.name)
        vb = b.records.get(name, {}).get(metric.name)
        if va is not None and vb is not None:
            values.append((name, va, vb))
        elif va is not None:
            only_a.append((name, va))
        elif vb is not None:
            only_b.append((name, vb))
        else:
            no_result.append(name)
    return PairOutcome(values=values, only_a=only_a, only_b=only_b, no_result=no_result)


def geo_mean_ratio(values: list[tuple[str, float, float]]) -> tuple[float | None, int]:
    """``(exp(mean(ln(vb/va))), pairs used)`` over strictly positive pairs.

    ``None`` when no pair qualifies -- a zero cannot contribute to a ratio, and
    inventing an epsilon would fabricate a headline number.
    """
    ratios = [math.log(vb / va) for _name, va, vb in values if va > 0 and vb > 0]
    if not ratios:
        return None, 0
    return math.exp(sum(ratios) / len(ratios)), len(ratios)


def _split_by_outcome(
    values: list[tuple[str, float, float]], metric: Metric
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    """``(worse_in_b, better_in_b, unchanged)`` under the metric's direction."""
    worse, better, equal = [], [], []
    for item in values:
        _name, va, vb = item
        if vb == va:
            equal.append(item)
        elif (vb > va) == metric.lower_is_better:
            worse.append(item)
        else:
            better.append(item)
    return worse, better, equal


def _deviation(item: tuple[str, float, float], *, use_log: bool) -> float:
    """How far apart a benchmark's two results sit, for ranking movers."""
    _name, va, vb = item
    if use_log:
        return abs(math.log(vb / va))
    return abs(vb - va)


def draw_pair(
    a: LogFile,
    b: LogFile,
    metric: Metric,
    outcome: PairOutcome,
    *,
    out_path: Path,
    set_name: str,
) -> Path:
    """Two panels: sorted per-benchmark point series, then the win tally.

    Top -- one point per benchmark per log, benchmarks sorted by ``a``'s value
    so that series rises smoothly and ``b`` fans away from it wherever the runs
    disagree.  Bottom -- who won each benchmark, with hatched "no result"
    extensions for benchmarks only one log completed (a win by default) and a
    hatched tie segment for benchmarks neither completed; the bar axis runs to
    the full attempted count.
    """
    worse, better, equal = _split_by_outcome(outcome.values, metric)
    gm, gm_n = geo_mean_ratio(outcome.values)

    # One x slot per benchmark with at least one result, ordered by the first
    # log's value (one-sided benchmarks sort by whichever value they have and
    # sit inline, so a gap in one series IS the "no result" story).
    plotted = (
        [(name, va, vb) for name, va, vb in outcome.values]
        + [(name, va, None) for name, va in outcome.only_a]
        + [(name, None, vb) for name, vb in outcome.only_b]
    )
    plotted.sort(key=lambda t: (t[1] if t[1] is not None else t[2], t[0]))

    fig, (ax, ax_bars) = plt.subplots(
        2, 1, figsize=(8.8, 9.6),
        gridspec_kw={"height_ratios": [3.2, 1.15], "hspace": 0.34},
    )
    fig.suptitle(f"{set_name} — {metric.label}", fontweight="bold", fontsize=14)

    ax.set_title(f"{a.name} vs {b.name}", fontsize=11)
    for column, color, log in ((1, _COLOR_A, a), (2, _COLOR_B, b)):
        points = [(i, row[column]) for i, row in enumerate(plotted) if row[column] is not None]
        ax.scatter(
            [i for i, _v in points],
            [v for _i, v in points],
            s=30, color=color, edgecolors="white", linewidths=0.5,
            zorder=3, label=log.name,
        )
    unit = " (used bbox × timesteps)" if metric.name == "spacetime_volume" else ""
    ax.set_ylabel(f"{metric.label.capitalize()}{unit}", fontsize=10)
    ax.set_xlabel(f"benchmarks, sorted by {a.name}", fontsize=9)
    ax.ticklabel_format(axis="y", style="plain")
    ax.grid(axis="y", linestyle="--", color=_GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9)

    direction = "lower" if metric.lower_is_better else "higher"
    rows = (
        # bottom-to-top: first log, ties, second log (barh stacks upward)
        (f"{a.name} wins\n({direction})", len(worse), len(outcome.only_a), _COLOR_A),
        ("Ties", len(equal), len(outcome.no_result), "#888888"),
        (f"{b.name} wins\n({direction})", len(better), len(outcome.only_b), _COLOR_B),
    )
    any_hatched = False
    for y, (label, solid, hatched, color) in enumerate(rows):
        ax_bars.barh(y, solid, color=_TIE if label == "Ties" else color, edgecolor=color)
        if hatched:
            any_hatched = True
            ax_bars.barh(
                y, hatched, left=solid,
                facecolor="white", edgecolor=color, hatch="///", linewidth=1.0,
            )
    ax_bars.set_yticks(range(len(rows)), [label for label, _s, _h, _c in rows], fontsize=9)
    ax_bars.set_xlim(0, max(outcome.attempted, 1) * 1.02)
    ax_bars.set_xlabel("count (axis = benchmarks attempted)", fontsize=10)
    if any_hatched:
        ax_bars.legend(
            handles=[Patch(facecolor="white", edgecolor="#666666", hatch="///", label="no result")],
            loc="lower right", fontsize=8,
        )

    footer = (
        f"geo-mean {b.name}/{a.name} = "
        + (f"{gm:.3f} over {gm_n} circuit(s)" if gm is not None else "n/a")
        + f" · code {a.code_label} vs {b.code_label}"
    )
    changed = [log.name for log in (a, b) if log.code_changed]
    if changed:
        footer += f" · CODE-CHANGED inside: {', '.join(changed)} (see log)"
    fig.text(0.5, 0.005, footer, ha="center", fontsize=7.5, color="#555555")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def sweep_mode(log_dir: Path) -> str:
    """Which kind of sweep a folder holds, from its reference log's name.

    Refuses a folder holding both reference logs: its arms would be ratioed
    against the wrong reference.
    """
    found = [mode for mode in MODES if (log_dir / f"{REFERENCE_ARM[mode]}.log").is_file()]
    if not found:
        names = " or ".join(f"{REFERENCE_ARM[m]}.log" for m in MODES)
        raise SystemExit(f"error: no {names} in {log_dir}")
    if len(found) > 1:
        raise SystemExit(
            f"error: {log_dir} holds both a leave-one-out and an add-one-in sweep "
            f"(control.log and baseline.log); split them into separate folders"
        )
    return found[0]


def load_arms(log_dir: Path) -> list[ArmLog]:
    """Every arm in a sweep folder, the reference (control or baseline) first."""
    mode = sweep_mode(log_dir)
    reference_log = log_dir / f"{REFERENCE_ARM[mode]}.log"
    paths = [reference_log] + sorted(log_dir.glob(f"{ARM_PREFIX[mode]}*.log"))
    arms: list[ArmLog] = []
    for path in paths:
        if path.name.endswith("_failed.log"):
            continue
        records, codes, code_changed = parse_success_log(path)
        timeouts, errors = parse_failed_log(
            path.with_name(f"{path.stem}_failed{path.suffix}")
        )
        arms.append(
            ArmLog(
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
            f"error: {log_dir} has only the {REFERENCE_ARM[mode]} arm; nothing to compare"
        )
    return arms


def merge_sweeps(log_dirs: list[Path]) -> tuple[str, list[ArmLog]]:
    """Several sweep folders as one: ``(mode, arms)`` with each arm's circuits pooled.

    The folders must be the same kind of sweep with the same arms.  A circuit name
    in two folders counts once when both recorded exactly the same metrics (the
    same file in two suites, compiled by the same arm); otherwise it is refused,
    since each arm keys its records by file name and one would silently be lost.
    """
    modes = {sweep_mode(d) for d in log_dirs}
    if len(modes) > 1:
        raise SystemExit(
            "error: cannot combine a leave-one-out sweep with an add-one-in sweep: "
            + ", ".join(f"{d} ({sweep_mode(d)})" for d in log_dirs)
        )
    per_dir = [(d, load_arms(d)) for d in log_dirs]
    names = [[a.arm for a in arms] for _d, arms in per_dir]
    if any(n != names[0] for n in names):
        detail = "; ".join(f"{d}: {', '.join(n)}" for (d, _a), n in zip(per_dir, names))
        raise SystemExit(f"error: the sweep folders have different arms: {detail}")
    merged: list[ArmLog] = []
    for i, arm_name in enumerate(names[0]):
        combined = ArmLog(arm=arm_name)
        for d, arms in per_dir:
            part = arms[i]
            clash = sorted(
                name
                for name in set(part.records) & set(combined.records)
                if part.records[name] != combined.records[name]
            )
            if clash:
                raise SystemExit(
                    f"error: {d} repeats circuit(s) already in another folder for "
                    f"{arm_name}, with different results: {', '.join(clash[:5])}"
                )
            combined.records.update(part.records)
            combined.codes |= part.codes
            combined.code_changed = combined.code_changed or part.code_changed
            combined.timeouts += part.timeouts
            combined.errors += part.errors
        merged.append(combined)
    return modes.pop(), merged


def check_provenance(arms: list[ArmLog], *, allow_mismatch: bool) -> None:
    """Refuse to compare arms built by different compilers.

    ``code=`` (``helpers/route_log.code_fingerprint``) catches an arm whose
    compiler changed mid-batch.
    """
    problems: list[str] = []
    changed = [a.arm for a in arms if a.code_changed]
    if changed:
        problems.append(
            f"CODE-CHANGED marker inside: {', '.join(changed)} "
            "(the compiler changed mid-arm; lines above and below are not comparable)"
        )
    codes = {code for arm in arms for code in arm.codes}
    if len(codes) > 1:
        detail = ", ".join(
            f"{arm.arm}={'/'.join(sorted(arm.codes)) or '?'}" for arm in arms
        )
        problems.append(f"arms were built by different compilers: {detail}")
    if not problems:
        return
    message = "error: " + "; ".join(problems)
    if allow_mismatch:
        print(f"warning{message[5:]}  (--allow-code-mismatch given)")
        return
    raise SystemExit(f"{message}\nre-run the sweep, or pass --allow-code-mismatch")


def common_circuits(arms: list[ArmLog], metric: str) -> list[str]:
    """Circuits that reported ``metric`` in EVERY arm."""
    sets = [
        {name for name, values in arm.records.items() if metric in values}
        for arm in arms
    ]
    return sorted(set.intersection(*sets)) if sets else []


def removal_cost(
    control: ArmLog, arm: ArmLog, metric: Metric, circuits: list[str]
) -> float:
    """Percent WORSE this arm is than control -- what removing the optimization cost.

    Positive always means "worse without the optimization", for both directions
    of goodness: a lower-is-better metric grows, a higher-is-better metric
    shrinks.
    """
    control_total = sum(control.records[c][metric.name] for c in circuits)
    arm_total = sum(arm.records[c][metric.name] for c in circuits)
    if metric.lower_is_better:
        if control_total == 0:
            return 0.0
        return 100.0 * (arm_total / control_total - 1.0)
    if arm_total == 0:
        return 0.0
    return 100.0 * (control_total / arm_total - 1.0)


def _cost_ratios(
    control: ArmLog, arm: ArmLog, metric: Metric, circuits: list[str]
) -> list[float]:
    """Each circuit's own removal-cost ratio, oriented so >1 is always worse.

    ``arm/control`` for a lower-is-better metric, ``control/arm`` otherwise.
    Circuits where either side is zero are dropped -- a ratio with a zero in it
    is not a ratio -- which for these metrics never happens on a success line.
    """
    ratios = []
    for name in circuits:
        control_value = control.records[name][metric.name]
        arm_value = arm.records[name][metric.name]
        if control_value <= 0 or arm_value <= 0:
            continue
        top, bottom = (
            (arm_value, control_value)
            if metric.lower_is_better
            else (control_value, arm_value)
        )
        ratios.append(top / bottom)
    return ratios


def removal_cost_geomean(
    control: ArmLog, arm: ArmLog, metric: Metric, circuits: list[str]
) -> float | None:
    """Percent worse as the geometric mean of PER-CIRCUIT ratios.

    :func:`removal_cost` ratios the totals, so the answer is dominated by the
    biggest circuits; here every circuit weighs the same.  Reading both numbers
    tells you WHERE a cost lives: sum-weighted high but geo-mean low means a few
    big circuits pay it, the reverse means everything pays a little.
    ``None`` when no circuit has a usable ratio.
    """
    ratios = _cost_ratios(control, arm, metric, circuits)
    if not ratios:
        return None
    return 100.0 * (math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0)


def draw_metric(
    metric: Metric,
    costs: list[tuple[str, float]],
    *,
    out_path: Path,
    circuit_count: int,
    sweep: str,
    xlabel: str | None = None,
    title: str | None = None,
) -> Path:
    """One horizontal bar chart: cost of removing each optimization.

    ``xlabel``/``title`` override the sum-weighted wording so the geo-mean
    variant can reuse the exact same bars.
    """
    ordered = sorted(costs, key=lambda item: item[1])
    labels = [label for label, _cost in ordered]
    values = [cost for _label, cost in ordered]
    colors = [_BAR_GAIN if value < 0 else _BAR_COST for value in values]

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(labels) + 2.2))
    bars = ax.barh(labels, values, color=colors)
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set_xlabel(xlabel or f"% worse than control when removed  ({metric.label})")
    ax.set_title(
        title
        or (
            f"Cost of removing each optimization -- {metric.label}\n"
            f"{circuit_count} circuit(s) routed in every arm   |   {sweep}"
        ),
        fontsize=10,
    )
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # Range from the DATA, always including zero -- a symmetric range would
    # waste half the plot whenever every optimization pulls the same way.
    low = min(0.0, *values)
    high = max(0.0, *values)
    span = (high - low) or 1.0
    for bar, value in zip(bars, values):
        offset = span * 0.015
        ax.text(
            value + (offset if value >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.1f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    ax.set_xlim(low - span * 0.12, high + span * 0.18)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


#: Deterministic vertical offsets for strip-plot points (no random jitter: the
#: same sweep must always draw the same chart).
_STRIP_OFFSETS = (0.0, 0.11, -0.11, 0.22, -0.22, 0.055, -0.055, 0.165, -0.165)


def draw_ratio_spread(
    metric: Metric,
    rows: list[tuple[str, list[float]]],
    *,
    out_path: Path,
    circuit_count: int,
    sweep: str,
    xlabel: str | None = None,
    title: str | None = None,
) -> Path:
    """Each arm's full distribution of per-circuit removal-cost ratios.

    One row per optimization: every common circuit as a point at its own
    ratio (>1 = worse without the optimization), the middle half of circuits
    as a band with a median tick, and the geo-mean as a diamond.  This is the
    chart that tells a uniform cost from a few blowups behind the same mean.
    Drawn with primitives (band + tick + points) rather than ``boxplot`` so it
    renders identically across the matplotlib range pyproject supports.
    """
    # Worst arm on top, matching the bar charts' ordering convention.
    ordered = sorted(rows, key=lambda item: statistics.median(item[1]))
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(ordered) + 2.4))
    for y, (label, ratios) in enumerate(ordered):
        if len(ratios) > 1:
            q1, _q2, q3 = statistics.quantiles(ratios, n=4, method="inclusive")
        else:
            q1 = q3 = ratios[0]
        median = statistics.median(ratios)
        geo_mean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        ax.barh(
            y, q3 - q1, left=q1, height=0.5,
            facecolor="#e8e8ee", edgecolor="#b0b0b8", zorder=2,
        )
        ax.plot([median, median], [y - 0.27, y + 0.27], color="#444444", linewidth=1.6, zorder=4)
        ax.scatter(
            ratios,
            [y + _STRIP_OFFSETS[i % len(_STRIP_OFFSETS)] for i in range(len(ratios))],
            s=16, alpha=0.7, linewidths=0,
            color=[_BAR_COST if r > 1 else (_BAR_GAIN if r < 1 else "#888888") for r in ratios],
            zorder=3,
        )
        ax.scatter([geo_mean], [y], s=42, marker="D", color="#111111", zorder=5)
    ax.axvline(1.0, color="#444444", linewidth=1, linestyle="--", zorder=1)
    ax.set_xscale("log")
    # A log axis around 1.0 labels its ticks "2x10^0"; pick plain ratio ticks
    # from the data range instead.
    low = min(min(ratios) for _label, ratios in ordered)
    high = max(max(ratios) for _label, ratios in ordered)
    candidates = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    ticks = [t for t in candidates if low * 0.98 <= t <= high * 1.02] or [1.0]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(ordered)), [label for label, _ratios in ordered])
    ax.set_xlabel(
        xlabel
        or f"per-circuit ratio vs control when removed  ({metric.label}, log scale; >1 is worse)"
    )
    ax.set_title(
        title
        or (
            f"Spread of removal cost across circuits -- {metric.label}\n"
            f"{circuit_count} circuit(s) routed in every arm   |   {sweep}"
        ),
        fontsize=10,
    )
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=_BAR_COST, label="circuit (worse)"),
            Line2D([], [], marker="o", linestyle="", color=_BAR_GAIN, label="circuit (better)"),
            Patch(facecolor="#e8e8ee", edgecolor="#b0b0b8", label="middle half of circuits"),
            Line2D([], [], color="#444444", linewidth=1.6, label="median"),
            Line2D([], [], marker="D", linestyle="", color="#111111", label="geo-mean"),
        ],
        loc="lower right", fontsize=8, framealpha=0.9,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_table(
    metric: Metric,
    costs: list[tuple[str, float]],
    geo_costs: dict[str, float | None],
    circuits: int,
    *,
    arm_header: str = "optimization",
    cost_header: str = "% worse when removed",
    note: str = "",
) -> None:
    """The same numbers as text -- usually more useful than the PNG while iterating.

    Two columns per arm: the sum-weighted cost the headline bars show, and the
    equal-weighted geo-mean cost, so a divergence (a few big circuits paying
    the whole bill) is visible without opening a chart.  The headers and the
    title ``note`` are arguments so the placement sweep prints its table here too.
    """
    width = len(cost_header) + 2
    print(f"\n{metric.label}  ({circuits} circuit(s) common to every arm{'; ' + note if note else ''})")
    print(f"  {arm_header:<26} {cost_header:>{width}} {'geo-mean %':>12}")
    for label, cost in sorted(costs, key=lambda item: -item[1]):
        geo = geo_costs.get(label)
        geo_text = f"{geo:.2f}%" if geo is not None else "n/a"
        print(f"  {label:<26} {cost:>{width - 1}.2f}% {geo_text:>12}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shelob-chart",
        description=(
            "Chart an ablation sweep written by shelob-sweep: for each metric (routing "
            "timesteps, active indexes, spacetime volume), how much worse each circuit is "
            "without each optimization than with it -- leave-one-out arms against the "
            "control, or the baseline against add-one-in arms. Only circuits that routed "
            "in every arm are compared."
        )
    )
    ap.add_argument(
        "log_dir",
        type=Path,
        nargs="+",
        help=(
            "Sweep folder written by shelob-sweep: control.log plus one testing_<name>.log "
            "per optimization, or baseline.log plus one adding_<name>.log per optimization. "
            "Several folders with the same arms chart as one combined sweep."
        ),
    )
    ap.add_argument(
        "--save",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for the chart PNGs (default: <log_dir>/charts; required with several folders).",
    )
    ap.add_argument(
        "--allow-code-mismatch",
        action="store_true",
        help="Compare the arms even if their logs were produced by different versions of the code.",
    )
    args = ap.parse_args(argv)

    log_dirs = [d.expanduser().resolve() for d in args.log_dir]
    missing = [str(d) for d in log_dirs if not d.is_dir()]
    if missing:
        raise SystemExit(f"error: no such sweep folder: {', '.join(missing)}")
    if len(log_dirs) > 1 and args.save is None:
        ap.error("--save DIR is required when combining several sweep folders")
    save_dir = (args.save.expanduser().resolve() if args.save else log_dirs[0] / "charts")

    if len(log_dirs) == 1:
        log_dir = log_dirs[0]
        mode = sweep_mode(log_dir)
        arms = load_arms(log_dir)
        sweep_label = log_dir.name
    else:
        mode, arms = merge_sweeps(log_dirs)
        names = {d.name for d in log_dirs}
        sweep_label = (
            f"combined: {' + '.join(d.parent.name for d in log_dirs)}  ({names.pop()})"
            if len(names) == 1
            else "combined: " + " + ".join(f"{d.parent.name}/{d.name}" for d in log_dirs)
        )
    check_provenance(arms, allow_mismatch=args.allow_code_mismatch)
    control, others = arms[0], arms[1:]

    # (with, without) per arm: the cost functions take the arm WITH the optimization
    # as their `control` and the one without as their `arm`, so a positive number is
    # what the optimization buys in both modes.
    def with_without(arm: ArmLog) -> tuple[ArmLog, ArmLog]:
        return (control, arm) if mode == LEAVE_ONE_OUT else (arm, control)

    if mode == LEAVE_ONE_OUT:
        cost_header = "% worse when removed"
        geo_xlabel = "geo-mean % worse per circuit when removed"
        geo_title = "Cost of removing each optimization, every circuit weighted equally"
        geo_ratio = "removed/control"
        spread_xlabel = spread_title = None
    else:
        cost_header = "% worse without it"
        geo_xlabel = "geo-mean % worse per circuit in baseline than with it added"
        geo_title = "What each optimization buys when added to the baseline, every circuit weighted equally"
        geo_ratio = "baseline/added"
        spread_xlabel = "per-circuit ratio baseline / baseline + optimization  ({label}, log scale; >1 = it helps)"
        spread_title = "Spread of what adding each optimization buys -- {label}"

    print(f"sweep {sweep_label}  ({mode})")
    for arm in arms:
        print(
            f"  {arm.label:<26} routed={len(arm.records):<5} "
            f"timeouts={arm.timeouts:<5} errors={arm.errors}"
        )

    written: list[Path] = []
    for metric in METRICS:
        circuits = common_circuits(arms, metric.name)
        if not circuits:
            print(
                f"\n{metric.label}: no circuit reported it in every arm -- skipped"
            )
            continue
        dropped = len(control.records) - len(circuits)
        if dropped:
            print(
                f"\nnote: {dropped} circuit(s) in {control.arm} are missing "
                f"{metric.name} in at least one other arm and are excluded"
            )
        costs = [
            (arm.label, removal_cost(*with_without(arm), metric, circuits))
            for arm in others
        ]
        geo_costs = {
            arm.label: removal_cost_geomean(*with_without(arm), metric, circuits)
            for arm in others
        }
        print_table(metric, costs, geo_costs, len(circuits), cost_header=cost_header)
        # Two charts per lattice metric, geo-mean first: equal-weighted bars,
        # then the per-circuit spread behind them. The sum-weighted costs stay
        # in the table above -- a chart of totals hides any optimization whose
        # whole benefit lives in small circuits.
        if metric.name not in _CHARTED_METRICS:
            continue
        geo_bars = [
            (label, cost) for label, cost in geo_costs.items() if cost is not None
        ]
        if geo_bars:
            written.append(
                draw_metric(
                    metric,
                    geo_bars,
                    out_path=save_dir / f"{metric.name}_geomean.png",
                    circuit_count=len(circuits),
                    sweep=sweep_label,
                    xlabel=f"{geo_xlabel}  ({metric.label})",
                    title=(
                        f"{geo_title} -- {metric.label}\n"
                        f"geo-mean of per-circuit {geo_ratio} ratios over "
                        f"{len(circuits)} circuit(s)   |   {sweep_label}"
                    ),
                )
            )
        spread_rows = [
            (arm.label, _cost_ratios(*with_without(arm), metric, circuits))
            for arm in others
        ]
        spread_rows = [(label, ratios) for label, ratios in spread_rows if ratios]
        if spread_rows:
            written.append(
                draw_ratio_spread(
                    metric,
                    spread_rows,
                    out_path=save_dir / f"{metric.name}_ratio_spread.png",
                    circuit_count=len(circuits),
                    sweep=sweep_label,
                    xlabel=spread_xlabel.format(label=metric.label) if spread_xlabel else None,
                    title=(
                        spread_title.format(label=metric.label)
                        + f"\n{len(circuits)} circuit(s) routed in every arm   |   {sweep_label}"
                        if spread_title
                        else None
                    ),
                )
            )

    if not written:
        raise SystemExit("error: no metric was comparable across every arm")
    print(f"\nwrote {len(written)} chart(s) to {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
