"""Ablation sweep over a benchmark corpus: leave-one-out or add-one-in.

Every registered optimization (a *knob*) has an ON and an OFF spelling.  A sweep
picks a set of knobs and a mode:

* ``leave-one-out`` (default): a ``control`` arm with every chosen knob ON, then
  one ``testing_<name>`` arm per knob with only that one OFF -- "what does this
  optimization buy on top of all the others?".
* ``add-one-in``: a ``baseline`` arm with every chosen knob OFF, then one
  ``adding_<name>`` arm per knob with only that one ON -- "what does this
  optimization buy on its own?".

Both spellings are written out explicitly wherever the CLI allows it, so an arm
never depends on what the compiler's default happens to be.  Before anything
runs, every arm's flags are resolved through the compiler's own parser and
validator: an arm the compiler would refuse, or one whose effective settings
equal the reference arm's (it would measure nothing), stops the sweep.

Every arm logs into one timestamped folder, which
:mod:`helpers.visualize_optimization_data` charts when all arms finish
(``--no-charts`` to skip).  Several benchmark paths make one combined sweep: each
arm compiles them in turn into the same log, so the charts cover all of them; a
circuit a later path repeats byte for byte is compiled once.

Run from ``src/``::

    shelob-sweep benchmarks/mqt benchmarks/ising benchmarks/heisenberg --timeout 1200
    shelob-sweep benchmarks/mqt --timeout 1200 --jobs 4
    shelob-sweep benchmarks/mqt --timeout 1200 --mode add-one-in --knob all
    shelob-sweep benchmarks/mqt --timeout 60 --dry-run

The paper's budget is 1200 s per circuit for Shelob and every tool.

Every arm gets its own ``--ir-dir`` (which also holds its schedules), so arms
run concurrently under ``--jobs`` without overwriting each other's ``<stem>.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from shelob.controller.main import (
    _BEHAVIOUR_FLAGS,
    _BEHAVIOUR_VALUE_FLAGS,
    build_parser,
    resolve_defaults,
    validate_args,
)
from shelob.helpers import visualize_optimization_data as charts
from shelob.helpers.visualize_optimization_data import (
    ADD_ONE_IN,
    ARM_PREFIX,
    LEAVE_ONE_OUT,
    MODES,
    REFERENCE_ARM,
)

#: CWD-relative on purpose: the harness may run from an installed package,
#: whose own directory is not a place to write sweep folders.
_DEFAULT_OUT_ROOT = Path("run_logs")

#: Carried by every arm: ZX verification cannot move a routing metric, and it is
#: slow on large circuits.
BASE_FLAGS = ("--no-verify",)

CONTROL_NAME = REFERENCE_ARM[LEAVE_ONE_OUT]

#: Sweep-folder name prefix per mode, so a glob never mixes the two kinds.
_FOLDER_PREFIX = {LEAVE_ONE_OUT: "logs", ADD_ONE_IN: "addin_logs"}

#: Settings no arm may run with, as ``{attr: (values...)}`` on the resolved
#: behaviour settings, so a knob, a default move or BASE_FLAGS cannot sneak one in.
#: Concluding-merge planning stays on.  Pauli-flow ordering is a
#: correctness requirement, not an optimization, and stays focused, and route
#: layering is never relaxed (it lets an injection precede its concluding merge).
FORBIDDEN_SETTINGS = {
    "concluding_merge_plan": ("off",),
    "pauli_flow": ("off", "nonfocused"),
    "route_layering": ("relaxed",),
}

#: Settings no arm may run TOGETHER, as tuples of ``(attr, value)`` on the resolved
#: settings.  The compiler accepts each combination but fails at routing, so an arm
#: with one would only produce failures: ``--op-order centre`` with ``--cut-lives``
#: raises in ``order_layers_centre_first`` (a temporary patch has no home cell;
#: the CLI refuses it too).
FORBIDDEN_COMBINATIONS = (
    (("op_order", "centre"), ("cut_lives", "on")),
)

#: Written into the sweep folder: the mode, knobs and exact arm flags.  A resume
#: (``--log-dir``) must match it, or resumed lines would carry a different arm.
MANIFEST_NAME = "sweep.json"


@dataclass(frozen=True)
class Optimization:
    """One knob under test, with its ON and OFF spellings.

    ``on_flags`` / ``value_flags`` spell it ON; ``off_flags`` / ``off_value_flags``
    spell it OFF.  ``*_flags`` are boolean behaviour flags (checked against
    ``_BEHAVIOUR_FLAGS``); ``*value_flags`` are ``(flag, value)`` pairs (checked
    against ``_BEHAVIOUR_VALUE_FLAGS``).  An empty side means "pass nothing", which
    is right only when the compiler default IS that side -- for a value flag whose
    default is the ON value, spell OFF explicitly in ``off_value_flags``, or the OFF
    arm silently runs ON.

    ``requires`` names knobs that must be ON whenever this one is: leave-one-out
    turns this one off along with a required knob, add-one-in turns the required
    knob on along with this one.  ``experimental`` knobs join a sweep only when
    named with ``--knob``.
    """

    name: str
    on_flags: tuple[str, ...] = ()
    off_flags: tuple[str, ...] = ()
    value_flags: tuple[tuple[str, str], ...] = ()
    off_value_flags: tuple[tuple[str, str], ...] = ()
    requires: tuple[str, ...] = ()
    experimental: bool = False

    @property
    def on_tokens(self) -> list[str]:
        return [*self.on_flags, *(tok for pair in self.value_flags for tok in pair)]

    @property
    def off_tokens(self) -> list[str]:
        return [*self.off_flags, *(tok for pair in self.off_value_flags for tok in pair)]

    def arm_name(self, mode: str = LEAVE_ONE_OUT) -> str:
        return f"{ARM_PREFIX[mode]}{self.name}"


#: The registry: an entry here gets its own arm in either mode, with nothing else
#: to wire up.  Non-experimental entries form the default knob set.
OPTIMIZATIONS = (
    # Pass 1 splits a phase onto its own leaf only on cross-wire contact or gadget-hub
    # involvement (default); OFF is the old rule, every phased
    # multi-leg spider.
    Optimization(
        "split_phases_contact",
        value_flags=(("--split-phases", "contact"),),
        off_value_flags=(("--split-phases", "all"),),
    ),
    # --route_layering: when a layer is done w.r.t. its concluding merges.  ON is
    # 'overlap', the CLI default (the next layer may share a concluding merge's landing slice,
    # never precede it); OFF is 'strict' (the next layer starts the slice after the
    # last concluding merge).  'relaxed' is never used (FORBIDDEN_SETTINGS).  Both sides are
    # spelled explicitly.
    Optimization(
        "route_layering",
        value_flags=(("--route_layering", "overlap"),),
        off_value_flags=(("--route_layering", "strict"),),
    ),
    # One-step cross-class legs via an oriented t-1 kink (the CLI default).  The
    # physical verifier does not model the kink cells yet.  Both sides spelled explicitly.
    Optimization(
        "kinked_legs",
        value_flags=(("--kinked-legs", "on"),),
        off_value_flags=(("--kinked-legs", "off"),),
    ),
    # Layer merging with temporary patches (the CLI default); its --cut-* / --birth-*
    # tuning stays at the CLI defaults.  Both sides spelled explicitly.
    Optimization(
        "cut_lives",
        value_flags=(("--cut-lives", "on"),),
        off_value_flags=(("--cut-lives", "off"),),
    ),
    # One region per leg of a multi-leg joint measurement, in the same timestep (the
    # CLI default).  Both sides spelled explicitly.
    Optimization(
        "split_stars",
        value_flags=(("--split-stars", "on"),),
        off_value_flags=(("--split-stars", "off"),),
    ),
    # Delete the layers the walk left holding only identity spiders (the
    # CLI default).  Both sides are spelled explicitly.
    Optimization(
        "drop_idle_layers",
        value_flags=(("--drop-idle-layers", "on"),),
        off_value_flags=(("--drop-idle-layers", "off"),),
    ),
    # One kept cell and one concluding-merge tree per cross-basis group (the CLI default);
    # needs --concluding-merge-plan on or strict, which every arm keeps
    # (FORBIDDEN_SETTINGS).  Both sides are spelled explicitly.
    Optimization(
        "group_cross_legs",
        value_flags=(("--group-cross-legs", "on"),),
        off_value_flags=(("--group-cross-legs", "off"),),
    ),
    # pi phases to the Pauli frame (the CLI default).  A core knob: the
    # paper's ablation has its arm.  Both sides spelled
    # explicitly.
    Optimization(
        "track_pauli_phases",
        value_flags=(("--track-pauli-phases", "on"),),
        off_value_flags=(("--track-pauli-phases", "off"),),
    ),
    # 'all' (the CLI default); the 'chain' variant shares the flag, so
    # it cannot be a second entry -- run it by hand.  It needs the fusions --zx-simp
    # weak's cap forbids, hence the tie to zx_teleport.  Both sides spelled explicitly.
    Optimization(
        "remove_identity_spiders",
        value_flags=(("--remove-identity-spiders", "all"),),
        off_value_flags=(("--remove-identity-spiders", "off"),),
        requires=("zx_teleport",),
    ),
    # Experimental knobs; opt in with --knob NAME or --knob all.
    # pyzx reduction: ON is 'teleport' (the CLI default), OFF is 'weak' (teleport, then
    # fusion capped at --fuse-cap layers).
    Optimization(
        "zx_teleport",
        value_flags=(("--zx-simp", "teleport"),),
        off_value_flags=(("--zx-simp", "weak"),),
        experimental=True,
    ),
    # Not registered:
    # * --placement: exclusive values of one flag, so one in the control would rebase
    #   every other arm onto a non-default chip.  Use shelob-placement-sweep.
    # * --pauli-flow: not an optimization; always focused (FORBIDDEN_SETTINGS).
    # * --zx-simp full: refused with flow ordering on, and flow ordering is always
    #   focused, so no arm can use it (zx_teleport compares against 'weak').
    # * --concluding-merge-plan: never off (FORBIDDEN_SETTINGS), so there is no OFF arm.
    # * --concluding-max-wait, --max-timesteps, --fuse-cap: numeric parameters, not
    #   on/off optimizations.
)


def knob_names() -> list[str]:
    return [opt.name for opt in OPTIMIZATIONS]


def default_knobs() -> tuple[Optimization, ...]:
    """The knobs a sweep uses when no ``--knob`` is given."""
    return tuple(opt for opt in OPTIMIZATIONS if not opt.experimental)


def select_knobs(names: list[str] | None) -> tuple[Optimization, ...]:
    """The knobs named on the command line, in registry order; ``all`` means every one."""
    if not names:
        return default_knobs()
    if "all" in names:
        return tuple(OPTIMIZATIONS)
    unknown = sorted(set(names) - set(knob_names()))
    if unknown:
        raise SystemExit(
            f"error: unknown knob(s) {', '.join(unknown)}; "
            f"choose from: all, {', '.join(knob_names())}"
        )
    return tuple(opt for opt in OPTIMIZATIONS if opt.name in names)


def assert_flags_known() -> None:
    """Every token in the registry must still be a real behaviour flag.

    A renamed or deleted CLI flag would otherwise surface as an argparse error
    buried in each arm's console capture; fail here, before any arm runs.
    """
    known = {flag for _attr, flag in _BEHAVIOUR_FLAGS}
    known_values = {flag for _attr, flag, _inert in _BEHAVIOUR_VALUE_FLAGS}
    unknown: list[str] = []
    for opt in OPTIMIZATIONS:
        for flag in (*opt.on_flags, *opt.off_flags):
            if flag not in known:
                unknown.append(f"{opt.name}: {flag}")
        for flag, _value in (*opt.value_flags, *opt.off_value_flags):
            if flag not in known_values:
                unknown.append(f"{opt.name}: {flag} (value flag)")
    if unknown:
        raise SystemExit(
            "error: unknown CLI flag(s) in OPTIMIZATIONS -- controller.main no "
            "longer defines them as behaviour flags:\n  " + "\n  ".join(unknown)
        )


def assert_flags_disjoint() -> None:
    """No CLI flag may appear in two registry entries.

    Each arm is the reference with one knob's spelling swapped, so a flag two
    entries share would be passed by both, and argparse keeps the last: one arm
    would silently measure the other's setting too.  One entry may use a value flag
    on both sides (``--split-phases contact`` / ``--split-phases all``).
    """
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for opt in OPTIMIZATIONS:
        own = {
            *opt.on_flags,
            *opt.off_flags,
            *(f for f, _v in opt.value_flags),
            *(f for f, _v in opt.off_value_flags),
        }
        for flag in sorted(own):
            if flag in seen:
                clashes.append(f"{flag}: {seen[flag]} and {opt.name}")
            else:
                seen[flag] = opt.name
    if clashes:
        raise SystemExit(
            "error: CLI flag(s) shared between OPTIMIZATIONS entries -- each "
            "arm would measure the other's setting too:\n  " + "\n  ".join(clashes)
        )


def assert_requires_known() -> None:
    """``requires`` must name registered knobs, and never form a cycle."""
    names = set(knob_names())
    problems = [
        f"{opt.name} requires unknown knob {req}"
        for opt in OPTIMIZATIONS
        for req in opt.requires
        if req not in names
    ]
    for opt in OPTIMIZATIONS:
        needed = set().union(*(_closure(r, OPTIMIZATIONS, upward=True) for r in opt.requires))
        if opt.name in needed:
            problems.append(f"{opt.name} requires itself through a cycle")
    if problems:
        raise SystemExit("error: bad OPTIMIZATIONS requires:\n  " + "\n  ".join(problems))


def _closure(name: str, knobs: tuple[Optimization, ...], *, upward: bool) -> set[str]:
    """``name`` plus, among ``knobs``, what it requires (``upward``) or what requires it.

    Transitive.  Knobs outside ``knobs`` are not in the sweep, so they pass no flag
    and the compiler default stands for them.
    """
    by_name = {opt.name: opt for opt in knobs}
    found = {name}
    frontier = [name]
    while frontier:
        current = frontier.pop()
        if upward:
            nxt = [r for r in by_name[current].requires if r in by_name] if current in by_name else []
        else:
            nxt = [opt.name for opt in knobs if current in opt.requires]
        for item in nxt:
            if item not in found:
                found.add(item)
                frontier.append(item)
    return found


def _flags_with_on(on: set[str], knobs: tuple[Optimization, ...]) -> list[str]:
    """``BASE_FLAGS`` plus every knob's ON spelling if named in ``on``, else its OFF one."""
    flags = list(BASE_FLAGS)
    for opt in knobs:
        flags.extend(opt.on_tokens if opt.name in on else opt.off_tokens)
    return flags


def control_flags(knobs: tuple[Optimization, ...] | None = None) -> list[str]:
    """The fully optimized command: every knob ON (default knob set unless given)."""
    knobs = default_knobs() if knobs is None else knobs
    return _flags_with_on({opt.name for opt in knobs}, knobs)


def baseline_flags(knobs: tuple[Optimization, ...] | None = None) -> list[str]:
    """The add-one-in reference: every knob OFF (default knob set unless given)."""
    knobs = default_knobs() if knobs is None else knobs
    return _flags_with_on(set(), knobs)


def reference_flags(mode: str, knobs: tuple[Optimization, ...] | None = None) -> list[str]:
    return control_flags(knobs) if mode == LEAVE_ONE_OUT else baseline_flags(knobs)


def arm_toggles(
    opt: Optimization, knobs: tuple[Optimization, ...], mode: str = LEAVE_ONE_OUT
) -> set[str]:
    """The knobs this arm flips relative to its reference: ``opt`` plus its ties.

    Leave-one-out also turns off every knob that requires ``opt``; add-one-in also
    turns on every knob ``opt`` requires.
    """
    return _closure(opt.name, knobs, upward=(mode == ADD_ONE_IN))


def arm_flags(
    opt: Optimization,
    knobs: tuple[Optimization, ...] | None = None,
    mode: str = LEAVE_ONE_OUT,
) -> list[str]:
    """The reference command with exactly ``opt`` (and its ties) flipped."""
    knobs = default_knobs() if knobs is None else knobs
    flipped = arm_toggles(opt, knobs, mode)
    all_on = {o.name for o in knobs}
    on = all_on - flipped if mode == LEAVE_ONE_OUT else flipped
    return _flags_with_on(on, knobs)


def arm_specs(
    mode: str = LEAVE_ONE_OUT, knobs: tuple[Optimization, ...] | None = None
) -> list[tuple[str, list[str]]]:
    """``(arm name, flags)`` for the reference arm and one arm per knob."""
    knobs = default_knobs() if knobs is None else knobs
    specs = [(REFERENCE_ARM[mode], reference_flags(mode, knobs))]
    specs.extend((opt.arm_name(mode), arm_flags(opt, knobs, mode)) for opt in knobs)
    return specs


class ArmRefused(Exception):
    """The compiler's parser or validator rejected an arm's flags."""


def _behaviour_attrs() -> list[str]:
    return [attr for attr, _flag in _BEHAVIOUR_FLAGS] + [
        attr for attr, _flag, _inert in _BEHAVIOUR_VALUE_FLAGS
    ]


def resolve_settings(flags: list[str]) -> dict[str, object]:
    """The behaviour settings the compiler would run ``flags`` with, defaults filled in.

    Goes through ``controller.main``'s own parser and validator, so a moved default or
    a refused combination shows up here exactly as it would in the arm.
    """
    ap = build_parser()
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            args = ap.parse_args(["placeholder.qasm", *flags])
            validate_args(ap, args)
            resolve_defaults(args)
    except SystemExit:
        lines = captured.getvalue().strip().splitlines()
        raise ArmRefused(lines[-1] if lines else "refused by the compiler's parser") from None
    return {attr: getattr(args, attr) for attr in _behaviour_attrs()}


def settings_diff(reference: dict[str, object], arm: dict[str, object]) -> list[str]:
    """``attr: ref -> arm`` for every behaviour setting the two disagree on."""
    return [
        f"{attr}: {reference[attr]!r} -> {arm[attr]!r}"
        for attr in reference
        if reference[attr] != arm[attr]
    ]


def check_arms(specs: list[tuple[str, list[str]]]) -> dict[str, list[str]]:
    """Refuse a sweep any of whose arms cannot answer its question.

    ``specs[0]`` is the reference.  An arm is refused when the compiler rejects its
    flags, when it resolves to a ``FORBIDDEN_SETTINGS`` value, when its effective
    settings equal the reference's (it would re-run the reference under another
    name), or when two arms resolve to the
    same settings.  Returns each arm's diff against the reference.
    """
    problems: list[str] = []
    resolved: dict[str, dict[str, object]] = {}
    for arm, flags in specs:
        try:
            resolved[arm] = resolve_settings(flags)
        except ArmRefused as exc:
            problems.append(f"{arm}: the compiler refuses these flags: {exc}")
            continue
        for attr, banned in FORBIDDEN_SETTINGS.items():
            if resolved[arm][attr] in banned:
                problems.append(
                    f"{arm}: runs with {attr}={resolved[arm][attr]!r}, which no sweep arm may use"
                )
        for combo in FORBIDDEN_COMBINATIONS:
            if all(resolved[arm].get(attr) == value for attr, value in combo):
                problems.append(
                    f"{arm}: runs with " + " and ".join(f"{a}={v!r}" for a, v in combo)
                    + ", a combination that fails at routing"
                )
    reference = specs[0][0]
    diffs: dict[str, list[str]] = {}
    if reference in resolved:
        for arm, _flags in specs[1:]:
            if arm not in resolved:
                continue
            diffs[arm] = settings_diff(resolved[reference], resolved[arm])
            if not diffs[arm]:
                problems.append(
                    f"{arm}: runs with exactly the {reference} arm's settings, so it "
                    f"would measure nothing (is its OFF side the compiler default?)"
                )
    by_settings: dict[str, str] = {}
    for arm, settings in resolved.items():
        key = repr(sorted(settings.items()))
        if key in by_settings:
            problems.append(f"{arm} and {by_settings[key]} resolve to the same settings")
        else:
            by_settings[key] = arm
    if problems:
        raise SystemExit("error: sweep refused before running:\n  " + "\n  ".join(problems))
    return diffs


def next_log_dir(out_root: Path, timeout: float, prefix: str = "logs") -> Path:
    """``<out_root>/<prefix>_<timeout>s_<date>_<n>`` with the first free ``n``.

    Never reuses a folder, so two sweeps cannot interleave their logs
    (``controller.main`` appends to ``--log``).  Each sweep kind passes its own
    ``prefix`` so a glob cannot mix their folders.
    """
    stamp = date.today().isoformat()
    n = 1
    while True:
        candidate = out_root / f"{prefix}_{timeout:g}s_{stamp}_{n}"
        if not candidate.exists():
            return candidate
        n += 1


def manifest(mode: str, knobs: tuple[Optimization, ...], specs: list[tuple[str, list[str]]]) -> dict:
    return {
        "mode": mode,
        "knobs": [opt.name for opt in knobs],
        "arms": {arm: flags for arm, flags in specs},
    }


def write_or_check_manifest(log_dir: Path, expected: dict) -> None:
    """Record the sweep's design, or refuse a resume whose design differs.

    A folder from before manifests existed is resumed with a note and given one.
    """
    path = log_dir / MANIFEST_NAME
    if path.is_file():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if recorded != expected:
            raise SystemExit(
                f"error: {path} records a different sweep (mode/knobs/arm flags) than "
                f"this command would run; resume it with the same --mode and --knob "
                f"options, or start a new folder.\n  recorded: {json.dumps(recorded)}\n"
                f"  this run: {json.dumps(expected)}"
            )
        return
    if any(log_dir.glob("*.log")):
        print(f"note: {log_dir} has logs but no {MANIFEST_NAME}; writing one for this run")
    path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")


def arm_command(
    arm: str, flags: list[str], *, benchmarks: Path, log_dir: Path, timeout: float
) -> list[str]:
    """The exact ``controller.main`` invocation for one arm."""
    return [
        sys.executable,
        "-m",
        "shelob.controller.main",
        str(benchmarks),
        "--log",
        str(log_dir / f"{arm}.log"),
        "--timeout",
        f"{timeout:g}",
        *flags,
        "--ir-dir",
        str(log_dir / "ir" / arm),
    ]


def qasm_files(path: Path) -> list[Path]:
    """The circuits one benchmark path contributes, as ``controller.main`` lists them."""
    if path.is_file():
        return [path]
    return sorted(q for q in path.iterdir() if q.is_file() and q.suffix.lower() == ".qasm")


def assert_names_unique(paths: Sequence[Path]) -> None:
    """Refuse benchmark paths that share a circuit name with DIFFERENT contents.

    Every path logs into the same arm log, keyed by file name, so a shared name
    keeps only the later path's line.  A byte-identical copy is the same circuit
    (``benchmarks/mqt`` holds four of ``benchmarks/ising``'s) and counts once; a
    differing one would silently drop the other circuit.
    """
    owners: dict[str, Path] = {}
    clashes: list[str] = []
    for path in paths:
        for qasm in qasm_files(path):
            first = owners.setdefault(qasm.name, qasm)
            if first != qasm and first.read_bytes() != qasm.read_bytes():
                clashes.append(f"{qasm.name}: {first.parent} and {qasm.parent}")
    if clashes:
        raise SystemExit(
            "error: benchmark paths share circuit names, which one log cannot tell "
            "apart:\n  " + "\n  ".join(clashes)
        )


def compile_inputs(paths: Sequence[Path]) -> list[Path]:
    """What each arm hands ``controller.main``, in order, so no circuit runs twice.

    A path whose circuits are all new is passed whole.  A path holding a copy of
    a circuit an earlier path already brought (byte-identical, as
    :func:`assert_names_unique` guarantees) is passed file by file without that
    copy: the compiler refuses a second ``<stem>.json`` from a different source
    in one ``--ir-dir``, and the copy would only repeat the first one's line.
    """
    seen: set[str] = set()
    inputs: list[Path] = []
    for path in paths:
        files = qasm_files(path)
        fresh = [q for q in files if q.name not in seen]
        seen.update(q.name for q in files)
        inputs.extend([path] if len(fresh) == len(files) else fresh)
    return inputs


def _data_line_count(path: Path) -> int:
    """Result lines in a log: everything that is not a ``#`` header or blank."""
    if not path.is_file():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def discard_arm_artifacts(log_dir: Path, arm: str) -> int:
    """Delete one arm's ``ir/<arm>/`` tree; returns the bytes freed.

    Everything the sweep measures is already in ``<arm>.log``: the metrics come
    from the in-memory routing tracker, never from the written files.  Deleting the
    tree only loses ``shelob-view3d --ir-dir`` on the arm; ``--keep-artifacts`` keeps it.
    """
    tree = log_dir / "ir" / arm
    if not tree.is_dir():
        return 0
    freed = sum(f.stat().st_size for f in tree.rglob("*") if f.is_file())
    shutil.rmtree(tree)
    return freed


def run_arm(
    arm: str,
    flags: list[str],
    *,
    benchmarks: Path | Sequence[Path],
    log_dir: Path,
    timeout: float,
    discard_artifacts: bool = False,
) -> tuple[str, int, float]:
    """Run one arm to completion; returns ``(arm, returncode, elapsed seconds)``.

    Several benchmark paths are compiled in turn into the same ``<arm>.log``
    (:func:`compile_inputs` drops repeated circuits); the returncode is the worst
    of them.  stdout+stderr go to ``console/<arm>.txt`` so
    parallel arms do not interleave.  With ``discard_artifacts`` the arm's
    ``ir/<arm>/`` tree is deleted once its log is complete
    (:func:`discard_arm_artifacts`).
    """
    paths = [benchmarks] if isinstance(benchmarks, Path) else list(benchmarks)
    console = log_dir / "console" / f"{arm}.txt"
    console.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    returncode = 0
    with console.open("w", encoding="utf-8") as handle:
        for path in compile_inputs(paths):
            cmd = arm_command(
                arm, flags, benchmarks=path, log_dir=log_dir, timeout=timeout
            )
            handle.flush()
            proc = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.STDOUT
            )
            returncode = max(returncode, proc.returncode)
    if discard_artifacts:
        freed = discard_arm_artifacts(log_dir, arm)
        with console.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[sweep] discarded ir/{arm} ({freed >> 20} MB)\n")
    return arm, returncode, time.monotonic() - started


def _describe_arm(
    arm: str, mode: str, knobs: tuple[Optimization, ...], diff: list[str] | None
) -> str:
    """One arm's ties and setting changes, for the dry run and the launch listing."""
    notes: list[str] = []
    opt = next((o for o in knobs if o.arm_name(mode) == arm), None)
    if opt is not None:
        ties = sorted(arm_toggles(opt, knobs, mode) - {opt.name})
        if ties:
            verb = "also off" if mode == LEAVE_ONE_OUT else "also on"
            notes.append(f"{verb} (requires): {', '.join(ties)}")
    if diff:
        notes.append("changes " + "; ".join(diff))
    return "\n".join(f"  # {note}" for note in notes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shelob-sweep",
        description=(
            "Ablation sweep. leave-one-out (default): compile a benchmark set once with "
            "every chosen optimization on (the 'control' arm), then once per optimization "
            "with only that one off. add-one-in: once with every chosen optimization off "
            "(the 'baseline' arm), then once per optimization with only that one on. Each "
            "arm's log goes into a new sweep folder, which is charted when all arms "
            "finish. The input is one .qasm file or a directory of them."
        )
    )
    ap.add_argument(
        "benchmarks",
        type=Path,
        nargs="+",
        help=(
            "OpenQASM file(s) or directories of .qasm files to compile in every arm. "
            "Several paths make one combined sweep: one log per arm, one set of charts."
        ),
    )
    ap.add_argument(
        "--timeout",
        type=float,
        required=True,
        metavar="SECONDS",
        help="Required. Wall-clock limit per circuit, in seconds; also part of the sweep folder's name.",
    )
    ap.add_argument(
        "--mode",
        choices=MODES,
        default=LEAVE_ONE_OUT,
        help=(
            "leave-one-out (default): each arm turns one optimization OFF from the "
            "all-on control. add-one-in: each arm turns one optimization ON from the "
            "all-off baseline."
        ),
    )
    ap.add_argument(
        "--knob",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Optimization to include; repeatable. 'all' includes every one. Default: "
            + ", ".join(opt.name for opt in default_knobs())
            + ". Experimental, only when named: "
            + ", ".join(opt.name for opt in OPTIMIZATIONS if opt.experimental)
            + ". The chosen set defines the control (or baseline) arm."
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
        "--out-root",
        type=Path,
        default=_DEFAULT_OUT_ROOT,
        metavar="PATH",
        help=(
            "Directory in which the new sweep folder <PATH>/logs_<timeout>s_<date>_<n> "
            "(addin_logs_... for add-one-in) is created (default: %(default)s, relative "
            "to the current directory)."
        ),
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Use this existing sweep folder instead of creating a new one, to resume "
            "an interrupted sweep with --skip-existing or --skip-logged. Pass the same "
            "--mode and --knob options as the original run."
        ),
    )
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="ARM",
        help=(
            "Run only this arm; repeatable. ARM is the reference arm ('control' or "
            "'baseline') or an optimization name. Charting needs the reference arm's log."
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
            "finishes, e.g. to view the schedules later with shelob-view3d --ir-dir. "
            "By default it is deleted; the logs and charts do not need it."
        ),
    )
    ap.add_argument(
        "--no-charts",
        action="store_true",
        help="Do not chart the sweep folder when the arms finish (chart it later with shelob-chart).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print each arm's exact command and the settings it changes, and exit without running anything.",
    )
    args = ap.parse_args(argv)

    assert_flags_known()
    assert_flags_disjoint()
    assert_requires_known()

    benchmarks = [path.expanduser().resolve() for path in args.benchmarks]
    missing = [str(path) for path in benchmarks if not path.exists()]
    if missing:
        raise SystemExit(f"error: no such benchmark path: {', '.join(missing)}")
    assert_names_unique(benchmarks)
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

    mode = args.mode
    knobs = select_knobs(args.knob)
    if not knobs:
        raise SystemExit("error: no knob selected; nothing to compare")
    specs = arm_specs(mode, knobs)
    # Checked on the full design, before --only narrows it: a resumed or partial
    # run must still belong to a sweep whose every arm is meaningful.
    diffs = check_arms(specs)
    design = manifest(mode, knobs, specs)

    if args.skip_logged:
        # Not a behaviour flag, so it stays out of the log's flags= provenance and
        # resumed lines match the interrupted run's.
        specs = [(arm, [*flags, "--skip-logged"]) for arm, flags in specs]
    if args.only:
        known = {arm for arm, _flags in specs}
        # accept both 'drop_idle_layers' and 'testing_drop_idle_layers'
        wanted = {w if w in known else f"{ARM_PREFIX[mode]}{w}" for w in args.only}
        unknown = sorted(wanted - known)
        if unknown:
            raise SystemExit(
                f"error: unknown arm(s) {', '.join(unknown)}; "
                f"choose from: {', '.join(sorted(known))}"
            )
        specs = [(arm, flags) for arm, flags in specs if arm in wanted]

    log_dir = (
        args.log_dir.expanduser().resolve()
        if args.log_dir is not None
        else next_log_dir(
            args.out_root.expanduser().resolve(), args.timeout, _FOLDER_PREFIX[mode]
        )
    )

    if args.dry_run:
        print(f"{mode} over knobs {', '.join(opt.name for opt in knobs)}")
        print(f"would write to {log_dir}\n")
        for arm, flags in specs:
            print(f"{arm}:")
            for path in compile_inputs(benchmarks):
                cmd = arm_command(
                    arm,
                    flags,
                    benchmarks=path,
                    log_dir=log_dir,
                    timeout=args.timeout,
                )
                print(f"  {shlex.join(cmd)}")
            described = _describe_arm(arm, mode, knobs, diffs.get(arm))
            if described:
                print(described)
            print()
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    write_or_check_manifest(log_dir, design)
    pending: list[tuple[str, list[str]]] = []
    for arm, flags in specs:
        log_path = log_dir / f"{arm}.log"
        if args.skip_existing and log_path.is_file() and log_path.stat().st_size:
            print(f"skip {arm} (log already exists)")
            continue
        pending.append((arm, flags))

    print(
        f"{len(pending)} {mode} arm(s) over {', '.join(map(str, benchmarks))} "
        f"(timeout {args.timeout:g}s, jobs {args.jobs}) -> {log_dir}"
    )
    for arm, flags in pending:
        print(f"  {arm}: {' '.join(flags)}")
        described = _describe_arm(arm, mode, knobs, diffs.get(arm))
        if described:
            print(described.replace("  # ", "      # "))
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
            f"  shelob-chart {log_dir}"
        )
        return 0

    print(f"\ncharting {log_dir.name}\n")
    try:
        return charts.main([str(log_dir)])
    except SystemExit as exc:
        # The sweep finished but could not be charted (e.g. --only ran one arm, or
        # the arms straddle a compiler change); say so and leave the logs alone.
        print(f"\n{exc}", file=sys.stderr)
        print(
            "the sweep itself is intact -- chart it once the missing arm(s) run:\n"
            f"  shelob-chart {log_dir}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
