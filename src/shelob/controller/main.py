from __future__ import annotations

import argparse
import io
import json
import subprocess
import traceback
import sys
from pathlib import Path

from shelob.helpers.initialize_chip import _PLACEMENT_BY_NAME, DEFAULT_INTERACTION_SEED, INTERACTION_SEEDS
from shelob.helpers.killable_child import run_killable_child
from shelob.postprocess.schedule_doc import schedule_dirs
from shelob.postprocess.validate_routed import validate_routed_schedule
from shelob.postprocess.verify_zx import verify_after_compile
from shelob.routing.depth_schedule import (
    DEFAULT_GROUP_CROSS_LEGS,
    DEFAULT_KINKED_LEGS,
    DEFAULT_SPLIT_STARS,
    route_depth_file,
)
from shelob.routing.concluding_merge_plan import DEFAULT_CONCLUDING_MERGE_PLAN, MODES as CONCLUDING_MERGE_PLAN_MODES
from shelob.routing.spider_batching import (
    DEFAULT_OP_ORDER,
    DEFAULT_ROUTE_LAYERING,
    OP_ORDER_MODES,
    ROUTE_LAYERING_MODES,
)
from shelob.routing.spider_router import DEFAULT_CONCLUDING_MAX_WAIT
from shelob.routing.routing_schedule import RoutingSchedule, write_schedule_json
from shelob.helpers.stats import append_route_log_line
from shelob.helpers.route_log import (
    append_code_changed_marker,
    append_route_success_line,
    append_run_header,
    code_fingerprint,
)
from shelob.shelob_zx.pipeline import (
    DEFAULT_CUT_LIVES,
    DEFAULT_DROP_IDLE_LAYERS,
    DEFAULT_PAULI_FLOW,
    DEFAULT_REMOVE_IDENTITY_SPIDERS,
    DEFAULT_TRACK_PAULI_PHASES,
    LAYERED_ZX_DIR,
    run_depth_pipeline,
)
from shelob.translation.qasm_to_zx import DEFAULT_ZX_SIMP, ZX_SIMP_CHOICES
from shelob.shelob_zx.passes import DEFAULT_SPLIT_PHASES, SPLIT_PHASES_CHOICES
from shelob import settings as run_settings

def _summarize_leftover(leftover, *, debug: bool) -> str:
    """Short leftover summary; the full name dump only under --debug."""
    if debug:
        return ", ".join(s.name for s in leftover)
    head = ", ".join(s.name for s in leftover[:5])
    more = f", ... +{len(leftover) - 5} more (rerun with --debug for all)" if len(leftover) > 5 else ""
    return f"{len(leftover)} operation(s): {head}{more}"


def route_depth_and_save_schedules(depth_path: Path, qasm_path: Path, *, debug: bool = False, log_path: Path | None = None, detailed_log: bool = False, display_name: str | None = None, run_flags: str = "", interaction_placement: bool = False, interaction_placement_seed: str = DEFAULT_INTERACTION_SEED, placement: str | None = None, schedule_root: Path | None = None, concluding_max_wait: int = DEFAULT_CONCLUDING_MAX_WAIT, concluding_merge_plan: str = DEFAULT_CONCLUDING_MERGE_PLAN, group_cross_legs: bool | None = None, route_layering: str = DEFAULT_ROUTE_LAYERING, kinked_legs: bool = DEFAULT_KINKED_LEGS == "on", split_stars: bool = DEFAULT_SPLIT_STARS == "on", verify_zx: bool = False, verify_zx_verbose: bool = False, max_timesteps: int | None = None, op_order: str = DEFAULT_OP_ORDER) -> tuple[Path, bool]:
    """Route a Depth_Layered_IR file; write the raw schedule JSON.

    The standard schedule is not written: it is a function of the raw schedule,
    rebuilt on demand by ``shelob to_standard`` (``translation.raw_to_standard``).

    A route that did not finish (leftover spiders, or a compile with zero
    operations) still writes its file, but named ``<stem>_errored.json`` so a
    partial schedule is never mistaken for a real one.

    Returns ``(sched_path, routed_ok)``.  With ``log_path`` a success is
    appended to the log and a failure to its ``_failed`` twin.  A route with zero
    recorded operations (empty or stale IR) also counts as a failure.

    ``schedule_root`` moves the schedule directory under it (``--ir-dir``), so
    an isolated run never writes its schedule beside a different run's IR.

    The routing options default to the paper configuration, as in
    :func:`routing.depth_schedule.route_depth_file`.
    """
    stem = qasm_path.stem
    # Read once: the router, the validator and --verify-zx
    # all read this dict, and none modifies it.
    ir_doc = json.loads(depth_path.read_text(encoding="utf-8"))
    tracker = RoutingSchedule()
    # Router narration goes to the terminal only under --debug; otherwise it is
    # buffered so its tail can be shown on an incomplete route.
    stream = sys.stdout if debug else io.StringIO()
    _, leftover = route_depth_file(
        depth_path,
        ir=ir_doc,
        schedule_tracker=tracker,
        stream=stream,
        interaction_placement=interaction_placement,
        interaction_placement_seed=interaction_placement_seed,
        placement=placement,
        concluding_max_wait=concluding_max_wait,
        concluding_merge_plan=concluding_merge_plan,
        group_cross_legs=group_cross_legs,
        route_layering=route_layering,
        kinked_legs=kinked_legs,
        split_stars=split_stars,
        max_timesteps=max_timesteps,
        op_order=op_order,
    )
    if leftover:
        if not debug and isinstance(stream, io.StringIO):
            # surface the router's stop diagnostics (minus chip art) loudly
            tail = [
                line
                for line in stream.getvalue().splitlines()
                if line.strip() and not line.startswith(("|", "+"))
            ][-12:]
            print("\n".join(tail), file=sys.stderr)
        print(f"warning: spider routing incomplete ({_summarize_leftover(leftover, debug=debug)}); the schedule has no completed measurements. Note the routable region is the qubit lattice's bounding box plus EDGE_CORRIDOR_MARGIN, so a bigger grid would not have helped even when it could be asked for: placement fills row-major, so a wider grid flattens the lattice and can leave FEWER routable cells (13 qubits: 81 routable at 9x9, 75 at 15x15). The router's stop line names that region (hard chip edges), so a leg blocked by the static boundary -- a geometry limit -- can be told from one waiting on contention.", file=sys.stderr)
    # An empty compile must not look like success: zero operations with nothing
    # leftover means the IR held no operations (reduced to nothing, or stale).
    empty_msg = "IR has zero operations — circuit reduced to nothing or IR is stale"
    empty_compile = not leftover and not any(tracker.timestep_operations)
    if empty_compile:
        print(f"error: {stem}: {empty_msg}", file=sys.stderr)
    # The IR's readout relabels and Hadamard frame reach the standard schedule through
    # the raw document's ``io`` block (``register_io``): the standard schedule is the
    # file a decoder reads, so it must hold every readout correction.
    sched_dir = schedule_dirs(schedule_root)[0]
    # An incomplete or empty route still writes its schedules for the post-mortem,
    # under an ``_errored`` stem that nothing resolving ``<stem>.json`` will find.
    # (``RoutingIncompleteError`` unwinds before this and writes nothing.)
    out_stem = f"{stem}_errored" if (leftover or empty_compile) else stem
    clean = not leftover and not empty_compile
    # a clean route's tracker carries the IR's --pauli-flow and ZX_FAILED provenance:
    # ``route_depth_file`` stamps it (``depth_schedule.stamp_ir_provenance``)
    # Built once (a full snapshot scan plus ``derive_lives``); every consumer below
    # reads this one document and none modifies it.
    document = tracker.build_schedule_document()
    cap_counts: dict[str, int] | None = None
    if clean:
        # Every clean route is validated against the IR before anything is written,
        # with no flag to skip it: several of its checks are enforced nowhere else.
        cap_counts = validate_routed_schedule(document, ir_doc)
    # --detailed-log reads the router's tallies off the routed tracker.
    route_counters = tracker.counters
    if clean and any(op.get("kink_path") for step in document["timesteps"] for op in step["operations"]):
        # oriented kinks: the export prepares and releases each kink cell in its cube's
        # time letter (``postprocess.verify_kinks``); refused here, before the schedule is written
        from shelob.postprocess.verify_kinks import check_kink_export
        from shelob.translation.translate_spiders import build_spider_standard_schedule

        # built from the live tracker, not rebuilt from the raw document: a kinked leg's
        # wall and path live on the routed ops, which the raw rebuild does not carry
        reg = document.get("io") or {}
        std = build_spider_standard_schedule(
            tracker, qasm_file=f"{stem}.qasm", permutations=list(reg.get("permutations") or []),
            hadamard_frame=reg.get("hadamard_frame"), lives=document.get("lives"),
        )
        problems = check_kink_export(document, std)
        if problems:
            raise ValueError(f"{len(problems)} oriented-kink export problem(s): " + "; ".join(problems[:8]))
    sched_path = write_schedule_json(document, sched_dir, filename=f"{out_stem}.json")
    if verify_zx and clean:
        # --verify-zx: rebuild the schedule as a ZX diagram and check it against the
        # circuit and the saved model.  Informational: never changes the exit status.
        verify_after_compile(sched_path, depth_path, qasm_path, verbose=verify_zx_verbose,
                             doc=document, ir=ir_doc)
    if log_path is not None:
        name = display_name or qasm_path.name
        if leftover:
            buffered = stream.getvalue() if isinstance(stream, io.StringIO) else ""
            summary = _route_failure_summary(buffered) or f"routing incomplete ({len(leftover)} leftover)"
            _log_failed_input(log_path, name, summary, qasm_path=qasm_path, layered_path=depth_path)
        elif empty_compile:
            _log_failed_input(log_path, name, empty_msg, qasm_path=qasm_path, layered_path=depth_path)
        else:
            # <ISO timestamp>\t<name>\t<stats summary>; flags ride every line so it
            # stays self-describing away from its header.
            # Cap labels from validation: whole = full-distance, mid-edge = corner-degraded.
            caps_suffix = (
                f"  caps_whole={cap_counts['whole']}  caps_midedge={cap_counts['mid-edge']}"
                # Two-step-leg lattice counts (bad pieces and invalid kept cells refuse
                # the route, so those read 0; holes are counted, not refused)
                f"  pieces_bad={cap_counts.get('pieces_bad', 0)}"
                f"  holes={cap_counts.get('holes', 0)}"
                f"  corridors={cap_counts.get('corridors', 0)}"
                f"  corridors_deferred={cap_counts.get('corridors_deferred', 0)}"
                f"  corridor_max_slices={cap_counts.get('corridor_max_slices', 0)}"
                f"  kept_invalid={cap_counts.get('kept_invalid', 0)}/{cap_counts.get('kept_legs', 0)}"
                if detailed_log and cap_counts is not None
                else ""
            )
            # ZX_FAILED rides the log line too, so an unproven schedule is never
            # counted as a proven one.
            zx_suffix = "  ZX_FAILED" if getattr(tracker, "zx_equivalence", None) else ""
            append_route_success_line(
                log_path, name, tracker, document=document, qasm_path=qasm_path,
                extra_suffix=f"{caps_suffix}{zx_suffix}  flags={run_flags or '(none)'}",
                detailed=detailed_log,
                counters=route_counters,
            )
    return sched_path, not leftover and not empty_compile


#: CLI flags that change WHAT is compiled or routed, in the order argparse
#: defines them. Presentational flags (--debug, --save-zx, --log) are excluded:
#: they cannot move a metric, so listing them would only add noise.
_BEHAVIOUR_FLAGS = (
    ("no_route", "--no-route"),
    ("no_verify", "--no-verify"),
    ("tensor_proof", "--tensor_proof"),
    ("verify_zx", "--verify-zx"),  # schedule -> ZX check after routing
    ("verify_zx_verbose", "--verify-zx-verbose"),  # full report instead of the short summary
    ("interaction_placement", "--interaction-placement"),
)


#: Behaviour flags that carry a VALUE, as ``(attr, flag, argparse default)``.  Kept
#: apart from ``_BEHAVIOUR_FLAGS``, which is read as booleans.  The log header and the
#: ``--timeout`` forwarder both loop over this, so one line here wires a new value
#: flag into both.  A flag is emitted and forwarded only when it differs from the
#: default, so the third element must track the argparse default (the table itself
#: is ``_BEHAVIOUR_VALUE_FLAGS`` below, after the defaults it names).

# The defaults of the paper configuration (DEFAULT_PAULI_FLOW, DEFAULT_DROP_IDLE_LAYERS,
# DEFAULT_TRACK_PAULI_PHASES, DEFAULT_REMOVE_IDENTITY_SPIDERS, DEFAULT_CUT_LIVES,
# DEFAULT_GROUP_CROSS_LEGS, DEFAULT_KINKED_LEGS, DEFAULT_SPLIT_STARS) are imported from
# ``shelob_zx.pipeline`` and ``routing.depth_schedule``: the library functions there
# default to the same values, so a plain call and a plain ``shelob <circuit>`` agree.
# Each is used by BOTH argparse and the table below, so they cannot drift.

_BEHAVIOUR_VALUE_FLAGS = (
    ("kinked_legs", "--kinked-legs", DEFAULT_KINKED_LEGS),  # one-step cross-class CZ legs via a t-1 kink
    ("split_stars", "--split-stars", DEFAULT_SPLIT_STARS),  # one region per leg of a multi-leg joint op, same timestep
    ("cut_lives", "--cut-lives", DEFAULT_CUT_LIVES),  # layer merging with temporary patches
    ("placement", "--placement", None),
    ("fuse_cap", "--fuse-cap", None),  # --zx-simp weak
    ("concluding_max_wait", "--concluding-max-wait", DEFAULT_CONCLUDING_MAX_WAIT),  # concluding-merge stall cap
    ("concluding_merge_plan", "--concluding-merge-plan", DEFAULT_CONCLUDING_MERGE_PLAN),  # concluding-merge corridor planning
    ("route_layering", "--route_layering", DEFAULT_ROUTE_LAYERING),  # when a layer is done w.r.t. its concluding merges
    ("op_order", "--op-order", DEFAULT_OP_ORDER),  # within-layer queue order
    ("interaction_placement_seed", "--interaction-placement-seed", DEFAULT_INTERACTION_SEED),  # --interaction-placement seed cell
    # The third element is the ARGPARSE DEFAULT, not the inert value: a flag reaches a
    # --timeout child only when it DIFFERS from it, so a mismatch makes the inert value
    # unforwardable and the child silently runs with the flag.  Move it with the default.
    ("pauli_flow", "--pauli-flow", DEFAULT_PAULI_FLOW),  # Pauli-flow order on magic-state injections
    ("zx_simp", "--zx-simp", DEFAULT_ZX_SIMP),  # pyzx reduction
    ("max_timesteps", "--max-timesteps", None),  # routing ceiling; None = the router's own
    ("remove_identity_spiders", "--remove-identity-spiders", DEFAULT_REMOVE_IDENTITY_SPIDERS),  # {all,chain,off} (default all)
    ("group_cross_legs", "--group-cross-legs", DEFAULT_GROUP_CROSS_LEGS),  # one kept cell + one concluding-merge tree per cross group (default on)
    ("split_phases", "--split-phases", DEFAULT_SPLIT_PHASES),  # split_out_phases rule
    ("drop_idle_layers", "--drop-idle-layers", DEFAULT_DROP_IDLE_LAYERS),  # delete layers holding only identity spiders
    ("track_pauli_phases", "--track-pauli-phases", DEFAULT_TRACK_PAULI_PHASES),  # pi phases to the Pauli frame, not routed (default on)
    # --cut-lives limits and birth placement
    ("cut_max_cuts", "--cut-max-cuts", run_settings.DEFAULT_CUT_MAX_CUTS),
    ("cut_rejoin_wait", "--cut-rejoin-wait", run_settings.DEFAULT_CUT_REJOIN_WAIT),
    ("cut_max_degree", "--cut-max-degree", 0),
    ("cut_max_temporaries", "--cut-max-temporaries", None),
    ("cut_max_life", "--cut-max-life", None),
    ("birth_min_distance", "--birth-min-distance", run_settings.DEFAULT_BIRTH_MIN_DISTANCE),
    ("birth_free_room", "--birth-free-room", "on"),
    ("birth_orient", "--birth-orient", "on"),
)


def _active_value_flag_tokens(args) -> list[tuple[str, str]]:
    """``(flag, value)`` for each value flag this run set away from its default."""
    out: list[tuple[str, str]] = []
    for attr, flag, inert in _BEHAVIOUR_VALUE_FLAGS:
        value = getattr(args, attr, inert)
        if value is not None and value != inert:
            out.append((flag, str(value)))
    return out


def _active_flag_tokens(args) -> list[str]:
    """The behaviour-changing flags this run was given, for the log header."""
    tokens = [flag for attr, flag in _BEHAVIOUR_FLAGS if getattr(args, attr, False)]
    tokens.extend(f"{flag} {value}" for flag, value in _active_value_flag_tokens(args))
    return tokens


def _png_dir(args) -> Path:
    """The one folder every PNG of this run goes to, unless a flag names its own path.

    --save-zx=DIR wins; otherwise <--ir-dir>/png, so a run with its own --ir-dir never
    writes images into the shared package folder; otherwise that shared folder.
    """
    if args.save_zx:
        return Path(args.save_zx).expanduser().resolve()
    if args.ir_dir is not None:
        return args.ir_dir.expanduser().resolve() / "png"
    return LAYERED_ZX_DIR


def install_run_settings(args) -> run_settings.Settings:
    """Install the settings the layering and the router read deep down
    (``shelob.settings``) from this run's flags."""
    return run_settings.configure(
        cut_max_cuts=args.cut_max_cuts,
        cut_rejoin_wait=args.cut_rejoin_wait,
        cut_max_degree=args.cut_max_degree,
        cut_max_temporaries=args.cut_max_temporaries,
        cut_max_life=args.cut_max_life,
        birth_min_distance=args.birth_min_distance,
        birth_free_room=args.birth_free_room == "on",
        birth_orient=args.birth_orient == "on",
        debug=bool(args.debug),
    )


def timeout_child_argv(args, qasm_path: Path, log_path: Path | None) -> list[str]:
    """The argv the --timeout wrapper re-invokes main() with for one input.

    Every flag in _BEHAVIOUR_FLAGS must be forwarded here, or under --timeout the
    child runs without it while the log header claims it was on
    (test_log_provenance guards this).
    """
    cmd = [sys.executable, "-m", "shelob.controller.main", str(qasm_path), "--_no-timeout-wrap"]
    if args.no_verify:
        cmd.append("--no-verify")
    if args.tensor_proof:
        cmd.append("--tensor_proof")
    if args.verify_zx:
        cmd.append("--verify-zx")
    if getattr(args, "verify_zx_verbose", False):
        cmd.append("--verify-zx-verbose")
    if args.no_route:
        cmd.append("--no-route")
    if args.debug:
        cmd.append("--debug")
    if args.save_zx is not None:
        # "" = the default folder; a value is forwarded as --save-zx=DIR so the child's
        # optional-value parse can never swallow the next token.
        cmd.append("--save-zx" if args.save_zx == "" else f"--save-zx={args.save_zx}")
    track_png = getattr(args, "track_png", None)
    if track_png is not None:
        cmd.append("--track-png" if track_png == "" else f"--track-png={track_png}")
    if args.ir_dir is not None:
        cmd.extend(["--ir-dir", str(args.ir_dir)])
    if args.interaction_placement:
        cmd.append("--interaction-placement")
    # Every value flag, from the one registry (_BEHAVIOUR_VALUE_FLAGS).
    for flag, value in _active_value_flag_tokens(args):
        cmd.extend([flag, value])
    if log_path is not None:
        cmd.extend(["--log", str(log_path)])
        if args.detailed_log:
            cmd.append("--detailed-log")
    return cmd


def _collect_input_paths(path: Path) -> list[Path]:
    """A single file, or every ``*.qasm`` under a directory (sorted)."""
    if path.is_file():
        return [path]
    if path.is_dir():
        found = sorted(q for q in path.iterdir() if q.is_file() and q.suffix.lower() == ".qasm")
        if not found:
            raise FileNotFoundError(f"no .qasm files in directory: {path}")
        return found
    raise FileNotFoundError(path)


def _route_failure_summary(output: str) -> str:
    """Condense verbose router stop diagnostics into one failed-log message."""
    lines = [line.rstrip() for line in output.splitlines()]
    stop_line = ""
    next_line = ""
    details: list[str] = []
    capture_details = False
    capture_active = False
    for raw in lines:
        line = raw.strip()
        if not line:
            capture_active = False
            continue
        if line.startswith("Active partials ("):
            capture_active = True
            continue
        if capture_active:
            if line.startswith("..."):
                continue
            if line.startswith(("Next ", "Stopped:", "Stopped at timestep", "Timestep ")):
                capture_active = False
            elif ":" in line:
                details.append(line)
                continue
        if line.startswith(("Stopped:", "Stopped at timestep")):
            stop_line = line
            capture_details = False
            continue
        if line.startswith("Next schedule layer") or line.startswith("Next front of"):
            next_line = line
            capture_details = False
            continue
        if line.startswith("Active partial(s) holding this layer"):
            details.append(line)
            continue
        if line.startswith("Eligible this timestep but failing"):
            capture_details = True
            continue
        if line.startswith("Schedule-blocked at this layer"):
            capture_details = True
            continue
        if capture_details:
            if line.startswith("..."):
                continue
            if line.startswith(("Timestep ", "Chip ", "Off-qubit-line", "q-")):
                capture_details = False
                continue
            if ":" in line:
                details.append(line)
                if len(details) >= 4:
                    capture_details = False

    parts = [part for part in (stop_line, next_line) if part]
    if details:
        parts.append("failure reasons: " + " | ".join(details[:4]))
    if not parts:
        parts = [line.strip() for line in lines if line.strip()][-3:]
    return "  ".join(parts).replace("\t", " ")


def _failed_log_path(log_path: Path) -> Path:
    return log_path.with_name(f"{log_path.stem}_failed{log_path.suffix}")


def _logged_display_names(log_path: Path) -> set[str]:
    """Every input with a recorded result in ``log_path`` or its _failed twin.

    A data line is ``<ISO>\\t<name>\\t<summary>`` and ``#`` lines are headers
    (see route_log).  A malformed line means a corrupt log: refuse to resume over
    it rather than re-run or skip the wrong inputs.
    """
    names: set[str] = set()
    for path in (log_path, _failed_log_path(log_path)):
        if not path.is_file():
            continue
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                raise SystemExit(
                    f"error: --skip-logged: malformed log line at "
                    f"{path}:{lineno}: {line!r}"
                )
            names.add(fields[1])
    return names


def _log_failed_input(
    log_path: Path | None,
    display_name: str,
    message: str,
    *,
    qasm_path: Path | None = None,
    layered_path: Path | None = None,
) -> None:
    """Record a failure in the ``<stem>_failed`` twin of ``log_path``."""
    if log_path is None:
        return
    append_route_log_line(_failed_log_path(log_path), display_name, message)

def build_parser() -> argparse.ArgumentParser:
    """The ``shelob`` argument parser, without parsing anything.

    Separate from :func:`main` so a sweep can resolve an arm's flags to the
    settings the compiler would really run with, defaults included.
    """
    ap = argparse.ArgumentParser(
        prog="shelob",
        description=(
            "Compile an OpenQASM circuit into a lattice-surgery schedule: QASM -> ZX "
            "diagram -> layered IR (Depth_Layered_IR) -> routed spider schedules. The "
            "input is one .qasm file or a directory of them."
        ),
        epilog=(
            "Subcommands: `shelob compare_logs --folder DIR` charts every pair "
            "of --log files in DIR against each other (see `shelob "
            "compare_logs --help`). `shelob to_standard PATH...` rebuilds the "
            "standard lattice-surgery schedule from raw schedules (see `shelob "
            "to_standard --help`)."
        ),
    )
    ap.add_argument("qasm", type=Path, help="OpenQASM file, or a directory whose *.qasm files are all compiled.")
    ap.add_argument("--no-route", action="store_true", help="Only build the layered IR; skip routing and do not write schedules.")
    # There is no chip-size flag: every placement sizes its own chip from the qubit
    # count, and extra cells would only sit outside the routing region.
    ap.add_argument(
        "--placement",
        choices=sorted(_PLACEMENT_BY_NAME),
        default=None,
        help=(
            "Chip layout for the data patches; the chip is sized to fit the qubit count. "
            "'qubit_positions' (default): sparse square lattice, one patch on every "
            "other row and column. 'compact': two data rows around a "
            "single routing row. 'qubit_positions_paired': horizontal patch pairs."
        ),
    )
    ap.add_argument(
        "--track-png",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Write the TRACK-GRID view (shelob.visualize.track_grid): x = IR "
            "layer, y = chip track, so data qubits are persistent horizontal "
            "wires while ancillae and phase spines appear and disappear on "
            "shared tracks. Unlike --save-zx this draws the PACKED chip (one "
            "row per track, not per wire) with straight edges and H_BOX bridges "
            "resolved to their endpoints. Default: <stem>_trackgrid.png in the "
            "--save-zx folder (see there)."
        ),
    )
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help=(
            "Skip the ZX equivalence check of the compiled diagram against the reduced "
            "input diagram. Required with --zx-simp none, basic, interior-clifford, "
            "clifford or weak, which that check cannot validate."
        ),
    )
    ap.add_argument(
        "--tensor_proof",
        "--tensor-proof",
        dest="tensor_proof",
        action="store_true",
        help=(
            "Also prove, by exact tensor contraction, that the compiled ZX diagram "
            "implements the QASM circuit's unitary. Exponential cost: limited to "
            "10 qubits and 200 diagram vertices, and fails beyond that."
        ),
    )
    ap.add_argument(
        "--verify-zx",
        dest="verify_zx",
        action="store_true",
        help=(
            "After routing, check that the schedule implements the circuit: rebuild a ZX "
            "diagram from the schedule and compare it with the QASM circuit and the saved "
            "model, and check the lattice geometry. Prints a summary and writes the full "
            "report to zx_verify/<stem>.json beside the IR. Does not change the route or "
            "the exit status; "
            "the same check is available standalone as shelob-verify."
        ),
    )
    ap.add_argument(
        "--verify-zx-verbose",
        dest="verify_zx_verbose",
        action="store_true",
        help=(
            "With --verify-zx, print the full verification report instead of the short "
            "summary. The saved JSON report is complete either way."
        ),
    )
    ap.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Verbose routing output: print every timestep and chip snapshot, and full "
            "lists of unrouted operations instead of truncated summaries."
        ),
    )
    ap.add_argument(
        "--save-zx",
        nargs="?",
        const="",
        default=None,
        metavar="DIR",
        help=(
            "Save two ZX diagram images into DIR: <stem>_walk_input.png, the reduced "
            "diagram, and <stem>.png, the compiled diagram drawn by layer. Default DIR: "
            "<--ir-dir>/png/ when --ir-dir is given, else translation/IR/Layered_ZX/ "
            "inside the package. A bare --track-png writes into the same DIR. Write "
            "--save-zx=DIR, or put the option after the qasm path, so the path is not "
            "read as DIR."
        ),
    )
    ap.add_argument(
        "--log",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Append one statistics line per routed circuit to the log file PATH. "
            "Failures are written to a companion _failed log beside it (run.log -> "
            "run_failed.log) and the rest of a directory batch continues."
        ),
    )
    ap.add_argument(
        "--detailed-log",
        action="store_true",
        help=(
            "Requires --log. Add extra fields to each log line: chip size, used "
            "bounding box, empty-chip fraction per timestep, how many spiders were "
            "split across timesteps, and IR layers versus routing timesteps. Does not "
            "affect routing."
        ),
    )
    ap.add_argument(
        "--skip-logged",
        action="store_true",
        help=(
            "Requires --log. Resume an interrupted batch: skip every input already "
            "recorded in the log or its _failed log (failures and timeouts count as "
            "recorded) and append the rest."
        ),
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Wall-clock limit per circuit, in seconds. Each input runs in its own "
            "subprocess, which is killed when the limit expires; the timeout is "
            "recorded in the _failed log (with --log) and the batch continues."
        ),
    )
    ap.add_argument(
        "--zx-simp",
        choices=ZX_SIMP_CHOICES,
        default=DEFAULT_ZX_SIMP,
        help=(
            "pyzx simplification applied to the circuit's ZX diagram before layering, "
            "weakest first. 'teleport' (default): phase teleportation, which minimises "
            "non-Clifford phases while keeping the circuit's structure. 'full': pyzx "
            "full_reduce. 'weak': teleport followed by fusion limited to --fuse-cap "
            "layers. 'none', 'basic', 'interior-clifford', 'clifford': the raw circuit or "
            "the corresponding pyzx pass. Every choice except 'full' and 'teleport' "
            "requires --no-verify."
        ),
    )
    ap.add_argument(
        "--split-phases",
        choices=SPLIT_PHASES_CHOICES,
        default=DEFAULT_SPLIT_PHASES,
        help=(
            "Which phased multi-leg spiders the layering's pass 1 pulls onto their own "
            "one-leg phase node. 'contact' (default): only those with a "
            "cross-wire contact or phase-gadget-hub involvement; a phased spider with only "
            "same-wire neighbours stays as its own phase op, which saves the extra layer "
            "a leaf costs its patch life (measured -28.9%% IR layers / -16.2%% timesteps "
            "on the 25 smallest mqt circuits). 'all': every phased multi-leg spider."
        ),
    )
    ap.add_argument(
        "--cut-lives",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=DEFAULT_CUT_LIVES,
        help=(
            "Layer merging (on by default; 'off' disables it): top down, layer P+1 is merged into P when every endpoint "
            "of its CZs can be present in P, cutting a life move so its successor starts "
            "on a temporary patch born on a free cell; the patch rejoins its home line "
            "later. The --cut-* and --birth-* flags tune it."
        ),
    )
    ap.add_argument(
        "--cut-max-cuts",
        type=int,
        default=run_settings.DEFAULT_CUT_MAX_CUTS,
        metavar="N",
        help=(
            "--cut-lives: refuse a layer merge that needs more than N cuts (temporary "
            f"patches); 0 = no cap (default {run_settings.DEFAULT_CUT_MAX_CUTS})."
        ),
    )
    ap.add_argument(
        "--cut-rejoin-wait",
        type=int,
        default=run_settings.DEFAULT_CUT_REJOIN_WAIT,
        metavar="K",
        help=(
            "--cut-lives: a temporary patch rejoins home by riding a joint measurement "
            "within K layers of its home cell freeing, else by a standalone merge "
            f"(default {run_settings.DEFAULT_CUT_REJOIN_WAIT})."
        ),
    )
    ap.add_argument(
        "--cut-max-degree",
        type=int,
        default=0,
        metavar="N",
        help="--cut-lives: a cut's newborn may take at most N CZs in the merged layer; 0 = no cap (default).",
    )
    ap.add_argument(
        "--cut-max-temporaries",
        type=int,
        default=None,
        metavar="N",
        help=(
            "--cut-lives: at most N temporary patches alive at once; past it the merge "
            "adding most to the peak is dropped (default: no cap)."
        ),
    )
    ap.add_argument(
        "--cut-max-life",
        type=int,
        default=None,
        metavar="L",
        help="--cut-lives: drop a merge whose temporary patch lives more than L layers (default: no cap).",
    )
    ap.add_argument(
        "--birth-min-distance",
        type=int,
        default=run_settings.DEFAULT_BIRTH_MIN_DISTANCE,
        metavar="D",
        help=(
            "--cut-lives: a temporary patch is born at least D cells (Manhattan) from "
            f"its home and its op's other patches (default {run_settings.DEFAULT_BIRTH_MIN_DISTANCE})."
        ),
    )
    ap.add_argument(
        "--birth-free-room",
        choices=("on", "off"),
        default="on",
        help="--cut-lives: prefer birth cells with free neighbours in the previous slice (default on).",
    )
    ap.add_argument(
        "--birth-orient",
        choices=("on", "off"),
        default="on",
        help="--cut-lives: choose a newborn patch's orientation by trial growth of its first op (default on).",
    )
    ap.add_argument(
        "--max-timesteps",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Maximum number of routing timesteps before the route is abandoned as a "
            "failure (default 10000). Raise it for circuits that fail with "
            "'routing exceeded max_timesteps'."
        ),
    )
    ap.add_argument(
        "--split-stars",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=DEFAULT_SPLIT_STARS,
        help=(
            "Routing (on by default; 'off' disables it): route a joint measurement with two legs besides its "
            "hub as two regions (hub + one leg each), from different faces of the hub "
            "patch in the same timestep. Kept only when both complete in that timestep, "
            "each through a one-step (kinked or rejoin) leg; otherwise the measurement "
            "routes as one region. A legal spider fission: every part keeps the hub."
        ),
    )
    ap.add_argument(
        "--kinked-legs",
        "--kinked_legs",
        dest="kinked_legs",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=DEFAULT_KINKED_LEGS,
        help=(
            "Routing (on by default; 'off' disables it): realise ONE cross-class leg per joint measurement in a single "
            "timestep, by extending its corridor into 2-3 cells that were free in the "
            "previous timestep (a kink that changes the pipe's boundary type), instead of "
            "the two-step horsman leg. Falls back to two-step when no such cells exist. A "
            "kinked leg leaves no settling cap. The kink cells are tagged and prepared in "
            "the previous timestep; the physical verifier does not model them yet."
        ),
    )
    ap.add_argument(
        "--weak-reduce",
        dest="zx_simp",
        action="store_const",
        const="weak",
        help="Same as --zx-simp weak.",
    )
    ap.add_argument(
        "--track-pauli-phases",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=None,
        help=(
            "Move every pi phase into the classical Pauli frame instead of routing it as a "
            "phase measurement (recorded under the IR's pauli_frame). Default 'on' (off by "
            "itself under --tensor_proof, which cannot pass with the pi phases outside the "
            "diagram); 'off' routes the pi phases."
        ),
    )
    ap.add_argument(
        "--drop-idle-layers",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=DEFAULT_DROP_IDLE_LAYERS,
        help=(
            "After the walk layering, delete every layer whose nodes are all identity "
            "spiders (pyzx's boundary spacers and the walk's idle copies), so the router "
            "spends no timestep on a layer that does nothing (recorded under the IR's "
            "layering.idle_layers). On by default; 'off' keeps those layers."
        ),
    )
    ap.add_argument(
        "--remove-identity-spiders",
        nargs="?",
        const="all",
        choices=("all", "chain", "off"),
        default=None,
        help=(
            "After the reduction, delete interior degree-2 phase-0 spiders and fuse "
            "their neighbours (exact id_simp). 'chain' removes only those with a "
            "degree-2 neighbour, so no spider's degree grows. Default 'all' (off by "
            "itself under --zx-simp weak, whose fusion cap forbids it); 'off' disables it."
        ),
    )
    ap.add_argument(
        "--fuse-cap",
        type=float,
        default=None,
        metavar="LAYERS",
        help=(
            "Only with --zx-simp weak: the largest span, in circuit layers, that a "
            "spider fusion may create (default 10)."
        ),
    )
    ap.add_argument(
        "--interaction-placement",
        action="store_true",
        help=(
            "Assign qubits to patch positions so that frequently interacting qubits "
            "sit close together, instead of in IR track order. Uses the same cells, "
            "so the chip size is unchanged."
        ),
    )
    ap.add_argument(
        "--interaction-placement-seed",
        choices=list(INTERACTION_SEEDS),
        default=DEFAULT_INTERACTION_SEED,
        help=(
            "Only with --interaction-placement: which cell the placement grows from. 'first' "
            "(default): the top-left patch cell. 'centre': the patch cell nearest the "
            "centre of the lattice."
        ),
    )
    ap.add_argument(
        "--group-cross-legs",
        nargs="?",
        const="on",
        choices=("on", "off"),
        default=None,
        help=(
            "Route a spider's cross-basis legs (those without a Hadamard) together: "
            "they share one ancilla cell and are joined to all their target patches by "
            "a single merge, instead of one cell and one corridor per leg. Needs "
            "--concluding-merge-plan on or strict. Default on (off by itself under "
            "--concluding-merge-plan off); 'off' disables it."
        ),
    )
    ap.add_argument(
        "--concluding-merge-plan",
        "--far-merge-plan",  # deprecated alias (renamed)
        dest="concluding_merge_plan",
        choices=CONCLUDING_MERGE_PLAN_MODES,
        default=DEFAULT_CONCLUDING_MERGE_PLAN,
        help=(
            "Each leg is routed in two steps: the spider first merges into an ancilla "
            "cell (the kept cell), and a later 'concluding merge' joins that cell to the target "
            "patch. 'on' (default): plan the concluding merge's corridor when the first step is "
            "committed and reserve it; if the reserved cells are taken, search again. "
            "'strict': fail instead of searching again. 'off': no planning; search for "
            "the corridor in later timesteps. (--far-merge-plan is a deprecated alias.)"
        ),
    )
    ap.add_argument(
        "--op-order",
        choices=OP_ORDER_MODES,
        default=DEFAULT_OP_ORDER,
        help=(
            "Routing: the order each schedule layer's operations start in, and so claim "
            f"corridor cells. Default {DEFAULT_OP_ORDER!r}: as the depth IR lists them. "
            "'centre': operations whose hub patch is nearest the centre of the patch "
            "lattice first. Two operations on the same patch always keep their IR order."
        ),
    )
    ap.add_argument(
        "--route_layering",
        choices=ROUTE_LAYERING_MODES,
        default=DEFAULT_ROUTE_LAYERING,
        help=(
            "When a schedule layer counts as done with respect to its legs' concluding merges "
            f"(the second step above), i.e. when the next layer may start. Default "
            f"{DEFAULT_ROUTE_LAYERING!r}. 'overlap': once every concluding merge has landed "
            "or lands this timestep; the next layer may share that timestep but never "
            "precede it, so a magic-state injection can share the timestep that "
            "measures the outcome its sign depends on but never precede it (the "
            "schedule verifier reports PASS/same-step when that injection's phase record "
            "names the bit in fixup_reads, so its fix-up reads it). "
            "'relaxed': at its hub merges; concluding merges "
            "may still be pending, so an injection can also precede that timestep "
            "(same-step / early; about 1%% fewer timesteps). 'strict': once every "
            "concluding merge has landed; the next layer starts the timestep after (PASS; about "
            "+28%% timesteps on the mqt adders)."
        ),
    )
    ap.add_argument(
        "--pauli-flow",
        nargs="?",
        const="focused",
        choices=("off", "focused", "nonfocused"),
        default=DEFAULT_PAULI_FLOW,
        help=(
            "Order the non-Clifford phase measurements (magic-state injections) by the "
            "ZX diagram's Pauli flow, so that a measurement whose angle depends on "
            "another's outcome is scheduled strictly later. 'focused' (DEFAULT): "
            "order against the focused flow. 'off': no ordering -- the "
            "comparison arm. A bare "
            "--pauli-flow also means 'focused'; 'nonfocused' selects the "
            "other flow variant. The variant is recorded in the IR. --verify-zx checks "
            "the schedule against the focused flow whether or not this is on. The "
            "computed circuit is the same either way."
        ),
    )
    ap.add_argument(
        "--concluding-max-wait",
        type=int,
        default=DEFAULT_CONCLUDING_MAX_WAIT,
        metavar="N",
        help=(
            "How many stalled rounds a leg's concluding merge (see --concluding-merge-plan) may wait "
            "for a free corridor from its kept cell to its target before the route "
            "fails. A round is stalled when nothing else is routed either. "
            "Default: %(default)s."
        ),
    )
    ap.add_argument(
        "--ir-dir",
        "--out-root",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Directory for this run's outputs: the layered IR JSON, plus the raw schedule "
            "under <PATH>/spiders_schedule/ (`shelob to_standard PATH` then writes the "
            "standard schedule under <PATH>/spiders_standard_schedule/). "
            "Default: the shared output directories. Use a separate directory for each "
            "concurrent run, since outputs are named <stem>.json and would overwrite "
            "each other. Pass the same directory to shelob-view --ir-dir."
        ),
    )
    ap.add_argument("--_no-timeout-wrap", action="store_true", help=argparse.SUPPRESS)
    return ap


def resolve_defaults(args: argparse.Namespace) -> None:
    """Fill the defaults that depend on another flag, after :func:`validate_args` has
    refused the explicit conflicts: --remove-identity-spiders and --group-cross-legs
    default on, and step aside under --zx-simp weak / --concluding-merge-plan off; so does
    --track-pauli-phases under --tensor_proof."""
    if args.track_pauli_phases is None:
        args.track_pauli_phases = "off" if args.tensor_proof else DEFAULT_TRACK_PAULI_PHASES
    if args.remove_identity_spiders is None:
        args.remove_identity_spiders = "off" if args.zx_simp == "weak" else DEFAULT_REMOVE_IDENTITY_SPIDERS
    if args.group_cross_legs is None:
        args.group_cross_legs = "off" if args.concluding_merge_plan == "off" else DEFAULT_GROUP_CROSS_LEGS


def validate_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse flag combinations the compiler cannot honour (``ap.error`` exits).

    Separate from :func:`main` so a sweep can refuse a bad arm before running it.
    """
    # Inert flags are refused: accepting one would log a flag that did nothing.
    if args.interaction_placement_seed != DEFAULT_INTERACTION_SEED and not args.interaction_placement:
        ap.error(
            f"--interaction-placement-seed {args.interaction_placement_seed} seeds the "
            f"--interaction-placement permutation and does nothing without it"
        )

    if args.cut_lives == "off":
        for attr, flag, default in _BEHAVIOUR_VALUE_FLAGS:
            if (attr.startswith(("cut_", "birth_")) and attr != "cut_lives" and getattr(args, attr) != default):
                ap.error(f"{flag} tunes --cut-lives and does nothing with --cut-lives off")
    elif args.op_order == "centre":
        ap.error("--op-order centre cannot order the temporary patches of --cut-lives (they have "
                 "no home cell) and fails at routing; pass --cut-lives off with it")

    if args.skip_logged and args.log is None:
        ap.error(
            "--skip-logged skips inputs already recorded in the batch log and "
            "requires --log"
        )
    if args.detailed_log and args.log is None:
        ap.error("--detailed-log extends the --log stats line and requires --log")

    # --group-cross-legs: a group is served only by a tree planned at its commit.
    if args.group_cross_legs == "on" and args.concluding_merge_plan == "off":
        ap.error("--group-cross-legs plans one tree per group, so it needs --concluding-merge-plan on or strict")
    if args.fuse_cap is not None and args.zx_simp != "weak":
        ap.error(
            f"--fuse-cap is the fusion cap of --zx-simp weak and does nothing with "
            f"--zx-simp {args.zx_simp}; pass --zx-simp weak (or --weak-reduce), or drop it"
        )
    if args.track_pauli_phases == "on" and args.tensor_proof:
        ap.error("--track-pauli-phases on leaves the pi phases to the Pauli frame, so --tensor_proof "
                 "cannot pass; drop --track-pauli-phases (it steps aside under --tensor_proof) "
                 "or pass --track-pauli-phases off")
    if args.remove_identity_spiders not in (None, "off") and args.zx_simp == "weak":
        ap.error("--remove-identity-spiders needs the fusions --zx-simp weak's cap forbids")

    # Flow ordering is applied in walk_layering._list_schedule; under `full` the
    # phases stay in gadget form, which it cannot schedule.
    if args.zx_simp == "full" and args.pauli_flow != "off":
        ap.error(
            f"--zx-simp full is a comparison arm without flow ordering (its phases stay in "
            f"gadget form, which the ordered walk cannot schedule), but --pauli-flow is "
            f"{args.pauli_flow}. Flow ordering is the DEFAULT, so this "
            f"fires even when you did not pass --pauli-flow: add --pauli-flow off to run "
            f"the full arm, or pick another --zx-simp"
        )


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    # `shelob compare_logs ...` is a subcommand, not a QASM path.  Imported lazily
    # so a compile run never pays the matplotlib import.
    if argv and argv[0] == "compare_logs":
        from shelob.helpers.compare_logs import main as compare_logs_main

        return compare_logs_main(argv[1:])
    if argv and argv[0] == "to_standard":
        from shelob.translation.raw_to_standard import main as to_standard_main

        return to_standard_main(argv[1:])
    ap = build_parser()
    args = ap.parse_args(argv)
    install_run_settings(args)
    validate_args(ap, args)
    resolve_defaults(args)

    input_root = args.qasm.expanduser().resolve()
    try:
        qasm_inputs = _collect_input_paths(input_root)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    log_path = args.log.expanduser().resolve() if args.log is not None else None
    # A log must say which flags and which code produced it, or it cannot be
    # compared to another log; a mid-batch code change is marked per input below.
    run_flags = " ".join(_active_flag_tokens(args))
    fingerprint = code_fingerprint()
    if args.skip_logged:
        # Filter before the run header, so a resume with nothing left appends no
        # header.  Matches on the display name, the field log lines carry.
        done = _logged_display_names(log_path)
        remaining = [q for q in qasm_inputs if q.name not in done]
        skipped = len(qasm_inputs) - len(remaining)
        if skipped:
            print(
                f"--skip-logged: {skipped} of {len(qasm_inputs)} input(s) "
                f"already recorded in {log_path} (or its _failed twin)"
            )
        if not remaining:
            print("--skip-logged: every input already has a result; nothing to run")
            return 0
        qasm_inputs = remaining
    if log_path is not None and not args._no_timeout_wrap:
        append_run_header(
            log_path, flags=run_flags, input_path=input_root, fingerprint=fingerprint
        )
    failures = 0
    use_timeout_wrapper = args.timeout is not None and not args._no_timeout_wrap
    for qasm_path in qasm_inputs:
        if log_path is not None and not args._no_timeout_wrap:
            current = code_fingerprint()
            if current != fingerprint:
                append_code_changed_marker(log_path, fingerprint, current)
                fingerprint = current
        display = qasm_path.name  # log lines show the full filename (CNOT.qasm)
        if len(qasm_inputs) > 1:
            print(f"=== {qasm_path.name} ===")
        if use_timeout_wrapper:
            # Per-circuit wall clock: a killable child re-enters main() with
            # --_no-timeout-wrap and writes its own log line.
            cmd = timeout_child_argv(args, qasm_path, log_path)
            failed_twin_before = _failed_log_path(log_path) if log_path is not None else None
            failed_size_before = (
                failed_twin_before.stat().st_size
                if failed_twin_before is not None and failed_twin_before.exists()
                else 0
            )
            try:
                # Kills the whole process group, so grandchildren cannot outlive
                # the timeout (helpers/killable_child.py).
                returncode = run_killable_child(cmd, args.timeout)
            except subprocess.TimeoutExpired:
                failures += 1
                print(f"error: timeout after {args.timeout:g}s for {qasm_path.name}", file=sys.stderr)
                _log_failed_input(log_path, display, f"timeout after {args.timeout:g}s", qasm_path=qasm_path)
                continue
            if returncode != 0:
                failures += 1
                # A hard death (SIGKILL/OOM, import error, argparse exit) never
                # reaches the child's own logging.  If the `_failed` twin did not
                # grow, the parent logs it.  Signals arrive as a negative returncode.
                failed_twin = _failed_log_path(log_path) if log_path is not None else None
                grew = (
                    failed_twin is not None
                    and failed_twin.exists()
                    and failed_twin.stat().st_size > failed_size_before
                )
                if log_path is not None and not grew:
                    rc = returncode
                    how = (
                        f"killed by signal {-rc}" if rc < 0
                        else f"child exited {rc} without logging"
                    )
                    _log_failed_input(log_path, display, how, qasm_path=qasm_path)
            continue
        zx_png_path = walk_input_png_path = None
        png_dir = _png_dir(args)
        if args.save_zx is not None:
            zx_png_path = png_dir / f"{qasm_path.stem}.png"
            walk_input_png_path = png_dir / f"{qasm_path.stem}_walk_input.png"
        track_png_path = None
        if args.track_png is not None:
            track_png_path = (
                Path(args.track_png).expanduser().resolve()
                if args.track_png
                else png_dir / f"{qasm_path.stem}_trackgrid.png"
            )
        try:
            depth_path = run_depth_pipeline(
                qasm_path,
                verify=not args.no_verify,
                tensor_proof=args.tensor_proof,
                zx_png_path=zx_png_path,
                walk_input_png_path=walk_input_png_path,
                track_png_path=track_png_path,
                out_dir=args.ir_dir.expanduser().resolve() if args.ir_dir else None,
                fuse_cap=args.fuse_cap,
                remove_identity_spiders=args.remove_identity_spiders,
                track_pauli_phases=args.track_pauli_phases == "on",
                drop_idle_layers=args.drop_idle_layers == "on",
                zx_simp=args.zx_simp,
                pauli_flow=args.pauli_flow,
                split_phases=args.split_phases,
                cut_lives=args.cut_lives == "on",
            )
        except Exception as exc:
            # Log first: a --timeout child is a single input and re-raises, so its
            # failed-log line must be written before that.  Then re-raise or continue.
            traceback.print_exc(file=sys.stderr)
            tb = traceback.extract_tb(exc.__traceback__)
            frame = f"{tb[-1].filename.rsplit('/', 1)[-1]}:{tb[-1].lineno}" if tb else "?"
            _log_failed_input(log_path, display, f"depth pipeline failed: {type(exc).__name__}: {exc} @ {frame}", qasm_path=qasm_path)
            if len(qasm_inputs) == 1:
                raise
            failures += 1
            continue
        print(f"wrote {depth_path}")
        if walk_input_png_path is not None:
            print(f"wrote {walk_input_png_path}")
        if zx_png_path is not None:
            print(f"wrote {zx_png_path}")
        if track_png_path is not None:
            print(f"wrote {track_png_path}")
        if not args.no_route:
            try:
                sched_path, routed_ok = route_depth_and_save_schedules(
                    depth_path,
                    qasm_path,
                    debug=args.debug,
                    log_path=log_path,
                    detailed_log=args.detailed_log,
                    display_name=display,
                    run_flags=run_flags,
                    concluding_max_wait=args.concluding_max_wait,
                    concluding_merge_plan=args.concluding_merge_plan,
                    group_cross_legs=args.group_cross_legs == "on",
                    route_layering=args.route_layering,
                    kinked_legs=args.kinked_legs == "on",
                    op_order=args.op_order,
                    split_stars=args.split_stars == "on",
                    verify_zx=args.verify_zx,
                    verify_zx_verbose=args.verify_zx_verbose,
                    max_timesteps=args.max_timesteps,
                    interaction_placement=args.interaction_placement,
                    interaction_placement_seed=args.interaction_placement_seed,
                    placement=args.placement,
                    schedule_root=args.ir_dir.expanduser().resolve() if args.ir_dir else None,
                )
            except Exception as exc:
                # Routing raised: log first (the --timeout child depends on it),
                # then re-raise or continue.
                traceback.print_exc(file=sys.stderr)
                tb = traceback.extract_tb(exc.__traceback__)
                frame = f"{tb[-1].filename.rsplit('/', 1)[-1]}:{tb[-1].lineno}" if tb else "?"
                _log_failed_input(log_path, display, f"routing failed: {type(exc).__name__}: {exc} @ {frame}", qasm_path=qasm_path, layered_path=depth_path)
                if len(qasm_inputs) == 1:
                    raise
                failures += 1
                continue
            print(f"wrote {sched_path}")
            if not routed_ok:
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
