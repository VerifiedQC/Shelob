"""Step through a Shelob spider schedule, timestep by timestep, on the chip grid.

Standalone: reads only the JSON artefacts, imports nothing from the compiler, so
it can use an interactive matplotlib backend (the pipeline forces ``Agg``).

    python -m visualize.schedule_viewer example
    python -m visualize.schedule_viewer example --save /tmp/frames
    python -m visualize.schedule_viewer path/to/schedule.json --start 4

Controls (interactive): on-screen Prev/Next/First/Last buttons, or the keys
right/space (next), left (prev), home/end, ``q`` to quit.  Keyboard events only
reach matplotlib while the figure window has focus -- click it once if keys seem
dead; the buttons work regardless.

What is drawn, straight from ``schedules/spiders_schedule/<stem>.json``:

* every **qubit patch** the chip still holds that timestep (``qubit_xy``) --
  idle ones muted, ones taking part in an operation in their spider's colour.
  Patches are labelled with their **IR line label** (``q3`` data, ``a7`` ancilla,
  ``s0`` spine, ``t2`` tip), not the raw chip index, so the picture reads the
  same as the layered IR; the router's own ``q<n>`` indices in the operation
  panel are rewritten to match.  Falls back to ``q<n>`` when the IR is absent;
* every **routed cell** (``cells``): ``"<spider> path"`` is the ancilla corridor,
  ``"concluding <spider>"`` is drawn hatched (it persists one extra timestep);
* one colour per spider, shared across its ``_p1``/``_p2`` partial commits, so a
  multi-timestep merge keeps its identity;
* the **IR layer** each completed operation belongs to, cross-referenced from
  ``translation/IR/Depth_Layered_IR/<stem>.json`` when that file is present;
* the **realized region** of every operation that completed this timestep, drawn
  exactly like a live corridor.  Corridors are released the moment an op commits
  (a partial commit releases its whole region), so without this the snapshot
  cannot show how the legs were joined -- and drawing released and still-marked
  corridors identically keeps them comparable.

The solid dark outline is the GLOBAL bounding box -- the chip footprint reserved
for the whole run (the same region ``spacetime_volume`` multiplies by time), so it
stays put across frames and you can see the true edges.  The faint dashed
rectangle is what that one timestep actually reaches.

A qubit DEALLOCATED during a timestep is still drawn (dashed border, spider
colour) in that frame, because the snapshot is taken after cleanup and its final
operation would otherwise be invisible; from the next frame on it is a grey
ghost.  Short coloured bars on a patch edge are **port ticks**: the face a merge
actually attached to this timestep (row faces = X side, column faces = Z side).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

# One source of truth: the compiler's own directory constants.
from shelob.postprocess.schedule_doc import chip_extent, global_bbox, load_schedule, schedule_dirs
from shelob.shelob_zx.pipeline import DEPTH_LAYERED_DIR, LAYERED_ZX_DIR
from shelob.routing.depth_schedule import parse_depth_schedule
from shelob.translation.joint_meas_parse import parse_reset_raw
from shelob.routing.cell_tags import (
    CONCLUDING,
    INIT_ROLE,
    PATH,
    ROLE_MEAS,
    ROLE_NOOP,
    ROLE_RESET,
    S_PATCH,
    cell_owner,
    parse_cell_key,
    parse_role,
    xy_rc,
)
from shelob.routing.record_names import corridor_owner, partial_root
from shelob.translation.seams import CORRIDOR_KIND, op_name

_SCHEDULE_DIR = schedule_dirs(None)[0]
_DEFAULT_IR_DIR = DEPTH_LAYERED_DIR
#: Where IRs are read from. ``--ir-dir`` repoints this so the viewer can
#: follow a run that isolated its IRs (concurrent A/B arms must, or they
#: overwrite each other -- see controller.main --ir-dir).
_IR_DIR = _DEFAULT_IR_DIR
_ZX_PNG_DIR = LAYERED_ZX_DIR

# Where --step-through-mode looks for the source circuit when it has to
# regenerate: the shipped corpus, the dev fixtures, and the caller's own
# directory. Nothing outside the checkout -- a public clone has no outer
# workspace to reach into.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_QASM_SEARCH_DIRS = (
    _REPO_ROOT / "benchmarks" / "mqt",
    _REPO_ROOT / "tests" / "benchmarks",
    Path.cwd(),
)


_IDLE_FACE = "#b9c0d4"      # a placed but idle qubit patch
_RESET_FACE = "#ffffff"     # a shared track between occupants: no qubit here yet
_EMPTY_FACE = "#f4f4f6"     # unused lattice cell
_GRID_EDGE = "#d5d5dd"


def line_label_by_qubit(stem: str) -> dict[str, str]:
    """``chip qubit index -> IR line label`` (``'22' -> 'a7'``), empty if unknown.

    Re-uses ``depth_schedule.parse_depth_schedule`` rather than recomputing the
    assignment: that IS the function the router used to place these patches, so
    the labels cannot drift from the chip. Data lines map to themselves (chip
    index n == ``q<n>``); ancilla/spine/tip lines are the ones that gain a real
    name.

    Tracks are SHARED (patch reuse), so this map is many-to-one: the label
    returned is the track's FIRST occupant, i.e. what the patch is called before
    any handover. Use :func:`line_labels_by_timestep` to follow the reuse.
    """
    ir_path = _IR_DIR / f"{stem}.json"
    if not ir_path.is_file():
        return {}
    try:
        _, info = parse_depth_schedule(ir_path)
    except Exception as exc:
        # The viewer is a debug tool -- a broken IR is exactly when you want to
        # look at the schedule -- so fall back to raw indices, but say so.
        print(f"viewer: cannot label qubits from {ir_path.name} ({type(exc).__name__}: "
              f"{exc}); falling back to raw chip indices", file=sys.stderr)
        return {}
    first_layer = _first_layer_by_line(ir_path)
    labels: dict[str, str] = {}
    for label, qubit in info.line_to_qubit.items():
        key = str(qubit)
        held = labels.get(key)
        if held is None or first_layer.get(label, 0) < first_layer.get(held, 0):
            labels[key] = label
    return labels


def _first_layer_by_line(ir_path: Path) -> dict[str, int]:
    """``line -> earliest layer it carries an operation``, for ordering occupants."""
    doc = json.loads(ir_path.read_text(encoding="utf-8"))
    layer_of = {
        op.split(":")[0]: int(entry["layer"])
        for entry in doc.get("layers", [])
        for op in entry.get("operations", [])
    }
    first: dict[str, int] = {}
    for name, legs in doc.get("operation_legs", {}).items():
        layer = layer_of.get(name)
        if layer is None or name.startswith("reset_"):
            continue  # a reset claims the patch, it is not the wire being live
        for leg in legs:
            line = leg["line"]
            if line not in first or layer < first[line]:
                first[line] = layer
    return first


def line_labels_by_timestep(stem: str, doc: dict) -> list[dict[str, str]]:
    """One ``chip qubit -> line label`` map per timestep, following patch reuse.

    A shared track does not have one name for the whole run: it belongs to its
    first occupant, then to each successive one from the timestep that occupant's
    ``reset`` lands. Labelling every frame from a single static map would put the
    wrong name on the patch for half the schedule.
    """
    base = line_label_by_qubit(stem)
    steps = doc.get("timesteps", [])
    per_step: list[dict[str, str]] = []
    current = dict(base)
    for step in steps:
        for op in step.get("operations", []):
            if op.get("name") != "reset":
                continue
            handover = parse_reset_raw(str(op.get("raw", "")))
            qubits = op.get("qubits") or ()
            if handover is not None and qubits:
                current[str(qubits[0])] = handover[1]
        per_step.append(dict(current))
    return per_step


def qubit_label(qid, alias: dict[str, str]) -> str:
    """The IR line label for a chip qubit, or ``q<n>`` when there is none."""
    return alias.get(str(qid), f"q{qid}")


def relabel_chip_qubits(text: str, alias: dict[str, str]) -> str:
    """Rewrite ``q<n>`` chip indices in a router string to their IR line labels.

    A data line's label IS ``q<n>`` with the same n, so those are left alone and
    only genuine ancilla/spine patches change (``meas_X[q13]`` -> ``meas_X[a0]``).
    """
    if not alias:
        return text
    return re.sub(
        r"\bq(\d+)\b",
        lambda m: alias.get(m.group(1), m.group(0)),
        text,
    )


def find_qasm(stem: str) -> Path | None:
    """The source circuit for ``stem``, searched across the benchmark sets."""
    for directory in _QASM_SEARCH_DIRS:
        candidate = directory / f"{stem}.qasm"
        if candidate.is_file():
            return candidate
    return None


def artifact_paths(stem: str) -> tuple[Path, Path, Path]:
    """The three things step-through mode shows: schedule, IR, ZX PNG."""
    return (
        _SCHEDULE_DIR / f"{stem}.json",
        _IR_DIR / f"{stem}.json",
        _ZX_PNG_DIR / f"{stem}.png",
    )


def provenance_mismatch(stem: str, qasm: Path | None) -> str | None:
    """``None`` when all three artifacts exist and came from ONE pipeline run.

    Timestamps alone would not prove that -- two runs seconds apart both look
    "recent" -- so the real gate is a CONTENT cross-check: every operation the
    schedule executed must exist in the IR that supposedly produced it (modulo
    the router's ``_pN`` partial-commit suffix and the concluding-merge ``concluding_merge``
    record ``<owner>_c<q>``, both routing-time artefacts that never appear in the
    IR -- the latter is read back to its owner). A schedule routed from a stale IR names
    operations the current IR does not have.
    """
    sched_path, ir_path, zx_png_path = artifact_paths(stem)
    missing = [p.name for p in (sched_path, ir_path, zx_png_path) if not p.is_file()]
    if missing:
        return f"missing artifact(s): {', '.join(missing)}"

    if qasm is not None:
        qasm_mtime = qasm.stat().st_mtime
        stale = [
            p.name for p in (sched_path, ir_path, zx_png_path)
            if p.stat().st_mtime < qasm_mtime
        ]
        if stale:
            return f"older than {qasm.name}: {', '.join(stale)}"

    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    scheduled = {
        partial_root(corridor_owner(name)[0] if op.get("kind") == CORRIDOR_KIND else name)
        for step in sched.get("timesteps", [])
        for op in step.get("operations", [])
        for name in op.get("ancillas", [])
    }
    known = set(ir.get("operation_legs", {}))
    orphans = sorted(scheduled - known)
    if orphans:
        return (
            f"schedule references {len(orphans)} operation(s) absent from the IR "
            f"(e.g. {', '.join(orphans[:4])}) -- different runs"
        )
    return None


def regenerate_artifacts(qasm: Path) -> None:
    """Re-run the depth pipeline so schedule + IR + ZX PNG are one run's output."""
    cmd = [sys.executable, "-m", "shelob.controller.main", str(qasm), "--save-zx"]
    print(f"step-through: regenerating from {qasm.name} ...")
    print(f"  $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        tail = [l for l in proc.stderr.splitlines() if l.strip()][-6:]
        raise SystemExit(
            f"error: regenerating {qasm.name} failed (exit {proc.returncode}):\n  "
            + "\n  ".join(tail)
        )
    for line in proc.stdout.splitlines():
        if line.startswith("wrote "):
            print(f"  {line}")


def open_externally(path: Path, label: str) -> None:
    """Hand a file to the OS viewer; never fatal -- print the path if it fails."""
    opener = {"darwin": ["open"], "win32": ["cmd", "/c", "start", ""]}.get(
        sys.platform, ["xdg-open"]
    )
    try:
        subprocess.Popen(
            [*opener, str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"  opened {label}: {path}")
    except Exception as exc:  # no system opener (headless/CI) -- still useful
        print(f"  could not open {label} ({exc!r}); it is at {path}", file=sys.stderr)


def ensure_step_through_artifacts(stem: str, *, force: bool = False) -> tuple[Path, Path]:
    """Guarantee schedule + IR + ZX PNG are consistent, regenerating if not.

    Returns the ``(ir_path, zx_png_path)`` to open alongside the stepper.
    """
    qasm = find_qasm(stem)
    reason = "forced by --force-regen" if force else provenance_mismatch(stem, qasm)
    if reason is not None:
        print(f"step-through: {reason}")
        if qasm is None:
            searched = "\n  ".join(str(d) for d in _QASM_SEARCH_DIRS)
            raise SystemExit(
                f"error: cannot regenerate -- no {stem}.qasm found in:\n  {searched}\n"
                f"       Pass an explicit schedule JSON path, or run\n"
                f"       'shelob <path>/{stem}.qasm --save-zx' first."
            )
        regenerate_artifacts(qasm)
        still = provenance_mismatch(stem, qasm)
        if still is not None:
            raise SystemExit(f"error: artifacts still inconsistent after regeneration: {still}")
    else:
        print(f"step-through: schedule, IR and ZX PNG for {stem} are from one run")
    _, ir_path, zx_png_path = artifact_paths(stem)
    return ir_path, zx_png_path


def load_layer_of_op(stem: str) -> dict[str, int]:
    """``operation name -> IR layer`` (empty when the IR file is absent)."""
    ir_path = _IR_DIR / f"{stem}.json"
    if not ir_path.is_file():
        return {}
    doc = json.loads(ir_path.read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    for layer in doc.get("layers", []):
        for op in layer.get("operations", []):
            out[op.split(":")[0]] = int(layer["layer"])
    return out


def spider_colors(doc: dict) -> dict[str, tuple]:
    """A stable colour per spider, ordered by first appearance."""
    seen: list[str] = []
    for step in doc["timesteps"]:
        for value in step.get("cells", {}).values():
            tagged = cell_owner(value)
            if tagged is not None and tagged[0] in _DRAWN_CELL_KINDS:
                name = partial_root(tagged[1])
                if name not in seen:
                    seen.append(name)
        for role in step.get("qubits", {}).values():
            parsed = parse_role(str(role))
            if parsed is not None and parsed.kind == ROLE_MEAS:
                name = partial_root(parsed.name)
                if name not in seen:
                    seen.append(name)
        for op in step.get("operations", []):
            if op.get("ancillas"):
                name = partial_root(op_name(op))
                if name not in seen:
                    seen.append(name)
    palette = list(matplotlib.colormaps["tab20"].colors) + list(
        matplotlib.colormaps["tab20b"].colors
    )
    return {name: palette[i % len(palette)] for i, name in enumerate(seen)}


def qubit_home_positions(doc: dict) -> dict[str, tuple[int, int]]:
    """``qubit id -> (row, col)`` from the first timestep that shows it.

    A qubit disappears from ``qubit_xy`` when the router DEALLOCATES its patch
    (its wire ended and nothing references it again).  Keeping the home position
    lets the viewer draw the freed patch as a ghost instead of a hole, so the
    chip stays legible and deallocation is visible as it happens.
    """
    home: dict[str, tuple[int, int]] = {}
    for step in doc["timesteps"]:
        for qid, xy in step.get("qubit_xy", {}).items():
            home.setdefault(qid, xy_rc(xy))
    return home


def participants(step: dict) -> dict[int, list[str]]:
    """``qubit id -> [spider, ...]`` for every op that COMPLETED this timestep.

    Taken from ``operations[].qubits`` rather than the per-timestep ``qubits``
    role map, which holds only one spider per qubit and is written after
    cleanup.  This is what makes two things visible: a qubit that took part in
    several joint measurements in one layer (the star-cover case), and a qubit
    whose patch was DEALLOCATED during this very timestep -- the snapshot is
    taken after cleanup, so its final operation would otherwise be invisible.
    """
    out: dict[int, list[str]] = {}
    for op in step.get("operations", []):
        if not op.get("ancillas"):
            continue
        name = partial_root(op_name(op))
        for q in op.get("qubits", []):
            out.setdefault(int(q), []).append(name)
    return out


def merge_port_faces(step: dict, home: dict) -> list[tuple[int, int, int, int, str]]:
    """``(row, col, drow, dcol, spider)`` -- the face each leg actually merged through.

    Uses the router's own ``leg_merge_ports`` (recorded on the operation), NOT
    adjacency: a corridor that merely passes a patch touches faces that are not
    ports, so inferring them from the region over-reports.  Row faces are the X
    side, column faces the Z side.
    """
    ticks: list[tuple[int, int, int, int, str]] = []
    for op in step.get("operations", []):
        if not op.get("ancillas"):
            continue
        spider = partial_root(op_name(op))
        for qubit, pr, pc in op.get("ports", []):
            rc = home.get(str(int(qubit)))
            if rc is None:
                continue
            qr, qc = rc
            dr, dc = int(pr) - qr, int(pc) - qc
            if abs(dr) + abs(dc) != 1:
                continue  # not an orthogonal face: nothing sensible to draw
            ticks.append((qr, qc, dr, dc, spider))
    return ticks


def realized_regions(step: dict) -> dict[tuple[int, int], str]:
    """``(row, col) -> spider`` for the cells each completed op ACTUALLY used.

    A corridor is released the moment its op commits (a partial commit releases
    its whole region), so the end-of-timestep ``cells`` map does not show how the
    legs were joined.  The router now records the realizing cells on the
    operation itself, which is what this reads.
    """
    out: dict[tuple[int, int], str] = {}
    for op in step.get("operations", []):
        if not op.get("ancillas"):
            continue
        name = partial_root(op_name(op))
        for rc in op.get("region", []):
            out[(int(rc[0]), int(rc[1]))] = name
    return out


#: the ``cells`` tags the 2D viewer draws: caps, S patches and corridors (a
#: phase-edge reservation and a hub no-op block are not drawn)
_DRAWN_CELL_KINDS = frozenset({CONCLUDING, S_PATCH, PATH})


def cells_for_timestep(step: dict) -> dict[tuple[int, int], tuple[str, bool, bool]]:
    """``(row, col) -> (spider, is_concluding, is_s_patch)`` for routed cells."""
    out: dict[tuple[int, int], tuple[str, bool, bool]] = {}
    for key, value in step.get("cells", {}).items():
        r, c = parse_cell_key(key)
        tagged = cell_owner(value)
        if tagged is None or tagged[0] not in _DRAWN_CELL_KINDS:
            continue
        kind, name = tagged
        # an S patch is a pi/2 rotation's single blocking ancilla cell
        out[(r, c)] = (partial_root(name), kind == CONCLUDING, kind == S_PATCH)
    return out


def draw_timestep(ax, doc, index, colors, layer_of_op, stem, home, chip=None, bbox=None,
                  alias: dict[str, str] | None = None) -> None:
    import matplotlib.patches as patches

    alias = alias or {}
    step = doc["timesteps"][index]
    rows, cols = chip if chip is not None else chip_extent(doc)
    ax.clear()

    # empty lattice
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                patches.Rectangle((c, r), 1, 1, facecolor=_EMPTY_FACE,
                                  edgecolor=_GRID_EDGE, linewidth=0.5)
            )

    # Realized regions, drawn EXACTLY like live corridors. A partial commit
    # releases its whole corridor at commit time, so those cells are gone from
    # the snapshot's ``cells`` map while a fully-completed spider's are still
    # marked -- an artefact of when the snapshot is taken, not a different kind
    # of route. Rendering them identically keeps like-for-like comparison; the
    # header still reports the live/realized split.
    for (r, c), name in realized_regions(step).items():
        ax.add_patch(
            patches.Rectangle(
                (c, r), 1, 1, facecolor=colors.get(name, "#888888"),
                edgecolor="black", linewidth=0.7, alpha=0.95,
            )
        )

    routed = cells_for_timestep(step)
    for (r, c), (name, concluding, s_patch) in routed.items():
        colour = colors.get(name, "#888888")
        ax.add_patch(
            patches.Rectangle(
                (c, r), 1, 1, facecolor=colour, edgecolor="black", linewidth=0.7,
                alpha=0.45 if concluding else 0.95,
                hatch="///" if concluding else None,
            )
        )
        if s_patch:  # labelled like noop/init so the pi/2 cell reads at a glance
            ax.text(c + 0.5, r + 0.5, "S", ha="center", va="center",
                    fontsize=7.5, color="black", fontweight="bold")

    # freed patches first (ghosts), so live ones draw over them
    live = set(step.get("qubit_xy", {}))
    took_part = participants(step)
    just_freed: set[str] = set()
    for qid, (r, c) in home.items():
        if qid in live:
            continue
        spiders = took_part.get(int(qid))
        if spiders:
            # deallocated during THIS timestep: still show its final operation,
            # since the snapshot was taken after cleanup removed the patch.
            just_freed.add(qid)
            ax.add_patch(
                patches.Rectangle(
                    (c, r), 1, 1, facecolor=colors.get(spiders[0], "#888888"),
                    edgecolor="black", linewidth=1.3, alpha=0.75,
                    linestyle=(0, (3, 2)),
                )
            )
            ax.text(c + 0.5, r + 0.5, qubit_label(qid, alias), ha="center", va="center",
                    fontsize=6.5, color="black")
            continue
        ax.add_patch(
            patches.Rectangle((c, r), 1, 1, facecolor="none", edgecolor="#9aa0ad",
                              linewidth=0.9, linestyle=(0, (2, 2)))
        )
        ax.text(c + 0.5, r + 0.5, qubit_label(qid, alias), ha="center", va="center",
                fontsize=6, color="#9aa0ad")

    # qubit patches on top, labelled with their id
    roles = step.get("qubits", {})
    for qid, (x, y) in step.get("qubit_xy", {}).items():
        role = str(roles.get(qid, INIT_ROLE))
        noop = False
        initializing = False
        parsed = parse_role(role)
        if parsed is not None and parsed.kind == ROLE_MEAS:
            colour = colors.get(partial_root(parsed.name), "#555555")
            face, alpha = colour, 1.0
        elif parsed is not None and parsed.kind == ROLE_NOOP:
            # an idle marker holding its patch for the whole schedule layer
            face, alpha, noop = "#3b6fd4", 0.9, True
        elif parsed is not None and parsed.kind == ROLE_RESET:
            # Patch handover (shared track): the outgoing wire has been measured
            # out and the incoming one is not up yet, so for this timestep the
            # patch holds NO logical qubit. Blank white says exactly that.
            face, alpha, initializing = _RESET_FACE, 1.0, True
        else:
            face, alpha = _IDLE_FACE, 1.0
        ax.add_patch(
            patches.Rectangle((x, y), 1, 1, facecolor=face, edgecolor="black",
                              linewidth=1.3, alpha=alpha)
        )
        if noop:  # label it so held-but-idle patches are obvious at a glance
            ax.text(x + 0.5, y + 0.66, qubit_label(qid, alias), ha="center", va="center",
                    fontsize=6.0, color="white")
            ax.text(x + 0.5, y + 0.32, "noop", ha="center", va="center",
                    fontsize=5.5, color="white", fontweight="bold")
        elif initializing:  # dark text: the face is blank white
            ax.text(x + 0.5, y + 0.66, qubit_label(qid, alias), ha="center", va="center",
                    fontsize=6.0, color="#22356f")
            ax.text(x + 0.5, y + 0.32, "init", ha="center", va="center",
                    fontsize=5.5, color="#22356f", fontweight="bold")
        else:
            ax.text(x + 0.5, y + 0.5, qubit_label(qid, alias), ha="center", va="center",
                    fontsize=6.5, color="black")

    # GLOBAL chip footprint: the same rectangle on every frame, so the real
    # edges stay fixed while activity moves inside them. This is the region
    # spacetime_volume reserves for the whole run.
    if bbox is not None:
        r0, c0, r1, c1 = bbox
        ax.add_patch(
            patches.Rectangle(
                (c0, r0), c1 - c0 + 1, r1 - r0 + 1,
                fill=False, edgecolor="#22356f", linewidth=2.4,
            )
        )

    # what this timestep actually reaches, drawn faintly inside the fixed frame
    used = list(routed) + [xy_rc(xy) for xy in step.get("qubit_xy", {}).values()]
    if used:
        rr = [r for r, _ in used]
        cc = [c for _, c in used]
        ax.add_patch(
            patches.Rectangle(
                (min(cc), min(rr)), max(cc) - min(cc) + 1, max(rr) - min(rr) + 1,
                fill=False, edgecolor="#22356f", linewidth=1.0, alpha=0.45,
                linestyle=(0, (4, 3)),
            )
        )

    # port ticks: the face each leg actually merged through (router's own record).
    # Black-outlined so they stay visible against a same-coloured region cell.
    import matplotlib.patheffects as path_effects

    outline = [path_effects.withStroke(linewidth=5.5, foreground="black")]
    for r, c, dr, dc, spider in merge_port_faces(step, home):
        colour = colors.get(spider, "#888888")
        if dr:          # row face = X side
            y = r + (0.97 if dr > 0 else 0.03)
            ax.plot([c + 0.25, c + 0.75], [y, y], color=colour, linewidth=3.4,
                    solid_capstyle="butt", zorder=6, path_effects=outline)
        else:           # column face = Z side
            x = c + (0.97 if dc > 0 else 0.03)
            ax.plot([x, x], [r + 0.25, r + 0.75], color=colour, linewidth=3.4,
                    solid_capstyle="butt", zorder=6, path_effects=outline)

    # H blocks: the merge patch of every Hadamard leg (router's own record). The
    # pipe's type flips here -- the leg's basis past this cell is the flipped one.
    for op in step.get("operations", []):
        for _qubit, hr, hc in op.get("h_blocks") or ():
            ax.text(int(hc) + 0.5, int(hr) + 0.5, "H", ha="center", va="center",
                    fontsize=11, fontweight="bold", color="white", zorder=7,
                    path_effects=outline)

    ops = step.get("operations", [])
    layers = sorted(
        {
            layer_of_op[partial_root(a)]
            for op in ops
            for a in op.get("ancillas", [])
            if partial_root(a) in layer_of_op
        }
    )
    layer_text = ", ".join(str(n) for n in layers) if layers else "-"
    total = len(doc["timesteps"]) - 1
    freed = len(home) - len(live)
    ax.set_title(
        f"zx_spider — {stem}.qasm\n"
        f"timestep {index}/{total}      IR layer(s) completing: {layer_text}"
        f"      ops: {len(ops)}\n"
        f"patches: {len(live)} live, {len(just_freed)} freed this step, "
        f"{freed - len(just_freed)} freed earlier      "
        f"routed cells: {len(routed)} live, {len(realized_regions(step))} realized"
        + (
            f"      chip footprint: {bbox[2] - bbox[0] + 1}x{bbox[3] - bbox[1] + 1}"
            if bbox is not None
            else ""
        ),
        fontsize=10,
    )
    ax.set_xlim(-1, cols + 1)
    ax.set_ylim(-1, rows + 1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (col)")
    ax.set_ylabel("y (row)")

    # operation list (what completed at this timestep)
    lines = []
    for op in ops[:14]:
        raw = op.get("raw") or f"{op.get('kind')}: {op.get('ancillas')}"
        # The router writes its raw strings with CHIP indices (meas_X[q13]);
        # relabel them so the panel and the patches agree -- otherwise the same
        # patch reads 'a0' on the grid and 'q13' one inch to the right.
        raw = relabel_chip_qubits(raw, alias)
        lines.append(raw if len(raw) <= 78 else raw[:75] + "...")
    if len(ops) > 14:
        lines.append(f"... +{len(ops) - 14} more")
    ax.text(
        1.02, 0.99, "\n".join(lines) or "(no operations completed)",
        transform=ax.transAxes, va="top", ha="left", family="monospace", fontsize=7,
    )
    active = sorted(
        {name for name, *_ in routed.values()} | set(realized_regions(step).values())
    )
    if active:
        import matplotlib.patches as mp

        ax.legend(
            handles=[mp.Patch(facecolor=colors.get(n, "#888888"), edgecolor="black", label=n)
                     for n in active[:18]],
            loc="upper left", bbox_to_anchor=(1.02, 0.0), fontsize=7,
            title="spiders on chip", title_fontsize=7,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shelob-view",
        description=(
            "Step through a routed Shelob spider schedule on the chip grid, one "
            "timestep at a time, in a window or as saved PNGs. The input is a circuit "
            "name or a schedule JSON path."
        )
    )
    ap.add_argument("schedule", help="Circuit name without extension (e.g. example), looked up in the schedule directory, or a path to a schedule JSON file.")
    ap.add_argument("--save", type=Path, default=None, metavar="DIR",
                    help="Write one PNG per timestep into DIR instead of opening a window.")
    ap.add_argument("--start", type=int, default=0, help="Timestep to show first in the window (default 0).")
    ap.add_argument("--chip", default=None, metavar="ROWSxCOLS",
                    help="Draw a lattice of this size, e.g. 9x9. By default only the "
                         "area the schedule uses is drawn.")
    ap.add_argument("--step-through-mode", action="store_true",
                    help="Also open the circuit's layered IR JSON and ZX diagram PNG, "
                         "after checking that the IR, ZX image and schedule come from the "
                         "same compiler run (re-running the compiler if they do not).")
    ap.add_argument("--ir-dir", type=Path, default=None, metavar="PATH",
                    help="Read the layered IR, and the schedule if PATH/spiders_schedule/ "
                         "exists, from the directory given to shelob --ir-dir. Default: the "
                         "shared output directories.")
    ap.add_argument("--force-regen", action="store_true",
                    help="Only with --step-through-mode: re-run the compiler even if the "
                         "IR, ZX image and schedule already match.")
    args = ap.parse_args(argv)

    if args.ir_dir is not None:
        global _IR_DIR, _SCHEDULE_DIR
        _IR_DIR = args.ir_dir.expanduser().resolve()
        if not _IR_DIR.is_dir():
            ap.error(f"--ir-dir {_IR_DIR} is not a directory")
        # The compiler's --ir-dir moves the schedules too (see
        # schedule_doc.schedule_dirs), so follow them here or the viewer
        # would read a redirected IR beside the SHARED schedule -- the very
        # mixed-provenance view --step-through-mode exists to rule out.
        redirected = _IR_DIR / "spiders_schedule"
        if redirected.is_dir():
            _SCHEDULE_DIR = redirected

    if args.force_regen and not args.step_through_mode:
        ap.error("--force-regen only applies with --step-through-mode")

    step_through_files: tuple[Path, Path] | None = None
    if args.step_through_mode:
        # BEFORE load_schedule: regeneration rewrites the very file we are about
        # to read, so resolving provenance first is what makes the three views
        # agree rather than showing a stale schedule beside a fresh IR.
        step_through_files = ensure_step_through_artifacts(
            Path(args.schedule).stem, force=args.force_regen
        )

    if args.save is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path, doc = load_schedule(args.schedule, _SCHEDULE_DIR)
    stem = path.stem
    steps = doc["timesteps"]
    if not steps:
        raise SystemExit(f"error: {path} has no timesteps")
    colors = spider_colors(doc)
    home = qubit_home_positions(doc)
    bbox = global_bbox(doc)   # fixed outline: the real chip edges, every frame
    chip = None
    if args.chip:
        r, _, c = args.chip.lower().partition("x")
        chip = (int(r), int(c))
    layer_of_op = load_layer_of_op(stem)
    # chip index -> IR line label (a7/s0/t2), so patches read the same as the IR.
    # Per TIMESTEP, because shared tracks change hands at their resets.
    aliases = line_labels_by_timestep(stem, doc)
    if not layer_of_op:
        print(f"note: no Depth_Layered_IR/{stem}.json -- layer numbers unavailable",
              file=sys.stderr)

    if step_through_files is not None:
        ir_path, zx_png_path = step_through_files
        print(f"step-through: opening the other two views for {stem}")
        open_externally(zx_png_path, "ZX diagram")
        open_externally(ir_path, "Depth_Layered_IR")

    fig, ax = plt.subplots(figsize=(11, 8.6))
    fig.subplots_adjust(right=0.62, bottom=0.14)
    state = {"i": max(0, min(args.start, len(steps) - 1))}

    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        for i in range(len(steps)):
            draw_timestep(ax, doc, i, colors, layer_of_op, stem, home, chip, bbox, aliases[i])
            out = args.save / f"{stem}_t{i:03d}.png"
            fig.savefig(out, dpi=140, bbox_inches="tight")
        print(f"wrote {len(steps)} frame(s) to {args.save}")
        return 0

    def redraw() -> None:
        draw_timestep(ax, doc, state["i"], colors, layer_of_op, stem, home, chip, bbox,
                      aliases[state["i"]])
        fig.canvas.draw_idle()

    def step(delta: int) -> None:
        state["i"] = max(0, min(state["i"] + delta, len(steps) - 1))
        redraw()

    # On-screen buttons: keyboard events only reach matplotlib while the figure
    # window holds focus, which is easy to lose; the buttons always work.
    from matplotlib.widgets import Button

    ax_prev = fig.add_axes([0.08, 0.03, 0.10, 0.055])
    ax_next = fig.add_axes([0.19, 0.03, 0.10, 0.055])
    ax_first = fig.add_axes([0.30, 0.03, 0.10, 0.055])
    ax_last = fig.add_axes([0.41, 0.03, 0.10, 0.055])
    b_prev = Button(ax_prev, "\u25c0 Prev")
    b_next = Button(ax_next, "Next \u25b6")
    b_first = Button(ax_first, "|\u25c0 First")
    b_last = Button(ax_last, "Last \u25b6|")
    b_prev.on_clicked(lambda _event: step(-1))
    b_next.on_clicked(lambda _event: step(+1))
    b_first.on_clicked(lambda _event: (state.__setitem__("i", 0), redraw()))
    b_last.on_clicked(lambda _event: (state.__setitem__("i", len(steps) - 1), redraw()))
    fig._shelob_buttons = (b_prev, b_next, b_first, b_last)  # keep refs alive

    def on_key(event) -> None:
        try:
            if event.key in ("right", " ", "n"):
                step(+1)
            elif event.key in ("left", "p"):
                step(-1)
            elif event.key == "home":
                state["i"] = 0
                redraw()
            elif event.key == "end":
                state["i"] = len(steps) - 1
                redraw()
            elif event.key == "q":
                plt.close(fig)
        except Exception as exc:  # never let a callback die silently
            print(f"viewer: key handler failed: {exc!r}", file=sys.stderr)

    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()

    backend = matplotlib.get_backend()
    if backend.lower() in {"agg", "template"}:
        print(
            f"error: matplotlib backend is '{backend}', which cannot open a window.\n"
            f"       Use --save DIR to write PNGs, or install/enable a GUI backend\n"
            f"       (macOS: pip install pyqt5, or run with MPLBACKEND=macosx).",
            file=sys.stderr,
        )
        return 1
    print(f"backend={backend}  |  buttons at the bottom, or keys: "
          f"right/space=next, left=prev, home/end, q=quit")
    print("(if keys do nothing, click the plot window once to give it focus)")
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
