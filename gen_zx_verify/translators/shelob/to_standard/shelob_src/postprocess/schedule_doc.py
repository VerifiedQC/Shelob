"""Load a completed raw spider schedule JSON back into compiler objects.

The raw schedule (``schedules/spiders_schedule/<stem>.json``) is written by
``RoutingSchedule.build_schedule_document``. Rebuilding a :class:`RoutingSchedule`
from it lets readers reuse the standard-schedule translator (``translate_spiders``).

The raw JSON is lossy with respect to live chip state (no ``patch_owner``,
``X_side``/``Z_side`` beyond defaults, no ``concluding_age``), but everything
``build_spider_standard_schedule`` reads from a snapshot -- ``qubit_id``
placement, ``schedule_role``, ``path_route``, ``concluding`` -- is present in
``qubit_xy``/``qubits``/``cells``, so the reconstruction is exact for that
consumer. The chip DIMENSIONS are load-bearing: ancilla site ids in the standard
schedule are row-major over the full timestep-0 grid, so guessed dimensions would
silently renumber every ancilla. The raw document records them in its ``chip``
block; a raw schedule too old to have one needs the existing standard export or
an explicit override -- never the occupied bounding box.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from translators.shelob.to_standard.shelob_src.helpers.chip_object import ChipGrid
from translators.shelob.to_standard.shelob_src.helpers.stats import occupied_cells
from translators.shelob.to_standard.shelob_src.routing.cell_tags import concluding_owner, parse_cell_key, xy_rc
from translators.shelob.to_standard.shelob_src.routing.routing_schedule import Operation, RoutingSchedule
from translators.shelob.to_standard.shelob_src.translation.joint_meas_parse import legs_from_raw
from translators.shelob.to_standard.shelob_src.translation.seams import corridor_kept_until, op_name

#: the measuring record kinds.  ``concluding_merge`` is a two-step leg's concluding merge, its
#: own record at the slice it lands in; it shares its owner's group
#: (``record_names.record_base``).
MEAS_KINDS = frozenset({"joint_meas", "meas", "phase_meas", "concluding_merge"})
KNOWN_KINDS = MEAS_KINDS | frozenset({"no_op", "reset"})

#: provenance keys of removed routing modes, each -> the only value a route ever wrote.
#: No live check models those routes, so a document carrying one is refused.
RETIRED_PROVENANCE_KEYS = {"ready_set": "commute", "late_two_step_targets": True, "noop_fall_through": True}

# Shared output defaults are CWD-relative (the package may live in site-packages).
# Pass --out-root / --ir-dir for isolated output.
_SPIDERS_SCHEDULE_DIR = Path("schedules") / "spiders_schedule"
_SPIDERS_STANDARD_SCHEDULE_DIR = Path("schedules") / "spiders_standard_schedule"

#: Subdirectory names reused under a redirected root, so a redirected tree has
#: the same shape as the shared one and the viewer can find either with one rule.
SPIDERS_SCHEDULE_NAME = _SPIDERS_SCHEDULE_DIR.name
SPIDERS_STANDARD_SCHEDULE_NAME = _SPIDERS_STANDARD_SCHEDULE_DIR.name


def schedule_dirs(schedule_root: Path | None) -> tuple[Path, Path]:
    """``(raw, standard)`` schedule directories for this run.

    ``None`` means the shared ``schedules/`` tree. Anything else is a redirect
    root -- normally the ``--ir-dir`` directory -- and gets the same two
    subdirectory names, so an isolated run's IR and schedules travel together.
    """
    if schedule_root is None:
        return _SPIDERS_SCHEDULE_DIR, _SPIDERS_STANDARD_SCHEDULE_DIR
    root = Path(schedule_root).expanduser().resolve()
    return root / SPIDERS_SCHEDULE_NAME, root / SPIDERS_STANDARD_SCHEDULE_NAME


_REQUIRED_TIMESTEP_KEYS = ("timestep", "operations", "qubits", "qubit_xy", "cells")
_REQUIRED_OP_KEYS = ("kind", "name", "qubits", "ancillas", "raw", "region", "ports")


def load_raw_schedule(path: Path) -> dict[str, Any]:
    """Parse and structurally validate a raw schedule document. Fail loud."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    timesteps = doc.get("timesteps")
    if not isinstance(timesteps, list) or not timesteps:
        raise ValueError(f"{path}: no 'timesteps' list -- not a raw spider schedule")
    for i, step in enumerate(timesteps):
        for key in _REQUIRED_TIMESTEP_KEYS:
            if key not in step:
                raise ValueError(f"{path}: timestep {i} is missing {key!r}")
        if int(step["timestep"]) != i:
            raise ValueError(
                f"{path}: timestep index {step['timestep']} at position {i} -- "
                f"timesteps must be contiguous from 0"
            )
        for op in step["operations"]:
            for key in _REQUIRED_OP_KEYS:
                if key not in op:
                    raise ValueError(
                        f"{path}: timestep {i} operation {op.get('name')!r} is "
                        f"missing {key!r}"
                    )
    if timesteps[0]["operations"]:
        raise ValueError(f"{path}: timestep 0 must be placement-only (it has operations)")
    return doc


def load_schedule(target: str | Path, schedule_dir: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """``(path, document)`` for a viewer target: a raw schedule path, or a stem looked
    up in ``schedule_dir`` (default: the shared raw schedule directory).  Loaded with
    :func:`load_raw_schedule`, so a malformed document fails loud.  A missing file
    exits with an ``error:`` line (the viewers' CLI contract)."""
    path = Path(target)
    if not path.is_file():
        base = schedule_dir if schedule_dir is not None else schedule_dirs(None)[0]
        path = base / f"{Path(target).stem}.json"
    if not path.is_file():
        raise SystemExit(f"error: no schedule JSON at {path}")
    return path, load_raw_schedule(path)


def chip_extent(doc: dict[str, Any]) -> tuple[int, int]:
    """``(rows, cols)`` big enough for every cell any timestep occupies
    (``helpers.stats.occupied_cells``: patches, routed cells and op regions)."""
    rows = cols = 0
    for step in doc["timesteps"]:
        for r, c in occupied_cells(step):
            rows = max(rows, r + 1)
            cols = max(cols, c + 1)
    return rows, cols


def global_bbox(doc: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """``(min_row, min_col, max_row, max_col)`` over EVERY timestep.

    This is the real chip footprint: the rectangle that has to be reserved for
    the whole run, and exactly the region ``helpers.stats.spacetime_volume``
    multiplies by the timestep count (same ``occupied_cells``).  Drawing it on every
    frame gives a fixed frame of reference, so activity can be seen moving inside the
    real edges.
    """
    coords = [rc for step in doc["timesteps"] for rc in occupied_cells(step)]
    if not coords:
        return None
    rows = [r for r, _ in coords]
    cols = [c for _, c in coords]
    return min(rows), min(cols), max(rows), max(cols)


def recorded_chip_dims(doc: dict[str, Any]) -> tuple[int, int] | None:
    """``(rows, cols)`` from a raw document's ``chip`` block; ``None`` if it has none.

    Raw schedules written by an older version do not record the chip size.
    """
    chip = doc.get("chip")
    if chip is None:
        return None
    if not isinstance(chip, dict) or set(chip) != {"rows", "cols"}:
        raise ValueError(f"raw schedule 'chip' block must be {{rows, cols}}, got {chip!r}")
    rows, cols = int(chip["rows"]), int(chip["cols"])
    if rows < 1 or cols < 1:
        raise ValueError(f"raw schedule chip dims must be >= 1, got {rows}x{cols}")
    return rows, cols


def chip_dims_for(
    stem: str,
    *,
    override: tuple[int, int] | None = None,
    standard_path: Path | None = None,
    raw_doc: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """``(rows, cols)`` of the routed chip: an override, the raw document's own
    ``chip`` block, or (for a raw schedule too old to record it) the standard export.

    ``build_spider_standard_schedule`` writes ``chip: {"l": cols, "w": rows}``
    (yes, inverted naming -- ``l`` is set from ``grid0.cols``).
    """
    recorded = recorded_chip_dims(raw_doc) if raw_doc is not None else None
    if override is not None:
        rows, cols = int(override[0]), int(override[1])
        if rows < 1 or cols < 1:
            raise ValueError(f"chip dims must be >= 1, got {rows}x{cols}")
        if recorded is not None and recorded != (rows, cols):
            raise ValueError(
                f"{stem}: chip override {rows}x{cols} disagrees with the raw schedule's "
                f"recorded {recorded[0]}x{recorded[1]}"
            )
        return rows, cols
    if recorded is not None:
        return recorded
    if standard_path is None:
        _, std_dir = schedule_dirs(None)
        standard_path = std_dir / f"{stem}.json"
    if not standard_path.is_file():
        raise FileNotFoundError(
            f"cannot determine chip dimensions: no standard schedule at "
            f"{standard_path} and no --chip-dims override. The raw schedule does "
            f"not record grid size, and ancilla ids are row-major over the full "
            f"grid, so inferring dims from the occupied bbox would silently "
            f"renumber every ancilla."
        )
    std = json.loads(standard_path.read_text(encoding="utf-8"))
    chip = std.get("chip")
    if not isinstance(chip, dict) or "l" not in chip or "w" not in chip:
        raise ValueError(f"{standard_path}: no chip dimensions block")
    return int(chip["w"]), int(chip["l"])


def _operation_from_dict(op: dict[str, Any]) -> Operation:
    return Operation(
        name=str(op["name"]),
        qubits=tuple(int(q) for q in op["qubits"]),
        ancillas=tuple(str(a) for a in op["ancillas"]),
        raw=str(op["raw"]),
        region=tuple((int(rc[0]), int(rc[1])) for rc in op["region"]),
        ports=tuple((int(p[0]), int(p[1]), int(p[2])) for p in op["ports"]),
        # Optional on read: documents recorded before H blocks existed (and every
        # legacy-h-handling run) carry none; the export always writes the key.
        h_blocks=tuple((int(p[0]), int(p[1]), int(p[2])) for p in (op.get("h_blocks") or ())),
        # Wire timeline breaks. Optional for the same reason -- both keys are
        # written only when non-empty -- but NOT optional to restore. Dropping
        # them here once silently stripped every reinit from the STANDARD schedule
        # exported off a reconstruction (measured on cdkm_ripple_carry_adder_indep_10:
        # 17 in the raw document, 0 in the standard one), so the readout plus
        # preparation vanished from the emitted surgery. The round-trip guarantee
        # below is what this satisfies.
        reinits=tuple(
            (int(r[0]), str(r[1]), str(r[2])) for r in (op.get("reinit") or ())
        ),
        patch_lives=tuple(
            (int(e[0]), int(e[1])) for e in (op.get("patch_lives") or ())
        ),
        # Phase A: per-leg mechanism and cap cells. Optional on read
        # (pre-field documents and hand-built fixtures carry none), restored so the
        # round-trip guarantee holds and so ``reconstruct_routing_schedule`` can
        # stamp the per-leg cap meta the standard export reads.
        mechanisms=tuple(
            (int(m[0]), str(m[1])) for m in (op.get("mechanisms") or ())
        ),
        caps=tuple(
            (int(e[0]), int(e[1]), int(e[2])) for e in (op.get("caps") or ())
        ),
        # the concluding_merge fields; optional on read, restored so the round trip
        # holds for concluding-merge records.
        kept=tuple(
            (int(e[0]), int(e[1]), int(e[2])) for e in (op.get("kept") or ())
        ),
        # ``--group-cross-legs``: a group concluding merge's targets, lead first; optional on read
        group_targets=tuple(int(q) for q in (op.get("group_targets") or ())),
        readout_basis=str(op.get("readout_basis") or ""),
        exit_face=str(op.get("exit_face") or ""),
        slice_offset=int(op.get("slice_offset") or 0),
        tips=tuple((int(e[0]), int(e[1]), str(e[2])) for e in (op.get("tips") or ())),
        deferred_walls=tuple(int(q) for q in (op.get("deferred_walls") or ())),
        # ``--kinked-legs`` / ``kept_hadamard``: optional on read, restored so a standard
        # schedule rebuilt from the raw document keeps each kinked leg's wall
        # (``seams.wall_qubits`` reads ``kink_hadamard``) and its path
        kink=tuple((int(e[0]), int(e[1]), int(e[2])) for e in (op.get("kink") or ())),
        kink_path=tuple(
            (int(e[0]), int(e[1]), int(e[2]), str(e[3])) for e in (op.get("kink_path") or ())
        ),
        kink_hadamard=int(op.get("kink_hadamard", -1)),
        kept_hadamard=bool(op.get("kept_hadamard")),
        # (no ``move`` block / ``births``: 3D routing was retired; a document
        # carrying either is refused below rather than silently round-tripped without them)
        # Schedule -> ZX records: optional on read, restored so the round
        # trip holds and a standard export off a reconstruction keeps them
        zx_legs=tuple(
            (int(e[0]), str(e[1]), int(e[2]), int(e[3]), None if e[4] is None else str(e[4]), int(e[5]))
            for e in (op.get("zx_legs") or ())
        ),
        angle_basis=str(op.get("angle_basis") or ""),
        tip_vertex=None if op.get("tip_vertex") is None else int(op["tip_vertex"]),
    )


def op_patch_qubits(op: dict[str, Any]) -> set[int]:
    """Every data patch this op record merges with -- ``qubits`` UNION ``ports``.

    ``qubits`` alone is NOT that set: a partial commit (a spider split across
    timesteps) lists only the legs *this* record committed, while ``ports`` carries
    every leg of the in-progress spider, including the centre leg an earlier partial
    still holds open.  Anything asking "do these two ops touch the same patch?" must
    ask this, not ``op["qubits"]``.
    """
    return {int(q) for q in op["qubits"]} | {
        int(p[0]) for p in (op.get("ports") or ())
    }


def refuse_retired_keys(doc: dict[str, Any]) -> None:
    """Refuse a raw document written by a removed routing mode (one ``ValueError``, every reader).

    Such a document (``ready_set`` / ``late_two_step_targets`` / ``noop_fall_through``
    provenance, a ``layout`` block, ``qubit_rot``, ``move`` / ``births`` records, or a
    ``gravity`` compaction block) describes a route no live check models, so it fails
    loud instead of being read with the key dropped.
    """
    if doc.get("gravity") is not None:
        raise ValueError(
            "document carries a 'gravity' block (post-route compaction, --gravity, retired): "
            "re-route the circuit"
        )
    for key in RETIRED_PROVENANCE_KEYS:
        value = doc.get(key)
        if value is not None and value not in ("off", False):
            raise ValueError(
                f"document carries {key}={value!r} (provenance of --ready-set / "
                f"--late-two-step-targets / noop fall-through, retired): "
                f"re-route the circuit"
            )
    if doc.get("layout") is not None:
        raise ValueError("document carries a 'layout' block (storage strip, retired): re-route it")
    for i, step in enumerate(doc["timesteps"]):
        if step.get("qubit_rot"):
            raise ValueError(f"timestep {i}: 'qubit_rot' (patch moves, retired): re-route the circuit")
        for op in step.get("operations") or ():
            if str(op.get("kind")) == "move" or op.get("move") is not None or op.get("births"):
                raise ValueError(f"timestep {i}: {op.get('name')!r} carries a move / births record (retired): re-route the circuit")


def reconstruct_routing_schedule(doc: dict[str, Any], rows: int, cols: int) -> RoutingSchedule:
    """Rebuild a :class:`RoutingSchedule` (grids + ops) from a raw document.

    Round-trip guarantee: ``reconstruct(...).build_schedule_document()`` equals
    the source document (the loader tests enforce this), because every field the
    serializer reads is restored: ``qubit_id`` from ``qubit_xy`` (flipping the
    ``[x, y] = [col, row]`` convention), ``schedule_role`` from ``qubits``,
    ``path_route`` from ``cells`` -- plus ``concluding`` for kept cells, which the
    standard-schedule translator scrapes separately.
    """
    # the register block rides on the tracker, which re-derives ``lives`` from it and
    # the records -- so a document whose ``lives`` went stale does not round-trip
    tracker = RoutingSchedule(io=doc.get("io"))
    refuse_retired_keys(doc)
    recorded = recorded_chip_dims(doc)
    if recorded is not None and recorded != (rows, cols):
        raise ValueError(
            f"chip dims {rows}x{cols} disagree with the raw schedule's recorded "
            f"{recorded[0]}x{recorded[1]}"
        )
    grids: list[ChipGrid] = []
    ops_per_step: list[list[Operation]] = []
    for i, step in enumerate(doc["timesteps"]):
        grid = ChipGrid(rows, cols)
        for qid, xy in step["qubit_xy"].items():
            y, x = xy_rc(xy)
            if not (0 <= y < rows and 0 <= x < cols):
                raise ValueError(
                    f"timestep {i}: qubit {qid} at [x={x}, y={y}] is outside the "
                    f"{rows}x{cols} chip -- wrong chip dimensions?"
                )
            cell = grid[y, x]
            cell.meta["qubit_id"] = int(qid)
            role = step["qubits"].get(qid)
            if not isinstance(role, str) or not role:
                raise ValueError(f"timestep {i}: qubit {qid} present but has no role string")
            cell.meta["schedule_role"] = role
        for key, value in step["cells"].items():
            r, c = parse_cell_key(key)
            if not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(
                    f"timestep {i}: cell {key} is outside the {rows}x{cols} chip -- "
                    f"wrong chip dimensions?"
                )
            cell = grid[r, c]
            if cell.meta.get("qubit_id") is not None:
                raise ValueError(
                    f"timestep {i}: cell {key} carries both a qubit patch and "
                    f"path_route {value!r} -- corrupt schedule"
                )
            cell.meta["path_route"] = str(value)
            cap_owner = concluding_owner(str(value))
            if cap_owner is not None:
                cell.meta["concluding"] = cap_owner
        grids.append(grid)
        ops_per_step.append([] if i == 0 else [_operation_from_dict(op) for op in step["operations"]])
    # The raw ``cells`` map says only ``concluding <name>``; the record's ``caps`` says
    # WHOSE kept cell each is. Stamp ``concluding_qubit`` / ``concluding_meas`` as
    # ``chip_maintenance.mark_concluding`` does on the live chip, from the commit slice
    # until the slice the leg's concluding_merge lands in (``seams.corridor_kept_until``).
    # A ``caps`` cell not tagged at its commit slice is a corrupt document.
    kept_until = corridor_kept_until(
        (i, {"kind": op.name, "ancillas": list(op.ancillas), "kept": [list(k) for k in op.kept]})
        for i, ops in enumerate(ops_per_step) for op in ops if op.name == "concluding_merge"
    )
    for i, ops in enumerate(ops_per_step):
        for op in ops:
            if not op.caps:
                continue
            name = op_name(op)
            bases = {q: b for q, b in legs_from_raw(op.raw)}
            # ``--group-cross-legs``: several horsman legs of one op may share ONE kept
            # cell.  Like ``mark_concluding``, the first sharer stays ``concluding_qubit``
            # and every sharer is listed in ``concluding_group``.  Any other cell listed
            # for two legs keeps the last writer's stamp.
            mech = {int(mq): m for mq, m in op.mechanisms}
            by_cell: dict[tuple[int, int], list[int]] = {}
            for q, r, c in op.caps:
                by_cell.setdefault((int(r), int(c)), []).append(int(q))
            group_cells = {
                rc: qs for rc, qs in by_cell.items()
                if len(qs) > 1 and all(mech.get(sq) == "horsman" for sq in qs)
            }
            for q, r, c in op.caps:
                shared = group_cells.get((int(r), int(c)))
                if shared is not None and int(q) != shared[0]:
                    continue  # stamped once, with the first sharer, below
                last = kept_until.get((name, (int(r), int(c))), i + 1)
                for k in range(i, last + 1):
                    if k >= len(grids):
                        continue
                    cell = grids[k][r, c]
                    if cell.meta.get("concluding") != name:
                        if k == i:
                            raise ValueError(
                                f"timestep {i}: {name} declares cap {(r, c)} for q{q} but the "
                                f"cell is tagged {cell.meta.get('path_route')!r}, not "
                                f"'concluding {name}'"
                            )
                        continue
                    cell.meta["concluding_qubit"] = int(q)
                    cell.meta["concluding_meas"] = f"meas_{bases[q]}"
                    if shared is not None:
                        cell.meta["concluding_group"] = [(sq, f"meas_{bases[sq]}") for sq in shared]
    for i, grid in enumerate(grids):
        if i == 0:
            tracker.begin(grid)
        else:
            tracker.record_after_timestep(
                grid, ops_per_step[i], births=doc["timesteps"][i].get("births") or ()
            )
    # The provenance stamps ride the tracker, so both rebuilt documents carry them
    # (the standard schedule copies the ZX_FAILED marker).
    if doc.get("pauli_flow") is not None:
        tracker.pauli_flow = dict(doc["pauli_flow"])
    if doc.get("zx_equivalence") is not None:
        tracker.zx_equivalence = dict(doc["zx_equivalence"])
    return tracker
