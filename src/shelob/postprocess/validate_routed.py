"""Fail-loud validation of a routed schedule against its Depth_Layered_IR.

The IR is the ground truth for which operations exist and in what per-patch
order; the document must also satisfy the physical contracts (cap adjacency, pipe
continuity, single-owner occupancy).  It runs after every clean route, with no
flag to skip it.

Every check holds for every op: op conservation, strict cross-layer per-patch
order, no anticommuting measurements sharing a slice on a patch, the cap slice
contract, nothing anticommuting (and no fresh patch life) under a cap still
settling, and an empty placement slice.  Shapes the router legitimately emits
(disconnected partial commits, batched merges sharing leg patches) are admitted.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict, deque

from shelob.shelob_zx import flow_record as _flow_record
from pathlib import Path
from typing import Any

from shelob.postprocess.schedule_doc import MEAS_KINDS, op_patch_qubits, refuse_retired_keys
from shelob.helpers.routing_helper import connected_components
from shelob.routing.births import rotated_births
from shelob.routing.cell_tags import cell_key, concluding_owner, parse_cell_key, xy_rc
from shelob.routing.depth_schedule import assert_idle_data_line, register_io
from shelob.routing.record_names import corridor_owner, record_base
from shelob.translation.seams import (
    CORRIDOR_KIND,
    ONE_STEP_CROSS_MECHANISMS,
    ONE_STEP_MECHANISMS,
    TWO_STEP_MECHANISMS,
    _xor_class_targets,
    assert_wall_cells_are_whole_tiles,
    cap_labels,
    caps_by_leg,
    conjugate,
    corridor_kept_until,
    corridor_group_seam,
    corridor_seam,
    hub_basis,
    leg_mechanisms_of,
    op_name,
    op_seams,
    patch_face_axis,
)
from shelob.translation.lives import derive_lives
from shelob.translation.joint_meas_parse import legs_from_raw

Coord = tuple[int, int]


def _schedule_ops(doc: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    return [
        (int(step["timestep"]), op)
        for step in doc["timesteps"]
        for op in step["operations"]
    ]


def _ir_layers(ir: dict[str, Any]) -> dict[str, int]:
    """Base op name -> IR layer, straight off the layer records."""
    out: dict[str, int] = {}
    for layer in ir.get("layers", ()):
        idx = int(layer["layer"])
        for op_str in layer.get("operations", ()):
            name = op_str.split(":", 1)[0].strip()
            out[name] = idx
    return out


def _op_bases(op: dict[str, Any]) -> dict[int, str]:
    return {q: basis for q, basis in legs_from_raw(str(op["raw"]))}


def _cap_runs(doc: dict[str, Any]) -> dict[str, dict[Coord, list[int]]]:
    """owner op name -> cell -> sorted slices its ``concluding`` tag occupies."""
    runs: dict[str, dict[Coord, list[int]]] = defaultdict(lambda: defaultdict(list))
    for step in doc["timesteps"]:
        t = int(step["timestep"])
        for key, value in step["cells"].items():
            owner = concluding_owner(str(value))
            if owner is None:
                continue
            runs[owner][parse_cell_key(key)].append(t)
    for cells in runs.values():
        for ts in cells.values():
            ts.sort()
    return runs


def _check_idle_lines(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """Idle data lines own no patch: every line the IR marks idle holds nothing
    (``depth_schedule.assert_idle_data_line``), and every chip qubit that ever holds
    a patch is one of the IR's tracks."""
    lines = ir["lines"]
    used = {leg["line"] for legs in ir["operation_legs"].values() for leg in legs}
    for label, info in lines.items():
        if isinstance(info, dict) and "idle" in info:
            assert_idle_data_line(Path("IR"), label, info, used)
    tracks = {int(info["track"]) for info in lines.values() if isinstance(info, dict) and "track" in info}
    placed = {int(q) for step in doc["timesteps"] for q in (step.get("qubit_xy") or {})}
    stray = sorted(placed - tracks)
    if stray:
        raise ValueError(
            f"chip qubit(s) {stray[:8]} hold a patch but are none of the IR's {len(tracks)} "
            f"track(s); a patch exists that no line owns"
        )


def _check_conservation(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    layers = _ir_layers(ir)
    ir_meas = {
        n for n in layers
        if not n.startswith(("noop_", "reset"))
    }
    seen: set[str] = set()
    for t, op in _schedule_ops(doc):
        if op["kind"] not in MEAS_KINDS:
            continue
        base = record_base(op_name(op))
        if base not in ir_meas:
            raise ValueError(
                f"routed schedule invents op {base!r} (record {op_name(op)} "
                f"at t{t}) -- not in the IR"
            )
        seen.add(base)
    missing = ir_meas - seen
    if missing:
        raise ValueError(
            f"routed schedule is missing {len(missing)} IR operation(s), e.g. "
            f"{sorted(missing)[:4]}"
        )
    if doc["timesteps"] and doc["timesteps"][0]["operations"]:
        raise ValueError("placement slice 0 carries operations")


def _check_patch_order(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """Per patch: ops of different IR layers commit in strict layer order, and two
    ops sharing a slice never measure the patch in anticommuting bases."""
    layers = _ir_layers(ir)
    by_patch: dict[int, list[tuple[int, int, str, dict[int, str], bool]]] = defaultdict(list)
    for t, op in _schedule_ops(doc):
        if op["kind"] not in MEAS_KINDS:
            continue
        base = record_base(op_name(op))
        layer = layers.get(base)
        if layer is None:
            continue  # conservation already failed loud if this matters
        bases = _op_bases(op)
        for p in op_patch_qubits(op):
            by_patch[p].append((t, layer, op_name(op), bases, op["kind"] == CORRIDOR_KIND))
    for p, events in by_patch.items():
        events.sort()
        for i, (ta, la, na, ba, ca) in enumerate(events):
            for tb, lb, nb, bb, cb in events[i + 1 :]:
                # a concluding merge (corridor record) commutes with every same-basis op on its
                # target, whose IR order the owner's commit keeps; only an ANTICOMMUTING
                # op must land strictly on the right side of it
                mine, theirs = ba.get(p), bb.get(p)
                anti = bool(mine and theirs and mine != theirs)
                if (ca or cb) and not anti:
                    continue
                if la < lb and not ta < tb:
                    raise ValueError(
                        f"patch q{p}: {na} (layer {la}, t{ta}) does not "
                        f"strictly precede {nb} (layer {lb}, t{tb}) -- IR "
                        f"order violated"
                    )
                if lb < la and not tb < ta:
                    raise ValueError(
                        f"patch q{p}: {nb} (layer {lb}, t{tb}) does not "
                        f"strictly precede {na} (layer {la}, t{ta}) -- IR "
                        f"order violated"
                    )
                if ta == tb:
                    mine, theirs = ba.get(p), bb.get(p)
                    if mine and theirs and mine != theirs:
                        raise ValueError(
                            f"patch q{p}: {na} and {nb} share slice t{ta} in "
                            f"anticommuting bases ({mine} vs {theirs})"
                        )


def _check_reinits(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """Every wire timeline break in the IR (a ``reinit`` leg record) is
    realised once in the document, at the right moment.

    Per break: every op of the EARLIER patch life that touches the track
    commits strictly before every record of the fresh life's first-layer ops
    that MERGES the track; exactly one routed op record carries the ``reinit``
    for that track, it is one of those records, it is the earliest of them to
    commit, and its bases match the IR.  (That the old life's cap had settled
    by then is the batcher's rule, ``leg_blocked_by_other_ops``.)

    "Merges the track" is the router's ownership rule (``spider_router._with_reinit``):
    a partial commit that connected none of this track's legs has not touched the
    patch (the old life may still be settling under it), so it does not start the
    fresh life and must not carry the note.
    """
    breaks: dict[tuple[str, int, int], dict[str, Any]] = {}
    vertex_ops: dict[tuple[str, int], set[str]] = defaultdict(set)
    for name, legs in ir["operation_legs"].items():
        for leg in legs:
            vertex_ops[(leg["line"], int(leg["vertex"]))].add(name)
            note = leg.get("reinit")
            if note is None:
                continue
            key = (leg["line"], int(note["terminal"]["vertex"]), int(note["init"]["vertex"]))
            entry = breaks.setdefault(
                key, {"ops": set(), "terminal": note["terminal"]["basis"], "init": note["init"]["basis"]}
            )
            entry["ops"].add(name)
    if not breaks:
        return
    ops = _schedule_ops(doc)
    # every op record by its spider's base name, in document order: each break below
    # reads only the records of its own ops (scanning all of them per break was
    # quadratic in the schedule, and most of a long route's validation time)
    by_base: dict[str, list[int]] = defaultdict(list)
    for i, (_t, op) in enumerate(ops):
        by_base[record_base(op_name(op))].append(i)

    def records_of(names) -> list[tuple[int, dict[str, Any]]]:
        idx = sorted(i for name in names for i in by_base.get(name, ()))
        return [ops[i] for i in idx]

    for (line, a, b), info in breaks.items():
        track = int(ir["lines"][line]["track"])
        info["track"] = track  # for the whole-document membership pass below
        earlier = next((seg for seg in ir["lines"][line].get("segments", ()) if a in seg), None)
        if earlier is None:
            raise ValueError(f"line {line}: reinit names vertex {a}, which is in no segment of the line")
        earlier_ops = set().union(*(vertex_ops.get((line, int(v)), set()) for v in earlier))
        t_earlier = [
            t for t, op in records_of(earlier_ops)
            if op["kind"] in MEAS_KINDS
            and track in op_patch_qubits(op)
        ]
        # ``op_patch_qubits`` reads ``ports`` (where every leg merged so far),
        # so a partial's record counts from the part that reached the track. A
        # ``no_op`` record names no port but carries exactly one leg, the
        # annotated one, so it is on the track by construction.
        fresh = records_of(info["ops"])
        if not fresh:
            raise ValueError(f"line {line}: the fresh life after {a} -/- {b} never commits")
        t_later = [
            t for t, op in fresh
            if op["kind"] == "no_op" or track in op_patch_qubits(op)
        ]
        if not t_later:
            raise ValueError(
                f"patch q{track} ({line}): the fresh life after {a} -/- {b} commits "
                f"{sorted({op_name(op) for _t, op in fresh})} but none of those "
                f"records merges the track"
            )
        if t_earlier and max(t_earlier) >= min(t_later):
            raise ValueError(
                f"patch q{track} ({line}): the fresh life after {a} -/- {b} is "
                f"merged at t{min(t_later)} while the earlier life still operates "
                f"at t{max(t_earlier)}"
            )
        mine = [
            (t, op, rec) for t, op in fresh for rec in (op.get("reinit") or ())
            if int(rec[0]) == track
        ]
        if len(mine) != 1:
            raise ValueError(
                f"patch q{track} ({line}): break {a} -/- {b} is recorded "
                f"{len(mine)} time(s) in the document; expected exactly once"
            )
        t, op, rec = mine[0]
        if op["kind"] != "no_op" and track not in op_patch_qubits(op):
            raise ValueError(
                f"patch q{track} ({line}): {op_name(op)} records break {a} -/- {b} "
                f"at t{t} but does not merge the track -- a part that connected "
                f"none of the patch's legs cannot own the fresh life"
            )
        if t != min(t_later):
            raise ValueError(
                f"patch q{track} ({line}): break {a} -/- {b} is recorded on "
                f"{op_name(op)} at t{t}, but the fresh life first merges the track at t{min(t_later)}"
            )
        if (str(rec[1]), str(rec[2])) != (info["terminal"], info["init"]):
            raise ValueError(
                f"patch q{track} ({line}): {op_name(op)} records reinit bases "
                f"{rec[1:]} but the IR says ({info['terminal']}, {info['init']})"
            )
        # Identity, the other half: ``reinit`` is the EVENT (deduped to one record),
        # ``patch_lives`` says which life every record on a breaking line is on.
        # A reader must never mistake one for the other, so both are proved here.
        later_life = next(
            (i for i, seg in enumerate(ir["lines"][line].get("segments", ())) if b in seg),
            None,
        )
        if later_life is None:
            raise ValueError(f"line {line}: reinit names vertex {b}, which is in no segment")
        for t_rec, op_rec in fresh:
            if op_rec["kind"] != "no_op" and track not in op_patch_qubits(op_rec):
                continue  # this part connected none of the track's legs
            lives = {int(e[0]): int(e[1]) for e in (op_rec.get("patch_lives") or ())}
            if lives.get(track) != later_life:
                raise ValueError(
                    f"patch q{track} ({line}): {op_name(op_rec)} at t{t_rec} is on "
                    f"life {later_life} (the fresh life after {a} -/- {b}) and merges "
                    f"the track, but its patch_lives says {lives.get(track)} -- a "
                    f"reader asking which patch life this op is on would get the "
                    f"wrong answer"
                )
    _check_patch_lives_are_real(doc, ir)


def _check_patch_lives_are_real(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """No record claims a patch life the IR's line segments do not have.

    The converse of the per-break checks: those prove every fresh life is marked,
    this proves every mark is a real life of a real breaking line.
    """
    lives_per_track: dict[int, int] = {}
    for label, info in ir["lines"].items():
        if not isinstance(info, dict) or "track" not in info:
            continue
        segments = info.get("segments") or ()
        if len(segments) > 1:
            lives_per_track[int(info["track"])] = len(segments)
    for t, op in _schedule_ops(doc):
        for entry in (op.get("patch_lives") or ()):
            q, life = int(entry[0]), int(entry[1])
            count = lives_per_track.get(q)
            if count is None:
                raise ValueError(
                    f"patch q{q}: {op_name(op)} at t{t} claims patch life {life}, "
                    f"but that track's line never breaks"
                )
            if not 0 <= life < count:
                raise ValueError(
                    f"patch q{q}: {op_name(op)} at t{t} claims patch life {life}, "
                    f"but that line has {count} lives"
                )


def _ir_zx_legs(ir: dict[str, Any]) -> dict[str, dict[tuple[str, int], tuple]]:
    """IR op name -> (line, vertex) -> the ``zx_legs`` entry a record of it must carry."""
    position: dict[str, dict[int, int]] = {}
    life_of: dict[str, dict[int, int]] = {}
    for label, info in ir["lines"].items():
        if not isinstance(info, dict) or "track" not in info:
            continue
        position[label] = {int(v): i for i, v in enumerate(info.get("nodes") or ())}
        segments = info.get("segments") or ()
        if len(segments) > 1:
            life_of[label] = {}
            for i, seg in enumerate(segments):
                for v in seg:
                    if life_of[label].setdefault(int(v), i) != i:
                        raise ValueError(f"IR: vertex {v} lies in two segments of {label!r}")
    out: dict[str, dict[tuple[str, int], tuple]] = {}
    for name, legs in ir["operation_legs"].items():
        for leg in legs:
            label = str(leg["line"])
            if label not in position:
                continue
            vertex = int(leg["vertex"])
            if vertex not in position[label]:
                raise ValueError(f"IR: {name}'s leg vertex {vertex} is not on line {label!r}")
            life = 0
            if label in life_of:
                if vertex not in life_of[label]:
                    raise ValueError(f"IR: {name}'s leg vertex {vertex} lies in no segment of {label!r}")
                life = life_of[label][vertex]
            basis = leg["basis"] if leg["basis"] in ("X", "Z") else None
            out.setdefault(name, {})[(label, vertex)] = (
                int(ir["lines"][label]["track"]), label, life, vertex, basis, position[label][vertex],
            )
    return out


def _check_zx_records(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """The schedule -> ZX records agree with the IR and with each other.

    * ``io`` is exactly the IR's register block (``depth_schedule.register_io``);
    * every record of an IR operation carries ``zx_legs``, each entry exactly a leg of
      that operation as the IR states it (line, its chip qubit, the patch life holding
      the vertex, vertex, basis, position on the line); a record's ``qubits`` are
      exactly its legs' (a ``no_op`` names none); nothing else carries any;
    * every leg of every IR operation is realised by at least one record;
    * a gadget phase's records carry the IR's tip colour and tip vertex, nothing else does;
    * ``lives`` is exactly what ``translation.lives.derive_lives`` reads off the
      document; a prepared or read-out life has a basis; the lives of one chip qubit
      never overlap in time; and a ``reinit`` record's bases are the readout of the
      life it ends and the preparation of the life it starts (the IR states both, by
      the same conjugate-colour rule, so this cross-checks the derivation).

    A document without an ``io`` block (older or hand-built) must carry no ZX records.
    """
    ops = _schedule_ops(doc)
    if "io" not in doc:
        if "lives" in doc or any(op.get("zx_legs") for _t, op in ops):
            raise ValueError("the document carries ZX records but no io block")
        return
    track = {
        label: int(info["track"])
        for label, info in ir["lines"].items()
        if isinstance(info, dict) and "track" in info
    }
    expected_io = json.loads(json.dumps(register_io(Path("<IR>"), ir, track)))
    if doc["io"] != expected_io:
        raise ValueError("the document's io block is not the IR's register links")
    expected = _ir_zx_legs(ir)
    gadgets = ir.get("gadgets") or {}
    realised: set[tuple[str, tuple[str, int]]] = set()
    for t, op in ops:
        name = op_name(op)
        base = record_base(name)
        legs = [tuple(e) for e in (op.get("zx_legs") or ())]
        gadget_fields = (op.get("angle_basis"), op.get("tip_vertex"))
        if base not in ir["operation_legs"]:
            if legs or gadget_fields != (None, None):
                raise ValueError(f"{name} at t{t}: not an IR operation, but carries ZX records")
            continue
        if not legs:
            raise ValueError(f"{name} at t{t}: a record of IR operation {base} with no zx_legs")
        want = expected.get(base, {})
        for entry in legs:
            wanted = want.get((entry[1], entry[3]))
            if wanted is None or tuple(wanted) != entry:
                raise ValueError(
                    f"{name} at t{t}: zx_leg {list(entry)} is not {base}'s leg as the IR "
                    f"states it ({None if wanted is None else list(wanted)})"
                )
            realised.add((base, (entry[1], entry[3])))
        qubits = [entry[0] for entry in legs]
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"{name} at t{t}: two zx_legs on one chip qubit {qubits}")
        record_qubits = sorted(int(q) for q in op["qubits"])
        if record_qubits != (sorted(qubits) if op["kind"] != "no_op" else []):
            raise ValueError(f"{name} at t{t}: record qubits {record_qubits} are not its zx_legs' {sorted(qubits)}")
        gadget = gadgets.get(base)
        wanted_gadget = (None, None) if gadget is None else (gadget["angle_basis"], int(gadget["tip_vertex"]))
        if gadget_fields != wanted_gadget:
            raise ValueError(f"{name} at t{t}: angle_basis/tip_vertex {gadget_fields}, but the IR says {wanted_gadget}")
    unrealised = sorted(
        (base, lv) for base, legs in expected.items() for lv in legs
        if (base, lv) not in realised
    )
    if unrealised:
        raise ValueError(f"{len(unrealised)} IR leg(s) are realised by no record, e.g. {unrealised[:4]}")
    if "lives" not in doc:
        raise ValueError("the document has an io block but no lives")
    lives = derive_lives([step["operations"] for step in doc["timesteps"]], doc["io"])
    if doc["lives"] != lives:
        stale = next((i for i, (a, b) in enumerate(zip(doc["lives"], lives)) if a != b), min(len(lives), len(doc["lives"])))
        raise ValueError(f"the lives block is stale: entry {stale} differs from what the records say")
    by_q: dict[int, list[dict]] = defaultdict(list)
    for life in lives:
        for side in ("start", "end"):
            block = life[side]
            if block["kind"] in ("prep", "readout") and block["basis"] is None:
                raise ValueError(
                    f"q{life['q']} {life['line']} life {life['life']}: its {block['kind']} has no "
                    f"basis -- no leg of the life measures"
                )
        by_q[life["q"]].append(life)
    for q, mine in by_q.items():
        for a, b in zip(mine, mine[1:]):
            if not a["end"]["t"] < b["start"]["t"]:
                raise ValueError(
                    f"q{q}: {a['line']} life {a['life']} (t{a['start']['t']}..t{a['end']['t']}) overlaps "
                    f"{b['line']} life {b['life']} (from t{b['start']['t']})"
                )
    for t, op in ops:
        for rec in op.get("reinit") or ():
            q, terminal, init = int(rec[0]), str(rec[1]), str(rec[2])
            mine = by_q.get(q, [])
            at = next((i for i, life in enumerate(mine) if life["start"].get("op") == op_name(op)), None)
            if at is None or at == 0:
                raise ValueError(f"{op_name(op)} at t{t}: records a break on q{q} but starts no later life there")
            fresh, old = mine[at], mine[at - 1]
            if (old["end"].get("basis"), fresh["start"].get("basis")) != (terminal, init):
                raise ValueError(
                    f"{op_name(op)} at t{t}: break on q{q} records readout {terminal} / preparation "
                    f"{init}, but the lives say {old['end'].get('basis')} / {fresh['start'].get('basis')}"
                )


def _check_caps(doc: dict[str, Any]) -> None:
    """Every cap run is contiguous, starts at its owner's commit slice, and holds 1 or
    2 slices (born-expired / settling); a kept cell holds until its concluding merge."""
    commit: dict[str, int] = {}
    for t, op in _schedule_ops(doc):
        if op["kind"] in MEAS_KINDS:
            commit[op_name(op)] = t
    # a two-step leg's KEPT cell stays tagged from its owner's commit to the slice
    # its concluding_merge record lands in, inclusive
    kept_until = corridor_kept_until(_schedule_ops(doc))
    for owner, cells in _cap_runs(doc).items():
        ct = commit.get(owner, commit.get(record_base(owner)))
        if ct is None:
            raise ValueError(f"concluding cells owned by {owner!r}, which has no op")
        for cell, ts in cells.items():
            if ts != list(range(ts[0], ts[-1] + 1)):
                raise ValueError(
                    f"cap {owner} at {cell}: slices {ts} are not contiguous"
                )
            if ts[0] != ct:
                raise ValueError(
                    f"cap {owner} at {cell}: run starts t{ts[0]}, owner "
                    f"commits t{ct} -- a cap sits at its own merge"
                )
            until = kept_until.get((owner, cell))
            if until is not None:
                if ts != list(range(ct, until + 1)):
                    raise ValueError(
                        f"kept cell {owner} at {cell}: tagged in slices {ts}, but it must hold from "
                        f"the commit t{ct} to its concluding_merge at t{until}"
                    )
                continue
            if len(ts) > 2:
                raise ValueError(
                    f"cap {owner} at {cell}: {len(ts)} slices -- the settling "
                    f"policy is one commit slice plus at most one settle slice"
                )


def _check_settling_separation(doc: dict[str, Any]) -> None:
    """No op lands on a patch whose cap is still settling in the ANTICOMMUTING
    basis, and no fresh patch life starts under ANY live cap.

    This is the router's gate (``spider_batching.leg_blocked_by_other_ops``) read
    back off the document.  A cap cell still tagged ``concluding <owner>`` in a
    slice AFTER its owner's commit is live there: the merge it caps is still
    settling (or, for a kept cell, still waiting for its concluding merge).  The owner's
    per-leg ``caps`` give each cell's patch and its raw legs the basis, so the rule is
    exact per patch.  The commit slice itself is ``_check_patch_order``'s job; a fresh
    life is the record's ``reinit`` event.
    """
    steps = {int(step["timestep"]): step for step in doc["timesteps"]}
    # (slice, patch) -> [(cap owner record, basis it is settling)]
    live: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    for t, op in _schedule_ops(doc):
        cap_cells = caps_by_leg(op)
        if not cap_cells:
            continue
        name = op_name(op)
        tag = f"concluding {name}"
        bases = _op_bases(op)
        merged = op_patch_qubits(op)
        for q, cells in cap_cells.items():
            if q < 0:
                continue  # an off-chip gadget node: no patch for anything else to land on
            basis = bases.get(q)
            if basis is None:
                raise ValueError(
                    f"{name} at t{t}: caps q{q}, but its legs {sorted(bases.items())} "
                    f"do not measure that patch -- the cap's basis is unknowable"
                )
            for r, c in cells:
                key = cell_key(r, c)
                s = t + 1
                while s in steps and steps[s]["cells"].get(key) == tag:
                    live[(s, q)].append((name, basis))
                    s += 1
    if not live:
        return
    for t, op in _schedule_ops(doc):
        name = op_name(op)
        if op["kind"] in MEAS_KINDS:
            bases = _op_bases(op)
            for q in op_patch_qubits(op):
                mine = bases.get(q)
                if mine is None:
                    continue
                for owner, theirs in live.get((t, q), ()):
                    if owner != name and theirs != mine:
                        raise ValueError(
                            f"patch q{q}: {name} measures it in {mine} at t{t} while "
                            f"{owner}'s {theirs} cap is still settling there -- "
                            f"anticommuting measurements in one slice"
                        )
        for entry in op.get("reinit") or ():
            q = int(entry[0])
            held = sorted({owner for owner, _b in live.get((t, q), ()) if owner != name})
            if held:
                raise ValueError(
                    f"patch q{q}: {name} starts a fresh patch life at t{t} while "
                    f"{held[0]}'s cap is still settling there -- the earlier life "
                    f"cannot be read out before its merge settles"
                )


class _PatchLookup:
    """Where each patch IS, per timestep.

    Every geometric check asks for the patch AS OF THE RECORD'S OWN TIMESTEP.
    Snapshots are taken after a timestep's cleanup, so a patch consumed at t is
    already absent from snapshot t: ``at(t)`` answers with the latest position at or
    before t.  Patches never move (``_check_patch_positions``).
    """

    def __init__(self, doc: dict[str, Any]):
        # a born patch keeps the orientation its birth records; every other is unrotated
        rotated = rotated_births(doc["timesteps"])
        self.rotated_of = lambda q: int(q) in rotated
        # per qubit: parallel lists (start timestep, cell) of maximal runs
        self._starts: dict[int, list[int]] = {}
        self._runs: dict[int, list[Coord]] = {}
        for step in doc["timesteps"]:
            t = int(step["timestep"])
            for q, xy in (step.get("qubit_xy") or {}).items():
                cell = xy_rc(xy)
                runs = self._runs.setdefault(int(q), [])
                if not runs or runs[-1] != cell:
                    runs.append(cell)
                    self._starts.setdefault(int(q), []).append(t)

    def _cell(self, t: int, q: int) -> Coord | None:
        runs = self._runs.get(int(q))
        if not runs:
            return None
        index = bisect_right(self._starts[int(q)], t) - 1
        if index < 0:
            return None  # not on the chip yet
        return runs[index]

    def at(self, t: int):
        """``coord_of`` for a record at timestep ``t``."""
        return lambda q: self._cell(t, q)


def _check_patch_positions(doc: dict[str, Any]) -> None:
    """A patch is placed at timestep 0 -- or BORN later on a slice's ``births`` list
    (``--cut-lives`` temporary patches, ``routing.births``) on a cell no patch held the
    slice before -- never changes cell, and never comes back once freed.  A document
    carrying the removed ``move`` / op-level ``births`` / ``qubit_rot`` / ``layout``
    keys is refused rather than read with those exceptions ignored."""
    refuse_retired_keys(doc)
    steps = doc["timesteps"]
    first_qubits = {int(q) for q in ((steps[0].get("qubit_xy") or {}) if steps else {})}
    last: dict[int, Coord] = {}
    gone: set[int] = set()
    born_ever: set[int] = set()
    for step in steps:
        t = int(step["timestep"])
        now = {int(q): xy_rc(xy) for q, xy in (step.get("qubit_xy") or {}).items()}
        births = {int(b[0]): (int(b[1]), int(b[2])) for b in (step.get("births") or ())}
        for q, cell in births.items():
            if q in first_qubits or q in born_ever or q in last or q in gone:
                raise ValueError(f"t{t}: q{q} is born at {cell} but already had a patch")
            if now.get(q) != cell:
                raise ValueError(f"t{t}: q{q} is born at {cell} but the slice shows it at {now.get(q)}")
            if cell in last.values():
                raise ValueError(f"t{t}: q{q} is born at {cell}, which a patch held the slice before")
            born_ever.add(q)
        for q, cell in now.items():
            before = last.get(q)
            if before is None:
                if q in births:
                    continue
                if q not in first_qubits:
                    raise ValueError(
                        f"t{t}: q{q} appears at {cell} with no patch before; "
                        f"a patch does not appear from nowhere"
                    )
                if q in gone:
                    raise ValueError(f"t{t}: q{q} is back at {cell} after its patch was freed")
                continue
            if before != cell:
                raise ValueError(f"t{t}: q{q} went from {before} to {cell}; a patch never changes cell")
        for q in [q for q in last if q not in now]:
            gone.add(q)
            del last[q]
        last.update(now)


def _patch_cells_by_slice(doc: dict[str, Any]) -> dict[int, set[Coord]]:
    """``{t: every patch cell live in slice t}`` -- the snapshot entering t (end of t-1)
    united with the one after it (end of t), since snapshots are post-cleanup."""
    ends: dict[int, set[Coord]] = {}
    for step in doc["timesteps"]:
        ends[int(step["timestep"])] = {
            xy_rc(xy) for xy in (step.get("qubit_xy") or {}).values()
        }
    return {t: cells | ends.get(t - 1, set()) for t, cells in ends.items()}


def _check_seam_faces(doc: dict[str, Any], *, where: "_PatchLookup | None" = None) -> None:
    """Every joint_meas leg's port is 4-adjacent to its patch on the face its
    basis owns (X on ns, Z on ew) -- judged where the patch is AT THAT TIMESTEP.  This is the
    face-typed check the router does not perform; ``seams.op_seams`` fails loud.
    A concluding merge's kept cell is contacted ONCE, across its exit face
    (:func:`corridor_kept_contacts`).  ``where``: the caller's ``_PatchLookup``, or
    ``None`` to build one here."""
    where = where if where is not None else _PatchLookup(doc)
    owners = {op_name(op): op for _t, op in _schedule_ops(doc) if op["kind"] == "joint_meas"}
    patch_cells = _patch_cells_by_slice(doc)
    for t, op in _schedule_ops(doc):
        coord_of = where.at(t)
        if op["kind"] == "joint_meas":
            op_seams(op, coord_of, where.rotated_of)
        elif op["kind"] == CORRIDOR_KIND:
            # the concluding merge's own seam, exit face and readout (seams.corridor_seam)
            owner_name, _q = corridor_owner(op_name(op))
            owner = owners.get(owner_name)
            if owner is None:
                raise ValueError(f"{op_name(op)}: owner record {owner_name!r} is not in the document")
            if op.get("group_targets"):
                # ``--group-cross-legs``: one tree, one port per target, only its root
                # touching the kept cell, no tree cell on a patch (seams.corridor_group_seam)
                corridor_group_seam(op, coord_of, owner, where.rotated_of, patch_cells=patch_cells.get(t, set()))
                continue
            seam = corridor_seam(op, coord_of, owner, where.rotated_of)
            touching = corridor_kept_contacts(seam)
            if touching:
                raise ValueError(
                    f"t{t} {op_name(op)}: corridor cell(s) {touching} lie against kept cell "
                    f"{tuple(seam['kept'])} off its exit face {seam['exit_face']}: the kept cell is "
                    f"region material, so it is merged on every face a corridor cell touches"
                )


def _check_wall_cuts(doc: dict[str, Any]) -> None:
    """Every Hadamard-conjugated cell is a whole tile of its op's merged region, so
    its wall is a closed boundary (bends, never ends in the bulk): twist-free."""
    for _t, op in _schedule_ops(doc):
        if op.get("h_blocks"):
            assert_wall_cells_are_whole_tiles(op_name(op), op.get("region") or (), op["h_blocks"])


def _check_fusion_mechanisms(doc: dict[str, Any]) -> None:
    """Every joint op's per-leg mechanisms are present and agree with the basis rule
    (``seams.leg_mechanisms_of``: every leg is a cross-class ``horsman`` leg), no
    two-step leg has a merge port at its commit, and the per-leg caps are real: each
    cap cell is a region/port cell tagged ``concluding <name>`` from the commit to its
    ``concluding_merge`` (in a document with no corridor record, for two slices unless
    the commit is the last slice).
    """
    cap_runs = _cap_runs(doc)
    last_t = max((t for t, _op in _schedule_ops(doc)), default=0)
    any_caps = bool(cap_runs)
    # a two-step leg's kept cell runs from the commit to its corridor's slice
    kept_until = corridor_kept_until(_schedule_ops(doc))
    has_corridors = any(op["kind"] == CORRIDOR_KIND for _t, op in _schedule_ops(doc))
    for t, op in _schedule_ops(doc):
        if op["kind"] != "joint_meas":
            continue
        name = op_name(op)
        legs, _fusion = _xor_class_targets(op)
        hub_q = legs[0][0]
        chip_legs = [q for q, _b in legs[1:] if q >= 0 and q != hub_q]
        if chip_legs and "mechanisms" not in op:
            raise ValueError(f"{name} at t{t}: joint op with legs {chip_legs} carries no mechanisms")
        mech = leg_mechanisms_of(op)  # shape, class agreement, retired mechanisms refused
        if has_corridors:
            # a two-step leg has a kept cell and no port at t
            ported = {int(pq) for pq, _r, _c in op.get("ports") or ()}
            for q, m in mech.items():
                # a one-step leg (``--kinked-legs`` kink, ``--cut-lives`` direct rejoin):
                # its seam IS on at t, so it must HAVE a port
                if m in ONE_STEP_MECHANISMS and q not in ported:
                    raise ValueError(f"{name} at t{t}: {m} leg q{q} has no merge port")
                if m in TWO_STEP_MECHANISMS and q in ported:
                    raise ValueError(
                        f"{name} at t{t}: {m} leg q{q} has a merge port; a two-step leg's seam is off "
                        f"at t and its concluding merge is a concluding_merge record"
                    )
        if not any_caps:
            continue  # no caps recorded on this op: nothing to check here
        region = {(int(r), int(c)) for r, c in op.get("region") or ()}
        region |= {(int(r), int(c)) for _q, r, c in op.get("ports") or ()}
        caps = caps_by_leg(op)
        for q, cells in caps.items():
            if q not in mech:
                raise ValueError(f"{name} at t{t}: caps name q{q}, which is not a non-hub chip leg")
            for cell in cells:
                if cell not in region:
                    raise ValueError(f"{name} at t{t}: cap cell {cell} of q{q} is outside region+ports")
                run = cap_runs.get(name, {}).get(cell)
                if not run or run[0] != t:
                    raise ValueError(
                        f"{name} at t{t}: cap cell {cell} of q{q} is not tagged 'concluding {name}' "
                        f"at its commit slice (run {run})"
                    )
                if mech[q] in TWO_STEP_MECHANISMS:
                    until = kept_until.get((name, cell))
                    if until is not None:
                        if run != list(range(t, until + 1)):
                            raise ValueError(
                                f"{name} at t{t}: {mech[q]} leg q{q}'s kept cell {cell} is tagged in "
                                f"{run}, not from the commit to its concluding_merge at t{until}"
                            )
                    elif has_corridors:
                        raise ValueError(
                            f"{name} at t{t}: {mech[q]} leg q{q} has no concluding_merge record for "
                            f"its kept cell {cell}"
                        )
                    elif len(run) != 2 and t != last_t:
                        raise ValueError(
                            f"{name} at t{t}: {mech[q]} leg q{q}'s cap {cell} holds {len(run)} slice(s); "
                            f"a Horsman ancilla holds its commit slice and the concluding-merge slice"
                        )
        for q, m in mech.items():
            if m in TWO_STEP_MECHANISMS and not caps.get(q):
                raise ValueError(f"{name} at t{t}: {m} leg q{q} declares no cap cells")


def _check_cap_components(doc: dict[str, Any]) -> None:
    """After the release and its cuts, every two-step leg's cap is ONE patch (one
    4-connected component).  Cross-leg adjacencies are exactly the cut seams
    (``seams.cuts_for``), so distinct legs' caps are then distinct patches."""
    for t, op in _schedule_ops(doc):
        if op["kind"] != "joint_meas":
            continue
        mech = leg_mechanisms_of(op)
        for q, cells in caps_by_leg(op).items():
            if mech.get(q) not in TWO_STEP_MECHANISMS:
                continue
            comps = connected_components(cells)
            if len(comps) != 1:
                raise ValueError(
                    f"{op_name(op)} at t{t}: {mech[q]} leg q{q}'s cap {sorted(cells)} is "
                    f"{len(comps)} patches, not one"
                )


def _check_cap_labels(doc: dict[str, Any], *, where: "_PatchLookup | None" = None) -> dict[str, int]:
    """A two-step cap whose fixed edges force more than one logical qubit
    (``corners == "impossible"``) fails loud; one that is a logical qubit only with
    mid-edge corners is counted, not refused.  Returns the counts for the log line.

    NOTE: a mid-edge-corner cap degrades code distance; it is reported, not fixed.
    ``where``: as in ``_check_seam_faces``."""
    where = where if where is not None else _PatchLookup(doc)
    counts = {"whole": 0, "mid-edge": 0, "impossible": 0}
    for t, op in _schedule_ops(doc):
        if op["kind"] != "joint_meas":
            continue
        for entry in cap_labels(op, where.at(t)):
            counts[entry["corners"]] += 1
            if entry["corners"] == "impossible":
                raise ValueError(
                    f"{op_name(op)} at t{t}: {entry['mechanism']} leg q{entry['q']}'s cap "
                    f"{entry['cells']} cannot be one logical qubit: "
                    f"{entry.get('reason') or 'its fixed boundary edges force more than 4 alternations'}"
                )
    return counts


# ---------------------------------------------------------------------------
# Lattice checks for two-step legs: is each merged piece one logical qubit?
# Colours: a patch's merge faces by ``patch_face_axis`` (X on n/s, Z on e/w); a
# corridor wall carries the HUB-CONJUGATE colour; a face exposed by the release (a
# cut) carries the HUB colour; an H block swaps colours on its cell.  A piece of
# surface code is one logical qubit iff its outer boundary meets exactly two runs of
# each colour (k = colour changes / 2 - 1).

_PB_STEP: dict[str, Coord] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}
_PB_OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e"}


def corridor_kept_contacts(seam: dict[str, Any]) -> list[Coord]:
    """Corridor cells of a concluding merge (``seams.corridor_seam``) that contact its kept
    cell anywhere but across the recorded exit face -- and the kept cell itself, if
    the corridor lists it.  Must be empty.

    The record carries the kept cell as region MATERIAL with no port, so every
    corridor cell on one of its faces is merged with it; a second contact (a cut face
    toward the released trunk, the other wall, the other exit face) merges it twice
    and the window does not measure the intended product.  The run count of
    :func:`corridor_piece_report` cannot see this: the extra seam is interior to the
    code, and the outline still reads two runs of each colour."""
    kept = (int(seam["kept"][0]), int(seam["kept"][1]))
    dr, dc = _PB_STEP[str(seam["exit_face"])]
    across = (kept[0] + dr, kept[1] + dc)
    return sorted(
        (int(r), int(c))
        for r, c in seam["corridor"]
        if (int(r), int(c)) != across and abs(int(r) - kept[0]) + abs(int(c) - kept[1]) <= 1
    )


def _pb_face_colour_patch(side: str, rotated: bool = False) -> str:
    return "X" if patch_face_axis("X", rotated) == ("ns" if side in "ns" else "ew") else "Z"


def _pb_runs(colours: list[str]) -> tuple[int, int]:
    """``(red runs, blue runs)`` of a cyclic colour sequence (X = red, Z = blue)."""
    n = len(colours)
    if n == 0:
        return (0, 0)
    changes = sum(colours[i] != colours[(i + 1) % n] for i in range(n))
    if changes == 0:
        return (1, 0) if colours[0] == "X" else (0, 1)
    return (changes // 2, changes // 2)


def _pb_code_outline(cells: set[Coord], is_seam) -> list[list[tuple[Coord, str]]]:
    """The boundary of the CODE on ``cells`` as cyclic lists of ``(cell, side)``.

    Unlike ``seams._cap_outline`` (the geometric outline of a cell set), a face
    between two adjacent cells is interior only when ``is_seam(a, b)`` says the
    two are merged; otherwise BOTH cells keep that face as a boundary edge (a
    region wrapping round a patch it does not merge, a "pocket", has its wall and
    the patch's face lying on the same line, back to back).  Edges are directed
    with the code on the left and joined corner to corner, preferring left,
    straight, right -- so a pocket is walked on both sides in one cycle, while
    a region that encloses a cell it does not contain yields a SECOND cycle: a
    hole (k = m - 1 + h).  Returns every cycle."""
    edges: dict[tuple[Coord, Coord], tuple[Coord, str]] = {}
    for (r, c) in cells:
        tl, tr, bl, br = (r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)
        for side, (start, end) in (("n", (tr, tl)), ("w", (tl, bl)), ("s", (bl, br)), ("e", (br, tr))):
            dr, dc = _PB_STEP[side]
            nb = (r + dr, c + dc)
            if nb in cells and is_seam((r, c), nb):
                continue
            edges[(start, end)] = ((r, c), side)
    cycles: list[list[tuple[Coord, str]]] = []
    unused = set(edges)
    while unused:
        first = min(unused)
        walk: list[tuple[Coord, str]] = []
        cur = first
        while True:
            unused.discard(cur)
            walk.append(edges[cur])
            start, end = cur
            d = (end[0] - start[0], end[1] - start[1])
            left = (-d[1], d[0])
            nxt = None
            # left, straight, right, and finally BACK: the closed end of a pocket
            # (a region wall lying against a patch face it does not merge) is
            # walked out on one side and back on the other
            for turn in (left, d, (d[1], -d[0]), (-d[0], -d[1])):
                cand = (end, (end[0] + turn[0], end[1] + turn[1]))
                if cand in unused or cand == first:
                    nxt = cand
                    break
            if nxt is None:
                raise ValueError(f"code boundary breaks at corner {end}: cells {sorted(cells)[:6]}")
            if nxt == first:
                break
            cur = nxt
        cycles.append(walk)
    return cycles


def piece_report(op: dict[str, Any], coord_of, rotated_of=None) -> dict[str, Any]:
    """Every connected piece of a ``joint_meas`` region, with the hub patch it is
    SEAMED to, must be one logical qubit: two runs of each colour around the code's
    boundary, and ONE boundary cycle (a region enclosing a cell it does not merge is
    a hole, k = m - 1 + h).  Every other leg is two-step: its seam is off at t, so
    its patch is not part of the piece.  Only recorded seams join cells; a region
    wall against a patch face it does not merge is a pocket, both faces boundary.

    Returns ``{"pieces": n, "bad": [...], "unspecified": bool}``.  The region is a
    dangling extension of the hub whose tip face is hub-coloured; ``unspecified``
    means the record carries no ``tips``, so the op is counted, not judged."""
    mech = leg_mechanisms_of(op)  # refuses a retired mechanism / a fusion-class leg by name
    if any(m in ONE_STEP_CROSS_MECHANISMS for m in mech.values()):
        # ``--kinked-legs`` (routing.kink): the boundary-type change of a kinked leg lives in
        # slice t-1, which this 2D count cannot see -- counted, not judged.
        return {"pieces": 0, "bad": [], "unspecified": True}
    hub = hub_basis(op)
    legs = dict(op_seams_ports(op))
    region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
    # a dangling trunk's recorded tip face is prepared in the hub's colour
    tip_faces = {((int(r), int(c)), str(f)) for r, c, f in (op.get("tips") or ())}
    seamed: set[int] = set()
    hub_leg_q = legs_from_raw(str(op["raw"]))[0][0]
    if hub_leg_q >= 0 and hub_leg_q in legs:
        seamed.add(hub_leg_q)
    unspecified = not tip_faces
    pieces = connected_components(region) if region else []
    bad: list[str] = []
    for piece in pieces:
        cells = set(piece)
        patch_cells: dict[Coord, int] = {}
        port_of: dict[Coord, Coord] = {}
        for q in seamed:
            for port in legs.get(q, ()):
                if port in cells:
                    home = coord_of(q)
                    if home is not None:
                        patch_cells[home] = q
                        port_of.setdefault(home, port)
        cells |= set(patch_cells)

        def is_seam(a: Coord, b: Coord) -> bool:
            a_patch, b_patch = a in patch_cells, b in patch_cells
            if not a_patch and not b_patch:
                return True                        # region material merges with itself
            if a_patch and b_patch:
                return False                       # two patches never merge directly
            patch, other = (a, b) if a_patch else (b, a)
            q = patch_cells[patch]
            return other in legs.get(q, ())        # only the recorded port face(s)

        try:
            cycles = _pb_code_outline(cells, is_seam)
        except ValueError as exc:
            bad.append(f"piece {sorted(piece)[:4]}: {exc}")
            continue
        if len(cycles) != 1:
            if not unspecified:
                bad.append(
                    f"piece {sorted(piece)[:4]} with patches {sorted(patch_cells.values())}: "
                    f"boundary has {len(cycles)} cycles (hole: the region encloses cells it does not merge)"
                )
            continue
        colours: list[str] = []
        for (r, c), side in cycles[0]:
            if (r, c) in patch_cells:
                colours.append(_pb_face_colour_patch(
                    side, bool(rotated_of(patch_cells[(r, c)])) if rotated_of is not None else False))
            else:
                colours.append(hub if ((r, c), side) in tip_faces else conjugate(hub))
        red, blue = _pb_runs(colours)
        if (red, blue) != (2, 2) and not unspecified:
            bad.append(
                f"piece {sorted(piece)[:4]} with patches {sorted(patch_cells.values())}: "
                f"{red} red / {blue} blue runs (k = {max(red, blue) - 1 if min(red, blue) else 0})"
            )
    return {"pieces": len(pieces), "bad": bad, "unspecified": unspecified}


def corridor_piece_report(op: dict[str, Any], owner: dict[str, Any], coord_of, rotated_of=None) -> dict[str, Any]:
    """The piece a ``concluding_merge`` record makes (kept cell + corridor + target)
    must be one logical qubit: two runs of each colour, one boundary cycle.

    Face colours: target faces by the patch's orientation (``rotated_of``); corridor
    walls the conjugate of the leg's merge type; the kept cell's faces toward the
    owner's RELEASED cells (and its tip face) the hub's colour, its other free faces
    the hub's conjugate.  A walled leg is read in the kept side's frame: the H block
    is corridor material and the target beyond its domain wall has its colours
    swapped (lab colours would make the wall's crossings look like corners).
    Returns ``{"pieces": 1, "bad": [...]}``."""
    name = op_name(op)
    seam = corridor_seam(op, coord_of, owner, rotated_of)
    q = int(seam["q"])
    # the corridor's merge type on the kept side: the leg's basis, or its conjugate for
    # a walled leg (the H block converts it; the target beyond is read conjugated)
    leg_basis = conjugate(str(seam["basis"])) if seam["wall"] else str(seam["basis"])
    swapped_patch = bool(seam["wall"])
    kept = (int(seam["kept"][0]), int(seam["kept"][1]))
    corridor = [(int(r), int(c)) for r, c in seam["corridor"]]
    port = (int(seam["port"][0]), int(seam["port"][1]))
    target = coord_of(q)
    hub = hub_basis(owner)
    if seam.get("kept_hadamard"):
        hub = conjugate(hub)  # ``kept_hadamard``: the kept cell was Hadamard-conjugated
    owner_region = {(int(r), int(c)) for r, c in (owner.get("region") or ())}
    owner_caps = caps_by_leg(owner)
    owner_mech = leg_mechanisms_of(owner)
    # only TWO-STEP legs' kept cells survive the release
    kept_all = {cell for oq, cells in owner_caps.items() if owner_mech.get(oq) in TWO_STEP_MECHANISMS for cell in cells}
    released = owner_region - kept_all
    tip_faces = {((int(r), int(c)), str(f)) for r, c, f in (owner.get("tips") or ())}
    touching = corridor_kept_contacts(seam)
    if touching:
        return {
            "pieces": 1,
            "bad": [f"{name}: corridor cell(s) {touching} merge kept cell {kept} off its exit face {seam['exit_face']}"],
        }
    material = set(corridor) | {kept}
    patches = {target: q}
    cells = material | set(patches)

    def is_seam(a: Coord, b: Coord) -> bool:
        if a in material and b in material:
            return True
        pair = {a, b}
        if pair == {port, target}:
            return True
        return False

    try:
        cycles = _pb_code_outline(cells, is_seam)
    except ValueError as exc:
        return {"pieces": 1, "bad": [f"{name}: {exc}"]}
    if len(cycles) != 1:
        return {"pieces": 1, "bad": [f"{name}: boundary has {len(cycles)} cycles (hole)"]}
    colours: list[str] = []
    for (r, c), side in cycles[0]:
        if (r, c) in patches:
            pq = patches[(r, c)]
            colour = _pb_face_colour_patch(side, bool(rotated_of(pq)) if rotated_of is not None else False)
            if swapped_patch and (r, c) == target:
                colour = conjugate(colour)
        elif (r, c) == kept:
            dr, dc = _PB_STEP[side]
            nb = (r + dr, c + dc)
            colour = hub if (nb in released or ((r, c), side) in tip_faces) else conjugate(hub)
        else:
            colour = conjugate(leg_basis)
        colours.append(colour)
    red, blue = _pb_runs(colours)
    bad: list[str] = []
    if (red, blue) != (2, 2):
        trace = " ".join(f"{cell}{side}={colour}" for ((cell, side), colour) in zip(cycles[0], colours))
        bad.append(
            f"{name}: kept {kept} + corridor {corridor[:4]} + q{q}: {red} red / {blue} blue runs "
            f"(k = {max(red, blue) - 1 if min(red, blue) else 0}); boundary {trace}"
        )
    return {"pieces": 1, "bad": bad}


def corridor_group_piece_report(op: dict[str, Any], owner: dict[str, Any], coord_of, rotated_of=None) -> dict[str, Any]:
    """``--group-cross-legs``: a cross-basis GROUP concluding merge (kept cell + tree + k
    targets) must record exactly ONE bit, the full product X_K (x) X_T1 ... (x) X_Tk;
    the bit count is the cycle rank of the arc graph.  With ``corridor_piece_report``'s
    colours: one boundary cycle, k+1 runs of each colour, and each patch owning exactly
    one merge-colour run, so the inert arcs and patches form a single cycle."""
    name = op_name(op)
    seam = corridor_group_seam(op, coord_of, owner, rotated_of)
    qs = seam["qs"]
    merge_basis = {str(b) for b in seam["bases"].values()}
    if len(merge_basis) != 1:
        return {"pieces": 1, "bad": [f"{name}: group targets merge in {sorted(merge_basis)}; one colour per group"]}
    (leg_basis,) = merge_basis
    kept = (int(seam["kept"][0]), int(seam["kept"][1]))
    tree = {(int(r), int(c)) for r, c in seam["corridor"]}
    ports = {int(q): (int(p[0]), int(p[1])) for q, p in seam["ports"].items()}
    targets: dict[Coord, int] = {}
    for q in qs:
        cell = coord_of(q)
        if cell is None:
            return {"pieces": 1, "bad": [f"{name}: target q{q} has no chip cell"]}
        targets[cell] = q
    hub = hub_basis(owner)
    owner_region = {(int(r), int(c)) for r, c in (owner.get("region") or ())}
    owner_caps = caps_by_leg(owner)
    owner_mech = leg_mechanisms_of(owner)
    kept_all = {cell for oq, cells in owner_caps.items() if owner_mech.get(oq) in TWO_STEP_MECHANISMS for cell in cells}
    released = owner_region - kept_all
    tip_faces = {((int(r), int(c)), str(f)) for r, c, f in (owner.get("tips") or ())}
    material = tree | {kept}
    cells = material | set(targets)
    port_pairs = {frozenset((ports[q], cell)) for cell, q in targets.items()}

    def is_seam(a: Coord, b: Coord) -> bool:
        if a in material and b in material:
            return True
        return frozenset((a, b)) in port_pairs

    try:
        cycles = _pb_code_outline(cells, is_seam)
    except ValueError as exc:
        return {"pieces": 1, "bad": [f"{name}: {exc}"]}
    if len(cycles) != 1:
        return {"pieces": 1, "bad": [f"{name}: boundary has {len(cycles)} cycles (hole)"]}
    seq: list[tuple[str, Coord]] = []
    for (r, c), side in cycles[0]:
        if (r, c) in targets:
            q = targets[(r, c)]
            colour = _pb_face_colour_patch(side, bool(rotated_of(q)) if rotated_of is not None else False)
        elif (r, c) == kept:
            dr, dc = _PB_STEP[side]
            nb = (r + dr, c + dc)
            colour = hub if (nb in released or ((r, c), side) in tip_faces) else conjugate(hub)
        else:
            colour = conjugate(leg_basis)
        seq.append((colour, (r, c)))
    # rotate so the sequence starts at a colour change, then cut into runs
    n = len(seq)
    start = next((i for i in range(n) if seq[i][0] != seq[i - 1][0]), None)
    bad: list[str] = []
    if start is None:
        return {"pieces": 1, "bad": [f"{name}: boundary is one colour"]}
    runs: list[tuple[str, set[Coord]]] = []
    for i in range(n):
        colour, cell = seq[(start + i) % n]
        if not runs or runs[-1][0] != colour:
            runs.append((colour, set()))
        runs[-1][1].add(cell)
    merge_runs = [cellset for colour, cellset in runs if colour == leg_basis]
    inert_runs = [cellset for colour, cellset in runs if colour != leg_basis]
    patches = set(targets) | {kept}
    want = len(patches)
    if len(merge_runs) != want or len(inert_runs) != want:
        bad.append(f"{name}: {len(merge_runs)} merge / {len(inert_runs)} inert runs for {want} patches (need {want}/{want})")
    owners_of_runs = []
    for cellset in merge_runs:
        on = cellset & patches
        if len(on) != 1 or (cellset - patches):
            bad.append(f"{name}: a merge-colour run spans {sorted(cellset)} -- not one patch")
        owners_of_runs.extend(on)
    if sorted(owners_of_runs) != sorted(patches):
        bad.append(f"{name}: merge runs belong to {sorted(owners_of_runs)}, need exactly one per patch {sorted(patches)}")
    return {"pieces": 1, "bad": bad}


def op_seams_ports(op: dict[str, Any]) -> list[tuple[int, list[Coord]]]:
    """``[(qubit, [port cells])]`` from the record's ``ports`` -- one cell per leg
    (``seams.op_seams`` refuses a second)."""
    out: dict[int, list[Coord]] = {}
    for q, r, c in (op.get("ports") or ()):
        out.setdefault(int(q), []).append((int(r), int(c)))
    return list(out.items())


def kept_cell_report(doc: dict[str, Any], *, where: "_PatchLookup | None" = None) -> dict[str, Any]:
    """Judge the kept cell of every two-step leg of every ``joint_meas`` record.

    At the release, a ``horsman`` leg's kept cell (``caps_by_leg``) must be one logical
    qubit: (a) exactly two RED faces (toward RELEASED cells of its region, i.e. cuts,
    or its hub-coloured tip face) on opposite sides, all other faces walls; (b) it lies
    across the wire from the hub port to the recorded tip; (c) its concluding merge is a
    ``concluding_merge`` record leaving through a wall, never a cut, that passes
    ``seams.corridor_seam`` (geometry and hub-basis readout); (d) the target is on the
    chip from the commit to the slice before the concluding merge (snapshots are post-cleanup).
    A kept cell on the hub's own merge port is refused, not counted.  A document with
    no corridor record is judged by adjacency for (c).
    Returns ``{"legs": n, "valid": n, "invalid": n, "reasons": {...}, "examples": [...]}``.
    ``where``: as in ``_check_seam_faces``."""
    counts = {"legs": 0, "valid": 0, "invalid": 0}
    reasons: dict[str, int] = defaultdict(int)
    examples: list[str] = []
    steps = doc["timesteps"]
    where = where if where is not None else _PatchLookup(doc)
    corridors: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    for t, op in _schedule_ops(doc):
        if op["kind"] == CORRIDOR_KIND:
            owner_name, lead = corridor_owner(op_name(op))
            corridors[(owner_name, lead)] = (t, op)
            # ``--group-cross-legs``: one record serves every target of its group
            for gq in op.get("group_targets") or ():
                corridors[(owner_name, int(gq))] = (t, op)
    has_corridors = bool(corridors)
    for i, step in enumerate(steps):
        t = int(step["timestep"])
        coord_of = where.at(t)
        for op in step["operations"]:
            if op["kind"] != "joint_meas" or "mechanisms" not in op:
                continue
            name = op_name(op)
            mech = leg_mechanisms_of(op)
            two_step = [q for q, m in mech.items() if m in TWO_STEP_MECHANISMS]
            if not two_step:
                continue
            region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
            caps = caps_by_leg(op)
            kept_all = {cell for q in two_step for cell in caps.get(q, ())}
            released = region - kept_all
            tip_faces = {(int(r), int(c)): str(f) for r, c, f in (op.get("tips") or ())}
            ports = dict(op_seams_ports(op))
            legs_raw = legs_from_raw(str(op["raw"]))
            hub_q = legs_raw[0][0]
            hub_port = ports.get(hub_q, [None])[0]
            # the wire a kept cell must lie across: hub port -> recorded red tip
            wire: set[Coord] = set()
            wire_kind = ""
            if hub_port is not None and tip_faces:
                # one wire per recorded tip: a partial re-grown over several
                # timesteps may hang more than one trunk off the hub
                for tip_cell in sorted(tip_faces):
                    wire |= set(_pb_shortest_path(region, hub_port, tip_cell) or ())
                wire_kind = "hub->tip"
            for q in two_step:
                counts["legs"] += 1
                cells = set(caps.get(q, ()))
                why: list[str] = []
                red_faces: list[tuple[Coord, str]] = []
                if not cells:
                    why.append("no kept cell")
                elif len(cells) != 1:
                    why.append(f"{len(cells)} kept cells; the two-section form keeps one")
                else:
                    (cell,) = cells
                    if cell == hub_port:
                        raise ValueError(
                            f"{name} t{t} q{q}: kept cell {cell} is the hub q{hub_q}'s own merge port "
                            f"-- an R9 grown hub, retired; this document predates that "
                            f"and is refused"
                        )
                    for side, (dr, dc) in _PB_STEP.items():
                        nb = (cell[0] + dr, cell[1] + dc)
                        if nb in released or tip_faces.get(cell) == side:
                            red_faces.append((cell, side))
                    if len(red_faces) != 2:
                        why.append(f"{len(red_faces)} red face(s), need 2")
                    elif red_faces[0][1] != _PB_OPPOSITE[red_faces[1][1]]:
                        why.append("two red faces on adjacent sides (k = 0)")
                    if wire and not (cells & wire):
                        why.append(f"not on the {wire_kind} wire")
                    if not wire:
                        why.append("no red tip: wire undetermined (R10)")
                    corridor = corridors.get((name, q))
                    if corridor is not None:
                        tc, cop = corridor
                        try:
                            if cop.get("group_targets"):
                                seam = corridor_group_seam(cop, where.at(tc), op, where.rotated_of)
                            else:
                                seam = corridor_seam(cop, where.at(tc), op, where.rotated_of)
                        except ValueError as exc:
                            seam = None
                            why.append(f"corridor record: {exc}")
                        if seam is not None:
                            if (cell, seam["exit_face"]) in red_faces:
                                why.append("cross-basis concluding merge through a cut face")
                            if tc - t != int(seam["slice_offset"]):
                                why.append(f"slice_offset {seam['slice_offset']} but the corridor lands {tc - t} slice(s) after the commit")
                        # freed = absent AFTER having been present
                        seen = False
                        for j in range(i, min(tc, len(steps))):
                            present = str(q) in (steps[j].get("qubit_xy") or {})
                            if seen and not present:
                                why.append("target freed before its concluding merge")
                                break
                            seen = seen or present
                    elif has_corridors:
                        why.append("no concluding_merge record")
                    else:
                        # no corridor records: the concluding merge is the cap's own face at t+1
                        target = coord_of(q)
                        exit_face = None
                        if target is not None:
                            for side, (dr, dc) in _PB_STEP.items():
                                if (cell[0] + dr, cell[1] + dc) == target:
                                    exit_face = (cell, side)
                        if exit_face is not None and exit_face in red_faces:
                            why.append("cross-basis concluding merge through a cut face")
                        if str(q) not in (step.get("qubit_xy") or {}):
                            why.append("target freed at the commit slice, before its concluding merge")
                if why:
                    counts["invalid"] += 1
                    for w in why:
                        reasons[w] += 1
                    if len(examples) < 6:
                        examples.append(f"{name} t{t} q{q} ({mech[q]}): " + "; ".join(why))
                else:
                    counts["valid"] += 1
    return {**counts, "reasons": dict(reasons), "examples": examples}


def _pb_shortest_path(cells: set[Coord], src: Coord, dst: Coord) -> list[Coord] | None:
    if src not in cells or dst not in cells:
        return None
    prev: dict[Coord, Coord | None] = {src: None}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        if u == dst:
            break
        for dr, dc in _PB_STEP.values():
            v = (u[0] + dr, u[1] + dc)
            if v in cells and v not in prev:
                prev[v] = u
                dq.append(v)
    if dst not in prev:
        return None
    path = [dst]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])  # type: ignore[arg-type]
    return path[::-1]


def phase_b_report(doc: dict[str, Any], *, where: "_PatchLookup | None" = None) -> dict[str, Any]:
    """The two-step-leg lattice checks (piece reports and ``kept_cell_report``) over a
    document, as counts.  ``where``: as in ``_check_seam_faces``."""
    where = where if where is not None else _PatchLookup(doc)
    pieces_bad: list[str] = []
    unspecified = 0
    owners = {op_name(op): op for _t, op in _schedule_ops(doc) if op["kind"] == "joint_meas"}
    for t, op in _schedule_ops(doc):
        if op["kind"] == CORRIDOR_KIND:
            owner_name, _q = corridor_owner(op_name(op))
            owner = owners.get(owner_name)
            if owner is None:
                pieces_bad.append(f"t{t} {op_name(op)}: owner {owner_name!r} not in the document")
                continue
            if op.get("group_targets"):
                crep = corridor_group_piece_report(op, owner, where.at(t), where.rotated_of)
            else:
                crep = corridor_piece_report(op, owner, where.at(t), where.rotated_of)
            pieces_bad.extend(f"t{t} {b}" for b in crep["bad"])
            continue
        if op["kind"] != "joint_meas":
            continue
        rep = piece_report(op, where.at(t), where.rotated_of)
        unspecified += int(rep["unspecified"])
        pieces_bad.extend(f"{op_name(op)} t{t}: {b}" for b in rep["bad"])
    kept = kept_cell_report(doc, where=where)
    # counters for the --detailed-log line: second-section corridors, how many landed
    # later than the slice after their owner, and the largest such gap
    offsets = [
        int(op.get("slice_offset") or 0)
        for _t, op in _schedule_ops(doc)
        if op["kind"] == CORRIDOR_KIND
    ]
    return {
        "pieces_bad": pieces_bad,
        "pieces_unspecified": unspecified,
        "kept": kept,
        "corridors": len(offsets),
        "corridors_deferred": sum(1 for o in offsets if o > 1),
        "corridor_max_slices": max(offsets, default=0),
    }


def _check_phase_b(doc: dict[str, Any], *, strict: bool, where: "_PatchLookup | None" = None) -> dict[str, int]:
    """The two-step-leg lattice checks.  ``strict`` refuses the route on any bad piece
    or invalid kept cell; either way the counts are returned for the --detailed-log line."""
    rep = phase_b_report(doc, where=where)
    # NOTE: a HOLE (the region wraps round a cell it does not merge) is a known router
    # geometry defect; it is counted and reported, not refused, until the router stops
    # making them.
    holes = [b for b in rep["pieces_bad"] if "hole" in b]
    bad = [b for b in rep["pieces_bad"] if "hole" not in b]
    counts = {
        "pieces_bad": len(bad),
        "holes": len(holes),
        "pieces_unspecified": int(rep["pieces_unspecified"]),
        "kept_legs": int(rep["kept"]["legs"]),
        "kept_invalid": int(rep["kept"]["invalid"]),
        "corridors": int(rep["corridors"]),
        "corridors_deferred": int(rep["corridors_deferred"]),
        "corridor_max_slices": int(rep["corridor_max_slices"]),
    }
    if strict:
        if bad:
            raise ValueError(
                f"{len(bad)} merged piece(s) are not one logical qubit; first: {bad[0]}"
            )
        if rep["kept"]["invalid"]:
            raise ValueError(
                f"{rep['kept']['invalid']} of {rep['kept']['legs']} two-step kept cells are "
                f"not valid ancillas; reasons {rep['kept']['reasons']}; e.g. {rep['kept']['examples'][:2]}"
            )
    return counts


def _check_flow_order(doc: dict[str, Any], ir: dict[str, Any]) -> dict[str, int]:
    """``--pauli-flow``: every magic-state injection lands STRICTLY after the ones its
    measurement angle depends on.

    Measuring ``v`` applies X on ``g(v)`` and Z on ``Odd(g(v))``; either shifts a later
    non-Clifford vertex's angle, so that vertex cannot be measured until ``v``'s outcome
    is known.  The layering is built against that order; this checks that the ROUTED
    schedule still has it, since the router fixes the final order.

    An IR block with no document block REFUSES rather than skipping: a dropped key is
    exactly the bug this must catch.  The DIGEST makes the variant claim real: focused
    and non-focused gflow often give identical layers and differ in their correction
    sets, so a label alone cannot detect a swap.

    NOTE: a Clifford-measured source vertex shifts later angles too, but it has no
    ``phase_`` op to date, so those pairs are counted in ``flow_pairs_no_op``, not checked.
    """
    flow = (ir.get("layering") or {}).get("pauli_flow")
    claimed = doc.get("pauli_flow")
    if flow is None:
        if claimed is not None:
            raise ValueError(
                f"schedule claims a Pauli-flow order ({claimed!r}) that its IR does not "
                f"have -- the document does not belong to this IR"
            )
        return {}
    if claimed is None:
        raise ValueError(
            f"IR was layered against the {flow['variant']!r} Pauli-flow order "
            f"(digest {flow['digest'][:12]}) but the schedule document carries no "
            f"pauli_flow block, so nothing downstream can tell which order it respects"
        )
    for key in ("variant", "digest"):
        if claimed.get(key) != flow[key]:
            raise ValueError(
                f"schedule pauli_flow {key}={claimed.get(key)!r} does not match the IR's "
                f"{flow[key]!r} -- a schedule ordered for one gflow variant is wrong "
                f"under a control layer applying the other's corrections"
            )
    if not flow.get("enforced") and _flow_record.has_pairs(flow):
        # enforced=false is fine with no dependencies (a Clifford circuit); with some it
        # means an order was recorded but never applied
        raise ValueError(
            f"IR carries {_flow_record.pair_count(flow)} Pauli-flow dependencies with "
            f"enforced=false: the order was recorded but never applied, so the "
            f"schedule's provenance would overstate what it respects"
        )

    op_of = flow["op_of"]
    when: dict[str, int] = {}
    for t, op in _schedule_ops(doc):
        if str(op.get("kind") or "") != "phase_meas":
            continue
        name = record_base(op_name(op))
        # one injection, one slice: a split phase op would make its slice ambiguous
        if when.setdefault(name, t) != t:
            raise ValueError(
                f"phase op {name} appears at both t{when[name]} and t{t}; a magic-state "
                f"injection this check can order must land in exactly one slice"
            )
    checked = no_op = 0
    # each endpoint's phase op and slice, looked up once per vertex rather than once per
    # pair (~10^7 pairs on a long Clifford+T circuit)
    node_op: dict[Any, tuple[str | None, int | None]] = {}
    for key, name in op_of.items():
        node_op[key] = (name, None if name is None else when.get(name))
    for v, us in _flow_record.sources(flow):
        src, ts = node_op.get(str(v), (None, None))
        for u in us:
            dst, td = node_op.get(str(u), (None, None))
            if src is None or dst is None:
                no_op += 1  # a Clifford source: no phase op to date (see the docstring)
                continue
            if ts is None or td is None:
                raise ValueError(
                    f"Pauli-flow dependency {src} -> {dst} names a phase op the schedule "
                    f"does not contain ({src if ts is None else dst}); the order covers a "
                    f"measurement that was never routed"
                )
            if td <= ts:
                raise ValueError(
                    f"Pauli-flow order violated: {dst} (t{td}) must be measured STRICTLY "
                    f"after {src} (t{ts}), whose outcome shifts its measurement angle "
                    f"[{flow['variant']} gflow]"
                )
            checked += 1
    return {"flow_pairs_checked": checked, "flow_pairs_no_op": no_op}


def _check_oriented_kinks(doc: dict[str, Any]) -> None:
    """Every ORIENTED kinked leg (``kink_path``, ``--kinked-legs``) is legal geometry:
    its cubes and pipes from the hub's region to the leg's patch, its contacts with its
    own op, and its t-1 cells free in slice t-1 (``postprocess.verify_kinks``)."""
    from shelob.postprocess.verify_kinks import check_kinks

    problems = check_kinks(doc)
    if problems:
        raise ValueError(f"{len(problems)} oriented-kink problem(s): " + "; ".join(problems[:8]))


def validate_routed_schedule(doc: dict[str, Any], ir: dict[str, Any]) -> dict[str, int]:
    """Run every check; raise ``ValueError`` on the first violation.  Returns the
    cap-label counts (``whole`` / ``mid-edge``), the lattice-check counts and the flow
    counts for the --detailed-log line.  The lattice checks are strict."""
    refuse_retired_keys(doc)  # one refusal for every retired feature's key (``schedule_doc``)
    # where each patch is, per slice: built once, read-only, shared by the geometric
    # checks; the cheaper indexes (``_schedule_ops`` and friends) are rebuilt per check
    where = _PatchLookup(doc)
    _check_idle_lines(doc, ir)
    _check_conservation(doc, ir)
    _check_patch_order(doc, ir)
    flow_counts = _check_flow_order(doc, ir)
    _check_reinits(doc, ir)
    _check_zx_records(doc, ir)
    _check_caps(doc)
    _check_settling_separation(doc)  # reads the cap runs _check_caps just proved contiguous
    _check_patch_positions(doc)
    _check_seam_faces(doc, where=where)
    _check_wall_cuts(doc)
    _check_fusion_mechanisms(doc)
    _check_oriented_kinks(doc)
    _check_cap_components(doc)
    label_counts = _check_cap_labels(doc, where=where)
    label_counts.update(_check_phase_b(doc, strict=True, where=where))
    label_counts.update(flow_counts)  # empty when the IR has no Pauli-flow order
    return label_counts
