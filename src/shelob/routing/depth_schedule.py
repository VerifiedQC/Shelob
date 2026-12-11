"""Native reader: a ``Depth_Layered_IR`` JSON -> router schedule items.

The depth IR (``shelob_zx.layered.to_layered_ir``) guarantees that every
operation's legs share one layer and every line is first-class, so each referenced
line maps straight onto a chip qubit: data lines at their track index, every other
operated line after them.

Nothing is silently dropped: an operation string that does not parse, a leg that
disagrees with ``operation_legs``, or a line label outside the contract raises.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from shelob.helpers.initialize_chip import (
    DEFAULT_INTERACTION_SEED,
    DEFAULT_PLACEMENT,
    initialize_chip,
    interaction_placement as _interaction_placement_strategy,
    placement_from_name,
)
from shelob.routing import kink as _kink
from shelob.shelob_zx import flow_record as _flow_record
from shelob.routing.concluding_merge_plan import DEFAULT_CONCLUDING_MERGE_PLAN
from shelob.helpers.routing_helper import qubit_cell_map
from shelob.routing.spider_batching import (
    DEFAULT_OP_ORDER,
    DEFAULT_ROUTE_LAYERING,
    OP_ORDER_MODES,
    order_layers_centre_first,
)
from shelob.routing.spider_router import DEFAULT_CONCLUDING_MAX_WAIT, route_spiders_until_done
from shelob.routing.spider_schedule import (
    NoOpBlock,
    PatchReset,
    PhaseMeas,
    ScheduleItem,
    Spider,
    SpiderLeg,
    is_s_gate_phase,
    leg_basis,
    phase_basis,
)

#: --kinked-legs / --split-stars defaults: both "on", the configuration the paper's
#: results were produced with (like --cut-lives, ``shelob_zx.pipeline``).  Each takes
#: "off" for its ablation arm.  These are the defaults of :func:`route_depth_file`
#: and of the ``shelob`` command line (``controller.main`` imports them).
DEFAULT_KINKED_LEGS = "on"
DEFAULT_SPLIT_STARS = "on"
#: --group-cross-legs default, "on".  One-flag-off ablation on 13 circuits of the
#: cut arm: without it the geomean timesteps rise 1.9% (ZX-verified in every run).
#: Steps aside under --concluding-merge-plan off unless it was asked for.
DEFAULT_GROUP_CROSS_LEGS = "on"

_JOINT_RE = re.compile(r"^(?P<op>\S+): joint_meas\[(?P<body>.+)\]$")
_NOOP_RE = re.compile(r"^(?P<op>\S+): no_op\[(?P<line>[a-z]+\d+|q\d+)\]$")
_RESET_RE = re.compile(
    r"^(?P<op>\S+): reset\[(?P<out>[a-z]+\d+|q\d+) -> (?P<in>[a-z]+\d+|q\d+)\]$"
)
# phase leaf: meas[meas_Z[q4], 1/4] -- gadget: meas[meas_X[s0], meas_Z[7/4]]
_PHASE_RE = re.compile(
    r"^(?P<op>\S+): meas\[meas_(?P<basis>[XZ])\[(?P<line>[a-z]+\d+|q\d+)\], "
    r"(?:meas_(?P<angle_basis>[XZ])\[(?P<angle_a>[^\]]+)\]|(?P<angle_b>[^,\]]+))\]$"
)
_LEG_RE = re.compile(r"^meas_(?P<basis>[XZ])\[(?P<line>[a-z]+\d+|q\d+)\]$")
_DATA_LINE_RE = re.compile(r"^q(\d+)$")


@dataclass(frozen=True)
class DepthScheduleInfo:
    """Chip-mapping facts derived while parsing a depth IR."""

    line_to_qubit: dict
    n_data: int
    num_qubits: int
    #: Chip tracks that carry the circuit's OUTPUT register and must never be
    #: deallocated: the lines the IR records an output link on (a data line whose
    #: output is chronological, an ancilla anchor, a renamed output's host). A data
    #: line whose output full_reduce moved onto another wire is NOT here.
    output_tracks: frozenset[int] = frozenset()
    #: Chip tracks whose FIRST patch life is fed by the circuit's input: the lines
    #: the IR records an input link on. A track NOT here starts fresh.
    input_tracks: frozenset[int] = frozenset()
    #: ``{(chip_index, chip_index): count}`` over unordered pairs -- how many
    #: operations name both tracks. The IR's own record of what merges with
    #: what, used by ``--interaction-placement``; empty dict means no operation
    #: joins two distinct tracks.
    interaction_weights: dict = field(default_factory=dict)
    #: ``{chip_index: frozenset of measurement bases}`` -- the union over every
    #: schedule item touching the track (every occupant, since basis class is a
    #: property of the TRACK: PatchReset never re-derives a patch's port sides).
    #: All-noop tracks appear with frozenset(). Re-derived from the schedule
    #: rather than persisted in the IR so there is one source of truth.
    track_bases: dict = field(default_factory=dict)
    #: ``{chip_index: (x_leg_count, z_leg_count)}`` over the same population --
    #: how hard each track leans on each basis, for placements that pick a
    #: section by majority use.
    track_basis_counts: dict = field(default_factory=dict)
    #: Tracks carrying at least one phase that must reach the chip perimeter:
    #: any non-S leaf rotation or any gadget-form phase. S/S-dagger rotations
    #: are realized in place on an adjacent patch and do NOT pin a track here.
    perimeter_tracks: frozenset[int] = frozenset()
    #: The route's register links (:func:`register_io`): which patch life receives each
    #: circuit input and delivers each output, with the IR's readout-side records. The
    #: router's tracker writes it as the schedule document's ``io`` block.
    register_io: dict | None = None
    #: ``--cut-lives``: ``{chip index: home chip index}`` for every TEMPORARY line
    #: (``lines[label]["temporary"]``).  Their indices are the block past the packed
    #: tracks; they get no cell at placement (``num_qubits`` excludes them) and are
    #: born on a free cell at their first operation (``routing.births``).
    temporary_tracks: dict = field(default_factory=dict)


def _interaction_weights(legs_of: dict, line_to_qubit: dict) -> dict:
    """Co-occurrence count per unordered pair of chip indices.

    Two lines interact when one operation names both -- that merge has to cross
    whatever chip distance separates them, so it is exactly the cost placement
    should be minimising. Legs on the same track (a line handing its patch to a
    later occupant) contribute nothing: they are already one patch."""
    weights: dict[tuple[int, int], int] = {}

    def add(a: int, b: int) -> None:
        weights[(a, b)] = weights.get((a, b), 0) + 1

    for legs in legs_of.values():
        qubits = sorted({line_to_qubit[leg["line"]] for leg in legs
                         if leg["line"] in line_to_qubit})
        for i, a in enumerate(qubits):
            for b in qubits[i + 1:]:
                add(a, b)
    return weights


def boundary_lines(lines: dict, side: str) -> set[str]:
    """Labels of the lines the IR records a ``side`` (input/output) boundary link on:
    the patches that receive a circuit input / deliver a circuit output.  The one
    definition the router and ``postprocess.validate_routed`` both read."""
    if side not in ("input", "output"):
        raise ValueError(f"boundary side must be 'input' or 'output', got {side!r}")
    return {
        label
        for label, info in lines.items()
        if isinstance(info, dict) and any(link.get("side") == side for link in info.get("boundary", []))
    }


def _life_of_vertex(path: Path, label: str, info: dict, vertex: int | None, side: str) -> int:
    """Which patch life of line ``label`` holds ``vertex`` (0 on a line that never breaks).

    An input can only feed a line's FIRST life and an output only leave its LAST one --
    a later life starts fresh, an earlier one is read out -- so a link anywhere else is
    a corrupt IR. A bare identity wire's link names no vertex: it sits on the first
    (input) or last (output) life by the same rule.
    """
    segments = info.get("segments") or ()
    if len(segments) < 2:
        return 0
    last = len(segments) - 1
    if vertex is None:
        return 0 if side == "input" else last
    found = [i for i, seg in enumerate(segments) if int(vertex) in {int(v) for v in seg}]
    if len(found) != 1:
        raise ValueError(
            f"{path}: line {label!r}'s {side} link names vertex {vertex}, which lies in "
            f"{len(found)} of its {len(segments)} segments"
        )
    expected = 0 if side == "input" else last
    if found[0] != expected:
        raise ValueError(
            f"{path}: line {label!r}'s {side} link names vertex {vertex} in life {found[0]}, "
            f"but an {side} can only be on life {expected}"
        )
    return found[0]


def register_io(path: Path, doc: dict, line_to_qubit: dict) -> dict:
    """The schedule document's ``io`` block, read off a depth IR (fail loud).

    ``links``: one entry per boundary link the IR records (``assert_register_recorded``
    has checked every holder owns a chip qubit): ``side``, the register ``slot`` it
    fills or reads, the ``line`` holding it, that line's chip qubit ``q`` and patch
    ``life``, and ``vertex`` -- the spider the boundary attaches to (through an
    H_BOX), None for a bare identity wire. With the records' ``zx_legs`` this is what
    ``translation.lives`` tells input and output lives from prepared and read-out ones.

    Carried verbatim beside it, because a schedule -> ZX comparison needs them and
    they are facts about the register rather than any moment of the route: the IR's
    ``hadamard_frame`` (None when the IR has none), ``pauli_frame`` (the vertices
    whose phase carries a pi no record routes; None without ``--track-pauli-phases``),
    ``permutations`` and ``pruned_lines``.
    """
    links = []
    for label, info in sorted(doc["lines"].items()):
        if not isinstance(info, dict):
            continue
        for link in info.get("boundary", []):
            side = str(link.get("side"))
            vertex = None if link.get("vertex") is None else int(link["vertex"])
            links.append({
                "side": side,
                "slot": str(link["data_line"]),
                "line": label,
                "q": int(line_to_qubit[label]),
                "life": _life_of_vertex(path, label, info, vertex, side),
                "vertex": vertex,
            })
    return {
        "links": links,
        "hadamard_frame": doc.get("hadamard_frame"),
        "pauli_frame": doc.get("pauli_frame"),
        "permutations": list(doc.get("permutations") or []),
        "pruned_lines": list(doc.get("pruned_lines") or []),
    }


def assert_register_recorded(path: Path, lines: dict, line_to_qubit: dict) -> None:
    """Every data line's input and output is recorded ONCE, on the line that holds it.

    The emitter records every boundary attachment (``to_layered_ir``'s boundary
    loop): on the data line itself when it is chronological, on an ancilla anchor
    when full_reduce moved it cross-wire, on the host wire of a renamed output.  So
    each tracked data line's register slot is named by exactly one input link and
    one output link somewhere in the IR.  Zero (an IR without the records) would make
    every data line fresh, and two means two patches claim one state; both fail loud.

    An IDLE data line owns no chip qubit but its register slot is real, so it is
    checked too; both its records sit on other lines.  Every record holder must own a
    chip qubit, or that register slot would be dropped silently."""
    named: dict[tuple[str, str], list[str]] = {}
    for label, info in lines.items():
        if not isinstance(info, dict):
            continue
        for link in info.get("boundary", []):
            named.setdefault((str(link.get("side")), str(link.get("data_line"))), []).append(label)
    for (side, data_line), holders in sorted(named.items()):
        patchless = sorted(holder for holder in holders if holder not in line_to_qubit)
        if patchless:
            raise ValueError(
                f"{path}: data line {data_line!r}'s {side} is recorded on line(s) {patchless}, "
                f"which own no chip patch; that register slot would be delivered by nothing"
            )
    idle = {label for label, info in lines.items() if isinstance(info, dict) and "idle" in info}
    for label in sorted(set(line_to_qubit) | idle):
        if not _DATA_LINE_RE.match(label):
            continue
        for side in ("input", "output"):
            holders = named.get((side, label), [])
            if len(holders) != 1:
                raise ValueError(
                    f"{path}: data line {label!r}'s {side} is recorded on {len(holders)} line(s) "
                    f"{sorted(holders)}; every circuit {side} lands on exactly one patch (an IR "
                    f"with none predates the explicit boundary records -- regenerate it)"
                )


def assert_idle_data_line(path: Path, label: str, info: dict, used: set[str]) -> None:
    """An ``idle`` line is a DATA line that holds nothing all run: no track, no node,
    no boundary of its own, and no operation leg.  Anything else carrying the marker
    is a corrupt IR, and giving it no patch would silently drop a state."""
    why = []
    if info.get("idle") is not True:
        why.append(f"its idle value is {info.get('idle')!r}, not true")
    if not _DATA_LINE_RE.match(label):
        why.append("it is not a data line")
    if "track" in info:
        why.append(f"it has track {info['track']}")
    if info.get("nodes"):
        why.append(f"it has nodes {info['nodes'][:6]}")
    if info.get("boundary"):
        why.append("a circuit input/output lands on it")
    if label in used:
        why.append("an operation names it")
    if why:
        raise ValueError(f"{path}: line {label!r} is marked idle but " + "; ".join(why))


def parse_depth_schedule(path: Path, ir: dict | None = None) -> tuple[list[ScheduleItem], DepthScheduleInfo]:
    """Parse a Depth_Layered_IR JSON into router schedule items (fail loud).

    ``ir`` is the file's already-parsed contents when the caller holds them (read only,
    never modified here); ``None`` reads ``path``.  ``path`` names the IR in every error.
    """
    doc = ir if ir is not None else json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("layers", "lines", "operation_legs"):
        if key not in doc:
            raise ValueError(f"{path}: depth IR is missing {key!r}")
    lines = doc["lines"]
    legs_of = doc["operation_legs"]
    node_order: dict = {}
    for label, info in lines.items():
        # The emitter (``shelob_zx.layered.to_layered_ir``) writes "nodes" for
        # every line unconditionally, so a missing list is a corrupt or stale
        # IR -- never default it to [].
        if "nodes" not in info:
            raise ValueError(
                f"{path}: line {label!r} has no 'nodes' list; the emitter always "
                f"writes it, so this IR is corrupt or stale -- regenerate it"
            )
        node_order[label] = {int(v): i for i, v in enumerate(info["nodes"])}

    # No "sharing" block means the default mode, so the STRICTER data-density check
    # applies: a stale IR stays loud rather than quietly permissive.
    shares_data = bool(doc.get("sharing", {}).get("data_qubits", False))
    line_to_qubit = _assign_chip_qubits(path, lines, legs_of, shares_data=shares_data)
    n_data = sum(1 for label in line_to_qubit if _DATA_LINE_RE.match(label))
    # Lines whose first life holds the circuit's input state: exactly the lines the
    # IR records an input link on, NOT every data line: when full_reduce moves an
    # input onto another wire it lands on an ancilla anchor, and the data line's
    # first spider starts fresh.
    assert_register_recorded(path, lines, line_to_qubit)
    input_lines = boundary_lines(lines, "input") & set(line_to_qubit)

    def make_leg(op_name: str, index: int, basis: str, label: str) -> SpiderLeg:
        meta = _leg_meta(path, legs_of, op_name, index, basis, label)
        vertex = int(meta["vertex"])
        reinit = _reinit_meta(path, op_name, meta)
        order = node_order[label].get(vertex)
        return SpiderLeg(
            qubit=line_to_qubit[label],
            meas=f"meas_{basis}",
            line_label=label,
            node_id=vertex,
            # Direct index: an unknown label already raised in
            # _assign_chip_qubits, so a KeyError here is a real regression and
            # must be loud, not papered over with an empty fallback.
            node_order=order,
            edit_kind=meta.get("kind"),
            hadamard=bool(meta.get("hadamard", False)),
            reinit=reinit,
            direct=_rejoin_meta(path, op_name, meta),
        )

    schedule: list[ScheduleItem] = []
    for layer_entry in sorted(doc["layers"], key=lambda entry: int(entry["layer"])):
        layer = int(layer_entry["layer"])
        for raw in layer_entry["operations"]:
            item = _parse_operation(
                path, raw.strip(), layer, make_leg, legs_of, line_to_qubit, node_order
            )
            schedule.append(item)
    _mark_patch_lives(schedule, lines)
    _mark_gadget_tips(schedule, doc.get("gadgets"), path)
    names = [item.name for item in schedule]
    parsed = set(names)
    # Names must be unique: the emitter derives them from vertex ids so a
    # duplicate means a corrupt/hand-edited IR -- and downstream, the router's
    # self-exclusion in the anticommuting guard matches partial continuations by
    # NAME, so two distinct ops sharing one name could mask a real X/Z conflict.
    if len(names) != len(parsed):
        dupes = sorted({n for n in parsed if names.count(n) > 1})
        raise ValueError(f"{path}: duplicate operation name(s): {dupes}")
    unparsed = sorted(set(legs_of) - parsed)
    if unparsed:
        raise ValueError(f"{path}: operation_legs entries never parsed: {unparsed}")
    # Tracks are shared, so this is fewer than the line count -- that reduction IS
    # the point: the chip is sized from the track count by the placement's own sizer.
    tracks = sorted(set(line_to_qubit.values()))
    if tracks != list(range(len(tracks))):
        raise ValueError(f"{path}: chip tracks are not contiguous 0..N: {tracks}")
    temporary_tracks: dict[int, int] = {}
    for label, entry in lines.items():
        if isinstance(entry, dict) and entry.get("temporary"):
            home = entry.get("home_line")
            if label not in line_to_qubit or home not in line_to_qubit:
                raise ValueError(f"{path}: temporary line {label!r} or its home {home!r} owns no track")
            temporary_tracks[line_to_qubit[label]] = line_to_qubit[home]
    packed = len(tracks) - len(temporary_tracks)
    if sorted(temporary_tracks) != list(range(packed, len(tracks))):
        raise ValueError(
            f"{path}: temporary tracks {sorted(temporary_tracks)} are not the block past the "
            f"{packed} packed tracks"
        )
    if any(home >= packed for home in temporary_tracks.values()):
        raise ValueError(f"{path}: a temporary line's home line is itself temporary")
    # The lines that deliver an output: exactly the recorded output links (a data line
    # whose output was moved onto another wire delivers nothing and may be freed).
    output_lines = boundary_lines(lines, "output") & set(line_to_qubit)
    # A line fed by a circuit input must be its track's FIRST occupant and a line
    # delivering an output its LAST: a handover reset INTO an input line would prepare
    # a fresh patch where the input should be, and one OUT of an output line reads the
    # output out early.  The emitter pins both (``tracks.input_pinned_lines`` /
    # ``output_pinned_lines``); an older IR can break the first.
    for item in schedule:
        if not isinstance(item, PatchReset):
            continue
        if item.incoming_line in input_lines:
            raise ValueError(
                f"{path}: {item.name} hands chip q{item.qubit} to {item.incoming_line}, which "
                f"receives a circuit input -- the input exists from the start of the run, so "
                f"that line must be its track's first occupant (IR written before input lines "
                f"pinned their track? regenerate it)"
            )
        if item.outgoing_line in output_lines:
            raise ValueError(
                f"{path}: {item.name} hands chip q{item.qubit} away from {item.outgoing_line}, "
                f"which delivers a circuit output -- that line must be its track's last occupant"
            )
    # Per-track basis usage, from the parsed items themselves (single source of
    # truth; the IR's operation strings were already cross-checked leg-by-leg
    # against operation_legs above). Seeded from ``tracks`` so an all-noop track
    # still appears -- with an empty class and zero counts.
    counts: dict[int, list[int]] = {t: [0, 0] for t in tracks}
    perimeter: set[int] = set()
    for item in schedule:
        if isinstance(item, Spider):
            for leg in item.legs:
                counts[leg.qubit][0 if leg_basis(leg) == "X" else 1] += 1
        elif isinstance(item, PhaseMeas):
            counts[item.qubit][0 if phase_basis(item) == "X" else 1] += 1
            if not is_s_gate_phase(item):
                perimeter.add(item.qubit)
        # NoOpBlock / PatchReset occupy a patch without measuring it: no basis.
    # A ``floating`` block or line comes from the removed --slotless-diagonals front
    # end; the router cannot birth patches, so refuse it rather than mis-route it.
    floating_labels = sorted(label for label, entry in lines.items() if isinstance(entry, dict) and entry.get("floating"))
    if floating_labels or doc.get("floating"):
        raise ValueError(
            f"{path}: IR marks line(s) {floating_labels[:6]} floating / carries a 'floating' block "
            f"(slotless diagonals, retired); regenerate it without --slotless-diagonals"
        )
    info = DepthScheduleInfo(
        line_to_qubit=line_to_qubit,
        n_data=n_data,
        num_qubits=packed,
        output_tracks=frozenset(line_to_qubit[l] for l in output_lines),
        input_tracks=frozenset(line_to_qubit[l] for l in input_lines),
        interaction_weights=_interaction_weights(legs_of, line_to_qubit),
        track_bases={
            t: frozenset(b for b, n in zip(("X", "Z"), c) if n) for t, c in counts.items()
        },
        track_basis_counts={t: (c[0], c[1]) for t, c in counts.items()},
        perimeter_tracks=frozenset(perimeter),
        register_io=register_io(path, doc, line_to_qubit),
        temporary_tracks=temporary_tracks,
    )
    return schedule, info


def _assign_chip_qubits(
    path: Path,
    lines: dict,
    legs_of: dict,
    *,
    shares_data: bool = False,
) -> dict:
    """Every OPERATED line -> a chip qubit, taken from its IR ``track``.

    Lines whose live ranges are disjoint share a track (``shelob_zx.tracks``), so
    this is many-to-one: a two-layer ancilla and a later one occupy the SAME chip
    patch, with a ``reset`` operation between them.  Lines no operation touches
    (absorbed gadget tips, H_BOX-only tracks) get no patch and carry no track.

    Data lines must own the first dense block of chip indices: placement is
    positional, so a gap would silently shift every wire.  An IDLE data line (no
    node, no boundary of its own, marked ``idle`` by the emitter) owns no patch: it
    is skipped, and the emitter packs the remaining data tracks densely around it.
    """
    used = {leg["line"] for legs in legs_of.values() for leg in legs}
    line_to_qubit: dict = {}
    untracked: list[str] = []
    for label, info in lines.items():
        if "idle" in info:
            # an IDLE data line (``to_layered_ir``'s ``idle_data_lines``): a register
            # slot whose input and output other lines deliver, so it owns no patch.
            # Checked before anything else so no line can carry the marker unchecked.
            assert_idle_data_line(path, label, info, used)
            continue
        # Data lines are pre-placed patches whether or not an operation names
        # them (except an IDLE one, above); everything else earns a patch by being
        # operated.
        if not (_DATA_LINE_RE.match(label) or label in used):
            continue
        if _DATA_LINE_RE.match(label) and not info.get("nodes") and not info.get("boundary"):
            raise ValueError(
                f"{path}: data line {label!r} holds nothing (no node, no boundary of its "
                f"own) but is not marked idle and would be given a patch; the IR predates "
                f"idle data lines -- regenerate it"
            )
        if "track" not in info:
            untracked.append(label)
            continue
        line_to_qubit[label] = int(info["track"])
    if untracked:
        raise ValueError(
            f"{path}: lines carry no 'track' field: {sorted(untracked)[:8]} -- the IR "
            f"was written before patch-reuse track assignment existed; regenerate it"
        )
    # Placement is positional, so data patches must own the first dense block of
    # chip indices.  They are NOT ``q<n> -> n``: ``remove_zero_node_wires`` can
    # delete an operation-free data wire, after which e.g. q0/q1/q2/q5 sit on chip
    # 0/1/2/3 and the label only records the source qubit.
    data_tracks = sorted(
        index for label, index in line_to_qubit.items() if _DATA_LINE_RE.match(label)
    )
    if not shares_data and data_tracks != list(range(len(data_tracks))):
        raise ValueError(
            f"{path}: data lines do not occupy the first dense block of chip "
            f"indices: {data_tracks}"
        )
    if shares_data and len(data_tracks) != len(set(data_tracks)):
        # Two data lines on ONE track would be two logical
        # qubits in one patch, which the emit-side disjointness proof forbids.
        raise ValueError(
            f"{path}: two data lines share a chip track: {data_tracks}"
        )
    stray = sorted(used - set(line_to_qubit))
    if stray:
        raise ValueError(f"{path}: operations reference unknown lines: {stray}")
    negative = sorted(label for label, index in line_to_qubit.items() if index < 0)
    if negative:
        # The router has no off-chip legs: every operated line is a patch.
        raise ValueError(f"{path}: lines carry a negative chip track: {negative[:8]}")
    return line_to_qubit


def _leg_meta(
    path: Path, legs_of: dict, op_name: str, index: int, basis: str, label: str
) -> dict:
    """The operation_legs record for one parsed leg, cross-checked (fail loud).

    The basis must match EXACTLY.  The no-op caller passes ``basis="noop"`` and
    the reset caller ``basis="reset"``, so each operation kind checks against
    its own record value; a blanket "accept noop anywhere" would let a
    ``joint_meas`` leg whose record says ``noop`` slip through with the routed
    basis taken from the operation string alone.
    """
    metas = legs_of.get(op_name)
    if metas is None or index >= len(metas):
        raise ValueError(f"{path}: {op_name} leg {index} missing from operation_legs")
    meta = metas[index]
    if meta["line"] != label or meta["basis"] != basis:
        raise ValueError(
            f"{path}: {op_name} leg {index} string says {basis}[{label}] but "
            f"operation_legs says {meta['basis']}[{meta['line']}]"
        )
    return meta


def _mark_patch_lives(schedule: list, lines: dict) -> None:
    """Stamp every leg with the patch life it sits on (``SpiderLeg.patch_life``).

    A line that never breaks carries no ``segments`` in the IR and gets no mark (it
    has one life).  The ``reinit`` note cannot answer "which life is this op on?": it
    marks only the first layer of a fresh life, not ops deeper into it.
    """
    life_of: dict[str, dict[int, int]] = {}
    for label, info in lines.items():
        if not isinstance(info, dict):
            continue
        segments = info.get("segments") or ()
        if len(segments) < 2:
            continue  # one life: no way to be on a different one
        life_of[label] = {
            int(v): index for index, seg in enumerate(segments) for v in seg
        }
    if not life_of:
        return
    for item in schedule:
        for part in getattr(item, "legs", None) or (item,):
            label = getattr(part, "line_label", None)
            vertex = getattr(part, "node_id", None)
            if label is None or vertex is None or label not in life_of:
                continue
            life = life_of[label].get(int(vertex))
            if life is None:
                # every operated vertex is a spider and every spider of a breaking
                # line is in one of its segments -- so an unplaced one is a corrupt
                # IR, and leaving it unmarked would read as the line's first life
                # (the ``zx_legs`` records take an unmarked leg for life 0)
                raise ValueError(
                    f"{item.name}: vertex {vertex} on line {label!r} lies in none of "
                    f"its {len(set(life_of[label].values()))} patch-life segments"
                )
            part.patch_life = life


def _mark_gadget_tips(schedule: list, gadgets: dict | None, path: Path) -> None:
    """Stamp every gadget-form phase with its absorbed tip's vertex (``PhaseMeas.tip_vertex``).

    The IR's ``gadgets`` block is the only place the tip is named (it has no line of
    its own), and it must agree exactly with the phase operations: one entry per
    gadget-form phase, the same tip colour, and the spine vertex the phase's leg sits
    on. Anything else is a corrupt or hand-edited IR.
    """
    gadgets = dict(gadgets or {})
    for item in schedule:
        if not isinstance(item, PhaseMeas) or item.angle_basis is None:
            continue
        entry = gadgets.pop(item.name, None)
        if entry is None:
            raise ValueError(f"{path}: gadget-form phase {item.name} has no 'gadgets' entry")
        if entry.get("angle_basis") != item.angle_basis or int(entry["spine_vertex"]) != item.node_id:
            raise ValueError(
                f"{path}: gadgets[{item.name!r}] = {entry} disagrees with the operation "
                f"(angle basis {item.angle_basis}, spine vertex {item.node_id})"
            )
        item.tip_vertex = int(entry["tip_vertex"])
    if gadgets:
        raise ValueError(f"{path}: 'gadgets' entries name no gadget-form phase: {sorted(gadgets)[:6]}")


def _rejoin_meta(path, op_name: str, meta: dict) -> bool:
    """The leg's ``rejoin`` marker (``--cut-lives``): ``"direct"`` or absent."""
    rejoin = meta.get("rejoin")
    if rejoin is None:
        return False
    if rejoin != "direct":
        raise ValueError(f"{path}: {op_name}: unknown rejoin mechanism {rejoin!r} on a leg")
    return True


def _reinit_meta(path: Path, op_name: str, meta: dict) -> dict | None:
    """The leg's wire timeline break (``shelob_zx.layered.REINIT_KEY``), checked.

    ``{"terminal": {"vertex", "basis"}, "init": {"vertex", "basis"}}`` -- the
    earlier patch life's readout and this life's preparation, both X/Z.  A
    half-recorded break is a corrupt IR, not a default.
    """
    note = meta.get("reinit")
    if note is None:
        return None
    for part in ("terminal", "init"):
        block = note.get(part) if isinstance(note, dict) else None
        if not isinstance(block, dict) or block.get("basis") not in ("X", "Z"):
            raise ValueError(
                f"{path}: {op_name} leg {meta.get('line')!r} carries a malformed "
                f"reinit {note!r}: {part} needs a vertex and an X/Z basis"
            )
        int(block["vertex"])
    return {
        "terminal": {"vertex": int(note["terminal"]["vertex"]), "basis": str(note["terminal"]["basis"])},
        "init": {"vertex": int(note["init"]["vertex"]), "basis": str(note["init"]["basis"])},
    }


def _parse_operation(
    path: Path,
    raw: str,
    layer: int,
    make_leg,
    legs_of: dict,
    line_to_qubit: dict,
    node_order: dict,
) -> ScheduleItem:
    joint = _JOINT_RE.match(raw)
    if joint is not None:
        legs = []
        for index, token in enumerate(joint.group("body").split(", ")):
            leg_match = _LEG_RE.match(token)
            if leg_match is None:
                raise ValueError(f"{path}: bad joint_meas leg {token!r} in {raw!r}")
            legs.append(
                make_leg(joint.group("op"), index, leg_match.group("basis"), leg_match.group("line"))
            )
        spider = Spider(name=joint.group("op"), legs=legs)
        spider.schedule_layer = layer
        return spider

    phase = _PHASE_RE.match(raw)
    if phase is not None:
        name = phase.group("op")
        label = phase.group("line")
        angle = phase.group("angle_a") or phase.group("angle_b")
        meta = _leg_meta(path, legs_of, name, 0, phase.group("basis"), label)
        vertex = int(meta["vertex"])
        item = PhaseMeas(
            name=name,
            qubit=line_to_qubit[label],
            meas=f"meas_{phase.group('basis')}",
            phase=angle.strip(),
            line_label=label,
            node_id=vertex,
            node_order=node_order[label].get(vertex),
            # non-None exactly for the gadget form (the absorbed tip's colour)
            angle_basis=phase.group("angle_basis"),
            reinit=_reinit_meta(path, name, meta),
        )
        item.schedule_layer = layer
        return item

    noop = _NOOP_RE.match(raw)
    if noop is not None:
        name = noop.group("op")
        label = noop.group("line")
        meta = _leg_meta(path, legs_of, name, 0, "noop", label)
        vertex = int(meta["vertex"])
        item = NoOpBlock(
            name=name,
            qubit=line_to_qubit[label],
            line_label=label,
            node_id=vertex,
            node_order=node_order[label].get(vertex),
            edit_kind=meta.get("kind"),
            reinit=_reinit_meta(path, name, meta),
        )
        item.schedule_layer = layer
        return item

    reset = _RESET_RE.match(raw)
    if reset is not None:
        name = reset.group("op")
        outgoing, incoming = reset.group("out"), reset.group("in")
        meta = _leg_meta(path, legs_of, name, 0, "reset", incoming)
        vertex = int(meta["vertex"])
        if line_to_qubit[outgoing] != line_to_qubit[incoming]:
            raise ValueError(
                f"{path}: {name} hands {outgoing} (chip q{line_to_qubit[outgoing]}) "
                f"to {incoming} (chip q{line_to_qubit[incoming]}) -- a reset is a "
                f"handover of ONE patch, so both lines must share a track"
            )
        item = PatchReset(
            name=name,
            qubit=line_to_qubit[incoming],
            outgoing_line=outgoing,
            incoming_line=incoming,
            line_label=incoming,
            node_id=vertex,
            node_order=node_order[incoming].get(vertex),
        )
        item.schedule_layer = layer
        return item

    raise ValueError(f"{path}: unrecognized operation line {raw!r}")

#entrypoint
def build_route_chip(
    info: DepthScheduleInfo,
    *,
    placement: str | None = None,
    interaction_placement: bool = False,
    interaction_placement_seed: str = DEFAULT_INTERACTION_SEED,
):
    """Resolve the placement strategy and build the routing chip for ``info``.

    Every consumer of a depth IR (the route, and tests that need its start chip)
    resolves placement here: any divergence would move data patches and silently
    change every ancilla route.
    """
    base_placement = (
        placement_from_name(placement) if placement is not None else DEFAULT_PLACEMENT
    )
    chip_placement = base_placement
    if interaction_placement:
        # Wraps whichever base was selected, not the module default: the wrapper is a
        # permutation, so it must permute the cells of the layout actually in use.
        chip_placement = _interaction_placement_strategy(
            info.interaction_weights, base_placement, interaction_placement_seed
        )
    # ``initialize_chip`` sizes the grid from the chosen placement's own sizer.
    chip = initialize_chip(
        num_qubits=info.num_qubits,
        placement=chip_placement,
    )
    return chip


def route_depth_file(
    depth_path: Path,
    *,
    ir: dict | None = None,
    stream: TextIO | None = None,
    schedule_tracker=None,
    interaction_placement: bool = False,
    interaction_placement_seed: str = DEFAULT_INTERACTION_SEED,
    placement: str | None = None,
    concluding_max_wait: int = DEFAULT_CONCLUDING_MAX_WAIT,
    concluding_merge_plan: str = DEFAULT_CONCLUDING_MERGE_PLAN,
    group_cross_legs: bool | None = None,
    route_layering: str = DEFAULT_ROUTE_LAYERING,
    kinked_legs: bool = DEFAULT_KINKED_LEGS == "on",
    split_stars: bool = DEFAULT_SPLIT_STARS == "on",
    max_timesteps: int | None = None,
    op_order: str = DEFAULT_OP_ORDER,
):
    """Parse a depth IR and route it; returns ``(chip, leftover)``.

    Every option defaults to the paper configuration, the ``shelob`` command line's
    defaults.  ``group_cross_legs`` ``None`` is the default (on), off under
    ``concluding_merge_plan="off"``, as on the command line.

    All lines are pre-placed chip patches; the router applies the front-layer
    barrier over single-layer operations.

    ``interaction_placement`` (``--interaction-placement``) assigns chip cells by how
    heavily lines interact instead of in track order
    (:func:`helpers.initialize_chip.interaction_placement`); it permutes the same
    cells, so chip dimensions are unchanged.  ``interaction_placement_seed`` picks
    where the permutation starts: ``"first"`` (default) at the lattice's top-left
    corner, ``"centre"`` in the middle.

    ``placement`` (``--placement``) names the chip architecture, overriding
    ``initialize_chip.DEFAULT_PLACEMENT_NAME``; ``None`` keeps the default.  Unlike
    ``interaction_placement`` it changes chip dimensions.

    ``op_order`` (``--op-order``, ``spider_batching.OP_ORDER_MODES``): the order
    each layer's operations are queued in.  ``"ir"`` (default) keeps the IR's;
    ``"centre"`` re-queues them hub-nearest-the-lattice-centre first
    (:func:`spider_batching.order_layers_centre_first`), keeping every pair on one
    patch in IR order.

    ``ir``: the IR already parsed by the caller (``parse_depth_schedule``).

    A route that finishes with operations stamps ``schedule_tracker`` with the IR's
    provenance (:func:`stamp_ir_provenance`), so the document it builds says which
    Pauli-flow order it was built against, as a command-line run's does.
    """
    if op_order not in OP_ORDER_MODES:
        raise ValueError(f"op_order must be one of {OP_ORDER_MODES}, got {op_order!r}")
    if group_cross_legs is None:
        group_cross_legs = DEFAULT_GROUP_CROSS_LEGS == "on" and concluding_merge_plan != "off"
    elif group_cross_legs and concluding_merge_plan == "off":
        raise ValueError("group_cross_legs plans one tree per group, so it needs "
                         "concluding_merge_plan 'on' or 'strict'")
    # --kinked-legs: one-step cross-class legs via a corridor kinked into t-1
    # (routing.kink); the router module reads the setting for this route.
    _kink.set_enabled(kinked_legs)
    if ir is None:
        ir = json.loads(Path(depth_path).read_text(encoding="utf-8"))
    schedule, info = parse_depth_schedule(depth_path, ir)
    if schedule_tracker is not None:
        # the document's ``io`` block
        schedule_tracker.io = info.register_io
    chip = build_route_chip(
        info,
        placement=placement,
        interaction_placement=interaction_placement,
        interaction_placement_seed=interaction_placement_seed,
    )
    if op_order == "centre":
        schedule = order_layers_centre_first(schedule, qubit_cell_map(chip))
    declared = frozenset(info.line_to_qubit.values())
    chip, leftover = route_spiders_until_done(
        chip,
        schedule,
        # Partial routing: a spider routes as many legs as it can this timestep,
        # COMMITS them (joint_meas <name>_p1, ...), and its remaining legs continue
        # next timestep within the same schedule layer (the front-layer barrier
        # includes actives), so a layer may span several timesteps.
        declared_qubits=declared,
        output_tracks=info.output_tracks,
        stream=stream,
        schedule_tracker=schedule_tracker,
        concluding_max_wait=concluding_max_wait,
        concluding_merge_plan=concluding_merge_plan,
        group_cross_legs=group_cross_legs,
        route_layering=route_layering,
        temporary_tracks=info.temporary_tracks,
        split_stars=split_stars,
        # None defers to the router's own default (``DEFAULT_MAX_TIMESTEPS``).
        **({} if max_timesteps is None else {"max_timesteps": max_timesteps}),
    )
    if (schedule_tracker is not None and not leftover
            and any(schedule_tracker.timestep_operations)):
        stamp_ir_provenance(schedule_tracker, ir)
    return chip, leftover


def stamp_ir_provenance(tracker, ir: dict) -> None:
    """Stamp a finished route's tracker with what its IR records, before the document
    is built (building writes these blocks).

    The ``--pauli-flow`` provenance, so the schedule alone says which order it was built
    against, and ZX_FAILED: the compile-time equivalence check did not pass but routing
    continued.  An incomplete or empty route is not stamped."""
    flow_block = (ir.get("layering") or {}).get("pauli_flow")
    if flow_block is not None:
        tracker.pauli_flow = {
            "variant": flow_block["variant"],
            "digest": flow_block["digest"],
            "enforced": flow_block["enforced"],
        }
        # grouped by producer (``flow_record``); a legacy flat record is grouped here
        tracker.flow_fixups = {"deps": list(_flow_record.sources(flow_block)),
                               "op_of": flow_block["op_of"]}
    zx_eq = ir.get("zx_equivalence")
    if zx_eq is not None:
        tracker.zx_equivalence = dict(zx_eq)
