"""Pack short-lived wires onto shared chip tracks (patch reuse).

A wire that has been measured out frees its patch, and a wire that has not
started yet can be initialised in the same place, so wires with disjoint live
ranges share one physical track.

This module owns only the packing arithmetic and never touches the ZX graph:
merging two wires in the model would shift every downstream ``layer_of`` and make
the two segments look same-wire, and there is no ZX edge between a measured-out
patch and the fresh qubit that replaces it. Only the wire -> patch mapping moves,
so the equivalence proof is unaffected.

Ranges are in FINAL (renumbered) layer space -- see ``to_layered_ir``, which drops
globally-empty layers.  A gap measured in raw layers could collapse to zero when
renumbered and destroy the reset window, so the caller must pack after renumbering.
"""

from __future__ import annotations

#: Layers that must separate two occupants of one track. The outgoing patch is
#: measured out and the incoming one initialised in the gap; ``to_layered_ir``
#: emits an explicit reset operation there, which also keeps the gap layer from
#: being dropped as "globally empty" by the renumbering.
DEFAULT_RESET_GAP = 1


def live_ranges(op_records: list[dict]) -> dict[str, tuple[int, int]]:
    """``{line: (first_layer, last_layer)}`` over every operation's legs.

    A line is live from its first operation to its last.  Lines no operation
    touches (absorbed gadget tips, H_BOX-only tracks) never appear, and get no
    patch downstream either -- ``_assign_chip_qubits`` skips them the same way.

    This is NOT the input to packing.  It answers "when does this line operate",
    which for a DATA wire is a strictly narrower question than "when does this line
    hold a patch" -- see ``residency_ranges``, which is what ``assign_shared_tracks``
    must be given.  Handing these ranges to the packer would give away a patch that
    still holds an output.
    """
    ranges: dict[str, tuple[int, int]] = {}
    for op in op_records:
        layer = op["layer"]
        for leg in op["legs"]:
            line = leg["line"]
            low, high = ranges.get(line, (layer, layer))
            ranges[line] = (min(low, layer), max(high, layer))
    return ranges


def residency_ranges(
    op_ranges: dict[str, tuple[int, int]],
    *,
    data_lines: set[str] | frozenset[str],
    input_lines: set[str] | frozenset[str],
    n_layers: int,
) -> dict[str, tuple[int, int]]:
    """Layers each line must OWN its patch -- not merely the layers it operates in.

    A DATA wire runs input boundary -> output boundary, so it owns its patch for the
    WHOLE run however its operations fall, including after its last operation.
    Ancilla, spine and tip wires are born and die inside the circuit, so for them
    residency is the operation range (``live_ranges``) -- unless a circuit input lands
    on them.

    ``input_lines`` (``input_pinned_lines``) are the lines the IR records an INPUT link
    on.  The input state exists from the start of the run, not from the layer the line
    first operates in, so such a line owns its patch from layer 0 to its last
    operation: it is always the first occupant of its track.  Its END is not pinned
    (the patch is reusable once the input is consumed); an output link pins that, via
    ``extend_to_end``.  Required, not defaulted: without it an input-fed ancilla can be
    packed behind another line, and the handover's reset then overwrites the input.
    An input line no operation names would hold the input nowhere -- that raises.

    Boundaries never reach here and cannot be consulted: ``_SKIP_LINE_TYPES`` strips
    them from ``lines[].nodes``, they never appear as an operation leg, and the
    renumbered layer space is built from operation layers alone -- an output
    boundary's raw layer is usually ``max(used) + 1`` and so has no image in the
    renumbering at all.  The wire's extent is therefore expressed as the final-space
    endpoints 0 and ``n_layers - 1``, never by looking a boundary's layer up.

    A data line that carries a spider but no operation also gets full residency.  An
    IDLE data line (no spider, no boundary of its own) is left out of ``data_lines`` by
    ``to_layered_ir`` and owns no patch.
    """
    if n_layers < 0:
        raise ValueError(f"n_layers must be >= 0, got {n_layers}")
    if n_layers == 0:
        # A model with no operations at all has no layer space to be resident IN, and
        # ``op_ranges`` is empty for the same reason. Return it untouched rather than
        # inventing the unsatisfiable (0, -1): a zero-operation IR is a real state that
        # to_layered_ir's own guards diagnose far better than a range error would
        # (test_same_wire_chords expects the dropped-edge failure, not this).
        return dict(op_ranges)
    resident = dict(op_ranges)
    for line in data_lines:
        resident[line] = (0, n_layers - 1)
    for line in sorted(set(input_lines) - set(data_lines)):
        if line not in resident:
            raise ValueError(
                f"line {line} receives a circuit input but no operation names it, so it "
                f"earns no chip patch and the input would be held nowhere"
            )
        resident[line] = (0, resident[line][1])
    return resident


def output_pinned_lines(lines_boundary: dict[str, list]) -> set[str]:
    """Lines whose patch must survive to readout, from their boundary links.

    An **output** link means the boundary sits at the END of that wire, so the
    patch has to still be there to deliver the output -- its live range runs to
    the last layer no matter when its final operation is.  An **input** link does
    not pin the end: once the input is consumed the patch is reusable (tof_3's
    ``a7``/``a8`` are both input-side, which is exactly what makes them reusable).
    It pins the START instead -- see ``input_pinned_lines``.  (This docstring used
    to say an input "only needs the patch at the layer the input lands, which the
    live range already covers"; it does not -- the input lands at the start of the
    run.)
    """
    return {
        label
        for label, links in lines_boundary.items()
        if any(link["side"] == "output" for link in links)
    }


def input_pinned_lines(lines_boundary: dict[str, list]) -> set[str]:
    """Lines whose patch must exist from layer 0, from their boundary links.

    An **input** link means the circuit's input state lands on that wire, and a
    circuit input exists before the run's first operation -- not at the layer the
    line first operates in.  So the patch must hold it from layer 0: the line is the
    first occupant of its track and never the incoming side of a handover, whose
    reset would prepare a fresh patch over the input.  ``residency_ranges`` applies
    the pin; ``assert_tracks_disjoint`` checks it.
    """
    return {
        label
        for label, links in lines_boundary.items()
        if any(link["side"] == "input" for link in links)
    }


def assign_shared_tracks(
    ranges: dict[str, tuple[int, int]],
    *,
    data_lines: dict[str, int],
    extend_to_end: set[str] | frozenset[str] = frozenset(),
    n_layers: int,
    gap: int = DEFAULT_RESET_GAP,
) -> tuple[dict[str, int], list[tuple[int, str, str, int]]]:
    """Pack lines onto tracks; returns ``(line_to_track, handovers)``.

    ``data_lines`` keeps its positional chip index (placement is positional and
    the ``q0..qN`` contiguity check depends on it) and never shares -- a data wire
    runs from its input boundary to its output boundary, so it is live throughout.
    Everything else is packed greedily by first-fit over start layer, which is
    optimal for interval graphs.  ``extend_to_end`` members are packed with their
    range stretched to the last layer.

    ``handovers`` is ``(track, outgoing_line, incoming_line, reset_layer)`` per
    reuse, with ``reset_layer`` strictly between the two occupants.
    """
    if gap < 0:
        raise ValueError(f"reset gap must be >= 0, got {gap}")
    effective = {
        line: (start, n_layers - 1 if line in extend_to_end else end)
        for line, (start, end) in ranges.items()
        if line not in data_lines
    }
    for line, (start, end) in effective.items():
        if not 0 <= start <= end < n_layers:
            raise ValueError(
                f"line {line} has live range {(start, end)} outside 0..{n_layers - 1}; "
                f"ranges must be in final renumbered layer space"
            )
    # start layer, then longest-first, then label: deterministic across runs
    order = sorted(effective, key=lambda line: (effective[line][0], effective[line][1], line))
    base = len(data_lines)
    track_end: list[int] = []
    track_occupant: list[str] = []
    line_to_track: dict[str, int] = dict(data_lines)
    handovers: list[tuple[int, str, str, int]] = []
    for line in order:
        start, end = effective[line]
        free = [i for i, prev_end in enumerate(track_end) if prev_end + gap < start]
        slot = free[0] if free else None
        if slot is None:
            track_end.append(end)
            track_occupant.append(line)
            slot = len(track_end) - 1
        else:
            handovers.append((base + slot, track_occupant[slot], line, track_end[slot] + 1))
            track_end[slot] = end
            track_occupant[slot] = line
        line_to_track[line] = base + slot
    return line_to_track, handovers


def assert_tracks_disjoint(
    line_to_track: dict[str, int],
    ranges: dict[str, tuple[int, int]],
    *,
    data_lines: set[str] | frozenset[str] = frozenset(),
    extend_to_end: set[str] | frozenset[str] = frozenset(),
    full_run_lines: set[str] | frozenset[str] = frozenset(),
    input_lines: set[str] | frozenset[str] = frozenset(),
    n_layers: int,
    gap: int = DEFAULT_RESET_GAP,
) -> None:
    """Fail loud if two lines sharing a track are ever live at once.

    Two occupants of one patch overlapping in time is not a scheduling
    inefficiency -- it is two logical qubits claiming the same physical patch, so
    it must never reach the router.

    ``data_lines`` names the lines that are placed POSITIONALLY: a data wire
    keeps its patch whether or not any operation touches it, so an unoperated
    data line legitimately has no live range and is skipped.  Any OTHER tracked
    line missing from ``ranges`` is impossible (non-data tracks are assigned
    FROM the live ranges), so it raises instead of being silently skipped.

    ``full_run_lines`` names the lines whose range must be the whole run -- every
    DATA line, per ``residency_ranges``.  This is the guard against an output loss at
    the emit side: the disjointness check below
    is only as strong as the ranges handed to it, and an op-derived data range
    passes it happily while describing a patch that has already been given away.
    Checking the ranges themselves is what makes the invariant hold by
    construction rather than by the caller having remembered to widen them.

    ``input_lines`` (``input_pinned_lines``) names the lines a circuit input lands
    on; their range must START at layer 0, for the same reason: a range starting at
    the first operation lets the packer put the line behind an earlier occupant, and
    the handover's reset then prepares a fresh patch over the input.
    """
    for line in sorted(full_run_lines):
        if line not in ranges:
            continue  # unoperated positional data line; the skip below owns it
        span = ranges[line]
        if span != (0, n_layers - 1):
            raise ValueError(
                f"line {line} must own its patch for the whole run 0..{n_layers - 1} "
                f"(it runs input boundary -> output boundary) but was given range "
                f"{span}; a patch released early no longer holds the state the "
                f"circuit is contracted to deliver"
            )
    for line in sorted(input_lines):
        if line not in ranges:
            if line in data_lines:
                continue  # unoperated positional data line: resident from the start
            raise ValueError(
                f"line {line} receives a circuit input but has no range, so it owns no "
                f"patch and the input would be held nowhere"
            )
        if ranges[line][0] != 0:
            raise ValueError(
                f"line {line} receives a circuit input but its range {ranges[line]} starts "
                f"after layer 0; the input exists from the start of the run, so the line "
                f"must own its patch from layer 0 (a handover onto it would reset the input away)"
            )
    by_track: dict[int, list[str]] = {}
    for line, track in sorted(line_to_track.items()):
        if line not in ranges:
            if line in data_lines:
                continue
            raise ValueError(
                f"track {track}: line {line} is tracked but has no live range "
                f"and is not a data line -- non-data tracks are assigned from "
                f"the live ranges, so this line cannot have earned a track"
            )
        by_track.setdefault(track, []).append(line)
    for track, members in sorted(by_track.items()):
        spans = sorted(
            (
                ranges[line][0],
                n_layers - 1 if line in extend_to_end else ranges[line][1],
                line,
            )
            for line in members
        )
        for (_, prev_end, prev), (start, _, line) in zip(spans, spans[1:]):
            if prev_end + gap >= start:
                raise ValueError(
                    f"track {track}: {prev} (ends layer {prev_end}) and {line} "
                    f"(starts layer {start}) share a patch without a {gap}-layer "
                    f"reset gap -- two logical qubits would occupy one patch"
                )
