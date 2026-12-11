"""Schedule -> ZX verifier ("E1" in printed output): does a routed schedule realise its circuit?

The pipeline proves the edited ZX model equal to the QASM circuit and saves the pruned
model beside the IR (``shelob_zx.model_store``).  This module closes the loop from the
other end: it builds a ZX diagram D from the routed schedule's RECORDS alone (patch
lives, joint windows, concluding merges, phases) and proves D equal to that saved model, and
to the circuit itself, up to a nonzero scalar.

D is the map on the branch where EVERY measurement outcome is +1, so no Pauli correction
applies; a correct protocol must be right there, so a mismatch is a real defect.
``zx_legs`` only label D's spiders and name the patch life an event sits on.  The other
branches belong to the Pauli frame and are not checked (assumption A-SIGN, on every
verdict).  NOTE: the frame table (rule R6, the concluding merge's readout-and-correction rule,
``frame_contract``) is incomplete: some target-flip drivers have no record
(``frame_contract.UNRECORDED_DRIVERS``).  And on the logical layer a two-step leg's K
copy IS the hub spider, so a correction placed on the wrong patch life is invisible
here.  A-SIGN can be retired only once R6 is complete and a check that resolves the
correction site agrees (stim, or a D that models the first-section merge as its own
parity spider; on the +1 branch that fuses back to today's diagram).

LOGICAL layer (``build_diagram(physical=False)``): every owner window is taken as a
NORMAL piece (two merge-type arcs, every member parallel), i.e. one hub-coloured spider
over the hub and the kept cells of its two-step legs.  This proves the router's LOGICAL
PLAN (which legs meet in which record, in which basis and order, with which
preparations, readouts, walls and phases) composes to the circuit; on its own every
verdict carries assumption A-NORMAL.  A joint-measurement leg is a two-step
(``horsman``) leg, a one-step ``kink`` or a ``direct`` rejoin; a document carrying a
removed mechanism (``split``, ``cap``, ``thread``) or a grown hub is refused
(``check_record_shapes``).

PHYSICAL layer (``build_diagram(physical=True)``): owner windows are judged by
``owner_windows`` and concluding-merge windows by ``concluding_windows``, this module's own arc
walk in the corridor's merge colour.  An oriented kinked leg (``--kinked-legs``) spans
slices t-1 and t, outside the arc walk's one slice: its path is judged by
``verify_kinks`` (cubes, pipes, the H, contacts, free t-1 cells) and, when legal, is one
parity over the hub and the kinked leg (assumption A-KINK).  The router validator's piece reports are kept only
as a differential that can lower a verdict (``_concluding_merge_crosscheck``).  It is an
independent implementation, not independent physics: it shares the colour model and the
boundary walker ``_pb_code_outline`` with the validator.  Every verdict rests on
A-CORNER (corner typing is not recorded), A-CLOSED (every contact with material outside
a window is a closed seam) and A-FOOTPRINT (no record's material overlaps a live patch
or another record's material in its slice, an open kept cell is untouched until its concluding
merge, and same-slice contacts on one patch use distinct faces).  NOTE: A-FOOTPRINT is
not checked here yet.  The assumption ids are listed in ``docs/ir/01_FIELDS.md``.

ORDERING layer (``flow_layer`` -> ``flow_order.check_flow``, always on): neither layer
above says anything about ORDER.  Through a Clifford that is fine, since a Pauli
byproduct stays Pauli and the frame can defer it.  At a T it is not: a Pauli pushed
through pi/4 becomes an S, so every outcome feeding the frame must be measured before
the injection.  The router enforces this unless ``--pauli-flow off`` (default ``focused``).
This layer reads the order off the SAVED MODEL's Pauli flow (``pyzx.gflow``,
``pauli=True``) under the arm the schedule was routed for (``flow_order.stamped_focus``),
compares it with the schedule's timesteps, and FAILS only where a violation feeds a
non-Clifford; a Clifford-stretch violation is counted, never failed.  Unlike the
physical layer it is promoted into the top-level verdict (FAIL/flow, ``_promote_flow``).
A flow whose only violations are RECORDED SAME-STEP (an injection in the slice its outcome
lands in, never before it, whose phase record names that outcome's concluding-merge bit in
``fixup_reads``) is ``PASS/same-step``: it qualifies a top-level PASS and exits 0.  An
unrecorded same-step dependency is FAIL/flow.
Every flow verdict carries its COVERAGE, because a blind check and a clean one print the
same word.  ``shelob-verify`` exits 1 on FAIL/flow, and an INCONCLUSIVE ordering layer
(over ``FLOW_MAX_VERTICES``, a refusal, an untimed dependency, an error) takes a PASS down
to that INCONCLUSIVE, so a schedule the layer never judged never verifies clean;
``--verify-zx`` during a compile is
informational and never changes a route or an exit status.

Fragments (colours are the recorded bases, wire edges plain):
  * a patch life is a wire: its preparation (a one-legged spider of the conjugate of its
    prep basis) or its input boundary, then one event spider per record touching it in
    TIME order, then its readout effect or its output boundary (a Hadamard edge when
    ``io.hadamard_frame`` lists the line);
  * a joint_meas record: the hub's event spider S; each distinct kept cell of a horsman
    leg opens a K wire at S -- the owner record's zx_leg for a two-step target is NOT an
    event, its seam is off at t;
  * a concluding_merge: a parity spider of colour conj(M) (M = merge type) joined to an
    M-coloured copy of K (whose wire comes from the owner's S, and which carries the
    readout effect) and to every target's event (a Hadamard edge when walled).  With two
    members the parity spider is an identity and this is a CNOT (horsman); a group
    (--group-cross-legs) is Litinski's X_K x prod X_Ti;
  * a phase: an event spider with the angle (leaf), or phase 0 plus a tip spider of the
    recorded ``angle_basis`` carrying the angle (gadget).

Equivalence (stage 2): G = M^dagger o D is full_reduced; bare wires pairing input k
with output k by plain edges, with a nonzero scalar, is PASS (the pipeline's recorded
proofs certify M unitary); any other bare wiring is FAIL/map.  Anything else is a
residue (stage 3): its exact matrix, by variable elimination, decides PASS or FAIL; one
too wide for its matrix can still be proved different (FAIL/map) by the trace test or a
basis probe, never passed; undecided, or out of time, is INCONCLUSIVE.  A model file
without a proof (--no-verify) leaves the model comparison INCONCLUSIVE/unsupported; the
circuit comparison and the physical layer do not rest on it.
Non-Clifford phases can block the reduction; they cannot fake a bare-wire PASS, and on the
residue route a PASS certifies the identity only to within the rounding bound it reports
(typically ~1e-13 relative): a genuine difference smaller than that would go unseen.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import signal
import sys
import time
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyzx as zx
from pyzx.utils import EdgeType, VertexType

from shelob.postprocess import flow_order
from shelob.postprocess.validate_routed import (
    _check_zx_records,
    _pb_code_outline,
    corridor_group_piece_report,
    corridor_kept_contacts,
    corridor_piece_report,
)
from shelob.shelob_zx.model_store import ir_matches, model_path_for, pruned_graph, read_model_file
from shelob.shelob_zx.passes import RENAMED_OUTPUT_FROM
from shelob.routing.cell_tags import xy_rc
from shelob.routing.record_names import corridor_owner
from shelob.routing.spider_schedule import S_GATE_ANGLES as _S_ANGLES
from shelob.translation.joint_meas_parse import legs_from_raw, parse_phase_raw
from shelob.translation.qasm_to_zx import load_qasm_circuit
from shelob.translation.seams import (
    ONE_STEP_CROSS_MECHANISMS,
    FUSION_MECHANISMS,
    ONE_STEP_MECHANISMS,
    TWO_STEP_MECHANISMS,
    caps_by_leg,
    conjugate,
    cuts_for,
    leg_mechanisms_of,
    op_name,
    corridor_group_seam,
    corridor_seam,
    patch_face_axis,
)

Coord = tuple[int, int]
LifeKey = tuple[int, str, int]

#: verdict strings, most to least conclusive
PASS = "PASS"
FAIL_MAP = "FAIL/map"
FAIL_ZERO = "FAIL/zero"
FAIL_RECORD = "FAIL/record"
FAIL_DEFECT = "FAIL/defect"
#: the ORDERING layer (``flow_order.check_flow``): an injection whose corrected angle depends
#: on an outcome the schedule measures no earlier.  Kept byte-identical to
#: ``flow_order.FAIL_FLOW`` -- the two are asserted equal below, so a rename cannot drift.
FAIL_FLOW = "FAIL/flow"
#: ``flow_order.PASS_SAME_STEP``: every violation is a recorded same-step one (the
#: injection's fix-up reads the bit; the ``fixup_reads`` record says which).  A PASS, qualified; asserted equal below.
PASS_SAME_STEP = "PASS/same-step"
#: the top-level verdicts ``shelob-verify`` exits 0 on
PASSING = (PASS, PASS_SAME_STEP)
INCONCLUSIVE_UNSUPPORTED = "INCONCLUSIVE/unsupported"
INCONCLUSIVE_UNMODELLED = "INCONCLUSIVE/unmodelled"
INCONCLUSIVE_UNDECIDED = "INCONCLUSIVE/undecided"

if (FAIL_FLOW, PASS, PASS_SAME_STEP) != (flow_order.FAIL_FLOW, flow_order.PASS, flow_order.PASS_SAME_STEP):  # not an assert: -O must not strip it
    raise RuntimeError("verify_zx and flow_order disagree about a verdict string")

#: What a FAIL/flow yields to.  A wrong map or malformed records is a more fundamental
#: finding than a right map in the wrong order, so those verdicts stand and the flow
#: failure is appended.  PASS and every INCONCLUSIVE become FAIL/flow: the ordering layer
#: concluded where the others did not.  The converse holds too (``_promote_flow``): an
#: INCONCLUSIVE ordering layer takes a PASS down to that INCONCLUSIVE.
_FLOW_YIELDS_TO = (FAIL_MAP, FAIL_ZERO, FAIL_RECORD, FAIL_DEFECT)

#: the model comparison (and the physical layer's fallback to it) without a recorded proof
UNCERTIFIED_MODEL = (
    INCONCLUSIVE_UNSUPPORTED,
    "the model file records no equivalence proof (compiled with --no-verify?): M^dagger o D = I "
    "would not give D = M, since M is not certified unitary",
)


class Refusal(Exception):
    """Raised while reading or building: the schedule cannot be judged, with a verdict."""

    def __init__(self, verdict: str, detail: str):
        super().__init__(detail)
        self.verdict = verdict
        self.detail = detail


@dataclass
class Report:
    """What E1 concluded, and everything that conclusion rests on."""

    verdict: str
    stage: str
    detail: str
    layer: str = "logical"
    assumptions: dict[str, int] = field(default_factory=dict)
    debts: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    #: the brief view's two Pauli-flow arms (``FLOW_ARMS``), filled only when ``verify`` was
    #: asked for both (``both_arms``); a view, never saved -- ``as_dict`` leaves it out, so
    #: the saved report is the same whichever view printed it.
    arms: dict[str, dict[str, Any]] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "stage": self.stage,
            "detail": self.detail,
            "layer": self.layer,
            "assumptions": dict(sorted(self.assumptions.items())),
            "debts": list(self.debts),
            "stats": dict(self.stats),
            "seconds": round(self.seconds, 3),
        }


# ------------------------------------------------------------------ the diagram


class _Diagram:
    """A pyzx graph plus, per spider, the model vertex it realises (or None)."""

    def __init__(self) -> None:
        self.g = zx.Graph()
        self.label: dict[int, int | None] = {}

    def spider(self, basis: str, phase: Fraction | int = 0, label: int | None = None) -> int:
        if basis not in ("X", "Z"):
            raise Refusal(FAIL_RECORD, f"not a basis: {basis!r}")
        v = self.g.add_vertex(VertexType.Z if basis == "Z" else VertexType.X, phase=Fraction(phase) % 2)
        self.label[v] = label
        return v

    def boundary(self, qubit: int, row: int) -> int:
        v = self.g.add_vertex(VertexType.BOUNDARY, qubit=qubit, row=row)
        self.label[v] = None
        return v

    def edge(self, a: int, b: int, *, hadamard: bool = False) -> None:
        if a == b or self.g.connected(a, b):
            # every fragment joins distinct, fresh vertices; a repeat is a builder bug
            raise RuntimeError(f"E1 builder joined {a} and {b} twice")
        self.g.add_edge((a, b), EdgeType.HADAMARD if hadamard else EdgeType.SIMPLE)


def _entry(e) -> tuple[int, str, int, int, str | None, int]:
    q, line, life, vertex, basis, pos = e
    return int(q), str(line), int(life), int(vertex), (None if basis is None else str(basis)), int(pos)


# ------------------------------------------------------------------ stage 0


def check_records(doc: dict[str, Any], ir: dict[str, Any]) -> None:
    """Stage 0: refuse what E1 cannot judge, and records that contradict themselves.

    Raises ``Refusal``.  The ``_check_zx_records`` contract (records vs IR, register
    links, lives, break bases) is the base; on top of it, a patch life that follows an
    earlier one on the same chip qubit must start at a record that performs the break
    -- a ``reinit`` on that qubit or a ``reset`` handover -- because D cuts the wire there
    and a cut the schedule never performs would let D match the model spuriously.
    """
    if "io" not in doc or "lives" not in doc:
        raise Refusal(
            INCONCLUSIVE_UNSUPPORTED,
            "the schedule has no io/lives blocks (routed by an older version) -- re-route it",
        )
    if doc["io"].get("hadamard_frame") is None:
        raise Refusal(
            INCONCLUSIVE_UNSUPPORTED,
            "--legacy-h-handling schedule: its IR drops every Hadamard by design, so it cannot equal the model",
        )
    try:
        _check_zx_records(doc, ir)
    except ValueError as exc:
        raise Refusal(FAIL_RECORD, f"record contract: {exc}") from exc
    starts: dict[tuple[int, str], set[int]] = {}
    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            name = op_name(op)
            kind = str(op["kind"])
            if kind not in ("joint_meas", "concluding_merge", "phase_meas", "no_op", "reset"):
                raise Refusal(INCONCLUSIVE_UNSUPPORTED, f"{name} at t{t}: record kind {kind!r}")
            if any(int(e[0]) < 0 for e in op.get("zx_legs") or ()):
                raise Refusal(INCONCLUSIVE_UNSUPPORTED, f"{name} at t{t}: a leg on an off-chip qubit")
            breaks = {int(r[0]) for r in op.get("reinit") or ()}
            if kind == "reset":
                breaks |= {int(e[0]) for e in op.get("zx_legs") or ()}
            for q in breaks:
                starts.setdefault((name, t), set()).add(q)
    by_q: dict[int, list[dict]] = {}
    for life in doc["lives"]:
        by_q.setdefault(int(life["q"]), []).append(life)
    for q, lives in by_q.items():
        for later in lives[1:]:
            start = later["start"]
            if start["kind"] != "prep" or q not in starts.get((start["op"], int(start["t"])), set()):
                raise Refusal(
                    FAIL_RECORD,
                    f"q{q}: {later['line']} life {later['life']} starts at {start.get('op')} (t{start['t']}) "
                    f"after an earlier life on the same patch, but no record there performs the break "
                    f"(no reinit on q{q}, no reset)",
                )
    check_record_shapes(doc)


def check_record_shapes(doc: dict[str, Any]) -> None:
    """Stage 0: the record shapes D's fragments presuppose.  Raises ``Refusal`` (FAIL/record).

    Only the hub is merged at t, so only the hub has a merge port; every leg is a
    two-step (horsman) leg naming exactly one kept cell, and its wall (if any) rides its
    concluding merge's corridor, so a joint_meas carries no ``h_blocks``.  A concluding merge must land
    after its owner, on the owner's kept cell, and name no leg but its targets (a removed
    grown-hub concluding merge also named the hub)."""
    owners: dict[str, tuple[int, dict]] = {}
    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            kind = str(op["kind"])
            name = op_name(op)
            where = f"{name} at t{t}"
            if kind == "joint_meas":
                legs = legs_from_raw(str(op["raw"]))
                if not legs:
                    raise Refusal(FAIL_RECORD, f"{where}: raw {op['raw']!r} lists no legs")
                hub_q = legs[0][0]
                try:
                    mech = leg_mechanisms_of(op)
                except ValueError as exc:
                    raise Refusal(FAIL_RECORD, f"{where}: {exc}") from exc
                ports: dict[int, list[Coord]] = {}
                for q, r, c in op.get("ports") or ():
                    ports.setdefault(int(q), []).append((int(r), int(c)))
                if not ports.get(hub_q):
                    raise Refusal(FAIL_RECORD, f"{where}: the hub q{hub_q} has no merge port")
                for q, m in mech.items():
                    if m in ONE_STEP_MECHANISMS:
                        # ``--kinked-legs`` kink / ``--cut-lives`` direct rejoin: seam ON at
                        # t, so exactly one port of its own, and no settling cap.
                        if len(ports.get(q, ())) != 1:
                            raise Refusal(FAIL_RECORD, f"{where}: {m} leg q{q} has "
                                          f"{len(ports.get(q, ()))} merge port(s), not 1")
                        if caps_by_leg(op).get(q):
                            raise Refusal(FAIL_RECORD, f"{where}: {m} leg q{q} names a kept cell; "
                                          f"a one-step kinked leg leaves no settling cap")
                        continue
                    if m not in TWO_STEP_MECHANISMS:
                        raise Refusal(FAIL_RECORD, f"{where}: leg q{q} is {m!r}, not a two-step leg")
                    if ports.get(q):
                        raise Refusal(FAIL_RECORD, f"{where}: {m} leg q{q} has {len(ports[q])} merge port(s); "
                                                   f"a two-step leg's seam is off at t, so only the hub has one")
                    if len(caps_by_leg(op).get(q) or ()) != 1:
                        raise Refusal(FAIL_RECORD, f"{where}: two-step leg q{q} does not name exactly one kept cell")
                region = {(int(r), int(c)) for r, c in op.get("region") or ()}
                for hq, hr, hc in op.get("h_blocks") or ():
                    hq, hcell = int(hq), (int(hr), int(hc))
                    # Only a one-step (kinked) leg carries its wall at t, on its own port
                    # inside the region; a two-step leg's H block rides its concluding_merge
                    # corridor.
                    if (mech.get(hq) not in ONE_STEP_MECHANISMS
                            or hcell not in ports.get(hq, ()) or hcell not in region):
                        raise Refusal(FAIL_RECORD, f"{where}: H block {hcell} on q{hq} -- a walled "
                                      f"two-step leg's H block rides its concluding_merge corridor "
                                      f"(deferred_walls)")
                for q in op.get("deferred_walls") or ():
                    if mech.get(int(q)) not in TWO_STEP_MECHANISMS:
                        raise Refusal(FAIL_RECORD, f"{where}: deferred wall on q{q}, which is not a two-step leg")
                if op.get("births"):
                    raise Refusal(FAIL_RECORD, f"{where}: a 'births' record (slotless diagonals, retired)")
                owners[name] = (t, op)
            elif kind == "concluding_merge":
                try:
                    owner, lead = corridor_owner(name)
                except ValueError as exc:
                    raise Refusal(FAIL_RECORD, f"{where}: {exc}") from exc
                if owner not in owners or owners[owner][0] >= t:
                    raise Refusal(FAIL_RECORD, f"{where}: its owner {owner} was not committed in an EARLIER slice")
                owner_op = owners[owner][1]
                targets = [int(x) for x in op.get("group_targets") or ()] or [lead]
                raw_q = {q for q, _b in legs_from_raw(str(op["raw"]))}
                if not set(targets) <= raw_q:
                    raise Refusal(FAIL_RECORD, f"{where}: targets q{targets} are not all legs of raw {op['raw']!r}")
                if raw_q - set(targets):
                    raise Refusal(FAIL_RECORD, f"{where}: raw {op['raw']!r} names q{sorted(raw_q - set(targets))} beside its "
                                               f"targets -- an R9 grown-hub concluding merge, retired")
                blocks = [int(b[0]) for b in op.get("h_blocks") or ()]
                deferred = {int(q) for q in owner_op.get("deferred_walls") or ()}
                # ``kept_hadamard``: the wall is the kept cell's time Hadamard, not a tile
                walled_far = bool(blocks) or bool(op.get("kept_hadamard"))
                if blocks not in ([], [lead]) or walled_far != (lead in deferred) or (blocks and op.get("kept_hadamard")):
                    raise Refusal(FAIL_RECORD, f"{where}: its H block q{blocks} disagrees with the owner's deferred walls q{sorted(deferred)}")
                if str(op.get("readout_basis") or "") not in ("X", "Z"):
                    raise Refusal(FAIL_RECORD, f"{where}: readout_basis {op.get('readout_basis')!r}")
            elif kind == "phase_meas":
                if parse_phase_raw(str(op["raw"])) is None:
                    raise Refusal(FAIL_RECORD, f"{where}: unreadable phase record {op['raw']!r}")


# ------------------------------------------------------------------ the logical diagram


@dataclass
class Built:
    diagram: _Diagram
    inputs: list[int]
    outputs: list[int]
    assumptions: Counter
    stats: Counter
    #: physical layer only: (severity, where, what).  Severity is "record" (malformed),
    #: "defect" (a shape a lattice simulation pins as failing), "unmodelled" (no pin either
    #: way), "modelled" (a non-normal window, modelled as such) or "assumed" (an assumption)
    findings: list[tuple[str, str, str]] = field(default_factory=list)
    #: Pauli frame handles (``frame_contract``).  ``bits``: the spider carrying each
    #: outcome that has one.  ``k_wires``: each owner's released K wire, where a release
    #: outcome would act and where no spider is modelled (on the logical layer the kept
    #: cell IS the hub spider).  ``life_chains``: each patch life's spiders in order, the
    #: only place a correction can land.
    bits: dict[tuple[str, str], int] = field(default_factory=dict)
    k_wires: dict[tuple[str, str], list[tuple[int, int]]] = field(default_factory=dict)
    life_chains: dict[LifeKey, list[int]] = field(default_factory=dict)


# ------------------------------------------------------------------ physical layer: window geometry

_STEP = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}
_OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e"}
_PERPENDICULAR = {"n": ("e", "w"), "s": ("e", "w"), "e": ("n", "s"), "w": ("n", "s")}


def _neighbour(cell: Coord, side: str) -> Coord:
    dr, dc = _STEP[side]
    return (cell[0] + dr, cell[1] + dc)


def _side_toward(cell: Coord, other: Coord) -> str | None:
    for side, (dr, dc) in _STEP.items():
        if (cell[0] + dr, cell[1] + dc) == other:
            return side
    return None


class _Geometry:
    """Where each patch is, and whether it is rotated, AS OF slice index t.

    Snapshots are taken after a slice's cleanup, so a patch consumed at t is already
    gone from snapshot t: the answer is its latest state at or before t.  Keyed by the
    slice's INDEX, like ``translation.lives`` (never the ``timestep`` fields).  The
    orientation comes off the per-timestep ``qubit_rot`` key, which the router no
    longer writes, and off a rotated birth (``births.rotated_births``): every other
    patch reads unrotated.
    NOTE: ``schedule_doc.refuse_retired_keys`` refuses ``qubit_rot``; this reader honours it."""

    def __init__(self, doc: dict[str, Any]):
        self.doc = doc  # the schedule, for checks that read other slices (oriented kinks)
        self._starts: dict[int, list[int]] = {}
        self._runs: dict[int, list[tuple[Coord, bool]]] = {}
        self._present: dict[int, set[int]] = {}
        from shelob.routing.births import rotated_births

        born_rotated = rotated_births(doc["timesteps"])  # a rotated birth keeps it for life
        for t, step in enumerate(doc["timesteps"]):
            rotated = step.get("qubit_rot") or {}
            for q, xy in (step.get("qubit_xy") or {}).items():
                self._present.setdefault(int(q), set()).add(t)
                state = (xy_rc(xy), bool(rotated.get(q)) or int(q) in born_rotated)
                runs = self._runs.setdefault(int(q), [])
                if not runs or runs[-1] != state:
                    runs.append(state)
                    self._starts.setdefault(int(q), []).append(t)

    def present(self, q: int, t: int) -> bool:
        """Is patch q in snapshot t itself?  (``state`` keeps a ghost of its last position.)"""
        return t in self._present.get(int(q), ())

    def state(self, q: int, t: int) -> tuple[Coord, bool] | None:
        runs = self._runs.get(int(q))
        if not runs:
            return None
        index = bisect_right(self._starts[int(q)], t) - 1
        return None if index < 0 else runs[index]


def _patch_face_colour(side: str, rotated: bool, walled: bool) -> str:
    """The boundary type of a patch's face in its OWN orientation (X on n/s unrotated),
    read in the H block's frame when the leg is walled."""
    colour = "X" if side in patch_face_axis("X", rotated) else "Z"
    return conjugate(colour) if walled else colour


def _components(cells: set[Coord]) -> list[set[Coord]]:
    out, seen = [], set()
    for start in sorted(cells):
        if start in seen:
            continue
        comp, stack = set(), [start]
        seen.add(start)
        while stack:
            cell = stack.pop()
            comp.add(cell)
            for side in _STEP:
                nb = _neighbour(cell, side)
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        out.append(comp)
    return out


def _arc_split(walk: list[tuple[Coord, str]], colours: list[str], merge_b: str) -> tuple[int, dict[tuple[Coord, str], int]]:
    """The boundary ``walk``'s maximal runs by colour: the number of merge arcs (runs of
    ``merge_b``) and the inert arc every inert face lies on.  Inert arc ids count the runs
    of both colours from the first colour change, so they are not contiguous; an all-inert
    boundary is arc 0, an all-merge one has no inert face."""
    conj_b = conjugate(merge_b)
    merge_arcs = sum(1 for i in range(len(walk)) if colours[i] == merge_b and colours[i - 1] != merge_b) or (
        1 if colours and all(c == merge_b for c in colours) else 0)
    arc_of: dict[tuple[Coord, str], int] = {}
    if len(set(colours)) == 1:
        if colours[0] == conj_b:
            for face in walk:
                arc_of[face] = 0
    else:
        first = next(i for i in range(len(walk)) if colours[i] != colours[i - 1])
        arc = -1
        for k in range(len(walk)):
            i = (first + k) % len(walk)
            if k == 0 or colours[i] != colours[i - 1]:
                arc += 1
            if colours[i] == conj_b:
                arc_of[walk[i]] = arc
    return merge_arcs, arc_of


def _fundamental_cycles(edges: list[tuple[tuple, int, int]]) -> list[list[tuple]]:
    """One parity per independent cycle of the member edges between inert arcs: a spanning
    forest in the order the edges are listed, and for every non-tree edge that edge plus
    the tree path between its ends (a self-loop is its own cycle: a projection)."""
    cycles: list[list[tuple]] = []
    # spanning forest in the order the edges were listed; one parity per non-tree edge
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree: dict[int, list[tuple[int, tuple]]] = {}
    for mid, a, b in edges:
        if find(a) != find(b):
            parent[find(a)] = find(b)
            tree.setdefault(a, []).append((b, mid))
            tree.setdefault(b, []).append((a, mid))
            continue
        # fundamental cycle: this edge plus the tree path a -> b
        path: list[tuple] = []
        if a != b:
            prev: dict[int, tuple[int, tuple] | None] = {a: None}
            queue = [a]
            while queue:
                x = queue.pop(0)
                if x == b:
                    break
                for y, via in tree.get(x, ()):
                    if y not in prev:
                        prev[y] = (x, via)
                        queue.append(y)
            x = b
            while prev[x] is not None:
                x, via = prev[x]
                path.append(via)
        cycles.append([mid] + path)
    return cycles


def _kept_cut_sides(cell: Coord, released: set[Coord], tips: dict[Coord, str], cut_partner) -> list[str]:
    """A kept cell's CUT faces after release: toward a released region cell, its tip face,
    or toward its exporter cut partner (``cuts_for``); every other face is a wall."""
    return [side for side in _STEP if _neighbour(cell, side) in released or tips.get(cell) == side
            or (cell, _neighbour(cell, side)) in cut_partner]


def owner_windows(op: dict[str, Any], t: int, geo: _Geometry) -> tuple[list[list[tuple]], list[tuple[str, str, str]]]:
    """The +1-branch parity structure of one joint_meas record, from its GEOMETRY.

    Returns ``(cycles, findings)``.  Each cycle is a list of member ids, ``("hub",)`` or
    ``("kept", cell)`` (a horsman leg's kept cell after the release), and stands for ONE
    parity spider of the hub's conjugate colour joined to a hub-coloured copy on every
    member it lists.

    Only the hub is merged at t (every leg's seam is off until its concluding merge), so the
    members are the hub and the kept cells.  A one-step FUSION leg (a ``--cut-lives``
    direct rejoin) is not a member: its merge fuses its copy with the hub's, a plain edge
    ``build_diagram`` draws itself, not a parity.  Per window (a 4-connected component of
    region cells) the code on the window plus the hub's patch is walked round its
    boundary (``_pb_code_outline``: only region-region and hub-to-port faces are merged;
    every other contact is a closed seam).  Each boundary face is coloured (region: the
    hub's conjugate, or the hub's colour on a recorded tip face; the hub: its own
    orientation) and split into merge arcs (hub colour) and inert arcs.  A member is an
    edge between the two inert arcs its hub-type logical ends on: the two faces
    perpendicular to the hub's port, or a kept cell's two walls (its two cut faces must
    lie opposite, across the wire).  One parity per fundamental cycle of a spanning forest
    over these edges is exactly "the product of the hub-type Paulis over every cycle is
    +1".  A normal window gives one cycle per member with the hub: the logical layer's
    single spider.

    Findings: "defect" for shapes pinned (by lattice simulation) as not realising their
    record (the hub ported on a face of the wrong type, a kept cell without two opposite
    cut faces or touching window material with a wall), "unmodelled" for shapes with no
    pin either way (holes, cuts, tips that are not a trunk end's kept cell).
    """
    name = op_name(op)
    where = f"{name} t{t}"
    findings: list[tuple[str, str, str]] = []
    legs = legs_from_raw(str(op["raw"]))
    hub_q, hub_b = legs[0]
    conj_b = conjugate(hub_b)
    mech = leg_mechanisms_of(op)
    region = {(int(r), int(c)) for r, c in op.get("region") or ()}
    # ``--kinked-legs``: an ORIENTED kink (``kink_path``) is a one-step cross-class leg
    # through slices t-1 and t.  Its geometry -- every cube and pipe from the hub's region
    # to the leg's port, the H block on a dip or rise, its contacts with the rest of the
    # op, its t-1 cells free -- is judged by ``verify_kinks`` from the schedule alone; a
    # legal path is one connected region, so ONE parity over the hub and the kinked leg
    # (rule R1 leaves the record no other two-step leg to share it).  The rest of the
    # region at t (the hub's side, the path's slice-t cells removed) is walked below as an
    # ordinary window with the hub as its member.
    kinked = sorted(q for q, m in mech.items() if m in ONE_STEP_CROSS_MECHANISMS)
    if kinked:
        if len(kinked) != 1 or not op.get("kink_path"):
            return [], [("unmodelled", where, f"{len(kinked)} kinked leg(s) without one oriented kink_path "
                                              f"(the retired un-oriented kink has no geometry model)")]
        from shelob.postprocess.verify_kinks import _check_one as _check_kink

        problems = _check_kink(geo.doc, op, t, geo)
        if problems:
            return [], [("defect", where, f"oriented kink: {p}") for p in problems]
        kink_cells_t = {(int(r), int(c)) for r, c, sl, _cube in op["kink_path"] if int(sl) == 0}
        kink_cycle = [("hub",), ("leg", kinked[0])]
        # The hub's side of the region is NOT a window of its own: it runs on into the path
        # through the attach face, so the whole region is one window whose parity is the
        # kink's.  What is left to judge here is the hub's end (``verify_kinks`` read the
        # region's cube off the hub's face, whatever its type): the hub is ported on a face
        # of the merge type, and the hub's side is one piece.
        hub_cell, hub_rot = geo.state(hub_q, t)  # ``_check_one`` has refused a missing patch
        (hub_port,) = [(int(r), int(c)) for pq, r, c in op.get("ports") or () if int(pq) == hub_q]
        side = _side_toward(hub_cell, hub_port)
        if side is None or _patch_face_colour(side, hub_rot, False) != hub_b:
            return [], [("defect", where, f"q{hub_q} meets the kink's region on its {side} face, "
                                          f"which is not of the merge type {hub_b}")]
        rest = region - kink_cells_t
        if len(_components(rest)) != 1:
            return [], [("unmodelled", where, f"the hub's side of a kinked leg's region is "
                                              f"{len(_components(rest))} pieces, not 1")]
        findings.append(("assumed", where, "A-KINK: an oriented kink's recorded cube walls (judged legal by "
                                           "verify_kinks) realise one parity over the hub and the kinked leg"))
        return [kink_cycle], findings
    ports: dict[int, list[Coord]] = {}
    for q, r, c in op.get("ports") or ():
        ports.setdefault(int(q), []).append((int(r), int(c)))
    caps = caps_by_leg(op)

    def home(q: int) -> tuple[Coord, bool]:
        state = geo.state(q, t)
        if state is None:
            raise Refusal(FAIL_RECORD, f"{where}: patch q{q} is not on the chip at t{t}")
        return state

    kept: dict[Coord, list[int]] = {}
    for q, m in mech.items():
        if m in TWO_STEP_MECHANISMS:
            for cell in caps.get(q) or ():
                kept.setdefault(cell, []).append(q)
    tips = {(int(r), int(c)): str(f) for r, c, f in op.get("tips") or ()}
    direct_legs = sorted(q for q, m in mech.items() if m in FUSION_MECHANISMS)
    # a walled direct leg's H block is its own port cell: its faces read in that frame
    walled_direct = {int(b[0]) for b in op.get("h_blocks") or ()} & set(direct_legs)
    material = region
    # the exporter cuts between adjacent kept cells of different legs (``cuts_for``): a
    # face toward a cut partner is a CUT face, not a wall touching material
    cut_partner = {(tuple(a), tuple(b)) for cut in cuts_for(op) for a, b in (cut["cells"], cut["cells"][::-1])}
    for cell, face in tips.items():
        if cell not in kept or _neighbour(cell, face) in material:
            findings.append(("unmodelled", where, f"tip face {cell}:{face} is not the free end of a trunk's kept cell"))
    if cuts_for(op):
        findings.append(("unmodelled", where, "the release cuts between adjacent kept cells (no pin for the cut semantics)"))

    cycles: list[list[tuple]] = []
    for window in _components(material):
        members: list[tuple[tuple, int, list[Coord]]] = []  # (id, q, port in this window)
        member_home: dict[Coord, tuple[int, list[Coord]]] = {}
        in_window = [p for p in ports.get(hub_q, ()) if p in window]
        if len(in_window) > 1:
            findings.append(("record", where, f"q{hub_q} has {len(in_window)} ports into one window"))
        elif in_window:
            cell, _rot = home(hub_q)
            members.append((("hub",), hub_q, in_window))
            member_home[cell] = (hub_q, in_window)
        # a ``direct`` rejoin leg (``--cut-lives``) is merged at t through its own port,
        # in the hub's basis: a member of the window like the hub, so the window's one
        # cycle (hub, leg) is the parity whose +1 branch fuses the two copies
        for dq in direct_legs:
            d_ports = [p for p in ports.get(dq, ()) if p in window]
            if len(d_ports) > 1:
                findings.append(("record", where, f"q{dq} has {len(d_ports)} ports into one window"))
            elif d_ports:
                cell, _rot = home(dq)
                members.append((("leg", dq), dq, d_ports))
                member_home[cell] = (dq, d_ports)
        code_cells = window | set(member_home)

        def is_seam(a: Coord, b: Coord) -> bool:
            if a in window and b in window:
                return True
            for x, y in ((a, b), (b, a)):
                if x in member_home and y in member_home[x][1]:
                    return True
            return False

        outline = _pb_code_outline(code_cells, is_seam)
        if len(outline) != 1:
            findings.append(("unmodelled", where, f"a window encloses a hole ({len(outline) - 1} extra boundary cycle(s))"))
            continue
        walk = outline[0]
        if any(cell in window and _neighbour(cell, side) in member_home for cell, side in walk):
            # a region wall back to back with a member's face it does not merge: a closed
            # seam (pocket), taken on trust
            findings.append(("assumed", where, "A-POCKET: a closed seam between window material and a member face"))

        def colour(cell: Coord, side: str) -> str:
            if cell in region:
                return hub_b if tips.get(cell) == side else conj_b
            q = member_home[cell][0]
            _c, rot = home(q)
            return _patch_face_colour(side, rot, q in walled_direct)  # the hub is never walled (seams)

        colours = [colour(cell, side) for cell, side in walk]
        merge_arcs, arc_of = _arc_split(walk, colours, hub_b)
        edges: list[tuple[tuple, int, int]] = []

        def member_edge(mid: tuple, q: int, cell: Coord, sides: list[str]) -> None:
            _c, rot = home(q)
            if len({("ns" if side in "ns" else "ew") for side in sides}) != 1:
                findings.append(("defect", where, f"q{q} is merged on faces {sides} of both axes"))
                return
            for side in sides:
                if _patch_face_colour(side, rot, q in walled_direct) != hub_b:
                    findings.append(("defect", where, f"q{q} meets the window on its {side} face, which is not of the merge type {hub_b}"))
                    return
            axis = sides[0]
            faces = [(cell, s) for s in _PERPENDICULAR[axis]]
            if any(f not in arc_of for f in faces):
                findings.append(("defect", where, f"q{q}'s logical does not end on inert boundary (faces {faces})"))
                return
            edges.append((mid, arc_of[faces[0]], arc_of[faces[1]]))

        for mid, q, member_ports in members:
            cell, _rot = home(q)
            sides = [_side_toward(cell, port) for port in member_ports]
            if None in sides:
                findings.append(("record", where, f"q{q}'s port(s) {member_ports} do not touch its patch {cell}"))
                continue
            member_edge(mid, q, cell, sides)
        released = {cell for cell in window if cell in region and cell not in kept}
        for cell in sorted(c for c in kept if c in window):
            cuts = _kept_cut_sides(cell, released, tips, cut_partner)
            walls_of = [side for side in _STEP if side not in cuts]
            if len(cuts) != 2 or _OPPOSITE[cuts[0]] != cuts[1]:
                findings.append(("defect", where, f"kept cell {cell} has cut faces {cuts}, not two opposite (R3)"))
                continue
            touching = [_neighbour(cell, side) for side in walls_of if _neighbour(cell, side) in material]
            if touching:
                findings.append(("defect", where, f"kept cell {cell}'s wall touches window material at {touching}"))
                continue
            faces = [(cell, side) for side in walls_of]
            if any(f not in arc_of for f in faces):
                findings.append(("defect", where, f"kept cell {cell}'s walls are not on inert boundary"))
                continue
            edges.append((("kept", cell), arc_of[faces[0]], arc_of[faces[1]]))
        pairs = {tuple(sorted((a, b))) for _mid, a, b in edges}
        if len(pairs) > 1 or any(a == b for _mid, a, b in edges):
            loops = [mid for mid, a, b in edges if a == b]
            findings.append(("modelled", where, (
                f"non-normal window: {merge_arcs} merge arcs, members on arc pairs {sorted(pairs)}"
                + (f", self-loop(s) {loops}" if loops else "")
                + " -- a product / projection, not one fusion spider")))
        cycles.extend(_fundamental_cycles(edges))
    if not any(p in material for p in ports.get(hub_q, ())):
        findings.append(("record", where, f"seamed leg q{hub_q} has no port on any window of the region"))
    for cell in kept:
        if cell not in region:
            findings.append(("record", where, f"kept cell {cell} is not region material"))
    return cycles, findings


def concluding_findings(op: dict[str, Any], owner: dict[str, Any], t: int, geo: _Geometry) -> list[tuple[str, str, str]]:
    """The VALIDATOR's judgement of one concluding-merge window, kept only as the validator side
    of ``_concluding_merge_crosscheck``: concluding merges are judged by this module's own arc walk
    (``concluding_windows``), and these findings are never forwarded.

    The validator's corridor piece reports require kept cell + corridor + target(s) to be
    one normal piece in the corridor's merge type (one boundary cycle; two runs of each
    colour, or k+1 for a group, each on its own patch), the targets contacted on their
    own-basis face, and the corridor leaving the kept cell across an exit face of the
    right class; ``corridor_kept_contacts`` forbids a second contact with the kept cell
    (KU-6).  A passing window is the logical layer's parity fragment (assumption
    A-CORRIDOR); a failing one is a defect."""
    where = f"{op_name(op)} t{t}"
    coord_of = lambda q: (state[0] if (state := geo.state(q, t)) is not None else None)
    rotated_of = lambda q: bool((state := geo.state(q, t)) is not None and state[1])
    try:
        if op.get("group_targets"):
            report = corridor_group_piece_report(op, owner, coord_of, rotated_of)
            seams = [corridor_group_seam(op, coord_of, owner, rotated_of)]
        else:
            report = corridor_piece_report(op, owner, coord_of, rotated_of)
            seams = [corridor_seam(op, coord_of, owner, rotated_of)]
    except ValueError as exc:
        return [("defect", where, f"concluding merge contact: {exc}")]
    out = [("defect", where, f"concluding-merge window: {bad}") for bad in report.get("bad") or ()]
    for seam in seams:
        if "exit_face" in seam and "corridor" in seam and "kept" in seam:
            extra = corridor_kept_contacts(seam)
            if extra:
                out.append(("defect", where, f"the corridor touches its kept cell again at {extra} (KU-6)"))
    return out or [("assumed", where, "A-CORRIDOR: concluding-merge window judged normal by its piece report")]


def _owner_release(owner: dict[str, Any]) -> tuple[str, dict[int, str], dict[int, str], set[Coord], dict[Coord, str], set]:
    """What a concluding merge inherits from its owner record: the hub basis B, the owner's leg
    bases and mechanisms, its RELEASED cells (region minus every two-step leg's kept
    cells), its tip faces and its exporter cut partners."""
    legs = legs_from_raw(str(owner["raw"]))
    hub_b = legs[0][1]
    omech = leg_mechanisms_of(owner)
    region = {(int(r), int(c)) for r, c in owner.get("region") or ()}
    kept_all = {cell for q, cells in caps_by_leg(owner).items() if omech.get(q) in TWO_STEP_MECHANISMS for cell in cells}
    tips = {(int(r), int(c)): str(f) for r, c, f in owner.get("tips") or ()}
    cut_partner = {(tuple(a), tuple(b)) for cut in cuts_for(owner) for a, b in (cut["cells"], cut["cells"][::-1])}
    return hub_b, dict(legs), omech, region - kept_all, tips, cut_partner


def _pinches(code: set[Coord]) -> list[tuple[Coord, Coord]]:
    """Corner-only contacts: every 2x2 block in which exactly the two cells of one
    diagonal are code.  The boundary walk passes such a corner twice.  No lattice
    simulation covers it; it is read as two pieces touching at a point, not joined
    (assumption A-PINCH)."""
    out = []
    for r, c in sorted(code):
        for dc in (1, -1):
            a, b = (r, c), (r + 1, c + dc)
            if b in code and (r + 1, c) not in code and (r, c + dc) not in code:
                out.append((a, b))
    return out


def _enclosed(code: set[Coord]) -> set[Coord]:
    """Non-code cells the code encloses: the background 8-flooded from outside the
    bounding box (one-cell margin) does not reach them.  EIGHT-connected: under A-PINCH two
    code cells meeting only at a corner are not joined there, so the background passes
    between them (a diagonal step adds nothing else -- if either cell beside it is
    background, two face steps already make it)."""
    rows = [r for r, _c in code]
    cols = [c for _r, c in code]
    r0, r1, c0, c1 = min(rows) - 1, max(rows) + 1, min(cols) - 1, max(cols) + 1
    seen = {(r0, c0)}
    stack = [(r0, c0)]
    while stack:
        cell = stack.pop()
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            nb = (cell[0] + dr, cell[1] + dc)
            if r0 <= nb[0] <= r1 and c0 <= nb[1] <= c1 and nb not in code and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1) if (r, c) not in code and (r, c) not in seen}


def _faces_accounted(code: set[Coord], is_seam, outline: list[list[tuple[Coord, str]]]) -> bool:
    """Every face of a code cell that is not a merged seam appears exactly once across the
    outline's cycles, and no merged face appears at all."""
    walked = Counter(face for cycle in outline for face in cycle)
    for cell in code:
        for side in _STEP:
            nb = _neighbour(cell, side)
            merged = nb in code and is_seam(cell, nb)
            if walked.get((cell, side), 0) != (0 if merged else 1):
                return False
    return len(walked) == sum(walked.values())


def concluding_windows(op: dict[str, Any], owner: dict[str, Any], t: int, geo: _Geometry, *,
                       t_owner: int | None = None) -> tuple[list[tuple], list[list[tuple]] | None, list[tuple[str, str, str]], Counter]:
    """The +1-branch parity structure of one CONCLUDING-MERGE window (a concluding_merge record at
    slice index ``t``), from its geometry, by this module's own arc walk in the corridor's
    merge colour M, independent of the validator's piece reports.

    Returns ``(members, cycles, findings, stats)``.  Members are ``("kept", K)`` (merged
    across its recorded exit face) and ``("target", q)`` (merged across its recorded
    port); a raw naming any other leg is a record finding.  Material is the corridor
    plus K; every other contact inside the code is a closed seam.  Faces: corridor cells
    conj(M) (the H cell too: it is read in the kept side's frame); K's cut faces (toward
    the owner's released cells, its tip, its cut partner) the owner hub basis B, its
    walls conj(B); a patch face by its own orientation, swapped beyond a wall.  A member is an edge between the inert arcs of its two faces perpendicular to
    its merged face, which must be of colour M.  Normal = ONE fundamental cycle holding
    every member: the logical layer's single parity.  ``cycles`` is None when a blocking
    finding (record / defect / unmodelled) leaves the window unjudged."""
    name = op_name(op)
    where = f"{name} t{t}"
    findings: list[tuple[str, str, str]] = []
    stats: Counter = Counter()
    owner_name, lead = corridor_owner(name)
    legs = dict(legs_from_raw(str(op["raw"])))
    targets = [int(x) for x in op.get("group_targets") or ()] or [lead]
    walled = bool(op.get("h_blocks"))
    hub_b, olegs, omech, released, tips, cut_partner = _owner_release(owner)
    if op.get("kept_hadamard"):
        # ``kept_hadamard``: a transversal H on K between the slices -- K's walls and cuts
        # are read in the conjugate frame, as an unwalled leg off a conjugate hub
        hub_b = conjugate(hub_b)
    members: list[tuple] = [("target", q) for q in targets]

    def blocked() -> bool:
        return any(sev in ("record", "defect", "unmodelled") for sev, _w, _x in findings)

    # ---- Stage A: the record against its owner and its geometry
    if set(legs) - set(targets):
        findings.append(("record", where, f"raw names q{sorted(set(legs) - set(targets))} beside its targets "
                                          f"(an R9 grown-hub concluding merge, retired)"))
        return members, None, findings, stats
    merge = {(conjugate(legs[q]) if walled else legs[q]) for q in targets if q in legs}
    if walled and len(targets) > 1:
        findings.append(("unmodelled", where, "a walled group concluding merge"))
    if len(merge) != 1 or any(q not in legs for q in targets):
        findings.append(("unmodelled" if len(merge) > 1 else "record", where, f"targets q{targets} have merge types {sorted(merge)}"))
        return members, None, findings, stats
    (m_b,) = merge
    kept_cells = {(int(k[1]), int(k[2])) for k in op.get("kept") or ()}
    if len(kept_cells) != 1:
        findings.append(("record", where, f"{len(kept_cells)} kept cells, not 1"))
        return members, None, findings, stats
    (k_cell,) = kept_cells
    members.insert(0, ("kept", k_cell))
    for q in targets:
        if legs[q] != olegs.get(q):
            findings.append(("record", where, f"q{q} is merged in {legs[q]} but was {olegs.get(q)!r} on {owner_name}"))
        mech = omech.get(q)
        if mech not in TWO_STEP_MECHANISMS:
            findings.append(("record", where, f"q{q} is {mech!r} on {owner_name}, not a two-step leg"))
        elif m_b != conjugate(hub_b):
            findings.append(("record", where, f"merge type {m_b} disagrees with q{q}'s {mech} leg off a {hub_b} hub"))
    readout = str(op.get("readout_basis") or "")
    if readout != conjugate(m_b):
        findings.append(("defect", where, f"kept cell read out in {readout!r}, not {conjugate(m_b)} (rule R6)"))
    ports: dict[int, list[Coord]] = {}
    for q, r, c in op.get("ports") or ():
        ports.setdefault(int(q), []).append((int(r), int(c)))
    cell_of: dict[int, tuple[Coord, bool]] = {}
    for q in targets:
        state = geo.state(q, t)
        if state is None:
            findings.append(("record", where, f"q{q} is not on the chip at t{t}"))
            continue
        cell_of[q] = state
        # snapshots follow each slice's cleanup: a member consumed at t may be gone from
        # snapshot t, but it must be IN snapshot t-1 (``state`` alone keeps ghosts)
        before = geo.state(q, t - 1) if t > 0 and geo.present(q, t - 1) else None
        if before is None:
            findings.append(("unmodelled", where, f"q{q} is not on the chip at t{t - 1}: a target born in its own merge slice"))
        elif geo.present(q, t) and before[0] != state[0]:
            findings.append(("unmodelled", where, f"q{q} moves from {before[0]} to {state[0]} within the merge slice"))
    for q in targets:
        if not ports.get(q):
            findings.append(("record", where, f"no merge port for q{q}"))
        elif len(ports[q]) > 1:
            findings.append(("defect", where, f"q{q} is contacted {len(ports[q])} times (KU-7)"))
    if blocked():
        return members, None, findings, stats
    region = [(int(r), int(c)) for r, c in op.get("region") or ()]
    material = set(region) | {k_cell}
    if len(set(region)) != len(region) or k_cell in region:
        findings.append(("record", where, "the corridor repeats a cell or contains its kept cell"))
    if len(_components(material)) != 1:
        findings.append(("record", where, "corridor + kept cell is not one 4-connected piece"))
    homes = [cell_of[q][0] for q in cell_of]
    if len(set(homes)) != len(homes) or any(h in material for h in homes):
        findings.append(("record", where, f"member patches {homes} overlap each other or the corridor"))
    exit_face = str(op.get("exit_face") or "")
    if exit_face not in _STEP:
        findings.append(("record", where, f"exit face {exit_face!r}"))
        return members, None, findings, stats
    across = _neighbour(k_cell, exit_face)
    port_of = {q: ports[q][0] for q in targets}
    if len(targets) == 1 and region:
        if region[0] != across or port_of[lead] != region[-1]:
            findings.append(("record", where, f"corridor {region[:1]}..{region[-1:]} does not run from across K's {exit_face} face to the port {port_of[lead]}"))
    elif len(targets) == 1:
        if walled or across != cell_of[lead][0] or port_of[lead] != k_cell:
            findings.append(("record", where, "a zero-length concluding merge whose target is not across K's exit face"))
    elif across not in material or any(p not in material for p in port_of.values()):
        findings.append(("record", where, "a group tree that does not start across K's exit face or misses a port"))
    for q, p in port_of.items():
        if _side_toward(cell_of[q][0], p) is None:
            findings.append(("record", where, f"q{q}'s port {p} does not touch its patch {cell_of[q][0]}"))
    if walled and (not region or [list(map(int, b[1:])) for b in op.get("h_blocks") or ()] != [list(region[-1])]):
        findings.append(("record", where, f"H block(s) {op.get('h_blocks')} are not the corridor's port cell"))
    if blocked():
        return members, None, findings, stats
    ku6 = [c for c in region if c != across and abs(c[0] - k_cell[0]) + abs(c[1] - k_cell[1]) <= 1]
    if ku6:
        findings.append(("defect", where, f"the corridor touches its kept cell again at {ku6} (KU-6)"))
        return members, None, findings, stats
    # after the second-contact check: a corridor bending back against K also forms a 2x2
    # block, and the pinned defect above should win over this unmodelled finding
    thick = [(r, c) for r, c in sorted(material) if {(r, c + 1), (r + 1, c), (r + 1, c + 1)} <= material]
    if thick:
        findings.append(("unmodelled", where, f"the corridor material is not thin: a full 2x2 block at {thick[0]} (pins cover thin trees only)"))
        return members, None, findings, stats
    cuts = _kept_cut_sides(k_cell, released, tips, cut_partner)
    if any((k_cell, _neighbour(k_cell, side)) in cut_partner for side in _STEP):
        findings.append(("unmodelled", where, f"kept cell {k_cell} has an exporter cut partner (no pin for the cut semantics)"))
    elif len(cuts) != 2 or _OPPOSITE[cuts[0]] != cuts[1]:
        findings.append(("defect", where, f"kept cell {k_cell} has cut faces {cuts}, not two opposite (R3)"))

    def k_colour(side: str) -> str:
        return hub_b if side in cuts else conjugate(hub_b)

    if k_colour(exit_face) != m_b:
        findings.append(("defect", where, f"the corridor leaves K through its {exit_face} face, of type {k_colour(exit_face)}, not the merge type {m_b} (KU-8)"))
    if blocked():
        return members, None, findings, stats

    # ---- Stage B: topology of the code
    patch_at = {cell_of[q][0]: q for q in cell_of}
    code = material | set(patch_at)

    def is_seam(a: Coord, b: Coord) -> bool:
        if a in material and b in material:
            return True
        for x, y in ((a, b), (b, a)):
            q = patch_at.get(x)
            if q is not None and q in port_of and y == port_of[q]:
                return True
        return False

    try:
        outline = _pb_code_outline(code, is_seam)
    except ValueError as exc:
        findings.append(("record", where, f"concluding-merge boundary walk: {exc}"))
        return members, None, findings, stats
    if not _faces_accounted(code, is_seam, outline):
        findings.append(("record", where, "the concluding-merge boundary walk does not account for every face once"))
        return members, None, findings, stats
    # Assumption A-PINCH: a corner-only contact is two pieces touching at a point, NOT
    # joined (a merge needs a shared face).  ``_pb_code_outline`` turns LEFT first, so it
    # hugs each cell's own corner and a pinch-closed ring is ONE boundary cycle, not a
    # hole; ``_enclosed`` floods through pinch points for the same reason.  A patch merges
    # only across its port, so a material corner is never joined through a patch either.
    for a, b in dict.fromkeys(_pinches(code) + _pinches(material)):
        kind = "-".join(sorted(("patch" if x in patch_at else "K" if x == k_cell else "corridor") for x in (a, b)))
        stats[f"concluding_pinch_{kind}"] += 1
        findings.append(("assumed", where, f"A-PINCH: a corner-only contact at {a}-{b} ({kind}) is read as two pieces touching at a point"))
    if len(outline) != 1:
        findings.append(("unmodelled", where, f"concluding-merge window encloses a hole ({len(outline) - 1} extra boundary cycle(s))"))
        return members, None, findings, stats
    ring = _enclosed(code)
    if ring:
        findings.append(("assumed", where, f"A-POCKET: concluding merge: a ring closed through a closed seam encloses {len(ring)} cell(s)"))

    # ---- Stage C: colours, arcs, member edges, cycles
    walk = outline[0]

    def colour(cell: Coord, side: str) -> str:
        if cell == k_cell:
            return k_colour(side)
        if cell in material:
            return conjugate(m_b)
        q = patch_at[cell]
        return _patch_face_colour(side, cell_of[q][1], walled and q in port_of)

    colours = [colour(cell, side) for cell, side in walk]
    _merge_arcs, arc_of = _arc_split(walk, colours, m_b)
    pockets: set[tuple[Coord, Coord]] = set()
    for cell, side in walk:
        nb = _neighbour(cell, side)
        if nb not in code or tuple(sorted((cell, nb))) in pockets:
            continue
        pockets.add(tuple(sorted((cell, nb))))
        kinds = {("patch" if x in patch_at else "K" if x == k_cell else "corridor") for x in (cell, nb)}
        if kinds == {"patch"}:
            stats["concluding_pocket_target_target"] += 1
            continue
        patch_side = next(((x, s) for x, s in ((cell, side), (nb, _OPPOSITE[side])) if x in patch_at), None)
        if patch_side is not None and "K" not in kinds and colour(*patch_side) != m_b:
            stats["concluding_pocket_target_inert"] += 1
            continue
        findings.append(("assumed", where, f"A-POCKET: concluding merge: a closed seam {cell}|{nb} ({'/'.join(sorted(kinds))})"))
    edges: list[tuple[tuple, int, int]] = []

    def member_edge(mid: tuple, cell: Coord, side: str) -> None:
        if colour(cell, side) != m_b:
            findings.append(("defect", where, f"{mid} meets the window on its {side} face, of type {colour(cell, side)}, not the merge type {m_b}"))
            return
        faces = [(cell, s) for s in _PERPENDICULAR[side]]
        if any(f not in arc_of for f in faces):
            findings.append(("defect", where, f"{mid}'s logical does not end on inert boundary (faces {faces})"))
            return
        edges.append((mid, arc_of[faces[0]], arc_of[faces[1]]))

    member_edge(("kept", k_cell), k_cell, exit_face)
    for q in targets:
        member_edge(("target", q), cell_of[q][0], _side_toward(cell_of[q][0], port_of[q]))
    if walled and len(region) == 1:
        findings.append(("assumed", where, "A-WALL-KSEAM: a one-cell walled corridor puts the H block against K's exit seam"))
    if t_owner is not None and op.get("slice_offset") is not None and int(op["slice_offset"]) != t - t_owner:
        stats["concluding_slice_offset_mismatch"] += 1
    if blocked():
        return members, None, findings, stats
    cycles = _fundamental_cycles(edges)
    if not (len(cycles) == 1 and set(cycles[0]) == set(members)):
        findings.append(("modelled", where, f"non-normal concluding-merge window: cycles {cycles} over members {members} -- a product / projection, not one parity"))
    return members, cycles, findings, stats


def _concluding_merge_crosscheck(op: dict[str, Any], owner: dict[str, Any], t: int, geo: _Geometry,
                          found: list[tuple[str, str, str]], stats: Counter) -> list[tuple[str, str, str]]:
    """Differential: the validator's corridor rules (``concluding_findings``) beside this
    module's own arc walk.  It can only LOWER a verdict: a window the validator flags but
    the arc walk passes becomes unmodelled ("the judges disagree"); the arc walk being
    stricter is only counted.  It never forwards the validator's findings."""
    validator = [f for f in concluding_findings(op, owner, t, geo) if f[0] != "assumed"]
    # a faithfully modelled non-normal window is the arc walk REJECTING normality, not passing it
    arc_blocks = any(sev in ("record", "defect", "unmodelled", "modelled") for sev, _w, _x in found)
    if validator and not arc_blocks:
        stats["concluding_judges_disagree"] += 1
        return [("unmodelled", validator[0][1], f"concluding-merge judges disagree: the validator says {validator[0][2]!r}, the arc walk passes it")]
    if arc_blocks and not validator:
        stats["concluding_arc_stricter"] += 1
    return []


def model_register(model: "zx.BaseGraph") -> tuple[list[str], list[str]]:
    """The register slot of each model input / output, in the model's own order."""

    def slot(b: int) -> str:
        origin = model.vdata(b, RENAMED_OUTPUT_FROM, None)
        if origin is not None:
            return f"q{int(origin)}"
        q = model.qubit(b)
        if int(q) != q:
            raise Refusal(FAIL_RECORD, f"model boundary {b} sits on a fractional track {q!r}")
        return f"q{int(q)}"

    return [slot(b) for b in model.inputs()], [slot(b) for b in model.outputs()]


def _partner(model: "zx.BaseGraph", b: int) -> int | None:
    """The spider a model boundary attaches to, through at most one H_BOX; None for a bare wire."""
    (n,) = tuple(model.neighbors(b))
    if model.type(n) == VertexType.H_BOX:
        (n,) = tuple(x for x in model.neighbors(n) if x != b)
    return None if model.type(n) == VertexType.BOUNDARY else int(n)


def build_diagram(doc: dict[str, Any], model: "zx.BaseGraph", *, physical: bool) -> Built:
    """D for the logical layer, or with ``physical`` each owner window's parity structure
    from its geometry (``owner_windows``).  Raises ``Refusal``."""
    d = _Diagram()
    assumptions: Counter = Counter()
    stats: Counter = Counter()
    findings: list[tuple[str, str, str]] = []
    geo = _Geometry(doc) if physical else None
    events: dict[LifeKey, list[tuple[int, int, int, str]]] = {}
    bits: dict[tuple[str, str], int] = {}
    k_wires: dict[tuple[str, str], list[tuple[int, int]]] = {}
    life_chains: dict[LifeKey, list[int]] = {}
    seq = 0

    def event(t: int, e, colour: str, phase: Fraction | int = 0) -> int:
        nonlocal seq
        q, line, life, vertex, basis, _pos = _entry(e)
        if basis != colour:
            raise Refusal(FAIL_RECORD, f"zx_leg {list(e)} at t{t}: recorded basis {basis} but the record measures {colour}")
        v = d.spider(colour, phase, label=vertex)
        events.setdefault((q, line, life), []).append((t, seq, v, colour))
        seq += 1
        return v

    owners: dict[str, dict[str, Any]] = {}
    pending_k: dict[tuple[str, Coord], dict[str, Any]] = {}

    for t, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            kind = str(op["kind"])
            name = op_name(op)
            zxl = {int(e[0]): e for e in op.get("zx_legs") or ()}
            if kind == "joint_meas":
                legs = legs_from_raw(str(op["raw"]))
                hub_q, hub_b = legs[0]
                try:
                    mech = leg_mechanisms_of(op)
                except ValueError as exc:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: {exc}") from exc
                if hub_q not in zxl:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: no zx_leg for the hub q{hub_q}")
                # a one-step (kinked) leg is walled by its H block -- the exporter conjugates
                # exactly the h_blocks cells, or, for an oriented kink, the H sits on its
                # dip or rise (``kink_hadamard``); a two-step leg's wall rides its corridor
                # (deferred_walls) and is realised, and counted, at its concluding merge
                walls = {int(b[0]) for b in op.get("h_blocks") or ()}
                if int(op.get("kink_hadamard", -1)) >= 0:
                    walls |= {q for q, m in mech.items() if m == "kink"}
                hub_ports = {(int(p[1]), int(p[2])) for p in op.get("ports") or () if int(p[0]) == hub_q}
                caps = caps_by_leg(op)
                s = event(t, zxl[hub_q], hub_b)
                member_vertex: dict[tuple, int] = {("hub",): s}
                walled_members: set[tuple] = set()
                kept_here: set[Coord] = set()
                for q, b in legs[1:]:
                    if q not in mech:
                        raise Refusal(FAIL_RECORD, f"{name} at t{t}: raw leg q{q} has no mechanism")
                    m = mech[q]
                    walled = q in walls
                    if walled:
                        assumptions["A-WALL"] += 1
                    if m in TWO_STEP_MECHANISMS:
                        stats[m] += 1
                        cells = caps.get(q) or []
                        if len(cells) != 1:
                            raise Refusal(FAIL_RECORD, f"{name} at t{t}: two-step leg q{q} has {len(cells)} kept cells, not 1")
                        cell = cells[0]
                        if cell in hub_ports:
                            # a kept cell on the hub's own port is a removed grown hub; refused
                            raise Refusal(FAIL_RECORD, f"{name} at t{t}: {m} leg q{q} keeps the hub's own port {cell} "
                                                       f"(an R9 grown hub, retired)")
                        kept_here.add(cell)
                        if ("kept", cell) not in member_vertex:
                            # physical: the kept cell's own hub-coloured copy (its conjugate
                            # preparation is absorbed); logical: the K wire leaves the hub spider
                            member_vertex[("kept", cell)] = d.spider(hub_b) if physical else s
                        slot = pending_k.setdefault((name, cell), {"attach": member_vertex[("kept", cell)], "legs": [], "t": t})
                        slot["legs"].append(q)
                        continue
                    if m not in ONE_STEP_MECHANISMS:
                        raise Refusal(FAIL_RECORD, f"{name} at t{t}: leg q{q} is {m!r}, neither two-step nor one-step")
                    # a one-step leg (kink, or a ``--cut-lives`` direct rejoin -- fusion-class,
                    # so its plain edge to the hub fuses the two copies): the leg's seam IS on
                    # at t, so it is an event of its own joined to the hub -- through its H
                    # block when walled
                    if q not in zxl:
                        raise Refusal(FAIL_RECORD, f"{name} at t{t}: no zx_leg for its {m} leg q{q}")
                    stats[m] += 1
                    v = event(t, zxl[q], b)
                    member_vertex[("leg", q)] = v
                    if walled:
                        walled_members.add(("leg", q))
                    if not physical:
                        # logical layer: the leg's copy joins the hub's directly; in the
                        # physical layer it joins through ``owner_windows``' parity -- for a
                        # FUSION leg (direct rejoin) a member of the window like the hub
                        d.edge(s, v, hadamard=walled)
                if physical:
                    cycles, found = owner_windows(op, t, geo)
                    findings.extend(found)
                    for cycle in cycles:
                        parity = d.spider(conjugate(hub_b))
                        for mid in cycle:
                            d.edge(parity, member_vertex[mid], hadamard=mid in walled_members)
                    stats["parities"] += len(cycles)
                if len(kept_here) >= 2:
                    assumptions["A-MULTIKEPT"] += 1
                owners[name] = {"hub_q": hub_q, "hub_basis": hub_b, "t": t, "op": op}
                stats["joint_meas"] += 1
            elif kind == "concluding_merge":
                owner, lead = corridor_owner(name)
                if owner not in owners or owners[owner]["t"] >= t:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: owner {owner} was not recorded in an earlier slice")
                targets = [int(x) for x in op.get("group_targets") or ()] or [lead]
                legs = dict(legs_from_raw(str(op["raw"])))
                if (set(zxl) | set(legs)) - set(targets):
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: names q{sorted((set(zxl) | set(legs)) - set(targets))} beside "
                                               f"its targets (an R9 grown-hub concluding merge, retired)")
                walled = bool(op.get("h_blocks"))
                if walled:
                    assumptions["A-WALL"] += 1
                if walled and len(targets) > 1:
                    raise Refusal(INCONCLUSIVE_UNMODELLED, f"{name} at t{t}: a walled group concluding merge")
                merge = set()
                for tq in targets:
                    if tq not in zxl:
                        raise Refusal(FAIL_RECORD, f"{name} at t{t}: no zx_leg for target q{tq}")
                    c = legs.get(tq)
                    merge.add(c if not walled else conjugate(c))
                if len(merge) != 1:
                    raise Refusal(INCONCLUSIVE_UNMODELLED, f"{name} at t{t}: targets of mixed merge type {sorted(merge)}")
                (mtype,) = merge
                # the module's own arc walk over the concluding-merge window, BEFORE any vertex: a
                # normal or unjudged window keeps the single parity at this exact point, so the
                # diagram is unchanged; a judged non-normal one gets one parity per cycle below
                concl = None
                if physical:
                    concl = concluding_windows(op, owners[owner]["op"], t, geo, t_owner=owners[owner]["t"])
                    findings.extend(concl[2])
                    stats.update(concl[3])
                    findings.extend(_concluding_merge_crosscheck(op, owners[owner]["op"], t, geo, concl[2], stats))
                    stats["concluding_parities" if concl[1] is not None else "concluding_unjudged"] += len(concl[1]) if concl[1] is not None else 1
                nonnormal = concl is not None and concl[1] is not None and not (len(concl[1]) == 1 and set(concl[1][0]) == set(concl[0]))
                parity = None if nonnormal else d.spider(conjugate(mtype))
                if parity is not None:
                    bits[(name, "merge_bit")] = parity
                concl_vertex: dict[tuple, int] = {}
                cells = {(int(k[1]), int(k[2])) for k in op.get("kept") or ()}
                if len(cells) != 1:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: {len(cells)} kept cells, not 1")
                (cell,) = cells
                slot = pending_k.pop((owner, cell), None)
                if slot is None:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: kept cell {cell} of {owner} is not an open K wire (consumed twice or never kept)")
                if sorted(slot["legs"]) != sorted(targets):
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: K {cell} was kept for q{sorted(slot['legs'])} but serves q{sorted(targets)}")
                if not op.get("region") and any(tuple(p[1:]) == cell for p in op.get("ports") or ()):
                    assumptions["A-LEN0"] += 1
                kc = d.spider(mtype)
                # ``kept_hadamard``: the kept cell's time pipe carries the leg's Hadamard
                kept_h = bool(op.get("kept_hadamard"))
                if kept_h:
                    assumptions["A-KEPT-H"] += 1
                d.edge(slot["attach"], kc, hadamard=kept_h)
                k_wires.setdefault((owner, "split_sign"), []).append((slot["attach"], kc))
                concl_vertex[("kept", cell)] = kc
                if parity is not None:
                    d.edge(parity, kc)
                readout = str(op.get("readout_basis") or "")
                if readout not in ("X", "Z"):
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: readout_basis {readout!r}")
                readout_v = d.spider(conjugate(readout))
                d.edge(kc, readout_v)
                bits[(name, "readout")] = readout_v
                for tq in targets:
                    v = event(t, zxl[tq], legs[tq])
                    concl_vertex[("target", tq)] = v
                    if parity is not None:
                        d.edge(parity, v, hadamard=walled)
                if nonnormal:
                    for cycle in concl[1]:
                        p = d.spider(conjugate(mtype))
                        for mid in cycle:
                            if mid not in concl_vertex:
                                raise RuntimeError(f"{name} at t{t}: concluding-merge cycle member {mid} has no vertex (builder bug)")
                            d.edge(p, concl_vertex[mid], hadamard=walled and mid[0] == "target")
                stats["concluding_merge"] += 1
                stats["group"] += int(len(targets) > 1)
            elif kind == "phase_meas":
                phase = parse_phase_raw(str(op["raw"]))
                if phase is None or len(zxl) != 1:
                    raise Refusal(FAIL_RECORD, f"{name} at t{t}: unreadable phase record {op['raw']!r}")
                (e,) = zxl.values()
                b = phase.basis
                angle = Fraction(phase.angle) % 2
                if op.get("angle_basis"):
                    v = event(t, e, b)
                    tip = d.spider(str(op["angle_basis"]), angle, label=int(op["tip_vertex"]))
                    d.edge(v, tip)
                    stats["gadget"] += 1
                else:
                    event(t, e, b, phase=angle)
                    stats["leaf_phase"] += 1
                    if angle in _S_ANGLES:
                        assumptions["A-SPATCH"] += 1
                assumptions["A-PHASE"] += 1
            elif kind == "reset":
                assumptions["A-RESET"] += 1
            # no_op is an identity on the logical level
    if pending_k:
        (owner, cell), slot = next(iter(pending_k.items()))
        raise Refusal(FAIL_RECORD, f"{len(pending_k)} K wire(s) never concluding-merged, e.g. {owner} cell {cell} (legs q{slot['legs']})")

    # ------------------------------------------------------------ the lives
    frame = (doc["io"].get("hadamard_frame") or {}).get("lines") or {}
    first: dict[str, int] = {}
    last: dict[str, tuple[int, bool]] = {}
    bare: dict[str, tuple[str, bool]] = {}
    for life in doc["lives"]:
        key = (int(life["q"]), str(life["line"]), int(life["life"]))
        evs = sorted(events.pop(key, []))
        for a, b in zip(evs, evs[1:]):
            if a[0] == b[0] and a[3] != b[3]:
                raise Refusal(FAIL_RECORD, f"q{key[0]} {key[1]}: two records measure it in {a[3]} and {b[3]} in one slice t{a[0]}")
        chain = [ev[2] for ev in evs]
        start, end = life["start"], life["end"]
        h_out = bool(int(frame.get(key[1], 0)) % 2)
        if start["kind"] == "prep":
            if start.get("basis") not in ("X", "Z"):
                raise Refusal(FAIL_RECORD, f"q{key[0]} {key[1]} life {key[2]}: preparation without a basis")
            chain.insert(0, d.spider(conjugate(start["basis"])))
        if end["kind"] == "readout":
            if end.get("basis") not in ("X", "Z"):
                raise Refusal(FAIL_RECORD, f"q{key[0]} {key[1]} life {key[2]}: readout without a basis")
            chain.append(d.spider(conjugate(end["basis"])))
        for a, b in zip(chain, chain[1:]):
            d.edge(a, b)
        life_chains[key] = list(chain)
        if start["kind"] == "input" and end["kind"] == "output" and not chain:
            bare[start["slot"]] = (end["slot"], h_out)
            continue
        if start["kind"] == "input":
            first[start["slot"]] = chain[0]
        if end["kind"] == "output":
            last[end["slot"]] = (chain[-1], h_out)
    if events:
        key = next(iter(events))
        raise Refusal(FAIL_RECORD, f"records touch q{key[0]} {key[1]} life {key[2]}, which the lives block does not list")

    # ------------------------------------------------------------ the register, in the model's order
    in_slots, out_slots = model_register(model)
    links = doc["io"]["links"]
    for side, bounds, slots in (("input", model.inputs(), in_slots), ("output", model.outputs(), out_slots)):
        if len(set(slots)) != len(slots):
            raise Refusal(FAIL_RECORD, f"the model's {side}s repeat a register slot: {slots}")
        by_slot = {str(link["slot"]): link for link in links if link["side"] == side}
        if set(by_slot) != set(slots):
            raise Refusal(FAIL_RECORD, f"{side} slots: model {sorted(slots)} vs schedule {sorted(by_slot)}")
        for b, slot in zip(bounds, slots):
            want = by_slot[slot]["vertex"]
            got = _partner(model, b)
            if want != got:
                raise Refusal(FAIL_RECORD, f"{side} {slot}: the schedule attaches it to vertex {want}, the model to {got}")
    inputs = [d.boundary(k, -1) for k in range(len(in_slots))]
    rows = 1 + max((d.g.row(v) for v in d.g.vertices()), default=0)
    outputs = [d.boundary(k, rows) for k in range(len(out_slots))]
    in_of = dict(zip(in_slots, inputs))
    out_of = dict(zip(out_slots, outputs))
    # --track-pauli-phases: a pi pushed off the diagram is a Pauli on a register wire,
    # right at its boundary; it goes back as a pi spider there
    paulis = {(str(b["side"]), str(b["slot"])): b for b in (doc["io"].get("pauli_frame") or {}).get("boundaries") or ()}

    def at_boundary(side: str, slot: str, boundary: int) -> int:
        b = paulis.get((side, slot))
        end = boundary
        for basis, key in (("X", "x"), ("Z", "z")):
            if b is not None and int(b.get(key, 0)) % 2:
                p = d.spider(basis, 1)
                d.edge(end, p)
                end = p
                stats["pauli_boundary"] += 1
        return end

    for slot, v in first.items():
        d.edge(at_boundary("input", slot, in_of[slot]), v)
    for slot, (v, h) in last.items():
        d.edge(v, at_boundary("output", slot, out_of[slot]), hadamard=h)
    for slot_in, (slot_out, h) in bare.items():
        if (("input", slot_in) in paulis) or (("output", slot_out) in paulis):
            raise Refusal(FAIL_RECORD, f"a pauli_frame Pauli on the bare wire {slot_in} -> {slot_out}")
        d.edge(in_of[slot_in], out_of[slot_out], hadamard=h)
    for side, of in (("input", in_of), ("output", out_of)):
        dangling = [s for s, v in of.items() if not tuple(d.g.neighbors(v))]
        if dangling:
            raise Refusal(FAIL_RECORD, f"no patch life delivers model {side}(s) {dangling[:6]}")
    d.g.set_inputs(tuple(inputs))
    d.g.set_outputs(tuple(outputs))
    # --track-pauli-phases: a vertex the io block lists carries a pi no record routes;
    # it goes back on one spider realising that vertex (its copies are one spider)
    for vertex in (doc["io"].get("pauli_frame") or {}).get("vertices") or ():
        spider = next((v for v, lab in d.label.items() if lab == int(vertex)), None)
        if spider is None:
            raise Refusal(FAIL_RECORD, f"pauli_frame vertex {vertex}: no record realises it, so its pi has no place")
        d.g.add_to_phase(spider, 1)
        stats["pauli_pi"] += 1
    stats["spiders"] = d.g.num_vertices() - len(inputs) - len(outputs)
    stats["lives"] = len(doc["lives"])
    return Built(d, inputs, outputs, assumptions, stats, findings, bits, k_wires, life_chains)


# ------------------------------------------------------------------ equivalence


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout()


def _scalar_zero(scalar) -> bool | None:
    """Whether a pyzx scalar is provably zero, read STRUCTURALLY: True for a flagged zero,
    a zero float factor or a legless spider of phase pi (1 + e^{i pi} = 0); None when a
    sum-of-phases term cancels to about zero (undecided); False otherwise.  Never through
    ``to_number``: power2 grows with the diagram and the float over- or underflows."""
    if scalar.is_zero or scalar.floatfactor == 0:
        return True
    if any(Fraction(p) % 2 == 1 for p in scalar.phasenodes):
        return True
    if scalar.sum_of_phases:
        total = sum(c * np.exp(1j * np.pi * float(Fraction(ph))) for ph, c in scalar.sum_of_phases.items())
        if abs(total) < 1e-9:
            return None
    return False


def with_pauli_pi(model: "zx.BaseGraph") -> "zx.BaseGraph":
    """The model with each ``--track-pauli-phases`` pi bit added back into its phase:
    the diagram the bits stand for, which a schedule's diagram is compared against."""
    from shelob.translation.qasm_to_zx import pauli_pi

    from shelob.translation.qasm_to_zx import PAULI_X_KEY, PAULI_Z_KEY

    bits = [v for v in model.vertices() if pauli_pi(model, v)]
    ends = [b for b in (*model.inputs(), *model.outputs())
            if any(int(model.vdata(b, key, 0) or 0) % 2 for key in (PAULI_X_KEY, PAULI_Z_KEY))]
    if not bits and not ends:
        return model
    g = model.clone()  # ids kept
    for v in bits:
        g.add_to_phase(v, 1)
    for b in ends:
        # a boundary's Pauli sits on its wire right at the boundary
        (n,) = tuple(g.neighbors(b))
        kind = g.edge_type(g.edge(b, n))
        g.remove_edge(g.edge(b, n))
        end = b
        for vtype, key in ((VertexType.X, PAULI_X_KEY), (VertexType.Z, PAULI_Z_KEY)):
            if int(g.vdata(b, key, 0) or 0) % 2:
                p = g.add_vertex(vtype, qubit=g.qubit(b), row=g.row(b), phase=1)
                g.add_edge((end, p))
                end = p
        g.add_edge((end, n), kind)
    return g


def compare_to_model(diagram: "zx.BaseGraph", model: "zx.BaseGraph", *, budget_s: float) -> tuple[str, str]:
    """Stage 2 (+3): full_reduce reference^dagger o D and read what is left; ``(verdict, detail)``.

    One deadline covers the reduction and the residue analysis."""
    m = model.copy()
    zx.hsimplify.from_hypergraph_form(m)
    if any(m.type(v) == VertexType.H_BOX for v in m.vertices()):
        return INCONCLUSIVE_UNSUPPORTED, "the reference keeps an H_BOX that is not a two-legged Hadamard"
    if len(diagram.inputs()) != len(m.inputs()) or len(diagram.outputs()) != len(m.outputs()):
        return FAIL_RECORD, (
            f"D has {len(diagram.inputs())}/{len(diagram.outputs())} inputs/outputs, "
            f"the reference {len(m.inputs())}/{len(m.outputs())}"
        )
    g = diagram.copy()
    g.compose(m.adjoint())
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, max(1.0, float(budget_s)))
    try:
        zx.full_reduce(g)
        return _read_reduced(g)
    except _Timeout:
        return INCONCLUSIVE_UNDECIDED, f"the reduction and residue analysis did not finish within {budget_s:.0f} s"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _read_reduced(g: "zx.BaseGraph") -> tuple[str, str]:
    zero = _scalar_zero(g.scalar)
    if zero:
        return FAIL_ZERO, "D has amplitude 0 on the branch it models (the reduction proved the scalar zero)"
    ins, outs = list(g.inputs()), list(g.outputs())
    if g.num_vertices() != len(ins) + len(outs):
        verdict, detail = _decide_residue(g, ins, outs)
        if verdict == PASS and (zero is None or g.scalar.is_unknown):
            return INCONCLUSIVE_UNDECIDED, detail + ", but the scalar may be zero or is unknown"
        return verdict, detail
    pairing: list[tuple[int, int, bool]] = []
    for k, i in enumerate(ins):
        nbrs = tuple(g.neighbors(i))
        if len(nbrs) != 1 or nbrs[0] not in outs:
            return FAIL_MAP, f"input {k} is not wired to an output after reduction (the map is not a permutation of wires)"
        o = nbrs[0]
        pairing.append((k, outs.index(o), g.edge_type(g.edge(i, o)) == EdgeType.HADAMARD))
    bad = [(k, j, h) for k, j, h in pairing if k != j or h]
    if bad:
        k, j, h = bad[0]
        return FAIL_MAP, (
            f"reference^dagger o D is not the identity: input {k} -> output {j}{' through a Hadamard' if h else ''} "
            f"({len(bad)} wire(s) differ)"
        )
    if zero is None or g.scalar.is_unknown:
        return INCONCLUSIVE_UNDECIDED, "identity reached but the scalar may be zero or is unknown"
    return PASS, "reference^dagger o D reduces to the identity with a nonzero scalar"


#: Stage 3 guard: the residue of M^dagger o D is contracted exactly only when its matrix
#: has at most 2^RESIDUE_MAX_LEGS entries and variable elimination never builds a factor
#: larger than RESIDUE_MAX_INTERMEDIATE entries (keeps memory small: no big tensors)
RESIDUE_MAX_LEGS = 20
RESIDUE_MAX_INTERMEDIATE = 1 << 22
#: the loosest rounding bound (relative) under which a residue may still be CERTIFIED the
#: identity; a deviation beyond an entry's own bound is a FAIL at any size
RESIDUE_TOL = 1e-9
#: an absolute floor under the rounding slack, relative to the pivot (denormal noise only)
RESIDUE_FLOOR = 1e-15
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _union_find() -> tuple[dict, Any, Any]:
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    return parent, find, union


def _raw_network(h: "zx.BaseGraph", tag: Any, union, *, conj: bool = False) -> list[tuple[tuple, "np.ndarray"]]:
    """Factors of an all-green (``to_gh``) diagram over one binary variable per vertex,
    named ``(tag, vertex)``: a Z spider is a copy tensor, so a plain spider-spider edge
    MERGES two variables (``union``) and costs nothing; a phase is the unary factor
    [1, e^{i pi a}]; a Hadamard edge the pairwise H; a plain edge at a boundary the
    pairwise identity (so every open leg keeps its own variable).  ``conj`` conjugates
    every factor (the diagram of the complex-conjugate map).  A Hadamard self-loop is a
    pairwise factor on one variable; the caller turns it into its diagonal."""
    boundaries = set(h.inputs()) | set(h.outputs())
    factors: list[tuple[tuple, np.ndarray]] = []
    for e in h.edges():
        s, t = h.edge_st(e)
        if h.edge_type(e) == EdgeType.HADAMARD:
            factors.append((((tag, s), (tag, t)), _H))
        elif s in boundaries or t in boundaries:
            factors.append((((tag, s), (tag, t)), _I2))
        else:
            union((tag, s), (tag, t))
    for v in h.vertices():
        if v not in boundaries:
            phase = float(Fraction(h.phase(v)))
            if phase:
                w = np.exp(1j * np.pi * phase)
                factors.append((((tag, v),), np.array([1.0, np.conj(w) if conj else w], dtype=complex)))
    return factors


def _all_green(h: "zx.BaseGraph") -> bool:
    """After ``to_gh`` every vertex must be a boundary or a Z spider: an H-box (or any other
    type) is not a copy tensor, and modelling it as one would be silently wrong."""
    return all(h.type(v) in (VertexType.BOUNDARY, VertexType.Z) for v in h.vertices())


def _eliminate(factors: list[tuple[tuple, "np.ndarray"]], variables: set, keep: list) -> "tuple[np.ndarray, float, np.ndarray] | None":
    """Sum out every variable not in ``keep`` by variable elimination, cheapest first
    (the variable whose elimination builds the smallest factor), holding no factor above
    RESIDUE_MAX_INTERMEDIATE entries.  Returns (tensor over ``keep`` in that order,
    natural-log scale, error bound): the value is tensor * e^scale, rescaled at every step
    so deep networks neither underflow nor overflow, and |computed - exact| <= error
    elementwise (same scale) -- a RUNNING error analysis over the actual intermediate
    magnitudes, far tighter than a bound from the all-|factor| network, which grows like
    2^(#Hadamards/2) under interference.  A variable in no factor contributes 2.
    None when too big."""
    work: dict[int, tuple[tuple, np.ndarray, np.ndarray]] = {}
    of_var: dict[Any, set[int]] = {}
    for fid, (vs, t) in enumerate(factors):
        if len(set(vs)) != len(vs):
            raise AssertionError("a factor repeats a variable; merge it into a unary factor first")
        work[fid] = (vs, t, ROUNDING_UNIT * np.abs(t))
        for x in vs:
            of_var.setdefault(x, set()).add(fid)
    keep_set = set(keep)
    if len(of_var) > RESIDUE_MAX_VARIABLES:
        return None  # the selection loop is quadratic in the variables: not worth a budget
    scale = float(len([x for x in variables if x not in of_var and x not in keep_set])) * np.log(2.0)
    next_id = len(factors)
    todo = set(of_var) - keep_set
    while todo:
        best = None
        for x in todo:
            scope = set()
            for fid in of_var[x]:
                scope.update(work[fid][0])
            key = (len(scope), len(of_var[x]))
            if best is None or key < best[0]:
                best = (key, x, scope)
        (_size, _n), x, scope = best
        if 2 ** len(scope) > RESIDUE_MAX_INTERMEDIATE:
            return None  # the product before summing x out would already be too big
        out = tuple(sorted(scope - {x}, key=repr))
        ids = sorted(of_var.pop(x))
        product, err = _product([work[fid] for fid in ids], out)
        for fid in ids:
            for y in work.pop(fid)[0]:
                if y != x:
                    of_var[y].discard(fid)
        top = float(np.max(np.abs(product))) if product.size else 0.0
        if top == 0.0:
            if float(np.max(err)) == 0.0:
                return np.zeros((2,) * len(keep), dtype=complex), 0.0, np.zeros((2,) * len(keep))
            top = float(np.max(err))  # a value lost in rounding: keep its error in scale
        if not np.isfinite(top):
            return None  # an overflowing value or bound decides nothing
        product = product / top
        err = err / top + ROUNDING_UNIT * np.abs(product)
        scale += np.log(top)
        if not (np.isfinite(scale) and np.all(np.isfinite(err)) and np.all(np.isfinite(product))):
            return None  # an overflowing bound (inf * 0 = NaN downstream) decides nothing
        work[next_id] = (out, product, err)
        for y in out:
            of_var[y].add(next_id)
        next_id += 1
        todo.discard(x)
    tensor, err = _product(list(work.values()), tuple(keep))
    if not (np.isfinite(scale) and np.all(np.isfinite(err)) and np.all(np.isfinite(tensor))):
        return None
    return tensor, scale, err


def _product(factors: list[tuple[tuple, "np.ndarray", "np.ndarray"]], out: tuple) -> "tuple[np.ndarray, np.ndarray]":
    """The product of ``factors`` (vars, tensor, error bound), summed over every variable not
    in ``out``, with its propagated error bound.  Multiplied two at a time (numpy caps an
    einsum's operand count), so no intermediate has more variables than the union of the
    factors' variables.  Per product: E_ab <= E_a|b| + |a|E_b + E_aE_b + u|ab|; per sum of m terms:
    E <= sum E + (m-1) u sum|terms| (u = ROUNDING_UNIT, a generous per-operation unit)."""
    if not factors:
        return np.ones((2,) * len(out), dtype=complex), np.zeros((2,) * len(out))
    names: dict[Any, str] = {}

    def spell(vs):
        for x in vs:
            if x not in names:
                if len(names) == len(_LETTERS):
                    raise AssertionError("more variables in one product than einsum labels")
                names[x] = _LETTERS[len(names)]
        return "".join(names[x] for x in vs)

    acc_vars, acc, acc_err = factors[0]
    for vs, t, e in factors[1:]:
        union_vars = tuple(dict.fromkeys(acc_vars + vs))
        spec = f"{spell(acc_vars)},{spell(vs)}->{spell(union_vars)}"
        new = np.einsum(spec, acc, t)
        acc_err = (np.einsum(spec, acc_err, np.abs(t)) + np.einsum(spec, np.abs(acc), e) + np.einsum(spec, acc_err, e)
                   + ROUNDING_UNIT * np.abs(new))
        acc, acc_vars = new, union_vars
    missing = [x for x in out if x not in acc_vars]
    if missing:
        raise AssertionError(f"output variable(s) {missing} appear in no factor")
    spec = f"{spell(acc_vars)}->{spell(out)}"
    summed = len(acc_vars) - len(out)
    total = np.einsum(spec, acc)
    err = np.einsum(spec, acc_err)
    if summed:
        err = err + (2 ** summed - 1) * ROUNDING_UNIT * np.einsum(spec, np.abs(acc))
    return total, err


def _network(h: "zx.BaseGraph") -> "tuple[np.ndarray, float] | None":
    """The exact tensor of an all-green diagram as (tensor, log scale, error bound); open legs in the
    order outputs then inputs (by position -- ``copy`` renumbers vertices)."""
    _parent, find, union = _union_find()
    raw = _raw_network(h, 0, union)
    return _eliminate_raw(raw, h, [(0, v) for v in list(h.outputs()) + list(h.inputs())], find)


def _eliminate_raw(raw, h_or_hs, keep, find):
    """Map raw factors onto merged variables (a pairwise factor whose two ends merged
    becomes its diagonal), then eliminate."""
    factors: list[tuple[tuple, np.ndarray]] = []
    for vs, t in raw:
        roots = tuple(find(x) for x in vs)
        if len(roots) == 2 and roots[0] == roots[1]:
            factors.append(((roots[0],), np.diag(t).copy()))
        else:
            factors.append((roots, t))
    graphs = h_or_hs if isinstance(h_or_hs, list) else [(0, h_or_hs)]
    variables = {find((tag, v)) for tag, g in graphs for v in g.vertices()}
    return _eliminate(factors, variables, [find(x) for x in keep])


def _contract(g: "zx.BaseGraph", *, with_error: bool = False):
    """The exact tensor of a small ZX diagram, open legs in the order outputs then inputs
    (by position -- ``copy`` renumbers vertices), scalar ignored; None when the
    contraction would exceed the size guard.  ``with_error`` returns (tensor, elementwise
    rounding-error bound) instead.

    Every spider is made green first (``to_gh``: an X spider becomes a Z spider with its
    edges toggled), so a spider is ONE binary variable (a copy tensor) with a phase
    factor, a Hadamard edge a 2x2 factor between two variables and a plain edge between
    spiders a merge; contraction is variable elimination, whose cost follows the
    network's treewidth rather than any spider's degree.  (pyzx's ``tensorfy`` assumes
    circuit-shaped rows and breaks on a residue with boundary-to-boundary wires.)"""
    h = g.copy()
    zx.to_gh(h)
    if not _all_green(h) or len(set(h.inputs()) | set(h.outputs())) > RESIDUE_MAX_LEGS:
        return None
    for v in list(h.inputs()) + list(h.outputs()):
        if h.vertex_degree(v) != 1:
            return None
    done = _network(h)
    if done is None:
        return None
    tensor, scale, err = done
    if not -700.0 < scale < 700.0:
        return None  # the value itself is outside float range; not decided here
    return (tensor * np.exp(scale), err * np.exp(scale)) if with_error else tensor * np.exp(scale)


def _closed_log(parts: list[tuple[Any, "zx.BaseGraph", bool]], glue: list[tuple[Any, Any]]) -> "tuple[complex, float, float] | None":
    """A CLOSED network of all-green diagrams ``parts`` = [(tag, graph, conj)], its open
    legs glued pairwise by ``glue`` (variable names ``(tag, vertex)``): the scalar as
    (unit-scale value, its rounding-error bound, natural-log scale), or None when too big."""
    _parent, find, union = _union_find()
    raw: list[tuple[tuple, np.ndarray]] = []
    for tag, g, conj in parts:
        raw += _raw_network(g, tag, union, conj=conj)
    for a, b in glue:
        union(a, b)
    done = _eliminate_raw(raw, [(tag, g) for tag, g, _c in parts], [], find)
    if done is None:
        return None
    tensor, scale, err = done
    return complex(tensor), float(err), scale


def _trace_ratio(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> "tuple[float, float] | None":
    """(log ratio, log upper bound on it under rounding) of |Tr R|^2 / (2^n Tr R^dagger R)
    for the residue R, or None when either closed network is too big or Tr(R^dagger R) is
    not resolved above its rounding error.  The ratio is 1 exactly when R is proportional
    to the identity (Cauchy-Schwarz), below 1 otherwise."""
    n = len(ins)
    if n == 0 or n != len(outs):
        return None
    h = g.copy()
    zx.to_gh(h)
    if not _all_green(h):
        return None
    hin, hout = list(h.inputs()), list(h.outputs())
    trace_glue = [((0, o), (0, i)) for o, i in zip(hout, hin)]
    frob_glue = [((0, v), (1, v)) for v in hin + hout]
    closed = []
    for parts, glue in (([(0, h, False)], trace_glue), ([(0, h, False), (1, h, True)], frob_glue)):
        value = _closed_log(parts, glue)
        if value is None:
            return None
        closed.append(value)
    (t, t_err, t_scale), (f, f_err, f_scale) = closed
    f = f.real  # Tr(R^dagger R) is real; its imaginary part is rounding, inside f_err
    if f - f_err <= 0.0:
        return None  # Tr(R^dagger R) is not resolved above its rounding error
    t_abs_log = (np.log(abs(t)) + t_scale) if t != 0 else -np.inf
    t_hi_log = (np.log(abs(t) + t_err) + t_scale) if abs(t) + t_err > 0 else -np.inf
    base = n * np.log(2.0) + f_scale
    return 2.0 * t_abs_log - base - np.log(f), 2.0 * t_hi_log - base - np.log(f - f_err)


def _trace_test(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> tuple[str, str] | None:
    """A decisive FAIL for residues too wide for their matrix: R is proportional to the
    identity exactly when Cauchy-Schwarz is tight, |Tr R|^2 = 2^n Tr(R^dagger R).  Both
    sides are CLOSED networks (R with each output glued to its input; R beside its
    complex conjugate with inputs glued to inputs and outputs to outputs), so their
    cost follows treewidth, not register width.  Evaluated with running rounding-error
    bounds (``_eliminate``); the verdict is FAIL/map only when even the most favourable
    rounding leaves the ratio below 1 - TRACE_MARGIN.  It never PASSes: a difference on a
    vanishing fraction of the space (one basis state in 2^n) moves the ratio by ~2^-n, below
    any float margin, so a ratio near 1 proves nothing."""
    found = _trace_ratio(g, ins, outs)
    if found is None:
        return None
    ratio_log, ratio_hi_log = found
    if ratio_hi_log < np.log1p(-TRACE_MARGIN):
        return FAIL_MAP, (
            f"trace test: |Tr R|^2 / (2^n Tr R^dagger R) = {np.exp(ratio_log):.6g} (at most {np.exp(ratio_hi_log):.6g} "
            f"with rounding), not 1 -- reference^dagger o D is not proportional to the identity"
        )
    return None


#: variable elimination refuses networks with more variables than this: its cheapest-first
#: selection is quadratic in them, and a refusal is an instant INCONCLUSIVE, not a spent budget
RESIDUE_MAX_VARIABLES = 4000
#: rounding unit per floating operation in the running error bounds: 8x the double
#: unit roundoff, covering complex products and sums with room to spare
ROUNDING_UNIT = 8 * 2.0 ** -53
#: and the gap below 1 it must prove before failing
TRACE_MARGIN = 1e-6
_I2 = np.eye(2, dtype=complex)
_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _residue_matrix(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> "tuple[np.ndarray, np.ndarray] | None":
    """The residue's exact matrix (outputs x inputs) and its elementwise rounding-error
    bound, scalar ignored; None when too big."""
    done = _contract(g, with_error=True)
    if done is None:
        return None
    shape = (2 ** len(outs), 2 ** len(ins))
    return done[0].reshape(shape), done[1].reshape(shape)


def _residue_matrix_columns(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> "tuple[np.ndarray, np.ndarray] | None":
    """The residue's exact matrix built one COLUMN at a time: every input closed by a
    computational-basis state (a one-legged X spider of phase b), outputs left open.
    Closing the inputs narrows every contraction, so a residue whose whole matrix is too
    wide to contract at once is still decided exactly when the register is small.  Same
    index convention as ``_residue_matrix`` (first input = most significant bit)."""
    n = len(ins)
    if n > COLUMN_MAX_INPUTS:
        return None
    columns, errors = [], []
    for b in range(2 ** n):
        h = g.copy()
        for k, v in enumerate(h.inputs()):
            h.set_type(v, VertexType.X)
            h.set_phase(v, Fraction((b >> (n - 1 - k)) & 1))
        h.set_inputs(())
        done = _contract(h, with_error=True)
        if done is None:
            return None
        columns.append(np.asarray(done[0]).reshape(2 ** len(outs)))
        errors.append(np.asarray(done[1]).reshape(2 ** len(outs)))
    return np.stack(columns, axis=1), np.stack(errors, axis=1)


#: column-by-column exact matrices up to this many register qubits (2^n contractions)
COLUMN_MAX_INPUTS = 10
#: witness search on residues too wide for their matrix: probes per basis
PROBES_PER_BASIS = 6


def _probe_bits(n: int, p: int) -> list[int]:
    """Deterministic probe inputs: all zeros, all ones, then a spread of patterns."""
    if p == 0:
        return [0] * n
    if p == 1:
        return [1] * n
    x = (p * 2654435761) & 0xFFFFFFFF
    return [((x >> (k % 32)) ^ (k * p)) & 1 for k in range(n)]


def _amplitude(g: "zx.BaseGraph", ins: list[int], outs: list[int], bits_in: list[int], bits_out: list[int], basis: str):
    """(<bits_out| R |bits_in> in ``basis``, its rounding-error bound), up to a probe-independent
    factor; None when too big.

    A Z-basis state |b> is a one-legged X spider of phase b (pi units), an X-basis state
    |+>/|-> a one-legged Z spider; the effects are the same real spiders.  Every probe of
    one basis carries the same normalisation, so ratios between probes are exact."""
    h = g.copy()
    colour = VertexType.X if basis == "Z" else VertexType.Z
    for v, bit in list(zip(h.inputs(), bits_in)) + list(zip(h.outputs(), bits_out)):
        h.set_type(v, colour)
        h.set_phase(v, Fraction(bit))
    h.set_inputs(())
    h.set_outputs(())
    done = _contract(h, with_error=True)
    return None if done is None else (complex(done[0]), float(done[1]))


def _witness(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> tuple[str, str] | None:
    """Search for a proof that the residue is NOT proportional to the identity.

    For R = c * I every diagonal amplitude <b|R|b> of one basis is the same and every
    off-diagonal one <b'|R|b> vanishes.  Probed in the Z basis (catches flipped bits) and
    the X basis (catches flipped phases); any violation is a decisive FAIL/map with the
    witness named.  No violation proves nothing: the caller stays INCONCLUSIVE."""
    n = len(ins)
    for basis in ("Z", "X"):
        diagonal: list[tuple[list[int], complex, float]] = []
        for p in range(PROBES_PER_BASIS):
            bits = _probe_bits(n, p)
            flipped = list(bits)
            flipped[p % n] ^= 1
            same = _amplitude(g, ins, outs, bits, bits, basis)
            cross = _amplitude(g, ins, outs, bits, flipped, basis)
            if same is None or cross is None:
                return None
            diagonal.append((bits, *same))
            # an off-diagonal amplitude resolved above its rounding bound is a proof
            if abs(cross[0]) > 2.0 * cross[1]:
                return FAIL_MAP, (
                    f"witness ({basis} basis): input {''.join(map(str, bits))} reaches output "
                    f"{''.join(map(str, flipped))} with amplitude {abs(cross[0]):.3g} (rounding bound {cross[1]:.2g}) -- "
                    f"D is not proportional to the reference"
                )
        top_bits, top, top_err = max(diagonal, key=lambda x: abs(x[1]))
        for bits, a, err in diagonal:
            # two diagonal amplitudes of one basis that differ beyond both bounds are a proof
            if abs(a - top) > 2.0 * (err + top_err):
                return FAIL_MAP, (
                    f"witness ({basis} basis): input {''.join(map(str, bits))} returns with amplitude {a:.3g}, "
                    f"input {''.join(map(str, top_bits))} with {top:.3g} (bounds {err:.2g}, {top_err:.2g}) -- "
                    f"D is not proportional to the reference"
                )
    return None


def _decide_residue(g: "zx.BaseGraph", ins: list[int], outs: list[int]) -> tuple[str, str]:
    """Stage 3 on what full_reduce left of M^dagger o D.

    Since the model is unitary, D = c * M with c != 0 exactly when M^dagger o D = c * I.
    The residue equals M^dagger o D up to its tracked scalar, so its matrix -- computed
    WITHOUT that scalar -- decides the map: proportional to the identity with a nonzero
    pivot is PASS (a zero tracked scalar is caught separately), anything else FAIL/map.
    Every entry carries a rigorous running rounding-error bound: a deviation from the
    identity pattern beyond an entry's own bound is FAIL/map at ANY size (no tolerance: two
    non-tiny phases can multiply to a 1e-10 deviation and still be wrong); PASS needs every
    entry within its bound and that bound tighter than RESIDUE_TOL; a looser bound, or a
    largest entry not resolved above its bound, is INCONCLUSIVE (zero and tiny are the same
    number numerically; FAIL/zero is structural only).  Too wide for its matrix: the
    trace test (Cauchy-Schwarz on two closed networks) and then basis probes may still prove
    a difference (FAIL/map); neither can PASS, so an undecided wide residue stays
    INCONCLUSIVE."""
    spiders = g.num_vertices() - len(ins) - len(outs)
    legs = len(ins) + len(outs)
    found = _residue_matrix(g, ins, outs) if legs <= RESIDUE_MAX_LEGS else None
    if found is None:
        found = _residue_matrix_columns(g, ins, outs)
    if found is None:
        found = _trace_test(g, ins, outs) or _witness(g, ins, outs)
        if found is not None:
            return found
        return INCONCLUSIVE_UNDECIDED, (
            f"reference^dagger o D reduced to {spiders} spider(s) on {legs} legs, not bare wires; too big to "
            f"contract exactly (limits {RESIDUE_MAX_LEGS} legs, {RESIDUE_MAX_INTERMEDIATE} entries per intermediate), "
            f"the trace test did not separate it from the identity, and {2 * PROBES_PER_BASIS} basis probes found no "
            f"witness of a difference"
        )
    matrix, err = found
    pivot = np.unravel_index(int(np.argmax(np.abs(matrix))), matrix.shape)
    top, top_err = matrix[pivot], float(err[pivot])
    if abs(top) <= 2.0 * max(top_err, float(np.max(err))):
        # an exactly zero +1 branch and a tiny nonzero one are the same number to within
        # rounding; FAIL/zero is decided only structurally (``_scalar_zero``)
        return INCONCLUSIVE_UNDECIDED, (
            f"the residue of {spiders} spider(s) was contracted exactly but its largest entry is not resolved above "
            f"its rounding bound: an exactly zero +1 branch cannot be told from a tiny one numerically"
        )
    if matrix.shape[0] != matrix.shape[1]:
        return FAIL_MAP, f"reference^dagger o D maps {matrix.shape[1]} basis states to {matrix.shape[0]}: not the identity"
    ratio = matrix / top
    # |M/t - M~/t~| <= (E + |M~/t~| E_t) / (|t~| - E_t): every entry's rounding slack
    slack = (err + np.abs(ratio) * top_err) / (abs(top) - top_err)
    deviation = np.abs(ratio - np.eye(matrix.shape[0]))
    # a deviation beyond the entry's own rigorous rounding slack PROVES a difference, however
    # small (no tolerance: a product of two non-tiny phases can leave 1e-10 and still be wrong)
    proven = deviation > 2.0 * slack + RESIDUE_FLOOR
    if pivot[0] != pivot[1] or bool(np.any(proven)):
        where = np.unravel_index(int(np.argmax(np.where(proven, deviation, -1.0))), deviation.shape)
        return FAIL_MAP, (
            f"reference^dagger o D is not proportional to the identity: the residue of {spiders} spider(s) was contracted "
            f"exactly and entry {tuple(int(x) for x in where)} deviates by {float(deviation[where]):.3g} relative, beyond its "
            f"rounding bound {float(slack[where]):.2g} (so D differs from the model on the +1 branch)"
        )
    if float(np.max(slack)) > RESIDUE_TOL:
        return INCONCLUSIVE_UNDECIDED, (
            f"the residue of {spiders} spider(s) matches the identity within its rounding bound, but that bound "
            f"({float(np.max(slack)):.3g} relative) is looser than {RESIDUE_TOL:g}: too loose to certify"
        )
    tiny = [Fraction(g.phase(v)) for v in g.vertices() if g.type(v) != VertexType.BOUNDARY
            and 0 < abs(1 - np.exp(1j * np.pi * float(Fraction(g.phase(v))))) < 1e-6]
    if tiny:
        return INCONCLUSIVE_UNDECIDED, (
            f"the residue is the identity to {RESIDUE_TOL:g}, but it keeps phase(s) {tiny[:3]} too small for that "
            f"tolerance to rule out"
        )
    return PASS, (f"reference^dagger o D is proportional to the identity (full_reduce left {spiders} spider(s), contracted "
                  f"exactly; every entry within its rounding bound, at most {float(np.max(2.0 * slack)) + RESIDUE_FLOOR:.2g} relative)")


# ------------------------------------------------------------------ against the circuit itself


def circuit_graph(qasm_path: Path) -> tuple["zx.BaseGraph", str]:
    """The ORIGINAL circuit's ZX diagram -- the QASM's gates, unsimplified, after the
    same cleaning the pipeline applies, multi-controlled gates expanded into basic gates
    (a CCZ would otherwise leave an arity-3 H_BOX that full_reduce refuses) -- and the
    cleaning notes (captured: the loader prints them, which would corrupt ``--json``)."""
    notes = io.StringIO()
    with contextlib.redirect_stdout(notes):
        graph = load_qasm_circuit(Path(qasm_path)).to_basic_gates().to_graph()
    return graph, notes.getvalue().strip()


def _qasm_changed(qasm_path: Path, ir: dict[str, Any]) -> str | None:
    """Why the QASM at ``qasm_path`` may not be the one the IR was compiled from, or None."""
    path = Path(qasm_path)
    if not path.is_file():
        return f"the circuit {path} is not on disk"
    stamp = ir.get("source") or {}
    if Path(str(stamp.get("qasm", ""))) == path.resolve() and stamp.get("size") is not None:
        stat = path.stat()
        if int(stat.st_size) != int(stamp["size"]) or abs(float(stat.st_mtime) - float(stamp.get("mtime", stat.st_mtime))) > 1e-6:
            return f"the circuit {path} changed since it was compiled (size/mtime differ from the IR's source stamp)"
    return None


def full_register_diagram(built: Built, model: "zx.BaseGraph", model_doc: dict[str, Any]) -> "zx.BaseGraph":
    """D on the circuit's WHOLE register: the wires pruning removed (operation-free,
    Hadamards only -- the consumer's debt, see ``debts_of``) re-inserted from the model
    file, boundaries ordered by qubit.  Raises ``Refusal`` when the pruned part is not
    a set of isolated wires."""
    g = built.diagram.g.copy()
    kept_of = {**dict(zip(model.inputs(), built.inputs)), **dict(zip(model.outputs(), built.outputs))}
    pruned = model_doc["pruned"]
    new_id: dict[int, int] = {}
    slot_of: dict[int, int] = {}
    for vid, vtype, _phase, qubit, row, _ground, _vdata in pruned["vertices"]:
        if vtype not in (int(VertexType.BOUNDARY), int(VertexType.H_BOX)):
            raise Refusal(INCONCLUSIVE_UNSUPPORTED, f"a pruned wire holds vertex {vid} of type {vtype}, not only Hadamards")
        new_id[vid] = g.add_vertex(VertexType(vtype), qubit=qubit if isinstance(qubit, (int, float)) else 0, row=row if isinstance(row, (int, float)) else 0)
        if vtype == int(VertexType.H_BOX):
            g.set_phase(new_id[vid], 1)
    for u, v, kind in pruned["edges"]:
        if u not in new_id or v not in new_id:
            raise Refusal(INCONCLUSIVE_UNSUPPORTED, f"pruned edge {u}-{v} touches the kept model")
        g.add_edge((new_id[u], new_id[v]), EdgeType(kind))
    zx.hsimplify.from_hypergraph_form(g)

    def slot(vid: int) -> int:
        if vid in kept_of:
            q = model.vdata(vid, RENAMED_OUTPUT_FROM, None)
            q = model.qubit(vid) if q is None else q
        else:
            rec = next(r for r in pruned["vertices"] if r[0] == vid)
            q = rec[3]
        if int(q) != q:
            raise Refusal(FAIL_RECORD, f"boundary {vid} sits on a fractional track {q!r}")
        return int(q)

    sides = []
    for key in ("inputs", "outputs"):
        order = sorted(pruned[key], key=slot)
        slots = [slot(v) for v in order]
        if slots != list(range(len(slots))):
            raise Refusal(FAIL_RECORD, f"the circuit's {key} are not the slots 0..n-1: {slots[:12]}")
        sides.append([kept_of[v] if v in kept_of else new_id[v] for v in order])
    g.set_inputs(tuple(sides[0]))
    g.set_outputs(tuple(sides[1]))
    return g


# ------------------------------------------------------------------ driver


#: the leg mechanism rule R6's frame table describes, and the only live one
FRAMED_MECHANISM = "horsman"


def frame_gaps(doc: dict[str, Any]) -> list[str]:
    """Outcomes this schedule records that rule R6's frame table does NOT describe.

    Information only: an empty list means R6 at least *claims* every recorded outcome, not
    that any is checked.  A-SIGN rides every verdict either way.  The test is over
    RECORDS, so it reads the same on both layers.  Counted as having no entry:
      * a group concluding merge: R6 writes it through a separate entry shape no proof covers;
      * an owner window keeping 2+ cells: the hub releases ONCE, so its one ``split_sign``
        bit must drive a correction on each of k targets, and ``frame_contract.bit_ids``
        gives all k the same id (NOTE: nothing proves a consumer fans it out k ways);
      * a ``phase_meas`` or a ``reset``: both measure, and the frame names no bit;
      * a life ending in a destructive ``readout``.
    Outcomes no record carries (``frame_contract.UNRECORDED_DRIVERS``) are out of scope.

    Never raises: an unreadable schedule is itself a gap."""
    counts: Counter = Counter()
    try:
        for step in doc["timesteps"]:
            for op in step["operations"]:
                kind = str(op["kind"])
                if kind == "phase_meas":
                    counts["phase measurement(s): a measured rotation the frame names no bit for"] += 1
                elif kind == "reset":
                    counts["reset(s): the handover measures the patch and the frame names no bit for it"] += 1
                elif kind == "joint_meas":
                    if len({cell for cells in caps_by_leg(op).values() for cell in cells}) > 1:
                        counts["owner window(s) keeping 2+ cells: the hub releases ONCE, so its one split_sign bit "
                               "must drive a correction on each of k targets and bit_ids gives all k the same id "
                               "(a consumer keyed bit->one correction silently drops k-1)"] += 1
                elif kind == "concluding_merge":
                    _owner, lead = corridor_owner(op_name(op))
                    targets = {int(x) for x in op.get("group_targets") or ()} or {lead}
                    if len(targets) > 1:
                        counts["group concluding merge(s): R6 writes these through a second, hand-synced entry shape"] += 1
        for life in doc["lives"]:
            if str(life["end"]["kind"]) == "readout":
                counts["destructive patch readout(s): a life readout the frame names no bit for"] += 1
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return [f"a schedule this check cannot read ({type(exc).__name__}: {exc})"]
    return [f"{n} {what}" for what, n in sorted(counts.items())]


def frame_notes(doc: dict[str, Any]) -> list[str]:
    """Known gaps in rule R6's frame table, stated beside every verdict.

    Debts, not assumptions: none of them licenses retiring A-SIGN.  A schedule with no
    concluding merge carries no R6 entry, so it gets none.

    Never raises: ``verify`` calls this before it can judge the schedule."""
    try:
        concluding_merges = sum(1 for step in doc["timesteps"] for op in step["operations"]
                         if str(op["kind"]) == "concluding_merge")
    except (ValueError, KeyError, IndexError, TypeError):
        return []
    if not concluding_merges:
        return []
    # a wrong-life correction is invisible with one concluding merge (TOTAL blind spot) and
    # becomes partly visible as concluding merges are added
    total = "TOTAL" if concluding_merges < 2 else "PARTIAL"
    return [
        "frame: R6 is CORRECT-BUT-INCOMPLETE -- it matches stim on the 3 bits it names, but "
        "hub_merge and corridor_release are RECORDED NOWHERE",
        f"frame: the SITE of a correction is UNVALIDATED -- a two-step leg's K copy and the hub "
        f"are THE SAME SPIDER on the logical layer, so a wrong-LIFE correction is invisible "
        f"here.  This schedule has {concluding_merges} concluding merge(s), so that blind spot is {total}",
        "frame: A-SIGN may be retired only once R6 is CORRECTED and a site-resolving check "
        "agrees -- no verdict above licenses it",
    ]


def _assumed_counts(findings: list[tuple[str, str, str]]) -> Counter:
    """Assumed findings -> ``{key: occurrences}``, keyed on the text before the first colon."""
    return Counter(what.split(":")[0] for severity, _where, what in findings if severity == "assumed")


def debts_of(doc: dict[str, Any], model_doc: dict[str, Any]) -> list[str]:
    """What a PASS does NOT cover, stated next to every verdict."""
    out = []
    frame = (doc["io"].get("hadamard_frame") or {}).get("lines") or {}
    owed = sorted(k for k, v in frame.items() if int(v) % 2)
    if owed:
        out.append(f"readout contract: outputs of line(s) {owed[:8]} are delivered through a Hadamard the consumer must apply")
    pruned = model_doc["pruned"]
    if pruned["vertices"]:
        out.append(
            f"pruned: {len(pruned['wires'])} operation-free wire(s) ({len(pruned['vertices'])} vertices) are not in the "
            f"schedule; the circuit comparison re-inserts their Hadamards, which the consumer must apply "
            f"(not applied by the compiler)"
        )
    if doc["io"].get("permutations"):
        out.append(f"permutations: {len(doc['io']['permutations'])} readout relabel(s) no consumer applies")
    proofs = model_doc.get("proofs") or {}
    if proofs.get("zx_normal_form") or proofs.get("tensor"):
        out.append(
            "model == circuit: "
            + ", ".join(f"{k}={v}" for k, v in sorted(proofs.items()))
            + " (the normal-form proof is blind to boundary labels)"
        )
    else:
        # ``zx_normal_form`` is False both when the compile skipped the check (--no-verify)
        # and when the check ran and FAILED (ZX_FAILED); the schedule carries which.
        why = ("the compile's ZX equivalence check FAILED (zx_equivalence.status=ZX_FAILED)"
               if (doc.get("zx_equivalence") or {}).get("status") == "ZX_FAILED"
               else "no proof recorded; --no-verify?")
        out.append(f"model == circuit: NOT PROVEN ({why}), so the model comparison is uncertified")
    out.append(f"circuit = pyzx {zx.__version__}'s reading of the cleaned, angle-normalised QASM (the compile's own parser)")
    gaps = frame_gaps(doc)
    notes = frame_notes(doc)
    if gaps:
        shown = "; ".join(gaps[:3]) + (f"; and {len(gaps) - 3} more kind(s)" if len(gaps) > 3 else "")
        out.append(f"unchecked: every branch but all-outcomes-+1 (A-SIGN) -- rule R6's frame table reaches "
                   f"concluding-merge outcomes on {FRAMED_MECHANISM} legs, and this schedule also records {shown}")
    elif notes:
        out.append("unchecked: every branch but all-outcomes-+1 (A-SIGN) -- every outcome this schedule records IS "
                   "a concluding-merge outcome rule R6 claims, but R6 as emitted is contradicted (below), so the claim "
                   "covers nothing")
    else:
        out.append("branches: the schedule records no measurement outcome, so D's branch is its only branch")
    out.extend(notes)
    return out


def _summarise(findings: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Physical-layer findings grouped by kind of shape, with a first location each."""
    groups: dict[tuple[str, str], list[str]] = {}
    for severity, where, what in findings:
        kind = re.sub(r"q\d+|\(\d+, \d+\)|\[.*?\]|\d+", "#", what)
        groups.setdefault((severity, kind), []).append(f"{where}: {what}")
    return {
        f"{severity}: {kind}": {"count": len(items), "first": items[0]}
        for (severity, kind), items in sorted(groups.items())
    }


# ----------------------------------------------------------- the ordering (flow) layer
#
# ``flow_order.check_flow`` reads the order off the saved model's Pauli flow and compares it
# with the schedule's timesteps (module docstring).  Zero violations is also what a blind
# check prints, so a verdict never goes out without its COVERAGE line, and ``check_flow``
# refuses outright rather than judging a subset.

#: Above this many non-boundary model vertices the flow layer refuses (a named
#: INCONCLUSIVE, never a false PASS): ``pyzx.gflow`` cannot be interrupted, so a ceiling is
#: the only guard.  No argument overrides it, so the layer has no off switch; tests
#: monkeypatch this global.  gflow time fits about 3e-8 * n^3.4 s, so n = 1000 stays
#: inside a 600 s budget; re-measure before raising it.
#: the flow layer refuses a model above this many non-boundary vertices: gflow cannot be
#: interrupted.  With the sparse focused-flow solve (``flow.fast_gflow``) it is seconds up
#: to ~13k vertices (every mqt circuit: ae_indep_32 9.5k 5 s, qft_indep_8 on
#: the Clifford+T set 13k 7 s) and minutes on the long Clifford+T circuits (hhl_indep_8
#: 35k 4.3 min, hhl_indep_10 62k 12.5 min, 7.5 GB); it was 1000 under the dense solve.
FLOW_MAX_VERTICES = 100_000

def _flow_refusal(detail: str) -> dict[str, Any]:
    """A flow verdict for a schedule the layer could not look at -- stated, not omitted."""
    return {
        "verdict": INCONCLUSIVE_UNSUPPORTED,
        "detail": detail,
        "lines": [f"flow: {INCONCLUSIVE_UNSUPPORTED} -- {detail}",
                  f"  coverage: none (pyzx {flow_order.PYZX_VERSION}); nothing was checked"],
        "assumes": {},
        "coverage": None,
    }


#: The two Pauli-flow relations the brief view prints side by side, as ``(arm, focus)``.
FLOW_ARMS = (("focused", True), ("nonfocused", False))


def _arm_entry(check: "flow_order.FlowCheck") -> dict[str, Any]:
    """One arm of the brief view: its verdict, its violations and its coverage counts."""
    c = check.coverage
    return {"verdict": str(check.verdict), "n": len(check.failures),
            # worst violation category (flow_order.FLOW_CATEGORIES); None on a PASS
            "category": check.category,
            "n_same_step": sum(1 for v in check.failures if v["category"] == flow_order.FLOW_SAME_STEP),
            "n_same_step_unrecorded": sum(1 for v in check.failures
                                          if v["category"] == flow_order.FLOW_SAME_STEP_UNRECORDED),
            "n_early": sum(1 for v in check.failures if v["category"] == flow_order.FLOW_EARLY),
            "inj": c.injections, "inj_seen": c.injections_checked,
            "timed": c.timed_dependencies,
            "deps": c.timed_dependencies + c.untimed_dependencies}


def _run_arm(doc: dict[str, Any], model: "zx.BaseGraph", focus: bool,
             labels: dict[int, int | None] | None = None) -> dict[str, Any]:
    """``check_flow`` under one arm, for the brief view.  Never raises: a failure is its
    own arm verdict, never swallowed into a pass.  ``labels`` is the same tripwire the
    stamped arm gets (``flow_layer``)."""
    try:
        return _arm_entry(flow_order.check_flow(doc, model, focus=focus, labels=labels))
    except Exception as exc:                       # noqa: BLE001 - reported, never silent
        return {"verdict": f"ERROR/{type(exc).__name__}", "n": None}


def flow_layer(doc: dict[str, Any], model_doc: dict[str, Any] | None, *,
               labels: dict[int, int | None] | None = None,
               model: "zx.BaseGraph | None" = None,
               both_arms: bool = False) -> tuple[dict[str, Any], dict[str, dict[str, Any]] | None]:
    """``(stats["flow"], arms)`` for one schedule: the flow block is ALWAYS a verdict, never
    an absence.

    Called from every path that reaches a ``Report``, including the ones that return before
    a diagram is built, because a schedule that cannot be built is the one most likely to
    be mis-ordered.  ``labels`` is ``_Diagram.label`` when a diagram was built, passed to
    ``check_flow`` as a TRIPWIRE: a model vertex D names that the record walk never reached
    is a hole in the walk, and the check refuses rather than reporting a clean subset.  ``model`` is ``pruned_graph(model_doc)`` when the caller already built it
    (``verify`` does); ``None`` builds it here.  Never raises: a failure here is named in the
    verdict, not propagated, because ``verify`` promises a verdict rather than a crash on any
    schedule.

    ``arms`` is ``None`` unless ``both_arms``: then it holds BOTH Pauli-flow relations for
    the brief view (``FLOW_ARMS``).  ``verify`` judges ONE arm, the one the router stamped
    (``flow_order.stamped_focus``: focused when none was stamped), and the two arms can
    disagree, so the brief view shows both.  The stamped arm's entry IS the check above, so
    gflow runs once per arm.  Above ``FLOW_MAX_VERTICES`` NEITHER arm runs, brief view
    included: both are INCONCLUSIVE/unsupported, so the brief view can never print a PASS
    beside a withheld verdict.
    """
    if model_doc is None:
        return _flow_refusal("no saved model, so the diagram whose Pauli flow defines the "
                             "order is not available (compiled by an older version?)"), None
    try:
        if model is None:
            model = pruned_graph(model_doc)
        boundary = set(model.inputs()) | set(model.outputs())
        size = sum(1 for v in model.vertices() if v not in boundary)
    except Exception as exc:  # noqa: BLE001 -- a verdict, never a crash; the type is named
        unavailable = {arm: {"verdict": f"UNAVAILABLE/{type(exc).__name__}", "n": None}
                       for arm, _focus in FLOW_ARMS}
        return (_flow_refusal(f"the ordering layer could not run: {type(exc).__name__}: {exc}"),
                unavailable if both_arms else None)
    stamped = flow_order.stamped_focus(doc)
    arms: dict[bool, dict[str, Any]] = {}  # focus -> the brief view's entry, as judged here
    if size > FLOW_MAX_VERTICES:
        flow = _flow_refusal(
            f"the saved model has {size} non-boundary vertices, over the flow layer's "
            f"ceiling of {FLOW_MAX_VERTICES}; gflow cannot be interrupted, so this "
            "schedule's order is NOT judged (raise verify_zx.FLOW_MAX_VERTICES to judge "
            "it: 62k vertices took 12.5 minutes)")
        if not both_arms:
            return flow, None
        withheld = {"verdict": INCONCLUSIVE_UNSUPPORTED, "n": None}
        return flow, {arm: dict(withheld) for arm, _focus in FLOW_ARMS}
    else:
        try:
            check = flow_order.check_flow(doc, model, focus=stamped, labels=labels)
        except Exception as exc:  # noqa: BLE001 -- a verdict, never a crash; the type is named
            flow = _flow_refusal(f"the ordering layer could not run: {type(exc).__name__}: {exc}")
            arms[stamped] = {"verdict": f"ERROR/{type(exc).__name__}", "n": None}
        else:
            flow = _flow_block(check)
            arms[stamped] = _arm_entry(check)
    if not both_arms:
        return flow, None
    return flow, {arm: arms[focus] if focus in arms else _run_arm(doc, model, focus, labels)
                  for arm, focus in FLOW_ARMS}


def _flow_block(check: "flow_order.FlowCheck") -> dict[str, Any]:
    """``stats["flow"]`` from a check that ran."""
    out: dict[str, Any] = dict(check.stats)
    out.update({
        "verdict": check.verdict,
        "detail": check.detail,
        "lines": check.summary_lines(),
        # keyed exactly like the physical layer's, so _assumed_counts registers A-GFLOW
        "assumes": dict(_assumed_counts([("assumed", "flow", a) for a in check.assumptions])),
        "coverage": asdict(check.coverage),
        "blind": check.coverage.blind,
        "clifford_stretch": check.clifford_stretch,
        "failures": [dict(v) for v in check.failures[:20]],
    })
    return out


#: the stage name a verdict wears when the ordering layer decided it
_FLOW_STAGE = "flow (gflow order vs the schedule's timesteps)"


def _promote_flow(verdict: str, stage: str, detail: str, stats: dict[str, Any]) -> tuple[str, str, str]:
    """Fold the ordering layer into the TOP-LEVEL verdict (the physical layer is only
    reported beside it).  ``_FLOW_YIELDS_TO`` says which verdicts outrank FAIL/flow.

    A top-level PASS means every layer concluded.  So an ordering layer that did NOT
    conclude (any INCONCLUSIVE: over ``FLOW_MAX_VERTICES``, a refusal, an exception in the
    record walk, an untimed dependency, or a missing block) takes a PASS or PASS/same-step
    down to that INCONCLUSIVE, by name; any FAIL or INCONCLUSIVE from the other layers
    stands, with the ordering layer's detail appended.
    """
    flow = stats.get("flow") or {}
    fv = flow.get("verdict")
    fd = flow.get("detail", "")
    if fv == PASS:
        return verdict, stage, detail
    if fv == PASS_SAME_STEP:
        # a PASS qualified by the ordering layer; any other verdict stands, with the note
        if verdict == PASS:
            return (PASS_SAME_STEP, f"{stage}; flow (same-step injections)",
                    f"{detail}; and the ordering layer: {PASS_SAME_STEP} -- {fd}")
        return verdict, stage, f"{detail}; and the ordering layer: {PASS_SAME_STEP} -- {fd}"
    if fv == FAIL_FLOW:
        if verdict in _FLOW_YIELDS_TO:
            return verdict, stage, f"{detail}; and the ordering layer: {FAIL_FLOW} -- {fd}"
        return FAIL_FLOW, _FLOW_STAGE, f"{fd}; the other layers said {verdict} ({stage}): {detail}"
    # every other flow verdict is an INCONCLUSIVE (or an absent block, which is one too)
    if fv is None:
        fv, fd = INCONCLUSIVE_UNSUPPORTED, "no ordering-layer verdict was recorded (stats['flow'] is missing)"
    if verdict in PASSING:
        return fv, _FLOW_STAGE, f"{fd}; the other layers said {verdict} ({stage}): {detail}"
    return verdict, stage, f"{detail}; and the ordering layer: {fv} -- {fd}"


def verify(
    doc: dict[str, Any],
    ir: dict[str, Any],
    model_doc: dict[str, Any],
    *,
    qasm_path: Path | None = None,
    budget_s: float = 600.0,
    physical: bool = True,
    both_arms: bool = False,
) -> Report:
    """Judge one routed schedule.  Never raises on a bad schedule.

    Three comparisons, each ``compare_to_model``-style (compose, full_reduce, exact residue):
      * CIRCUIT (the headline): the schedule's diagram D, on the circuit's whole register
        (pruned wires re-inserted), against the ORIGINAL QASM circuit's ZX diagram;
      * MODEL: D against the saved pruned model -- localises a failure to the records;
      * PHYSICAL: D rebuilt with every owner window's geometric parity structure
        (``owner_windows``), against the circuit, plus the geometry findings.
    The top-level verdict is the circuit comparison of the logical layer (when that
    cannot run -- no QASM, or the QASM changed since the compile -- it is the comparison
    with the saved model, which is made only for a model the compile certified); the physical
    layer's verdict is reported beside it (``stats["physical"]``).  The ORDERING layer
    (``stats["flow"]``) runs on EVERY path -- including the ones that give up before a
    diagram exists -- and, unlike the physical layer, is PROMOTED into the top-level verdict
    (``_promote_flow``).  ``both_arms`` also fills ``Report.arms`` for the brief view (see
    ``flow_layer``); the saved report is the same either way."""
    started = time.monotonic()
    base_assumptions = {"A-SIGN": 1, "A-CORNER": 1, "A-CLOSED": 1, "A-FOOTPRINT": 1}
    # the Pauli frame is information, never an assumption key: A-SIGN stands on every
    # verdict (module docstring)
    stats: dict[str, Any] = {"frame": {"gaps": frame_gaps(doc), "notes": frame_notes(doc)}}
    # A build refusal is captured, not returned: the ordering layer needs neither the
    # diagram nor a readable QASM, and an unbuildable schedule is the one most likely to
    # be mis-ordered.
    refusal: tuple[str, str, str] | None = None
    refusal_debts = False  # a malformed record states no debts
    built = model = None
    certified = False
    try:
        check_records(doc, ir)
        model = pruned_graph(model_doc)
        # the proof gates the MODEL comparison only: M^dagger o D = I gives D = M only when M
        # is unitary. The circuit is unitary by construction and the geometry never reads it.
        proofs = model_doc.get("proofs") or {}
        certified = bool(proofs.get("zx_normal_form") or proofs.get("tensor"))
        built = build_diagram(doc, model, physical=False)
    except Refusal as exc:
        refusal, refusal_debts = (exc.verdict, "stage 0/build", exc.detail), "io" in doc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        # a record too malformed for the checks above to name: still a verdict, never a crash
        refusal = (FAIL_RECORD, "stage 0/build", f"malformed record: {type(exc).__name__}: {exc}")
    # ``model`` is reused, not rebuilt; it is None only when stage 0 refused before building it
    stats["flow"], arms = flow_layer(doc, model_doc, labels=built.diagram.label if built is not None else None,
                                     model=model, both_arms=both_arms)
    for key, count in (stats["flow"]["assumes"] or {}).items():
        base_assumptions[key] = base_assumptions.get(key, 0) + count
    if refusal is not None:
        verdict, stage, detail = _promote_flow(*refusal, stats)
        return Report(verdict, stage, detail, assumptions=base_assumptions,
                      debts=debts_of(doc, model_doc) if refusal_debts else [], stats=stats,
                      seconds=time.monotonic() - started, arms=arms)
    assumptions = dict(base_assumptions)
    assumptions.update(built.assumptions)
    stats.update(built.stats)
    if certified:
        model_verdict, model_detail = compare_to_model(built.diagram.g, with_pauli_pi(model), budget_s=budget_s)
    else:
        model_verdict, model_detail = UNCERTIFIED_MODEL
    stats["model"] = {"verdict": model_verdict, "detail": model_detail, "certified": certified}
    verdict, stage, detail = model_verdict, "model (compose + full_reduce)", model_detail
    circuit = None
    approx = (model_doc.get("proofs") or {}).get("epsilon_bound")
    if qasm_path is None:
        stats["circuit"] = {"verdict": INCONCLUSIVE_UNSUPPORTED, "detail": "no QASM given"}
    elif approx:
        stats["circuit"] = {"verdict": INCONCLUSIVE_UNSUPPORTED,
                            "detail": f"--no-arbitrary-rotations: the compile is epsilon-equivalent (bound {approx}), not exact"}
    elif doc["io"].get("permutations"):
        stats["circuit"] = {"verdict": INCONCLUSIVE_UNSUPPORTED, "detail": "--drop-perm-wires relabels are not applied by E1 yet"}
    elif (changed := _qasm_changed(qasm_path, ir)) is not None:
        stats["circuit"] = {"verdict": INCONCLUSIVE_UNSUPPORTED, "detail": changed}
    else:
        notes = ""
        try:
            circuit, notes = circuit_graph(qasm_path)
            full = full_register_diagram(built, model, model_doc)
            cv, cd = compare_to_model(full, circuit, budget_s=budget_s)
        except Refusal as exc:
            circuit, cv, cd = None, exc.verdict, exc.detail
        except Exception as exc:  # an unreadable circuit is no verdict on the schedule
            circuit, cv, cd = None, INCONCLUSIVE_UNSUPPORTED, f"the circuit could not be read: {type(exc).__name__}: {exc}"
        if cv not in (PASS, FAIL_MAP, FAIL_ZERO):
            circuit = None  # undecided against the circuit: the physical layer uses the model
        stats["circuit"] = {"verdict": cv, "detail": cd, "qasm": str(qasm_path)}
        if notes:
            stats["circuit"]["cleaning"] = notes
        verdict, stage, detail = cv, "circuit (compose + full_reduce)", cd
        if cv == PASS and certified and model_verdict != PASS:
            detail += f"; but against the saved model: {model_verdict} ({model_detail})"
    if not physical:
        assumptions["A-NORMAL"] = 1  # every window taken as a normal piece, unchecked
    else:
        try:
            pbuilt = build_diagram(doc, model, physical=True)
            if circuit is not None:
                pv, pd = compare_to_model(full_register_diagram(pbuilt, model, model_doc), circuit, budget_s=budget_s)
            elif certified:
                pv, pd = compare_to_model(pbuilt.diagram.g, with_pauli_pi(model), budget_s=budget_s)
            else:
                pv, pd = UNCERTIFIED_MODEL
            severities = Counter(f[0] for f in pbuilt.findings)
            # a record-shape error or a pinned failing shape decides the layer; a shape with no
            # pin either way caps it at INCONCLUSIVE; a faithfully modelled non-normal window whose
            # comparison stays undecided (or has no certified reference) is still a defect;
            # else the comparison
            if severities["record"]:
                overall = FAIL_RECORD
            elif severities["defect"]:
                overall = FAIL_DEFECT
            elif severities["unmodelled"]:
                overall = INCONCLUSIVE_UNMODELLED
            elif severities["modelled"] and (pv == INCONCLUSIVE_UNDECIDED or (pv, pd) == UNCERTIFIED_MODEL):
                overall = FAIL_DEFECT
            else:
                overall = pv
            assumed = _assumed_counts(pbuilt.findings)
            for key, count in assumed.items():
                assumptions[key] = assumptions.get(key, 0) + count
            stats["physical"] = {
                "verdict": overall,
                "comparison": {"verdict": pv, "detail": pd},
                "parities": pbuilt.stats.get("parities", 0),
                "concluding_parities": pbuilt.stats.get("concluding_parities", 0),
                "concluding_unjudged": pbuilt.stats.get("concluding_unjudged", 0),
                "concluding_judges_disagree": pbuilt.stats.get("concluding_judges_disagree", 0),
                "concluding_arc_stricter": pbuilt.stats.get("concluding_arc_stricter", 0),
                "concluding_pocket_target_inert": pbuilt.stats.get("concluding_pocket_target_inert", 0),
                "concluding_pocket_target_target": pbuilt.stats.get("concluding_pocket_target_target", 0),
                "concluding_slice_offset_mismatch": pbuilt.stats.get("concluding_slice_offset_mismatch", 0),
                "concluding_pinches": {k[len("concluding_pinch_"):]: v for k, v in sorted(pbuilt.stats.items()) if k.startswith("concluding_pinch_")},
                "assumes": dict(assumed),
                "findings": _summarise(pbuilt.findings),
            }
        except Refusal as exc:
            stats["physical"] = {"verdict": exc.verdict, "detail": exc.detail}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            stats["physical"] = {"verdict": FAIL_RECORD, "detail": f"malformed geometry: {type(exc).__name__}: {exc}"}
    # the ordering layer is PROMOTED (unlike the physical layer, which is only reported)
    verdict, stage, detail = _promote_flow(verdict, stage, detail, stats)
    return Report(
        verdict,
        stage,
        detail,
        assumptions=assumptions,
        debts=debts_of(doc, model_doc),
        stats=stats,
        seconds=time.monotonic() - started,
        arms=arms,
    )


def verify_paths(
    schedule: Path,
    ir_path: Path,
    model_path: Path | None = None,
    *,
    qasm_path: Path | None = None,
    budget_s: float = 600.0,
    physical: bool = True,
    both_arms: bool = False,
    doc: dict[str, Any] | None = None,
    ir: dict[str, Any] | None = None,
) -> Report:
    """``verify`` from files; the model defaults to the one saved beside the IR and the
    QASM to the one the IR records as its source.

    ``doc`` / ``ir`` are the schedule and IR already in hand (the compile hook passes the
    document it built, validated and wrote, and the IR it read): they are then not read
    again from ``schedule`` / ``ir_path``.  ``ir_path`` still names the model and is what
    ``ir_matches`` hashes.  ``both_arms``: see ``verify``.

    Both early returns below still carry a ``stats["flow"]`` refusal (no trustworthy model
    is in hand to read the order from), so a missing layer never reads as a clean one."""
    if doc is None:
        doc = json.loads(Path(schedule).read_text(encoding="utf-8"))
    if ir is None:
        ir = json.loads(Path(ir_path).read_text(encoding="utf-8"))
    if qasm_path is None and (ir.get("source") or {}).get("qasm"):
        qasm_path = Path(ir["source"]["qasm"])
    model_path = Path(model_path) if model_path is not None else model_path_for(Path(ir_path))
    if not model_path.is_file():
        return Report(INCONCLUSIVE_UNSUPPORTED, "stage 0", f"no saved model at {model_path} (compiled by an older version?)",
                      stats={"flow": flow_layer(doc, None)[0]})
    model_doc = read_model_file(model_path)
    if not ir_matches(model_doc, Path(ir_path)):
        # the model exists but is NOT this IR's, and the whole flow layer rests on the two
        # sharing one vertex namespace -- so it is refused by name, not run on the wrong model
        return Report(INCONCLUSIVE_UNSUPPORTED, "stage 0", f"{model_path} was saved with a different IR than {ir_path}",
                      stats={"flow": _flow_refusal(
                          f"{model_path} was saved with a different IR than {ir_path}; the schedule's vertex ids "
                          "and the model's are not the same namespace, so no ordering claim is made")})
    return verify(doc, ir, model_doc, qasm_path=qasm_path, budget_s=budget_s, physical=physical,
                  both_arms=both_arms)


def brief_lines(stem: str, report: Report) -> list[str]:
    """Four lines: is the intended ZX what we built, is the pipe diagram sound, is the
    Pauli-flow order violated under each arm.  Detail ONLY for the layers that did not pass.

    A non-PASS layer prints its own detail, and anything short of PASS keeps its exact
    verdict string (INCONCLUSIVE never renders as a pass).  The standing caveats are in the
    full view (``--verbose``, or ``--verify-zx-verbose`` during a compile).

    The two flow arms are ``report.arms`` (``verify(..., both_arms=True)``), a pure read: a
    report without them (an early stage-0 return, or one built by hand) prints each arm as
    NOT RUN rather than recomputing anything.
    """
    def verdict_of(key: str) -> str:
        s = report.stats.get(key)
        return str(s["verdict"]) if s else "NOT RUN"

    # ZX = the ``circuit`` layer: D against pyzx's own reading of the QASM, neither side
    # from the router.  The ``model`` layer asks a different question and is often
    # INCONCLUSIVE (a --no-verify compile records no proof), so it is named only when it
    # is not a pass.
    zx = verdict_of("circuit")
    model_v = verdict_of("model")
    if model_v not in (PASS, "NOT RUN"):
        zx += f"   [model: {model_v}]"
    arms = report.arms or {arm: {"verdict": "NOT RUN", "n": None} for arm, _focus in FLOW_ARMS}
    flow = " | ".join(
        f"{arm} {a['verdict']}"
        + (f" ({a['n']} violation{'' if a['n'] == 1 else 's'}: {a.get('n_early', '?')} early, "
           f"{a.get('n_same_step_unrecorded', '?')} same-step unrecorded, "
           f"{a.get('n_same_step', '?')} same-step recorded)" if a["n"] else "")
        for arm, a in arms.items())
    # the labels keep their colons: tests grep for "flow:" and "coverage:" to pin that the
    # ordering layer and its coverage are both printed
    lines = [
        f"{stem}: {report.verdict}",
        f"  zx:        {zx}",
        f"  physical:  {verdict_of('physical') if 'physical' in report.stats else 'NOT RUN (--no-physical)'}",
        f"  flow:      {flow}",
    ]
    # coverage rides every verdict, brief or not: a check that saw no injections prints the
    # same word as a clean one.  Shown as ratios, since a count means nothing without its
    # denominator.
    seen = "/".join(str(a.get("inj_seen", "?")) for a in arms.values())
    total_inj = next((str(a["inj"]) for a in arms.values() if "inj" in a), "?")
    timed = ", ".join(f"{a.get('timed', '?')}/{a.get('deps', '?')} {arm}" for arm, a in arms.items())
    lines.append(f"  coverage:  injections seen {seen} of {total_inj}; "
                 f"dependencies timed {timed}")
    return lines


def summary_lines(stem: str, report: Report) -> list[str]:
    """The human-readable verdict, shared by the CLI and the compile hook."""
    lines = [f"{stem}: {report.verdict}  [{report.stage}, {report.seconds:.1f} s]", f"  {report.detail}"]
    for key in ("circuit", "model"):
        if key in report.stats:
            lines.append(f"  vs {key}: {report.stats[key]['verdict']} -- {report.stats[key]['detail']}")
    # the ordering layer with its COVERAGE: a blind check and a clean one give the same
    # word.  ``lines`` comes from ``FlowCheck.summary_lines``, so the coverage line cannot be
    # dropped without dropping the verdict with it.
    flow = report.stats.get("flow")
    if flow:
        lines.extend(f"  {line}" for line in flow["lines"])
    else:
        lines.append("  flow: NOT RUN (no stats['flow']) -- this Report predates the ordering layer "
                     "or was built by hand; it makes NO ordering claim")
    phys = report.stats.get("physical")
    if phys:
        lines.append(f"  physical layer: {phys['verdict']}"
                     + (f" (comparison {phys['comparison']['verdict']}, {phys['parities']} parities"
                        f"; concluding merges: {phys.get('concluding_parities', 0)} parities, {phys.get('concluding_unjudged', 0)} unjudged)"
                        if "comparison" in phys else f" -- {phys.get('detail')}"))
        for kind, info in (phys.get("findings") or {}).items():
            lines.append(f"    {info['count']:4d} x {kind}   e.g. {info['first']}")
    if report.assumptions:
        lines.append("  assumes: " + ", ".join(f"{k}x{v}" if v > 1 else k for k, v in sorted(report.assumptions.items())))
    lines.extend(f"  debt: {debt}" for debt in report.debts)
    return lines


def verify_after_compile(schedule: Path, ir_path: Path, qasm_path: Path, *, stream=None,
                         verbose: bool = False, doc: dict[str, Any] | None = None,
                         ir: dict[str, Any] | None = None) -> Report:
    """The ``--verify-zx`` compile hook: judge the raw schedule just written, print the
    verdicts, and save the full report as ``<ir-dir>/zx_verify/<stem>.json``.

    Prints the brief view by default and the full one under ``--verify-zx-verbose``.  The
    saved JSON is the full report either way, so nothing printed short is lost.
    ``doc`` / ``ir``: the schedule document and IR the compile already holds (``verify_paths``).
    """
    report = verify_paths(Path(schedule), Path(ir_path), qasm_path=Path(qasm_path),
                          both_arms=not verbose, doc=doc, ir=ir)
    out = Path(ir_path).parent / "zx_verify" / f"{Path(ir_path).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    stem = Path(ir_path).stem
    lines = summary_lines(stem, report) if verbose else brief_lines(stem, report)
    for line in lines:
        print(f"zx-verify {line}", file=stream or sys.stderr)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelob-verify",
        description=(
            "Check that a routed schedule implements its circuit: rebuild a ZX diagram from the "
            "schedule's records and compare it with the ZX model saved at compile time and with the "
            "QASM circuit, check the lattice geometry, and check the Pauli-flow order. Exits 0 when "
            "the headline verdict passes and the lattice-geometry layer did not fail (a geometry the "
            "checker cannot model is reported, not counted as a failure), and 1 otherwise. The input is a circuit name compiled with shelob --ir-dir."
        ),
    )
    parser.add_argument("stem", help="Circuit name without extension, e.g. tof_3. Reads <ir-dir>/<stem>.json, "
                        "<ir-dir>/zx_model/<stem>.json and <ir-dir>/spiders_schedule/<stem>.json.")
    parser.add_argument("--ir-dir", type=Path, required=True, help="Required. The directory the circuit was compiled into with shelob --ir-dir.")
    parser.add_argument("--schedule", type=Path, default=None, help="Raw schedule JSON to check (default: <ir-dir>/spiders_schedule/<stem>.json).")
    parser.add_argument("--qasm", type=Path, default=None, help="QASM file of the circuit (default: the source file recorded in the IR).")
    parser.add_argument("--budget", type=float, default=600.0, help="Time limit in seconds for each ZX comparison; a comparison that runs out is reported as inconclusive (default 600).")
    parser.add_argument("--no-physical", action="store_true", help="Skip the lattice-geometry check.")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print the full report, with every check's detail and its stated "
                             "assumptions, instead of the short summary.")
    args = parser.parse_args(argv)
    ir_path = args.ir_dir / f"{args.stem}.json"
    schedule = args.schedule or args.ir_dir / "spiders_schedule" / f"{args.stem}.json"
    brief = not (args.json or args.verbose)
    report = verify_paths(schedule, ir_path, qasm_path=args.qasm, budget_s=args.budget, physical=not args.no_physical,
                          both_arms=brief)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    elif args.verbose:
        print("\n".join(summary_lines(args.stem, report)))
    else:
        # brief is the default; it costs a second gflow run (the report judged one arm, the
        # brief view shows both), which the full view does not pay
        print("\n".join(brief_lines(args.stem, report)))
    # FAIL/flow exits 1 here like any non-PASS verdict (``_promote_flow`` puts it in
    # ``report.verdict``); PASS/same-step exits 0.  Only here: the compile hook's caller discards its Report, so
    # ``--verify-zx`` never changes the route or the exit status.
    physical_fails = str((report.stats.get("physical") or {}).get("verdict", "")).startswith("FAIL")
    return 0 if report.verdict in PASSING and not physical_fails else 1


if __name__ == "__main__":
    sys.exit(main())
