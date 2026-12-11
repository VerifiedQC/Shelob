"""Authoritative seam records for a routed joint measurement.

A ``joint_meas`` op record (``routing_schedule._serialize_operation``) carries
everything a lattice-surgery consumer needs about where and how each patch is
merged: ``raw`` (hub first, then legs with their bases), ``ports`` (the cell each
leg merges through), ``h_blocks`` (the Hadamard-conjugated cells) and ``region``
(the corridor).  Everything here is derived from the record, never from grid
adjacency, which reads a pass-by corridor as a merge and cannot see a wall
(the legacy ``meas_infer_xz`` lines, ``translate_spiders._infer_xz_string``).

Physics the records encode (Horsman et al. 2012, Litinski 2019):

* A seam between the ancilla and a patch measures the product of the two
  operators terminating on it.  The patch contributes its own Pauli, the basis
  of its leg: X on its ``ns`` faces, Z on its ``ew`` faces (``patch_face_axis``).
* A cross-class leg, i.e. one with ``(leg basis == hub basis) XOR wall`` False, is
  Horsman's two-step merge (``step`` 2: hub<->pipe at t, then cap<->target at t+1)
  or, under ``--kinked-legs``, a one-step ``kink``; the hub seam is ``step`` 1.  The
  one fusion-class leg is the ``--cut-lives`` rejoin, ``direct`` (``MECHANISMS``
  below); the removed ``split`` / ``cap`` / ``thread`` mechanisms are refused.
* ``wall`` marks a leg whose port cell is Hadamard-conjugated (``h_blocks`` /
  ``deferred_walls``): the cap cell is the Hadamard's physical space, and its
  seam with the target is the mixed XZ/ZX seam that fires at t+1 with the concluding
  merge (Z--H--Z: a walled leg has the hub's basis).
* The hub patch grows out of its own-colour face until the region touches every
  target.  The cross-class seams stay OFF at t; at the end of t the region is
  measured onto the caps (the split), and each cap merges with its target and
  is read out at t+1.

NOTE: this model is stated per the literature, not independently verified here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from translators.shelob.to_standard.shelob_src.routing.cell_tags import cell_key
from translators.shelob.to_standard.shelob_src.routing.record_names import corridor_owner
from translators.shelob.to_standard.shelob_src.translation.joint_meas_parse import legs_from_raw

Coord = tuple[int, int]

#: Default patch orientation (``initialize_chip``): X boundaries on the north/
#: south faces, Z boundaries on the east/west faces.  A rotated patch swaps them,
#: so read faces through :func:`patch_face_axis` with the patch's own orientation.
#: ``--birth-orient`` may give a temporary patch the rotated orientation.
PATCH_FACE_AXIS: dict[str, str] = {"X": "ns", "Z": "ew"}

#: ``rotated_of(q)``: is chip qubit q's patch in the rotated orientation right now?
RotatedOf = Callable[[int], bool]


def patch_face_axis(basis: str, rotated: bool = False) -> str:
    """Axis (``"ns"`` / ``"ew"``) of the faces carrying a patch's ``basis`` boundary."""
    axis = PATCH_FACE_AXIS[basis]
    if not rotated:
        return axis
    return "ew" if axis == "ns" else "ns"

_FACE_OF_STEP: dict[Coord, str] = {(-1, 0): "n", (1, 0): "s", (0, -1): "w", (0, 1): "e"}


def hub_basis(op: dict[str, Any]) -> str:
    """The hub's basis: the first leg of ``raw`` (the router emits the star centre first)."""
    legs = legs_from_raw(str(op["raw"]))
    if not legs:
        raise ValueError(f"{op_name(op)}: raw {op['raw']!r} lists no legs")
    return legs[0][1]


def conjugate(basis: str) -> str:
    """The other Pauli basis (the grown region is prepared and released in the hub's conjugate)."""
    if basis not in ("X", "Z"):
        raise ValueError(f"not a basis: {basis!r}")
    return "X" if basis == "Z" else "Z"


def op_name(op: Any) -> str:
    """The spider name an op record is filed under (``ancillas[0]``, else ``name``).

    Takes the serialized dict record or the router's ``routing_schedule.Operation``.
    """
    if isinstance(op, dict):
        ancillas = op.get("ancillas") or ()
        return str(ancillas[0]) if ancillas else str(op["name"])
    ancillas = op.ancillas or ()
    return str(ancillas[0]) if ancillas else str(op.name)


#: per-leg realisation mechanisms (``routing.leg_mechanism``): every cross-class leg is
#: the two-step ``horsman`` leg, except a ``--kinked-legs`` one-step ``kink``; the one
#: fusion-class leg is a ``--cut-lives`` rejoin, ``direct``.
MECHANISMS: tuple[str, ...] = ("horsman", "kink", "direct")
#: removed mechanisms an older routed document may carry; refused by name
_RETIRED_MECHANISMS: dict[str, str] = {
    "thread": "rule R7 same-basis threading was retired",
    "split": "the fusion-class mechanisms were retired",
    "cap": "the fusion-class mechanisms were retired",
}
#: mechanisms whose seam is OFF at the commit timestep and whose cap concluding-merges at t+1
TWO_STEP_MECHANISMS: frozenset[str] = frozenset({"horsman"})
#: ``--kinked-legs``: cross-class legs realised in ONE step -- seam ON at t --
#: by a corridor kinked one slice back (``routing.kink``).  Spends the region's one parity
#: bit, so rule R1 allows at most one per joint measurement.
ONE_STEP_CROSS_MECHANISMS: frozenset[str] = frozenset({"kink"})
#: ``--cut-lives``: the rejoin leg -- fusion-class, one step, seam ON at t,
#: no cap: the home-patch copy of a spider whose hub is its temporary-patch copy.
FUSION_MECHANISMS: frozenset[str] = frozenset({"direct"})
#: every mechanism whose seam is ON at t; rule R1 allows at most one per record
ONE_STEP_MECHANISMS: frozenset[str] = ONE_STEP_CROSS_MECHANISMS | FUSION_MECHANISMS


def refuse_retired_mechanism(mechanism: str, where: str) -> None:
    """Fail loud, by name, when ``mechanism`` is a removed leg mechanism
    (``thread`` / ``split`` / ``cap``): such a document comes from an
    older router and is not re-verified.  Any other value passes; the caller
    still checks it against its own vocabulary."""
    if mechanism in _RETIRED_MECHANISMS:
        raise ValueError(
            f"{where}: leg mechanism {mechanism!r} is no longer produced or read "
            f"({_RETIRED_MECHANISMS[mechanism]}); this document predates that and is refused"
        )


def wall_qubits(op: dict[str, Any]) -> frozenset[int]:
    """Every walled leg of a record: the qubits of its ``h_blocks`` plus its
    ``deferred_walls`` (a two-step leg whose H block rides its later
    ``concluding_merge`` corridor, so the owner's ``h_blocks`` cannot show it), plus an
    oriented kinked leg whose H block sits on its dip or rise (``kink_hadamard``)."""
    kinked = frozenset(
        int(e[0]) for e in (op.get("mechanisms") or ()) if str(e[1]) == "kink"
    ) if int(op.get("kink_hadamard", -1)) >= 0 else frozenset()
    return frozenset(int(block[0]) for block in (op.get("h_blocks") or ())) | frozenset(
        int(q) for q in (op.get("deferred_walls") or ())
    ) | kinked


def _xor_class_targets(op: dict[str, Any]) -> tuple[list[tuple[int, str]], frozenset[int]]:
    """``(legs, fusion qubits)`` from ``raw`` + ``h_blocks`` -- the XOR rule.

    A leg is fusion-class iff ``(leg basis == hub basis) XOR wall``, where the
    hub is the first leg of ``raw`` (a partial commit keeps leg order and requires
    the hub connected: ``partial_split_is_valid_fission``) and the wall legs come
    from ``wall_qubits``.  XOR, not OR: a cross-basis leg WITH a wall is
    fusion-class.  The router realises no fusion-class leg, so readers refuse a
    non-empty set (``leg_mechanisms_of``, ``validate_routed``); this function only
    classifies.  Off-chip legs (negative ids) have no patch and are skipped.
    Fails loud on a record with no legs in ``raw`` or a wall on the hub leg.
    """
    legs = legs_from_raw(str(op["raw"]))
    if not legs:
        raise ValueError(f"{op_name(op)}: joint_meas raw {op['raw']!r} lists no legs")
    hub_q, hub_basis = legs[0]
    walls = wall_qubits(op)
    if hub_q in walls:
        raise ValueError(
            f"{op_name(op)}: hub leg q{hub_q} carries a Hadamard wall; the "
            f"emitter tags non-centre legs only"
        )
    fusion = frozenset(
        q
        for q, basis in legs[1:]
        if q >= 0 and q != hub_q and ((basis == hub_basis) != (q in walls))
    )
    return legs, fusion


def leg_mechanisms_of(op: dict[str, Any]) -> dict[int, str]:
    """``{qubit: mechanism}`` for every non-hub chip leg of a ``joint_meas`` record.

    The single source of truth for every consumer.  A recorded ``mechanisms`` list
    is checked against ``raw``/``h_blocks``: every non-hub chip leg listed exactly
    once, the hub absent, every value in ``MECHANISMS``, and the ``direct`` legs
    exactly the fusion-class ones (any other fusion-class leg is refused, with or
    without the key).  Removed mechanisms are refused by name
    (``refuse_retired_mechanism``).  Non-joint kinds yield ``{}``.
    """
    if str(op["kind"]) != "joint_meas":
        return {}
    legs, fusion = _xor_class_targets(op)
    hub_q = legs[0][0]
    chip_legs = [q for q, _b in legs[1:] if q >= 0 and q != hub_q]
    recorded = op.get("mechanisms")
    direct = {int(e[0]) for e in (recorded or ()) if str(e[1]) in FUSION_MECHANISMS}
    if fusion - direct or direct - fusion:
        raise ValueError(
            f"{op_name(op)}: fusion-class leg(s) on q{sorted(fusion)} but direct leg(s) on "
            f"q{sorted(direct)} (leg basis == hub basis XOR wall); the router realises a "
            f"fusion-class leg only as a --cut-lives direct rejoin, so this document is refused"
        )
    if recorded is None:
        return {q: "horsman" for q in chip_legs}
    out: dict[int, str] = {}
    for entry in recorded:
        q, m = int(entry[0]), str(entry[1])
        refuse_retired_mechanism(m, f"{op_name(op)} q{q}")
        if m not in MECHANISMS:
            raise ValueError(f"{op_name(op)}: unknown leg mechanism {m!r} on q{q}")
        if q == hub_q:
            raise ValueError(f"{op_name(op)}: the hub q{q} carries a mechanism; only legs do")
        if q in out:
            raise ValueError(f"{op_name(op)}: q{q} listed twice in mechanisms")
        out[q] = m
    if set(out) != set(chip_legs):
        raise ValueError(
            f"{op_name(op)}: mechanisms name {sorted(out)} but raw lists chip legs "
            f"{sorted(chip_legs)}"
        )
    # Rule R1: one connected region released at the end of t yields ONE parity bit, so at
    # most one leg may be realised in a single step.
    one_step = sorted(q for q, m in out.items() if m in ONE_STEP_MECHANISMS)
    if len(one_step) > 1:
        raise ValueError(
            f"{op_name(op)}: {len(one_step)} one-step leg(s) on q{one_step}; one connected "
            f"region yields one parity bit, so at most one leg may be realised in one step"
        )
    return out


def two_step_target_qubits(op: dict[str, Any]) -> frozenset[int]:
    """Chip-patch targets whose seam is OFF at the commit timestep and whose
    concluding cap concluding-merges at t+1: every (horsman) leg.  Reads
    ``leg_mechanisms_of``.  Only ``joint_meas`` has legs; every other kind yields
    nothing.
    """
    return frozenset(
        q for q, m in leg_mechanisms_of(op).items() if m in TWO_STEP_MECHANISMS
    )


def readout_basis_for(op: dict[str, Any], q: int) -> str:
    """The basis a two-step leg's cap is read out in after its concluding merge.

    Horsman's cross-class leg: the HUB basis (Z_A for a Z hub -- the second merge
    is in the other type, so the hub-basis readout closes the CNOT).  Fails loud
    for a leg that has no cap.
    """
    mechanism = leg_mechanisms_of(op).get(q)
    if mechanism == "horsman":
        return hub_basis(op)
    raise ValueError(f"{op_name(op)}: q{q} is {mechanism!r}; only horsman legs are read out")


def caps_by_leg(op: dict[str, Any]) -> dict[int, list[Coord]]:
    """``{qubit: sorted cap cells}`` from the record's ``caps``.

    The raw ``cells`` map says only ``concluding <name>``; this is the per-leg
    truth the router wrote (``chip_maintenance.planned_cap_cells``).  Empty for a
    record without the key and for non-joint kinds.
    """
    out: dict[int, list[Coord]] = {}
    for entry in op.get("caps") or ():
        out.setdefault(int(entry[0]), []).append((int(entry[1]), int(entry[2])))
    for cells in out.values():
        cells.sort()
    return out


def cuts_for(op: dict[str, Any]) -> list[dict[str, Any]]:
    """Seams to CUT at the release: every 4-adjacent pair of cap cells that belong
    to two DIFFERENT two-step legs of ``op``.

    The release measures the trunk in the hub-conjugate basis and is a split;
    a cut is that same measurement on the line of qubits between two adjacent
    surviving caps, in the same round, so the two caps end the timestep as two
    patches instead of one.  Zero timesteps; derived from ``caps``, never
    stored.  Same-leg adjacent cells are one patch and are never cut; caps of
    different ops were never merged and need nothing.  Sorted for stable output:
    ``{"cells": [[r1,c1],[r2,c2]], "legs": [q1, q2]}`` with ``cells`` ordered.
    """
    two_step = two_step_target_qubits(op)
    owner: dict[Coord, int] = {}
    for q, cells in caps_by_leg(op).items():
        if q not in two_step:
            continue
        for cell in cells:
            owner[cell] = q
    out: list[dict[str, Any]] = []
    for (r, c), q in owner.items():
        for nb in ((r + 1, c), (r, c + 1)):  # each unordered pair once
            q2 = owner.get(nb)
            if q2 is None or q2 == q:
                continue
            a, b = sorted([(r, c), nb])
            out.append({"cells": [[a[0], a[1]], [b[0], b[1]]], "legs": sorted([q, q2])})
    out.sort(key=lambda d: (d["cells"], d["legs"]))
    return out


_STEP_OF_FACE: dict[str, Coord] = {"n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1)}


def _cap_outline(cells: set[Coord]) -> list[tuple[Coord, str]]:
    """The outer boundary of a 4-connected cell set as a cyclic list of
    ``(cell, side)`` edges, walked with the region on the left.

    Corners are lattice points ``(r, c)`` = the top-left corner of cell ``(r, c)``;
    each boundary edge is directed so that walking n -> w -> s -> e around a lone
    cell is one cycle. At a pinch corner (two cells touching diagonally) the walk
    takes the left-most continuation, which keeps the outer outline a single
    cycle. Fails loud when the edges do not close into ONE cycle (a hole, or a
    disconnected set): such a cap is not one patch and cannot be labelled.
    """
    edges: dict[tuple[Coord, Coord], tuple[Coord, str]] = {}
    for (r, c) in cells:
        tl, tr, bl, br = (r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)
        for side, (start, end) in (("n", (tr, tl)), ("w", (tl, bl)), ("s", (bl, br)), ("e", (br, tr))):
            dr, dc = _STEP_OF_FACE[side]
            if (r + dr, c + dc) not in cells:
                edges[(start, end)] = ((r, c), side)
    if not edges:
        return []
    by_start: dict[Coord, list[tuple[Coord, Coord]]] = {}
    for start, end in edges:
        by_start.setdefault(start, []).append((start, end))
    first = min(edges)
    walk: list[tuple[Coord, str]] = []
    cur = first
    while True:
        walk.append(edges[cur])
        start, end = cur
        d = (end[0] - start[0], end[1] - start[1])
        # left, straight, right relative to the travel direction d
        left = (-d[1], d[0])
        prefs = [left, d, (d[1], -d[0])]
        nxt = None
        for turn in prefs:
            cand = (end, (end[0] + turn[0], end[1] + turn[1]))
            if cand in edges:
                nxt = cand
                break
        if nxt is None:
            raise ValueError(f"cap outline breaks at corner {end}: cells {sorted(cells)}")
        if nxt == first:
            break
        if len(walk) > len(edges):
            raise ValueError(f"cap outline does not close: cells {sorted(cells)}")
        cur = nxt
    if len(walk) != len(edges):
        raise ValueError(
            f"cap {sorted(cells)} has more than one boundary cycle (hole or disconnected)"
        )
    return walk


def _alternation_options(labels: list[str | None]) -> dict[int, list[str]]:
    """For a cyclic label sequence with ``None`` = free (X or Z), every achievable
    alternation count -> one assignment achieving it (fixed labels kept)."""
    n = len(labels)
    if n == 0:
        return {}
    best: dict[int, list[str]] = {}
    for first in ("X", "Z"):
        if labels[0] is not None and labels[0] != first:
            continue
        # state: (current label) -> {count: assignment}
        states: dict[str, dict[int, list[str]]] = {first: {0: [first]}}
        for pos in range(1, n):
            nxt: dict[str, dict[int, list[str]]] = {}
            for lab in ("X", "Z"):
                if labels[pos] is not None and labels[pos] != lab:
                    continue
                for prev, counts in states.items():
                    for cnt, assign in counts.items():
                        c2 = cnt + (1 if prev != lab else 0)
                        nxt.setdefault(lab, {}).setdefault(c2, assign + [lab])
            states = nxt
        for last, counts in states.items():
            for cnt, assign in counts.items():
                total = cnt + (1 if last != first else 0)
                best.setdefault(total, assign)
    return best


def cap_labels(op: dict[str, Any], coord_of: Callable[[int], Coord | None]) -> list[dict[str, Any]]:
    """Boundary-type labels of every TWO-STEP cap of ``op`` after its release and
    cuts, and whether the cap is a logical qubit.

    Per cap (a ``horsman`` leg's cells, ``caps_by_leg``) the outer
    boundary is walked (``_cap_outline``) and each edge labelled: toward the leg's
    target patch = the leg's basis type (the seam); toward a released region cell
    or a cut neighbour (another leg's cap) = the HUB type, because the release
    measures in the hub-conjugate basis and a split in that basis exposes hub-type
    edges; everything else is FREE -- a fresh region's corner placement is ours,
    so free edges take whichever type gives the cap exactly 4 alternations (one
    logical qubit). A walled cap (its cell is an H block) is Hadamard-conjugated,
    so every one of its labels is flipped; the count is unchanged.

    ``corners``: ``"whole"`` -- 4 alternations reachable with whole cell edges;
    ``"mid-edge"`` -- only reachable by splitting free edges (``splits`` of them,
    each adding 2), which puts two same-type segments closer than d and degrades
    the cap's distance (NOTE: not handled); ``"impossible"`` -- the fixed edges alone force
    more than 4 alternations (two or more logical qubits), or the outline is not
    one cycle. The caller decides policy; this only classifies.
    """
    if str(op.get("kind")) != "joint_meas":
        return []
    mechanisms = leg_mechanisms_of(op)
    caps = caps_by_leg(op)
    hub = hub_basis(op)
    bases = {q: b for q, b in legs_from_raw(str(op["raw"]))}
    two_step = {q for q, m in mechanisms.items() if m in TWO_STEP_MECHANISMS}
    all_two_step_cells = {cell for q in two_step for cell in caps.get(q, ())}
    region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
    released = region - all_two_step_cells
    walls = {int(q) for q, _r, _c in (op.get("h_blocks") or ())}
    out: list[dict[str, Any]] = []
    for q in sorted(two_step):
        cells = set(caps.get(q, ()))
        if not cells:
            continue
        target = coord_of(q)
        if target is None:
            raise ValueError(f"{op_name(op)}: two-step leg q{q} has a cap but no chip cell")
        try:
            outline = _cap_outline(cells)
        except ValueError as exc:
            out.append({"q": q, "mechanism": mechanisms[q], "cells": [[r, c] for r, c in sorted(cells)],
                        "corners": "impossible", "reason": str(exc)})
            continue
        fixed: list[str | None] = []
        for (r, c), side in outline:
            dr, dc = _STEP_OF_FACE[side]
            nb = (r + dr, c + dc)
            if nb == target:
                fixed.append(bases[q])
            elif nb in released or (nb in all_two_step_cells and nb not in cells):
                fixed.append(hub)
            else:
                fixed.append(None)
        options = _alternation_options(fixed)
        reachable = sorted(options)
        entry: dict[str, Any] = {
            "q": q,
            "mechanism": mechanisms[q],
            "cells": [[r, c] for r, c in sorted(cells)],
        }
        if 4 in options:
            chosen, corners, splits = options[4], "whole", 0
        elif reachable and reachable[-1] < 4:
            chosen, corners, splits = options[reachable[-1]], "mid-edge", (4 - reachable[-1]) // 2
        else:
            chosen, corners, splits = options[reachable[0]] if reachable else [], "impossible", 0
        flip = q in walls
        sides: dict[str, dict[str, str]] = {}
        for ((r, c), side), lab in zip(outline, chosen):
            sides.setdefault(cell_key(r, c), {})[side] = conjugate(lab) if flip else lab
        entry.update({
            "sides": sides,
            "alternations": 4 if corners == "whole" else (reachable[-1] if corners == "mid-edge" else (reachable[0] if reachable else 0)),
            "corners": corners,
            "splits": splits,
        })
        out.append(entry)
    return out


CORRIDOR_KIND = "concluding_merge"


def corridor_kept_until(ops_by_slice: Iterable[tuple[int, dict[str, Any]]]) -> dict[tuple[str, Coord], int]:
    """``{(owner record name, kept cell): slice of its concluding_merge}`` over every
    corridor record of a document -- how long each kept cell legitimately stays
    tagged ``concluding <owner>`` (from the owner's commit to that slice, inclusive)."""
    out: dict[tuple[str, Coord], int] = {}
    for t, op in ops_by_slice:
        if str(op.get("kind")) != CORRIDOR_KIND:
            continue
        owner, _q = corridor_owner(op_name(op))
        for _kq, r, c in op.get("kept") or ():
            out[(owner, (int(r), int(c)))] = int(t)
    return out


def corridor_seam(
    op: dict[str, Any],
    coord_of: Callable[[int], Coord | None],
    owner: dict[str, Any] | None = None,
    rotated_of: RotatedOf | None = None,
) -> dict[str, Any]:
    """The concluding-merge seam of a two-step leg's ``concluding_merge`` record, checked
    against its geometry (and, when ``owner`` is given, against the owner's record).

    Rules: the target's port lies on the face its basis owns (``patch_face_axis``,
    in the target's own orientation -- ``rotated_of``, default unrotated);
    the corridor's first cell -- or the target itself when the corridor is empty --
    lies across the kept cell's recorded ``exit_face``; the port is the corridor's
    last cell (the kept cell itself when it is empty); the leg is a two-step leg of
    the owner and the kept cell is read out in the hub basis (``readout_basis_for``).
    A corridor naming a second leg (a removed grown-hub concluding merge) is refused;
    ``grown_hub`` / ``hub_q`` stay in the result (always False / None) because the
    standard schedule writes them.  Returns ``{"q", "basis", "port", "face", "wall", "step": 2, "hub": False,
    "mechanism", "kept", "corridor", "exit_face", "readout_basis", "slice_offset",
    "grown_hub", "hub_q"}``.
    """
    if str(op.get("kind")) != CORRIDOR_KIND:
        raise ValueError(f"{op_name(op)}: not a concluding_merge record")
    if op.get("group_targets"):
        raise ValueError(
            f"{op_name(op)}: a cross-basis GROUP concluding merge has one seam per target -- read it "
            f"with corridor_group_seam, not corridor_seam"
        )
    name = op_name(op)
    owner_name, q = corridor_owner(name)
    legs = legs_from_raw(str(op["raw"]))
    if not legs or legs[0][0] != q:
        raise ValueError(f"{name}: raw {op['raw']!r} does not lead with the target leg q{q}")
    if len(legs) > 1:
        raise ValueError(
            f"{name}: raw {op['raw']!r} names a second leg -- an R9 grown-hub concluding merge, retired; "
            f"this document predates that and is refused"
        )
    basis = legs[0][1]
    kept_cells = [(int(r), int(c)) for kq, r, c in (op.get("kept") or ()) if int(kq) == q]
    if len(kept_cells) != 1:
        raise ValueError(f"{name}: {len(kept_cells)} kept cell(s) for q{q}; the two-section form keeps one")
    kept = kept_cells[0]
    ports = {int(pq): (int(r), int(c)) for pq, r, c in (op.get("ports") or ())}
    port = ports.get(q)
    if port is None:
        raise ValueError(f"{name}: no merge port for q{q}")
    target = coord_of(q)
    if target is None:
        raise ValueError(f"{name}: target q{q} has no chip cell")
    face = face_between(port, target)
    axis = "ns" if face in "ns" else "ew"
    own_axis = patch_face_axis(basis, bool(rotated_of(q)) if rotated_of is not None else False)
    if own_axis != axis:
        raise ValueError(
            f"{name}: concluding merge in {basis} through the {face} face of {port}, but a patch's "
            f"{basis} boundary lies on its {own_axis} faces"
        )
    corridor = [(int(r), int(c)) for r, c in (op.get("region") or ())]
    exit_face = str(op.get("exit_face") or "")
    if exit_face not in _STEP_OF_FACE:
        raise ValueError(f"{name}: no exit_face recorded for the kept cell {kept}")
    dr, dc = _STEP_OF_FACE[exit_face]
    across = (kept[0] + dr, kept[1] + dc)
    first = corridor[0] if corridor else target
    if across != first:
        raise ValueError(
            f"{name}: exit face {exit_face} of kept cell {kept} faces {across}, but the corridor "
            f"starts at {first}"
        )
    if (corridor and port != corridor[-1]) or (not corridor and port != kept):
        raise ValueError(f"{name}: port {port} is not the corridor's last cell")
    readout = str(op.get("readout_basis") or "")
    if readout not in ("X", "Z"):
        raise ValueError(f"{name}: no readout_basis recorded for the kept cell")
    mechanism: str | None = None
    if owner is not None:
        mechanism = leg_mechanisms_of(owner).get(q)
        if mechanism not in TWO_STEP_MECHANISMS:
            raise ValueError(f"{name}: q{q} is {mechanism!r} on {op_name(owner)}, not a two-step leg")
        want = readout_basis_for(owner, q)
        if op.get("kept_hadamard"):
            want = conjugate(want)  # ``kept_hadamard``: the kept cell was Hadamard-conjugated
        if readout != want:
            raise ValueError(
                f"{name}: kept cell read out in {readout}, rule R6 says {want}"
            )
    return {
        "q": q,
        "basis": basis,
        "port": [port[0], port[1]],
        "face": face,
        "wall": bool(op.get("h_blocks")),
        "kept_hadamard": bool(op.get("kept_hadamard")),
        "step": 2,
        "hub": False,
        "mechanism": mechanism,
        "kept": [kept[0], kept[1]],
        "corridor": [[r, c] for r, c in corridor],
        "exit_face": exit_face,
        "readout_basis": readout,
        "slice_offset": int(op.get("slice_offset") or 0),
        "grown_hub": False,
        "hub_q": None,
    }


def corridor_group_seam(
    op: dict[str, Any],
    coord_of: Callable[[int], Coord | None],
    owner: dict[str, Any] | None = None,
    rotated_of: RotatedOf | None = None,
    patch_cells: Iterable[Coord] | None = None,
) -> dict[str, Any]:
    """``--group-cross-legs``: the concluding merge of a cross-basis GROUP -- ONE tree region from the
    kept cell to every target, measuring X_K (x) X_T1 ... (x) X_Tk (Litinski's
    multi-patch product).

    Checked, fail loud: the record names its lead (``<owner>_c<lead>``) first in
    ``group_targets`` and ``raw``; every target has ONE port, 4-adjacent to it on the
    face its basis owns; every ``kept`` entry is the SAME cell; the tree's root lies
    across ``exit_face``; the tree is connected and ACYCLIC (a thin tree: no hole);
    every port is a tree cell (any other adjacency to a group patch is a closed seam);
    no tree cell sits on a data patch (``patch_cells``: every patch cell live in the
    record's slice, when the caller knows them); and, given ``owner``, every target is a
    plain ``horsman`` leg keeping that cell, read out in the hub basis.  Returns the
    shared fields plus ``qs`` / ``bases`` / ``ports``."""
    if str(op.get("kind")) != CORRIDOR_KIND or not op.get("group_targets"):
        raise ValueError(f"{op_name(op)}: not a cross-basis group concluding_merge record")
    name = op_name(op)
    owner_name, lead = corridor_owner(name)
    qs = [int(q) for q in op["group_targets"]]
    if len(qs) < 2 or qs[0] != lead or len(set(qs)) != len(qs):
        raise ValueError(f"{name}: group_targets {qs} must list >= 2 distinct targets, lead q{lead} first")
    legs = legs_from_raw(str(op["raw"]))
    if [q for q, _b in legs] != qs:
        raise ValueError(f"{name}: raw legs {legs} do not match group_targets {qs}")
    bases = {q: b for q, b in legs}
    kept_cells = {(int(r), int(c)) for _kq, r, c in (op.get("kept") or ())}
    kept_qs = sorted(int(kq) for kq, _r, _c in (op.get("kept") or ()))
    if len(kept_cells) != 1 or kept_qs != sorted(qs):
        raise ValueError(f"{name}: a group keeps ONE cell for all of {qs}; record has {op.get('kept')}")
    (kept,) = kept_cells
    ports: dict[int, Coord] = {}
    for pq, r, c in (op.get("ports") or ()):
        if int(pq) in ports:
            raise ValueError(f"{name}: target q{pq} has two ports; one contact per target")
        ports[int(pq)] = (int(r), int(c))
    if sorted(ports) != sorted(qs):
        raise ValueError(f"{name}: ports {sorted(ports)} do not match group_targets {qs}")
    if op.get("h_blocks"):
        raise ValueError(f"{name}: a group is plain cross-basis legs only; it carries no H block")
    tree = [(int(r), int(c)) for r, c in (op.get("region") or ())]
    tree_set = set(tree)
    if len(tree_set) != len(tree) or not tree:
        raise ValueError(f"{name}: tree cells {tree} repeat or are empty")
    if patch_cells is not None:
        on_patch = sorted(tree_set & set(patch_cells))
        if on_patch:
            raise ValueError(f"{name}: tree cell(s) {on_patch} sit on data patch(es)")
    exit_face = str(op.get("exit_face") or "")
    if exit_face not in _STEP_OF_FACE:
        raise ValueError(f"{name}: no exit_face recorded for the kept cell {kept}")
    dr, dc = _STEP_OF_FACE[exit_face]
    root = (kept[0] + dr, kept[1] + dc)
    if root not in tree_set:
        raise ValueError(f"{name}: exit face {exit_face} of kept cell {kept} faces {root}, not a tree cell")

    def four(c: Coord):
        return ((c[0] - 1, c[1]), (c[0] + 1, c[1]), (c[0], c[1] - 1), (c[0], c[1] + 1))
    edges = sum(1 for a in tree for b in four(a) if b in tree_set) // 2
    seen = {root}
    stack = [root]
    while stack:
        cur = stack.pop()
        for nb in four(cur):
            if nb in tree_set and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    if seen != tree_set or edges != len(tree) - 1:
        raise ValueError(
            f"{name}: tree of {len(tree)} cells is {'disconnected' if seen != tree_set else 'cyclic'} "
            f"({edges} adjacencies); a group concluding merge is one THIN tree (no hole)"
        )
    # each target touches the tree at its port (any other adjacency is a closed seam);
    # the kept cell has no port record, so the root is the only tree cell that may touch it
    kept_touch = {c for c in tree if kept in four(c)}
    if kept_touch != {root}:
        raise ValueError(f"{name}: tree cells {sorted(kept_touch)} touch the kept cell; only the root may")
    face_of: dict[int, str] = {}
    for q in qs:
        target = coord_of(q)
        if target is None:
            raise ValueError(f"{name}: target q{q} has no chip cell")
        if ports[q] not in tree_set:
            raise ValueError(f"{name}: port {ports[q]} of q{q} is not a tree cell")
        face = face_between(ports[q], target)
        axis = "ns" if face in "ns" else "ew"
        own_axis = patch_face_axis(bases[q], bool(rotated_of(q)) if rotated_of is not None else False)
        if own_axis != axis:
            raise ValueError(
                f"{name}: q{q} concluding-merged in {bases[q]} through the {face} face of {ports[q]}, but a "
                f"patch's {bases[q]} boundary lies on its {own_axis} faces"
            )
        face_of[q] = face
    readout = str(op.get("readout_basis") or "")
    if readout not in ("X", "Z"):
        raise ValueError(f"{name}: no readout_basis recorded for the kept cell")
    if owner is not None:
        mech = leg_mechanisms_of(owner)
        caps = caps_by_leg(owner)
        walls = wall_qubits(owner)
        for q in qs:
            if mech.get(q) != "horsman" or q in walls:
                raise ValueError(f"{name}: q{q} is {mech.get(q)!r} (walled={q in walls}) on {op_name(owner)}; a group is plain horsman legs")
            if set(caps.get(q, ())) != {kept}:
                raise ValueError(f"{name}: owner keeps {sorted(caps.get(q, ()))} for q{q}, not the group cell {kept}")
            if readout != readout_basis_for(owner, q):
                raise ValueError(f"{name}: kept cell read out in {readout}, rule R6 says {readout_basis_for(owner, q)} for q{q}")
    return {
        "qs": qs,
        "q": lead,
        "bases": bases,
        "basis": bases[lead],
        "ports": {q: [p[0], p[1]] for q, p in ports.items()},
        "faces": face_of,
        "wall": False,
        "step": 2,
        "hub": False,
        "mechanism": "horsman",
        "kept": [kept[0], kept[1]],
        "corridor": [[r, c] for r, c in tree],
        "exit_face": exit_face,
        "readout_basis": readout,
        "slice_offset": int(op.get("slice_offset") or 0),
        "grown_hub": False,
        "hub_q": None,
    }


def face_between(port: Coord, patch: Coord) -> str:
    """Compass face of ``port`` that touches ``patch`` (``n``/``s``/``w``/``e``).

    Fails loud unless the two cells are 4-adjacent: a merge port that does not
    touch its patch is a corrupt record, not a case to label.
    """
    step = (patch[0] - port[0], patch[1] - port[1])
    face = _FACE_OF_STEP.get(step)
    if face is None:
        raise ValueError(f"port {port} is not 4-adjacent to patch {patch}")
    return face


def op_seams(
    op: dict[str, Any],
    coord_of: Callable[[int], Coord | None],
    rotated_of: RotatedOf | None = None,
) -> list[dict[str, Any]]:
    """One seam record per leg of a ``joint_meas`` record that has a merge port.

    ``{"q", "basis", "port": [r, c], "face", "wall", "step", "hub", "mechanism",
    "corridor_faces"}`` -- ``face`` is the port's face toward the patch,
    ``corridor_faces`` its faces toward other corridor cells (where a wall
    leg's cut with the unconjugated pipe runs), ``step`` 1 for the hub and 2 for
    every (horsman) leg, ``mechanism`` the per-leg realisation
    (``leg_mechanisms_of``; ``"hub"`` for the star centre).

    Fails loud if a leg's patch is not on the chip, its port is not 4-adjacent
    to it, or the face axis contradicts the basis in the patch's own orientation
    (``patch_face_axis``; ``rotated_of`` says which patches are rotated, default
    none).  Legs in ``raw`` without a port yield nothing (a defensive skip: a
    partial's unconnected legs are not in ``raw``).  Non-joint kinds yield ``[]``.
    """
    if str(op.get("kind")) != "joint_meas":
        return []
    legs = legs_from_raw(str(op["raw"]))
    if not legs:
        raise ValueError(f"{op_name(op)}: joint_meas raw {op['raw']!r} lists no legs")
    ports: dict[int, list[Coord]] = {}
    for q, r, c in (op.get("ports") or ()):
        ports.setdefault(int(q), []).append((int(r), int(c)))
    walls = wall_qubits(op)
    mechanisms = leg_mechanisms_of(op)
    two_step = frozenset(q for q, m in mechanisms.items() if m in TWO_STEP_MECHANISMS)
    region = {(int(r), int(c)) for r, c in (op.get("region") or ())}
    hub_q = legs[0][0]
    seams: list[dict[str, Any]] = []
    for q, basis in legs:
        if q < 0 or q not in ports:
            continue
        patch = coord_of(q)
        if patch is None:
            raise ValueError(f"{op_name(op)}: leg q{q} has a merge port but no chip cell")
        own = ports[q]
        if len(own) > 1:
            raise ValueError(f"{op_name(op)}: leg q{q} lists {len(own)} merge ports; a leg merges through exactly one")
        for port in own:
            rotated = bool(rotated_of(q)) if rotated_of is not None else False
            seams.append(_one_seam(op, q, basis, port, patch, region, walls, mechanisms, hub_q, two_step, rotated))
    return seams


def _one_seam(
    op: dict[str, Any],
    q: int,
    basis: str,
    port: Coord,
    patch: Coord,
    region: set[Coord],
    walls: frozenset[int],
    mechanisms: dict[int, str],
    hub_q: int,
    two_step: frozenset[int],
    rotated: bool = False,
) -> dict[str, Any]:
    """One seam record (see :func:`op_seams`)."""
    face = face_between(port, patch)
    axis = "ns" if face in "ns" else "ew"
    own_axis = patch_face_axis(basis, rotated)
    if own_axis != axis:
        raise ValueError(
            f"{op_name(op)}: leg q{q} merges in {basis} through the {face} face of "
            f"{port}, but a patch's {basis} boundary lies on its "
            f"{own_axis} faces"
        )
    corridor_faces = sorted(
        _FACE_OF_STEP[(dr, dc)]
        for dr, dc in _FACE_OF_STEP
        if (port[0] + dr, port[1] + dc) in region
    )
    return {
        "q": q,
        "basis": basis,
        "port": [port[0], port[1]],
        "face": face,
        "wall": q in walls,
        "step": 2 if q in two_step else 1,
        "hub": q == hub_q,
        # "hub" for the star centre, else the leg's mechanism (leg_mechanisms_of)
        "mechanism": "hub" if q == hub_q else mechanisms[q],
        "corridor_faces": corridor_faces,
    }


def assert_wall_cells_are_whole_tiles(
    name: str,
    region: Iterable[Sequence[int]],
    h_blocks: Iterable[Sequence[int]],
) -> None:
    """Fail loud unless every Hadamard-conjugated cell is a whole corridor tile of this op.

    The conjugated set is then a union of whole tiles, so the wall (its boundary)
    is a closed curve that ends only on the outer code boundary, where a type change
    is an ordinary patch corner.  A twist needs a wall that ends in the bulk, so
    this is the twist-free argument.  ``h_blocks_for`` already places each H block on
    the walled leg's own port; this re-checks it against the recorded region.
    """
    corridor = {(int(r), int(c)) for r, c in region}
    for block in h_blocks:
        q, r, c = (int(block[0]), int(block[1]), int(block[2]))
        if (r, c) not in corridor:
            raise ValueError(
                f"{name}: H block q{q} at {(r, c)} is not a cell of the op's region; the "
                f"wall must be the closed boundary of a whole corridor tile"
            )
