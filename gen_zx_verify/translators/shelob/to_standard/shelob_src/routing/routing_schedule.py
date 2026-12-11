"""
Routing schedule: chip snapshots plus per-timestep operation lists for JSON export.

``snapshots[0]`` is the chip **before** the first routing timestep (placement only).
``snapshots[t]`` is the chip **after** timestep ``t`` finishes (``t >= 1``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from translators.shelob.to_standard.shelob_src.helpers.chip_object import ChipGrid
from translators.shelob.to_standard.shelob_src.routing.cell_tags import INIT_ROLE, cell_key, patch_xy
from translators.shelob.to_standard.shelob_src.translation.fixup_reads import annotate_fixup_reads
from translators.shelob.to_standard.shelob_src.translation.lives import derive_lives



@dataclass(frozen=True)
class Operation:
    """One scheduled op, serialised as one record of the schedule document."""

    name: str
    qubits: tuple[int, ...]
    ancillas: tuple[str, ...]
    raw: str
    #cells that physically realised this op, captured AT COMMIT TIME: corridors are
    #released as soon as an op commits, so the end-of-timestep snapshot cannot show them.
    region: tuple[tuple[int, int], ...] = ()
    #the cell each leg actually merged through: (qubit, row, col). Authoritative
    #(the router's own leg_merge_ports), not inferred from adjacency -- a corridor
    #passing a patch touches faces that are NOT ports.
    ports: tuple[tuple[int, int, int], ...] = ()
    #the H blocks: (qubit, row, col) of each ``hadamard`` leg's merge port, a
    #Hadamard-conjugated cell whose seam is an e<->m domain wall.  Never the hub's
    #port, always a whole tile of the region (so the wall is closed and twist-free),
    #a subset of ``ports``.  Every non-hub leg is two-step, so a joint_meas record
    #carries none: a walled leg's H block is on its concluding_merge.
    h_blocks: tuple[tuple[int, int, int], ...] = ()
    #wire timeline breaks applied right before this op committed, one per patch:
    #(chip qubit, basis the old life was measured out in, basis the fresh one was
    #prepared in).  A readout plus a preparation take no timestep, so this is the
    #only place the schedule states them.
    reinits: tuple[tuple[int, str, str], ...] = ()
    #(chip qubit, patch life) for every leg on a line that BREAKS: the index of the
    #``lines[label]["segments"]`` entry the leg sits on.  Read this, not ``reinits``,
    #to ask "which patch life is this op on?": ``reinits`` records only the break
    #EVENT, once, on the fresh life's first op.
    patch_lives: tuple[tuple[int, int], ...] = ()
    #how each NON-HUB chip leg is realised, (qubit, mechanism) in ``raw`` order;
    #always "horsman" (two-step leg: concluding merge at t+1, read out in the hub basis).
    #Decided by ``routing.leg_mechanism.leg_mechanisms``, read through
    #``translation.seams.leg_mechanisms_of``.  Empty for every non-joint op.
    mechanisms: tuple[tuple[int, str], ...] = ()
    #the concluding cap cells PER LEG: (qubit, row, col) for every cell
    #``mark_concluding`` stamps for that leg (``chip_maintenance.planned_cap_cells``).
    #The snapshot's bare ``concluding <name>`` tag cannot say whose cap a cell is;
    #the cut derivation and per-leg validators need that.  A cell shared by two
    #legs appears once per leg.  Empty for every non-joint op.
    caps: tuple[tuple[int, int, int], ...] = ()
    #fields of a ``concluding_merge`` record (the concluding merge of a two-step leg,
    #routed at t+k from the owner's kept trunk cell): ``kept`` is that cell
    #(qubit, row, col); ``readout_basis`` the hub basis the kept cell is read out in
    #(``seams.readout_basis_for``); ``exit_face`` the wall face the corridor left
    #through; ``slice_offset`` how many slices after the owner's commit it lands
    #(1 = the next slice; more when deferred).  Empty on every other record.
    kept: tuple[tuple[int, int, int], ...] = ()
    #``--group-cross-legs``: a ``concluding_merge`` serving a GROUP (the unwalled
    #horsman legs of one op, sharing ONE kept cell) lists every target, lead first.
    #Its region is one thin tree touching each target at one port: one window
    #measuring X_K (x) X_T1 ... (x) X_Tk.  Empty for an ordinary one-leg concluding merge.
    group_targets: tuple[int, ...] = ()
    readout_basis: str = ""
    exit_face: str = ""
    slice_offset: int = 0
    #kept cells grown on a trunk dangling off the hub: the trunk extends the hub
    #only if its far face is prepared in the HUB's colour.  (row, col, face) of
    #every such hub-coloured dead-end face.  Empty otherwise.
    tips: tuple[tuple[int, int, str], ...] = ()
    #``--kinked-legs``: the kinked one-step leg's cells in
    #slice t-1, (qubit, row, col) -- fresh ancilla that carries the pipe's boundary-type
    #change one timestep back.  Empty (and never written) on every other record.
    kink: tuple[tuple[int, int, int], ...] = ()
    #``--kinked-legs`` (``routing.kink_route``): the kinked leg's whole path in order,
    #(row, col, slice, cube) with slice 0 = t and -1 = t-1 and cube the tqec wall letters
    #on x, y, z ("XZX"), from the cell beside the hub's region to the leg's port; and the
    #index of the node whose pipe FROM its predecessor carries the H block (a dip or a
    #rise; -1 = none).  Empty on every other record.
    kink_path: tuple[tuple[int, int, int, str], ...] = ()
    kink_hadamard: int = -1
    #walled two-step legs, whose H block rides the later ``concluding_merge``
    #instead of ``h_blocks``.  The class rule (``seams._xor_class_targets``) still
    #needs to know the leg is walled.  Empty otherwise.
    deferred_walls: tuple[int, ...] = ()
    #``kept_hadamard`` (``concluding_merge``): the walled leg's H block is a
    #transversal H on its kept cell between the owner's slice and the next (a time-like
    #Hadamard), not a corridor tile; the record then reads like an unwalled leg off a
    #hub of the conjugate basis (``readout_basis`` = conjugate of the owner's hub).
    kept_hadamard: bool = False

    #Schedule -> ZX records: the ZX vertex each leg of this record
    #realises, (chip qubit, IR line, patch life, vertex, basis, position) in the
    #schedule item's leg order -- the hub first on a joint op, only the legs this
    #record connects (a ``_pN`` part or a ``concluding_merge`` names the ones in its
    #``qubits``; a ``no_op`` its one patch). ``life`` is the index of the line's
    #``segments`` entry holding the vertex, 0 on a line that never breaks;
    #``basis`` the basis the leg merges in, None for ``no_op`` / ``reset``;
    #``position`` the vertex's index in the IR line's ``nodes`` (wire order). With
    #the document's ``io`` block this is what ``translation.lives`` derives every
    #patch life's preparation and readout from. Empty on hand-built schedules
    #without IR lines.
    zx_legs: tuple[tuple[int, str, int, int, str | None, int], ...] = ()
    #a gadget-form phase (``meas[meas_Z[s4], meas_X[3/8]]``): the colour of the
    #absorbed tip riding the angle, and the tip's ZX vertex (the IR's ``gadgets``).
    #``raw`` keeps the ``meas[meas_Z[q4], 3/8]`` form, which drops the tip's colour.
    #Unset on a leaf rotation and on every other record.
    angle_basis: str = ""
    tip_vertex: int | None = None


def h_blocks_for(legs, ports: dict, deferred: frozenset[int] = frozenset()) -> tuple[tuple[int, int, int], ...]:
    """``Operation.h_blocks`` from a spider's legs and its ``leg_merge_ports``.

    Fails loud if a Hadamard leg has no merge port: the H block IS the port cell,
    so a connected Hadamard leg without one is a router regression, not a case
    to export silently as "no H block".

    ``deferred`` names two-step legs: they have no port on THIS record (their H
    block rides the later ``concluding_merge``), so they are skipped.

    Also fails loud if a Hadamard leg's port is the hub's port (``legs[0]``) or a
    plain leg's port: conjugating a cell shared with the hub flips the hub's own
    seam, and one shared with a plain leg walls that leg too.
    """
    hub_port = ports.get(legs[0].qubit) if legs else None
    plain_ports = {
        ports[leg.qubit]: leg
        for leg in legs[1:]
        if not getattr(leg, "hadamard", False) and leg.qubit in ports
    }
    blocks: list[tuple[int, int, int]] = []
    for leg in legs:
        if not getattr(leg, "hadamard", False):
            continue
        if leg.qubit in deferred:
            continue
        if leg.qubit not in ports:
            raise ValueError(
                f"Hadamard leg q{leg.qubit} ({leg.meas}) committed without a merge "
                f"port; its H block cannot be designated"
            )
        r, c = ports[leg.qubit]
        if (r, c) == hub_port:
            raise ValueError(
                f"Hadamard leg q{leg.qubit} ({leg.meas}) merge port {(r, c)} is also "
                f"the hub's merge port on q{legs[0].qubit}; hub and target share a "
                f"port cell, so its H block would conjugate the hub's seam -- router "
                f"regression (the seed bootstrap must exclude the hub port for wall legs)"
            )
        if (r, c) in plain_ports:
            other = plain_ports[(r, c)]
            raise ValueError(
                f"Hadamard leg q{leg.qubit} ({leg.meas}) merge port {(r, c)} is also "
                f"the merge port of plain leg q{other.qubit} ({other.meas}); its H "
                f"block would wall that leg too -- router regression"
            )
        blocks.append((int(leg.qubit), int(r), int(c)))
    return tuple(blocks)

#standardizes the capitalization of the operation name
def _export_op_kind(op_name: str) -> str:
    """``meas_Xs`` -> ``meas_x``; ``meas_Zs`` -> ``meas_z``; else lowercased name."""
    n = op_name.lower()
    if n.startswith("meas_x"):
        return "meas_x"
    if n.startswith("meas_z"):
        return "meas_z"
    return op_name.lower()


def _serialize_operation(op: Operation) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": _export_op_kind(op.name),
        "name": op.name,
        "qubits": list(op.qubits),
        "ancillas": list(op.ancillas),
        "raw": op.raw,
        "region": [[int(r), int(c)] for r, c in op.region],
        "ports": [[int(q), int(r), int(c)] for q, r, c in op.ports],
    }
    # Optional fields are written only when non-empty; readers treat a missing key as ().
    if op.h_blocks:
        record["h_blocks"] = [[int(q), int(r), int(c)] for q, r, c in op.h_blocks]
    if op.reinits:
        record["reinit"] = [[int(q), str(t), str(i)] for q, t, i in op.reinits]
    if op.patch_lives:
        record["patch_lives"] = [[int(q), int(life)] for q, life in op.patch_lives]
    if op.mechanisms:
        record["mechanisms"] = [[int(q), str(m)] for q, m in op.mechanisms]
    if op.caps:
        record["caps"] = [[int(q), int(r), int(c)] for q, r, c in op.caps]
    # concluding_merge (concluding merge) fields
    if op.kept:
        record["kept"] = [[int(q), int(r), int(c)] for q, r, c in op.kept]
    if op.group_targets:
        record["group_targets"] = [int(q) for q in op.group_targets]
    if op.readout_basis:
        record["readout_basis"] = str(op.readout_basis)
    if op.kept_hadamard:
        record["kept_hadamard"] = True
    if op.exit_face:
        record["exit_face"] = str(op.exit_face)
    if op.slice_offset:
        record["slice_offset"] = int(op.slice_offset)
    if op.tips:
        record["tips"] = [[int(r), int(c), str(f)] for r, c, f in op.tips]
    if op.kink:
        record["kink"] = [[int(q), int(r), int(c)] for q, r, c in op.kink]
    if op.kink_path:
        record["kink_path"] = [[int(r), int(c), int(sl), str(cube)] for r, c, sl, cube in op.kink_path]
        record["kink_hadamard"] = int(op.kink_hadamard)
    if op.deferred_walls:
        record["deferred_walls"] = [int(q) for q in op.deferred_walls]
    # Schedule -> ZX records
    if op.zx_legs:
        record["zx_legs"] = [
            [int(q), str(line), int(life), int(vertex), None if basis is None else str(basis), int(pos)]
            for q, line, life, vertex, basis, pos in op.zx_legs
        ]
    if op.angle_basis:
        record["angle_basis"] = str(op.angle_basis)
    if op.tip_vertex is not None:
        record["tip_vertex"] = int(op.tip_vertex)
    return record

#find qubit operation 
def _qubit_xy_on_grid(grid: ChipGrid, qid: Any) -> list[int] | None:
    """
    Return ``[x, y]`` where ``x`` is column index and ``y`` is row index on ``grid``,
    or ``None`` if no cell carries this ``qubit_id``.
    """
    target = int(qid)
    for r in range(grid.rows):
        for c in range(grid.cols):
            q = grid[r, c].meta.get("qubit_id")
            if q is not None and int(q) == target:
                return patch_xy(r, c)
    return None


#finds the location of all of the qubits for the operation
def _operation_with_locations(grid: ChipGrid, op: dict[str, Any]) -> dict[str, Any]:
    out = dict(op)
    qids = op.get("qubits", ())
    out["qubit_location"] = [_qubit_xy_on_grid(grid, q) for q in qids]
    return out

@dataclass
class RouteCounters:
    """Router-side tallies that the schedule document itself does not carry.

    Filled by ``route_spiders_until_done`` and read by ``--detailed-log``
    (``helpers.stats.compute_detailed_stats``):

    * ``schedule_layers`` -- every IR layer the router walked. One timestep per
      layer is the floor, so ``timesteps - len(schedule_layers)`` is how far a
      route ran over it.
    * ``split_commits`` -- every partial commit (``<name>_pN``) made because a
      spider could not join ALL of its legs in the timestep it started; a spider
      split twice counts twice.
    * ``split_spider_names`` -- the spiders split at least once.
    """

    schedule_layers: set[int] = field(default_factory=set)
    split_commits: int = 0
    split_spider_names: set[str] = field(default_factory=set)
    #: ``--concluding-merge-plan`` (``routing.concluding_merge_plan``), all zero when off:
    #: two-step legs whose concluding-merge corridor was chosen at their owner's commit
    #: (``concluding_planned``), those that replayed it unchanged at t+1 (``concluding_replayed``),
    #: those that found a cell taken and searched again (``concluding_replanned`` -- ``strict``
    #: raises instead, so a clean corpus run has zero), and the legs left unserved
    #: because no eligible kept cell had a routable concluding merge (``concluding_plan_deferred``).
    concluding_planned: int = 0
    concluding_replayed: int = 0
    concluding_replanned: int = 0
    concluding_plan_deferred: int = 0
    #: ``--cut-lives``: growths that routed a held ``direct`` rejoin alone, ahead of
    #: two-step legs that stayed unroutable (``spider_router.REJOIN_FIRST_AFTER``)
    rejoin_first: int = 0


#chip status at each timestep 
@dataclass
class RoutingSchedule:
    """Stores chip copies after each timestep plus completed ops for that timestep."""

    snapshots: list[ChipGrid] = field(default_factory=list)
    timestep_operations: list[list[dict[str, Any]]] = field(default_factory=list, repr=False)
    #: Router tallies for --detailed-log (see RouteCounters). Deliberately NOT
    #: serialized into the document: the document is byte-compared against
    #: golden files.
    counters: RouteCounters = field(default_factory=RouteCounters, repr=False)

    #: ``--pauli-flow``: ``{variant, digest, enforced}`` for the magic-state injection
    #: order the layering was built against.  The DIGEST matters: the two gflow
    #: variants give identical layers and differ only in their correction sets, so a
    #: variant label alone cannot detect a flip.  ``validate_routed`` joins it to the IR.
    pauli_flow: dict | None = field(default=None, repr=False)
    #: ``--pauli-flow``: the IR's ``{deps, op_of}`` (the producer's dependencies), read
    #: to write each injection's ``fixup_reads`` (``translation.fixup_reads``); never
    #: written to the document itself.
    flow_fixups: dict | None = field(default=None, repr=False)
    #: ZX_FAILED provenance: the compile-time equivalence proof did not hold.  Set from
    #: the IR by the controller; absent on a healthy run.
    zx_equivalence: dict | None = field(default=None, repr=False)
    #: The route's register links, from the IR it routed (``depth_schedule.register_io``):
    #: which patch life receives each circuit input and delivers each output, plus the
    #: IR's ``hadamard_frame``, ``permutations`` and ``pruned_lines``. Written as the
    #: document's ``io`` block, with the ``lives`` block derived from it and the
    #: records' ``zx_legs``; None (a hand-built schedule) writes neither.
    io: dict[str, Any] | None = field(default=None, repr=False)
    #: ``--cut-lives`` births per slice (``routing.births``): ``[[q, row, col], ...]``,
    #: parallel to ``snapshots``; a slice with none writes no ``births`` key.
    timestep_births: list[list[list[int]]] = field(default_factory=list, repr=False)

    def begin(self, chip: ChipGrid) -> None:
        """
        Record timestep **0**: chip state immediately before the first routing
        timestep. Call exactly once per routing run.
        """
        if self.snapshots:
            raise ValueError("begin() was already called; create a new RoutingSchedule.")
        self.snapshots.append(chip.copy())
        self.timestep_operations.append([])
        self.timestep_births.append([])

    #adds the next timestep to the schedule using a copy of the chip and the operations that were completed
    def record_after_timestep(self, chip: ChipGrid, scheduled_ops: Sequence[Operation] | None = None,
                              births: Sequence[Sequence[int]] = ()) -> None:
        """
        Append a snapshot of ``chip`` after a routing timestep completes, plus
        ``scheduled_ops`` serialized for :func:`write_schedule_json`.
        """
        if not self.snapshots:
            raise ValueError("Call begin(chip) before record_after_timestep(...).")
        self.snapshots.append(chip.copy())
        ops = scheduled_ops or ()
        self.timestep_operations.append([_serialize_operation(op) for op in ops])
        self.timestep_births.append([[int(x) for x in b] for b in births])

    #schedule document for the standard schedule json 
    def build_schedule_document(self) -> dict[str, Any]:
        """Build the JSON-serializable tree (does not write a file)."""
        if len(self.timestep_operations) != len(self.snapshots):
            raise RuntimeError("internal mismatch: snapshots vs timestep_operations")

        timesteps_out: list[dict[str, Any]] = []
        for k, grid in enumerate(self.snapshots):
            qubits: dict[str, str] = {}
            qubit_xy: dict[str, list[int]] = {}
            cells: dict[str, str] = {}

            for r in range(grid.rows):
                for c in range(grid.cols):
                    cell = grid[r, c]
                    qid = cell.meta.get("qubit_id")
                    if qid is not None:
                        key = str(int(qid))
                        qubit_xy[key] = patch_xy(r, c)
                        role = cell.meta.get("schedule_role")
                        if isinstance(role, str) and role:
                            qubits[key] = role
                        else:
                            qubits[key] = INIT_ROLE if cell.status.startswith("init:") else cell.status
                        continue

                    pr = cell.meta.get("path_route")
                    if isinstance(pr, str) and pr:
                        cells[cell_key(r, c)] = pr

            timesteps_out.append(
                {
                    "timestep": k,
                    "operations": [
                        _operation_with_locations(grid, op)
                        for op in self.timestep_operations[k]
                    ],
                    "qubits": qubits,
                    "qubit_xy": qubit_xy,
                    "cells": cells,
                    **({"births": self.timestep_births[k]}
                       if k < len(self.timestep_births) and self.timestep_births[k] else {}),
                }
            )

        if self.flow_fixups is not None:
            annotate_fixup_reads(timesteps_out, self.flow_fixups["deps"], self.flow_fixups["op_of"])

        # The chip size is not recoverable from the snapshots: ancilla site ids in the
        # standard schedule are row-major over the FULL grid, so the occupied bounding
        # box would renumber them. Recorded so the standard schedule can be rebuilt
        # from this document alone (``translation.raw_to_standard``).
        dims = {(grid.rows, grid.cols) for grid in self.snapshots}
        if len(dims) != 1:
            raise RuntimeError(f"internal mismatch: snapshots disagree on the chip size: {sorted(dims)}")
        ((rows, cols),) = dims
        doc: dict[str, Any] = {"chip": {"rows": int(rows), "cols": int(cols)}, "timesteps": timesteps_out}
        if self.pauli_flow is not None:
            # Absent here while the IR HAS a flow block is a refusal in
            # validate_routed, not a skip: a dropped key must not read as
            # "nothing to check".
            doc["pauli_flow"] = dict(self.pauli_flow)
        if self.zx_equivalence is not None:
            # ZX_FAILED: carried on the schedule so a reader of the schedule alone
            # cannot mistake it for one proven equivalent to the circuit.
            doc["zx_equivalence"] = dict(self.zx_equivalence)
        if self.io is not None:
            # Schedule -> ZX records: the register links, and every patch life's
            # preparation and readout (``translation.lives``) -- derived from the
            # records, so anything that moves records recomputes it
            doc["io"] = json.loads(json.dumps(self.io))  # a copy: documents get edited
            doc["lives"] = derive_lives(self.timestep_operations, self.io)
        return doc


def write_schedule_json(doc: dict[str, Any], schedule_dir: Path, *, filename: str) -> Path:
    """
    Write ``doc`` (a :meth:`RoutingSchedule.build_schedule_document` tree, built ONCE by
    the caller and shared with every other consumer) to ``schedule_dir / filename``.

    Each timestep lists ``operations`` (completed batch). Each operation includes
    ``qubit_location``: a list of ``[x, y]`` pairs (column, row) parallel to
    ``qubits``, using the chip snapshot for that timestep. ``qubit_xy`` maps
    each data-qubit id to ``[x, y]`` on the grid for that timestep. Per-qubit
    roles (``meas_x a1``, ``init``, …), and non-qubit ``cells`` keyed as
    ``row_col`` with values like ``a1 path``.
    """
    schedule_dir.mkdir(parents=True, exist_ok=True)
    out_path = schedule_dir / filename
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_path
