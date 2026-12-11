"""``fixup_reads``: the concluding-merge bits a magic-state injection's fix-up XORs in.

Under ``--route_layering overlap`` an injection may share the slice of a concluding merge (a
two-step leg's second section) whose ``hub_flip`` or ``target_flip`` its angle depends
on.  The bit does not exist when the injection starts, so the injection cannot be
steered by it; it is sound only because the injection's own classically controlled
fix-up (S, or a repeat-until-success rotation), decided after the slice from the
injection's outcome ``s``, can read the concluding merge's bit ``m`` too: fix-up iff ``s xor m``.

This module is the EMITTER of that contract: every ``phase_meas`` record that shares a
slice with a concluding merge it depends on gets ``fixup_reads``, a list of ``[record name,
role]`` bit ids (``frame_contract.bit_ids``):

* depends on the concluding merge's HUB -> its ``hub_flip`` drivers, ``merge_bit`` and the
  owner's ``split_sign``;
* depends on one of the concluding merge's TARGETS (the vertices its own ``zx_legs`` name: one
  target, or every target of a ``--group-cross-legs`` group) -> ``readout``, the kept
  cell's readout, the one ``target_flip`` driver that has a bit id and lands in this
  slice.  ``hub_merge`` and ``prep_link`` land in the owner's slice, which is earlier.
  ``corridor_release`` lands in this slice on a leg with a non-empty corridor and has NO
  bit id (``frame_contract.UNRECORDED_DRIVERS``), so it cannot be named here; the
  checker states that as an assumption on every target-side pass.

The dependencies are the PRODUCER's (``walk_layering``'s ``pauli_flow`` block:
pre-flatten gflow, ids shared with the model), never the checker's;
``postprocess.flow_order`` re-derives its own from the saved model and accepts a
same-step dependency only when this record names its bit, so the two flows must agree.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from translators.shelob.to_standard.shelob_src.routing.record_names import corridor_owner, record_base
from translators.shelob.to_standard.shelob_src.translation.joint_meas_parse import legs_from_raw
from translators.shelob.to_standard.shelob_src.translation.seams import CORRIDOR_KIND, op_name

#: the key on a ``phase_meas`` record
FIXUP_READS_KEY = "fixup_reads"


def _concluding_merge_hub(name: str, owners: Mapping[str, Mapping[str, Any]]) -> int:
    """The model vertex of the hub a concluding merge's ``hub_flip`` lands on: its owner
    record's first ``raw`` leg (the star centre), as named in the owner's ``zx_legs``."""
    owner_name, _q = corridor_owner(name)
    owner = owners.get(owner_name)
    if owner is None:
        raise ValueError(f"{name}: concluding merge without its owner record {owner_name!r}")
    legs = legs_from_raw(str(owner.get("raw") or ""))
    if not legs:
        raise ValueError(f"{owner_name}: owner of {name} has no raw legs, so its hub is unknown")
    hub_q = int(legs[0][0])
    hubs = {int(leg[3]) for leg in owner.get("zx_legs") or () if int(leg[0]) == hub_q}
    if len(hubs) != 1:
        raise ValueError(
            f"{owner_name}: hub q{hub_q} of concluding merge {name} names {len(hubs)} model "
            f"vertices in zx_legs, not 1"
        )
    return hubs.pop()


def _concluding_merge_targets(op: Mapping[str, Any]) -> tuple[int, ...]:
    """The model vertices a concluding merge's ``target_flip`` lands on: every vertex its own
    ``zx_legs`` name (a concluding-merge record names its targets and nothing else)."""
    return tuple(int(leg[3]) for leg in op.get("zx_legs") or ())


def annotate_fixup_reads(timesteps: list[dict[str, Any]], deps: Iterable[tuple[int, Iterable[int]]],
                         op_of: Mapping[str, str | None]) -> int:
    """Write ``fixup_reads`` onto every ``phase_meas`` record that depends on a concluding merge
    landing in its own slice -- on its hub (``merge_bit``, ``split_sign``), on one of its
    targets (``readout``), or both.  ``deps`` is the IR's ``layering.pauli_flow`` order
    GROUPED BY PRODUCER, ``[(v, [u, ...]), ...]`` (``flow_record.sources``), and ``op_of``
    its endpoint map.  Returns how many records were annotated."""
    consumers_of_op: dict[str, set[int]] = {}
    for u, name in op_of.items():
        if name is not None:
            consumers_of_op.setdefault(str(name), set()).add(int(u))
    owners = {
        op_name(op): op
        for step in timesteps
        for op in step["operations"]
        if str(op.get("kind")) != CORRIDOR_KIND
    }
    concluding_by_step = []
    flipped: set[int] = set()
    for step in timesteps:
        concl = [(op_name(op), _concluding_merge_hub(op_name(op), owners), _concluding_merge_targets(op))
               for op in step["operations"] if str(op.get("kind")) == CORRIDOR_KIND]
        concluding_by_step.append(concl)
        for _n, hub, targets in concl:
            flipped.add(hub)
            flipped.update(targets)
    # Only the dependants of a vertex some concluding merge flips (its hub or a target) are ever
    # asked about, so keep just those: the full pair set was ~10^7 tuples on a long
    # Clifford+T circuit.
    succ_of: dict[int, set[int]] = {}
    for v, us in deps:
        if int(v) in flipped:
            succ_of.setdefault(int(v), set()).update(int(u) for u in us)
    annotated = 0
    for step, concl in zip(timesteps, concluding_by_step):
        ops = step["operations"]
        if not concl:
            continue
        for op in ops:
            if str(op.get("kind")) != "phase_meas":
                continue
            us = consumers_of_op.get(record_base(op_name(op)), set())
            reads: list[list[str]] = []
            for name, hub, targets in concl:
                if not us.isdisjoint(succ_of.get(hub, ())):
                    owner_name, _q = corridor_owner(name)
                    reads += [[name, "merge_bit"], [owner_name, "split_sign"]]
                # the kept cell's one readout flips every target of this concluding merge
                if any(not us.isdisjoint(succ_of.get(target, ())) for target in targets):
                    reads.append([name, "readout"])
            if reads:
                op[FIXUP_READS_KEY] = reads
                annotated += 1
    return annotated
