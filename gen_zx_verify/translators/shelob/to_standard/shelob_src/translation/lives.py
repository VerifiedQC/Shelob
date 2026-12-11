"""Patch lives: which IR line, and which life of it, each chip qubit holds -- and when.

A chip qubit (a track) carries a sequence of PATCH LIVES over a route: the lives
of every IR line packed onto its track (``shelob_zx.tracks``), each line cut at
its wire timeline breaks (``shelob_zx.layered.timeline_breaks``).  Every life
begins holding a circuit input or with a preparation, and ends delivering a
circuit output or with a readout.  The records state neither directly -- a
readout plus a preparation at a break take no timestep,
and a fresh ancilla's preparation is folded into its first merge -- so this
module derives them.

:func:`derive_lives` reads a schedule document alone: every record's
``zx_legs`` (``[q, line, life, vertex, basis, position]``: the ZX vertex a leg
realises, the basis it merges in and the vertex's place in wire order) and the
register links in the document's ``io`` block.  So it can be recomputed after
anything moves records between slices, and a validator can recompute it and
compare.

TIME comes from the records: a life starts at the first slice a record touches
it and ends at the last (an input life at slice 0, an output life at the last
slice).  VERTICES come from wire order: the life's first and last vertex -- not
the first and last touched, because a two-step leg's concluding merge may land after a
later vertex's operation on the same patch (the two commute; ``_check_patch_order``
exempts exactly that pair).

The bases follow the rule the exporter uses for births and split homes and the
IR emitter uses for ``reinit``: a life is PREPARED in the conjugate of the basis
its first measuring vertex merges in, and READ OUT in the conjugate of its last
one's.  Both then fuse into that merge's spider (|0> is a one-legged X spider,
|+> a one-legged Z spider, and likewise for the effects).  ``no_op`` and
``reset`` legs carry no basis and are skipped for this.

A chip qubit holds ``(line, life)`` at every slice from ``start.t`` to
``end.t`` inclusive, and no life between two of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from translators.shelob.to_standard.shelob_src.translation.seams import conjugate, op_name

LifeKey = tuple[int, str, int]  # (chip qubit, line label, life index)


def register_links(io: dict[str, Any]) -> tuple[dict[LifeKey, dict], dict[LifeKey, dict]]:
    """``io["links"]`` split into ``(inputs, outputs)``, each keyed by life (fail loud)."""
    books: dict[str, dict[LifeKey, dict]] = {"input": {}, "output": {}}
    for link in io["links"]:
        side = link.get("side")
        if side not in books:
            raise ValueError(f"io link {link!r}: side must be 'input' or 'output'")
        key = (int(link["q"]), str(link["line"]), int(link["life"]))
        if key in books[side]:
            raise ValueError(f"two {side} links on q{key[0]} {key[1]} life {key[2]}")
        books[side][key] = link
    return books["input"], books["output"]


def life_events(timesteps_ops: Sequence[Sequence[dict[str, Any]]]) -> dict[LifeKey, list[tuple]]:
    """Every leg of every record, per life, in record order: ``(t, op, vertex, basis, position)``."""
    events: dict[LifeKey, list[tuple]] = {}
    for t, ops in enumerate(timesteps_ops):
        for op in ops:
            name = op_name(op)
            for q, line, life, vertex, basis, position in op.get("zx_legs") or ():
                events.setdefault((int(q), str(line), int(life)), []).append(
                    (t, name, int(vertex), basis, int(position))
                )
    return events


def derive_lives(timesteps_ops: Sequence[Sequence[dict[str, Any]]], io: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``lives`` block: one entry per patch life, sorted by qubit then start slice.

    ``timesteps_ops`` is every slice's record list, slice 0 (placement) included;
    ``io`` the document's register block.  Entry::

        {"q", "line", "life",
         "start": {"t", "kind": "input", "vertex", "slot"} or
                  {"t", "kind": "prep", "vertex", "basis", "op"},
         "end":   {"t", "kind": "output", "vertex", "slot"} or
                  {"t", "kind": "readout", "vertex", "basis", "op"}}

    ``vertex`` is the life's first (last) vertex in wire order -- for an input
    (output) the register link's own vertex, which is ``None`` for a bare
    identity wire; ``op`` the first (last) record in time, which the preparation
    precedes (the readout follows).  ``basis`` is ``None`` when no leg of the
    life measures (a life realised only by ``no_op`` / ``reset`` records); the
    validator refuses that for a prepared or read-out life.
    """
    inputs, outputs = register_links(io)
    events = life_events(timesteps_ops)
    last_t = len(timesteps_ops) - 1
    lives: list[dict[str, Any]] = []
    for key in set(events) | set(inputs) | set(outputs):
        q, line, life = key
        in_time = sorted(events.get(key, ()), key=lambda e: e[0])  # stable: record order within a slice
        in_wire = sorted(in_time, key=lambda e: e[4])
        measured = [e for e in in_wire if e[3] is not None]
        if not in_time and not (key in inputs and key in outputs):
            raise ValueError(
                f"q{q} {line} life {life} has a register link but no record realises it and "
                f"no {'output' if key in inputs else 'input'} link closes it"
            )
        if key in inputs:
            link = inputs[key]
            start = {"t": 0, "kind": "input", "vertex": link["vertex"], "slot": link["slot"]}
        else:
            start = {
                "t": in_time[0][0], "kind": "prep", "vertex": in_wire[0][2],
                "basis": conjugate(measured[0][3]) if measured else None, "op": in_time[0][1],
            }
        if key in outputs:
            link = outputs[key]
            end = {"t": last_t, "kind": "output", "vertex": link["vertex"], "slot": link["slot"]}
        else:
            end = {
                "t": in_time[-1][0], "kind": "readout", "vertex": in_wire[-1][2],
                "basis": conjugate(measured[-1][3]) if measured else None, "op": in_time[-1][1],
            }
        lives.append({"q": q, "line": line, "life": life, "start": start, "end": end})
    lives.sort(key=lambda e: (e["q"], e["start"]["t"], e["line"], e["life"]))
    return lives
