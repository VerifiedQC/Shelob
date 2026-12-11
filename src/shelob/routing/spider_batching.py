"""Schedule ordering, conflict checks, and timestep batch selection."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Protocol

from shelob.helpers.chip_object import ChipGrid, Coord
from shelob.helpers.chip_maintenance import (
    concluding_basis_by_qubit as _concluding_basis_by_qubit,
    phase_waits_for_cap,
    qubits_with_concluding_patches as _qubits_with_concluding_patches,
)
from shelob.helpers.routing_helper import leg_ports, qubit_cell_map, routing_blocked
from shelob.routing.record_names import record_base
from shelob.routing.spider_schedule import (
    NoOpBlock,
    PatchReset,
    PartialRoutingScope,
    PhaseMeas,
    ScheduleItem,
    Spider,
    SpiderLeg,
    leg_basis,
    meas_basis,
    phase_basis,
)


#: ``--route_layering``: when a schedule layer counts as done for the front-layer
#: barrier, with respect to its two-step legs' CONCLUDING MERGES (the second section, routed
#: at t+1 or later out of the router's ``pending_corridors``, whose bit fixes the
#: hub's Pauli frame).  ``relaxed``: at its hub merges; the concluding merges sit outside the
#: barrier and the next layer may start while they are pending (an injection can
#: share or PRECEDE the slice that measures its bit).  ``overlap``: when every concluding
#: merge has landed or lands this slice; the next layer may share that slice, never
#: precede it (``PASS/same-step``; the default, +1.3% timesteps on
#: the 36-circuit smoke test).  ``strict``: when every concluding merge has landed; the
#: next layer starts the slice after (``PASS``, about +28% timesteps).
ROUTE_LAYERING_MODES = ("relaxed", "overlap", "strict")
DEFAULT_ROUTE_LAYERING = "overlap"


class ProgressLike(Protocol):
    spider: Spider
    connected: set[int]


def phase_leg(item: PhaseMeas) -> SpiderLeg:
    """The one leg a phase op attaches, as :func:`leg_blocked_by_other_ops` asks
    about it (``reinit`` included: a fresh life waits for ANY live cap).

    The batcher (:func:`partial_connectable_qubits`) and the router's re-check of a
    phase op it is about to record both build the leg here, so the two gates ask
    the same question.
    """
    return SpiderLeg(qubit=item.qubit, meas=item.meas, reinit=item.reinit)


class ChipReadView:
    """The three whole-chip derivations ``leg_blocked_by_other_ops`` needs, taken once.

    Each is a pure whole-grid read, and the loops that ask about leg after leg never
    write to the chip, so one view serves them all.  Lazy: each derivation is computed
    on first use, at most once, so an early return pays for none.

    A view belongs to ONE chip and is valid only while nothing writes to it.  The chip
    is held so a view handed to the wrong grid fails loud; keeping the loop free of
    writes is the caller's job.
    """

    __slots__ = ("chip", "_cap_basis_by_qubit", "_cell_map", "_blocked")

    def __init__(self, chip: ChipGrid) -> None:
        self.chip = chip
        self._cap_basis_by_qubit: Mapping[int, str] | None = None
        self._cell_map: Mapping[int, Coord] | None = None
        self._blocked: frozenset[Coord] | None = None

    @property
    def cap_basis_by_qubit(self) -> Mapping[int, str]:
        if self._cap_basis_by_qubit is None:
            self._cap_basis_by_qubit = _concluding_basis_by_qubit(self.chip)
        return self._cap_basis_by_qubit

    @property
    def cell_map(self) -> Mapping[int, Coord]:
        if self._cell_map is None:
            self._cell_map = qubit_cell_map(self.chip)
        return self._cell_map

    @property
    def blocked(self) -> frozenset[Coord]:
        if self._blocked is None:
            self._blocked = frozenset(routing_blocked(self.chip, frozenset()))
        return self._blocked


def leg_blocked_by_other_ops(
    leg: SpiderLeg,
    *,
    active: Sequence[ProgressLike],
    self_spider: Spider | None,
    chip: ChipGrid,
    measured_bases: dict[int, str],
    view: ChipReadView | None = None,
) -> bool:
    """True when this qubit is blocked for a new leg attachment this timestep.

    ``view`` is an optional :class:`ChipReadView` over ``chip``, so a caller asking
    about many legs of one unchanged chip pays for the whole-chip derivations once
    instead of once per leg.  Omitting it computes them per call.
    """
    if view is None:
        view = ChipReadView(chip)
    elif view.chip is not chip:
        raise ValueError(
            "ChipReadView belongs to a different chip than the one being asked about; "
            "a view is only valid for the grid it was taken from"
        )
    q = leg.qubit
    basis = leg_basis(leg)
    if q in measured_bases and measured_bases[q] != basis:
        return True
    # q >= 0 always: IR tracks are 0..N-1 (depth_schedule._assign_chip_qubits).
    # CONCLUDING-CAP basis guard: a live cap is a merge in one basis still settling.
    # X and Z ports are on DIFFERENT faces, so the face-level block below never
    # catches an opposite-basis attachment, yet it would anticommute with the
    # settling merge: defer until the cap clears.  Same-basis caps are star-cover
    # sharing, handled by the port-level logic below.
    cap_basis = view.cap_basis_by_qubit.get(q)
    if cap_basis is not None and cap_basis != basis:
        return True
    if leg.reinit is not None and cap_basis is not None:
        # WIRE TIMELINE BREAK: right before this merge the patch is measured out
        # and prepared fresh, which cannot happen while the earlier life's merge
        # is settling, so ANY live cap defers (no star-cover sharing across lives).
        return True
    # ACTIVE-PARTIAL basis guard: another active partial holding this qubit in
    # the other basis would make an anticommuting simultaneous measurement.  The
    # layering already prevents this (one node per wire per layer, front-layer
    # barrier); this guard states the contract.  A spider never blocks itself.
    for prog in active:
        if prog.spider is self_spider:
            continue
        if self_spider is not None and prog.spider.name == self_spider.name:
            continue
        held = progress_qubit_meas(prog).get(q)
        if held is not None and held != basis:
            return True
    # A concluding cap blocks the FACE it occupies, not the whole patch: a patch has
    # two ports per basis, and star-cover shares one node across same-basis ops.
    # Concluding cells are hard blocks in ``routing_blocked``, so ``leg_ports``
    # drops the capped face; the qubit is blocked only when NO port of this basis
    # is left.
    cell = view.cell_map.get(q)
    if cell is None:
        return False
    return not leg_ports(chip, cell, leg.meas, view.blocked)


def partial_connectable_qubits(
    item: ScheduleItem,
    active: Sequence[ProgressLike],
    chip: ChipGrid,
) -> dict[int, str]:
    """Qubits this item could attach a leg to this timestep."""
    # One view for the whole call: this function only READS the chip, so every leg
    # below would otherwise re-derive the same three whole-chip structures.
    view = ChipReadView(chip)
    if isinstance(item, PhaseMeas):
        leg = phase_leg(item)
        if leg_blocked_by_other_ops(
            leg, active=active, self_spider=None, chip=chip, measured_bases={}, view=view
        ):
            return {}
        return {item.qubit: leg_basis(leg)}
    if isinstance(item, NoOpBlock):
        return {item.qubit: "noop"}
    out: dict[int, str] = {}
    for leg in item.legs:
        if leg_blocked_by_other_ops(
            leg, active=active, self_spider=item, chip=chip, measured_bases={}, view=view,
        ):
            continue
        out[leg.qubit] = leg_basis(leg)
    return out


def skip_qubits_for_spider(
    spider: Spider,
    active: Sequence[ProgressLike],
    chip: ChipGrid,
    measured_bases: dict[int, str],
) -> frozenset[int]:
    """Leg qubits this spider must not connect this call."""
    # Read-only over every leg of one spider, so the whole-chip derivations are
    # taken once for the comprehension rather than once per leg.
    view = ChipReadView(chip)
    return frozenset(
        leg.qubit
        for leg in spider.legs
        if leg_blocked_by_other_ops(
            leg,
            active=active,
            self_spider=spider,
            chip=chip,
            measured_bases=measured_bases,
            view=view,
        )
    )


def stale_life_legs(
    name: str,
    reinit_by_op: dict[str, list[tuple[int, str, str, int]]],
    stale_life: dict[int, str],
    connected=(),
) -> dict[int, str]:
    """Qubits on which op ``name`` starts a fresh patch life (``reinit``) although
    an EARLIER life was measured there in this very slice -> the record that did it.

    ``stale_life`` maps qubit -> the concluding-merge record that measured it this slice;
    ``reinit_by_op`` is the router's table, base name -> [(qubit, terminal basis,
    init basis, the earlier life's last vertex)]. A leg already ``connected`` is
    past its break. A concluding merge owned by an op of the SAME break (same qubit and
    vertex) is star-cover sharing inside the fresh life, not an earlier life.
    """
    held: dict[int, str] = {}
    for q, _terminal, _init, vertex in reinit_by_op.get(name, ()):
        record = stale_life.get(q)
        if record is None or q in connected:
            continue
        owner = record_base(record)
        if any(oq == q and ov == vertex for oq, _t, _i, ov in reinit_by_op.get(owner, ())):
            continue
        held[q] = record
    return held


def schedule_item_qubit_meas(item: ScheduleItem) -> dict[int, str]:
    if isinstance(item, NoOpBlock):
        return {item.qubit: "noop"}
    if isinstance(item, PatchReset):
        # claims the patch for the handover, but measures nothing
        return {item.qubit: "reset"}
    if isinstance(item, Spider):
        return {
            leg.qubit: leg_basis(leg)
            for leg in item.legs
        }
    if isinstance(item, PhaseMeas):
        return {item.qubit: phase_basis(item)}
    # A new item type inheriting the PhaseMeas-shaped fallthrough here would be
    # batched with a WRONG basis map -- an unknown type must fail loud instead.
    raise TypeError(
        f"schedule_item_qubit_meas: unhandled schedule item type "
        f"{type(item).__name__} ({item!r})"
    )


def schedule_meas_dicts_conflict(a: dict[int, str], b: dict[int, str]) -> bool:
    for q in a.keys() & b.keys():
        if a[q] != b[q]:
            return True
    return False


def progress_qubit_meas(prog: ProgressLike) -> dict[int, str]:
    """Qubits actively held by an in-progress spider (connected legs only)."""
    spider = prog.spider
    return {
        leg.qubit: leg_basis(leg)
        for leg in spider.legs
        if leg.qubit in prog.connected
    }


def assert_no_anticommuting_connection(
    chip: ChipGrid,
    spider_name: str,
    qubit: int,
    meas: str,
    *,
    active: Sequence[ProgressLike] = (),
    self_spider: Spider | None = None,
) -> None:
    """LOUD backstop for the anticommuting-connection contract (fail, don't fix).

    ``leg_blocked_by_other_ops`` is the gate that PREVENTS a spider from
    attaching a leg to a qubit whose patch is settling (live concluding cap) or
    held by an active partial in the opposite basis. This assertion is the
    error-out if anything slips past that gate: it is called at the chokepoints
    where a NEW leg connection is actually registered, and raises instead of
    letting an anticommuting simultaneous measurement be recorded as routed.
    Same-basis caps/holds pass -- that is star-cover sharing.
    """
    basis = meas_basis(meas)
    cap_basis = _concluding_basis_by_qubit(chip).get(qubit)
    if cap_basis is not None and cap_basis != basis:
        raise ValueError(
            f"{spider_name}: registered a meas_{basis} leg on q{qubit} while a "
            f"live concluding cap is still settling a meas_{cap_basis} merge "
            f"there -- anticommuting simultaneous measurement; the batching "
            f"guard should have deferred this spider"
        )
    for prog in active:
        if prog.spider is self_spider:
            continue
        if prog.spider.name == spider_name:
            continue
        held = progress_qubit_meas(prog).get(qubit)
        if held is not None and held != basis:
            raise ValueError(
                f"{spider_name}: registered a meas_{basis} leg on q{qubit} while "
                f"active partial {prog.spider.name!r} holds it connected in "
                f"meas_{held} -- anticommuting simultaneous measurement; the "
                f"batching guard should have deferred this spider"
            )


def schedule_items_conflict(a: ScheduleItem, b: ScheduleItem) -> bool:
    return schedule_meas_dicts_conflict(
        schedule_item_qubit_meas(a),
        schedule_item_qubit_meas(b),
    )


def schedule_item_chronology_keys(item: ScheduleItem) -> frozenset[str]:
    """Resource keys whose layered program order must not be skipped."""
    keys: set[str] = set()
    if isinstance(item, Spider):
        for leg in item.legs:
            keys.add(f"q:{leg.qubit}")
    elif isinstance(item, PhaseMeas):
        keys.add(f"q:{item.qubit}")
    elif isinstance(item, NoOpBlock):
        keys.add(f"q:{item.qubit}")
        keys.add(f"line:{item.line_label}")
    elif isinstance(item, PatchReset):
        # the handover claims the shared patch, and both identities of it
        keys.add(f"q:{item.qubit}")
        keys.add(f"line:{item.outgoing_line}")
        keys.add(f"line:{item.incoming_line}")
    else:
        # An unknown item type returning frozenset() would batch with NO
        # ordering constraints at all -- fail loud instead.
        raise TypeError(
            f"schedule_item_chronology_keys: unhandled schedule item type "
            f"{type(item).__name__} ({item!r})"
        )
    return frozenset(keys)


def item_blocked_by_earlier_remaining(
    item: ScheduleItem,
    index: int,
    seq: Sequence[ScheduleItem],
) -> bool:
    """True when an earlier not-yet-started op shares a qubit/gadget line."""
    keys = schedule_item_chronology_keys(item)
    if not keys:
        return False
    for k in range(index):
        if schedule_item_chronology_keys(seq[k]) & keys:
            return True
    return False


#: ``--op-order``: the order a schedule layer's operations are queued in, which is
#: the order they start in and claim corridor cells.  ``ir`` (default): as the depth
#: IR lists them.  ``centre``: joint measurements and phase measurements whose hub
#: patch sits nearest the centre of the patch lattice first.
OP_ORDER_MODES = ("ir", "centre")
DEFAULT_OP_ORDER = "ir"


def _item_hub_qubit(item: ScheduleItem) -> int | None:
    """The patch an item starts from: a spider's hub (its first leg), a phase op's qubit."""
    if isinstance(item, Spider):
        return item.legs[0].qubit if item.legs else None
    if isinstance(item, PhaseMeas):
        return item.qubit
    return None


def order_layers_centre_first(
    schedule: Sequence[ScheduleItem], qubit_cells: Mapping[int, Coord]
) -> list[ScheduleItem]:
    """``schedule`` with each layer's operations re-queued hub-nearest-centre first.

    Items stay in their own layer, and layers stay in schedule order.  Within a
    layer the items are list-scheduled: an item may be emitted once every EARLIER
    item it shares a chronology key with (:func:`schedule_item_chronology_keys`:
    same patch or line) has been, so two operations on one patch -- including an
    anticommuting pair, whose program order decides which waits -- keep their IR
    order.  Among the ready items, idle markers and patch resets go first (the
    batch picks them first anyway), then spiders and phase measurements by the
    Manhattan distance of their hub patch to the centre of the patch lattice,
    ties on the IR position.

    The centre is the middle of the bounding box of ``qubit_cells`` (doubled
    coordinates, so an even-sided box's half-integer centre stays exact).
    """
    cells = list(qubit_cells.values())
    if not cells:
        return list(schedule)
    r2 = min(r for r, _c in cells) + max(r for r, _c in cells)
    c2 = min(c for _r, c in cells) + max(c for _r, c in cells)

    def centre_distance(item: ScheduleItem) -> int:
        qubit = _item_hub_qubit(item)
        if qubit is None:
            return 0
        if qubit not in qubit_cells:
            raise ValueError(
                f"order_layers_centre_first: {getattr(item, 'name', item)!r} starts on "
                f"chip qubit {qubit}, which has no patch cell on the chip"
            )
        r, c = qubit_cells[qubit]
        return abs(2 * r - r2) + abs(2 * c - c2)

    layers: dict[int | None, list[tuple[int, ScheduleItem]]] = {}
    for index, item in enumerate(schedule):
        layers.setdefault(_schedule_layer(item), []).append((index, item))
    if None in layers:
        raise ValueError(
            "order_layers_centre_first: schedule items without a layer "
            f"({[getattr(i, 'name', i) for _k, i in layers[None]][:4]}) cannot be ordered"
        )

    out: list[ScheduleItem] = []
    for layer in sorted(layers):
        members = layers[layer]
        # Items sharing a key form a chain in IR order; following the previous
        # holder of each key preserves every pairwise order on that key.
        last_holder: dict[str, int] = {}
        successors: list[list[int]] = [[] for _ in members]
        waiting = [0] * len(members)
        for k, (_index, item) in enumerate(members):
            preds = set()
            for key in schedule_item_chronology_keys(item):
                if key in last_holder:
                    preds.add(last_holder[key])
                last_holder[key] = k
            for j in preds:
                successors[j].append(k)
            waiting[k] = len(preds)
        rank = [
            (
                0 if isinstance(item, (NoOpBlock, PatchReset)) else 1,
                0 if isinstance(item, (NoOpBlock, PatchReset)) else centre_distance(item),
                index,
            )
            for index, item in members
        ]
        ready = [(rank[k], k) for k in range(len(members)) if not waiting[k]]
        heapq.heapify(ready)
        emitted = 0
        while ready:
            _r, k = heapq.heappop(ready)
            emitted += 1
            out.append(members[k][1])
            for m in successors[k]:
                waiting[m] -= 1
                if not waiting[m]:
                    heapq.heappush(ready, (rank[m], m))
        if emitted != len(members):
            raise RuntimeError(
                f"order_layers_centre_first: layer {layer} emitted {emitted} of "
                f"{len(members)} items"
            )
    return out


def _schedule_layer(item: ScheduleItem | ProgressLike) -> int | None:
    schedule_item = item.spider if hasattr(item, "spider") else item
    layer = getattr(schedule_item, "schedule_layer", None)
    return int(layer) if layer is not None else None


class PendingOps:
    """The router's not-yet-started operations, in schedule order, answering the
    per-timestep questions incrementally instead of by rescanning a list.

    Every answer equals the plain-list expression it replaces
    (``tests/test_pending_ops.py``).  Load-bearing details:

    * ORDER. Insertion order (a monotone ``seq``); appends go to the TAIL only.  A
      split remainder is re-queued behind later-layer items, so the queue is not
      layer-sorted: hence per-layer buckets.  Batch selection depends on this
      order, so any reordering would change schedules.
    * IDENTITY. Lookups are by ``id(item)`` and every method returns the queued
      objects themselves.  The item dataclasses are unhashable, so there is no
      ``__contains__`` / ``index`` / ``remove`` and this is NOT a ``Sequence``.
    * None-layer items (tolerated, never produced by the depth parser) ride in
      EVERY front batch (``front_items``) but not in ``items_at_layer``.
    * The per-qubit reference count is the deallocator's ``live_refs`` over the
      pending items, cached at append (no field it reads is mutated later).
    """

    def __init__(self, items: Iterable[ScheduleItem] = ()) -> None:
        self._next_seq = 0
        self._items: dict[int, ScheduleItem] = {}  # seq -> item, insertion order
        self._seq_of: dict[int, int] = {}  # id(item) -> seq
        self._by_layer: dict[int, dict[int, ScheduleItem]] = {}  # layer -> {seq: item}
        self._unlayered: dict[int, ScheduleItem] = {}  # seq -> item with layer None
        self._layer_heap: list[int] = []  # lazy-deletion min-heap of bucket keys
        self._keys: dict[int, tuple[int, ...]] = {}  # seq -> qubits it references
        self._qubit_refs: dict[int, int] = {}  # qubit -> pending items referencing it
        self.extend(items)

    def append(self, item: ScheduleItem) -> None:
        oid = id(item)
        if oid in self._seq_of:
            # a duplicate would double-count every qubit reference, so refuse
            raise ValueError(f"PendingOps: {item!r} is already queued")
        seq = self._next_seq
        self._next_seq += 1
        self._items[seq] = item
        self._seq_of[oid] = seq
        layer = _schedule_layer(item)
        if layer is None:
            self._unlayered[seq] = item
        else:
            bucket = self._by_layer.get(layer)
            if bucket is None:
                bucket = self._by_layer[layer] = {}
                heapq.heappush(self._layer_heap, layer)
            bucket[seq] = item
        keys = tuple(schedule_item_qubit_meas(item))
        self._keys[seq] = keys
        for q in keys:
            self._qubit_refs[q] = self._qubit_refs.get(q, 0) + 1

    def extend(self, items: Iterable[ScheduleItem]) -> None:
        for item in items:
            self.append(item)

    def remove_started(self, started_ids: Iterable[int]) -> None:
        """Drop every queued item whose ``id()`` is in ``started_ids``.

        Ids of items that are not queued are ignored: the router's
        ``started_ids`` also records a phase edge that left the queue in an
        earlier timestep when its walk reaches the chip edge.
        """
        for oid in started_ids:
            seq = self._seq_of.pop(oid, None)
            if seq is None:
                continue
            item = self._items.pop(seq)
            layer = _schedule_layer(item)
            if layer is None:
                del self._unlayered[seq]
            else:
                bucket = self._by_layer[layer]
                del bucket[seq]
                if not bucket:
                    del self._by_layer[layer]
            for q in self._keys.pop(seq):
                count = self._qubit_refs[q] - 1
                if count:
                    self._qubit_refs[q] = count
                else:
                    del self._qubit_refs[q]

    def min_layer(self) -> int | None:
        """Earliest ``schedule_layer`` among queued items (None-layer items excluded)."""
        heap = self._layer_heap
        while heap and heap[0] not in self._by_layer:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def front_items(self, front: int | None) -> list[ScheduleItem]:
        """Queued items at ``front`` plus every None-layer item, in queue order
        (``_strict_front_layer``'s filter; ``front=None`` is everything)."""
        if front is None:
            return list(self._items.values())
        bucket = self._by_layer.get(front, {})
        if not self._unlayered:
            return list(bucket.values())
        # both dicts ascend in seq and seqs are unique, so merging on seq gives
        # exactly the original sequence filtered
        merged = heapq.merge(bucket.items(), self._unlayered.items(), key=lambda kv: kv[0])
        return [item for _seq, item in merged]

    def items_at_layer(self, layer: int) -> list[ScheduleItem]:
        """Queued items whose layer == ``layer``, in queue order (strict: None-layer
        items excluded, as ``_remaining_at_next_schedule_layer`` filters)."""
        return list(self._by_layer.get(layer, {}).values())

    def qubit_refs(self) -> Mapping[int, int]:
        """Pending references per qubit -- the deallocator's ``live_refs`` before
        the active partials are added. Live view: copy, never mutate."""
        return self._qubit_refs

    def to_list(self) -> list[ScheduleItem]:
        return list(self._items.values())

    def __iter__(self) -> Iterator[ScheduleItem]:
        return iter(self.to_list())

    def __len__(self) -> int:
        return len(self._items)


def _strict_front_layer(
    remaining: Sequence[ScheduleItem] | PendingOps,
    active: Sequence[ProgressLike],
    pending_layers: Sequence[int] = (),
) -> tuple[int | None, list[ScheduleItem]]:
    # ``pending_layers``: the schedule layers of two-step legs whose CONCLUDING MERGE has
    # not landed yet.  Its bit fixes the next layer's Pauli frame, so such a leg
    # holds the front like an active partial does.
    if isinstance(remaining, PendingOps):
        # the queue already knows its min layer; only the (small) active set is
        # walked.  Same front, same filtered sequence as the list path.
        layers = [
            layer for item in active if (layer := _schedule_layer(item)) is not None
        ]
        layers.extend(pending_layers)
        queued = remaining.min_layer()
        if queued is not None:
            layers.append(queued)
        front = min(layers) if layers else None
        return front, remaining.front_items(front)
    layers = [
        layer
        for item in (*remaining, *active)
        if (layer := _schedule_layer(item)) is not None
    ]
    layers.extend(pending_layers)
    if not layers:
        return None, list(remaining)
    front = min(layers)
    return front, [
        item
        for item in remaining
        if (layer := _schedule_layer(item)) is None or layer == front
    ]


def first_schedule_timestep(
    remaining: Sequence[ScheduleItem] | PendingOps,
    *,
    active: Sequence[ProgressLike] = (),
    chip: ChipGrid | None = None,
    partial_scope: PartialRoutingScope | None = None,
    pending_corridors: Sequence[object] = (),
    slice: int | None = None,
) -> list[ScheduleItem]:
    """Strict front-layer batch: later layers wait until the current layer is done.

    The barrier is the only batching rule.  ``pending_corridors`` (the router's
    not-yet-landed concluding merges) count as unfinished work of their owner's
    ``schedule_layer``: without them a layer would be "done" at its hub merges,
    and the next layer's injections could precede the slice that measures the
    hub's bit.

    ``slice`` (``--route_layering overlap``): a concluding merge whose planned replay is
    due in this slice does NOT hold the front, so the next layer may share the
    slice a concluding merge lands in, never precede it.  The router re-checks after the
    corridors route and defers the later layer if a due replay did not land
    (``spider_router._defer_past_open_layers``).  ``None`` (``strict``) holds
    every pending concluding merge: the next layer starts the slice after the last one
    lands.  ``relaxed`` passes no corridors at all.
    """
    pending_layers = [
        int(layer)
        for item in pending_corridors
        if (layer := getattr(item, "schedule_layer", None)) is not None
        and not (
            slice is not None
            and getattr(item, "planned_slice", None) == slice
            and getattr(item, "planned_path", None)
        )
    ]
    _front_layer, front_remaining = _strict_front_layer(remaining, active, pending_layers)
    if not front_remaining:
        return []

    scope = partial_scope or PartialRoutingScope()
    concluding_qubits = _qubits_with_concluding_patches(chip) if chip is not None else set()
    active_held_qubits = {q for p in active for q in progress_qubit_meas(p)}
    chosen: list[ScheduleItem] = []

    selected_noop_keys: set[str] = set()
    ordered_front_remaining = sorted(
        enumerate(front_remaining),
        key=lambda pair: 0 if isinstance(pair[1], NoOpBlock) else 1,
    )
    for j, item in ordered_front_remaining:
        item_keys = schedule_item_chronology_keys(item)
        if isinstance(item, NoOpBlock):
            shared = selected_noop_keys & item_keys
            if shared:
                # Depth IR gives every line its own chip patch, so two no-ops in
                # one batch never share a patch key; fail loud rather than
                # silently defer one of the idle markers.
                raise ValueError(
                    f"{item.name}: no-op (line {item.line_label!r}, chip qubit "
                    f"q{item.qubit}, schedule layer {item.schedule_layer}) shares "
                    f"chip patch key(s) {sorted(shared)} with another no-op in "
                    f"the same batch (legacy aliasing is the only known source)"
                )
        elif selected_noop_keys & item_keys:
            continue

        if scope.item_allows_partial(item) and chip is not None:
            if not partial_connectable_qubits(item, active, chip):
                continue
            chosen.append(item)
            if isinstance(item, NoOpBlock):
                selected_noop_keys |= item_keys
            continue

        if isinstance(item, PhaseMeas) and chip is not None:
            # a same-basis cap does not bar a phase op: once its concluding merge routes (this
            # slice, before the batch) the two share the timestep; the router's live
            # check (``phase_waits_for_cap``) makes it wait if the concluding merge does not
            qubit = item.qubit
            if qubit in active_held_qubits or (
                    qubit in concluding_qubits
                    and phase_waits_for_cap(chip, qubit, phase_basis(item), pending_only=True)):
                continue
        elif isinstance(item, (PhaseMeas, PatchReset)):
            qubit = item.qubit
            if qubit in active_held_qubits or qubit in concluding_qubits:
                # For a PatchReset this is the settling wait: the outgoing
                # occupant's concluding cap must clear before its patch can be
                # re-initialised for the incoming wire.
                continue
        chosen.append(item)
        if isinstance(item, NoOpBlock):
            selected_noop_keys |= item_keys
    return chosen


def concluding_blocks_batch(
    remaining: Sequence[ScheduleItem] | PendingOps,
    *,
    active: Sequence[ProgressLike],
    chip: ChipGrid,
    partial_scope: PartialRoutingScope | None = None,
) -> bool:
    """True when concluding patches are the only reason this timestep's batch is empty."""
    if not remaining or not _qubits_with_concluding_patches(chip):
        return False
    without = first_schedule_timestep(
        remaining,
        active=active,
        chip=None,
        partial_scope=partial_scope,
    )
    with_chip = first_schedule_timestep(
        remaining,
        active=active,
        chip=chip,
        partial_scope=partial_scope,
    )
    return bool(without) and not with_chip
