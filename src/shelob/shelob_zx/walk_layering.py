"""The layering: spider-held patch lives from a SpiderLS-style walk.

Layers read off each node's pyzx-coordinate wire would need repairs (same-wire
fission, chord rerouting, ancilla tracks for cross-wire rank mismatches).  This
module lays the diagram out the way SpiderLS does -- one patch per spider, held
until the spider's last partner is live -- so no repair is needed; the
``assert_no_*`` checks below fail loud if one ever is.

Two parts:

* :func:`extract_walk` -- the walk over the graph-like (full_reduce'd, pre-flatten)
  diagram.  SpiderLS-style operation extraction (Kim et al.,
  arXiv:2608.30228; github.com/fluorite42/SpiderLS, Apache-2.0): the ACTIVE set is the live patches; each pass (1) runs a CZ on every
  edge whose ends are both live, as repeated greedy maximal matchings in
  (row, qubit, id) edge order, (2) releases every finished non-output spider,
  (3) moves the patch of every live non-output spider with exactly one edge left,
  to an unvisited neighbour, along that edge (source/target-disjoint, same order);
  (4) only when nothing else happened, spawns a patch at the unvisited spider with
  the most edges into the live set (ties: least (row, qubit, id)).  Its events
  matched SpiderLS's ``extract_execution_order`` event for event on the
  benchmark circuits checked.
* :func:`layout_walk_lives` -- realises the walk in the Shelob model: every walk
  life (a chain of H-moves) becomes one wire, every spider is HELD on its life
  for the window of its CZs as same-colour copies (spider unfusion: the copies
  fuse back), each CZ edge / gadget contact lands on the copy at its layer, and a
  phase gadget whose contacts the walk met in one pass gets them all in ONE layer.
  Layers come from a list scheduler admitting at most ``max(1, active spiders)``
  two-step legs per layer; the uncapped least solution can deadlock the router.

The layout rewires edges onto copies and re-lays the wire overlay, so it changes
the diagram only by spider (un)fusion; the pipeline's ZX normal-form proof checks
the result on every verified run.  ``assert_no_same_wire_fission_needed``,
``assert_no_same_wire_chords`` and ``assert_no_diagonals`` fail loud if the walk
ever leaves a repair to do.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from itertools import chain as _chain
from dataclasses import dataclass
from fractions import Fraction

from pyzx.utils import EdgeType, VertexType

from shelob import settings as _settings
from shelob.shelob_zx.graph import EdgeKind, NodeType, Role, ShelobZX
from shelob.shelob_zx.passes import (
    LAYER_ALIGN_NOOP_KIND,
    _REPEATED_CONTACT_PROTECTED_KINDS,
    _gadget_spine_contacts,
    _repeated_same_wire_contacts,
    find_same_wire_chords,
    model_diagonal_edges,
)
from shelob.shelob_zx import flow_record as _fr
from shelob.shelob_zx.pauli_flow import dependencies_for, pyzx_version, variant_args
from shelob.shelob_zx.roles import identify_phase_gadgets

#: A held copy that carries legs (a plain spider to the rest of Shelob).
WALK_COPY_KIND = "walk_copy"
#: A held copy with no leg at its layer: an identity spider, emitted as a no-op.
WALK_IDLE_KIND = LAYER_ALIGN_NOOP_KIND
#: ``vdata`` key on the two copies of a rejoin unfusion (``--cut-lives``): ``"R"`` on the
#: copy on the temporary patch, ``"D"`` on the copy on the home patch.  The identity
#: edge between them is the one same-basis (fusion-class) cross-wire edge the IR admits.
REJOIN_SIDE_KEY = "rejoin_side"
#: ``vdata`` key on the first node of a temporary line: its home wire key, as a list.
TEMPORARY_HOME_KEY = "temporary_home"
#: Wire keys minted for walk lives and for H_BOXes left off every life.
LIFE_KEY_BASE = 10_000_000
HBOX_KEY_BASE = 30_000_000.5
#: Two-step legs per layer, as a fraction of the live spiders.
TWO_STEP_BETA = 1.0

Edge = tuple[int, int]


def _norm(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


# ---------------------------------------------------------------------------
# the walk
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WalkEvent:
    """One step of the walk: ``CZ_LAYER`` (``edges`` normalised), ``H_MOVE_LAYER``
    (``edges`` as ``(source, target)``), or ``PREPARE_INPUTS`` / ``RELEASE`` /
    ``SPAWN_PLUS`` / ``SPAWN_OUTPUT`` (``vertices``)."""

    kind: str
    edges: tuple[Edge, ...] = ()
    vertices: tuple[int, ...] = ()


@dataclass(frozen=True)
class WalkPlan:
    events: tuple[WalkEvent, ...]
    peak_patches: int
    input_spiders: tuple[int, ...]
    output_spiders: tuple[int, ...]


def _vertex_key(graph, v: int) -> tuple[float, float, int]:
    return (float(graph.row(v)), float(graph.qubit(v)), int(v))


def _graph_like_problem(graph) -> tuple[set[int], set[Edge], tuple[int, ...], tuple[int, ...]]:
    """Z spiders, internal (Hadamard) edges, input spiders, output spiders.

    The diagram must be graph-like -- Z spiders and boundaries only, every internal
    edge Hadamard -- which is exactly what ``full_reduce`` returns.  A boundary wired
    straight to another boundary is an isolated input-output passthrough and takes
    no patch."""
    z: set[int] = set()
    for raw in graph.vertices():
        kind = graph.type(raw)
        if kind == VertexType.Z:
            z.add(int(raw))
        elif kind != VertexType.BOUNDARY:
            raise ValueError(f"walk: vertex {raw} has type {kind}; the walk needs a graph-like diagram")
    inputs, outputs = tuple(int(v) for v in graph.inputs()), tuple(int(v) for v in graph.outputs())
    output_set = set(outputs)
    passthrough: set[int] = set()
    input_spiders: list[int] = []
    for b in inputs:
        nb = [int(n) for n in graph.neighbors(b)]
        if len(nb) != 1:
            raise ValueError(f"walk: input boundary {b} has {len(nb)} neighbours")
        n = nb[0]
        if graph.type(n) == VertexType.BOUNDARY:
            if n not in output_set or [int(x) for x in graph.neighbors(n)] != [b]:
                raise ValueError(f"walk: input {b} is wired to boundary {n}, which is not an isolated output")
            passthrough.add(n)
            continue
        if graph.type(n) != VertexType.Z:
            raise ValueError(f"walk: input {b} feeds vertex {n}, which is not a Z spider")
        input_spiders.append(n)
    output_spiders: list[int] = []
    for b in outputs:
        if b in passthrough:
            continue
        nb = [int(n) for n in graph.neighbors(b)]
        if len(nb) != 1:
            raise ValueError(f"walk: output boundary {b} has {len(nb)} neighbours")
        n = nb[0]
        if graph.type(n) != VertexType.Z:
            raise ValueError(f"walk: output {b} is fed by vertex {n}, which is not a Z spider")
        output_spiders.append(n)
    if len(set(input_spiders)) != len(input_spiders) or len(set(output_spiders)) != len(output_spiders):
        raise ValueError("walk: two boundaries share one Z spider")
    internal: set[Edge] = set()
    for e in graph.edges():
        u, v = (int(x) for x in graph.edge_st(e))
        if u == v:
            raise ValueError(f"walk: self-loop on vertex {u}")
        if u in z and v in z:
            if graph.edge_type(e) != EdgeType.HADAMARD:
                raise ValueError(f"walk: internal edge ({u}, {v}) is not a Hadamard edge")
            internal.add(_norm(u, v))
    return z, internal, tuple(input_spiders), tuple(output_spiders)


def extract_walk(graph) -> WalkPlan:
    """The walk over a graph-like diagram (see the module docstring for the rules)."""
    z, internal, inputs, outputs = _graph_like_problem(graph)
    key = {v: _vertex_key(graph, v) for v in z}

    def edge_key(e: Edge) -> tuple:
        a, b = key[e[0]], key[e[1]]
        return (a, b) if a <= b else (b, a)

    inactive, live, closed = 0, 1, 2
    state = {v: inactive for v in z}
    incident: dict[int, set[Edge]] = {v: set() for v in z}
    for e in internal:
        incident[e[0]].add(e)
        incident[e[1]].add(e)
    remaining = set(internal)
    output_set = set(outputs)
    active: set[int] = set()
    ready: set[Edge] = set()  # remaining edges whose two ends are both live
    toward: dict[int, int] = dict.fromkeys(z, 0)  # unvisited spider -> its edges into the live set
    spawn_heap: list[tuple[int, tuple, int]] = []  # lazy (-toward, key, spider)
    events: list[WalkEvent] = []

    def activate(v: int) -> None:
        state[v] = live
        active.add(v)
        for e in incident[v]:
            other = e[1] if e[0] == v else e[0]
            if state[other] == live:
                ready.add(e)
            elif state[other] == inactive:
                toward[other] += 1
                heapq.heappush(spawn_heap, (-toward[other], key[other], other))

    def drop(e: Edge) -> None:
        remaining.remove(e)
        ready.discard(e)
        incident[e[0]].discard(e)
        incident[e[1]].discard(e)
        for x, other in ((e[0], e[1]), (e[1], e[0])):
            if state[x] == inactive and state[other] == live:
                toward[x] -= 1

    for v in inputs:
        activate(v)
    if inputs:
        events.append(WalkEvent("PREPARE_INPUTS", vertices=inputs))
    peak = len(active)

    while remaining:
        progress = False
        if ready:  # 1: every live-live edge, as repeated greedy maximal matchings
            pending = sorted(ready, key=edge_key)
            while pending:
                used: set[int] = set()
                layer: list[Edge] = []
                rest: list[Edge] = []
                for e in pending:
                    if e[0] in used or e[1] in used:
                        rest.append(e)
                    else:
                        layer.append(e)
                        used.update(e)
                for e in layer:
                    drop(e)
                events.append(WalkEvent("CZ_LAYER", edges=tuple(layer)))
                pending = rest
            progress = True
        releasable = sorted((u for u in active if u not in output_set and not incident[u]), key=key.__getitem__)
        if releasable:  # 2: finished spiders give their patch back
            for u in releasable:
                active.remove(u)
                state[u] = closed
            events.append(WalkEvent("RELEASE", vertices=tuple(releasable)))
            progress = True
        candidates: list[Edge] = []
        for u in active:  # 3: a spider with one edge left moves its patch along it
            if u in output_set or len(incident[u]) != 1:
                continue
            (e,) = incident[u]
            v = e[1] if e[0] == u else e[0]
            if state[v] == inactive:
                candidates.append((u, v))
        if candidates:
            candidates.sort(key=lambda m: edge_key(_norm(*m)))
            used = set()
            moves: list[Edge] = []
            for u, v in candidates:
                if u not in used and v not in used:
                    moves.append((u, v))
                    used.update((u, v))
            for u, v in moves:
                drop(_norm(u, v))
                active.remove(u)
                state[u] = closed
                activate(v)
            events.append(WalkEvent("H_MOVE_LAYER", edges=tuple(moves)))
            peak = max(peak, len(active))
            continue
        if progress:
            continue
        spawn = None  # 4: blocked -- one fresh patch
        while spawn_heap:
            neg, _k, v = spawn_heap[0]
            if state[v] == inactive and toward[v] == -neg and toward[v] > 0:
                spawn = v
                break
            heapq.heappop(spawn_heap)
        if spawn is None:  # a component the live set does not touch yet
            ends = {v for e in remaining for v in e if state[v] == inactive}
            if not ends:
                raise RuntimeError("walk: edges remain but no unvisited endpoint can be spawned")
            spawn = min(ends, key=key.__getitem__)
        activate(spawn)
        peak = max(peak, len(active))
        events.append(WalkEvent("SPAWN_PLUS", vertices=(spawn,)))

    for v in outputs:
        if state[v] == inactive:
            state[v] = live
            active.add(v)
            peak = max(peak, len(active))
            events.append(WalkEvent("SPAWN_OUTPUT", vertices=(v,)))
    final = sorted((u for u in active if u not in output_set), key=key.__getitem__)
    if final:
        for u in final:
            active.remove(u)
            state[u] = closed
        events.append(WalkEvent("RELEASE", vertices=tuple(final)))
    if not output_set <= active:
        raise RuntimeError(f"walk ended with outputs not live: {sorted(output_set - active)}")
    return WalkPlan(tuple(events), peak, inputs, outputs)


# ---------------------------------------------------------------------------
# difference constraints and the capped list scheduler
# ---------------------------------------------------------------------------
class _Infeasible(Exception):
    """A positive-weight cycle: the constraints admit no layering."""


def _least_solution(cons: list[tuple], nodes: set) -> dict:
    """``cons`` = ``(y, x, c)`` meaning ``x >= y + c`` (``c >= 0``); the least solution
    (longest paths from 0).  Zero-weight cycles collapse to one value; a positive
    edge inside a strongly connected component is infeasible."""
    weight: dict[tuple, int] = {}
    succ: dict = defaultdict(list)
    for y, x, c in cons:
        if (y, x) in weight:
            weight[(y, x)] = max(weight[(y, x)], c)
        else:
            weight[(y, x)] = c
            succ[y].append(x)
    # Tarjan, iterative; components come out in REVERSE topological order
    index: dict = {}
    low: dict = {}
    on_stack: set = set()
    stack: list = []
    comp_of: dict = {}
    comps: list[list] = []
    counter = 0
    for root in sorted(nodes, key=repr):
        if root in index:
            continue
        work = [(root, iter(succ[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(succ[w])))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp_of[w] = len(comps)
                    comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
    out: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (y, x), c in weight.items():
        cy, cx = comp_of[y], comp_of[x]
        if cy == cx:
            if c > 0:
                raise _Infeasible(f"positive cycle through {y} -> {x}")
            continue
        out[cy].append((cx, c))
    value = [0] * len(comps)
    for cy in reversed(range(len(comps))):
        for cx, c in out[cy]:
            value[cx] = max(value[cx], value[cy] + c)
    return {n: value[comp_of[n]] for n in nodes}


class _FlowConflict(RuntimeError):
    """The walk's life chain and the Pauli-flow order cannot both hold.

    Repairable by CUTTING the offending life move -- ``cz`` is the complement of
    ``move_set``, so dropping a pair from ``life_moves`` turns that edge into a CZ, which
    needs the two windows only to OVERLAP rather than strictly sequence.
    """

    def __init__(self, message: str, held=()):
        super().__init__(message)
        #: the spiders that could not be released -- the caller cuts THEIR life moves,
        #: because it is the move out of a held spider that keeps its successor unborn.
        self.held = frozenset(held)



class _FlowGate:
    """Holds a magic-state injection until everything it depends on has been measured.

    It holds a FINISH, not an item: a CZ item is shared by two spiders, so holding it
    would also delay the dependency being waited on.  Deferring a spider's death
    ``b[v]`` extends one life window and blocks nobody else's work.

    A measurement lands at ``M(v) = b[v] + adj[v]`` (``adj`` is built in
    ``layout_walk_lives``).  Clifford sources are included because a Pauli byproduct
    from one still shifts a later angle.  ``v -> u`` is enforced by refusing to finish
    ``u`` until ``M(v)`` is known, then flooring ``b[u]`` at ``M(v) + 1 - adj[u]``.
    The relation is acyclic, so some unfinished spider always has no unfinished
    predecessor.

    Gadget-form phases are refused, not skipped: a gadget tip is placed off its hub's
    contact layers by ``split_phase_gadget_spines``, so ``b`` is no lever on it.  The
    default ``--zx-simp teleport`` front end produces none.
    """

    def __init__(self, flow, items, incident):
        deps = flow["deps"]
        self.adj = flow["adj"]
        if flow.get("hub_of"):
            raise RuntimeError(
                "walk layout: --pauli-flow cannot order GADGET-form phases yet "
                f"({len(flow['hub_of'])} tip(s)): a tip is dated off its hub's contact "
                "layers, not off b[v], so the finish gate has no lever on it. The "
                "default --zx-simp teleport front end produces none; use it, or run "
                "without --pauli-flow"
            )
        self.holds = 0
        self._succ: dict[int, list[int]] = defaultdict(list)
        self._pending: dict[int, int] = defaultdict(int)
        self._floor: dict[int, int] = defaultdict(int)
        self._measure: dict[int, int] = {}
        # ``deps`` is grouped by producer (``flow_record``): ((v, (u, ...)), ...)
        for v, us in deps:
            self._succ[v].extend(us)
        self._pending.update(Counter(_chain.from_iterable(us for _v, us in deps)))
        for x in _fr.endpoints(deps) - self._pending.keys():
            self._pending[x] = 0  # a pure source: gated, owes nothing
        self.gated = set(self._pending)

    def may_finish(self, v: int, layer: int) -> bool:
        """False while ``v`` still owes a predecessor, or is below its floor."""
        if v not in self.gated:
            return True
        if self._pending[v] > 0 or layer < self._floor[v]:
            self.holds += 1
            return False
        return True

    def pending_of(self, v: int) -> int:
        """How many predecessors ``v`` is still waiting on (diagnostics)."""
        return self._pending[v] if v in self.gated else 0

    def floor_of(self, v: int) -> int:
        """The earliest layer ``v`` may die at, given what has already been measured."""
        return self._floor[v] if v in self.gated else 0

    def finished(self, v: int, layer: int) -> None:
        """``v`` died at ``layer``; date its measurement and release its dependants."""
        if v not in self.gated or v in self._measure:
            return
        self._measure[v] = layer + self.adj.get(v, 0)
        for u in self._succ.get(v, ()):
            self._pending[u] -= 1
            # u must be measured strictly later; its own adj rides on top of b[u].
            self._floor[u] = max(
                self._floor[u], self._measure[v] + 1 - self.adj.get(u, 0)
            )

    def violations(self) -> list[tuple[int, int]]:
        """Dependencies still broken once everything is dated -- must be empty."""
        return [
            (v, u)
            for v, us in self._succ.items()
            for u in us
            if v in self._measure and u in self._measure
            and self._measure[u] <= self._measure[v]
        ]


def _list_schedule(life_sp, life_moves, leaf, cz, contacts, sync_hubs, cz_pass,
                   hub_cz_passes, stats, flow=None, after_items=None):
    """A capped list scheduler over the least solution's constraints.

    Constraints: a window ``[a_v, b_v]`` per spider; ``a_succ = b_u + 1 + leaf(u)``
    along a life; every CZ / contact inside both windows; a synced hub's contacts in
    ONE layer.  For an UNSPLIT phased spider (``after_items[v] == 1``) every item sits
    strictly before ``b_v``: its death node is its phase op and carries only timeline
    edges (see ``layout_walk_lives``).

    Each layer admits at most ``max(1, TWO_STEP_BETA * live spiders)`` two-step legs
    (every CZ leg and gadget contact is one), oldest ready item first; the first ready
    item is always admitted, so it cannot stall.  ``flow`` (``--pauli-flow``; ``None``
    = off) also holds each magic-state injection until the measurements it depends
    on have happened (``_FlowGate``)."""
    succ = dict(life_moves)
    pred = {v: u for u, v in life_moves}
    items: list[tuple] = []  # (kind, spiders, payload, walk pass)
    for e in cz:
        items.append(("cz", tuple(e), e, cz_pass.get(e, 0)))
    by_hub: dict[int, list[int]] = defaultdict(list)
    for t, h in contacts:
        if h in sync_hubs:
            by_hub[h].append(t)
        else:
            items.append(("ct", (t,), (t, h), cz_pass.get(_norm(t, h), 0)))
    for h, ts in sorted(by_hub.items()):
        if len(set(ts)) != len(ts):
            raise RuntimeError(f"walk layout: hub {h} contacts one target twice")
        items.append(("gad", tuple(sorted(set(ts))), h, min(hub_cz_passes.get(h, {0}))))
    incident = defaultdict(list)
    for i, it in enumerate(items):
        for s in it[1]:
            incident[s].append(i)
    gate = _FlowGate(flow, items, incident) if flow is not None else None
    remaining = {v: len(incident[v]) for v in life_sp}
    a: dict[int, int] = {}
    b: dict[int, int] = {}
    done_at: dict[int, int] = {}
    pending_act: dict[int, list[int]] = defaultdict(list)
    for v in life_sp:
        if v not in pred:
            pending_act[1].append(v)
    active: set[int] = set()
    finished: set[int] = set()
    # An item is READY once every spider of it is live, and stays ready until it is
    # scheduled: a spider only finishes after its last item, so readiness never
    # lapses.  Tracked incrementally (a rescan of every item per layer is quadratic);
    # ``rank`` is fixed on entry, and ends in the item index, so the pool's order is
    # exactly the rescan's.
    waiting = [len(it[1]) for it in items]
    pool: set[int] = set()
    rank: dict[int, tuple] = {}
    layer_of_item: dict[int, int] = {}
    deferred = 0
    layer = 0

    held: set[int] = set()

    def finish(v: int, layer: int | None = None) -> None:
        b[v] = max(a[v], done_at.get(v, a[v]))
        if after_items and v in done_at and after_items.get(v, 0):
            # death floor: an unsplit phased spider's death node carries only its
            # phase and timeline edges, so its last item sits on the copy before it
            b[v] = max(b[v], done_at[v] + after_items[v])
        if gate is not None:
            # The order may push the death later than the last item needs.
            b[v] = max(b[v], gate.floor_of(v))
            gate.finished(v, b[v])
        finished.add(v)
        active.discard(v)
        held.discard(v)
        if v in succ:
            pending_act[b[v] + 1 + leaf[v]].append(succ[v])

    def try_finish(v: int, layer: int) -> None:
        """Finish ``v`` now, or hold it until the order lets it die."""
        if gate is not None and not gate.may_finish(v, layer):
            held.add(v)
            return
        finish(v, layer)

    while len(finished) < len(life_sp):
        layer += 1
        if layer > 200000:
            detail = ""
            if gate is not None:
                stuck = sorted(held)[:6]
                detail = (
                    f"; {len(held)} spider(s) held for the Pauli-flow order, e.g. "
                    + ", ".join(
                        f"{v}(pending={gate.pending_of(v)}, floor={gate.floor_of(v)})"
                        for v in stuck
                    )
                    + f"; {len(life_sp) - len(finished)} unfinished, pool={len(pool)}"
                )
            raise RuntimeError(f"walk layout: list scheduler did not terminate{detail}")
        born = sorted(pending_act.pop(layer, []))
        for v in born:
            a[v] = layer
            active.add(v)
            for i in incident[v]:
                waiting[i] -= 1
                if waiting[i] == 0:
                    pool.add(i)
                    rank[i] = (max(a[s] for s in items[i][1]), items[i][3], i)
        for v in born:  # a spider with no item finishes at its birth layer
            if remaining[v] == 0:
                try_finish(v, layer)
        if not pool:
            if held:
                # held spiders are waiting on the ORDER, not on work; the layer advances
                # and `may_finish`'s floor test releases them.
                freed_any = False
                for v in sorted(held):
                    if gate is not None and gate.may_finish(v, layer):
                        finish(v, layer)
                        freed_any = True
                if not freed_any and not pending_act:
                    # Only `held` can still move.  A spider with pending == 0 waits only
                    # for the layer to reach its floor: jump there (ticking could hit the
                    # 200000 backstop).  If EVERY held spider still waits on an undated
                    # predecessor, nothing can move: on an acyclic order the cycle runs
                    # through the walk's life chains.  That is the conflict.
                    waiting_on_a_floor = [v for v in held if gate.pending_of(v) == 0]
                    if waiting_on_a_floor:
                        layer = min(gate.floor_of(v) for v in waiting_on_a_floor) - 1
                        continue
                    blocked = sorted(held)[:4]
                    raise _FlowConflict(
                        "the walk's patch lives contradict the Pauli-flow order: "
                        + ", ".join(
                            f"spider {v} waits on {gate.pending_of(v)} predecessor(s) "
                            f"that its own life chain places after it"
                            for v in blocked
                        ),
                        held=held,
                    )
                continue
            if not pending_act and len(finished) < len(life_sp):
                raise RuntimeError(f"walk layout: list scheduler stalled at layer {layer}")
            continue
        budget = max(1, int(TWO_STEP_BETA * len(active)))
        two_step = 0
        chosen: list[int] = []
        for i in sorted(pool, key=rank.__getitem__):
            kind, spiders, _payload, _pass = items[i]
            legs = len(spiders) if kind == "gad" else 1
            if chosen and two_step + legs > budget:
                deferred += 1
                continue
            chosen.append(i)
            two_step += legs
        for i in chosen:
            pool.discard(i)
            layer_of_item[i] = layer
            for s in items[i][1]:
                remaining[s] -= 1
                done_at[s] = layer
        for s in sorted({s for i in chosen for s in items[i][1]}):
            if remaining[s] == 0:
                try_finish(s, layer)
        # One release can unblock another, so drain `held` to a fixpoint in this layer.
        while True:
            freed = [v for v in sorted(held) if gate is not None and gate.may_finish(v, layer)]
            if not freed:
                break
            for v in freed:
                finish(v, layer)
    if len(layer_of_item) != len(items):
        raise RuntimeError(f"walk layout: {len(items) - len(layer_of_item)} items never scheduled")
    cz_layer: dict[Edge, int] = {}
    contact_layer: dict[tuple[int, int], int] = {}
    for i, (kind, spiders, payload, _pass) in enumerate(items):
        if kind == "cz":
            cz_layer[payload] = layer_of_item[i]
        elif kind == "ct":
            contact_layer[payload] = layer_of_item[i]
        else:
            for t in spiders:
                contact_layer[(t, payload)] = layer_of_item[i]
    stats["deferred_two_step_cap"] = deferred
    if gate is not None:
        stats["flow_holds"] = gate.holds
        stats["flow_unenforceable"] = gate.violations()
    return a, b, cz_layer, contact_layer


# ---------------------------------------------------------------------------
# realising the walk in the model
# ---------------------------------------------------------------------------
def _edge_route(model: ShelobZX, u: int, w: int) -> tuple:
    """``('direct', kind)`` or ``('hbox', h)`` for the model connection of spiders u, w."""
    direct = w in model.neighbors(u)
    hboxes = [
        h for h in model.neighbors(u)
        if model.node(h).type == NodeType.H_BOX and w in model.neighbors(h) and len(model.neighbors(h)) == 2
    ]
    if int(direct) + len(hboxes) != 1:
        raise RuntimeError(f"walk layout: edge {u}-{w} has {int(direct)} direct + {len(hboxes)} H_BOX connections")
    return ("direct", model.edge_kind(u, w)) if direct else ("hbox", hboxes[0])


def _reattach(model: ShelobZX, u: int, w: int, route: tuple, new_u: int, new_w: int) -> None:
    """Move the u--w connection to new_u--new_w, edge kinds preserved."""
    if route[0] == "direct":
        if new_u == u and new_w == w:
            return
        kind = model.edge_kind(u, w)
        model.remove_edge(u, w)
        model.add_edge(new_u, new_w, kind)
        return
    h = route[1]
    for old, new in ((u, new_u), (w, new_w)):
        if old != new:
            kind = model.edge_kind(h, old)
            model.remove_edge(h, old)
            model.add_edge(h, new, kind)


def _boundary_partner(model: ShelobZX, bnd: int) -> tuple[int, int | None]:
    """The spider a boundary is wired to, and the H_BOX between them if any."""
    nb = sorted(model.neighbors(bnd))
    if len(nb) != 1:
        raise RuntimeError(f"walk layout: boundary {bnd} has degree {len(nb)}")
    x = nb[0]
    if model.node(x).type == NodeType.H_BOX:
        far = [y for y in model.neighbors(x) if y != bnd]
        if len(far) != 1:
            raise RuntimeError(f"walk layout: boundary {bnd}'s H_BOX {x} is not two-ended")
        return far[0], x
    return x, None


def _spine_gadgets(model: ShelobZX) -> tuple[set[int], set[int]]:
    """(hubs, tips) exactly as ``split_phase_gadget_spines`` will see them."""
    gadgets = [g for g in identify_phase_gadgets(model) if g["hub"] is not None and _gadget_spine_contacts(model, g)]
    return {g["hub"] for g in gadgets}, {t for g in gadgets for t in g["tips"]}


def _flow_scheduled_layers(deps, life_sp, leaf_of, hub_of_tip, tip_offset, b, contact_layer):
    """The layer each dependency endpoint is actually MEASURED at, as scheduled.

    Two forms, because a dependency endpoint reaches the schedule two ways:

    * a LIFE spider -- with a split-out phase leaf, with its phase left in place by
      ``split_out_phases``, or a Clifford source -- at ``b[v]``, one later for a
      split-out leaf (see the ``adj`` note in ``layout_walk_lives``);
    * a gadget TIP or a phased HUB -- ``split_phase_gadget_spines`` places the phase
      hub at ``last_layer + 1 + offset``, ``last_layer`` being the latest of the hub's
      contact layers from ``_list_schedule``.  The tip itself is not scheduled.

    Returns ``{vertex: layer}``; a vertex with no scheduled handle is simply absent and
    the caller reports it rather than guessing a layer for it.
    """
    hub_last: dict[int, int] = {}
    for (_t, h), layer in contact_layer.items():
        hub_last[h] = max(hub_last.get(h, layer), layer)

    out: dict[int, int] = {}
    for v in _fr.endpoints(deps):
        hub = hub_of_tip.get(v, v if v in hub_last else None)
        if hub is not None and hub in hub_last:
            out[v] = hub_last[hub] + 1 + tip_offset.get(v, 0)
        elif v in life_sp and v in b:
            # b[v], plus one for a leaf-form spider (the `adj` note in
            # layout_walk_lives).  This is the gate's own model, so it is a census of
            # what the gate did, NOT an independent check of it.
            out[v] = b[v] + (1 if v in leaf_of else 0)
    return out


# ---------------------------------------------------------------------------
# layer cutting (--cut-lives): temporary patches for the successor of a life move
# ---------------------------------------------------------------------------
# Its limits (``--cut-max-cuts``, ``--cut-rejoin-wait``, ...) are run settings, read
# from ``shelob.settings`` when the layout runs.
#: vdata on a phase spider's phase node that also carries one joint leg (its cut CZ
#: from a layer merge's ``pc`` cut, ``_merge_layer``): the IR admits it to the joint cover.
PHASE_JOINT_KEY = "phase_joint"


def sparse_square_free_cells(num_patches: int) -> int:
    """Cells of the default square-sparse chip for ``num_patches`` patches that hold no
    patch and are not edge corridor: the unused patch slots plus the interior
    (even, even) junctions between four slots (``initialize_chip._dims_sparse_square``:
    a ``k x k`` grid of slots at stride 2)."""
    k = 1
    while k * k < num_patches:
        k += 1
    return (k - 1) ** 2 + (k * k - num_patches)


def _item_layers(cz_layer, contact_layer) -> dict[int, set[int]]:
    """The layers at which each life spider has a CZ or gadget contact."""
    out: dict[int, set[int]] = defaultdict(set)
    for e, layer in cz_layer.items():
        for x in e:
            out[x].add(layer)
    for (t, _h), layer in contact_layer.items():
        out[t].add(layer)
    return out


def _temporary_lives(lives, cuts, a, b, leaf, item_layers, own_phase_op, output_ends, wait):
    """The temporary patch of every cut life, or ``None`` if one can never go home.

    Cutting move ``(u, v)`` starts life B (headed by ``v``) on a free routing cell R
    while ``u`` still holds the home cell D.  D is occupied by whichever segment of
    the original life last rejoined it (the head segment to begin with) and frees the
    layer after that segment's last layer (``home_free``).  B moves home at layer
    ``rejoin_layer`` >= ``home_free``, inside the spider ``rejoin_spider`` holding B
    then: its held copy is unfused into an R copy and a D copy joined by a same-layer
    identity edge -- one region that merges R with D and reads R out at the release,
    so no layer is added.  It ``ride``s the spider's joint measurement at the first
    layer fewer than ``wait`` past ``home_free`` where it has one; otherwise it is a
    standalone R--D merge at the first possible layer.  Never at ``b[s]`` of a spider
    in ``own_phase_op`` (that node IS its phase measurement, which takes one leg), nor
    in a phase-leaf layer (no spider is held there).

    A wire's layers are positional (start layer plus node index), so the home wire
    must hold a node at every layer from ``home_free`` on: ``layout_walk_lives`` pads
    it with idle copies of ``rejoin_spider`` back to ``home_free``.  Physically D is
    prepared when it frees and idles in the spider's conjugate basis until the merge.

    A segment born at or after ``home_free`` needs no temporary patch at all: it
    goes on the home wire whole, padded back to ``home_free`` (``temporary`` False).
    One whose span ends before D frees never rejoins and keeps R to its end; if it
    ends on an output it would keep R for good -- a new track -- so ``None``.
    ``born`` is the ALAP birth of B's head (its first item)."""
    head_of = {life[0]: i for i, life in enumerate(lives)}
    cut_into = {v: u for u, v in cuts}
    life_of = {v: i for i, life in enumerate(lives) for v in life}
    next_seg: dict[int, int] = {}
    for v, u in cut_into.items():
        next_seg[life_of[u]] = head_of[v]
    records = []
    for i, life in enumerate(lives):
        if life[0] in cut_into:
            continue  # not a head segment: reached from its predecessor below
        occupant_end = b[life[-1]] + leaf[life[-1]]
        j = next_seg.get(i)
        while j is not None:
            seg = lives[j]
            free_at = occupant_end + 1
            born = min(item_layers.get(seg[0], ()), default=a[seg[0]])
            rec = {
                "life": j, "home_life": i, "cut": [cut_into[seg[0]], seg[0]],
                "born": born, "home_free": free_at,
            }
            spots = [  # (layer, spider) where the R/D unfusion can sit, in order
                (layer, x) for x in seg
                for layer in range(max(born if x == seg[0] else a[x], free_at), b[x] + 1)
                if not (layer == b[x] and x in own_phase_op)
            ]
            if born >= free_at:
                rec.update(temporary=False, rejoin_spider=seg[0], rejoin_layer=born,
                           ride=False, until=born)
            elif not spots:
                if seg[-1] in output_ends:
                    return None
                rec.update(temporary=True, rejoin_spider=None, rejoin_layer=None,
                           ride=False, until=b[seg[-1]] + leaf[seg[-1]])
            else:
                ride = next(
                    ((layer, x) for layer, x in spots
                     if layer < free_at + wait and layer in item_layers.get(x, ())),
                    None,
                )
                if ride is None and wait <= 0:
                    # standalone preferred: the first layer the spider is idle, so the
                    # R--D merge does not take the one-step slot of a kinkable CZ
                    idle = [(layer, x) for layer, x in spots if layer not in item_layers.get(x, ())]
                    layer, x = idle[0] if idle else spots[0]
                    ride = None if idle else spots[0]
                else:
                    layer, x = ride if ride is not None else spots[0]
                rec.update(temporary=True, rejoin_spider=x, rejoin_layer=layer,
                           ride=ride is not None, until=layer)
            if rec["rejoin_spider"] is not None:
                occupant_end = b[seg[-1]] + leaf[seg[-1]]
            records.append(rec)
            j = next_seg.get(j)
    return records


def _merge_layer(state, P, pred_of, leaf, preds, own_phase, after, stuck=frozenset(), cut=frozenset()):
    """Delete layer P+1 by making every endpoint of its
    CZs present in P, in place on ``state``; returns the cuts ``[(u, w, kind)]`` it
    made, or ``None`` (state untouched) when the layer does not fit.

    Each endpoint w of a CZ in P+1 is one of:

    * ``live``: already held in P and not measured there (its CZs join whatever it
      does in P; at most two CZs on it in P, one per face);
    * ``pc``: born in P+1 from a one-layer phase spider u measured in P with nothing
      else to do: w is born in P and the cut CZ u--w sits on u's phase node;
    * ``clifford``: born in P+1 from a Clifford spider u ending in P: w is born at the
      cut CZ u--w, in u's latest idle layer if it is P or P-1, else in P beside u's
      single CZ there (two faces), else in an older idle layer.

    Nothing other than these endpoints may end or be measured in P+1, and an
    endpoint whose measurement moves from P+1 to P needs every measurement it depends
    on done by P-1.  At least one cut, or P+1 never needed a layer of its own."""
    a, b, czl, ctl = state
    N = P + 1
    dbg = _settings.current().debug

    def no(why):
        if dbg:
            print(f"layer-merge layer {P}: {why}")
        return None

    if any(l == N for l in ctl.values()):
        return None  # a gadget contact: not a CZ layer
    cz_next = [e for e, l in czl.items() if l == N]
    if not cz_next:
        return None
    busy = _item_layers(czl, ctl)

    def measured(w):
        return b[w] + leaf[w]

    def items_at(w, layer):
        return sum(1 for e, l in czl.items() if w in e and l == layer) + sum(
            1 for (t, _h), l in ctl.items() if t == w and l == layer)

    endpoints = sorted({w for e in cz_next for w in e})
    cuts: list[tuple[int, int, str, int]] = []  # (u, w, kind, layer of the cut CZ)
    for w in endpoints:
        if a[w] <= P:
            if measured(w) == P:
                return no(f"{w} is measured in P")
            if items_at(w, P) + sum(1 for e in cz_next if w in e) > 2:
                return no(f"{w} would take more than two CZs in P")
            continue
        u = pred_of.get(w)
        if u is None or a[w] != N or leaf[u] or b[u] != P:
            return no(f"{w} born in P+1 without a tight leafless move from P")
        if w in stuck:
            return no(f"{w} ends its line on an output")
        if u in own_phase:
            if a[u] != P or busy.get(u):
                return no(f"{w}'s predecessor {u} is a phase spider with items")
            cuts.append((u, w, "pc", P))
            continue
        idle = [c for c in range(a[u], P + 1 - after.get(u, 0)) if c not in busy.get(u, ())]
        if idle and max(idle) >= P - 1:
            c = max(idle)
        elif not after.get(u, 0) and items_at(u, P) <= 1:
            c = P
        elif idle:
            c = max(idle)
        else:
            return no(f"{w}'s predecessor {u} has no layer for the cut CZ")
        cuts.append((u, w, "clifford", c))
    if not cuts:
        return None
    # --cut-max-cuts: a merge saves one layer whatever its size, but each cut is a
    # temporary patch; refuse merges needing more than this many.  Default 1 (the
    # adder sweep: bigger merges cost timesteps on vbe and modular, and
    # gain at most 1 on cdkm/full_adder); 0 = no cap.
    maxcuts = _settings.current().cut_max_cuts
    if maxcuts and len(cuts) > maxcuts:
        return no(f"{len(cuts)} cuts (cap {maxcuts})")
    # a newborn's segment runs to the next cut on its line; if it ends on an output
    # with no layer to rejoin home in (``_temporary_lives``: from P+1 on, never on a
    # phase spider's own measurement node), its temporary patch could never go home
    succ_of = {u: v for v, u in pred_of.items()}
    for _u, w, _kind, _c in cuts:
        seg = [w]
        while seg[-1] in succ_of and (seg[-1], succ_of[seg[-1]]) not in cut:
            seg.append(succ_of[seg[-1]])
        if seg[-1] in stuck and not any(
                not (layer == b[x] and x in own_phase)
                for x in seg for layer in range(max(a[x], N + 1), b[x] + 1)):
            return no(f"{w}'s segment ends on an output with no layer to rejoin home in")
    # --cut-max-degree: a newborn's cut CZ plus its CZs from P+1 make it the
    # hub of that many legs in P; past two, its star has 4+ members, which
    # --split-stars cannot route as two one-step parts, and R1 leaves all but one
    # leg two-step.  0 = no cap.
    maxdeg = _settings.current().cut_max_degree
    if maxdeg:
        for _u, w, _kind, _c in cuts:
            deg = 1 + sum(1 for e in cz_next if w in e)
            if deg > maxdeg:
                return no(f"{w} would take {deg} CZs in P (cap {maxdeg})")
    for w in endpoints:
        if w in own_phase and b[w] <= N:
            return no(f"{w}'s CZ would land on its own phase node")
    other = [w for w in b if w not in endpoints and (b[w] == N or measured(w) == N)]
    if other:
        return no(f"others end or are measured in P+1: {other}")
    for w in endpoints:
        if b[w] == N and not all(p in b and measured(p) <= P - 1 for p in preds.get(w, ())):
            return no(f"flow of {w}")
    for u, w, _kind, c in cuts:
        czl[_norm(u, w)] = c
        a[w] = c
    for e in cz_next:
        czl[e] = P
    for w in endpoints:
        if b[w] == N:
            b[w] = P
    for w in a:
        if a[w] > N:
            a[w] -= 1
    for w in b:
        if b[w] > N:
            b[w] -= 1
    for d in (czl, ctl):
        for k, l in d.items():
            if l > N:
                d[k] = l - 1
    return [(u, w, kind) for u, w, kind, _c in cuts]


def _exact_merges(uncut, moves, preds, stuck=frozenset(), order=None,
                  own_phase=frozenset(), skip=frozenset()):
    """Apply :func:`_merge_layer` greedily from the top layer down (a merge shifts
    only the layers above it); returns the merged schedule, the cuts applied and the
    steps ``(P, cuts, "layer")``.  ``order``: replay those steps exactly.  ``skip``:
    layers whose merge was dropped (``--cut-max-temporaries`` / ``--cut-max-life``)."""
    ua, ub, ucz, uct, after, leaf = uncut
    state = (dict(ua), dict(ub), dict(ucz), dict(uct))
    pred_of = {v: u for u, v in moves}
    if order is not None:
        # replay a previous application exactly (same order, same placement rule)
        cuts = set()
        for P, expected, _mode in order:
            got = _merge_layer(state, P, pred_of, leaf, preds, own_phase, after, stuck, cuts)
            if got is None or tuple(got) != tuple(expected):
                raise RuntimeError(f"exact merge: replay of layer merge at {P} does not fit")
            cuts |= {(x, w) for x, w, _k in got}
        return state, cuts, list(order)
    applied = []
    steps = []
    for P in range(max(ub.values(), default=0), -1, -1):
        if P in skip:
            continue  # dropped by --cut-max-temporaries / --cut-max-life
        got = _merge_layer(state, P, pred_of, leaf, preds, own_phase, after, stuck, set(applied))
        if got:
            applied.extend((u, w) for u, w, _k in got)
            steps.append((P, tuple(got), "layer"))
    return state, set(applied), steps


def _over_budget_merge(search):
    """``--cut-max-temporaries`` / ``--cut-max-life``: the layer merge to drop, or ``None``.

    ``--cut-max-temporaries N`` caps the temporary patches alive in any one layer: over it, the
    merge with the most temporaries alive in the peak layer goes (ties: more cuts, then
    the lower layer).  ``--cut-max-life L`` caps a temporary's life at L layers: the merge
    owning the longest-lived offender goes.  Merges are named by their uncut P (the
    top-down pass only shifts layers above a merge, so P below it is unchanged)."""
    order = getattr(search, "exact_order", None)
    if not order or not search.records:
        return None
    owner = {(u, w): P for P, got, mode in order if mode == "layer" for u, w, _k in got}
    size = {P: len(got) for P, got, mode in order if mode == "layer"}
    temp = [r for r in search.records if r["temporary"] and tuple(r["cut"]) in owner]
    maxlife = _settings.current().cut_max_life
    if maxlife:
        long = [r for r in temp if r["until"] - r["born"] > maxlife]
        if long:
            worst = max(long, key=lambda r: (r["until"] - r["born"], -owner[tuple(r["cut"])]))
            return owner[tuple(worst["cut"])]
    budget = _settings.current().cut_max_temporaries
    if budget is None:
        return None
    alive: Counter = Counter()
    for r in search.records:
        if r["temporary"]:
            for layer in range(r["born"], r["until"] + 1):
                alive[layer] += 1
    if not alive or max(alive.values()) <= budget:
        return None
    peak = max(alive, key=lambda layer: (alive[layer], -layer))
    at_peak = Counter(owner[tuple(r["cut"])] for r in temp if r["born"] <= peak <= r["until"])
    if not at_peak:
        return None  # the peak is all non-merge cuts: nothing here to drop
    return max(at_peak, key=lambda P: (at_peak[P], size[P], -P))


def _peak_concurrent(spans) -> int:
    """Most ``[start, end]`` spans alive in one layer."""
    events = sorted([(s, 1) for s, _e in spans] + [(e + 1, -1) for _s, e in spans])
    cur = peak = 0
    for _layer, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


class _CutSearch:
    """The layer merges' bookkeeping (``--cut-lives``).

    ``layout_walk_lives`` finds the merges on the uncut schedule (``_exact_merges``),
    re-derives the lives with the cut moves, and calls :meth:`record`
    on the merged schedule to place each cut's temporary patch: where it is born, when
    its home frees, and where it rejoins (``_temporary_lives``)."""

    def __init__(self, wait: int):
        self.wait = wait
        self.cuts: set = set()
        self.uncut = None
        self.base: dict | None = None
        self.records: list = []
        self.peak_temp = 0

    def record(self, *, lives, a, b, leaf, item_layers, own_phase_op, output_ends) -> None:
        """Place the cuts' temporary lives on the merged schedule."""
        layers = max((b[v] + leaf[v] for v in b), default=0)
        records = _temporary_lives(lives, self.cuts, a, b, leaf, item_layers,
                                   own_phase_op, output_ends, self.wait)
        if records is None:
            raise RuntimeError("--cut-lives: a merge's cut can never go home")
        self.base = self.base or {"layers": layers, "free_cells": sparse_square_free_cells(
            _peak_concurrent([(min(a[v] for v in l), max(b[v] for v in l)) for l in lives]))}
        self.records = records
        self.peak_temp = _peak_concurrent([(r["born"], r["until"]) for r in records if r["temporary"]])


def layout_walk_lives(
    model: ShelobZX, graph_like, leaf_of: dict[int, int], *, pauli_flow: str | None = None,
    cut_lives: bool = False,
) -> dict:
    """Lay ``model`` out on walk lives (module docstring); returns the layout's
    statistics, including ``predicted_spine_hubs`` for the pipeline's check that the
    spine pass builds exactly the gadgets the layout synchronised.

    ``model`` must be the ``split_out_phases`` output of the SAME full_reduce'd diagram
    ``graph_like`` was cloned from before flattening (vertex ids shared); ``leaf_of``
    is that pass's connectivity node -> phase leaf map.  A phased spider absent from
    ``leaf_of`` was left unsplit and must carry only timeline edges, so its death is
    floored past its last item (``after_items``).

    ``pauli_flow`` (the CLI's ``--pauli-flow``) names a gflow variant; with it the layout
    enforces the order magic-state injections owe each other and records it in the
    stats.  ``None`` is off.

    ``cut_lives`` (the CLI's ``--cut-lives``) merges layers: top down, layer P+1 is
    deleted into P when every endpoint of its CZs can be present in P, cutting a life
    move so its successor starts on a temporary patch (``_merge_layer``).  Its limits
    are run settings (``shelob.settings``: ``--cut-max-cuts``, ``--cut-max-degree``,
    ``--cut-max-temporaries``, ``--cut-max-life``, ``--cut-rejoin-wait``).  The cuts
    are in ``stats["temporary_lives"]`` (``_temporary_lives`` says where each moves
    home)."""
    plan = extract_walk(graph_like)
    z = {int(v) for v in graph_like.vertices() if graph_like.type(v) == VertexType.Z}
    moves: list[Edge] = []
    cz_pass: dict[Edge, int] = {}
    pass_id = 0
    for ev in plan.events:
        if ev.kind != "CZ_LAYER":
            pass_id += 1
        if ev.kind == "H_MOVE_LAYER":
            moves += [(int(u), int(v)) for u, v in ev.edges]
        elif ev.kind == "CZ_LAYER":
            for u, w in ev.edges:
                cz_pass[_norm(int(u), int(w))] = pass_id
    internal = {
        _norm(int(p), int(q)) for p, q in (graph_like.edge_st(e) for e in graph_like.edges())
        if int(p) in z and int(q) in z
    }
    if len(moves) + len(cz_pass) != len(internal) or set(cz_pass) | {_norm(*m) for m in moves} != internal:
        raise RuntimeError("walk layout: the walk did not consume every internal edge exactly once")

    hubs, tips = _spine_gadgets(model)
    if not (hubs | tips) <= z:
        raise RuntimeError("walk layout: a phase-gadget hub/tip is not a graph-like Z spider")
    special = hubs | tips
    life_sp = z - special
    # --pauli-flow: the order magic-state injections owe each other.  Computed from
    # graph_like (PRE-flatten, so these are the ids the model shares) and BEFORE the
    # life derivation below, because a life move the order contradicts has to be cut
    # before `succ`/`lives`/`move_set`/`cz` are derived from it -- `cz` is the
    # complement of `move_set`, so cutting here is what turns the move into a CZ.
    # grouped by producer, ((v, (u, ...)), ...): see ``flow_record``
    flow_deps: tuple[tuple[int, tuple[int, ...]], ...] = ()
    hub_of_tip: dict[int, int] = {}
    tip_offset: dict[int, int] = {}
    # The flow's endpoints and predecessor lists, each built once: a long Clifford+T
    # circuit has ~10^7 dependency pairs (hhl_indep_8: 12.7M), and every extra pass
    # over them -- one per merge-search round for ``preds`` -- cost seconds
    flow_nodes: set[int] = set()
    flow_preds: dict | None = None
    if pauli_flow is not None:
        flow_deps = dependencies_for(graph_like, pauli_flow)
        flow_nodes = _fr.endpoints(flow_deps)
        for gadget in identify_phase_gadgets(model):
            gadget_hub = gadget["hub"]
            if gadget_hub is None:
                continue
            # offset mirrors _build_one_spine's enumerate(phase_tips) ordering.
            for offset, tip in enumerate(sorted(gadget["tips"])):
                hub_of_tip[tip] = gadget_hub
                tip_offset[tip] = offset

    # The Pauli-flow order can contradict the walk's patch lives; the repair CUTS a life
    # move.  `cz` is the complement of `move_set`, so a cut pair becomes a CZ, not a
    # dropped edge: the two spiders stop sharing a life and their windows need only
    # OVERLAP.  It costs patches.  Everything down to `_list_schedule` is pure, so the
    # loop simply re-derives it with fewer moves.
    #
    # The contradiction is not a precedence cycle: a held spider blocks its successor's
    # birth, that successor ends some CZ item, and whoever waits on that item never
    # dies.  So the move OUT of each held spider is what to cut.  Cutting every move
    # leaves nothing to block, which is why this terminates.
    _base_life_moves = [
        (u, v) for u, v in moves if u not in special and v not in special
    ]
    _flow_cuts: set = set()
    search = _CutSearch(_settings.current().cut_rejoin_wait) if cut_lives else None
    while True:
        life_moves = [
            m for m in _base_life_moves
            if m not in _flow_cuts and (search is None or m not in search.cuts)
        ]
        succ = dict(life_moves)
        pred = {v: u for u, v in life_moves}
        if len(succ) != len(life_moves) or len(pred) != len(life_moves):
            raise RuntimeError("walk layout: the life moves are not a path cover")
        move_set = {_norm(u, v) for u, v in life_moves}
        lives: list[list[int]] = []
        for v in sorted(life_sp):
            if v in pred:
                continue
            life = [v]
            while life[-1] in succ:
                life.append(succ[life[-1]])
            lives.append(life)
        life_of = {v: i for i, life in enumerate(lives) for v in life}
        if set(life_of) != life_sp:
            raise RuntimeError("walk layout: a spider is on no life (a cycle in the moves?)")

        in_partner = {bnd: _boundary_partner(model, bnd) for bnd in model.inputs()}
        out_partner = {bnd: _boundary_partner(model, bnd) for bnd in model.outputs()}
        input_spiders = {p for p, _h in in_partner.values() if p in z}
        for s in input_spiders:
            if s in special:
                raise RuntimeError(f"walk layout: input spider {s} is a phase-gadget hub/tip")
        for life in lives:
            for v in life[1:]:
                if v in input_spiders:
                    raise RuntimeError(f"walk layout: input spider {v} is not first on its life")

        cz: list[Edge] = []
        contacts: list[tuple[int, int]] = []
        other: list[Edge] = []
        for p, q in sorted(internal):
            if p in life_sp and q in life_sp:
                if (p, q) not in move_set:
                    cz.append((p, q))
            elif (p in hubs) != (q in hubs) and (p in life_sp or q in life_sp):
                contacts.append((p, q) if q in hubs else (q, p))
            elif (p in hubs and q in tips) or (q in hubs and p in tips):
                continue
            else:
                other.append((p, q))
        stats: dict = {
            "peak_patches": plan.peak_patches, "moves": len(moves), "cz": len(cz_pass), "lives": len(lives),
            "input_lives": sum(1 for life in lives if life[0] in input_spiders), "cz_on_lives": len(cz),
            "gadget_contacts": len(contacts), "other_edges": len(other), "hubs": len(hubs), "tips": len(tips),
        }

        leaf = {v: (1 if v in leaf_of else 0) for v in life_sp}
        # `split_out_phases` leaves a phased spider with no cross-wire contact unsplit:
        # its death node IS its one-leg phase op and must carry only timeline edges (the
        # IR lowering keeps phased spiders out of the joint-measurement cover).  The walk
        # could still land a CZ or gadget contact on that node, so its items sit strictly
        # before its death, on zero-phase copies.  That costs one layer, as a leaf would,
        # but only when the spider has an item.
        phased_unsplit = frozenset(
            v for v in life_sp if v not in leaf_of and Fraction(model.node(v).phase) != 0
        )
        after_items = {v: (1 if v in phased_unsplit else 0) for v in life_sp}
        hub_cz_passes: dict[int, set[int]] = defaultdict(set)
        for e, p in cz_pass.items():
            for x in e:
                if x in hubs:
                    hub_cz_passes[x].add(p)
        sync_hubs = {h for h in hubs if len(hub_cz_passes[h]) <= 1}

        def build(sync: set[int]):
            nodes, cons = {"ZERO"}, []
            for v in life_sp:
                nodes.update((("a", v), ("b", v)))
                cons.append(("ZERO", ("a", v), 1))
                cons.append((("a", v), ("b", v), 0))
            for u, v in life_moves:
                cons.append((("b", u), ("a", v), 1 + leaf[u]))
            for e in cz:
                node = ("L", e)
                nodes.add(node)
                for x in e:
                    cons += [(("a", x), node, 0), (node, ("b", x), after_items[x])]
            for t, h in contacts:
                node = ("G", h) if h in sync else ("C", t, h)
                nodes.add(node)
                cons += [(("a", t), node, 0), (node, ("b", t), after_items[t])]
            return cons, nodes

        try:
            cons, nodes = build(sync_hubs)
            _least_solution(cons, nodes)
        except _Infeasible as exc:
            # drop synced hubs one by one until the constraints are feasible again
            stats["sync_infeasible"] = str(exc)
            kept: set[int] = set()
            for h in sorted(sync_hubs):
                try:
                    c2, n2 = build(kept | {h})
                    _least_solution(c2, n2)
                    kept.add(h)
                except _Infeasible:
                    pass
            sync_hubs = kept
        stats["sync_hubs"] = len(sync_hubs)
        flow_payload = None
        if pauli_flow is not None and flow_deps:
            # adj: how far past its spider's death the measurement lands.  Leaf-form is
            # 1: the leaf sits on the wire right after its spider, so `phase_<leaf>` is
            # at b[v] + 1 (fixed: it was 0, which let a dependant share the
            # leaf's layer -- invisible until --cut-lives made the gate bind).
            adj = {}
            for x in flow_nodes:
                if x in hub_of_tip:
                    # a gadget tip is parked at the hub's last contact + 1 + offset
                    adj[x] = 1 + tip_offset.get(x, 0)
                else:
                    # leaf-form: at b[v] + 1; folded, unsplit or Clifford: at b[v]
                    adj[x] = leaf.get(x, 0)
            # The deps come from the unpruned graph_like, but only life_sp spiders are
            # scheduled; an unscheduled endpoint is never dated and would hold its
            # dependant forever.  Drop those pairs, and COUNT them so the order never
            # silently covers less than it claims.
            schedulable = set(life_sp) | set(hub_of_tip)
            if flow_nodes <= schedulable:
                keep = flow_deps  # nothing to drop: skip the per-pair filter
            else:
                keep = tuple(
                    (v, kept_us) for v, us in flow_deps if v in schedulable
                    for kept_us in [tuple(u for u in us if u in schedulable)] if kept_us
                )
            stats["flow_dropped_unschedulable"] = _fr.pair_count(flow_deps) - _fr.pair_count(keep)
            flow_payload = {"deps": keep, "adj": adj, "hub_of": hub_of_tip}
        try:
            a, b, cz_layer, contact_layer = _list_schedule(
                life_sp, life_moves, leaf, cz, contacts, sync_hubs, cz_pass,
                hub_cz_passes, stats, flow=flow_payload, after_items=after_items,
            )
        except _FlowConflict as exc:
            out_of = dict(life_moves)
            extra = {(v, out_of[v]) for v in exc.held if v in out_of} - _flow_cuts
            if not extra:
                # Nothing left to cut (every stuck spider ends its life): refuse rather
                # than return a schedule the flow does not license.
                raise
            _flow_cuts |= extra
            continue
        if search is None:
            break
        # a merge needs its moved measurements' dependencies done by P-1
        if flow_preds is None:
            flow_preds = defaultdict(list)
            for p_, qs_ in flow_deps:
                for q_ in qs_:
                    flow_preds[q_].append(p_)
        preds = flow_preds
        if search.uncut is None:
            search.uncut = (dict(a), dict(b), dict(cz_layer), dict(contact_layer),
                            dict(after_items), dict(leaf))
            succ_now = dict(life_moves)
            ends = {p_ for p_, _h in out_partner.values()}
            search.uncut_moves = list(life_moves)
            search.stuck = {x for x in ends if x not in succ_now}
            _st, applied, search.exact_order = _exact_merges(
                search.uncut, life_moves, preds,
                stuck=search.stuck, own_phase=phased_unsplit,
                skip=getattr(search, "skip_merges", frozenset()))
            search.cuts = set(applied)
            search.pc_cuts = {
                (u, w) for _p, got, _mode in search.exact_order
                for u, w, kind in got if kind == "pc"}
            search.layer_merges = len(search.exact_order)
            search.pc_own_phase = phased_unsplit
            if applied:
                continue  # re-derive the lives with the cut moves, then replay
            # nothing merged: this pass's schedule IS the result -- no second pass
        (a, b, cz_layer, contact_layer), _c, _o = _exact_merges(
            search.uncut, getattr(search, "uncut_moves", ()), preds,
            order=search.exact_order, stuck=getattr(search, "stuck", frozenset()),
            own_phase=getattr(search, "pc_own_phase", frozenset()))
        item_layers = _item_layers(cz_layer, contact_layer)
        own_phase_op = phased_unsplit
        search.record(
            lives=lives, a=a, b=b, leaf=leaf, item_layers=item_layers, own_phase_op=own_phase_op,
            output_ends={p for p, _h in out_partner.values()},
        )
        drop = _over_budget_merge(search)
        if drop is not None:
            # redo the merges from the uncut schedule without it
            search.skip_merges = getattr(search, "skip_merges", frozenset()) | {drop}
            search.cuts, search.uncut = set(), None
            continue
        break
    if search is not None:
        pc_n = len(getattr(search, "pc_cuts", ()))
        stats["exact_merges"] = len(search.cuts) - pc_n
        stats["phase_cz_merges"] = pc_n
        stats["layer_merges"] = getattr(search, "layer_merges", 0)
        stats["layer_merges_dropped"] = sorted(getattr(search, "skip_merges", ()))
        stats["cut_moves"] = len(search.cuts)
        stats["cut_layers_before"] = search.base["layers"]
        stats["cut_free_cells"] = search.base["free_cells"]
        stats["peak_temporary_patches"] = search.peak_temp
        temp = [r for r in search.records if r["temporary"]]
        stats["cut_temporary_patches"] = len(temp)
        stats["cut_rejoin_rides"] = sum(1 for r in temp if r["ride"])
        stats["cut_rejoin_standalone"] = sum(
            1 for r in temp if not r["ride"] and r["rejoin_spider"] is not None)
        stats["cut_never_rejoin"] = sum(1 for r in temp if r["rejoin_spider"] is None)
        stats["temporary_lives"] = [
            {"spiders": lives[r["life"]], "home_head": lives[r["home_life"]][0],
             **{k: r[k] for k in ("cut", "born", "home_free", "temporary", "rejoin_spider",
                                  "rejoin_layer", "ride", "until")}}
            for r in search.records
        ]
        if search.cuts:
            stats["peak_patches_walk_plan"] = stats["peak_patches"]
            stats["peak_patches"] = _peak_concurrent(
                [(min(a[v] for v in life), max(b[v] for v in life)) for life in lives])
    if pauli_flow is not None:
        # Recorded only with the flag, so an "off" run stays byte-identical.  Always
        # present when on, 0 cuts included: "no repair needed" differs from "nobody looked".
        stats["flow_life_cuts"] = len(_flow_cuts)
        stats["flow_life_cut_moves"] = sorted(list(m) for m in _flow_cuts)
        if _flow_cuts:
            # A cut makes the walk plan's `peak_patches` stale (it describes the pre-cut
            # lives and understates the repair's cost), so recompute it from the realised
            # windows and keep the plan's figure under its own name.
            spans = [
                (min(a[v] for v in life), max(b[v] for v in life)) for life in lives
            ]
            # a patch freed at layer e is available from e+1; -1 sorts before +1 at the
            # same layer, so a release is counted before the allocation that reuses it.
            events = sorted(
                [(start, 1) for start, _end in spans]
                + [(end + 1, -1) for _start, end in spans]
            )
            concurrent = peak = 0
            for _layer, delta in events:
                concurrent += delta
                peak = max(peak, concurrent)
            stats.setdefault("peak_patches_walk_plan", stats["peak_patches"])
            stats["peak_patches"] = peak
    uses: dict[int, list[int]] = defaultdict(list)
    for e, layer in cz_layer.items():
        for x in e:
            uses[x].append(layer)
    for (t, _h), layer in contact_layer.items():
        uses[t].append(layer)
    for life in lives:  # a spawned life is born at its first use (ALAP)
        v0 = life[0]
        if v0 not in input_spiders and uses[v0]:
            a[v0] = min(uses[v0])
            if a[v0] > b[v0]:
                raise RuntimeError(f"walk layout: spider {v0} born after its window closes")
    # --cut-lives phase->CZ merges: the phase spider whose phase node carries its cut CZ
    phase_joint = {u for u, _v in getattr(search, "pc_cuts", ())}
    for e, layer in cz_layer.items():
        for x in e:
            if not a[x] <= layer <= b[x] - (0 if x in phase_joint else after_items[x]):
                raise RuntimeError(f"walk layout: CZ {e} at layer {layer} is outside the window of {x}")
    for (t, h), layer in contact_layer.items():
        if not a[t] <= layer <= b[t] - after_items[t]:
            raise RuntimeError(f"walk layout: contact {t}-{h} at layer {layer} is outside its window")
    for u, v in life_moves:
        if a[v] != b[u] + 1 + leaf[u]:
            raise RuntimeError(f"walk layout: move {u}->{v} is not consecutive")

    # ---- wires: the data wire of input boundary q carries the life that input feeds
    data_key_of_input = {}
    for bnd in model.inputs():
        key = model.wire_of(bnd)
        if key[0] != "data":
            raise RuntimeError(f"walk layout: input boundary {bnd} is not on a data wire")
        data_key_of_input[bnd] = key
    wire_of_life: dict[int, tuple] = {}
    for bnd, (p, _h) in in_partner.items():
        if p in life_of:
            wire_of_life[life_of[p]] = data_key_of_input[bnd]
    last_layer = {i: b[life[-1]] + leaf[life[-1]] for i, life in enumerate(lives)}
    pad_from: dict[int, int] = {}  # spider -> first (idle) layer when a life is padded backward
    second_life_on: dict[tuple, int] = {}
    # --cut-lives: each cut life (segment) and where it moves home (_temporary_lives).
    # A home wire carries its head life and then every segment that rejoined it, so
    # its end (for the second-life test below) is the last rejoined segment's.
    seg_rec = {r["life"]: r for r in (search.records if search is not None else ())}
    rejoin_rec = {
        r["rejoin_spider"]: r for r in seg_rec.values()
        if r["temporary"] and r["rejoin_spider"] is not None
    }
    wire_end = dict(last_layer)
    wire_last = {i: life[-1] for i, life in enumerate(lives)}
    for j, r in seg_rec.items():
        if not r["temporary"] and r["home_free"] < a[lives[j][0]]:
            pad_from[lives[j][0]] = r["home_free"]  # whole on the home wire, padded back
        if r["rejoin_spider"] is not None and last_layer[j] >= wire_end[r["home_life"]]:
            wire_end[r["home_life"]] = last_layer[j]
            wire_last[r["home_life"]] = lives[j][-1]
    out_wire_key = {bnd: model.wire_of(bnd) for bnd in model.outputs()}
    output_ends = {p for p, _h in out_partner.values()}
    for bnd in model.outputs():
        o, _h = out_partner[bnd]
        key = out_wire_key[bnd]
        if o not in life_of or key[0] != "data":
            continue
        lo = life_of[o]
        if lo in wire_of_life or lo in seg_rec:
            continue  # an input life (maybe of another wire) or a cut segment: renaming decides
        host = [i for i, k in wire_of_life.items() if k == key]
        if len(host) != 1:
            continue
        hi = host[0]
        if wire_last[hi] in output_ends:
            continue  # the host input life is itself an output life
        start = a[lives[lo][0]]
        if start >= wire_end[hi] + 1:
            wire_of_life[lo] = key
            second_life_on[key] = lo
            if start > wire_end[hi] + 1:
                pad_from[lives[lo][0]] = wire_end[hi] + 1
    k = 0
    for i in range(len(lives)):
        if i not in wire_of_life and not (i in seg_rec and not seg_rec[i]["temporary"]):
            wire_of_life[i] = ("infra", LIFE_KEY_BASE + k)
            k += 1
    for j, r in seg_rec.items():  # a segment needing no temporary patch lives at home
        if not r["temporary"]:
            wire_of_life[j] = wire_of_life[r["home_life"]]

    # ---- copies: a spider is held from its first to its last layer
    copies: dict[int, list[int]] = {}
    lo_of: dict[int, int] = {}
    idle = 0
    for v in life_sp:
        lo = pad_from.get(v, a[v])
        lo_of[v] = lo
        used_at = Counter(uses[v])
        chain: list[int] = []
        qubit = model.placement(v)[0]
        for layer in range(lo, b[v]):
            kind = WALK_COPY_KIND if used_at[layer] > 0 else WALK_IDLE_KIND
            idle += kind == WALK_IDLE_KIND
            chain.append(model.add_node(
                model.node(v).type, phase=0, vdata={"kind": kind, "source_vertex": v},
                qubit=qubit, row=float(layer),
            ))
        chain.append(v)
        copies[v] = chain
    # --cut-lives rejoin: the rejoin spider's copy at the rejoin layer L is unfused into
    # an R copy (temporary wire; it takes the spider's items at L) and the D copy
    # (home wire), joined by a same-layer identity edge.  The home wire is padded with
    # idle copies back to the layer D frees (wire layers are positional).
    for x in phase_joint:
        model.set_vdata(copies[x][-1], PHASE_JOINT_KEY, True)  # x itself: its phase node
    rejoin_nodes: dict[int, tuple[int, int, list[int]]] = {}  # spider -> (idx, R copy, pads)
    expected_layer: dict[int, int] = {}
    for v, r in rejoin_rec.items():
        layer_r, free_at = r["rejoin_layer"], r["home_free"]
        idx = layer_r - lo_of[v]
        d_copy = copies[v][idx]
        if model.node(d_copy).vdata.get("kind") == WALK_IDLE_KIND:
            model.set_vdata(d_copy, "kind", WALK_COPY_KIND)  # it carries the rejoin leg
            idle -= 1
        model.set_vdata(d_copy, REJOIN_SIDE_KEY, "D")
        qubit = model.placement(v)[0]
        r_copy = model.add_node(
            model.node(v).type, phase=0,
            vdata={"kind": WALK_COPY_KIND, "source_vertex": v, REJOIN_SIDE_KEY: "R"},
            qubit=qubit, row=float(layer_r),
        )
        expected_layer[r_copy] = layer_r
        pads = []
        for layer in range(free_at, layer_r):
            pads.append(model.add_node(
                model.node(v).type, phase=0,
                vdata={"kind": WALK_IDLE_KIND, "source_vertex": v}, qubit=qubit, row=float(layer),
            ))
            expected_layer[pads[-1]] = layer
            idle += 1
        rejoin_nodes[v] = (idx, r_copy, pads)
    stats["idle_copies"] = idle

    def copy_at(v: int, layer: int) -> int:
        if v in rejoin_nodes and layer == rejoin_rec[v]["rejoin_layer"]:
            return rejoin_nodes[v][1]
        return copies[v][layer - lo_of[v]]

    def first_node(v: int) -> int:
        """The node a life move into ``v`` lands on (the R copy if it is v's first)."""
        if v in rejoin_nodes and rejoin_nodes[v][0] == 0:
            return rejoin_nodes[v][1]
        return copies[v][0]

    # ---- re-attach every connection (routes planned first, on the pristine model)
    routes = {e: _edge_route(model, *e) for e in cz}
    for t, h in contacts:
        routes[(t, h)] = _edge_route(model, t, h)
    for u, v in life_moves:
        routes[(u, v)] = _edge_route(model, u, v)
    for e, layer in cz_layer.items():
        _reattach(model, e[0], e[1], routes[e], copy_at(e[0], layer), copy_at(e[1], layer))
    for (t, h), layer in contact_layer.items():
        _reattach(model, t, h, routes[(t, h)], copy_at(t, layer), h)
    for u, v in life_moves:
        _reattach(model, u, v, routes[(u, v)], u, first_node(v))
    for bnd, (p, hbox) in in_partner.items():
        if p in copies and copies[p][0] != p:
            attach = bnd if hbox is None else hbox
            kind = model.edge_kind(attach, p)
            model.remove_edge(attach, p)
            model.add_edge(attach, copies[p][0], kind)
    for v, chain in copies.items():
        if v in rejoin_nodes:
            idx, r_copy, pads = rejoin_nodes[v]
            t_side = chain[:idx] + [r_copy]
            h_side = pads + chain[idx:]
            for part in (t_side, h_side):
                for x, y in zip(part, part[1:]):
                    model.add_edge(x, y, EdgeKind.SIMPLE)
            model.add_edge(r_copy, chain[idx], EdgeKind.SIMPLE)  # the vertical rejoin edge
            continue
        for x, y in zip(chain, chain[1:]):
            model.add_edge(x, y, EdgeKind.SIMPLE)

    # ---- the new overlay: one wire per life, kept hub/tip wires, H_BOXes off-line
    move_list = set(life_moves)
    hbox_inline = {(u, v): r[1] for (u, v), r in routes.items() if (u, v) in move_list and r[0] == "hbox"}
    life_nodes: dict[int, list[int]] = {}
    life_split: dict[int, int] = {}  # life -> index in its node list where the home part starts
    for i, life in enumerate(lives):
        seq: list[int] = []
        for j, v in enumerate(life):
            if v in rejoin_nodes:
                idx, r_copy, pads = rejoin_nodes[v]
                seq += copies[v][:idx] + [r_copy]
                life_split[i] = len(seq)
                seq += pads + copies[v][idx:]
            else:
                seq += copies[v]
            if v in leaf_of:
                seq.append(leaf_of[v])
            if j + 1 < len(life) and (v, life[j + 1]) in hbox_inline:
                seq.append(hbox_inline[(v, life[j + 1])])
        life_nodes[i] = seq
    relaid = {n for seq in life_nodes.values() for n in seq} | set(model.inputs()) | set(model.outputs())
    plan_w: dict[tuple, list[int]] = {}
    roles: dict[tuple, Role] = {}
    starts: dict[tuple, int] = {}
    for wire in model.wires():
        keep = [n for n in wire.nodes() if n not in relaid and model.node(n).type != NodeType.H_BOX]
        if wire.key[0] == "data" or not keep:
            if keep:
                raise RuntimeError(f"walk layout: data wire {wire.key} keeps nodes the walk did not lay out: {keep[:5]}")
            continue
        plan_w[wire.key] = keep  # hub / tip wires keep their order; their H_BOXes go off-line
        roles[wire.key] = wire.role
        starts[wire.key] = wire.start_layer
    # pieces of a wire: (start layer, nodes, last spider); a rejoining segment is two,
    # its temporary part on its own wire and its home part on its home life's wire
    by_wire: dict[tuple, list[tuple]] = defaultdict(list)
    for i, key in wire_of_life.items():
        start = lo_of[lives[i][0]]
        if i in life_split:
            cut_at, r = life_split[i], seg_rec[i]
            by_wire[key].append((start, life_nodes[i][:cut_at], None))
            by_wire[wire_of_life[r["home_life"]]].append(
                (r["home_free"], life_nodes[i][cut_at:], lives[i][-1]))
        else:
            by_wire[key].append((start, life_nodes[i], lives[i][-1]))
    for i in seg_rec:
        if seg_rec[i]["temporary"]:
            # the temporary line's first node names its home wire (the IR's "home_line")
            model.set_vdata(life_nodes[i][0], TEMPORARY_HOME_KEY,
                            list(wire_of_life[seg_rec[i]["home_life"]]))
    for key, pieces in by_wire.items():
        pieces.sort(key=lambda piece: piece[0])
        seq = []
        if key[0] == "data":
            bnd = [x for x in model.inputs() if data_key_of_input[x] == key]
            seq.append(bnd[0])
            _p, hbox = in_partner[bnd[0]]
            if hbox is not None:
                seq.append(hbox)
        for _start, nodes, _last in pieces:
            seq += nodes
        if key[0] == "data":
            for ob in (x for x in model.outputs() if out_wire_key[x] == key):
                o, hbox = out_partner[ob]
                if hbox is not None and seq and o == pieces[-1][2]:
                    seq.append(hbox)
                seq.append(ob)
            roles[key] = Role.DATA
            starts[key] = 0
        else:
            roles[key] = Role.INFRA_TIP
            starts[key] = pieces[0][0]
        plan_w[key] = seq
    for bnd in model.inputs():  # data wires whose input feeds no life (bare identities)
        key = data_key_of_input[bnd]
        if key in plan_w:
            continue
        _p, hbox = in_partner[bnd]
        plan_w[key] = [bnd] + ([hbox] if hbox is not None else []) + [
            ob for ob in model.outputs() if out_wire_key[ob] == key
        ]
        roles[key] = Role.DATA
        starts[key] = 0
    for ob in model.outputs():
        key = out_wire_key[ob]
        if key not in plan_w:
            plan_w[key] = [ob]
            roles[key] = Role.DATA
            starts[key] = 0
    placed = {n for seq in plan_w.values() for n in seq}
    j = 0
    for n in model.node_ids():
        if n not in placed:
            if model.node(n).type != NodeType.H_BOX:
                raise RuntimeError(f"walk layout: node {n} ({model.node(n).type.name}) left unplaced")
            key = ("off", HBOX_KEY_BASE + j)
            j += 1
            plan_w[key] = [n]
            roles[key] = Role.OFF_LINE
            starts[key] = 0
    model.replace_wire_overlay(plan_w, roles, starts)
    for v, chain in copies.items():
        for idx, c in enumerate(chain):
            expected_layer[c] = lo_of[v] + idx
    for c, layer in expected_layer.items():
        if model.layer_of(c) != layer:
            raise RuntimeError(f"walk layout: copy {c} sits at layer {model.layer_of(c)}, not {layer}")
    stats["life_wires"] = sum(1 for key in by_wire if key[0] == "infra")
    stats["second_lives_on_data"] = len(second_life_on)
    stats["padded_lives"] = len(pad_from)
    stats["layers_planned"] = max(list(b.values()) + [0]) + 2
    stats["predicted_spine_hubs"] = sorted(hubs)
    if pauli_flow is not None:
        measured = _flow_scheduled_layers(
            flow_deps, life_sp, leaf_of, hub_of_tip, tip_offset, b, contact_layer
        )
        # A BINDING edge is one the final layering breaks: the dependant is measured at
        # or before the vertex it depends on.
        binding = [
            (v, u) for v, us in flow_deps if v in measured
            for u in us if u in measured and measured[u] <= measured[v]
        ]
        unmapped = sorted(flow_nodes - set(measured))
        # Same-life binding edges are forced by the walk's life move and need a life
        # cut; cross-life ones are the layering's and a delay fixes them.
        same_life = sum(
            1 for v, u in binding
            if life_of.get(v) is not None and life_of.get(v) == life_of.get(u)
        )
        # The EDGE SET, not just a count: the flow variants look identical in shape, so
        # only the edges tell them apart, and an external verifier can then check a
        # schedule without re-running gflow (the expensive part).
        #
        # `op_of` maps each endpoint to its `phase_<id>` op, named after the model
        # spider carrying the phase: the split-out leaf, the gadget tip, or the spider
        # itself when `split_out_phases` left its phase in place.  A Clifford source has
        # no phase op (it is measured when its patch is consumed), so None is a fact
        # about the schedule, not a failed lookup.
        op_of = {}
        for x in sorted(flow_nodes):
            if x in hub_of_tip:
                node = x
            elif x in leaf_of:
                node = leaf_of[x]
            elif x in life_sp and Fraction(model.node(x).phase) != 0:
                node = x  # unsplit phased spider: it IS its own phase op
            else:
                node = None
            op_of[str(x)] = None if node is None else f"phase_{node}"
        record = _fr.as_record(flow_deps)  # grouped by producer (``flow_record``)
        digest = _fr.digest(pauli_flow, pyzx_version(), variant_args(pauli_flow), record)
        stats["pauli_flow"] = {
            "variant": pauli_flow,
            "pyzx": pyzx_version(),
            "args": variant_args(pauli_flow),
            "digest": digest,
            _fr.DEPS_KEY: record,
            "deps_format": _fr.FORMAT,
            "op_of": op_of,
            "non_clifford": len(_fr.consumers(flow_deps)),
            "dependencies": _fr.pair_count(flow_deps),
            "binding_edges": len(binding),
            "binding_same_life": same_life,          # walker-forced; needs a life cut
            "binding_cross_life": len(binding) - same_life,  # layering-only; delay fixes it
            "unmapped_endpoints": unmapped,
            "enforced": flow_payload is not None,
            "holds": stats.get("flow_holds", 0),  # times a finish was held for the order
            "dropped_unschedulable": stats.get("flow_dropped_unschedulable", 0),
            "enforced_edges": _fr.pair_count(flow_payload["deps"]) if flow_payload else 0,
        }
    return stats


# ---------------------------------------------------------------------------
# the repairs the walk makes unnecessary
# ---------------------------------------------------------------------------
def assert_no_same_wire_fission_needed(model: ShelobZX) -> None:
    """Fail loud if a zero-phase spider reaches one other data wire twice (a same-wire
    double contact); the walk layout should never leave one."""
    for node in model.nodes():
        if not node.is_spider() or node.vdata.get("kind") in _REPEATED_CONTACT_PROTECTED_KINDS:
            continue
        if Fraction(node.phase) != 0 or node.role is Role.PHASE_HUB:
            continue
        repeated = _repeated_same_wire_contacts(model, node.id)
        if repeated:
            raise ValueError(
                f"walk layering: spider {node.id} reaches data wire(s) {sorted(repeated)} more than "
                f"once -- the walk layout left pass 2 (same-wire fission) work it was meant to make "
                f"unnecessary"
            )


def assert_no_same_wire_chords(model: ShelobZX) -> None:
    """Fail loud if the walk layout left any same-wire chord (``find_same_wire_chords``)."""
    chords = find_same_wire_chords(model)
    found = {shape: len(rows) for shape, rows in chords.items() if rows}
    if found:
        raise ValueError(
            f"walk layering: the walk layout left same-wire chords {found} (pass 3.5 work it was "
            f"meant to make unnecessary)"
        )


def assert_no_diagonals(model: ShelobZX) -> None:
    """Fail loud unless every cross-wire connection is vertical (``model_diagonal_edges``)."""
    diagonals = model_diagonal_edges(model)
    if diagonals:
        raise ValueError(
            f"walk layering: {len(diagonals)} cross-wire connection(s) are not vertical, e.g. "
            f"{diagonals[:3]} -- the walk layout left pass 4 (diagonal ancilla) work it was meant "
            f"to make unnecessary"
        )
