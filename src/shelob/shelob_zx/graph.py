"""Standalone ZX graph model for Shelob's edit passes.

This module is intentionally free of any ``pyzx`` import.  It holds the same
information a ``pyzx`` graph does (vertex type, phase, ground flag, arbitrary
``vdata`` metadata, edges with edge type, inputs/outputs, and the diagram
scalar) plus a first-class *wire* overlay:

* the **topology layer** is coordinate-free -- a :class:`Node` knows only its
  own ZX data (id, type, phase, ground, metadata);
* the **layout layer** owns position -- each node's imported ``(qubit, row)``
  is kept in the placement table for a lossless round-trip, and every node
  belongs to exactly one ordered :class:`Wire` (its "expected qubit wire");
* the **alias layer** is the wire's :attr:`Wire.role` and :attr:`Wire.alias`.

Depth is *derived* from a wire's order, never stored on a node, so inserting a
node is a local splice into one wire rather than a re-layout of the whole
diagram.  Order along a wire is maintained with spaced integer keys so an
insert between two nodes touches no one else's key; when a gap closes the wire
renumbers (a loud, well-defined event) instead of silently colliding.

The conversion to and from an actual ``pyzx`` graph lives in the separate
:mod:`shelob_zx.pyzx_bridge` module so this core never depends on ``pyzx``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Iterable, Iterator

# ``(qubit, row)`` exactly as read from pyzx -- kept raw for a lossless round-trip.
Coord = tuple[object, object]

# One wire per physical track.  ("data", q) for a chip qubit line q >= 0;
# ("off", raw_qubit) for an off-line / fractional track pending classification.
TrackKey = tuple[str, object]

# Spacing between order keys on a wire.  An insert bisects the gap; a closed gap
# triggers Wire._renumber().
_ORDER_GAP = 1 << 20

# vdata "kind" values whose nodes never count as a data-qubit contact.
_DIAGONAL_ANCILLA_KINDS = frozenset({"diagonal_ancilla", "diagonal_ancilla_noop"})


class NodeType(IntEnum):
    """ZX vertex type.  Values mirror ``pyzx.utils.VertexType`` exactly."""

    BOUNDARY = 0
    Z = 1
    X = 2
    H_BOX = 3
    W_INPUT = 4
    W_OUTPUT = 5
    Z_BOX = 6
    DUMMY = 99


class EdgeKind(IntEnum):
    """Edge type.  Values mirror ``pyzx.utils.EdgeType`` exactly."""

    SIMPLE = 1
    HADAMARD = 2
    W_IO = 3


class Role(Enum):
    """Semantic wire / node role.

    ``rebuild_wires`` assigns the coarse ``DATA`` / ``OFF_LINE`` from placement;
    the classifier (``shelob_zx.roles``) refines an off-line node to one of the
    phase/infra roles, and the phase-gadget spine pass tags the wires it mints.
    """

    DATA = "data"
    OFF_LINE = "off_line"
    PHASE_HUB = "phase_hub"
    PHASE_TIP = "phase_tip"
    INFRA_HUB = "infra_hub"
    INFRA_TIP = "infra_line"


_SPIDER_TYPES = frozenset({NodeType.Z, NodeType.X})


@dataclass
class Node:
    """Coordinate-free ZX vertex: its own semantic data only."""

    id: int
    type: NodeType
    phase: object = 0  # int or Fraction (units of pi), kept as pyzx stored it
    ground: bool = False
    vdata: dict[str, object] = field(default_factory=dict)
    # Semantic role, classified once on the fresh simplified graph at import and
    # then stored (the gadget/infra heuristic is only valid there).  Wire
    # derivation reads it; passes never re-classify.  ``None`` = unclassified.
    role: "Role | None" = None

    def is_spider(self) -> bool:
        return self.type in _SPIDER_TYPES

    def is_boundary(self) -> bool:
        return self.type == NodeType.BOUNDARY


class Wire:
    """An ordered sequence of nodes on one physical track (a qubit timeline).

    Order is the source of truth for depth; ``_key_of`` gives O(1) ``compare``
    and cheap inserts via spaced integer keys.  ``_order`` and ``_key_of`` always
    describe the same node set, with keys strictly increasing along ``_order``.
    """

    def __init__(self, key: TrackKey, role: Role, *, start_layer: int = 0) -> None:
        self.key = key
        self.role = role
        self.alias: int | None = None  # physical chip qubit, once resolved
        # Global layer at which this wire's first node sits. Data wires start at
        # 0; ancilla/spine wires created by diagonal splitting and phase-gadget
        # spine work "start late", so depth-on-wire is not the global layer --
        # global layer = start_layer + counted depth. Passes that mint such a
        # wire set this; it defaults to 0 for imported data wires.
        self.start_layer = start_layer
        self._order: list[int] = []
        self._key_of: dict[int, int] = {}
        # Counted-order cache: ``(counted nodes in wire order, counted depth of
        # EVERY node on the wire)``.  ``ShelobZX._counted_on`` fills it lazily
        # (only the model knows node types); the wire's sole duty is to DROP it
        # on every order mutation, so a stale depth cannot outlive an edit.
        # Without it every ``layer_of`` / ``counted_consecutive_on_wire`` walks
        # the wire from its head, which is quadratic in wire length.
        self._counted_cache: tuple[list[int], dict[int, int]] | None = None

    def __deepcopy__(self, memo: dict) -> "Wire":
        # The cache is derived state: a copy rebuilds it on first use instead of
        # paying to duplicate it.
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        for name, value in self.__dict__.items():
            if name == "_counted_cache":
                clone._counted_cache = None
            else:
                setattr(clone, name, copy.deepcopy(value, memo))
        return clone

    # --- reads ---
    def nodes(self) -> list[int]:
        """Node ids in wire order (front-to-back)."""
        return list(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, node: int) -> bool:
        return node in self._key_of

    def first(self) -> int | None:
        return self._order[0] if self._order else None

    def last(self) -> int | None:
        return self._order[-1] if self._order else None

    def rank(self, node: int) -> int:
        """Depth-on-wire: number of nodes ahead of ``node`` on this wire."""
        return self._position(node)

    def predecessor(self, node: int) -> int | None:
        i = self._position(node)
        return self._order[i - 1] if i > 0 else None

    def successor(self, node: int) -> int | None:
        i = self._position(node)
        return self._order[i + 1] if i + 1 < len(self._order) else None

    def compare(self, a: int, b: int) -> int:
        """``-1 / 0 / +1`` for ``a`` before / same / after ``b`` on this wire."""
        ka, kb = self._require_key(a), self._require_key(b)
        return (ka > kb) - (ka < kb)

    # --- mutations (keep _order and _key_of consistent) ---
    def append(self, node: int) -> None:
        self._reject_present(node)
        key = self._key_of[self._order[-1]] + _ORDER_GAP if self._order else 0
        self._order.append(node)
        self._key_of[node] = key
        self._counted_cache = None

    def insert_after(self, anchor: int, node: int) -> None:
        self._reject_present(node)
        i = self._position(anchor)
        lo, hi = self._bounds_after(i)
        if hi - lo <= 1:
            self._renumber()
            i = self._position(anchor)
            lo, hi = self._bounds_after(i)
        mid = (lo + hi) // 2
        if not lo < mid < hi:
            raise ValueError(
                f"wire {self.key!r}: order key exhausted inserting after {anchor}"
            )
        self._order.insert(i + 1, node)
        self._key_of[node] = mid
        self._counted_cache = None

    def insert_before(self, anchor: int, node: int) -> None:
        i = self._position(anchor)
        if i == 0:
            self._reject_present(node)
            self._order.insert(0, node)
            self._key_of[node] = self._key_of[anchor] - _ORDER_GAP
            self._counted_cache = None
            return
        self.insert_after(self._order[i - 1], node)

    def remove(self, node: int) -> None:
        i = self._position(node)
        self._order.pop(i)
        del self._key_of[node]
        self._counted_cache = None

    # --- internals ---
    def _bounds_after(self, i: int) -> tuple[int, int]:
        lo = self._key_of[self._order[i]]
        if i + 1 < len(self._order):
            return lo, self._key_of[self._order[i + 1]]
        return lo, lo + 2 * _ORDER_GAP

    def _renumber(self) -> None:
        for idx, node in enumerate(self._order):
            self._key_of[node] = idx * _ORDER_GAP

    def _position(self, node: int) -> int:
        try:
            return self._order.index(node)
        except ValueError:
            raise KeyError(f"node {node} is not on wire {self.key!r}") from None

    def _require_key(self, node: int) -> int:
        if node not in self._key_of:
            raise KeyError(f"node {node} is not on wire {self.key!r}")
        return self._key_of[node]

    def _reject_present(self, node: int) -> None:
        if node in self._key_of:
            raise ValueError(f"node {node} is already on wire {self.key!r}")


class ShelobZX:
    """A ZX diagram: topology + a wire/order overlay + lossless layout carriers."""

    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {}
        self._placement: dict[int, Coord] = {}
        self._edges: dict[tuple[int, int], EdgeKind] = {}
        self._adj: dict[int, set[int]] = {}
        self._wire_of: dict[int, TrackKey] = {}
        self._wires: dict[TrackKey, Wire] = {}
        self._inputs: tuple[int, ...] = ()
        self._outputs: tuple[int, ...] = ()
        self._grounds: frozenset[int] = frozenset()
        self._scalar_blob: str = ""
        self._next_id: int = 0

    def __deepcopy__(self, memo: dict) -> "ShelobZX":
        """A structural clone: same content as the generic deepcopy, built
        container-by-container instead of by per-object dispatch.

        Fission trials and ``rebuild_score`` copy the whole model per candidate,
        and the generic walk (one ``__reduce_ex__`` round-trip per node, per
        coordinate tuple, per adjacency set) was ~10 % of a run.  Node ids,
        types, phases, coordinates and edge kinds are immutable values and are
        shared; ``vdata`` and the wires are copied deeply.  The attribute set is
        checked against the source so a field added to the model without a
        line here fails here rather than aliasing silently.
        """
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        clone._nodes = {
            nid: replace(node, vdata=copy.deepcopy(node.vdata, memo))
            for nid, node in self._nodes.items()
        }
        clone._placement = dict(self._placement)
        clone._edges = dict(self._edges)
        clone._adj = {nid: set(adj) for nid, adj in self._adj.items()}
        clone._wire_of = dict(self._wire_of)
        clone._wires = {key: copy.deepcopy(wire, memo) for key, wire in self._wires.items()}
        clone._inputs = self._inputs
        clone._outputs = self._outputs
        clone._grounds = self._grounds
        clone._scalar_blob = self._scalar_blob
        clone._next_id = self._next_id
        missing = set(self.__dict__) ^ set(clone.__dict__)
        if missing:
            raise ValueError(f"ShelobZX.__deepcopy__ does not cover {sorted(missing)}")
        return clone

    # ------------------------------------------------------------------ reads
    def node_ids(self) -> list[int]:
        return sorted(self._nodes)

    def has_node(self, node_id: int) -> bool:
        """Whether ``node_id`` is a node of this model, in O(1).

        ``node_id in model.node_ids()`` answers the same question by SORTING every
        id first; inside a per-node loop that is O(n^2 log n).
        """
        return node_id in self._nodes

    def nodes(self) -> Iterator[Node]:
        for nid in sorted(self._nodes):
            yield self._nodes[nid]

    def node(self, node_id: int) -> Node:
        return self._nodes[node_id]

    def placement(self, node_id: int) -> Coord:
        return self._placement[node_id]

    def edge_items(self) -> Iterator[tuple[tuple[int, int], EdgeKind]]:
        for pair in sorted(self._edges):
            yield pair, self._edges[pair]

    def edge_kind(self, u: int, v: int) -> EdgeKind:
        return self._edges[_edge_key(u, v)]

    def neighbors(self, node_id: int) -> set[int]:
        return set(self._adj.get(node_id, ()))

    def cross_wire_neighbors(self, node_id: int) -> set[int]:
        """Neighbors that sit on a different wire than ``node_id``."""
        own = self._wire_of.get(node_id)
        return {n for n in self._adj.get(node_id, ()) if self._wire_of.get(n) != own}

    def cross_wire_spider_contacts(self, node_id: int) -> set[int]:
        """Spiders on other wires, reached directly or through H_BOX bridges."""
        own = self._wire_of.get(node_id)
        found: set[int] = set()
        seen = {node_id}
        stack = [node_id]
        while stack:
            current = stack.pop()
            for neighbor in self._adj.get(current, ()):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                node = self._nodes[neighbor]
                if node.type == NodeType.H_BOX:
                    stack.append(neighbor)
                elif node.is_spider() and self._wire_of.get(neighbor) != own:
                    found.add(neighbor)
        return found

    def data_qubit_of(self, node_id: int) -> int | None:
        """The data-qubit index of ``node_id``, or ``None`` if it is off-line.

        Diagonal-ancilla nodes are never data, and only a non-negative integer
        track counts.
        """
        if self._nodes[node_id].vdata.get("kind") in _DIAGONAL_ANCILLA_KINDS:
            return None
        kind, track = self._wire_of[node_id]
        return int(track) if kind == "data" else None

    def inputs(self) -> tuple[int, ...]:
        return self._inputs

    def outputs(self) -> tuple[int, ...]:
        return self._outputs

    def grounds(self) -> frozenset[int]:
        return self._grounds

    def scalar_blob(self) -> str:
        return self._scalar_blob

    # --- wire / alias overlay ---
    def wire_of(self, node_id: int) -> TrackKey:
        return self._wire_of[node_id]

    def wire(self, node_id: int) -> Wire:
        return self._wires[self._wire_of[node_id]]

    def wire_by_key(self, key: TrackKey) -> Wire:
        return self._wires[key]

    def wires(self) -> Iterator[Wire]:
        for key in sorted(self._wires, key=_track_sort_key):
            yield self._wires[key]

    def _counted_on(self, wire: Wire) -> tuple[list[int], dict[int, int]]:
        """``(counted nodes in wire order, counted depth of every node)`` for
        ``wire``, built once per wire state.

        The wire drops the cache on every order mutation (see ``Wire``), and a
        node's type is fixed at creation (there is no setter), so wire order is
        the only thing that could stale it.  ``assert_invariants`` re-derives
        and compares, so a missed invalidation fails loud rather than mis-layering.
        """
        cache = wire._counted_cache
        if cache is None:
            counted: list[int] = []
            depth: dict[int, int] = {}
            for n in wire._order:
                depth[n] = len(counted)
                if self._nodes[n].type != NodeType.H_BOX:
                    counted.append(n)
            cache = wire._counted_cache = (counted, depth)
        return cache

    def counted_depth_on_wire(self, node_id: int) -> int:
        """Non-H_BOX nodes strictly before ``node_id`` on its wire.

        H_BOX vertices are Hadamard markers, not operations, so they do not
        advance a layer.
        """
        wire = self._wires[self._wire_of[node_id]]
        return self._counted_on(wire)[1][node_id]

    def layer_of(self, node_id: int) -> int:
        """Provisional global layer of a node.

        ``start_layer`` of its wire plus its counted depth. This is the per-wire
        mapping only; cross-wire alignment of co-scheduled operations is the job
        of the layering algorithm that will read this model.
        """
        wire = self._wires[self._wire_of[node_id]]
        return wire.start_layer + self.counted_depth_on_wire(node_id)

    def counted_consecutive_on_wire(self, u: int, v: int) -> bool:
        """True when ``u`` and ``v`` are consecutive counted nodes on one wire,
        in the RELAXED sense: intervening degree-1 leaf chains hanging off the
        earlier endpoint are skipped.

        This is the single definition of "wire-adjacent" that patch persistence
        can realise, shared by the chord-rerouting pass and the IR
        edge-realization assertion (two copies WOULD drift):

        * strictly consecutive counted nodes are the qubit's own timeline -- the
          patch simply persists from one operation into the next;
        * a degree-1 spider between them whose only neighbour is the earlier
          endpoint (pass 1 splices exactly this shape: a phase leaf right after
          its parent) is benign, because the leaf FUSES into that endpoint --
          the patch carries the fused entity through the leaf's layer, so the
          ``u``--``v`` edge is still realised by persistence;
        * anything else in between (an operated node the edge would have to
          bypass) makes the pair a CHORD, unimplementable by persistence.

        ``u`` and ``v`` must be counted (non-H_BOX) nodes of one wire -- H_BOX
        markers advance no layer and are skipped, exactly as
        ``counted_depth_on_wire`` does.  Raises on nodes from different wires
        rather than answering a question that has no meaning.
        """
        if self._wire_of[u] != self._wire_of[v]:
            raise ValueError(f"nodes {u} and {v} are not on one wire")
        wire = self._wires[self._wire_of[u]]
        for n in (u, v):
            if self._nodes[n].type == NodeType.H_BOX:
                raise ValueError(
                    f"counted_consecutive_on_wire needs counted nodes; {n} is an H_BOX"
                )
        counted, depth = self._counted_on(wire)
        i, j = depth[u], depth[v]  # a counted node's depth IS its index in ``counted``
        if i == j:
            raise ValueError(f"counted_consecutive_on_wire needs two distinct nodes, got {u}")
        if i > j:
            i, j = j, i
        chain = {counted[i]}  # the earlier endpoint, then the leaves hanging off it
        for n in counted[i + 1 : j]:
            node = self._nodes[n]
            neighbors = self._adj.get(n, set())
            if node.is_spider() and len(neighbors) == 1 and next(iter(neighbors)) in chain:
                chain.add(n)
            else:
                return False
        return True

    def wire_spider_clusters(self, key: TrackKey) -> list[list[int]]:
        """Maximal runs of counted spiders joined by direct same-colour SIMPLE
        edges, in wire order -- what ZX spider fusion contracts to one spider.

        A wire's realised timeline is a sequence of these clusters: the patch
        holds one fused spider per cluster-run of layers.  A boundary edge is
        therefore faithful whenever it lands ANYWHERE in the wire's terminal
        cluster (the fused entity is one spider, so which member vertex carries
        the leg is immaterial), which is the judgement both the chord pass and
        the IR edge-realization assertion need.  Boundaries and H_BOX markers
        are not cluster members; a missing / Hadamard / cross-colour link
        between neighbours starts a new cluster.
        """
        wire = self._wires[key]
        clusters: list[list[int]] = []
        previous: int | None = None
        for n in wire.nodes():
            node = self._nodes[n]
            if not node.is_spider():
                continue
            joined = (
                previous is not None
                and n in self._adj.get(previous, set())
                and self._edges[_edge_key(previous, n)] == EdgeKind.SIMPLE
                and self._nodes[previous].type == node.type
            )
            if joined:
                clusters[-1].append(n)
            else:
                clusters.append([n])
            previous = n
        return clusters

    def wire_timeline_segments(self, key: TrackKey) -> list[list[int]]:
        """Maximal runs of spiders, in wire order, that are CONNECTED along the wire
        -- the patch lives a wire realises, one per run.

        A wire is a pyzx-coordinate grouping (``rebuild_wires``: data by ``qubit``
        track, ordered by ``row``), and ``full_reduce`` permutes coordinates, so
        one coordinate wire can hold spiders that share no edge at all (tof_3
        ``('data', 1)``: spider 22 is fed by input 4 through a cross-wire anchor and
        its state leaves through its cross legs; spider 27 is created later by
        merges from other wires and delivers output 81).  Patch persistence
        realises only a CONNECTED run: the qubit's own timeline.  Two consecutive
        runs with no edge between them are two different patch lives on one
        track -- the first ends with a terminal measurement, the second starts
        with a fresh initialisation (``layered.timeline_breaks``) -- and treating
        them as one persisting patch fabricates an identity the diagram does not
        contain.

        A spider joins the current segment when it has an edge of ANY kind to a
        member of that segment, directly or through one two-ended H_BOX bridge
        (an inline Hadamard is a gate on the timeline, not a break); a phase leaf
        hanging off an earlier member (pass 1's splice) therefore rides its parent's
        segment.  Fusion is NOT required: a same-wire Z--X link is the patch
        changing colour, which persistence realises, so this is a coarser
        partition than ``wire_spider_clusters`` (which cuts at every fusion
        boundary and answers a different question: where a boundary may land).
        Boundaries and H_BOX markers are not members.  A same-wire chord (an edge
        to a non-consecutive member) also joins -- the walk never emits a chord
        (``walk_layering.assert_no_same_wire_chords``), so by the IR "some member"
        IS the previous node or its leaf chain.
        """
        wire = self._wires[key]
        segments: list[list[int]] = []
        current: set[int] = set()
        for n in wire.nodes():
            if not self._nodes[n].is_spider():
                continue
            joined = False
            for neighbour in self._adj.get(n, ()):
                if neighbour in current:
                    joined = True
                    break
                if self._nodes[neighbour].type == NodeType.H_BOX and any(
                    far in current for far in self._adj.get(neighbour, ())
                ):
                    joined = True
                    break
            if joined:
                segments[-1].append(n)
            else:
                segments.append([n])
                current = set()
            current.add(n)
        return segments

    # ----------------------------------------------------------------- writes
    def ingest_node(
        self,
        node_id: int,
        node_type: NodeType,
        *,
        phase: object,
        ground: bool,
        vdata: dict[str, object],
        qubit: object,
        row: object,
    ) -> None:
        """Add a node with an externally chosen id (used by the pyzx bridge)."""
        if node_id in self._nodes:
            raise ValueError(f"duplicate node id {node_id}")
        self._nodes[node_id] = Node(
            id=node_id,
            type=node_type,
            phase=phase,
            ground=ground,
            vdata=dict(vdata),
        )
        self._placement[node_id] = (qubit, row)
        self._adj.setdefault(node_id, set())
        self._next_id = max(self._next_id, node_id + 1)

    def ingest_edge(self, u: int, v: int, kind: EdgeKind) -> None:
        if u not in self._nodes or v not in self._nodes:
            raise ValueError(f"edge ({u}, {v}) references an unknown node")
        key = _edge_key(u, v)
        if key in self._edges:
            raise ValueError(f"duplicate edge {key}")
        self._edges[key] = kind
        self._adj[u].add(v)
        self._adj[v].add(u)

    def add_node(
        self,
        node_type: NodeType,
        *,
        phase: object = 0,
        vdata: dict[str, object] | None = None,
        qubit: object,
        row: object,
        wire: TrackKey | None = None,
        after: int | None = None,
        before: int | None = None,
    ) -> int:
        """Mint a fresh node id and place it, optionally splicing into a wire."""
        node_id = self._next_id
        self.ingest_node(
            node_id,
            node_type,
            phase=phase,
            ground=False,
            vdata=vdata or {},
            qubit=qubit,
            row=row,
        )
        if wire is not None or after is not None or before is not None:
            self.assign_to_wire(node_id, wire=wire, after=after, before=before)
        return node_id

    def add_edge(self, u: int, v: int, kind: EdgeKind = EdgeKind.SIMPLE) -> None:
        self.ingest_edge(u, v, kind)

    def remove_edge(self, u: int, v: int) -> None:
        key = _edge_key(u, v)
        del self._edges[key]
        self._adj[u].discard(v)
        self._adj[v].discard(u)

    def assign_to_wire(
        self,
        node_id: int,
        *,
        wire: TrackKey | None = None,
        after: int | None = None,
        before: int | None = None,
    ) -> None:
        """Place ``node_id`` on a wire, keeping ``_wire_of`` and the wire in sync."""
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id}")
        if (after is not None) and (before is not None):
            raise ValueError("pass at most one of after/before")
        anchor = after if after is not None else before
        if wire is None:
            if anchor is None:
                raise ValueError("assign_to_wire needs a wire key or an anchor node")
            wire = self._wire_of[anchor]
        elif anchor is not None and self._wire_of[anchor] != wire:
            raise ValueError("anchor node is not on the requested wire")
        target = self._wires[wire]
        old = self._wire_of.get(node_id)
        if old is not None:
            self._wires[old].remove(node_id)
            if old != wire and len(self._wires[old]) == 0:
                del self._wires[old]  # a moved node can leave its old wire empty
        if after is not None:
            target.insert_after(after, node_id)
        elif before is not None:
            target.insert_before(before, node_id)
        else:
            target.append(node_id)
        self._wire_of[node_id] = wire

    def remove_node(self, node_id: int) -> None:
        """Delete ``node_id`` and every trace of it, keeping the model valid.

        Drops its edges, its placement, its wire slot (and the wire itself once
        empty), and its membership of inputs/outputs/grounds -- so ``validate``
        still passes afterwards.  Removing a node is destructive to the diagram's
        SEMANTICS; only a pass that knows what it is discarding may call it.
        """
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id}")
        for other in list(self._adj.get(node_id, ())):
            self.remove_edge(node_id, other)
        self._adj.pop(node_id, None)
        wire_key = self._wire_of.pop(node_id, None)
        if wire_key is not None:
            wire = self._wires[wire_key]
            wire.remove(node_id)
            if len(wire) == 0:
                del self._wires[wire_key]
        self._placement.pop(node_id, None)
        self._inputs = tuple(n for n in self._inputs if n != node_id)
        self._outputs = tuple(n for n in self._outputs if n != node_id)
        self._grounds = frozenset(n for n in self._grounds if n != node_id)
        del self._nodes[node_id]

    def remove_wire(self, key: TrackKey) -> list[int]:
        """Delete a whole wire and every node on it; returns the removed ids."""
        if key not in self._wires:
            raise ValueError(f"unknown wire {key!r}")
        removed = list(self._wires[key].nodes())
        for node_id in removed:
            self.remove_node(node_id)
        self._wires.pop(key, None)  # already gone once the last node left
        return removed

    def new_wire(self, key: TrackKey, role: Role, *, start_layer: int = 0) -> Wire:
        if key in self._wires:
            raise ValueError(f"wire {key!r} already exists")
        wire = Wire(key, role, start_layer=start_layer)
        self._wires[key] = wire
        return wire

    def replace_wire_overlay(
        self,
        plan: dict[TrackKey, list[int]],
        roles: dict[TrackKey, Role],
        starts: dict[TrackKey, int],
    ) -> None:
        """Replace the WHOLE wire overlay by ``plan`` = ``{key: node ids in wire order}``.

        ``--layering walk`` (``shelob_zx.walk_layering``) lays every node out anew --
        each spider on the life of the patch that holds it -- which the splicing API
        (``assign_to_wire``) cannot express.  Every planned key needs a role and a
        start layer, no wire may be planned empty, no node may be planned twice, and
        the result must pass ``assert_invariants`` (every node on exactly one wire):
        fail loud, never repair.
        """
        wires: dict[TrackKey, Wire] = {}
        wire_of: dict[int, TrackKey] = {}
        for key, nodes in plan.items():
            if not nodes:
                raise ValueError(f"replace_wire_overlay: wire {key!r} is planned empty")
            if key not in roles or key not in starts:
                raise ValueError(f"replace_wire_overlay: wire {key!r} has no role or start layer")
            wire = Wire(key, roles[key], start_layer=int(starts[key]))
            for node_id in nodes:
                if node_id not in self._nodes:
                    raise ValueError(f"replace_wire_overlay: unknown node {node_id} on wire {key!r}")
                if node_id in wire_of:
                    raise ValueError(
                        f"replace_wire_overlay: node {node_id} planned on {wire_of[node_id]!r} and {key!r}"
                    )
                wire.append(node_id)
                wire_of[node_id] = key
            wires[key] = wire
        self._wires = wires
        self._wire_of = wire_of
        self.assert_invariants()

    def set_inputs(self, inputs: Iterable[int]) -> None:
        self._inputs = tuple(inputs)

    def set_outputs(self, outputs: Iterable[int]) -> None:
        self._outputs = tuple(outputs)

    def set_grounds(self, grounds: Iterable[int]) -> None:
        self._grounds = frozenset(grounds)

    def set_scalar_blob(self, blob: str) -> None:
        self._scalar_blob = blob

    def set_phase(self, node_id: int, phase: object) -> None:
        self._nodes[node_id].phase = phase

    def set_placement(self, node_id: int, coord: Coord) -> None:
        """Move a node's ``(qubit, row)`` layout coordinate."""
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id}")
        self._placement[node_id] = coord

    def set_vdata(self, node_id: int, key: str, value: object) -> None:
        self._nodes[node_id].vdata[key] = value

    # ------------------------------------------------------------------ wires
    def rebuild_wires(self) -> None:
        """(Re)derive the wire overlay: one wire per data track, and one per infra
        connected component.

        Data nodes group by qubit track (as ``pyzx`` lays them out).  Infra nodes
        (stored role INFRA_HUB/INFRA_TIP, or diagonal-ancilla kind) group by
        *same-wire connected component*, so each becomes a first-class wire that
        behaves like a data wire -- mirroring ``off_line_chains.analyze_infra_chip_groups``.
        Everything else (gadget spine/tip, H_BOX bridges, unclassified) stays a
        coarse per-track wire.  The physical chip alias is assigned later, at the
        routing boundary.
        """
        self._wires = {}
        self._wire_of = {}
        infra_key = self._infra_component_keys()
        node_key = {
            nid: (infra_key.get(nid) or self._track_key(nid)) for nid in self._nodes
        }
        ordered = sorted(
            self._nodes,
            key=lambda nid: (
                _wire_key_sort(node_key[nid]),
                _num(self._placement[nid][1]),
                nid,
            ),
        )
        for nid in ordered:
            key = node_key[nid]
            if key not in self._wires:
                self._wires[key] = Wire(key, self._wire_role_for(key, nid))
            self._wires[key].append(nid)
            self._wire_of[nid] = key
        # Infra wires are internal -- no input boundary at layer 0 -- so they
        # start late, at the layer where their FIRST node connects (see
        # _infra_wire_start_layer).  Data wires keep start_layer 0.
        memo: dict[TrackKey, int] = {}
        for wire in self._wires.values():
            if wire.role in (Role.INFRA_HUB, Role.INFRA_TIP):
                start = self._infra_wire_start_layer(wire, memo, frozenset())
                wire.start_layer = start if start is not None else 0

    def _infra_wire_start_layer(
        self, wire: Wire, memo: dict[TrackKey, int], stack: frozenset
    ) -> int | None:
        """Layer where an infra wire's FIRST node connects (or ``None`` if it
        anchors on nothing resolvable -- a dependency cycle with no data floor).

        Its earliest data-wire contact if it has one; otherwise the layer of the
        infra node it connects to (that infra wire's own start plus that node's
        depth), followed recursively to a data anchor -- the same way a spine's
        first hub sits at its first contact's layer.  This keeps a persistent
        wire's opening connection vertical, removing the diagonal a layer-0 start
        would force.  A contact that only reaches us back (a cycle) returns
        ``None`` and is excluded, so a dependent never drags its anchor to 0.
        """
        if wire.key in memo:
            return memo[wire.key]
        if wire.key in stack:  # this wire is being computed upstream -- exclude
            return None
        stack = stack | {wire.key}
        contacts = self.cross_wire_spider_contacts(wire.nodes()[0])
        data_layers = [
            self.counted_depth_on_wire(c)
            for c in contacts
            if self._wires[self._wire_of[c]].role is Role.DATA
        ]
        if data_layers:
            result: int | None = min(data_layers)
        else:
            infra_layers: list[int] = []
            for c in contacts:
                contact_wire = self._wires[self._wire_of[c]]
                if contact_wire.role in (Role.INFRA_HUB, Role.INFRA_TIP):
                    sub = self._infra_wire_start_layer(contact_wire, memo, stack)
                    if sub is not None:
                        infra_layers.append(sub + self.counted_depth_on_wire(c))
            result = min(infra_layers) if infra_layers else None
        if result is not None:  # never memoize an unresolved (cycle) result
            memo[wire.key] = result
        return result

    def _wire_role_for(self, key: TrackKey, first_node: int) -> Role:
        kind = key[0]
        if kind == "data":
            return Role.DATA
        if kind == "infra":
            role = self._nodes[first_node].role
            return role if role in (Role.INFRA_HUB, Role.INFRA_TIP) else Role.INFRA_TIP
        return Role.OFF_LINE

    def _infra_component_keys(self) -> dict[int, TrackKey]:
        """``node -> ("infra", component id)`` for infra nodes, else absent.

        Two infra nodes join a component if they are along-wire neighbours (edge on
        the same track) or share a ``diagonal_ancilla_id`` -- exactly the linkage
        ``analyze_infra_chip_groups`` uses.  Component id is the min node id (stable).
        """
        infra = {
            nid
            for nid, node in self._nodes.items()
            if node.role in (Role.INFRA_HUB, Role.INFRA_TIP)
            or node.vdata.get("kind") in _DIAGONAL_ANCILLA_KINDS
        }
        if not infra:
            return {}
        parent = {v: v for v in infra}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        by_diagonal: dict[object, list[int]] = {}
        for v in infra:
            diag = self._nodes[v].vdata.get("diagonal_ancilla_id")
            if diag is not None:
                by_diagonal.setdefault(diag, []).append(v)
        for members in by_diagonal.values():
            for other in members[1:]:
                union(members[0], other)

        for v in infra:
            if self._nodes[v].vdata.get("diagonal_ancilla_id") is not None:
                continue
            track = round(_num(self._placement[v][0]), 6)
            for neighbor in self._adj.get(v, ()):
                if (
                    neighbor in infra
                    and self._nodes[neighbor].vdata.get("diagonal_ancilla_id") is None
                    and round(_num(self._placement[neighbor][0]), 6) == track
                ):
                    union(v, neighbor)

        components: dict[int, list[int]] = {}
        for v in infra:
            components.setdefault(find(v), []).append(v)
        keys: dict[int, TrackKey] = {}
        for members in components.values():
            component_id = min(members)
            for member in members:
                keys[member] = ("infra", component_id)
        return keys

    def _track_key(self, node_id: int) -> TrackKey:
        qubit, _row = self._placement[node_id]
        q = _num(qubit)
        rounded = round(q)
        if q >= 0 and abs(q - rounded) <= 1e-9:
            return ("data", int(rounded))
        return ("off", q)

    # ------------------------------------------------------------- invariants
    def assert_invariants(self) -> None:
        """Raise on any structural inconsistency (fail loud, never repair)."""
        for nid in self._nodes:
            if nid not in self._placement:
                raise ValueError(f"node {nid} has no placement")
            key = self._wire_of.get(nid)
            if key is None:
                raise ValueError(f"node {nid} is on no wire")
            if key not in self._wires or nid not in self._wires[key]:
                raise ValueError(f"node {nid} wire membership is inconsistent")
        placed = {nid for wire in self._wires.values() for nid in wire.nodes()}
        stray = placed - set(self._nodes)
        if stray:
            raise ValueError(f"wires reference unknown nodes: {sorted(stray)}")
        if len(placed) != len(self._nodes):
            raise ValueError("a node appears on zero or multiple wires")
        for wire in self._wires.values():
            if set(wire._order) != set(wire._key_of):
                raise ValueError(f"wire {wire.key!r} order/key sets disagree")
            keys = [wire._key_of[n] for n in wire._order]
            if any(a >= b for a, b in zip(keys, keys[1:])):
                raise ValueError(f"wire {wire.key!r} keys are not strictly increasing")
            if wire._counted_cache is not None:
                cached = wire._counted_cache
                wire._counted_cache = None
                if self._counted_on(wire) != cached:
                    raise ValueError(f"wire {wire.key!r} counted-order cache is stale")
        for (u, v) in self._edges:
            if u not in self._nodes or v not in self._nodes:
                raise ValueError(f"edge ({u}, {v}) references an unknown node")
        for group, label in ((self._inputs, "input"), (self._outputs, "output")):
            for nid in group:
                if nid not in self._nodes:
                    raise ValueError(f"{label} {nid} is not a node")
        for nid in self._grounds:
            if nid not in self._nodes:
                raise ValueError(f"ground {nid} is not a node")

    # ------------------------------------------------------------- comparison
    def canonical(self) -> dict[str, object]:
        """Order-independent snapshot for equality checks across a round-trip."""
        return {
            "nodes": [
                (
                    node.id,
                    int(node.type),
                    str(node.phase),
                    bool(node.ground),
                    tuple(sorted((k, repr(val)) for k, val in node.vdata.items())),
                    _num(self._placement[node.id][0]),
                    _num(self._placement[node.id][1]),
                )
                for node in self.nodes()
            ],
            "edges": [(pair, int(kind)) for pair, kind in self.edge_items()],
            "inputs": self._inputs,
            "outputs": self._outputs,
            "grounds": tuple(sorted(self._grounds)),
            "scalar": self._scalar_blob,
        }


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u <= v else (v, u)


def _num(value: object) -> float:
    """Numeric view of a raw coordinate for grouping/sorting only."""
    return float(value)  # type: ignore[arg-type]


def _track_sort_key(key: TrackKey) -> tuple[int, float]:
    # data wires first (by qubit index), then off-line wires (by raw track).
    kind, track = key
    return (0, float(track)) if kind == "data" else (1, float(track))


def _wire_key_sort(key: TrackKey) -> tuple[int, float]:
    """Deterministic ordering over data / infra / off-line wire keys."""
    kind, value = key
    rank = {"data": 0, "infra": 1, "off": 2}.get(kind, 3)
    return (rank, float(value))
