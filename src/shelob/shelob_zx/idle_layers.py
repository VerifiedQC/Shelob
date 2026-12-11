"""``--drop-idle-layers``: delete the layers the walk left with nothing to do.

The walk layering (``walk_layering``) gives every spider on a patch life its own
layer.  That includes the phase-0 degree-2 spiders pyzx's ``to_graph_like`` inserts
so that no spider touches both an input and an output (two per plain boundary edge,
so their Hadamards cancel), and the idle copies the walk mints while a spider waits
for its partners.  A layer whose every node is such an identity does nothing on the
chip, yet the router spends a timestep on it: ``cx q0,q1; cx q0,q2; t q2`` routes in
6 slices, 2 of them idle.

This pass runs after the walk passes.  It finds every layer whose every counted node
is an identity -- a Z or X spider of phase 0, not grounded, with exactly two
neighbours, and those its own wire predecessor and successor -- and deletes those
nodes, joining each node's two neighbours by one edge.  That is the ``id_simp`` rule
applied once per node, so the diagram is unchanged (the pipeline's equivalence proof
runs on the result).  Every wire spanning an idle layer loses one counted node and a
wire starting after it starts one layer earlier, so every cross-wire edge stays
vertical and ``layer_of`` stays consistent; ``assert_no_diagonals`` and
``assert_no_same_wire_chords`` re-check that.  A boundary, a phased spider, a spider
with a cross-wire edge, the first or last node of a wire and a node beside a timeline
break are never identities under this rule, so a layer holding one is kept.

The IR's ``layering.pauli_flow.deps`` names producers by model vertex; a removed
identity produces no outcome (nothing is measured on a wire), so its dependencies are
dropped from the block and the digest is recomputed over what remains.  A removed
vertex can never be a consumer (consumers carry a phase).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from shelob.shelob_zx.graph import EdgeKind, NodeType, ShelobZX
from shelob.shelob_zx import flow_record as _fr
from shelob.shelob_zx.pauli_flow import pyzx_version, variant_args
from shelob.shelob_zx.walk_layering import assert_no_diagonals, assert_no_same_wire_chords


def _is_identity(model: ShelobZX, node_id: int) -> bool:
    """A phase-0 spider whose only neighbours are its wire predecessor and successor."""
    node = model.node(node_id)
    if not node.is_spider() or node.ground or Fraction(node.phase) != 0:
        return False
    wire = model.wire(node_id)
    pred, succ = wire.predecessor(node_id), wire.successor(node_id)
    if pred is None or succ is None:
        return False
    if model.neighbors(node_id) != {pred, succ}:
        return False
    # between two H_BOX markers the removal would leave them adjacent; keep it
    if model.node(pred).type == NodeType.H_BOX and model.node(succ).type == NodeType.H_BOX:
        return False
    return True


def find_idle_layers(model: ShelobZX) -> dict[int, list[int]]:
    """``{layer: [its nodes]}`` for every layer whose every counted node is an identity."""
    by_layer: dict[int, list[int]] = {}
    for wire in model.wires():
        for n in wire.nodes():
            if model.node(n).type == NodeType.H_BOX:
                continue
            by_layer.setdefault(model.layer_of(n), []).append(n)
    return {
        layer: sorted(nodes)
        for layer, nodes in sorted(by_layer.items())
        if all(_is_identity(model, n) for n in nodes)
    }


def drop_idle_layers(model: ShelobZX, stats: dict | None = None) -> dict:
    """Delete every idle layer of ``model`` in place; returns the pass's record.

    ``stats`` is the walk layering's statistics dict (``apply_walk_passes``); its
    ``layers_planned`` and ``pauli_flow`` block are updated to the edited model.
    """
    idle = find_idle_layers(model)
    removed: list[int] = []
    kinds: Counter = Counter()
    for layer, nodes in idle.items():
        for n in nodes:
            wire = model.wire(n)
            pred, succ = wire.predecessor(n), wire.successor(n)
            if pred is None or succ is None or model.neighbors(n) != {pred, succ}:
                raise RuntimeError(f"drop idle layers: node {n} stopped being an identity mid-pass")
            if succ in model.neighbors(pred):
                raise RuntimeError(
                    f"drop idle layers: {pred} and {succ} are already joined; removing {n} "
                    f"would leave a parallel edge"
                )
            had = sum(model.edge_kind(n, x) == EdgeKind.HADAMARD for x in (pred, succ))
            kinds[str(model.node(n).vdata.get("kind"))] += 1
            model.remove_node(n)
            model.add_edge(pred, succ, EdgeKind.HADAMARD if had == 1 else EdgeKind.SIMPLE)
            removed.append(n)
    # a wire that starts after an idle layer starts earlier by the layers dropped below it
    idle_layers = sorted(idle)
    for wire in model.wires():
        below = sum(1 for layer in idle_layers if layer < wire.start_layer)
        if below:
            wire.start_layer -= below
    model.assert_invariants()
    assert_no_diagonals(model)
    assert_no_same_wire_chords(model)
    if find_idle_layers(model):
        raise RuntimeError("drop idle layers: an idle layer survived the pass")
    record = {
        "layers": idle_layers,  # model layers, before renumbering
        "removed_nodes": len(removed),
        "removed_by_kind": dict(sorted(kinds.items())),
        "dropped_flow_deps": 0,
    }
    if stats is not None:
        stats["layers_planned"] = stats.get("layers_planned", 0) - len(idle_layers)
        flow = stats.get("pauli_flow")
        if isinstance(flow, dict):
            gone = set(removed)
            if not gone & {int(k) for k in flow["op_of"]}:
                # ``op_of`` is keyed by every flow endpoint, so no pair touches a removed
                # node: the pairs, their counts and the digest stand as they are (the
                # filter and the re-hash below are seconds on a 10^7-pair order)
                record["dropped_flow_deps"] = 0
                flow["identity_producers_dropped"] = 0
                return record
            groups = [(v, list(us)) for v, us in _fr.sources(flow)]
            if any(int(u) in gone for _v, us in groups for u in us):
                raise RuntimeError("drop idle layers: a removed identity is a flow consumer")
            kept = [[v, us] for v, us in groups if int(v) not in gone]
            record["dropped_flow_deps"] = _fr.pair_count(groups) - _fr.pair_count(kept)
            flow.pop(_fr.LEGACY_KEY, None)
            flow[_fr.DEPS_KEY] = kept
            flow["deps_format"] = _fr.FORMAT
            flow["op_of"] = {k: v for k, v in flow["op_of"].items() if int(k) not in gone}
            flow["dependencies"] = _fr.pair_count(kept)
            flow["non_clifford"] = len(_fr.consumers(kept))
            flow["identity_producers_dropped"] = record["dropped_flow_deps"]
            flow["digest"] = _fr.digest(flow["variant"], pyzx_version(),
                                        variant_args(flow["variant"]), kept)
    return record
