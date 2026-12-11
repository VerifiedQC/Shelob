"""The edited, pruned ZX model, saved beside the IR it was laid out from.

The layered IR names ZX vertices -- every line's ``nodes``, every leg's
``vertex``, every gadget's ``tip_vertex`` and ``spine_vertex``.  A schedule -> ZX
verification needs the graph those ids belong to (vertex ids, types, phases, edges,
register order), so it is written next to the IR as
``<ir-dir>/zx_model/<stem>.json``.  The
subdirectory keeps it out of any ``*.json`` listing of the IR directory, which
would otherwise read it as an IR.

The file holds the PRUNED model -- the one the IR's vertex ids index -- plus
exactly what pruning removed (``remove_zero_node_wires``' spider-free wires) and the
register order before it did.  :func:`pruned_graph` rebuilds the first,
:func:`unpruned_graph` the model the equivalence proofs actually covered; both
keep vertex ids, and both are exact (``assert_pyzx_equivalent`` against
``to_pyzx`` of the in-memory model).  ``proofs`` records which of those proofs
ran on the unpruned model -- a proof that failed raised before this is written.

Values are JSON except two tagged forms: ``{"$frac": "n/d"}`` for a
``Fraction`` (phases) and ``{"$tuple": [...]}`` for a tuple (wire keys).  Any
other non-JSON value fails loud rather than being stringified.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import pyzx as zx
from pyzx.graph.scalar import Scalar
from pyzx.utils import EdgeType, VertexType

from shelob.shelob_zx.graph import ShelobZX

MODEL_FORMAT = "shelob-zx-model"
MODEL_VERSION = 1
MODEL_DIR_NAME = "zx_model"

_TAGS = ("$frac", "$tuple")


def model_path_for(ir_path: Path) -> Path:
    """Where the model for the IR at ``ir_path`` lives."""
    return Path(ir_path).parent / MODEL_DIR_NAME / Path(ir_path).name


def _encode(value: object, where: str) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: non-finite float {value!r} has no exact JSON form")
        return value
    if isinstance(value, Fraction):
        return {"$frac": str(value)}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(v, where) for v in value]}
    if isinstance(value, list):
        return [_encode(v, where) for v in value]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"{where}: dict key {key!r} is not a string")
            if key in _TAGS:
                raise ValueError(f"{where}: dict key {key!r} collides with a value tag")
        return {key: _encode(v, where) for key, v in value.items()}
    raise ValueError(
        f"{where}: {type(value).__name__} value {value!r} has no exact JSON form in "
        f"{MODEL_FORMAT} v{MODEL_VERSION}"
    )


def _decode(value: object) -> object:
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if "$frac" in value:
            return Fraction(value["$frac"])
        if "$tuple" in value:
            return tuple(_decode(v) for v in value["$tuple"])
        return {key: _decode(v) for key, v in value.items()}
    return value


def _vertex_record(model: ShelobZX, node_id: int) -> list:
    node = model.node(node_id)
    qubit, row = model.placement(node_id)
    where = f"vertex {node_id}"
    return [
        node_id,
        int(node.type),
        _encode(node.phase, where),
        _encode(qubit, where),
        _encode(row, where),
        bool(node.ground),
        _encode(dict(node.vdata), where),
    ]


def encode_graph(model: ShelobZX) -> dict:
    """The ZX content ``to_pyzx(model)`` carries, as JSON-ready records."""
    return {
        "vertices": [_vertex_record(model, n) for n in model.node_ids()],
        "edges": [[u, v, int(kind)] for (u, v), kind in model.edge_items()],
        "inputs": list(model.inputs()),
        "outputs": list(model.outputs()),
        "grounds": sorted(model.grounds()),
        "scalar": model.scalar_blob(),
    }


def wire_snapshot(model: ShelobZX) -> dict:
    """Every wire's nodes, in order -- taken before pruning to name what it removed."""
    return {wire.key: wire.nodes() for wire in model.wires()}


def pruned_part(unpruned: dict, pruned: dict, wires_before: dict, model: ShelobZX) -> dict:
    """What pruning removed from ``unpruned`` to leave ``pruned`` (fail loud otherwise).

    Pruning only ever deletes: a surviving vertex whose record changed, an edge
    that appeared, or a register entry that moved out of order is not pruning,
    and the file could not rebuild the proven model from a deletion list.
    """
    before = {rec[0]: rec for rec in unpruned["vertices"]}
    after = {rec[0]: rec for rec in pruned["vertices"]}
    changed = sorted(v for v in after if v not in before or before[v] != after[v])
    if changed:
        raise ValueError(f"pruning changed or added vertices {changed[:10]}; it may only delete")
    edges_before = {(u, v): kind for u, v, kind in unpruned["edges"]}
    edges_after = {(u, v): kind for u, v, kind in pruned["edges"]}
    new_edges = sorted(e for e in edges_after if edges_before.get(e) != edges_after[e])
    if new_edges:
        raise ValueError(f"pruning changed or added edges {new_edges[:10]}; it may only delete")
    for key in ("inputs", "outputs", "grounds"):
        survivors = [v for v in unpruned[key] if v in after]
        if survivors != pruned[key]:
            raise ValueError(f"pruning reordered the {key}: {survivors} -> {pruned[key]}")
    if pruned["scalar"] != unpruned["scalar"]:
        raise ValueError("pruning changed the scalar; it may only delete")
    removed_wires = sorted(
        (key for key in wires_before if key not in {wire.key for wire in model.wires()}),
        key=repr,
    )
    return {
        "vertices": [before[v] for v in sorted(set(before) - set(after))],
        "edges": [[u, v, kind] for (u, v), kind in sorted(edges_before.items())
                  if (u, v) not in edges_after],
        "inputs": unpruned["inputs"],
        "outputs": unpruned["outputs"],
        "grounds": unpruned["grounds"],
        "wires": [
            {"wire": _encode(key, f"wire {key!r}"), "nodes": wires_before[key]}
            for key in removed_wires
        ],
    }


def write_model_file(
    path: Path,
    model: ShelobZX,
    *,
    unpruned: dict,
    wires_before: dict,
    ir_path: Path,
    ir_text: str,
    source: dict,
    proofs: dict,
) -> Path:
    """Write the pruned ``model`` (and what pruning removed) to ``path``."""
    graph = encode_graph(model)
    doc = {
        "format": MODEL_FORMAT,
        "version": MODEL_VERSION,
        "source": source,
        "ir": {
            "file": Path(ir_path).name,
            "sha1": hashlib.sha1(ir_text.encode("utf-8")).hexdigest(),
        },
        "pyzx_version": zx.__version__,
        "proofs": proofs,
        "graph": graph,
        "pruned": pruned_part(unpruned, graph, wires_before, model),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return path


def read_model_file(path: Path) -> dict:
    """Load and check a model file; the ``graph``/``pruned`` records stay encoded."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path}: not a {MODEL_FORMAT} file (format={doc.get('format')!r})")
    if doc.get("version") != MODEL_VERSION:
        raise ValueError(
            f"{path}: {MODEL_FORMAT} version {doc.get('version')!r}; this reader "
            f"knows version {MODEL_VERSION} only"
        )
    for key in ("source", "ir", "pyzx_version", "proofs", "graph", "pruned"):
        if key not in doc:
            raise ValueError(f"{path}: {MODEL_FORMAT} file is missing {key!r}")
    return doc


def ir_matches(doc: dict, ir_path: Path) -> bool:
    """Whether ``doc`` was written with the IR now at ``ir_path`` (by content)."""
    data = Path(ir_path).read_bytes()
    return doc["ir"]["sha1"] == hashlib.sha1(data).hexdigest()


def _build_graph(vertices, edges, inputs, outputs, grounds, scalar):
    graph = zx.Graph()
    for node_id, vtype, phase, qubit, row, ground, vdata in vertices:
        graph.add_vertex_indexed(node_id)
        graph.set_type(node_id, VertexType(vtype))
        graph.set_qubit(node_id, _decode(qubit))
        graph.set_row(node_id, _decode(row))
        graph.set_phase(node_id, _decode(phase))
        if ground:
            graph.set_ground(node_id, True)
        for key, value in _decode(vdata).items():
            graph.set_vdata(node_id, key, value)
    for u, v, kind in edges:
        graph.add_edge((u, v), EdgeType(kind))
    graph.set_inputs(tuple(inputs))
    graph.set_outputs(tuple(outputs))
    if set(graph.grounds()) != set(grounds):
        raise ValueError(
            f"ground flags {sorted(graph.grounds())} disagree with the recorded "
            f"grounds {sorted(grounds)}"
        )
    graph.scalar = Scalar.from_json(scalar)
    return graph


def pruned_graph(doc: dict):
    """The pruned model as a pyzx graph, vertex ids preserved -- what the IR indexes."""
    g = doc["graph"]
    return _build_graph(g["vertices"], g["edges"], g["inputs"], g["outputs"],
                        g["grounds"], g["scalar"])


def unpruned_graph(doc: dict):
    """The model the equivalence proofs covered: the pruned graph plus what pruning removed."""
    g, p = doc["graph"], doc["pruned"]
    return _build_graph(
        sorted(g["vertices"] + p["vertices"]),
        g["edges"] + p["edges"],
        p["inputs"],
        p["outputs"],
        p["grounds"],
        g["scalar"],
    )
