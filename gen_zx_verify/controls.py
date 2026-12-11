"""Controls that need files from outside this directory: is a translator's
dated diagram EQUIVALENT to a reference, and does the vendored engine agree
with pyzx?

    python3 controls.py tensor <schedule> --shelob   --ref <zx_model.json>
    python3 controls.py engine <schedule> --<translator>

``tensor`` builds the dated diagram through the named translator, contracts it
to a tensor with every measurement outcome at +1, and compares it with the
reference up to a scalar.  Equality says the translator drew the diagram the
schedule computes, which is what makes a flow extracted from it meaningful.
Inequality is a finding about the TRANSLATOR, printed with both shapes.  Small
circuits only: the tensor has 2^(inputs+outputs) entries and this is refused
above 2^14.

``engine`` runs the preparation with the vendored Shelob engine and again with
``SHELOB_GFLOW=pyzx`` and demands the same flow, bit for bit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyzx as zx
from pyzx.utils import EdgeType, VertexType

import flow_check
import translators
from dated_zx import DatedZX, parse_phase
from model import Refusal

MAX_TENSOR_QUBITS = 14
_TYPES = {0: VertexType.BOUNDARY, 1: VertexType.Z, 2: VertexType.X, 3: VertexType.H_BOX}


def load_zx_model(path: Path):
    """Shelob's saved ``zx_model/<stem>.json`` as a pyzx graph; ids kept in a map."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    g0 = d["graph"]
    g = zx.Graph()
    old2new = {}
    bnd = set(g0["inputs"]) | set(g0["outputs"])
    for rec in g0["vertices"]:
        vid, vtype, phase = int(rec[0]), int(rec[1]), rec[2]
        ty = VertexType.BOUNDARY if vid in bnd else _TYPES[vtype]
        old2new[vid] = g.add_vertex(ty, phase=parse_phase(phase), qubit=rec[3], row=rec[4])
    for s, t, et in g0["edges"]:
        g.add_edge((old2new[int(s)], old2new[int(t)]), EdgeType(int(et)))
    g.set_inputs(tuple(old2new[int(v)] for v in g0["inputs"]))
    g.set_outputs(tuple(old2new[int(v)] for v in g0["outputs"]))
    # pyzx cannot contract an edge that joins two boundaries (an untouched line);
    # put an identity spider on each such edge, which changes nothing
    bset = set(g.inputs()) | set(g.outputs())
    for e in list(g.edges()):
        a, b = g.edge_st(e)
        if a in bset and b in bset:
            et = g.edge_type(e)
            g.remove_edge(e)
            w = g.add_vertex(VertexType.Z, phase=Fraction(0))
            g.add_edge((a, w), EdgeType.SIMPLE)
            g.add_edge((w, b), et)
    bnd = [int(v) for v in g0["inputs"]] + [int(v) for v in g0["outputs"]]
    adjacent = {}
    for s, t, _et in g0["edges"]:
        s, t = int(s), int(t)
        if s in bnd: adjacent[s] = t
        if t in bnd: adjacent[t] = s
    return g, old2new, [int(v) for v in g0["inputs"]], [int(v) for v in g0["outputs"]], adjacent


def _relayer(g) -> None:
    """pyzx contracts a diagram in row order and needs inputs first, outputs
    last and every edge to run between distinct rows it has already opened;
    the schedule's own slots do not promise that.  Rows are rewritten as the
    distance from the inputs (a layering of the graph), outputs last."""
    from collections import deque
    dist = {v: 0 for v in g.inputs()}
    q = deque(g.inputs())
    while q:
        v = q.popleft()
        for n in g.neighbors(v):
            if n not in dist:
                dist[n] = dist[v] + 1
                q.append(n)
    far = max(dist.values(), default=0) + 1
    for v in g.vertices():
        g.set_row(v, dist.get(v, far))
    for v in g.outputs():
        g.set_row(v, far + 1)


def dated_graph_ordered(dz: DatedZX, in_refs=None, out_refs=None, ref_adjacent=None):
    """The dated diagram as a pyzx graph.  With ``in_refs``/``out_refs`` (the
    reference's boundary ids) the boundaries are ordered by matching ``ref``."""
    g, o2n, _ = dz.to_pyzx()
    _relayer(g)
    if in_refs is not None:
        # Shelob's lives name the first/last SPIDER on the line, not the boundary
        # vertex itself, so a boundary matches when its ref is the reference
        # boundary's unique neighbour (``ref_adjacent``), or the boundary id.
        by_ref = {dz.vertices[v].ref: v for v in dz.inputs + dz.outputs
                  if dz.vertices[v].ref is not None}
        def pick(r):
            if r in by_ref:
                return by_ref[r]
            if ref_adjacent and r in ref_adjacent and ref_adjacent[r] in by_ref:
                return by_ref[ref_adjacent[r]]
            raise SystemExit(f"boundary ref {r} not found among the dated diagram's "
                             f"boundaries (refs {sorted(by_ref)}); cannot order the tensor")
        g.set_inputs(tuple(o2n[pick(r)] for r in in_refs))
        g.set_outputs(tuple(o2n[pick(r)] for r in out_refs))
    return g


def _search_freedoms(g, dz: DatedZX, t_ref, freedoms):
    """What a schedule's diagram may legitimately differ from the circuit by,
    as a translator declares it: Hadamards on the boundaries (``boundary_h``),
    the sign of each magic injection (``injection_sign``), a Pauli frame on the
    outputs (``output_pauli``).  Searched cheapest first -- boundaries alone,
    then with signs, then with a Pauli frame, then everything -- and bounded
    (2^10 sign patterns).  Returns (description, tensor) of the first variant
    equal to the reference, or None."""
    import itertools
    from fractions import Fraction
    _, o2n, _ = dz.to_pyzx()
    ins, outs = list(g.inputs()), list(g.outputs())
    magic_all = [o2n[v] for v in sorted(dz.injections)][:10]
    stages = [("boundary_h",), ("boundary_h", "injection_sign"),
              ("boundary_h", "output_pauli"), ("boundary_h", "injection_sign", "output_pauli")]
    tried: set = set()
    for stage in stages:
        if any(f not in freedoms for f in stage):
            continue
        magic = magic_all if "injection_sign" in stage else []
        bnd = ins + outs if "boundary_h" in stage else []
        frames = (list(itertools.product(("I", "X", "Z", "Y"), repeat=len(outs)))
                  if "output_pauli" in stage else [("I",) * len(outs)])
        for signs in itertools.product((Fraction(1, 4), Fraction(7, 4)), repeat=len(magic)):
            for hbits in itertools.product((0, 1), repeat=len(bnd)):
                for fr in frames:
                    key = (signs, hbits, fr)
                    if key in tried:
                        continue
                    tried.add(key)
                    h = g.clone()
                    for v, sg in zip(magic, signs):
                        h.set_phase(v, sg)
                    for b, flag in zip(bnd, hbits):
                        if flag:
                            nb = next(iter(h.neighbors(b)))
                            e = h.edge(b, nb)
                            h.set_edge_type(e, EdgeType.HADAMARD if h.edge_type(e) == EdgeType.SIMPLE
                                            else EdgeType.SIMPLE)
                    for b, pz in zip(outs, fr):
                        if pz == "I":
                            continue
                        nb = next(iter(h.neighbors(b)))
                        e = h.edge(b, nb)
                        et = h.edge_type(e)
                        h.remove_edge(e)
                        w = h.add_vertex(VertexType.Z if pz in ("Z", "Y") else VertexType.X, phase=1)
                        if pz == "Y":
                            w2 = h.add_vertex(VertexType.X, phase=1)
                            h.add_edge((nb, w2), et)
                            h.add_edge((w2, w), EdgeType.SIMPLE)
                        else:
                            h.add_edge((nb, w), et)
                        h.add_edge((w, b), EdgeType.SIMPLE)
                    t = h.to_tensor(preserve_scalar=False)
                    if zx.compare_tensors(t, t_ref, preserve_scalar=False):
                        parts = []
                        if any(hbits):
                            parts.append("boundary H in " + "".join(map(str, hbits[:len(ins)]))
                                         + " out " + "".join(map(str, hbits[len(ins):])))
                        if magic:
                            parts.append("injection signs "
                                         + "".join("+" if sg == Fraction(1, 4) else "-" for sg in signs))
                        if any(f != "I" for f in fr):
                            parts.append("output Paulis " + "".join(fr))
                        return (" up to " + ", ".join(parts), t)
    return None


def tensor_control(dz: DatedZX, ref_path: Path, translator: str) -> int:
    mod = translators.get(translator)
    if hasattr(mod, "reference_graph"):
        ref = mod.reference_graph(Path(ref_path))
        g = dated_graph_ordered(dz)
    elif translator == "shelob" and Path(ref_path).suffix == ".json":
        ref, o2n, in_refs, out_refs, _adjacent = load_zx_model(ref_path)
        # the model's boundaries in logical-qubit order; the dated diagram's are
        # already in slot order (the translator sorts them)
        ref.set_inputs(tuple(o2n[v] for v in sorted(in_refs, key=lambda v: ref.qubit(o2n[v]))))
        ref.set_outputs(tuple(o2n[v] for v in sorted(out_refs, key=lambda v: ref.qubit(o2n[v]))))
        g = dated_graph_ordered(dz)
    else:
        ref = zx.Circuit.load(str(ref_path)).to_graph()
        g = dated_graph_ordered(dz)
    nq = len(g.inputs()) + len(g.outputs())
    if (len(g.inputs()), len(g.outputs())) != (len(ref.inputs()), len(ref.outputs())):
        print(f"SHAPE MISMATCH: dated diagram has {len(g.inputs())} in / {len(g.outputs())} "
              f"out, reference {len(ref.inputs())} in / {len(ref.outputs())} out")
        return 1
    if nq > MAX_TENSOR_QUBITS:
        print(f"refused: {nq} open legs means a 2^{nq} tensor")
        return 2
    t_ref = ref.to_tensor(preserve_scalar=False)
    t_dz = g.to_tensor(preserve_scalar=False)
    same = zx.compare_tensors(t_dz, t_ref, preserve_scalar=False)
    upto = ""
    freedoms = tuple(getattr(mod, "EQUIVALENCE_FREEDOMS", ()))
    if not same and freedoms and nq <= 10:
        hit = _search_freedoms(g, dz, t_ref, freedoms)
        if hit:
            same, upto, t_dz = True, hit[0], hit[1]
    # how far off, for the report: largest entry of the difference after aligning phases
    a, b = t_dz.reshape(-1), t_ref.reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        dist = "one tensor is ZERO"
    else:
        a, b = a / na, b / nb
        ph = np.vdot(b, a)
        ph = ph / abs(ph) if abs(ph) > 1e-12 else 1.0
        dist = f"max |diff| {np.max(np.abs(a - ph * b)):.3g} after normalising"
    print(f"{'EQUIVALENT' if same else 'NOT EQUIVALENT'}{upto}  {dz.stem}  via {translator}: "
          f"{len(dz.vertices)} vertices vs reference {ref.num_vertices()}; {dist}")
    return 0 if same else 1


def engine_control(dz: DatedZX) -> int:
    g, o2n, _ = dz.to_pyzx()
    inj = [o2n[v] for v in dz.injections]
    out = 0
    for focus in (True, False):
        flows = {}
        for mode in ("vendored", "pyzx"):
            if mode == "pyzx":
                os.environ["SHELOB_GFLOW"] = "pyzx"
            else:
                os.environ.pop("SHELOB_GFLOW", None)
            try:
                p = flow_check.prepare(g, focus=focus, injections=inj)
                flows[mode] = (p.tier, {int(k): int(v) for k, v in p.flow[0].items()},
                               {int(k): sorted(int(x) for x in v) for k, v in p.flow[1].items()})
            except flow_check.FlowError as exc:
                flows[mode] = ("refused", str(exc)[:80])
        os.environ.pop("SHELOB_GFLOW", None)
        same = flows["vendored"] == flows["pyzx"]
        print(f"{'SAME' if same else 'DIFFERENT'}  {'focused' if focus else 'non-focused'}: "
              f"vendored {flows['vendored'][0]} vs pyzx {flows['pyzx'][0]}")
        out |= 0 if same else 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("control", choices=["tensor", "engine"])
    ap.add_argument("path")
    for nm in translators.names():
        ap.add_argument(f"--{nm}", dest="translator", action="store_const", const=nm)
    ap.add_argument("--ref", default=None)
    a = ap.parse_args(argv)
    if not a.translator:
        ap.error("name a translator")
    if a.control == "tensor" and not a.ref:
        ap.error("--ref is required for the tensor control")
    try:
        dz = translators.translate_dated(Path(a.path), a.translator)
        if a.control == "tensor":
            return tensor_control(dz, Path(a.ref), a.translator)
        return engine_control(dz)
    except Refusal as exc:
        # no answer: neither EQUIVALENT (0) nor NOT EQUIVALENT (1)
        print(f"REFUSED  {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
