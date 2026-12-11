"""Controls that need nothing outside gen_zx_verify/.  ``python3 tests/selftest.py``

Toys are built from small circuits through pyzx (a circuit diagram is a ZX
diagram; every vertex is dated by the row pyzx gives it, or by the flow layer
the engine finds).  Each control pins one thing the verifier must do:

  dates are read     the same diagram, dated by flow layers, RESPECTS; with
                     every date collapsed into one slot it VIOLATES under the
                     strict rule and is RESPECTS-same-slot under the default;
                     with every date reversed it VIOLATES under both; with every
                     date scaled the verdict and counts do not change
  nothing to check   a Clifford circuit is NO-INJECTIONS
  refusals           a B vertex that is not a boundary; an unknown edge kind
  adjacent rotations two rotations in a row on one wire stay two injections
  wires              two CNOTs that cancel fuse to a phase-free two-legged spider and
                     still have outcomes: a T injected before the second one finishes
                     VIOLATES; a spider DRAWN as a wire has no outcome at any date
  the exact question ``exact=True`` / ``--exact`` asks whether ANY Pauli flow fits the
                     dates: NO-FLOW where the cancelling CNOTs break the order and
                     where every date is collapsed under the strict rule, FLOW-EXISTS
                     where the extracted flow is respected and where only a pi shift
                     is late, NOT-ANSWERED when a date is missing; the same answer
                     with and without the extracted flow as a hint; the verdict and
                     the exit code never move
  file form          a diagram survives a JSON round trip with the same verdict
  engine             the vendored fast_gflow is byte-identical to the hash it
                     was copied under (and to the repo's file when present),
                     and agrees with pyzx's gflow on every toy, bit for bit
  pictures           original/ always, failed/ only when a dependency breaks
  translators        a hand-made Shelob standard schedule in which a far merge
                     (the second section of a spider committed one slice
                     earlier) shares a qubit and a slice with a LATER spider's
                     hub merge puts the far leg first on the wire, whether or
                     not the later hub continues into the next slice, equals
                     the diagram drawn by hand, and differs from the one with
                     the two swapped; a line with two lives owes its Hadamard
                     at its output, not at a readout
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pyzx as zx

# gen_zx_verify is a plain directory of modules, not an installed package, so
# its root has to be importable from tests/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import flow as ENGINE  # noqa: E402
import flow_check as FC  # noqa: E402
import order_flow  # noqa: E402
import verify as VERIFY  # noqa: E402
from dated_zx import DatedZX, DatedZXError  # noqa: E402

# Shelob's own engine: gen_zx_verify inside the Shelob repo (``<repo>/src``), or in a
# folder beside a ``Shelob`` checkout
_SHELOB_ENGINE_REL = Path("src") / "shelob" / "flow" / "fast_gflow.py"
SHELOB_ENGINE = next(
    (p for p in (ROOT.parent / _SHELOB_ENGINE_REL, ROOT.parent / "Shelob" / _SHELOB_ENGINE_REL)
     if p.is_file()),
    ROOT.parent / _SHELOB_ENGINE_REL,
)

LADDER = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
t q[0];
cx q[0],q[1];
cx q[1],q[2];
cx q[2],q[3];
cx q[3],q[4];
t q[4];
"""
TOY3 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0];
t q[0];
cx q[0],q[1];
cx q[1],q[2];
t q[2];
h q[2];
"""
CLIFFORD = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0];
cx q[0],q[1];
cx q[1],q[2];
s q[2];
"""
TWO_T = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
t q[0];
t q[0];
"""

_COLOUR = {zx.VertexType.Z: "Z", zx.VertexType.X: "X"}
failures: list[str] = []


def check(cond: bool, what: str) -> None:
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        failures.append(what)


def from_circuit(qasm: str, stem: str) -> DatedZX:
    """pyzx's circuit diagram, every vertex dated by its row."""
    g = zx.Circuit.from_qasm(qasm).to_graph()
    dz = DatedZX(stem, "selftest", int(max(g.row(v) for v in g.vertices())) + 1)
    bnd = set(g.inputs()) | set(g.outputs())
    for v in sorted(g.vertices()):
        if v in bnd:
            dz.add("B", Fraction(0), int(g.row(v)), int(g.qubit(v)), "boundary",
                   f"{'in' if v in g.inputs() else 'out'} q{int(g.qubit(v))}", vid=int(v))
        else:
            dz.add(_COLOUR[g.type(v)], Fraction(g.phase(v)), int(g.row(v)), int(g.qubit(v)),
                   "spider", f"v{v}", vid=int(v))
    for e in g.edges():
        a, b = g.edge_st(e)
        dz.link(int(a), int(b), hadamard=(g.edge_type(e) == zx.EdgeType.HADAMARD))
    dz.inputs = [int(v) for v in g.inputs()]
    dz.outputs = [int(v) for v in g.outputs()]
    for v in dz.non_clifford():
        dz.injections[v] = dz.vertices[v].t
    dz.validate()
    return dz


def redate(dz: DatedZX, f) -> DatedZX:
    out = DatedZX.from_json(dz.to_json())
    out.dates = {v: f(v, t) for v, t in out.dates.items()}
    out.injections = {v: f(v, t) for v, t in out.injections.items()}
    return out


def cancelling_cx_toy(t_inj: int, pair: bool = True) -> DatedZX:
    """``cx q0,q1; cx q0,q1; t q1`` with the CNOTs at slots 1 and 3 and the T injected at
    ``t_inj``.  The two targets fuse into one X spider, the two controls into one Z spider,
    and the two edges between them cancel: what is left on q1 before the T is a phase-free
    two-legged spider -- it LOOKS like a wire, but it carries the two CNOTs' outcomes, and
    an X byproduct on q1 flips the T's sign.  ``pair=False`` draws a real wire there
    instead (one phase-free two-legged spider, dated 3): nothing is measured, no outcome."""
    dz = DatedZX("cx_cx_t" if pair else "wire_t", "selftest", 6)
    i0 = dz.add("B", Fraction(0), 0, 0, "input", "in q0")
    i1 = dz.add("B", Fraction(0), 0, 1, "input", "in q1")
    o0 = dz.add("B", Fraction(0), 5, 0, "output", "out q0")
    o1 = dz.add("B", Fraction(0), 5, 1, "output", "out q1")
    if pair:
        c1 = dz.add("Z", Fraction(0), 1, 0, "spider", "cx#0 control q0")
        t1 = dz.add("X", Fraction(0), 1, 1, "spider", "cx#0 target q1")
        c2 = dz.add("Z", Fraction(0), 3, 0, "spider", "cx#1 control q0")
        t2 = dz.add("X", Fraction(0), 3, 1, "spider", "cx#1 target q1")
        for a, b in ((c1, t1), (c2, t2), (i0, c1), (c1, c2), (c2, o0), (i1, t1), (t1, t2)):
            dz.link(a, b)
        last = t2
    else:
        w0 = dz.add("Z", Fraction(0), 3, 0, "wire", "wire q0")
        last = dz.add("X", Fraction(0), 3, 1, "wire", "idle q1")
        for a, b in ((i0, w0), (w0, o0), (i1, last)):
            dz.link(a, b)
    rot = dz.add("Z", Fraction(1, 4), t_inj, 1, "spider", "t q1")
    dz.link(last, rot)
    dz.link(rot, o1)
    dz.inputs, dz.outputs, dz.injections = [i0, i1], [o0, o1], {rot: t_inj}
    dz.validate()
    return dz


def main() -> int:
    # ---------------------------------------------------------- dates are read
    for stem, qasm in (("ladder5", LADDER), ("toy3", TOY3)):
        dz = from_circuit(qasm, stem)
        base = FC.check(dz)
        check(base.verdict != FC.INCONCLUSIVE, f"{stem}: a flow is found ({base.verdict}, tier {base.tier})")
        layers = base.layers
        # producers sit in LOWER flow layers than consumers, so dating every vertex
        # by its layer satisfies every dependency; the consumer's own layer is its date
        by_layer = redate(dz, lambda v, t: layers.get(v, 0))
        r = FC.check(by_layer)
        check(r.verdict == FC.RESPECTS and r.violated == 0 and r.edges > 0,
              f"{stem}: dated by flow layer -> RESPECTS ({r.edges} dependencies)")
        flat = redate(dz, lambda v, t: 0)
        r0 = FC.check(flat, same_slot_ok=False)
        check(r0.verdict in (FC.VIOLATES_X, FC.VIOLATES_Z) and r0.violated == r0.edges,
              f"{stem}: every date collapsed, strict rule -> {r0.verdict}, {r0.violated}/{r0.edges} broken")
        rl = FC.check(flat)
        check(rl.verdict == FC.RESPECTS_SAME_SLOT and rl.violated == 0
              and rl.same_slot == rl.edges == r0.edges and rl.verdict_strict == r0.verdict
              and r0.verdict_same_slot_ok == rl.verdict,
              f"{stem}: every date collapsed, default rule -> {rl.verdict} "
              f"({rl.same_slot} same-slot), strict column {rl.verdict_strict}")
        rev = FC.check(redate(by_layer, lambda v, t: -t))
        check(rev.verdict in (FC.VIOLATES_X, FC.VIOLATES_Z) and rev.violated == rev.edges
              and rev.worst_margin < 0,
              f"{stem}: every date reversed, default rule -> {rev.verdict}, "
              f"{rev.violated}/{rev.edges} broken")
        scaled = redate(by_layer, lambda v, t: 7 * t + 3)
        rs = FC.check(scaled)
        check((rs.verdict, rs.edges, rs.violated) == (r.verdict, r.edges, r.violated),
              f"{stem}: dates scaled -> same verdict and counts")
        rn = FC.check(by_layer, focus=False)
        check(rn.verdict != FC.INCONCLUSIVE, f"{stem}: non-focused flow also found ({rn.verdict})")
        # X-type dependencies exist on the ladder: the collapse must show sign flips
        if stem == "ladder5":
            check(r0.violated_x > 0, "ladder5: collapsed dates break at least one sign flip")

    # ---------------------------------------------------------- nothing to check
    r = FC.check(from_circuit(CLIFFORD, "clifford"))
    check(r.verdict == FC.NO_INJECTIONS, "clifford circuit -> NO-INJECTIONS")

    # ---------------------------------------------------------- refusals
    dz = from_circuit(TOY3, "toy3")
    bad = DatedZX.from_json(dz.to_json())
    stray = bad.add("B", Fraction(0), 0, 9, "prep", "stray")
    bad.link(next(v for v in bad.vertices if bad.vertices[v].colour != "B"), stray)
    try:
        bad.validate(); check(False, "a B vertex that is not a boundary is refused")
    except DatedZXError as exc:
        check("neither an input nor an output" in str(exc), "a B vertex that is not a boundary is refused")
    j = dz.to_json(); j["edges"][0][2] = "Q"
    try:
        DatedZX.from_json(j); check(False, "an unknown edge kind is refused")
    except DatedZXError as exc:
        check("kind must be S or H" in str(exc), "an unknown edge kind is refused")
    two = from_circuit(TWO_T, "two_t")
    r = FC.check(two)
    check(r.verdict == FC.RESPECTS and r.edges >= 1 and any("identity spider" in n for n in r.notes),
          f"two rotations in a row on one wire are kept apart and checked -> {r.verdict}")
    r0 = FC.check(redate(two, lambda v, t: 0), same_slot_ok=False)
    check(r0.verdict in (FC.VIOLATES_X, FC.VIOLATES_Z),
          f"... and in one slot they break under the strict rule -> {r0.verdict}")
    j = dz.to_json(); j["injections"] = {}
    full = FC.check(dz)
    r = FC.check(DatedZX.from_json(j))
    check(r.verdict == FC.RESPECTS_DATED and r.undated_consumer == full.edges and r.edges == 0,
          "rotations without injection dates are reported as undated, never passed")
    check(not r.ok, "... and RESPECTS-dated-only is NOT ok (an undated dependency was never judged)")

    # ---------------------------------------------------------- wires
    late = FC.check(cancelling_cx_toy(2))
    check(late.verdict == FC.VIOLATES_X and late.edges == 1 and late.worst_margin == -1,
          f"two CNOTs that cancel still have outcomes: a T injected before the second one "
          f"finishes -> {late.verdict} (margin {late.worst_margin})")
    r = FC.check(cancelling_cx_toy(4))
    check(r.verdict == FC.RESPECTS and r.edges == 1,
          f"... and the T injected after both -> {r.verdict}")
    r = FC.check(cancelling_cx_toy(2, pair=False))
    check(r.verdict == FC.VACUOUS and r.edges == 0,
          f"a spider drawn as a wire (phase-free, two legs) has no outcome, whatever its "
          f"date -> {r.verdict}")

    # ---------------------------------------------------------- the exact question
    r = FC.check(cancelling_cx_toy(2), exact=True)
    check(r.exact == FC.EXACT_NONE and r.exact_blocked and r.verdict == late.verdict,
          f"exact: the T before the second CNOT -> {r.exact} (no Pauli flow fits, not only "
          f"the one extracted), verdict untouched")
    r = FC.check(cancelling_cx_toy(4), exact=True)
    check(r.exact == FC.EXACT_EXISTS and not r.exact_blocked, f"exact: the T after both -> {r.exact}")
    check(FC.check(cancelling_cx_toy(2)).exact == "", "exact is not answered unless asked")
    for stem, qasm in (("ladder5", LADDER), ("toy3", TOY3)):
        dz = from_circuit(qasm, stem)
        layers = FC.check(dz).layers
        r = FC.check(redate(dz, lambda v, t: layers.get(v, 0)), exact=True)
        check(r.ok and r.exact == r.exact_strict == FC.EXACT_EXISTS,
              f"exact, {stem} dated by flow layer: the extracted flow is respected, so one exists")
        flat = redate(dz, lambda v, t: 0)
        rs = FC.check(flat, exact=True, same_slot_ok=False)
        rl = FC.check(flat, exact=True)
        check(rs.exact == rs.exact_strict == rl.exact_strict == FC.EXACT_NONE
              and rl.exact == rl.exact_same_slot_ok == rs.exact_same_slot_ok == FC.EXACT_EXISTS,
              f"exact, {stem} with every date collapsed: {rs.exact} under the strict rule, "
              f"{rl.exact} when same slot passes; each result carries both")
        # a candidate set that fits only saves the elimination; the answer must not move
        keep = order_flow._satisfies
        order_flow._satisfies = lambda *a: False
        try:
            slow = FC.check(flat, exact=True, same_slot_ok=False)
        finally:
            order_flow._satisfies = keep
        check((slow.exact, slow.exact_same_slot_ok, slow.exact_blocked)
              == (rs.exact, rs.exact_same_slot_ok, rs.exact_blocked),
              f"exact, {stem}: same answer with and without the extracted flow as a hint")
    rz = FC.check(redate(two, lambda v, t: 0), exact=True, same_slot_ok=False)
    check(rz.verdict == FC.VIOLATES_Z and rz.exact == FC.EXACT_EXISTS,
          f"exact: two rotations of one wire in one slot are {rz.verdict}, and a flow fits "
          f"({rz.exact}): a pi shift alone does not make an order impossible")
    j = dz.to_json(); j["injections"] = {}
    r = FC.check(DatedZX.from_json(j), exact=True)
    check(r.exact == FC.EXACT_UNANSWERED and "no injection date" in r.exact_why,
          f"exact: a rotation with no injection date -> {r.exact}, never an answer over the "
          f"dated part")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        p = cancelling_cx_toy(2).save(Path(td) / "cx_cx_t.json")
        plain, asked = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(plain):
            code_plain = VERIFY.main([str(p)])
        with contextlib.redirect_stdout(asked):
            code_asked = VERIFY.main([str(p), "--exact"])
        check(code_plain == code_asked == 1 and "NO Pauli flow fits" in asked.getvalue()
              and "exact" not in plain.getvalue(),
              f"--exact reports beside the verdict and leaves the exit code alone -> {code_asked}")

    # ---------------------------------------------------------- file form
    dz = from_circuit(LADDER, "ladder5")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        p = dz.save(Path(td) / "ladder5.json")
        back = DatedZX.load(p)
        a, b = FC.check(dz), FC.check(back)
        check((a.verdict, a.edges, a.violated) == (b.verdict, b.edges, b.violated) and
              back.vertices.keys() == dz.vertices.keys() and back.edges == dz.edges,
              "JSON round trip keeps the diagram and the verdict")
        # picture
        import draw
        flat = redate(dz, lambda v, t: 0)
        pngs = draw.save_pngs(flat, [FC.check(flat, same_slot_ok=False)], Path(td))
        check([p.parent.name for p in pngs] == ["original", "failed"] and
              all(p.is_file() and p.stat().st_size > 1000 for p in pngs),
              "a failing diagram is saved to original/ and failed/")
        good = redate(dz, lambda v, t: FC.check(dz).layers.get(v, 0))
        pngs = draw.save_pngs(good, [FC.check(good)], Path(td) / "ok")
        check([p.parent.name for p in pngs] == ["original"], "a passing diagram is saved to original/ only")
        # the command line: a diagram with undated injections exits 2, never 0
        j = dz.to_json(); j["injections"] = {}
        undated = DatedZX.from_json(j).save(Path(td) / "undated.json")
        with contextlib.redirect_stdout(io.StringIO()):
            code = VERIFY.main([str(undated)])
        check(code == 2, f"a RESPECTS-dated-only diagram exits 2 (not judged), not 0 -> {code}")

    # ---------------------------------------------------------- engine
    check(ENGINE.vendored_sha256() == ENGINE.upstream_sha256(),
          "vendored fast_gflow matches the hash it was copied under")
    if SHELOB_ENGINE.is_file():
        check(hashlib.sha256(SHELOB_ENGINE.read_bytes()).hexdigest() == ENGINE.vendored_sha256(),
              f"vendored fast_gflow is byte-identical to {SHELOB_ENGINE.relative_to(ROOT.parent)}")
    else:
        print(f"skip vendored-vs-repo byte check: {SHELOB_ENGINE} not present")
    # the vendored raw -> standard translation (translators/shelob/to_standard)
    from translators.shelob.to_standard import sync_from_shelob as TO_STANDARD
    check(TO_STANDARD.edited() == [],
          f"vendored to_standard modules match the hashes they were copied under -> {TO_STANDARD.edited()}")
    shelob_src = SHELOB_ENGINE.parent.parent
    if (shelob_src / "translation" / "raw_to_standard.py").is_file():
        check(TO_STANDARD.drift(shelob_src) == [],
              f"vendored to_standard modules equal Shelob's (imports rewritten) -> {TO_STANDARD.drift(shelob_src)}")
    else:
        print(f"skip vendored to_standard-vs-repo check: {shelob_src} not present")
    for stem, qasm in (("ladder5", LADDER), ("toy3", TOY3), ("clifford", CLIFFORD)):
        g, o2n, _ = from_circuit(qasm, stem).to_pyzx()
        inj = [o2n[v] for v in from_circuit(qasm, stem).non_clifford()]
        for focus in (True, False):
            got = {}
            for mode in ("vendored", "pyzx"):
                if mode == "pyzx":
                    os.environ["SHELOB_GFLOW"] = "pyzx"
                else:
                    os.environ.pop("SHELOB_GFLOW", None)
                p = FC.prepare(g, focus=focus, injections=inj)
                got[mode] = (p.tier, dict(p.flow[0]), {k: set(v) for k, v in p.flow[1].items()})
            os.environ.pop("SHELOB_GFLOW", None)
            check(got["vendored"] == got["pyzx"],
                  f"{stem} {'focused' if focus else 'non-focused'}: vendored engine == pyzx gflow")

    # ---------------------------------------------------------- translators
    translator_controls()

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


def shelob_toy(two_step: bool) -> dict:
    """A schema-8 standard schedule with the router's one-step overlap: spider A
    (Z, hub vertex 10 on q0) commits at slice 0 and its far-merge leg (vertex
    11) lands on q1 at slice 1; spider B (X, hub vertex 20 on q1, kink vertex
    21 on q0) commits at slice 1 on the same q1, and with ``two_step`` keeps
    its hub merge through slice 2; a T on q1 at slice 3.  The wire of q1 must
    read in, 11, 20, 30, out: A's leg before B's hub."""
    b_hub = {"spider": "spider_B", "q": 1, "basis": "X", "wall": False, "hub": True,
             "mechanism": "hub", "vertex": 20}
    slices = [
        {"t": 0, "merges": [{"spider": "spider_A", "q": 0, "basis": "Z", "wall": False,
                             "hub": True, "mechanism": "hub", "vertex": 10}]},
        {"t": 1,
         "merges": [b_hub, {"spider": "spider_B", "q": 0, "basis": "X", "wall": False,
                            "hub": False, "mechanism": "kink", "vertex": 21}],
         "far_merges": [{"spider": "spider_A", "corridor_op": "spider_A_c1", "q": 1,
                         "basis": "Z", "wall": False, "mechanism": "horsman",
                         "slice_offset": 1, "vertex": 11}]},
        {"t": 2, "merges": [dict(b_hub, spider="spider_B_p1")] if two_step else []},
        {"t": 3, "phases": [{"spider": "t_q1", "q": 1, "basis": "Z", "angle": "1/4",
                             "vertex": 30}]},
    ]
    lives = [{"q": 0, "line": "q0", "life": 0,
              "start": {"t": 0, "kind": "input", "slot": "q0", "vertex": 10},
              "end": {"t": 3, "kind": "output", "slot": "q0", "vertex": 21}},
             {"q": 1, "line": "q1", "life": 0,
              "start": {"t": 0, "kind": "input", "slot": "q1", "vertex": 11},
              "end": {"t": 3, "kind": "output", "slot": "q1", "vertex": 30}}]
    return {"schema_version": 8, "schedule": slices, "lives": lives,
            "hadamard_frame": {"lines": {}, "boundary": []}}


def shelob_toy_reference(swapped: bool):
    """The toy drawn by hand as a pyzx graph.  ``swapped`` puts B's hub before
    A's leg on q1 -- the order the records are listed in, which is wrong."""
    g = zx.Graph()
    i0 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    i1 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=0)
    a0 = g.add_vertex(zx.VertexType.Z, qubit=0, row=1)
    a1 = g.add_vertex(zx.VertexType.Z, qubit=1, row=1)
    b1 = g.add_vertex(zx.VertexType.X, qubit=1, row=2)
    b0 = g.add_vertex(zx.VertexType.X, qubit=0, row=2)
    t1 = g.add_vertex(zx.VertexType.Z, qubit=1, row=3, phase=Fraction(1, 4))
    o0 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=4)
    o1 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=4)
    first, second = (b1, a1) if swapped else (a1, b1)
    if swapped:
        g.set_row(a1, 2); g.set_row(b1, 1)
    for e in ((i0, a0), (a0, b0), (b0, o0), (i1, first), (first, second), (second, t1),
              (t1, o1), (a0, a1), (b0, b1)):
        g.add_edge(e)
    g.set_inputs((i0, i1)); g.set_outputs((o0, o1))
    return g


def shelob_readout_toy() -> dict:
    """A schema-8 standard schedule in which line q1 holds TWO patch lives and owes a
    Hadamard at its output (``--cut-lives``): life 0 takes an X rotation (vertex 30) at
    slice 1 and ends there in a readout; life 1 is prepared at slice 2, where spider B
    (X, hub vertex 40 on q1, kink vertex 41 on q0) commits, and is delivered at the
    output.  The frame's Hadamard belongs on the edge into q1's OUTPUT only."""
    slices = [
        {"t": 0},
        {"t": 1, "phases": [{"spider": "t_q1", "q": 1, "basis": "X", "angle": "1/4",
                             "vertex": 30}]},
        {"t": 2, "merges": [{"spider": "spider_B", "q": 1, "basis": "X", "wall": False,
                             "hub": True, "mechanism": "hub", "vertex": 40},
                            {"spider": "spider_B", "q": 0, "basis": "X", "wall": False,
                             "hub": False, "mechanism": "kink", "vertex": 41}]},
        {"t": 3},
    ]
    lives = [{"q": 0, "line": "q0", "life": 0,
              "start": {"t": 0, "kind": "input", "slot": "q0", "vertex": 41},
              "end": {"t": 3, "kind": "output", "slot": "q0", "vertex": 41}},
             {"q": 1, "line": "q1", "life": 0,
              "start": {"t": 0, "kind": "input", "slot": "q1", "vertex": 30},
              "end": {"t": 1, "kind": "readout", "vertex": 30, "basis": "Z", "op": "t_q1"}},
             {"q": 1, "line": "q1", "life": 1,
              "start": {"t": 2, "kind": "prep", "vertex": 40, "basis": "Z", "op": "spider_B"},
              "end": {"t": 3, "kind": "output", "slot": "q1", "vertex": 40}}]
    return {"schema_version": 8, "schedule": slices, "lives": lives,
            "hadamard_frame": {"lines": {"q1": 1}, "boundary": []}}


def shelob_readout_toy_reference(hadamard_on_readout: bool):
    """The readout toy drawn by hand.  ``hadamard_on_readout`` also puts the line's
    Hadamard on life 0's readout edge -- the wrong reading: it turns the readout into
    a projector that no longer sees the rotation."""
    g = zx.Graph()
    i0 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    i1 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=0)
    t30 = g.add_vertex(zx.VertexType.X, qubit=1, row=1, phase=Fraction(1, 4))
    ro = g.add_vertex(zx.VertexType.X, qubit=1, row=2)        # readout Z: a one-legged X spider
    b41 = g.add_vertex(zx.VertexType.X, qubit=0, row=3)
    b40 = g.add_vertex(zx.VertexType.X, qubit=1, row=3)        # the prep fuses into it
    o0 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=4)
    o1 = g.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=4)
    for e in ((i0, b41), (b41, o0), (i1, t30), (b40, b41)):
        g.add_edge(e)
    g.add_edge((t30, ro), zx.EdgeType.HADAMARD if hadamard_on_readout else zx.EdgeType.SIMPLE)
    g.add_edge((b40, o1), zx.EdgeType.HADAMARD)                # the frame, at the output
    g.set_inputs((i0, i1)); g.set_outputs((o0, o1))
    return g


def translator_controls() -> None:
    import translators
    from model import Refusal
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        td = Path(td)
        import controls
        # --- Shelob: a far merge and a later spider's hub merge on one qubit in one slice
        sh = td / "toy_shelob" / "spiders_standard_schedule"; sh.mkdir(parents=True)
        t_good = shelob_toy_reference(swapped=False).to_tensor(preserve_scalar=False)
        t_swap = shelob_toy_reference(swapped=True).to_tensor(preserve_scalar=False)
        check(not zx.compare_tensors(t_good, t_swap, preserve_scalar=False),
              "shelob toy: the hand-drawn diagram and its wire-swapped twin differ (the control can tell)")
        for two_step in (True, False):
            name = "two-step hub" if two_step else "one-step hub"
            (sh / "toy.json").write_text(json.dumps(shelob_toy(two_step)))
            try:
                dzh = translators.translate_dated(sh / "toy.json", "shelob")
            except Refusal as exc:
                check(False, f"shelob toy ({name}): translates ({exc})")
                continue
            in1 = next(v for v in dzh.inputs if dzh.vertices[v].label == "in q1")
            out1 = next(v for v in dzh.outputs if dzh.vertices[v].label == "out q1")
            chain = [in1]
            while chain[-1] != out1:
                nxt = [n for n in dzh.neighbours(chain[-1]) if n not in chain and n not in (10, 21)]
                chain.append(min(nxt))
            check(chain == [in1, 11, 20, 30, out1],
                  f"shelob toy ({name}): q1's wire reads in, far leg 11, later hub 20, T 30, out (got {chain})")
            check(dzh.dates[10] == 1 and dzh.dates[20] == (2 if two_step else 1) and dzh.injections == {30: 3},
                  f"shelob toy ({name}): A dated by its far leg (1), B by its last hub merge, the T at 3")
            gh = controls.dated_graph_ordered(dzh)
            check(zx.compare_tensors(gh.to_tensor(preserve_scalar=False), t_good, preserve_scalar=False),
                  f"shelob toy ({name}): the dated diagram equals the one drawn by hand")
        # --- Shelob: a line with two lives owes its Hadamard at the output, not at a readout
        r_good = shelob_readout_toy_reference(False).to_tensor(preserve_scalar=False)
        r_bad = shelob_readout_toy_reference(True).to_tensor(preserve_scalar=False)
        check(not zx.compare_tensors(r_good, r_bad, preserve_scalar=False),
              "shelob readout toy: a Hadamard on the readout edge changes the map (the control can tell)")
        (sh / "toy.json").write_text(json.dumps(shelob_readout_toy()))
        try:
            dzr = translators.translate_dated(sh / "toy.json", "shelob")
        except Refusal as exc:
            check(False, f"shelob readout toy: translates ({exc})")
        else:
            ro = [v for v, x in dzr.vertices.items() if x.kind == "readout"]
            out1 = next(v for v in dzr.outputs if dzr.vertices[v].label == "out q1")
            edge = lambda a, b: (a, b) if a < b else (b, a)
            check(len(ro) == 1 and edge(30, ro[0]) in dzr.edges and edge(30, ro[0]) not in dzr.hadamard,
                  "shelob readout toy: life 0's readout joins its last spider by a PLAIN edge")
            check(edge(40, out1) in dzr.hadamard,
                  "shelob readout toy: the line's Hadamard sits on the edge into its output")
            gr = controls.dated_graph_ordered(dzr)
            check(zx.compare_tensors(gr.to_tensor(preserve_scalar=False), r_good, preserve_scalar=False),
                  "shelob readout toy: the dated diagram equals the one drawn by hand")


if __name__ == "__main__":
    sys.exit(main())
