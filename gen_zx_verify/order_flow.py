"""Does ANY Pauli flow respect a schedule's order?

``flow_check`` finds ONE Pauli flow (the focused one) and reports the dependencies it
induces.  A schedule that breaks that flow might still be fine under a different choice of
correction sets, so this module asks the stronger question directly: fixing the order to
the schedule's dates, is there a correction set g(u) for EVERY measured vertex u that
satisfies the Pauli-flow conditions?  With the order fixed, the conditions decouple: each
g(u) is one GF(2) linear system, so the answer is exact (sound and complete), no search.

The order used is the most permissive one the schedule allows: ``v < w`` iff the last
record realising v (its outcome exists) completes strictly before w is injected (for a
Pauli w, before w's own last record); under ``strict=False`` an injection in the SAME slot
as the outcome also counts (the fix-up-read rule), for injections only, so the
relation stays a strict partial order.  Any order compatible with the schedule is a
sub-relation of it, and the conditions only get stricter under a smaller order, so
infeasibility here means no compatible Pauli flow exists at all.

Conditions (Browne-Kashefi-Mhalla-Perdrix Pauli flow, pyzx's reading on a graph-like
diagram; labels XY = non-Clifford phase, X = phase 0 or pi, Y = phase +-pi/2), for a
measured vertex u, correction set g(u) over columns = measured non-inputs + outputs:
  * u itself:   XY: u not in g(u), u in Odd(g(u));  X: u in Odd(g(u));  Y: exactly one of
                u in g(u), u in Odd(g(u)).
  * w != u not after u (w not in Later(u)):  XY: w not in g(u), w not in Odd(g(u));
                X: w not in Odd(g(u));  Y: w in g(u) iff w in Odd(g(u)).
  * w in Later(u) or an output: unconstrained.
``exempt_pauli=True`` drops the two Pauli rows (X/Y vertices never constrained by order):
that is the relation the paper's verifier checks (corrections landing on Clifford spiders
are absorbed by the frame), so it is the weakest notion; the Browne form is the standard
one.  Both are reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pyzx.utils import EdgeType, phase_is_clifford, phase_is_pauli, vertex_is_zx


@dataclass
class OrderFlowResult:
    strict: bool
    exempt_pauli: bool
    infeasible: dict = field(default_factory=dict)   # vertex -> label
    checked: int = 0
    checked_xy: int = 0                                # of which non-Clifford (the injections)

    @property
    def exists(self) -> bool:
        return not self.infeasible


def _label(g, v) -> str:
    p = g.phase(v) % 2
    return "X" if phase_is_pauli(p) else "Y" if phase_is_clifford(p) else "XY"


def _feasible(rows: list[int], rhs: list[int], ncols: int) -> bool:
    """Gaussian elimination over GF(2): is the system M x = b consistent?"""
    mat = [(r << 1) | b for r, b in zip(rows, rhs)]        # bit 0 = rhs, bit j+1 = column j
    prow = 0
    for col in range(ncols):
        bit = 1 << (col + 1)
        piv = next((r for r in range(prow, len(mat)) if mat[r] & bit), None)
        if piv is None:
            continue
        mat[prow], mat[piv] = mat[piv], mat[prow]
        pm = mat[prow]
        for r in range(len(mat)):
            if r != prow and mat[r] & bit:
                mat[r] ^= pm
        prow += 1
    return not any(m == 1 for m in mat)                   # a row 0 = 1 is a contradiction


def check(g: Any, produced_after: dict, injected_at: dict, *, strict: bool = True,
          exempt_pauli: bool = False, hint: dict | None = None) -> OrderFlowResult:
    """``g``: the prepared (graph-like) pyzx graph.  ``produced_after[v]``: the slot after
    which v's outcome exists (every measured vertex; ``float("-inf")`` for a vertex with no
    outcome, which then precedes everything and may never be flipped).  ``injected_at[w]``:
    the slot a non-Clifford w is injected at (its own record); for Pauli vertices the
    producer date is used.  Returns which measured vertices have NO admissible correction set.

    ``hint[u]``: a candidate correction set for u (the flow already extracted).  A candidate
    that satisfies u's system is a witness that the system is consistent, so the elimination
    is skipped for u; one that does not is ignored.  The answer is the same with or without
    it -- only the cost changes (the elimination is cubic in the vertex count, per vertex)."""
    g = g.clone()                                   # copy() would renumber the vertices
    # pyzx treats a spider adjacent to an output boundary as the unmeasured output qubit, so a
    # non-Clifford spider on an output wire would be a free, uncorrected output and its
    # injection would escape the order.  Physically the injection IS a measurement (a magic
    # state merged in, outcome random), so put a phase-0 identity between it and the
    # boundary: the identity is the output qubit, the rotation an interior measured vertex.
    ty = g.types()
    for b in list(g.outputs()):
        for v in list(g.neighbors(b)):
            if vertex_is_zx(ty[v]) and _label(g, v) == "XY":
                e = g.edge(v, b)
                et = g.edge_type(e)
                g.remove_edge(e)
                w = g.add_vertex(ty[v], phase=0)
                g.add_edge((v, w), EdgeType.SIMPLE)
                g.add_edge((w, b), et)
    ty = g.types()
    vertices = [v for v in g.vertices() if vertex_is_zx(ty[v])]
    bnd_in = set(g.inputs()); bnd_out = set(g.outputs())
    inputs = {n for b in bnd_in for n in g.neighbors(b) if vertex_is_zx(ty[n])}
    outputs = {n for b in bnd_out for n in g.neighbors(b) if vertex_is_zx(ty[n])} | set(g.grounds())
    measured = [v for v in vertices if v not in outputs]
    label = {v: _label(g, v) for v in vertices}
    cols = [v for v in vertices if v not in inputs]        # g(u) lives here
    cidx = {v: j for j, v in enumerate(cols)}
    nbr_row = {w: sum(1 << cidx[n] for n in g.neighbors(w) if n in cidx) for w in vertices}

    def consumer_date(w):
        if label[w] == "XY" and w in injected_at:
            return injected_at[w]
        return produced_after[w]

    res = OrderFlowResult(strict=strict, exempt_pauli=exempt_pauli)
    for u in measured:
        d_u = produced_after[u]
        rows, rhs = [], []
        unit = (1 << cidx[u]) if u in cidx else 0
        lu = label[u]
        if lu == "XY":
            if unit:
                rows.append(unit); rhs.append(0)            # u not in g(u)
            rows.append(nbr_row[u]); rhs.append(1)          # u in Odd(g(u))
        elif lu == "X":
            rows.append(nbr_row[u]); rhs.append(1)
        else:                                               # Y: exactly one of the two
            rows.append(nbr_row[u] ^ unit); rhs.append(1)
        for w in measured:
            if w == u:
                continue
            # the same-slot rule is about an INJECTION reading an outcome
            # produced in its own slot (a fix-up read); it never applies between two
            # producers, which would make the order symmetric and the check unsound
            lenient_here = (not strict) and label[w] == "XY" and w in injected_at
            later = (d_u <= consumer_date(w)) if lenient_here else (d_u < consumer_date(w))
            if later:
                continue
            lw = label[w]
            wbit = (1 << cidx[w]) if w in cidx else 0
            if lw == "XY":
                if wbit:
                    rows.append(wbit); rhs.append(0)
                rows.append(nbr_row[w]); rhs.append(0)
            elif exempt_pauli:
                continue
            elif lw == "X":
                rows.append(nbr_row[w]); rhs.append(0)
            else:
                rows.append(nbr_row[w] ^ wbit); rhs.append(0)
        res.checked += 1
        if lu == "XY":
            res.checked_xy += 1
        if hint is not None and _satisfies(hint.get(u), cidx, rows, rhs):
            continue
        if not _feasible(rows, rhs, len(cols)):
            res.infeasible[u] = lu
    return res


def _satisfies(candidate: Any, cidx: dict, rows: list[int], rhs: list[int]) -> bool:
    """Does this set of vertices solve ``M x = b``?  False when there is no candidate or it
    names a vertex that is not a column (an input cannot be in a correction set)."""
    if not candidate:
        return False
    x = 0
    for v in candidate:
        j = cidx.get(v)
        if j is None:
            return False
        x |= 1 << j
    return all((r & x).bit_count() & 1 == b for r, b in zip(rows, rhs))
