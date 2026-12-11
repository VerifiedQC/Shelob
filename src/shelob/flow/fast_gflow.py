"""Fast drop-ins for ``pyzx.gflow.gflow``, bit-for-bit identical in output.

pyzx's ``gflow`` (0.10.x) is the layer-by-layer Mhalla-Perdrix algorithm, and per layer
it calls ``Mat2.solve`` once PER UNPROCESSED VERTEX, each a fresh pure-Python Gaussian
elimination over lists of ints -- about O(n^5) overall, which is what made
``--pauli-flow focused`` time out on grover_indep_6+ and qwalk.

:func:`gflow` here runs the SAME algorithm (same candidate and constraint lists, built
by the same set expressions so they iterate in the same order) but does ONE elimination
per layer, shared by every right-hand side, over Python-int bitsets.  The answers cannot
differ: ``Mat2.solve`` returns the solution of the fully row-reduced system with every
free variable 0, and the reduced row echelon form -- hence that solution -- is unique
for a given column order, whatever row operations reach it.

:func:`focused_pauli_flow` is the one-shot alternative for the FOCUSED case when the
pattern has as many inputs as outputs (every unitary circuit): the focused Pauli flow
is then unique (Mitosek & Backens, arXiv:2410.23439), so it is the inverse of a single
square matrix, with no layering at all.  Same corrections as ``gflow(focus=True,
pauli=True)``; its layers are the longest-path depths of the induced order instead.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Optional, Set, Tuple

import inspect
import os

import pyzx.gflow as _pyzx_gflow
from pyzx.utils import phase_is_clifford, phase_is_pauli, vertex_is_zx

#: pyzx changed ``gflow`` inside 0.10.x (between 0.10.2 and 0.10.7): a Pauli-Y vertex's
#: own diagonal entry now keeps it a candidate / a constraint row / an attempted vertex
#: even with no qualifying neighbour.  Shelob pins ``pyzx>=0.10,<0.11``, so both
#: behaviours are live; match whichever pyzx is installed, read off its source.
Y_DIAGONAL_FIX = "v in pauli_y and v not in processed" in inspect.getsource(_pyzx_gflow.gflow)

#: Phases that are Clifford as a multiple of pi.  A vertex at one of these needs no magic
#: state (a correction can be pushed through it, and a byproduct landing on it is absorbed
#: into the frame rather than changing what is measured).  1/2 and 3/2 (S) ARE Clifford, though
#: the S patch they need is not modelled either.  Shared by the producer
#: (``shelob_zx.pauli_flow``) and the checker (``postprocess.flow_order``); each keeps its
#: own classification of an unreadable phase.
CLIFFORD_PHASES = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2))


def odd_neighbourhood(graph: Any, vertices: Any) -> set:
    """``Odd(S)``: the vertices with an ODD number of neighbours in ``S``.

    This is the Z half of a correction (the Z-correction set) -- omit it and half the
    order is lost.
    """
    count: dict[Any, int] = {}
    for s in vertices:
        for n in graph.neighbors(s):
            count[n] = count.get(n, 0) + 1
    return {v for v, c in count.items() if c % 2 == 1}


def _set_bits(x: int) -> list[int]:
    """The indices of ``x``'s set bits, ascending (``str.find`` over its binary digits:
    the scan runs in C, which matters for the transform's long rows)."""
    s = bin(x)[:1:-1]
    out = []
    i = s.find("1")
    while i >= 0:
        out.append(i)
        i = s.find("1", i + 1)
    return out


def _sparse_rref(rows: list[int], ncols: int, track: bool = True):
    """Gauss-Jordan elimination of ``M`` (rows as int bitsets over ``ncols`` columns),
    columns in index order, touching only the rows that hold each pivot's column.

    Returns ``(pivots, tr, is_pivot)``: ``pivots`` is ``[(column, row)]`` in column
    order, ``tr[r]`` the accumulated row transform of row ``r`` (an int bitset over the
    original rows; ``None`` when ``track`` is False), ``is_pivot[r]`` whether row ``r``
    is a reduced row with a pivot (the others reduced to zero).

    The reduced row echelon form is unique for a given column order whatever rows are
    chosen as pivots, so the sparsest candidate is taken to keep fill-in down; the
    dense loop this replaces scanned every row for every column (O(rows x columns) in
    Python, most of ``--pauli-flow focused`` on the long Clifford+T circuits).
    """
    R = len(rows)
    mat: list[set[int]] = [set(_set_bits(x)) for x in rows]
    tr = [1 << r for r in range(R)] if track else None
    col_rows: dict[int, set[int]] = {}
    for r, cols in enumerate(mat):
        for c in cols:
            col_rows.setdefault(c, set()).add(r)
    is_pivot = [False] * R
    pivots: list[tuple[int, int]] = []
    for col in range(ncols):
        holders = col_rows.get(col)
        if not holders:
            continue
        cand = [r for r in holders if not is_pivot[r]]
        if not cand:
            continue
        p = min(cand, key=lambda r: (len(mat[r]), r))
        pm = mat[p]
        for r2 in list(holders):
            if r2 == p:
                continue
            row = mat[r2]
            for c in pm:
                s = col_rows.setdefault(c, set())
                if c in row:
                    row.discard(c)
                    s.discard(r2)
                else:
                    row.add(c)
                    s.add(r2)
            if track:
                tr[r2] ^= tr[p]
        is_pivot[p] = True
        pivots.append((col, p))
    return pivots, tr, is_pivot


def _rref_solve_all(rows: list[int], ncols: int, targets: list[int]):
    """For the system ``M x = e_i`` (``M``'s rows as int bitsets over ``ncols`` columns,
    column j = bit j), return ``{i: x or None}`` for each row index ``i`` in ``targets``,
    where ``x`` is the set of column indices of the RREF solution with free variables 0
    (ascending).  Identical to :func:`_rref_solve_all_dense`, via :func:`_sparse_rref`.
    """
    pivots, tr, is_pivot = _sparse_rref(rows, ncols)
    # e_i is consistent iff every row that reduced to zero has T-entry 0 at i
    inconsistent = 0
    for r, piv in enumerate(is_pivot):
        if not piv:
            inconsistent |= tr[r]
    out: dict[int, list[int] | None] = {
        i: (None if (inconsistent >> i) & 1 else []) for i in targets
    }
    # x_i = the pivot columns whose reduced row has T-entry 1 at i, ascending: walk each
    # pivot row's transform once instead of testing every pivot row per target
    for col, p in pivots:
        for i in _set_bits(tr[p]):
            got = out.get(i)
            if got is not None:
                got.append(col)
    return out


def _rref_solve_all_dense(rows: list[int], ncols: int, targets: list[int]):
    """The dense reference for :func:`_rref_solve_all` (kept for the equivalence test).
    """
    R = len(rows)
    mat = list(rows)
    tr = [1 << r for r in range(R)]  # row r of the accumulated transform T
    pivots: list[int] = []  # pivot column of each reduced row, in row order
    prow = 0
    for col in range(ncols):
        bit = 1 << col
        for r in range(prow, R):
            if mat[r] & bit:
                break
        else:
            continue
        mat[prow], mat[r] = mat[r], mat[prow]
        tr[prow], tr[r] = tr[r], tr[prow]
        pm, pt = mat[prow], tr[prow]
        for r2 in range(R):
            if r2 != prow and mat[r2] & bit:
                mat[r2] ^= pm
                tr[r2] ^= pt
        pivots.append(col)
        prow += 1
        if prow == R:
            break
    rank = prow
    # e_i is consistent iff every all-zero row of the reduced matrix has T-entry 0 at i
    inconsistent = 0
    for r in range(rank, R):
        inconsistent |= tr[r]
    out = {}
    for i in targets:
        ib = 1 << i
        if inconsistent & ib:
            out[i] = None
            continue
        out[i] = [pivots[r] for r in range(rank) if tr[r] & ib]
    return out


def gflow(g: Any, focus: bool = False, reverse: bool = False, pauli: bool = False
          ) -> Optional[Tuple[Dict[Any, int], Dict[Any, Set[Any]]]]:
    """Exactly ``pyzx.gflow.gflow(g, focus, reverse, pauli)``.

    Focused: when the focus system is square and invertible its solution is unique, so
    one inversion gives every correction set, and pyzx's layer for ``u`` follows from
    them (see :func:`_focused_unique`).  Otherwise -- and always for the non-focused
    search -- the layered algorithm with one shared elimination per layer.

    ``SHELOB_GFLOW=pyzx`` in the environment routes every call to pyzx itself, for A/B
    timing and for re-checking a result against the reference implementation.
    """
    if os.environ.get("SHELOB_GFLOW") == "pyzx":
        return _pyzx_gflow.gflow(g, focus=focus, reverse=reverse, pauli=pauli)
    if focus:
        fast = _focused_unique(g, reverse=reverse, pauli=pauli)
        if fast is not _NOT_UNIQUE:
            return fast
    return _layered(g, focus=focus, reverse=reverse, pauli=pauli)


_NOT_UNIQUE = object()


def gflow_with_odd(g: Any, focus: bool = False, reverse: bool = False, pauli: bool = False):
    """``gflow(...)`` plus, when the focused fast path produced it, every correction set's
    odd neighbourhood among the ZX vertices: ``(layers, corrections, odd)``, with ``odd``
    ``None`` on any other path (the caller then counts it with :func:`odd_neighbourhood`),
    or ``None`` when there is no flow.

    ``odd[u]`` is ``odd_neighbourhood(g, corrections[u])`` restricted to ZX vertices,
    computed from the linear system the corrections solve instead of by walking them --
    on hhl_indep_8 (Clifford+T) that walk was 12.9M neighbour lookups.
    """
    if focus and os.environ.get("SHELOB_GFLOW") != "pyzx":
        fast = _focused_unique(g, reverse=reverse, pauli=pauli, want_odd=True)
        if fast is None:
            return None
        if fast is not _NOT_UNIQUE:
            return fast
    res = gflow(g, focus=focus, reverse=reverse, pauli=pauli)
    if res is None:
        return None
    return res[0], res[1], None


def _focused_unique(g: Any, *, reverse: bool, pauli: bool, want_odd: bool = False):
    """pyzx's focused gflow from the unique solution, or ``_NOT_UNIQUE``.

    In focus mode pyzx asks, layer by layer, for ``p(u)`` within the current candidate
    columns (processed vertices plus Pauli vertices, minus inputs) satisfying the SAME
    rows every layer (all non-outputs).  When the full square system ``M`` is
    invertible, a restricted system is solvable iff the unique solution's support lies
    in the candidates -- and then that unique solution is what ``Mat2.solve`` returns.
    So ``u`` is solved in layer ``k(u) = 1 + max k(w)`` over the NON-Pauli members
    ``w`` of ``p(u)`` (outputs have ``k = 0``; Pauli members are candidates from the
    start), provided pyzx attempts ``u`` at all, i.e. ``u`` has a candidate neighbour
    by then.  pyzx returns ``K - k`` with ``K`` one past the last successful layer.

    ``want_odd``: also return ``{u: Odd(p(u)) among the ZX vertices}`` as a third item,
    read off the solved system rather than counted (see :func:`gflow_with_odd`).
    """
    ty = g.types()
    vertices = set(v for v in g.vertices() if vertex_is_zx(ty[v]))
    inputs: Set[Any] = set()
    outputs: Set[Any] = set()
    for b in g.inputs():
        inputs |= set(n for n in g.neighbors(b) if vertex_is_zx(ty[n]))
    for b in g.outputs():
        outputs |= set(n for n in g.neighbors(b) if vertex_is_zx(ty[n]))
    if reverse:
        inputs, outputs = outputs, inputs
    if g.grounds():
        return _NOT_UNIQUE
    pauli_x: Set[Any] = set()
    pauli_y: Set[Any] = set()
    if pauli:
        for v in vertices:
            p = g.phase(v) % 2
            if phase_is_pauli(p):
                pauli_x.add(v)
            elif phase_is_clifford(p):
                pauli_y.add(v)
    paulis = pauli_x | pauli_y
    rows_v = sorted(vertices - outputs, key=str)
    cols_v = sorted(vertices - inputs, key=str)
    if len(rows_v) != len(cols_v):
        return _NOT_UNIQUE
    nbrs = {v: set(g.neighbors(v)) & vertices for v in vertices}
    cidx = {v: j for j, v in enumerate(cols_v)}
    rows = []
    for w in rows_v:
        r = 0
        for n in nbrs[w]:
            if n in cidx:
                r |= 1 << cidx[n]
        if w in pauli_y and w in cidx:
            r ^= 1 << cidx[w]
        rows.append(r)
    sols = _rref_solve_all(rows, len(cols_v), list(range(len(rows_v))))
    if any(x is None for x in sols.values()) or \
            _rank_deficient(rows, len(cols_v)):
        return _NOT_UNIQUE
    corr = {u: {cols_v[j] for j in sols[i]} for i, u in enumerate(rows_v)}

    for u in rows_v:
        if u in corr[u] and u not in paulis:
            return None  # an XY vertex in its own set: pyzx never solves u
    deps = {u: [w for w in corr[u] if w not in paulis and w != u] for u in rows_v}
    k: Dict[Any, int] = {v: 0 for v in outputs}
    on_stack: Set[Any] = set()
    for root in rows_v:  # k(u) = 1 + max k over non-Pauli members; post-order DFS
        if root in k:
            continue
        stack = [(root, iter(deps[root]))]
        on_stack.add(root)
        while stack:
            u, it = stack[-1]
            w = next(it, None)
            if w is None:
                k[u] = 1 + max((k[x] for x in deps[u]), default=0)
                on_stack.discard(u)
                stack.pop()
            elif w in on_stack:
                return None  # cyclic: pyzx never solves these
            elif w not in k:
                on_stack.add(w)
                stack.append((w, iter(deps[w])))
    # pyzx only attempts u once it has a candidate neighbour: check that holds at k(u)
    for u in rows_v:
        if Y_DIAGONAL_FIX and u in pauli_y and u not in inputs:
            continue  # its own diagonal keeps it attempted from the first layer
        if not any((w not in inputs) and (w in paulis or k.get(w, -1) < k[u])
                   for w in nbrs[u]):
            return _NOT_UNIQUE
    K = max(k.values(), default=0) + 1
    layers = {v: K - kv - 1 for v, kv in k.items()}
    if not want_odd:
        return layers, corr
    # Odd(p(u)) without walking p(u): p(u) solves M p(u) = e_u, and row w of M is w's
    # neighbours among the non-inputs plus w's own bit when w is Pauli-Y, so for every
    # non-output w,  [w in Odd(p(u))] = [w == u] xor ([w is Y] and [w in p(u)]).  Only
    # the outputs (no row) are counted -- a handful per circuit, against thousands of
    # members per correction set on a long Clifford+T circuit.
    ys = pauli_y - outputs
    odd: Dict[Any, Set[Any]] = {}
    out_nbrs = [(o, nbrs[o]) for o in outputs]
    for u in rows_v:
        x = corr[u]
        o_u = set(x & ys) if ys else set()
        o_u ^= {u}
        for o, nb in out_nbrs:
            if len(nb & x) % 2:
                o_u.add(o)
        odd[u] = o_u
    return layers, corr, odd


def _rank_deficient(rows: list[int], ncols: int) -> bool:
    pivots, _tr, _piv = _sparse_rref(rows, ncols, track=False)
    return len(pivots) < len(rows)


def _rank_deficient_dense(rows: list[int], ncols: int) -> bool:
    """The dense reference for :func:`_rank_deficient` (kept for the equivalence test)."""
    mat = list(rows)
    rank = 0
    for col in range(ncols):
        bit = 1 << col
        for r in range(rank, len(mat)):
            if mat[r] & bit:
                break
        else:
            continue
        mat[rank], mat[r] = mat[r], mat[rank]
        for r2 in range(rank + 1, len(mat)):
            if mat[r2] & bit:
                mat[r2] ^= mat[rank]
        rank += 1
    return rank < len(rows)


def _layered(g: Any, focus: bool = False, reverse: bool = False, pauli: bool = False
             ) -> Optional[Tuple[Dict[Any, int], Dict[Any, Set[Any]]]]:
    """pyzx's layered algorithm, one shared elimination per layer."""
    l: Dict[Any, int] = {}
    gflow_: Dict[Any, Set[Any]] = {}
    ty = g.types()

    vertices: Set[Any] = set(v for v in g.vertices() if vertex_is_zx(ty[v]))
    pattern_inputs: Set[Any] = set()
    pattern_outputs: Set[Any] = set()
    pauli_x: Set[Any] = set()
    pauli_y: Set[Any] = set()

    for inp in g.inputs():
        pattern_inputs |= set(n for n in g.neighbors(inp) if vertex_is_zx(ty[n]))
    for outp in g.outputs():
        pattern_outputs |= set(n for n in g.neighbors(outp) if vertex_is_zx(ty[n]))

    if reverse:
        pattern_inputs, pattern_outputs = pattern_outputs, pattern_inputs

    if pauli:
        for v in vertices:
            p = g.phase(v) % 2
            if phase_is_pauli(p):
                pauli_x.add(v)
            elif phase_is_clifford(p):
                pauli_y.add(v)

    processed: Set[Any] = pattern_outputs.copy() | g.grounds()
    non_outputs = list(vertices.difference(pattern_outputs))
    for v in processed:
        l[v] = 0
    nbrs = {v: set(g.neighbors(v)) for v in vertices}

    k: int = 1
    while True:
        correct: Set[Any] = set()
        candidates = [
            v
            for v in (processed | pauli_x | pauli_y).difference(pattern_inputs)
            if focus
            or (Y_DIAGONAL_FIX and v in pauli_y and v not in processed)
            or any(w not in processed for w in nbrs[v])
        ]
        cand_set = set(candidates)
        if focus:
            clean = non_outputs
        else:
            clean = [v for v in vertices
                     if v not in processed
                     and ((Y_DIAGONAL_FIX and v in pauli_y and v in cand_set)
                          or any(w in cand_set for w in nbrs[v]))]

        cidx = {v: j for j, v in enumerate(candidates)}
        rows = []
        for w in clean:
            r = 0
            for n in nbrs[w]:
                j = cidx.get(n)
                if j is not None:
                    r |= 1 << j
            if w in pauli_y and w in cidx:
                r ^= 1 << cidx[w]
            rows.append(r)

        targets = [
            i for i, u in enumerate(clean)
            if not focus or (u not in processed
                             and ((Y_DIAGONAL_FIX and u in pauli_y and u in cand_set)
                                  or any(w in cand_set for w in nbrs[u])))
        ]
        if targets:
            sols = _rref_solve_all(rows, len(candidates), targets)
            for i in targets:
                x = sols[i]
                if x is not None:
                    u = clean[i]
                    correct.add(u)
                    gflow_[u] = {candidates[j] for j in x}
                    l[u] = k

        if not correct:
            if len(vertices) == len(processed):
                return {v: i if reverse else k - i - 1 for v, i in l.items()}, gflow_
            return None
        processed.update(correct)
        k += 1


def focused_pauli_flow(g: Any) -> Optional[Tuple[Dict[Any, int], Dict[Any, Set[Any]]]]:
    """The unique focused Pauli flow ({XY, X, Y} labels, pyzx's reading) of a graph-like
    diagram with |inputs| == |outputs|, by one matrix inversion, or None if it has none.

    Focus fixes every correction set by linear conditions alone: for each non-output
    ``w``, ``[w in Odd(p(u))] xor ([w is Y] and [w in p(u)]) = [w == u]``, over
    ``p(u)`` within the non-inputs.  With as many non-outputs as non-inputs that is a
    square system ``M p(u) = e_u``; if M is singular, or the solution breaks a flow
    condition the linear system does not encode (an XY vertex in its own correction
    set) or the induced order is cyclic, no Pauli flow exists -- by uniqueness, not by
    search.  Layers are longest-path depths of the induced order (Mitosek & Backens
    Def 2.10); outputs sit one above the deepest vertex.
    """
    ty = g.types()
    vertices = [v for v in g.vertices() if vertex_is_zx(ty[v])]
    vset = set(vertices)
    inputs = {n for b in g.inputs() for n in g.neighbors(b) if n in vset}
    outputs = {n for b in g.outputs() for n in g.neighbors(b) if n in vset}
    rows_v = [v for v in vertices if v not in outputs]
    cols_v = [v for v in vertices if v not in inputs]
    if len(rows_v) != len(cols_v):
        raise ValueError("focused_pauli_flow needs |inputs| == |outputs|; use gflow()")
    label = {}
    for v in rows_v:
        p = g.phase(v) % 2
        label[v] = "X" if phase_is_pauli(p) else "Y" if phase_is_clifford(p) else "XY"
    cidx = {v: j for j, v in enumerate(cols_v)}
    nbrs = {v: set(g.neighbors(v)) & vset for v in vertices}
    rows = []
    for w in rows_v:
        r = 0
        for n in nbrs[w]:
            if n in cidx:
                r |= 1 << cidx[n]
        if label[w] == "Y" and w in cidx:
            r ^= 1 << cidx[w]
        rows.append(r)
    sols = _rref_solve_all(rows, len(cols_v), list(range(len(rows_v))))
    corr: Dict[Any, Set[Any]] = {}
    for i, u in enumerate(rows_v):
        x = sols[i]
        if x is None:
            return None
        corr[u] = {cols_v[j] for j in x}
        if label[u] == "XY" and u in corr[u]:
            return None
    # induced order: u before v when p(u) touches v in a way v's label does not absorb
    succ: Dict[Any, Set[Any]] = {u: set() for u in rows_v}
    for u, D in corr.items():
        odd: Set[Any] = set()
        for d in D:
            odd ^= nbrs[d]
        for v in (D | odd) - {u}:
            if v in outputs or v not in vset:
                continue
            lv = label[v]
            if (v in D and lv == "XY") or (v in odd and lv in ("XY", "X")) or \
               (lv == "Y" and (v in D) != (v in odd)):
                succ[u].add(v)
    depth: Dict[Any, int] = {}
    state: Dict[Any, int] = {}
    for root in rows_v:  # iterative DFS, longest path from sources
        if root in state:
            continue
        stack = [(root, iter(succ[root]))]
        state[root] = 1
        while stack:
            u, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                state[u] = 2
                continue
            if state.get(nxt) == 1:
                return None  # cyclic: not a flow
            if nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(succ[nxt])))
    preds: Dict[Any, Set[Any]] = {u: set() for u in rows_v}
    for u, vs in succ.items():
        for v in vs:
            preds[v].add(u)
    order = []  # topological order via Kahn
    indeg = {u: len(preds[u]) for u in rows_v}
    queue = [u for u in rows_v if indeg[u] == 0]
    while queue:
        u = queue.pop()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    for u in order:
        depth[u] = max((depth[p] + 1 for p in preds[u]), default=0)
    top = max(depth.values(), default=-1) + 1
    layer = dict(depth)
    for v in outputs:
        layer[v] = top
    for v in g.grounds():
        layer.setdefault(v, top)
    return layer, corr
