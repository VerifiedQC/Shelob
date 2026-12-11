"""pyzx's simp loops remove isolated vertices once per ROUND, not once per match.

pyzx 0.10.x ``RewriteSimpSingleVertex.simp`` / ``RewriteSimpDoubleVertex.simp`` call
``graph.remove_isolated_vertices()`` -- a scan of the whole diagram -- after EVERY match
they apply.  ``spider_simp`` on a long Clifford+T circuit applies tens of thousands of
matches, so the reduction was quadratic in the diagram: 8-17 s of a 40-115 s compile on
the mqt_clifford_t_e8 qft_8 / hhl_8 runs.

Deferring the clean-up to the end of each round is the same rewrite: a vertex of degree
0 has no neighbours, so it can be in no later match of the round (a double-vertex match
is a pair of neighbours; every single-vertex rule pyzx runs through ``simp`` needs
neighbours too), and the removal only multiplies the scalar, which commutes.  Vertex ids
are never reused, so nothing else sees the difference -- the compiled IR is byte-identical
(checked on qft_8 and hhl_8).

:func:`apply` patches only a pyzx whose loop still has the per-match clean-up, so an
upstream fix or a rewritten loop is left alone.  Idempotent.
"""

from __future__ import annotations

import inspect

import pyzx
from pyzx import rewrite as _rewrite

_PER_MATCH = "graph.remove_isolated_vertices()"
_applied = False
#: pyzx's own loops (double-vertex, single-vertex), kept for the equivalence test
_ORIG: list = []


def _simp_double(self, graph) -> bool:
    applied = False
    # ``simp_override`` exists only in newer pyzx 0.10.x; 0.10.0 has no such
    # attribute, so read it with a default.
    if getattr(self, "simp_override", None) is not None:
        applied = self.simp_override(graph)
        if applied and self.rmv_isolated:
            graph.remove_isolated_vertices()
        return applied
    match = self.simp_match if self.simp_match is not None else self.is_match
    while True:
        j = 0
        for m in self.find_all_matches(graph):
            if match(graph, m[0], m[1]):
                j += 1
                self.applier(graph, m[0], m[1])
                applied = True
        if j and self.rmv_isolated:
            graph.remove_isolated_vertices()
        if j == 0:
            break
    return applied


def _simp_single(self, graph) -> bool:
    match = self.simp_match if self.simp_match is not None else self.is_match
    applied = False
    while True:
        j = 0
        for m in self.find_all_matches(graph):
            if match(graph, m):
                j += 1
                self.applier(graph, m)
                applied = True
        if j and self.rmv_isolated:
            graph.remove_isolated_vertices()
        if j == 0:
            break
    return applied


def _per_match_cleanup(cls) -> bool:
    """Does ``cls.simp`` still remove isolated vertices inside its per-match loop?"""
    try:
        src = inspect.getsource(cls.simp)
    except (OSError, TypeError):
        return False
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if _PER_MATCH in line and any("self.applier(" in prev for prev in lines[max(0, i - 4):i]):
            return True
    return False


def apply() -> bool:
    """Install the per-round loops on pyzx 0.10.x; returns whether they are installed."""
    global _applied
    if _applied:
        return True
    if not str(getattr(pyzx, "__version__", "")).startswith("0.10."):
        return False
    targets = (
        (getattr(_rewrite, "RewriteSimpDoubleVertex", None), _simp_double),
        (getattr(_rewrite, "RewriteSimpSingleVertex", None), _simp_single),
    )
    if not all(cls is not None and _per_match_cleanup(cls) for cls, _f in targets):
        return False
    for cls, fn in targets:
        _ORIG.append(cls.simp)
        cls.simp = fn
    _applied = True
    return True


apply()
