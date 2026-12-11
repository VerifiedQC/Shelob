"""Does the schedule's order respect the Pauli flow of its own diagram?

Input: a ``DatedZX``.  Output: a verdict and the dependencies that break it.

THE QUESTION.  Every non-output spider of a ZX diagram is, in the measurement
picture, a qubit measured in some basis with a random outcome; a Pauli flow is
the standard witness that every outcome can be corrected so the diagram is
implemented deterministically.  A correction set ``g(v)`` applies X on its
members and Z on their odd neighbourhood ``Odd(g(v))``.  An X on a spider
measured at a NON-CLIFFORD angle flips the sign of that angle, a Z shifts it by
pi; either way the angle actually applied depends on v's outcome.  So for each
such dependency ``v -> u`` the schedule must produce v's outcome no later than
the slot it applies u's rotation in.

SAME SLOT (``margin == 0``, the rule Shelob's own checker
applies): a magic-state injection already needs a classically controlled fix-up
(S, or repeat-until-success) decided after its slot from its own outcome ``s``;
the controlling bit ``m``, measured in that same slot, is XORed into that decision
(fix-up iff ``s xor m``) at no extra slot.  So same slot PASSES by default
(``same_slot_ok=True``) as ``RESPECTS-same-slot``; ``same_slot_ok=False`` is the
strict rule (a bit measured in slot t cannot control slot t).  Either way every
result carries BOTH verdicts (``verdict`` and ``verdict_strict``) and the
same-slot counts, so a table can print both columns.  Only ``margin < 0`` (the
rotation applied in a slot BEFORE its bit is measured) fails under both.

STEPS (a port of an earlier checker's ``flow_order.py`` + ``check.py``, themselves
ports of Shelob's ``postprocess/flow_order.py``):

  prepare     tier 1 recolour (id-faithful) -> flow?  tier 2 fuse plain Z--Z
              edges into graph-like form with a survivor map -> flow?  else
              refuse.  Never a quiet subset; two injections fusing is refused.
  extract     ``flow.gflow(h, pauli=True, focus=True)`` -- the vendored Shelob
              engine, not pyzx's.  ``focus=False`` gives the non-focused flow,
              a different and equally valid order with smaller correction sets.
  relation    Shelob's: for every measured v with a correction set, v -> u for
              every non-Clifford u in g(v) | Odd(g(v)), u != v.  The source may
              be Clifford.  A phase-free degree-2 spider OF THE DIAGRAM AS DRAWN
              is a WIRE with no outcome and is skipped as a producer; a fused
              group is skipped only when every spider in it is such a wire (two
              CNOTs in a row fuse to a phase-free degree-2 spider too, and their
              outcomes are real).  Direct, never transitive.
  date        a PRODUCER's outcome exists after the LAST dated member of its
              fused group (a spider realised in pieces yields nothing until the
              last piece lands); a CONSUMER is dated by its OWN injection.
  verdict     VIOLATES-X   some sign flip was fixed before its bit existed
              VIOLATES-Z-only   only pi shifts, which the frame absorbs
              RESPECTS     every dependency satisfied
              RESPECTS-same-slot   satisfied, some only in the bit's own slot
              RESPECTS-dated-only   satisfied where dated; some producer or consumer has
                           no date, so those dependencies were NOT judged -- not a
                           pass (``Result.ok`` is False; verify.py exits 2)
              VACUOUS      rotations exist but nothing depends on an outcome
              NO-INJECTIONS   nothing non-Clifford to misorder
              INCONCLUSIVE no Pauli flow found / over the vertex cap / refused
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import pyzx as zx
from pyzx.hsimplify import from_hypergraph_form
from pyzx.simplify import to_gh
from pyzx.utils import EdgeType, VertexType

import flow as ENGINE
import order_flow
from dated_zx import DatedZX, DatedZXError, is_non_clifford

PYZX_VERSION = getattr(zx, "__version__", "unknown")
MAX_VERTICES = 1000   # gflow is ~O(n^4) in time and its matrices O(n^2)
TIER_RECOLOUR, TIER_FUSE = "recolour", "fuse"

# the exact question (``check(..., exact=True)``): does ANY Pauli flow fit these dates?
EXACT_EXISTS = "FLOW-EXISTS"        # some Pauli flow fits: the order is implementable
EXACT_NONE = "NO-FLOW"              # no Pauli flow fits: not this flow's fault, none can
EXACT_UNANSWERED = "NOT-ANSWERED"   # a date is missing, so the question has no answer

VIOLATES_X = "VIOLATES-X"
VIOLATES_Z = "VIOLATES-Z-only"
RESPECTS = "RESPECTS"
RESPECTS_SAME_SLOT = "RESPECTS-same-slot"
RESPECTS_DATED = "RESPECTS-dated-only"
VACUOUS = "VACUOUS"
NO_INJECTIONS = "NO-INJECTIONS"
INCONCLUSIVE = "INCONCLUSIVE"


class FlowError(RuntimeError):
    """No ordering claim can be made about this diagram, and here is why."""


# ------------------------------------------------------------------ prepare
def _plain_internal_edges(g: Any) -> int:
    """How many SIMPLE edges join two non-boundary vertices."""
    boundary = set(g.inputs()) | set(g.outputs())
    n = 0
    for e in g.edges():
        a, b = g.edge_st(e)
        if a in boundary or b in boundary:
            continue
        if g.edge_type(e) == EdgeType.SIMPLE:
            n += 1
    return n


def recolour(g: Any) -> Any:
    """Tier 1: clone -> fold H-boxes into Hadamard edges -> all spiders Z.
    ``clone`` keeps ids; ``copy`` would renumber them."""
    h = g.clone()
    from_hypergraph_form(h)
    to_gh(h)
    return h


def fuse_to_graph_like(g: Any) -> dict[int, int]:
    """Tier 2, in place: fuse every simple Z--Z edge, the smaller id surviving.
    Returns ``{fused-away id: surviving id}``, fully compressed."""
    survivors: dict[int, int] = {}
    boundary = set(g.inputs()) | set(g.outputs())

    def root(v: int) -> int:
        while v in survivors:
            v = survivors[v]
        return v

    def partner(v: int) -> int | None:
        if v in boundary or g.type(v) != VertexType.Z:
            return None
        for e in g.incident_edges(v):
            if g.edge_type(e) != EdgeType.SIMPLE:
                continue
            a, b = g.edge_st(e)
            other = b if a == v else a
            if other == v or other in boundary or g.type(other) != VertexType.Z:
                continue
            return other
        return None

    work = [v for v in g.vertices() if v not in boundary]
    while work:
        v = work.pop()
        if v not in g.vertex_set():
            continue
        other = partner(v)
        if other is None:
            continue
        keep, drop = (v, other) if v < other else (other, v)
        g.set_phase(keep, (g.phase(keep) + g.phase(drop)) % 2)
        etab: dict[tuple[int, int], list[int]] = {}
        for inc in list(g.incident_edges(drop)):
            a, b = g.edge_st(inc)
            end = b if a == drop else a
            if end in (drop, keep):
                continue
            key = (keep, end) if keep < end else (end, keep)
            slot = etab.setdefault(key, [0, 0])
            slot[0 if g.edge_type(inc) == EdgeType.SIMPLE else 1] += 1
        g.remove_vertex(drop)
        g.add_edge_table({k: (n[0], n[1]) for k, n in etab.items()})
        survivors[drop] = keep
        work.append(keep)
    return {v: root(v) for v in survivors}


def assert_injections_survive(g: Any, survivors: Mapping[int, int],
                              injections: Iterable[int]) -> None:
    """Refuse unless every injection still has its own non-Clifford home."""
    homes: dict[int, list[int]] = {}
    for v in sorted(int(x) for x in injections):
        homes.setdefault(survivors.get(v, v), []).append(v)
    merged = {h: vs for h, vs in homes.items() if len(vs) > 1}
    if merged:
        home, vs = sorted(merged.items())[0]
        raise FlowError(f"fusing merged injections {vs} into one vertex {home}; their "
                        f"angles would add and the order could not tell them apart")
    present = g.vertex_set()
    for home, vs in homes.items():
        if home not in present or not is_non_clifford(g.phase(home)):
            raise FlowError(f"injection {vs[0]} is no longer non-Clifford after fusing "
                            f"(it lives in {home}); its rotation would be invisible")


@dataclass
class Prepared:
    graph: Any
    tier: str
    flow: Any                       # (layer, corrections)
    original: frozenset             # every non-boundary vertex of the input (pyzx ids)
    survivors: dict = field(default_factory=dict)   # fused-away id -> surviving id
    lost: frozenset = frozenset()   # H-boxes folded into edges
    notes: tuple = ()

    def root(self, v: int) -> int:
        return self.survivors.get(v, v)


def prepare(g: Any, *, focus: bool, injections: Iterable[int] = (),
            max_vertices: int = MAX_VERTICES) -> Prepared:
    """Tier the diagram until the engine finds a Pauli flow, or refuse."""
    n = g.num_vertices()
    if n > max_vertices:
        raise FlowError(f"{n} vertices exceeds max_vertices={max_vertices}; gflow is "
                        f"~O(n^4) and its matrices O(n^2). Raise the cap deliberately.")
    boundary = set(g.inputs()) | set(g.outputs())
    original = frozenset(v for v in g.vertices() if v not in boundary)
    hboxes = frozenset(v for v in original if g.type(v) == VertexType.H_BOX)
    tees = frozenset(int(v) for v in injections)
    notes: list[str] = []

    def folded(tier: str, h: Any, survivors: Mapping[int, int]) -> frozenset:
        lost = frozenset(original - set(h.vertices()) - set(survivors))
        strays = lost - hboxes
        if strays:
            raise FlowError(f"{tier} lost {len(strays)} vertices that are not H-boxes "
                            f"({sorted(strays)[:8]}); the namespace no longer matches "
                            f"the schedule, so no ordering claim is made")
        return lost

    h = recolour(g)
    lost = folded(TIER_RECOLOUR, h, {})
    if lost:
        notes.append(f"tier 1 folded {len(lost)} H-box(es) into Hadamard edges")
    # gflow reads ADJACENCY only, never edge types: on a diagram with a plain
    # edge between two spiders it would return the flow of a different diagram
    # (one where that wire is a Hadamard edge). Tier 1 therefore stands only
    # when the recoloured diagram is already graph-like.
    plain = _plain_internal_edges(h)
    if plain == 0:
        found = ENGINE.gflow(h, pauli=True, focus=focus)
        if found is not None:
            return Prepared(h, TIER_RECOLOUR, found, original, {}, lost, tuple(notes))
    else:
        notes.append(f"tier 1 skipped: {plain} plain edge(s) between spiders remain after "
                     f"recolouring, and gflow would read them as Hadamard edges")

    h = recolour(g)
    survivors = fuse_to_graph_like(h)
    notes.append(f"tier 2 fused {len(survivors)} spiders into their neighbours to reach "
                 f"graph-like form; producers are dated by their whole group")
    lost = folded(TIER_FUSE, h, survivors)
    assert_injections_survive(h, survivors, tees)
    left = _plain_internal_edges(h)
    if left:
        raise FlowError(f"{left} plain edge(s) between spiders survive fusion; the "
                        f"diagram is not graph-like and its flow would be misread")
    found = ENGINE.gflow(h, pauli=True, focus=focus)
    if found is None:
        raise FlowError(f"no Pauli flow after tier 2 ({len(survivors)} spiders fused): "
                        f"this diagram admits no deterministic measurement order, so no "
                        f"ordering claim can be made about it")
    return Prepared(h, TIER_FUSE, found, original, dict(survivors), lost, tuple(notes))


# ------------------------------------------------------------------ relation
def _is_identity(g: Any, v: int) -> bool:
    """A phase-free degree-2 spider is a WIRE: nothing is measured there."""
    return g.phase(v) == 0 and len(list(g.neighbors(v))) == 2


def _odd(g: Any, S: set) -> set:
    count: dict[Any, int] = {}
    for s in S:
        for n in g.neighbors(s):
            count[n] = count.get(n, 0) + 1
    return {v for v, c in count.items() if c % 2 == 1}


@dataclass(frozen=True)
class Dependencies:
    """consumer -> {producers} on PREPARED ids."""
    to_injection: dict            # non-Clifford consumers -- these can FAIL
    to_clifford: dict             # Clifford consumers -- counted only
    sources: int
    non_clifford: frozenset


def dependency_edges(g: Any, flow: Any, *, non_clifford: Iterable[int],
                     wires: Iterable[int]) -> Dependencies:
    """Shelob's relation on the prepared graph.  ``wires``: the prepared vertices that stand
    for nothing but wire spiders of the diagram as drawn (``DatedZX.wires``); one of them
    that is still an identity here has no outcome and is skipped as a producer.  Any other
    vertex is a producer whatever it looks like after fusing: operations that cancel leave
    a phase-free two-legged spider whose outcomes still flip later rotations."""
    _layer, corr = flow
    boundary = set(g.inputs()) | set(g.outputs())
    measured = {v for v in g.vertices() if v not in boundary}
    nonclif = {v for v in non_clifford if v in measured}
    no_outcome = set(wires)
    to_inj: dict[int, set] = {}
    to_cl: dict[int, set] = {}
    for u in measured:
        gu = corr.get(u, set())
        if not gu or (u in no_outcome and _is_identity(g, u)):
            continue
        for v in ((set(gu) | _odd(g, set(gu))) & measured) - {u}:
            (to_inj if v in nonclif else to_cl).setdefault(v, set()).add(u)
    return Dependencies(to_inj, to_cl, len(measured), frozenset(nonclif))


def x_or_z(flow: Any, producer: int, consumer: int) -> str:
    """X if the consumer is in g(producer) (a sign flip), else Z (a pi shift)."""
    return "X" if consumer in set(flow[1].get(producer, set())) else "Z"


# ------------------------------------------------------------------ verdict
@dataclass
class Violation:
    producer: list          # original ids of the producer's fused group
    produced_after: int
    consumer: int           # original id
    injected_at: int
    margin: int             # injected_at - produced_after; <= 0 is the defect
    type: str               # "X" | "Z"

    @property
    def same_slot(self) -> bool:
        return self.margin == 0


@dataclass
class Result:
    verdict: str
    stem: str
    focus: bool
    engine: str = ""
    pyzx: str = PYZX_VERSION
    vertices: int = 0
    injections: int = 0
    tier: str = ""
    fused: int = 0
    folded: int = 0
    same_slot_ok: bool = True
    edges: int = 0
    satisfied: int = 0
    violated: int = 0               # broken under the rule this result was judged by
    violated_x: int = 0
    violated_z: int = 0
    same_slot: int = 0              # dependencies at margin 0, whichever rule judged them
    same_slot_x: int = 0
    verdict_strict: str = ""        # the verdict with same slot counted as a violation
    verdict_same_slot_ok: str = ""  # the verdict with same slot passing
    undated_producer: int = 0       # dependencies whose producer carries no date
    undated_consumer: int = 0       # dependencies whose consumer carries no injection date
    worst_margin: int | None = None
    clifford_stretch: int = 0       # dependencies onto Clifford consumers (absorbed)
    violations: list = field(default_factory=list)
    layers: dict = field(default_factory=dict)      # original id -> flow layer
    notes: tuple = ()
    why: str = ""                   # for INCONCLUSIVE
    # the exact question, filled only by ``check(..., exact=True)``: does ANY Pauli flow fit
    # the dates (EXACT_EXISTS / EXACT_NONE / EXACT_UNANSWERED)?  ``exact`` is under the rule
    # this result was judged by; the other two are both rules, as for ``verdict``
    exact: str = ""
    exact_strict: str = ""
    exact_same_slot_ok: str = ""
    exact_blocked: list = field(default_factory=list)   # under this result's rule: [original
    #                                 ids of a measured group with NO admissible correction
    #                                 set, "rotation" | "Clifford"]
    exact_why: str = ""             # for EXACT_UNANSWERED

    @property
    def ok(self) -> bool:
        # RESPECTS-dated-only is NOT ok: an undated producer or consumer is "reported,
        # never passed" (dated_zx.py), so a pass would cover less than it names
        return self.verdict in (RESPECTS, RESPECTS_SAME_SLOT, VACUOUS, NO_INJECTIONS)

    @property
    def broken(self) -> list:
        """The violations that count under this result's rule (same slot dropped when
        ``same_slot_ok``); ``violations`` keeps every margin <= 0 example."""
        return [v for v in self.violations if not (self.same_slot_ok and v.same_slot)]

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("violations", "layers")}
        d["notes"] = list(self.notes)
        d["violations"] = [dict(v.__dict__, same_slot=v.same_slot) for v in self.violations]
        d["layers"] = {str(k): v for k, v in self.layers.items()}
        return d


def check(dz: DatedZX, *, focus: bool = True, max_vertices: int = MAX_VERTICES,
          max_examples: int | None = None, same_slot_ok: bool = True,
          exact: bool = False) -> Result:
    """The whole check.  Never raises on a diagram it cannot judge: that is an
    INCONCLUSIVE result with the reason, so a batch can keep going.  ``same_slot_ok``
    picks the rule ``verdict`` is judged by; ``verdict_strict`` is always the strict one.

    ``exact`` also asks the stronger question (``order_flow``): fixing the order to the
    dates, does ANY Pauli flow fit -- not only the one extracted here?  ``verdict`` says
    whether the extracted flow is respected; ``Result.exact`` says whether a flow that
    would be respected exists at all.  It never changes ``verdict``."""
    res = Result(INCONCLUSIVE, dz.stem, focus, ENGINE.engine_name(),
                 vertices=len(dz.vertices), injections=len(dz.injections), notes=dz.notes,
                 same_slot_ok=same_slot_ok, verdict_strict=INCONCLUSIVE,
                 verdict_same_slot_ok=INCONCLUSIVE)
    try:
        dz, split = dz.split_adjacent_injections()
        if split:
            res.notes = tuple(res.notes) + (
                f"{split} plain edge(s) between consecutive rotations were given an "
                f"identity spider so each rotation keeps its own date",)
        g, o2n, n2o = dz.to_pyzx()
    except DatedZXError as exc:
        res.why = str(exc)
        return res
    inj_old = sorted(set(dz.injections) | set(dz.non_clifford()))
    try:
        prep = prepare(g, focus=focus, injections=[o2n[v] for v in inj_old],
                       max_vertices=max_vertices)
    except FlowError as exc:
        res.why = str(exc)
        return res
    res.tier, res.fused, res.folded = prep.tier, len(prep.survivors), len(prep.lost)
    res.notes = tuple(res.notes) + tuple(prep.notes)

    # who lives where after preparation, by ORIGINAL ids
    bnd = set(dz.inputs) | set(dz.outputs)
    members: dict[int, list[int]] = {}
    for v in dz.vertices:
        if v in bnd:
            continue
        members.setdefault(prep.root(o2n[v]), []).append(v)
    # a prepared vertex has no outcome only when EVERY spider fused into it was drawn as a wire
    drawn_wires = dz.wires()
    wire_homes = {home for home, vs in members.items() if all(v in drawn_wires for v in vs)}

    nonclif_new = {prep.root(o2n[v]) for v in inj_old}
    dep = dependency_edges(prep.graph, prep.flow, non_clifford=nonclif_new, wires=wire_homes)

    injection_in: dict[int, int] = {}
    for v in sorted(set(inj_old) | set(dz.non_clifford())):
        home = prep.root(o2n[v])
        if home in injection_in:
            res.why = "two injections share a prepared home; prepare() should have refused"
            return res
        injection_in[home] = v

    worst = None
    for home, producers in sorted(dep.to_injection.items()):
        u = injection_in.get(home)
        if u is None or u not in dz.injections:
            res.undated_consumer += len(producers)
            continue
        t_u = dz.injections[u]
        for p_home in sorted(producers):
            group = [v for v in members.get(p_home, ()) if v not in drawn_wires]
            ds = [dz.dates[v] for v in group if v in dz.dates]
            if not ds or len(ds) != len(group):
                # no date, or a measured member without one: never judged on the dated part only
                res.undated_producer += 1
                continue
            # a rotation's outcome exists no earlier than its own injection
            t_p = max(ds + [dz.injections[v] for v in group if v in dz.injections])
            res.edges += 1
            margin = t_u - t_p
            if margin >= 1:
                res.satisfied += 1
                continue
            xz = x_or_z(prep.flow, p_home, home)
            if margin == 0:
                res.same_slot += 1
                res.same_slot_x += xz == "X"
            if margin == 0 and same_slot_ok:
                res.satisfied += 1
            else:
                res.violated += 1
                if xz == "X":
                    res.violated_x += 1
                else:
                    res.violated_z += 1
                worst = margin if worst is None else min(worst, margin)
            if max_examples is None or len(res.violations) < max_examples:
                res.violations.append(Violation(sorted(members[p_home]), t_p, u, t_u,
                                                margin, xz))
    res.worst_margin = worst
    res.clifford_stretch = sum(len(s) for s in dep.to_clifford.values())
    layer = prep.flow[0]
    res.layers = {v: int(layer[home]) for home, vs in members.items()
                  if home in layer for v in vs}

    # both rules' counts: ``early`` is margin < 0 only, strict adds same slot back
    early_x = res.violated_x - (0 if same_slot_ok else res.same_slot_x)
    early = res.violated - (0 if same_slot_ok else res.same_slot)
    res.verdict_same_slot_ok = _verdict(res, early_x, early, inj_old,
                                        same_slot_passed=res.same_slot)
    res.verdict_strict = _verdict(res, early_x + res.same_slot_x, early + res.same_slot,
                                  inj_old, same_slot_passed=0)
    res.verdict = res.verdict_same_slot_ok if same_slot_ok else res.verdict_strict
    if exact:
        _exact(res, dz, prep, o2n, members, wire_homes, inj_old)
    return res


def _exact(res: Result, dz: DatedZX, prep: Prepared, o2n: Mapping[int, int],
           members: Mapping[int, list], wire_homes: set, inj_old: list) -> None:
    """Fill ``res.exact*``: does ANY Pauli flow fit the dates?  The standard Pauli-flow
    conditions (``order_flow``, Pauli vertices constrained by the order like every other),
    one linear system per measured vertex, so the answer is exact for the prepared diagram.

    Dates, as the dependency check reads them: a group's outcome exists after its LAST dated
    member; a rotation is consumed at its own injection; a group of nothing but drawn wires
    has no outcome, so it precedes everything and no correction may flip it.  A measured
    group or a rotation with no date leaves the question without an answer, and that is
    what is reported -- never an answer over the dated part only."""
    res.exact = res.exact_strict = res.exact_same_slot_ok = EXACT_UNANSWERED
    drawn_wires = dz.wires()
    produced: dict[int, float] = {}
    undated = 0
    for home, vs in members.items():
        if home in wire_homes:
            produced[home] = float("-inf")
            continue
        group = [v for v in vs if v not in drawn_wires]
        ds = [dz.dates[v] for v in group if v in dz.dates]
        if ds and len(ds) == len(group):
            produced[home] = max(ds + [dz.injections[v] for v in group if v in dz.injections])
        else:
            undated += 1
    no_injection = [v for v in inj_old if v not in dz.injections]
    if undated or no_injection:
        res.exact_why = (f"{undated} measured spider group(s) carry no date and "
                         f"{len(no_injection)} rotation(s) no injection date; whether a "
                         f"flow fits an order with holes in it is not a question with an answer")
        return
    injected = {prep.root(o2n[v]): dz.injections[v] for v in inj_old}
    found = {}
    for strict in (True, False):
        found[strict] = order_flow.check(prep.graph, produced, injected, strict=strict,
                                         exempt_pauli=False, hint=prep.flow[1])
    res.exact_strict = EXACT_EXISTS if found[True].exists else EXACT_NONE
    res.exact_same_slot_ok = EXACT_EXISTS if found[False].exists else EXACT_NONE
    res.exact = res.exact_same_slot_ok if res.same_slot_ok else res.exact_strict
    mine = found[not res.same_slot_ok]
    res.exact_blocked = [[sorted(members[u]), "rotation" if label == "XY" else "Clifford"]
                         for u, label in sorted(mine.infeasible.items())]


def _verdict(res: Result, violated_x: int, violated: int, inj_old: list,
             *, same_slot_passed: int) -> str:
    if violated_x:
        return VIOLATES_X
    if violated:
        return VIOLATES_Z
    if not inj_old:
        return NO_INJECTIONS
    if res.edges == 0 and res.undated_producer == 0 and res.undated_consumer == 0:
        return VACUOUS
    if res.undated_producer or res.undated_consumer:
        return RESPECTS_DATED
    return RESPECTS_SAME_SLOT if same_slot_passed else RESPECTS
