"""Shelob -> dated ZX, from the standard schedule alone.

INPUT.  ``<ir-dir>/spiders_standard_schedule/<stem>.json``, schema 8 or 9
(9 renamed the per-timestep ``far_merges`` key to ``concluding_merges``; same entries).
The compiler's RAW schedule, ``<ir-dir>/spiders_schedule/<stem>.json``, is accepted too:
it is converted to the standard one in memory first, by a copy of the compiler's own
``shelob to_standard`` code (``to_standard/``), so no export step is needed.  Nothing
else: no IR, no ``zx_model/``, no raw schedule.

THE CONSTRUCTION is spider-level.  Every record of the schedule names the ZX
VERTEX it realises (``vertex``), so the diagram is read straight off the
records and the lives:

  * each distinct ``vertex`` is one spider.  Its colour is the record's
    ``basis`` (a Z spider is realised by a Z-type merge, and where a line
    carries a pending Hadamard the schedule already records the conjugated
    basis -- the frame is paid at the output, see ``hadamard_frame``).  A phase
    record puts its angle on the spider (leaf) or on a tip spider joined to it
    (gadget, ``angle_basis`` / ``tip_vertex``);
  * every patch LIFE is a wire.  The records touching a life are the spiders
    that wire passes through, so consecutive distinct vertices on a life are
    joined by a plain edge.  Their order on the wire is the order of their
    SPIDERS, not of their records: a far-merge record is the second section of
    a leg whose owner spider committed one or more slices earlier, and the
    router lets it share a slice (and a qubit) with the hub merge of a LATER
    spider -- so the records on a life are ordered by the first slice any
    record named their spider's hub vertex (a merge: its spider's hub; a far
    merge: its owner's hub; a phase: its own slice), then by slice, then
    merges before far merges before phases.  Two spiders first seen in the same
    slice never share a qubit in a slice (the router merges one spider per
    patch per slice), so the key is total where it matters; a wire that would
    still cross a seam edge twice is refused rather than drawn.  The life
    starts at an input boundary
    or a prep (a one-legged spider of the conjugate colour: |0> is an X
    spider), and ends at an output boundary or a readout (likewise);
  * a merge or far-merge record whose vertex is NOT its operation's hub vertex
    realises the EDGE hub--vertex: a plain edge, or a Hadamard edge when the
    seam is a ``wall``.  A record whose vertex IS the hub (the patch fuses into
    the spider) contributes a wire through the hub, and its wall, if any, sits
    on the wire edge entering it;
  * ``hadamard_frame.lines`` puts a Hadamard on the edge into that line's OUTPUT
    boundary.  The frame is owed where the line is delivered and nowhere else: a
    life of the line that ends in a READOUT (an earlier life, ``--cut-lives``) keeps
    a plain edge, because the frame restarts at every patch life and the recorded
    readout basis is already the one that fuses into the life's last spider.

The kept cell of a far merge, its split sign, its readout: all of that is the
hub spider's own machinery (de Beaudrap-Horsman realise one spider by several
merges), and it is NOT drawn -- drawing it as extra spiders changed the map
(a kept-cell readout capped the hub with the wrong colour and became a
projector).  Its outcomes land on the spider's DATE instead:

DATES.  A vertex is dated at the LAST slice of any record naming it (a spider
realised in pieces yields its outcome when the last piece lands -- Shelob's
own ``Span`` rule).  A rotation is dated at its phase record's slice.

Checked against the saved ``zx_model`` by tensor on small circuits
(``controls.py tensor``).

REFUSALS: schema not 8 or 9; ``*_errored.json``; a record naming a chip qubit with no
live life at that slice; a record with no ``vertex``; an unparseable angle; a
non-empty ``hadamard_frame.boundary`` (semantics not recorded here).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from dated_zx import DatedZX
from model import CONJUGATE, Refusal

from . import to_standard

NAME = "shelob"
DESCRIPTION = "Shelob standard lattice-surgery schedule (spiders_standard_schedule, schema 8 or 9, or the raw spiders_schedule)"
GLOB = "spiders_standard_schedule/*.json"
#: 9 renamed the per-timestep ``far_merges`` key to ``concluding_merges``; same entries
SCHEMAS = (8, 9)

_SUFFIX = re.compile(r"_c\d+$")


def base_name(op: str) -> str:
    return _SUFFIX.sub("", str(op))


def parse_angle(text, where: str) -> Fraction:
    try:
        return Fraction(str(text)) % 2
    except (ValueError, ZeroDivisionError) as exc:
        raise Refusal(f"{where}: unreadable angle {text!r}") from exc


def detect(path: Path) -> bool:
    p = Path(path)
    if p.suffix != ".json" or not p.is_file() or p.stem.endswith("_errored"):
        return False
    try:
        head = p.read_text(encoding="utf-8", errors="replace")[:2000]
    except OSError:
        return False
    if p.parent.name == to_standard.RAW_DIR_NAME and '"timesteps"' in head:
        return True
    return any(f'"schema_version": {n}' in head for n in SCHEMAS) and '"lives"' in p.read_text(encoding="utf-8")[:200000]


@dataclass
class _Life:
    key: tuple
    q: int
    line: str
    start: dict
    end: dict


def _load(path: Path) -> dict:
    p = Path(path)
    if p.stem.endswith("_errored"):
        raise Refusal(f"{p.name}: the router wrote this name for a route that did not "
                      f"finish; a partial schedule has no verdict")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refusal(f"{p.name}: not readable as JSON ({exc})") from exc
    if to_standard.is_raw(doc):
        # the lives the compiler recorded must fit inside the timesteps that are here:
        # the conversion below re-derives the lives from those timesteps, so a document
        # with its last timesteps missing would otherwise convert cleanly
        steps = doc.get("timesteps")
        last_raw = len(steps) - 1 if isinstance(steps, list) else -1
        for life in (doc.get("lives") or ()):
            for side in ("start", "end"):
                t = ((life.get(side) or {}) if isinstance(life, dict) else {}).get("t")
                if t is not None and int(t) > last_raw:
                    raise Refusal(f"{p.name}: a life of q{life.get('q')} has its {side} at t={t}, "
                                  f"after the last timestep (t={last_raw}): a truncated schedule "
                                  f"has no verdict")
        # the compiler's raw schedule: build the standard one from it, as
        # ``shelob to_standard`` would, without writing it
        try:
            doc = to_standard.standard_from_raw(doc, qasm_file=f"{p.stem}.qasm", label=p.name)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise Refusal(f"{p.name}: a raw Shelob schedule that could not be converted to "
                          f"the standard schedule ({type(exc).__name__}: {exc})") from exc
    if not isinstance(doc, dict) or "schedule" not in doc:
        raise Refusal(f"{p.name}: no 'schedule' key; is this a spiders_standard_schedule file?")
    if doc.get("schema_version") not in SCHEMAS:
        raise Refusal(f"{p.name}: schema_version {doc.get('schema_version')!r}, this translator "
                      f"reads {' or '.join(map(str, SCHEMAS))} (older files lack vertex ids and lives)")
    if "lives" not in doc:
        raise Refusal(f"{p.name}: no 'lives' table")
    slices = doc["schedule"]
    count = doc.get("time_step_count")
    if count is not None and int(count) != len(slices):
        raise Refusal(f"{p.name}: time_step_count {count} but {len(slices)} slice(s): a "
                      f"truncated schedule has no verdict")
    last = len(slices) - 1
    for life in doc["lives"]:
        end = (life.get("end") or {}).get("t")
        if end is not None and int(end) > last:
            raise Refusal(f"{p.name}: a life of q{life.get('q')} ends at t={end}, after the last "
                          f"slice (t={last}): a truncated schedule has no verdict")
    for s in slices:
        if "concluding_merges" in s and "far_merges" in s:
            raise Refusal(f"{p.name}: a slice carries both 'concluding_merges' (schema 9) and "
                          f"'far_merges' (schema 8)")
    return doc


def translate_dated(path: Path) -> DatedZX:
    p = Path(path)
    doc = _load(p)
    stem = p.stem
    slices = doc["schedule"]
    hf = doc.get("hadamard_frame") or {}
    if hf.get("boundary"):
        raise Refusal(f"{stem}: hadamard_frame.boundary = {hf['boundary']!r}; this "
                      f"translator does not know where those Hadamards sit")

    lives: list[_Life] = []
    for lf in doc["lives"]:
        lives.append(_Life((int(lf["q"]), str(lf["line"]), int(lf["life"])), int(lf["q"]),
                           str(lf["line"]), dict(lf["start"]), dict(lf["end"])))
    at: dict[tuple[int, int], _Life] = {}
    for lf in lives:
        for t in range(int(lf.start["t"]), int(lf.end["t"]) + 1):
            if (lf.q, t) in at:
                raise Refusal(f"{stem}: two lives of q{lf.q} overlap at t={t}")
            at[(lf.q, t)] = lf

    def life_at(q: int, t: int) -> _Life:
        hit = at.get((q, t))
        if hit is None:
            raise Refusal(f"{stem}: a record at t={t} names chip qubit q{q}, but no patch "
                          f"life covers that slice")
        return hit

    dz = DatedZX(stem, f"{NAME}: {DESCRIPTION}", len(slices))
    colour: dict[int, str] = {}
    phase: dict[int, Fraction] = {}
    label: dict[int, str] = {}
    first_q: dict[int, int] = {}
    first_t: dict[int, int] = {}
    last_t: dict[int, int] = {}
    injections: dict[int, int] = {}
    # per life: (t, order, vertex, wall_into, owner hub vertex or None); the
    # owner's first slice is the primary sort key when the chain is built
    on_wire: dict[tuple, list[tuple[int, int, int, bool, int | None]]] = {lf.key: [] for lf in lives}
    seam_edges: dict[tuple[int, int], bool] = {}   # (a, b) -> hadamard
    hub_vertex: dict[str, int] = {}

    def vertex_of(rec: dict, where: str) -> int:
        v = rec.get("vertex")
        if v is None:
            raise Refusal(f"{stem}: {where} names no ZX vertex; a schema-8 record must")
        return int(v)

    def place(v: int, col: str, t: int, q: int, lab: str) -> None:
        if v in colour and colour[v] != col:
            raise Refusal(f"{stem}: vertex {v} is recorded as both {colour[v]} and {col} "
                          f"({label[v]!r} vs {lab!r})")
        colour.setdefault(v, col)
        label.setdefault(v, lab)
        first_q.setdefault(v, q)
        first_t[v] = min(first_t.get(v, t), t)
        last_t[v] = max(last_t.get(v, t), t)

    def seam(a: int, b: int, hadamard: bool) -> None:
        if a == b:
            return
        key = (a, b) if a < b else (b, a)
        if key in seam_edges and seam_edges[key] != hadamard:
            raise Refusal(f"{stem}: edge {key} is recorded both walled and plain")
        seam_edges[key] = hadamard

    for t, s in enumerate(slices):
        groups: dict[str, list[dict]] = {}
        for m in s.get("merges", []):
            groups.setdefault(str(m["spider"]), []).append(m)
        for op, entries in groups.items():
            name = base_name(op)
            hub = next((m for m in entries if m.get("hub")), entries[0])
            hv = vertex_of(hub, f"merge {op} at t={t}")
            hub_vertex.setdefault(name, hv)
            hv = hub_vertex[name]
            for m in entries:
                q = int(m["q"])
                lf = life_at(q, t)
                v = vertex_of(m, f"merge {op} q{q} at t={t}")
                place(v, str(m["basis"]), t, q, f"{op} q{q}")
                wall = bool(m.get("wall"))
                if v != hv:
                    seam(hv, v, wall)
                    on_wire[lf.key].append((t, 0, v, False, hv))
                else:
                    on_wire[lf.key].append((t, 0, v, wall, hv))

        for fm in s.get("concluding_merges", s.get("far_merges", [])):
            op = str(fm["corridor_op"])
            owner = base_name(str(fm["spider"]))
            mtype = str(fm["basis"])
            walled = bool(fm.get("wall"))
            hv = hub_vertex.get(owner)
            if hv is None:
                raise Refusal(f"{stem}: far merge {op} at t={t} extends {owner}, which has "
                              f"no hub merge on record")
            last_t[hv] = max(last_t.get(hv, t), t)   # the kept cell is the hub's spider
            if fm.get("group_targets"):
                bases = fm.get("bases") or {}
                verts = fm.get("vertices") or {}
                tq = [int(x) for x in fm["group_targets"]]
            else:
                bases, verts, tq = {}, {}, [int(fm["q"])]
            for q in tq:
                lf = life_at(q, t)
                tb = str(bases.get(str(q), mtype))
                v = verts.get(str(q)) if verts else fm.get("vertex")
                if v is None:
                    raise Refusal(f"{stem}: far merge {op} q{q} at t={t} names no vertex")
                v = int(v)
                place(v, tb, t, q, f"{op} q{q}")
                if v != hv:
                    seam(hv, v, walled)
                    on_wire[lf.key].append((t, 1, v, False, hv))
                else:
                    on_wire[lf.key].append((t, 1, v, walled, hv))

        for ph in s.get("phases", []):
            op = str(ph["spider"])
            q = int(ph["q"])
            lf = life_at(q, t)
            angle = parse_angle(ph["angle"], f"{stem} {op} at t={t}")
            v = vertex_of(ph, f"phase {op} at t={t}")
            place(v, str(ph["basis"]), t, q, f"{op} q{q}")
            if ph.get("angle_basis"):
                tip = ph.get("tip_vertex")
                if tip is None:
                    raise Refusal(f"{stem}: gadget {op} at t={t} names no tip_vertex")
                tip = int(tip)
                place(tip, str(ph["angle_basis"]), t, q, f"{op} tip")
                phase[tip] = (phase.get(tip, Fraction(0)) + angle) % 2
                seam(v, tip, False)
                if angle % Fraction(1, 2) != 0:
                    injections[tip] = t
            else:
                phase[v] = (phase.get(v, Fraction(0)) + angle) % 2
                if angle % Fraction(1, 2) != 0:
                    injections[v] = t
            on_wire[lf.key].append((t, 2, v, False, None))

    # every spider, then every wire
    for v in sorted(colour):
        dz.add(colour[v], phase.get(v, Fraction(0)), last_t[v], first_q[v],
               "tip" if v in injections and label[v].endswith("tip") else "spider",
               label[v], vid=v, ref=v)
    for (a, b), h in sorted(seam_edges.items()):
        dz.link(a, b, hadamard=h)

    hframe = {str(k): int(n) for k, n in (hf.get("lines") or {}).items()}
    inputs: list[int] = []
    outputs: list[int] = []
    next_id = max(colour, default=-1) + 1
    for lf in lives:
        chain: list[tuple[int, bool]] = []
        # start
        sk = str(lf.start.get("kind"))
        slot = str(lf.start.get("slot", lf.line)).lstrip("q")
        if sk == "input":
            b = dz.add("B", Fraction(0), int(lf.start["t"]), lf.q, "input",
                       f"in q{slot}" if slot.isdigit() else f"in {slot}",
                       vid=next_id, ref=lf.start.get("vertex")); next_id += 1
            inputs.append(b)
            chain.append((b, False))
        elif sk == "prep":
            basis = lf.start.get("basis")
            if basis not in ("X", "Z"):
                raise Refusal(f"{stem}: life {lf.key} is prepared with no basis recorded")
            b = dz.add(CONJUGATE[basis], Fraction(0), int(lf.start["t"]), lf.q, "prep",
                       f"prep {basis} q{lf.q}", vid=next_id); next_id += 1
            chain.append((b, False))
        else:
            raise Refusal(f"{stem}: life {lf.key} starts with kind {sk!r}")
        # the records on the wire, in the order of their spiders (see the
        # module docstring): a far merge's leg belongs to a spider that
        # committed earlier than a hub merge sharing its slice
        def wire_key(entry):
            t, o, v, _wall, owner = entry
            return (t if owner is None else first_t[owner], t, o, v)
        for (_t, _o, v, wall, _owner) in sorted(on_wire[lf.key], key=wire_key):
            if chain and chain[-1][0] == v:
                continue
            chain.append((v, wall))
        if len(chain) == 1 and lf.start.get("kind") == "input" and lf.end.get("kind") == "output":
            # an untouched line: a wire, drawn as one identity spider so the
            # diagram never joins two boundaries directly (pyzx cannot contract that)
            w = dz.add("Z", Fraction(0), int(lf.start["t"]), lf.q, "wire",
                       f"wire q{lf.q}", vid=next_id); next_id += 1
            chain.append((w, False))
        # end
        ek = str(lf.end.get("kind"))
        slot = str(lf.end.get("slot", lf.line)).lstrip("q")
        if ek == "output":
            b = dz.add("B", Fraction(0), int(lf.end["t"]), lf.q, "output",
                       f"out q{slot}" if slot.isdigit() else f"out {slot}",
                       vid=next_id, ref=lf.end.get("vertex")); next_id += 1
            outputs.append(b)
            chain.append((b, bool(hframe.get(lf.line, 0) % 2)))
        elif ek == "readout":
            basis = lf.end.get("basis")
            if basis not in ("X", "Z"):
                raise Refusal(f"{stem}: life {lf.key} is read out with no basis recorded")
            b = dz.add(CONJUGATE[basis], Fraction(0), int(lf.end["t"]), lf.q, "readout",
                       f"readout {basis} q{lf.q}", vid=next_id); next_id += 1
            # plain, whatever the line's frame says: ``hadamard_frame`` is owed at the
            # line's output, not at the readout of one of its earlier lives (a Hadamard
            # here turned the readout into a projector and the diagram lost its flow)
            chain.append((b, False))
        else:
            raise Refusal(f"{stem}: life {lf.key} ends with kind {ek!r}")
        for (u, _w), (v, w) in zip(chain, chain[1:]):
            key = (u, v) if u < v else (v, u)
            if key in dz.edges:
                raise Refusal(f"{stem}: wire edge {key} on life {lf.key} duplicates a seam edge")
            dz.link(u, v, hadamard=w)

    dz.inputs, dz.outputs = inputs, outputs
    # boundaries in logical slot order (the tensor's qubit order)
    def slot_key(v):
        m = re.match(r"^(?:in|out) q(\d+)$", dz.vertices[v].label)
        return (0, int(m.group(1))) if m else (1, v)
    dz.inputs.sort(key=slot_key)
    dz.outputs.sort(key=slot_key)
    dz.injections = injections
    dz.provenance = {"translator": NAME, "file": str(p), "schema_version": doc["schema_version"],
                     "slices": len(slices), "lives": len(lives),
                     "spiders": len(colour), "seam_edges": len(seam_edges)}
    dz.caveats = ("the diagram is the one the schedule's records name; the kept cells, "
                  "split signs and readouts of far merges are the hub spider's own "
                  "machinery and land on its date, not as extra spiders",)
    dz.validate()
    return dz
