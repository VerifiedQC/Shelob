"""The verifier's only input: a DATED ZX DIAGRAM.

A ZX diagram whose every spider carries the slot of the schedule in which it is
realised, plus the set of NON-CLIFFORD spiders and the slot each one's rotation
is applied in.  That is all the verifier needs, and it is all the verifier is
ever told: which compiler produced the diagram is a line of provenance, never
a branch in the code.

The file form is ``gen_zx_verify.dated_zx`` schema 1::

    {
      "format": "gen_zx_verify.dated_zx", "schema_version": 1,
      "stem": "...", "source": "...", "n_slices": 14,
      "vertices": {"<id>": {"colour": "Z"|"X"|"B", "phase": "7/4",
                            "t": 4, "q": 2, "kind": "merge", "label": "..."}},
      "edges":    [[a, b, "S"|"H"], ...],
      "inputs":   [ids], "outputs": [ids],
      "dates":      {"<id>": slot},   # when the vertex's outcome exists (producer side);
                                      # a vertex left out is an UNDATED producer
      "injections": {"<id>": slot},   # non-Clifford vertices: when the rotation is applied;
                                      # one left out is an UNDATED consumer (reported, never passed)
      "provenance": {...}, "caveats": [...], "notes": [...]
    }

Phases are fractions of pi.  ``B`` is an open boundary and must be an input or
an output; anything else with colour ``B`` is refused, because a vertex the
verifier cannot classify would silently change which qubits are measured.

The diagram is taken exactly as the translator drew it, because the whole
point is to judge the diagram the schedule realises.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

FORMAT = "gen_zx_verify.dated_zx"
SCHEMA_VERSION = 1
COLOURS = ("Z", "X", "B")


class DatedZXError(ValueError):
    """The input is not a dated ZX diagram this verifier can judge, and why."""


def parse_phase(p: Any) -> Fraction:
    """A phase as a Fraction of pi; refuses rather than guessing."""
    if p is None or p == "":
        return Fraction(0)
    if isinstance(p, Fraction):
        return p % 2
    if isinstance(p, bool):
        raise DatedZXError(f"phase {p!r} is a boolean")
    if isinstance(p, int):
        return Fraction(p) % 2
    if isinstance(p, float):
        raise DatedZXError(f"phase {p!r} is a float; phases must be exact fractions of pi")
    if isinstance(p, dict) and "$frac" in p:
        return Fraction(str(p["$frac"])) % 2
    try:
        return Fraction(str(p)) % 2
    except (ValueError, ZeroDivisionError) as exc:
        raise DatedZXError(f"unreadable phase {p!r}") from exc


def is_non_clifford(phase: Fraction) -> bool:
    """True unless the phase is a multiple of pi/2."""
    return (phase % Fraction(1, 2)) != 0


@dataclass
class Vertex:
    colour: str          # "Z" | "X" | "B"
    phase: Fraction      # units of pi
    t: int               # the slot it is realised in (for the picture)
    q: int               # a vertical coordinate for the picture
    kind: str = ""
    label: str = ""
    ref: int | None = None   # the translator's own id for this spider, for cross-checks


@dataclass
class DatedZX:
    stem: str
    source: str
    n_slices: int
    vertices: dict[int, Vertex] = field(default_factory=dict)
    edges: set[tuple[int, int]] = field(default_factory=set)
    hadamard: set[tuple[int, int]] = field(default_factory=set)
    inputs: list[int] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    dates: dict[int, int] = field(default_factory=dict)       # producer side
    injections: dict[int, int] = field(default_factory=dict)  # consumer side
    provenance: dict = field(default_factory=dict)
    caveats: tuple = ()
    notes: tuple = ()

    # ----------------------------------------------------------- building
    def add(self, colour: str, phase: Fraction, t: int, q: int, kind: str = "",
            label: str = "", vid: int | None = None, ref: int | None = None) -> int:
        if vid is None:
            vid = max(self.vertices, default=-1) + 1
        if vid in self.vertices:
            raise DatedZXError(f"vertex {vid} added twice")
        if colour not in COLOURS:
            raise DatedZXError(f"vertex {vid}: colour {colour!r} is not Z, X or B")
        self.vertices[vid] = Vertex(colour, phase % 2, int(t), int(q), kind, label, ref)
        self.dates[vid] = int(t)
        return vid

    def link(self, a: int, b: int, hadamard: bool = False) -> None:
        if a == b:
            raise DatedZXError(f"self-loop on vertex {a}")
        key = (a, b) if a < b else (b, a)
        if key in self.edges:
            # two plain edges between spiders are a parity, as are two Hadamard
            # edges; a ZX graph here carries at most one edge per pair, so
            # refuse rather than silently merge them
            raise DatedZXError(f"edge {key} added twice")
        self.edges.add(key)
        if hadamard:
            self.hadamard.add(key)

    def neighbours(self, v: int) -> set[int]:
        return {b if a == v else a for (a, b) in self.edges if v in (a, b)}

    def non_clifford(self) -> list[int]:
        bnd = set(self.inputs) | set(self.outputs)
        return sorted(v for v, x in self.vertices.items()
                      if v not in bnd and x.colour != "B" and is_non_clifford(x.phase))

    def wires(self) -> set[int]:
        """The spiders that are WIRES as drawn: phase-free, with exactly two legs.  Such a
        spider is the identity, nothing is measured there, and it has no outcome.  This is
        read off the diagram the translator drew, spider by spider -- never off a fused
        group, where two operations that cancel (two CNOTs in a row) also leave a
        phase-free two-legged spider and still have their outcomes."""
        degree: dict[int, int] = {}
        for (a, b) in self.edges:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        return {v for v, x in self.vertices.items()
                if x.colour != "B" and x.phase == 0 and degree.get(v, 0) == 2}

    # ----------------------------------------------------------- validity
    def validate(self) -> None:
        """Refuse anything the verifier would otherwise have to guess about."""
        bnd = set(self.inputs) | set(self.outputs)
        if set(self.inputs) & set(self.outputs):
            raise DatedZXError("a vertex is both an input and an output")
        for v in bnd:
            if v not in self.vertices:
                raise DatedZXError(f"boundary vertex {v} does not exist")
            if self.vertices[v].colour != "B":
                raise DatedZXError(f"input/output vertex {v} is coloured "
                                   f"{self.vertices[v].colour!r}, not B")
            if len(self.neighbours(v)) != 1:
                raise DatedZXError(f"boundary vertex {v} has degree "
                                   f"{len(self.neighbours(v))}, not 1")
        for v, x in self.vertices.items():
            if x.colour == "B" and v not in bnd:
                raise DatedZXError(
                    f"vertex {v} ({x.label!r}) is coloured B but is neither an input "
                    f"nor an output; a magic port or a prep must be drawn as a spider")
        for v in self.dates:
            if v not in self.vertices:
                raise DatedZXError(f"date given for a missing vertex {v}")
        for (a, b) in self.edges:
            if a not in self.vertices or b not in self.vertices:
                raise DatedZXError(f"edge {(a, b)} names a missing vertex")
        for v, t in self.injections.items():
            if v not in self.vertices or v in bnd:
                raise DatedZXError(f"injection {v} is not an internal vertex")
            if not is_non_clifford(self.vertices[v].phase):
                raise DatedZXError(f"injection {v} carries the Clifford phase "
                                   f"{self.vertices[v].phase}; it is not a rotation "
                                   f"whose sign could depend on anything")
        # a non-Clifford vertex with no injection date is allowed in the file (a
        # translator may be unable to date it); the verifier reports every
        # dependency onto it as UNDATED and never counts it as satisfied

    # ----------------------------------------------------------- canonical
    def split_adjacent_injections(self) -> tuple["DatedZX", int]:
        """A copy in which every plain edge from a NON-CLIFFORD spider to a
        same-colour spider goes through a fresh phase-0 spider of that colour on
        two Hadamard edges (H.H = identity: the map is unchanged).  Fusion would
        otherwise merge the rotation with its same-colour neighbours -- two
        rotations on one wire into one spider with one angle and no order, or a
        rotation into a Clifford spider -- and the injection would lose its own
        vertex and date.  The new spider is a wire: never a producer, Clifford."""
        out = DatedZX.from_json(self.to_json())
        n = 0
        for (a, b) in sorted(self.edges):
            if (a, b) in self.hadamard:
                continue
            xa, xb = self.vertices[a], self.vertices[b]
            if xa.colour != xb.colour or xa.colour == "B":
                continue
            if not (is_non_clifford(xa.phase) or is_non_clifford(xb.phase)):
                continue
            out.edges.discard((a, b))
            w = out.add(xa.colour, Fraction(0), max(xa.t, xb.t), xa.q, "wire",
                        f"identity between v{a} and v{b}")
            out.dates.pop(w, None)
            out.link(a, w, hadamard=True)
            out.link(w, b, hadamard=True)
            n += 1
        return out, n

    # ----------------------------------------------------------- file form
    def to_json(self) -> dict:
        return {
            "format": FORMAT, "schema_version": SCHEMA_VERSION,
            "stem": self.stem, "source": self.source, "n_slices": self.n_slices,
            "vertices": {str(v): {"colour": x.colour, "phase": str(x.phase), "t": x.t,
                                  "q": x.q, "kind": x.kind, "label": x.label,
                                  **({"ref": x.ref} if x.ref is not None else {})}
                         for v, x in sorted(self.vertices.items())},
            "edges": [[a, b, "H" if (a, b) in self.hadamard else "S"]
                      for (a, b) in sorted(self.edges)],
            "inputs": list(self.inputs), "outputs": list(self.outputs),
            "dates": {str(v): t for v, t in sorted(self.dates.items())},
            "injections": {str(v): t for v, t in sorted(self.injections.items())},
            "provenance": dict(self.provenance),
            "caveats": list(self.caveats), "notes": list(self.notes),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, d: dict) -> "DatedZX":
        if d.get("format") != FORMAT:
            raise DatedZXError(f"not a dated ZX file: format={d.get('format')!r}, "
                               f"expected {FORMAT!r}")
        if d.get("schema_version") != SCHEMA_VERSION:
            raise DatedZXError(f"schema_version {d.get('schema_version')!r}; this verifier "
                               f"reads {SCHEMA_VERSION} only")
        dz = cls(str(d.get("stem", "?")), str(d.get("source", "?")), int(d.get("n_slices", 0)))
        for k, x in d["vertices"].items():
            dz.add(str(x["colour"]), parse_phase(x.get("phase")), int(x.get("t", 0)),
                   int(x.get("q", 0)), str(x.get("kind", "")), str(x.get("label", "")),
                   vid=int(k), ref=(int(x["ref"]) if x.get("ref") is not None else None))
        for e in d["edges"]:
            a, b, kind = int(e[0]), int(e[1]), str(e[2]).upper()
            if kind not in ("S", "H"):
                raise DatedZXError(f"edge {e}: kind must be S or H")
            dz.link(a, b, hadamard=(kind == "H"))
        dz.inputs = [int(v) for v in d.get("inputs", [])]
        dz.outputs = [int(v) for v in d.get("outputs", [])]
        if "dates" not in d:
            raise DatedZXError("no 'dates' table: a dated ZX file must say when each outcome "
                               "exists; nothing is dated from the layout")
        dz.dates = {int(k): int(t) for k, t in d["dates"].items()}
        dz.injections = {int(k): int(t) for k, t in d.get("injections", {}).items()}
        dz.provenance = dict(d.get("provenance", {}))
        dz.caveats = tuple(d.get("caveats", ()))
        dz.notes = tuple(d.get("notes", ()))
        dz.validate()
        return dz

    @classmethod
    def load(cls, path: str | Path) -> "DatedZX":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    # ----------------------------------------------------------- to pyzx
    def to_pyzx(self):
        """A pyzx graph plus ``old -> new`` and ``new -> old`` id maps (pyzx renumbers)."""
        import pyzx as zx
        from pyzx.utils import EdgeType, VertexType
        self.validate()
        g = zx.Graph()
        old2new: dict[int, int] = {}
        bnd = set(self.inputs) | set(self.outputs)
        for v, x in sorted(self.vertices.items()):
            ty = (VertexType.BOUNDARY if v in bnd
                  else VertexType.Z if x.colour == "Z" else VertexType.X)
            old2new[v] = g.add_vertex(ty, phase=x.phase, qubit=x.q, row=x.t)
        for (a, b) in sorted(self.edges):
            g.add_edge((old2new[a], old2new[b]),
                       EdgeType.HADAMARD if (a, b) in self.hadamard else EdgeType.SIMPLE)
        g.set_inputs(tuple(old2new[v] for v in self.inputs))
        g.set_outputs(tuple(old2new[v] for v in self.outputs))
        return g, old2new, {n: o for o, n in old2new.items()}
