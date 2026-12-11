"""External geometry judge: a routed schedule read by tqec.

E1 (``verify_zx``, the in-house schedule -> ZX check) decides what a routed geometry does
with Shelob's own rules -- ``owner_windows`` / ``concluding_windows`` and the assumptions they print.  This
module hands that step to tqec: the schedule becomes a tqec ``BlockGraph`` (one cube per
patch slice or merge-material cell, one pipe per contact), tqec checks every pipe's wall
colours against both cubes as it infers the pipe (``BlockGraph.add_pipe``) and the whole
graph against its validity rules (``validate``), and tqec's published cube -> spider,
pipe -> edge rule (``to_zx_graph``) gives the diagram.  ``verify_zx.compare_to_model``
then judges that diagram against the ORIGINAL circuit.

What stays Shelob's, and so is still trusted:
  * the TRANSLATION (``translate``): which cells exist when -- patch cubes from the
    ``lives``, merge material from the pipe diagram, and the exporter's per-slice
    ``prepare`` / ``release`` decide which cells persist into the next slice -- and each
    cube's wall letters: the faces Shelob paints, flipped (CONVENTION), plus lids from the
    lives and the exporter;
  * the T/S rotations: tqec has no magic-state blocks, so each phase pickup is a port
    plugged with the phase record's spider (assumption A-PHASE, as in E1);
  * the register (slots, the output Hadamard frame, pruned wires re-inserted by
    ``verify_zx.full_register_diagram``) and the comparison itself;
  * the branch: tqec's diagram is the all-outcomes-+1 branch too (assumption A-SIGN);
  * the Pauli frame (``--track-pauli-phases``): the frame's pi phases sit on model vertices
    no record routes, so tqec's diagram -- the lattice as built -- carries none of them.
    Such a schedule is not judged: the verdict is INCONCLUSIVE/unsupported, stage
    "pauli frame" (``tqec_verdict``).

CONVENTION.  Shelob paints a face with the basis a merge of that basis goes THROUGH (a Z
leg merges through a patch's "Z" faces; a Z merge region has "Z" time faces), while tqec
letters a wall with its own basis (two cubes merged through Z walls make an X spider): so
every painted letter is flipped X <-> Z.  A closed time face (a preparation or a
measurement) carries the basis itself in both, so lids are not flipped.  tqec refuses
the unflipped reading outright (``convention="identity"`` is that self-check).

FREE LETTERS.  A cube's letter on an axis with no closed face and no pipe wall naming it
is a free choice, accepted only when nothing can read it: a degree-2 cube whose two pipes
both run along that axis (the letter is a wall of neither pipe, and a phase-free spider
of degree 2 is the identity in either colour).  Any other undetermined letter refuses.

Verdicts use ``verify_zx``'s vocabulary: PASS / FAIL_MAP / FAIL_ZERO / INCONCLUSIVE_UNDECIDED
from the comparison; INCONCLUSIVE_UNSUPPORTED for what the translation does not model or
cannot read (a patch move, an H block at a turn, an undetermined letter, a grouped concluding merge
the pipe diagram cannot paint, ...) -- never compared, so no verdict; INCONCLUSIVE_REFUSED when
tqec refuses a pipe or the graph -- Shelob's letters have no valid block there, which is
a painting gap or a geometry no lattice surgery realises; the refusals are listed, never
judged here.

VERDICT OF RECORD: ``physical_of_record`` combines the two judges --
tqec's verdict where tqec decides, E1's physical verdict (labelled in-house only) where it
cannot, and a FAIL from either beats a PASS, with a PASS/FAIL disagreement flagged.
``shelob-verify-tqec STEM --ir-dir DIR --of-record`` runs both and prints it.

It also reads E1's ORDERING layer (``stats["flow"]``, ``postprocess.flow_order``): neither
geometry judge looks at order, so a ``FAIL/flow`` beats a PASS too; it does not outrank a
geometry FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyzx as zx
from pyzx.utils import EdgeType, VertexType
from tqec.computation.block_graph import BlockGraph
from tqec.utils.exceptions import TQECError
from tqec.utils.position import Position3D

from shelob.postprocess import verify_zx as V
from shelob.postprocess.schedule_doc import chip_dims_for
from shelob.postprocess.verify_kinks import check_kink_export, check_kinks
from shelob.routing.cell_tags import PHASE_EDGE_PARTIAL, cell_kind
from shelob.shelob_zx.model_store import ir_matches, model_path_for, pruned_graph, read_model_file
from shelob.translation.joint_meas_parse import legs_from_raw, parse_phase_raw
from shelob.translation.raw_to_standard import standard_from_raw
from shelob.translation.seams import conjugate, op_name
from shelob.visualize.pipe_diagram import _spatial_kinds, build_pipe_diagram

Node = tuple[int, int, int]  # (row, col, t)
FACES_OF_AXIS = {"x": ("e", "w"), "y": ("n", "s"), "z": ("up", "down")}
REGION_KINDS = frozenset({"corridor", "cap", "ancilla", "h_block"})
PICKUP_KINDS = frozenset({"pickup_t", "pickup_s"})

#: tqec refused a pipe or the graph: listed in ``stats["tqec"]["refusals"]``, not judged
INCONCLUSIVE_REFUSED = "INCONCLUSIVE/tqec-refused"


def _pos(node: Node) -> Position3D:
    r, c, t = node
    return Position3D(c, r, t)  # tqec: x = column, y = row, z = time


def _axis(a: Node, b: Node) -> str:
    """The tqec axis two face-adjacent nodes are joined along."""
    d = [abs(a[i] - b[i]) for i in range(3)]
    if sorted(d) != [0, 0, 1]:
        raise ValueError(f"not neighbours: {a} {b}")
    return {0: "y", 1: "x", 2: "z"}[d.index(1)]


@dataclass
class Translation:
    """The schedule as tqec cubes, ports and pipes, before tqec has seen it."""

    kinds: dict[Node, str]                        # cube -> tqec kind, the x, y, z wall letters
    ports: dict[Node, tuple[str, str]]            # port -> (role, label): input/output slot, pickup op
    pipes: list[tuple[Node, Node, str]]           # (a, b, source)
    kind_of: dict[Node, str]                      # Shelob's cube kind (patch, corridor, cap, ...)
    unsupported: list[str] = field(default_factory=list)
    notes: Counter = field(default_factory=Counter)
    assumptions: Counter = field(default_factory=Counter)


def translate(doc: dict[str, Any], std: dict[str, Any], *, convention: str = "flip") -> Translation:
    """The raw schedule ``doc`` and its standard schedule ``std`` as tqec cubes and pipes.

    ``convention="identity"`` keeps Shelob's painted letters unflipped -- only for the
    self-check that tqec refuses that reading (see CONVENTION)."""
    if convention not in ("flip", "identity"):
        raise ValueError(f"convention {convention!r}")
    paint = conjugate if convention == "flip" else (lambda letter: letter)
    pd = build_pipe_diagram(doc, show_idle=True)
    geo = V._Geometry(doc)
    unsupported: list[str] = []
    notes: Counter = Counter()
    assumptions: Counter = Counter()
    faces: dict[Node, dict[str, str]] = {}   # closed faces, tqec letters
    kind_of: dict[Node, str] = {}
    owner_of: dict[Node, str] = {}
    pipes: dict[frozenset, dict[str, Any]] = {}
    ports: dict[Node, tuple[str, str]] = {}
    if (doc["io"].get("hadamard_frame") or {}).get("boundary"):
        unsupported.append("io.hadamard_frame.boundary is not applied (the H_BOXes beside a boundary)")
    for violation in pd.violations:
        notes[f"pipe diagram violation: {violation}"] += 1

    def add_pipe(a: Node, b: Node, lateral: dict[str, str], src: str) -> None:
        key = frozenset((a, b))
        if key in pipes:
            notes[f"duplicate pipe ({src} over {pipes[key]['src']})"] += 1
            return
        pipes[key] = {"a": a, "b": b, "lateral": lateral, "src": src}

    # ---- 1. patch time lines from the lives (the pipe diagram's world lines follow placement, not lives)
    life_nodes: dict[Node, tuple[int, str]] = {}
    for life in doc["lives"]:
        q, line = int(life["q"]), str(life["line"])
        t0, t1 = int(life["start"]["t"]), int(life["end"]["t"])
        cells: list[Node] = []
        for t in range(t0, t1 + 1):
            state = geo.state(q, t)
            if state is None:
                unsupported.append(f"q{q} {line}: not on the chip at t{t}")
                break
            (r, c), rotated = state
            node = (r, c, t)
            if node in life_nodes and life_nodes[node] != (q, line):
                unsupported.append(f"{node} is claimed by two lives {life_nodes[node]} and {(q, line)}")
            life_nodes[node] = (q, line)
            faces[node] = {f: paint(v) for f, v in _spatial_kinds(rotated).items()}
            kind_of[node] = "patch"
            owner_of[node] = f"q{q}"
            cells.append(node)
        if not cells:
            unsupported.append(f"q{q} {line}: a life with no slice on the chip (t{t0}..t{t1})")
            continue
        for a, b in zip(cells, cells[1:]):
            if a[:2] != b[:2]:
                unsupported.append(f"q{q} {line}: moves {a[:2]} -> {b[:2]} at t{b[2]} (patch moves are not modelled)")
                continue
            add_pipe(a, b, {f: faces[a][f] for f in ("n", "s", "e", "w")}, "life")
        first, last = cells[0], cells[-1]
        start, end = life["start"], life["end"]
        if start["kind"] == "input":
            port = (first[0], first[1], first[2] - 1)
            ports[port] = ("input", str(start["slot"]))
            add_pipe(port, first, {}, "port")
        elif start["kind"] == "prep":
            faces[first]["down"] = str(start["basis"])  # a closed time face's letter IS the prep basis
        else:
            unsupported.append(f"q{q} {line}: a life starting with {start['kind']!r}")
        if end["kind"] == "output":
            port = (last[0], last[1], last[2] + 1)
            ports[port] = ("output", str(end["slot"]))
            add_pipe(last, port, {}, "port")
        elif end["kind"] == "readout":
            faces[last]["up"] = str(end["basis"])
        else:
            unsupported.append(f"q{q} {line}: a life ending with {end['kind']!r}")

    # ---- 2. merge material and pickups from the pipe diagram
    for node, cube in pd.cubes.items():
        if cube.kind == "patch":
            if node not in life_nodes:
                unsupported.append(f"the pipe diagram draws patch {cube.owner} at {node} outside any life")
            continue
        if cube.kind == "reset":
            # the handover is the old life's readout and the next life's prep, both from the lives
            assumptions["A-RESET"] += 1
            continue
        if cube.kind in PICKUP_KINDS:
            ports[node] = ("pickup", cube.owner)
            kind_of[node] = cube.kind
            continue
        if cube.kind not in REGION_KINDS:
            unsupported.append(f"cube kind {cube.kind!r} at {node} is not modelled")
            continue
        if node in life_nodes:
            unsupported.append(f"{cube.kind} {cube.owner} at {node} sits on a live patch {life_nodes[node]}")
            continue
        tag = str((doc["timesteps"][node[2]].get("cells") or {}).get(f"{node[0]}_{node[1]}", ""))
        if cell_kind(tag) == PHASE_EDGE_PARTIAL:
            # a reservation ahead of the op's own slice (``phase-edge partial``): the exporter
            # issues no preparation for it, so it is not a lattice operation yet
            notes["reserved cell dropped (tag '... partial', no exporter instruction)"] += 1
            continue
        kind_of[node] = cube.kind
        owner_of[node] = cube.owner
        faces[node] = {} if cube.kind == "h_block" else {f: paint(v) for f, v in cube.faces.items()}

    # ``--kinked-legs``: an oriented kink's path is merge material in slices t and t-1
    # with RECORDED cube letters (``kink_path``, already tqec's lettering): its slice-t
    # cells are region cells the pipe diagram drew, its t-1 cells are added here, and its
    # pipes into, along and out of t-1 are added below -- tqec infers the Hadamard pipe
    # from the letters
    kink_pipes: list[tuple[Node, Node]] = []
    for t_op, step in enumerate(doc["timesteps"]):
        for op in step["operations"]:
            path = op.get("kink_path")
            if not path:
                continue
            nodes = [(int(r), int(c), t_op + int(s)) for r, c, s, _cube in path]
            for node, (_r, _c, _s, cube) in zip(nodes, path):
                if node in life_nodes:
                    unsupported.append(f"oriented kink {op_name(op)} at {node} sits on a live patch")
                    continue
                x, y, z = str(cube)
                kind_of[node] = kind_of.get(node, "corridor")
                owner_of[node] = op_name(op)
                faces[node] = {"e": x, "w": x, "n": y, "s": y, "up": z, "down": z}
            for a, b in zip(nodes, nodes[1:]):
                if a[2] != b[2] or a[2] != t_op:
                    kink_pipes.append((a, b))
            notes["oriented kink (recorded cube letters)"] += 1

    # the EXPORTER's per-slice instructions decide what persists: a region cell is released
    # (measured) at the end of its slice unless the release is ``kept``, and a cell in the
    # next slice's ``prepare`` is fresh -- the pipe diagram joins a base spider's regions
    # across slices for the picture only
    prepared: dict[tuple[int, tuple[int, int]], str] = {}
    released: dict[tuple[int, tuple[int, int]], tuple[str, bool]] = {}
    for entry in std["schedule"]:
        t = int(entry["t"])
        for key, into in (("prepare", prepared), ("release", released)):
            for p in entry.get(key) or ():
                conj = {tuple(c) for c in p.get("conjugated") or ()}
                for cell in p["cells"]:
                    basis = conjugate(p["basis"]) if tuple(cell) in conj else p["basis"]
                    into[(t, tuple(cell))] = basis if key == "prepare" else (basis, bool(p.get("kept")))
    for node, kind in list(kind_of.items()):
        if kind not in REGION_KINDS:
            continue
        r, c, t = node
        rel = released.get((t, (r, c)))
        if rel is not None and not rel[1]:
            painted = faces[node].get("up")
            faces[node]["up"] = rel[0]
            if painted is not None and painted != rel[0]:
                notes["region lid: the painted letter disagrees with the exporter's release basis"] += 1
        prep = prepared.get((t, (r, c)))
        if prep is not None:
            painted = faces[node].get("down")
            faces[node]["down"] = prep
            if painted is not None and painted != prep:
                notes["region lid: the painted letter disagrees with the exporter's prepare basis"] += 1
    for p in pd.pipes:
        a, b = p.a, p.b
        if not ((a in kind_of or a in ports) and (b in kind_of or b in ports)):
            notes[f"pipe dropped: an end is not modelled ({kind_of.get(a, '?')}/{kind_of.get(b, '?')})"] += 1
            continue
        if p.axis == "t" and kind_of.get(a) == "patch" and kind_of.get(b) == "patch":
            if frozenset((a, b)) not in pipes:
                unsupported.append(f"the pipe diagram joins patch slices {a}->{b} that no life joins")
            continue
        if p.axis == "t" and kind_of.get(a) in REGION_KINDS | {"patch"} and kind_of.get(b) in REGION_KINDS | {"patch"}:
            lo, hi = (a, b) if a[2] < b[2] else (b, a)
            rel = released.get((lo[2], lo[:2]))
            if (rel is not None and not rel[1]) or (hi[2], hi[:2]) in prepared:
                notes["time pipe dropped: the exporter releases below or prepares above"] += 1
                continue
        lateral = {f: paint(v) for f, v in p.faces.items() if v in ("X", "Z")}
        if (a, b) in pd.kept_h_pipes:
            # ``kept_hadamard``: the pipe from a kept cell at t to its Hadamard-conjugated
            # ancilla above; the pipe diagram paints it with the ancilla's sides, so the
            # cell below reads the conjugates and tqec infers the Hadamard pipe
            lateral = {f: conjugate(v) for f, v in lateral.items()}
            notes["kept-cell time Hadamard"] += 1
        add_pipe(a, b, lateral, "seam" if p.seam else "pd")
    for a, b in kink_pipes:
        # the cubes carry the letters: no lateral letters here, tqec reads them off both ends
        add_pipe(a, b, {}, "kink")

    # ---- 3. letters: closed faces, then walls of incident pipes, then the spatial-cube rule
    incident: dict[Node, list[dict[str, Any]]] = defaultdict(list)
    for pipe in pipes.values():
        incident[pipe["a"]].append(pipe)
        incident[pipe["b"]].append(pipe)

    def other(pipe: dict[str, Any], node: Node) -> Node:
        return pipe["a"] if pipe["b"] == node else pipe["b"]

    # an H block's own letters follow the exporter's preparation of that cell
    # (``conjugated``); the pipe whose time-lateral letter disagrees with it is where the
    # Hadamard sits -- tqec, not Shelob, then decides whether that pipe is an H pipe
    hadamard_side: dict[Node, Node] = {}
    for node, kind in kind_of.items():
        if kind != "h_block":
            continue
        lid = faces[node].get("down") or faces[node].get("up")
        if lid is None:
            unsupported.append(f"H block {owner_of[node]} at {node}: the exporter neither prepares nor releases it")
            continue
        flipped = [pp for pp in incident[node] if any(pp["lateral"].get(f) not in (None, lid) for f in ("up", "down"))]
        if len(flipped) != 1:
            unsupported.append(f"H block {owner_of[node]} at {node}: {len(flipped)} pipes disagree with its lid {lid}, "
                               f"not 1 (an H block at a turn is not modelled)")
            continue
        hadamard_side[node] = other(flipped[0], node)
        notes["H wall at port|target (the Hadamard on the pipe into the patch)" if kind_of.get(hadamard_side[node]) == "patch"
              else "H wall at pipe|port (the Hadamard on the corridor side)"] += 1
    phase_ops = {op_name(op): op for step in doc["timesteps"] for op in step["operations"] if op["kind"] == "phase_meas"}
    kinds: dict[Node, str] = {}
    # H blocks first: across a seam that is NOT an H block's Hadamard side the pipe is
    # plain, so the neighbour continues the H block's own letters (the painter writes "H")
    for node in sorted(kind_of, key=lambda n: kind_of[n] != "h_block"):
        kind = kind_of[node]
        if kind in PICKUP_KINDS:
            continue
        letters: dict[str, str | None] = {}
        for axis, (f1, f2) in FACES_OF_AXIS.items():
            got = {faces[node][f] for f in (f1, f2) if f in faces[node]}
            if len(got) > 1:
                unsupported.append(f"{kind} {owner_of.get(node)} at {node}: faces {f1}/{f2} disagree {sorted(got)}")
            letters[axis] = got.pop() if got else None
        if kind == "patch" and letters["z"] is None and letters["x"] and letters["y"]:
            # a phase pickup straight against the patch (an S patch: a grey seam, no region):
            # the patch cube IS the phase record's event, so its spider colour is the record's
            # leaf basis -- the time letter that makes tqec's cube -> spider rule give it
            for pp in incident[node]:
                if kind_of.get(other(pp, node)) not in PICKUP_KINDS:
                    continue
                op = phase_ops.get(ports[other(pp, node)][1])
                if op is None:
                    unsupported.append(f"pickup {ports[other(pp, node)][1]} names no phase record")
                    break
                ((_q, leaf),) = legs_from_raw(str(op["raw"]))
                for z in ("X", "Z"):
                    if _colour(letters["x"], letters["y"], z) == leaf and len({letters["x"], letters["y"], z}) > 1:
                        letters["z"] = z
                notes["patch time letter set from an adjacent phase record's basis"] += 1
                break
        for axis in "xyz":
            if letters[axis] is not None:
                continue
            seen = set()
            for pp in incident[node]:
                if kind == "h_block" and hadamard_side.get(node) in (pp["a"], pp["b"]):
                    continue  # read the H block in its corridor frame
                nb = other(pp, node)
                if kind_of.get(nb) == "h_block" and nb in kinds and hadamard_side.get(nb) != node and _axis(node, nb) != axis:
                    seen.add(kinds[nb]["xyz".index(axis)])
                    continue
                for f in FACES_OF_AXIS[axis]:
                    if f in pp["lateral"]:
                        seen.add(pp["lateral"][f])
            if len(seen) > 1:
                unsupported.append(f"{kind} {owner_of.get(node)} at {node}: pipes disagree on its {axis} letter {sorted(seen)}")
            if seen:
                letters[axis] = sorted(seen)[0]
        spatial_axes = {_axis(pp["a"], pp["b"]) for pp in incident[node]} - {"z"}
        if spatial_axes == {"x", "y"}:
            letters["x"] = letters["x"] or letters["y"]
            letters["y"] = letters["y"] or letters["x"]
            if letters["x"] != letters["y"]:
                unsupported.append(f"{kind} {owner_of.get(node)} at {node}: a turn or junction needs equal x and y walls, "
                                   f"got {letters['x']}/{letters['y']}")
        free = [a for a in "xyz" if letters[a] is None]
        pipe_axes = [_axis(pp["a"], pp["b"]) for pp in incident[node]]
        for axis in free:
            if pipe_axes != [axis, axis]:
                unsupported.append(f"{kind} {owner_of.get(node)} at {node}: its {axis} letter is undetermined at degree "
                                   f"{len(pipe_axes)} (pipes along {''.join(sorted(pipe_axes)) or 'nothing'})")
                break
            # inert: the letter is a wall of neither pipe and a degree-2 phase-free spider is
            # the identity in either colour; pick one that makes a valid cube
            rest = [letters[a] for a in "xyz" if a != axis and letters[a] is not None]
            letters[axis] = conjugate(rest[0]) if len(set(rest)) == 1 else rest[0]
            notes["free letter: inert (degree-2 cube, both pipes along its axis)"] += 1
        if any(letters[a] is None for a in "xyz"):
            continue
        if len({letters["x"], letters["y"], letters["z"]}) == 1:
            unsupported.append(f"{kind} {owner_of.get(node)} at {node}: all three walls {letters['x']} (no such cube)")
            continue
        kinds[node] = f"{letters['x']}{letters['y']}{letters['z']}"
    return Translation(kinds=kinds, ports=ports, pipes=[(p["a"], p["b"], p["src"]) for p in pipes.values()],
                       kind_of=kind_of, unsupported=unsupported, notes=notes, assumptions=assumptions)


def _colour(x: str, y: str, z: str) -> str:
    """tqec's spider colour of a cube with walls ``x``, ``y``, ``z``: the letter it has once."""
    return "Z" if [x, y, z].count("Z") == 1 else "X"


def block_graph(tr: Translation, name: str) -> tuple[BlockGraph, list[str], int]:
    """tqec's block graph of a translation: the refused pipes (tqec's own words) and the
    number of Hadamard pipes tqec inferred."""
    bg = BlockGraph(name)
    for node, kind in tr.kinds.items():
        bg.add_cube(_pos(node), kind)
    refused: list[str] = []
    for node, (role, label) in tr.ports.items():
        if node in tr.kinds:
            refused.append(f"port {role}:{label} at {node} collides with a cube")
            continue
        bg.add_cube(_pos(node), "P", f"{role}:{label}:{node[0]}_{node[1]}_{node[2]}")
    hadamards = 0
    for a, b, src in tr.pipes:
        if _pos(a) not in bg or _pos(b) not in bg:
            refused.append(f"{tr.kind_of.get(a, 'port')}@{a} -- {tr.kind_of.get(b, 'port')}@{b} ({src}): an end has no cube")
            continue
        try:
            bg.add_pipe(_pos(a), _pos(b))
        except TQECError as exc:
            refused.append(f"{tr.kind_of.get(a, 'port')}@{a} -- {tr.kind_of.get(b, 'port')}@{b} ({src}): {exc}")
            continue
        hadamards += int(bg.get_pipe(_pos(a), _pos(b)).kind.has_hadamard)
    if not refused:
        try:
            bg.validate()
        except TQECError as exc:
            refused.append(f"validate: {exc}")
    return bg, refused, hadamards


def tqec_diagram(bg: BlockGraph, tr: Translation, doc: dict[str, Any]) -> tuple["zx.BaseGraph", dict[str, int], dict[str, int], Counter]:
    """tqec's ZX diagram with the phase pickups plugged and the output Hadamard frame
    applied: (graph, input vertex by slot, output vertex by slot, assumptions)."""
    pzx = bg.to_zx_graph()
    g, p2v = pzx.g, pzx.p2v
    assumptions: Counter = Counter()
    phase_ops = {op_name(op): op for step in doc["timesteps"] for op in step["operations"] if op["kind"] == "phase_meas"}
    inputs: dict[str, int] = {}
    outputs: dict[str, int] = {}
    for node, (role, label) in tr.ports.items():
        v = p2v[_pos(node)]
        if role == "pickup":
            op = phase_ops.get(label)
            phase = None if op is None else parse_phase_raw(str(op["raw"]))
            if phase is None:
                raise V.Refusal(V.FAIL_RECORD, f"pickup {label}: no readable phase record")
            angle = Fraction(phase.angle) % 2
            colour = str(op.get("angle_basis") or phase.basis)
            g.set_type(v, VertexType.Z if colour == "Z" else VertexType.X)
            g.set_phase(v, angle)
            assumptions["A-PHASE"] += 1
            if not op.get("angle_basis") and angle in V._S_ANGLES:
                assumptions["A-SPATCH"] += 1
        elif role == "input":
            inputs[label] = v
        else:
            outputs[label] = v
    # an odd hadamard_frame on an output's line is an H the consumer applies (as E1 models
    # it): the output boundary's edge becomes a Hadamard edge
    frame = (doc["io"].get("hadamard_frame") or {}).get("lines") or {}
    line_of = {str(link["slot"]): str(link["line"]) for link in doc["io"]["links"] if link["side"] == "output"}
    for slot, v in outputs.items():
        if int(frame.get(line_of.get(slot, ""), 0)) % 2:
            (u,) = tuple(g.neighbors(v))
            e = g.edge(v, u)
            g.set_edge_type(e, EdgeType.SIMPLE if g.edge_type(e) == EdgeType.HADAMARD else EdgeType.HADAMARD)
    return g, inputs, outputs, assumptions


def full_register(g: "zx.BaseGraph", tq_in: dict[str, int], tq_out: dict[str, int], model: "zx.BaseGraph",
                  model_doc: dict[str, Any]) -> "zx.BaseGraph":
    """tqec's diagram on the circuit's WHOLE register: E1's own re-insertion of the pruned
    wires (``verify_zx.full_register_diagram``), handed tqec's boundaries in the model's
    order.  Raises ``Refusal`` when the lives deliver other slots than the model's."""
    in_slots, out_slots = V.model_register(model)
    for side, got, want in (("input", tq_in, in_slots), ("output", tq_out, out_slots)):
        if set(got) != set(want):
            raise V.Refusal(V.FAIL_RECORD, f"{side} slots: model {sorted(want)} vs the lives {sorted(got)}")
    shim = SimpleNamespace(diagram=SimpleNamespace(g=g), inputs=[tq_in[s] for s in in_slots],
                           outputs=[tq_out[s] for s in out_slots])
    return V.full_register_diagram(shim, model, model_doc)


#: two exact phases closer than this (in units of pi) but unequal are the SAME float angle
#: rounded by two pyzx versions, not two different gates
ANGLE_SPLIT_EPS = 1e-9


def angle_split(circuit: "zx.BaseGraph", model: "zx.BaseGraph", model_doc: dict[str, Any]) -> dict[str, Any] | None:
    """Is the reference's angle set a float-rounding split from the saved model's?

    ``circuit`` is the QASM re-parsed by the pyzx this process runs (``V.circuit_graph``);
    ``model`` was saved by the pyzx that compiled the schedule (``model_doc["pyzx_version"]``).
    pyzx versions can round a float QASM angle to different Fractions, ``full_reduce`` cannot cancel two
    unequal Fractions, and the exact residue then resolves the ~1e-12 difference above its
    rounding bound -- a FAIL/map that is true of THAT reference and says nothing about the
    geometry.  Returns the near-equal-but-unequal pairs and both versions, or None when every
    reference angle is in the model exactly (then a FAIL/map is a real difference)."""
    def phases(g: "zx.BaseGraph") -> set[Fraction]:
        return {Fraction(g.phase(v)) % 2 for v in g.vertices() if g.type(v) != VertexType.BOUNDARY}
    ref, saved = phases(circuit), phases(model)
    pairs = []
    for p in sorted(ref - saved, key=float):
        # the reduced model may hold the angle fused with a Clifford/T phase: match modulo pi/8
        def off(q: Fraction) -> float:
            d = float(q - p) * 8
            return abs(d - round(d)) / 8
        near = min(saved, key=off, default=None)
        if near is not None and 0 < off(near) < ANGLE_SPLIT_EPS:  # 0 = the angle IS in the model, fused
            pairs.append((f"{p.numerator}/{p.denominator}", f"{near.numerator}/{near.denominator}", off(near)))
    if not pairs:
        return None
    return {"pairs": pairs, "reference_pyzx": zx.__version__,
            "model_pyzx": str(model_doc.get("pyzx_version") or "unrecorded"),
            "python": sys.version.split()[0]}


def _model_on_register(g: "zx.BaseGraph", model: "zx.BaseGraph", model_doc: dict[str, Any]) -> "zx.BaseGraph":
    """A model-namespace graph (the saved model, or it with the frame's pi) on the
    circuit's whole register: the pruned wires re-inserted as for any diagram."""
    # ``full_register_diagram`` works on a ``copy()``, which renumbers a graph's vertices
    # from 0; the saved model's ids are not contiguous, so hand it a compacted copy whose
    # boundaries (in the model's order, which ``copy`` keeps) are already the new ids
    g = g.copy()
    shim = SimpleNamespace(diagram=SimpleNamespace(g=g), inputs=list(g.inputs()), outputs=list(g.outputs()))
    return V.full_register_diagram(shim, model, model_doc)


def _framed_verdict(report, stats: dict[str, Any], full: "zx.BaseGraph", model: "zx.BaseGraph",
                    framed: "zx.BaseGraph", model_doc: dict[str, Any], circuit: "zx.BaseGraph", *,
                    budget_s: float, started: float) -> V.Report:
    """The verdict against the circuit for a schedule compiled with ``--track-pauli-phases``.

    The frame's pi phases sit on MODEL vertices that no record routes (the classical frame
    applies them), so tqec's diagram -- the lattice as built -- carries none of them, and
    compared straight against the circuit it differs by exactly those Paulis.  The claim
    is the chain, each link proved here:

    1. tqec's diagram is the saved model with the frame's pi left out (the geometry);
    2. that model with the frame's pi added back (``verify_zx.with_pauli_pi``, E1's
       reference) is the circuit (the frame).

    Both are compared on the circuit's whole register.  PASS needs both; a FAIL in either
    is a FAIL of the schedule and names its link; anything else is undecided.
    """
    v1, d1 = V.compare_to_model(full, _model_on_register(model, model, model_doc), budget_s=budget_s)
    left = max(1.0, budget_s - (time.monotonic() - started))
    v2, d2 = V.compare_to_model(_model_on_register(framed, model, model_doc), circuit, budget_s=left)
    stats["tqec"]["frame"] = {"tqec_vs_unframed_model": v1, "framed_model_vs_circuit": v2}
    stage = "tqec diagram vs saved model, saved model + Pauli frame vs circuit"
    if v1 == V.PASS and v2 == V.PASS:
        return report(V.PASS, stage,
                      "tqec's diagram is the saved model with the Pauli frame's pi left to the frame, "
                      f"and that model with the frame's pi is the circuit ({d2})")
    for v, d, what in ((v1, d1, "tqec's diagram is not the saved model the frame completes"),
                       (v2, d2, "the saved model with the Pauli frame's pi is not the circuit")):
        if v in (V.FAIL_MAP, V.FAIL_ZERO):
            return report(v, stage, f"{what}: {d}")
    return report(v1 if v1 != V.PASS else v2, stage,
                  f"tqec vs the unframed model: {v1} ({d1}); framed model vs circuit: {v2} ({d2})")


def verify(
    doc: dict[str, Any],
    ir: dict[str, Any],
    std: dict[str, Any],
    model_doc: dict[str, Any],
    *,
    qasm_path: Path | None = None,
    budget_s: float = 600.0,
) -> V.Report:
    """Judge one routed schedule through tqec.  Never raises on a bad schedule.

    The verdict is tqec's diagram, on the circuit's whole register (pruned wires
    re-inserted), against the ORIGINAL QASM circuit; ``stats["tqec"]`` holds the block
    graph's size, the refusals, the translation notes and the gaps."""
    started = time.monotonic()
    assumptions: Counter = Counter({"A-SIGN": 1})
    stats: dict[str, Any] = {}

    def report(verdict: str, stage: str, detail: str) -> V.Report:
        return V.Report(verdict, stage, detail, layer="tqec", assumptions=dict(assumptions),
                        stats=stats, seconds=time.monotonic() - started)

    stage = "stage 0/records"
    try:
        V.check_records(doc, ir)
        # ``translate`` takes every ``kink_path`` and its letters on trust, so the kink
        # geometry is checked here, on the schedule AND the standard schedule it reads
        stage = "stage 0/kinks"
        kink_problems = check_kinks(doc) + check_kink_export(doc, std)
        if kink_problems:
            stats["kinks"] = {"problems": kink_problems[:40], "n_problems": len(kink_problems)}
            return report(V.FAIL_RECORD, stage,
                          f"{len(kink_problems)} kink record(s) the lattice does not realise, e.g. {kink_problems[0]}")
        stage = "stage 0/records"
        model = pruned_graph(model_doc)
        stage = "translation"
        tr = translate(doc, std)
        assumptions.update(tr.assumptions)
        stats["tqec"] = {"cubes": len(tr.kinds), "ports": len(tr.ports), "pipes": len(tr.pipes),
                         "notes": dict(sorted(tr.notes.items())), "unsupported": tr.unsupported[:40],
                         "n_unsupported": len(tr.unsupported)}
        if tr.unsupported:
            return report(V.INCONCLUSIVE_UNSUPPORTED, stage, f"{len(tr.unsupported)} gap(s), e.g. {tr.unsupported[0]}")
        stage = "tqec block graph"
        bg, refused, hadamards = block_graph(tr, str(ir.get("name") or "schedule"))
        stats["tqec"].update(hadamard_pipes=hadamards, refusals=refused[:40], n_refusals=len(refused))
        if refused:
            return report(INCONCLUSIVE_REFUSED, stage, f"{len(refused)} refusal(s), e.g. {refused[0]}")
        stage = "tqec diagram"
        g, tq_in, tq_out, plugged = tqec_diagram(bg, tr, doc)
        assumptions.update(plugged)
        stats["tqec"].update(zx_vertices=g.num_vertices(), zx_edges=g.num_edges())
        if qasm_path is None:
            return report(V.INCONCLUSIVE_UNSUPPORTED, "circuit", "no QASM given")
        if (model_doc.get("proofs") or {}).get("epsilon_bound"):
            return report(V.INCONCLUSIVE_UNSUPPORTED, "circuit", "--no-arbitrary-rotations: the compile is epsilon-equivalent, not exact")
        if doc["io"].get("permutations"):
            return report(V.INCONCLUSIVE_UNSUPPORTED, "circuit", "--drop-perm-wires relabels are not applied yet")
        if (changed := V._qasm_changed(qasm_path, ir)) is not None:
            return report(V.INCONCLUSIVE_UNSUPPORTED, "circuit", changed)
        # --track-pauli-phases: the schedule leaves some pi phases to the classical Pauli
        # frame (``io.pauli_frame``).  E1 puts each back on the spider realising its model
        # vertex; tqec's diagram is read from the GEOMETRY and has no link from a model
        # vertex to its cubes, so it cannot.  Compared without them it differs from the
        # circuit by exactly those Paulis (FAIL/map on half_adder_indep_7 with
        # the frame on, PASS with it off), so it refuses rather than give that verdict.
        frame = doc["io"].get("pauli_frame") or {}
        n_pi, n_ends = len(frame.get("vertices") or ()), len(frame.get("boundaries") or ())
        if n_pi or n_ends:
            stats["tqec"]["pauli_frame"] = {"vertices": n_pi, "boundaries": n_ends}
            return report(V.INCONCLUSIVE_UNSUPPORTED, "pauli frame",
                          f"the schedule leaves {n_pi} pi phase(s) and {n_ends} boundary Pauli(s) to the "
                          "classical Pauli frame (--track-pauli-phases), and tqec's diagram cannot place "
                          "them: it has no link from a model vertex to its cubes, so its comparison with "
                          "the circuit would differ by exactly those Paulis")
        stage = "register"
        full = full_register(g, tq_in, tq_out, model, model_doc)
        circuit, _notes = V.circuit_graph(qasm_path)
    except V.Refusal as exc:
        return report(exc.verdict, stage, exc.detail)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        if stage == "stage 0/records":
            # as E1: a record too malformed for its own checks to name
            return report(V.FAIL_RECORD, stage, f"malformed record: {type(exc).__name__}: {exc}")
        # the records passed E1's contract, so an error after it is the TRANSLATION failing
        # to read the schedule (the pipe diagram paints one corridor per leg and cannot read a
        # grouped concluding merge, ...): the schedule was never compared -- no verdict on it
        return report(V.INCONCLUSIVE_UNSUPPORTED, stage, f"the translation could not read the schedule: {type(exc).__name__}: {exc}")
    stats["tqec"]["qasm"] = str(qasm_path)
    framed = V.with_pauli_pi(model)
    if framed is not model:
        return _framed_verdict(report, stats, full, model, framed, model_doc, circuit,
                               budget_s=budget_s, started=started)
    verdict, detail = V.compare_to_model(full, circuit, budget_s=budget_s)
    if verdict == V.FAIL_MAP and (split := angle_split(circuit, model, model_doc)):
        # the saved model carries the schedule's own rounding: the comparison that is NOT split.
        # The verdict stands (no tolerance: D does differ from THIS reference); the note says why.
        left = max(1.0, budget_s - (time.monotonic() - started))
        split["vs_saved_model"] = V.compare_to_model(full, model, budget_s=left)[0]
        # the pairs and both versions stay in stats["tqec"]["angle_split"]; the message is the short form
        split["message"] = (
            "tqec check failure on angle equivalence: this failure was on angle equivalence which could "
            "have come from differing python versions and may not signify a true inaccuracy; the same tqec "
            f"diagram against the saved model: {split['vs_saved_model']}")
        stats["tqec"]["angle_split"] = split
        detail = f"{detail}.  {split['message']}"
    return report(verdict, "tqec diagram vs circuit (compose + full_reduce)", detail)


def verify_paths(ir_dir: Path, stem: str, *, qasm_path: Path | None = None, budget_s: float = 600.0) -> V.Report:
    """``verify`` from an ``--ir-dir``: the IR, its saved model and the raw schedule, with
    the standard schedule rebuilt from the raw one (``raw_to_standard``); the QASM
    defaults to the source the IR records."""
    ir_dir = Path(ir_dir)
    ir_path = ir_dir / f"{stem}.json"
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    sched_path = ir_dir / "spiders_schedule" / f"{stem}.json"
    doc = json.loads(sched_path.read_text(encoding="utf-8"))
    # A raw schedule written before it recorded the chip size takes the size from the
    # standard schedule an older compile wrote beside it (``chip_dims_for``).
    chip = chip_dims_for(stem, raw_doc=doc, standard_path=ir_dir / "spiders_standard_schedule" / f"{stem}.json")
    try:
        std = standard_from_raw(doc, qasm_file=f"{stem}.qasm", chip_dims=chip, label=str(sched_path))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        # the raw schedule's records do not rebuild into a standard schedule: a record
        # failure, named, never a traceback and never a pass
        return V.Report(V.FAIL_RECORD, "stage 0/standard", f"the raw schedule does not rebuild into a "
                        f"standard schedule: {type(exc).__name__}: {exc}", layer="tqec")
    if qasm_path is None and (ir.get("source") or {}).get("qasm"):
        qasm_path = Path(ir["source"]["qasm"])
    model_path = model_path_for(ir_path)
    if not model_path.is_file():
        return V.Report(V.INCONCLUSIVE_UNSUPPORTED, "stage 0", f"no saved model at {model_path}", layer="tqec")
    model_doc = read_model_file(model_path)
    if not ir_matches(model_doc, ir_path):
        return V.Report(V.INCONCLUSIVE_UNSUPPORTED, "stage 0", f"{model_path} was saved with a different IR", layer="tqec")
    return verify(doc, ir, std, model_doc, qasm_path=qasm_path, budget_s=budget_s)


def summary_lines(stem: str, report: V.Report) -> list[str]:
    """The human-readable verdict."""
    lines = [f"{stem}: tqec {report.verdict}  [{report.stage}, {report.seconds:.1f} s]", f"  {report.detail}"]
    info = report.stats.get("tqec") or {}
    if info:
        lines.append(f"  block graph: {info.get('cubes')} cubes, {info.get('ports')} ports, {info.get('pipes')} pipes"
                     + (f", {info['hadamard_pipes']} Hadamard pipes" if "hadamard_pipes" in info else ""))
        for what in ("unsupported", "refusals"):
            for item in (info.get(what) or [])[:5]:
                lines.append(f"  {what}: {item}")
        for note, count in (info.get("notes") or {}).items():
            lines.append(f"    {count:5d} x {note}")
    if report.assumptions:
        lines.append("  assumes: " + ", ".join(f"{k}x{v}" if v > 1 else k for k, v in sorted(report.assumptions.items())))
    return lines


#: the comparison verdicts that DECIDE; anything else is no verdict on the geometry
_DECIDED = (V.PASS, V.FAIL_MAP, V.FAIL_ZERO)


def physical_of_record(e1: dict[str, Any], tqec: dict[str, Any]) -> dict[str, Any]:
    """The physical verdict of record: tqec's verdict where tqec decides,
    and E1's physical verdict, labelled in-house only, where it cannot (not translated, refused,
    out of time).  E1's physical layer still runs everywhere: it is what shows WHERE a failure is.

    Rule (a): a FAIL from EITHER judge beats a PASS, and a PASS/FAIL disagreement
    is flagged for a look -- one of the two judges then has a bug, so no PASS goes out on one.
    ``e1`` and ``tqec`` are ``Report.as_dict()`` outputs (or the JSON files they were saved as).

    The ORDERING layer is a third input: neither judge looks at order, so a ``FAIL/flow``
    (``e1["stats"]["flow"]``) beats a PASS by the same rule (a).  It does NOT outrank a
    geometry FAIL.  A missing ``flow`` key is reported as such, not as a pass."""
    ev = str(((e1.get("stats") or {}).get("physical") or {}).get("verdict") or e1["verdict"])
    # PASS/same-step qualifies ORDER, which the flow input below reads; geometry passed
    if ev == V.PASS_SAME_STEP:
        ev = V.PASS
    tv = str(tqec["verdict"])
    flow = ((e1.get("stats") or {}).get("flow") or {})
    fv = str(flow.get("verdict") or "NOT RUN")
    e1_fails, tq_fails = ev.startswith("FAIL"), tv.startswith("FAIL")
    flow_fails = fv.startswith("FAIL")
    disagreement = (ev == V.PASS and tq_fails) or (tv == V.PASS and e1_fails)
    if tq_fails:
        # FAIL/record is E1's own record contract, run first by both judges
        verdict, source = tv, ("record checks" if tv == V.FAIL_RECORD else "tqec")
    elif e1_fails:
        verdict, source = ev, ("E1 (stricter than tqec)" if tv in _DECIDED else "E1 (in-house only)")
    elif flow_fails:
        # neither geometry judge looks at order; this one did, and it concluded
        verdict, source = fv, "E1 flow layer (ordering; neither geometry judge reads order)"
    elif tv == V.PASS:
        verdict, source = tv, "tqec"
    else:
        verdict, source = ev, "E1 (in-house only)"
    if verdict == V.PASS and fv.startswith("INCONCLUSIVE"):
        # the ordering layer ran and did not conclude (over the vertex cap, refused): the
        # same rule as ``verify_zx._promote_flow``.  A report with no flow block at all
        # keeps its verdict and is labelled ``e1_flow: NOT RUN``.
        verdict, source = fv, "E1 flow layer (ordering did not conclude)"
    out = {"verdict": verdict, "source": source, "tqec": tv, "e1_physical": ev,
           "e1_flow": fv, "disagreement": disagreement}
    if tv not in _DECIDED and not tq_fails:
        out["why_not_tqec"] = str(tqec.get("detail", ""))[:300]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelob-verify-tqec",
        description="Check a routed schedule's lattice geometry with the external tqec package: convert "
                    "the schedule to a tqec block graph, let tqec validate it and read it as a ZX diagram, "
                    "and compare that diagram with the QASM circuit. Exits 0 on PASS and 1 otherwise. "
                    "Requires tqec to be installed; the input is a circuit name compiled with shelob --ir-dir.",
    )
    parser.add_argument("stem", help="Circuit name without extension, e.g. tof_3.")
    parser.add_argument("--ir-dir", type=Path, required=True,
                        help="Required. The directory the circuit was compiled into with shelob --ir-dir.")
    parser.add_argument("--qasm", type=Path, default=None,
                        help="QASM file of the circuit (default: the source file recorded in the IR).")
    parser.add_argument("--budget", type=float, default=600.0,
                        help="Time limit in seconds for each ZX comparison; a comparison that runs out is "
                             "reported as inconclusive (default 600).")
    parser.add_argument("--of-record", action="store_true",
                        help="Also run shelob-verify's checks and print one combined verdict: tqec's result where "
                             "tqec reaches one, otherwise shelob-verify's; a FAIL from either check wins over a PASS.")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    args = parser.parse_args(argv)
    report = verify_paths(args.ir_dir, args.stem, qasm_path=args.qasm, budget_s=args.budget)
    if not args.of_record:
        print(json.dumps(report.as_dict(), indent=2) if args.json else "\n".join(summary_lines(args.stem, report)))
        return 0 if report.verdict == V.PASS else 1
    e1 = V.verify_paths(args.ir_dir / "spiders_schedule" / f"{args.stem}.json", args.ir_dir / f"{args.stem}.json",
                        qasm_path=args.qasm, budget_s=args.budget)
    record = physical_of_record(e1.as_dict(), report.as_dict())
    if args.json:
        print(json.dumps({"of_record": record, "tqec": report.as_dict(), "e1": e1.as_dict()}, indent=2))
    else:
        flag = "  ** DISAGREEMENT: the stricter verdict stands; look at both judges **" if record["disagreement"] else ""
        print(f"{args.stem}: physical verdict of record {record['verdict']} ({record['source']}){flag}")
        print(f"  tqec {record['tqec']}; E1 physical {record['e1_physical']}; E1 flow {record['e1_flow']}; "
              # top-level, NOT logical: the flow layer is promoted into it
              f"E1 top-level {e1.verdict}")
        for line in ((e1.as_dict().get("stats") or {}).get("flow") or {}).get("lines", [])[:2]:
            print(f"  {line}")  # the flow verdict and its COVERAGE, never one without the other
        if "why_not_tqec" in record:
            print(f"  tqec did not decide: {record['why_not_tqec']}")
        if (report.stats.get("tqec") or {}).get("angle_split"):
            print(f"  NOTE: {report.stats['tqec']['angle_split']['message']}")
    return 0 if record["verdict"] == V.PASS else 1


if __name__ == "__main__":
    sys.exit(main())
