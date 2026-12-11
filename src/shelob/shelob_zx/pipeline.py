"""The depth-based pipeline: QASM -> ShelobZX model -> layered IR on disk.

Runs the walk layering's passes (``apply_walk_passes``), checks the edited model
is still equivalent to the simplified input, lays it out with ``to_layered_ir``
(layer == depth on wire), and writes the IR to
``translation/IR/Depth_Layered_IR/<stem>.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pyzx.graph.base import VertexType

from shelob.helpers.tensor_proof import format_proof, prove_tensor_equivalence
from shelob.shelob_zx.graph import NodeType, Role
from shelob.shelob_zx.idle_layers import drop_idle_layers as drop_idle_layers_pass
from shelob.shelob_zx.layered import to_layered_ir
from shelob.shelob_zx.model_store import encode_graph, model_path_for, wire_snapshot, write_model_file
from shelob.shelob_zx.pauli_flow import PHASE_FLOW_VARIANTS
from shelob.shelob_zx.passes import (
    DEFAULT_SPLIT_PHASES,
    SPLIT_PHASES_CHOICES,
    RENAMED_OUTPUT_FROM,
    remove_zero_node_wires,
    rename_diagonal_output_boundaries,
    resolve_boundary_partner,
    split_out_phases,
    split_phase_gadget_spines,
    assert_no_repeated_infra_wire_hub_contacts,
)
from shelob.shelob_zx.pyzx_bridge import assert_semantically_equivalent, from_pyzx, to_pyzx
from shelob.shelob_zx.walk_layering import (
    assert_no_diagonals,
    assert_no_same_wire_chords,
    assert_no_same_wire_fission_needed,
    layout_walk_lives,
)
from shelob.translation.qasm_to_zx import (
    DEFAULT_ZX_SIMP,
    ZX_SIMP_CHOICES,
    qasm_to_zx_with_graph_like,
)

DEPTH_LAYERED_DIR = (
    Path(__file__).resolve().parents[1] / "translation" / "IR" / "Depth_Layered_IR"
)
LAYERED_ZX_DIR = Path(__file__).resolve().parents[1] / "translation" / "IR" / "Layered_ZX"

# The paper configuration.  These are the defaults of :func:`run_depth_pipeline` and
# of the ``shelob`` command line (``controller.main`` imports them), so a plain call
# and a plain ``shelob <circuit>`` compile the same thing.

#: Pauli-flow ordering default, "focused": with
#: ordering off, gen_zx_verify found 85 of 164 mqt schedules applying a T
#: correction before the outcome that sets its sign (0 RESPECTS), and the
#: --split-phases all arm of the same build showed those orderings are avoidable.
DEFAULT_PAULI_FLOW = "focused"
#: --drop-idle-layers default. "on": on the
#: 300 s mqt+ising+heisenberg A/B it cut timesteps 2.77% (67 better, 1 worse).
DEFAULT_DROP_IDLE_LAYERS = "on"
#: --track-pauli-phases default. "on": every pi phase goes to
#: the classical Pauli frame instead of being routed. Steps aside to "off" under
#: --tensor_proof, which cannot pass with the pi phases outside the diagram, unless
#: "on" was asked for.
DEFAULT_TRACK_PAULI_PHASES = "on"
#: --remove-identity-spiders default, "all".  One-flag-off ablation on 13 circuits
#: of the cut arm: without it the geomean timesteps rise 9.9% (ZX-verified in every
#: run).  Steps aside under --zx-simp weak unless it was asked for.
DEFAULT_REMOVE_IDENTITY_SPIDERS = "all"
#: --cut-lives default: "on", the configuration the paper's results were produced
#: with (like --kinked-legs / --split-stars, ``routing.depth_schedule``).  "off" is
#: its ablation arm.
DEFAULT_CUT_LIVES = "on"


def depth_display_pyzx(model):
    """A pyzx copy of ``model`` laid out on the Layered-IR grid for viewing.

    x (pyzx ``row``) = the node's layer, numbered like the IR, so PNG column k is
    ``layers[k]``.  y (pyzx ``qubit``) = its wire's chip track, so wires sharing a
    patch share a row: data tracks at their qubit index, others on negative lines.
    A display copy only; the model and the IR are untouched.
    """
    graph = to_pyzx(model)

    # Wires sharing a chip track (``shelob_zx.tracks``) draw on one line, so patch
    # reuse is visible.  ``alias`` is None until ``to_layered_ir`` assigns tracks;
    # then every wire keeps its own row.
    def track_key(wire):
        return wire.alias if wire.alias is not None else ("wire", wire.key)

    # Data tracks claim their qubit index first, so an ancilla that inherits a
    # data patch lands on that data row.
    track_line: dict = {}
    for wire in model.wires():
        if wire.role is Role.DATA:
            track_line.setdefault(track_key(wire), float(wire.key[1]))

    display_line: dict = {}
    next_off = -1.0
    for wire in model.wires():
        key = track_key(wire)
        if key not in track_line:
            track_line[key] = next_off
            next_off -= 1.0
        display_line[wire.key] = track_line[key]
    spider_layers = sorted(
        {model.layer_of(node.id) for node in model.nodes() if node.is_spider()}
    )
    display_layer = {raw: float(i) for i, raw in enumerate(spider_layers)}

    for node_id in model.node_ids():
        node = model.node(node_id)
        if node.type in (NodeType.H_BOX, NodeType.BOUNDARY):
            continue  # boundaries are placed against their partner, below
        graph.set_qubit(node_id, display_line[model.wire_of(node_id)])
        graph.set_row(node_id, display_layer[model.layer_of(node_id)])

    # A boundary is drawn one column past the spider it connects to, not at the
    # grid edge: an edge placement draws a cross-wire output as a long diagonal,
    # and on a shared row reads as one continuous timeline through the wire that
    # inherited the patch.  Boundaries on the same spot fan out by column (renaming
    # can deliver two outputs from one wire's terminal cluster), and so does a
    # boundary that would land on a spider, e.g. the phase leaf spliced after its
    # partner.
    taken: set = {
        (graph.qubit(n), graph.row(n))
        for n in model.node_ids()
        if model.node(n).type not in (NodeType.H_BOX, NodeType.BOUNDARY)
    }
    for node_id in sorted(model.node_ids()):
        node = model.node(node_id)
        if node.type != NodeType.BOUNDARY:
            continue
        is_input = model.counted_depth_on_wire(node_id) == 0
        try:
            partner, _ = resolve_boundary_partner(model, node_id)
        except Exception:
            # Degenerate boundary (degree != 1, unresolvable bridge).  The edit
            # passes fail loud on those; a viewer still draws it, at the grid edge.
            partner = None
        if partner is None or not model.node(partner).is_spider():
            row = display_line[model.wire_of(node_id)]
            column = -1.0 if is_input else float(len(spider_layers))
        else:
            row = display_line[model.wire_of(partner)]
            column = display_layer[model.layer_of(partner)] + (-1.0 if is_input else 1.0)
        step = -1.0 if is_input else 1.0
        while (row, column) in taken:
            column += step
        taken.add((row, column))
        graph.set_qubit(node_id, row)
        graph.set_row(node_id, column)

        # Label the register slot: beside its partner, a permuted output sits on
        # the delivering wire's row, not its own.  Slot = the boundary's wire,
        # except a renamed output, whose stamp records the slot.
        slot = model.node(node_id).vdata.get(RENAMED_OUTPUT_FROM)
        if slot is None:
            key = model.wire_of(node_id)
            slot = key[1] if key[0] == "data" else None
        if slot is not None:
            graph.set_vdata(node_id, "register", f"{'in' if is_input else 'out'} q{int(slot)}")
    for node_id in model.node_ids():  # H_BOX markers: midpoint of their neighbours
        if model.node(node_id).type != NodeType.H_BOX:
            continue
        neighbors = sorted(model.neighbors(node_id))
        if neighbors:
            graph.set_qubit(node_id, sum(graph.qubit(n) for n in neighbors) / len(neighbors))
            graph.set_row(node_id, sum(graph.row(n) for n in neighbors) / len(neighbors))
    return graph


def _source_stamp(qasm_path: Path) -> dict:
    """Provenance of the QASM an IR was built from, for clobber detection."""
    stat = qasm_path.stat()
    return {
        "qasm": str(qasm_path.resolve()),
        "size": int(stat.st_size),
        "mtime": float(stat.st_mtime),
    }


def assert_ir_not_clobbering_other_source(out_path: Path, qasm_path: Path) -> None:
    """Fail loud before overwriting an IR built from a DIFFERENT circuit.

    IRs are named ``<stem>.json``, so the same stem in two benchmark directories
    lands on one file, and the router reads back whichever run wrote last.
    Re-running the same qasm overwrites normally; an IR with no ``source`` key is
    overwritten rather than treated as a conflict.
    """
    if not out_path.is_file():
        return
    try:
        existing = json.loads(out_path.read_text(encoding="utf-8")).get("source")
    except (json.JSONDecodeError, OSError):
        return  # unreadable/partial file: the rewrite is the fix, not the problem
    if not existing or "qasm" not in existing:
        return
    previous = Path(str(existing["qasm"]))
    if previous == qasm_path.resolve():
        return
    raise ValueError(
        f"{out_path} was built from a DIFFERENT circuit:\n"
        f"    existing: {previous}\n"
        f"    new:      {qasm_path.resolve()}\n"
        f"Both share the stem {qasm_path.stem!r}, so one would silently replace "
        f"the other and the router would read whichever landed last. Give each "
        f"run its own IR directory (--ir-dir), or delete the stale file."
    )


def apply_walk_passes(
    model, graph_like, *, pauli_flow: str | None = None, split_phases: str = DEFAULT_SPLIT_PHASES,
    cut_lives: bool = False,
) -> dict:
    """The walk layering's pass sequence, on ``model`` in place; returns its statistics.

    ``split_out_phases`` splits phases, ``layout_walk_lives`` holds every spider on
    the patch life the walk gave it, and ``split_phase_gadget_spines`` builds the
    phase gadgets (checked against the hubs the layout synchronised).  The walk
    leaves no same-wire double contact, chord or diagonal; assertions fail loud if
    one appears.  Output renaming delivers each output from the patch the walk left
    it on.  ``graph_like`` is the reduced diagram ``model`` was flattened from
    (``qasm_to_zx_with_graph_like``); ``split_phases`` is ``--split-phases``.
    """
    if split_phases not in SPLIT_PHASES_CHOICES:
        raise ValueError(f"split_phases must be one of {SPLIT_PHASES_CHOICES}, got {split_phases!r}")
    phase_splits = split_out_phases(model, mode=split_phases)
    leaf_of = {s["connectivity_node"]: s["phase_node"] for s in phase_splits}
    stats = layout_walk_lives(
        model, graph_like, leaf_of, pauli_flow=pauli_flow,
        cut_lives=cut_lives,
    )
    assert_no_same_wire_fission_needed(model)
    spines = split_phase_gadget_spines(model)
    assert_no_repeated_infra_wire_hub_contacts(model)
    built = sorted(s["source_hub"] for s in spines)
    predicted = stats.pop("predicted_spine_hubs")
    if built != predicted:
        raise ValueError(
            f"walk layering: the spine pass built gadgets on hubs {built}, but the walk "
            f"layout synchronised {predicted}"
        )
    assert_no_same_wire_chords(model)
    renamed = rename_diagonal_output_boundaries(model)
    assert_no_diagonals(model)
    model.assert_invariants()
    stats["gadgets"] = len(spines)
    stats["renamed_outputs"] = sum(1 for r in renamed if r["renamed"])
    stats["split_phases"] = split_phases  # recorded so a sweep can read the arm
    stats["phase_leaves"] = len(phase_splits)
    return stats


def _write_prepruned_ir(model, qasm_path, out_dir) -> None:
    """Write the UN-pruned model's IR as ``<stem>_prepruned.json`` (debug only).

    Called only when the equivalence check fails.  The plain ``<stem>`` never
    resolves here, so it cannot be mistaken for a routable IR; the clobber check is
    skipped so a failing run may overwrite its own previous post-mortem.
    """
    ir = to_layered_ir(model)
    ir["source"] = _source_stamp(qasm_path)
    ir["prepruned_debug_artifact"] = True
    path = (out_dir or DEPTH_LAYERED_DIR) / f"{qasm_path.stem}_prepruned.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ir, separators=(",", ":")), encoding="utf-8")
    print(f"wrote post-mortem IR (proof failed, un-pruned model): {path}")


def run_depth_pipeline(
    qasm_path: Path,
    *,
    verify: bool = True,
    tensor_proof: bool = False,
    zx_png_path: Path | None = None,
    walk_input_png_path: Path | None = None,  # --save-zx: the diagram extract_walk reads
    track_png_path: Path | None = None,
    out_dir: Path | None = None,
    fuse_cap: float | None = None,  # --fuse-cap (zx_simp="weak" only)
    # --pauli-flow {focused,nonfocused,off}; None = the default, "off" under full
    pauli_flow: str | None = None,
    zx_simp: str = DEFAULT_ZX_SIMP,  # --zx-simp
    split_phases: str = DEFAULT_SPLIT_PHASES,  # --split-phases {contact,all}
    # --remove-identity-spiders {all,chain,off}; None = the default, "off" under weak
    remove_identity_spiders: str | None = None,
    # --track-pauli-phases; None = the default, off under tensor_proof
    track_pauli_phases: bool | None = None,
    drop_idle_layers: bool = DEFAULT_DROP_IDLE_LAYERS == "on",  # --drop-idle-layers
    cut_lives: bool = DEFAULT_CUT_LIVES == "on",  # --cut-lives (its limits: shelob.settings)
) -> Path:
    """QASM -> simplified ZX -> model passes -> layered IR JSON; returns the path.

    The layering is the SpiderLS-style walk (``apply_walk_passes``); its statistics
    are recorded under ``layering``.  Tracks are shared first-fit (data qubits
    never), operation-free wires are pruned (``remove_zero_node_wires``), and the
    residual H_BOX count is recorded under ``hadamard_flatten``.

    ``verify`` (default on) checks the edited model against the simplified input
    with ``assert_semantically_equivalent``.  The front end is the ``--zx-simp``
    reduction then ``flatten_hadamard_edges``; phase splitting is left to
    ``split_out_phases``, which never removes edges.

    Every option defaults to the paper configuration, the ``shelob`` command line's
    defaults, and takes the command line's values (``"off"`` included).  Three defaults
    depend on another option: ``track_pauli_phases`` is off under ``tensor_proof`` and
    ``remove_identity_spiders`` off under ``zx_simp="weak"``, as on the command line;
    ``pauli_flow`` is off under ``zx_simp="full"``, which cannot take flow ordering
    (the command line refuses ``--zx-simp full`` without ``--pauli-flow off``).
    """
    if pauli_flow is None:
        pauli_flow = "off" if zx_simp == "full" else DEFAULT_PAULI_FLOW
    if pauli_flow not in (*PHASE_FLOW_VARIANTS, "off"):
        raise ValueError(
            f"pauli_flow must be one of {PHASE_FLOW_VARIANTS} or 'off', got {pauli_flow!r}"
        )
    if zx_simp not in ZX_SIMP_CHOICES:
        raise ValueError(f"zx_simp must be one of {ZX_SIMP_CHOICES}, got {zx_simp!r}")
    if zx_simp == "full" and pauli_flow != "off":
        # Flow ordering is applied in walk_layering._list_schedule; under `full` the
        # phases stay in gadget form, which it cannot schedule.
        raise ValueError(
            f"zx_simp='full' is a comparison arm without flow ordering; pass "
            f"pauli_flow='off' (got {pauli_flow!r})"
        )
    if remove_identity_spiders not in (None, "all", "chain", "off"):
        raise ValueError(
            f"remove_identity_spiders must be 'all', 'chain' or 'off', got {remove_identity_spiders!r}"
        )
    if remove_identity_spiders is None:
        remove_identity_spiders = "off" if zx_simp == "weak" else DEFAULT_REMOVE_IDENTITY_SPIDERS
    elif remove_identity_spiders != "off" and zx_simp == "weak":
        raise ValueError("remove_identity_spiders needs the fusions zx_simp='weak''s cap forbids")
    if track_pauli_phases is None:
        track_pauli_phases = DEFAULT_TRACK_PAULI_PHASES == "on" and not tensor_proof
    # below, None is "off" for both
    pauli_flow = None if pauli_flow == "off" else pauli_flow
    remove_identity_spiders = None if remove_identity_spiders == "off" else remove_identity_spiders
    if verify and zx_simp not in ("full", "teleport"):
        # The check compares the pipeline's EDITS (reduced diagram vs edited model).
        # It is validated only under `full` and `teleport`; other arms refuse it
        # rather than report an unestablished verdict.
        # NOTE: the check now falls back to an adjoint-composition proof when the
        # full_reduce normal forms differ; whether this refusal is still needed is open.
        raise ValueError(
            f"--zx-simp {zx_simp} cannot be validated by the ZX normal-form check: "
            f"it compares full_reduce normal forms and full_reduce is not confluent. "
            f"Re-run with --no-verify (and --tensor_proof for a real check)."
        )
    if fuse_cap is not None and zx_simp != "weak":
        raise ValueError(
            f"fuse_cap (--fuse-cap) is the weak arm's fusion cap and means nothing with "
            f"zx_simp={zx_simp!r}; pass --zx-simp weak (or --weak-reduce), or drop it."
        )
    if track_pauli_phases and tensor_proof:
        raise ValueError(
            "--track-pauli-phases moves the pi phases into the Pauli frame, so the diagram "
            "differs from the circuit by those Paulis and --tensor_proof cannot pass"
        )
    pauli_frame = {} if track_pauli_phases else None
    identity_stats = {"mode": remove_identity_spiders} if remove_identity_spiders else None
    original, graph_like = qasm_to_zx_with_graph_like(
        qasm_path, zx_simp=zx_simp, fuse_cap=fuse_cap,
        pauli_frame=pauli_frame, identity_stats=identity_stats,
    )
    model = from_pyzx(original)
    if walk_input_png_path is not None:
        # The graph-like diagram as extract_walk reads it, before flatten_hadamard_edges;
        # drawn from a re-spaced clone so the walk sees the untouched object.
        # Lazy: zx_png imports matplotlib, which a compile without --save-zx never needs.
        from shelob.helpers.zx_png import respaced_rows, save_png

        walk_input_png_path.parent.mkdir(parents=True, exist_ok=True)
        display = respaced_rows(graph_like)
        n_columns = len({display.row(v) for v in display.vertices()})
        save_png(display, walk_input_png_path, figsize=(max(12.0, 1.0 * n_columns), 4.0))
    walk_stats = apply_walk_passes(
        model, graph_like, pauli_flow=pauli_flow, split_phases=split_phases,
        cut_lives=cut_lives,
    )
    graph_like = None  # the walk is laid out; free the second diagram before the proof
    if drop_idle_layers:
        # Additive and ABSENT without the flag, so every other IR stays byte-identical.
        # Runs before the proof, which therefore covers the edited diagram.
        walk_stats["idle_layers"] = drop_idle_layers_pass(model, walk_stats)
    # Verify first, then prune: ``remove_zero_node_wires`` changes the diagram's
    # input/output arity, so the check would (correctly) reject the pruned graph.
    # The proof covers the fully-edited, un-pruned model.
    zx_equivalence = None
    if verify:
        try:
            assert_semantically_equivalent(original, to_pyzx(model))
        except Exception as _zx_exc:  # noqa: BLE001 - recorded and printed, never silent
            # Write the un-pruned model's IR under a `_prepruned` stem for the
            # post-mortem.  Best effort: a debug artifact must never mask the real error.
            try:
                _write_prepruned_ir(model, qasm_path, out_dir)
            except Exception:
                pass
            # Do not abort the compile: a failure is not a disproof (full_reduce is
            # not confluent, and the adjoint fallback proves only when it succeeds).
            # Routing continues; ZX_FAILED rides the IR, the schedule and the log line.
            zx_equivalence = {
                "status": "ZX_FAILED",
                "check": "assert_semantically_equivalent",
                "detail": str(_zx_exc)[:400],
            }
            print(f"ZX_FAILED {qasm_path.stem}: ZX equivalence check failed, "
                  f"full_reduce normal forms differ -- routing continues; "
                  f"the schedule carries zx_equivalence.status=ZX_FAILED "
                  f"({str(_zx_exc)[:160]})", file=sys.stderr)
    if tensor_proof:
        # Strongest check: compare against the QASM circuit's own unitary (raises on
        # mismatch or size limits).  Runs on the un-pruned model for the same arity
        # reason as the ZX check; neither proof covers what pruning removes.
        print(
            format_proof(prove_tensor_equivalence(qasm_path, to_pyzx(model)))
        )
    # Capture the proven (un-pruned) model so the model file can rebuild it from disk.
    unpruned = encode_graph(model)
    wires_before = wire_snapshot(model)
    # The pruned wires carry single-qubit Cliffords (H^k) on output-register qubits
    # (``remove_zero_node_wires``); the routed output lacks those qubits.
    remove_zero_node_wires(model)
    ir = to_layered_ir(model)
    # ``permutations`` / ``pruned_lines`` are always empty under the walk; drop them
    # at the next IR version bump (depth_schedule / translate_spiders / verify_zx
    # still read them).
    ir["permutations"] = []
    ir["pruned_lines"] = []
    ir["source"] = _source_stamp(qasm_path)  # which QASM, for the clobber check
    if zx_equivalence is not None:
        # ZX_FAILED rides the IR so the controller can stamp it onto the schedule;
        # absent on a healthy run.
        ir["zx_equivalence"] = zx_equivalence
    # How many Hadamards survived the flattening.
    ir["hadamard_flatten"] = {
        # constant; drop at the next IR version bump
        "minimized": False,
        "hboxes": sum(1 for v in original.vertices() if original.type(v) == VertexType.H_BOX),
    }
    if pauli_frame is not None:
        # The Paulis this IR leaves to the classical frame: the vertices whose phase is
        # their recorded phase plus pi (``PAULI_PI_KEY``), read off the final model, so
        # the routed schedule (its ``io`` block) can put each pi back.  Absent without
        # the flag.
        from shelob.translation.qasm_to_zx import PAULI_PI_KEY

        bits = sorted(n.id for n in model.nodes() if int(n.vdata.get(PAULI_PI_KEY, 0) or 0) % 2)
        by_degree: dict[str, int] = {}
        for v in bits:
            d = str(len(model.neighbors(v)))
            by_degree[d] = by_degree.get(d, 0) + 1
        # a bit pushed off the diagram: a Pauli on a register wire at its boundary, by slot
        # (the slot rule of ``verify_zx.model_register``)
        from shelob.shelob_zx.passes import RENAMED_OUTPUT_FROM
        from shelob.translation.qasm_to_zx import PAULI_X_KEY, PAULI_Z_KEY

        g = to_pyzx(model)
        boundaries = []
        for side, bounds in (("input", g.inputs()), ("output", g.outputs())):
            for b in bounds:
                x, z = (int(g.vdata(b, key, 0) or 0) % 2 for key in (PAULI_X_KEY, PAULI_Z_KEY))
                if x or z:
                    origin = g.vdata(b, RENAMED_OUTPUT_FROM, None)
                    slot = f"q{int(origin if origin is not None else g.qubit(b))}"
                    boundaries.append({"side": side, "slot": slot, "x": x, "z": z})
        ir["pauli_frame"] = {"tracked": pauli_frame.get("tracked", 0), "vertices": bits,
                             "by_degree": by_degree, "boundaries": boundaries,
                             "unsettled": pauli_frame.get("unsettled", 0)}
    if identity_stats is not None:
        # Additive and ABSENT without the flag, so every other IR stays byte-identical.
        ir["removed_identity_spiders"] = {"mode": remove_identity_spiders, **identity_stats}
    ir["layering"] = {"mode": "walk", **walk_stats}
    if isinstance(ir["layering"].get("pauli_flow"), dict):
        # Stamp the ZX reduction beside the flow variant and pyzx version: it
        # changes the flow DAG's edge set but leaves no marker in it, so a re-run
        # could otherwise validate against a different DAG.
        ir["layering"]["pauli_flow"]["zx_simp"] = zx_simp
    out_path = (out_dir or DEPTH_LAYERED_DIR) / f"{qasm_path.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert_ir_not_clobbering_other_source(out_path, qasm_path)
    model_path = model_path_for(out_path)
    assert_ir_not_clobbering_other_source(model_path, qasm_path)
    ir_text = json.dumps(ir, separators=(",", ":"))
    out_path.write_text(ir_text, encoding="utf-8")
    # The pruned model whose vertex ids the IR names, saved for the schedule -> ZX
    # check (``model_store``).  ``proofs`` says which checks ran on the un-pruned model.
    write_model_file(
        model_path,
        model,
        unpruned=unpruned,
        wires_before=wires_before,
        ir_path=out_path,
        ir_text=ir_text,
        source=ir["source"],
        proofs={
            # the proof PASSED, not merely ran: verify_zx reads a truthy entry as "M is
            # certified equivalent to the circuit", so a ZX_FAILED compile records False
            "zx_normal_form": bool(verify) and zx_equivalence is None,
            "tensor": bool(tensor_proof),
            # Always None; drop at the next model-file version bump
            # (verify_zx / verify_tqec read it with .get).
            "epsilon_bound": None,
        },
    )
    if zx_png_path is not None:  # depth-grid view: x = layer, y = wire line
        # Lazy: zx_png imports matplotlib, which a compile without --save-zx never needs.
        from shelob.helpers.zx_png import save_png

        display = depth_display_pyzx(model)
        n_layers = 1 + max(model.layer_of(n.id) for n in model.nodes())
        n_lines = sum(1 for _ in model.wires())
        zx_png_path.parent.mkdir(parents=True, exist_ok=True)
        save_png(
            display,
            zx_png_path,
            figsize=(max(12.0, 0.8 * n_layers), max(4.0, 0.45 * n_lines)),
        )
    if track_png_path is not None:  # track grid: x = layer, y = CHIP TRACK
        # Distinct from ``zx_png_path``: that draws one row per WIRE, so shared
        # tracks are invisible and pyzx's curved edges swamp a dense grid. This
        # one draws the packed chip, which is what the router actually sees.
        from shelob.visualize.track_grid import render_track_grid

        render_track_grid(model, ir, track_png_path,
                          title=f"{qasm_path.stem}")
    return out_path


if __name__ == "__main__":
    import sys

    qasm = Path(sys.argv[1]).expanduser().resolve()
    print(f"wrote {run_depth_pipeline(qasm)}")
