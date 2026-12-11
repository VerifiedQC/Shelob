"""Track-grid view of a compiled model: time across, chip tracks down.

The picture the layered IR actually describes:

* ``x`` is the IR layer, so left-to-right is time;
* ``y`` is the CHIP TRACK (``Wire.alias``, assigned by ``assign_shared_tracks``
  inside ``to_layered_ir``), NOT one row per wire.  Two wires that share a track
  therefore draw on ONE row as two disconnected segments, which is exactly the
  patch reuse the packer bought and the thing a per-wire layout hides;
* **data qubits are persistent horizontal wires** -- they are exempt from
  packing (``share_data_qubits=False``) and live from input to output boundary;
* **ancillae and phase spines appear and disappear**, drawn only across their
  live span.

Three things this renderer deliberately does differently from
``helpers.zx_png.save_png`` (which is pyzx's ``draw_matplotlib``):

1. **Straight edges.** pyzx curves them, which on a grid this dense is unreadable.
2. **H_BOX bridges are resolved to their endpoints.** An H_BOX is a Hadamard
   MARKER, not an operation: ``counted_depth_on_wire`` skips it, it owns no
   patch, and ``flatten_hadamard_edges`` parks it at the geometric midpoint of
   the edge it annotates.  Drawing an edge *via* that midpoint invents a long
   slanted line that does not exist -- and after ``split_diagonal_legs`` there
   are NO diagonals at all, so every real cross-wire edge is vertical.  The
   Hadamard is marked on the resolved edge instead.
3. **Untracked wires get no row.** An absorbed gadget tip (consumed by the phase
   op on its spine) and a ``--park-partials`` parked cell hold no chip track;
   giving them rows would draw dozens of phantom tracks.  They are marked on the
   row of whatever consumes them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from shelob.shelob_zx.graph import NodeType, Role  # noqa: E402
from shelob.shelob_zx.passes import hbox_bridge_endpoints  # noqa: E402

#: vdata ``kind`` strings drawn as pale-blue filler (mirrors helpers.zx_png).
NOOP_KINDS = frozenset(
    {
        "noop",
        "split_phase_layer_noop",
        "data_wire_noop",
        "diagonal_ancilla_noop",
        "layer_align_noop",
        "fission_diagonal_noop",
    }
)

_DATA_COLOR = "#333333"
_SPAN_COLOR = "#8a5fd0"
_EDGE_COLOR = "#1f77ff"
_Z_COLOR = "#7fc97f"
_X_COLOR = "#e8756b"
_NOOP_COLOR = "#9ecbff"
_H_COLOR = "#ffe066"
_TIP_COLOR = "#c026d3"


def render_track_grid(model, ir, path: Path, *, title: str | None = None) -> Path:
    """Render ``model`` (already laid out by ``to_layered_ir``) to ``path``.

    ``ir`` must be the dict that call returned -- the track assignment lives on
    the model's wires as ``alias``, but the occupied-layer list comes from the IR.
    """
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    raw = sorted({entry["layer"] for entry in ir["layers"]})
    xi = {layer: i for i, layer in enumerate(raw)}
    n_layers = len(xi)
    if not n_layers:
        raise ValueError("IR has no layers to draw")

    rows: dict = {}
    spans: dict[int, list[tuple[int, int]]] = {}
    untracked = []
    for wire in model.wires():
        live = [
            xi[model.layer_of(n)]
            for n in wire.nodes()
            if model.node(n).type not in (NodeType.BOUNDARY, NodeType.H_BOX)
            and model.layer_of(n) in xi
        ]
        if not live:
            continue
        if wire.alias is None:
            untracked.append(wire)
            continue
        rows[wire.key] = wire.alias
        spans.setdefault(wire.alias, []).append((min(live), max(live)))

    n_rows = max(rows.values()) + 1 if rows else 1
    fig, ax = plt.subplots(
        figsize=(max(10.0, n_layers * 0.30), max(5.0, n_rows * 0.26))
    )

    data_rows = {
        rows[w.key]: w
        for w in model.wires()
        if w.role is Role.DATA and w.key in rows
    }
    for row, wire in data_rows.items():
        ax.plot([-0.6, n_layers - 0.4], [row, row],
                color=_DATA_COLOR, lw=1.4, zorder=1)
        ax.text(-1.0, row, f"q{wire.key[1]}", ha="right", va="center",
                fontsize=7, color="#0b6e4f")

    for row, segments in spans.items():
        if row in data_rows:
            continue
        for lo, hi in segments:
            ax.plot([lo, hi], [row, row], color=_SPAN_COLOR, lw=2.6,
                    solid_capstyle="butt", alpha=0.85, zorder=1)

    pos = {}
    for wire in model.wires():
        if wire.key not in rows:
            continue
        for n in wire.nodes():
            layer = model.layer_of(n)
            if layer in xi and model.node(n).type not in (
                NodeType.BOUNDARY,
                NodeType.H_BOX,
            ):
                pos[n] = (xi[layer], rows[wire.key])

    drawn: set[frozenset] = set()
    hadamards = []
    for node in model.nodes():
        if node.type != NodeType.H_BOX:
            continue
        pair = hbox_bridge_endpoints(model, node.id)
        if not pair:
            continue
        a, b = pair
        if a in pos and b in pos:
            drawn.add(frozenset((a, node.id)))
            drawn.add(frozenset((b, node.id)))
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], color=_EDGE_COLOR, lw=0.7,
                    alpha=0.5, zorder=2)
            hadamards.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

    for (u, v), _kind in model.edge_items():
        if frozenset((u, v)) in drawn or u not in pos or v not in pos:
            continue
        (x1, y1), (x2, y2) = pos[u], pos[v]
        if (x1, y1) != (x2, y2):
            ax.plot([x1, x2], [y1, y2], color=_EDGE_COLOR, lw=0.7,
                    alpha=0.5, zorder=2)

    tips = []
    for wire in untracked:
        for n in wire.nodes():
            layer = model.layer_of(n)
            if layer not in xi or model.node(n).type == NodeType.BOUNDARY:
                continue
            host = next(
                (rows[model.wire_of(nb)] for nb in model.neighbors(n)
                 if model.wire_of(nb) in rows),
                None,
            )
            if host is not None:
                tips.append((xi[layer], host))
    if tips:
        ax.scatter([t[0] for t in tips], [t[1] for t in tips], s=26, marker="D",
                   facecolors="none", edgecolors=_TIP_COLOR, linewidths=0.7,
                   zorder=4)
    if hadamards:
        ax.scatter([h[0] for h in hadamards], [h[1] for h in hadamards], s=14,
                   marker="s", c=_H_COLOR, edgecolors="#8a6d00",
                   linewidths=0.4, zorder=4)

    for n, (x, y) in pos.items():
        node = model.node(n)
        if node.vdata.get("kind") in NOOP_KINDS:
            colour, size = _NOOP_COLOR, 7
        elif node.type == NodeType.X:
            colour, size = _X_COLOR, 13
        else:
            colour, size = _Z_COLOR, 13
        ax.scatter([x], [y], s=size, c=colour, edgecolors="#222222",
                   linewidths=0.25, zorder=3)

    n_tracks = len({e["track"] for e in ir["lines"].values() if "track" in e})
    ax.set_xlim(-2.5, n_layers + 0.5)
    ax.set_ylim(n_rows + 0.5, -1.5)  # track 0 at the top
    ax.set_xlabel("IR layer (time)")
    ax.set_ylabel("chip track")
    # The shape summary is ALWAYS shown -- it is the whole point of the view, and
    # a caller-supplied title (the pipeline passes the circuit stem) prefixes it
    # rather than replacing it.
    summary = (
        f"{n_layers} layers, {n_tracks} chip tracks, "
        f"{len(data_rows)} data qubits, {n_tracks - len(data_rows)} ancilla tracks"
    )
    ax.set_title(f"{title} — {summary}" if title else summary, fontsize=10)
    ax.grid(axis="x", color="#eeeeee", lw=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], color=_DATA_COLOR, lw=1.4, label="data qubit (persistent)"),
            Line2D([], [], color=_SPAN_COLOR, lw=2.6,
                   label="ancilla / phase spine (live span)"),
            Line2D([], [], marker="o", ls="", mfc=_Z_COLOR, mec="#222", label="Z spider"),
            Line2D([], [], marker="o", ls="", mfc=_X_COLOR, mec="#222", label="X spider"),
            Line2D([], [], marker="o", ls="", mfc=_NOOP_COLOR, mec="#222",
                   label="noop filler"),
            Line2D([], [], marker="D", ls="", mfc="none", mec=_TIP_COLOR,
                   label="magic state consumed (no track)"),
            Line2D([], [], marker="s", ls="", mfc=_H_COLOR, mec="#8a6d00",
                   label="Hadamard on the edge"),
        ],
        loc="lower right",
        fontsize=7,
        framealpha=0.9,
    )
    fig.savefig(out, bbox_inches="tight", dpi=170)
    plt.close(fig)
    return out
