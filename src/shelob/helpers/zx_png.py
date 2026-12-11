"""ZX-diagram PNG rendering for ``--save-zx``.  Pure rendering -- no graph edits.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pyzx as zx  # noqa: E402

NOOP_NODE_COLOR = "#1f77ff"
# vdata "kind" strings that render with the blue noop highlight (kept in sync
# with shelob_zx.passes -- stable IR vocabulary).
_NOOP_KINDS = frozenset(
    {
        "noop",
        "split_phase_layer_noop",
        "data_wire_noop",
        "layer_align_noop",
    }
)


def respaced_rows(graph: "zx.Graph") -> "zx.Graph":
    """A display copy with every distinct row moved to its rank (0, 1, 2, ...).

    pyzx's ``to_graph_like`` puts the identity spiders it inserts at fractional rows
    (0.3, 0.7) beside their neighbour, and the drawer's fixed circle size overlaps
    them, hiding the Hadamard edges between.  Only rows move; ``graph`` is untouched.
    """
    out = graph.clone()
    rank = {row: float(i) for i, row in enumerate(sorted({out.row(v) for v in out.vertices()}))}
    for v in out.vertices():
        out.set_row(v, rank[out.row(v)])
    return out


def noop_nodes(graph: "zx.Graph") -> list[int]:
    """All vertices tagged with a noop ``kind``."""
    return [v for v in graph.vertices() if graph.vdata(v, "kind") in _NOOP_KINDS]


def save_png(
    graph: "zx.Graph",
    path: Path,
    *,
    labels: bool = True,
    figsize: tuple[float, float] = (12, 4),
    phase_line_columns: Iterable[float] | None = None,
) -> Path:
    """Save a ZX graph visualization as a PNG."""
    out_path = path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
        fig = zx.draw_matplotlib(graph, labels=labels, figsize=figsize)
    color_noop_nodes(fig, graph)
    annotate_boundary_registers(fig, graph)
    draw_phase_lines(fig, phase_line_columns or [])
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def draw_phase_lines(fig, columns: Iterable[float]) -> None:
    """Draw red vertical marker lines at phase-gadget columns."""
    if not fig.axes:
        return
    axis = fig.axes[0]
    for column in sorted(set(round(float(value), 6) for value in columns)):
        axis.axvline(
            x=column,
            color="red",
            linewidth=1.2,
            alpha=0.65,
            zorder=2,
        )


def annotate_boundary_registers(fig, graph: "zx.Graph", *, color: str = "#0b6e4f") -> None:
    """Write each boundary's register slot ("in q4" / "out q1") beneath it.

    Only vertices carrying a ``register`` vdata get a label, which
    ``shelob_zx.pipeline.depth_display_pyzx`` stamps on boundaries alone -- so a
    graph from anywhere else renders exactly as before.  Drawn BELOW the node
    because pyzx's own ``labels=True`` vertex id sits above it.
    """
    if not fig.axes:
        return
    axis = fig.axes[0]
    for vertex in graph.vertices():
        text = graph.vdata(vertex, "register", None)
        if not text:
            continue
        axis.text(
            graph.row(vertex),
            -graph.qubit(vertex) - 0.22,
            str(text),
            ha="center",
            va="top",
            fontsize=7,
            color=color,
            zorder=4,
        )


def color_noop_nodes(fig, graph: "zx.Graph", *, color: str = NOOP_NODE_COLOR) -> None:
    """Paint tagged noop nodes blue on a PyZX matplotlib figure."""
    if not fig.axes:
        return
    axis = fig.axes[0]
    for vertex in noop_nodes(graph):
        position = (graph.row(vertex), -graph.qubit(vertex))
        axis.add_patch(
            patches.Circle(
                position,
                0.14,
                facecolor=color,
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )
        )
