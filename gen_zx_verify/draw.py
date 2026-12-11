"""Pictures of the dated ZX diagram, in pyzx's own standard drawing.

  original/<stem>.png   the diagram exactly as the translator read it out of the
                        schedule, before the verifier touches it, drawn by
                        ``pyzx.draw_matplotlib`` with nothing added
  failed/<stem>.png     the same drawing with pyzx's vertex labels on and a
                        caption naming the rotation applied too early, the
                        outcome it needed, and the slot of each

Placement is pyzx's: a vertex sits at (row, -qubit).  Row is set to the slot
at which the vertex's wire takes part, so time runs left to right, and qubit to
its wire; spiders sharing a slot on one wire are spread along the row so none
overlap.  Colours and edge styles are pyzx's defaults (Z green, X red,
Hadamard edges blue).

MPLCONFIGDIR is set before matplotlib is imported: where ~/.matplotlib is not
writable the import otherwise prints a cache warning over the verdict.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(
    os.environ.get("TMPDIR", tempfile.gettempdir()), "mpl"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ORIGINAL, FAILED = "original", "failed"


def _layout(dz) -> tuple[dict[int, tuple[float, float]], list[int], int]:
    """Positions, the wires' sorted ids, and the slot range.  Wires are ranked
    so the picture has no empty rows."""
    ranks = {q: i for i, q in enumerate(sorted({x.q for x in dz.vertices.values()}))}
    cells: dict[tuple[int, int], list[int]] = {}
    for v, x in dz.vertices.items():
        cells.setdefault((x.t, ranks[x.q]), []).append(v)
    pos: dict[int, tuple[float, float]] = {}
    for (t, r), ids in cells.items():
        ids.sort()
        k = len(ids)
        for i, v in enumerate(ids):
            dx = 0.0 if k == 1 else -0.36 + 0.72 * i / (k - 1)
            pos[v] = (t + dx, float(r))
    return pos, sorted(ranks), len(ranks)


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _pyzx_figure(dz, labels: bool):
    """The diagram drawn by pyzx's own ``draw_matplotlib``, nothing added: Z
    spiders green, X red, Hadamard edges blue, boundaries as pyzx draws them.
    pyzx places a vertex at (row, -qubit); row is set to the vertex's slot, so
    left to right is time, and qubit to its wire.  Spiders sharing a slot on one
    wire are spread along the row so none overlap."""
    import pyzx as zx
    g, o2n, _ = dz.to_pyzx()
    pos, _qs, n_rows = _layout(dz)
    for v, (x, y) in pos.items():
        g.set_row(o2n[v], x)
        g.set_qubit(o2n[v], y)
    ts = [x for x, _y in pos.values()] or [0]
    width = max(6.0, min(40.0, 1.2 * (max(ts) - min(ts) + 2)))
    height = max(2.0, min(30.0, 0.9 * (n_rows + 1)))
    import warnings
    with warnings.catch_warnings():
        # pyzx calls plt.show(), which only warns under the Agg backend
        warnings.simplefilter("ignore", UserWarning)
        fig = zx.draw_matplotlib(g, labels=labels, figsize=(width, height))
    return fig, o2n


def zx_to_png(dz, out: Path) -> Path:
    """The diagram exactly as read out of the schedule, in pyzx's standard drawing."""
    fig, _ = _pyzx_figure(dz, labels=False)
    return _save(fig, Path(out).expanduser())


def failed_png(dz, result, out: Path) -> Path:
    """The same standard drawing, with pyzx's vertex labels on, and a caption
    naming the rotation applied too early and the outcome it needed.  The
    labels are pyzx's vertex indices; the caption gives each one's slot."""
    fig, o2n = _pyzx_figure(dz, labels=True)
    lines = []
    for viol in result.broken:
        prod = ", ".join(str(o2n[p]) for p in viol.producer if p in o2n)
        when = "same slot" if viol.margin == 0 else f"{-viol.margin} slot(s) later"
        lines.append(f"rotation {o2n[viol.consumer]} applied at slot {viol.injected_at} needs the "
                     f"{viol.type}-type outcome of {{{prod}}}, which exists after slot "
                     f"{viol.produced_after} ({when})")
    fig.suptitle(f"{dz.stem}: {result.verdict} ({'focused' if result.focus else 'non-focused'})\n"
                 + "\n".join(lines[:6]), fontsize=8, x=0.01, ha="left")
    return _save(fig, Path(out).expanduser())


def save_pngs(dz, results, out_dir: Path) -> list[Path]:
    """``out_dir/original/<stem>.png`` always; ``out_dir/failed/<stem>.png`` for
    every flow variant whose dependency check failed (a non-focused one is
    suffixed ``_nonfocused``)."""
    out_dir = Path(out_dir).expanduser()
    written = [zx_to_png(dz, out_dir / ORIGINAL / f"{dz.stem}.png")]
    for r in results:
        if r.violated:
            suffix = "" if r.focus else "_nonfocused"
            written.append(failed_png(dz, r, out_dir / FAILED / f"{dz.stem}{suffix}.png"))
    return written
