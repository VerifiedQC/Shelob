"""3D voxel view of a routed schedule.

    shelob-view3d <stem-or-path> [--save PATH]
                  [--elev E] [--azim A] [--ir-dir DIR]
                  [--style voxels|pipes] [--pipe-length L] [--pipe-width W]
                  [--hide-idle] [--chip ROWSxCOLS]

Two styles. ``--style voxels`` (default) is the router's picture: one colour
per spider, described below. ``--style pipes`` is the TQEC / TopoLS block-graph
picture built by :mod:`pipe_diagram`: unit cubes whose faces carry the boundary
type (X light red, Z light blue), yellow Hadamard blocks, grey T/S pickups and
resets, with spacing pipes between adjacent cubes so the lattice reads airy;
idle patches are vertical memory pipes unless ``--hide-idle``. The two share the
loading and ``--save``.

The schedule is drawn as colored cubes in (x=col, y=row, z=timestep) space --
the pipe diagram the router actually built, as routed.

Idle time is hidden: only activity is drawn (measurement-slice patches, op
commit regions and ports, corridors, S patches, and concluding caps -- caps
translucent so settling reads differently from live corridors). ``init``,
``no-op`` and ``reset`` patch slices render nothing, so a patch appears
exactly when it participates. Colors use the 2D viewer's palette, dealt over
the DRAWN spiders only, one per base spider, so a spider split across timesteps
(``_pN`` parts) reads as one pipe.

Backend note: an import chain may already have forced the ``Agg`` backend
(``helpers.zx_png`` and ``helpers.visualize_optimization_data`` do at import time).
That is why
``matplotlib.pyplot`` is imported INSIDE the render path here, after
:func:`_pick_interactive_backend` has switched to a windowed backend (``--save``
keeps Agg).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

from shelob.postprocess.schedule_doc import chip_extent, load_schedule
from shelob.routing.cell_tags import ROLE_MEAS, parse_role, xy_rc
from shelob.routing.record_names import partial_root
from shelob.translation.seams import op_name
from shelob.visualize import schedule_viewer as sv
from shelob.visualize.pipe_diagram import GREY, H, X, Z, build_pipe_diagram
from shelob.visualize.pipe_geometry import PALETTE, quads_for

Coord = tuple[int, int]

# Cell-class priority (higher wins when one (row, col, t) is claimed twice)
# and the alpha each class renders with. Caps are the only translucent class:
# mplot3d depth-sorts translucent faces only approximately, so keeping every
# other class opaque avoids visible sorting artifacts.
_PRI_CAP, _PRI_PATH, _PRI_REGION, _PRI_PATCH = 1, 2, 3, 4
# H block: the merge patch of a Hadamard leg (``op["h_blocks"]``), where the
# pipe's type flips. Drawn in a fixed gold so the domain wall reads as a wall
# inside the spider's pipe rather than as one more cell of it.
_PRI_HBLOCK = 5
_ALPHA = {_PRI_CAP: 0.40, _PRI_PATH: 0.95, _PRI_REGION: 0.95, _PRI_PATCH: 0.95, _PRI_HBLOCK: 0.95}
_HBLOCK_RGB = (0.95, 0.78, 0.15)
_FALLBACK_RGB = (0.5, 0.5, 0.5)
_VOXEL_WARN_THRESHOLD = 50_000
# --style pipes draws one Poly3DCollection per axes; ~20k quads redraw in about
# a second on a laptop, 80k in four, so interactive rotation stops being usable
# somewhere past this many quads per figure
_QUAD_WARN_THRESHOLD = 40_000


def _active_patches(step: dict[str, Any]) -> dict[Coord, str]:
    """``(row, col) -> base spider`` for patches measuring this timestep.

    Only ``meas_x/meas_z <spider>`` roles count as activity; ``init``,
    ``no-op`` and ``reset`` slices are idle time and stay invisible.
    """
    out: dict[Coord, str] = {}
    for qid, role in step["qubits"].items():
        parsed = parse_role(role)
        if parsed is None or parsed.kind != ROLE_MEAS:
            continue
        xy = step["qubit_xy"].get(qid)
        if xy is None:
            continue
        out[xy_rc(xy)] = partial_root(parsed.name)
    return out


# no_op holds a patch and reset hands one over -- both are idle time on a
# cell the patch occupies anyway, and hide-idle means they render nothing
_IDLE_OP_KINDS = frozenset({"no_op", "reset"})


def _region_and_port_cells(step: dict[str, Any]) -> dict[Coord, str]:
    """``(row, col) -> base spider`` for measurement ops' commit geometry.

    ``sv.realized_regions`` is not reused here: it includes no-op and reset
    regions (their region IS the patch cell), which the 2D viewer wants drawn
    but hide-idle must not.
    """
    out: dict[Coord, str] = {}
    for op in step.get("operations", []):
        if str(op.get("kind")) in _IDLE_OP_KINDS:
            continue
        if not op.get("ancillas"):
            continue
        spider = partial_root(op_name(op))
        for rc in op.get("region") or ():
            out[(int(rc[0]), int(rc[1]))] = spider
        for port in op.get("ports") or ():
            out[(int(port[1]), int(port[2]))] = spider
    return out


def _step_cells(step: dict[str, Any]) -> dict[Coord, tuple[str, int]]:
    """``(row, col) -> (base spider, priority)`` for one timestep's activity."""
    out: dict[Coord, tuple[str, int]] = {}
    for coord, (spider, is_concluding, _is_s_patch) in sv.cells_for_timestep(step).items():
        out[coord] = (partial_root(spider), _PRI_CAP if is_concluding else _PRI_PATH)
    for coord, spider in _region_and_port_cells(step).items():
        out[coord] = (spider, _PRI_REGION)
    for coord, spider in _active_patches(step).items():
        out[coord] = (spider, _PRI_PATCH)
    for op in step.get("operations", []):
        if not op.get("ancillas"):
            continue
        for _qubit, hr, hc in op.get("h_blocks") or ():
            out[(int(hr), int(hc))] = (partial_root(op_name(op)), _PRI_HBLOCK)
    return out


def _drawn_spider_colors(doc: dict[str, Any]) -> dict[str, tuple]:
    """One color per spider that actually renders, first-appearance order.

    ``sv.spider_colors`` assigns over every name in the document -- including
    ``noop_*`` fillers, which hide-idle never draws. Reusing it here would
    burn palette slots on invisible names (and list them in the legend), so
    the same tab20+tab20b palette is dealt over the DRAWN names only.

    Deal order matters more here than in 2D: three pipes in near-identical
    shades sitting corner-to-corner in 3D read as ONE broken pipe (tof_3's
    phase_87/90/96 all landed in tab20b's maroon family and looked like an
    invalid kitty-corner connection). tab20 is dark/light PAIRS per hue and
    tab20b is 4-shade FAMILIES per hue, so a straight concatenation deals
    same-hue neighbours back to back; instead the shades are strided so
    consecutive assignments always come from different hues.
    """
    seen: list[str] = []
    for step in doc["timesteps"]:
        for cells in (_step_cells(step),):
            for spider, _priority in cells.values():
                if spider not in seen:
                    seen.append(spider)
    tab20 = list(matplotlib.colormaps["tab20"].colors)
    tab20b = list(matplotlib.colormaps["tab20b"].colors)
    palette = (
        tab20[0::2]      # 10 distinct dark hues
        + tab20b[0::4]   # 5 more hues (darkest of each family)
        + tab20[1::2]    # the light partners
        + tab20b[2::4]   # mid shades
        + tab20b[1::4]
        + tab20b[3::4]
    )
    return {name: palette[i % len(palette)] for i, name in enumerate(seen)}


def _extent(doc: dict[str, Any]) -> tuple[int, int]:
    """``(rows, cols)`` covering patches, cells, AND op regions/ports.

    ``schedule_doc.chip_extent`` covers patches, cells and op regions; ports can
    reach further, and a voxel outside the array must be an error, not a silent crop.
    """
    rows, cols = chip_extent(doc)
    for step in doc["timesteps"]:
        for (r, c) in _region_and_port_cells(step):
            rows = max(rows, r + 1)
            cols = max(cols, c + 1)
    return rows, cols


def group_footprints(doc: dict[str, Any]) -> dict[str, dict[int, set[Coord]]]:
    """``base spider -> {timestep -> drawn (row, col) cells}`` for a document."""
    out: dict[str, dict[int, set[Coord]]] = {}
    for t, step in enumerate(doc["timesteps"]):
        for coord, (spider, _priority) in _step_cells(step).items():
            out.setdefault(spider, {}).setdefault(t, set()).add(coord)
    return out


def pipe_is_connected(footprint: dict[int, set[Coord]]) -> bool:
    """Face-connectivity of one pipe over (row, col, timestep) voxels.

    Two voxels connect through a shared FACE only: 4-neighbourhood within a
    slice, or the same cell in adjacent slices. Corner ("kitty-corner")
    contact does not count -- that is exactly the defect this check exists to
    surface.
    """
    vox = {(r, c, t) for t, cells in footprint.items() for (r, c) in cells}
    if not vox:
        return True
    start = next(iter(vox))
    seen = {start}
    stack = [start]
    while stack:
        r, c, t = stack.pop()
        for nb in ((r - 1, c, t), (r + 1, c, t), (r, c - 1, t), (r, c + 1, t), (r, c, t - 1), (r, c, t + 1)):
            if nb in vox and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen == vox


def check_pipes(doc: dict[str, Any]) -> int:
    """Print every pipe whose drawn footprint is not face-connected in 3D.

    A disconnection is serialized partial-commit geometry the router's live state
    connected through cells the JSON does not record. Returns the number of
    disconnected pipes.
    """
    fps = group_footprints(doc)
    bad = sorted(s for s, fp in fps.items() if not pipe_is_connected(fp))
    if bad:
        print(f"routed: {len(bad)} of {len(fps)} pipe(s) not face-connected: {', '.join(bad)}")
    else:
        print(f"routed: all {len(fps)} pipe(s) face-connected")
    return len(bad)


_IDLE_RGBA = (0.55, 0.57, 0.62, 0.10)  # faint gray: a placed patch doing nothing


def build_voxels(
    doc: dict[str, Any],
    colors: dict[str, tuple],
    shape: tuple[int, int, int],
    *,
    show_idle: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(filled, facecolors)`` voxel arrays for one schedule document.

    ``shape`` is ``(cols, rows, T)`` -- ``ax.voxels`` dimension order is
    x, y, z, so a transposed array would render silently rotated (the unit
    tests pin exact ``filled[c, r, t]`` entries against that). ``T`` must hold
    every timestep of ``doc``.
    """
    cols, rows, n_steps = shape
    filled = np.zeros(shape, dtype=bool)
    faces = np.zeros((*shape, 4), dtype=float)
    for t, step in enumerate(doc["timesteps"]):
        if t >= n_steps:
            raise ValueError(
                f"timestep {t} does not fit the shared z axis of {n_steps} slices"
            )
        for (r, c), (spider, priority) in _step_cells(step).items():
            if not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(
                    f"timestep {t}: cell ({r}, {c}) outside the {rows}x{cols} extent"
                )
            filled[c, r, t] = True
            rgb = _HBLOCK_RGB if priority == _PRI_HBLOCK else colors.get(spider, _FALLBACK_RGB)
            faces[c, r, t] = (*rgb[:3], _ALPHA[priority])
    if show_idle:
        # every placed-but-inactive patch slice as a faint gray voxel: the
        # patch world-lines the hide-idle default leaves invisible. This is
        # the picture behind the active-volume numbers -- 71% of active
        # volume is patch-slices and only ~2% of those are measuring.
        for t, step in enumerate(doc["timesteps"]):
            for qid, xy in step["qubit_xy"].items():
                r, c = xy_rc(xy)
                if not filled[c, r, t]:
                    filled[c, r, t] = True
                    faces[c, r, t] = _IDLE_RGBA
    return filled, faces


def _edge_colors(faces: np.ndarray) -> np.ndarray:
    """Darkened per-voxel edges: same-spider runs read as one pipe with seams."""
    return faces * np.array([0.6, 0.6, 0.6, 1.0])


def _pick_interactive_backend() -> str:
    """Switch off any Agg backend an import chain forced; fail with guidance."""
    for backend in ("MacOSX", "QtAgg", "TkAgg"):
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as plt  # some backends only fail here

            plt.figure()
            plt.close("all")
            return backend
        except Exception:
            continue
    raise SystemExit(
        "error: no interactive matplotlib backend available (tried MacOSX, "
        "QtAgg, TkAgg); use --save PATH to render a PNG instead"
    )


def _draw_axes(ax, filled: np.ndarray, faces: np.ndarray, title: str, *, elev: float, azim: float) -> None:
    cols, rows, n_steps = filled.shape
    ax.voxels(filled, facecolors=faces, edgecolors=_edge_colors(faces), linewidth=0.4)
    ax.set_xlabel("x (col)")
    ax.set_ylabel("y (row)")
    ax.set_zlabel("timestep")
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_zlim(0, n_steps)
    # match the 2D viewer's orientation (row 0 at the top-left) so the two
    # viewers read the same way on the same schedule
    ax.invert_yaxis()
    # cap the box height at 1.5x the chip's larger side: tall schedules would
    # otherwise render as unreadable needles, short ones stay true-scale
    zscale = min(1.0, 1.5 * max(cols, rows) / max(n_steps, 1))
    ax.set_box_aspect((cols, rows, n_steps * zscale))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11)


def _lattice_ticks(lo: float, hi: float, pitch: float) -> tuple[list[float], list[str]]:
    """Tick positions at cube centres, labelled with the cell / timestep index."""
    first, last = int(np.ceil(lo / pitch)), int(np.floor((hi - 1.0) / pitch))
    if last < first:
        return [], []
    stride = max(1, (last - first) // 12 + 1)  # at most ~12 labelled ticks
    idx = list(range(first, last + 1, stride))
    return [i * pitch + 0.5 for i in idx], [str(i) for i in idx]


def _draw_pipe_axes(
    ax, verts: np.ndarray, rgba: np.ndarray, limits, title: str, *, pitch: float, elev: float, azim: float,
    time_pitch: float | None = None,
) -> None:
    """One opaque ``Poly3DCollection`` per axes: mplot3d depth-sorts faces only
    WITHIN a collection, so everything (cubes, pipes, world-lines) goes in one.
    Uniform thin edges show the lattice where pipe and cube are flush; ticks are
    relabelled with cell and timestep indices, not pitch units."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    (x0, x1), (y0, y1), (z0, z1) = limits
    if len(verts):
        coll = Poly3DCollection(
            verts, facecolors=rgba, edgecolors=(0.0, 0.0, 0.0, 0.3), linewidths=0.3, zsort="average"
        )
        ax.add_collection3d(coll)
    ax.set_xlabel("x (col)")
    ax.set_ylabel("y (row)")
    ax.set_zlabel("timestep")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    for setter, labeller, lo, hi, p in (
        (ax.set_xticks, ax.set_xticklabels, x0, x1, pitch),
        (ax.set_yticks, ax.set_yticklabels, y0, y1, pitch),
        (ax.set_zticks, ax.set_zticklabels, z0, z1, time_pitch or pitch),
    ):
        ticks, labels = _lattice_ticks(lo, hi, p)
        setter(ticks)
        labeller(labels)
    ax.invert_yaxis()  # same orientation as the voxel style and the 2D viewer
    dx, dy, dz = x1 - x0, y1 - y0, max(z1 - z0, 1.0)
    zscale = min(1.0, 1.5 * max(dx, dy) / dz)
    ax.set_box_aspect((dx, dy, dz * zscale))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11)


def _pipe_legend_handles():
    from matplotlib.lines import Line2D

    labels = ((X, "X boundary"), (Z, "Z boundary"), (H, "Hadamard block"), (GREY, "T/S pickup, reset"))
    return [
        Line2D([], [], marker="s", linestyle="", markersize=8,
               markerfacecolor=PALETTE[kind], markeredgecolor="#444444", label=label)
        for kind, label in labels
    ]


def _legend_handles(colors: dict[str, tuple]):
    from matplotlib.lines import Line2D

    cap = 18  # legend entries before "... +N more"

    handles = [
        Line2D([], [], marker="s", linestyle="", markersize=8,
               markerfacecolor=rgb, markeredgecolor="none", label=name)
        for name, rgb in list(colors.items())[:cap]
    ]
    extra = len(colors) - cap
    if extra > 0:
        handles.append(
            Line2D([], [], marker="s", linestyle="", markersize=8,
                   markerfacecolor="#888888", markeredgecolor="none",
                   label=f"... +{extra} more")
        )
    return handles


def render(
    doc: dict[str, Any],
    *,
    stem: str,
    elev: float,
    azim: float,
    save: Path | None,
    show_idle: bool = False,
    style: str = "voxels",
    pipe_length: float = 2.0,
    pipe_width: float = 1.0,
    chip: tuple[int, int] | None = None,
    hide_idle: bool = False,
    flat_time: bool = False,
    strict_colours: bool = False,
) -> int:
    import matplotlib.pyplot as plt

    colors = _drawn_spider_colors(doc)
    rows, cols = _extent(doc)
    n_steps = len(doc["timesteps"])
    shape = (cols, rows, n_steps)
    title = "routed"

    if style == "pipes":
        # pickups hang off the lattice perimeter, so an explicit --chip must contain
        # everything the schedule touches
        if chip is not None and (chip[0] < rows or chip[1] < cols):
            raise SystemExit(f"error: --chip {chip[0]}x{chip[1]} does not contain the {rows}x{cols} extent")
        lattice = chip if chip is not None else (rows, cols)
        tpitch = 1.0 if flat_time else 1.0 + pipe_length
        diagram = build_pipe_diagram(doc, chip=lattice, show_idle=not hide_idle, strict=strict_colours)
        if diagram.violations:
            # The record asks the lattice for something it cannot do; the
            # picture is still the record, so it is drawn -- and said so.
            print(
                f"{title}: {len(diagram.violations)} lattice violation(s) in the record, e.g. "
                f"{diagram.violations[0]}",
                file=sys.stderr,
            )
        verts, rgba, limits = quads_for(diagram, pipe_length=pipe_length, pipe_width=pipe_width, flat_time=flat_time)
        limits = (limits[0], limits[1], (0.0, n_steps * tpitch))
        total = len(verts)
        if total > _QUAD_WARN_THRESHOLD:
            print(
                f"warning: {total} faces -- interactive rendering will be slow; "
                f"consider --save PATH or --hide-idle",
                file=sys.stderr,
            )
        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(projection="3d")
        _draw_pipe_axes(ax, verts, rgba, limits, title, pitch=1.0 + pipe_length, elev=elev, azim=azim, time_pitch=tpitch)
        legend_handles = _pipe_legend_handles()
    elif style == "voxels":
        filled, faces = build_voxels(doc, colors, shape, show_idle=show_idle)
        total = int(filled.sum())
        if total > _VOXEL_WARN_THRESHOLD:
            print(
                f"warning: {total} filled voxels -- interactive rendering will be "
                f"slow; consider --save PATH",
                file=sys.stderr,
            )

        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(projection="3d")
        _draw_axes(ax, filled, faces, title, elev=elev, azim=azim)
        legend_handles = _legend_handles(colors)
    else:
        raise ValueError(f"unknown style {style!r}")

    fig.suptitle(f"{stem} -- 3D schedule", fontsize=12)

    fig.legend(handles=legend_handles, loc="center right", fontsize=7)
    fig.subplots_adjust(right=0.86)

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {save}")
    else:
        plt.show()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelob-view3d",
        description=(
            "Draw a routed schedule in 3D (chip rows and columns by timestep), either as "
            "voxels with one colour per spider or as a TQEC-style pipe diagram. The "
            "input is a circuit name or a schedule JSON path."
        ),
    )
    parser.add_argument("schedule", help="Circuit name without extension, looked up in the shared spiders_schedule directory (or the --ir-dir one), or a path to a schedule JSON file.")
    parser.add_argument("--save", type=Path, default=None, metavar="PATH", help="Write the picture to the PNG file PATH instead of opening a window.")
    parser.add_argument("--elev", type=float, default=25.0, help="Initial camera elevation, in degrees (default 25).")
    parser.add_argument("--azim", type=float, default=-60.0, help="Initial camera azimuth, in degrees (default -60).")
    parser.add_argument(
        "--show-idle",
        action="store_true",
        help="--style voxels: also draw patches while they are idle, as faint grey "
        "voxels. Hidden by default.",
    )
    parser.add_argument(
        "--ir-dir",
        type=Path,
        default=None,
        help="Read the schedule from IR_DIR/spiders_schedule/, the directory given to shelob --ir-dir.",
    )
    parser.add_argument(
        "--check-pipes",
        action="store_true",
        help="Draw nothing; instead report every pipe whose 3D footprint is not "
        "face-connected, and exit with status 1 if there is any.",
    )
    parser.add_argument(
        "--style",
        choices=("voxels", "pipes"),
        default="voxels",
        help="'voxels' (default): one colour per spider. 'pipes': TQEC-style block "
        "diagram with X faces red, Z faces blue, Hadamard blocks yellow, T/S "
        "magic-state pickups grey, and pipes between cubes.",
    )
    parser.add_argument(
        "--pipe-length",
        type=float,
        default=2.0,
        help="--style pipes: length of the pipes between cubes, in cube widths (default 2).",
    )
    parser.add_argument(
        "--pipe-width",
        type=float,
        default=1.0,
        help="--style pipes: width of pipes and idle-patch lines relative to a cube, greater than 0 and at most 1 (default 1).",
    )
    parser.add_argument(
        "--hide-idle",
        action="store_true",
        help="--style pipes: do not draw idle patches (by default they are drawn as vertical pipes).",
    )
    parser.add_argument(
        "--flat-time",
        action="store_true",
        help="--style pipes: no gap between consecutive timesteps; the gaps between cells remain.",
    )
    parser.add_argument(
        "--strict-colours",
        action="store_true",
        help=(
            "--style pipes: fail on a schedule record the lattice cannot realise (a merge "
            "joining faces of two different colours, or one whose target is off the chip) "
            "instead of drawing it. Without this option they are drawn and reported on stderr."
        ),
    )
    parser.add_argument(
        "--chip",
        default=None,
        metavar="ROWSxCOLS",
        help="--style pipes: lattice size, e.g. 9x9; magic-state pickups are drawn on "
        "its perimeter. Default: the area the schedule uses.",
    )
    args = parser.parse_args(argv)

    chip = None
    if args.chip:
        r, _, c = args.chip.lower().partition("x")
        chip = (int(r), int(c))

    schedule_dir = None  # the shared raw schedule directory
    if args.ir_dir is not None:
        ir_dir = args.ir_dir.expanduser().resolve()
        schedule_dir = ir_dir / "spiders_schedule"
        if not schedule_dir.is_dir():
            raise SystemExit(f"error: {schedule_dir} does not exist")

    path, doc = load_schedule(args.schedule, schedule_dir)

    if args.check_pipes:
        return 1 if check_pipes(doc) else 0

    if args.save is None:
        _pick_interactive_backend()
    return render(
        doc,
        stem=path.stem,
        elev=args.elev,
        azim=args.azim,
        save=args.save,
        show_idle=args.show_idle,
        style=args.style,
        pipe_length=args.pipe_length,
        pipe_width=args.pipe_width,
        chip=chip,
        hide_idle=args.hide_idle,
        flat_time=args.flat_time,
        strict_colours=args.strict_colours,
    )


if __name__ == "__main__":
    sys.exit(main())
