"""Quads for a :class:`~shelob.visualize.pipe_diagram.PipeDiagram` (numpy only).

The lattice pitch is ``1 + pipe_length``: a unit cube sits at every drawn voxel
and the connecting pipes span the gaps, which is what makes the picture airy
(TQEC's default ``pipe_length`` is 2.0).  Coordinates keep the voxel viewer's
frame -- x = col, y = row, z = timestep -- so the two ``shelob-view3d`` styles
read the same way; the renderer inverts y as before (row 0 at the top).

Only closed faces are emitted: a cube face under a pipe or a flush world-line
box, and a pipe's two ends, are never drawn, so a run of same-typed boxes reads
as one pipe with seams and mplot3d has nothing coplanar to mis-sort.
"""

from __future__ import annotations

import numpy as np

from shelob.visualize.pipe_diagram import (
    GREY,
    H,
    OPEN,
    X,
    Z,
    PipeDiagram,
)

#: TQEC's ``interop/color.py`` X / Z / H, plus Shelob's idle grey for pickups and resets
PALETTE: dict[str, tuple[float, float, float]] = {
    X: (255 / 255, 127 / 255, 127 / 255),
    Z: (115 / 255, 150 / 255, 255 / 255),
    H: (255 / 255, 255 / 255, 101 / 255),
    GREY: (0.55, 0.57, 0.62),
}

Box = tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1


def _face_quad(box: Box, face: str) -> list[tuple[float, float, float]]:
    x0, x1, y0, y1, z0, z1 = box
    if face == "w":
        return [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]
    if face == "e":
        return [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]
    if face == "n":  # smaller row
        return [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]
    if face == "s":
        return [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
    if face == "down":
        return [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
    if face == "up":
        return [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    raise ValueError(f"not a face: {face!r}")


def quads_for(
    diagram: PipeDiagram, *, pipe_length: float = 2.0, pipe_width: float = 1.0, flat_time: bool = False
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """``(verts[N,4,3], rgba[N,4], ((xmin,xmax),(ymin,ymax),(zmin,zmax)))``.

    ``pipe_length`` is the gap between cubes (pitch is ``1 + pipe_length``);
    ``pipe_width`` the cross-section of pipes, stubs and world-line boxes,
    centred on the cube face (1.0 = flush with the cube, TQEC's look).
    ``flat_time`` removes the gap along TIME only:
    consecutive slices stack flush, time pipes and stubs collapse to nothing
    (their lateral faces are the stacked cubes' own), the spatial gap stays.
    """
    if pipe_length <= 0 or not (0 < pipe_width <= 1):
        raise ValueError(f"pipe_length must be > 0 and 0 < pipe_width <= 1, got {pipe_length}, {pipe_width}")
    pitch = 1.0 + pipe_length
    tpitch = 1.0 if flat_time else pitch
    off = (1.0 - pipe_width) / 2.0
    verts: list[list[tuple[float, float, float]]] = []
    colors: list[tuple[float, float, float, float]] = []

    def emit(box: Box, faces: dict[str, str]) -> None:
        for face, kind in faces.items():
            if kind == OPEN:
                raise ValueError(f"an OPEN face reached the geometry: {face} of {box}")
            verts.append(_face_quad(box, face))
            colors.append((*PALETTE[kind], 1.0))

    def cube_box(r: int, c: int, t: int) -> Box:
        x0, y0, z0 = c * pitch, r * pitch, t * tpitch
        return (x0, x0 + 1.0, y0, y0 + 1.0, z0, z0 + 1.0)

    for cube in diagram.cubes.values():
        emit(cube_box(*cube.node), cube.faces)

    for pipe in diagram.pipes:
        (ra, ca, ta), (rb, cb, tb) = pipe.a, pipe.b  # a < b along the axis (pipe_diagram)
        ax0, ax1, ay0, ay1, az0, az1 = cube_box(ra, ca, ta)
        bx0, bx1, by0, by1, bz0, bz1 = cube_box(rb, cb, tb)
        if pipe.axis == "col":
            box = (ax1, bx0, ay0 + off, ay1 - off, az0 + off, az1 - off)
        elif pipe.axis == "row":
            box = (ax0 + off, ax1 - off, ay1, by0, az0 + off, az1 - off)
        else:
            if flat_time:
                continue  # stacked flush: nothing to draw between the two cubes
            box = (ax0 + off, ax1 - off, ay0 + off, ay1 - off, az1, bz0)
        emit(box, pipe.faces)

    for stub in diagram.stubs:
        if flat_time:
            continue
        x0, x1, y0, y1, z0, z1 = cube_box(*stub.node)
        half = pipe_length / 2.0
        if stub.direction == "up":
            box = (x0 + off, x1 - off, y0 + off, y1 - off, z1, z1 + half)
        else:
            box = (x0 + off, x1 - off, y0 + off, y1 - off, z0 - half, z0)
        emit(box, stub.faces)

    for line in diagram.world_lines:
        x0, x1, y0, y1, z0, _z1 = cube_box(line.r, line.c, line.t0)
        tgap = 0.0 if flat_time else pipe_length
        zlo = z0 - tgap if line.join_below else z0
        zhi = line.t1 * tpitch + 1.0 + (tgap if line.join_above else 0.0)
        emit((x0 + off, x1 - off, y0 + off, y1 - off, zlo, zhi), line.faces)

    rows, cols = diagram.bounds
    # pickups can sit one cell outside the chip on any side
    limits = (
        (-pitch, cols * pitch + 1.0),
        (-pitch, rows * pitch + 1.0),
        (0.0, diagram.n_steps * tpitch),
    )
    if not verts:
        return np.zeros((0, 4, 3)), np.zeros((0, 4)), limits
    return np.asarray(verts, dtype=float), np.asarray(colors, dtype=float), limits
