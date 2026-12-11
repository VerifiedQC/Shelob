"""The raw schedule's role-string vocabulary: ``cells`` tags and ``qubits`` roles.

``routing_schedule.RoutingSchedule.to_dict`` snapshots the chip at the end of each
timestep: every ancilla cell's ``path_route`` meta becomes the ``cells`` map
(``"r_c" -> tag``) and every patch cell's ``schedule_role`` meta (``"init"`` when
unset) becomes the ``qubits`` map (``qubit id -> role``).  Each format function
lives beside its strict parser, so writers and readers agree on one exact shape.

``cells`` tags (one ancilla cell, one owner record ``name``, which may carry a
``_p<N>`` part suffix -- ``record_names``):

* ``concluding <name>``          a cap (kept cell) of the owner's merge, held until its concluding merge
* ``<name> path``                a corridor cell of a joint / phase measurement
* ``<name> S patch``             a pi/2 rotation's single blocking ancilla cell
* ``<name> phase-edge partial``  a phase edge-walk reservation ahead of its op
* ``<name> no-op block``         a hub no-op block holding a non-patch cell

``qubits`` roles (one data patch):

* ``init``                        idle (no role this slice)
* ``meas_x <name>`` / ``meas_z <name>``   merged by that record, in that basis
* ``no-op <name>``                held by a no-op placeholder
* ``reset <outgoing> -> <incoming>``      a patch handover between two wire lives

The two maps' coordinates live here too, because every writer of the snapshot
(``routing_schedule``, ``seams``) and the stats reader sit below ``schedule_doc``
in the import graph: ``cells`` is keyed ``"<row>_<col>"`` (:func:`cell_key` /
:func:`parse_cell_key`) and ``qubit_xy`` stores ``[x, y] = [col, row]``
(:func:`patch_xy` / :func:`xy_rc` / :func:`patch_rc`).

Import leaf: nothing from the package is imported here.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

Coord = tuple[int, int]

# ---------------------------------------------------- map keys and coordinates


def cell_key(row: int, col: int) -> str:
    """The ``cells`` map key of a lattice cell: ``"<row>_<col>"``."""
    return f"{int(row)}_{int(col)}"


def parse_cell_key(key: str) -> Coord:
    """``"3_7"`` -> ``(3, 7)``: a ``cells`` map key back to ``(row, col)``; fails loud otherwise."""
    row, col = key.split("_", 1)
    return int(row), int(col)


def patch_xy(row: int, col: int) -> list[int]:
    """The ``qubit_xy`` value of a patch at ``(row, col)``: ``[x, y] = [col, row]``."""
    return [int(col), int(row)]


def xy_rc(xy: Any) -> Coord:
    """A ``qubit_xy`` value ``[x, y]`` back to ``(row, col)``."""
    return int(xy[1]), int(xy[0])


def patch_rc(step: dict[str, Any], qubit: int) -> Coord | None:
    """Where patch ``qubit`` sits in one timestep's snapshot, as ``(row, col)``;
    ``None`` when the patch is not on the chip that slice."""
    xy = step["qubit_xy"].get(str(qubit))
    return None if xy is None else xy_rc(xy)

# ----------------------------------------------------------------- cells tags

CONCLUDING = "concluding"
PATH = "path"
S_PATCH = "s_patch"
PHASE_EDGE_PARTIAL = "phase_edge_partial"
NOOP_BLOCK = "noop_block"


def concluding_tag(name: str) -> str:
    """``concluding <name>``: a cap cell of record ``name`` (``chip_maintenance.mark_concluding``)."""
    return f"concluding {name}"


def path_tag(name: str) -> str:
    """``<name> path``: a corridor cell of record ``name``."""
    return f"{name} path"


def s_patch_tag(name: str) -> str:
    """``<name> S patch``: a pi/2 rotation's blocking ancilla cell."""
    return f"{name} S patch"


def phase_edge_partial_tag(name: str) -> str:
    """``<name> phase-edge partial``: a phase edge-walk cell reserved ahead of its op."""
    return f"{name} phase-edge partial"


def noop_block_tag(name: str) -> str:
    """``<name> no-op block``: a hub no-op block's non-patch cell."""
    return f"{name} no-op block"


#: kind -> strict parser, in the order the readers try them.  A tag outside this
#: vocabulary is an unowned cell, and every reader fails loud on it.
CELL_TAG_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (CONCLUDING, re.compile(r"^concluding (?P<name>\S+)$")),
    (PATH, re.compile(r"^(?P<name>\S+) path$")),
    (S_PATCH, re.compile(r"^(?P<name>\S+) S patch$")),
    (PHASE_EDGE_PARTIAL, re.compile(r"^(?P<name>\S+) phase-edge partial$")),
    (NOOP_BLOCK, re.compile(r"^(?P<name>\S+) no-op block$")),
)
CELL_TAG_KINDS: tuple[str, ...] = tuple(kind for kind, _regex in CELL_TAG_RES)


def cell_owner(tag: str) -> tuple[str, str] | None:
    """``(kind, name)`` of a ``cells`` tag, or ``None`` when it is not in the vocabulary."""
    for kind, regex in CELL_TAG_RES:
        match = regex.match(tag)
        if match is not None:
            return kind, match.group("name")
    return None


def cell_kind(tag: str) -> str | None:
    """The kind of a ``cells`` tag (``CONCLUDING``, ``PATH``, ...), or ``None``."""
    owner = cell_owner(tag)
    return None if owner is None else owner[0]


def is_concluding(tag: str) -> bool:
    """Whether a ``cells`` tag is a settling cap (``concluding <name>``)."""
    return cell_kind(tag) == CONCLUDING


def concluding_owner(tag: str) -> str | None:
    """The record name a ``concluding <name>`` tag belongs to, else ``None``."""
    owner = cell_owner(tag)
    return owner[1] if owner is not None and owner[0] == CONCLUDING else None


# ---------------------------------------------------------------- qubits roles

INIT_ROLE = "init"
ROLE_INIT = "init"
ROLE_MEAS = "meas"
ROLE_NOOP = "noop"
ROLE_RESET = "reset"

_MEAS_ROLE_RE = re.compile(r"^meas_(?P<basis>[xz])\s+(?P<name>\S+)$")
_NOOP_ROLE_RE = re.compile(r"^no-op\s+(?P<name>\S+)$")
_RESET_ROLE_RE = re.compile(r"^reset\s+(?P<outgoing>\S+)\s+->\s+(?P<incoming>\S+)$")


def meas_role(meas: str, name: str) -> str:
    """``meas_x <name>`` / ``meas_z <name>`` from a leg's ``meas`` token (``meas_X`` / ``meas_Z``)."""
    return f"{meas.lower()} {name}"


def noop_role(name: str) -> str:
    """``no-op <name>``: the patch is held by no-op placeholder ``name``."""
    return f"no-op {name}"


def reset_role(outgoing: str, incoming: str) -> str:
    """``reset <outgoing> -> <incoming>``: a patch handover between two wire lives."""
    return f"reset {outgoing} -> {incoming}"


class QubitRole(NamedTuple):
    """A parsed ``qubits`` role: ``kind`` is one of ``ROLE_*``; ``name`` is the owning
    record for a merge or a no-op (``None`` for init / reset); ``basis`` is ``X`` /
    ``Z`` for a merge, else ``None``."""

    kind: str
    name: str | None
    basis: str | None


def parse_role(role: str) -> QubitRole | None:
    """Take a ``qubits`` role string apart; ``None`` when it is not in the vocabulary."""
    if role == INIT_ROLE:
        return QubitRole(ROLE_INIT, None, None)
    match = _MEAS_ROLE_RE.match(role)
    if match is not None:
        return QubitRole(ROLE_MEAS, match.group("name"), match.group("basis").upper())
    match = _NOOP_ROLE_RE.match(role)
    if match is not None:
        return QubitRole(ROLE_NOOP, match.group("name"), None)
    if _RESET_ROLE_RE.match(role) is not None:
        return QubitRole(ROLE_RESET, None, None)
    return None
