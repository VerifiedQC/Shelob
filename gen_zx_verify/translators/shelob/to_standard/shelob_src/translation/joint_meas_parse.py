"""The one parser of an op record's ``raw`` string, as the router writes it
(``spider_router`` / ``spider_partials``):

* ``<name>: joint_meas[meas_X[q3], meas_Z[q5], ...]``  -> :func:`legs_from_raw`
* ``<name>: concluding_merge[meas_X[q4]]``             -> :func:`legs_from_raw`
* ``<name>: meas[meas_X[q3], 1/4]``                    -> :func:`parse_phase_raw`
* ``<name>: reset[<outgoing> -> <incoming>]``          -> :func:`parse_reset_raw`
* ``<name>: no_op[<line label>]``                      (no legs; ``legs_from_raw`` is empty)

The ``_partN`` name guard lives in ``shelob_zx/layered.py`` (``_LEGACY_PART_RE``).
"""

from __future__ import annotations

import re
from typing import NamedTuple

#: One ``meas_X[q3]`` / ``meas_Z[a12]`` token. The grammar is load-bearing beyond
#: this module: other leg parsers are documented against this exact shape (no
#: negative ids, brackets, or slot labels).
MEAS_TOKEN_RE = re.compile(
    r"meas_([XZ])\[\s*(?:q\[?(-?\d+)\]?(?:_[a-z]+)?|([a-z]+))\s*\]"
)

#: A phase record's ``raw`` exactly as the router writes it (``spider_router``:
#: ``f"{name}: meas[{meas}[q{qubit}], {phase}]"``): one chip qubit, one angle.
PHASE_RAW_RE = re.compile(r"^\S+: meas\[meas_(?P<basis>[XZ])\[q(?P<q>\d+)\], (?P<angle>[^\],]+)\]$")

#: A reset record's ``raw`` (``spider_router``: ``f"{name}: reset[{outgoing} -> {incoming}]"``).
RESET_RAW_RE = re.compile(r"^\S+: reset\[(?P<outgoing>\S+) -> (?P<incoming>\S+)\]$")


def find_meas_qubit_bases(text: str) -> list[tuple[str, int]]:
    """Extract ``(basis, qubit)`` pairs from joint_meas or phase raw strings."""
    out: list[tuple[str, int]] = []
    for basis, qubit_s, _placeholder in MEAS_TOKEN_RE.findall(text):
        if qubit_s is not None:
            out.append((basis, int(qubit_s)))
    return out


def legs_from_raw(raw: str) -> list[tuple[int, str]]:
    """``[(qubit, basis), ...]`` parsed from a recorded spider, corridor or phase line.

    A ``no_op`` / ``reset`` line carries no ``meas`` token and parses to ``[]``.
    """
    return [(int(q), basis) for basis, q in find_meas_qubit_bases(raw)]


class PhaseRaw(NamedTuple):
    """A phase record's ``raw`` taken apart: the chip qubit, its basis, the angle text."""

    q: int
    basis: str
    angle: str


def parse_phase_raw(raw: str) -> PhaseRaw | None:
    """:class:`PhaseRaw` for a ``<name>: meas[meas_B[qN], angle]`` line, else ``None``.

    Strict (anchored, non-negative qubit, one leg): that is the only shape the router
    writes, and the exporter and ``verify_zx`` both refuse any other.
    """
    match = PHASE_RAW_RE.match(raw)
    if match is None:
        return None
    return PhaseRaw(int(match.group("q")), match.group("basis"), match.group("angle").strip())


def parse_reset_raw(raw: str) -> tuple[str, str] | None:
    """``(outgoing line, incoming line)`` of a ``<name>: reset[a -> b]`` line, else ``None``."""
    match = RESET_RAW_RE.match(raw)
    if match is None:
        return None
    return match.group("outgoing"), match.group("incoming")
