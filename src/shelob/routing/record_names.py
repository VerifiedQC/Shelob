"""Record names: the ``_p<N>`` partial-commit and ``_c<q>`` corridor suffixes.

The router files two kinds of derived record under a spider's name, and neither
suffix is in the IR:

* ``<name>_p<N>``  -- the N-th partial commit of a spider split across timesteps
  (``spider_partials.split_incomplete_partials``), written by :func:`partial_label`;
* ``<owner>_c<q>`` -- the two-step leg's ``concluding_merge`` corridor that
  concluding-merges target ``q`` of record ``<owner>`` (``spider_schedule.ConcludingCorridor.name``),
  written by :func:`corridor_label`; the owner may itself be a part label, so a
  corridor name reads ``spider_16_p2_c4``.

Two DIFFERENT strips exist on purpose:

* :func:`partial_root` strips a trailing ``_p<N>`` only -- "which spider does this
  part / cap tag belong to" (the viewers, the exporter's concluding-tag matching);
* :func:`record_base` strips ``_p<N>`` and then ``_c<q>`` -- "which logical
  activity does this record realise" (the validator's per-patch order, the flow
  census, the stale-life gate).

Import leaf: this module imports nothing from the package, so ``translation`` and
``postprocess`` may read it without a cycle.
"""

from __future__ import annotations

import re

_PART_RE = re.compile(r"^(?P<root>.+)_p(?P<part>\d+)$")
_CORRIDOR_NAME_RE = re.compile(r"^(?P<owner>.+)_c(?P<q>\d+)$")
_SUFFIXES_RE = re.compile(r"(?:_p\d+)?(?:_c\d+)?$")


def partial_label(root: str, part: int) -> str:
    """``("spider_16", 2)`` -> ``"spider_16_p2"``: the N-th partial commit's record name."""
    return f"{root}_p{int(part)}"


def partial_parts(label: str) -> tuple[str, int] | None:
    """``"spider_16_p2"`` -> ``("spider_16", 2)``; ``None`` when ``label`` carries no ``_p<N>``."""
    match = _PART_RE.fullmatch(label)
    if match is None:
        return None
    return match.group("root"), int(match.group("part"))


def split_root_name(part_label: str) -> str:
    """The spider a partial-commit label ``<name>_pN`` was cut from (fail loud).

    A label that does not carry the ``_pN`` suffix is not a split commit, so
    counting it as one would be a bookkeeping bug -- refuse rather than guess.
    """
    parts = partial_parts(part_label)
    if parts is None:
        raise ValueError(f"{part_label!r} is not a fission part label (<name>_p<N>)")
    return parts[0]


def partial_root(name: str) -> str:
    """``spider_16_p2`` -> ``spider_16`` (a name without the suffix is its own root)."""
    parts = partial_parts(name)
    return name if parts is None else parts[0]


def corridor_label(owner: str, q: int) -> str:
    """``("spider_17", 4)`` -> ``"spider_17_c4"``: the concluding_merge record for target q."""
    return f"{owner}_c{int(q)}"


def corridor_parts(name: str) -> tuple[str, int] | None:
    """``"spider_17_c4"`` -> ``("spider_17", 4)``; ``None`` when ``name`` is not a corridor record."""
    match = _CORRIDOR_NAME_RE.match(name)
    if match is None:
        return None
    return match.group("owner"), int(match.group("q"))


def corridor_owner(name: str) -> tuple[str, int]:
    """``spider_17_c4`` -> ``("spider_17", 4)``: the owner record and the target of a
    ``concluding_merge`` (concluding merge) record.  Fails loud on any other name."""
    parts = corridor_parts(name)
    if parts is None:
        raise ValueError(f"{name!r} is not a concluding_merge record name (<owner>_c<qubit>)")
    return parts


def record_base(name: str) -> str:
    """``spider_16_p2_c4`` / ``spider_16_p2`` / ``spider_16_c4`` -> ``spider_16``: the
    record every partial commit and corridor of one spider shares (a concluding merge's
    ``concluding_merge`` is its owner's group, not a group of its own)."""
    return _SUFFIXES_RE.sub("", name)
