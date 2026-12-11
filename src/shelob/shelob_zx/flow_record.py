"""The Pauli-flow dependency record, grouped by producer.

A long Clifford+T circuit's focused Pauli flow is a near-total order on its injections,
so it has ~n^2 dependency pairs (hhl_indep_8: 12.7M over 8.5k injections).  As a list of
``[v, u]`` pairs that cost ~2 GB per copy in memory and 169 MB of IR; every stage held a
copy, and runs went out of memory.  So the pairs are kept GROUPED BY PRODUCER:

* in memory: ``((v, (u, ...)), ...)`` -- sorted by ``v``, each ``u`` run ascending.  The
  ``u`` objects are the graph's own vertex ids, so a pair costs one pointer;
* in the IR's ``layering.pauli_flow`` block: ``"deps_by_source": [[v, [u, ...]], ...]``
  (``DEPS_KEY``), with ``"deps_format": "by_source"``.

The PAIRS are exactly the ones the flat list held, in the same order (``v`` then ``u``).
The digest is taken over the grouped list, so its VALUE differs from an older flat
record of the same order; the IR and the schedule are always stamped by one run, so
they still agree.

Readers go through :func:`sources` / :func:`pairs` / :func:`pair_count`, which also read a
legacy record (a flat ``"deps"`` pair list), so an old IR still validates.
"""

from __future__ import annotations

import hashlib
import json
from itertools import groupby
from operator import itemgetter
from typing import Any, Iterable, Iterator, Sequence

#: the IR key of the grouped record
DEPS_KEY = "deps_by_source"
#: the IR key of the legacy flat ``[[v, u], ...]`` record
LEGACY_KEY = "deps"
FORMAT = "by_source"

Grouped = Sequence[tuple[int, Sequence[int]]]


def sources(flow: dict[str, Any]) -> Iterator[tuple[int, Sequence[int]]]:
    """``(v, [u, ...])`` per producer, from a flow block in either format."""
    if DEPS_KEY in flow:
        for v, us in flow[DEPS_KEY]:
            yield v, us
        return
    legacy = flow.get(LEGACY_KEY) or ()
    for v, run in groupby(legacy, key=itemgetter(0)):
        yield v, [pair[1] for pair in run]


def pairs(flow_or_grouped: Any) -> Iterator[tuple[int, int]]:
    """Every ``(v, u)`` pair, in record order, from a flow block (either format) or an
    in-memory grouped tuple."""
    grouped = sources(flow_or_grouped) if isinstance(flow_or_grouped, dict) else flow_or_grouped
    for v, us in grouped:
        for u in us:
            yield v, u


def pair_count(flow_or_grouped: Any) -> int:
    grouped = sources(flow_or_grouped) if isinstance(flow_or_grouped, dict) else flow_or_grouped
    return sum(len(us) for _v, us in grouped)


def has_pairs(flow: dict[str, Any]) -> bool:
    return any(len(us) for _v, us in sources(flow))


def endpoints(grouped: Grouped) -> set[int]:
    """Every vertex named by a pair."""
    out = {v for v, _us in grouped}
    for _v, us in grouped:
        out.update(us)
    return out


def consumers(grouped: Grouped) -> set[int]:
    out: set[int] = set()
    for _v, us in grouped:
        out.update(us)
    return out


def as_record(grouped: Grouped) -> list[list]:
    """The JSON form: ``[[v, [u, ...]], ...]``."""
    return [[v, list(us)] for v, us in grouped]


def digest(variant: str, pyzx_version: str, args: dict[str, Any], record: list[list]) -> str:
    """The order's digest: sha1 over the variant, pyzx version, gflow arguments and the
    grouped record."""
    return hashlib.sha1(
        json.dumps([variant, pyzx_version, args, record],
                   sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def group(flat_pairs: Iterable[tuple[int, int]]) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Group a ``(v, u)`` stream sorted by ``v`` (the test helper's flat reference)."""
    return tuple((v, tuple(u for _v, u in run)) for v, run in groupby(flat_pairs, key=itemgetter(0)))
