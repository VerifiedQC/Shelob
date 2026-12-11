"""Per-leg realisation mechanism of a joint measurement.

One connected ancilla region, prepared uniformly and released at the end of its
timestep, delivers exactly ONE parity bit (Litinski boundary-alternation counting).
A leg is FUSION-class when ``(leg basis == hub basis) XOR wall``
(``bfs_route.same_basis_leg_qubits``), CROSS-class otherwise.

Every cross-class leg is realised as ``"horsman"``, the two-step leg: seam OFF at t,
a kept trunk cell survives the release, concluding-merges with the target at t+1 and is read
out in the hub basis (or ``"kink"``, one-step, under ``--kinked-legs``).

``"direct"`` (``--cut-lives``) is the one fusion-class leg: a rejoin, the
home-patch copy of a spider whose hub is its copy on a temporary patch.  The home
patch was just prepared, so a one-step same-basis merge (seam ON at t, no cap) moves
the spider home; the hub's temporary patch is read out at the release.  It holds the
op's one seam-on slot, so an op with a direct leg is never kinked (rule R1).

No other fusion-class leg can arrive: the front end hands over a graph-like diagram,
so every spider--spider edge is a Hadamard edge, ``flatten_hadamard_edges`` keeps
``(colours differ) XOR H_BOX`` = 1 on every edge, the only pass that adds a
same-colour plain edge between two wires is the rejoin, and the emitter's frame
parities cancel in the class test.  One that does is refused, here and at IR
emission (``shelob_zx.layered``).  The record (``Operation.mechanisms``) is the
single source of truth for the exporter and the validators
(``translation.seams.leg_mechanisms_of``), which refuse the removed ``split`` /
``cap`` / ``thread`` mechanisms by name.
"""

from __future__ import annotations

from collections.abc import Sequence

from shelob.routing.bfs_route import direct_leg_qubits, unadmitted_fusion_qubits
from shelob.routing.spider_schedule import Spider, SpiderLeg

#: mechanisms whose seam is OFF at t and whose cap concluding-merges at t+1
TWO_STEP_MECHANISMS: frozenset[str] = frozenset({"horsman"})


def leg_mechanisms(
    spider: Spider,
    central_leg: SpiderLeg,
    legs: Sequence[SpiderLeg] | None = None,
) -> dict[int, str]:
    """``{qubit: mechanism}`` for every non-hub leg of ``legs`` (``"horsman"``, or
    ``"direct"`` for a rejoin leg; the router marks a kinked leg ``"kink"`` afterwards).

    ``legs`` defaults to ``spider.legs``; a caller committing a partial passes its
    own list so the record and the caps agree with ``raw``.  ``central_leg`` is the
    hub (``spider.legs[0]`` of the ORIGINAL spider for a partial commit).  Fails loud
    on a hub wall (via ``same_basis_leg_qubits``), on any fusion-class leg, and on a
    chip qubit listed twice: one joint measurement never touches a patch twice.
    """
    chosen = list(spider.legs if legs is None else legs)
    fusion = unadmitted_fusion_qubits(spider, central_leg)
    direct = direct_leg_qubits(spider)
    if fusion:
        raise ValueError(
            f"{spider.name}: fusion-class leg(s) on q{sorted(fusion)} (leg basis == hub basis "
            f"XOR wall); a graph-like front end never emits one, and the router realises "
            f"every leg as a horsman two-step merge"
        )
    from shelob.routing import kink as _kink

    kinked = _kink.chosen_for(spider.name) if _kink.enabled() else None
    out: dict[int, str] = {}
    for leg in chosen:
        if leg.qubit == central_leg.qubit:
            continue
        if leg.qubit in out:
            raise ValueError(
                f"{spider.name}: chip qubit q{leg.qubit} appears twice among the legs; "
                f"one joint measurement cannot touch a patch twice"
            )
        if leg.qubit in direct:
            out[leg.qubit] = "direct"
        else:
            out[leg.qubit] = "kink" if kinked and kinked[0] == leg.qubit else "horsman"
    return out
