"""The Pauli frame contract: bit identity, the byproduct rule, and the sidecar schema.

Every ``concluding_merges`` entry (``translate_spiders._corridor_concluding_merges_for_timestep``)
carries rule R6, the concluding merge's readout-and-correction rule, as role lists
(``recorded_bit``, ``hub_flip``, ``target_flip``) naming which outcome bits drive a
flip.  This module adds what the lists leave out: which Pauli each flip applies and
which record produces each bit.  The sidecar emitter and the schedule->ZX verifier
must agree on it exactly.  Only the ``horsman`` mechanism is described; a retired
mechanism is refused by name (``seams.refuse_retired_mechanism``).

NOTE: ``target_flip`` is correct but incomplete on a ``horsman`` leg: some of its
drivers have no record, so no role can name them (``UNRECORDED_DRIVERS``; ask
``incomplete_slots``).  ``r6_gap() == {}`` does not mean complete.
"""

from __future__ import annotations

from typing import Any

from shelob.routing.record_names import corridor_owner
from shelob.translation.seams import conjugate, refuse_retired_mechanism

#: the three outcome roles R6 names on a two-step leg
ROLES: tuple[str, ...] = ("split_sign", "merge_bit", "readout")

#: R6's flip slots: ``hub_flip`` lands on the hub, ``target_flip`` on the target
FLIP_SLOTS: tuple[str, ...] = ("hub_flip", "target_flip")

#: which flip slot lands BEYOND the leg's Hadamard wall.  The wall rides the corridor
#: between owner and target (``deferred_walls`` / ``h_blocks``), so only the target's
#: correction crosses it, and ``H X H = Z``.
ACROSS_THE_WALL: dict[str, bool] = {"hub_flip": False, "target_flip": True}

#: The flip roles a concluding merge of each mechanism actually NEEDS.  For ``horsman`` an
#: independent stabiliser (Stim) simulation of two-step legs (Z and X hubs, one- and
#: two-section, every branch) solves the byproduct off the channel's Choi state and
#: gets one deterministic, linear table: ``hub_flip <- split_sign xor merge_bit`` on
#: the hub, ``target_flip <- hub_merge xor readout xor corridor_release`` on the
#: target.  The drivers outside ``ROLES`` are in ``UNRECORDED_DRIVERS``.
#:
#: ``r6_gap`` reports emitted vs measured; nothing rewrites a schedule.
MEASURED_FRAME: dict[str, dict[str, tuple[str, ...]]] = {
    "horsman": {"hub_flip": ("merge_bit", "split_sign"), "target_flip": ("readout",)},
}

#: Bits that drive a REAL correction but have no record in the schedule, so no role
#: in ``ROLES`` can name them:
#:
#:   ``hub_merge``        the first-section merge, where the hub meets the grown strip
#:                        (a ``merges`` entry with ``"mechanism": "hub"``; R6 gives it
#:                        no role).
#:   ``corridor_release`` the second section's release, sharing its op and basis with
#:                        the kept cell's readout; exists only on a two-section leg.
#:   ``prep_link``        when k kept cells share ONE grown region, the preparation fixes
#:                        ``Z_k0 Z_kj`` at random, which drives an X on the later target.
#:
#: So ``target_flip`` is right only on the branches where these bits are +1.  The
#: emitter lists the ones that apply in ``frame["target_flip_incomplete"]``.
#: Naming them would need new schedule records, not a frame change.
UNRECORDED_DRIVERS: dict[str, tuple[str, ...]] = {
    "hub_flip": (),
    "target_flip": ("hub_merge", "corridor_release", "prep_link"),
}

#: ``(record name, role)`` -- the durable name of one outcome bit.  Not the schedule's
#: meas integer, which is positional, so any reordering renumbers it.  Record names
#: derive from ZX vertices (corridor names extend them) and survive every reordering.
BitId = tuple[str, str]


class FrameRefusal(Exception):
    """A concluding merge this contract will not describe.  Never a silent skip: the
    caller records the reason against the op and moves on."""


def byproduct(basis: str) -> str:
    """The Pauli a ``-1`` outcome in ``basis`` leaves on the patch it acted on.

    A merge or readout in ``P`` is a ``P``-type measurement, so the operator that
    restores the +1 branch must ANTICOMMUTE with ``P`` -- that is the other basis
    (Horsman 2012 sec. 3; Litinski 2019 fig. 2).  ``Z`` measured, ``X`` applied.
    """
    return conjugate(basis)


def _basis(fm: dict[str, Any], key: str, name: str) -> str:
    value = str(fm.get(key) or "")
    if value not in ("X", "Z"):
        raise FrameRefusal(f"{name}: {key} is {fm.get(key)!r}, not a basis")
    return value


def _mechanism(fm: dict[str, Any], name: str) -> str:
    """The entry's mechanism; a retired one is refused by name, anything else not in
    ``MEASURED_FRAME`` as outside the contract."""
    mechanism = str(fm.get("mechanism") or "")
    try:
        refuse_retired_mechanism(mechanism, name)
    except ValueError as exc:
        raise FrameRefusal(str(exc)) from exc
    if mechanism not in MEASURED_FRAME:
        raise FrameRefusal(f"{name}: mechanism {mechanism!r} is outside the frame contract")
    return mechanism


def hub_basis_of(fm: dict[str, Any], name: str) -> str:
    """The hub's merge basis, read back off a ``concluding_merges`` entry.

    ``seams.readout_basis_for`` writes the HUB basis for a ``horsman`` leg, so the
    readout IS the hub basis.  The entry records no hub basis of its own.
    """
    _mechanism(fm, name)
    return _basis(fm, "readout_basis", name)


def bit_bases(fm: dict[str, Any], name: str) -> dict[str, str]:
    """``role -> the measurement basis behind it``, for R6's three outcome roles.

    Also cross-checks the record: a ``horsman`` concluding merge runs in the hub's CONJUGATE
    merge type, so a ``basis`` that disagrees means record and mechanism have drifted.
    """
    hub = hub_basis_of(fm, name)
    merge = _basis(fm, "basis", name)
    expected = conjugate(hub)
    # a Hadamard wall flips the leg's class (``bfs_route.same_basis_leg_qubits``), so
    # the concluding merge runs in the other type; ``verify_zx`` reads the records the same way
    if bool(fm.get("wall")) or bool(fm.get("h_blocks")):
        expected = conjugate(expected)
    if merge != expected:
        raise FrameRefusal(
            f"{name}: a {fm.get('mechanism')!r} leg off a {hub} hub should conclude "
            f"in {expected}, but the record says {merge}"
        )
    return {
        "merge_bit": merge,
        "readout": _basis(fm, "readout_basis", name),
        # the grown region is prepared AND released in the hub's conjugate
        # (``seams.conjugate``), so the release measures its cut cells in that basis
        "split_sign": conjugate(hub),
    }


def bit_ids(fm: dict[str, Any], name: str) -> dict[str, BitId]:
    """``role -> (record name, role)``, derived from the entry's own fields.

    The ``outcomes`` block names the same events in prose and is deliberately not
    parsed; ``corridor_op`` (this concluding merge's record) and ``spider`` (its owner) are
    the handles.

    ``split_sign`` is keyed on the OWNER: the owner releases once, so a hub with k legs
    has one bit and its k concluding merges share one id.  Its correction is a ``hub_flip``, so
    the k copies land on the same hub life and COMPOSE mod 2; a consumer must reduce
    them, not apply each.

    NOTE: provisional.  The release bits are really one per CUT, not one per owner; the
    two differ only when an owner keeps two 4-adjacent cells, which the router is not
    known to produce (unverified).  A router change that lets kept cells touch would break this silently.
    """
    corridor = str(fm.get("corridor_op") or "")
    owner = str(fm.get("spider") or "")
    try:
        named, _q = corridor_owner(corridor)
    except ValueError as exc:
        raise FrameRefusal(f"{name}: {exc}") from exc
    if named != owner:
        raise FrameRefusal(
            f"{name}: corridor {corridor!r} belongs to {named!r} but the entry "
            f"files it under {owner!r}"
        )
    return {
        "merge_bit": (corridor, "merge_bit"),
        "readout": (corridor, "readout"),
        "split_sign": (owner, "split_sign"),
    }


def is_walled(fm: dict[str, Any]) -> bool:
    """Does this leg carry a Hadamard wall?  A two-step leg's wall rides its
    corridor (``deferred_walls``), so it shows on the concluding-merge entry either as
    ``wall`` or as the corridor's own ``h_blocks``."""
    return bool(fm.get("wall")) or bool(fm.get("h_blocks"))


def unwalled_bit_bases(fm: dict[str, Any], name: str) -> dict[str, str]:
    """``bit_bases`` with the wall's flip of the MERGE TYPE undone.

    Only ``merge_bit``'s basis moves with the wall (a walled leg concludes in the
    other type); ``readout`` is the hub basis and ``split_sign`` the hub's conjugate,
    wall or not.  Taking the byproduct before the wall lets ``flip_paulis`` apply the
    wall once, to the corrections that cross it.
    """
    bases = dict(bit_bases(fm, name))
    if is_walled(fm):
        bases["merge_bit"] = conjugate(bases["merge_bit"])
    return bases


def measured_roles(fm: dict[str, Any], slot: str, name: str) -> tuple[str, ...]:
    """``MEASURED_FRAME``'s roles for this entry: what the slot needs, as opposed to
    what R6 emitted."""
    if slot not in FLIP_SLOTS:
        raise ValueError(f"not a flip slot: {slot!r}")
    return MEASURED_FRAME[_mechanism(fm, name)][slot]


def emitted_roles(fm: dict[str, Any], slot: str, name: str) -> tuple[str, ...]:
    """The roles R6 wrote on this entry."""
    if slot not in FLIP_SLOTS:
        raise ValueError(f"not a flip slot: {slot!r}")
    return tuple(str(r) for r in ((fm.get("frame") or {}).get(slot) or ()))


def r6_gap(fm: dict[str, Any], name: str) -> dict[str, tuple[str, ...]]:
    """``slot -> the roles MEASURED_FRAME needs that R6 did not emit``.

    Reports only; the schedule is left as it is.  Empty on current ``horsman`` output;
    an older schedule (no ``target_flip_incomplete`` marker) reports
    ``{"hub_flip": ("split_sign",)}``.  EMPTY IS NOT COMPLETE: this ranges over
    ``ROLES`` only, so ask ``incomplete_slots`` about the unrecorded drivers.
    """
    out: dict[str, tuple[str, ...]] = {}
    for slot in FLIP_SLOTS:
        missing = tuple(r for r in measured_roles(fm, slot, name) if r not in emitted_roles(fm, slot, name))
        if missing:
            out[slot] = missing
    return out


def flip_paulis(
    fm: dict[str, Any],
    slot: str,
    name: str,
    *,
    roles: "tuple[str, ...] | list[str] | None" = None,
) -> dict[BitId, str]:
    """``{bit id: the Pauli it feeds}`` for one of R6's flip slots; empty when the
    slot lists no bits.  ``roles`` overrides the record's own list (e.g. with
    ``measured_roles(...)``).

    A slot is NOT one Pauli switched by the parity of its bits: its bits can feed
    different Paulis (an X and a Z, the two byproducts of a lattice-surgery CNOT
    target), so they stay separate and the caller applies each.

    A Hadamard wall conjugates only a Pauli that crosses it (``H X H = Z``): the wall
    rides the corridor, so ``target_flip`` is conjugated and ``hub_flip`` is not.  R6
    emits the same lists for walled and plain legs, so the contract supplies this.

    NOTE: on a walled ``horsman`` leg these Paulis are the contract's own arithmetic;
    no simulation has checked them (Stim cannot yet build the L-shaped grown region a
    walled leg needs).
    """
    if slot not in FLIP_SLOTS:
        raise ValueError(f"not a flip slot: {slot!r}")
    bases = unwalled_bit_bases(fm, name)  # refuses an uncovered mechanism first
    wanted = emitted_roles(fm, slot, name) if roles is None else tuple(str(r) for r in roles)
    if not wanted:
        return {}
    ids = bit_ids(fm, name)
    across = is_walled(fm) and ACROSS_THE_WALL[slot]
    out: dict[BitId, str] = {}
    for role in wanted:
        if role not in bases:
            raise FrameRefusal(f"{name}: {slot} names {role!r}, which is not one of {ROLES}")
        pauli = byproduct(bases[role])
        out[ids[role]] = conjugate(pauli) if across else pauli
    return out


def recorded_bits(fm: dict[str, Any], name: str) -> list[BitId]:
    """The bits whose PARITY is the concluding merge's recorded outcome.

    Unlike a flip slot this one really is an XOR -- it names one classical bit, not
    a set of operators -- so it is kept apart from ``flip_paulis``.
    """
    roles = [str(r) for r in ((fm.get("frame") or {}).get("recorded_bit") or ())]
    ids = bit_ids(fm, name)
    for role in roles:
        if role not in ROLES:
            raise FrameRefusal(f"{name}: recorded_bit names {role!r}, which is not one of {ROLES}")
    return [ids[r] for r in roles]


def incomplete_slots(fm: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """``slot -> the bits the ENTRY ITSELF says drive it but cannot name``.

    Reads ``frame["<slot>_incomplete"]``, which the emitter computes per entry, since
    only the record knows which of ``UNRECORDED_DRIVERS`` apply.  A slot absent from
    the result is one the record claims WHOLE.  A consumer that must apply a complete
    correction or refuse asks here, not ``r6_gap``.  An older schedule has no marker and
    reports nothing: silence, not completeness (the schema version tells them apart).
    """
    frame = fm.get("frame") or {}
    out: dict[str, tuple[str, ...]] = {}
    for slot in FLIP_SLOTS:
        bits = tuple(str(b) for b in (frame.get(f"{slot}_incomplete") or ()))
        if bits:
            out[slot] = bits
    return out
