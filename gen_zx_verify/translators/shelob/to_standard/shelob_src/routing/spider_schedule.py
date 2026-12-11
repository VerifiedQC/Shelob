"""Schedule item models for spider routing."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from translators.shelob.to_standard.shelob_src.routing.record_names import corridor_label


@dataclass
class SpiderLeg:
    qubit: int
    meas: str  # "meas_X" or "meas_Z"
    line_label: str | None = None  # layered line identity (e.g. ``q1``)
    node_id: int | None = None  # original ZX vertex id on ``line_label``
    node_order: int | None = None  # position of ``node_id`` in line_node_order
    edit_kind: str | None = None
    #: the IR leg's ``"hadamard": true`` -- this leg's edge to its hub passes
    #: through an H_BOX. ``meas`` is the far patch's OWN basis (the Hadamard is a
    #: domain wall on the pipe, not on the patch); the flag makes the leg settle
    #: like a cross-basis two-step merge (``bfs_route.same_basis_leg_qubits``)
    #: and marks its merge patch as the H block, exported as ``Operation.h_blocks``.
    hadamard: bool = False
    #: the IR leg's ``reinit`` (shelob_zx.layered.timeline_breaks): right before
    #: this op the patch is measured out (``terminal``: vertex + basis) and
    #: prepared fresh (``init``: vertex + basis). A readout plus a preparation take
    #: no timestep, but the leg waits for ANY concluding cap on its patch to settle,
    #: and the op that first commits it records the event (``Operation.reinits``).
    reinit: dict | None = None
    #: which PATCH LIFE of ``line_label`` this leg sits on: the index of the
    #: segment of ``lines[label]["segments"]`` holding ``node_id``. ``None`` when
    #: the line never breaks (the emitter writes ``segments`` only for a line with
    #: more than one life).  Unlike ``reinit``, which marks only the FIRST layer of a
    #: fresh life, this answers "which life is this op on?" for every op.
    patch_life: int | None = None
    #: the IR leg's ``"rejoin": "direct"`` (``--cut-lives``): the one admitted
    #: fusion-class leg -- the home-patch copy of a spider whose hub is its copy on a
    #: temporary patch.  The home patch was just prepared (its ``reinit``), so this
    #: one-step same-basis merge moves the spider home; it takes the op's one
    #: seam-on slot (no kink on the op) and leaves no cap.
    direct: bool = False


@dataclass
class Spider:
    name: str
    legs: list[SpiderLeg]
    schedule_layer: int | None = None
    #: How many parts of this spider have already been committed. A split spider is
    #: re-queued as an ordinary Spider, so the part counter has to live here rather than
    #: on a SpiderProgress that no longer survives the timestep. Feeds the ``_pN`` label.
    split_part: int = 0


@dataclass
class PhaseMeas:
    name: str
    qubit: int
    meas: str  # "meas_X" or "meas_Z"
    phase: str
    schedule_layer: int | None = None
    line_label: str | None = None
    node_id: int | None = None
    node_order: int | None = None
    # Gadget form only (meas[meas_X[s0], meas_Z[7/4]]): the absorbed tip's
    # colour riding the angle. None for a leaf rotation -- the S-patch special
    # case applies to leaf rotations only, so this is what distinguishes them.
    angle_basis: str | None = None
    #: gadget form only: the absorbed tip's ZX vertex (the IR's ``gadgets`` entry),
    #: which carries the angle; ``node_id`` is the spine vertex the leg sits on
    tip_vertex: int | None = None
    #: wire timeline break on this patch, exactly as ``SpiderLeg.reinit``
    reinit: dict | None = None
    patch_life: int | None = None  # see SpiderLeg.patch_life


#: S / S-dagger as a multiple of pi; also ``verify_zx._S_ANGLES``.
S_GATE_ANGLES = (Fraction(1, 2), Fraction(3, 2))


def is_s_gate_phase(item: PhaseMeas) -> bool:
    """True for a LEAF rotation of exactly pi/2 or 3pi/2 (S / S-dagger).

    These are Clifford, so they need no magic state and no chip-edge corridor: they
    are realised in place on one adjacent patch (the router's S-patch branch).
    Gadget-form phases (``angle_basis`` set) always take the general edge path.
    Lives here because the schedule parser needs it too.
    """
    if item.angle_basis is not None:
        return False
    return Fraction(item.phase) in S_GATE_ANGLES


def meas_basis(meas: str) -> str:
    """``"X"`` for a ``meas_X`` token (any case), else ``"Z"``: the one reading of a
    leg's / phase op's ``meas`` field."""
    return "X" if str(meas).lower().startswith("meas_x") else "Z"


def leg_basis(leg: SpiderLeg) -> str:
    """The basis a leg merges in, in the form the cap stamps use (``X`` / ``Z``)."""
    return meas_basis(leg.meas)


def phase_basis(item: PhaseMeas) -> str:
    """The basis a phase op measures in, in the form the cap stamps use."""
    return meas_basis(item.meas)


@dataclass
class NoOpBlock:
    """Layer-local occupied wire patch with no measurement operation."""

    name: str
    qubit: int
    line_label: str
    schedule_layer: int | None = None
    node_id: int | None = None
    node_order: int | None = None
    edit_kind: str | None = None
    #: wire timeline break on this patch, exactly as ``SpiderLeg.reinit``
    reinit: dict | None = None
    patch_life: int | None = None  # see SpiderLeg.patch_life


@dataclass
@dataclass
class PatchReset:
    """Hand one chip patch from a finished wire to a wire that has not started.

    Two wires whose live ranges are disjoint share a track (see
    ``shelob_zx.tracks``).  At the handover the outgoing occupant has been
    measured out and the incoming one is initialised in its place -- a real
    operation on the patch, not bookkeeping, so it occupies its own layer and
    appears in the schedule.

    A WIRE TIMELINE BREAK on one line (``shelob_zx.layered.timeline_breaks``)
    is NOT a PatchReset: it rides as a ``reinit`` annotation on the fresh
    life's first legs (``SpiderLeg.reinit``) and costs no timestep.
    """

    name: str
    qubit: int
    outgoing_line: str
    incoming_line: str
    line_label: str  # == incoming_line: the patch's identity after the handover
    schedule_layer: int | None = None
    node_id: int | None = None
    node_order: int | None = None
    # A handover has no edit kind; this exists only so the generic schedule-item
    # helpers can read it uniformly.
    edit_kind: str | None = None


ScheduleItem = Spider | PhaseMeas | NoOpBlock | PatchReset


@dataclass
class ConcludingCorridor:
    """The second section of a two-step leg: the concluding merge, routed at t+k.

    A ``horsman`` leg keeps one pass-through trunk cell at its owner's release
    (``kept_cell``, cut on two opposite faces so it carries the hub's logical
    operator).  Later a fresh corridor of the leg's merge type runs from that cell
    to the target, leaving through a wall face (hub-conjugate colour), and the
    kept cell is read out in the hub basis.

    Not a ``ScheduleItem``: never queued in ``PendingOps``, batched or split; the
    router holds these in its own list and serves them first each timestep.
    ``name`` is the committed record's label, ``<owner_op>_c<qubit>``.
    """

    owner_op: str                     # exact record name, e.g. ``spider_17`` or ``spider_17_p2``
    owner_base: str                   # the spider's base name (reinit / wall lookups)
    qubit: int                        # the target chip qubit
    meas: str                         # the leg's own basis, ``meas_X`` / ``meas_Z`` (goal faces)
    hub_basis: str                    # ``X`` | ``Z``
    kept_cell: tuple[int, int]
    exit_faces: frozenset[str]        # admissible (wall) exit faces of ``kept_cell``
    hadamard: bool = False            # walled leg: its H block rides this corridor
    committed_slice: int = 0          # recorded slice index of the owner op
    waited: int = 0                   # timesteps this corridor has been deferred so far
    schedule_layer: int | None = None
    #: ``--concluding-merge-plan``: the corridor chosen at the owner's COMMIT slice, replayed
    #: at ``planned_slice`` (= ``committed_slice + 1``) instead of searched again
    #: (``routing.concluding_merge_plan``).  Its cells are held out of the rest of the commit
    #: slice, so a replay misses only if something the planner does not model took
    #: one.  All three are ``None`` with ``--concluding-merge-plan off``.
    planned_path: tuple[tuple[int, int], ...] | None = None
    planned_exit: str | None = None
    planned_slice: int | None = None
    #: ``--group-cross-legs``: the OTHER targets of a cross-basis GROUP sharing this item's
    #: kept cell -- one tree region measuring X_K (x) X_T1 ... (x) X_Tk -- and their leg
    #: bases.  ``qubit`` is the group's lead (it names the record).  Empty for one leg.
    group_qubits: tuple[int, ...] = ()
    group_meas: tuple[str, ...] = ()
    #: the planned tree's merge port per target, ``(qubit, row, col)`` (groups only)
    planned_ports: tuple[tuple[int, int, int], ...] | None = None

    @property
    def targets(self) -> tuple[int, ...]:
        """Every patch this concluding merge lands on: the lead, then any group members."""
        return (self.qubit,) + tuple(self.group_qubits)

    @property
    def name(self) -> str:
        return corridor_label(self.owner_op, self.qubit)


@dataclass(frozen=True)
class PartialRoutingScope:
    """Which schedule items may use partial routing: all but no-op blocks and handovers."""

    declared_qubits: frozenset[int] = frozenset()

    def item_allows_partial(self, item: ScheduleItem) -> bool:
        # No-op blocks and patch handovers are atomic: nothing to split.
        if isinstance(item, (NoOpBlock, PatchReset)):
            return False
        return True
