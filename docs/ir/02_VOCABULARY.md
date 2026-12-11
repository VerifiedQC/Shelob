# 02 -- Vocabulary map

Every literal string value that appears in a file, and what it means.

---

## Names

| Name | Example | What it names |
|---|---|---|
| `spider_<hub>` | `spider_5` | A joint measurement with three or more members, named after its hub vertex. |
| `spider_<u>_<w>` | `spider_11_127` | A two-member joint measurement, named after its two vertices (smaller first). |
| `phase_<v>` | `phase_89` | A rotation, named after the vertex carrying the angle (the split-out leaf, or the absorbed gadget tip). |
| `noop_<v>` | `noop_19` | A no-op: holds one patch idle for a layer. |
| `reset_<a>_to_<b>` | `reset_a3_to_a7` | A chip track handed from line `a`'s life to line `b`'s. |

### Suffixes the router adds (never in the IR)

| Suffix | Meaning |
|---|---|
| `_p<N>` | The N-th partial commit of a spider that could not join all its legs in one timestep (`spider_16_p2`). Each part is its own record with its own legs and region. |
| `_c<q>` | The `concluding_merge` record that concludes target `q` of its owner (`spider_5_c1`, `spider_16_p2_c4`). |

`routing/record_names.py` formats and parses both: `partial_root` strips
`_p<N>`, `record_base` strips `_p<N>` and `_c<q>`. The emitter refuses the
`_part<N>` suffix of a retired translator.

---

## Line labels and roles

| Prefix | `role` | What it is |
|---|---|---|
| `q<n>` | `data` | A circuit qubit's wire. |
| `a<n>` | `infra` | A walk patch life that does not sit on a data wire. |
| `s<n>` | `spine` | A phase-gadget spine: the zero-phase hubs a multi-contact gadget is laid out on. |
| `t<n>` | `tip` | A phase-gadget tip wire (the tip vertex itself is absorbed into its phase operation, `gadgets`). |
| `o<n>` | `off` | Anything else: e.g. a wire holding only an H_BOX left off every life (its `nodes` are then empty). |

The in-memory `Role` enum (`shelob_zx/graph.py`: `data`, `off_line`,
`phase_hub`, `phase_tip`, `infra_hub`, `infra_line`) is finer; it maps onto
the five strings above.

---

## Leg `kind` -- which pass minted the vertex

| `kind` | Meaning |
|---|---|
| `null` | A vertex of the reduced circuit diagram. |
| `walk_copy` | A held copy of a spider on its patch life that carries a leg at its layer (spider unfusion; the copies fuse back). |
| `layer_align_noop` | A held copy with no leg at its layer: an identity, emitted as a no-op. |
| `split_multi_leg_phase` | A phase split off a spider onto its own one-leg node, so the joint measurement and the rotation are separate operations. |
| `split_phase_data_hub` | A gadget spine hub at a layer that has a data contact. |
| `split_phase_layer_noop` | A filler holding a spine idle between contacts. |
| `split_phase_phase_hub` | The spine's trailing hub, measured by the gadget's phase operation. |
| `patch_reset` | The leg of a `reset`. |

---

## Operation kinds

| IR string | Raw `kind` | Meaning |
|---|---|---|
| `joint_meas` | `joint_meas` | A multi-patch parity measurement. |
| -- | `concluding_merge` | The concluding merge of one two-step leg ([01](01_FIELDS.md)). Router-only. |
| `meas` | `phase_meas` | A rotation: a measurement with an angle. |
| `no_op` | `no_op` | Hold a patch idle for one layer. |
| `reset` | `reset` | Hand a chip track from one line's life to the next. |

`joint_meas`, `concluding_merge` and `phase_meas` become measurement lines in
the standard schedule; `no_op` and `reset` do not. Any other kind fails the
export rather than vanishing from it.

Layer `slots` values: `meas_X`, `meas_Z`, `no_op`, `reset`.

---

## Raw-schedule roles and tags (`routing/cell_tags.py`)

### `timesteps[k].qubits` -- what a patch is doing

| Value | Meaning |
|---|---|
| `init` | On the chip, no role this timestep. |
| `meas_x <name>` / `meas_z <name>` | Merged by that record, in that basis. |
| `no-op <name>` | Held by a no-op. |
| `reset <from> -> <to>` | Track handover between two lines. |

### `timesteps[k].cells` -- what a non-patch cell is doing

| Value | Meaning |
|---|---|
| `<name> path` | A corridor cell of a joint measurement, concluding merge or phase. |
| `concluding <name>` | A kept cell of record `<name>`, alive until its concluding merge. |
| `<name> S patch` | The one adjacent cell of a pi/2-multiple rotation. |
| `<name> phase-edge partial` | A rotation's corridor cell reserved ahead of its operation. |
| `<name> no-op block` | A non-patch cell held by a no-op. |

---

## Leg mechanisms

A leg is **fusion-class** when `(leg basis == hub basis) XOR wall`, and
**cross-class** otherwise. One connected region, prepared uniformly and
released together, delivers one parity bit.

**The router emits `horsman`, `kink` and `direct`.** Every `--zx-simp` arm hands
the front end a graph-like diagram, so every leg of the circuit is cross-class:
it is a two-step `horsman` leg or, with `--kinked-legs` (default), at most one
one-step `kink` per joint measurement. The one fusion-class leg is `direct`, the
rejoin of a `--cut-lives` temporary patch with its home patch
(`routing/leg_mechanism.py`). The readers (`translation/seams.py::leg_mechanisms_of`,
the validators) refuse the retired mechanisms `split`, `cap` and `thread` by name
and refuse a grown-hub concluding merge (one that names a second leg), which
earlier versions of the compiler wrote.

| Mechanism | Class | Seam at the hub's timestep | Kept cell | Read out in |
|---|---|---|---|---|
| `hub` | -- | on | -- | -- |
| `horsman` | cross | off; concluding merge at t+1 or later | yes | **hub basis** |
| `kink` | cross | on, through a corridor kinked into t-1 | no | -- |
| `direct` | fusion | on | no | -- |

`TWO_STEP_MECHANISMS` in `translation/seams.py` is `{horsman}`.

---

## Bases and faces

| Value | Meaning |
|---|---|
| `X`, `Z` | Pauli basis. `meas_X` merges the patch's X boundary, `meas_Z` its Z boundary. |
| `n`, `s`, `e`, `w` | Compass face of a cell. |

Every patch has its X boundaries on the **n/s** faces and its Z boundaries on
the **e/w** faces for the whole run (`seams.patch_face_axis`). So an `X` leg
merges through an n or s face; the exporter fails if a seam's face and basis
disagree.

---

## Kept-cell corner classification (`labels[].caps[].corners`)

A kept cell must present exactly **4 boundary alternations** to hold one
logical qubit. Edges touching the target or the released region are fixed;
the rest are free.

| Value | Meaning |
|---|---|
| `whole` | 4 alternations reachable with whole cell edges. |
| `mid-edge` | Only reachable by splitting free edges (`splits` of them). **Degrades code distance.** Counted, not refused. |
| `impossible` | The fixed edges alone force more than 4 alternations, or the outline is not one cycle. Carries a `reason`. |

---

## Hadamards

| Term | Meaning |
|---|---|
| **inline H_BOX** | A Hadamard on one wire: a gate on that patch's timeline, realised by Clifford frame tracking (later measurements on the wire are emitted in the opposite basis). Not an operation. |
| **wall** | An H_BOX between two wires: a Hadamard on that leg's pipe. The IR leg says `hadamard: true`; the router realises it as an H block, a Hadamard-conjugated corridor cell (`h_blocks`; for a two-step leg on its `concluding_merge`, listed in the owner's `deferred_walls`). Never on the hub's port. |
| **`hadamard_frame`** | Delivering lines whose output still owes a Hadamard no operation realises. A readout table must apply it. |

The frame restarts at every patch life: a wire holding two lives starts the
second one fresh, with no Hadamard history.
