# 04 -- Crosswalk map

One object, several files, several names. This is the map for "I have X in the
IR, what is it called in the schedule?"

---

## The identity chain

```
ZX vertex  -->  line   -->  track       -->  chip qubit  -->  patch cell
  (int)       ("q3")       (int)            (int)            ([row, col])
```

| Stage | Name | Where it lives | Assigned by |
|---|---|---|---|
| ZX model | **vertex** id | model `graph.vertices`, IR `lines[*].nodes`, leg `vertex`, raw `zx_legs`, standard `vertex` | pyzx and the edit passes |
| IR | **line** label | `lines` keys, leg `line`, raw `zx_legs[1]` | `shelob_zx/layered.py` (`_line_labels`) |
| IR | **track** | `lines[label].track` | track packing (`shelob_zx/tracks.py`) |
| Router | **chip qubit** id | raw `qubits`, `qubit_xy` keys, `ports[0]`; standard `q` | `routing/depth_schedule.py` (`line_to_qubit`) |
| Chip | **cell** | raw `qubit_xy`, standard `init` | `helpers/initialize_chip.py` (placement) |

Several lines share one track when their live ranges are disjoint; the chip
is sized from the track count. The chip qubit id of a line is its track, and
`io.links` / `lives` state the join explicitly: `{line, q, life}`.

---

## The operation chain

| Stage | Named | Carries |
|---|---|---|
| IR string | `spider_5: joint_meas[...]` in `layers[i].operations` | bases and lines |
| IR record | `operation_legs["spider_5"]` | vertex, basis, kind, hadamard, reinit |
| Raw record | `ancillas[0] == "spider_5"` | region, ports, mechanisms, caps, zx_legs |
| Raw concluding merge | `ancillas[0] == "spider_5_c1"` (`concluding_merge`) | corridor, kept cell, readout basis |
| Standard | `merges[].spider`, `concluding_merges[].spider` / `corridor_op`, `prepare[].spider`, ... | one row per leg, per timestep |

**The name is the join key throughout**, and in the raw schedule the name is
`ancillas[0]` (falling back to `name` only when `ancillas` is empty;
`translation/seams.py::op_name`). The raw `name` field is just the kind.

A spider that could not join all its legs in one timestep is committed in
parts `<name>_p1`, `<name>_p2`, ...; each part has its own legs, region and
records. `record_names.partial_root` strips the part suffix,
`record_names.record_base` strips it and the `_c<q>` suffix.

---

## The time chain

| Stage | Unit | Notes |
|---|---|---|
| IR | `layer` | Depth in the IR. |
| Raw schedule | `timestep` | Contiguous from 0; **timestep 0 is placement only**. |
| Standard schedule | `t` | Same index as the raw timestep. `time_step_count` is its length. |
| `lives` | `start.t`, `end.t` | Timesteps; an input life starts at 0, an output life ends at the last timestep. |

Layers and timesteps are not in bijection: the router walks the IR layer by
layer (a front-layer barrier), a layer can take several timesteps, and a
two-step leg's concluding merge lands one or more timesteps after its owner. The IR
is the only place the layer number exists, so `shelob-view` reads the IR
beside the schedule (match its `--ir-dir`).

Raw `timesteps[t]` and standard `schedule[t]` are the same moment: raw says
*where things are*, standard *what is merged*.

---

## The Hadamard chain

| Stage | Form | Meaning |
|---|---|---|
| ZX model | `H_BOX` vertex | A Hadamard. |
| IR (inline) | nothing on the operation | A gate on the patch's timeline, absorbed by frame tracking into later legs' bases. |
| IR (bridging) | leg `hadamard: true` | A wall on that leg's pipe. |
| IR (left over) | `hadamard_frame.lines` | An output that still owes a Hadamard. A readout table must apply it. |
| Raw schedule | `h_blocks: [q, row, col]`; owner `deferred_walls` | The conjugated cells. |
| Standard schedule | `walls: [name, row, col]`; `wall: true` on the seam | The same cells. |
| Schedules | `io.hadamard_frame` | The IR's frame, carried with the register links. |

A wall inverts the class test: a leg is fusion-class when
`(leg basis == hub basis) XOR wall`.

---

## The patch-life chain

| Concept | Field | Answers |
|---|---|---|
| **the break** (event) | IR leg `reinit`, raw `reinit`, standard `reinits` | "Was a fresh patch prepared here?" (the IR and raw records also name the old life's readout basis; its TIME is the next row's) |
| **the readout** (event) | `lives[*].end` with kind `readout`, standard `readouts` | "When was a patch read out?" In the timestep of its life's last record, never at the reinit. |
| **the life** (identity) | IR `lines[label].segments`, raw `patch_lives`, `zx_legs[2]`, `lives` | "Which life is this leg on, and when does it start and end?" |

One line can hold several patch lives (one per `segments` entry), and one track
can hold several lines. A break takes no timestep.

---

## The seam chain -- how a leg becomes physics

```
IR leg            raw owner record (t)          raw concluding_merge (t+k)    standard
{line, basis}  -> ports[hub], mechanisms,   ->  region, ports, kept,       -> merges[] (t: the hub)
                  caps (kept cells),            readout_basis, exit_face      concluding_merges[] (t+k)
                  tips, deferred_walls          h_blocks                      prepare/release, labels, walls
```

1. The IR says *which patches, in which bases*.
2. The router says *which cell each seam merges through* (`ports`) and *how*
   each leg is realised (`mechanisms`; `horsman` shown here): the hub merges
   at t, each leg's kept cell survives the release, and a `concluding_merge`
   joins kept cell and target at t+k.
3. The exporter derives the seam records **from the records, never from grid
   adjacency** (`translation/seams.py`). `meas_infer_xz` is the one
   geometry-inferred field, kept for old readers.

---

## What each file can tell you

| Question | IR | Raw | Standard |
|---|---|---|---|
| Which circuit did this come from? | yes (`source`) | via the IR | `qasm_file` |
| What is the logical operation? | **yes** | yes | yes |
| Where on the chip? | no | **yes** | yes |
| How big is the chip? | no | **no** | **yes** (`chip`) |
| What merges at time t? | no | implied | **yes** |
| Which ZX vertex does a merge realise? | yes (legs) | `zx_legs` | `vertex` |
| What is the correction? | no | no | **yes** (`concluding_merges[].frame`, `correction`) |
| Is the code distance degraded? | no | no | **yes** (`labels[].caps[].corners`) |
| Which Hadamards remain unapplied? | **yes** (`hadamard_frame`) | `io.hadamard_frame` | yes |
| Which Pauli-flow order? | **yes** (`layering.pauli_flow`) | `pauli_flow` (variant, digest) | no |
