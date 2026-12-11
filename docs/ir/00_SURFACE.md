# 00 -- Surface map

The vocabulary you need to read any Shelob file, in one page.

## Words

| Word | What it is |
|---|---|
| **spider** | A ZX vertex. A joint measurement is named after its hub vertex (`spider_5`), or after its two vertices when it has two legs (`spider_11_127`). |
| **phase** | A rotation: a measurement with an angle, named after the vertex carrying the angle (`phase_89`). |
| **leg** | One patch taking part in an operation. A joint measurement is a hub plus its legs. |
| **hub** | The leg at the centre of the star -- listed **first** in every operation string. |
| **basis** | `X` or `Z`: which Pauli a patch contributes to the measurement. |
| **line** | A wire of the IR: one patch timeline. Labelled `q0` (data), `a3`, `s7`, `t2`, `o1`. |
| **track** | The chip qubit a line is placed on. Several lines can share one track when their lifetimes do not overlap. |
| **layer** | Depth in the IR. |
| **timestep** | Depth in the routed schedule (also "slice"). Not the same number as a layer -- routing takes more. |
| **patch** | A surface-code tile holding one logical qubit: one cell of the chip grid. |
| **corridor / region** | Ancilla cells the router prepares to join a hub to its legs, released at the end of the timestep. |
| **port** | The corridor cell that touches a patch and merges with it. |
| **kept cell** | The one corridor cell per two-step leg that survives the release and merges with the leg's patch in a later timestep. |
| **concluding merge** | That later merge: a `concluding_merge` record in the raw schedule, a `concluding_merges` entry in the standard one. |
| **owner record** | The `joint_meas` record whose leg a concluding merge completes (the code's term: `record_names.corridor_owner`). |
| **horsman** | The default leg mechanism (a leg may instead be a one-step `kink`, with `--kinked-legs`, or the `direct` rejoin of a temporary patch, with `--cut-lives`): seam off at the hub's timestep, kept cell, concluding merge at t+1 or later, kept-cell readout. |
| **seam** | The boundary between a patch and a corridor cell when it is merged. A seam measures a parity. |
| **wall** | A Hadamard on a leg's pipe: the leg's H block is a Hadamard-conjugated corridor cell. |

## Files, one line each

All paths are relative to the run's `--ir-dir`.

| File | Contains |
|---|---|
| `<stem>.json` | The layered IR: the circuit as layers of operations on named lines. No geometry. |
| `zx_model/<stem>.json` | The edited ZX diagram the IR's vertex ids belong to, and what pruning removed. |
| `spiders_schedule/<stem>.json` | The raw schedule: a chip snapshot per timestep, plus the operation records committed in it. |
| `spiders_standard_schedule/<stem>.json` | The lattice-surgery export: merges, concluding merges, preparations, releases, corrections. `schema_version: 9`. Not written by the compile: `shelob to_standard <ir-dir>` rebuilds it from the raw schedule. |
| `zx_verify/<stem>.json` | Only with `--verify-zx`: the schedule -> ZX verdict (`shelob-verify` prints the same report). |

`--save-zx DIR` also writes `<stem>_walk_input.png` (the reduced diagram the
walk reads) and `<stem>.png` (the edited diagram on the IR grid: x = layer,
y = track).

## The three shapes you will see most

**A joint measurement, in the IR** (a hub with three legs):

```
spider_5: joint_meas[meas_Z[q0], meas_X[q1], meas_X[q2], meas_X[q3]]
^name     ^kind      ^hub        ^legs...
```

Read as: *jointly measure Z on q0 together with X on q1, q2 and q3.*

**A rotation** (from `tof_3`):

```
phase_105: meas[meas_Z[q2], 1/4]
                ^target     ^angle, in units of pi
```

Read as: *a pi/4 rotation about Z on q2, realised as a measurement.* A
gadget-form rotation carries its angle's own basis: `meas[meas_X[s1], meas_Z[7/4]]`.

**A concluding merge, in the standard schedule** (a hub with three legs, trimmed):

```json
{"spider": "spider_5", "corridor_op": "spider_5_c1", "q": 1, "basis": "X",
 "port": [2, 3], "face": "n", "wall": false, "mechanism": "horsman",
 "kept": [2, 0], "corridor": [[2, 1], [2, 2], [2, 3]], "exit_face": "e",
 "slice_offset": 1, "readout_basis": "Z", "vertex": 4}
```

Read as: *spider_5's leg on patch q1 lands one timestep after the hub: a fresh
corridor leaves kept cell (row 2, col 0) through its east face, merges with
q1 in X through the north face of q1's port cell (row 2, col 3), and the kept
cell is then read out in Z (the hub's basis).*

## The three gotchas

1. **Coordinate order is not uniform.** `region`, `ports`, `port`, `kept`,
   `cap`, `cells`, `walls` and `cells` keys are `[row, col]`. But `qubit_xy`,
   `qubit_location`, `init` and `ancillas` are `x = col, y = row`. And
   `chip: {"l": cols, "w": rows}` -- `l` is columns.
2. **`layer` != `timestep`.** To map an operation to its layer, look its name
   up in the IR.
3. **Timestep 0 is placement only.** It has no operations, by construction.

## One question, one place to look

| "Where is...?" | Look in |
|---|---|
| ...the chip size | raw schedule: `chip` `{rows, cols}`; standard schedule: `chip`, and timestep 0's `init` / `ancillas` |
| ...which circuit this came from | IR `source.qasm`; the model's `source` |
| ...what a patch is doing at time *t* | raw schedule: `timesteps[t].qubits["<id>"]` |
| ...what merges at time *t* | standard schedule: `schedule[t].merges` + `concluding_merges` |
| ...which patch receives each input and delivers each output | `io.links` (raw and standard schedule); IR `lines[*].boundary` |
| ...the rotation angles | standard schedule `schedule[t].phases`; IR operation strings |
| ...why a Hadamard vanished | IR `hadamard_frame`, standard schedule `walls` |
| ...which Pauli-flow order was enforced | IR `layering.pauli_flow`; raw schedule `pauli_flow` |
