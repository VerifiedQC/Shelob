# 01 -- Field reference

Every key the writers emit, per file. Paths are relative to the run's
`--ir-dir`. "Optional" means the writer leaves the key out when it would be
empty or false, so a reader must treat a missing optional key as empty.
`[row, col]` vs `[x, y]` is called out per field; the table at the end
collects them.

---

## [1] Saved ZX model -- `zx_model/<stem>.json`

Writer `shelob_zx/model_store.py::write_model_file`; reader `read_model_file`
refuses any other `format` or `version`. The file holds the **pruned** model
(the one the IR's vertex ids index) plus exactly what
`remove_zero_node_wires` removed, so both the pruned graph (`pruned_graph`)
and the model the equivalence proofs covered (`unpruned_graph`) can be rebuilt
with their vertex ids.

| Key | Meaning |
|---|---|
| `format` | `"shelob-zx-model"`. |
| `version` | `1`. |
| `source` | `{qasm, size, mtime}` of the input, as in the IR. |
| `ir` | `{file, sha1}`: the IR file name and the SHA-1 of its bytes. `shelob-verify` answers `INCONCLUSIVE/unsupported` when it does not match the IR beside it. |
| `pyzx_version` | The pyzx that compiled it. |
| `proofs` | `{zx_normal_form, tensor, epsilon_bound}`: `zx_normal_form` is true when the normal-form check ran (not `--no-verify`), `tensor` when `--tensor_proof` ran, `epsilon_bound` is always `null`. |
| `graph` | The pruned model: `{vertices, edges, inputs, outputs, grounds, scalar}`. |
| `pruned` | What pruning removed: `{vertices, edges, inputs, outputs, grounds, wires}`. `inputs` / `outputs` / `grounds` are the **unpruned** register; `wires` lists each removed wire as `{wire, nodes}`. |

A vertex record is `[id, type, phase, qubit, row, ground, vdata]`; an edge is
`[u, v, kind]`. `type` and `kind` are the integers of `shelob_zx/graph.py`
(they mirror `pyzx.utils.VertexType` / `EdgeType`):

| Enum | Values |
|---|---|
| `NodeType` | `BOUNDARY=0`, `Z=1`, `X=2`, `H_BOX=3`, `W_INPUT=4`, `W_OUTPUT=5`, `Z_BOX=6`, `DUMMY=99` |
| `EdgeKind` | `SIMPLE=1`, `HADAMARD=2`, `W_IO=3` |

Values are JSON except two tagged forms: `{"$frac": "n/d"}` for a fraction
(phases, in units of pi) and `{"$tuple": [...]}` for a tuple (wire keys).
`vdata` carries the edit passes' tags, e.g. `{"kind": "split_multi_leg_phase",
"source_vertex": 5}`; `kind` is the same string as an IR leg's `kind`.

---

## [2] Layered IR -- `<stem>.json`

Writer `shelob_zx/layered.py::to_layered_ir`, stamped by
`shelob_zx/pipeline.py::run_depth_pipeline`. Reader
`routing/depth_schedule.py::parse_depth_schedule` (requires `layers`, `lines`,
`operation_legs`).

### Top level

| Key | Meaning |
|---|---|
| `layers` | One entry per layer, contiguous from 0. |
| `lines` | `label -> line record`, every wire of the model. |
| `operation_legs` | `op name -> [leg record, ...]`. The authoritative leg data; the strings in `layers` echo it. |
| `gadgets` | `phase_<id> -> {tip_vertex, angle_basis, spine_vertex}` for every gadget-form rotation (the tip has no line of its own). |
| `sharing` | Constant `{"tracks": true, "data_qubits": false, "packing": "first_fit", "renamed_outputs": <bool>}`: tracks are shared first-fit by live range, data lines never share. `renamed_outputs` is true when some output was renamed onto the patch the walk left it on. |
| `hadamard_frame` | `{lines: {label -> 1}, boundary: []}`: delivering lines whose output still owes a Hadamard that no operation realises. A readout table must apply these. `boundary` is always empty (every boundary-adjacent H_BOX is attributed to a line). |
| `permutations` | Always `[]` (kept for readers). |
| `pruned_lines` | Always `[]` (kept for readers). |
| `source` | `{qasm, size, mtime}`: absolute path, byte size and mtime of the input. Used to refuse writing a different circuit's IR over this one. |
| `zx_equivalence` | *Only when the ZX normal-form check failed:* `{status: "ZX_FAILED", check: "assert_semantically_equivalent", detail}`. Routing continues; the marker is copied onto both schedules and the log line. |
| `hadamard_flatten` | `{minimized: false, hboxes}`: H_BOX count of the diagram after `flatten_hadamard_edges`. |
| `layering` | Walk-layering statistics and the Pauli-flow block, below. |
| `prepruned_debug_artifact` | `true`, only in `<stem>_prepruned.json`, written when the normal-form check fails: the un-pruned model's IR for post-mortem. **Not routable.** |

### `layers[i]`

| Key | Meaning |
|---|---|
| `layer` | Layer index. |
| `slots` | `line label -> meas_X / meas_Z / no_op / reset`: what each line does this layer. |
| `operations` | The operation strings. Grammar in [03_GRAMMAR.md](03_GRAMMAR.md). |

### `lines[label]`

| Key | Meaning |
|---|---|
| `role` | `data` / `infra` / `spine` / `tip` / `off` ([02](02_VOCABULARY.md)). |
| `nodes` | ZX vertex ids in timeline order (boundaries and H_BOXes left out). Always written; a missing list is refused. |
| `track` | *Optional.* The chip track (chip qubit id) this line occupies. Absent for a line that holds no patch. |
| `boundary` | *Optional.* `[{side: "input"/"output", data_line, vertex}]`: which circuit input or output (`data_line` = its register slot, e.g. `q3`) lands on this line's patch, and the spider it attaches to (`null` for a bare input-output wire). Every data line's input and output is named by exactly one link somewhere in the IR. |
| `idle` | *Optional, only `true`.* A data line that holds nothing: no node, no track, and both its input and output land on other lines. |
| `segments` | *Optional.* Only on a line holding more than one patch life: each inner list is one life's run of `nodes`. The later life's first operation carries a `reinit`. |

### `operation_legs[op][j]`

| Key | Meaning |
|---|---|
| `line` | The line this leg is on. |
| `vertex` | The ZX vertex the leg realises. |
| `basis` | `X` / `Z` for a measurement leg; `"noop"` on a no-op's leg, `"reset"` on a reset's leg. |
| `kind` | Which pass minted the vertex (`null` = a vertex of the reduced circuit). List in [02](02_VOCABULARY.md). |
| `hadamard` | *Optional, only `true`.* This leg's pipe carries a Hadamard wall. |
| `reinit` | *Optional.* `{terminal: {vertex, basis}, init: {vertex, basis}}`: the previous patch life's final readout and this life's fresh preparation. An annotation, not an operation: it takes no timestep. |

### `layering`

`{"mode": "walk", ...}` plus the statistics `walk_layering.layout_walk_lives`
returns. They describe the layout; nothing downstream reads them except the
Pauli-flow block.

| Key | Meaning |
|---|---|
| `mode` | `"walk"`. |
| `peak_patches` | Most patch lives live at once. |
| `peak_patches_walk_plan` | *Only when Pauli-flow life cuts happened:* the walk plan's figure, which the cuts make stale; `peak_patches` is then recomputed from the realised windows. |
| `moves`, `cz` | Walk events: patch moves along an edge, and edges realised between two live patches. |
| `lives`, `input_lives` | Patch lives, and how many start at a circuit input. |
| `cz_on_lives`, `gadget_contacts`, `other_edges` | Edges between two lives, gadget-hub contacts, and anything else. |
| `hubs`, `tips`, `sync_hubs`, `gadgets` | Phase-gadget hubs and tips, hubs whose contacts land in one layer, spines built. |
| `sync_infeasible` | *Only when it happened:* why the one-layer gadget sync was dropped for some hubs. |
| `deferred_two_step_cap` | Times the list scheduler pushed an item to a later layer because of its cap on two-step legs per layer (`max(1, live spiders)`). |
| `idle_copies` | Held copies with no leg at their layer (emitted as no-ops). |
| `life_wires`, `second_lives_on_data`, `padded_lives` | Lives on their own `a` lines, second lives placed on a data wire, lives padded backward. |
| `layers_planned` | The scheduler's layer count plus 2. |
| `renamed_outputs` | Outputs renamed onto the patch the walk left them on. |
| `flow_life_cuts`, `flow_life_cut_moves` | *With `--pauli-flow`:* patch-life moves cut so the flow order could hold, and which. |
| `flow_holds`, `flow_unenforceable`, `flow_dropped_unschedulable` | *With `--pauli-flow` and at least one dependency:* scheduler holds, dependencies still broken after dating (must be `[]`), dependencies dropped because an endpoint is never scheduled. |
| `split_phases` | The `--split-phases` arm the layering ran: `contact` (default) splits a phased multi-leg spider onto its own one-leg phase leaf only when it has a cross-wire contact or a gadget hub involved; `all` splits every one. Recorded so a sweep can read the arm. |
| `phase_leaves` | How many phase leaves that split made (`kind: split_multi_leg_phase`). |
| `pauli_flow` | *With `--pauli-flow focused/nonfocused` (default `focused`):* below. Absent only with `--pauli-flow off`. |

### `layering.pauli_flow`

The order magic-state injections owe each other, from pyzx's Pauli flow of the
reduced (pre-flatten) diagram (`shelob_zx/pauli_flow.py`).

| Key | Meaning |
|---|---|
| `variant` | `focused` or `nonfocused`. Two valid, different orders; a schedule ordered for one is wrong under a control layer applying the other's corrections. |
| `pyzx` | The pyzx version that computed the flow. |
| `args` | The exact `gflow` arguments: `{pauli: true, focus: <variant == focused>, reverse: false}`. |
| `digest` | SHA-1 of the JSON list `[variant, pyzx, args, deps]` (sorted keys). It changes with the pyzx version even when `deps` do not. `zx_simp` is **not** part of it. |
| `deps` | `[[v, u], ...]`: `u` (a non-Clifford vertex) must be measured strictly after `v`. Pre-flatten vertex ids. |
| `op_of` | `"<vertex>" -> "phase_<id>"` or `null`, for every endpoint of `deps`: the phase op that measures it. `null` = a Clifford source with no phase op (measured when its patch is consumed). |
| `non_clifford` | Distinct dependants (vertices on the right of some edge). |
| `dependencies` | `len(deps)`. |
| `binding_edges` | Dependencies the layering broke (dependant measured no later than its source), split into `binding_same_life` (same patch life: needs a life cut) and `binding_cross_life`. |
| `unmapped_endpoints` | Endpoints with no scheduled layer. |
| `enforced` | Whether the scheduler applied the order (false when `deps` is empty). |
| `holds` | Times the scheduler held a finish for the order. |
| `dropped_unschedulable` | Dependencies dropped because an endpoint is never scheduled. |
| `enforced_edges` | Dependencies the scheduler enforced. |
| `zx_simp` | The `--zx-simp` reduction the flow was computed on. |

---

## [3] Raw schedule -- `spiders_schedule/<stem>.json`

Writer `routing/routing_schedule.py::build_schedule_document` (records by
`_serialize_operation`). Reader `postprocess/schedule_doc.py::load_raw_schedule`
(requires `timestep`, `operations`, `qubits`, `qubit_xy`, `cells` per
timestep and `kind`, `name`, `qubits`, `ancillas`, `raw`, `region`, `ports`
per record; timesteps contiguous from 0; timestep 0 without operations).

### Top level

| Key | Meaning |
|---|---|
| `chip` | `{rows, cols}`: the grid the route ran on; the standard schedule's ancilla site ids are row-major over this full grid, which is why it must be recorded rather than inferred. |
| `timesteps` | One entry per timestep, from 0. |
| `pauli_flow` | *When the IR has a `layering.pauli_flow` block:* `{variant, digest, enforced}`, copied from it. `validate_routed` refuses a schedule whose block is missing, or whose `variant` / `digest` differ from its IR's. |
| `zx_equivalence` | *Only after a failed normal-form check:* the IR's `ZX_FAILED` marker. |
| `io` | The register links (below). |
| `lives` | Every patch life (below), derived from the records' `zx_legs` and `io` by `translation/lives.py::derive_lives`. |

A raw document written by an older version has no `chip`; take its size from the
standard schedule written beside it, or pass `shelob to_standard --chip-dims
ROWSxCOLS` (inferring it from occupied cells would renumber every ancilla site id).

Readers refuse documents carrying keys of retired features: a top-level
`layout` block, a per-timestep `qubit_rot`, operation records of kind `move`
or carrying `births`, and the retired provenance keys listed in
`postprocess/schedule_doc.py::refuse_retired_keys`.

### `timesteps[k]`

| Key | Meaning |
|---|---|
| `timestep` | `== k`. |
| `operations` | Records committed in this timestep. |
| `qubits` | `"<chip qubit>" -> role` of every patch on the chip at the end of the timestep: `init`, `meas_x <name>`, `meas_z <name>`, `no-op <name>`, `reset <from> -> <to>`. |
| `qubit_xy` | `"<chip qubit>" -> [x, y]` = **`[col, row]`**. |
| `cells` | `"<row>_<col>" -> tag` of every non-patch cell in use at the end of the timestep ([02](02_VOCABULARY.md)). |

### `timesteps[k].operations[j]` -- every record

| Key | Meaning |
|---|---|
| `kind` | `joint_meas` / `concluding_merge` / `phase_meas` / `no_op` / `reset`. |
| `name` | Same string as `kind`. The record's own name is `ancillas[0]`. |
| `qubits` | Chip qubits this record touches. |
| `ancillas` | `[record name]`, e.g. `spider_5`, `spider_5_c1`, `phase_89`, `noop_19`. |
| `raw` | The operation string with legs naming chip qubits, hub first ([03](03_GRAMMAR.md)). |
| `region` | Cells the record prepared at commit, **`[row, col]`**. For a `no_op`, the held patch's cell. |
| `ports` | `[[qubit, row, col], ...]`: the cell each leg merged through. |
| `qubit_location` | Parallel to `qubits`: `[x, y]` = **`[col, row]`**, or `null` when the patch is gone. |
| `zx_legs` | *Optional (present on every route from the CLI).* `[[q, line, life, vertex, basis, position], ...]`: per leg this record connects, hub first, the IR line, the patch-life index on that line (0 unless the line has `segments`), the ZX vertex realised, the merge basis (`null` for `no_op` / `reset`) and the vertex's index in the line's `nodes`. |
| `reinit` | *Optional.* `[[qubit, terminal_basis, init_basis], ...]`: a patch life ends (read out in `terminal_basis`) and a fresh one is prepared (in `init_basis`) right before this record. |
| `patch_lives` | *Optional.* `[[qubit, life], ...]` for legs on a line with more than one life. `reinit` is the event, `patch_lives` the identity. |

### Extra keys by kind

| Kind | Key | Meaning |
|---|---|---|
| `joint_meas` | `ports` | Only the hub's port: a two-step leg has no port on its owner record. |
| | `mechanisms` | `[[qubit, mechanism], ...]` for every non-hub leg. The router writes `horsman`, `kink` or `direct`. The single source of truth for the exporter and the validators (`translation/seams.py::leg_mechanisms_of`). |
| | `caps` | `[[qubit, row, col], ...]`: each two-step leg's kept cell. |
| | `tips` | *Optional.* `[[row, col, face], ...]`: dead-end faces of the corridor prepared in the hub's colour. |
| | `h_blocks` | *Optional.* `[[qubit, row, col], ...]`: Hadamard-conjugated cells of walled legs that merge in this record. |
| | `deferred_walls` | *Optional.* `[qubit, ...]`: walled two-step legs whose H block rides their later `concluding_merge`. |
| `concluding_merge` | | The concluding merge of one two-step leg, named `<owner>_c<qubit>`, in a later timestep than its owner. |
| | `qubits` | `[target]`. |
| | `region` | The fresh corridor cells; empty when the target touches the kept cell across `exit_face`. Only the first corridor cell may touch the kept cell. |
| | `ports` | `[[target, row, col]]`: the corridor's last cell (the kept cell itself when `region` is empty). |
| | `kept` | `[[target, row, col]]`: the kept cell the corridor leaves from. |
| | `exit_face` | The kept cell's face the corridor leaves through. |
| | `readout_basis` | Basis the kept cell is read out in after the merge: the hub's basis for `horsman`. |
| | `slice_offset` | Timesteps after the owner's commit (1 unless the corridor waited; bounded by `--concluding-max-wait` stalled rounds). |
| | `h_blocks` | *Optional.* A walled leg's H block: the corridor's port cell. |
| | `group_targets` | *Optional, `--group-cross-legs`.* Every target of a group sharing one kept cell and one corridor tree, lead first. |
| `phase_meas` | `region`, `ports` | A pi/2-multiple angle uses one adjacent cell (`<name> S patch`); any other angle routes a corridor to the chip edge. |
| | `angle_basis`, `tip_vertex` | *Optional, gadget form.* The absorbed tip's colour and vertex. |
| `no_op` | | Holds one patch idle for a layer; `qubits` is `[]`. |
| `reset` | | Hands a chip track from one line's life to the next (`reset_<a>_to_<b>`). |

### `io`

| Key | Meaning |
|---|---|
| `links` | `[{side, slot, line, q, life, vertex}, ...]`: for every IR boundary link, `slot` = the register slot (`q3`), `line` / `q` / `life` = the patch life holding it, `vertex` = the spider it attaches to (`null` for a bare wire). |
| `hadamard_frame` | The IR's `hadamard_frame`. |
| `permutations`, `pruned_lines` | The IR's (always `[]`). |

### `lives[j]`

`{q, line, life, start, end}`, sorted by qubit then start. `start` is
`{t: 0, kind: "input", vertex, slot}` or `{t, kind: "prep", vertex, basis, op}`;
`end` is `{t: <last timestep>, kind: "output", vertex, slot}` or
`{t, kind: "readout", vertex, basis, op}`. A chip qubit holds the life from
`start.t` to `end.t` inclusive. A `prep` life is prepared in the conjugate of
its first measuring leg's basis and a `readout` life read out in the conjugate
of its last; `op` names the first / last record touching it.

---

## [4] Standard schedule (schema 9) -- `spiders_standard_schedule/<stem>.json`

Writer `translation/translate_spiders.py::build_spider_standard_schedule`;
seam records from `translation/seams.py`. Schema 9 renamed the per-timestep
`far_merges` key to `concluding_merges` (same entries); a reader of older
exports should accept either. Schema 8 added `io`, `lives`,
per-timestep `phases` and `vertex` on `merges` / `concluding_merges`; every schema-7
key is unchanged.

**The compile does not write this file.** `shelob to_standard <raw.json | dir>`
(`translation/raw_to_standard.py`) rebuilds it from the raw schedule alone: the
raw `chip` block gives the grid, the raw `io` block the IR's `hadamard_frame` and
`permutations`, and `schedule_doc.reconstruct_routing_schedule` every snapshot field
the exporter reads. The rebuild is byte-identical to what the compiler used to write.

### Top level

| Key | Meaning |
|---|---|
| `qasm_file` | Input basename. |
| `schema_version` | `9`. |
| `source_tool` | `"zx_spider"`. |
| `output_permutation`, `output_permutation_detail` | Readout relabels carried from the IR's `permutations` (always empty today). |
| `chip` | `{"l": cols, "w": rows}`. **Inverted naming**: `l` is the column count. |
| `time_step_count` | `len(schedule)`. |
| `schedule` | One entry per timestep. |
| `hadamard_frame` | The IR's `hadamard_frame`. |
| `zx_equivalence` | *Only after a failed normal-form check:* the `ZX_FAILED` marker. |
| `io`, `lives` | As in the raw schedule. |

The standard schedule does not carry `pauli_flow`; read it from the raw
schedule or the IR.

### `schedule[t]`

| Key | Present | Meaning |
|---|---|---|
| `t` | always | Timestep index. |
| `init` | t = 0 | `[{q, x, y}]`: data patch placement, **`x = col, y = row`**. |
| `ancillas` | t = 0 | `[{i, x, y}]`: ancilla **site ids** for every cell, in two row-major blocks: every non-patch cell first, then every patch home cell (a freed patch cell is ancilla space). **`x = col, y = row`.** |
| `meas` | always | One line per measurement group: `"<id>: meas[<sites>]"` ([03](03_GRAMMAR.md)). |
| `meas_infer_xz` | always | The same groups split by geometric X/Z inference. Kept for old readers; it cannot see walls and reads a pass-by corridor as a merge. Use `merges` / `concluding_merges`. |
| `merges` | always | One seam record per leg **with a merge port** in this timestep: for a current route, the hub of each `joint_meas`. |
| `concluding_merges` | always | One entry per two-step leg landing this timestep. |
| `prepare`, `release` | always | Regions prepared / released this timestep. |
| `cuts` | when non-empty | `[{spider, cells: [[r, c], [r, c]], legs: [q1, q2], basis}]`: seams cut at the release between two-step kept cells of different legs. |
| `labels` | when non-empty | Boundary labelling of every kept cell after the release (below). |
| `walls` | when non-empty | `[[record name, row, col], ...]`: every H block of this timestep's records. |
| `reinits` | when non-empty | `[[record name, q, init_basis], ...]`: a fresh patch life is prepared on `q` right before this record. In older documents the entry was `[record name, q, terminal_basis, init_basis]`; the old life's readout is now a `readouts` entry (still schema 8). |
| `readouts` | when non-empty | `[{q, line, life, basis, vertex, after}]`: a patch life that ends in a readout is read out in THIS timestep, the one of its last record (`lives[*].end.t`), in `basis`; the bit lands on model vertex `vertex`, and `after` names that last record. A single-patch readout takes no timestep, so it is never dated at the next life's `reinits` entry. |
| `phases` | when non-empty | `[{spider, q, basis, angle, vertex}]` per `phase_meas`: angle in units of pi as in the IR; a gadget-form phase adds `angle_basis` and `tip_vertex`. |

### `merges[j]`

| Key | Meaning |
|---|---|
| `spider` | Record name. |
| `q` | Chip qubit of the leg. |
| `basis` | `X` / `Z`: the patch's own Pauli. |
| `port` | `[row, col]` of the corridor cell touching the patch. |
| `face` | `n` / `s` / `e` / `w`: the port's face toward the patch. Must agree with `basis` (X on n/s, Z on e/w) or the export fails. |
| `wall` | The port cell is Hadamard-conjugated. |
| `step` | `1` = merges now; `2` = a two-step leg. |
| `hub` | This leg is the star centre. |
| `mechanism` | `hub` for the star centre, else the leg's mechanism. |
| `corridor_faces` | The port's faces toward other cells of the same region. |
| `vertex` | The ZX vertex the leg realises (from `zx_legs`). |
| `seam_on` | `mechanism in ("hub", "kink", "direct")`: whether this seam fires at `t`. |

### `concluding_merges[j]`

Read off the `concluding_merge` record (`corridor_op`) and its owner:

| Key | Meaning |
|---|---|
| `spider` | The owner record. |
| `corridor_op` | The `concluding_merge` record (`<owner>_c<q>`). |
| `q`, `basis`, `port`, `face`, `wall`, `mechanism`, `vertex` | As in `merges`, for the target patch. |
| `cap`, `kept` | `[[row, col]]` and `[row, col]`: the kept cell. |
| `corridor` | The fresh corridor cells (`[]` when the target touches the kept cell). |
| `exit_face` | The kept cell's face the corridor leaves through. |
| `prepare_basis` | The corridor's preparation basis: conjugate of the merge basis (the merge basis itself when walled). |
| `h_blocks` | `[[row, col], ...]` of the corridor record. |
| `slice_offset` | Timesteps after the owner's commit. |
| `grown_hub` | Always `false` (grown hubs, where a concluding merge names a second leg, are no longer produced and are refused). Kept for schema stability. |
| `readout_basis` | Basis the kept cell is read out in: the hub basis (`horsman`). |
| `outcomes` | `{split_sign, merge_bit, readout}`: plain-text names of the three outcome bits (the owner's release, this merge, the kept-cell readout). |
| `frame` | Which bits flip what. `horsman`: `recorded_bit: ["merge_bit"]`, `hub_flip: ["merge_bit", "split_sign"]`, `target_flip: ["readout"]`. `target_flip_incomplete` names drivers no record carries: `hub_merge` (the owner's merge), plus `corridor_release` when the corridor is non-empty. |
| `correction` | `{product_of: [[r, c], ...], cuts: [...]}`: the owner's kept cells whose outcomes multiply into the correction, and the release cuts involving this leg. |

A `--group-cross-legs` group is one entry whose `q` is the lead target, with
`group_targets`, and per-target `bases`, `ports`, `faces`, `vertices` maps
(keyed by the target as a string); its `frame` adds `target_flip_on` (every
target).

A raw document with no `concluding_merge` record at all (written before concluding
merges were records) exports `concluding_merges` with only `spider, q, basis, port,
face, wall, mechanism, cap, readout_basis, correction` (and `vertex`).

### `prepare[j]` / `release[j]`

| Key | Meaning |
|---|---|
| `spider` | Record name (an owner, or a `concluding_merge`). |
| `cells` | `[[row, col], ...]` prepared / released. |
| `basis` | Preparation / release basis: the hub's conjugate for an owner, the conjugate of the merge type for a corridor. |
| `conjugated` | The subset of `cells` that are Hadamard-conjugated. |
| `kept` | *`release` only, `true`:* the entry that reads out a kept cell after its concluding merge; `basis` is then `readout_basis`. |

An owner's `release` leaves out its kept cells; they are released by the
`concluding_merge`'s `kept: true` entry.

### `labels[j]`

`{spider, background, caps}`: `background` is the hub's conjugate (the
region's type); `caps` has one entry per two-step leg:

| Key | Meaning |
|---|---|
| `q`, `mechanism`, `cells` | The leg, its mechanism, its kept cell(s). |
| `sides` | `"<row>_<col>" -> {n, s, e, w -> "X"/"Z"}`: the boundary type of each cell edge. |
| `alternations` | Boundary-type alternations around the outline. **4 = exactly one logical qubit.** |
| `corners` | `whole` / `mid-edge` / `impossible` ([02](02_VOCABULARY.md)). |
| `splits` | Free edges split to reach 4 alternations. Non-zero degrades code distance. |
| `reason` | *Only with `corners: "impossible"`.* |

---

## [5] Verify report -- `zx_verify/<stem>.json`

Written by `--verify-zx` (`postprocess/verify_zx.py`, `Report.as_dict`);
`shelob-verify` builds and prints the same report. The saved report is the full one whatever was printed.

| Key | Meaning |
|---|---|
| `verdict` | `PASS`, `PASS/same-step`, `FAIL/map`, `FAIL/zero`, `FAIL/record`, `FAIL/defect`, `FAIL/flow`, `INCONCLUSIVE/unsupported`, `INCONCLUSIVE/unmodelled` or `INCONCLUSIVE/undecided`. |
| `stage` | Where the verdict was reached, e.g. `"circuit (compose + full_reduce)"`, `"stage 0"`. |
| `detail` | One-line reason. |
| `layer` | `"logical"`. |
| `assumptions` | `label -> count` of what the verdict takes on trust (below). |
| `debts` | Plain-text list of what is not checked. |
| `stats` | Per-layer results: `model` (`{verdict, detail, certified}`, the schedule's diagram against the saved model), `circuit` (`{verdict, detail, qasm}`, against the QASM circuit), `physical` (the window-geometry layer), `flow` (the Pauli-flow ordering check, `postprocess/flow_order.py`), `frame` (`{gaps, notes}`), and record counters (`joint_meas`, `concluding_merge`, `horsman`, `leaf_phase`, `gadget`, `group`, `spiders`, `lives`, ...). |
| `seconds` | Wall time. |

`FAIL/flow` (an injection measured before an outcome its angle depends on)
overrides `PASS` and every `INCONCLUSIVE`; `shelob-verify` exits 1 on it.
`PASS/same-step` is a qualified `PASS`: every flow violation is same-step (the
injection sits in the timestep its outcome lands in, never before it), so its
fix-up can still read the bit. `shelob-verify` exits 0
on it.

| Assumption | What is taken on trust |
|---|---|
| `A-SIGN` | Only the branch where every measurement outcome is +1 is checked; the Pauli-frame branches are not. |
| `A-PHASE` | Per phase measurement: the magic state / rotation it consumes is not modelled. |
| `A-SPATCH` | Per pi/2-multiple phase: realised on an adjacent S patch, not modelled. |
| `A-RESET` | Per `reset` record. |
| `A-WALL` | Per walled leg. |
| `A-MULTIKEPT` | Per owner window with two or more kept cells. |
| `A-KINK` | Per oriented kinked leg (physical layer): its recorded cube walls, judged legal by `verify_kinks` (cubes, pipes, the H on a dip or rise, contacts, free t-1 cells), realise one parity over the hub and the kinked leg. |
| `A-NORMAL` | Every window is taken as a normal piece (logical layer; checked only by the physical layer). |
| `A-CORNER` | Corner typing is not recorded. |
| `A-CLOSED` | Every contact with material outside a window is a closed seam. |
| `A-FOOTPRINT` | No record's material overlaps a live patch or another record's material in its slice (not checked yet). |
| `A-GFLOW` | The order is the one pyzx's Pauli flow implies; also counts untimed dependencies or an order read off a fused diagram. |

---

## Coordinate conventions

| Convention | Fields |
|---|---|
| **`[row, col]`** | raw: `region`, `ports` / `caps` / `kept` / `h_blocks` (after the qubit), `tips` (before the face), `cells` keys `"row_col"`. standard: `port`, `cap`, `kept`, `corridor`, `cells`, `walls` (after the name), `sides` keys, `correction.product_of`, `cuts[].cells` |
| **`[x, y]` = `[col, row]`** | raw: `qubit_xy`, `qubit_location`. standard: `init` `{x, y}`, `ancillas` `{x, y}` |
| **inverted** | standard `chip: {"l": cols, "w": rows}` |
