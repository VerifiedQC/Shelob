# Shelob IR language maps

Reference maps for every file the compiler writes for one circuit: the saved
ZX model, the layered IR, the two routed schedules and the `--verify-zx`
report. They are *language* maps: what each key and literal value means, not
how the passes that produce them work.

| Map | Read it when |
|---|---|
| [00_SURFACE.md](00_SURFACE.md) | You want to open a file and know what you are looking at. **Start here.** |
| [01_FIELDS.md](01_FIELDS.md) | You are writing a reader and need every key of every file. |
| [02_VOCABULARY.md](02_VOCABULARY.md) | You hit a literal string (`walk_copy`, `horsman`, `mid-edge`) and need its meaning. |
| [03_GRAMMAR.md](03_GRAMMAR.md) | You are parsing operation strings (`spider_5: joint_meas[...]`) or the `meas` lines. |
| [04_CROSSWALK.md](04_CROSSWALK.md) | You are following one object across files and its name keeps changing (line -> track -> qubit -> patch). |

## The files

```
QASM
 |  clean_qasm_source -> pyzx Circuit -> --zx-simp reduction (default: teleport)
 |  -> flatten_hadamard_edges -> walk layering + edit passes (shelob_zx)
 v
[1] saved ZX model     <ir-dir>/zx_model/<stem>.json
[2] layered IR         <ir-dir>/<stem>.json
 |  routing.depth_schedule.parse_depth_schedule -> routing.spider_router
 v
[3] raw schedule       <ir-dir>/spiders_schedule/<stem>.json
 |  on demand: `shelob to_standard <ir-dir>` (translation.raw_to_standard)
 v
[4] standard schedule  <ir-dir>/spiders_standard_schedule/<stem>.json   (schema_version 9)

[3] postprocess.verify_zx (--verify-zx, shelob-verify)
 v
[5] verify report      <ir-dir>/zx_verify/<stem>.json
```

`<ir-dir>` is the `--ir-dir` (alias `--out-root`) of the run. Without it the IR
and the model go to `src/shelob/translation/IR/Depth_Layered_IR/` inside the
package and the schedules to `schedules/` under the current directory.

`[1]` is the edited, pruned ZX diagram whose vertex ids the IR names, plus what
pruning removed. `[2]` is the circuit as layers of operations on named lines,
with no geometry. `[3]` is the router's own record: per-timestep chip snapshots
and the operation records committed in each. `[4]` is the lattice-surgery
export (seams, concluding merges, preparations, releases, corrections), derived from
`[3]`'s records and never from grid adjacency. `[5]` is the schedule -> ZX
check's verdict.

## Source of truth

These maps were read off the writers. When they disagree, the writer wins.
The excerpts were taken from an earlier revision of the compiler, so the
vertex numbers, timesteps and layer counts of a fresh compile differ from
them, and a few keys added since (for kinked legs, layer merging and the
grouped flow record) are not listed:

| File | Writer |
|---|---|
| `[1]` | `src/shelob/shelob_zx/model_store.py` (`write_model_file`) |
| `[2]` | `src/shelob/shelob_zx/layered.py` (`to_layered_ir`), stamped by `src/shelob/shelob_zx/pipeline.py` (`run_depth_pipeline`); `layering` from `src/shelob/shelob_zx/walk_layering.py` |
| `[3]` | `src/shelob/routing/routing_schedule.py` (`build_schedule_document`, `_serialize_operation`) |
| `[4]` | `src/shelob/translation/translate_spiders.py`, seam records from `src/shelob/translation/seams.py` |
| `[5]` | `src/shelob/postprocess/verify_zx.py` (`Report.as_dict`) |
