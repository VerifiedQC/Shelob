# Shelob

Shelob is a surface-code compiler. It takes a quantum circuit written in
OpenQASM 2 and produces a **lattice-surgery schedule**: for every timestep, which
cells of a grid of surface-code patches hold data, which are merged into
multi-qubit joint measurements, and where non-Clifford rotations (magic-state
injections) happen. It aims to make the schedule small, in timesteps and in
spacetime volume (the area of chip used times the number of timesteps), while
every schedule can be validated against the input circuit and its Pauli flow:

- **The output computes the input circuit.** The compiler rewrites the circuit
  as a ZX diagram and checks every one of its own edits against it; with
  `--tensor_proof` it also compares the result with the circuit's unitary.
  `shelob-verify` rebuilds a ZX diagram from the finished schedule and compares
  it with the circuit again.
- **Magic states are injected in a valid order.** A non-Clifford rotation can
  depend on earlier measurement outcomes (its sign is corrected by them). Shelob
  orders every injection after the outcomes it depends on, using the Pauli flow
  of the diagram, and `shelob-verify` (and the independent checker in
  `gen_zx_verify/`) confirm the order.

A magic state is assumed to be available at the edge of the chip, the
convention the compared compilers also use; distillation is not modelled.

How it works, in one line:

```
QASM -> cleaned QASM -> reduced ZX diagram (pyzx) -> walk layering -> layered IR -> router -> schedules
```

The reduced diagram is walked to extract operations (one patch per spider,
SpiderLS-style patch lives), the operations are laid out as layers of an
intermediate representation (IR), and the router places every layer on the chip,
finding a corridor of ancilla cells for each joint measurement.

## Contents

| path | what it is |
|---|---|
| `src/shelob/` | the compiler, its router, validators and viewers |
| `pyproject.toml` | package metadata; `pip install -e .` installs the `shelob*` commands |
| `REPLICATE_SHELOB.md` | how to regenerate the paper's Shelob numbers and the ablation |
| `docs/REPRODUCING.md` | compile your own circuit, the verification commands, the sweep tooling |
| `docs/ir/` | reference for the IR and the schedule files |
| `docs/examples/` | two small circuits used by the guides |
| `benchmarks/` | the benchmark circuits and the suite lists (section Benchmarks) |

The flow-order checker that is independent of this compiler is in the
`gen_zx_verify/` folder.

## Quickstart

Python 3.11 or newer. Run from this folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/pip install pyzx==0.10.5
source .venv/bin/activate
shelob docs/examples/dj_indep_4.qasm --tensor_proof --ir-dir ./out
```

The compile takes about a second and prints:

```
TENSOR PROOF: dj_indep_4.qasm -- 10 gates on 4 qubits == our 30-vertex diagram (16x16 unitary, global scale 1.414214)
  proven on the UN-PRUNED edited model, before remove_zero_node_wires;
  the routed IR is the pruned model -- pruned wires are not covered by this proof.
wrote .../out/dj_indep_4.json
wrote .../out/spiders_schedule/dj_indep_4.json
```

The first line is the proof that the compiler's ZX diagram has the same
unitary as the 4-qubit circuit. The run writes:

- `out/dj_indep_4.json`: the layered IR (the operations, layer by layer);
- `out/zx_model/`: the ZX diagram the proofs covered;
- `out/spiders_schedule/dj_indep_4.json`: the schedule, one chip snapshot per timestep.

Then:

```bash
shelob-verify dj_indep_4 --ir-dir ./out     # check the finished schedule: prints "dj_indep_4: PASS"
shelob-view dj_indep_4 --ir-dir ./out --save ./frames   # one PNG of the chip per timestep
shelob to_standard out                       # optional: the normalized export, out/spiders_standard_schedule/
```

`docs/REPRODUCING.md` is the full guide; `docs/ir/` is the reference for every
output file.

**Reproducing the paper's numbers:** `REPLICATE_SHELOB.md` (install with
pyzx 0.10.5, the two benchmark suites listed under `benchmarks/suites/`, the
exact commands, and the ablation). A plain `shelob <circuit>` run is the paper's
configuration. The order-of-injections check that is independent of this
compiler is the separate `gen_zx_verify` tool
(`gen_zx_verify/REPLICATE_VALIDATION.md`).

**Input:** an OpenQASM 2 circuit without measurements (a circuit that measures
is refused, because its ZX diagram is not a unitary and neither proof applies).
A declared `creg` that nothing measures into is dropped.

## Usage

```
shelob <qasm file or directory> [flags]
```

| flag | effect |
|---|---|
| `--zx-simp {none,basic,interior-clifford,clifford,weak,teleport,full}` | the pyzx reduction. `teleport` (default) keeps the circuit's graph structure and full_reduce's magic-state count; `full` is bare `full_reduce`; `weak` is `teleport` with layer-capped fusion (cap `--fuse-cap`, default 10). Arms other than `full`/`teleport` need `--no-verify` (full_reduce is not confluent, so the normal-form check would reject correct output); use `--tensor_proof` for a real check |
| `--weak-reduce` | alias for `--zx-simp weak` |
| `--fuse-cap LAYERS` | the `weak` arm's fusion cap; refused with any other arm |
| `--pauli-flow [{off,focused,nonfocused}]` | order magic-state injections by the diagram's Pauli flow; the walk's scheduler keeps every dependant strictly later. Default `focused` (a bare `--pauli-flow` also means `focused`). `--verify-zx` checks the schedule against the focused flow either way. Refused with `--zx-simp full`. The variant and a digest are recorded in the IR and on the raw schedule, and `validate_routed` refuses a mismatch |
| `--placement {qubit_positions,qubit_positions_paired,compact}` | chip architecture. `qubit_positions` (default): sparse lattice, data on every (odd, odd) cell. `compact`: DasCot's three-row compact architecture. `qubit_positions_paired`: touching pairs per row |
| `--interaction-placement` | assign cells by interaction weight instead of IR track order (same chip dimensions) |
| `--interaction-placement-seed {first,centre}` | with `--interaction-placement`: grow the permutation from the top-left cell or from the lattice centre |
| `--concluding-merge-plan {off,on,strict}` | plan each two-step leg's concluding-merge corridor at its owner's commit and hold the cells (default `on`); `strict` raises instead of falling back to the search |
| `--group-cross-legs [{on,off}]` | a hub's cross-basis legs share one kept cell and one concluding-merge tree (default `on`; needs `--concluding-merge-plan on|strict`) |
| `--split-phases {contact,all}` | which phased multi-leg spiders get their phase split onto a leaf: only those with cross-wire contact or gadget-hub involvement (`contact`, default), or all of them |
| `--track-pauli-phases [{on,off}]` | move every pi phase into the classical Pauli frame instead of routing it (default `on`; steps aside under `--tensor_proof`) |
| `--remove-identity-spiders [{all,chain,off}]` | after the reduction, delete interior phase-free degree-2 spiders and fuse their neighbours (default `all`) |
| `--drop-idle-layers [{on,off}]` | delete layers that hold only identity spiders (default `on`) |
| `--op-order {ir,centre}` | the order a layer's operations start in (default `ir`; `centre` needs `--cut-lives off`) |
| `--kinked-legs [{on,off}]` | realise one cross-class leg per joint measurement in a single timestep through a kinked corridor instead of a two-step leg (default `on`) |
| `--split-stars [{on,off}]` | route a joint measurement with two legs besides its hub as two regions in the same timestep when both complete in one step (default `on`) |
| `--cut-lives [{on,off}]` | layer merging: merge a layer into the one above it by starting a patch's next life on a temporary patch that later rejoins its home (default `on`); tuned by the `--cut-*` / `--birth-*` flags |
| `--route_layering {relaxed,overlap,strict}` | when a schedule layer is done with respect to its legs' concluding merges, i.e. when the next layer may start (default `overlap`). `overlap`: once every concluding merge has landed or lands this timestep; the next layer may share that timestep but never precede it, so a magic-state injection can share the timestep that measures its bit but never precede it (`shelob-verify`: `PASS/same-step`). `relaxed`: at its hub merges, so the next layer may start while concluding merges are pending and an injection can also precede that timestep (same-step / early; about 1% fewer timesteps). `strict`: once every concluding merge has landed; the next layer starts the timestep after (`PASS`, about +28% timesteps on the mqt adders) |
| `--concluding-max-wait N` | stalled rounds a two-step leg's corridor may wait before the route fails loud (default 6) |
| `--no-verify` | skip the ZX normal-form check. A failing check never aborts: `ZX_FAILED` is stamped on the IR, the schedule and the log line |
| `--tensor_proof` | prove the edited diagram against the circuit's gate-by-gate unitary (exact; size-limited) |
| `--verify-zx`, `--verify-zx-verbose` | after routing, rebuild the ZX diagram from the schedule's records and compare it with the circuit and the saved model; writes `<ir-dir>/zx_verify/<stem>.json`. Standalone: `shelob-verify`; external geometry judge through tqec: `shelob-verify-tqec` |
| `--max-timesteps N` | the router's timestep ceiling (default 10000); reaching it is a failure, not a truncated route |
| `--ir-dir PATH`, `--out-root PATH` | where the IR, `zx_model/`, both schedules and `zx_verify/` go. Required when runs share a stem |
| `--log PATH`, `--detailed-log`, `--skip-logged`, `--timeout S` | batch logging (one stats line per circuit, failures to the `_failed` twin), extra per-circuit metrics, resume from the log, per-circuit kill |
| `--no-route`, `--save-zx[=DIR]`, `--track-png[=PATH]`, `--debug` | IR only; the walk's graph-like input (`<stem>_walk_input.png`) and the edited diagram on the layer grid (`<stem>.png`), in DIR (default `<--ir-dir>/png/`); the packed track grid (`<stem>_trackgrid.png`, same folder); full router narration |

Other commands: `shelob-view <stem> --ir-dir <dir>` steps through a schedule
on the chip grid; `shelob-view3d <stem> --ir-dir <dir> --style pipes` draws
the block graph; `shelob-sweep` / `shelob-placement-sweep` / `shelob-chart`
run and chart ablation (leave-one-out / add-one-in) and architecture sweeps (`docs/REPRODUCING.md`);
`shelob compare_logs --folder <dir>` charts any two logs against each other.

## Pipeline

`apply_walk_passes` (`src/shelob/shelob_zx/pipeline.py`), in order:

1. `split_out_phases`: every multi-leg spider's phase moves onto its own
   one-leg node, so the joint measurement and the rotation are separate ops.
2. `layout_walk_lives` (`shelob_zx/walk_layering.py`): the walk over the
   graph-like diagram. One patch per spider, held until its last partner is
   live, at most `max(1, live spiders)` two-step legs per layer; the walk's
   events become the IR layers and patch lives. With `--pauli-flow` its list
   scheduler enforces the flow order.
3. `split_phase_gadget_spines`: a multi-contact phase gadget becomes a spine
   of zero-phase hubs on its own track; a single-contact rotation is absorbed
   into a phase measurement on its data patch.
4. `rename_diagonal_output_boundaries`: every circuit output is delivered
   from the patch the walk left it on (a classical relabel in the IR).

Fail-loud checks between the steps assert what the walk guarantees: no spider
reaches one wire twice, no same-wire chord, no diagonal cross-wire edge.
Verification (`assert_semantically_equivalent`, and `--tensor_proof`) runs on
the edited model before `remove_zero_node_wires` prunes gate-free wires;
`to_layered_ir` then writes the IR.

## Routing

Every IR line is a surface-code patch on the chip. The router executes the IR
layer by layer with a front-layer barrier (per-qubit IR order is preserved).
A joint measurement is an ancilla corridor found by BFS that merges with each
leg's patch on the face its basis owns (X north/south, Z east/west). Every leg
is cross-class (the front end is graph-like) and is by default the two-step Horsman
merge: the hub merges at t, a kept trunk cell survives the release, a
concluding-merge corridor joins it to the target at t+1 (or later), then the kept
cell is read out. A Hadamard on a leg is a wall on its pipe, realised as an H
block on the leg's concluding-merge corridor. Anticommuting attachments defer. A
spider that cannot attach every leg in one timestep splits across timesteps
(`_p<N>` parts; a valid ZX rewrite). A pi/2-multiple rotation uses one
adjacent S-patch cell; other phase measurements route to the chip edge. Reported metrics: timesteps and spacetime volume
(bounding box of used cells times timesteps).

The IR (`docs/ir/`): `layers` (operation strings per layer), `lines` (label,
role, chip `track`, `boundary` records saying where each circuit input and
output lands), `operation_legs` (the authoritative per-leg `{line, vertex,
basis, kind}` with `hadamard: true` on walled legs), `gadgets`,
`hadamard_frame` (Hadamards no operation realises; a readout contract, not
applied), `layering` (walk statistics and the `pauli_flow` block).

## Benchmarks

The paper's two suites are listed, one path per line, in `benchmarks/suites/`:
`arbitrary_angle_91.txt` (91 circuits from `mqt`, `ising` and `heisenberg`) and
`clifford_t_e4_65.txt` (the 65 circuits of `mqt_clifford_t_e4` with fewer than
30,000 T gates).

`benchmarks/mqt` has 118 circuits. The Bernstein-Vazirani, Deutsch-Jozsa, GHZ,
graph-state and W-state families are not included (the first four are
all-Clifford: no magic state to inject or order).
`docs/examples/dj_indep_4.qasm` is kept as the worked example.

- `benchmarks/mqt/`: MQT Bench circuits (Quetschlich, Burgholzer, Wille,
  Quantum 7, 1062 (2023)), measurements stripped and written as OpenQASM 2 in
  pyzx's gate set by `src/shelob/helpers/gen_mqt_bench.py` (`[bench]` extra),
  which also writes `manifest.json` (per-circuit qubits, gates, rotations).
- `benchmarks/ising/`: Hamiltonian simulation, the 1D transverse-field Ising
  chain of the JKU mapping suite (Zulehner, Paler, Wille, TCAD 2019;
  `iic-jku/ibm_qx_mapping` `examples/`, from ScaffCC) at 10-20 qubits, as ONE
  Trotter step: the first step of upstream's 5-step ramped schedule. Upstream
  ships only 10, 13 and 16 qubits at 5 steps, so
  `src/shelob/helpers/gen_ising_bench.py` re-implements the generator
  (`--steps N` keeps the first N steps); `--verify-against` reproduces all three
  upstream files gate for gate. Like upstream, couplings and fields past qubit 9
  are the constant `-1` placeholder. `ising_model_{10,12,14,16}` are also in
  `benchmarks/mqt/` (they are not in its `manifest.json`).
- `benchmarks/heisenberg/`: Hamiltonian simulation, the disordered 1D
  Heisenberg chain of the QED-C application-oriented benchmarks (Lubinski et
  al., IEEE TQE 2023; `SRI-International/QC-App-Oriented-Benchmarks`
  `hamiltonian_simulation`, method 1, Apache-2.0) at 16, 20 and 25 qubits, as
  ONE Trotter step: the first of QED-C's K = 5 (tau = t/K). QED-C ships a
  Qiskit kernel, not QASM; `src/shelob/helpers/gen_heisenberg_bench.py`
  transcribes it (`--steps N` keeps the first N steps). QED-C's 20 field
  values are cycled past qubit 19, so n25 is an extension, not a QED-C size.
- `benchmarks/mqt_clifford_t_e4/`: the Clifford+T suite. The 86 `benchmarks/mqt`
  circuits of the arbitrary-angle suite, rewritten into `{h, x, z, s, sdg, t, tdg, cx}` by
  `src/shelob/helpers/qasm_to_clifford_t.py` (`[bench]` extra), every rotation
  that is not a multiple of pi/4 approximated by Ross-Selinger synthesis at
  error 1e-4. Each file's header says whether it is exact; `manifest.json`
  holds the per-file counts.

To compile a circuit exactly in Clifford+T, translate it with
`src/shelob/helpers/qasm_to_clifford_t.py` (`[bench]` extra; non-pi/4
rotations are approximated, `--exact` refuses them).
