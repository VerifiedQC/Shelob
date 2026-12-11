# Reproducing Shelob results

Three workflows: compile **your own circuit**, **verify** a compile, and run
the **benchmark sweeps**. Every command and every output below was run and
captured from a fresh install of this repository; paths the tool prints in
full are shortened to `.../`.

## Install

```bash
git clone https://github.com/VerifiedQC/Shelob && cd Shelob
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/pip install pyzx==0.10.5   # the version the paper used
```

Python >= 3.11. `pyproject.toml` allows `pyzx>=0.10,<0.11`; the reduction is
pyzx's, so results are only reproducible on the same pyzx version. Optional extras: `.[bench]` (qiskit
and mqt.bench, for the benchmark generators), `.[verify-tqec]` (tqec 0.2.0,
for `shelob-verify-tqec`).

Console commands (`[project.scripts]`):

| Command | What it does |
|---|---|
| `shelob` | The compiler. `shelob compare_logs` charts `--log` files against each other. |
| `shelob-view` | Steps through a routed schedule on the chip grid. |
| `shelob-view3d` | 3D view of a schedule; `--style pipes` draws the TQEC-style block graph. |
| `shelob-verify` | Schedule -> ZX check of a routed schedule (same as `--verify-zx`). |
| `shelob-verify-tqec` | The same schedule judged through tqec. Needs the `verify-tqec` extra. |
| `shelob-sweep` | Ablation sweep: leave-one-out or add-one-in. |
| `shelob-placement-sweep` | One run per `--placement` architecture. |
| `shelob-chart` | Charts a `shelob-sweep` folder. |

---

## 1. Compile your own circuit

```bash
shelob my_circuit.qasm --ir-dir ./out
```

Everything lands under `./out`: the layered IR `<stem>.json`, the saved ZX
model `zx_model/<stem>.json` and the raw schedule `spiders_schedule/<stem>.json`
(a chip snapshot per timestep, plus the chip size). The standard schedule
`spiders_standard_schedule/<stem>.json` (schema 9) is not written by the compile;
`shelob to_standard ./out` rebuilds it from the raw schedule (a directory is
searched recursively, so one command covers a whole sweep tree). `docs/ir/`
documents every key. Without `--ir-dir` the IR goes inside the installed package and the
schedules to `./schedules/`; pass `--ir-dir` (alias `--out-root`).

A directory input compiles every `*.qasm` in it.

### What your QASM must satisfy

- **OpenQASM 2.0**, in a gate set pyzx's `Circuit.from_qasm` parses
  (`benchmarks/mqt` uses `rz cx ry h t tdg ccx rx cz x swap`).
- **No `measure`.** A circuit that measures is refused (fresh run):

  ```
  shelob.translation.qasm_to_zx.MeasuredClassicalRegisterError: measured.qasm: circuit measures into a classical register (creg declared); mid-circuit/terminal measurement makes the ZX diagram non-unitary, so neither the full_reduce equivalence check nor the tensor proof can validate the result. Refusing rather than routing an unprovable schedule. Strip the measurements to compile the unitary part.
  ```

- A **declared but unmeasured `creg` is dropped**, and the run says so:

  ```
  cleaned unmeasured_creg.qasm: dropped 1 unmeasured creg declaration (creg c[2];) -- pyzx would have materialised every bit as a full quantum wire
  ```

To rebase a circuit onto Clifford+T first, `src/shelob/helpers/qasm_to_clifford_t.py`
(needs the `bench` extra) writes translated copies into a new directory; a
rotation that is not a multiple of pi/4 is *approximated* (Ross-Selinger
gridsynth), and `--exact` refuses such files instead.

### Stem collisions

Every file is named `<stem>.json`, so two different circuits with one name
cannot share an `--ir-dir`. The compiler refuses rather than overwrite:

```
ValueError: .../out/dj_indep_4.json was built from a DIFFERENT circuit:
    existing: .../docs/examples/dj_indep_4.qasm
    new:      .../other/dj_indep_4.qasm
Both share the stem 'dj_indep_4', so one would silently replace the other and the router would read whichever landed last. Give each run its own IR directory (--ir-dir), or delete the stale file.
```

### Failures you may hit

| Error | Meaning | First thing to try |
|---|---|---|
| `MeasuredClassicalRegisterError` | The circuit measures. | Strip the measurements. |
| `ValueError: --zx-simp <arm> cannot be validated by the ZX normal-form check` | Only `teleport` and `full` keep the default check. | Add `--no-verify` (and `--tensor_proof` for a real check). |
| `ZX_FAILED <stem>: ZX equivalence check failed ...` (stderr) | The normal-form check failed. Routing continues; `zx_equivalence: {status: "ZX_FAILED"}` is stamped on the IR, both schedules and the log line. | `--tensor_proof` on a small circuit, `--verify-zx`. |
| `TensorProofTooLarge` | `--tensor_proof` past its limits (below). | Drop `--tensor_proof`. |
| `RoutingIncompleteError: routing stagnated ...` | No progress for a run of rounds with operations outstanding. | `--debug`. |
| `RoutingIncompleteError: routing exceeded max_timesteps=10000 ...` | The timestep ceiling was hit. | `--max-timesteps N`. |
| `RoutingIncompleteError: ... (--concluding-max-wait N); the two-step leg cannot complete` | A concluding merge found no corridor for N stalled rounds. | Raise `--concluding-max-wait`. |
| `error: <stem>: IR has zero operations ...` | The circuit reduced to nothing. | Check the input. |

A single input re-raises with a traceback; exit code 1. A batch (directory
input) logs each failure to the `--log` file's `_failed` twin, continues, and
exits 1 if any circuit failed. `--timeout S` kills a circuit after S seconds
and logs it the same way. A route that stops with operations left over (or an
empty compile) still writes its schedules, under `<stem>_errored.json`, so no
reader mistakes them for a finished route.

---

## 2. Worked example

`docs/examples/dj_indep_4.qasm` (Deutsch-Jozsa, 4 qubits, 10 gates):

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
ry(pi/2) q[0];
ry(pi/2) q[1];
h q[2];
ry(-pi/2) q[3];
cx q[0],q[3];
ry(-pi/2) q[0];
cx q[1],q[3];
ry(-pi/2) q[1];
cx q[2],q[3];
h q[2];
```

```bash
shelob docs/examples/dj_indep_4.qasm --tensor_proof --ir-dir ./out
```

Output (the default ZX check prints nothing when it passes):

```
TENSOR PROOF: dj_indep_4.qasm -- 10 gates on 4 qubits == our 30-vertex diagram (16x16 unitary, global scale 1.414214)
  proven on the UN-PRUNED edited model, before remove_zero_node_wires;
  the routed IR is the pruned model -- pruned wires are not covered by this proof.
wrote .../out/dj_indep_4.json
wrote .../out/spiders_schedule/dj_indep_4.json
```

The IR (`out/dj_indep_4.json`) gives each wire a role, its ZX vertices and a
chip track, and records where the circuit's input and output land:

```json
"q2": {"role": "data", "nodes": [34, 35, 36, 10, 26], "track": 2,
       "boundary": [{"side": "input", "data_line": "q2", "vertex": 34},
                    {"side": "output", "data_line": "q2", "vertex": 26}]}
```

and lists the operations per layer. Layer 0 holds rotations (pi/2 about Z) and
a no-op; layer 3 is the one joint measurement, hub `q3` first:

```json
{"layer": 0, "slots": {"q2": "no_op", "q3": "meas_Z", "q0": "meas_Z", "q1": "meas_Z"},
 "operations": ["noop_34: no_op[q2]", "phase_11: meas[meas_Z[q3], 1/2]",
                "phase_4: meas[meas_Z[q0], 1/2]", "phase_7: meas[meas_Z[q1], 1/2]"]}
{"layer": 3, "slots": {"q3": "meas_X", "q0": "meas_Z", "q1": "meas_Z", "q2": "meas_X"},
 "operations": ["spider_14: joint_meas[meas_X[q3], meas_Z[q0], meas_Z[q1], meas_X[q2]]"]}
```

The router realises every leg of `spider_14` as a two-step Horsman merge: the
hub merges at one timestep, and the kept cells merge with their patches (the concluding merges) at
the next. The standard
schedule's header:

```json
{"qasm_file": "dj_indep_4.qasm", "schema_version": 9, "source_tool": "zx_spider",
 "chip": {"l": 5, "w": 5}, "time_step_count": 8}
```

Step through the schedule (match the compile's `--ir-dir`):

```bash
shelob-view dj_indep_4 --ir-dir ./out                    # interactive window
shelob-view dj_indep_4 --ir-dir ./out --save ./frames    # one PNG per timestep
shelob-view3d dj_indep_4 --ir-dir ./out --style pipes --save ./dj_pipes.png
```

---

## 3. What each verification proves

| | default ZX check | `--tensor_proof` | `--verify-zx` / `shelob-verify` |
|---|---|---|---|
| Compares | the reduced input diagram vs the edited model, as full_reduce normal forms (`assert_semantically_equivalent`) | the edited model's matrix vs the QASM circuit's gate-by-gate unitary | a ZX diagram built from the routed schedule's records vs the QASM circuit and vs the saved model |
| Covers | the pipeline's own edits | the reduction and the edits | the route |
| Trusts | pyzx's reduction (it is upstream of both sides) | nothing in the ZX path | pyzx's reading of the QASM; the assumptions it lists |
| Limits | full_reduce is not confluent, so only `--zx-simp teleport` / `full` keep it | `helpers/tensor_proof.py`: `MAX_QUBITS = 10`, `MAX_VERTICES = 200`; over either it raises `TensorProofTooLarge` (never skips) | a time budget per full_reduce (`--budget`, default 600 s) |
| Default | on (`--no-verify` skips it) | off | off |

The two compile-time proofs run on the edited, **un-pruned** model, before
`remove_zero_node_wires` drops wires that carry no operation; that is the
scope notice on the proof line. A failed normal-form check does not abort: it
is recorded as `ZX_FAILED` (section 1).

`--verify-zx` runs after routing, never changes the route or the exit status,
prints four lines and writes the full report to `<ir-dir>/zx_verify/<stem>.json`
(keys in `docs/ir/01_FIELDS.md` [5]). Standalone, on the same files:

```bash
shelob-verify dj_indep_4 --ir-dir ./out
```

```
dj_indep_4: PASS
  zx:        PASS
  physical:  PASS
  flow:      focused PASS | nonfocused PASS
  coverage:  injections seen 0/0 of 0; dependencies timed 0/0 focused, 0/0 nonfocused
```

`zx` is the schedule's diagram against the circuit and the model; `physical`
judges each window's geometry; `flow` checks that every magic-state injection
comes after every outcome its angle depends on, under both Pauli-flow
variants. `--verbose` prints the full report, including the assumption
ledger: every verdict holds only on the branch where all measurement outcomes
are +1 (`A-SIGN`), and magic states are not modelled (`A-PHASE`).
`shelob-verify` exits 1 on `FAIL/flow`.

`shelob-verify-tqec` rebuilds the schedule as a tqec block graph and compares
tqec's ZX reading of it with the circuit. tqec 0.2.0 pins `numpy<2.3`, so
install the extra (`pip install -e '.[verify-tqec]'`) where that numpy already
holds; without tqec the command fails on import.

```bash
shelob-verify-tqec dj_indep_4 --ir-dir ./out
```


---

## 4. Benchmark sweeps

### Ablation sweep (leave-one-out / add-one-in)

Every registered optimization (a *knob*) has an ON and an OFF spelling; the
registry is `OPTIMIZATIONS` in `src/shelob/helpers/run_optimization_tests.py`.
Two modes:

- `--mode leave-one-out` (default): a `control` arm with every chosen knob ON,
  then one `testing_<name>` arm per knob with only that one OFF -- what each
  optimization buys on top of the others.
- `--mode add-one-in`: a `baseline` arm with every chosen knob OFF, then one
  `adding_<name>` arm per knob with only that one ON -- what each optimization
  buys on its own.

Default knobs (ON / OFF spelling): `split_phases_contact` (`--split-phases
contact` / `all`), `route_layering` (`--route_layering overlap` / `strict`),
`kinked_legs` (`--kinked-legs on` / `off`), `cut_lives`
(`--cut-lives on` / `off`), `split_stars` (`--split-stars on` / `off`),
`drop_idle_layers` (`--drop-idle-layers on` / `off`), `group_cross_legs`
(`--group-cross-legs on` / `off`), `track_pauli_phases`
(`--track-pauli-phases on` / `off`) and `remove_identity_spiders`
(`--remove-identity-spiders all` / `off`). Every ON spelling is the CLI
default, so the control is a plain `shelob` run. The one experimental
knob, `zx_teleport` (`--zx-simp teleport` / `weak`), joins only when named.
`--knob NAME` (repeatable) picks the set; `--knob all` takes every knob. The
chosen set defines the reference arm. A knob registered with `requires` flips
with the knob it needs. Concluding-merge planning is never off, Pauli-flow ordering is
always `focused` (it is a correctness requirement, not an optimization) and
route layering is never `relaxed`: an arm that would run with
`--concluding-merge-plan off`, `--pauli-flow off|nonfocused` or `--route_layering
relaxed` is refused, and so is an arm that combines `--op-order centre` with
`--cut-lives`, which fails at routing.

Before anything runs, every arm's flags go through the compiler's own parser
and validator. The sweep refuses an arm the compiler would reject, and an arm
whose effective settings equal the reference's (it would measure nothing).
Every arm runs with `--no-verify` and its own `--ir-dir`; the folder's
`sweep.json` records the mode, knobs and arm flags, and a resume with a
different design is refused. `--dry-run` prints each arm's exact command and
the settings it changes:

```bash
shelob-sweep benchmarks/mqt --timeout 60 --out-root ./sweeps --dry-run
```

```
leave-one-out over knobs split_phases_contact, route_layering, kinked_legs, cut_lives, split_stars, drop_idle_layers, group_cross_legs, track_pauli_phases, remove_identity_spiders
would write to .../sweeps/logs_60s_<date>_1

control:
  ... --no-verify --split-phases contact --route_layering overlap --kinked-legs on --cut-lives on --split-stars on ...

testing_kinked_legs:
  ... --no-verify --split-phases contact --route_layering overlap --kinked-legs off --cut-lives on --split-stars on ...
  # changes kinked_legs: 'on' -> 'off'
...
```

Several benchmark paths make ONE combined sweep: each arm compiles them in turn
into the same log, so the tables and charts cover every circuit together (for
example `benchmarks/mqt benchmarks/ising benchmarks/heisenberg`; the paper's
suites are the lists in `benchmarks/suites/`; a
circuit two paths both hold, byte-identical, counts once). Sweep folders that
were run separately chart together the same way with `shelob-chart DIR1 DIR2 ...
--save OUT`.

```bash
# three benchmark folders as one sweep, one set of charts
shelob-sweep benchmarks/mqt benchmarks/ising benchmarks/heisenberg --timeout 600 --out-root ./sweeps

# smoke: one circuit, every arm, charts at the end
shelob-sweep docs/examples/dj_indep_4.qasm --timeout 60 --out-root ./sweeps

# two arms only (the charts need the reference arm)
shelob-sweep benchmarks/mqt --timeout 480 --out-root ./sweeps --only control --only kinked_legs

# each optimization on its own, every knob
shelob-sweep benchmarks/mqt --timeout 480 --out-root ./sweeps --mode add-one-in --knob all

# the whole corpus; --jobs N runs N arms at once
shelob-sweep benchmarks/mqt --timeout 480 --out-root ./sweeps

# chart a sweep folder again
shelob-chart ./sweeps/logs_480s_<date>_1

# chart separately run sweep folders (same arms) as one
shelob-chart ./a/logs_600s_<date>_1 ./b/logs_600s_<date>_1 --save ./sweeps/combined_charts
```

Not registered: `--placement` (use the placement sweep below), `--pauli-flow`
(always `focused`), `--zx-simp` (its comparison value `full` is refused with
flow ordering on) and the
numeric parameters (`--concluding-max-wait`, `--max-timesteps`, `--fuse-cap`).
Circuits that fail in any arm drop out of the routed-in-every-arm comparison,
so read the failed counts as well.

Runtime scales with the corpus and the timeout. Resume an interrupted sweep
with `--log-dir <folder> --skip-logged` (per circuit) or `--skip-existing`
(per arm), with the same `--mode` and `--knob` options. A nonzero exit is normal when any circuit timed out; failures are in
each arm's `<arm>_failed.log`. `--keep-artifacts` keeps each arm's `ir/<arm>/`
tree, which is otherwise deleted once the arm's log is complete.

Reading the results:

- Metrics per routed circuit: `timesteps`, `spacetime_volume` (rows times
  columns of the smallest rectangle covering every patch and corridor cell
  used over the run, times the number of time slices, timestep 0 included),
  `total_active_indexes` (patches plus in-use cells, summed over timesteps)
  and `throughput` (gates per timestep).
- For each metric the sweep prints, per optimization, the percent worse
  without it than with it (leave-one-out: arm vs control; add-one-in:
  baseline vs arm), so positive is what the optimization buys in both modes:
  sum-weighted (corpus totals ratioed) and as a geometric mean
  of per-circuit ratios. `shelob-chart` draws the geometric mean and each
  arm's per-circuit ratio spread (six PNGs under `<folder>/charts/`).
- Only circuits that routed **in every arm** are compared; the count is
  printed.
- Every log opens with a `# <time> RUN flags=... input=... code=<hash>` header
  and every data line carries its flags. `shelob-chart` refuses arms whose
  code fingerprints differ (`--allow-code-mismatch` overrides).

### Placement sweep

One run per `--placement` value, ratioed against a baseline placement
(`--baseline`, default `qubit_positions`), each with the control's flags:

```bash
shelob-placement-sweep benchmarks/mqt --timeout 480 --out-root ./sweeps --dry-run
shelob-placement-sweep docs/examples/dj_indep_4.qasm --timeout 60 --out-root ./sweeps --only qubit_positions --only compact
```

`--chart-only <folder>` charts an existing placement sweep.

### Comparing any two logs

```bash
shelob compare_logs --folder ./sweeps/logs_60s_<date>_1
```

charts every pair of `*.log` files in the folder (per-circuit values and a
win/tie tally; `--metric` picks the metric, default `spacetime_volume`) into
`<folder>/charts/`.
