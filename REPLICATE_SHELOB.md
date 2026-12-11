# Replicating the Shelob results

How to regenerate the per-circuit Shelob numbers of the paper's tables
(timesteps, spacetime volume, wall clock) and the ablation.

## In short

```bash
# install (Python >= 3.11; pyzx 0.10.5 is the version the paper used)
python3 -m venv .venv && .venv/bin/pip install -e . && .venv/bin/pip install pyzx==0.10.5
source .venv/bin/activate

# compile one circuit with the paper's configuration (the default)
shelob benchmarks/mqt/half_adder_indep_7.qasm --no-verify --timeout 1200 \
    --ir-dir out/half_adder_indep_7 --log out/half_adder_indep_7/run.log

# the numbers to compare with the paper's row for half_adder_7
tail -n 1 out/half_adder_indep_7/run.log
```

The log's `spacetime_volume` is the paper's volume (2009 here) and its
`timesteps` + 1 is the paper's time steps (40 + 1 = 41).  For a whole suite,
loop over a list in `benchmarks/suites/` (section 5).  The numbers to compare
with are the Shelob columns of the per-circuit tables in the paper's appendix.

The sections below are the details.  For compiling your own circuit, the
verification commands and the sweep tooling in general, see
`docs/REPRODUCING.md`; for every output key, `docs/ir/`.

## 1. Install

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

Python >= 3.11.  **Use pyzx 0.10.5**: the reduction is pyzx's, and a different
pyzx can give a different diagram and therefore a different schedule.

```bash
.venv/bin/pip install pyzx==0.10.5
source .venv/bin/activate
```

Every command below is run from the repository root with that environment
active (or as `.venv/bin/shelob ...`).

The paper's runs used Python 3.11 and pyzx 0.10.5 on Linux cluster nodes (128 cores,
512 GB).  The compile is deterministic: the same
schedules were reproduced on macOS (Python 3.11.7, pyzx 0.10.5, numpy 2.4.6),
see the end of section 5.

## 2. The paper configuration is the default

A plain `shelob <circuit>` run is the paper's configuration.  Nothing has to be
switched on:

| setting | default |
|---|---|
| `--zx-simp` | `teleport` |
| `--pauli-flow` | `focused` |
| `--split-phases` | `contact` |
| `--route_layering` | `overlap` |
| `--concluding-merge-plan` | `on` |
| `--drop-idle-layers` | `on` |
| `--group-cross-legs` | `on` |
| `--track-pauli-phases` | `on` |
| `--remove-identity-spiders` | `all` |
| `--kinked-legs` (one-step kinked legs) | `on` |
| `--split-stars` (one region per leg) | `on` |
| `--cut-lives` (layer merging) | `on` |

The last three take `off` (for example `--kinked-legs off`) for an ablation
arm.  A run's log records only the flags that differ from these defaults, so a
bare run logs `flags=(none)` and the runs below log `flags=--no-verify`.

## 3. The two suites

| suite | circuits | list |
|---|---|---|
| arbitrary angle | 91: 86 from `benchmarks/mqt`, 2 from `benchmarks/ising`, 3 from `benchmarks/heisenberg` | `benchmarks/suites/arbitrary_angle_91.txt` |
| Clifford+T | 65: the circuits of `benchmarks/mqt_clifford_t_e4` with fewer than 30,000 T gates (that folder holds the same 86 circuits of `benchmarks/mqt`, rotations synthesised at error 1e-4; see its `manifest.json`) | `benchmarks/suites/clifford_t_e4_65.txt` |

Each list holds one path per line, relative to the repository root.

## 4. Run one circuit

```bash
shelob benchmarks/mqt/half_adder_indep_7.qasm --no-verify --timeout 1200 \
    --ir-dir out/half_adder_indep_7 --log out/half_adder_indep_7/run.log
```

`--no-verify` skips the compile-time ZX normal-form check, as the paper's timing
runs did; it does not change the schedule.  `--timeout 1200` is the
paper's budget, in seconds, for the whole compile.  `out/half_adder_indep_7/`
receives the layered IR (`half_adder_indep_7.json`), the saved ZX model
(`zx_model/`) and the raw schedule (`spiders_schedule/`).  The log holds a
header and one result line:

```
# <time>  RUN  flags=--no-verify  input=.../half_adder_indep_7.qasm  code=<hash>
<time>  half_adder_indep_7.qasm  timesteps=40  total_active_indexes=680  spacetime_volume=2009  throughput=0.425  flags=--no-verify
```

The table's volume is `spacetime_volume` and its time steps are `timesteps` + 1,
counting the initial timestep as the volume does (2009 and 41 here).  Wall clock is the result line's time
minus the header's time.

## 5. Run a suite

One circuit at a time, each with its own `--ir-dir` (outputs are named by stem):

```bash
while read -r qasm; do
    stem=$(basename "$qasm" .qasm)
    shelob "$qasm" --no-verify --timeout 1200 \
        --ir-dir "out/arbitrary/$stem" --log "out/arbitrary/$stem/run.log"
done < benchmarks/suites/arbitrary_angle_91.txt
```

Use `benchmarks/suites/clifford_t_e4_65.txt` and another output folder for the
Clifford+T suite.  A circuit that exceeds the budget or fails to route writes
its reason to `run_failed.log` beside `run.log` and the loop continues.

**How long it takes.**  Run one after another, the paper's Shelob wall clocks
add up to about 1.2 hours for the arbitrary-angle
suite and 2.4 hours for the Clifford+T suite, plus the 1200 s budget of the one
Clifford+T circuit that timed out (`rg_qft_multiplier_indep_16`); two
arbitrary-angle circuits (`qwalk_indep_8`, `qwalk_indep_10`) stop with a routing
error, as in the paper (`err`).  Small circuits take seconds on a laptop; the
largest take up to about 15 minutes.  To spot-check quickly, run only the first lines of a
list, for example `head -n 20 benchmarks/suites/arbitrary_angle_91.txt | while ...`.

Collect the numbers:

```bash
grep -h -v '^#' out/arbitrary/*/run.log
```

Compare a run's `timesteps` + 1 and `spacetime_volume` with the Shelob columns
of the per-circuit tables in the paper's appendix (the circuit names there drop
`_indep`).  In those tables `t/o` means no result within 1200 s and `err` a
routing error.

Notes on the tables:

- A circuit counts as routed when it finished within 1200 s.
- On the Clifford+T suite the largest circuits need more timesteps than the
  router's default ceiling of 10000.  The paper re-ran those with
  `--max-timesteps 200000` (still within 1200 s); add that flag for any circuit
  that stops with `routing exceeded max_timesteps`.
- Wall clock depends on the machine; timesteps and volume do not.

### What was checked against the tables

With the defaults of section 2 and no other flag than `--no-verify`, the 45
smallest circuits of the arbitrary-angle suite and the 12 smallest of the
Clifford+T suite give exactly the tables' timesteps and volume (57 of 57), and
on the 12 that were also compared byte for byte the schedule files equal those
of a run that names `--kinked-legs --split-stars --cut-lives` explicitly, the
spelling the paper's runs used.  Following this guide from a fresh install, the
first 27 circuits of the arbitrary-angle list (up to `grover_indep_8`) also gave
the tables' numbers.  The remaining larger circuits were not re-run for this
check.

## 6. Verify a compile

```bash
shelob-verify half_adder_indep_7 --ir-dir out/half_adder_indep_7
```

```
half_adder_indep_7: PASS
  zx:        PASS   [model: INCONCLUSIVE/unsupported]
  physical:  PASS
  flow:      focused PASS | nonfocused FAIL/flow (3 violations: 3 early, 0 same-step unrecorded, 0 same-step recorded)
  coverage:  injections seen 23/23 of 23; dependencies timed 197/197 focused, 117/117 nonfocused
```

The schedule is ordered against the focused Pauli flow (the default), so the
`focused` verdict is the one that counts; the non-focused flow is reported for
comparison.  `zx: PASS` is the schedule's diagram against the circuit; the
bracket is the second comparison, against the saved model, which the verifier
could not make for this schedule and reports as such.  `shelob-verify` rebuilds a ZX diagram from the routed schedule and compares it
with the circuit and the saved model, and checks that every magic-state
injection comes after the outcomes its angle depends on.  `shelob-verify-tqec`
(extra `verify-tqec`) judges the same schedule through tqec.  Section 3 of
`docs/REPRODUCING.md` says what each check proves and assumes.  The
independent flow-order check is `gen_zx_verify`
(`gen_zx_verify/REPLICATE_VALIDATION.md`).

## 7. The ablation

The paper's ablation switches three optimizations off, one at a time, against
the default configuration, on the 86 `benchmarks/mqt` circuits of the
arbitrary-angle suite
with a 600 s budget:

```bash
shelob-sweep $(grep '^benchmarks/mqt/' benchmarks/suites/arbitrary_angle_91.txt) \
    --timeout 600 --out-root ./sweeps \
    --knob kinked_legs --knob split_stars --knob cut_lives
```

This runs a `control` arm (the defaults) and three `testing_<name>` arms, each
with only that optimization off (`--kinked-legs off`, `--split-stars off`,
`--cut-lives off`; `--cut-lives` is the paper's layer merging), then prints and charts, per
optimization, how much worse each metric is without it.  Add `--dry-run` to
print every arm's exact command first.  Only circuits that routed in every arm
are compared.  Without the `--knob` options the sweep covers every registered
optimization.  `docs/REPRODUCING.md` section 4 documents the sweep in full.

The pyzx-reduction comparison is not a sweep arm (the sweep refuses to turn
flow ordering off); run it with the suite loop of section 5 and one extra
option per arm, each arm in its own output folder:

| arm | extra options |
|---|---|
| no reduction | `--zx-simp none` |
| full reduction | `--zx-simp full --pauli-flow off` |
| default reduction without flow ordering | `--pauli-flow off` |
