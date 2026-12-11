# Replicating the flow-order validation

`gen_zx_verify` answers one question about a compiled schedule: does the order
it applies its magic-state rotations in respect the Pauli flow of its own ZX
diagram?  This file is the recipe for re-running that check; `README.md`
explains the method, the verdicts and what the translator reads.

## 1. Requirements

Python 3.11 or newer with `pyzx` 0.10.x (0.10.5 for the paper's results),
`numpy` and `matplotlib` (only for `--save-png`).  The environment of
the repository root (`../README.md`, Quickstart) already has them; on its own:

```bash
cd gen_zx_verify
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pyzx==0.10.5
source .venv/bin/activate
python3 verify.py --list-translators
```

Nothing here imports Shelob or any other compiler: every command is run from
this folder and reads schedule files.  In the commands below, `..` is
the repository root, where the compiler is installed.

## 2. Self-test (no outside files)

```bash
python3 tests/selftest.py
```

Hermetic controls for the flow engine, the dating rules, the refusals and toy
Shelob schedules.  It must end with:

```
0 failure(s)
```

The test also fails if `flow/fast_gflow.py` differs from the copy whose hash is
in `flow/UPSTREAM_SHA256` (the engine is a verbatim copy of Shelob's), or if the
copied `to_standard` modules were edited.  Inside the Shelob repository it also
compares both copies with Shelob's own files under `../src/shelob` (elsewhere that
comparison is skipped and says so).  After changing those modules
in Shelob, refresh the copy:

```bash
python3 translators/shelob/to_standard/sync_from_shelob.py ../src/shelob
```

## 3. Check a Shelob schedule

Pass the raw schedule the compile writes (`spiders_schedule/<stem>.json`).  The
translator reads Shelob's *standard* schedule, and builds it from the raw one in
memory with a copy of the compiler's own `shelob to_standard` code
(`translators/shelob/to_standard/`), so there is no export step.  A standard
schedule file (`spiders_standard_schedule/<stem>.json`, schema 8 or 9) is
accepted as well and gives the same verdict.

```bash
# in the repository root
shelob benchmarks/mqt/half_adder_indep_7.qasm --ir-dir out/half_adder_indep_7

# in this folder
python3 verify.py ../out/half_adder_indep_7/spiders_schedule/half_adder_indep_7.json \
    --shelob --exact
```

```
RESPECTS         half_adder_indep_7    135 vertices, 23 non-Clifford, 250 dependencies dated
  engine vendored shelob fast_gflow (sha256 72ea5cb92f7c); pyzx 0.10.5; focused Pauli flow; tier fuse, 48 fused
  every dependency satisfied; 507 further dependencies land on Clifford spiders and are absorbed by the frame
  rule: same slot passes; 0 dependencies in their bit's own slot (0 sign flips); under the strict rule: RESPECTS
  exact (any Pauli flow, not only the one extracted): a Pauli flow that fits these dates EXISTS; under the strict rule: FLOW-EXISTS
  ...
```

Exit code 0 = respects (`RESPECTS`, `RESPECTS-same-slot`, `VACUOUS`,
`NO-INJECTIONS`), 1 = violates (`VIOLATES-X`, `VIOLATES-Z-only`), 2 = no verdict
(`REFUSED`, `INCONCLUSIVE`, `RESPECTS-dated-only`; an input that cannot be read,
a truncated schedule included, is `REFUSED`).

Options that change what is asked:

| option | effect |
|---|---|
| (none) | the focused Pauli flow; a rotation in the same slot as its controlling bit passes as `RESPECTS-same-slot` |
| `--strict-slot` | a same-slot rotation counts as a violation (every report prints both rules' verdicts either way) |
| `--nonfocused`, `--both` | the non-focused flow, or both |
| `--exact` | also asks whether *any* Pauli flow fits the schedule's dates (`FLOW-EXISTS` / `NO-FLOW`); never changes the verdict or the exit code |
| `--max-vertices N` | the size cap above which the answer is `INCONCLUSIVE` |
| `--json`, `--dump FILE`, `--save-png` | machine-readable result; the dated diagram itself; pictures under `out/` |

### A whole suite

Compile the suite as in `../REPLICATE_SHELOB.md` (section 5), then:

```bash
for f in ../out/arbitrary/*/spiders_schedule/*.json; do
    python3 verify.py "$f" --shelob --json \
        | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['stem'], r['verdict'])"
done
```

Checked with Shelob's defaults on the 45 smallest circuits of the
arbitrary-angle suite: 22 `RESPECTS`, 23 `RESPECTS-same-slot`, no violation and
none without a verdict.

A diagram above 1000 vertices is not judged by default and reads `INCONCLUSIVE`
(for example `ae_indep_20`, 1118 vertices); pass `--max-vertices N` to judge it
(`--max-vertices 20000` gives `RESPECTS-same-slot` there).  The flow solve grows
quickly with size, so raise the cap deliberately.

## 4. Check that the translator drew the right diagram

The verdict is about order only.  That the dated diagram is the one the
schedule computes is a separate control, by tensor contraction against the ZX
model Shelob saved beside the IR.  Small circuits only: the contraction's
memory grows exponentially with the open legs (inputs plus outputs).  It is
refused above 14, and a circuit close to that can still need more memory than
a laptop has, so use a circuit of about 5 qubits or fewer, such as the worked
example:

```bash
# in the repository root
shelob docs/examples/dj_indep_4.qasm --ir-dir out/dj_indep_4

# in this folder, with <ir-dir> = ../out/dj_indep_4
python3 controls.py tensor <ir-dir>/spiders_schedule/dj_indep_4.json \
    --shelob --ref <ir-dir>/zx_model/dj_indep_4.json
```

```
EQUIVALENT  dj_indep_4  via shelob: 23 vertices vs reference 30; max |diff| 6.21e-17 after normalising
```

`python3 controls.py engine <schedule> --shelob` re-runs the flow
extraction with pyzx's own gflow and demands the same flow, bit for bit.

## 5. Reading a result

- `VIOLATES-X` is the binding failure: a rotation's sign was fixed before the
  outcome that sets it existed.  `VIOLATES-Z-only` are pi shifts the Pauli frame
  absorbs.
- `RESPECTS-same-slot` means some rotation is injected in the slot its
  controlling bit is measured in; the injection's own fix-up reads that bit.
  `--strict-slot` shows how the schedule fares if that is not allowed.
- A verdict without `--exact` is about the one flow the engine extracts;
  `NO-FLOW` under `--exact` means no valid Pauli flow fits the order at all.
- `INCONCLUSIVE` and `REFUSED` are not passes.
- Every verdict above is about the focused Pauli flow, the one Shelob orders
  its schedules against.  `--nonfocused` and `--both` ask about the other
  flow, which Shelob does not order against: there a Shelob schedule can read
  `VIOLATES-Z-only` (exit 1), as `half_adder_indep_7` does, while `--exact`
  still reports that a flow fits.
