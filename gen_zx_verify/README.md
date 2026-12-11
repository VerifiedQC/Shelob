# gen_zx_verify — does a schedule's order respect the Pauli flow of its own ZX diagram?

A lattice-surgery schedule applies each non-Clifford rotation by injecting a
magic state. Whether that rotation's sign must be corrected depends on earlier
measurement outcomes, so the injection has to come after them. `gen_zx_verify`
checks this for a compiled schedule: it reads the schedule
file, rebuilds the ZX diagram the schedule implements with a date (timestep)
on every spider, computes the diagram's Pauli flow, and reports whether every
injection comes no earlier than the outcomes it depends on.  It is independent
of the Shelob compiler: nothing here imports Shelob or any router.

## Quick start

Install the three dependencies (or reuse the environment of the compiler in the repository root, which
already has them):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pyzx==0.10.5
source .venv/bin/activate
python3 tests/selftest.py        # built-in tests; the last line is "0 failure(s)"
```

Then check a schedule, for example `half_adder_indep_7` (23 magic-state
injections), compiled from the repository root as in `../REPLICATE_SHELOB.md`:

```bash
# in the repository root
shelob benchmarks/mqt/half_adder_indep_7.qasm --ir-dir out/half_adder_indep_7

# in this folder
python3 verify.py ../out/half_adder_indep_7/spiders_schedule/half_adder_indep_7.json \
    --shelob --exact
```

The first word of the report is the verdict, here `RESPECTS`: every injection
comes after the outcomes it depends on.

| verdict | meaning | exit code |
|---|---|---|
| `RESPECTS`, `RESPECTS-same-slot` | every injection comes no earlier than the outcomes it depends on | 0 |
| `NO-INJECTIONS`, `VACUOUS` | nothing to order (for example `dj_indep_4`, which has no non-Clifford rotation) | 0 |
| `VIOLATES-X`, `VIOLATES-Z-only` | an injection comes before an outcome it depends on | 1 |
| `INCONCLUSIVE`, `REFUSED`, `RESPECTS-dated-only` | no verdict; not a pass | 2 |

`REPLICATE_VALIDATION.md` is the step-by-step recipe for the paper's check.
Everything below this point is reference: the commands, the method and what
the translator reads.

## All commands

```
python3 verify.py <dated_zx.json>
python3 verify.py <schedule file> --shelob   [--dump out.json]
python3 verify.py ... --nonfocused | --both      --json      --save-png [--out-dir out]
python3 verify.py ... --exact                    # does ANY Pauli flow fit these dates?
python3 tests/selftest.py                        # hermetic controls
python3 controls.py tensor <schedule> --shelob --ref <zx_model.json | circuit.qasm>
python3 controls.py engine <schedule> --shelob
```

Python 3.11 or newer with pyzx 0.10.x (0.10.5 for the paper's results), numpy
and matplotlib.  Nothing here imports the Shelob package or any router.

## The question, and the one input

Every non-output spider of a ZX diagram is, in the measurement picture, a qubit
measured with a random outcome.  A **Pauli flow** is the standard witness that
every outcome can be corrected: measuring `v` applies X on its correction set
`g(v)` and Z on the odd neighbourhood `Odd(g(v))`.  On a spider with a
**non-Clifford** angle an X flips the sign of the angle and a Z shifts it by π,
so the angle actually applied depends on `v`'s outcome.  The schedule must
therefore produce `v`'s outcome **no later than the slot** it applies that
rotation in.

**Same-slot rule.**
A dependency splits into three cases by `margin` (rotation slot minus the slot
its controlling bit is measured in):

* **on time** (`margin >= 1`): satisfied under every rule.
* **same slot** (`margin == 0`): the rotation is injected in the slot its bit is
  measured in.  A magic-state injection already needs a classically controlled
  fix-up (S, or a repeat-until-success rotation) about half the time, decided
  after the slot from its own outcome `s`; the controlling bit `m` is XORed into
  that decision (`fix-up iff s ⊕ m`) at no extra slot.  **Passes by default**,
  as `RESPECTS-same-slot`; `--strict-slot` (`same_slot_ok=False`) counts it as a
  violation.
* **early** (`margin < 0`): the rotation is injected in a slot *before* the one
  its controlling bit is measured in.  Nothing can account for this; it fails
  under both rules.

Every result carries **both** verdicts — `verdict` (the rule it was run under)
plus `verdict_strict` and `verdict_same_slot_ok` — and the `same_slot` /
`same_slot_x` counts.  The
`violations` list keeps every `margin <= 0` example (each with `same_slot`);
`Result.broken` is the subset that counts under the run's rule.

This is the rule Shelob's own checker (`postprocess/flow_order.py`) applies, with
one difference: Shelob's schedule says which bit each injection's fix-up reads
(`fixup_reads` on its phase record, `translation/fixup_reads.py`), and its
checker passes a same-step dependency (`PASS/same-step`) only when that record
names the bit.  This checker does not read that record, so here the
same-slot pass is granted on the protocol argument above.
`margin < 0` ↔ Shelob's `early`, `margin == 0` ↔ Shelob's `same-step`.

The verifier reads exactly one thing, a **dated ZX diagram** (`dated_zx.py`,
JSON schema 1): spiders with colour and phase, plain/Hadamard edges, inputs and
outputs, a **date** per spider (the slot its outcome exists after) and an
**injection** slot per non-Clifford spider.  Everything specific to a
schedule format lives in `translators/`.

## What it does (`flow_check.py`)

1. **prepare** — tier 1 recolour (H-boxes folded, X spiders made Z; ids kept)
   and, *only if the result is graph-like*, ask for a flow; otherwise tier 2:
   fuse every plain Z–Z edge into graph-like form with a survivor map, refuse if
   two injections would fuse or a non-H-box spider is lost.  Never a quiet
   subset.  **gflow reads adjacency only** — on a diagram with a plain edge
   between two spiders it would return the flow of a different diagram — so a
   tier-1 flow is accepted only when no such edge remains.
2. **extract** — `flow/fast_gflow.py`, Shelob's own engine (a verbatim copy
   of `src/shelob/flow/fast_gflow.py`, the implementation Shelob's router
   and checker both use; bit-identical to pyzx's gflow, one elimination per
   layer).  Focused Pauli flow by default, `--nonfocused` / `--both` available.
   `tests/selftest.py` fails if the copy drifts from Shelob's file.
3. **relation** — Shelob's: for every measured `v` with a correction set,
   `v → u` for every non-Clifford `u` in `g(v) ∪ Odd(g(v))`, `u ≠ v`.  The
   source may be Clifford; a phase-free degree-2 spider **of the diagram as
   drawn** is a wire with no outcome and is skipped as a producer.  A fused
   group is skipped only when every spider in it was drawn as such a wire:
   operations that cancel (two CNOTs in a row on one pair) also fuse to a
   phase-free degree-2 spider, and their outcomes still flip later rotations.
   Direct, never transitive.
4. **date** — a producer's outcome exists after the **last** dated member of
   its fused group; a consumer is dated at its **own** injection.  Satisfied
   iff strictly later, or in the same slot unless `--strict-slot`.
5. **verdict** — `VIOLATES-X` (a sign flip fixed before its bit existed; the
   one that binds), `VIOLATES-Z-only` (π shifts the frame absorbs), `RESPECTS`,
   `RESPECTS-same-slot` (satisfied, some only in the bit's own slot),
   `RESPECTS-dated-only` (some producer or consumer undated: reported, never
   passed), `VACUOUS`, `NO-INJECTIONS`, `INCONCLUSIVE` (no flow, over
   `--max-vertices`, or refused).  Exit 0 / 1 / 2.

**`--exact` — is there ANY Pauli flow that fits? (`order_flow.py`)**  The verdict
above is about the one flow the engine extracts.  `--exact` asks the stronger
question directly: with the order fixed to the schedule's dates, does *any*
choice of correction sets satisfy the Pauli-flow conditions?  With the order
fixed the conditions are one GF(2) linear system per measured spider, so the
answer is exact for the prepared diagram, no search:

* `FLOW-EXISTS` — some Pauli flow fits these dates: the order is implementable.
* `NO-FLOW` — no valid Pauli flow exists for this order at all (the report
  lists the measured spiders with no admissible correction set).
* `NOT-ANSWERED` — a measured spider or a rotation carries no date.

Dates are read as in step 4 (a group's last dated member; a rotation's own
injection; a group of drawn wires has no outcome and may never be flipped), the
conditions are the standard ones (Clifford spiders are constrained by the order
like any other), and both rules are reported (`exact_strict`,
`exact_same_slot_ok`).  It is printed beside the verdict and changes neither
the verdict nor the exit code.  A `VIOLATES-Z-only` diagram typically reads
`FLOW-EXISTS`: a π shift alone does not make an order impossible.

It judges **order only**.  Whether the diagram computes the right circuit is a
different claim; `controls.py tensor` answers it for small circuits by
contracting the dated diagram with every outcome at +1 and comparing with a
reference up to a scalar.

## The translator — checked, not assumed

`translators/shelob/` turns the compiler's schedule file into the dated
diagram.  A translator is a format reader and nothing more: it gets from a
schedule file to a ZX diagram, and the check itself never looks at where the
schedule came from.  `controls.py tensor` contracts the dated diagram (every
outcome at +1) and compares it with a reference up to a scalar; the translator
counts as faithful only where that passes.

| folder | reads | reference for the tensor control | how the schedule is read |
|---|---|---|---|
| `shelob/` | the raw `spiders_schedule/<stem>.json`, converted in memory by a copy of Shelob's `shelob to_standard` code (`translators/shelob/to_standard/`), or a standard schedule `spiders_standard_schedule/<stem>.json` (schema 8 or 9) | the ZX model saved beside the IR, or the circuit | Every record names its ZX vertex, so the diagram is built spider by spider from the records and the patch lives.  A concluding merge lands on its hub's date.  A line's `hadamard_frame` Hadamard sits on the edge into its output only, never on the readout of an earlier life (`--cut-lives`). |

The module's docstring states what the format records, what it does not, and
every refusal.  `translators/__init__.py` says how to add a reader for another
schedule format.

## Files

| file | role |
|---|---|
| `verify.py` | CLI |
| `dated_zx.py` | the input contract, JSON load/save |
| `flow_check.py` | prepare tiers, relation, dating, verdict |
| `order_flow.py` | `--exact`: does any Pauli flow fit the dates (one linear system per measured spider) |
| `flow/` | the vendored engine + `UPSTREAM_SHA256` |
| `translators/shelob/to_standard/` | vendored copy of Shelob's raw → standard schedule translation (`shelob_src/`, 17 modules, standard library only), `sync_from_shelob.py` to refresh it, `UPSTREAM_SHA256` |
| `translators/shelob/` | the reader for Shelob's schedule files (`translate_dated(path)`) |
| `model.py` | shared vocabulary of the translators: `Refusal` and `CONJUGATE` |
| `draw.py` | `--save-png`: `out/original/<stem>.png` (the diagram as read out of the schedule) always, `out/failed/<stem>.png` (the same picture, written again under `failed/`) when the check fails |
| `tests/selftest.py` | hermetic controls (engine, dates, refusals, wires, the exact question, and toy Shelob schedules) |
| `controls.py` | tensor equivalence against a reference; vendored engine vs pyzx |
