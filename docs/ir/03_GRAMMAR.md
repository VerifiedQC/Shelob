# 03 -- Grammar map

The operation strings are the only free-form text in the files. Three dialects
exist and they are **not** interchangeable.

---

## Dialect A -- IR operation strings

`layers[i].operations[j]`. Legs name **lines** (`q0`, `s3`, `a12`).
Writer `shelob_zx/layered.py` (`_build_layers`); reader
`routing/depth_schedule.py`.

```ebnf
operation   = joint | phase | noop | reset ;

joint       = op_name ": joint_meas[" leg { ", " leg } "]" ;
phase       = op_name ": meas[" leg ", " angle "]" ;
noop        = op_name ": no_op[" line "]" ;
reset       = op_name ": reset[" line " -> " line "]" ;

leg         = "meas_" basis "[" line "]" ;
angle       = "meas_" basis "[" fraction "]"      (* gadget form *)
            | fraction ;                          (* leaf form   *)

op_name     = non_whitespace ;
line        = /[a-z][0-9]+/ ;                     (* q0, a3, s7, t2, o1 *)
basis       = "X" | "Z" ;
fraction    = /[0-9]+(\/[0-9]+)?/ ;               (* str(Fraction), units of pi: 7/4 = 7pi/4 *)
```

Within a layer the operations are ordered joint, no-op, reset, phase, then by
name.

### The hub rule

In a `joint_meas`, **the first leg is the hub**. Every seam derivation depends
on it: `seams.hub_basis(op)` is the first leg's basis.

### The two phase forms

```
phase_105: meas[meas_Z[q2], 1/4]              leaf   -- pi/4 about Z on q2
phase_27:  meas[meas_X[s1], meas_Z[7/4]]      gadget -- spine s1, angle 7pi/4 carried in Z
```

The **leaf** form is a phase on its own wire. The **gadget** form measures a
phase gadget's spine; the angle carries the absorbed tip's colour, and
`gadgets[phase_27]` gives `{tip_vertex, angle_basis, spine_vertex}`.

### What the reader refuses

- Duplicate operation names.
- An `operation_legs` entry no operation string uses.
- A leg whose `(basis, line)` in the string differs from its `operation_legs`
  record. The record is authoritative.
- An operation naming an unknown line.
- Chip tracks that are not contiguous `0..N`, data lines that are not the
  first dense block of tracks, two data lines on one track.
- A gadget-form phase with no `gadgets` entry, or a `gadgets` entry naming no
  gadget-form phase.
- A line or block marked `floating` (a retired feature).

---

## Dialect B -- raw schedule `raw` strings

`timesteps[k].operations[j].raw`. Same shapes, but legs name **chip qubits**
(`q4`); no-ops and resets still name lines; a phase is always written in the
leaf form (a gadget's tip colour is the record's `angle_basis`).

```
spider_5: joint_meas[meas_Z[q0], meas_X[q1], meas_X[q2], meas_X[q3]]
spider_5_c1: concluding_merge[meas_X[q1]]
phase_105: meas[meas_Z[q2], 1/4]
noop_19: no_op[q1]
reset_a3_to_a7: reset[a3 -> a7]
```

Leg tokens are parsed by `translation/joint_meas_parse.py::MEAS_TOKEN_RE`:

```
meas_([XZ])\[\s*(?:q\[?(-?\d+)\]?(?:_[a-z]+)?|([a-z]+))\s*\]
```

and phase strings by `PHASE_RAW_RE` (`^\S+: meas\[meas_([XZ])\[q(\d+)\], ([^\],]+)\]$`).
The hub rule holds here too.

---

## Dialect C -- standard schedule measurement lines

Two renderings of the same groups, both lists of strings per timestep.

### `meas`

```
"1: meas[a5,q0,q1,a8,a13,q2,q3,a16,a17,a18,a19]"
 ^       ^^ patches (q<n>) and ancilla SITE ids (a<n>)
 measurement id: one per record, assigned in commit order from 1
```

`q<n>` are chip qubits; `a<n>` are ancilla site ids from timestep 0's
`ancillas` table (two row-major blocks: non-patch cells first, then patch home
cells). Participants are the record's commit-time `region` unioned with the
end-of-timestep snapshot (which contributes kept cells).

### `meas_infer_xz`

```
"1: [meas_Z[a5,q0], meas_X[a5,a8,a13,a16], meas_Z[a13,q2], ...]"
"3: meas_X[q2,a17]"
```

The same participants split into X / Z groups by geometric adjacency (north-
south = X, east-west = Z). A site may appear in groups of both types. This
inference cannot see walls and reads a pass-by corridor as a merge; use
`merges` / `concluding_merges` for seams.

`no_op` and `reset` records produce no measurement line.

---

## Quick parse snippets

Layer of an operation, given its name (IR written with `--ir-dir out`):

```python
import json
ir = json.load(open("out/tof_3.json"))
layer_of = {op.split(":")[0]: L["layer"] for L in ir["layers"] for op in L["operations"]}
```

Hub basis and legs of a raw record:

```python
from shelob.translation.seams import hub_basis
from shelob.translation.joint_meas_parse import legs_from_raw
hub_basis(op)              # "X" or "Z"
legs_from_raw(op["raw"])   # [(qubit, basis), ...], hub first
```

Every mechanism in a routed file:

```python
import json, collections
d = json.load(open("out/spiders_schedule/tof_3.json"))
collections.Counter(
    m for t in d["timesteps"] for op in t["operations"]
      for _q, m in op.get("mechanisms", ())
)
```
