"""Translate OpenQASM 2 files into the Clifford+T gate set, into a NEW directory.

Reads ``.qasm`` files and writes translated copies of each one under ``--out``.
**The inputs are never touched** -- nothing is overwritten in place, and a file
that fails is reported and skipped rather than partially written.

Target gate set is ``CLIFFORD_T_BASIS`` -- ``{h, x, z, s, sdg, t, tdg, cx}``.
That is the smallest set Shelob can actually consume: it is a strict subset of
what pyzx's ``qasm_gate_table`` parses, and it matches what the existing corpus
already looks like (``tests/benchmarks/qft_16.qasm`` is h/t/s/cx only). Note that
``{t, tdg, cx}`` alone is NOT a possible target -- it cannot express a
Hadamard, or any basis change at all.

TRANSLATION ONLY -- every ``transpile`` call here runs at
``optimization_level=0``, so no gate cancellation, no resynthesis, no routing.
The circuit you get out is the circuit you put in, rewritten gate by gate.

The one unavoidable exception is a rotation with a continuous angle. There is no
exact Clifford+T sequence for ``rz(0.3)``; it can only be APPROXIMATED, which is
what ``SynthesizeRZRotations`` (Ross-Selinger / gridsynth, arXiv:1403.2975) does.
This is synthesis, not optimization, but it does mean the output is
epsilon-faithful rather than exactly equal. Only integer multiples of pi/4 are
exactly representable in Clifford+T (T *is* the pi/4 rotation); for those the
pass reduces mod pi/2, the remainder is zero, and gridsynth never runs.

The QFT family does NOT clear that bar: cp(pi/2^k) is inexact from pi/8 down
(``qft_indep_4`` grows from 34 to ~1100 gates). Dyadic is not Clifford+T-exact;
expect approximation to be the rule.

Every output file records in its header whether it is exact, and ``--exact``
refuses any file that would need approximation instead of writing it.

Run this in the same separate virtualenv as ``gen_mqt_bench`` (the ``bench``
extra; the compiler's own environment does not need qiskit)::

    .venv-bench/bin/python -m shelob.helpers.qasm_to_clifford_t ../../cleaned    # from src/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.transpiler.passes import SynthesizeRZRotations

#Stage 1 funnels EVERYTHING continuous into rz, because SynthesizeRZRotations
#only rewrites RZGate -- a surviving u3/p/ry/sx would sail straight through it
#and then fail stage 2. t/tdg stay in this basis so Toffoli decomposition lands
#on real T gates instead of rz(pi/4) round-trips gridsynth would have to redo.
CLIFFORD_T_PRE_BASIS = ["h", "x", "z", "s", "sdg", "t", "tdg", "cx", "rz"]
CLIFFORD_T_BASIS = ["h", "x", "z", "s", "sdg", "t", "tdg", "cx"]

#Structural instructions that are not gates. barrier/id are dropped by pyzx's
#parser anyway; the rest have no unitary and cannot be translated.
_NON_UNITARY = frozenset({"measure", "reset", "if_else", "switch_case", "delay"})

_QUARTER_TURN = math.pi / 4


class NonUnitaryCircuitError(ValueError):
    """A circuit still holds a measurement/reset after final ones were stripped."""


class InexactTranslationError(ValueError):
    """``--exact`` was requested but the circuit needs approximate synthesis."""


def count_inexact_rotations(circuit: QuantumCircuit) -> int:
    """How many ``rz`` angles are NOT integer multiples of pi/4.

    Run on the stage-1 circuit, i.e. after everything continuous has been
    funnelled into ``rz`` but before synthesis. A count of zero means the
    translation is exact and gridsynth contributes nothing.
    """
    inexact = 0
    for instruction in circuit.data:
        if instruction.operation.name != "rz":
            continue
        for param in instruction.operation.params:
            try:
                quarter_turns = float(param) / _QUARTER_TURN
            except (TypeError, ValueError):  # unbound Parameter -- cannot be exact
                inexact += 1
                continue
            if abs(quarter_turns - round(quarter_turns)) > 1e-9:
                inexact += 1
    return inexact


def translate_circuit(
    circuit: QuantumCircuit,
    *,
    synthesis_error: float,
    exact: bool,
    label: str,
) -> tuple[QuantumCircuit, int]:
    """Return ``(clifford_t_circuit, inexact_rotation_count)``.

    Raises rather than returning a circuit that is not fully in
    ``CLIFFORD_T_BASIS`` -- a half-translated file would fail later inside pyzx
    with a much less useful message.
    """
    circuit = circuit.remove_final_measurements(inplace=False)
    remaining = {i.operation.name for i in circuit.data} & _NON_UNITARY
    if remaining or circuit.num_clbits:
        raise NonUnitaryCircuitError(
            f"{label}: {sorted(remaining) or 'classical bits'} remain after stripping "
            f"final measurements -- this circuit has mid-circuit measurement or "
            f"classical feedback, so it has no unitary Clifford+T form. "
            f"Shelob would refuse it too (see assert_no_measured_classical_register)."
        )

    unrolled = transpile(circuit, basis_gates=CLIFFORD_T_PRE_BASIS, optimization_level=0)
    inexact = count_inexact_rotations(unrolled)
    if exact and inexact:
        raise InexactTranslationError(
            f"{label}: {inexact} rotation(s) are not integer multiples of pi/4, so an "
            f"exact Clifford+T translation does not exist. Drop --exact to approximate "
            f"them with Ross-Selinger at synthesis_error={synthesis_error}."
        )

    #approximation_degree, NOT synthesis_error. Measured on qiskit 2.5.1:
    #passing synthesis_error alone is SILENTLY IGNORED (identical output at
    #1e-2 / 1e-4 / 1e-10 -- the pass falls back to approximation_degree unless
    #cache_error is given too), and passing both panics inside rsgridsynth
    #0.2.0 at loose epsilon ("Invalid coefficients for inverse sqrt2
    #multiplication"). approximation_degree is monotone and does not panic.
    synthesized = SynthesizeRZRotations(approximation_degree=1.0 - synthesis_error)(unrolled)
    translated = transpile(synthesized, basis_gates=CLIFFORD_T_BASIS, optimization_level=0)

    leftover = {i.operation.name for i in translated.data} - set(CLIFFORD_T_BASIS) - {"barrier"}
    if leftover:
        raise ValueError(f"{label}: {sorted(leftover)} survived translation")
    return translated, inexact


def _header(source: Path, inexact: int, synthesis_error: float) -> str:
    """Provenance comment, so a translated file is never mistaken for an original."""
    lines = [
        f"// translated to Clifford+T by helpers.qasm_to_clifford_t",
        f"// source: {source.name}",
        f"// basis: {' '.join(CLIFFORD_T_BASIS)}",
    ]
    if inexact:
        lines.append(
            f"// APPROXIMATE: {inexact} rotation(s) synthesized via Ross-Selinger "
            f"at epsilon={synthesis_error}"
        )
    else:
        lines.append("// exact: every rotation was an integer multiple of pi/4")
    return "\n".join(lines) + "\n"


def translate_file(
    source: Path,
    out_dir: Path,
    *,
    synthesis_error: float,
    exact: bool,
) -> dict[str, object]:
    """Translate one file into ``out_dir``; returns its stats row."""
    #LEGACY_CUSTOM_INSTRUCTIONS is needed for the older benchmark files, which
    #use qelib1 gates (u0, rxx, ...) that strict OpenQASM 2 does not define.
    circuit = qasm2.load(
        source,
        include_path=(source.parent,),
        custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
    )
    translated, inexact = translate_circuit(
        circuit, synthesis_error=synthesis_error, exact=exact, label=source.name
    )
    destination = out_dir / source.name
    destination.write_text(
        _header(source, inexact, synthesis_error) + qasm2.dumps(translated),
        encoding="utf-8",
    )
    counts = translated.count_ops()
    return {
        "file": source.name,
        "qubits": translated.num_qubits,
        "gates_in": sum(circuit.count_ops().values()),
        "gates_out": sum(counts.values()),
        "cx": counts.get("cx", 0),
        "t_like": counts.get("t", 0) + counts.get("tdg", 0),
        "inexact_rotations": inexact,
        "exact": inexact == 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Translate OpenQASM 2 files to Clifford+T into a new directory. "
        "Translation only -- optimization_level=0 throughout; inputs are never modified."
    )
    ap.add_argument("input", type=Path, help="a .qasm file, or a directory of them")
    ap.add_argument(
        "--out",
        type=Path,
        help="output directory (default: <input>_clifford_t alongside the input). "
        "Must not be the input directory.",
    )
    ap.add_argument(
        "--synthesis-error",
        type=float,
        default=1e-4,
        help="Ross-Selinger epsilon for angles that are not multiples of pi/4 "
        "(default 1e-4; qiskit's own 1e-10 costs ~100 T gates per rotation)",
    )
    ap.add_argument(
        "--exact",
        action="store_true",
        help="refuse any circuit that would need approximate synthesis instead of writing it",
    )
    args = ap.parse_args(argv)

    if args.input.is_dir():
        sources = sorted(args.input.glob("*.qasm"))
        default_out = args.input.parent / f"{args.input.name}_clifford_t"
    elif args.input.is_file():
        sources = [args.input]
        default_out = args.input.parent / f"{args.input.stem}_clifford_t"
    else:
        ap.error(f"no such file or directory: {args.input}")

    out_dir = args.out or default_out
    if args.input.is_dir() and out_dir.resolve() == args.input.resolve():
        ap.error("--out is the input directory; that would overwrite the originals")
    if not sources:
        ap.error(f"no .qasm files in {args.input}")
    out_dir.mkdir(parents=True, exist_ok=True)

    translated: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for source in sources:
        try:
            stats = translate_file(
                source, out_dir, synthesis_error=args.synthesis_error, exact=args.exact
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # one bad file must not kill the batch
            # BaseException, not Exception: qiskit's gridsynth is Rust, and a
            # panic there surfaces as pyo3_runtime.PanicException, which does
            # NOT inherit from Exception (``wstate_indep_64`` triggers one).
            skipped.append({"file": source.name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"SKIP {source.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        translated.append(stats)
        flag = "" if stats["exact"] else f" [{stats['inexact_rotations']} approximated]"
        print(f"{source.name}: {stats['gates_in']} -> {stats['gates_out']} gates{flag}")

    (out_dir / "manifest.json").write_text(
        json.dumps({"translated": translated, "skipped": skipped}, indent=2) + "\n",
        encoding="utf-8",
    )
    inexact_files = sum(1 for s in translated if not s["exact"])
    print(
        f"\n{len(translated)} translated ({inexact_files} approximate), "
        f"{len(skipped)} skipped -> {out_dir}"
    )
    return 0 if translated else 1


if __name__ == "__main__":
    raise SystemExit(main())
