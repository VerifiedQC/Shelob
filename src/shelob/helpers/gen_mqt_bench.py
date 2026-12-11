"""Generate Shelob-compatible OpenQASM 2 files from MQT Bench.

MQT Bench circuits are NOT drop-in for our flow. Three things have to happen
before a generated circuit can reach ``controller.main``:

1. **Strip the measurements.** Every MQT Bench circuit ends in ``measure``
   into a ``creg``; ``translation.qasm_to_zx.assert_no_measured_classical_register``
   refuses those on purpose (a measured diagram is non-unitary, so neither
   equivalence proof means anything). ``remove_final_measurements`` drops the
   measurements AND the classical registers they wrote to, leaving the unitary.
2. **Emit OpenQASM 2, not 3.** pyzx's parser is a hand-rolled line parser --
   qasm2 is its home format, and every file already in the corpus is qasm2.
3. **Land in pyzx's gate table.** ``PYZX_BASIS`` below is the intersection of
   pyzx's ``qasm_gate_table`` with qelib1, so transpiling into it guarantees
   ``zx.Circuit.from_qasm`` succeeds instead of raising
   ``TypeError: Invalid specification``.

Run this in a SEPARATE virtualenv from the Shelob one -- Shelob's interpreter
has both qiskit 2.x and qiskit-terra 0.24 installed, which makes ``import
qiskit`` raise, and mqt-bench needs a working qiskit:

    python -m venv .venv-bench
    .venv-bench/bin/pip install 'qiskit>=2.4' mqt.bench pyzx
    .venv-bench/bin/python -m shelob.helpers.gen_mqt_bench --set scaling   # from src/

It lives in ``helpers`` for discoverability, but nothing in the pipeline imports
it and ``helpers/__init__.py`` stays empty, so the compiler's environment never needs
qiskit. The generated .qasm files are plain text and are
then compiled with the normal Shelob interpreter.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.transpiler.passes import SynthesizeRZRotations

try:
    import pyzx as zx
except ImportError:  # validation is optional, generation is not
    zx = None

#pyzx's qasm_gate_table intersected with qelib1. ccx is kept in the basis on
#purpose: pyzx parses it natively, and unrolling it here would bury the T-count
#structure the ZX simplifier is supposed to find.
PYZX_BASIS = [
    "h", "x", "y", "z", "s", "sdg", "t", "tdg",
    "rx", "ry", "rz", "cx", "cz", "swap", "ccx",
]

#--clifford-t target. Two stages, because SynthesizeRZRotations only rewrites
#RZGate: everything continuous has to be funnelled into rz FIRST (so no u/u3/p/
#ry/rx survives), and t/tdg stay in the pre-basis so Toffoli decomposition lands
#on real T gates instead of rz(pi/4) round-trips.
CLIFFORD_T_PRE_BASIS = ["h", "x", "z", "s", "sdg", "t", "tdg", "cx", "rz"]
CLIFFORD_T_BASIS = ["h", "x", "z", "s", "sdg", "t", "tdg", "cx"]

#Largest k for which we test theta = m*pi/2^k. pyzx parses an angle as
#float(val)/pi then Fraction(...).limit_denominator(2**20): a dyadic multiple of
#pi comes back EXACT, while a genuinely irrational angle silently becomes some
#p/1048576 -- a phase gadget no ZX rule cancels and no surface code realizes
#without magic-state synthesis. Only the latter is worth flagging.
_MAX_DYADIC_EXPONENT = 30

#Same algorithm, growing width -- this is the thing the QMR corpus cannot give
#us, and the reason to add MQT Bench at all.
#Every generator here takes any width in range, so the sweep is uniform on
#purpose -- that is what makes the curves comparable.
#ghz, graphstate, dj and bv are left out: they are all-Clifford, so there is no
#magic state to inject or order. wstate is left out with them.
SCALING_SET = {
    #The four arity-free families carry the full ladder, including the two
    #wide points (32, 64) that exist to show the trend keeps holding rather
    #than to be routed cheaply.
    "qft": (4, 6, 8, 10, 12, 16, 20, 32, 64),
    "qftentangled": (4, 6, 8, 10, 12, 16, 20, 32, 64),
    "qpeexact": (4, 6, 8, 10, 12, 16, 20, 32, 64),
    "qpeinexact": (4, 6, 8, 10, 12, 16, 20, 32, 64),
    #hhl needs n >= 3 and is otherwise free; it is the densest of the ladder
    #(14206 gates at 64) so treat its wide points as stress cases.
    "hhl": (4, 6, 8, 10, 12, 16, 20, 32, 64),
    #ae stops at 32: MQT raises "Input matrix is not unitary" at 64, a numeric
    #blow-up in its own state preparation, not something this side can fix.
    "ae": (4, 6, 8, 10, 12, 16, 20, 32),
    #grover stops at 8: it is the one family that grows multiplicatively --
    #2475 gates at n=7 already, and ~85k after Clifford+T translation.
    "grover": (3, 4, 5, 6, 7, 8),

}

#Structure the current corpus is thin on: arithmetic at matched widths and
#pure-Clifford encoders (which stress wire dropping and track sharing rather
#than T-count).
#
#These sizes are NOT free -- circuit_size counts TOTAL qubits including
#ancillas and carry/register padding, so each generator enforces its own arity
#rule and raises ValueError on anything else. The rules below were read off the
#generators directly (probing n = 2..20); do not "tidy" them into a uniform
#sweep or most entries start failing again. Notably ``seven_qubit_steane_code``
#and ``shors_nine_qubit_code`` are fixed-width at 13 and 17, not 7 and 9 --
#the name counts data qubits, circuit_size counts the whole encoder.
STRUCTURE_SET = {
    "half_adder": (3, 5, 7, 9, 13, 17, 19),           # odd, >= 3
    "full_adder": (4, 6, 8, 10, 14, 18, 20),          # even, >= 4
    "modular_adder": (4, 6, 8, 10, 14, 18, 20),       # even, >= 2
    "cdkm_ripple_carry_adder": (4, 6, 8, 10, 14, 18, 20),   # even, >= 4
    "vbe_ripple_carry_adder": (4, 7, 10, 13, 16, 19), # >= 4, (n - 1) % 3 == 0
    "draper_qft_adder": (4, 6, 8, 10, 14, 18, 20),    # even, >= 2
    "multiplier": (4, 8, 12, 16, 20),                 # >= 4, n % 4 == 0
    "rg_qft_multiplier": (4, 8, 12, 16, 20),          # >= 4, n % 4 == 0
    "hrs_cumulative_multiplier": (5, 9, 13, 17, 21),  # >= 5, (n - 1) % 4 == 0
    #qwalk takes any n >= 3 but is NOT in the wide ladder: it explodes
    #multiplicatively (~55k gates at n=20, ~450k at n=64), so a wide point
    #would dominate every aggregate it appears in.
    "qwalk": (4, 6, 8, 10),                           # >= 3
    #shor only exists at fixed instances (18, 42, 58, ...); 18 is the only one
    #within reach, and it is a genuine end-to-end algorithm rather than a kernel.
    "shor": (18,),

}

#Continuous random angles -- generated only on request. Every rotation here
#becomes a huge-denominator phase gadget that no ZX rule cancels and that a
#surface code cannot realize without magic-state synthesis. Useful as a stress
#case, misleading as a headline benchmark.
VARIATIONAL_SET = {
    "vqe_real_amp": (4, 6, 8),
    "vqe_su2": (4, 6, 8),
    "vqe_two_local": (4, 6, 8),
    "qaoa": (4, 6, 8),
    "qnn": (4, 6, 8),
    "randomcircuit": (4, 6, 8),
}

BENCHMARK_SETS = {
    "scaling": SCALING_SET,
    "structure": STRUCTURE_SET,
    "variational": VARIATIONAL_SET,
}

_HELPERS_DIR = Path(__file__).resolve().parent
#src/shelob/helpers -> src/shelob -> src -> repo root: the shipped corpus dir
_DEFAULT_OUT = _HELPERS_DIR.parents[2] / "benchmarks" / "mqt"


_SCIENTIFIC_RE = re.compile(r"-?\d+\.?\d*[eE][+-]?\d+")


def expand_scientific_notation(qasm_text: str) -> str:
    """Rewrite ``-9.587e-05`` as ``-0.00009587``, losslessly.

    qiskit's OpenQASM 2 exporter emits small angles in scientific notation, and
    **pyzx 0.10.5 cannot parse them** -- its symbolic-phase parser reads the
    ``e`` as a free variable and raises ``Phase expression '-9.587...e-05'
    contains unbound variables``. pyzx 0.10.0, which is what the Shelob
    interpreter actually runs, parses them fine (``Fraction(-1, 32768)``).

    So this is not a correctness fix, it is a portability one: without it the
    QFT family at n=16 -- qft, qftentangled, qpeexact, ae, whose smallest
    rotation is 2*pi/2^16 -- gets rejected here by a validator NEWER than
    production, even though the files are perfectly good. Decimal keeps every
    digit, so nothing is rounded away.
    """
    return _SCIENTIFIC_RE.sub(lambda m: format(Decimal(m.group(0)), "f"), qasm_text)


def is_dyadic_angle(theta: float) -> bool:
    """Is ``theta`` an exact multiple of ``pi / 2**k``?

    Tested by scaling, NOT by ``Fraction.limit_denominator``: with a large
    denominator bound, ``limit_denominator`` fits a rational to almost ANY real
    within 1e-13, so it reports irrational angles as rational and is useless
    here. Scaling asks the actual question -- is ``theta/pi * 2**k`` an integer
    for some k.
    """
    turns = theta / math.pi
    for k in range(_MAX_DYADIC_EXPONENT + 1):
        scaled = turns * (1 << k)
        if abs(scaled - round(scaled)) <= 1e-12 * max(1.0, abs(scaled)):
            return True
    return False


def _angle_report(circuit: QuantumCircuit) -> tuple[int, int]:
    """``(rotation_count, irrational_count)``.

    ``irrational_count`` counts ONLY angles that are not multiples of pi/2^k.
    An earlier version flagged every denominator above 64, which reported the
    entire QFT phase ladder as dirty -- ``rz(-0.02454369260617026)`` is exactly
    -pi/128, exact in ZX and exact through the float round-trip. Small and ugly
    in decimal is not the same as inexact.
    """
    rotations = 0
    irrational = 0
    for instruction in circuit.data:
        for param in instruction.operation.params:
            try:
                theta = float(param)
            except (TypeError, ValueError):
                #Not a scalar angle at all (a matrix-valued param, or a symbol
                #the caller failed to bind). Neither is a rotation; skip it.
                continue
            rotations += 1
            if not is_dyadic_angle(theta):
                irrational += 1
    return rotations, irrational


def _assert_unitary(circuit: QuantumCircuit, label: str) -> None:
    """Fail loud rather than write a file the pipeline will refuse anyway."""
    names = {instruction.operation.name for instruction in circuit.data}
    forbidden = names & {"measure", "reset", "barrier", "delay", "if_else", "switch_case"}
    if forbidden:
        raise ValueError(
            f"{label}: circuit still contains {sorted(forbidden)} after "
            f"remove_final_measurements -- this benchmark is dynamic "
            f"(mid-circuit measurement / classical feedback) and has no unitary "
            f"ZX diagram. Exclude it."
        )
    if circuit.num_clbits:
        raise ValueError(f"{label}: {circuit.num_clbits} classical bits survived; refusing.")


def generate_one(
    name: str,
    num_qubits: int,
    *,
    level: BenchmarkLevel,
    opt_level: int,
    mirror: bool,
    clifford_t: bool,
    synthesis_error: float,
) -> tuple[str, dict[str, object]]:
    """Return ``(qasm2_text, stats)`` for one benchmark, or raise."""
    label = f"{name}_{num_qubits}"
    circuit = get_benchmark(
        benchmark=name,
        level=level,
        circuit_size=num_qubits,
        generate_mirror_circuit=mirror,
        random_parameters=True,
    )
    circuit = circuit.remove_final_measurements(inplace=False)
    _assert_unitary(circuit, label)

    #random_parameters=True occasionally leaves one free symbol behind -- seen
    #as qasm2.dumps raising "Phase expression '9.58e-05' contains unbound
    #variables" on ONE draw of qft/16 and not on 15 repeats, so it is
    #draw-dependent, not size-dependent. Bind rather than lose the file: the
    #values were random to begin with, and a leftover in global_phase is not
    #observable in a ZX diagram (OpenQASM 2 has no global-phase statement).
    leftover_parameters = len(circuit.parameters)
    if leftover_parameters:
        circuit = circuit.assign_parameters({p: 0.0 for p in circuit.parameters})

    if clifford_t:
        #Ross-Selinger (arXiv:1403.2975) via qiskit's Rust gridsynth. Caches
        #synthesis per angle, so a VQE ansatz reusing one angle pays once.
        unrolled = transpile(circuit, basis_gates=CLIFFORD_T_PRE_BASIS, optimization_level=opt_level)
        #approximation_degree, not synthesis_error -- see the note in
        #helpers.qasm_to_clifford_t: synthesis_error alone is silently ignored.
        synthesized = SynthesizeRZRotations(approximation_degree=1.0 - synthesis_error)(unrolled)
        transpiled = transpile(synthesized, basis_gates=CLIFFORD_T_BASIS, optimization_level=1)
        leftover = {i.operation.name for i in transpiled.data} - set(CLIFFORD_T_BASIS)
        if leftover:
            raise ValueError(f"{label}: {sorted(leftover)} survived Clifford+T synthesis")
    else:
        transpiled = transpile(circuit, basis_gates=PYZX_BASIS, optimization_level=opt_level)
    text = expand_scientific_notation(qasm2.dumps(transpiled))

    if zx is not None:
        zx.Circuit.from_qasm(text)  # the real compatibility gate; let it raise

    rotations, dirty = _angle_report(transpiled)
    counts = transpiled.count_ops()
    stats: dict[str, object] = {
        "benchmark": name,
        "qubits": transpiled.num_qubits,
        "gates": sum(counts.values()),
        "two_qubit_gates": counts.get("cx", 0) + counts.get("cz", 0) + counts.get("swap", 0),
        "ccx": counts.get("ccx", 0),
        "t_like": counts.get("t", 0) + counts.get("tdg", 0),
        "rotations": rotations,
        "irrational_rotations": dirty,
        "bound_leftover_parameters": leftover_parameters,
        "depth": transpiled.depth(),
    }
    return text, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate pyzx/Shelob-compatible OpenQASM 2 from MQT Bench."
    )
    ap.add_argument(
        "--set",
        dest="sets",
        action="append",
        choices=sorted(BENCHMARK_SETS),
        help="curated set to generate; repeatable (default: scaling + structure)",
    )
    ap.add_argument(
        "--benchmark",
        action="append",
        metavar="NAME:N[,N...]",
        help="explicit benchmark and sizes, e.g. qft:4,8,16; repeatable",
    )
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT, help=f"output dir (default: {_DEFAULT_OUT})")
    ap.add_argument(
        "--level",
        choices=["alg", "indep"],
        default="indep",
        help="abstraction level. nativegates/mapped are deliberately not offered: "
        "their device basis and SWAP network are exactly what Shelob replaces",
    )
    ap.add_argument("--opt-level", type=int, default=1, choices=[0, 1, 2, 3])
    ap.add_argument(
        "--mirror",
        action="store_true",
        help="emit U @ U^-1 -- a correctness canary (must reduce to identity), not a volume benchmark",
    )
    ap.add_argument(
        "--clifford-t",
        action="store_true",
        help="synthesize every rotation away, emitting only {h,x,z,s,sdg,t,tdg,cx}; "
        "drops ccx as a primitive, so full_reduce never sees a Toffoli",
    )
    ap.add_argument(
        "--synthesis-error",
        type=float,
        default=1e-4,
        help="Ross-Selinger epsilon for --clifford-t (default 1e-4; qiskit's own default "
        "1e-10 costs roughly 100 T gates per rotation and will blow past --timeout)",
    )
    args = ap.parse_args(argv)

    requested: dict[str, tuple[int, ...]] = {}
    #An explicit --benchmark REPLACES the curated sets; otherwise asking for one
    #circuit silently generates the whole default corpus alongside it.
    default_sets = [] if args.benchmark else ["scaling", "structure"]
    for set_name in args.sets or default_sets:
        requested.update(BENCHMARK_SETS[set_name])
    for spec in args.benchmark or []:
        name, _, sizes = spec.partition(":")
        if not sizes:
            ap.error(f"--benchmark {spec!r} needs sizes, e.g. {name}:4,8")
        requested[name] = tuple(int(s) for s in sizes.split(","))

    level = BenchmarkLevel.ALG if args.level == "alg" else BenchmarkLevel.INDEP
    args.out.mkdir(parents=True, exist_ok=True)

    written: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for name in sorted(requested):
        for num_qubits in requested[name]:
            stem = f"{name}_{args.level}_{num_qubits}"
            if args.clifford_t:
                stem += "_ct"
            if args.mirror:
                stem += "_mirror"
            try:
                text, stats = generate_one(
                    name,
                    num_qubits,
                    level=level,
                    opt_level=args.opt_level,
                    mirror=args.mirror,
                    clifford_t=args.clifford_t,
                    synthesis_error=args.synthesis_error,
                )
            except Exception as exc:  # one bad benchmark must not kill the batch
                skipped.append({"file": stem, "error": f"{type(exc).__name__}: {exc}"})
                print(f"SKIP {stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            path = args.out / f"{stem}.qasm"
            path.write_text(text, encoding="utf-8")
            stats["file"] = path.name
            written.append(stats)
            flag = " [irrational angles]" if stats["irrational_rotations"] else ""
            print(f"{path.name}: {stats['qubits']}q {stats['gates']}g depth {stats['depth']}{flag}")

    (args.out / "manifest.json").write_text(
        json.dumps({"written": written, "skipped": skipped}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n{len(written)} written, {len(skipped)} skipped -> {args.out}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
