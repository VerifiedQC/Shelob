"""gen_zx_verify -- does this schedule's order respect the Pauli flow of its own diagram?

    python3 verify.py <dated_zx.json>
    python3 verify.py <schedule file> --shelob
                      [--dump out.json] [--exact]

The verifier reads ONE thing: a dated ZX diagram (``dated_zx.py``).  Given a
compiler's own schedule file instead, the named translator (``translators/``)
builds the diagram first; ``--dump`` writes that diagram so the verdict can be
re-run and inspected without the translator.

``--exact`` adds the stronger question: the verdict says whether the ONE Pauli
flow extracted here is respected; ``--exact`` says whether ANY Pauli flow fits
the schedule's dates (``order_flow.py``).  NO-FLOW means no valid flow exists
for this order at all.  It is reported beside the verdict and changes neither
the verdict nor the exit code.

Verdicts and exit codes:
    0  RESPECTS / RESPECTS-same-slot / VACUOUS / NO-INJECTIONS
    1  VIOLATES-X / VIOLATES-Z-only
    2  REFUSED (the input could not be read) / INCONCLUSIVE (no flow found,
       or over the vertex cap) / RESPECTS-dated-only (some dependency has an
       undated end, so it was never judged) -- never a verdict the tool did not
       compute

Same slot (a rotation in the slot its controlling bit is measured in) passes as
RESPECTS-same-slot: the injection's fix-up reads the bit (flow_check.py).
``--strict-slot`` judges it a violation instead.  Every report prints the other
rule's verdict too.

What it judges: ORDER only.  Whether the diagram computes the right circuit is
a different claim with its own tools.  See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import flow_check
from dated_zx import DatedZX, DatedZXError
from model import Refusal

REFUSED = "REFUSED"


def load(path: str | Path, translator: str | None, dump: str | None = None) -> DatedZX:
    """A dated diagram from either file kind.  Raises ``Refusal`` / ``DatedZXError``."""
    p = Path(path)
    if translator is None:
        try:
            head = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Refusal(f"{p.name}: not readable as JSON ({exc}); name a translator "
                          f"if this is a compiler's own schedule file") from exc
        if isinstance(head, dict) and head.get("format") == "gen_zx_verify.dated_zx":
            return DatedZX.from_json(head)
        raise Refusal(f"{p.name} is not a dated ZX file; name the translator that "
                      f"reads it (--shelob)")
    import translators
    dz = translators.translate_dated(p, translator)
    if dump:
        dz.save(dump)
    return dz


def render(dz: DatedZX | None, res, stem: str, detail: str = "") -> str:
    lines: list[str] = []
    if res is None:
        lines.append(f"{REFUSED:<16} {stem}")
        lines.append(f"  {detail}")
        return "\n".join(lines)
    head = (f"{res.verdict:<16} {stem}    {res.vertices} vertices, "
            f"{res.injections} non-Clifford, {res.edges} dependencies dated")
    lines.append(head)
    lines.append(f"  engine {res.engine}; pyzx {res.pyzx}; "
                 f"{'focused' if res.focus else 'non-focused'} Pauli flow; tier {res.tier or '-'}"
                 + (f", {res.fused} fused" if res.fused else ""))
    if res.verdict == flow_check.INCONCLUSIVE:
        lines.append(f"  {res.why}")
    elif res.verdict in (flow_check.VIOLATES_X, flow_check.VIOLATES_Z):
        lines.append(f"  {res.violated} of {res.edges} dependencies broken "
                     f"({res.violated_x} sign flips, {res.violated_z} pi shifts); "
                     f"worst margin {res.worst_margin}")
        broken = res.broken
        for v in broken[:12]:
            when = "SAME SLOT" if v.same_slot else f"{-v.margin} slot(s) in the FUTURE"
            lab = dz.vertices[v.consumer].label if dz else ""
            lines.append(f"    v{v.consumer} {lab!s:<28} rotation at {v.injected_at:>4}  needs "
                         f"{v.type}-type outcome of {v.producer[:6]} known after "
                         f"{v.produced_after:>4}   {when}")
        if len(broken) > 12:
            lines.append(f"    ... {len(broken) - 12} more")
    elif res.verdict == flow_check.NO_INJECTIONS:
        lines.append("  no non-Clifford rotation: nothing whose sign could depend on an outcome")
    elif res.verdict == flow_check.VACUOUS:
        lines.append("  rotations exist but no outcome feeds any of them under this flow")
    elif res.verdict == flow_check.RESPECTS_DATED:
        lines.append(f"  NOT FULLY JUDGED: {res.undated_producer} dependencies have an undated "
                     f"producer and {res.undated_consumer} an undated consumer, and were never "
                     f"compared; the {res.edges} dated ones are satisfied")
    else:
        lines.append(f"  every dependency satisfied; {res.clifford_stretch} further "
                     f"dependencies land on Clifford spiders and are absorbed by the frame")
    if res.verdict != flow_check.INCONCLUSIVE:
        rule = "same slot passes" if res.same_slot_ok else "same slot is a violation"
        other = "strict" if res.same_slot_ok else "same-slot-ok"
        other_verdict = res.verdict_strict if res.same_slot_ok else res.verdict_same_slot_ok
        lines.append(f"  rule: {rule}; {res.same_slot} dependencies in their bit's own slot "
                     f"({res.same_slot_x} sign flips); under the {other} rule: {other_verdict}")
    if res.exact:
        lines.extend(_render_exact(res))
    for n in res.notes:
        lines.append(f"  note: {n}")
    if dz is not None:
        for c in dz.caveats:
            lines.append(f"  caveat: {c}")
    lines.append("  order only: this says nothing about whether the diagram computes the "
                 "right circuit")
    return "\n".join(lines)


def _render_exact(res) -> list[str]:
    """The answer to "does ANY Pauli flow fit these dates?", in words, under both rules."""
    said = {flow_check.EXACT_EXISTS: "a Pauli flow that fits these dates EXISTS",
            flow_check.EXACT_NONE: "NO Pauli flow fits these dates",
            flow_check.EXACT_UNANSWERED: "NOT ANSWERED"}
    other = "strict" if res.same_slot_ok else "same-slot-ok"
    other_exact = res.exact_strict if res.same_slot_ok else res.exact_same_slot_ok
    lines = [f"  exact (any Pauli flow, not only the one extracted): {said[res.exact]}"
             + (f"; under the {other} rule: {other_exact}"
                if res.exact != flow_check.EXACT_UNANSWERED else f": {res.exact_why}")]
    if res.exact == flow_check.EXACT_NONE:
        lines.append(f"    {len(res.exact_blocked)} measured spider(s) have no admissible "
                     f"correction set under this order:")
        for group, what in res.exact_blocked[:12]:
            lines.append(f"      {what} " + "+".join(f"v{v}" for v in group))
        if len(res.exact_blocked) > 12:
            lines.append(f"      ... {len(res.exact_blocked) - 12} more")
    broken = res.verdict in (flow_check.VIOLATES_X, flow_check.VIOLATES_Z)
    if broken and res.exact == flow_check.EXACT_EXISTS:
        lines.append("    the extracted flow is broken, but another Pauli flow fits: this "
                     "order is implementable")
    if res.ok and res.exact == flow_check.EXACT_NONE:
        lines.append("    no dependency of the extracted flow is broken, yet no Pauli flow fits "
                     "this order: the direct relation is not the whole order here (a "
                     "non-focused flow's corrections can flip Clifford outcomes; under the "
                     "focused flow this is a disagreement worth reporting)")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="a dated ZX file, or a compiler's schedule file")
    ap.add_argument("--translator", default=None, help="which translator reads the file")
    import translators
    sel = ap.add_argument_group("translator shorthands")
    for nm in translators.names():
        sel.add_argument(f"--{nm}", dest="shorthand", action="append_const", const=nm)
    ap.add_argument("--list-translators", action="store_true")
    ap.add_argument("--nonfocused", action="store_true", help="non-focused Pauli flow")
    ap.add_argument("--both", action="store_true", help="run focused and non-focused")
    ap.add_argument("--strict-slot", action="store_true",
                    help="judge a rotation in the same slot as its controlling bit a violation "
                         "(default: it passes as RESPECTS-same-slot; both verdicts are reported)")
    ap.add_argument("--exact", action="store_true",
                    help="also ask whether ANY Pauli flow fits the schedule's dates, not only "
                         "the one extracted (NO-FLOW = no valid flow exists for this order); "
                         "reported beside the verdict, which it never changes")
    ap.add_argument("--dump", default=None, help="write the dated ZX diagram here")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save-png", action="store_true",
                    help="save <out-dir>/original/<stem>.png, the diagram as read out of the "
                         "schedule, and, if the dependency check fails, <out-dir>/failed/<stem>.png "
                         "with the broken dependencies drawn on it")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "out"))
    ap.add_argument("--max-vertices", type=int, default=flow_check.MAX_VERTICES)
    a = ap.parse_args(argv)

    if a.list_translators:
        for nm, desc in translators.describe():
            print(f"  --{nm:<10} {desc}")
        return 0
    if not a.path:
        ap.error("a path is required")
    if a.shorthand and len(a.shorthand) > 1:
        ap.error("name one translator")
    translator = a.translator or (a.shorthand[0] if a.shorthand else None)
    stem = Path(a.path).stem

    try:
        dz = load(a.path, translator, a.dump)
    except (Refusal, DatedZXError) as exc:
        if a.json:
            print(json.dumps({"verdict": REFUSED, "stem": stem, "why": str(exc)}, indent=1))
        else:
            print(render(None, None, stem, str(exc)))
        return 2
    except Exception as exc:  # a malformed input the translator did not name: still no verdict
        why = f"the input could not be read ({type(exc).__name__}: {exc})"
        if a.json:
            print(json.dumps({"verdict": REFUSED, "stem": stem, "why": why}, indent=1))
        else:
            print(render(None, None, stem, why))
        return 2

    variants = [True, False] if a.both else [not a.nonfocused]
    results = [flow_check.check(dz, focus=f, max_vertices=a.max_vertices,
                                same_slot_ok=not a.strict_slot, exact=a.exact) for f in variants]
    if a.json:
        out = [r.to_json() for r in results]
        print(json.dumps(out[0] if len(out) == 1 else out, indent=1))
    else:
        for r in results:
            print(render(dz, r, dz.stem))
    if a.save_png:
        import draw
        for p in draw.save_pngs(dz, results, Path(a.out_dir)):
            if not a.json:
                print(f"  wrote {p}")
    if any(r.verdict in (flow_check.INCONCLUSIVE, flow_check.RESPECTS_DATED) for r in results):
        return 2
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
