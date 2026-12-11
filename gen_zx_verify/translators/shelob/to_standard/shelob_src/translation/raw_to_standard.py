"""Rebuild the standard (lattice-surgery) schedule from a raw spider schedule.

The compiler writes only the raw schedule, ``<ir-dir>/spiders_schedule/<stem>.json``.
The standard schedule, ``<ir-dir>/spiders_standard_schedule/<stem>.json`` (schema 9),
is a deterministic function of it: ``reconstruct_routing_schedule`` restores every
field ``build_spider_standard_schedule`` reads, the raw ``io`` block carries the IR's
Hadamard frame and permutations, and the raw ``chip`` block gives the grid size the
ancilla site ids are numbered over.

    shelob to_standard <raw.json | spiders_schedule/ | any dir above them> ... [--out DIR]
    python -m shelob.translation.raw_to_standard ...

A directory is searched recursively for ``spiders_schedule/*.json``, so one command
translates a whole ``--ir-dir`` or sweep tree. Each output lands in the sibling
``spiders_standard_schedule/`` directory unless ``--out`` names another.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from translators.shelob.to_standard.shelob_src.postprocess.schedule_doc import (
    SPIDERS_SCHEDULE_NAME,
    SPIDERS_STANDARD_SCHEDULE_NAME,
    load_raw_schedule,
    reconstruct_routing_schedule,
    recorded_chip_dims,
)
from translators.shelob.to_standard.shelob_src.translation.translate_spiders import build_spider_standard_schedule, translate_spiders

#: The suffix ``route_depth_and_save_schedules`` gives an unfinished route's files.
ERRORED_SUFFIX = "_errored"


def _chip_dims(doc: dict[str, Any], chip_dims: tuple[int, int] | None, label: str) -> tuple[int, int]:
    """The grid size: the document's own ``chip`` block, or an explicit override for
    a raw schedule written before the block existed. Never inferred from occupancy."""
    recorded = recorded_chip_dims(doc)
    if chip_dims is not None:
        if recorded is not None and recorded != tuple(chip_dims):
            raise ValueError(
                f"{label}: --chip-dims {chip_dims[0]}x{chip_dims[1]} disagrees with the "
                f"recorded chip {recorded[0]}x{recorded[1]}"
            )
        return int(chip_dims[0]), int(chip_dims[1])
    if recorded is None:
        raise ValueError(
            f"{label}: the raw schedule records no chip size (written by an older version). "
            f"Pass --chip-dims ROWSxCOLS; ancilla ids are row-major over the full grid, "
            f"so the size cannot be inferred from the occupied cells."
        )
    return recorded


def _rebuild(doc: dict[str, Any], chip_dims: tuple[int, int] | None, label: str):
    """``(tracker, permutations, hadamard_frame)``: the routing schedule rebuilt on the
    full grid, plus the IR's register facts the raw ``io`` block carries verbatim
    (``depth_schedule.register_io``)."""
    rows, cols = _chip_dims(doc, chip_dims, label)
    tracker = reconstruct_routing_schedule(doc, rows, cols)
    io = doc.get("io")
    if io is None:
        return tracker, [], None
    return tracker, list(io.get("permutations") or []), io.get("hadamard_frame")


def qasm_name_for(raw_path: Path) -> str:
    """The ``qasm_file`` the compiler writes: the input's basename, which is the raw
    file's stem without the ``_errored`` suffix."""
    stem = raw_path.stem
    if stem.endswith(ERRORED_SUFFIX):
        stem = stem[: -len(ERRORED_SUFFIX)]
    return f"{stem}.qasm"


def standard_from_raw(
    doc: dict[str, Any], *, qasm_file: str, chip_dims: tuple[int, int] | None = None, label: str = "raw schedule"
) -> dict[str, Any]:
    """The standard-schedule document for a raw schedule document (not written)."""
    tracker, permutations, hadamard_frame = _rebuild(doc, chip_dims, label)
    return build_spider_standard_schedule(
        tracker, qasm_file=qasm_file, permutations=permutations, hadamard_frame=hadamard_frame,
    )


def standard_path_for(raw_path: Path, out_dir: Path | None = None) -> Path:
    """Where the standard schedule for ``raw_path`` goes: ``out_dir/<stem>.json``, or the
    ``spiders_standard_schedule/`` directory beside the raw file's ``spiders_schedule/``."""
    if out_dir is not None:
        return Path(out_dir) / raw_path.name
    if raw_path.parent.name != SPIDERS_SCHEDULE_NAME:
        raise ValueError(
            f"{raw_path}: not inside a {SPIDERS_SCHEDULE_NAME}/ directory, so there is no "
            f"sibling {SPIDERS_STANDARD_SCHEDULE_NAME}/ to write to; pass --out DIR"
        )
    return raw_path.parent.parent / SPIDERS_STANDARD_SCHEDULE_NAME / raw_path.name


def translate_file(raw_path: Path, out_path: Path, *, chip_dims: tuple[int, int] | None = None) -> dict[str, Any]:
    """Translate one raw schedule file and write its standard schedule to ``out_path``."""
    raw_path = Path(raw_path)
    tracker, permutations, hadamard_frame = _rebuild(load_raw_schedule(raw_path), chip_dims, str(raw_path))
    # ``translate_spiders`` is the compiler's own writer, so the bytes match what a
    # compile that wrote the standard schedule directly would have produced.
    return translate_spiders(
        tracker, qasm_file=qasm_name_for(raw_path), out_path=out_path,
        permutations=permutations, hadamard_frame=hadamard_frame,
    )


def collect_raw_schedules(paths: list[Path]) -> list[Path]:
    """Every raw schedule named by ``paths``: a ``.json`` file as given, a directory
    searched recursively for ``spiders_schedule/*.json``. Fails if nothing is found."""
    found: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            hits = sorted(path.glob("*.json")) if path.name == SPIDERS_SCHEDULE_NAME else sorted(
                path.rglob(f"{SPIDERS_SCHEDULE_NAME}/*.json")
            )
            if not hits:
                raise FileNotFoundError(f"{path}: no {SPIDERS_SCHEDULE_NAME}/*.json under it")
            found.extend(hits)
        else:
            raise FileNotFoundError(f"{path}: no such file or directory")
    return found


def _parse_dims(text: str) -> tuple[int, int]:
    rows, sep, cols = text.lower().partition("x")
    if not sep or not rows.isdigit() or not cols.isdigit():
        raise argparse.ArgumentTypeError(f"expected ROWSxCOLS, got {text!r}")
    return int(rows), int(cols)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="shelob to_standard",
        description=(
            "Rebuild the standard lattice-surgery schedule (schema 9) from raw spider "
            "schedules. A directory is searched recursively for spiders_schedule/*.json."
        ),
    )
    ap.add_argument("paths", nargs="+", type=Path, help="Raw schedule files, or directories above them.")
    ap.add_argument(
        "--out", type=Path, default=None, metavar="DIR",
        help="Write every output to DIR/<stem>.json instead of the sibling spiders_standard_schedule/.",
    )
    ap.add_argument(
        "--chip-dims", type=_parse_dims, default=None, metavar="ROWSxCOLS",
        help="Chip size for ONE raw schedule written before the raw document recorded it.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    raws = collect_raw_schedules(args.paths)
    if args.chip_dims is not None and len(raws) != 1:
        ap.error(f"--chip-dims names one chip size, but {len(raws)} raw schedules were given")
    outs = [standard_path_for(raw, args.out) for raw in raws]
    clashes = sorted({str(o) for o in outs if outs.count(o) > 1})
    if clashes:
        ap.error(f"two raw schedules would write the same file: {clashes[:4]}")
    for raw, out in zip(raws, outs):
        translate_file(raw, out, chip_dims=args.chip_dims)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
