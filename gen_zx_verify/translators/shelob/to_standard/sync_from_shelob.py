"""Copy Shelob's raw -> standard schedule translation into ``shelob_src/``.

    python3 translators/shelob/to_standard/sync_from_shelob.py <Shelob>/src/shelob

The copy is the modules ``shelob.translation.raw_to_standard`` imports, file for file,
with one mechanical edit: an import of the ``shelob`` package becomes an import of this
vendored package (``PACKAGE``), so the verifier never imports the compiler.  Nothing else
is changed.  ``UPSTREAM_SHA256`` records, per module, the hash of the Shelob file it was
copied from; ``tests/selftest.py`` fails if a copy drifts from that file.

Re-run this after any change to those modules in Shelob.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDORED = HERE / "shelob_src"
MANIFEST = HERE / "UPSTREAM_SHA256"
#: the vendored package's import name (``translators`` is importable from the tool's root)
PACKAGE = "translators.shelob.to_standard.shelob_src"

#: ``shelob.translation.raw_to_standard`` and everything it imports from Shelob
MODULES = (
    "settings.py",
    "helpers/chip_object.py",
    "helpers/initialize_chip.py",
    "helpers/routing_helper.py",
    "helpers/stats.py",
    "postprocess/schedule_doc.py",
    "routing/births.py",
    "routing/cell_tags.py",
    "routing/record_names.py",
    "routing/routing_schedule.py",
    "routing/spider_schedule.py",
    "translation/fixup_reads.py",
    "translation/joint_meas_parse.py",
    "translation/lives.py",
    "translation/raw_to_standard.py",
    "translation/seams.py",
    "translation/translate_spiders.py",
)


def rewrite(source: str) -> str:
    """The one edit: imports of ``shelob`` point at the vendored package."""
    return (source.replace("from shelob.", f"from {PACKAGE}.")
                  .replace("from shelob import", f"from {PACKAGE} import"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest() -> dict[str, str]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def drift(shelob_src: Path) -> list[str]:
    """Modules whose vendored copy is not ``rewrite`` of the Shelob file (empty = in sync)."""
    out = []
    for rel in MODULES:
        upstream = (shelob_src / rel).read_text(encoding="utf-8")
        copy = VENDORED / rel
        if not copy.is_file() or copy.read_text(encoding="utf-8") != rewrite(upstream):
            out.append(rel)
    return out


def edited() -> list[str]:
    """Modules whose vendored copy no longer matches the hash it was copied under."""
    recorded = manifest()
    return [rel for rel in MODULES
            if not (VENDORED / rel).is_file()
            or sha256((VENDORED / rel).read_bytes()) != recorded.get(rel, {}).get("vendored")]


def sync(shelob_src: Path) -> None:
    recorded = {}
    for rel in MODULES:
        raw = (shelob_src / rel).read_bytes()
        text = rewrite(raw.decode("utf-8"))
        dest = VENDORED / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        recorded[rel] = {"upstream": sha256(raw), "vendored": sha256(text.encode("utf-8"))}
    for package in {VENDORED, *((VENDORED / rel).parent for rel in MODULES)}:
        init = package / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
    MANIFEST.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not (Path(argv[0]) / "translation" / "raw_to_standard.py").is_file():
        print(__doc__.split("\n\n")[1].strip(), file=sys.stderr)
        return 2
    sync(Path(argv[0]))
    print(f"copied {len(MODULES)} modules into {VENDORED}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
