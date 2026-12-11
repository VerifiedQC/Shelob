"""Front ends: one folder per schedule type, each turning that compiler's own
output into the dated ZX diagram the verifier reads (``dated_zx.DatedZX``).

A translator is a format reader and nothing more: it gets from a tool's output
file to a ZX diagram.  The check itself (``flow_check.py``, ``order_flow.py``,
``flow/``) never looks at which tool wrote the schedule.

To add one:

  1. make ``translators/<name>/__init__.py`` exposing
         NAME         a short lowercase id, e.g. "shelob" -- becomes --shelob
         DESCRIPTION  one line, shown by --list-translators
         GLOB         how to find its files under a directory
         detect(path) -> bool          cheap, never throws
         translate_dated(path) -> DatedZX
         reference_graph(path) -> pyzx graph     (optional; what the tensor
                                                  control compares against)
  2. add it to REGISTRY below.

A translator is only as good as ``controls.py tensor`` says: run it on small
circuits before trusting a new one.

WHICH TRANSLATOR RUNS.  Name one (``--shelob``) and that one runs: if the file
is not what it expects, it refuses and says why.  Name none and every
translator is offered the file; exactly one must claim it.  Naming it is
better -- a refusal from the translator you meant is a far more useful message
than "nothing recognised this file".
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

# gen_zx_verify is a plain directory of modules, not an installed package, so the
# parent has to be importable for ``from model import ...`` inside a translator.
_PARENT = str(Path(__file__).resolve().parent.parent)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import Refusal  # noqa: E402

from . import shelob  # noqa: E402

# one folder per schedule type; each exposes NAME, DESCRIPTION, GLOB, detect(path)
# and translate_dated(path) -> DatedZX
REGISTRY: tuple[ModuleType, ...] = (
    shelob,
)


def names() -> list[str]:
    return [m.NAME for m in REGISTRY]


def describe() -> list[tuple[str, str]]:
    return [(m.NAME, m.DESCRIPTION) for m in REGISTRY]


def get(name: str) -> ModuleType:
    for m in REGISTRY:
        if m.NAME == name.lower():
            return m
    raise Refusal(f"no translator named {name!r}. Available: {', '.join(names())}")


def pick(path: str | Path, name: str | None = None) -> ModuleType:
    """Choose a translator: the one named, or the single one that claims the file."""
    if name:
        return get(name)
    claims = [m for m in REGISTRY if m.detect(Path(path))]
    if len(claims) == 1:
        return claims[0]
    if not claims:
        raise Refusal(
            f"no translator recognises {Path(path).name}.\n"
            f"  Name one explicitly, e.g. --{REGISTRY[0].NAME}.\n"
            f"  Available: " + ", ".join(f"--{n}" for n in names()))
    raise Refusal(
        f"{Path(path).name} is claimed by more than one translator "
        f"({', '.join(m.NAME for m in claims)}). Name the one you mean, e.g. "
        f"--{claims[0].NAME}.")


def find(root: str | Path, name: str | None = None) -> list[Path]:
    """Every schedule under ``root`` that a translator knows how to look for."""
    mods = [get(name)] if name else list(REGISTRY)
    out: list[Path] = []
    for m in mods:
        for p in sorted(Path(root).rglob(getattr(m, "GLOB", "*.json"))):
            if not p.stem.endswith("_errored"):
                out.append(p)
    return sorted(dict.fromkeys(out))


def translate_dated(path: str | Path, name: str | None = None):
    """The schedule as a dated ZX diagram, from the translator that claims it."""
    return pick(path, name).translate_dated(Path(path))
