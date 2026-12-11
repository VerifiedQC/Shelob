"""Shelob's raw schedule -> standard schedule, as a vendored copy.

The compiler writes only the raw schedule (``<ir-dir>/spiders_schedule/<stem>.json``);
the translator reads the standard one.  ``shelob_src/`` holds a copy of the modules
behind ``shelob to_standard`` (see ``sync_from_shelob.py``), so a raw schedule is
converted here, in memory, with the compiler's own code and without importing the
compiler.  Standard library only.
"""

from __future__ import annotations

from typing import Any

#: the directory the compiler writes raw schedules into
RAW_DIR_NAME = "spiders_schedule"


def is_raw(doc: Any) -> bool:
    """A raw Shelob schedule document: per-timestep chip snapshots, no ``schedule`` list."""
    return isinstance(doc, dict) and "timesteps" in doc and "schedule" not in doc


def standard_from_raw(doc: dict[str, Any], *, qasm_file: str, label: str) -> dict[str, Any]:
    """The standard-schedule document for a raw one (``shelob to_standard``, not written)."""
    from .shelob_src.translation.raw_to_standard import standard_from_raw as _convert

    return _convert(doc, qasm_file=qasm_file, label=label)
