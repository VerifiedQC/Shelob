"""The flow engine: Shelob's own ``fast_gflow``, vendored verbatim.

``fast_gflow.py`` is a byte-for-byte copy of ``src/shelob/flow/fast_gflow.py``
-- the implementation both Shelob's router (``shelob_zx/pauli_flow.py``) and its
checker (``postprocess/flow_order.py``) use.  It is pyzx's Mhalla-Perdrix
algorithm with one shared elimination per layer, bit-identical in output, plus
a one-shot focused solver.  ``UPSTREAM_SHA256`` records the hash of the file it
was copied from; ``tests/selftest.py`` fails if this copy drifts from the repo's.

``SHELOB_GFLOW=pyzx`` in the environment routes every call to pyzx's own
``gflow`` instead, for A/B checks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .fast_gflow import gflow, focused_pauli_flow  # noqa: F401

HERE = Path(__file__).resolve().parent


def vendored_sha256() -> str:
    return hashlib.sha256((HERE / "fast_gflow.py").read_bytes()).hexdigest()


def upstream_sha256() -> str:
    return (HERE / "UPSTREAM_SHA256").read_text(encoding="utf-8").strip()


def engine_name() -> str:
    import os
    if os.environ.get("SHELOB_GFLOW") == "pyzx":
        return "pyzx.gflow (SHELOB_GFLOW=pyzx)"
    return f"vendored shelob fast_gflow (sha256 {vendored_sha256()[:12]})"
