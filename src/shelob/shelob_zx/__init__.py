"""Shelob's standalone ZX graph model and its pyzx bridge.

Import the pyzx bridge lazily (``from shelob_zx.pyzx_bridge import ...``) so the
core :mod:`shelob_zx.graph` stays usable without pyzx installed.
"""

from shelob.shelob_zx.graph import (
    EdgeKind,
    Node,
    NodeType,
    Role,
    ShelobZX,
    Wire,
)

__all__ = [
    "EdgeKind",
    "Node",
    "NodeType",
    "Role",
    "ShelobZX",
    "Wire",
]
