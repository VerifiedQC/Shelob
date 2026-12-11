"""Shared vocabulary of the translators: the refusal and the Pauli conjugate.

Every translator turns some compiler's schedule into a dated ZX diagram
(``dated_zx.py``) and refuses, with :class:`Refusal`, whatever it cannot see
well enough to translate.
"""

from __future__ import annotations

# A patch is measured in a Pauli basis; the other basis is its conjugate.
CONJUGATE = {"X": "Z", "Z": "X"}


class Refusal(Exception):
    """gen_zx_verify cannot answer this question about this input, and says so.

    Raised rather than returning a verdict whenever the tool cannot see enough
    to judge.  A checker that quietly downgrades "I cannot tell" to "nothing
    found" prints the same words as a clean pass and means the opposite.
    """
