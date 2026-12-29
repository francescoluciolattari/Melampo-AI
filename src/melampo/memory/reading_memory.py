"""The reading manual (11 November 2026): what the sources say about what a sentence states (hedges,
speculation, factuality, negation, time, experiencer, the scales of certainty of radiology), with their own words
and examples (``data/reading/manual.md``). It is versioned by its fingerprint, recorded with every reading, and is
given to the interpreters of the one procedure (``reading.knowledge``).

(15 December 2026: the memory of verified examples and the readers' adapters, which served the reader before the
one procedure, were removed with it; no verified example is given to the interpreters since 14 December 2026.)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANUAL = ROOT / "data/reading/manual.md"
DENIED = ROOT / "data/reading/manual_denied.md"     # section 8, given only with ``prompt.ONE_FORM`` (29 December 2026)


def manual_text(path: Path | None = None, denied: bool = False) -> str:
    """The manual; with ``denied`` its section 8 too (what is denied and its denial are one proposition), apart
    until it is measured together with the directive it goes with."""
    p = path or MANUAL
    text = p.read_text("utf-8") if p.exists() else ""
    return text.rstrip() + "\n\n" + DENIED.read_text("utf-8") if text and denied and DENIED.exists() else text


def manual_version(path: Path | None = None, denied: bool = False) -> str:
    text = manual_text(path, denied)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] if text else ""


__all__ = ["DENIED", "MANUAL", "manual_text", "manual_version"]
