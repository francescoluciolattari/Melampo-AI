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


def manual_text(path: Path | None = None) -> str:
    p = path or MANUAL
    return p.read_text("utf-8") if p.exists() else ""


def manual_version(path: Path | None = None) -> str:
    text = manual_text(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] if text else ""


__all__ = ["MANUAL", "manual_text", "manual_version"]
