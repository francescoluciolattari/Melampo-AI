"""What is measured of each attribute of a lesion against experts, and which attributes count (29 November 2026).

The imaging interpreter reads many attributes of a lesion: its composition, its density against the tissue around,
its contour, the sharpness of its margins, its zone and host structure, flags (calcium, fat, a cavity), the structures
it involves, its density bands, its shape and volume. Each is useful to record. Only some are known to agree with
the experts who read the same lesion, and an attribute whose agreement is not known adds noise to a comparison.

The registry ``data/imaging/attribute_measures.json`` lists every attribute with the measures made of it, each with
its source, and what would qualify it. An attribute **counts** in the comparison of cases (``reasoning.case_analogy``)
only when one of its measures meets the rule of the registry, fixed on 29 November 2026 before the runs that could
qualify an attribute (the LIDC-IDRI 'verifica' group, RIDER): against two experts at least, on lesions the rule was
not chosen on, at least 90% of the lesions read as a fifth reader (the criterion already fixed for the diameter on 29
October 2026). The measures made so far (30 MSD cases against one contour, 19 October; the diameter on the LIDC-IDRI
'misura' group, 29 October) qualify nothing: today no attribute of a lesion counts. Whether a measure qualifies is
computed here, never written in the registry. An attribute that is not in the registry never counts.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

REGISTRY = Path(__file__).resolve().parents[3] / "data" / "imaging" / "attribute_measures.json"


def load(path: Path | str = REGISTRY) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def qualifies(measure: dict[str, Any], rule: dict[str, Any]) -> bool:
    """Whether one measure meets the rule: a reference without a known issue, enough experts, held out, enough
    lesions read as a fifth reader and, for a category, as many within each category the readers give."""
    lesions, like = measure.get("lesions") or 0, measure.get("like_a_reader")
    share = rule["like_a_reader_at_least"]
    overall = bool(not measure.get("reference_issue")
                   and (measure.get("experts") or 0) >= rule["experts_at_least"]
                   and (measure.get("held_out") is True or not rule["held_out"])
                   and lesions > 0 and like is not None and like / lesions >= share)
    if not overall or not measure.get("categorical"):
        return overall
    # a category: the share within each category the readers give, so that the commonest answer cannot qualify
    by = measure.get("by_category") or {}
    return len(by) >= rule.get("categories_at_least", 2) and all(
        (c.get("lesions") or 0) > 0 and (c.get("like_a_reader") or 0) / c["lesions"] >= share for c in by.values())


def status(path: Path | str = REGISTRY) -> dict[str, dict[str, Any]]:
    """For each attribute of the registry: whether it counts, and the measure that qualifies it (if any)."""
    registry = load(path)
    rule = registry["rule"]
    out = {}
    for name, entry in registry["attributes"].items():
        good = [m for m in entry.get("measures", ()) if qualifies(m, rule)]
        out[name] = {"counts": bool(good), "by": good[0] if good else None, "measures": len(entry.get("measures", ())),
                     "to_qualify": entry.get("to_qualify", "")}
    return out


@lru_cache(maxsize=4)
def _counted(path: str) -> frozenset[str]:
    return frozenset(name for name, s in status(path).items() if s["counts"])


def counted(path: Path | str = REGISTRY) -> frozenset[str]:
    """The attributes that count in the comparison of cases."""
    return _counted(str(path))


__all__ = ["REGISTRY", "counted", "load", "qualifies", "status"]
