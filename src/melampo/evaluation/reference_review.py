"""Errors of a reference, confirmed by people before a bench counts them out (8 December 2026).

A public reference can hold manifest errors of its own: in the human-labelled test set of RaTE-NER (Radiopaedia
part) "there are bilateral hydroceles" is labelled as an absent finding, "the lungs are clear" as an abnormality.
A bench that must reach 100% cannot count such items against the reader, and it cannot drop them on our say-so
either: our label is one reading too. So every item where our label disagrees with the reference is a **proposal**,
answered in the reference mask (``scripts/reference_mask.py``) by people who see the sentence and the reference's label, never ours before they answer
(a suggestion seen first steers the answer). An answer is one of:

* ``reference_right`` -- the reference reads the sentence right: our label is wrong and is corrected;
* ``reference_wrong`` -- the reference is manifestly wrong: the item leaves the bench's criteria, reported apart;
* ``doubt`` -- neither is manifest: the item stays out of the criteria as doubtful.

Since 9 December 2026 the question is the sentence's meaning, not the reference's type: whether "lumbar region" is
Anatomy or Abnormality is a rule of the reference's labelling, which Melampo is not measured on. People answer
**what the sentence states of the marked words** (``MEANINGS``: present, probable, uncertain, absent, normal, in the
history, not a finding), as two labellers do; the reference's type is one more opinion, compared afterwards. The
answers on the reference's type given before (``reference_review.json``) are kept as they are and serve as a check
of consistency (``inconsistent``): who said the reference reads it right should now give a meaning of the
reference's type, who said it is wrong one of another type.

As every confirmation in Melampo, an answer counts only when a **second person** gives the same one; two different
answers need a third, whose answer decides (``status``). The answers are kept beside the labels
(``data/gold/<set>/reference_review.json``): ids, names and answers, never the reference's text.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
GOLD = ROOT / "data" / "gold"
ANSWERS = ("reference_right", "reference_wrong", "doubt")
MEANINGS = ("present", "uncertain_high", "uncertain", "absent", "normal", "history", "not_a_finding")
# the states each type of RaTE-NER stands for (Abnormality/Disease: there, sure or not; Non-: absent or normal)
TYPE_STATES = {"Abnormality": {"present", "uncertain_high", "uncertain", "history"},
               "Disease": {"present", "uncertain_high", "uncertain", "history"},
               "Non-Abnormality": {"absent", "normal"}, "Non-Disease": {"absent", "normal"},
               "Anatomy": {"not_a_finding"}}
KINDS = {"reference": ("reference_review.json", ANSWERS), "meaning": ("meaning_review.json", MEANINGS)}
PENDING, DISPUTED = "pending", "disputed"


def labels_path(name: str, root: Path = GOLD) -> Path:
    return root / name / "labels.txt"


def answers_path(name: str, root: Path = GOLD, kind: str = "reference") -> Path:
    return root / name / KINDS[kind][0]


def read_labels(name: str, root: Path = GOLD) -> list[dict[str, str]]:
    """The labels of a set: item | ours | how the reference compares | note (the reference's label is in the note's
    source file, not here)."""
    rows = []
    for line in labels_path(name, root).read_text("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        item, ours, verdict, note = (line.split("|", 3) + ["", "", ""])[:4]
        rows.append({"item": item.strip(), "ours": ours.strip(), "verdict": verdict.strip(), "note": note.strip()})
    return rows


def proposals(name: str, root: Path = GOLD) -> list[dict[str, str]]:
    """The items where our label disagrees with the reference: each must be answered by people."""
    return [r for r in read_labels(name, root) if r["verdict"] != "agree"]


def load_answers(name: str, root: Path = GOLD, kind: str = "reference") -> dict[str, list[dict[str, Any]]]:
    path = answers_path(name, root, kind)
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def answer(name: str, item: str, reviewer: str, value: str, root: Path = GOLD,
           kind: str = "reference") -> dict[str, Any]:
    """Record one person's answer on one item (a later answer of the same person replaces theirs)."""
    reviewer = " ".join(reviewer.split())
    allowed = KINDS[kind][1]
    if value not in allowed:
        raise ValueError(f"answer must be one of {allowed}")
    if not reviewer:
        raise ValueError("the reviewer's name is needed: an answer counts only with a second person's")
    if item not in {p["item"] for p in proposals(name, root)}:
        raise ValueError(f"{item} is not a proposal of {name}")
    data = load_answers(name, root, kind)
    given = [a for a in data.get(item, []) if a["reviewer"].casefold() != reviewer.casefold()]
    given.append({"reviewer": reviewer, "answer": value, "at": time.strftime("%Y-%m-%d")})
    data[item] = given
    answers_path(name, root, kind).write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                                        "utf-8")
    return {"item": item, "status": status(given)}


def status(given: list[dict[str, Any]]) -> str:
    """The answer two people agree on; with two different answers the third person's decides; else pending or
    disputed."""
    values = [a["answer"] for a in given]
    if len(values) < 2:
        return PENDING
    if values[0] == values[1]:
        return values[0]
    if len(values) >= 3:
        return values[2]
    return DISPUTED


def outcomes(name: str, root: Path = GOLD, kind: str = "reference") -> dict[str, str]:
    """For every proposal of the set: its status."""
    data = load_answers(name, root, kind)
    return {p["item"]: status(data.get(p["item"], [])) for p in proposals(name, root)}


def summary(name: str, root: Path = GOLD, kind: str = "reference") -> dict[str, int]:
    return dict(Counter(outcomes(name, root, kind).values()))


def inconsistent(name: str, types: dict[str, str], root: Path = GOLD) -> list[dict[str, str]]:
    """The answers on the reference's type that contradict the same person's meaning of the same item: "reference
    right" with a meaning outside the reference's type, "reference wrong" with one inside it ("doubt" checks
    nothing). ``types``: item -> the reference's type (read from the reference's file on this computer)."""
    old, new = load_answers(name, root, "reference"), load_answers(name, root, "meaning")
    out = []
    for item, given in old.items():
        meant = {a["reviewer"].casefold(): a["answer"] for a in new.get(item, [])}
        inside = TYPE_STATES.get(types.get(item, ""), set())
        for a in given:
            m = meant.get(a["reviewer"].casefold())
            if m is None or a["answer"] == "doubt":
                continue
            if (a["answer"] == "reference_right") != (m in inside):
                out.append({"item": item, "reviewer": a["reviewer"], "on_the_type": a["answer"], "meaning": m})
    return out


__all__ = ["ANSWERS", "DISPUTED", "KINDS", "MEANINGS", "PENDING", "TYPE_STATES", "answer", "answers_path",
           "inconsistent", "labels_path", "load_answers", "outcomes", "proposals", "read_labels", "status", "summary"]
