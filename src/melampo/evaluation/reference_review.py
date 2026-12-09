"""The labels of a public sample and the answers people gave on its reference's errors (8-9 December 2026).

``labels.txt`` holds the first labeller's labels, written before any reading; where they disagree with the
reference (RaTE-NER, Radiopaedia part) the item was a proposal, and from 8 to 9 December people answered whether the
reference's type was right (``reference_right``, ``reference_wrong``, ``doubt``). That question was in part about
the reference's own labelling rules, which Melampo is not measured on, and it judged a label on a few words; since
9 December two people confirm Melampo's whole output instead (``evaluation.output_review``). The answers already
given stay in ``reference_review.json``, read here as they are.

``status`` is the one rule of confirmation of the benches' reviews: an answer counts when a second person gives
the same one; two different answers need a third, whose answer decides.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
GOLD = ROOT / "data" / "gold"
ANSWERS = ("reference_right", "reference_wrong", "doubt")

PENDING, DISPUTED = "pending", "disputed"


def labels_path(name: str, root: Path = GOLD) -> Path:
    return root / name / "labels.txt"


def answers_path(name: str, root: Path = GOLD) -> Path:
    return root / name / "reference_review.json"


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


def load_answers(name: str, root: Path = GOLD) -> dict[str, list[dict[str, Any]]]:
    path = answers_path(name, root)
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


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


def outcomes(name: str, root: Path = GOLD) -> dict[str, str]:
    """For every proposal of the set: its status."""
    data = load_answers(name, root)
    return {p["item"]: status(data.get(p["item"], [])) for p in proposals(name, root)}


def summary(name: str, root: Path = GOLD) -> dict[str, int]:
    return dict(Counter(outcomes(name, root).values()))


__all__ = ["ANSWERS", "DISPUTED", "PENDING", "answers_path", "labels_path", "load_answers", "outcomes", "proposals",
           "read_labels", "status", "summary"]
