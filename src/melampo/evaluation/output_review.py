"""Two people confirm the whole output of Melampo's reading of a report (9 December 2026).

Melampo reads a whole report and writes a card for every finding it states (``reading.read_text``): what, its
state, when, whose, where, its value, its code. The bench of the one procedure asks people to confirm every card,
not a label on a few words: each card is **right**, **wrong** (it changes something for the patient: a problem
invented or called harmless, the certainty turned over, the wrong organ or side, a change in time lost or turned
over, the cause the report proposes lost), **minor** (wrong in something that changes nothing for the patient) or a
**doubt**, and for the whole report whether a **problem is missing**. Only what changes something for the patient
counts (14 December 2026, the owner's decision; as GREEN, Ostmeier et al., Findings of EMNLP 2024, counts only the
clinically significant errors): a minor error is counted apart and is no criterion. As every confirmation in Melampo, an answer counts when a
second person gives the same one; two different answers need a third, whose answer decides (``reference_review
.status``).

A person who sees an answer already written tends to confirm it (automation bias: Goddard et al., JAMIA 2012;
Lyell and Coiera, JAMIA 2017), and an omission is the hardest thing to see. So two checks are hidden in the review:

* **errors put in on purpose** (``seeded``): in one report in three, a card of another report whose words this one
  does not have -- a finding the report does not state -- shown as any other card. A person who calls it right has
  not read that report: their answers on it do not count, and the report waits for another person;
* **the labels written before any reading** (``data/gold/<set>/labels.txt``, the first labeller's): a card two
  people confirm as right whose state contradicts the label of the same words, and a report two people call
  complete where a labelled finding has no card, go to a third person.

The answers are kept beside the labels (``output_review.json``): ids, names, answers and the fields named wrong --
never the report's words. What a person writes in words (the correction, what is missing) stays on this computer
(``data/private``).
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

from melampo.evaluation import reference_review as rr
from melampo.utils.bounds import upper_error_bound

ANSWERS = ("right", "wrong", "minor", "doubt")
MISSING = ("none", "some")
# what is wrong: for "wrong", what changes something for the patient; for "minor", the rest
FIELDS = ("problem", "state", "site", "change", "cause", "subject", "name", "value", "code", "other")
SEED = 20261209
SEEDED_SHARE = 3                 # one report in three carries an error put in on purpose
THIRD = "to_a_third_person"


def answers_path(name: str, root: Path = rr.GOLD) -> Path:
    return root / name / "output_review.json"


def _plain(text: str) -> str:
    return re.sub(r"[^\w]+", " ", str(text).lower()).strip()


def rows(note_id: Any, cards: list[dict], others: list[dict] | None = None, text: str = "") -> list[dict]:
    """The rows a person answers for one report: every card (``c<n>``) and, in one report in three, one error put
    in on purpose (``s0``): a card of another report of the run whose words are not in this one -- a finding the
    report does not state, as a reader that invents one would write it -- at a place drawn from the seed. (A copy of
    one of the report's own cards with its state turned showed itself by being there twice: 9 December 2026.)"""
    out = [{"key": f"c{n}", "card": card, "seeded": False} for n, card in enumerate(cards)]
    rng = random.Random(f"{SEED}-{note_id}")
    if rng.randrange(SEEDED_SHARE) != 0:
        return out
    plain = _plain(text)
    foreign = [c for c in others or [] if _plain(c.get("words", "")) and _plain(c.get("words", "")) not in plain
               and _plain(c.get("name", "")) not in {_plain(x.get("name", "")) for x in cards}]
    if foreign:
        out.insert(rng.randrange(len(out) + 1), {"key": "s0", "card": rng.choice(foreign), "seeded": True})
    return out


def state_of(card: dict) -> str:
    """A card's state in the words of the labels (``labels.txt``)."""
    if card.get("temporality") == "past":
        return "history"
    if card.get("state") in ("absent", "uncertain"):
        return card["state"]
    return "normal" if card.get("interpretation") == "normal" else "present"


SAME = {"uncertain": {"uncertain", "uncertain_high"}, "uncertain_high": {"uncertain", "uncertain_high"}}


def labelled(note_lines: list[int], labels: list[dict], tokens: dict[int, list[str]]) -> list[dict]:
    """The first labeller's labels on the sentences of one report, with their words (doubtful ones left out)."""
    out = []
    for lab in labels:
        line, span = lab["item"].removeprefix("rate-").split(":")
        if int(line) not in note_lines or lab["note"].endswith("?") or lab["ours"] == "not_a_finding":
            continue
        a, b = (int(x) for x in span.split("-"))
        out.append({"item": lab["item"], "state": lab["ours"], "words": " ".join(tokens[int(line)][a:b + 1])})
    return out


def _covers(card: dict, words: str) -> bool:
    w, c = _plain(words), _plain(card.get("words", "")) or _plain(card.get("name", ""))
    return bool(w and c) and (w in c or c in w)


def hidden_checks(cards: list[dict], labels: list[dict]) -> dict[str, Any]:
    """Which cards contradict a label of the same words, and which labelled findings have no card."""
    contradicting, without_card = set(), []
    for lab in labels:
        near = [n for n, card in enumerate(cards) if _covers(card, lab["words"])]
        if not near:
            without_card.append(lab["item"])
        for n in near:
            if state_of(cards[n]) not in SAME.get(lab["state"], {lab["state"]}):
                contradicting.add(f"c{n}")
    return {"contradicting": sorted(contradicting), "without_card": without_card}


def fingerprint(cards: list[dict]) -> str:
    """The cards a person answered on: answers to other cards (another run) do not count for these."""
    import hashlib

    return hashlib.sha256(json.dumps(cards, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class Store:
    """The answers of one set: by report, by person, with the fingerprint of the cards they answered."""

    def __init__(self, name: str, root: Path = rr.GOLD):
        self.name, self.path = name, answers_path(name, root)
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {"reports": {}}

    def given(self, note_id: Any, cards: list[dict]) -> dict[str, dict]:
        mark = fingerprint(cards)
        return {who: a for who, a in self.data["reports"].get(str(note_id), {}).items() if a.get("cards") == mark}

    def answer(self, note_id: Any, reviewer: str, cards: list[dict], report_rows: list[dict],
               row_answers: dict[str, dict], missing: str) -> None:
        """One person's answers on one report: every row, and whether a finding is missing."""
        reviewer = " ".join(reviewer.split())
        if not reviewer:
            raise ValueError("the reviewer's name is needed: an answer counts only with a second person's")
        if missing not in MISSING:
            raise ValueError(f"missing must be one of {MISSING}")
        keys = {r["key"] for r in report_rows}
        if set(row_answers) != keys:
            raise ValueError(f"every card needs an answer ({len(keys - set(row_answers))} without one)")
        clean = {}
        for key, a in row_answers.items():
            if a.get("answer") not in ANSWERS:
                raise ValueError(f"{key}: the answer must be one of {ANSWERS}")
            fields = sorted(f for f in a.get("fields", []) if f in FIELDS) if a["answer"] == "wrong" else []
            clean[key] = {"answer": a["answer"], **({"fields": fields} if fields else {})}
        report = self.data["reports"].setdefault(str(note_id), {})
        for old in [k for k in report if k.casefold() == reviewer.casefold()]:
            del report[old]
        report[reviewer] = {"rows": clean, "missing": missing, "cards": fingerprint(cards),
                            "at": time.strftime("%Y-%m-%d")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False, sort_keys=True) + "\n", "utf-8")


def valid(given: dict[str, dict], report_rows: list[dict]) -> dict[str, dict]:
    """The people whose answers count on this report: not those who called an error put in on purpose right."""
    seeded = [r["key"] for r in report_rows if r["seeded"]]
    return {who: a for who, a in given.items()
            if not any(a["rows"].get(k, {}).get("answer") == "right" for k in seeded)}


def outcome(report_rows: list[dict], given: dict[str, dict], checks: dict[str, Any]) -> dict[str, Any]:
    """Each card's status, and the report's on what is missing, from the answers that count, in the order given.
    A confirmation the hidden checks contradict waits for a third person, whose answer decides."""
    people = valid(given, report_rows)
    order = list(people)
    out: dict[str, Any] = {"cards": {}, "missing": rr.PENDING, "void": sorted(set(given) - set(people))}
    for r in report_rows:
        if r["seeded"]:
            continue
        values = [{"answer": people[w]["rows"][r["key"]]["answer"]} for w in order]
        status = rr.status(values)
        if status == "right" and r["key"] in checks["contradicting"] and len(values) < 3:
            status = THIRD
        out["cards"][r["key"]] = status
    status = rr.status([{"answer": people[w]["missing"]} for w in order])
    if status == "none" and checks["without_card"] and len(order) < 3:
        status = THIRD
    out["missing"] = status
    return out


def criteria(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    """The bench's numbers, fixed before the run: no card confirmed wrong for the patient, no report missing a
    problem, the 95% upper bound of the wrong share under 2%; the minor errors counted apart."""
    cards = [s for o in outcomes for s in o["cards"].values()]
    right, wrong, minor = cards.count("right"), cards.count("wrong"), cards.count("minor")
    decided = right + wrong + minor
    incomplete = sum(o["missing"] == "some" for o in outcomes)
    bound = upper_error_bound(wrong + incomplete, decided) if decided else 1.0
    return {"reports": len(outcomes), "cards": len(cards), "right": right, "wrong": wrong, "minor": minor,
            "doubt": cards.count("doubt"), "pending": len(cards) - decided - cards.count("doubt"),
            "complete": sum(o["missing"] == "none" for o in outcomes), "incomplete": incomplete,
            "upper_95": round(bound, 4), "passes": decided >= 150 and wrong == 0 and incomplete == 0 and bound < 0.02}


__all__ = [
    "ANSWERS",
    "FIELDS",
    "MISSING",
    "THIRD",
    "Store",
    "answers_path",
    "criteria",
    "fingerprint",
    "hidden_checks",
    "labelled",
    "outcome",
    "rows",
    "state_of",
    "valid",
]
