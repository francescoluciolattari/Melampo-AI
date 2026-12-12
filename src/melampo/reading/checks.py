"""The Kintsch reader's side, after the reading: what it knows for certain, against each agreed card (12 December 2026).

The two interpreters can agree on the same error -- their errors are correlated, about 60% of the time the same
wrong answer for different models (Kim et al., ICML 2025) -- and the agreement cannot see it: in the first review of
the whole output (11 December 2026) all three errors that passed as facts had been written by both ("convex to the
right" as the right side, "15x" as a value of 15 "x", a flow artefact as a lesion). A check of another mechanism
sees some of them. These are the reader's checks that hold whatever the models say, each a fact of the text:

* **a value is written**: its number is in the card's sentence with its unit right after it (the measure's other
  dimensions between: "2.1 x 1.5 cm");
* **a side is written**: one of its words (left, right, bilateral, both, sinistro, destro, bilaterale) is in the
  card's words, name or site, or in its sentence just before (at most three words) a word of its site, and never
  as a direction ("convex to the right", "shifted to the left", "towards").

On the 310 cards of the first run they empty 1 side wrongly written by both interpreters ("convex to the right")
and 8 sides the text does not write for the finding (a plural read as "both", a side of another sentence): doubts,
not errors. Tried on the 310 cards of the first run and left out, because they are not certain (12 December 2026): the
assertion detector's scope (in reports without full stops it carried a "no" or a "may" of another clause over a
stated finding: 3 of 3 contradictions false) and "the site is in the text" (a site is a label the interpreters
name, "shoulder" for the rotator cuff, "ribs" for "rib fractures": 29 of 29 false). A check that can be wrong is
not knowledge.

A check never decides and never writes a value: a card it contradicts has that field emptied, and a doubt says
why (``checked:<field>``), as when the two interpreters disagree. A finding stays; what is not certain of it is not
asserted.
"""

from __future__ import annotations

import re

SIDE_WORDS = {"left": "left", "right": "right", "bilateral": "both", "bilaterally": "both", "both": "both",
              "sinistro": "left", "sinistra": "left", "sinistri": "left", "sinistre": "left", "destro": "right",
              "destra": "right", "destri": "right", "destre": "right", "bilaterale": "both", "bilaterali": "both"}
# the words that make a side word a direction (a curve's convexity, a shift, a deviation): no side of the finding
DIRECTION = re.compile(r"\b(convex(ity)?|concav(e|ity)|shift(ed|ing)?|deviat(ed|ion|ing)|displac(ed|ement)|"
                       r"toward(s)?|rotat(ed|ion)|tilt(ed)?|convess\w*|spostat\w*|deviat\w*|verso)\b[\w\s]{0,12}$")
STOP = {"of", "the", "a", "an", "and", "in", "on", "at", "to", "with", "di", "del", "della", "e", "il", "la"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zà-ú0-9]+", str(text or "").lower())


def _number(n: float) -> str:
    return f"{n:g}"


def value_written(card: dict) -> bool:
    value = card.get("value")
    if not value:
        return True
    unit = re.escape(str(value.get("unit", "")).strip())
    if not unit:
        return False
    num = _number(float(value["number"])).replace(".", r"[.,]")
    pattern = rf"(?<![\d.,]){num}(?![\d])(?:\s*[x×*]\s*[\d.,]+)*\s*{unit}(?![a-z])"
    return re.search(pattern, str(card.get("quote", "")), re.IGNORECASE) is not None


def side_written(card: dict) -> bool:
    side = card.get("side") or ""
    if not side:
        return True

    def says(text: str, before: set[str] | None = None) -> bool:
        words = list(re.finditer(r"[a-zà-ú]+", text))
        for i, m in enumerate(words):
            if SIDE_WORDS.get(m.group(0)) != side or DIRECTION.search(text[:m.start()]):
                continue
            if before is None or any(w.group(0)[:5] in before for w in words[i + 1:i + 4]):
                return True
        return False

    if any(says(str(card.get(f, "")).lower()) for f in ("words", "site", "name")):
        return True
    site = {w[:5] for w in _words(card.get("site", "")) if w not in STOP and w not in SIDE_WORDS}
    return bool(site) and says(str(card.get("quote", "")).lower(), site)


def check(cards: list[dict]) -> int:
    """Empty, with a doubt, every field of an agreed card the reader's checks contradict; how many fields."""
    emptied = 0
    for card in cards:
        for field, ok in (("value", value_written(card)), ("side", side_written(card))):
            if not ok:
                card[field] = None
                card.setdefault("doubts", []).append(f"checked:{field}")
                emptied += 1
    return emptied


__all__ = ["check", "side_written", "value_written"]
