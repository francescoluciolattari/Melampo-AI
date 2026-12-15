"""The Kintsch reader's side, after the reading: what it knows for certain, against each agreed card (12 December 2026).

The two interpreters can agree on the same error -- their errors are correlated, about 60% of the time the same
wrong answer for different models (Kim et al., ICML 2025) -- and the agreement cannot see it: in the first review of
the whole output (11 December 2026) all three errors that passed as facts had been written by both ("convex to the
right" as the right side, "15x" as a value of 15 "x", a flow artefact as a lesion). A check of another mechanism
sees some of them. These are the reader's checks that hold whatever the models say, each a fact of the text:

* **a value is written**: its number is in the card's sentence with its unit right after it (the measure's other
  dimensions between: "2.1 x 1.5 cm");
* **a side is written**: one of its words (left, right, bilateral, both, sinistro, destro, bilaterale) is in the
  card's words, name or site, or in its sentence just before (at most three words) a word of its site, or it is
  the only side the sentence names -- never as a direction ("convex to the right", "shifted to the left",
  "towards").

On the 310 cards of the first run they empty 1 side wrongly written by both interpreters ("convex to the right")
and 3 sides "both" read from a plural ("adrenals", "lateral ventricles", "costophrenic angles"): the plural does not
write the sides -- "ribs" are many on one side -- so these stay doubts, not errors. (The first version also emptied
5 sides the sentence writes for the structure that holds the finding, "the left kidney", "the left lower limb";
the third way of being written, added the same day, keeps them.) Tried on the 310 cards of the first run and left out, because they are not certain (12 December 2026): the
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


def sentence_of(card: dict, text: str) -> str:
    """The sentence of the text that holds the card's quote (or its words); the quote when none is found. A quote
    is the interpreter's own cut of the sentence, sometimes only the words ("areas of soft tissue component")."""
    quote = str(card.get("quote", "")).strip().lower()
    words = str(card.get("words", "")).split("...")[0].strip().lower()
    for sentence in re.split(r"(?<=[.;!?])\s+|\n", str(text or "")):
        low = sentence.lower()
        if (quote and quote in low) or (words and words in low):
            return sentence
    return str(card.get("quote", ""))


def side_written(card: dict, text: str = "") -> bool:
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
    quote = sentence_of(card, text).lower()
    site = {w[:5] for w in _words(card.get("site", "")) if w not in STOP and w not in SIDE_WORDS}
    if site and says(quote, site):
        return True
    # the sentence names one side only, and it is this one: what it says is of that side ("the lower pole of the
    # left kidney ... areas of soft tissue"; "assessment of the left lower limb ... the popliteal vein")
    sides = {SIDE_WORDS[m.group(0)] for m in re.finditer(r"[a-zà-ú]+", quote)
             if m.group(0) in SIDE_WORDS and not DIRECTION.search(quote[:m.start()])}
    return sides == {side}


def check(cards: list[dict], text: str = "") -> int:
    """Empty, with a doubt, every field of an agreed card the reader's checks contradict; how many fields.
    ``text``: the text read, for the sentence of each card."""
    emptied = 0
    for card in cards:
        for field, ok in (("value", value_written(card)), ("side", side_written(card, text))):
            if not ok:
                card[field] = None
                card.setdefault("doubts", []).append(f"checked:{field}")
                emptied += 1
    return emptied


INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def _same(card: dict) -> tuple[str, str]:
    """The same finding: its name and its side (no effusion on the right, an effusion on the left: no contradiction)."""
    return re.sub(r"[^a-z0-9]+", " ", str(card.get("name") or "").lower()).strip(), str(card.get("side") or "")


def discordances(cards: list[dict], text: str = "") -> int:
    """What the text itself puts in doubt, found by the reader's side after the agreement (15 December 2026, after
    the first review of the output on reports never seen): a doubt each, never a changed field.

    * ``report_contradiction``: the same finding of the patient, now, stated present and absent by agreed cards
      ("the right ovary revealed no adnexal lesions" and "the uterine body is effaced by the adnexal lesion"): both
      readings are right, the report says two opposite things -- a discordance of the document, for a person. On
      the cards of 260 reports read from 13 to 15 December (RaTE-NER, CT-RATE) it finds 3, all three true
      contradictions of the report ("no pericardial effusion-thickening" after an 11 mm pericardial effusion);
    * ``text_defect``: the card's sentence holds an invisible character (RaTE-NER's "\u200b acute bony injury
      identified", where a word is missing): the text read is not the text written."""
    found = 0
    stated: dict[tuple[str, str], set[str]] = {}
    agreed = [c for c in cards if "one_interpreter" not in (c.get("doubts") or [])
              and c.get("subject", "patient") == "patient" and c.get("temporality", "current") in ("current", "")]
    for card in agreed:
        if card.get("state") in ("present", "absent") and _same(card)[0]:
            stated.setdefault(_same(card), set()).add(card["state"])
    for card in agreed:
        if stated.get(_same(card)) == {"present", "absent"}:
            card.setdefault("doubts", []).append("report_contradiction")
            found += 1
    for card in cards:
        if INVISIBLE.search(str(card.get("quote") or "")) or INVISIBLE.search(sentence_of(card, text) if text else ""):
            card.setdefault("doubts", []).append("text_defect")
            found += 1
    return found


__all__ = ["check", "discordances", "sentence_of", "side_written", "value_written"]
