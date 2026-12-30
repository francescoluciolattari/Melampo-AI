"""Where the interpreters agree, for every text (25 November 2026).

As two reviewers extract the data of a study, each on a common form, and compare it field by field (Cochrane,
MECIR C45-C46), the interpreters' cards are compared on the text and on their description, never on a code:

1. **The same name in the same sentence.** Two cards with the same name and the same thing observed, whose quotes
   are the same sentence (or one contains the other), are the same finding.
2. **What one found and the other did not name so: each looks at the other's** (25 November 2026, declared after
   the sixth run). As a reviewer looks again at what only the other extracted, each interpreter is shown, once
   for the whole text, the findings only the other named, each with its sentence and its name (never the other's
   fields), and its own findings in those sentences not yet paired. For each it answers: the same finding as one
   of its own (in other words: "elevated CRP" and "elevated C-reactive protein"), or its own card for it, or that
   the sentence does not state it. A pair by "the same" is made only when both say it of each other; a card given
   for the other's finding is a second, independent reading of it. A different threshold, site, side, time or
   thing is not the same finding.
3. **Field by field.** In a pair, each field both readings give alike is the agreed value; a field they give
   differently is empty, and named among the doubts (principle of doubt: kept, never resolved by the code).

A card the other interpreter did not read is kept with the doubt ``one_interpreter`` (and, when the other said
the sentence does not state it, ``not_stated_for_the_other``).

In the sixth run, asking each pair of cards on its own took 722 questions for 13 texts, and still left three
readings in four to one interpreter: Muse had not written 160 of Nemotron's findings at all, and no question
between two cards could pair what one of them never wrote.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from . import card as c
from .prompt import form_of_the_denied

COMPARED = ("category", "specific", "interpretation", "value", "threshold", "side", "observed_by", "part")
# the fields every card must give (26 November 2026, declared after the seventh run: in 270 second readings one
# interpreter gave its card without a category, and "not given" was taken for "read otherwise"): when one reading
# does not give one and the other does, the field is the other's, with the doubt "<field>_given_by_one"; a field
# both give differently stays empty, a doubt. The optional fields (value, threshold, side, the direction, ...) are
# readings when empty: "no threshold" is what the reader read.
# the part of the document (27 November 2026) is required: every sentence is in some part, "other" included
REQUIRED = ("category", "specific", "observed_by", "part", "nature")
COMPARED_IN = {"case": ("state", "temporality", "subject"), "publication": ("direction", "compares", "nature")}
LABELS = ("words", "name", "what", "site", "time")



# The reading of the uncertainty chosen by measure (14 November 2026): Muse Spark Open's, on ctrate8 and ctrate9
# (0 lost, 0 given on 293 items), with Nemotron 3 Ultra as the second reader (VALIDATION).
UNCERTAINTY_FROM = "muse"


def uncertainty_readers(valid: dict[str, dict]) -> list[dict]:
    """The answers whose uncertainty is read (11 November 2026): with ``MELAMPO_UNCERTAINTY_FROM`` set to model
    names (comma separated, a part of the name is enough), only theirs; unset, the reading chosen by measure
    (``UNCERTAINTY_FROM``, 14 November 2026: Muse Spark Open); ``all`` or no chosen model among the readers,
    every model's (their union). The choice is measured, never assumed: on ctrate5 one model gave the
    uncertainty to 13 stated findings, the other to 1; on ctrate9 Muse lost none and gave none."""
    import os

    asked = os.environ.get("MELAMPO_UNCERTAINTY_FROM", UNCERTAINTY_FROM)
    chosen = [m.strip() for m in asked.split(",") if m.strip() and m.strip().lower() != "all"]
    if not chosen:
        return list(valid.values())
    picked = [a for m, a in valid.items() if any(c in m for c in chosen)]
    return picked or list(valid.values())     # a chosen model that did not answer: all the readings, never none


def letters(text: str) -> str:
    return re.sub(r"[^\w]+", " ", str(text).lower()).strip()


def same_sentence(a: str, b: str) -> bool:
    a, b = letters(a), letters(b)
    return bool(a and b) and (a in b or b in a)


def described(card: dict, context: str) -> dict:
    """What an interpreter is shown of a reading: its description and what it states, no measures."""
    keys = c.DESCRIPTION + tuple(k for k in c.STATEMENT[context] if k != "measures")
    return {k: card.get(k) for k in keys if card.get(k) not in (None, "", {}, [])}


def _alike(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _uncertainty_of(cards: list[tuple[str, dict]]) -> tuple[str, list[str]] | None:
    """When the readings differ on whether a finding is uncertain (one reads "uncertain", another "present" or
    "absent"), the reading of the uncertainty chosen by measure (``UNCERTAINTY_FROM``, 14
    November 2026: Muse Spark Open's, 0 lost and 0 given on 293 items of ctrate8-9; ``MELAMPO_UNCERTAINTY_FROM``
    changes it): its state, and who read it. None when no reader was chosen, or the chosen ones differ. Applied to
    the one procedure on 11 December 2026: in the first output review nine hedged findings ("likely", "suggestive
    of") stayed empty, Nemotron reading them stated."""

    states = {reader: card.get("state") for reader, card in cards}
    if "uncertain" not in states.values() or not set(states.values()) <= {"uncertain", "present", "absent"}:
        return None
    readers = list(states)
    picked = uncertainty_readers({r: r for r in readers})
    if len(picked) == len(readers):
        return None
    values = {states[r] for r in picked}
    return (values.pop(), picked) if len(values) == 1 else None


def merged(cards: list[tuple[str, dict]], context: str) -> dict:
    """One card from the readings of one finding: what all give alike; each other field empty and a doubt."""
    first = cards[0][1]
    out = {k: first.get(k) for k in LABELS + ("quote",)}
    doubts = []
    for k in COMPARED + COMPARED_IN[context]:
        values = [card.get(k) for _, card in cards]
        given = [v for v in values if v not in (None, "")]
        chosen = _uncertainty_of(cards) if k == "state" else None
        if all(_alike(v, values[0]) for v in values):
            out[k] = values[0]
        elif chosen is not None:
            out[k], out["state_from"] = chosen
        elif k in REQUIRED and given and all(_alike(v, given[0]) for v in given):
            out[k] = given[0]
            doubts.append(f"{k}_given_by_one")
        else:
            out[k] = None
            doubts.append(k)
    if context == "case":
        # is it a problem for the patient (14 December 2026): what all say alike; otherwise "possible", a doubt --
        # never "no" unless every interpreter says it, so that no problem is lost (principle of doubt)
        given = [card.get("problem") for _, card in cards]
        if given[0] and all(v == given[0] for v in given):
            out["problem"] = given[0]
        else:
            out["problem"] = "possible"
            doubts.append("problem")
        out["problem_why"] = {reader: card.get("problem_why", "") for reader, card in cards if card.get("problem_why")}
    if any("disease" in card for _, card in cards):    # a text read for every disease: whose the finding is
        names = {reader: card.get("disease", "") for reader, card in cards}
        out["diseases"] = names                         # two names of one disease meet in MONDO, afterwards
        out["disease"] = next(iter(names.values())) if len(set(map(letters, names.values()))) == 1 else ""
    out["labels"] = {reader: card.get("name", "") for reader, card in cards}
    out["readings"] = {reader: card for reader, card in cards}
    out["readers"] = [reader for reader, _ in cards]
    out["doubts"] = doubts
    return out


def crosscheck_prompt(context: str, theirs: list[dict], mine: list[dict], one_form: bool | None = None) -> str:
    """What one interpreter is shown: the findings only the other named (name and sentence), and its own not yet
    paired in those sentences (name and sentence), lettered."""
    where = "a document of one patient" if context == "case" else "a medical publication"
    form = form_of_the_denied(context, one_form)
    def named(x: dict) -> str:
        return x.get("name", "") + (f" (of {x['disease']})" if x.get("disease") else "")

    first = "\n".join(f"{i}. \"{x.get('quote', '')}\" -- {named(x)}" for i, x in enumerate(theirs, 1))
    own = "\n".join(f"{_letter(j)}. {named(x)} -- \"{x.get('quote', '')}\""
                     for j, x in enumerate(mine)) or "(none)"
    return (f"You and another reader read the same {where}, each on your own. The other reader named the findings "
            "below, which you did not name the same way; each with the sentence it is in:\n" + first + "\n\n"
            "Your findings in those sentences that are not yet paired:\n" + own + "\n\n"
            "For each numbered finding answer one of: the letter of your finding when it is the same finding -- the "
            "same thing observed, at the same site, by the same method, with the same interpretation and threshold, "
            "in other words (\"elevated CRP\" and \"elevated C-reactive protein\"; a descriptor more or less, of size, "
            "shape, margin, density or extent, does not make another finding: \"cerebellar mass\" and "
            "\"well-circumscribed cerebellar mass\"; a different threshold, site, side, time or thing is not the same: "
            "an appendix wider than 6 mm and wider than 7 mm; vomiting before the pain and vomiting); the letters of "
            "your findings, as a list, when together they are this finding (\"radius and ulna fracture\" is your "
            "\"radius fracture\" and \"ulna fracture\"); otherwise your own card for it, read from its sentence, "
            "complete -- every field of this form, the category too:\n"
            + c.example(context) + "\n" + (f"In your card:\n{form}" if form else "") +
            "or null when the sentence does not state such a finding. "
            "Answer only JSON: [{\"item\": 1, \"same_as\": \"a\" or [\"a\", \"b\"] or null, \"card\": {...} or null}, "
            "...]")


def _letter(j: int) -> str:
    out = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        out = chr(97 + r) + out
    return out


def read_crosscheck(answer: str, n: int, m: int, context: str) -> dict[int, tuple[str, Any]]:
    """item -> ("same", j) | ("parts", [j, ...]) | ("card", card) | ("not_stated", None); an item not answered is
    absent."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    found = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(found.group(0)) if found else []
    except json.JSONDecodeError:
        rows = []
    letters_ = {_letter(j): j for j in range(m)}
    out: dict[int, tuple[str, Any]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            i = int(row.get("item")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= i < n or i in out:
            continue
        same_as = row.get("same_as")
        if isinstance(same_as, list):
            parts = list(dict.fromkeys(letters_[x] for x in (str(y).strip().lower() for y in same_as) if x in letters_))
            if len(parts) > 1:
                out[i] = ("parts", parts)
                continue
            same_as = next((k for k, v in letters_.items() if v in parts), "")
        same = str(same_as or "").strip().lower()
        if same in letters_:
            out[i] = ("same", letters_[same])
        elif isinstance(row.get("card"), dict):
            out[i] = ("card", c.read(row["card"], context))
        else:
            out[i] = ("not_stated", None)
    return out


SITE_STOP = {"the", "of", "a", "an", "in", "and", "at", "to", "with", "on", "both", "bilateral", "left", "right",
             "level", "levels", "area", "region", "part", "portion"}


def _site_words(text: str) -> set[str]:
    words = letters(text).split()
    return {(w[:-1] if w.endswith("s") and len(w) > 3 else w)[:5] for w in words if w not in SITE_STOP}


def _placed_within(site: str, agreed: str) -> bool:
    """No site, or no word of a site that the agreed one has not (sides apart: they are compared on their own)."""
    return _site_words(site) <= _site_words(agreed)


def _named_alike(a: dict, b: dict) -> bool:
    return letters(b.get("name", "")) == letters(a.get("name", "")) and \
        letters(b.get("what", "")) == letters(a.get("what", "")) and \
        letters(b.get("disease", "")) == letters(a.get("disease", ""))


def agree(readings: dict[str, list[dict]], context: str,
          ask: Callable[[str, str], str] | None = None,
          expected: list[str] | None = None, one_form: bool | None = None) -> tuple[list[dict], list[dict]]:
    """The agreed cards and every question asked. ``readings``: each interpreter's cards (``card.read``);
    ``ask(reader, prompt)``: the interpreter's answer (None: no question is asked, and cards with different names
    stay apart); ``expected``: every interpreter that should have read the text (25 November 2026, declared after
    the fifth run: when one did not answer, the other's cards counted as agreed with themselves). When an
    expected interpreter gave no reading, nothing is agreed: every card is a card of one interpreter, and no
    question is asked. Two interpreters (the pair of the readers)."""
    def alone(reader: str, b: dict, why: str = "") -> dict:
        card = merged([(reader, b)], context)
        card["paired_by"] = "one_interpreter"
        card["doubts"] = card["doubts"] + ["one_interpreter"] + ([why] if why else [])
        return card

    if expected and any(r not in readings for r in expected):
        return [alone(r, b) for r, cards in readings.items() for b in cards], []
    readers = list(readings)
    if len(readers) == 1:
        return [alone(readers[0], b) for b in readings[readers[0]]], []
    if len(readers) != 2:
        raise ValueError("the comparison is between two interpreters")
    one, two = readers
    A, B = readings[one], readings[two]
    pairs: list[tuple[int, int, str]] = []
    used_a, used_b = set(), set()
    for i, a in enumerate(A):                    # 1. the same name in the same sentence
        j = next((j for j, b in enumerate(B) if j not in used_b and _named_alike(a, b)
                  and same_sentence(a.get("quote", ""), b.get("quote", ""))), None)
        if j is not None:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j, "same_name"))
    left_a = [i for i in range(len(A)) if i not in used_a]
    left_b = [j for j in range(len(B)) if j not in used_b]
    asked: list[dict] = []
    out: list[dict] = []
    second: dict[tuple[str, int], dict] = {}     # an independent second reading of the other's finding
    not_stated: set[tuple[str, int]] = set()
    if ask is not None and (left_a or left_b):
        def near(cards: list[int], own: list[dict], theirs: list[dict], others: list[int]) -> list[int]:
            return [k for k in cards if any(same_sentence(own[k].get("quote", ""), theirs[o].get("quote", ""))
                                            for o in others)]
        mine_b = near(left_b, B, A, left_a)      # B's unpaired cards in the sentences of A's unpaired ones
        mine_a = near(left_a, A, B, left_b)
        answer_b = read_crosscheck(ask(two, crosscheck_prompt(context, [A[i] for i in left_a],
                                                              [B[j] for j in mine_b], one_form)) if left_a else "[]",
                                   len(left_a), len(mine_b), context)
        answer_a = read_crosscheck(ask(one, crosscheck_prompt(context, [B[j] for j in left_b],
                                                              [A[i] for i in mine_a], one_form)) if left_b else "[]",
                                   len(left_b), len(mine_a), context)
        asked.append({"reader": two, "items": len(left_a), "answers": len(answer_b)})
        asked.append({"reader": one, "items": len(left_b), "answers": len(answer_a)})
        def mapped(kind: str, v: Any, mine: list[int]) -> Any:
            return mine[v] if kind == "same" else [mine[x] for x in v] if kind == "parts" else v

        said_b = {left_a[k]: (kind, mapped(kind, v, mine_b)) for k, (kind, v) in answer_b.items()}
        said_a = {left_b[k]: (kind, mapped(kind, v, mine_a)) for k, (kind, v) in answer_a.items()}
        for i in left_a:                         # mutual "the same": a pair
            kind, j = said_b.get(i, ("", None))
            if kind == "same" and j not in used_b and said_a.get(j) == ("same", i):
                used_a.add(i)
                used_b.add(j)
                pairs.append((i, j, "same_in_context"))
        # one finding of one interpreter that is several of the other's (11 December 2026, declared after the first
        # output review: "radius and ulna fracture" and "radius fracture", "ulna fracture" stayed three findings):
        # when one says "these together" and the other says each of them is its finding, each part is a pair
        for who_parts, said_whole, said_part, whole_left in ((two, said_b, said_a, left_a),
                                                             (one, said_a, said_b, left_b)):
            used_whole, used_part = (used_a, used_b) if who_parts == two else (used_b, used_a)
            for w in whole_left:
                kind, parts = said_whole.get(w, ("", None))
                if kind != "parts" or w in used_whole or any(p in used_part for p in parts):
                    continue
                if all(said_part.get(p) == ("same", w) for p in parts):
                    used_whole.add(w)
                    used_part.update(parts)
                    pairs.extend((w, p, "parts_in_context") if who_parts == two else (p, w, "parts_in_context")
                                 for p in parts)
        for i in left_a:
            if i in used_a:
                continue
            kind, v = said_b.get(i, ("", None))
            if kind == "card" and same_sentence(v.get("quote", "") or A[i].get("quote", ""), A[i].get("quote", "")):
                second[(one, i)] = {**v, "quote": v.get("quote") or A[i].get("quote", "")}
            elif kind == "not_stated":
                not_stated.add((one, i))
        for j in left_b:
            if j in used_b:
                continue
            kind, v = said_a.get(j, ("", None))
            if kind == "card" and same_sentence(v.get("quote", "") or B[j].get("quote", ""), B[j].get("quote", "")):
                second[(two, j)] = {**v, "quote": v.get("quote") or B[j].get("quote", "")}
            elif kind == "not_stated":
                not_stated.add((two, j))
    at: dict[tuple[str, int], int] = {}          # each card read -> the output card it is in
    for i, j, how in pairs:
        card = merged([(one, A[i]), (two, B[j])], context)
        card["paired_by"] = how
        at[(one, i)] = at[(two, j)] = len(out)
        out.append(card)
    one_way: list[tuple[str, int, list[tuple[str, int]]]] = []
    lonely: list[tuple[str, int]] = []
    for who, cards, used, said, other in ((one, A, used_a, said_b if ask is not None and (left_a or left_b) else {},
                                           two),
                                          (two, B, used_b, said_a if ask is not None and (left_a or left_b) else {},
                                           one)):
        for k in range(len(cards)):
            if k in used:
                continue
            if (who, k) in second:
                card = merged([(who, cards[k]), (other, second[(who, k)])], context)
                card["paired_by"] = "read_again_by_the_other"
                at[(who, k)] = len(out)
                out.append(card)
            elif said.get(k, ("", None))[0] == "same":
                one_way.append((who, k, [(other, said[k][1])]))
            elif said.get(k, ("", None))[0] == "parts":
                one_way.append((who, k, [(other, p) for p in said[k][1]]))
            else:
                lonely.append((who, k))
    # the same words of the same sentence, read by each interpreter once and by no one else (11 December 2026,
    # declared after the first output review: "hyperdense lobulated mass in the right middle cranial fossa" became
    # two cards of one interpreter each, named "mass in right middle cranial fossa" and "hyperdense lobulated mass")
    def words_of(who: str, k: int) -> str:
        return letters((A if who == one else B)[k].get("words", ""))

    for who, k in list(lonely):
        if (who, k) not in lonely or who != one:
            continue
        mine = [x for x in lonely if x[0] == one and words_of(*x) == words_of(who, k)]
        theirs = [x for x in lonely if x[0] == two and words_of(*x) == words_of(who, k)]
        if words_of(who, k) and len(mine) == len(theirs) == 1 and not {(who, k), theirs[0]} & not_stated and \
                same_sentence(A[k].get("quote", ""), B[theirs[0][1]].get("quote", "")):
            card = merged([(one, A[k]), (two, B[theirs[0][1]])], context)
            card["paired_by"] = "same_words"
            at[(one, k)] = at[theirs[0]] = len(out)
            out.append(card)
            lonely.remove((who, k))
            lonely.remove(theirs[0])
    for who, k in lonely:
        at[(who, k)] = len(out)
        out.append(alone(who, (A if who == one else B)[k], "not_stated_for_the_other" if (who, k) in not_stated else ""))
    # the other said "the same as mine" (or "these of mine together") and did not hear it back: when its cards are
    # in a reading of two, this one is another name of them (kept in ``also_named``, not a second finding);
    # otherwise it stays one interpreter's
    for who, k, partners in one_way:
        cards = A if who == one else B
        # 13 December 2026, declared after the first runs of one-bench: "several nodules in both lungs, the largest
        # in the superior segment of the left lower lobe" -- one interpreter wrote the nodules and the largest one,
        # the other one card for both, and the largest one was folded into the nodules as another name of them,
        # its site lost. A card is another name of a finding only when it places it nowhere else: a site of its own
        # keeps it a finding of one interpreter (principle of doubt: kept, never folded away)
        if all(p in at and out[at[p]]["paired_by"] != "one_interpreter" for p in partners) and \
                all(_placed_within(cards[k].get("site", ""), out[at[p]].get("site", "")) for p in partners):
            for p in partners:
                out[at[p]].setdefault("also_named", []).append({"reader": who, "name": cards[k].get("name", ""),
                                                                "quote": cards[k].get("quote", "")})
        else:
            out.append(alone(who, cards[k]))
    return out, asked


__all__ = ["agree", "crosscheck_prompt", "described", "letters", "merged", "read_crosscheck", "same_sentence"]
