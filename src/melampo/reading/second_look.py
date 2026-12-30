"""The second look: the two interpreters read again what is in contrast (30 December 2026, the owner's decision).

It replaces the recursive search inside the documents (two other models, a pair of their own, an engine of actions),
built in September and never active. The same two interpreters of every text do it, with the same directive
(``prompt.fields_directive``) and the same rule on where they may be: a patient's text only on this machine.

**A finding read differently** (``look_again``, inside one text, after the comparison and before the checks and the
codes). Each interpreter gets the whole document again and, for each finding in contrast, its sentence, its name, what
both read alike, and WHICH fields differ -- never what either had answered, nor who. A check works when it derives the
answer again without seeing the first one; shown the other's answer, a reader follows it or defends its own. A
finding only one of them wrote is asked whole: the card, or that the document does not state it.

A field closes only when both now read it alike AND one of the first readings already said so: three readings of four.
Anything else stays the doubt it was, with nothing changed. What both had read alike at first is never asked nor
touched. One look only: asking until they agree would make agreement worth nothing.

**Two statements in contrast** (``contrasts`` and ``compare_statements``): the same finding said present and absent,
in one document or in two, or on the right in one document and on the left in another. The interpreters get the
documents whole, together, and say why: they contradict each other, or they speak of another time, another place,
another thing. When both give the same explanation the contrast is settled and neither statement stands against the
other in the diagnosis; when they find a contradiction, or explain it differently, it goes to a person with the
sentences and the reasons. Neither statement is ever changed or dropped.

Whether what closes is right is measured by ``directives-bench`` (``second-look``), and what it changes in the
diagnosis by ``published-cases``, which ranks every case with and without it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from . import card as c
from .agreement import COMPARED, COMPARED_IN, REQUIRED, letters, merged, same_sentence
from .prompt import fields_directive

DOUBT = "doubt"                 # the interpreter's own word for "the document does not settle it"
ONE = "one_interpreter"
CONTRADICTION = "contradiction"
EXPLAINED = ("other_time", "other_place", "other_thing")
IN_ONE, IN_TWO = "report_contradiction", "documents_contradiction"
MUST = REQUIRED + ("state", "temporality", "subject")       # fields that always have a value: empty is no answer
START = "You and another reader read the same "


def contested(card: dict, context: str) -> list[str]:
    """The fields the two read differently. Not among them: a field only one gave (it is the other's), whether it is
    a problem (a judgement: its doubt is "possible" and stays in the path), what the text's own checks emptied."""
    return [f for f in COMPARED + COMPARED_IN[context] if f in card.get("doubts", ())]


def _shown(card: dict, context: str, fields: list[str]) -> dict:
    keys = COMPARED + COMPARED_IN[context] + ("site", "time")
    return {k: card[k] for k in keys if k not in fields and card.get(k) not in (None, "", {}, [])
            and f"{k}_given_by_one" not in card.get("doubts", ())}


def look_prompt(context: str, sections: list[tuple[str, str]], cards: list[dict], knowledge: str = "",
                one_form: bool | None = None) -> str:
    where = "document of one patient" if context == "case" else "medical publication"
    items = []
    for i, card in enumerate(cards, 1):
        head = f"{i}. {card.get('name', '')} -- \"{card.get('quote', '')}\""
        if ONE in card["doubts"]:
            items.append(head + "\n   only one of you wrote this finding: read it whole")
        else:
            fields = contested(card, context)
            alike = json.dumps(_shown(card, context, fields), ensure_ascii=False)
            items.append(head + f"\n   read alike by both: {alike}\n   read differently: {', '.join(fields)}")
    text = "\n\n".join(f"## {t}\n{x}" if t else x for t, x in sections)
    return (START + where + ", each on your own, and on the findings below your readings are in contrast. Read the "
            "whole document again and answer from what it says. You are not told what either of you had answered: do "
            "not guess it, do not look for a middle way, do not defend a reading. What a sentence means depends on the "
            "document around it.\n"
            "- A finding with fields read differently: give each of those fields again, and no other. They are said "
            "of the finding as it is named here, and must fit together and with what was read alike.\n"
            "- A finding only one of you wrote: its card, complete, when the document states it; \"not_stated\" when "
            "it does not.\n"
            f"When the document does not settle a field, its value is \"{DOUBT}\": that is a right answer.\n\n"
            "The fields:\n" + fields_directive(context, one_form) + "\nThe form of a whole card:\n" + c.example(context) + "\n\n"
            "The findings:\n" + "\n".join(items) + "\n\nAnswer only JSON, one object for each finding: "
            "[{\"item\": 1, \"fields\": {...}}, {\"item\": 2, \"card\": {...} or \"not_stated\"}, ...]\n\n"
            + (f"{knowledge.strip()}\n\nWhat follows is the document; it prevails over everything above.\n\n"
               if knowledge.strip() else "The document:\n\n") + text)


def _rows(answer: str) -> dict[int, dict]:
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    found = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(found.group(0)) if found else []
    except json.JSONDecodeError:
        return {}
    out: dict[int, dict] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            out.setdefault(int(row["item"]) - 1, row)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _value(raw: dict, field: str, context: str) -> tuple[bool, Any]:
    """Whether the interpreter answered the field, and its value read as the card's (``card.read``)."""
    if field not in raw:
        return False, None
    said = raw[field]
    if isinstance(said, str) and said.strip().lower() == DOUBT:
        return False, None
    value = c.read({field: said}, context)[field]
    if value in (None, ""):
        empty = said in (None, "", "null", "none", {}) or (isinstance(said, dict) and not any(
            v not in (None, "") for v in said.values()))
        if field in MUST or not empty:       # a value not in the field's list is no answer
            return False, None
    return True, value


def _alike(a: Any, b: Any) -> bool:
    return (a in (None, "") and b in (None, "")) or json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _close(card: dict, first: dict[str, dict], again: dict[str, dict], fields: list[str], context: str) -> list[str]:
    closed = []
    for f in fields:
        got = [_value(again[r], f, context) for r in again]
        if len(got) < 2 or not all(ok for ok, _ in got) or not _alike(got[0][1], got[1][1]):
            continue
        value = got[0][1]
        if not any(_alike(reading.get(f), value) for reading in first.values()):
            continue                         # neither had read it so: a new answer is not a settled one
        card[f] = value
        card["doubts"] = [d for d in card["doubts"] if d != f]
        closed.append(f)
    return closed


def _too_much(error: Exception) -> bool:
    from ..models.openrouter import OverBudget

    return isinstance(error, OverBudget)     # the run's budget is reached: the caller stops, as for a reading


def _ask_both(chats: dict[str, Callable[[str], str]], prompts: dict[str, str], out: dict) -> dict[str, dict[int, dict]]:
    """Each interpreter's rows. One that fails leaves every contrast as it was: a second look never costs the first
    reading."""
    said: dict[str, dict[int, dict]] = {}
    for name, chat in chats.items():
        try:
            said[name] = _rows(chat(prompts[name]))
        except Exception as error:  # noqa: BLE001
            if _too_much(error):
                raise
            out["not_answered"] = {**out.get("not_answered", {}), name: type(error).__name__}
            break
    return said


def look_again(cards: list[dict], context: str, sections: list[tuple[str, str]],
               chats: dict[str, Callable[[str], str]], given: dict[str, str] | None = None,
               one_form: bool | None = None) -> dict[str, Any]:
    """The findings of one text in contrast, read again by both; the cards change in place. Returns the counts."""
    todo = [card for card in cards if ONE in card.get("doubts", ()) or contested(card, context)]
    out: dict[str, Any] = {"findings": len(todo), "fields": 0, "closed": 0, "found_by_both_now": 0, "left": 0}
    if not todo or len(chats) != 2:
        out["left"] = len(todo)
        return out
    said = _ask_both(chats, {n: look_prompt(context, sections, todo, (given or {}).get(n, ""), one_form)
                             for n in chats}, out)
    for i, card in enumerate(todo):
        rows = {name: got[i] for name, got in said.items() if i in got}
        if ONE in card["doubts"]:
            _whole(card, rows, list(chats), context, out)
            continue
        fields = contested(card, context)
        out["fields"] += len(fields)
        first = card.get("readings") or {}
        again = {n: r["fields"] for n, r in rows.items() if isinstance(r.get("fields"), dict)}
        before = {f: {n: x.get(f) for n, x in first.items()} for f in fields}
        closed = _close(card, first, again, fields, context) if len(again) == 2 else []
        card["second_look"] = {"closed": closed, "left": [f for f in fields if f not in closed], "first": before}
        out["closed"] += len(closed)
        out["left"] += len(closed) < len(fields)
    return out


def _whole(card: dict, rows: dict[str, dict], readers: list[str], context: str, out: dict) -> None:
    """A finding only one had written: both must now read it, the one that had not with a card of its own."""
    finder = card["readers"][0]
    other = next((r for r in readers if r != finder), "")
    raw = {n: r.get("card") for n, r in rows.items()}
    card["second_look"] = {"closed": [], "left": [ONE], "first": {}}
    if not all(isinstance(raw.get(n), dict) for n in (finder, other)):
        nobody = [n for n in raw if str(raw[n]).strip().lower() == "not_stated"]
        if nobody:
            card["second_look"]["not_stated_for"] = nobody
        out["left"] += 1
        return
    theirs = c.read(raw[other], context)
    if theirs["quote"] and not same_sentence(theirs["quote"], card.get("quote", "")):
        out["left"] += 1                     # it speaks of another sentence: not a reading of this finding
        return
    first = {finder: card["readings"][finder], other: {**theirs, "quote": card.get("quote", "")}}
    new = merged(list(first.items()), context)
    fields = contested(new, context)
    closed = _close(new, first, {finder: raw[finder], other: raw[other]}, fields, context)
    kept = {k: v for k, v in card.items() if k not in new}
    card.clear()
    card.update({**kept, **new, "paired_by": "second_look",
                 "second_look": {"closed": [ONE], "left": [f for f in fields if f not in closed], "first": {}}})
    out["found_by_both_now"] += 1
    out["left"] += len(closed) < len(fields)


# -- two statements in contrast --------------------------------------------------------------------------------------

def _keys(card: dict) -> list[str]:
    """What a finding is the same by: its concept, or its name (the first both have)."""
    code = (card.get("concept") or {}).get("code") or (card.get("concept") or {}).get("concept") or ""
    return [k for k in (code, letters(card.get("name", ""))) if k]


def _stated(card: dict) -> bool:
    return (card.get("category") == "manifestation" and card.get("specific") is not False and not card.get("read_by")
            and card.get("subject") in ("patient", "", None) and card.get("temporality") in ("current", "", None)
            and card.get("state") in ("present", "absent") and ONE not in card.get("doubts", ())
            and card.get("part") != "indication")


def contrasts(documents: list[tuple[str, str, list[dict]]]) -> list[dict]:
    """The findings of the case the documents (id, text, cards) state in opposite ways: present and absent with the
    same side, or, in two documents, each on one side only and not the same. What the interpreters agreed on, now, of
    the patient. Finding them is a comparison of the cards; what they mean is the interpreters'."""
    groups: dict[str, list[tuple[str, dict]]] = {}
    for doc, _, cards in documents:
        for card in cards:
            if _stated(card):
                for key in _keys(card):
                    groups.setdefault(key, []).append((doc, card))
    out, seen = [], set()
    for found in groups.values():
        for side in dict.fromkeys(str(card.get("side") or "") for _, card in found):
            same = [(d, x) for d, x in found if str(x.get("side") or "") == side]
            if {x["state"] for _, x in same} == {"present", "absent"}:
                out.append({"kind": "state", "cards": same})
        sides: dict[str, set[str]] = {}
        for d, x in found:
            if x["state"] == "present":
                sides.setdefault(d, set()).add(str(x.get("side") or ""))
        one = {d: next(iter(s)) for d, s in sides.items() if len(s) == 1 and s <= {"left", "right"}}
        if len(set(one.values())) == 2 and len(one) == len(sides):
            out.append({"kind": "side", "cards": [(d, x) for d, x in found if x["state"] == "present"]})
    whole = []
    for contrast in out:                     # the same cards met by their code and by their name: one contrast
        key = (contrast["kind"], frozenset(id(x) for _, x in contrast["cards"]))
        if key not in seen:
            seen.add(key)
            whole.append(contrast)
    return whole


def statements_prompt(documents: list[tuple[str, str]], found: list[dict]) -> str:
    items = []
    for i, contrast in enumerate(found, 1):
        lines = [f"{i}. {contrast['cards'][0][1].get('name', '')}"]
        for doc, card in contrast["cards"]:
            side = f", {card['side']}" if card.get("side") else ""
            lines.append(f"   - document {doc}: \"{card.get('quote', '')}\" -- read as {card['state']}{side}")
        items.append("\n".join(lines))
    texts = "\n\n".join(f"=== document {doc} ===\n{text}" for doc, text in documents)
    return (START + "documents of one patient, each on your own. Both of you read the sentences below as they are "
            "written here, and put side by side they seem to say opposite things. Read the documents again, whole and "
            "together, with their dates, their parts and who wrote them, and say for each why:\n"
            "- contradiction: they speak of the same thing, in the same place, at the same time, and cannot both be "
            "true;\n"
            "- other_time: both true, each at its own time: it appeared, resolved, or was looked for at another "
            "moment;\n"
            "- other_place: both true, each of its own place;\n"
            "- other_thing: they do not speak of the same finding;\n"
            f"- {DOUBT}: the documents do not let you say.\n"
            "An explanation must be in the documents: that it could be so is not enough. With several sentences the "
            "answer holds for all of them; when some contradict each other, it is a contradiction. In why, the words "
            "of the documents that show it.\n\n" + "\n".join(items) + "\n\n"
            "Answer only JSON: [{\"item\": 1, \"answer\": \"...\", \"why\": \"...\"}, ...]\n\n" + texts)


def compare_statements(documents: list[tuple[str, str, list[dict]]], chats: dict[str, Callable[[str], str]],
                       public: bool = False) -> dict[str, Any]:
    """The statements of the case in contrast, looked at again by both interpreters on the documents together. A
    settled contrast is written on its cards (``settled``) and its doubt goes; any other leaves a doubt on each card
    (``report_contradiction``, ``documents_contradiction``) and what each interpreter said (``contrast``)."""
    found = contrasts(documents)
    out: dict[str, Any] = {"contrasts": len(found), "settled": 0, "contradictions": 0, "left": 0, "items": []}
    if not found:
        return out
    far = [n for n, chat in chats.items() if not getattr(chat, "local_only", False)]
    if far and not public:
        raise ValueError(f"a patient's text is read only on this machine: {', '.join(far)} is not local")
    said: dict[str, dict[int, dict]] = {}
    if len(chats) == 2:
        named = {doc for contrast in found for doc, _ in contrast["cards"]}
        prompt = statements_prompt([(d, t) for d, t, _ in documents if d in named], found)
        said = _ask_both(chats, dict.fromkeys(chats, prompt), out)
    held: dict[int, bool] = {}               # a card in two contrasts keeps its doubt while one is open
    for i, contrast in enumerate(found):
        answers = {n: {"answer": str(got[i].get("answer", "")).strip().lower(), "why": str(got[i].get("why", ""))[:400]}
                   for n, got in said.items() if i in got}
        both = [a["answer"] for a in answers.values()]
        same = both[0] if len(both) == 2 and both[0] == both[1] else ""
        settled = same in EXPLAINED
        docs = sorted({doc for doc, _ in contrast["cards"]})
        doubt = IN_ONE if len(docs) == 1 else IN_TWO
        out["settled" if settled else "contradictions" if same == CONTRADICTION else "left"] += 1
        name = f"contrast-{i + 1}"
        out["items"].append({"id": name, "kind": contrast["kind"], "documents": docs,
                             "name": contrast["cards"][0][1].get("name", ""), "answers": answers,
                             "outcome": same if settled or same == CONTRADICTION else "in_doubt",
                             "statements": [{"report": d, "clause": x.get("quote", ""), "state": x["state"],
                                             "side": x.get("side") or ""} for d, x in contrast["cards"]]})
        for _, card in contrast["cards"]:
            if settled:
                card.setdefault("settled", []).append(name)
                held.setdefault(id(card), False)
            else:
                held[id(card)] = True
                card["contrast"] = [*card.get("contrast", []), name]
                if doubt not in card.setdefault("doubts", []):
                    card["doubts"].append(doubt)
    for contrast in found:
        for _, card in contrast["cards"]:
            if held.get(id(card)) is False and IN_ONE in card.get("doubts", ()):
                card["doubts"] = [d for d in card["doubts"] if d != IN_ONE]
    return out


__all__ = ["CONTRADICTION", "EXPLAINED", "compare_statements", "contested", "contrasts", "look_again", "look_prompt",
           "statements_prompt"]
