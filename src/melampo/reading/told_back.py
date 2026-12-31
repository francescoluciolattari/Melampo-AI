"""The reading told back and set against the document (31 December 2026, the owner's idea). Off until measured.

The second look (``reading.second_look``) starts from a disagreement: an error both interpreters make alike has none, and
passes. It happens: two models that are both wrong often give the same wrong answer (Kim et al., ICML 2025), and of the
266 codes both chose alike 2 were wrong for both judges and 10 in doubt (24-25 December 2026). Here nothing is asked about what was answered: what
was UNDERSTOOD is set out and set against the document, as a careful reader asks of what he has understood
whether it holds with everything else.

1. **The form is the program's** (``told``): the fields of the card and the term it is filed under, copied one for each
   line, as the diagnosis will use them. It is no sentence: nothing to compose, nothing to get wrong. A model that wrote them could add an error of its own or mend one, and one would not know
   whose it is (the known weakness of back-translation).
2. **Each interpreter, on its own, first says in its own words what the sentence means**, every abbreviation written out,
   then says whether the statement is the same. Copying the sentence would hide the error: "severe MI" given back as
   "severe MI" is always the same. The order matters: explained after the comparison, the sentence would be read as the
   statement has it.
3. **An abbreviation is chosen among its meanings**, those of a published inventory (``Senses``), not of the model's
   memory: which one holds in this document, and the words elsewhere in it that show it. Good readers and poor ones both
   call up the wrong meanings; the good ones discard them on the context (Gernsbacher, 1993).
4. **What the document states and no statement says** is asked too: a finding both missed.

**A difference corrects nothing.** One interpreter is enough to raise it. A field that differs is opened and read again by
both with the second look, once: it closes only when both give again what was there; otherwise it is empty and in doubt. A
thing that differs, a wrong term, an abbreviation read in two ways: the finding takes the doubt ``told_back``. A missing
finding enters only when both give its card; otherwise it goes to a person.

**What it cannot see**: an error both make again on the whole document with the meanings before them. It becomes rarer, not
impossible. ``directives-bench`` (``told-back``) measures how many altered statements it finds and how often it doubts a
right one; the criteria are there, fixed before any run.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agreement import COMPARED, COMPARED_IN, letters, merged, same_sentence
from .card import read as read_card
from .second_look import DOUBT, ONE, _ask_both, _close, look_prompt

ON = False                          # what is not measured is not in use
TOLD = "told_back"                  # the doubt of a finding whose thing, term or abbreviation differs
FIELDS = COMPARED + COMPARED_IN["case"]
OTHERS = ("thing", "term", "site")      # what may differ and has no field the two compared
INVENTORY = Path(__file__).resolve().parents[3] / "data" / "reference" / "clinical_abbreviations.tsv.gz"
ITALIAN = Path(__file__).resolve().parents[3] / "data" / "linking" / "word_senses.json"
SHOWN = 12                          # the meanings listed; any other may be written, so none is excluded
FORM = re.compile(r"(?<![\w-])(?:(?:[A-Za-z]\.){2,8}|[A-Za-z][A-Za-z0-9]{1,7}(?![\w-]))")
START = "What was understood of the document below "


class Senses:
    """The meanings of the abbreviations: the Medical Abbreviation and Acronym Meta-Inventory (CC BY 4.0,
    ``scripts/build_abbreviations.py``) and the forms Melampo already lists for Italian (``word_senses.json``).
    American English for the rest: an Italian abbreviation it does not know is asked without a list."""

    def __init__(self, known: dict[str, list[str]] | None = None):
        self.known = known if known is not None else self._load()

    @staticmethod
    def _load() -> dict[str, list[str]]:
        known: dict[str, list[str]] = {}
        with gzip.open(INVENTORY, "rt", encoding="utf-8") as f:
            for line in f:
                form, *names = line.rstrip("\n").split("\t")
                known[form] = names
        for form, senses in json.loads(ITALIAN.read_text("utf-8")).get("forms", {}).items():
            if len(form) == 2:
                here = known.setdefault(form.upper(), [])
                here += [n for s in senses if (n := s.replace("_", " ")) not in here]
        return known

    def of(self, text: str) -> dict[str, list[str]]:
        """The abbreviations written in ``text``: those of the inventory, as they are written there, and any short word
        in capitals (not in a text written in capitals). A word of the language in small letters is none."""
        out: dict[str, list[str]] = {}
        words = re.findall(r"[^\W\d_]{4,}", text)
        shouted = sum(w.isupper() for w in words) * 2 > len(words)
        for m in FORM.finditer(text):
            form = m.group(0).replace(".", "")
            capitals = sum(ch.isupper() for ch in form)
            if capitals >= 2 and (form in self.known or (form.isupper() and len(form) <= 6 and not shouted)):
                out.setdefault(form, self.known.get(form, []))
        return out


# The form of what was understood: always these lines, in this order, one for each field that is filled. Not a sentence
# (31 December 2026, the owner's doubt: a program cannot write one well for every case): there is no grammar to get wrong,
# and nothing to choose. Every field of a card the diagnosis uses is here (``test_nothing_is_lost_or_changed``).
LINES = (("finding", "name"), ("state", "state"), ("when", "temporality"), ("whose", "subject"), ("result", "interpretation"),
         ("value", "value"), ("threshold", "threshold"), ("side", "side"), ("place", "site"), ("observed by", "observed_by"))


def told(card: dict, term: str = "") -> str:
    """What was understood of one finding, as a form: each field copied as it is, under its name. An empty field has no
    line, except the state, which says it is in doubt: without it the form would seem to state the finding."""
    out = []
    for line, field in LINES:
        value = card.get(field)
        if field == "name":
            value = value or card.get("what")
        elif isinstance(value, dict):
            value = _number(value)
        elif field == "state":
            value = value or "in doubt"
        if value not in (None, "", {}):
            out.append(f"{line}: {' '.join(str(value).replace('_', ' ').split()) if field in CLOSED else ' '.join(str(value).split())}")
    if term and letters(term) != letters(card.get("name", "")):
        out.append(f"filed under: {term}")
    return "\n".join(out)


CLOSED = ("state", "temporality", "subject", "interpretation", "side", "observed_by")
# what an interpreter may say differs: the lines, by the name it sees, and the field each one is
OF_THE_LINE = {**{line: field for line, field in LINES}, "finding": "thing", "filed under": "term"}


def _number(q: dict) -> str:
    n = q.get("number")
    n = int(n) if isinstance(n, float) and n.is_integer() else n
    return " ".join(str(x) for x in (q.get("comparator", ""), n, q.get("unit", "")) if x not in ("", None))


def told_prompt(sections: list[tuple[str, str]], items: list[tuple[str, str]], senses: dict[str, list[str]],
                knowledge: str = "") -> str:
    """``items``: (the sentence a statement comes from, the statement)."""
    text = "\n\n".join(f"## {t}\n{x}" if t else x for t, x in sections)
    lines = [f"{i}. sentence: \"{quote}\"\n   understood as:\n      " + statement.replace("\n", "\n      ")
             for i, (quote, statement) in enumerate(items, 1)]
    forms = [f"- {form}: " + ("; ".join(f"{k}) {n}" for k, n in enumerate(names[:SHOWN], 1)) + "; or another, written out"
                              if names else "no list: write its meaning out") for form, names in senses.items()]
    return (START + "is set out below in statements, each a form with one line for each thing understood. Check whether each "
            "says what the document says. Do not trust them: some may be wrong, and nobody has told you which or how many.\n\n"
            "Work in this order.\n"
            "1. Read the whole document.\n"
            + ("2. For each abbreviation listed, choose the meaning that holds in this document: go through the meanings, "
               "discard those the rest of the document does not bear, and give the number of the one that stays, or 0 and "
               "the meaning in full when it is not listed. proof: the words, elsewhere in the document, that show it; "
               f"\"\" when nothing does. When two meanings hold, meaning is \"{DOUBT}\".\n" if forms else "")
            + f"{3 if forms else 2}. For each statement, first write in means what its sentence says in this document, in "
            "your own words and in full: never the sentence copied, never an abbreviation. Only then compare:\n"
            "- same: the statement says what you wrote. It may say less, or be more general: that is no difference;\n"
            f"- different: it says something the document does not say, or says it otherwise. differs: the lines that differ, by "
            f"their names ({', '.join(OF_THE_LINE)}; finding: the sentence speaks of another thing; filed under: the term is of "
            "something else); why: the words of the document that show it;\n"
            f"- {DOUBT}: the document does not let you say.\n"
            "In a statement, finding is the thing as it is named, and state says whether the document says so of the "
            "person: present, it does; absent, it says there is none; uncertain, it is not certain. A line that is not there "
            "is something the statement does not say: no difference. A thing denied, and its absence stated, are the same; a "
            "thing named as absent AND said absent says the opposite.\n"
            f"{4 if forms else 3}. missing: the findings the document states about the patient or the family, present, absent "
            "or uncertain, that no statement says: the sentence copied word for word, and the finding named in full.\n\n"
            + ("The abbreviations:\n" + "\n".join(forms) + "\n\n" if forms else "")
            + "The statements:\n" + "\n".join(lines) + "\n\n"
            "Answer only JSON: {" + ("\"abbreviations\": [{\"form\": \"...\", \"number\": 1, \"meaning\": \"...\", "
                                     "\"proof\": \"...\"}], " if forms else "")
            + "\"statements\": [{\"item\": 1, \"means\": \"...\", \"answer\": \"same\", \"differs\": [], \"why\": \"\"}], "
            "\"missing\": [{\"quote\": \"...\", \"name\": \"...\"}]}\n\n"
            + (f"{knowledge.strip()}\n\nWhat follows is the document; it prevails over everything above.\n\n"
               if knowledge.strip() else "The document:\n\n") + text)


def read_answer(answer: str, size: int) -> dict[str, Any] | None:
    """The interpreter's answer, or None: a statement it does not answer is in doubt for no one (``unanswered``)."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    try:
        got = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    if not isinstance(got, dict) or not isinstance(got.get("statements"), list):
        return None
    statements: dict[int, dict] = {}
    for row in got["statements"]:
        if not isinstance(row, dict) or not isinstance(row.get("item"), int) or not 1 <= row["item"] <= size:
            continue
        said = str(row.get("answer", "")).strip().lower()
        if said not in ("same", "different", DOUBT):
            continue
        differs = row.get("differs") if isinstance(row.get("differs"), list) else []
        statements.setdefault(row["item"] - 1, {
            "answer": said, "means": str(row.get("means", ""))[:600], "why": str(row.get("why", ""))[:400],
            "differs": [f for f in dict.fromkeys(OF_THE_LINE.get(str(d).strip().lower(), str(d)) for d in differs)
                        if f in OTHERS + FIELDS] if said == "different" else []})
    rows = lambda k: [x for x in got.get(k) or [] if isinstance(x, dict)]  # noqa: E731
    return {"statements": statements,
            "abbreviations": {str(x.get("form", "")): x for x in reversed(rows("abbreviations"))},
            "missing": [{"quote": str(x.get("quote", "")), "name": str(x.get("name", ""))} for x in rows("missing")]}


def meaning_of(row: dict | None, names: list[str]) -> str:
    """The meaning chosen for an abbreviation: the listed one, what was written, or "" (in doubt, not answered)."""
    if row is None:
        return ""
    k, written = row.get("number"), str(row.get("meaning", "")).strip()
    if written.lower() == DOUBT:
        return ""
    if isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= min(SHOWN, len(names)):
        return names[k - 1]
    return written


def in_two_ways(rows: list[dict | None], names: list[str]) -> bool:
    """Whether the two chose different meanings, or one could not choose, among listed ones. Two meanings written out in
    their own words are not compared: "computed tomography" and "CT scan" are no difference."""
    if not names or any(row is None for row in rows):
        return False
    said = [meaning_of(row, names) for row in rows]
    if not all(said):
        return True
    listed = {letters(n) for n in names}
    return all(letters(s) in listed for s in said) and not all(says_no_other(said[0], s) for s in said[1:])


def says_no_other(a: str, b: str) -> bool:
    """Two wordings of one meaning, or one more general than the other: every word of the shorter is in the longer, as
    written or with another ending ("imaging" and "image"; never "intramuscular" and "intramedullary")."""
    short, long = sorted((letters(a).split(), letters(b).split()), key=len)
    return all(any(_same_word(x, y) for y in long) for x in short)


def _same_word(x: str, y: str) -> bool:
    k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    return x == y or k >= max(4, max(len(x), len(y)) - 3)


def ask(cards: list[dict], terms: list[str], sections: list[tuple[str, str]], chats: dict[str, Callable[[str], str]],
        given: dict[str, str] | None = None, senses: Senses | None = None,
        statements: list[str] | None = None) -> dict[str, Any]:
    """Both interpreters on the statements of the cards (``statements``: in other words than ``told``). Nothing is changed. ``objections``: card number -> what each
    interpreter who does not find it the same said; ``fields``: the fields to open; ``others``: what has none."""
    full = "\n".join(x for _, x in sections)
    items = [(str(card.get("quote", "")), said) for card, said in zip(
        cards, statements or [told(card, term) for card, term in zip(cards, terms)])]
    forms = (senses or Senses()).of(" \n ".join(dict.fromkeys(q for q, _ in items)))
    out: dict[str, Any] = {"statements": len(cards), "abbreviations": {}, "objections": {}, "missing": []}
    said: dict[str, dict] = {}
    for name, chat in chats.items():
        try:
            got = read_answer(chat(told_prompt(sections, items, forms, (given or {}).get(name, ""))), len(items))
        except Exception as error:  # noqa: BLE001 -- the reading stands; only the budget stops the run
            from ..models.openrouter import OverBudget

            if isinstance(error, OverBudget):
                raise
            out["not_answered"] = {name: type(error).__name__}
            return out
        if got is None:
            out["not_answered"] = {name: "no_json"}
            return out
        said[name] = got
    out["unanswered"] = sum(1 for n in range(len(items)) for got in said.values() if n not in got["statements"])
    for form, names in forms.items():
        rows = [got["abbreviations"].get(form) for got in said.values()]
        out["abbreviations"][form] = {
            "meanings": {n: meaning_of(got["abbreviations"].get(form), names) for n, got in said.items()},
            "in_two_ways": in_two_ways(rows, names),
            "proved": all(row and _written(str(row.get("proof", "")), full) for row in rows)}
    for n, card in enumerate(cards):
        what = {r: got["statements"][n] for r, got in said.items()
                if got["statements"].get(n, {"answer": "same"})["answer"] != "same"}
        two = [f for f, a in out["abbreviations"].items() if a["in_two_ways"] and re.search(
            rf"(?<![\w-]){re.escape(f)}(?![\w-])", items[n][0].replace(".", ""))]
        if not what and not two:
            continue
        named = [d for a in what.values() for d in a["differs"]]
        fields = [f for f in FIELDS if f in named]
        others = [d for d in OTHERS if d in named] + [f"abbreviation:{f}" for f in two]
        if not fields and not others:
            others = [DOUBT]                # an objection without a field is on the finding
        out["objections"][n] = {"said": what, "fields": fields, "others": others}
    seen: list[dict] = []
    for name, got in said.items():
        for row in got["missing"]:
            if not row["name"] or not _written(row["quote"], full):
                continue                    # not a sentence of the document: nothing is missing there
            if any(same_sentence(row["quote"], str(x.get("quote", ""))) and letters(row["name"]) in _names(x)
                   for x in cards):
                continue
            here = next((x for x in seen if same_sentence(x["quote"], row["quote"])
                         and letters(x["name"]) == letters(row["name"])), None)
            if here is None:
                seen.append({**row, "by": [name]})
            elif name not in here["by"]:
                here["by"].append(name)
    out["missing"] = seen
    return out


def _names(card: dict) -> set[str]:
    return {letters(x) for x in [card.get("name", ""), card.get("what", ""), *(card.get("labels") or {}).values()] if x}


def _written(words: str, text: str) -> bool:
    plain = lambda x: re.sub(r"[^\w]+", "", x.lower())  # noqa: E731
    return bool(plain(words)) and plain(words) in plain(text)


def tell_back(cards: list[dict], terms: list[str], sections: list[tuple[str, str]],
              chats: dict[str, Callable[[str], str]], given: dict[str, str] | None = None,
              senses: Senses | None = None, one_form: bool | None = None) -> tuple[dict[str, Any], list[dict]]:
    """The agreed findings of a case told back; the cards change in place only by a doubt. Returns the counts and the
    findings both had missed and both now give (to be checked and coded as any other)."""
    out: dict[str, Any] = {"statements": len(cards), "objections": 0, "confirmed": 0, "left": 0, "added": 0, "missing": []}
    if len(chats) != 2 or not cards:
        return out, []
    got = ask(cards, terms, sections, chats, given, senses)
    out["abbreviations"] = got["abbreviations"]
    if "not_answered" in got:
        return {**out, "not_answered": got["not_answered"]}, []
    out["objections"], out["unanswered"] = len(got["objections"]), got["unanswered"]
    opened, again = [], []
    for n, found in got["objections"].items():
        card = cards[n]
        card[TOLD] = {"said": found["said"], "fields": found["fields"], "others": found["others"], "closed": [],
                      "left": list(found["fields"])}
        if found["others"]:
            card["doubts"] = [*card.get("doubts", []), TOLD]
        fields = [f for f in found["fields"] if f not in card.get("doubts", ())]     # one in doubt already stays so
        if fields:
            opened.append((card, fields))
            again.append({**card, "doubts": fields})
    stubs = [{"name": x["name"], "quote": x["quote"], "doubts": [ONE]} for x in got["missing"]]
    added: list[dict] = []
    if again or stubs:
        prompts = {n: look_prompt("case", sections, again + stubs, (given or {}).get(n, ""), one_form) for n in chats}
        rows = _ask_both(chats, prompts, out)
        for i, (card, fields) in enumerate(opened):
            before = {f: card.get(f) for f in fields}
            for f in fields:
                card[f] = None
            card["doubts"] = [*card["doubts"], *fields]
            now = {n: r[i]["fields"] for n, r in rows.items() if isinstance(r.get(i, {}).get("fields"), dict)}
            closed = _close(card, {"before": before}, now, fields, "case") if len(now) == 2 else []
            card[TOLD]["closed"], card[TOLD]["left"] = closed, [f for f in fields if f not in closed]
        for i, (stub, seen) in enumerate(zip(stubs, got["missing"]), len(again)):
            raw = {n: r.get(i, {}).get("card") for n, r in rows.items()}
            new = {n: read_card(x, "case") for n, x in raw.items() if isinstance(x, dict)}
            if len(new) == 2 and all(same_sentence(x["quote"], stub["quote"]) for x in new.values()):
                card = {**merged([(n, {**x, "quote": stub["quote"]}) for n, x in new.items()], "case"),
                        "paired_by": TOLD}
                if card["category"] == "manifestation":
                    added.append(card)
                continue
            out["missing"].append(seen)     # not read alike by both: for a person, never added
    for n in got["objections"]:
        still = cards[n][TOLD]["left"] or cards[n][TOLD]["others"]
        out["left" if still else "confirmed"] += 1
    out["added"] = len(added)
    return out, added


__all__ = ["ON", "Senses", "TOLD", "ask", "in_two_ways", "read_answer", "tell_back", "told", "told_prompt"]
