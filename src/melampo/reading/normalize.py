"""The code of an agreed reading, given afterwards (25 November 2026).

Only the reading the interpreters agree on is coded, and coding never decides whether they agree (two coders give
the same code to three findings in four: codes that differ often mean the same thing). In order:

1. the thesaurus already holds this label with this description: its concept;
2. the name is HPO's own name or exact synonym of one term: that term;
3. otherwise the candidates sharing content words (the thesaurus's concepts and HPO's phenotypic terms) are shown
   to every interpreter, on its own, with the sentence: the reading is that candidate only when every interpreter
   chooses the same one (entity linking: candidates first, then the decision in context). A publication's finding
   takes only the same meaning, since its choice becomes a label of the thesaurus; a case's finding takes the most
   specific term it is a kind of (13 December 2026), and never writes the thesaurus;
4. otherwise, from a publication, a new concept of the thesaurus; from a patient's document, no concept (the
   finding keeps its words).

A publication's agreed choice becomes a label of the thesaurus, with its sentence and the answers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from .agreement import described, letters
from .thesaurus import Concept, Thesaurus

CANDIDATES = 8
ITEMS = 20          # findings in one question of the codes (23 December 2026)


PHENOTYPIC_ABNORMALITY = "HP:0000118"


class HpoIndex:
    """HPO's terms by their content words (names and exact synonyms), for proposing candidates.

    Only the terms of HPO's "Phenotypic abnormality" branch are candidates (13 December 2026, declared after the
    first review of the whole output: 33 cards of 310 had a code, and the candidates of "distal ileum skip lesion",
    "imaging of left femur" were HPO's modifiers "Distal", "Left", "Right", "Nonprogressive"): a finding of a text
    is never a modifier, a mode of inheritance, a frequency or a blood group, the other branches of HPO."""

    def __init__(self, terms: Any = None):
        self.terms = terms
        self.words: dict[str, set[str]] = {}
        if terms is None:
            return
        for term, name in terms.names.items():
            if not term.startswith("HP:") or not self._phenotype(term):
                continue
            for label in [name] + list(terms.synonyms.get(term, [])):
                for w in letters(label).split():
                    if len(w) > 2:
                        self.words.setdefault(w, set()).add(term)

    def _phenotype(self, term: str) -> bool:
        parents = getattr(self.terms, "parents", None)
        if not parents:                  # a vocabulary without its hierarchy: every term, as before
            return True
        return term == PHENOTYPIC_ABNORMALITY or PHENOTYPIC_ABNORMALITY in self.terms.ancestors(term)

    def find(self, name: str) -> str:
        term = self.terms.find(name, prefix="HP:") if self.terms is not None and name else ""
        return term if term and self._phenotype(term) else ""

    def candidates(self, card: dict, limit: int = CANDIDATES) -> list[tuple[str, str]]:
        if self.terms is None:
            return []
        words = {w for w in letters(f"{card.get('name', '')} {card.get('what', '')}").split() if len(w) > 2}
        count: dict[str, int] = {}
        for w in words:
            for term in self.words.get(w, ()):
                count[term] = count.get(term, 0) + 1
        def score(term: str) -> float:
            theirs = {w for w in letters(self.terms.names[term]).split() if len(w) > 2}
            return count[term] / len(words | theirs) if theirs else 0.0
        best = sorted(count, key=lambda t: (-score(t), t))[:limit]
        return [(t, self.terms.names[t]) for t in best]


# (22 December 2026) the interpreters choose among the terms of HPO, not only among the candidates sharing words:
# when none of the candidates is right, each names the term it knows; Melampo only checks that the term exists in
# HPO and is a phenotypic abnormality, and the code stands when every interpreter gives the same term. Without a
# term the finding keeps its words. Off until measured (VALIDATION, "The interpreters choose the term").
PROPOSE_TERMS = False


def choice_prompt(context: str, items: list[tuple[dict, list[str]]], propose: bool = False) -> str:
    """One question for a whole text: every agreed finding still without a code, with its sentence and its
    candidates (25 November 2026, declared after the sixth run: one question per finding took 148 questions);
    with ``propose``, also the term the interpreter knows when no candidate is right."""
    where = "a document of one patient" if context == "case" else "a medical publication"
    blocks = []
    for i, (card, options) in enumerate(items, 1):
        lines = "\n".join(f"   {k}. {o}" for k, o in enumerate(options, 1)) or "   (no candidates)"
        blocks.append(f"{i}. Sentence: \"{card.get('quote', '')}\"\n   Finding: "
                      f"{json.dumps(described(card, context), ensure_ascii=False)}\n{lines}")
    if context == "case":
        # 13 December 2026: a finding of a case is coded by the most specific term it is a kind of -- "right
        # internal carotid artery occlusion" is a "Carotid artery occlusion" -- as phenotypes are annotated; the
        # first run asked for "the same meaning" and coded 33 cards of 310, the terms of HPO being more general than
        # the findings of a report. A broader term is true of the finding; a narrower or a related one is not. The
        # second run (13 December) coded "descended cerebellar tonsils" (below a mass, "no frank herniation") as a
        # "Chiari malformation" and four tendons "not visualized" as a "Tendon rupture", both interpreters alike:
        # what a sign may point to is not a kind of the sign.
        ask = ("which of its candidates is this finding, or the most specific candidate it is a kind of (\"right "
               "internal carotid artery occlusion\" is a \"Carotid artery occlusion\"; never a narrower one, never "
               "one only related to it, never one of another part of the body, never a disease or a cause the "
               "finding may point to: a sign is not what it may be a sign of)?")
    else:
        ask = ("which of its candidates is the same finding, the same thing with the same meaning (not a broader, "
               "narrower or related one)?")
    if not propose:
        return (f"Findings agreed by two readers in sentences of {where}. For each, {ask}\n\n"
                + "\n\n".join(blocks) + "\n\n"
                "Answer only JSON: [{\"item\": 1, \"same\": the number of the candidate, or null when none is}, ...]")
    kind = ("the term that is this finding, or the most specific term it is a kind of" if context == "case"
            else "the term that is the same finding, with the same meaning")
    return (f"Findings agreed by two readers in sentences of {where}. For each, {ask} When none of the candidates "
            f"is right, give {kind}, from the \"Phenotypic abnormality\" branch of the Human Phenotype Ontology, as "
            "you know it, with its identifier and its name; give none when you do not know one for certain.\n\n"
            + "\n\n".join(blocks) + "\n\n"
            "Answer only JSON: [{\"item\": 1, \"same\": the number of the candidate, or null, \"term\": "
            "\"HP:0000000 Name\" only when \"same\" is null and you know the term, else null}, ...]")


def read_terms(answer: str, size: int) -> dict[int, str]:
    """Each item's proposed term as written (``"term"``), when the item chose no candidate."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    m = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        rows = []
    out: dict[int, str] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            i = int(row.get("item")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < size and i not in out and isinstance(row.get("term"), str) and row["term"].strip():
            out[i] = row["term"].strip()
    return out


def verified(hpo: "HpoIndex", term: str) -> str:
    """The HPO identifier of a proposed term when it exists and is a phenotypic abnormality: by its identifier,
    whose name the proposal must carry (an identifier with another name is refused), else by its exact name."""
    if hpo is None or hpo.terms is None or not term:
        return ""
    m = re.search(r"HP[:_](\d{7})", term)
    if m:
        code = f"HP:{m.group(1)}"
        if code not in hpo.terms.names or not hpo._phenotype(code):
            return ""
        name = letters(term[m.end():]).strip()
        known = {letters(x).strip() for x in [hpo.terms.names[code]] + list(hpo.terms.synonyms.get(code, []))}
        return code if not name or name in known else ""
    return hpo.find(term)


def read_choices(answer: str, sizes: list[int], key: str = "same") -> dict[int, int | None]:
    """Each item's chosen number (``key``), or None; an item answered twice keeps its first answer."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    m = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        rows = []
    out: dict[int, int | None] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            i = int(row.get("item")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= i < len(sizes) or i in out:
            continue
        k = row.get(key)
        out[i] = int(k) if isinstance(k, int) and 1 <= k <= sizes[i] else None
    return out


def _add(thesaurus: Thesaurus, concept: Concept, card: dict, evidence: dict) -> None:
    """Every interpreter's label of the agreed reading becomes a label of the concept."""
    names = [card.get("name", "")] + list((card.get("labels") or {}).values()) + [
        x.get("name", "") for x in card.get("also_named") or []]
    for name in dict.fromkeys(names):
        if name:
            thesaurus.add(concept, {**card, "name": name}, evidence)


def normalize_all(cards: list[dict], context: str, hpo: HpoIndex, thesaurus: Thesaurus,
                  ask: Callable[[str, str], str] | None, readers: list[str], evidence: dict | None = None,
                  asked: list | None = None, propose: bool | None = None) -> list[dict]:
    """The concept of each agreed card of one text: ``{"concept": id or "", "code": HPO id or "", "how": ...}``.
    The thesaurus and HPO's exact names first; the rest in one question per interpreter for the whole text. Only
    a publication's reading (``context == "publication"``) writes to the thesaurus."""
    write = context == "publication"
    propose = PROPOSE_TERMS if propose is None else propose
    out: list[dict | None] = [None] * len(cards)
    pending: list[tuple[int, list[tuple[str, str, str]]]] = []
    for n, card in enumerate(cards):
        ev = {**(evidence or {}), "quote": card.get("quote", ""), "readers": readers}
        found = thesaurus.find(card)
        if found is not None:
            out[n] = {"concept": found.id, "code": found.code, "how": "thesaurus"}
            continue
        code = hpo.find(card.get("name", ""))
        if code:
            concept = thesaurus.by_code(code) or Concept(code, hpo.terms.names.get(code, card.get("name", "")), code)
            if write:
                _add(thesaurus, concept, card, {**ev, "how": "hpo_name"})
            out[n] = {"concept": concept.id, "code": code, "how": "hpo_name"}
            continue
        options: list[tuple[str, str, str]] = []
        for concept in thesaurus.candidates(card):
            options.append((concept.id, concept.code, concept.name + (f" ({concept.code})" if concept.code else "")))
        for term, name in hpo.candidates(card):
            if not any(o[1] == term for o in options):
                options.append((term, term, f"{name} ({term})"))
        if options or propose:
            pending.append((n, options[:CANDIDATES]))
    # (23 December 2026) at most ITEMS findings in one question: a GeneReviews chapter's 80 findings in one
    # question ran out of room ("length") with their reasoning
    for start in range(0, len(pending) if ask is not None else 0, ITEMS):
        _choose(pending[start:start + ITEMS], cards, context, hpo, thesaurus, ask, readers, evidence, asked,
                propose, write, out)
    for n, card in enumerate(cards):
        if out[n] is None:
            if write:
                concept = thesaurus.new(card)
                _add(thesaurus, concept, card, {**(evidence or {}), "quote": card.get("quote", ""),
                                                "readers": readers, "how": "new"})
                out[n] = {"concept": concept.id, "code": "", "how": "new"}
            else:
                out[n] = {"concept": "", "code": "", "how": "none"}
    return out  # type: ignore[return-value]


def _choose(pending, cards, context, hpo, thesaurus, ask, readers, evidence, asked, propose, write, out) -> None:
    """One question per interpreter for some findings of a text; each chosen (or proposed) code into ``out``."""
    if pending:
        prompt = choice_prompt(context, [(cards[n], [o[2] for o in opts]) for n, opts in pending], propose)
        sizes = [len(opts) for _, opts in pending]
        try:
            raw = {r: ask(r, prompt) for r in readers}
        except RuntimeError as error:
            # (24 December 2026) a question out of room ("length") is asked again in two halves; a single finding
            # still out of room keeps its words, and is counted
            if "length" not in str(error):
                raise
            if len(pending) == 1:
                if asked is not None:
                    asked.append({"choices": 1, "out_of_room": True})
                return
            half = len(pending) // 2
            for part in (pending[:half], pending[half:]):
                _choose(part, cards, context, hpo, thesaurus, ask, readers, evidence, asked, propose, write, out)
            return
        answers = {r: read_choices(raw[r], sizes) for r in readers}
        terms = {r: read_terms(raw[r], len(pending)) if propose else {} for r in readers}
        if asked is not None:
            asked.append({"choices": len(pending), "answers": {r: len(a) for r, a in answers.items()}})
        for k, (n, opts) in enumerate(pending):
            chosen = {answers[r].get(k) for r in readers}
            if propose and not (len(chosen) == 1 and None not in chosen):
                # each interpreter's code: its candidate's, or the term it named, checked in HPO; the same code
                # from every interpreter stands
                codes = set()
                for r in readers:
                    c = answers[r].get(k)
                    codes.add(opts[c - 1][1] if c else verified(hpo, terms[r].get(k, "")))
                if len(codes) == 1 and "" not in codes:
                    code = codes.pop()
                    concept = thesaurus.by_code(code) or Concept(code, hpo.terms.names.get(code, code), code)
                    if write:
                        _add(thesaurus, concept, cards[n], {**(evidence or {}), "quote": cards[n].get("quote", ""),
                                                            "readers": readers, "how": "proposed_in_context",
                                                            "terms": {r: terms[r].get(k) for r in readers}})
                    out[n] = {"concept": concept.id, "code": code, "how": "proposed_in_context"}
                continue
            if len(chosen) == 1 and None not in chosen:
                cid, code, shown = opts[chosen.pop() - 1]
                concept = thesaurus.concepts.get(cid) or Concept(cid, shown.rsplit(" (", 1)[0], code)
                if write:
                    _add(thesaurus, concept, cards[n], {**(evidence or {}), "quote": cards[n].get("quote", ""),
                                                        "readers": readers, "how": "chosen_in_context",
                                                        "answers": {r: answers[r].get(k) for r in readers}})
                out[n] = {"concept": concept.id, "code": code,
                          "how": "chosen_in_context" if write else "kind_of_in_context"}


def normalize(card: dict, context: str, hpo: HpoIndex, thesaurus: Thesaurus,
              ask: Callable[[str, str], str] | None, readers: list[str], evidence: dict | None = None,
              asked: list | None = None) -> dict:
    """The concept of one agreed card (``normalize_all`` of one card)."""
    return normalize_all([card], context, hpo, thesaurus, ask, readers, evidence, asked)[0]


__all__ = ["HpoIndex", "PROPOSE_TERMS", "choice_prompt", "normalize", "normalize_all", "read_choices", "read_terms",
           "verified"]
