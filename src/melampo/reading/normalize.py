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
   With ``TERM_AND_STATE`` (29 December 2026, off until measured) the same answer says, of a case's finding, whether
   the patient has what the term names;
   With the whole document in the question (``every``, 31 December 2026, ``reader.IN_DOCUMENT``, off until measured) 1
   and 2 too are put to the interpreters: a label or a name is matched by its letters, without the context
   ("weakness", a synonym of Asthenia, where the note speaks of the muscles). What they gave stands among the
   candidates and is changed only when every interpreter chooses the same other one: never lost;
4. a case's finding still without a code is looked up under the names a clinician would use, and the interpreters
   choose again among the terms found (``SEARCH_NAMES``, off until measured);
5. otherwise, from a publication, a new concept of the thesaurus; from a patient's document, no concept (the
   finding keeps its words).

A publication's agreed choice becomes a label of the thesaurus, with its sentence and the answers.

Removed on 29 December 2026, their criterion not passed (VALIDATION, "The codes in context"): the risky synonyms, the
candidates of the whole card, the directive on the findings stated absent.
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
# (29 December 2026) off until measured. The term and whether the patient has what it names, decided together, in one
# answer, reading the sentence, the whole card and the manual. Until then the question asked for the term alone and the
# state stayed on the card, written for the card's own words: a negative result, read rightly as "negative, present",
# given the term of the positivity it denies, entered the case as a positivity the patient has. The proposition is the
# term with its state (Kintsch 1998, chapter 3: a negation belongs to the predicate). No example is given.
TERM_AND_STATE = False
TOGETHER = (" Decide with it, in the same answer, whether the patient has what that candidate names, as the sentence "
            "says: present, absent or uncertain. The state is said of the candidate as it is named, not of the "
            "finding's own words: read the sentence and the whole finding, understand what is stated and what is "
            "denied, then say both. A finding the patient does not have is still coded, by the term of what the "
            "patient does not have, absent. A candidate that names something else than what the sentence affirms or "
            "denies is not the finding, whatever its state.")
STATES = ("present", "absent", "uncertain")
# (28 December 2026; a reserve since 29 December) off until measured. How to look a finding up: only for a finding
# of a case left without a code by everything above, each interpreter writes up to three names under which a clinician
# would look it up in HPO; HPO is searched for those names, and the interpreters choose among the terms found with the
# same question as before. A name only searches, it is never a code; a code given above is never asked again, so
# never lost. (As first measured, its names joined the first question: 34 won, 26 lost, 18 of them codes of today
# dropped or changed.)
SEARCH_NAMES = False
SEARCH = ("Findings agreed by two readers in sentences of a patient's case. For each, write up to three names "
          "under which a clinician would look it up in the Human Phenotype Ontology, among its phenotypic "
          "abnormalities: the clinical names of the abnormality, in English. A finding stated absent or uncertain "
          "is looked up as the finding itself. Write no name for a finding that is no abnormality.")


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
        return self.named_like(f"{card.get('name', '')} {card.get('what', '')}", limit)

    def named_like(self, text: str, limit: int = CANDIDATES) -> list[tuple[str, str]]:
        """The terms sharing words with ``text``, the closest first."""
        if self.terms is None:
            return []
        words = {w for w in letters(text).split() if len(w) > 2}
        count: dict[str, int] = {}
        for w in words:
            for term in self.words.get(w, ()):
                count[term] = count.get(term, 0) + 1
        def score(term: str) -> float:
            theirs = {w for w in letters(self.terms.names[term]).split() if len(w) > 2}
            return count[term] / len(words | theirs) if theirs else 0.0
        best = sorted(count, key=lambda t: (-score(t), t))[:limit]
        return [(t, self.terms.names[t]) for t in best]


def choice_prompt(context: str, items: list[tuple[dict, list[str]]], together: bool | None = None,
                  manual: str = "") -> str:
    """One question for a whole text: every agreed finding still without a code, with its sentence and its
    candidates (25 November 2026, declared after the sixth run: one question per finding took 148 questions).
    ``together``: the state asked with the term (None: as ``TERM_AND_STATE``), the manual before the question."""
    where = "a document of one patient" if context == "case" else "a medical publication"
    blocks = []
    for i, (card, options) in enumerate(items, 1):
        lines = "\n".join(f"   {k}. {o}" for k, o in enumerate(options, 1))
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
    both = with_state(context, together)
    before = ("How a sentence states what it states (what the sources say; a rule of reading, not a reading of these "
              f"sentences):\n{manual.strip()}\n\n" if both and manual else "")
    form = ('{"item": 1, "same": the number of the candidate, or null when none is, "state": "present", "absent" or '
            '"uncertain", or null when none is}' if both
            else '{"item": 1, "same": the number of the candidate, or null when none is}')
    return (f"{before}Findings agreed by two readers in sentences of {where}. For each, {ask}"
            + (TOGETHER if both else "") + "\n\n" + "\n\n".join(blocks) + f"\n\nAnswer only JSON: [{form}, ...]")


def with_state(context: str, together: bool | None) -> bool:
    return context == "case" and (TERM_AND_STATE if together is None else together)


def read_states(answer: str, size: int) -> dict[int, str]:
    """Each item's state ("" when it is none of the three), an item answered twice keeping its first answer."""
    out: dict[int, str] = {}
    for row in _rows(answer):
        i = row.get("item")
        if isinstance(i, int) and 1 <= i <= size and i - 1 not in out:
            state = str(row.get("state") or "").strip().lower()
            out[i - 1] = state if state in STATES else ""
    return out


def _rows(answer: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S)
    m = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [x for x in rows if isinstance(x, dict)] if isinstance(rows, list) else []


def read_choices(answer: str, sizes: list[int], key: str = "same") -> dict[int, int | None]:
    """Each item's chosen number (``key``), or None; an item answered twice keeps its first answer."""
    out: dict[int, int | None] = {}
    for row in _rows(answer):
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
                  asked: list | None = None, together: bool | None = None, search: bool | None = None,
                  manual: str = "", every: bool = False) -> list[dict]:
    """The concept of each agreed card of one text: ``{"concept": id or "", "code": HPO id or "", "how": ...}``.
    The thesaurus and HPO's exact names first; the rest in one question per interpreter for the whole text. Only
    a publication's reading (``context == "publication"``) writes to the thesaurus. With ``together`` (None: as
    ``TERM_AND_STATE``) a code chosen in context has a ``state`` too, said of the term: the one both interpreters
    gave, "" when they differ (the term stays, its state is a doubt). With ``search`` (None: as ``SEARCH_NAMES``)
    what is still without a code is looked up under other names (``how``: "found_by_name"). With ``every``, in a case,
    a code given by a label or a name is asked too, and kept unless every interpreter chooses the same other term."""
    write = context == "publication"
    out: list[dict | None] = [None] * len(cards)
    pending: list[tuple[int, list[tuple[str, str, str]]]] = []
    for n, card in enumerate(cards):
        ev = {**(evidence or {}), "quote": card.get("quote", ""), "readers": readers}
        found = thesaurus.find(card)
        options: list[tuple[str, str, str]] = []
        code = "" if found is not None else hpo.find(card.get("name", ""))
        if found is not None:
            out[n] = {"concept": found.id, "code": found.code, "how": "thesaurus"}
            options.append((found.id, found.code, found.name + (f" ({found.code})" if found.code else "")))
        elif code:
            concept = thesaurus.by_code(code) or Concept(code, hpo.terms.names.get(code, card.get("name", "")), code)
            if write:
                _add(thesaurus, concept, card, {**ev, "how": "hpo_name"})
            out[n] = {"concept": concept.id, "code": code, "how": "hpo_name"}
            options.append((concept.id, code, f"{hpo.terms.names.get(code, concept.name)} ({code})"))
        if out[n] is not None and (write or not every):
            continue
        given = {options[0][0], options[0][1]} - {""} if options else set()
        for concept in thesaurus.candidates(card):
            if concept.id in given or concept.code in given:
                continue
            options.append((concept.id, concept.code, concept.name + (f" ({concept.code})" if concept.code else "")))
        for term, name in hpo.candidates(card):
            if not any(o[1] == term for o in options):
                options.append((term, term, f"{name} ({term})"))
        pending.append((n, options[:CANDIDATES]))
    chosen = _Choice(cards, context, thesaurus, ask, readers, evidence, asked, write, out, together, manual)
    # (23 December 2026) at most ITEMS findings in one question: a GeneReviews chapter's 80 findings in one
    # question ran out of room ("length") with their reasoning
    chosen.all([(n, options) for n, options in pending if options],
               "chosen_in_context" if write else "kind_of_in_context")
    if context == "case" and ask is not None and (SEARCH_NAMES if search is None else search):
        left = [(n, options) for n, options in pending if out[n] is None]      # the reserve: only what has no code
        names: dict[int, list[str]] = {}
        for start in range(0, len(left), ITEMS):
            _names([n for n, _ in left[start:start + ITEMS]], cards, ask, readers, names, asked)
        chosen.all([(n, found) for n, options in left if (found := _looked_up(names.get(n, []), options, hpo))],
                   "found_by_name")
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


def _looked_up(names: list[str], options: list, hpo: HpoIndex) -> list[tuple[str, str, str]]:
    """The terms HPO has under some names: those called so first, then the closest of each name in turn (every name
    has its own); none already refused in the first question."""
    exact = [(code, hpo.terms.names.get(code, code)) for name in names if (code := hpo.find(name))]
    near = [hpo.named_like(name, CANDIDATES) for name in names]
    turns = [row[k] for k in range(CANDIDATES) for row in near if k < len(row)]
    refused, out = {o[1] for o in options}, []
    for term, label in exact + turns:
        if term not in refused:
            refused.add(term)
            out.append((term, term, f"{label} ({term})"))
    return out[:CANDIDATES]


def read_names(answer: str, size: int) -> dict[int, list[str]]:
    """``[{"item": n, "names": [...]}, ...]`` -> item -> names (at most three)."""
    start, end = answer.find("["), answer.rfind("]")
    try:
        data = json.loads(answer[start:end + 1]) if start >= 0 < end else []
    except ValueError:
        return {}
    out: dict[int, list[str]] = {}
    for x in data if isinstance(data, list) else []:
        if isinstance(x, dict) and isinstance(x.get("item"), int) and 1 <= x["item"] <= size:
            names = [str(v).strip() for v in (x.get("names") or []) if isinstance(v, str) and str(v).strip()]
            if names:
                out[x["item"]] = names[:3]
    return out


def _names(indexes: list[int], cards: list[dict], ask, readers: list[str], names: dict, asked) -> None:
    """The names each interpreter would look the findings up under, pooled; a question out of room asked again
    in two halves."""
    if not indexes:
        return
    items = "\n\n".join(f"{k}. Sentence: \"{cards[n].get('quote', '')}\"\n   Finding: {json.dumps(described(cards[n], 'case'), ensure_ascii=False)}"
                         for k, n in enumerate(indexes, start=1))
    prompt = (f"{SEARCH}\n\n{items}\n\nAnswer only JSON: "
              '[{"item": 1, "names": ["a name", "another"]}, ...]')
    try:
        raw = {r: ask(r, prompt) for r in readers}
    except RuntimeError as error:
        if "length" not in str(error) or len(indexes) == 1:
            if "length" not in str(error):
                raise
            return
        half = len(indexes) // 2
        _names(indexes[:half], cards, ask, readers, names, asked)
        _names(indexes[half:], cards, ask, readers, names, asked)
        return
    for r in readers:
        for k, got in read_names(raw[r], len(indexes)).items():
            pool = names.setdefault(indexes[k - 1], [])
            pool += [x for x in got if x.lower() not in {y.lower() for y in pool}]
    if asked is not None:
        asked.append({"names": len(indexes), "of": {n: names.get(n, []) for n in indexes}})


class _Choice:
    """The question of the candidates, asked for the findings of a text; each chosen code into ``out``."""

    def __init__(self, cards, context, thesaurus, ask, readers, evidence, asked, write, out, together, manual):
        self.cards, self.context, self.thesaurus, self.ask, self.readers = cards, context, thesaurus, ask, readers
        self.evidence, self.asked, self.write, self.out = evidence, asked, write, out
        self.together, self.manual = with_state(context, together), manual

    def all(self, pending, how: str) -> None:
        for start in range(0, len(pending) if self.ask is not None else 0, ITEMS):
            self.some(pending[start:start + ITEMS], how)

    def some(self, pending, how: str) -> None:
        """One question per interpreter for some findings."""
        cards, readers, asked = self.cards, self.readers, self.asked
        prompt = choice_prompt(self.context, [(cards[n], [o[2] for o in opts]) for n, opts in pending],
                               self.together, self.manual)
        sizes = [len(opts) for _, opts in pending]
        try:
            raw = {r: self.ask(r, prompt) for r in readers}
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
                self.some(part, how)
            return
        answers = {r: read_choices(raw[r], sizes) for r in readers}
        states = {r: read_states(raw[r], len(pending)) if self.together else {} for r in readers}
        if asked is not None:
            # each interpreter's choice for each finding ("" for none), for a bench that looks for the cause of a
            # finding left without a code (28 December 2026)
            asked.append({"choices": len(pending), "answers": {r: len(a) for r, a in answers.items()}, "how": how,
                          "findings": [{"card": n, "candidates": [o[1] or o[0] for o in opts],
                                        "picks": {r: (opts[answers[r][k] - 1][1] or opts[answers[r][k] - 1][0])
                                                  if answers[r].get(k) else "" for r in readers},
                                        **({"states": {r: states[r].get(k, "") for r in readers}}
                                           if self.together else {})}
                                       for k, (n, opts) in enumerate(pending)]})
        for k, (n, opts) in enumerate(pending):
            chosen = {answers[r].get(k) for r in readers}
            if len(chosen) != 1 or None in chosen:
                continue
            cid, code, shown = opts[chosen.pop() - 1]
            before = self.out[n]
            if before is not None and cid == before["concept"]:      # the code its name gave, confirmed in the document
                before["in_the_document"] = True
                continue
            concept = self.thesaurus.concepts.get(cid) or Concept(cid, shown.rsplit(" (", 1)[0], code)
            if self.write:
                _add(self.thesaurus, concept, cards[n], {**(self.evidence or {}), "quote": cards[n].get("quote", ""),
                                                         "readers": readers, "how": how,
                                                         "answers": {r: answers[r].get(k) for r in readers}})
            self.out[n] = {"concept": concept.id, "code": code, "how": how,
                           **({"instead_of": before["code"] or before["concept"]} if before is not None else {})}
            if self.together:
                said = {states[r].get(k, "") for r in readers}
                self.out[n]["state"] = said.pop() if len(said) == 1 else ""


def normalize(card: dict, context: str, hpo: HpoIndex, thesaurus: Thesaurus,
              ask: Callable[[str, str], str] | None, readers: list[str], evidence: dict | None = None,
              asked: list | None = None) -> dict:
    """The concept of one agreed card (``normalize_all`` of one card)."""
    return normalize_all([card], context, hpo, thesaurus, ask, readers, evidence, asked)[0]


__all__ = ["HpoIndex", "choice_prompt", "normalize", "normalize_all", "read_choices", "read_states"]
