"""The code of an agreed reading, given afterwards (25 November 2026).

Only the reading the interpreters agree on is coded, and coding never decides whether they agree (two coders give
the same code to three findings in four: codes that differ often mean the same thing). In order:

1. the thesaurus already holds this label with this description: its concept;
2. the name is HPO's own name or exact synonym of one term: that term (with ``RISKY_SYNONYMS``, 25 December 2026,
   not an exact synonym whose words HPO also uses for terms outside its branch: its term is the first candidate of 3);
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
# (25 December 2026) off until measured: an exact synonym whose words HPO also uses for terms outside its branch
# ("weakness", exact synonym of Asthenia, also in Muscle weakness, Facial weakness) is not taken as certain: its term
# becomes the first candidate and the interpreters choose reading the sentence. As in comprehension: every meaning
# of a word is first activated, the context then selects (Swinney 1979; Kintsch 1998, 5.1.2)
RISKY_SYNONYMS = False
# (28 December 2026) off until measured. A finding stated absent or uncertain is coded as the finding itself: in the
# measure of the risky synonyms, "without eosinophilia" and "no muscle atrophy" were left without a code by both
# interpreters with the right term among the candidates (Increased total eosinophil count): the question asks which
# candidate "is this finding", and an absent finding did not seem to be "eosinophilia". Its state stays on the card.
STATED_FINDING = False
STATED = (" A finding stated absent or uncertain is coded as the finding itself: its state stays on the card "
          "(\"without eosinophilia\" is coded as the eosinophilia that is absent).")
# (28 December 2026) off until measured. The candidates of the whole card too: after today's (name and what), those
# of the text's own words and the site, up to as many again. An interpreter wrote "progressive generalized weakness"
# as the name "weakness" and the site "generalized", and "Generalized muscle weakness" was not among the candidates;
# the whole card alone loses today's (Muscle weakness, Hemiparesis for "right-sided weakness").
WHOLE_CARD = False
# (28 December 2026) off until measured. The interpreters say how to look a finding up: each writes, for the findings
# HPO's exact names did not code, up to three names under which a clinician would look it up in HPO; the candidates
# of those names (their exact term first) join today's, and the interpreters then choose among HPO's terms as today.
# A name only searches, it is never a code. In the measure of the codes in context, of 30 findings of the patients
# left without a code the right term was mostly not among the 8 candidates sharing words with the card ("secondary
# epilepsy": Secondary hyperparathyroidism, not Seizure; "semicoma": Hyperkalemia, not Stupor).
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

    def risky(self, name: str, code: str) -> bool:
        """``name`` is an exact synonym of ``code`` (no term's own name) whose words HPO also uses, whole, in the name
        of a phenotypic term neither above nor below ``code``: the words alone do not say which term."""
        if self.terms is None or not code:
            return False
        if getattr(self, "_risky", None) is None:
            self._risky = self._risky_synonyms()
        return self._risky.get(letters(name)) == code

    def _risky_synonyms(self) -> dict[str, str]:
        names: dict[str, str] = {}
        by_word: dict[str, set[str]] = {}
        for term, name in self.terms.names.items():
            if term.startswith("HP:") and self._phenotype(term):
                names[term] = letters(name)
                for w in set(names[term].split()):
                    by_word.setdefault(w, set()).add(term)
        own = set(names.values())
        out: dict[str, str] = {}
        for term in names:
            for synonym in self.terms.synonyms.get(term, []):
                label = letters(synonym)
                if not label or label in own:
                    continue
                pool = set.intersection(*[by_word.get(w, set()) for w in label.split()])
                above = set(self.terms.ancestors(term))
                if any(o != term and o not in above and term not in self.terms.ancestors(o)
                       and f" {label} " in f" {names[o]} " for o in pool):
                    out[label] = term
        return out

    def _phenotype(self, term: str) -> bool:
        parents = getattr(self.terms, "parents", None)
        if not parents:                  # a vocabulary without its hierarchy: every term, as before
            return True
        return term == PHENOTYPIC_ABNORMALITY or PHENOTYPIC_ABNORMALITY in self.terms.ancestors(term)

    def find(self, name: str) -> str:
        term = self.terms.find(name, prefix="HP:") if self.terms is not None and name else ""
        return term if term and self._phenotype(term) else ""

    def candidates(self, card: dict, limit: int = CANDIDATES, whole: bool | None = None) -> list[tuple[str, str]]:
        if self.terms is None:
            return []
        out = self._candidates(f"{card.get('name', '')} {card.get('what', '')}", limit)
        if WHOLE_CARD if whole is None else whole:     # today's candidates, then those of the whole card
            more = self._candidates(f"{card.get('name', '')} {card.get('what', '')} {card.get('words', '')} "
                                    f"{card.get('site', '')}", limit)
            out += [x for x in more if x not in out]
        return out

    def _candidates(self, text: str, limit: int) -> list[tuple[str, str]]:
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


def choice_prompt(context: str, items: list[tuple[dict, list[str]]], stated: bool | None = None) -> str:
    """One question for a whole text: every agreed finding still without a code, with its sentence and its
    candidates (25 November 2026, declared after the sixth run: one question per finding took 148 questions)."""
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
    if context == "case" and (STATED_FINDING if stated is None else stated):
        ask += STATED
    return (f"Findings agreed by two readers in sentences of {where}. For each, {ask}\n\n"
            + "\n\n".join(blocks) + "\n\n"
            "Answer only JSON: [{\"item\": 1, \"same\": the number of the candidate, or null when none is}, ...]")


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
                  asked: list | None = None, risky: bool | None = None, stated: bool | None = None,
                  whole: bool | None = None, search: bool | None = None) -> list[dict]:
    """The concept of each agreed card of one text: ``{"concept": id or "", "code": HPO id or "", "how": ...}``.
    The thesaurus and HPO's exact names first; the rest in one question per interpreter for the whole text. Only
    a publication's reading (``context == "publication"``) writes to the thesaurus."""
    write = context == "publication"
    out: list[dict | None] = [None] * len(cards)
    pending: list[tuple[int, list[tuple[str, str, str]]]] = []
    for n, card in enumerate(cards):
        ev = {**(evidence or {}), "quote": card.get("quote", ""), "readers": readers}
        found = thesaurus.find(card)
        if found is not None:
            out[n] = {"concept": found.id, "code": found.code, "how": "thesaurus"}
            continue
        code = hpo.find(card.get("name", ""))
        first: list[tuple[str, str, str]] = []
        if code and (RISKY_SYNONYMS if risky is None else risky) and hpo.risky(card.get("name", ""), code):
            first, code = [(code, code, f"{hpo.terms.names.get(code, code)} ({code})")], ""
        if code:
            concept = thesaurus.by_code(code) or Concept(code, hpo.terms.names.get(code, card.get("name", "")), code)
            if write:
                _add(thesaurus, concept, card, {**ev, "how": "hpo_name"})
            out[n] = {"concept": concept.id, "code": code, "how": "hpo_name"}
            continue
        options: list[tuple[str, str, str]] = list(first)
        for concept in thesaurus.candidates(card):
            if any(o[1] and o[1] == concept.code for o in options):
                continue
            options.append((concept.id, concept.code, concept.name + (f" ({concept.code})" if concept.code else "")))
        for term, name in hpo.candidates(card, whole=whole):
            if not any(o[1] == term for o in options):
                options.append((term, term, f"{name} ({term})"))
        pending.append((n, options))
    cap = 2 * CANDIDATES if (WHOLE_CARD if whole is None else whole) else CANDIDATES
    if context == "case" and ask is not None and (SEARCH_NAMES if search is None else search):
        cap = 3 * CANDIDATES            # today's, and those of up to three names (CANDIDATES // 2 each)
        names: dict[int, list[str]] = {}
        for start in range(0, len(pending), ITEMS):
            _names([n for n, _ in pending[start:start + ITEMS]], cards, ask, readers, names, asked)
        for k, (n, options) in enumerate(pending):
            exact, near = [], []
            for name in names.get(n, []):
                code = hpo.find(name)
                if code and hpo._phenotype(code):
                    exact.append((code, code, f"{hpo.terms.names.get(code, code)} ({code})"))
                near += [(t, t, f"{label} ({t})") for t, label in hpo._candidates(name, CANDIDATES // 2)]
            head = first_of(options, hpo, cards[n], risky)     # a risky synonym's term stays first, then the
            merged: list[tuple[str, str, str]] = []             # exact terms of the names, today's, the names'
            for option in head + exact + options + near:
                if not any((o[1] or o[0]) == (option[1] or option[0]) for o in merged):
                    merged.append(option)
            pending[k] = (n, merged)
    pending = [(n, options[:cap]) for n, options in pending if options]
    # (23 December 2026) at most ITEMS findings in one question: a GeneReviews chapter's 80 findings in one
    # question ran out of room ("length") with their reasoning
    for start in range(0, len(pending) if ask is not None else 0, ITEMS):
        _choose(pending[start:start + ITEMS], cards, context, thesaurus, ask, readers, evidence, asked, write, out,
                stated)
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


def first_of(options: list, hpo: HpoIndex, card: dict, risky: bool | None) -> list:
    """The risky synonym's term, when it heads the options."""
    code = hpo.find(card.get("name", ""))
    if code and options and options[0][1] == code and (RISKY_SYNONYMS if risky is None else risky):
        return options[:1]
    return []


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
        asked.append({"names": len(indexes)})


def _choose(pending, cards, context, thesaurus, ask, readers, evidence, asked, write, out, stated=None) -> None:
    """One question per interpreter for some findings of a text; each chosen code into ``out``."""
    if not pending:
        return
    prompt = choice_prompt(context, [(cards[n], [o[2] for o in opts]) for n, opts in pending], stated)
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
            _choose(part, cards, context, thesaurus, ask, readers, evidence, asked, write, out, stated)
        return
    answers = {r: read_choices(raw[r], sizes) for r in readers}
    if asked is not None:
        # each interpreter's choice for each finding ("" for none), for a bench that looks for the cause of a finding
        # left without a code (28 December 2026)
        asked.append({"choices": len(pending), "answers": {r: len(a) for r, a in answers.items()},
                      "findings": [{"card": n, "candidates": [o[1] or o[0] for o in opts],
                                    "picks": {r: (opts[answers[r][k] - 1][1] or opts[answers[r][k] - 1][0])
                                              if answers[r].get(k) else "" for r in readers}}
                                   for k, (n, opts) in enumerate(pending)]})
    for k, (n, opts) in enumerate(pending):
        chosen = {answers[r].get(k) for r in readers}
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


__all__ = ["HpoIndex", "choice_prompt", "normalize", "normalize_all", "read_choices"]
