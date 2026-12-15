"""The atlas of the body structures and the context of a report (15 December 2026: from ``memory.finding_owner``,
the reader before the one procedure, removed the same day; what the one procedure uses of it stays here).

* ``Anatomy``: the names of body structures, from the linker's lexicon (English and Italian) and UBERON, with
  UBERON's ``part_of``/``is_a``: the interpreters' atlas (``reading.knowledge``);
* ``report_context``: what a radiologist knows of the report before a sentence (the exam, the section, the
  conclusion, the sentence before).
"""

from __future__ import annotations

import contextvars
import json
import re
from pathlib import Path
from typing import Any

LEXICON = Path(__file__).resolve().parents[3] / "data" / "linking" / "anatomy_lexicon.json"
# Names too general to say which structure a clause describes ("wall", "body", "area", "lobe" alone).
_GENERIC = frozenset("""
body wall part region zone side tissue organ structure system area portion segment lobe cavity space line surface
layer cell cells node nodes margin edge apex base tip lumen content contents floor roof level course branch
branches vessel vessels duct ducts gland glands muscle muscles bone bones joint joints fat skin soft blood mantle
projection chest thorax abdomen pelvis head neck trunk limb
segmento lobo parete corpo area regione zona porzione parte polo base apice sede livello torace addome bacino
""".split())
# UBERON's organ subsets also hold kinds of organ ("compound organ", "trunk region element"): two structures that
# share only such a kind are not parts of one organ.
_KIND_OF_ORGAN = re.compile(r"\b(element|organ|viscus|genitalia)\b|^(exocrine|endocrine|reproductive|digestive system) gland$"
                            r"|^skeletal joint$|^skin of body$")
_WORD = re.compile(r"[A-Za-zÀ-ÿ']+")
EMBRYONIC = "UBERON:0002050"          # embryonic structure
# A report about development (9 November 2026): an obstetric or fetal exam, a pregnancy, a gestational age. Only
# then does a name with a sense of the body formed and one of the embryo ("aortic arch": the arch of the aorta, or
# the pharyngeal arch artery of the embryo) recall the embryo's too. Words of the exam, not of a finding
_DEVELOPMENT = re.compile(
    r"\b(obstetric\w*|ostetric\w*|fetal|fetus|foetal|foetus|fetale|fetali|feto|embryo\w*|embrion\w*|"
    r"pregnan\w*|gravidanz\w*|gestation\w*|gestazion\w*|crown[- ]rump|CRL|"
    r"\d+\s*(?:\+\s*\d+\s*)?(?:weeks?|settimane|wk)\s*(?:of\s+gestation|di\s+gestazione|gestational)|"
    r"(?:settimana|week)\s+\d+\s*(?:di\s+gestazione|of\s+gestation))\b", re.IGNORECASE)
_DEVELOPING: contextvars.ContextVar[bool] = contextvars.ContextVar("melampo_developing", default=False)
# the words that point back to something said before: closed-class words of the two languages
_SECTION = re.compile(r"(?:^|[\n.;])\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ /\-]{1,40}):")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


_COORDINATORS = frozenset("and or e ed o oppure".split())


def _find_name(text: str, name: str) -> tuple[int, int] | None:
    """Where a name found by ``Anatomy.find`` (singular, lower case) is in ``text``: its first word to its last."""
    words = name.split()
    spans = [(m.start(), m.end(), _singular(m.group(0))) for m in _WORD.finditer(text)]
    for i in range(len(spans) - len(words) + 1):
        if [w for _, _, w in spans[i:i + len(words)]] == words:
            return spans[i][0], spans[i + len(words) - 1][1]
    return None


def _singular(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
        return w[:-1]
    return w


class Anatomy:
    """The names of body structures, from the linker's lexicon (English and Italian, TotalSegmentator classes)
    and, when given, UBERON (English), with UBERON's ``part_of``/``is_a`` ancestors."""

    def __init__(self, uberon: Any = None, lexicon_path: Path = LEXICON, uberon_names: dict | None = None):
        self.uberon = uberon            # hpo_candidates.Anatomy, or None
        self.names: dict[tuple[str, ...], set[str]] = {}
        self.short: dict[tuple[str, ...], set[str]] = {}
        classes = json.loads(Path(lexicon_path).read_text("utf-8"))["classes"]
        self.regions = {cid: c.get("region", "") for cid, c in classes.items()}
        from ..memory.hpo_candidates import site_anchors

        for cid, c in classes.items():
            ids = set(site_anchors(cid)) or {f"class:{cid}"}
            for name in c.get("en", []) + c.get("it", []):
                self._add(name, ids)
        self._up: dict[str, set[str]] = {}
        # UBERON's labels and exact synonyms, not its relational adjectives ("cortical", "dorsal" name no
        # structure in a clause). Only the senses a report of a person can mean (7 November 2026): a reader that
        # takes any sense of a name read "gallbladder corpus" as the corpus of an amphibian's septomaxilla
        # (UBERON:3000645). A term of another taxon (UBERON's identifiers from 2000000 and 3000000 come from the
        # fish and amphibian ontologies) and a name whose number the words would drop ("aortic arch 1") are not
        # read. The structures of the embryo are read (9 November 2026: excluding them all was a boundary fixed
        # beforehand, and it took away "trophoblast", and adult structures UBERON files under the embryo); where a
        # name has a sense of the body formed and one of the embryo, the context chooses (``find``)
        self.developing: set[str] = set()
        self._uberon_names = {u: n for u, n in (uberon_names or {}).items() if self._of_a_person(u)}
        self._heads: set[str] | None = None
        self._part_heads: dict[frozenset, set[str]] = {}
        for uid, names in (uberon_names or {}).items():
            if not self._of_a_person(uid):
                continue
            if self.uberon is not None and EMBRYONIC in self._closure(uid, False):
                self.developing.add(uid)
            for name in names:
                if not re.search(r"\d", name):
                    self._add(name, {uid})
        self.organs = {o for o in getattr(uberon, "organs", set())
                       if not _KIND_OF_ORGAN.search(uberon.labels.get(o, ""))} if uberon is not None else set()

    @staticmethod
    def _of_a_person(uid: str) -> bool:
        return not re.match(r"UBERON:[23]\d{6}$", uid)

    def _in_context(self, ids: set[str], developing: bool | None) -> set[str]:
        """The senses of a name the context recalls: a name with a sense of the body formed and one of the embryo
        recalls the embryo's only in a report about development; a name with one sense keeps it."""
        if developing is None:
            developing = _DEVELOPING.get()
        embryo = ids & self.developing
        if developing or not embryo or embryo == ids:
            return ids
        return ids - embryo

    @classmethod
    def from_uberon(cls, path: Path) -> Anatomy:
        """With UBERON (``uberon.obo``): its names and its ``part_of``/``is_a``."""
        from ..memory import hpo_candidates as hc

        with open(path, encoding="utf-8") as fh:
            uberon = hc.Anatomy.from_obo(fh)
        with open(path, encoding="utf-8") as fh:
            terms = hc.read_obo(fh, "UBERON:")
        names = {uid: [(t.get("name") or [""])[0]] + [hc._quoted(x) for x in t.get("synonym", []) if " EXACT" in x]
                 for uid, t in terms.items()}
        return cls(uberon, uberon_names=names)

    def _add(self, name: str, ids: set[str]) -> None:
        key = tuple(_singular(w) for w in _WORD.findall(name.lower()))
        if not key or (len(key) == 1 and key[0] in _GENERIC):
            return
        if len(key) == 1 and len(key[0]) < 5:
            # a short single name ("pons", "arch") is too often a word of something else to say what a clause
            # describes; it is used only to read a name a model gives (``find(..., short=True)``)
            if len(key[0]) >= 4:
                self.short.setdefault(key, set()).update(ids)
            return
        self.names.setdefault(key, set()).update(ids)

    def find(self, text: str, short: bool = False, developing: bool | None = None) -> list[tuple[str, set[str]]]:
        """Every body structure named in ``text``, longest names first, in order (``short``: also the short
        single names, for a name a model gives), with the senses the context recalls (``developing``: a report
        about development; by default the one being read)."""
        words = [_singular(w) for w in _WORD.findall(text.lower())]
        out, i = [], 0
        while i < len(words):
            for n in range(min(5, len(words) - i), 0, -1):
                ids = self.names.get(tuple(words[i:i + n])) or (
                    self.short.get(tuple(words[i:i + n])) if short and n == 1 else None)
                if ids:
                    out.append((" ".join(words[i:i + n]), self._in_context(ids, developing)))
                    i += n
                    break
            else:
                i += 1
        return out

    def _closure(self, uid: str, kinds_only: bool) -> set[str]:
        key = (uid, kinds_only)
        if key not in self._up:
            seen, stack = {uid}, [uid]
            while stack:
                u = stack.pop()
                wholes = set(self.uberon.part_of.get(u, ())) if kinds_only else set()
                for p in self.uberon.parents.get(u, []):
                    if p not in seen and p not in wholes:
                        seen.add(p)
                        stack.append(p)
            self._up[key] = seen
        return self._up[key]

    def up(self, uid: str) -> set[str]:
        """Every class above ``uid`` (``part_of`` and ``is_a``)."""
        if self.uberon is None or not uid.startswith("UBERON:"):
            return {uid}
        return self._closure(uid, False)

    @staticmethod
    def _head(name: str) -> str:
        """The noun a name of UBERON is a name of: the word before "of" ("left lobe of liver": lobe), else its
        last word ("aortic arch": arch)."""
        words = [_singular(w) for w in _WORD.findall(name.lower())]
        if "of" in words[1:]:
            return words[words.index("of", 1) - 1]
        return words[-1] if words else ""

    def part_of_linked(self, words: str, linked: set[str]) -> bool | None:
        """Do the words name a part the linked structure has (13 November 2026)? Read from UBERON, not from a
        list of words: the parts of a structure are the terms below it by ``part_of``/``is_a``, and what each is
        a part of its kind is the noun its name is a name of ("wall of aorta": a wall). The words name such a
        part when one of their nouns is the noun of a part of the linked structure: "the wall of the arch" of the
        aorta (a wall of the aorta), never "the left lobe medial segment" of the portal vein (UBERON gives the
        portal vein branches, no lobe and no segment). None when UBERON is not at hand, or when the words have no
        noun that names a part of anything: then nothing is said."""
        if self.uberon is None or not self._uberon_names:
            return None
        if self._heads is None:
            self._heads = {self._head(n) for names in self._uberon_names.values() for n in names if n}
            self._heads.discard("")
        nouns = {_singular(w) for w in _WORD.findall(str(words).lower())} & self._heads
        if not nouns:
            return None
        roots = frozenset(x for x in linked if x.startswith("UBERON:"))
        if not roots:
            return None
        if roots not in self._part_heads:
            self._part_heads[roots] = self._heads_of_parts(roots)
        return bool(nouns & self._part_heads[roots])

    def _heads_of_parts(self, roots: frozenset) -> set[str]:
        """The nouns of the parts a structure has: the terms below it (``part_of``/``is_a``), the parts every
        kind it is has (a vein has a wall: ``is_a`` up, then ``part_of`` one step down), and the parts of the
        whole it is a subdivision of, which a subdivision has as well (a segment of the colon has the colon's
        wall: ``part_of`` one step up, then the same)."""
        if not hasattr(self, "_parts_of"):
            self._parts_of: dict[str, set[str]] = {}
            for u, wholes in self.uberon.part_of.items():
                for w in wholes:
                    self._parts_of.setdefault(w, set()).add(u)
        wholes = {w for r in roots for w in self.uberon.part_of.get(r, ())}
        kinds = {k for r in roots | wholes for k in self._closure(r, True)}
        parts = {u for u in self._uberon_names if u not in roots and self.up(u) & roots}
        parts |= {u for k in kinds for u in self._parts_of.get(k, ())}
        parts -= roots
        return {self._head(n) for u in parts for n in self._uberon_names.get(u, []) if n} - {""}

    def organ_words_shared(self, many: int = 8) -> set[str]:
        """The words that the names of many organs share ("gland", "lobe", "of"): they name no organ alone."""
        if getattr(self, "_shared", None) is None:
            from collections import Counter

            seen = Counter()
            for o in self.organs:
                seen.update({_singular(w) for n in self._uberon_names.get(o, []) for w in _WORD.findall(n.lower())})
            self._shared = {w for w, c in seen.items() if c >= many}
        return self._shared

    def organs_of(self, ids: set[str]) -> set[str]:
        """The organs a structure is, or is a part of (UBERON's organ subsets, without the kinds of organ)."""
        return {o for u in ids if u.startswith("UBERON:") for o in self.up(u) | {u} if o in self.organs}

    def other_organ(self, bearer: set[str], linked: set[str]) -> bool:
        """Does the clause describe a structure of another organ than the linked one? The question a radiologist
        asks before coding a finding: to which organ does it belong. True only when both have an organ and the
        organs differ (the ureter and the bladder, a main bronchus and a lobe of the lung, the liver and a lobe of
        the lung); a structure UBERON places in no organ (a vertebral body, a wall, an artery) says nothing."""
        if self.uberon is None or bearer & linked:
            return False
        ob, ol = self.organs_of(bearer), self.organs_of(linked)
        return bool(ob) and bool(ol) and not (ob & ol)




def report_context(report: str, clause_start: int) -> dict[str, str]:
    """What a radiologist knows of the report before the sentence: the exam (its first sentence that names a
    modality) and the section the sentence is in ("TZ:", "Bladder:").

    A table of measures is neither (2 November 2026: an echocardiogram's "LA: 38 mm; Ao: 33 mm; ..." was given
    to the models as the exam, and "Ao" as the section, and a model read the mitral valve as the aorta): a
    sentence is split at ";" too, one with three numbers or more is a table, not the name of an exam, and a
    label followed by a number ("Ao: 33 mm") is a measure, not a section."""
    from ..memory.exam_area import ExamAreas

    areas = ExamAreas.load()
    exam = ""
    if areas.modality is not None:
        # the exam's name: the first sentence that names a modality and a region ("CT of the chest"), else the
        # first that names a modality
        sentences = [x.strip() for x in re.split(r"(?<=[.\n;])\s+", report[:3000]) if x.strip()]
        sentences = [x for x in sentences if len(_NUMBER.findall(x)) < 3]
        named = [x for x in sentences if areas.modality.search(x)]
        exam = next((x for x in named if areas.of(x)), named[0] if named else "")
        exam = " ".join(exam.split())[:120]
    sections = [m for m in _SECTION.finditer(report[:clause_start + 1])
                if not re.match(r"\s*[\d<>~≈]", report[m.end():m.end() + 6])]
    section = sections[-1].group(1).strip() if sections and clause_start - sections[-1].end() < 400 else ""
    # the document around the sentence, as a radiologist reads it (6 November 2026): the kind of section it is in
    # (the referral is not a finding), the report's conclusion (which repeats what matters), and the sentence
    # before it (what "its", "the same" refer to)
    from ..memory.report_sections import IMPRESSION, impression_of, section_at

    part = section_at(report, clause_start)
    kind = part.kind if part else ""
    conclusion = impression_of(report) if kind != IMPRESSION else ""
    before = [x for x in re.split(r"(?<=[.!?;\n])\s+", report[max(0, clause_start - 400):clause_start]) if x.strip()]
    previous = " ".join(before[-1].split())[:300] if before else ""
    development = "yes" if _DEVELOPMENT.search(" ".join([exam, report[:3000]])) else ""
    return {"exam": exam, "section": section, "areas": ",".join(sorted(areas.of(report))),
            "section_kind": kind, "conclusion": conclusion, "previous": previous, "development": development}



__all__ = ["Anatomy", "EMBRYONIC", "LEXICON", "report_context"]
