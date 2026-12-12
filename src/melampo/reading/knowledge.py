"""What the interpreters are given besides the text: knowledge, never answers (12 December 2026).

The reader built on Kintsch's account of comprehension knew things the two interpreters of the one procedure were
not told when it replaced it on 25 November 2026: what the literature says about how a sentence states what it
states (the manual), the sentences already read and verified most like this one (the memory of the expert,
Ericsson and Kintsch's long-term working memory) and what the atlas says of the structures the text names. The
claims reading that was given them reached 0 errors on 293 items of ctrate9 (14 November 2026); the first review of
the one procedure's whole output (11 December 2026) found its errors where that knowledge was missing.

The owner's rule (12 December 2026): **the knowledge must not bring errors, and must not make the two interpreters
err in the same way.** So what is given is only what holds whatever the text says:

* **the manual** (``data/reading/manual.md``): what the sources say, with their own words and examples -- a rule
  of reading, never a reading of this text;
* **the examples**: sentences read and verified by two sources of different mechanism (``reading_memory``), never
  a guess; each interpreter is given **different** examples (the nearest, dealt in turn), so that an example
  cannot lead both the same way;
* **the atlas**: for each structure the text names by an exact name of UBERON with one sense in the context, what
  it is a part of. Never a side, never a structure the text does not name, never a name with two senses: a fact of
  anatomy, not a reading of the sentence.

Never given: a reading of this text by the Kintsch reader or by anyone (its answers given to the models brought no
gain and made the models repeat it: role probe, 13 October 2026). What the reader reads of the text stays on its
side, as a check after the reading (``reading.checks``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..memory import reading_memory as rm

EXAMPLES_PER_READER = 4


@dataclass
class Knowledge:
    manual: str = ""
    memory: rm.ReadingMemory | None = None
    anatomy: Any = None                 # ``memory.finding_owner.Anatomy`` with UBERON, or None
    per_reader: int = EXAMPLES_PER_READER
    names: dict[str, str] = field(default_factory=dict)     # UBERON id -> its name, for the parts
    _kinds: set[str] | None = None
    _organ_ids: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, uberon: Any = None, memory: rm.ReadingMemory | None = None, manual: bool = True,
             per_reader: int = EXAMPLES_PER_READER) -> Knowledge:
        """``uberon``: path of ``uberon.obo`` (or None: no atlas)."""
        anatomy, names = None, {}
        if uberon:
            from ..memory.finding_owner import Anatomy

            anatomy = Anatomy.from_uberon(uberon)
            names = dict(getattr(anatomy.uberon, "labels", {}) or {})
        return cls(rm.manual_text() if manual else "", memory, anatomy, per_reader, names)

    def _organ_of(self, uid: str) -> str:
        """The nearest organ (UBERON's ``organ_slim``) the structure is a part of: reached through at least one
        ``part_of`` (``is_a`` only leads up to it: the femur *is a* bone, it is not a part of one), and not a class
        of organs (an organ other organs are kinds of: "bone element", "skeletal joint"). "" when there is none:
        a fact true of every report (the caudate lobe is of the liver, the uterine fundus of the uterus)."""
        u = self.anatomy.uberon
        if self._kinds is None:
            self._kinds = {p for o in u.organs for p in u.parents.get(o, [])
                           if p in u.organs and p not in u.part_of.get(o, ())}
        seen, frontier = {(uid, False)}, [(uid, False)]
        while frontier:
            nxt = []
            for x, through_part in frontier:
                wholes = set(u.part_of.get(x, ()))
                for p in u.parents.get(x, []):
                    step = (p, through_part or p in wholes)
                    if step in seen:
                        continue
                    if step[1] and p in u.organs and p not in self._kinds:
                        self._organ_ids[self.names.get(p, "")] = p
                        return self.names.get(p, "")
                    seen.add(step)
                    nxt.append(step)
            frontier = nxt
        return ""

    def atlas(self, text: str) -> list[str]:
        """The structures the text names (exact UBERON names, one sense in the context, the head of their words)
        and the organ each is part of."""
        if self.anatomy is None or getattr(self.anatomy, "uberon", None) is None:
            return []
        words = re.findall(r"\w+", text.lower())
        out, seen = [], set()
        for name, ids in self.anatomy.find(text):
            if len(ids) != 1 or name in seen:
                continue                 # a name with two senses is not given: the text decides, not the atlas
            uid = next(iter(ids))
            if not uid.startswith("UBERON:") or self._modifies(name, words):
                continue
            seen.add(name)
            organ = self._organ_of(uid)
            same = {n.lower() for n in self.anatomy.uberon.names.get(self._organ_ids.get(organ, ""), [])}
            if organ and organ.lower() not in name and name not in same:
                out.append(f"- \"{name}\": a part of the {organ}")
        return out

    def _modifies(self, name: str, words: list[str]) -> bool:
        """The name stands before another name of a structure ("supraspinatus tendon": the muscle's name says
        whose tendon), so it is not the structure the words name: nothing is given for it."""
        n = name.split()
        for i in range(len(words) - len(n)):
            if words[i:i + len(n)] == n:
                nxt = words[i + len(n)]
                if self.anatomy.find(nxt, short=True):
                    return True
        return False

    def examples(self, text: str, readers: list[str]) -> dict[str, list[str]]:
        """The nearest verified examples, dealt in turn: each interpreter has its own."""
        if self.memory is None or not readers or self.per_reader <= 0:
            return {r: [] for r in readers}
        near = self.memory.nearest(text, "", self.per_reader * len(readers))
        return {r: [e.line() for e in near[i::len(readers)]] for i, r in enumerate(readers)}

    def block(self, text: str, readers: list[str]) -> dict[str, str]:
        """For each interpreter, what it is given besides the text ("" when nothing)."""
        atlas = self.atlas(text)
        examples = self.examples(text, readers)
        out = {}
        for r in readers:
            parts = []
            if self.manual:
                parts.append("How a sentence states what it states (what the sources say; a rule of reading, not "
                             "a reading of this text):\n" + self.manual.strip())
            if atlas:
                parts.append("What the anatomical atlas says of structures this text names (facts of anatomy, not "
                             "what the text states of them; a side is never given here):\n" + "\n".join(atlas))
            if examples[r]:
                parts.append("Sentences of other reports already read and verified, with what they state of the "
                             "marked structure (examples of reading, not of this text):\n" + "\n".join(examples[r]))
            out[r] = "\n\n".join(parts)
        return out

    def version(self) -> dict[str, Any]:
        return {"manual": rm.manual_version() if self.manual else "", "atlas": self.anatomy is not None,
                "examples": len(self.memory.examples) if self.memory else 0, "per_reader": self.per_reader}


__all__ = ["EXAMPLES_PER_READER", "Knowledge"]
