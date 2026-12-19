"""The words of a manifestation to an HPO term, in stages that say how they linked (19 December 2026).

The first research run found 168 manifestations stated only by a text, and 32 of them with an HPO code: the words a
reader writes ("tongue tremor", "decreased sphingomyelinase activity") are seldom an HPO name or exact synonym,
which is all ``Terms.find`` accepts. A Phenopacket case meets a profile only through HPO codes, so the rest of the
knowledge never counts. The stages, each measured before it is used (``scripts/hpo_linking_bench.py`` on the HPO
gold standard corpus GSC+):

- ``exact``: the name, else the one exact synonym (``Terms.find``);
- ``variant``: the same content words, without order, plural or possessive, as the name or an exact synonym of one
  term (``words_key``);
- ``contained``: the longest run of the words that is the name or an exact synonym of one term, which the words
  then say more of ("tongue tremor" is a tremor): a term at or above the one meant, never below; refused when a
  word puts the finding elsewhere or in doubt (absent, family, risk, ...).

A stage that misses abstains: a missed link is announced, a wrong one propagates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from melampo.memory import disease_profiles as dp

STAGES = ("exact", "variant", "contained")
PHENOTYPIC_ABNORMALITY = "HP:0000118"     # a manifestation, never a modifier ("Progressive"), an onset or a mode
# words that put the finding in someone else, in the future, in doubt or out of the patient
ELSEWHERE = {
    "no", "not", "without", "absent", "absence", "negative", "normal", "family", "familial", "mother", "father",
    "sister", "brother", "sibling", "siblings", "parent", "parents", "maternal", "paternal", "relative", "relatives",
    "risk", "history", "rule", "excluded", "exclude", "suspected", "possible", "prevention", "treatment", "therapy",
    "surgery", "test", "testing", "screening", "carrier", "carriers", "free", "resolved", "resolution",
}


def plain(text: str) -> str:
    """Lower case, the possessive dropped ("Hurler's syndrome" is Hurler syndrome)."""
    return re.sub(r"(?<=\w)['\u2019]s\b", "", str(text))


@dataclass
class HpoLinker:
    hpo: dp.Terms
    by_key: dict[str, set[str]] = field(default_factory=dict)
    last_run: int = 0          # the number of words of the run ``contained`` found, for the measure

    def __post_init__(self) -> None:
        self.allowed = {t for t in self.hpo.names
                        if t.startswith("HP:") and PHENOTYPIC_ABNORMALITY in self.hpo.ancestors(t)}
        for term in self.allowed:
            for words in self.hpo.words_of(term):
                if words:
                    self.by_key.setdefault(dp.words_key(plain(words)), set()).add(term)

    def link(self, words: str, upto: str = "contained") -> tuple[str, str]:
        """(term, stage) or ('', '') when no stage up to ``upto`` links these words to one term."""
        stages = STAGES[: STAGES.index(upto) + 1]
        self.last_run = 0
        text = plain(words)
        term = self.hpo.find(text, prefix="HP:")
        if term:
            return (term, "exact") if term in self.allowed else ("", "")
        if "variant" in stages:
            hits = self.by_key.get(dp.words_key(text), set())
            if len(hits) == 1:
                return next(iter(hits)), "variant"
        if "contained" in stages:
            tokens = dp.norm(text).split()
            if not tokens or ELSEWHERE & set(tokens):
                return "", ""
            for size in range(len(tokens) - 1, 0, -1):
                found = {self.hpo.find(" ".join(tokens[i:i + size]), prefix="HP:")
                         for i in range(len(tokens) - size + 1)} & self.allowed
                if len(found) == 1:
                    self.last_run = size
                    return next(iter(found)), "contained"
                if len(found) > 1:
                    return "", ""
        return "", ""


__all__ = ["ELSEWHERE", "HpoLinker", "PHENOTYPIC_ABNORMALITY", "STAGES", "plain"]
