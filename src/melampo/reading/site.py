"""The structure of a card's site, after the interpreters agree (29 November 2026).

The one procedure codes a reading only after the comparison (``reading.normalize``); for the site, the code is a
TotalSegmentator class, the structure the image side looks in (the organ's mask, the structures a lesion
involves, the position in its host) and the reference values are kept by. Until 29 November 2026 the class came
from the lexicon alone, when the site's name was exactly one class: on the linking sets (``scripts/
run_linking_bench.py --site-code``) that left 31-96% of the sites without a structure, without a single wrong one.
Now it comes from the **deterministic stages of the anatomy linker** -- the lexicon, the table of the parts of a
structure ("testa omerale" is the humerus), the checks of the sentence (a measure, a name of something else, an
exam's frame), the level codes with their evidence (S7 in a sentence about the liver) -- and never from a model:
the code stays deterministic where the vocabulary corresponds exactly, as decided on 12 October 2026.

The side is a field of its own in the card (``side``). The site is linked as written, in its sentence (the card's
quote); when it names no side and the card gives one, it is linked again with the side; a class whose side is
the other one is no code (the card and its site disagree). A site the linker does not recognise keeps its words
and no class, with the reason.
"""

from __future__ import annotations

import dataclasses
from typing import Any

_SIDE_WORDS = {"right": {"it": "destro", "en": "right"}, "left": {"it": "sinistro", "en": "left"}}
_SUFFIX = {"right": "_right", "left": "_left"}


def deterministic(linker: Any) -> Any:
    """The linker with its deterministic stages only: no model, no retrieval."""
    return dataclasses.replace(linker, chats={}, retriever=None)


def _sides_in(linker_module: Any, site: str) -> set[str]:
    tokens = set(linker_module.normalise(site))
    return {s for s, t in (("right", linker_module.SIDE_RIGHT), ("left", linker_module.SIDE_LEFT),
                           ("both", linker_module.SIDE_BOTH)) if t in tokens}


def site_code(linker: Any, site: str, sentence: str = "", side: str = "") -> tuple[str, str]:
    """The class of a card's site and why ("" and the reason when there is none). ``linker`` is deterministic
    (``deterministic``)."""
    from ..memory import anatomy_linker as al
    from ..memory.mention_finder import language_of

    site = (site or "").strip()
    if not site:
        return "", "no_site"
    side = (side or "").strip().lower()
    result = linker.link(site, sentence or site)
    if result.status != al.ACCEPTED and side in _SIDE_WORDS and not _sides_in(al, site):
        language = language_of(sentence or site)
        for lang in ([language] if language in ("it", "en") else ["it", "en"]):
            again = linker.link(f"{site} {_SIDE_WORDS[side][lang]}", sentence or site)
            if again.status == al.ACCEPTED:
                result = again
                break
    if result.status != al.ACCEPTED:
        return "", f"{result.stage}:{result.reason}"
    cid = str(result.cid or "")
    if cid not in getattr(linker.lexicon, "classes", {}):
        return "", f"not_a_class:{cid}"
    other = {"right": "left", "left": "right"}.get(side)
    if other and cid.endswith(_SUFFIX[other]):
        return "", "side_of_the_card_differs"
    return cid, f"{result.stage}:{result.reason}"


__all__ = ["deterministic", "site_code"]
