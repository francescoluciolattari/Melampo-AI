"""The mentions of anatomy in a text, and the small readings the report readers share (29 November 2026).

Until 29 November 2026 these lived in ``evaluation.gold_set``, and the reading of every report imported the gold
set (and through it the linking bench and the encoder bench) to know a text's language. They are not measures:

* ``language_of``: Italian or English, from the commonest function words of each;
* ``propose_mentions``: the known names of the lexicon (and of the table of parts) in a text, longest first, with
  no overlap and never across a sentence or a parenthesis, the side word taken in;
* ``sentence_of``: the sentence of a mention, without the header label or the neighbouring sentences;
* ``family``: the family of a TotalSegmentator class (the side, the rib, the vertebra, the liver segment dropped).

The gold set (``evaluation.gold_set``) uses them as it did.
"""

from __future__ import annotations

import os
import re
from typing import Any

from . import anatomy_linker as al
from .report_state import ReportState

_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_SIDE = {
    "destro",
    "destra",
    "dx",
    "sinistro",
    "sinistra",
    "sn",
    "sx",
    "right",
    "left",
    "bilaterale",
    "bilateral",
}
_IT = frozenset(
    "il lo la i gli le un una di del della dei delle nel nella con per non senza si".split()
)
_EN = frozenset("the of and with without no is are there in at to a an".split())


def language_of(text: str) -> str:
    words = {w.lower() for w in _TOKEN.findall(text)}
    it, en = len(words & _IT), len(words & _EN)
    return "it" if it > en else "en" if en > it else "unknown"


_STOP = re.compile(r"[.;:!?]")


def _breaks(text: str, spans: list[tuple[int, int, str]], k: int) -> bool:
    """A sentence ends between token k and token k+1 ("... lobe. Bilateral", "T12. Right", "2. Lumbar").

    A full stop before a lower-case word is an abbreviation ("lobo sup. dx") and does not end
    anything; a mention never crosses a boundary, nor takes a side word from the next sentence.
    """
    if k < 0 or k + 1 >= len(spans):
        return False
    gap = text[spans[k][1] : spans[k + 1][0]]
    word = spans[k + 1][2]
    if any(c in gap for c in "()[]{};") and os.environ.get("MELAMPO_FINDER", "") != "2026-11-11":
        # 11 November 2026: a name never crosses a parenthesis or a semicolon ("left kidney (cyst?)" was read as
        # "left kidney cyst" on ctrate5); the samples labelled before are drawn as they were (MELAMPO_FINDER)
        return True
    return bool(_STOP.search(gap)) and (word[0].isupper() or word[0].isdigit())


def propose_mentions(
    text: str, lexicon: al.Lexicon, parts: Any = None, max_words: int = 6
) -> list[dict[str, Any]]:
    """Known names in the text, longest first, no overlaps. Annotators add the ones this misses."""
    spans = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
    taken = [False] * len(spans)
    found: list[dict[str, Any]] = []
    for size in range(max_words, 0, -1):
        for i in range(len(spans) - size + 1):
            if any(taken[i : i + size]) or any(
                _breaks(text, spans, k) for k in range(i, i + size - 1)
            ):
                continue
            start, end = spans[i][0], spans[i + size - 1][1]
            piece = text[start:end]
            if not _known(piece, lexicon, parts):
                continue
            j0, j1 = i, i + size - 1

            # drop edge words that add nothing ("del sigma con" -> "sigma")
            # Trim an edge word that adds nothing ("del", "con"), or that only leniency accepts
            # ("... e dilatazione del"), but never into an exact name ("colon discendente").
            def current() -> str:
                return text[spans[j0][0] : spans[j1][1]]

            def trims(shorter: str) -> bool:
                if not _known(shorter, lexicon, parts):
                    return False
                same = al.normalise(shorter, keep_noise=True) == al.normalise(
                    current(), keep_noise=True
                )
                return same or not _exact(current(), lexicon, parts)

            while j0 < j1 and trims(text[spans[j0 + 1][0] : spans[j1][1]]):
                j0 += 1
            while j1 > j0 and trims(text[spans[j0][0] : spans[j1 - 1][1]]):
                j1 -= 1
            if (
                j0 > 0
                and not taken[j0 - 1]
                and spans[j0 - 1][2].lower() in _SIDE
                and not _breaks(text, spans, j0 - 1)
            ):
                j0 -= 1
            if (
                j1 + 1 < len(spans)
                and not taken[j1 + 1]
                and spans[j1 + 1][2].lower() in _SIDE
                and not _breaks(text, spans, j1)
            ):
                j1 += 1
            for k in range(j0, j1 + 1):
                taken[k] = True
            start, end = spans[j0][0], spans[j1][1]
            found.append({"mention": text[start:end], "start": start, "end": end})
    return sorted(found, key=lambda m: m["start"])


def _exact(piece: str, lexicon: al.Lexicon, parts: Any) -> bool:
    """The piece is a name as written: no tissue or space word dropped, or a whole table entry."""
    kept = al.normalise(piece, keep_noise=True)
    if kept == al.normalise(piece) and kept in lexicon.index:
        return True
    if parts is None:
        return False
    side = {al.SIDE_RIGHT, al.SIDE_LEFT, al.SIDE_BOTH}
    return frozenset(t for t in kept if t not in side) in parts.strict


def _known(piece: str, lexicon: al.Lexicon, parts: Any) -> bool:
    tokens = al.normalise(piece)
    if tokens in lexicon.index:
        return True
    if parts is None:
        return False
    kept = al.normalise(piece, keep_noise=True)
    side = {al.SIDE_RIGHT, al.SIDE_LEFT, al.SIDE_BOTH}
    key = frozenset(t for t in kept if t not in side)
    return key in parts.strict or frozenset(kept) in parts.never


def sentence_of(text: str, start: int, end: int) -> str:
    """The sentence of the mention, without the header label or the neighbouring sentences."""
    return ReportState.parse(text).sentence_at(start, end)


def family(cid: str | None) -> str:
    if not cid:
        return "unknown"
    if cid.startswith(("rib_", "vertebrae_", "liver_segment_")):
        return (
            cid.rsplit("_", 1)[0]
            if cid.startswith("liver_segment_")
            else cid.split("_")[0]
        )
    return re.sub(r"_(left|right)$", "", cid)


__all__ = ["family", "language_of", "propose_mentions", "sentence_of"]
