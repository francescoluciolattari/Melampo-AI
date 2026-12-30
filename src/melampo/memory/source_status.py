"""What became of a publication after it was read: retracted, questioned, corrected, or replaced (30 December 2026).

Free, no model: PubMed's record of the article (``CommentsCorrectionsList``: the notices its editors link to it), and
Crossref's, which holds the Retraction Watch database, for what has a DOI and no PMID. Only what they state is taken; what
does not answer is said, never taken for "valid".
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id="
CROSSREF = "https://api.crossref.org/works/"
AT_ONCE = 200
# an article retracted for sure (Lancet 1998;351:637, retracted in 2010): asked every time beside the others. When it does
# not come out retracted the registers are not being read, and "no retraction found" would be false (30 December 2026)
KNOWN_RETRACTED = "9500320"
# PubMed's kinds of notice, the gravest first: a source has the state of the gravest
NOTICES = (("RetractionIn", "retracted"), ("RetractedandRepublishedIn", "retracted"), ("UpdateIn", "replaced"),
           ("ExpressionOfConcernIn", "concern"), ("PartialRetractionIn", "concern"),
           ("CorrectedandRepublishedIn", "corrected"), ("ErratumIn", "corrected"))
CROSSREF_KINDS = {"retraction": "retracted", "removal": "retracted", "withdrawal": "retracted",
                  "expression_of_concern": "concern", "partial_retraction": "concern", "correction": "corrected",
                  "corrigendum": "corrected", "erratum": "corrected", "new_edition": "replaced", "new_version": "replaced"}
GRAVEST = ("retracted", "replaced", "concern", "corrected")


@dataclass
class Status:
    status: str
    why: str
    by: str = ""                # what replaced it


@dataclass
class Found:
    changed: dict[str, Status] = field(default_factory=dict)    # source id -> its state
    asked: int = 0
    not_answered: list[str] = field(default_factory=list)
    control: str = "not asked"  # the article known to be retracted: "seen", or what came out instead
    no_identifier: int = 0      # a book, a curated disease: nothing to ask


def pmid_of(source: dict[str, Any]) -> str:
    if str(source.get("pmid") or "").isdigit():
        return str(source["pmid"])
    m = re.fullmatch(r"(?:PMID:)(\d+)", str(source.get("id") or source.get("reference") or "").strip())
    return m.group(1) if m else ""


def of_pubmed(xml: str) -> dict[str, Status | None]:
    """PMID -> its state (None: no notice) for each article of an efetch answer."""
    out: dict[str, Status | None] = {}
    try:
        root = ET.fromstring(xml or "<x/>")
    except ET.ParseError:
        return out
    for art in root.iter("PubmedArticle"):
        pmid = (art.findtext("./MedlineCitation/PMID") or "").strip()
        notices = {}
        for c in art.iter("CommentsCorrections"):
            notices.setdefault(str(c.get("RefType") or "").lower(), (
                (c.findtext("PMID") or "").strip(), " ".join((c.findtext("RefSource") or "").split())))
        found = next(((state, *notices[kind.lower()]) for kind, state in NOTICES if kind.lower() in notices), None)
        if found is None and any((t.text or "") == "Retracted Publication" for t in art.iter("PublicationType")):
            found = ("retracted", "", "marked by PubMed as a retracted publication")
        out[pmid] = Status(found[0], found[2] or f"PubMed {found[1]}", found[1]) if found else None
    return out


def of_crossref(text: str) -> Status | None:
    try:
        message = json.loads(text or "{}").get("message") or {}
    except json.JSONDecodeError:
        return None
    found = [(CROSSREF_KINDS[str(u.get("type") or "").lower().replace("-", "_")], u) for u in message.get("updated-by") or []
             if str(u.get("type") or "").lower().replace("-", "_") in CROSSREF_KINDS]
    if not found:
        return None
    state, u = min(found, key=lambda x: GRAVEST.index(x[0]))
    return Status(state, f"Crossref: {u.get('label') or u.get('type')} {u.get('DOI', '')}".strip(), str(u.get("DOI") or ""))


def check(sources: Iterable[dict[str, Any]], get: Callable[[str, str], str]) -> Found:
    """The state of every source (``EvidenceMemory.sources()``) that has a PMID or a DOI. ``get(address, accept)``
    gives a page's text, "" when it does not answer."""
    out, by_pmid, by_doi = Found(), {}, {}
    for s in sources:
        pmid, doi = pmid_of({**s["record"], "id": s["record"].get("id") or s["id"]}), str(s["record"].get("doi") or "")
        if pmid:
            by_pmid.setdefault(pmid, []).append(s["id"])
        elif doi:
            by_doi.setdefault(doi, []).append(s["id"])
        else:
            out.no_identifier += 1
    pmids = sorted(by_pmid)
    for i in range(0, len(pmids), AT_ONCE):
        part = pmids[i:i + AT_ONCE]
        got = of_pubmed(get(EFETCH + ",".join(part), "application/xml"))
        for p in part:
            if p not in got:
                out.not_answered += by_pmid[p]
                continue
            out.asked += len(by_pmid[p])
            if got[p] is not None:
                out.changed.update({s: got[p] for s in by_pmid[p]})
    if pmids:
        known = of_pubmed(get(EFETCH + KNOWN_RETRACTED, "application/xml")).get(KNOWN_RETRACTED)
        out.control = "seen" if known is not None and known.status == "retracted" else f"not seen as retracted ({known})"
    for doi in sorted(by_doi):
        text = get(CROSSREF + quote(doi, safe="/"), "application/json")
        if not text:
            out.not_answered += by_doi[doi]
            continue
        out.asked += len(by_doi[doi])
        state = of_crossref(text)
        if state is not None:
            out.changed.update({s: state for s in by_doi[doi]})
    return out


def apply(memory: Any, found: Found) -> dict[str, int]:
    """What was found, in the memory: only what is new changes something."""
    done: dict[str, int] = {}
    now = {s["id"]: s["status"] for s in memory.sources()}
    for sid, s in sorted(found.changed.items()):
        if now.get(sid) == s.status:
            continue
        changed = memory.replaced(sid, s.by, s.why) if s.status == "replaced" and s.by else \
            memory.source_changed(sid, "corrected" if s.status == "replaced" else s.status, s.why)
        done[s.status] = done.get(s.status, 0) + 1
        done["conclusions"] = done.get("conclusions", 0) + changed
    return done


__all__ = ["Found", "Status", "apply", "check", "of_crossref", "of_pubmed", "pmid_of"]
