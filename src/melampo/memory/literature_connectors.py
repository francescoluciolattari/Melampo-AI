"""The connectors of the literature (18 November 2026): how each source of the index is read for a disease profile.

The disease profiles (``scripts/disease_profiles.py``) read the sources the index (``data/reference/sources.yml``)
marks for them (``profiles: true``), each through the connector the index names (``connector:``). A source is
switched on or off, and given its number of documents, in the index or its mask (``scripts/sources_mask.py``); a
new kind of source is one class here, registered in ``CONNECTORS``, and nothing else changes.

Every connector gives the same thing: ``Document``s, each with its citation (source, identifier, PMID, PMCID, DOI,
title, year, licence) and the sections of its text that describe the disease. What the readers do with a document
does not depend on where it came from.

The licence travels with every document. ``open_for_use`` (CC0, CC BY, CC BY-SA) is what a product may use; a
source marked ``research_only`` (StatPearls' CC BY-NC-ND, a PDF read under a personal subscription, PubMed
abstracts, whose copyright stays with the publishers) is read only in a run that asks for research sources
(``--research``), and every citation it gives says so. A closed PDF is read where it is, on the computer that has
it (``data/private/``, never committed): only the sentence cited and its reference leave it, as for any source.

The connectors:

* ``europe_pmc_reviews``: open reviews and guidelines of Europe PMC (CC BY, CC0), their clinical sections;
* ``pubmed_abstracts``: PubMed abstracts on the disease's presentation and diagnosis (research only);
* ``ncbi_bookshelf``: a book of the National Library of Medicine's archive (StatPearls by default: research only), from
  its archive, never from its pages;
* ``documents``: the documents the index lists (``kind: document``) by PMCID, PMID, DOI or address, read for the
  diseases they name (``diseases:``) or whose title names them: a source added by its link;
* ``pdf_folder``: the files of a folder (``path:``; PDF, EPUB, Word, HTML, text), a publication, a chapter or a whole
  book each, with a ``.yml`` beside it for its citation when there is one: a source added by its file. In a book the
  part under the disease's heading is read (``memory/library_files.py``, 29 December 2026);
* ``website``: any site, by its address with the disease in it (``query:``) and, when the address is a search page,
  the links to follow (``links:``): a source added by configuration alone;
* ``medlineplus``: the health topics of the U.S. National Library of Medicine (public domain);
* ``springer_open``: Springer Nature's open-access articles and chapters, with a free key;
* ``elsevier``: Elsevier's articles, with a key and the rights of a subscription (non-commercial research only).

A connector that needs a key names the variable that holds it (``key_env:``): the key is never written in the index,
in a citation or in a log. Without the key the source is skipped, and the reading says so.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import disease_profiles as dp
from . import library_files as lf
from . import library_memory as lm
from .sources_index import ROOT, Source, SourcesIndex

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CLINICAL_TITLE = ('(TITLE:"diagnosis" OR TITLE:"clinical" OR TITLE:"presentation" OR TITLE:"imaging" '
                  'OR TITLE:"evaluation" OR TITLE:"approach")')
DEFAULT_DOCUMENTS = 5
MIN_CLINICAL_CHARACTERS = 1500     # a text that says almost nothing of the presentation is skipped

Fetch = Callable[[str, str], str]


def fetch(url: str, accept: str = "application/json") -> str:
    """The body of a public address, '' when it cannot be read (a connector never stops the run). NCBI takes three
    requests a second, MedlinePlus 85 a minute; an address that says it is busy is asked again after a pause."""
    pause = 0.75 if "wsearch.nlm" in url else 0.35 if "ncbi.nlm" in url else 0.2
    req = urllib.request.Request(url, headers={"User-Agent": "melampo-disease-profiles/1.1", "Accept": accept})
    for wait in (0, 5, 20):
        time.sleep(pause + wait)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                return ""
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return ""


@dataclass
class Document:
    citation: dict[str, Any]
    sections: list[tuple[str, str]]

    @property
    def size(self) -> int:
        return sum(len(x) for _, x in self.sections)


@dataclass
class Skipped:
    source: str
    reason: str


@dataclass
class Reading:
    """What the sources gave for one disease: the documents, and the sources that gave none, with why."""
    documents: list[Document] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)
    per_source: dict[str, int] = field(default_factory=dict)


class Connector:
    """One way of reading a source. ``source`` is its row of the index (``max_documents``, ``path``, ``query``)."""

    name = ""
    needs_network = True
    key_env = ""                # the variable holding its key, when it needs one (``source.key_env`` before it)

    def __init__(self, source: Source, get: Fetch = fetch):
        self.source, self.get = source, get

    @classmethod
    def key_name(cls, source: Source) -> str:
        return (source.key_env or cls.key_env) if cls.key_env else ""

    @property
    def key(self) -> str:
        return os.environ.get(self.key_name(self.source), "").strip()

    @property
    def limit(self) -> int:
        return int(self.source.max_documents or DEFAULT_DOCUMENTS)

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        raise NotImplementedError

    def citation(self, **values: Any) -> dict[str, Any]:
        out = {"source": self.source.title, "source_id": self.source.id, **{k: v for k, v in values.items() if v}}
        if self.source.research_only:
            out["use"] = "research only"
        return out


def _json(text: str) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class EuropePmcReviews(Connector):
    """Open reviews and guidelines (CC BY, CC0) on the diagnosis, whose title speaks of its diagnosis, clinical
    picture or imaging first, systematic reviews and meta-analyses left out; their clinical sections. (Until 18
    November 2026 the pilot read at most two, and stopped at 6,000 characters: one source per manifestation.)"""

    name = "europe_pmc_reviews"

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        base = (f'TITLE:"{disease}" AND (PUB_TYPE:"review" OR PUB_TYPE:"guideline") AND OPEN_ACCESS:y '
                f'AND IN_EPMC:y AND (LICENSE:"cc by" OR LICENSE:"cc0") AND NOT TITLE:"meta-analysis" '
                f'AND NOT TITLE:"systematic"')
        if self.source.query:
            base += f" AND ({self.source.query})"
        results, seen, out = [], set(), []
        for query in (f"{base} AND {CLINICAL_TITLE}", base):
            q = {"query": query, "format": "json", "resultType": "core", "pageSize": 25, "sort": "CITED desc"}
            results += _json(self.get(f"{EPMC}/search?{urllib.parse.urlencode(q)}", "application/json")).get(
                "resultList", {}).get("result", [])
        for r in results:
            pmcid = r.get("pmcid", "")
            if not pmcid or pmcid in seen or not dp.open_for_use(str(r.get("license", ""))):
                continue
            seen.add(pmcid)
            sections = dp.sections_from_jats(self.get(f"{EPMC}/{pmcid}/fullTextXML", "application/xml"))
            doc = Document(self.citation(id=pmcid, pmid=r.get("pmid", ""), doi=r.get("doi", ""),
                                         title=r.get("title", ""), licence=r.get("license", ""),
                                         year=r.get("pubYear", ""),
                                         source="Europe PMC review"), sections)
            if doc.size >= MIN_CLINICAL_CHARACTERS:
                out.append(doc)
            if len(out) >= self.limit:
                break
        return out


class PubmedAbstracts(Connector):
    """PubMed abstracts on the disease's clinical presentation and diagnosis, reviews first: short, many, and
    independent of one another. Their copyright stays with the publishers: research only."""

    name = "pubmed_abstracts"

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        term = (f'"{disease}"[Title] AND (diagnosis[Title/Abstract] OR "clinical features"[Title/Abstract] OR '
                f'presentation[Title/Abstract] OR imaging[Title/Abstract]) AND hasabstract')
        if self.source.query:
            term += f" AND ({self.source.query})"
        q = {"db": "pubmed", "term": term, "retmode": "json", "retmax": self.limit, "sort": "relevance"}
        ids = _json(self.get(f"{EUTILS}/esearch.fcgi?{urllib.parse.urlencode(q)}", "application/json")).get(
            "esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        xml = self.get(f"{EUTILS}/efetch.fcgi?db=pubmed&retmode=xml&id={','.join(ids)}", "application/xml")
        return [Document(self.citation(id=pmid, pmid=pmid, doi=doi, title=title, year=year,
                                       licence="PubMed abstract (publisher's copyright)", source="PubMed abstract"),
                         [("Abstract", text)]) for pmid, doi, title, year, text in pubmed_articles(xml) if text]


def pubmed_articles(xml: str) -> list[tuple[str, str, str, str, str]]:
    """(PMID, DOI, title, year, abstract) of the articles of a PubMed efetch answer."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml or "<x/>")
    except ET.ParseError:
        return []
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        title = " ".join("".join(art.find(".//ArticleTitle").itertext()).split()) if art.find(
            ".//ArticleTitle") is not None else ""
        doi = next((" ".join(e.itertext()).strip() for e in art.iter("ArticleId") if e.get("IdType") == "doi"), "")
        year = (art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "")[:4]
        text = " ".join(" ".join("".join(a.itertext()).split()) for a in art.iter("AbstractText"))
        out.append((pmid, doi, title, year, text))
    return out


def title_names(title: str, names: Iterable[str]) -> bool:
    """The title names the disease by one of its names, word for word (punctuation and case aside). 19 December
    2026: Europe PMC's TITLE:"Niemann-Pick disease type A" drops the one-letter word and returned four reviews of
    Niemann-Pick disease type C, read as if they spoke of type A."""
    def plain(t: str) -> str:              # "Hurler's syndrome" is Hurler syndrome
        return dp.norm(re.sub(r"(?<=\w)['\u2019]s\b", "", str(t)))

    text = f" {plain(title)} "
    return any(f" {plain(n)} " in text for n in names if plain(n))


def about(disease_words: Iterable[str], title: str, named: Iterable[str]) -> bool:
    """A document is read for a disease when the index names the disease for it, or its title names it."""
    words = [w for w in disease_words if w]
    named = [n for n in named if n]
    if named:
        return any(dp.norm(n) == dp.norm(w) for n in named for w in words)
    return dp.names_the_disease(title, words)


def clinical_sections(text: str, title: str = "Text") -> list[tuple[str, str]]:
    """The clinical part of a text without structure (a PDF, a web page): the paragraphs under headings that speak
    of the presentation, the diagnosis or the imaging when it has such headings; otherwise the whole text, up to
    ``dp.SECTION_CHARACTERS``. The readers are told to list only what the text says of the disease."""
    lines = [x.strip() for x in (text or "").splitlines()]
    out, current, buffer, used = [], "", [], 0

    def flush() -> None:
        nonlocal used
        body = " ".join(" ".join(buffer).split())
        if current and body and dp.SECTION_WORDS.search(current) and not dp.SECTION_EXCLUDED.search(current):
            body = body[: max(0, dp.SECTION_CHARACTERS - used)]
            if body:
                out.append((current, body))
                used += len(body)

    for line in lines:
        heading = (0 < len(line) <= 80 and not line.endswith((".", ",", ";")) and len(line.split()) <= 8
                   and (line.isupper() or line.istitle() or re.match(r"^\d+(\.\d+)*\s+\S", line)))
        if heading:
            flush()
            current, buffer = re.sub(r"^\d+(\.\d+)*\s+", "", line), []
        else:
            buffer.append(line)
    flush()
    if out:
        return out
    whole = " ".join(" ".join(lines).split())[: dp.SECTION_CHARACTERS]
    return [(title, whole)] if whole else []


def file_text(path: Path) -> str:
    """The words of a file, '' when it cannot be read. (Until 29 December 2026 a PDF was read "as laid out", which
    writes the two columns of a page side by side on the same lines and breaks their sentences.)"""
    return lf.read_book(path).text


class Documents(Connector):
    """The documents of this source in the index (``kind: document``, ``of:`` this source) added by their link:
    a PMCID or PMID read through Europe PMC (the open ones in full, the others by their abstract), a DOI the same
    way, any other address as a page or a PDF."""

    name = "documents"

    def __init__(self, source: Source, get: Fetch = fetch, index: SourcesIndex | None = None):
        super().__init__(source, get)
        self.index = index

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        words = list(words)
        rows = [s for s in (self.index.sources if self.index else []) if s.kind == "document" and
                s.of == self.source.id and s.status not in ("rejected", "not_reachable") and
                about(words, s.title, s.diseases)]
        out = []
        for row in rows[: self.limit]:
            doc = self.read(row)
            if doc and doc.size >= 200:
                out.append(doc)
        return out

    def read(self, row: Source) -> Document | None:
        ident = (row.identifier or "").strip()
        if row.path:
            path = Path(row.path) if Path(row.path).is_absolute() else ROOT / row.path
            book = lf.read_book(path)
            return Document(self._cite(row, ident), lf.whole(book) or clinical_sections(book.text, row.title)) \
                if book.lines else None
        query = (f"PMCID:{ident.upper()}" if re.fullmatch(r"(?i)pmc\d+", ident) else
                 f"EXT_ID:{ident} AND SRC:MED" if re.fullmatch(r"\d{5,9}", ident) else
                 f'DOI:"{ident.removeprefix("doi:")}"' if ident.lower().removeprefix("doi:").startswith("10.") else "")
        if query:
            q = {"query": query, "format": "json", "resultType": "core", "pageSize": 1}
            hits = _json(self.get(f"{EPMC}/search?{urllib.parse.urlencode(q)}", "application/json")).get(
                "resultList", {}).get("result", [])
            if hits:
                r = hits[0]
                cite = self._cite(row, r.get("pmcid") or r.get("pmid") or ident, pmid=r.get("pmid", ""),
                                  doi=r.get("doi", ""), year=r.get("pubYear", ""),
                                  licence=r.get("license", "") or row.licence)
                if r.get("pmcid") and r.get("inEPMC") == "Y":
                    sections = dp.sections_from_jats(self.get(f"{EPMC}/{r['pmcid']}/fullTextXML", "application/xml"))
                    if sections:
                        return Document(cite, sections)
                abstract = " ".join(re.sub(r"<[^>]+>", " ", r.get("abstractText", "")).split())
                return Document({**cite, "read": "abstract"}, [("Abstract", abstract)]) if abstract else None
        page = self.get(row.url, "text/html,application/pdf") if row.url else ""
        from .sources_index import page_text

        text = page_text(page.encode("utf-8", "replace")) if page else ""
        return Document(self._cite(row, ident or row.url), clinical_sections(text, row.title)) if text else None

    def _cite(self, row: Source, ident: str, **more: Any) -> dict[str, Any]:
        return self.citation(id=ident or row.id, title=row.title, licence=more.pop("licence", row.licence),
                             document=row.id, url=row.url, **more)


class PdfFolder(Connector):
    """The files of a folder and of the folders in it (``path:``; ``data/private/pdfs`` by default, never committed):
    PDF, EPUB, Word, HTML, text. Every file is kept whole in the memory of the library (``library_memory.py``). A file
    whose title or whose ``.yml`` names the disease is a document on it, read as one; of any other -- a textbook -- the
    parts whose heading is the disease are read, then every other passage that names it, each with its pages. A
    ``.yml`` beside the file (same name) gives its citation: title, identifier (PMID, DOI, ISBN and page), licence,
    year, diseases. Without it the file name is the title. For a book whose headings cannot be recognised, ``parts``
    says the pages of the file for each disease (``parts: {acute cholecystitis: 120-131}``)."""

    name = "pdf_folder"
    needs_network = False

    @property
    def folder(self) -> Path:
        folder = Path(self.source.path or "data/private/pdfs")
        return folder if folder.is_absolute() else ROOT / folder

    def files(self) -> list[tuple[Path, dict[str, Any]]]:
        """The files with what their ``.yml`` says of them."""
        import yaml

        out = []
        for path in sorted(self.folder.rglob("*")) if self.folder.is_dir() else []:
            if path.suffix.lower() not in lf.FORMATS or path.name.lower() == "readme.md":
                continue
            beside = path.with_suffix(".yml")
            meta = yaml.safe_load(beside.read_text("utf-8")) if beside.exists() else {}
            out.append((path, meta if isinstance(meta, dict) else {}))
        return out

    def memory(self, files: list[tuple[Path, dict[str, Any]]] | None = None) -> lm.LibraryMemory:
        """The memory of the library, with this folder's files as they are now."""
        memory = lm.LibraryMemory()
        memory.keep(self.folder, [(p, str(m.get("title") or "" if p.suffix.lower() in (".nxml", ".epub", ".html", ".htm")
                                       else m.get("title") or p.stem.replace("_", " ")))
                                  for p, m in (files if files is not None else self.files())])
        return memory

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        words = list(words)
        files = self.files()
        if not files:
            return []
        memory = self.memory(files)
        try:
            kept = {d["file"]: d for d in memory.documents(self.folder)}
            found: dict[str, list[lm.Passage]] = {}
            for p in memory.find([disease, *words], self.folder):
                found.setdefault(p.file, []).append(p)
        finally:
            memory.close()

        def on_it(item: tuple[Path, dict[str, Any]]) -> bool:
            path, meta = item
            return bool(meta.get("parts")) or about(words, kept[str(path)]["title"], meta.get("diseases") or [])

        def rank(item: tuple[Path, dict[str, Any]]) -> tuple[bool, bool, int]:
            here = found.get(str(item[0]), [])
            return (not on_it(item), not any(lm.mentions(p.heading, words) for p in here), -sum(p.mentions for p in here))

        # the documents on the disease, the books with a part on it, then those that speak of it elsewhere
        chosen = sorted((x for x in files if str(x[0]) in found or on_it(x)), key=rank)
        out: list[Document] = []
        for path, meta in chosen:
            if len(out) >= self.limit:
                break
            out += self.read(path, meta, kept[str(path)], found.get(str(path), []), disease, words)
        return out[: self.limit]

    def read(self, path: Path, meta: dict[str, Any], kept: dict[str, Any], found: list[lm.Passage], disease: str,
             words: list[str]) -> list[Document]:
        """What a file says of a disease: all of it when it is a document on it; in a book, the parts under its
        heading, then the other passages that name it."""
        title = kept["title"]
        values = {"licence": str(meta.get("licence") or self.source.licence), "file": path.name, "about": disease,
                  "year": str(meta.get("year") or kept["year"] or "")}
        ident = str(meta.get("identifier") or path.name)
        book = lf.read_book(path)
        given = lf.given_parts(book, words, meta.get("parts"))
        if not given and about(words, title, meta.get("diseases") or []):
            sections = lf.whole(book) or clinical_sections(book.text, title)
            return [Document(self.citation(id=ident, title=title, **values), sections)] if sections else []
        out, parts = [], given or lf.parts_on(book, words)
        for part in parts:
            pages = _pages(part.first_page, part.last_page)
            out.append(Document(self.citation(id=f"{ident}, p. {pages}" if book.pages > 1 else f"{ident}, {part.heading}",
                                              title=part.heading, book=title, pages=pages, **values), part.sections))
        elsewhere, used = [], 0
        for p in found:
            if used >= dp.SECTION_CHARACTERS:
                break
            if any(p.first_page <= part.last_page and part.first_page <= p.last_page and (
                    given or part.heading in p.heading) for part in parts):         # read with its part
                continue
            text = p.text[: dp.SECTION_CHARACTERS - used]
            used += len(text)
            elsewhere.append((p, text))
        if elsewhere:
            elsewhere.sort(key=lambda x: (x[0].first_page, x[0].last_page))
            pages = ", ".join(dict.fromkeys(_pages(p.first_page, p.last_page) for p, _ in elsewhere))
            out.append(Document(self.citation(
                id=f"{ident}, p. {pages}" if book.pages > 1 else ident, title=f"{title}: the passages on {disease}",
                book=title, pages=pages, **values),
                [(f"{p.heading or title} (p. {_pages(p.first_page, p.last_page)})", text) for p, text in elsewhere]))
        return out


def _pages(first: int, last: int) -> str:
    return str(first) if first == last else f"{first}-{last}"


class NcbiBookshelf(PdfFolder):
    """A book of the National Library of Medicine's archive (``query``: ``statpearls``, ``genereviews``, or the NBK
    number of any other of its open-access subset), read from the archive the library offers for this
    (``scripts/open_library.py``). Until 30 December 2026 its chapters were taken from the pages of the site, which
    the library does not allow to automated processes (ncbi.nlm.nih.gov/books/about/copyright): corrected."""

    name = "ncbi_bookshelf"

    @property
    def folder(self) -> Path:
        return ROOT / "data" / "private" / "litarch" / (self.source.query or "statpearls").lower()


class Website(Connector):
    """Any site, by configuration alone (29 December 2026). ``query``: the address of its page on a disease, with
    ``{disease}`` (the name, encoded) or ``{slug}`` (the name in lower case with hyphens) in it. When that address is
    a search page, ``links`` (a regular expression) says which of its links are pages to read. A page is read only
    when its title names the disease. A site whose licence is not open is read for research only."""

    name = "website"
    NAMES = 4                   # names of the disease tried on the site

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        words = [w for w in words if w]
        out, seen = [], set()
        for name in words[: self.NAMES]:
            address = self.source.query.replace("{disease}", urllib.parse.quote(name)).replace(
                "{slug}", re.sub(r"[^a-z0-9]+", "-", dp.norm(name)).strip("-"))
            first = self.get(address, "text/html") if address not in seen else ""
            seen.add(address)
            pages = [(address, first)] if first and not self.source.links else []
            if first and self.source.links:
                for link in re.findall(r"""<a\b[^>]*href=["']([^"'#]+)""", first, re.I):
                    link = urllib.parse.urljoin(address, link.replace("&amp;", "&"))
                    if link not in seen and re.search(self.source.links, link) and len(pages) < self.limit * 3:
                        seen.add(link)
                        pages.append((link, self.get(link, "text/html")))
            for link, page in pages:
                doc = self.read(link, page, disease, words)
                if doc is not None:
                    out.append(doc)
                if len(out) >= self.limit:
                    return out
            if out:                     # found under this name: the others would find it again
                break
        return out

    def read(self, link: str, page: str, disease: str, words: list[str]) -> Document | None:
        title, lines = lf.html_lines(page)
        first = next((x.text for x in lines if x.level == 1), "")
        shown = first if title_names(first, words) else title
        if not title_names(shown, words):
            return None
        book = lf.Book(shown, pages=1, lines=lines)
        parts = lf.parts_on(book, words)
        sections = parts[0].sections if parts else lf.whole(book) or clinical_sections(book.text, shown)
        doc = Document(self.citation(id=link, url=link, title=shown, licence=self.source.licence, about=disease),
                       sections)
        return doc if doc.size >= lf.LEAST else None


class MedlinePlus(Connector):
    """The health topics of MedlinePlus (U.S. National Library of Medicine), written for patients: the topic whose
    title, or other title, is the disease. Their summaries are in the public domain (medlineplus.gov/copyright.html);
    MedlinePlus is credited. Not the encyclopedia nor the drug monographs, which are licensed to it."""

    name = "medlineplus"
    QUERY = "https://wsearch.nlm.nih.gov/ws/query"

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        import xml.etree.ElementTree as ET

        words = [w for w in words if w]
        wanted = {dp.norm(w) for w in words}
        for name in words[:4]:
            q = urllib.parse.urlencode({"db": "healthTopics", "term": f'"{name}"', "retmax": 5})
            try:
                root = ET.fromstring(self.get(f"{self.QUERY}?{q}", "application/xml") or "<x/>")
            except ET.ParseError:
                continue
            for d in root.iter("document"):
                content: dict[str, list[str]] = {}
                for c in d.iter("content"):
                    content.setdefault(c.get("name", ""), []).append("".join(c.itertext()))
                plain = {k: [" ".join(re.sub(r"<[^>]+>", " ", x).split()) for x in v] for k, v in content.items()}
                titles = plain.get("title", []) + plain.get("altTitle", [])
                if not wanted & {dp.norm(t) for t in titles}:
                    continue                    # a topic that only speaks of it
                _, lines = lf.html_lines(" ".join(content.get("FullSummary", [])))
                text = " ".join(x.text for x in lines)
                if len(text) >= lf.LEAST:
                    return [Document(self.citation(id=d.get("url", ""), url=d.get("url", ""), title=titles[0],
                                                   licence="public domain", about=disease,
                                                   source="MedlinePlus, National Library of Medicine"),
                                     [("Summary", text)])]
        return []


def licence_of(text: str) -> str:
    """The Creative Commons licence an article states by its address, '' when it states none."""
    m = re.search(r"creativecommons\.org/(?:licenses/([a-z-]+)|(publicdomain/zero))", text or "", re.I)
    return "" if m is None else "cc0" if m.group(2) else "cc " + m.group(1).lower()


class SpringerOpen(Connector):
    """The open-access articles and chapters of Springer Nature whose title names the disease, through its Open Access
    API (a free key from dev.springernature.com). Read by the licence each one states: outside a research run only
    CC0, CC BY and CC BY-SA."""

    name = "springer_open"
    key_env = "SPRINGER_API_KEY"

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        import xml.etree.ElementTree as ET

        words = [w for w in words if w]
        out: list[Document] = []
        for name in words[:2]:
            q = urllib.parse.urlencode({"q": f'title:"{name}"', "p": 25, "api_key": self.key})
            try:
                root = ET.fromstring(self.get(f"https://api.springernature.com/openaccess/jats?{q}",
                                              "application/xml") or "<x/>")
            except ET.ParseError:
                continue
            for article in root.iter():
                if article.tag not in ("article", "book-part-wrapper"):
                    continue
                title = _words(article.find(".//article-title")) or _words(article.find(".//book-part-meta//title"))
                ids = {e.get("pub-id-type") or e.get("book-part-id-type"): "".join(e.itertext()).strip()
                       for e in article.iter() if e.tag in ("article-id", "book-part-id")}
                licence = licence_of(" ".join(ET.tostring(e, "unicode") for e in article.iter("license")))
                if not title_names(title, words) or any(d.citation.get("doi") == ids.get("doi") for d in out):
                    continue
                doc = Document(self.citation(id=ids.get("doi", ""), doi=ids.get("doi", ""), pmid=ids.get("pmid", ""),
                                             title=title, year=(article.findtext(".//pub-date/year") or "")[:4],
                                             licence=licence or "not stated", about=disease, source="Springer Nature"),
                               dp.sections_from_jats(ET.tostring(article, "unicode")))
                if not dp.open_for_use(licence):
                    doc.citation["use"] = "research only"
                if doc.size >= MIN_CLINICAL_CHARACTERS:
                    out.append(doc)
                if len(out) >= self.limit:
                    return out
            if out:
                break
        return out


def _words(element: Any) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


class Elsevier(Connector):
    """Elsevier's reviews on the disease, in full, for who has the right to read them: found through Europe PMC (the
    DOIs of Elsevier, 10.1016), read from its Article Retrieval API with a key (``ELSEVIER_API_KEY``) and, from
    outside the subscriber's network, the institution's token (``ELSEVIER_INSTTOKEN``). Its terms allow text mining to
    subscribing institutions for non-commercial research: always research only. An article one has no right to comes
    without its text, and is not read."""

    name = "elsevier"
    key_env = "ELSEVIER_API_KEY"

    def documents(self, disease: str, words: Iterable[str]) -> list[Document]:
        import xml.etree.ElementTree as ET

        words = [w for w in words if w]
        query = (f'TITLE:"{words[0] if words else disease}" AND DOI:10.1016* AND PUB_TYPE:"review" '
                 'AND NOT TITLE:"meta-analysis"')
        q = {"query": query, "format": "json", "resultType": "core", "pageSize": 25, "sort": "CITED desc"}
        hits = _json(self.get(f"{EPMC}/search?{urllib.parse.urlencode(q)}", "application/json")).get(
            "resultList", {}).get("result", [])
        keys = {"apiKey": self.key, "httpAccept": "text/xml", "view": "FULL"}
        if os.environ.get("ELSEVIER_INSTTOKEN", "").strip():
            keys["insttoken"] = os.environ["ELSEVIER_INSTTOKEN"].strip()
        out = []
        for r in hits:
            if len(out) >= self.limit:
                break
            if not r.get("doi") or not title_names(r.get("title", ""), words):
                continue
            try:
                root = ET.fromstring(self.get(f"https://api.elsevier.com/content/article/doi/{r['doi']}?"
                                              f"{urllib.parse.urlencode(keys)}", "text/xml") or "<x/>")
            except ET.ParseError:
                continue
            doc = Document({**self.citation(id=r["doi"], doi=r["doi"], pmid=r.get("pmid", ""), title=r.get("title", ""),
                                            year=r.get("pubYear", ""), licence=self.source.licence, about=disease,
                                            source="Elsevier"), "use": "research only"}, elsevier_sections(root))
            if doc.size >= MIN_CLINICAL_CHARACTERS:
                out.append(doc)
        return out


def elsevier_sections(root: Any, limit: int = dp.SECTION_CHARACTERS) -> list[tuple[str, str]]:
    """The clinical sections of an article in Elsevier's XML (``ce:section``, ``ce:section-title``, ``ce:para``)."""
    def name(e: Any) -> str:
        return str(e.tag).rsplit("}", 1)[-1]

    lines: list[lf.Line] = []

    def walk(e: Any, depth: int) -> None:
        for child in e:
            if name(child) == "section":
                walk(child, depth + 1)
            elif name(child) == "section-title":
                lines.append(lf.Line(1, _words(child), max(1, depth)))
            elif name(child) in ("para", "simple-para"):
                lines.append(lf.Line(1, _words(child)))
            else:
                walk(child, depth)

    for body in root.iter():
        if name(body) == "body":
            walk(body, 0)
    return lf.whole(lf.Book("Text", pages=1, lines=[x for x in lines if x.text]), limit)


CONNECTORS: dict[str, type[Connector]] = {c.name: c for c in (EuropePmcReviews, PubmedAbstracts, NcbiBookshelf,
                                                               Documents, PdfFolder, Website, MedlinePlus,
                                                               SpringerOpen, Elsevier)}


def profile_sources(index: SourcesIndex, research: bool = False) -> tuple[list[Source], list[Skipped]]:
    """The sources a disease profile reads: marked for the profiles, reachable now, with a known connector; a
    research-only source only when the run asks for research sources. The others are listed with why."""
    use, skipped = [], []
    for s in index.sources:
        if not s.profiles or s.kind == "document" or s.connector == "wikipedia_index":
            continue
        if s.connector not in CONNECTORS:
            skipped.append(Skipped(s.id, f"connector {s.connector or '(none)'} unknown"))
        elif s.status not in ("in_use", "available"):
            skipped.append(Skipped(s.id, f"status {s.status}: {s.how_to_reach or 'not reachable now'}"))
        elif s.research_only and not research:
            skipped.append(Skipped(s.id, "research only: read with --research"))
        elif s.connector == "ncbi_bookshelf" and not NcbiBookshelf(s).folder.is_dir():
            skipped.append(Skipped(s.id, "its archive is not on this computer: python3 scripts/open_library.py "
                                         f"{s.query or 'statpearls'}"))
        elif s.connector == "website" and not s.research_only and not dp.open_for_use(s.licence):
            skipped.append(Skipped(s.id, f"licence {s.licence or '(none)'} not open: mark it as research only"))
        elif (key := CONNECTORS[s.connector].key_name(s)) and not os.environ.get(key, "").strip():
            skipped.append(Skipped(s.id, f"key {key} missing"))
        else:
            use.append(s)
    return use, skipped


def read_sources(disease: str, words: Iterable[str], index: SourcesIndex, *, research: bool = False,
                 get: Fetch = fetch, other_names: Iterable[str] = ()) -> Reading:
    """Every document the profile sources give for a disease, the same publication once (by PMID, PMCID, DOI).
    ``other_names``: its names in other languages (Italian), for what is not indexed in English: the books and
    documents of a folder, the sites."""
    words = list(words)
    all_words = list(dict.fromkeys([*words, *other_names]))
    sources, skipped = profile_sources(index, research)
    reading = Reading(skipped=list(skipped))
    seen: set[str] = set()
    for s in sources:
        cls = CONNECTORS[s.connector]
        connector = cls(s, get, index) if cls is Documents else cls(s, get)
        try:
            docs = connector.documents(disease, all_words if s.connector in ("pdf_folder", "website") else words)
        except Exception as error:          # a broken source is reported, the others are still read
            reading.skipped.append(Skipped(s.id, f"error: {type(error).__name__}: {error}"[:300]))
            continue
        kept = 0
        for d in docs:
            if d.citation.get("use") == "research only" and not research:
                continue
            keys = {str(d.citation.get(k) or "").lower() for k in ("pmid", "pmcid", "doi")} - {""}
            ident = str(d.citation.get("id") or "").lower()
            if ident.startswith("pmc"):
                keys.add(ident)
            if keys & seen:
                continue
            seen |= keys
            reading.documents.append(d)
            kept += 1
        reading.per_source[s.id] = kept
    return reading


__all__ = ["CONNECTORS", "Connector", "Document", "Documents", "Elsevier", "EuropePmcReviews", "MedlinePlus",
           "NcbiBookshelf", "PdfFolder", "PubmedAbstracts", "Reading", "Skipped", "SpringerOpen", "Website", "about",
           "clinical_sections", "elsevier_sections", "fetch", "file_text", "licence_of", "profile_sources",
           "pubmed_articles", "read_sources", "title_names"]
