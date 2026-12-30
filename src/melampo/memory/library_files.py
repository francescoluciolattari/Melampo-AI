"""The books and documents of a folder (29 December 2026): a file of any common format read with its headings, and the
part of it that speaks of one disease.

Until then a PDF of a folder was read only when its title named the disease: a publication, or one chapter in a file
of its own. A textbook is one file on hundreds of diseases, and gave nothing. Now a file is read once into lines, each
with its page and, when it is a heading, its level; a disease is looked for in the headings, and what is read is the
part under that heading, up to the next heading of the same level, its sections on the presentation, the examination,
the laboratory and the imaging first.

Formats: the archive of the National Library of Medicine (``.nxml``), PDF (its text and the size of its characters, through poppler; its bookmarks when it has them; a page without
text is a scan, read by ``tesseract`` when it is installed), EPUB, Word (.docx), HTML, Markdown, plain text. A file
that cannot be read says why (``Book.problem``): it is never skipped in silence.

Reading a book takes a minute or more, so what was read is kept in ``data/private/library_cache`` (never committed),
under the fingerprint of the file. Nothing here uses a model and nothing leaves the computer.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

from . import disease_profiles as dp
from .sources_index import ROOT

FORMATS = (".pdf", ".epub", ".docx", ".html", ".htm", ".md", ".txt", ".nxml")
CACHE = ROOT / "data" / "private" / "library_cache"
VERSION = "3"                 # of the reading: a change reads the files again
LEAST = 200                   # characters under a heading: fewer are a table of contents or an index, not a text
# the Italian headings beside ``dp.SECTION_WORDS`` and ``dp.SECTION_EXCLUDED`` (English)
CLINICAL_IT = re.compile(r"\b(clinic[aoi]|sintom\w*|segn[io]|manifestazion\w*|presentazione|diagnos\w*|esam[ei]|"
                         r"anamnesi|laboratorio|immagin[ie]|radiolog\w*|ecografi\w*|decorso|semeiotica)\b", re.I)
EXCLUDED_IT = re.compile(r"\b(terapi\w*|trattament\w*|prognosi|epidemiologi\w*|prevenzione|fattori di rischio|"
                         r"bibliografia|gestione|metodi)\b", re.I)
# the headings that name a section and no subject ("Signs and symptoms", "Terapia"): after a disease's heading they are
# its sections, even when the file gives them the same level
_SECTION_NAMES = frozenset("""clinical features feature presentation manifestations manifestation picture signs sign
symptoms symptom findings finding history physical examination laboratory investigations investigation imaging radiology
radiologic radiological diagnosis diagnostic differential evaluation course complications complication treatment therapy
management prognosis outcome epidemiology etiology aetiology causes pathogenesis pathophysiology pathology prevention
definition introduction overview general considerations essentials screening tests studies data
quadro clinico clinica clinici segni segno sintomi sintomatologia manifestazioni presentazione esame esami obiettivo
anamnesi laboratorio strumentali immagini radiologia diagnosi differenziale decorso complicanze complicazioni terapia
trattamento prognosi epidemiologia eziologia cause patogenesi fisiopatologia patologia anatomia prevenzione definizione
introduzione generalità medica chirurgica per e di and of the or in""".split())
_NUMBER = re.compile(r"^\s*((chapter|capitolo|section|sezione|part|parte)\s+)?(\d+|[ivxlc]+)?([.\-:]\d+)*[.\-:)\s]+", re.I)


@dataclass
class Line:
    page: int
    text: str
    level: int = 0            # 0: text; 1: the highest heading, 2: the next...


@dataclass
class Book:
    title: str
    pages: int = 0
    lines: list[Line] = field(default_factory=list)
    scanned: int = 0          # pages read by recognition of the characters
    unread: int = 0           # pages without text that could not be recognised
    problem: str = ""         # why the file gives nothing
    year: str = ""            # of its first publication, when the file says it

    @property
    def words(self) -> int:
        return sum(len(x.text.split()) for x in self.lines)

    @property
    def headings(self) -> int:
        return sum(1 for x in self.lines if x.level)

    @property
    def text(self) -> str:
        return "\n".join(x.text for x in self.lines)


@dataclass
class Part:
    """What a book says of a disease: the heading it stands under, its sections, its pages in the file."""
    heading: str
    sections: list[tuple[str, str]]
    first_page: int
    last_page: int


# -- reading a file --------------------------------------------------------------------------------------------------

_MEMORY: dict[tuple[str, int, int], Book] = {}


def read_book(path: Path, cache: Path | None = None) -> Book:
    """The file read once: from memory, from the cache, or from the file."""
    try:
        stat = path.stat()
    except OSError as error:
        return Book(path.stem, problem=f"cannot be opened: {error.strerror}")
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _MEMORY:
        return _MEMORY[key]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    # whether scans can be recognised is part of what was read: installing tesseract reads them
    name = f"{digest.hexdigest()[:32]}-{VERSION}{'-ocr' if shutil.which('tesseract') else ''}.json.gz"
    kept = (cache or CACHE) / name
    book = None
    if kept.exists():
        try:
            data = json.loads(gzip.decompress(kept.read_bytes()))
            book = Book(**{**data, "lines": [Line(*x) for x in data["lines"]]})
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            book = None
    if book is None:
        reader = _READERS.get(path.suffix.lower())
        try:
            book = reader(path) if reader else Book(path.stem, problem=f"format {path.suffix or '(none)'} not read")
        except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError, ValueError) as error:
            book = Book(path.stem, problem=f"cannot be read: {type(error).__name__}: {error}"[:200])
        if not book.problem and not book.lines:
            book.problem = "no text found"
        if not book.problem and path.suffix.lower() == ".pdf":      # the others are read in no time
            kept.parent.mkdir(parents=True, exist_ok=True)
            data = {**asdict(book), "lines": [[x.page, x.text, x.level] for x in book.lines]}
            kept.write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False).encode("utf-8")))
    _MEMORY[key] = book
    return book


def _run(command: list[str], timeout: float, env: dict[str, str] | None = None) -> tuple[bytes, str]:
    """What a program writes, and why it failed ("" when it did not)."""
    try:
        done = subprocess.run(command, capture_output=True, check=False, timeout=timeout, env=env)
    except FileNotFoundError:
        return b"", f"{command[0]} is not installed (poppler-utils, tesseract-ocr)"
    except subprocess.TimeoutExpired:
        return b"", f"{command[0]}: more than {int(timeout)} seconds"
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip().splitlines()
        text = said[-1] if said else f"error {done.returncode}"
        return b"", "protected by a password" if "password" in text.lower() else f"{command[0]}: {text}"[:200]
    return done.stdout, ""


@dataclass
class _Run:
    """A line of a PDF as the page has it: where it stands, how large and how bold its characters are."""
    page: int
    top: int
    left: int
    right: int
    size: int
    bold: bool
    text: str


def _pdf(path: Path) -> Book:
    raw, problem = _run(["pdftohtml", "-xml", "-i", "-q", "-enc", "UTF-8", "-stdout", str(path)], 1800)
    if problem:
        return Book(path.stem, problem=problem)
    xml = raw.decode("utf-8", "replace")
    pages = list(re.finditer(r'<page number="(\d+)"[^>]*>(.*?)</page>', xml, re.S))
    if not pages:
        return Book(path.stem, problem="not a PDF, or a PDF without pages")
    sizes: dict[str, int] = {}
    runs: list[_Run] = []
    empty: list[int] = []
    for m in pages:
        number, body = int(m.group(1)), m.group(2)
        for f in re.finditer(r'<fontspec id="(\d+)" size="(-?\d+)"', body):
            sizes[f.group(1)] = int(f.group(2))
        here = _runs(number, body, sizes)
        runs += here
        if not any(re.search(r"\w", r.text) for r in here):
            empty.append(number)
    lines = _with_levels(runs, _outline(xml))
    book = Book(path.stem, pages=len(pages), lines=lines)
    if empty:
        book.scanned, book.unread = _recognise(path, empty, lines)
        lines.sort(key=lambda x: x.page)      # stable: the lines of a page keep their order
        if not lines:
            book.problem = ("scanned pages without text: tesseract is not installed" if not shutil.which("tesseract")
                            else "scanned pages: no text recognised")
    return book


def _runs(page: int, body: str, sizes: dict[str, int]) -> list[_Run]:
    """The lines of a page, in the order the file gives them (a page in two columns keeps its columns): the pieces
    that follow one another on the same line joined."""
    out: list[_Run] = []
    for t in re.finditer(r'<text top="(-?\d+)" left="(-?\d+)" width="(-?\d+)" height="(-?\d+)" font="(\d+)">(.*?)</text>',
                         body, re.S):
        top, left, width = int(t.group(1)), int(t.group(2)), int(t.group(3))
        inner = t.group(6)
        text = html.unescape(re.sub(r"<[^>]+>", "", inner)).replace("\u00a0", " ")
        if not text.strip():
            continue
        size = sizes.get(t.group(5), 0)
        plain = re.sub(r"<b>.*?</b>", "", inner, flags=re.S)
        bold = not re.search(r"\w", re.sub(r"<[^>]+>", "", plain))
        last = out[-1] if out else None
        if last and abs(last.top - top) <= max(3, size // 3) and -2 <= left - last.right <= max(size, 6) * 2:
            glue = "" if last.text.endswith(" ") or text.startswith(" ") or left - last.right <= 1 else " "
            last.text += glue + text
            last.right, last.bold = left + width, last.bold and bold
            last.size = max(last.size, size)
        else:
            out.append(_Run(page, top, left, left + width, size, bold, text))
    for r in out:
        r.text = " ".join(r.text.split())
    return out


def _outline(xml: str) -> list[tuple[int, int, str]]:
    """The bookmarks of a PDF: (depth, page, title)."""
    out, depth = [], 0
    m = re.search(r"<outline>.*</outline>", xml, re.S)
    for t in re.finditer(r'<(/?)outline>|<item page="(\d+)">(.*?)</item>', m.group(0) if m else "", re.S):
        if t.group(2):
            out.append((depth, int(t.group(2)), " ".join(html.unescape(re.sub(r"<[^>]+>", "", t.group(3))).split())))
        else:
            depth += -1 if t.group(1) else 1
    return [x for x in out if x[2]]


def _heading_like(text: str) -> bool:
    return (3 <= len(text) <= 120 and len(text.split()) <= 15 and not text.endswith((".", ",", ";", ":"))
            and re.search(r"[^\W\d_]{3}", text) is not None and not re.search(r"\.{4,}|(\. ){3,}", text))


def _with_levels(runs: list[_Run], outline: list[tuple[int, int, str]]) -> list[Line]:
    """The lines with the level of the headings: the bookmarks' depth when the file has them; then the lines larger
    than the text, or bold on a line of their own, by size. The lines repeated at the edge of the pages (the title of
    the book or of the chapter, the page number) are left out: they are not the beginning of anything."""
    characters: Counter[int] = Counter()
    for r in runs:
        characters[r.size] += len(r.text)
    body = characters.most_common(1)[0][0] if characters else 0
    by_page: dict[int, list[_Run]] = {}
    for r in runs:
        by_page.setdefault(r.page, []).append(r)
    edges: dict[tuple[str, int], set[int]] = {}
    at_edge: set[int] = set()
    for page, here in by_page.items():
        ordered = sorted(here, key=lambda r: r.top)
        for r in ordered[:2] + ordered[-2:]:
            at_edge.add(id(r))
            edges.setdefault((re.sub(r"\d+", "", dp.norm(r.text)).strip(), r.size), set()).add(page)

    def repeated(r: _Run) -> bool:
        words = re.sub(r"\d+", "", dp.norm(r.text)).strip()
        return id(r) in at_edge and (not words or len(edges.get((words, r.size), ())) >= 3)

    runs = [r for r in runs if not repeated(r)]
    styles = sorted({(-r.size, not r.bold) for r in runs if _heading_like(r.text)
                     and (r.size > body or (r.bold and r.size >= body))})
    marks: dict[int, list[tuple[int, str]]] = {}
    for depth, page, title in outline:
        marks.setdefault(page, []).append((depth, title))
    deepest = max((d for d, _, _ in outline), default=0)
    out: list[Line] = []
    last: _Run | None = None
    for r in runs:
        style = (-r.size, not r.bold)
        level = (deepest + 1 + styles.index(style)) if style in styles and _heading_like(r.text) else 0
        mark = next((x for x in marks.get(r.page, []) if dp.norm(r.text) and (
            dp.norm(x[1]) == dp.norm(r.text) or (level and dp.norm(_NUMBER.sub("", x[1])) == dp.norm(
                _NUMBER.sub("", r.text))))), None)
        if mark:
            marks[r.page].remove(mark)
            level = mark[0]
        previous = out[-1] if out else None
        if (level and previous and last and previous.level == level and last.page == r.page and not mark
                and 0 < r.top - last.top <= 2 * max(r.size, 1) + 4 and len(previous.text) + len(r.text) <= 160):
            previous.text += " " + r.text               # a heading on two lines
        else:
            out.append(Line(r.page, r.text, level))
        last = r
    # a bookmark whose words are not found on its page (written in small capitals, or an image): the page begins it
    for page, left in marks.items():
        for depth, title in left:
            at = next((i for i, x in enumerate(out) if x.page >= page), len(out))
            out.insert(at, Line(page, title, depth))
    return _joined(out)


def _joined(lines: list[Line]) -> list[Line]:
    """A word divided at the end of a line is written whole ("inflamma-" "tion")."""
    out: list[Line] = []
    for x in lines:
        if out and not out[-1].level and not x.level and re.search(r"[^\W\d_]-$", out[-1].text) and x.text[:1].islower():
            head, _, rest = x.text.partition(" ")
            out[-1].text = out[-1].text[:-1] + head
            if not rest:
                continue
            x = Line(x.page, rest)
        out.append(x)
    return out


def _recognise(path: Path, pages: list[int], lines: list[Line]) -> tuple[int, int]:
    """The pages that are images, read by tesseract in Italian and English; how many were read and how many not."""
    if not shutil.which("tesseract") or not shutil.which("pdftoppm"):
        return 0, len(pages)
    said, _ = _run(["tesseract", "--list-langs"], 30)
    have = set(said.decode("utf-8", "replace").split())
    languages = "+".join(x for x in ("ita", "eng") if x in have) or "eng"

    def read(page: int) -> list[Line]:
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "page"
            _, problem = _run(["pdftoppm", "-r", "300", "-gray", "-png", "-singlefile", "-f", str(page), "-l",
                               str(page), str(path), str(image)], 120)
            text = b"" if problem else _run(["tesseract", f"{image}.png", "-", "-l", languages], 300,
                                            {**os.environ, "OMP_THREAD_LIMIT": "1"})[0]
        return plain_lines(text.decode("utf-8", "replace"), page)

    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:       # a page takes seconds, a book has hundreds
        found = list(pool.map(read, pages))
    lines += levels_by_number(without_running_titles(found))
    done = sum(1 for x in found if x)
    return done, len(pages) - done


def levels_by_number(lines: list[Line]) -> list[Line]:
    """The headings of recognised pages have no size. In a book that numbers its sections (1.1, 1.1.2), one without a
    number is the title of a chapter when it opens its page, and otherwise stands under the numbered ones: a label of
    a figure must not take the pages that follow."""
    depth = [m.group(1).count(".") + 1 for x in lines if x.level and (m := re.match(r"(\d+(?:\.\d+)+)[.)]?\s", x.text))]
    if not depth:
        return lines
    seen: Counter[int] = Counter()
    for x in lines:
        seen[x.page] += 1
        if x.level and not re.match(r"\d+(\.\d+)*[.)]?\s", x.text):
            x.level = 1 if seen[x.page] <= 2 else max(depth) + 1
    return lines


def without_running_titles(pages: list[list[Line]]) -> list[Line]:
    """The lines of recognised pages without what is repeated at their edge (the title of the book or of the chapter,
    with the number of the page): read as headings, they would cut the text at every page."""
    def words(x: Line) -> str:
        return re.sub(r"\d+", "", dp.norm(x.text)).strip()

    def edge(page: list[Line]) -> list[Line]:
        return page[:2] + page[-2:] if len(page) > 4 else page

    seen = Counter(w for page in pages for w in {words(x) for x in edge(page)})
    out = []
    for page in pages:
        at_edge = {id(x) for x in edge(page)}
        out += [x for x in page if id(x) not in at_edge or (words(x) and seen[words(x)] < 3)]
    return out


def plain_lines(text: str, page: int = 1) -> list[Line]:
    """The lines of a text without characters' sizes: a heading is a short line of its own, without a full stop, that
    begins with a capital or a number; Markdown's by its marks."""
    rows = text.replace("\f", "\n").splitlines()
    out: list[Line] = []
    blank = [not r.strip() for r in rows]
    taken = -1
    for i, row in enumerate(rows):
        x = " ".join(row.split())
        if not x or i <= taken:
            continue
        marks = re.match(r"(#{1,6})\s+(.+)", x)
        before = i == 0 or blank[i - 1]
        alone = before and (i + 1 == len(rows) or blank[i + 1])
        if before and not alone and not marks and (i + 2 == len(rows) or blank[i + 2]):
            both = f"{x} {' '.join(rows[i + 1].split())}"        # a heading on two lines
            if x[0].isupper() and _heading_like(x) and _heading_like(both) and len(both.split()) <= 8:
                x, alone, taken = both, True, i + 1
        numbered = re.match(r"(\d+(?:\.\d+)*)[.)]?\s+[^\W\d_]", x)
        level = 0
        if marks:
            level, x = len(marks.group(1)), marks.group(2)
        elif _heading_like(x) and len(x.split()) <= 8 and (x.isupper() or (alone and (x[0].isupper() or numbered))):
            level = 1 if x.isupper() else 1 + numbered.group(1).count(".") if numbered else 2
        out.append(Line(page, x, level))
    return _joined(out)


def _plain(path: Path) -> Book:
    return Book(path.stem, pages=1, lines=plain_lines(path.read_text("utf-8", "replace")))


def html_lines(page: str, number: int = 1) -> tuple[str, list[Line]]:
    """The title of a page and its lines: its headings with their level, its paragraphs, list items and cells. What
    is not the page's text (menus, scripts, notes at the foot) is left out."""
    from html.parser import HTMLParser

    blocks = {"p", "li", "td", "th", "dd", "dt", "blockquote", "figcaption", "caption", "div", "section", "article",
              "br", "tr"}
    apart = {"script", "style", "noscript", "template", "nav", "footer", "svg"}

    class Reader(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.lines: list[Line] = []
            self.title, self.words, self.level, self.skip, self.in_title = "", "", 0, 0, False

        def flush(self):
            text = " ".join(self.words.split())
            if text:
                self.lines.append(Line(number, text, self.level))
            self.words = ""

        def handle_starttag(self, tag, attrs):
            if tag in apart:
                self.skip += 1
            elif tag == "title":
                self.in_title = True
            elif re.fullmatch(r"h[1-6]", tag):
                self.flush()
                self.level = int(tag[1])
            elif tag in blocks and not self.level:
                self.flush()

        def handle_endtag(self, tag):
            if tag in apart:
                self.skip = max(0, self.skip - 1)
            elif tag == "title":
                self.in_title = False
            elif re.fullmatch(r"h[1-6]", tag):
                self.flush()
                self.level = 0
            elif tag in blocks and not self.level:
                self.flush()

        def handle_data(self, data):
            if self.in_title:
                self.title += data
            elif not self.skip:
                self.words += data

    reader = Reader()
    reader.feed(page)
    reader.close()
    reader.flush()
    return " ".join(reader.title.split()), reader.lines


def _html(path: Path) -> Book:
    title, lines = html_lines(path.read_text("utf-8", "replace"))
    return Book(title or path.stem, pages=1, lines=lines)


def _epub(path: Path) -> Book:
    """The chapters in their reading order; a chapter counts as a page."""
    with zipfile.ZipFile(path) as z:
        if "META-INF/encryption.xml" in z.namelist() and "META-INF/rights.xml" in z.namelist():
            return Book(path.stem, problem="protected by the seller (DRM): it cannot be read")
        root = ET.fromstring(z.read("META-INF/container.xml"))
        opf = next(e.get("full-path") for e in root.iter() if e.tag.endswith("rootfile"))
        package = ET.fromstring(z.read(opf))
        base = opf.rsplit("/", 1)[0] + "/" if "/" in opf else ""
        items = {e.get("id"): e.get("href") for e in package.iter() if e.tag.endswith("}item")}
        title = next((e.text for e in package.iter() if e.tag.endswith("}title") and e.text), path.stem)
        lines, n = [], 0
        from urllib.parse import unquote

        for ref in (e.get("idref") for e in package.iter() if e.tag.endswith("}itemref")):
            href = unquote(str(items.get(ref) or ""))
            if not href or base + href not in z.namelist():
                continue
            n += 1
            lines += html_lines(z.read(base + href).decode("utf-8", "replace"), n)[1]
    return Book(str(title).strip(), pages=n, lines=lines)


def _docx(path: Path) -> Book:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    lines = []
    for p in root.iter(f"{w}p"):
        text = " ".join("".join(t.text or "" if t.tag == f"{w}t" else " " for t in p.iter()
                                if t.tag in (f"{w}t", f"{w}tab", f"{w}br")).split())
        style = p.find(f"{w}pPr/{w}pStyle")
        m = re.fullmatch(r"(?:heading|titolo|berschrift)\s*(\d)", str(style.get(f"{w}val") if style is not None else ""),
                         re.I)
        if text:
            lines.append(Line(1, text, int(m.group(1)) if m else 0))
    return Book(path.stem, pages=1, lines=lines)


def _nxml(path: Path) -> Book:
    """A chapter or an article of the National Library of Medicine's archive (BITS, JATS): its sections with their
    depth; not its references."""
    root = ET.fromstring(path.read_bytes())

    def words(e: ET.Element | None) -> str:
        return " ".join("".join(e.itertext()).split()) if e is not None else ""

    title = next((t for t in (words(root.find(x)) for x in (
        ".//book-part-meta//title", ".//article-meta//article-title", ".//book-meta//book-title")) if t), path.stem)
    years = [y for y in (d.findtext("year") or "" for d in root.iter() if d.tag in ("pub-date", "date"))
             if re.fullmatch(r"(19|20)\d\d", y)]
    lines: list[Line] = []

    def walk(e: ET.Element, depth: int) -> None:
        for child in e:
            if child.tag == "sec":
                walk(child, depth + 1)
            elif child.tag == "title":
                if depth and words(child):
                    lines.append(Line(1, words(child), depth))
            elif child.tag in ("p", "td", "th", "caption"):
                if words(child):
                    lines.append(Line(1, words(child)))
            elif child.tag not in ("ref-list", "back", "front", "book-part-meta", "book-meta", "article-meta", "sec-meta"):
                walk(child, depth)

    walk(root, 0)
    return Book(title, pages=1, lines=lines, year=min(years, default=""))


_READERS: dict[str, Callable[[Path], Book]] = {".pdf": _pdf, ".epub": _epub, ".docx": _docx, ".html": _html,
                                               ".htm": _html, ".md": _plain, ".txt": _plain, ".nxml": _nxml}


# -- the part of a book on a disease ---------------------------------------------------------------------------------

def _plain_name(text: str) -> str:
    return dp.norm(re.sub(r"(?<=\w)['\u2019]s\b", "", text))


def kind_of(heading: str) -> bool | None:
    """True: a section on how the disease shows and is recognised; False: on something else (treatment, prognosis,
    epidemiology...); None: the heading does not say."""
    if dp.SECTION_EXCLUDED.search(heading) or EXCLUDED_IT.search(heading):
        return False
    return True if dp.SECTION_WORDS.search(heading) or CLINICAL_IT.search(heading) else None


def names_a_section(heading: str) -> bool:
    said = re.findall(r"[^\W\d_]+", heading.lower())
    return bool(said) and all(w in _SECTION_NAMES for w in said) and any(len(w) > 3 for w in said)


def _sections(lines: list[Line], heading: str, limit: int) -> list[tuple[str, str]]:
    """The sections of a part: what stands before its first heading, then its sections on the presentation and the
    diagnosis (a heading that does not say follows the one it stands under); when no heading says so, everything but
    what is about something else."""
    found: list[tuple[str, bool | None, list[str]]] = [(heading, None, [])]
    above: list[tuple[int, bool | None]] = []
    for x in lines:
        if not x.level:
            found[-1][2].append(x.text)
            continue
        above = [a for a in above if a[0] < x.level]
        kind = kind_of(x.text)
        if (above and above[-1][1] is False) or kind is None:
            kind = above[-1][1] if above else None
        above.append((x.level, kind))
        found.append((x.text, kind, []))
    some = any(kind and text for _, kind, text in found[1:])
    out, used = [], 0
    for n, (title, kind, text) in enumerate(found):
        words = " ".join(" ".join(text).split())
        if not words or kind is False or (some and n and not kind):
            continue
        words = words[: max(0, limit - used)]
        if words:
            out.append((title, words))
            used += len(words)
    return out


def parts_on(book: Book, names: Iterable[str], limit: int = dp.SECTION_CHARACTERS) -> list[Part]:
    """The parts of a book whose heading is the disease: a heading that is one of its names and nothing else; when
    there is none, a heading that holds one ("Diagnosis of acute cholecystitis"), unless it is about something else
    (its treatment). Each goes on to the next heading of the same level or higher."""
    wanted = {_plain_name(n) for n in names} - {""}
    if not wanted:
        return []
    exact, holding = [], []
    for i, x in enumerate(book.lines):
        if not x.level:
            continue
        said = _plain_name(_NUMBER.sub("", x.text) or x.text)
        if said in wanted or _plain_name(x.text) in wanted:
            exact.append(i)
        elif kind_of(x.text) is not False and any(f" {n} " in f" {said} " for n in wanted):
            holding.append(i)

    def part(i: int) -> tuple[int, Part | None]:
        level = book.lines[i].level
        end = next((k for k in range(i + 1, len(book.lines)) if 0 < book.lines[k].level <= level and not (
            book.lines[k].level == level and names_a_section(book.lines[k].text))), len(book.lines))
        sections = _sections(book.lines[i + 1:end], book.lines[i].text, limit)
        if sum(len(t) for _, t in sections) < LEAST:
            return end, None
        return end, Part(book.lines[i].text, sections, book.lines[i].page, book.lines[end - 1].page)

    for hits in (exact, holding):
        out, covered = [], 0
        for i in hits:
            if i < covered:                 # a heading inside a part already taken
                continue
            end, got = part(i)
            if got is not None:
                covered = end
                out.append(got)
        if out:
            return out
    return []


def given_parts(book: Book, names: Iterable[str], pages: object, limit: int = dp.SECTION_CHARACTERS) -> list[Part]:
    """The pages a person gave for a disease ({"acute cholecystitis": "120-131"}), for a book whose headings cannot
    be recognised."""
    wanted = {_plain_name(n) for n in names} - {""}
    out = []
    for name, said in pages.items() if isinstance(pages, dict) else []:
        m = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", str(said))
        if _plain_name(str(name)) not in wanted or not m:
            continue
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        sections = _sections([x for x in book.lines if first <= x.page <= last], str(name), limit)
        if sections:
            out.append(Part(str(name), sections, first, last))
    return out


def whole(book: Book, limit: int = dp.SECTION_CHARACTERS) -> list[tuple[str, str]]:
    """The clinical sections of a document that is all on the disease; [] when it has no headings."""
    return _sections(book.lines, book.title, limit) if book.headings else []


__all__ = ["Book", "CACHE", "FORMATS", "Line", "Part", "given_parts", "html_lines", "kind_of", "parts_on", "plain_lines", "read_book",
           "whole"]
