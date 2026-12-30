"""The memory of the library (30 December 2026): every word of every book and document, kept and found again.

A disease was looked for in the titles and the headings only. But a treatise speaks of a disease where no heading
names it: in the differential diagnosis of another one, in the chapter of a symptom, in a table. So each file is read
once, whole, and kept here passage by passage -- each with its document, the headings it stands under and its pages --
in one SQLite file with a full-text index (``data/private/library_memory.sqlite``, never committed: it holds the
books' words). A disease is then found wherever one of its names is written, in English or Italian.

This is a memory outside the models, on purpose: it lasts, it is the same for every interpreter and every model that
will replace them, and each sentence it gives has its book and its page. What the interpreters understand of the
passages, verified, goes into the diseases' profiles, which are the knowledge Melampo reasons with.

It uses no model and nothing leaves the computer. A file already read is not read again unless it changes; a file taken
away is forgotten. What it cannot do: find a disease in a passage that describes it without ever naming it; that takes
an interpreter reading the whole book.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from . import disease_profiles as dp
from . import library_files as lf
from .sources_index import ROOT

MEMORY = ROOT / "data" / "private" / "library_memory.sqlite"
PASSAGE = 3000                  # characters: about a page; a section longer than this is kept in more passages
# what stands under these headings is a list of names or of publications, not a text on a disease
LISTS = re.compile(r"^\W*(\d+\W+)?(subject |analytical )?(index|contents|table of contents|references|bibliography|"
                   r"further reading|suggested readings?|indice( analitico)?|sommario|bibliografia|riferimenti)\W*$", re.I)
VERSION = f"2/{lf.VERSION}/{PASSAGE}"


@dataclass
class Passage:
    file: str
    title: str
    heading: str                # the headings it stands under, the highest first
    first_page: int
    last_page: int
    text: str
    mentions: int = 0


def passages_of(book: lf.Book) -> list[Passage]:
    out: list[Passage] = []
    above: list[tuple[int, str]] = []
    words: list[str] = []
    first = last = 0

    def close() -> None:
        nonlocal words
        text = " ".join(" ".join(words).split())
        if text and not any(LISTS.match(t) for _, t in above):
            out.append(Passage("", book.title, " > ".join(t for _, t in above), first, last, text))
        words = []

    for x in book.lines:
        if x.level:
            close()
            above = [a for a in above if a[0] < x.level] + [(x.level, x.text)]
            continue
        if not words:
            first = x.page
        words.append(x.text)
        last = x.page
        if sum(map(len, words)) >= PASSAGE and x.text.rstrip().endswith((".", ";", ":")) or \
                sum(map(len, words)) >= 2 * PASSAGE:
            close()
    close()
    return out


class LibraryMemory:
    def __init__(self, path: Path | None = None):
        self.path = path or MEMORY
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("CREATE TABLE IF NOT EXISTS about (version TEXT)")
        row = self.db.execute("SELECT version FROM about").fetchone()
        if row is None or row[0] != VERSION:            # read in another way: read again
            self.db.executescript("DROP TABLE IF EXISTS documents; DROP TABLE IF EXISTS passages; DELETE FROM about;")
            self.db.execute("INSERT INTO about VALUES (?)", (VERSION,))
        self.db.execute("CREATE TABLE IF NOT EXISTS documents (file TEXT PRIMARY KEY, stamp TEXT, content TEXT, title TEXT, "
                        "year TEXT, pages INTEGER, words INTEGER, headings INTEGER, scanned INTEGER, unread INTEGER, "
                        "problem TEXT)")
        self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(heading, text, file UNINDEXED, "
                        "first UNINDEXED, last UNINDEXED, tokenize='unicode61 remove_diacritics 2')")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def keep(self, folder: Path, files: Iterable[tuple[Path, str]]) -> int:
        """The files of a folder, (path, title given to it or ""): the new and the changed ones read and kept, those
        no longer there forgotten. How many were read."""
        known = {f: (s, c) for f, s, c in self.db.execute(
            "SELECT file, stamp, content FROM documents WHERE file LIKE ? ESCAPE '\\'", (_under(folder),))}
        here, read = set(), 0
        for path, title in files:
            name, stat = str(path), path.stat()
            stamp = f"{stat.st_size}/{stat.st_mtime_ns}/{title}"
            here.add(name)
            before = known.get(name, ("", ""))
            if before[0] == stamp:
                continue
            content = hashlib.sha256(path.read_bytes()).hexdigest() + "/" + title
            if before[1] == content:            # the same book, only copied again (a run of GitHub)
                self.db.execute("UPDATE documents SET stamp = ? WHERE file = ?", (stamp, name))
                continue
            if name in known:
                self._forget(name)
            book = lf.read_book(path)
            self.db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                name, stamp, content, title or book.title, book.year, book.pages, book.words, book.headings, book.scanned,
                book.unread, book.problem))
            self.db.executemany("INSERT INTO passages (heading, text, file, first, last) VALUES (?,?,?,?,?)", [
                (p.heading, p.text, name, p.first_page, p.last_page) for p in passages_of(book)])
            read += 1
            if read % 200 == 0:
                self.db.commit()
        for name in known.keys() - here:
            self._forget(name)
        self.db.commit()
        return read

    def _forget(self, name: str) -> None:
        self.db.execute("DELETE FROM passages WHERE file = ?", (name,))
        self.db.execute("DELETE FROM documents WHERE file = ?", (name,))

    def documents(self, folder: Path) -> list[dict]:
        columns = ("file", "title", "year", "pages", "words", "headings", "scanned", "unread", "problem")
        return [dict(zip(columns, row, strict=True)) for row in self.db.execute(
            f"SELECT {', '.join(columns)} FROM documents WHERE file LIKE ? ESCAPE '\\' ORDER BY file",
            (_under(folder),))]

    def passages(self, file: str) -> list[Passage]:
        """The whole of a book, passage by passage, in its order."""
        return [Passage(*row) for row in self.db.execute(
            "SELECT p.file, d.title, p.heading, p.first, p.last, p.text FROM passages p JOIN documents d ON "
            "d.file = p.file WHERE p.file = ? ORDER BY p.rowid", (file,))]

    def find(self, names: Iterable[str], folder: Path) -> list[Passage]:
        """Every passage of a folder that writes one of the names, those that write it most first."""
        wanted = list(dict.fromkeys(w for w in (dp.norm(n) for n in names) if len(w) > 3))
        if not wanted:
            return []
        query = " OR ".join('"' + w.replace('"', " ") + '"' for w in wanted)
        rows = self.db.execute(
            "SELECT p.file, d.title, p.heading, p.first, p.last, p.text FROM passages p JOIN documents d ON "
            "d.file = p.file WHERE passages MATCH ? AND p.file LIKE ? ESCAPE '\\' ORDER BY p.rowid",
            (query, _under(folder))).fetchall()
        out = [Passage(*row) for row in rows]
        for p in out:
            p.mentions = mentions(p.text, wanted) + mentions(p.heading, wanted)
        return sorted(out, key=lambda p: -p.mentions)       # stable: the order of the book among equals


def mentions(text: str, names: Iterable[str]) -> int:
    """How many times a text writes the names, the longer ones first (each word counted once)."""
    text, n = dp.norm(text), 0
    for name in sorted({dp.norm(x) for x in names} - {""}, key=len, reverse=True):
        text, found = re.subn(rf"(?<!\S){re.escape(name)}(?!\S)", " ", text)
        n += found
    return n


def _under(folder: Path) -> str:
    return re.sub(r"([\\%_])", r"\\\1", str(folder).rstrip("/")) + "/%"


__all__ = ["LibraryMemory", "MEMORY", "Passage", "mentions", "passages_of"]
