"""The open books of the National Library of Medicine, from the archive it offers for automated reading (30 December
2026).

    python3 scripts/open_library.py statpearls genereviews NBK25497 ...
    python3 scripts/open_library.py --list "internal medicine"      # the books of the archive with these words

NCBI Bookshelf's pages may not be taken by automated processes; its Literature Archive (NLM LitArch, open-access subset)
may, by its own service. A book comes as one compressed file; only the texts of its chapters (``.nxml``) are kept, in
``data/private/litarch/<name>`` (never committed), where the connector ``ncbi_bookshelf`` reads them and the memory of
the library keeps them. Each book has its licence, inside its files: StatPearls CC BY-NC-ND, GeneReviews its own; both
for research only.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/"
BOOKS = {"statpearls": "NBK430685", "genereviews": "NBK1116"}
FOLDER = ROOT / "data" / "private" / "litarch"


def opened(address: str):
    return urllib.request.urlopen(urllib.request.Request(  # noqa: S310  an https address of the archive
        address, headers={"User-Agent": "melampo-open-library/1.0"}), timeout=300)


def catalogue(text: str) -> list[dict[str, str]]:
    """The archive's list of its books. Each field is known by what it is, not by its place or its name: the file ends
    in ``.tar.gz``, the accession is an NBK number, the title is the first field after the file."""
    out = []
    for row in csv.reader(io.StringIO(text)):
        row = [x.strip() for x in row]
        file = next((x for x in row if x.endswith(".tar.gz")), "")
        if not file:
            continue
        number = next((x for x in row if re.fullmatch(r"NBK\d+", x)), "") or \
            file.rsplit("_", 1)[-1].removesuffix(".tar.gz")
        title = next((x for x in row[row.index(file) + 1:] if x and x != number), "")
        out.append({"file": file, "title": title, "accession": number})
    return out


def unpack(stream, folder: Path) -> int:
    """The chapters of a book, one file each, written flat; nothing else of the archive is written. A name that
    leaves the folder cannot: only its last part is used."""
    fresh = folder.with_name(folder.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    n = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if member.isfile() and name.endswith(".nxml"):
                data = tar.extractfile(member)
                if data is not None:
                    (fresh / name).write_bytes(data.read())
                    n += 1
    if not n:
        shutil.rmtree(fresh)
        return 0
    shutil.rmtree(folder, ignore_errors=True)
    fresh.rename(folder)
    return n


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("books", nargs="*", help="statpearls, genereviews, or the NBK number of a book")
    ap.add_argument("--list", default="", help="only list the books of the archive whose title has these words")
    ap.add_argument("--folder", type=Path, default=FOLDER)
    args = ap.parse_args(argv)
    with opened(ARCHIVE + "file_list.csv") as r:
        books = catalogue(r.read().decode("utf-8", "replace"))
    if args.list:
        words = args.list.lower().split()
        for b in books:
            if all(w in b["title"].lower() for w in words):
                print(b["accession"], b["title"], sep="\t")
        return 0
    failed = 0
    for name in args.books:
        number = BOOKS.get(name.lower(), name.upper())
        book = next((b for b in books if b["accession"].upper() == number), None)
        if book is None:
            print(f"{name}: not in the open-access subset of the archive", file=sys.stderr)
            failed += 1
            continue
        with opened(ARCHIVE + book["file"]) as r:
            n = unpack(r, args.folder / name.lower())
        print(f"{name}: {n} chapters, {book['title']}")
        failed += not n
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
