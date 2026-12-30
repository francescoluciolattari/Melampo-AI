"""What every source gives for a disease, before spending anything (29 December 2026): no model, no cost.

    python3 scripts/sources_check.py --diseases "acute cholecystitis,gout" [--research] [--mondo mondo.obo] --out out/
    python3 scripts/sources_check.py --common [--curated curated.json] ...     # the common diseases, the queue
    python3 scripts/sources_check.py --library                                 # the files of the folders only

It asks every source the index marks for the profiles (``data/reference/sources.yml``) exactly as the review of the
diseases does (``disease_review.py``), and says for each disease and each source how many documents, sections and
characters it gives, or why it gives none: switched off, key missing, licence, a file that cannot be read. So a source
just added is tried before a run that costs. With ``--common`` it does so for the common diseases
(``data/common_diseases_reference.tsv``) and writes the queue of their review: the diseases without any profile first
(``--curated``: the file of ``curated_profiles.py``), those with more texts before the others, with what reading them
should cost.

``sources_check.json`` and ``sources_check.md`` hold counts, titles and pages, never a text: they may leave the
computer even when the books may not.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.memory import literature_connectors as lc  # noqa: E402
from melampo.memory import sources_index as si  # noqa: E402

COMMON = HERE.parent / "data" / "common_diseases_reference.tsv"
TEXT_USD = 0.14         # a text read by the two interpreters and judged (34 texts for 4.75 USD, 19 December 2026); a
#                         text is at most dp.SECTION_CHARACTERS, a word about 6 characters


def library(index: si.SourcesIndex) -> list[dict]:
    """The files of every folder of the index, each read once into the memory of the library: whether it can be read,
    and what reading the whole of it would cost. An archive of many chapters is one line."""
    out = []
    for s in index.sources:
        if s.connector not in ("pdf_folder", "ncbi_bookshelf"):
            continue
        source = lc.CONNECTORS[s.connector](s)
        files = source.files()
        if not files:
            continue
        memory = source.memory(files)
        rows = memory.documents(source.folder)
        memory.close()
        if s.connector == "ncbi_bookshelf":
            rows = [{"file": f"{len(rows)} chapters", "title": s.title, "problem": "",
                     **{k: sum(r[k] for r in rows) for k in ("pages", "words", "headings", "scanned", "unread")}}]
        out += [{"source": s.id, "file": Path(r["file"]).name, "title": r["title"], "pages": r["pages"],
                 "words": r["words"], "headings": r["headings"], "scanned_pages": r["scanned"],
                 "unread_pages": r["unread"], "whole_usd": round(r["words"] * 6 / dp.SECTION_CHARACTERS * TEXT_USD, 2),
                 "problem": r["problem"] or ("" if r["headings"] else
                                             "no headings: read by its passages (or write parts: in its .yml)")}
                for r in rows]
    return out


def check(diseases: list[tuple[str, list[str], list[str]]], index: si.SourcesIndex, *, research: bool = False,
          get: lc.Fetch = lc.fetch) -> list[dict]:
    """(name, English names, names in other languages) of each disease -> what every source gives for it."""
    out = []
    for name, words, others in diseases:
        reading = lc.read_sources(name, words, index, research=research, get=get, other_names=others)
        out.append({"disease": name, "documents": len(reading.documents), "per_source": dict(reading.per_source),
                    "characters": sum(d.size for d in reading.documents),
                    "read": [{"source": d.citation.get("source_id", ""), "title": str(d.citation.get("title", ""))[:160],
                              **{k: d.citation[k] for k in ("book", "pages", "year", "licence", "use")
                                 if d.citation.get(k)},
                              "sections": [t for t, _ in d.sections], "characters": d.size}
                             for d in reading.documents],
                    "skipped": {x.source: x.reason for x in reading.skipped}})
    return out


def names_of(name: str, mondo: dp.Terms | None, mondo_id: str = "") -> list[str]:
    mondo_id = mondo_id or (mondo.find(name, prefix="MONDO:") if mondo else "") or ""
    words = [name, *([mondo.names.get(mondo_id, ""), *mondo.synonyms.get(mondo_id, [])] if mondo and mondo_id else [])]
    kept: dict[str, str] = {}
    for w in words:
        if len(w) > 3:
            kept.setdefault(dp.norm(w), w)
    return list(kept.values())[:8]


def italian_names(ids: dict[str, str], mondo: dp.Terms | None) -> dict[str, list[str]]:
    """The names Wikidata has in Italian and English for each MONDO id (CC0): what finds a disease in an Italian
    book. Acronyms and very short names are left out: they are the name of too many things."""
    if not mondo:
        return {}
    import disease_names as dn

    ordered, out = sorted({i for i in ids.values() if i}), {}
    for start in range(0, len(ordered), dn.BATCH):
        for i, names in dn.read(dn.ask(dn.query(ordered[start:start + dn.BATCH], mondo.xrefs))).items():
            out[i] = sorted(n for n in names if len(n) > 4 and not n.isupper())
    return {name: out.get(i, []) for name, i in ids.items()}


def common() -> list[dict]:
    rows = [x for x in COMMON.read_text("utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return list(csv.DictReader(rows, delimiter="\t"))


def known(curated: Path | None) -> dict[str, tuple[int, int]]:
    """MONDO id -> (manifestations, those with a weight) of the curated profiles."""
    if curated is None:
        return {}
    return {p["disease_id"]: (len(p["manifestations"]), sum(1 for m in p["manifestations"] if
                              m.get("frequency") is not None or m.get("typicality")))
            for p in json.loads(curated.read_text("utf-8"))["profiles"]}


def markdown(found: list[dict], files: list[dict], research: bool) -> str:
    out = ["# What the sources give (no model, no cost)", ""]
    if files:
        out += ["## The files of the library", "", "| File | Pages | Words | Headings | Scanned | Reading all of it, USD | Problem |", "|---|---|---|---|---|---|---|"]
        out += [f"| {f['title']} ({f['file']}) | {f['pages']} | {f['words']} | {f['headings']} | {f['scanned_pages']} | "
                f"about {f['whole_usd']} | {f['problem'] or 'none'} |" for f in files] + [""]
    if found:
        sources = sorted({s for r in found for s in r["per_source"]})
        out += [f"## The diseases ({'research and open' if research else 'open'} sources)", "",
                "| Disease | Known today | Texts | " + " | ".join(sources) + " |", "|---" * (3 + len(sources)) + "|"]
        for r in found:
            known_ = f"{r['known'][0]} ({r['known'][1]} with a weight)" if "known" in r else ""
            out.append(f"| {r['disease']} | {known_} | {r['documents']} | "
                       + " | ".join(str(r["per_source"].get(s, 0)) for s in sources) + " |")
        texts = sum(r["documents"] for r in found)
        out += ["", f"Diseases with no text: {sum(1 for r in found if not r['documents'])} of {len(found)}. "
                    f"Texts: {texts}. Reading them all: about {texts * TEXT_USD:.0f} USD.", ""]
        why = {s: x for r in found for s, x in r["skipped"].items()}
        out += ["## Sources that gave nothing, and why", ""] + [f"- {s}: {x}" for s, x in sorted(why.items())]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--diseases", default="", help="names separated by commas")
    ap.add_argument("--common", action="store_true", help="the common diseases of data/common_diseases_reference.tsv")
    ap.add_argument("--first", type=int, default=0, help="with --common: only the first N of the queue (0: all)")
    ap.add_argument("--library", action="store_true", help="only the files of the folders")
    ap.add_argument("--research", action="store_true", help="also the sources for research only")
    ap.add_argument("--curated", type=Path, help="curated.json: what is known today")
    ap.add_argument("--mondo", type=Path, help="mondo.obo: the other names of each disease")
    ap.add_argument("--index", type=Path, default=si.SOURCES)
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args(argv)
    index = si.SourcesIndex.load(args.index)
    mondo = dp.Terms.from_obo(args.mondo.read_text("utf-8", "replace").splitlines()) if args.mondo else None
    today = known(args.curated)
    ids: dict[str, str] = {}
    if args.common:
        rows = common()
        rows.sort(key=lambda r: today.get(r["mondo_id"], (0, 0))[1])        # stable: the order of the list
        ids = {r["query_name"]: r["mondo_id"] for r in (rows[: args.first] if args.first else rows)}
    for name in (x.strip() for x in args.diseases.split(",")):
        if name:
            ids[name] = (mondo.find(name, prefix="MONDO:") if mondo else "") or ""
    files = library(index)
    found: list[dict] = []
    if not args.library:
        folders = any(f["headings"] or f["words"] for f in files) or args.research
        others = italian_names(ids, mondo) if folders else {}
        found = check([(n, names_of(n, mondo, i), others.get(n, [])) for n, i in ids.items()], index,
                      research=args.research)
        for r in found:
            if args.curated:
                r["known"] = today.get(ids[r["disease"]], (0, 0))
        if args.common:
            found.sort(key=lambda r: (r.get("known", (0, 0))[1] > 0, -r["documents"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sources_check.json").write_text(json.dumps(
        {"research": args.research, "library": files, "diseases": found}, indent=1, ensure_ascii=False), "utf-8")
    text = markdown(found, files, args.research)
    (args.out / "sources_check.md").write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
