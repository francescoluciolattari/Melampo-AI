"""A book read whole, once, for every disease it speaks of (30 December 2026).

    python3 scripts/library_reading.py --estimate --folder data/private/pdfs                         free: texts and cost
    python3 scripts/library_reading.py --folder data/private/pdfs --book harrison --db memory.db --private --budget 2 \\
        --mondo mondo.obo --hpo hp.obo

The review of a disease reads the parts of a book that name it; a page that speaks of ten diseases was read, and paid,
ten times, and a disease described without its name was never found. Here each page is read once, by the one procedure
of reading, with the directive that asks whose each finding is (``prompt.EVERY_DISEASE``), and what it says goes into the
memory of the evidence (``memory.evidence_memory``) for every disease. The answers of the interpreters stay there too:
a page read is never paid again, whatever is asked of it later.

A finding is kept when both interpreters read it, both name its disease and the two names are one disease of MONDO, the
sentence is in the text, and both judges say the sentence states it. What names no disease of MONDO is counted, and stays
in the answers kept.

**Not measured yet**: the directive has never been given to the interpreters. Before a book, a few pages (``--texts``)
are read and checked.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.memory import evidence_memory as em  # noqa: E402
from melampo.memory import library_files as lf  # noqa: E402
from melampo.memory import library_memory as lm  # noqa: E402
from melampo.reading import Thesaurus, read_text  # noqa: E402
from melampo.reading.normalize import HpoIndex  # noqa: E402
from melampo.reading.prompt import EVERY_DISEASE, reading_prompt  # noqa: E402

DIRECTIVE = hashlib.sha1(reading_prompt("publication", [], EVERY_DISEASE).encode()).hexdigest()[:12]
TEXT_USD = 0.14


def _review():
    spec = importlib.util.spec_from_file_location("disease_review", HERE / "disease_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def texts_of(passages: list[lm.Passage], most: int = dp.SECTION_CHARACTERS) -> list[list[lm.Passage]]:
    """The passages of a book in texts of at most ``most`` characters, in its order."""
    out: list[list[lm.Passage]] = []
    used = 0
    for p in passages:
        if not out or used + len(p.text) > most:
            out.append([])
            used = 0
        out[-1].append(p)
        used += len(p.text)
    return out


def disease_of(card: dict, find: Callable[[str], str]) -> str:
    """The one disease of MONDO both interpreters name, or ""."""
    ids = {find(name) for name in (card.get("diseases") or {}).values()}
    return ids.pop() if len(ids) == 1 and len(card.get("diseases") or {}) > 1 else ""


def read(text: list[lm.Passage], source: dict, memory: em.EvidenceMemory, chats: dict[str, Callable[[str], str]],
         judge: Callable[[str, dict], bool], find: Callable[[str], str], names: dict[str, str], hpo: HpoIndex,
         thesaurus: Thesaurus, dr) -> dict:
    """One text, read once: what it says goes into the memory. Returns the counts."""
    sections = [(p.heading or p.title, p.text) for p in text]
    plain = "\n".join(x for _, x in sections)

    def once(reader: str) -> Callable[[str], str]:
        def chat(prompt: str) -> str:
            key = (plain, reader, DIRECTIVE) if prompt == whole else (prompt, reader, "question")
            kept = memory.reading(*key)
            if kept is None:
                kept = chats[reader](prompt)
                if kept:                    # an answer cut off is no answer: not kept, asked again
                    memory.keep_reading(*key, kept)
            return kept
        return chat

    whole = reading_prompt("publication", sections, EVERY_DISEASE)
    got = read_text(sections, "publication", {r: once(r) for r in chats}, subject=EVERY_DISEASE, hpo=hpo,
                    thesaurus=thesaurus, evidence={"source": source["id"]})
    counts = {"cards": len(got["cards"]), "of_no_disease_of_mondo": 0, "not_agreed": 0, "not_stated": 0, "rows": 0}
    rows: list[dict] = []
    ids: dict[str, str] = {}
    for card in got["cards"]:
        if card["paired_by"] == "one_interpreter" or not card["category"]:
            counts["not_agreed"] += 1
            continue
        if card["category"] not in ("manifestation", "test", "score", "outcome") or (
                card["category"] == "manifestation" and card["specific"] is not True):
            continue
        disease = disease_of(card, find)
        if not disease:
            counts["of_no_disease_of_mondo"] += 1
            continue
        ids[names.get(disease, disease)] = disease
        concept = card["concept"]
        where = next((p for p in text if dp.norm(card["quote"]) in dp.norm(p.text)), text[0])
        for reader in card["readers"]:
            own = card["readings"][reader]
            measure, _ = dr.item_checked({"name": card["name"], "quote": own["quote"],
                                          "measures": own.get("measures") or None}, sections)
            if measure is None:
                counts["not_stated"] += 1
                continue
            measure.pop("measure_refused", None)
            if own.get("direction") and not any(k in measure for k in em.NUMBERS):
                measure["direction"] = own["direction"]
            row = {**measure, "manifestation": card["name"], "category": card["category"], "reader": reader,
                   "readers": list(card["readers"]), "compares": card.get("compares") or "",
                   "observed_by": card["observed_by"] or "", "nature": card.get("nature") or "",
                   "disease": names.get(disease, disease), "key": concept["concept"] or dp.norm(card["name"]),
                   "source": {**source, "pages": str(where.first_page) if where.first_page == where.last_page
                              else f"{where.first_page}-{where.last_page}"}}
            if not judge(row["disease"], row):
                counts["not_stated"] += 1
                continue
            rows.append(row)
    counts["rows"] = len(rows)
    counts["learned"] = memory.learn(rows, diseases=ids, by="library")
    return counts


def books(folder: Path, only: str = "") -> tuple[lm.LibraryMemory, list[dict]]:
    library = lm.LibraryMemory()
    files = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in lf.FORMATS]
    library.keep(folder, [(p, "") for p in files])
    return library, [d for d in library.documents(folder) if only.lower() in (d["file"] + d["title"]).lower()
                     and not d["problem"]]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--book", default="", help="only the files with this in their name or title")
    ap.add_argument("--estimate", action="store_true", help="free: how many texts, and about what they cost")
    ap.add_argument("--texts", type=int, default=0, help="at most this many texts (0: all, within the budget)")
    ap.add_argument("--db", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--mondo", type=Path)
    ap.add_argument("--hpo", type=Path)
    ap.add_argument("--thesaurus", type=Path)
    args = ap.parse_args(argv)
    library, found = books(args.folder, args.book)
    todo = {d["file"]: texts_of(library.passages(d["file"])) for d in found}
    if args.estimate:
        print("| Book | Pages | Texts | About, USD, once |\n|---|---|---|---|")
        for d in found:
            n = len(todo[d["file"]])
            print(f"| {d['title']} | {d['pages']} | {n} | {n * TEXT_USD:.2f} |")
        return 0
    if args.budget > 5:
        print("budget over 5 USD: refused", file=sys.stderr)
        return 1
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    dr = _review()
    rs = dr.rs
    lines = args.mondo.read_text("utf-8").splitlines()
    mondo, any_name, old = dp.Terms.from_obo(lines), dr.any_synonym(lines), dr.replaced(lines)
    hpo = HpoIndex(dp.Terms.from_obo(args.hpo.read_text("utf-8").splitlines()))
    thesaurus = Thesaurus.load(args.thesaurus) if args.thesaurus else Thesaurus()
    router = rs.Router(key, args.budget)

    def find(name: str) -> str:
        return (mondo.find(name, prefix="MONDO:") or old.get(dp.norm(name), ("", ""))[1]
                or any_name.get(dp.norm(name), "")) if name else ""

    def reader(model: str) -> Callable[[str], str]:
        def chat(prompt: str) -> str:
            answer, finish = router.chat(model, prompt, reasoning=True, max_tokens=rs.READER_ROOM)
            return answer if finish == "stop" else ""
        return chat

    def judge(disease: str, row: dict) -> bool:
        question = dr.judge_prompt(disease, row)
        for _, model in rs.JUDGES:
            answer = memory.reading(question, model, "judge")
            if answer is None:
                answer, _ = router.chat(model, question, reasoning=False, max_tokens=60)
                memory.keep_reading(question, model, "judge", answer)
            if dr.read_verdict(answer)["states"] != "yes":
                return False
        return True

    memory = em.EvidenceMemory.open(args.db, scope="private" if args.private else "")
    done, total = 0, {}
    try:
        for d in found:
            source = {"id": Path(d["file"]).name, "file": Path(d["file"]).name, "title": d["title"], "year": d["year"],
                      **({"use": "research only"} if args.private else {})}
            for text in todo[d["file"]]:
                if args.texts and done >= args.texts:
                    raise StopIteration
                counts = read(text, source, memory, {r: reader(m) for r, m in rs.READERS.items()}, judge, find,
                              mondo.names, hpo, thesaurus, dr)
                done += 1
                print(json.dumps({"book": d["title"], "pages": f"{text[0].first_page}-{text[-1].last_page}", **counts,
                                  "spent": round(router.cost, 4)}, ensure_ascii=False), flush=True)
                for k, v in counts.items():
                    if isinstance(v, int):
                        total[k] = total.get(k, 0) + v
    except StopIteration:
        pass
    except rs.OverBudget as error:
        print(f"stopped by the budget: {error}. What was read is kept: the next run goes on from here.")
    finally:
        print(json.dumps({"texts": done, **total, "spent": round(router.cost, 4), **memory.counts()}))
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
