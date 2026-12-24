"""The code of a finding measured on corpora not seen (22 December 2026).

    python3 scripts/coding_bench.py estimate --hpo hp.obo --corpora corpora/ --out out/
    python3 scripts/coding_bench.py run --hpo hp.obo --corpora corpora/ --out out/ --budget 5 [--free]
    python3 scripts/coding_bench.py rescore --hpo hp.obo --out out/      # a run's codes scored again

The code of an agreed finding (``reading/normalize.py``) comes from HPO's exact names (``hpo_name``) or from the
interpreters' choice among up to 8 candidates sharing words with it (``kind_of_in_context``). Built to measure the
directive ``PROPOSE_TERMS`` (each interpreter names the term when no candidate is right); the run of 24 December
2026 did not pass its criterion and the directive was removed (VALIDATION, "The interpreters choose the term"). The
bench stays: it measures the coding in place, and writes the discordances with the gold for a person's review.

Corpora (only the annotations and the sentence around each mention are used; never committed): ID-68 (68 clinical
notes, Feng et al. 2022) and GeneReviews (10 chapters), each mention annotated with its HPO term by curators. Each
mention is a finding (its words, its sentence), coded as a case's finding is: the term it is, or the most specific
term it is a kind of. Correct: the gold term (or the term HPO puts in place of an obsolete one) or a term above it;
wrong: any other; none: no code. Criterion: the 95% upper bound of the wrong codes among the codes given under 2%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.reading.normalize import HpoIndex, choice_prompt, normalize_all  # noqa: E402
from melampo.reading.thesaurus import Thesaurus  # noqa: E402
from melampo.utils.bounds import upper_error_bound  # noqa: E402

HP = re.compile(r"HP[_:]\d{7}")
CURRENT = ("hpo_name", "kind_of_in_context")      # what the method in place gives


def sentence(text: str, start: int, end: int) -> str:
    """The sentence around a mention: from the last stop before it to the next stop after it."""
    left = max(text.rfind(c, 0, start) for c in ".!?\n") + 1
    rights = [i for i in (text.find(c, end) for c in ".!?\n") if i >= 0]
    return " ".join(text[left:min(rights) + 1 if rights else len(text)].split())[:400]


def documents(folder: Path) -> list[dict]:
    """Each document's mentions: words, gold term, sentence. JSON lists of objects with the text in ``corpus`` or
    ``text`` and the annotations as tab-separated lines (start, end, words, HP code), as PhenoBERT's authors publish
    ID-68 and GeneReviews."""
    out = []
    for path in sorted(folder.rglob("*.json")):
        try:
            data = json.loads(path.read_text("utf-8"))
        except (ValueError, OSError):
            continue
        for doc in data if isinstance(data, list) else []:
            if not isinstance(doc, dict):
                continue
            text = str(doc.get("corpus") or doc.get("text") or "")
            notes = next((v for v in doc.values() if isinstance(v, str) and "\t" in v and HP.search(v)), "")
            mentions = []
            for line in notes.splitlines():
                cols = line.split("\t")
                if len(cols) >= 4 and cols[0].isdigit() and cols[1].isdigit() and HP.findall(cols[3]):
                    s, e = int(cols[0]), int(cols[1])
                    mentions.append({"words": cols[2].strip(), "gold": HP.findall(cols[3])[0].replace("_", ":"),
                                     "sentence": sentence(text, s, e) if text else cols[2].strip()})
            if mentions:
                out.append({"corpus": path.stem, "id": str(doc.get("id", len(out))), "mentions": mentions})
    return out


def cards_of(doc: dict) -> list[dict]:
    return [{"name": m["words"], "what": m["words"], "quote": m["sentence"]} for m in doc["mentions"]]


def replaced(lines: list[str]) -> dict[str, str]:
    """(24 December 2026) obsolete term -> the term HPO names in its place (``replaced_by``): the corpora's gold
    was made with older HPO releases, and three of its terms (central hypotonia, joint laxity, loss of ability to
    walk) are obsolete, replaced by the very codes Melampo gave."""
    out, current = {}, ""
    for line in lines:
        if line.startswith("id: "):
            current = line[4:].strip()
        elif line.startswith("replaced_by: ") and current:
            out[current] = line[13:].strip()
    return out


def score(code: str, gold: str, ancestors, instead: dict[str, str] | None = None) -> str:
    if not code:
        return "none"
    gold = (instead or {}).get(gold, gold)
    return "correct" if code == gold or code in ancestors(gold) else "wrong"


def tally(rows: list[dict], which: str) -> dict:
    counts = {"correct": 0, "wrong": 0, "none": 0}
    for r in rows:
        counts[r[which]] += 1
    given = counts["correct"] + counts["wrong"]
    return {**counts, "given": given,
            "wrong_upper_95": round(upper_error_bound(counts["wrong"], given), 4) if given else 1.0}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("estimate", "run", "rescore"))
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--corpora", type=Path, help="the corpora (not for rescore)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--free", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    lines = args.hpo.read_text("utf-8", errors="replace").splitlines()
    terms = dp.Terms.from_obo(lines)
    instead = replaced(lines)
    hpo = HpoIndex(terms)
    if args.cmd == "rescore":       # (24 December 2026) the codes of a run scored again, nothing asked
        rows = [json.loads(x) for x in (args.out / "codes.jsonl").read_text("utf-8").splitlines() if x.strip()]
        for r in rows:              # a code of a step no longer in place (the directive, removed) is no code
            if r.get("how") not in CURRENT:
                r["code"], r["how"] = "", "none"
        _write(args.out, rows, terms, instead, {"rescored": True})
        return 0
    if args.corpora is None:
        raise SystemExit("--corpora is needed")
    docs = documents(args.corpora)
    if not docs:
        raise SystemExit(f"no annotated document under {args.corpora}")
    import reference_sources as rs
    import sample_reading as sr

    names = rs.free_readers(rs.READERS) if args.free else rs.READERS
    router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
    if args.cmd == "estimate":      # the most each question may cost: every reader, the whole room
        usd = 0.0
        for doc in docs:
            prompt = choice_prompt("case", [(c, ["x" * 40] * 8) for c in cards_of(doc)])
            for model in names.values():
                usd += router.most(model, prompt, router.room(model, prompt, sr.QUESTION_ROOM))
        got = {"documents": len(docs), "mentions": sum(len(d["mentions"]) for d in docs),
               "questions": len(docs) * len(names), "usd_at_most": round(usd, 2)}
        (args.out / "estimate.json").write_text(json.dumps(got), "utf-8")
        print(json.dumps(got))
        return 0
    if not router.key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    kept: dict[str, str] = {}

    def ask(reader: str, prompt: str) -> str:
        k = hashlib.sha1((names[reader] + "\n" + prompt).encode()).hexdigest()
        if k not in kept:
            answer, finish = router.chat(names[reader], prompt, reasoning=True, max_tokens=sr.QUESTION_ROOM)
            if finish == "error":       # the provider broke off: asked once more, as in sample_reading
                answer, finish = router.chat(names[reader], prompt, reasoning=True, max_tokens=sr.QUESTION_ROOM)
            if finish != "stop":
                raise RuntimeError(f"{reader}: {finish or 'no answer'}")
            kept[k] = answer
        return kept[k]

    for reader in names:            # each interpreter answers before any document
        try:
            ask(reader, "Answer with the single word: ready")
        except Exception as error:  # noqa: BLE001
            print(json.dumps({"stopped": f"{reader} ({names[reader]}) does not answer: {error}"}))
            return 1
    rows, stopped, not_read, in_a_row, out_of_room = [], "", [], 0, 0
    from melampo.models.openrouter import OverBudget

    for doc in docs:
        asked: list[dict] = []
        try:
            got = normalize_all(cards_of(doc), "case", hpo, Thesaurus(), ask, list(names), asked=asked)
        except OverBudget:
            stopped = "budget"
            break
        except Exception as error:  # noqa: BLE001  (24 December 2026) one document not read does not stop the run
            not_read.append(f"{doc['id']}: {error}"[:200])
            in_a_row += 1
            if in_a_row == 3:
                stopped = "3 documents in a row not read"
                break
            continue
        in_a_row = 0
        out_of_room += sum(1 for a in asked if a.get("out_of_room"))
        for m, g in zip(doc["mentions"], got):
            rows.append({"corpus": doc["corpus"], "document": doc["id"], "words": m["words"], "gold": m["gold"],
                         "code": g.get("code", ""), "how": g.get("how", "")})
    _write(args.out, rows, terms, instead, {"not_read": not_read, "findings_out_of_room": out_of_room,
                                   "stopped": stopped, "spent": round(getattr(router, "cost", 0.0), 4)})
    return 0


def _write(out: Path, rows: list[dict], terms, instead: dict[str, str], more: dict) -> None:
    """codes.jsonl, summary.json and discordances.jsonl (each code that differs from the gold, by kind of step,
    with both names: what a person reviews; the corpus's words, never committed)."""
    for r in rows:
        r["score"] = score(r["code"], r["gold"], terms.ancestors, instead)
    with (out / "codes.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    codes = tally(rows, "score")
    by_step: dict[str, dict] = {}
    for r in rows:
        if r["code"]:
            got = by_step.setdefault(r["how"], {"correct": 0, "wrong": 0})
            got[r["score"]] += 1
    for got in by_step.values():
        got["wrong_upper_95"] = round(upper_error_bound(got["wrong"], got["correct"] + got["wrong"]), 4)
    summary = {"documents_done": len({(r["corpus"], r["document"]) for r in rows}), "mentions": len(rows),
               "codes": codes, "by_step": by_step, "passes": bool(rows) and codes["wrong_upper_95"] < 0.02, **more}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    with (out / "discordances.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            if r["score"] == "wrong":
                f.write(json.dumps({"corpus": r["corpus"], "document": r["document"], "words": r["words"],
                                    "how": r["how"], "gold": r["gold"], "gold_name": terms.names.get(r["gold"], ""),
                                    "code": r["code"], "code_name": terms.names.get(r["code"], "")},
                                   ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
