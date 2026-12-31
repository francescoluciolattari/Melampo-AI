"""The code of a finding measured on corpora not seen (22 December 2026).

    python3 scripts/coding_bench.py estimate --hpo hp.obo --corpora corpora/ --out out/
    python3 scripts/coding_bench.py run --hpo hp.obo --corpora corpora/ --out out/ --budget 5 [--free]
    python3 scripts/coding_bench.py rescore --hpo hp.obo --out out/      # a run's codes scored again
    python3 scripts/coding_bench.py judge-estimate|judge --hpo hp.obo --corpora corpora/ --out out/ --budget 1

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

The judges (24 December 2026, no two people available): the gold has its own errors, so each discordance goes to
the two judges of Melampo (``reference_sources.JUDGES``, of other families than the interpreters), blind: the
sentence, the words and the two terms (the gold's and Melampo's, with HPO's definitions) in an order drawn by the
item's digest, never saying whose; answer A, B, both or neither. Hidden among them, controls with a known answer:
mentions where the gold and Melampo give the same code, against the nearest candidate of HPO that is neither that
term nor above nor below it. A verdict counts when the two judges give the same; the judges count when, on the
controls they agree on, the 95% upper bound of their wrong verdicts is under 2%. A measured judgment, not a
confirmation: a person's review stays to be done.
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
                out.append({"corpus": path.stem, "id": str(doc.get("id", len(out))), "mentions": mentions, "text": text})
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


def asker(names: dict[str, str], router, sr):
    """The interpreters' answers, each question asked once."""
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

    return ask


def ready(ask, names: dict[str, str]) -> bool:
    """Each interpreter answers before any question."""
    for reader in names:
        try:
            ask(reader, "Answer with the single word: ready")
        except Exception as error:  # noqa: BLE001
            print(json.dumps({"stopped": f"{reader} ({names[reader]}) does not answer: {error}"}))
            return False
    return True


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("estimate", "run", "rescore", "judge-estimate", "judge"))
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

    if args.cmd in ("judge-estimate", "judge"):
        return judge_main(args, docs, lines, terms, instead, hpo, rs)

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
    ask = asker(names, router, sr)
    if not ready(ask, names):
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


# ---------------------------------------------------------------------------------------------------------------
# the judges (24 December 2026)

CONTROLS = 300          # controls with a known answer: 0 wrong in 300 gives a bound of 1.0%
PER_QUESTION = 20       # items in one question to a judge
JUDGE_ROOM = 4000       # tokens for its answer (1,200 until 28 December 2026: an answer cut lost 20 items)
ANSWERS = ("A", "B", "both", "neither")


def definitions(lines: list[str]) -> dict[str, str]:
    """HPO's definition of each term (``def: "..."``)."""
    out, current = {}, ""
    for line in lines:
        if line.startswith("id: "):
            current = line[4:].strip()
        elif line.startswith("def: ") and current:
            text = line[5:].strip()
            out[current] = text[1:text.find('"', 1)] if text.startswith('"') else text
    return out


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def join_sentences(rows: list[dict], docs: list[dict]) -> list[dict]:
    """Each row of codes.jsonl with its mention's sentence: rows are written document by document, mention by
    mention (a document not read has no rows)."""
    queue = {(d["corpus"], d["id"]): list(d["mentions"]) for d in docs}
    out = []
    for r in rows:
        mentions = queue.get((r["corpus"], r["document"])) or []
        while mentions and (mentions[0]["words"], mentions[0]["gold"]) != (r["words"], r["gold"]):
            mentions.pop(0)
        out.append({**r, "sentence": mentions.pop(0)["sentence"] if mentions else r["words"]})
    return out


def other_term(card: dict, gold: str, hpo, ancestors) -> str:
    """The nearest candidate of HPO that is neither ``gold`` nor above nor below it, nor its name with words added
    or taken away ("Neonatal respiratory distress" for "Respiratory distress" may be right too: not a control)."""
    from melampo.reading.normalize import letters

    mine = set(letters(hpo.terms.names.get(gold, "")).split())
    for code, name in hpo.candidates(card, limit=20):
        theirs = set(letters(name).split())
        if code != gold and code not in ancestors(gold) and gold not in ancestors(code) \
                and not (mine <= theirs or theirs <= mine):
            return code
    return ""


def judge_items(rows: list[dict], terms, instead: dict[str, str], hpo) -> list[dict]:
    """The discordances and the controls, in one order drawn by their digests; A and B drawn the same way."""
    items = []
    for r in rows:
        gold = instead.get(r["gold"], r["gold"])
        kind, second = "", ""
        if r.get("code") and score(r["code"], r["gold"], terms.ancestors, instead) == "wrong":
            kind, second = "discordance", r["code"]
        elif r.get("code") == gold and gold in terms.names:
            kind = "control"
            second = other_term({"name": r["words"], "what": r["words"]}, gold, hpo, terms.ancestors)
        if kind and second and gold in terms.names and second in terms.names:
            key = digest(r["corpus"], r["document"], r["words"], gold, second)
            items.append({"kind": kind, "key": key, "corpus": r["corpus"], "document": r["document"],
                          "words": r["words"], "sentence": r.get("sentence", r["words"]), "how": r.get("how", ""),
                          "gold": gold, "second": second, "gold_is_a": int(key[-1], 16) % 2 == 0})
    controls = sorted((i for i in items if i["kind"] == "control"), key=lambda i: i["key"])[:CONTROLS]
    return sorted([i for i in items if i["kind"] == "discordance"] + controls, key=lambda i: i["key"])


def judge_prompt(batch: list[dict], terms, defs: dict[str, str]) -> str:
    def term(code: str) -> str:
        meaning = defs.get(code, "")
        return f"{terms.names[code]}" + (f" -- {meaning[:240]}" if meaning else "")

    lines = ["Each item gives a sentence from a clinical text, the words of a finding in it, and two terms of the "
             "Human Phenotype Ontology with their definitions. Say which term names what the words describe in "
             "that sentence: A, B, both (each names it equally well) or neither.",
             'Answer with JSON only: [{"item": 1, "answer": "A"}, ...], one object per item.', ""]
    for n, item in enumerate(batch, start=1):
        a, b = (item["gold"], item["second"]) if item["gold_is_a"] else (item["second"], item["gold"])
        lines += [f"Item {n}", f"Sentence: {item['sentence']}", f"Words: {item['words']}",
                  f"A: {term(a)}", f"B: {term(b)}", ""]
    return "\n".join(lines)


def ask_judges(items: list[dict], judges: dict[str, str], router, prompt_of, out: Path) -> str:
    """Every item to every judge, in batches drawn by a digest of their own, so that the controls stand among the
    items; the answers kept (``judge_answers.jsonl``); an item a judge left without an answer (a whole question cut
    by its room, 28 December 2026: 20 items of Claude Sonnet 5 lost and counted as doubts) asked again, twice, in
    smaller questions. Returns "budget" when the budget stopped it."""
    from melampo.models.openrouter import OverBudget

    order = sorted(items, key=lambda i: digest("order of the judges", i["key"]))
    for item in order:
        item["verdicts"] = {}
    for name, model in judges.items():
        for size in (PER_QUESTION, PER_QUESTION // 2, PER_QUESTION // 4):
            left = [i for i in order if name not in i["verdicts"]]
            for k in range(0, len(left), size):
                batch = left[k:k + size]
                try:
                    answer, finish = router.chat(model, prompt_of(batch), reasoning=False,
                                                 max_tokens=JUDGE_ROOM)
                except OverBudget:
                    return "budget"
                got = read_answers(answer, len(batch))
                with (out / "judge_answers.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"judge": name, "items": [i["key"] for i in batch], "finish": finish,
                                        "answer": answer}, ensure_ascii=False) + "\n")
                for n, item in enumerate(batch, start=1):
                    if n in got:
                        item["verdicts"][name] = verdict(item, got[n])
    return ""


def on_the_controls(controls: list[dict], judges: dict[str, str]) -> dict:
    """The judges on the controls: agreed verdicts, those not the known answer (``known``; the first term when not
    given), their 95% bound, by kind of control."""
    by: dict[str, dict] = {}
    agreed = wrong = 0
    for c in controls:
        of = c.get("of", "right term")
        row = by.setdefault(of, {"asked": 0, "agreed": 0, "wrong": 0})
        row["asked"] += 1
        got = set(c.get("verdicts", {}).values())
        if len(c.get("verdicts", {})) < len(judges) or len(got) != 1:
            continue
        bad = got != {c.get("known") or "gold"}
        row["agreed"] += 1
        row["wrong"] += bad
        agreed, wrong = agreed + 1, wrong + bad
    bound = upper_error_bound(wrong, agreed) if agreed else 1.0
    return {"agreed": agreed, "wrong": wrong, "wrong_upper_95": round(bound, 4), "reliable": bound < 0.02,
            "by_kind": by}


def read_answers(answer: str, size: int) -> dict[int, str]:
    start, end = answer.find("["), answer.rfind("]")
    try:
        data = json.loads(answer[start:end + 1]) if start >= 0 < end else []
    except ValueError:
        return {}
    out = {}
    for x in data if isinstance(data, list) else []:
        if isinstance(x, dict) and isinstance(x.get("item"), int) and 1 <= x["item"] <= size:
            got = str(x.get("answer", "")).strip()
            got = next((a for a in ANSWERS if a.lower() == got.lower()), "")
            if got:
                out[x["item"]] = got
    return out


def verdict(item: dict, answer: str) -> str:
    """gold, melampo (the second term: Melampo's code or, for a control, the other term), both, neither."""
    if answer in ("both", "neither") or not answer:
        return answer
    return "gold" if (answer == "A") == item["gold_is_a"] else "melampo"


def judged_summary(items: list[dict], judges: list[str], rows: list[dict], terms, instead) -> dict:
    controls = [i for i in items if i["kind"] == "control"]
    out: dict = {"controls": len(controls), "discordances": sum(1 for i in items if i["kind"] == "discordance")}
    for j in judges:
        answered = [i for i in controls if i["verdicts"].get(j)]
        wrong = sum(1 for i in answered if i["verdicts"][j] != "gold")
        out[j] = {"controls_answered": len(answered), "controls_wrong": wrong,
                  "wrong_upper_95": round(upper_error_bound(wrong, len(answered)), 4) if answered else 1.0}
    agreed = lambda i: (len({i["verdicts"].get(j) for j in judges}) == 1  # noqa: E731
                        and i["verdicts"].get(judges[0]) or "")
    pair = [i for i in controls if agreed(i)]
    wrong = sum(1 for i in pair if agreed(i) != "gold")
    reliable = bool(pair) and upper_error_bound(wrong, len(pair)) < 0.02
    out["pair"] = {"controls_agreed": len(pair), "controls_agreed_wrong": wrong,
                   "wrong_upper_95": round(upper_error_bound(wrong, len(pair)), 4) if pair else 1.0,
                   "reliable": reliable}
    verdicts = {"melampo": 0, "gold": 0, "both": 0, "neither": 0, "doubt": 0}
    for i in items:
        if i["kind"] == "discordance":
            verdicts[agreed(i) or "doubt"] += 1
    out["discordances_by_verdict"] = verdicts
    if reliable:    # the codes scored again: a discordance the judges agree is Melampo's (or both) is correct;
        # one in doubt stays wrong
        right = {(i["corpus"], i["document"], i["words"], i["second"]) for i in items
                 if i["kind"] == "discordance" and agreed(i) in ("melampo", "both")}
        counts = {"correct": 0, "wrong": 0}
        by_step: dict[str, dict] = {}
        for r in rows:
            if not r.get("code"):
                continue
            got = score(r["code"], r["gold"], terms.ancestors, instead)
            if got == "wrong" and (r["corpus"], r["document"], r["words"], r["code"]) in right:
                got = "correct"
            counts[got] += 1
            step = by_step.setdefault(r.get("how", ""), {"correct": 0, "wrong": 0})
            step[got] += 1
        for c in [counts, *by_step.values()]:
            c["wrong_upper_95"] = round(upper_error_bound(c["wrong"], c["correct"] + c["wrong"]), 4)
        out["codes_after_the_judges"] = {**counts, "by_step": by_step, "passes": counts["wrong_upper_95"] < 0.02}
    return out


def judge_main(args, docs, lines, terms, instead, hpo, rs) -> int:
    path = args.out / "codes.jsonl"
    if not path.exists():
        raise SystemExit(f"{path}: the codes of a run are needed")
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    for r in rows:                  # a code of a step no longer in place (the directive, removed) is no code
        if r.get("how") not in CURRENT:
            r["code"], r["how"] = "", "none"
    rows = join_sentences(rows, docs)
    items = judge_items(rows, terms, instead, hpo)
    defs = definitions(lines)
    batches = [items[k:k + PER_QUESTION] for k in range(0, len(items), PER_QUESTION)]
    judges = dict(rs.JUDGES)
    router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
    room = JUDGE_ROOM
    if args.cmd == "judge-estimate":
        usd = sum(router.most(m, judge_prompt(b, terms, defs), router.room(m, judge_prompt(b, terms, defs), room))
                  for b in batches for m in judges.values())
        got = {"items": len(items), "controls": sum(1 for i in items if i["kind"] == "control"),
               "questions": len(batches) * len(judges), "usd_at_most": round(usd, 2)}
        (args.out / "judge_estimate.json").write_text(json.dumps(got), "utf-8")
        print(json.dumps(got))
        return 0
    if not router.key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    stopped = ask_judges(items, judges, router, lambda batch: judge_prompt(batch, terms, defs), args.out)
    done = [i for i in items if i["verdicts"]]
    summary = {**judged_summary(done, list(judges), rows, terms, instead), "stopped": stopped,
               "spent": round(getattr(router, "cost", 0.0), 4)}
    with (args.out / "judged.jsonl").open("w", encoding="utf-8") as f:      # the corpus's words: never committed
        for i in done:
            f.write(json.dumps({**i, "gold_name": terms.names.get(i["gold"], ""),
                                "second_name": terms.names.get(i["second"], "")}, ensure_ascii=False) + "\n")
    (args.out / "judges.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
