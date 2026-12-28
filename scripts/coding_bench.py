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
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.reading.normalize import ITEMS, HpoIndex, choice_prompt, normalize_all  # noqa: E402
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
    ap.add_argument("cmd", choices=("estimate", "run", "rescore", "judge-estimate", "judge", "synonyms-estimate",
                                    "synonyms", "context-estimate", "context"))
    ap.add_argument("--cases", type=Path, help="synonyms: MedCaseReasoning's cases (jsonl, case_prompt)")
    ap.add_argument("--controls", type=Path, help="synonyms: BioCreative VIII Track 3's tsv files (the controls)")
    ap.add_argument("--resume", type=Path, help="synonyms: the readings and answers of the last run")
    ap.add_argument("--uberon", type=Path, help="synonyms: the atlas of the interpreters' knowledge")
    ap.add_argument("--minutes", type=float, default=200, help="synonyms: reading stops after these minutes")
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
    if args.cmd.startswith("synonyms"):
        return synonyms_main(args, lines, terms, instead, hpo)
    if args.cmd.startswith("context"):
        return context_main(args, lines, terms, instead, hpo)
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


STATED_RULE = (" A finding stated absent or uncertain is named by the term of the finding itself (\"no fever\" by "
               "Fever), as HPO annotates excluded phenotypes.")


def judge_prompt(batch: list[dict], terms, defs: dict[str, str], stated: bool = False) -> str:
    def term(code: str) -> str:
        meaning = defs.get(code, "")
        return f"{terms.names[code]}" + (f" -- {meaning[:240]}" if meaning else "")

    lines = ["Each item gives a sentence from a clinical text, the words of a finding in it, and two terms of the "
             "Human Phenotype Ontology with their definitions. Say which term names what the words describe in "
             "that sentence: A, B, both (each names it equally well) or neither." + (STATED_RULE if stated else ""),
             'Answer with JSON only: [{"item": 1, "answer": "A"}, ...], one object per item.', ""]
    for n, item in enumerate(batch, start=1):
        a, b = (item["gold"], item["second"]) if item["gold_is_a"] else (item["second"], item["gold"])
        lines += [f"Item {n}", f"Sentence: {item['sentence']}", f"Words: {item['words']}",
                  f"A: {term(a)}", f"B: {term(b)}", ""]
    return "\n".join(lines)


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
    room = 60 * PER_QUESTION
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
    from melampo.models.openrouter import OverBudget

    stopped = ""
    for item in items:
        item["verdicts"] = {}
    for batch in batches:
        prompt = judge_prompt(batch, terms, defs)
        try:
            for name, model in judges.items():
                answer, finish = router.chat(model, prompt, reasoning=False, max_tokens=room)
                got = read_answers(answer, len(batch)) if finish == "stop" else {}
                for n, item in enumerate(batch, start=1):
                    if n in got:
                        item["verdicts"][name] = verdict(item, got[n])
        except OverBudget:
            stopped = "budget"
            break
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



# ---------------------------------------------------------------------------------------------------------------
# the risky synonyms (25 December 2026; the measure rebuilt on 27 December 2026)
#
# The first run (27 December, 0.95 USD) made a finding of every risky synonym found in a sentence, without reading
# it: 76 of its 132 findings left without a code were no finding of the patient with that meaning ("elevated lactate"
# in "elevated lactate dehydrogenase", "She denied weakness", "a diagnosis of ... was considered") and the
# interpreters rightly coded none; the criterion counted them lost. Now each sentence is read first, by the one
# procedure of reading (``reader.read_text``, with the sentences around it): the findings are the agreed cards, with
# their state, subject, what and site, and the question of the codes sees them whole.

SEEN = ROOT / "data" / "reading" / "synonyms_seen_cases.txt"   # the first run's 254 cases (PMCIDs), left out
SYNONYM_MENTIONS = 120  # sentences of the measure, at most PER_SYNONYM for each risky synonym
PER_SYNONYM = 2
JUDGE_RESERVE = 0.5     # USD kept for the judges


def risky_mentions(cases: list[dict], hpo, total: int = SYNONYM_MENTIONS, each: int = PER_SYNONYM,
                   salt: str = "", skip: set | None = None) -> list[dict]:
    """Sentences of the cases where a risky synonym (``HpoIndex.risky``) stands as whole words, with the sentence
    before and after it (``window``); the cases in the order of their digests (``salt``), at most ``each``
    sentences for each synonym and ``total`` in all, one synonym for each sentence, no case of ``skip``."""
    from melampo.reading.normalize import letters

    hpo.risky("", "x")              # the risky synonyms computed
    labels = sorted(hpo._risky.items())
    taken: dict[str, int] = {}
    out: list[dict] = []
    for case in sorted(cases, key=lambda c: digest(salt, str(c.get("pmcid") or c.get("case_id") or c.get("id") or ""),
                                                   str(c.get("case_prompt", ""))[:200])):
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(case.get("case_prompt") or "")) if x.strip()]
        name = str(case.get("pmcid") or case.get("case_id") or "")
        if skip and name in skip:
            continue
        for k, sentence in enumerate(sentences):
            plain = f" {letters(sentence)} "
            found = [(label, code) for label, code in labels if f" {label} " in plain]
            for label, code in found:       # the longest words only ("generalized weakness", not its "weakness")
                if any(label != other and f" {label} " in f" {other} " for other, _ in found):
                    continue
                if taken.get(label, 0) < each:
                    taken[label] = taken.get(label, 0) + 1
                    out.append({"case": name, "words": label, "code": code, "sentence": sentence[:600],
                                "window": " ".join(sentences[max(0, k - 1):k + 2])[:2000]})
                    if len(out) >= total:
                        return out
                    break
    return out


def exam_controls(folder: Path, terms, instead: dict[str, str], hpo, negated: bool = False) -> list[dict]:
    """Known answers from BioCreative VIII Track 3 (physical examinations annotated with HPO by physicians): a
    positive finding (or, with ``negated``, a denied one too, annotated with the term of the finding) whose words are
    the exact name or synonym of its gold term, against the nearest other term."""
    import csv

    out = []
    for path in sorted(folder.glob("*.tsv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if (row.get("Negated") == "X" and not negated) or not (row.get("Term") or "").startswith("HP:"):
                    continue
                text = row.get("Text") or ""
                try:
                    words = " ".join(text[int(a):int(b)] for a, b in (sp.split("-") for sp in row["Spans"].split(",")))
                except (KeyError, ValueError):
                    continue
                gold = instead.get(row["Term"], row["Term"])
                if hpo.find(words) != gold or gold not in terms.names:
                    continue
                second = other_term({"name": words, "what": words}, gold, hpo, terms.ancestors)
                if second:
                    key = digest("exam", row.get("StringID", ""), words, gold, second)
                    out.append({"kind": "control", "key": key, "words": words, "sentence": text, "gold": gold,
                                "second": second, "gold_is_a": int(key[-1], 16) % 2 == 0})
    return sorted(out, key=lambda i: i["key"])[:CONTROLS]


def risky_cards(reading: dict, hpo) -> list[dict]:
    """The agreed cards of a reading whose name is a risky synonym, each with the synonym's code."""
    out = []
    for card in reading.get("cards", []):
        code = hpo.find(card.get("name", ""))
        if code and hpo.risky(card.get("name", ""), code):
            out.append({"card": card, "code": code})
    return out


def judge_item(m: dict, hpo, terms) -> dict | None:
    """What the judges settle for a finding: a different code (the synonym's term against the directive's), or no
    code (the synonym's term against the nearest other candidate: was the synonym right?)."""
    if m.get("with") == m["code"]:
        return None
    second = m.get("with") or other_term(m["card"], m["code"], hpo, terms.ancestors)
    if not second or second not in terms.names or m["code"] not in terms.names:
        return None
    card = m["card"]
    key = digest(m["case"], card.get("quote", ""), card.get("name", ""), second)
    return {"kind": "difference" if m.get("with") else "no_code", "key": key,
            "words": card.get("words") or card.get("name", ""), "sentence": card.get("quote", ""),
            "gold": m["code"], "second": second, "gold_is_a": int(key[-1], 16) % 2 == 0}


def synonym_outcomes(findings: list[dict], judges: list[str]) -> dict:
    """Each finding, the directive against the synonym. Same code: no change. A different code the judges settle
    (agreed "melampo": won; "gold": lost; "both", "neither": no change). No code: lost when the judges agree the
    synonym's term was right ("gold" or "both"), won when they agree it was not (a wrong code avoided). Not agreed:
    lost."""
    out = {"same": 0, "won_different": 0, "lost_different": 0, "tie_different": 0, "won_no_code": 0,
           "lost_no_code": 0, "doubt": 0, "not_judged": 0}
    for m in findings:
        item = m.get("item")
        if m.get("with") == m["code"]:
            out["same"] += 1
            continue
        if item is None:
            out["not_judged"] += 1
            continue
        got = {item.get("verdicts", {}).get(j) for j in judges}
        agreed = got.pop() if len(got) == 1 else None
        if not agreed:
            out["doubt"] += 1
        elif item["kind"] == "difference":
            key = {"melampo": "won_different", "gold": "lost_different"}.get(agreed, "tie_different")
            out[key] += 1
        else:
            out["lost_no_code" if agreed in ("gold", "both") else "won_no_code"] += 1
    out["won"] = out["won_different"] + out["won_no_code"]
    out["lost"] = out["lost_different"] + out["lost_no_code"] + out["doubt"] + out["not_judged"]
    out["sign_p"] = round(_mcnemar(out["won"], out["lost"]), 4)
    return out


def _mcnemar(b: int, c: int) -> float:
    from math import comb

    n = b + c
    if not n:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def synonyms_main(args, lines, terms, instead, hpo) -> int:
    """The directive RISKY_SYNONYMS measured as a patient's text is read: sentences never seen with a risky synonym
    (MedCaseReasoning's train split; the first run's 300 left out), each read with the sentences around it by the one
    procedure (two interpreters, the knowledge of the reader, agreement); the agreed cards named by a risky synonym
    coded with the directive and without it (the synonym's term); what differs settled by the two judges, blind,
    among 300 hidden controls of known answer (BioCreative VIII Track 3). Criterion, fixed before the run: the
    judges count (agreed wrong verdicts on the controls, bound under 2%) and the directive wins more findings than
    it loses (``synonym_outcomes``), exact sign test p < 0.05. Every answer is kept (``questions.jsonl``); a run
    stopped by the budget is resumed (``--resume``: the readings and answers of the last run)."""
    import reference_sources as rs
    import sample_reading as sr

    if args.cases is None or args.controls is None:
        raise SystemExit("--cases and --controls are needed")
    cases = [json.loads(x) for x in args.cases.read_text("utf-8").splitlines() if x.strip()]
    seen = set(SEEN.read_text("utf-8").split()) if SEEN.exists() else set()
    mentions = risky_mentions(cases, hpo, salt="27 December 2026", skip=seen)
    controls = exam_controls(args.controls, terms, instead, hpo)
    names = rs.free_readers(rs.READERS) if args.free else rs.READERS
    judges = dict(rs.JUDGES)
    router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
    defs = definitions(lines)
    room = 60 * PER_QUESTION
    if args.cmd == "synonyms-estimate":     # the reading as sample_reading measures it (a fixed part and a part
        usd = sum(sr.PER_REPORT + sr.PER_CHARACTER * len(m["window"]) for m in mentions)  # per character), a
        prompt = choice_prompt("case", [({"name": m["words"], "quote": m["sentence"]}, ["x" * 40] * 8)  # question
                                        for m in mentions[:ITEMS]])                          # of the codes for each
        usd += sum(router.most(n, prompt, router.room(n, prompt, sr.QUESTION_ROOM)) for n in names.values()) * (
            -(-len(mentions) // ITEMS))                                                     # 20 findings, the judges
        fake = controls + [{"words": m["words"], "sentence": m["sentence"], "gold": m["code"], "second": m["code"],
                            "gold_is_a": True} for m in mentions]
        for k in range(0, len(fake), PER_QUESTION):
            prompt = judge_prompt(fake[k:k + PER_QUESTION], terms, defs)
            usd += sum(router.most(n, prompt, router.room(n, prompt, room)) for n in judges.values())
        got = {"sentences": len(mentions), "synonyms": len({m["words"] for m in mentions}),
               "controls": len(controls), "usd_at_most": round(usd, 2)}
        (args.out / "synonyms_estimate.json").write_text(json.dumps(got), "utf-8")
        print(json.dumps(got))
        return 0
    if not router.key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    from melampo.models.openrouter import OverBudget
    from melampo.reading import read_text
    from melampo.reading.normalize import normalize_all as code_all
    from melampo.reading.thesaurus import Thesaurus as Th

    args.out.mkdir(parents=True, exist_ok=True)
    resume = getattr(args, "resume", None)
    for name in ("readings.jsonl", "questions.jsonl"):
        if resume is not None and (resume / name).exists() and (resume / name).resolve() != (args.out / name).resolve():
            (args.out / name).write_text((resume / name).read_text("utf-8"), "utf-8")
    jsonl = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()] if p.exists() else []  # noqa: E731
    kept = {r["key"]: r["answer"] for r in jsonl(args.out / "questions.jsonl")}
    done = {r["key"]: r for r in jsonl(args.out / "readings.jsonl")}

    saving = threading.Lock()

    def chat_of(reader: str):
        def chat(prompt: str) -> str:
            key = hashlib.sha1((names[reader] + "\n" + prompt).encode()).hexdigest()
            if key not in kept:
                big = prompt.startswith(("You read", "You and another reader"))
                answer, finish = router.chat(names[reader], prompt, reasoning=True,
                                             max_tokens=60000 if big else sr.QUESTION_ROOM)
                if finish == "error":
                    answer, finish = router.chat(names[reader], prompt, reasoning=True,
                                                 max_tokens=60000 if big else sr.QUESTION_ROOM)
                if finish != "stop":
                    raise RuntimeError(f"{reader}: {finish or 'no answer'}")
                with saving:
                    kept[key] = answer
                    with (args.out / "questions.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "reader": reader, "answer": answer},
                                           ensure_ascii=False) + "\n")
            return kept[key]
        return chat

    chats = {r: chat_of(r) for r in names}
    knowledge = sr.load_knowledge(getattr(args, "uberon", None))
    router.budget = max(0.0, args.budget - JUDGE_RESERVE)       # the reading leaves room for the judges
    stopped, not_read = "", []
    lock, start = threading.Lock(), time.monotonic()

    def one(m: dict) -> None:
        nonlocal stopped
        key = digest(m["case"], m["sentence"])
        if key in done or stopped:
            return
        if time.monotonic() - start > args.minutes * 60:    # the job's time: the rest in the next run
            stopped = stopped or "time"
            return
        try:
            got = read_text([("", m["window"])], "case", chats, hpo=hpo, public=True, knowledge=knowledge)
            found = risky_cards(got, hpo)
            if found:       # the directive on the same agreed cards, seen whole by the question of the codes
                withs = code_all([f["card"] for f in found], "case", hpo, Th(), lambda r, p: chats[r](p),
                                 list(names), risky=True)
                for f, w in zip(found, withs):
                    f["with"], f["how"] = w.get("code", ""), w.get("how", "")
            row = {"key": key, **m, "status": got.get("status", ""), "cards": len(got.get("cards", [])),
                   "findings": found}
        except OverBudget:
            stopped = "budget"
            return
        except Exception as error:  # noqa: BLE001
            with lock:
                not_read.append(f"{m['case']}: {error}"[:200])
            return
        with lock:
            done[key] = row
            with (args.out / "readings.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:     # two sentences at a time, as sample_reading
        list(pool.map(one, mentions))
    router.budget = args.budget
    findings = [{"case": r["case"], **f} for r in done.values() for f in r.get("findings", [])]
    complete = not stopped and len(done) >= len(mentions) - len(not_read)
    summary: dict = {"sentences": len(mentions), "read": len(done), "not_read": not_read,
                     "findings_named_by_a_risky_synonym": len(findings), "stopped": stopped}
    if complete:
        items = []
        for m in findings:
            m["item"] = judge_item(m, hpo, terms)
            if m["item"]:
                items.append(m["item"])
        items = sorted(items + controls, key=lambda i: i["key"])
        for item in items:
            item["verdicts"] = {}
        for k in range(0, len(items), PER_QUESTION):
            batch = items[k:k + PER_QUESTION]
            prompt = judge_prompt(batch, terms, defs)
            try:
                for name, model in judges.items():
                    answer, finish = router.chat(model, prompt, reasoning=False, max_tokens=room)
                    answers = read_answers(answer, len(batch)) if finish == "stop" else {}
                    for n, item in enumerate(batch, start=1):
                        if n in answers:
                            item["verdicts"][name] = verdict(item, answers[n])
            except OverBudget:
                summary["stopped"] = "budget (judges)"
                break
        pair = [c for c in controls if len(c["verdicts"]) == len(judges) and len(set(c["verdicts"].values())) == 1]
        wrong = sum(1 for c in pair if next(iter(c["verdicts"].values())) != "gold")
        bound = upper_error_bound(wrong, len(pair)) if pair else 1.0
        outcomes = synonym_outcomes(findings, list(judges))
        summary.update({"judges_on_the_controls": {"agreed": len(pair), "wrong": wrong,
                                                   "wrong_upper_95": round(bound, 4), "reliable": bound < 0.02},
                        "outcomes": outcomes,
                        "passes": bound < 0.02 and outcomes["won"] > outcomes["lost"] and outcomes["sign_p"] < 0.05})
        with (args.out / "synonyms.jsonl").open("w", encoding="utf-8") as f:   # the cases' words: never committed
            for m in findings:
                f.write(json.dumps({**m, "code_name": terms.names.get(m["code"], ""),
                                    "with_name": terms.names.get(m.get("with", ""), "")}, ensure_ascii=False) + "\n")
    else:
        summary["to_resume"] = True
    summary["spent"] = round(getattr(router, "cost", 0.0), 4)
    (args.out / "synonyms.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# the codes in context (28 December 2026): every agreed card of a text read, three directives

CONTEXT_SEEN = ROOT / "data" / "reading" / "context_seen_cases.txt"   # the cases of both synonyms runs (PMCIDs)
DIRECTIVES = {"stated": {"stated": True}, "whole": {"whole": True}, "risky": {"risky": True},
              "search": {"search": True}}   # (28 December 2026) measured only on the texts read after it came
CONTEXT_TEXTS = 50      # what two runs within 5 USD read: about 0.18 USD a text (the synonyms run, 0.117 USD a text
                        # read and coded, and the three directives' questions of the codes)


def context_item(card: dict, base: str, other: str, hpo, terms) -> dict | None:
    """What the judges settle when a directive changes a card's code: the two codes; or a code given against the
    nearest other candidate (was it right?), the code first."""
    if base == other:
        return None
    first, second = (base, other) if base and other else ((base or other), "")
    if not second:
        second = other_term(card, first, hpo, terms.ancestors)
    if not second or first not in terms.names or second not in terms.names:
        return None
    key = digest(card.get("quote", ""), card.get("words", ""), first, second)
    return {"kind": "context", "key": key, "words": card.get("words") or card.get("name", ""),
            "sentence": card.get("quote", ""), "gold": first, "second": second, "gold_is_a": int(key[-1], 16) % 2 == 0}


def context_outcome(base: str, other: str, agreed: str | None) -> str:
    """One card, today's code against the directive's, the judges' agreed verdict on ``context_item`` (gold: the
    first term, today's code or the only code; melampo: the second). won, lost or tie."""
    if base == other:
        return "same"
    if not agreed:
        return "lost"                                   # in doubt
    if base and other:                                  # two codes: the directive's is the second
        return {"melampo": "won", "gold": "lost"}.get(agreed, "tie")
    right = agreed in ("gold", "both")                  # the only code was right
    if other:                                           # the directive gives a code today has not
        return "won" if right else "lost"
    return "lost" if right else "won"                   # the directive leaves without a code: a right code lost,
                                                        # or a wrong one avoided


def context_main(args, lines, terms, instead, hpo) -> int:
    """Three directives measured on every agreed card of texts read as a patient's text is read (MedCaseReasoning's
    train split, the cases of both synonyms runs left out): each card coded as today and with each directive alone
    (STATED_FINDING, WHOLE_CARD, RISKY_SYNONYMS; SEARCH_NAMES on the texts read after 28 December 2026, the first 20
    having shown its need); a changed code settled by the two judges, blind, among 300 hidden
    controls of known answer (BioCreative VIII Track 3, denied findings included). Criterion, fixed before the run,
    for each directive: the judges count (agreed wrong verdicts on the controls, bound under 2%) and it wins more
    cards than it loses (``context_outcome``; a doubt lost), exact sign test p < 0.05."""
    import reference_sources as rs
    import sample_reading as sr

    if args.cases is None or args.controls is None:
        raise SystemExit("--cases and --controls are needed")
    cases = [json.loads(x) for x in args.cases.read_text("utf-8").splitlines() if x.strip()]
    seen = set(CONTEXT_SEEN.read_text("utf-8").split()) if CONTEXT_SEEN.exists() else set()
    texts = risky_mentions(cases, hpo, salt="28 December 2026", skip=seen)[:CONTEXT_TEXTS]
    controls = exam_controls(args.controls, terms, instead, hpo, negated=True)
    names = rs.free_readers(rs.READERS) if args.free else rs.READERS
    judges = dict(rs.JUDGES)
    router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
    defs = definitions(lines)
    room = 60 * PER_QUESTION
    if args.cmd == "context-estimate":      # the reading (sample_reading's measure), four questions of the codes
        usd = sum(sr.PER_REPORT + sr.PER_CHARACTER * len(t["window"]) for t in texts)   # for each text, the judges
        prompt = choice_prompt("case", [({"name": t["words"], "quote": t["sentence"]}, ["x" * 40] * 16)
                                        for t in texts[:12]], True)
        usd += sum(router.most(n, prompt, router.room(n, prompt, sr.QUESTION_ROOM)) for n in names.values()) * (
            len(DIRECTIVES) * len(texts))
        fake = controls + [{"words": t["words"], "sentence": t["sentence"], "gold": t["code"], "second": t["code"],
                            "gold_is_a": True} for t in texts for _ in range(3)]
        for k in range(0, len(fake), PER_QUESTION):
            prompt = judge_prompt(fake[k:k + PER_QUESTION], terms, defs, True)
            usd += sum(router.most(n, prompt, router.room(n, prompt, room)) for n in judges.values())
        got = {"texts": len(texts), "controls": len(controls), "usd_at_most": round(usd, 2)}
        (args.out / "context_estimate.json").write_text(json.dumps(got), "utf-8")
        print(json.dumps(got))
        return 0
    if not router.key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    from melampo.models.openrouter import OverBudget
    from melampo.reading import read_text
    from melampo.reading.normalize import normalize_all as code_all
    from melampo.reading.thesaurus import Thesaurus as Th

    args.out.mkdir(parents=True, exist_ok=True)
    resume = getattr(args, "resume", None)
    for name in ("context_readings.jsonl", "questions.jsonl"):
        if resume is not None and (resume / name).exists() and (resume / name).resolve() != (args.out / name).resolve():
            (args.out / name).write_text((resume / name).read_text("utf-8"), "utf-8")
    jsonl = lambda p: [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()] if p.exists() else []  # noqa: E731
    kept = {r["key"]: r["answer"] for r in jsonl(args.out / "questions.jsonl")}
    done = {r["key"]: r for r in jsonl(args.out / "context_readings.jsonl")}
    saving, lock, start = threading.Lock(), threading.Lock(), time.monotonic()

    def chat_of(reader: str):
        def chat(prompt: str) -> str:
            key = hashlib.sha1((names[reader] + "\n" + prompt).encode()).hexdigest()
            if key not in kept:
                big = prompt.startswith(("You read", "You and another reader"))
                answer, finish = router.chat(names[reader], prompt, reasoning=True,
                                             max_tokens=60000 if big else sr.QUESTION_ROOM)
                if finish == "error":
                    answer, finish = router.chat(names[reader], prompt, reasoning=True,
                                                 max_tokens=60000 if big else sr.QUESTION_ROOM)
                if finish != "stop":
                    raise RuntimeError(f"{reader}: {finish or 'no answer'}")
                with saving:
                    kept[key] = answer
                    with (args.out / "questions.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "reader": reader, "answer": answer},
                                           ensure_ascii=False) + "\n")
            return kept[key]
        return chat

    chats = {r: chat_of(r) for r in names}
    knowledge = sr.load_knowledge(getattr(args, "uberon", None))
    router.budget = max(0.0, args.budget - JUDGE_RESERVE)
    stopped, not_read = "", []
    keep = ("words", "name", "what", "site", "side", "state", "subject", "temporality", "quote", "category")

    def one(t: dict) -> None:
        nonlocal stopped
        key = digest(t["case"], t["sentence"])
        if key in done or stopped:
            return
        if time.monotonic() - start > args.minutes * 60:
            stopped = stopped or "time"
            return
        try:
            got = read_text([("", t["window"])], "case", chats, hpo=hpo, public=True, knowledge=knowledge)
            coded = [card for card in got.get("cards", [])
                     if not str(card.get("concept", {}).get("how", "")).startswith("not_coded")]
            rows = [{"card": {k: card.get(k) for k in keep if card.get(k) not in (None, "")},
                     "today": card["concept"].get("code", ""), "today_how": card["concept"].get("how", "")}
                    for card in coded]
            for directive, flags in DIRECTIVES.items():
                copies = [{k: v for k, v in card.items() if k != "concept"} for card in coded]
                withs = code_all(copies, "case", hpo, Th(), lambda r, p: chats[r](p), list(names), **flags)
                for row, w in zip(rows, withs):
                    row[directive] = w.get("code", "")
            out_row = {"key": key, "case": t["case"], "sentence": t["sentence"], "status": got.get("status", ""),
                       "cards": rows}
        except OverBudget:
            stopped = "budget"
            return
        except Exception as error:  # noqa: BLE001
            with lock:
                not_read.append(f"{t['case']}: {error}"[:200])
            return
        with lock:
            done[key] = out_row
            with (args.out / "context_readings.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, texts))
    router.budget = args.budget
    cards = [row for r in done.values() for row in r.get("cards", [])]
    complete = not stopped and len(done) >= len(texts) - len(not_read)
    summary: dict = {"texts": len(texts), "read": len(done), "not_read": not_read, "cards": len(cards),
                     "stopped": stopped}
    if complete:
        items: dict[str, dict] = {}
        for row in cards:
            for directive in DIRECTIVES:
                if directive not in row:
                    continue
                item = context_item(row["card"], row["today"], row.get(directive, ""), hpo, terms)
                if item:
                    items.setdefault(item["key"], item)
                    row.setdefault("items", {})[directive] = item["key"]
        batch_all = sorted(list(items.values()) + controls, key=lambda i: i["key"])
        for item in batch_all:
            item["verdicts"] = {}
        for k in range(0, len(batch_all), PER_QUESTION):
            batch = batch_all[k:k + PER_QUESTION]
            prompt = judge_prompt(batch, terms, defs, True)
            try:
                for name, model in judges.items():
                    answer, finish = router.chat(model, prompt, reasoning=False, max_tokens=room)
                    answers = read_answers(answer, len(batch)) if finish == "stop" else {}
                    for n, item in enumerate(batch, start=1):
                        if n in answers:
                            item["verdicts"][name] = verdict(item, answers[n])
            except OverBudget:
                summary["stopped"] = "budget (judges)"
                break
        pair = [c for c in controls if len(c["verdicts"]) == len(judges) and len(set(c["verdicts"].values())) == 1]
        wrong = sum(1 for c in pair if next(iter(c["verdicts"].values())) != "gold")
        bound = upper_error_bound(wrong, len(pair)) if pair else 1.0
        by: dict[str, dict] = {}
        for directive in DIRECTIVES:
            tally = {"same": 0, "won": 0, "lost": 0, "tie": 0}
            for row in cards:
                if directive not in row:        # a text read before the directive came
                    continue
                key = row.get("items", {}).get(directive)
                got = {items[key]["verdicts"].get(j) for j in judges} if key else set()
                agreed = got.pop() if len(got) == 1 else None
                row.setdefault("outcomes", {})[directive] = outcome = context_outcome(
                    row["today"], row.get(directive, ""), agreed)
                tally[outcome] += 1
            tally["sign_p"] = round(_mcnemar(tally["won"], tally["lost"]), 4)
            tally["passes"] = bound < 0.02 and tally["won"] > tally["lost"] and tally["sign_p"] < 0.05
            by[directive] = tally
        summary.update({"judges_on_the_controls": {"agreed": len(pair), "wrong": wrong,
                                                   "wrong_upper_95": round(bound, 4), "reliable": bound < 0.02},
                        "directives": by})
        with (args.out / "context.jsonl").open("w", encoding="utf-8") as f:     # the cases' words: never committed
            for row in cards:
                f.write(json.dumps({**row, "names": {k: terms.names.get(row.get(k, "") or "", "")
                                                     for k in ("today", *DIRECTIVES)},
                                    "verdicts": {d: items[k]["verdicts"] for d, k in row.get("items", {}).items()}},
                                   ensure_ascii=False) + "\n")
    else:
        summary["to_resume"] = True
    summary["spent"] = round(getattr(router, "cost", 0.0), 4)
    (args.out / "context.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
