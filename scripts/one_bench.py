#!/usr/bin/env python
"""The bench of the one procedure of reading on ctrate10 (13 December 2026): the measure that closes the reader
before it (``finding_owner``, the claims, the Kintsch reader of ``MELAMPO_REPORT_READER=anatomy``).

    python scripts/one_bench.py estimate --items owner_items_ctrate10.jsonl --corpus ctrate_train.jsonl
    python scripts/one_bench.py read --items owner_items_ctrate10.jsonl --corpus ctrate_train.jsonl \
        --hpo hp-full.obo --uberon uberon.obo --memory-items 'owner_items_ctrate[89].jsonl' --out out/ \
        [--budget 5] [--resume previous/]
    python scripts/one_bench.py score --items owner_items_ctrate10.jsonl --readings out/readings.jsonl \
        --out out/score.json

The sample: the 300 items of ctrate10 (155 CT-RATE training reports, drawn on 8 December 2026, labelled by Claude
with ``data/reading/labelling_convention.md`` and adjudicated with a second labeller BEFORE any reading:
``data/gold/ctrate10/labels.txt``). Each report is read whole, once, as a case of a public corpus, with exactly the
procedure every text has (``sample_reading.run``: ``read_text``, the two interpreters with reasoning, the
knowledge of the Kintsch reader, its checks after the agreement). The knowledge's verified examples come from
ctrate8 and ctrate9 only: no sentence of ctrate10 is ever given to an interpreter.

``score`` puts each item's label beside the cards the procedure wrote about that structure in that sentence, and
counts the criteria of ctrate9 (``owner_probe.criteria``, the same code), fixed before the run:
every error share under 2% with its 95% upper bound -- (1) an aside attached as certain, (2) a finding set aside,
(3) items to a person, (4) certain readings attached otherwise than the label, (6) doubts without the label's
reading, (7) the report's uncertainty lost, (8) an uncertainty given where the report states; and at most 2% of
the items lost (reports not read).

Which cards are about an item (declared before the run, the same for every item): a card whose quote is the
item's sentence (at least 60% of the content words of the shorter shared) and whose site, what or name holds the
structure -- the words of the mention, or of the structure's class, compared on their first five letters, side
words apart -- unless a spatial indicator places it ("adjacent to the aorta": ``memory.spatial_relation``), or the
card's side is the other one. An agreed card about it attaches the item: a finding when one of them is present or
uncertain and pathological or abnormal, otherwise the other claims (normal, absent, a measure). Cards about it
given by one interpreter only keep the item in doubt, with the other interpreter's reading "nothing of it". No
card: set aside. A card's state "uncertain" is an uncertainty below "high" (the directive's words: "possible",
"likely", "suggestive of"); "consistent with" is high, as the labels' convention says.

Corrections of this rule after the first runs (13 December 2026, each from an item counted wrong where the cards
read the report right; the rule is the measuring tool, not the reader, and every item is counted again with it):
the item's sentence is the one the cards quote closest to it, since an impression repeating a sentence of the
findings shares its words; a part names its organ ("left upper lobe apicoposterior" is of the lung); words compared
on four letters, plural apart ("lungs", "aortic"); and the sentence's hypothesis written on a card of its own,
placed nowhere or in the structure's organ ("(viral pneumonia?)", "can also be seen in Covid-19 pneumonia"), is an
uncertainty about what is seen there.

The reports read on 13 December, whose errors were read one by one and corrected (``data/gold/ctrate10/seen.txt``,
65 reports), are development: the criteria count only the items of the other 90 reports (about 163 items; with
none wrong the 95% bound is under 2%), read after the corrections.

A card's uncertainty has no level: criteria 7 and 8 read "uncertain" as below high, as the claims did. The texts are
CT-RATE's (CC BY-NC-SA 4.0): read in the run, never committed; the score keeps ids, labels and counts, and, for
each error, the item's cards (in the run's output only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

SAMPLE = "ctrate10"
OVERLAP = 0.6                 # the share of the shorter's content words a card's quote and the sentence share
STEM = 4                      # words compared on their first letters, plural apart ("aortic", "aorta"; "lungs")
SIDES = {"left", "right", "bilateral", "both"}
STOP = {"the", "a", "an", "of", "in", "on", "at", "and", "or", "with", "to", "is", "are", "was", "were", "be", "as",
        "by", "for", "no", "not", "that", "this", "which", "there", "it", "its", "from", "seen", "observed",
        "noted", "also", "has", "have", "been"}
# the words of a class name that say which part, not which structure ("lung upper lobe left": the lung)
GENERIC = {"lobe", "uppe", "lowe", "midd", "segm"}
PART = {"lobe", "segm"}
FINDING = {"present", "increased", "decreased", "abnormal", "positive"}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP]


def _stems(text: str) -> set[str]:
    return {w[:-1][:STEM] if w.endswith("s") and len(w) > 3 else w[:STEM] for w in _words(text) if w not in SIDES}


def _overlap(quote: str, clause: str) -> float:
    a, b = set(_words(quote)), set(_words(clause))
    return len(a & b) / len(a | b) if a and b else 0.0


def same_sentence(quote: str, clause: str) -> bool:
    a, b = set(_words(quote)), set(_words(clause))
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= OVERLAP


def _side_of(structure: str) -> str:
    return "left" if structure.endswith("_left") else "right" if structure.endswith("_right") else ""


ANATOMY: set[str] = set()       # UBERON's names and exact synonyms, lower case (``load_anatomy``)
# single words that UBERON names but that say no structure in a card's "what"
NOT_A_STRUCTURE = {"tissue", "extension", "segment", "sputum", "suture", "thorax", "abdomen", "vessel", "throat",
                   "wall", "region", "body", "effusion"}


def load_anatomy(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    from melampo.memory import disease_profiles as dp

    terms = dp.Terms.from_obo(path.read_text("utf-8", errors="replace").splitlines())
    ANATOMY.update(n.lower() for t, n in terms.names.items() if t.startswith("UBERON:"))
    for t, names in (getattr(terms, "synonyms", {}) or {}).items():
        if t.startswith("UBERON:"):
            ANATOMY.update(n.lower() for n in names)


def structures_in(what: str) -> list[str]:
    """The structures a card's "what" names, by UBERON's names ("lymph nodes": lymph node)."""
    words = [w[:-1] if w.endswith("s") and len(w) > 3 and not w.endswith("ss") else w
             for w in re.findall(r"[a-z]+", what.lower())]
    found = []
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i:i + n])
            if gram in ANATOMY and (n > 1 or (len(gram) >= 6 and gram not in NOT_A_STRUCTURE)):
                found.append(gram)
    return found


def about(card: dict, item: dict) -> bool:
    """Is the card about the item's structure in the item's sentence (the rule declared in the docstring)?"""
    from melampo.memory.spatial_relation import PROJECTION, PROXIMITY, read_relation

    if not same_sentence(card.get("quote", ""), item["clause"]):
        return False
    side, want = (card.get("side") or "").lower(), _side_of(item["structure"])
    if want and side in ("left", "right") and side != want:
        return False
    organ = _stems(item["structure"].split("_")[0])
    mention = _stems(item["mention"])
    needs = [mention, _stems(item["structure"].replace("_", " ")) - GENERIC]
    if mention & PART and organ <= mention:
        needs.append(mention - organ)          # "upper lobe" is of the lung: the part names its organ
    other = [x for x in structures_in(card.get("what") or "") if not (_stems(x) & (organ | mention))]
    if other:
        return False                           # what is seen is another structure: the site only places it
    words = card.get("words") or ""
    tokens = list(re.finditer(r"[a-z0-9]+", words.lower()))
    for need in needs:
        hit = [i for i, m in enumerate(tokens) if _stems(m.group(0)) & need]
        if not hit:
            continue
        # back from the mention over the words of its phrase and "of" ("the greater curvature of the stomach"), not
        # over another indicator: is the phrase placed by a spatial indicator?
        i = hit[0]
        while i >= 0 and hit[0] - i <= 6:
            if read_relation(words, tokens[i].start(), "en").kind in (PROXIMITY, PROJECTION):
                return False                   # the card's own words place it by the structure
            if i < hit[0] and tokens[i].group(0) in ("in", "at", "on", "within", "inside", "into"):
                break
            i -= 1
    for field in ("site", "what", "name"):
        text = card.get(field) or ""
        stems = _stems(text)
        for need in needs:
            if not need or not need <= stems:
                continue
            first = next(m.start() for m in re.finditer(r"[a-z0-9]+", text.lower()) if m.group(0)[:STEM] in need)
            if read_relation(text, first, "en").kind not in (PROXIMITY, PROJECTION):
                return True
    return False


def _finding(card: dict) -> bool:
    return card.get("state") in ("present", "uncertain") and (
        card.get("nature") == "pathological" or (card.get("interpretation") or "") in FINDING) and \
        (card.get("interpretation") or "") != "normal"


def reading_of(cards: list[dict], item: dict) -> dict:
    """The item read from the report's cards, in the form the criteria of ctrate9 count (``owner_probe``)."""
    # the item's sentence is the one the cards quote closest to it (13 December 2026: an impression repeating a
    # sentence of the findings shared its words with it, and the impression's hypothesis was counted on the finding)
    near = [c for c in cards if same_sentence(c.get("quote", ""), item["clause"])]
    best = max((_overlap(c.get("quote", ""), item["clause"]) for c in near), default=0.0)
    near = [c for c in near if _overlap(c.get("quote", ""), item["clause"]) == best]
    mine = [c for c in near if about(c, item)]
    agreed = [c for c in mine if "one_interpreter" not in (c.get("doubts") or [])]
    one = [c for c in mine if c not in agreed]
    if not mine:
        return {"verdict": "elsewhere", "statement": "", "claims": {}, "cards": []}
    used = agreed or one
    statement = "finding" if any(_finding(c) for c in used) else "keep"
    claims = {"findings": [{"of": "it"} for c in used if _finding(c)],
              "normal": any(c.get("state") == "absent" or c.get("interpretation") == "normal" for c in used),
              "measure": any(c.get("value") for c in used if not _finding(c)),
              "past": any(c.get("temporality") == "past" for c in used),
              # the sentence's hypothesis on a card of its own ("(viral pneumonia?)"), placed nowhere or in the organ
              # of the structure: an uncertainty about what is seen there (13 December 2026)
              "uncertainty": any(c.get("state") == "uncertain" for c in used) or any(
                  c.get("state") == "uncertain" and "one_interpreter" not in (c.get("doubts") or [])
                  and _stems(c.get("site") or "") <= _stems(item["structure"].split("_")[0]) for c in near),
              "uncertain_about": []}
    out = {"verdict": "doubt" if not agreed else "attached", "statement": statement, "claims": claims,
           "cards": [{k: c.get(k) for k in ("name", "site", "side", "state", "interpretation", "nature", "doubts")}
                     for c in mine]}
    if not agreed:
        out["doubt"] = {"kind": "one_interpreter", "readings": {"other": {"outcome": "aside"}}}
    return out


def notes_of(items: list[dict], corpus: Path) -> list[dict]:
    reports = {r["no"]: r for r in jsonl(corpus)}
    wanted = list(dict.fromkeys(str(it["report"]) for it in items))
    missing = [n for n in wanted if n not in reports]
    if missing:
        raise SystemExit(f"reports of the sample not in the corpus: {missing[:5]}")
    return [{"note_id": n, "lines": [], "text": reports[n]["report"]} for n in wanted]


def check_sample(items: list[dict]) -> None:
    """The items drawn now are the items labelled on 8 December: the same ids, and their fingerprints when taken."""
    op = _script("owner_probe")
    labels = op.claims_labels(SAMPLE)
    ids = {it["item_id"] for it in items}
    if ids != set(labels):
        raise SystemExit(f"the items drawn are not the items labelled: {len(ids - set(labels))} not labelled, "
                         f"{len(set(labels) - ids)} labelled not drawn")
    known = op.fingerprints(SAMPLE)
    changed = [it["item_id"] for it in items if it["item_id"] in known and known[it["item_id"]] != op.fingerprint(it)]
    if changed:
        raise SystemExit(f"items changed since they were labelled: {changed[:5]}")


def score(items: list[dict], readings: list[dict]) -> dict:
    op = _script("owner_probe")
    labels = op.claims_labels(SAMPLE)
    by_note = {str(r["note_id"]): r for r in readings if r.get("status") == "read"}
    rows, lost = [], []
    by_id = {it["item_id"]: it for it in items}
    for it in items:
        got = by_note.get(str(it["report"]))
        if got is None:
            lost.append(it["item_id"])
            continue
        kinds, doubtful = labels[it["item_id"]]
        rows.append({"item_id": it["item_id"], "gold_claims": sorted(kinds), "gold_doubt": doubtful,
                     "one": reading_of(got["cards"], it)})
    seen = seen_reports()
    unseen = [r for r in rows if r["item_id"].rsplit("-en-", 1)[0] not in seen]
    crit = op.criteria(unseen, "one")
    development = op.criteria([r for r in rows if r not in unseen], "one") if len(unseen) < len(rows) else None
    errors = []
    for r in unseen:
        want, got = op.outcome_of_claims(set(r["gold_claims"])), r["one"]
        have = "aside" if got["verdict"] == "elsewhere" else got["statement"]
        if not r["gold_doubt"] and got["verdict"] != "doubt" and have != want:
            it = by_id[r["item_id"]]
            errors.append({"item": r["item_id"], "label": "+".join(r["gold_claims"]), "read": have,
                           # CT-RATE's words: in the run's artifact only, never committed
                           "structure": it["structure"], "mention": it["mention"], "clause": it["clause"],
                           "cards": got["cards"]})
    w = crit["without_doubt"]
    one = {r["item_id"]: r["one"] for r in unseen}
    for kind in ("7_lost_items", "8_given_items"):          # the uncertainty lost or given, to read one by one
        for item_id in w.get(kind, []):
            it = by_id[item_id]
            errors.append({"item": item_id, "criterion": kind[0], "label": "+".join(labels[item_id][0]),
                           "structure": it["structure"], "mention": it["mention"], "clause": it["clause"],
                           "cards": one[item_id]["cards"]})
    passed = {"1": w["1_aside_attached_as_certain"] == 0, "2": w["2_findings_set_aside"] == 0,
              "3": w["3_upper_95"] < 0.02, "4": w["4_upper_95"] < 0.02, "6": w["6_doubt_without_upper_95"] < 0.02,
              "7": w["7_upper_95"] < 0.02, "8": w["8_upper_95"] < 0.02,
              "lost": len([x for x in lost if x.rsplit("-en-", 1)[0] not in seen])
              <= op.LOST_LIMIT * len([it for it in items if str(it["report"]) not in seen])}
    return {"sample": SAMPLE, "items": len(items), "measured_items": len(unseen), "lost_items": len(lost),
            "criteria": crit, "passed": passed, "all_passed": all(passed.values()), "items_read_otherwise": errors,
            "development": development}


def seen_reports() -> set[str]:
    """The reports whose errors were read and corrected (13 December 2026): development, out of the measure."""
    path = HERE.parent / "data" / "gold" / SAMPLE / "seen.txt"
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text("utf-8").splitlines() if x.strip() and not x.startswith("#")}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("estimate", "read", "score"))
    ap.add_argument("--items", type=Path, required=True, help="owner_items_ctrate10.jsonl")
    ap.add_argument("--corpus", type=Path, help="ctrate_train.jsonl")
    ap.add_argument("--readings", type=Path)
    ap.add_argument("--hpo", type=Path)
    ap.add_argument("--uberon", type=Path)
    ap.add_argument("--memory-items", default="")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--free", action="store_true", help="each interpreter by its free variant where there is one")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--out", type=Path, required=False, default=Path("one_bench"))
    args = ap.parse_args(argv)
    items = jsonl(args.items)
    check_sample(items)
    if args.cmd == "score":
        load_anatomy(args.uberon)
        got = score(items, jsonl(args.readings))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print(json.dumps({"all_passed": got["all_passed"], "passed": got["passed"], "lost": got["lost_items"]}))
        return 0
    sr = _script("sample_reading")
    notes = notes_of(items, args.corpus)
    if args.cmd == "estimate":
        done = {r["note_id"] for r in sr.jsonl(args.resume / "readings.jsonl")
                if r.get("status") == "read"} if args.resume else set()
        print(json.dumps(sr.estimate([n for n in notes if n["note_id"] not in done], args.free)))
        return 0
    import glob

    if any(SAMPLE in Path(f).name for f in glob.glob(args.memory_items)):
        raise SystemExit("the sentences of the sample measured are never given to the interpreters")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    rs = _script("reference_sources")
    hpo = None
    if args.hpo:
        from melampo.memory import disease_profiles as dp
        from melampo.reading.normalize import HpoIndex
        hpo = HpoIndex(dp.Terms.from_obo(args.hpo.read_text("utf-8", errors="replace").splitlines()))
    knowledge = sr.load_knowledge(args.uberon, args.memory_items)
    readers = rs.free_readers(rs.READERS) if args.free else rs.READERS
    counts = sr.run(notes, rs.Router(key, args.budget), readers, args.out, hpo, args.resume, rs.READER_ROOM,
                    knowledge)
    counts["reports"] = len(notes)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
