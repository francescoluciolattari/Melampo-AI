"""The case's own labels measured on annotated corpora not seen before (19 December 2026).

    python3 scripts/case_label_bench.py --hpo hp.obo --corpora corpora/ --out out/

The rule (``reasoning.case_diagnosis.coded_by_case``, off until this measure): a manifestation a text states only
in words takes the code of a finding of the case when its words (content words, without order, plural or
possessive) are the name or a synonym of any kind of exactly one coded finding of the case. Here a corpus annotated
with HPO by curators plays both sides: a document's annotated terms are the case's findings, each annotated
mention's words are a manifestation.

- **right term present**: the mention against the terms of its own document. Correct: the code given is the gold
  one or one above it; wrong: another; none: no code.
- **right term absent**: the mention against the terms of another document (drawn with a fixed seed). A code equal
  to the gold one or above it is correct (the same finding in the other case); any other is a false match.

Criterion, fixed before the run (VALIDATION, "The case's own labels"): the 95% upper bound of the wrong and false
matches, among all the codes given, under 2%, on the corpora not seen (GSC+, on which the rule was explored, is
reported apart and does not count). Only the annotations are read; the texts are never read nor committed.

Formats read: GSC (``[start::end]<tab>HP_0001234 | words``), PubTator (``doc<tab>start<tab>end<tab>words<tab>type
<tab>HP:0001234``) and BioC XML (annotations with an HP identifier).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from melampo.memory import disease_profiles as dp
from melampo.reasoning.case_diagnosis import label_key, term_labels
from melampo.utils.bounds import upper_error_bound

GSC_LINE = re.compile(r"\[(\d+)::(\d+)\]\s+(HP[_:]\d{7})\s*\|\s*(.+?)\s*$")
HP = re.compile(r"HP[_:]\d{7}")
SEEN = ("gsc", "val")    # explored on GSC+: reported apart, never counted ("val" may come from it)


def _hp(code: str) -> str:
    return code.replace("_", ":")


def mentions_in(path: Path) -> list[tuple[str, str, str]]:
    """(document, words, HP term) of one file, in any of the formats read."""
    out: list[tuple[str, str, str]] = []
    try:
        text = path.read_text("utf-8", errors="replace")
    except OSError:
        return out
    if path.suffix.lower() == ".json":
        try:
            return json_mentions(json.loads(text), path)
        except ValueError:
            return out
    if path.suffix.lower() == ".xml" or text.lstrip().startswith("<?xml") or "<collection" in text[:500]:
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return out
        for doc in root.iter("document"):
            did = (doc.findtext("id") or "").strip()
            for ann in doc.iter("annotation"):
                ids = [i.text or "" for i in ann.iter("infon")]
                codes = [c for i in ids for c in HP.findall(i)]
                words = (ann.findtext("text") or "").strip()
                for c in codes[:1]:
                    if words:
                        out.append((f"{path.name}:{did}", words, _hp(c)))
        return out
    for line in text.splitlines():
        m = GSC_LINE.match(line.strip())
        if m:
            out.append((path.name, m.group(4), _hp(m.group(3))))
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) >= 6 and cols[1].isdigit() and cols[2].isdigit():
            codes = HP.findall(cols[5])
            if codes and cols[3].strip():
                out.append((f"{path.name}:{cols[0]}", cols[3].strip(), _hp(codes[0])))
            continue
        # any other tab-separated annotation: one column with one HP code, the first other column with letters as
        # the words (a misread pairs words with no label of the case: "none", never a false match)
        if len(cols) >= 2:
            coded = [i for i, c in enumerate(cols) if len(HP.findall(c)) == 1 and len(c.strip()) <= 12]
            words = [c.strip() for i, c in enumerate(cols)
                     if i not in coded and re.search(r"[A-Za-z]{3}", c) and not HP.search(c)]
            if len(coded) == 1 and words:
                doc = cols[0] if cols[0].strip() and cols[0].strip() != words[0] else "?"
                out.append((f"{path.name}:{doc}", words[0], _hp(HP.findall(cols[coded[0]])[0])))
    return out


def json_mentions(data, path: Path) -> list[tuple[str, str, str]]:
    """Annotations in JSON, whatever their shape: an entry is a list or an object whose own values hold exactly one
    HP code and either words or two offsets (the words then read from ``txt/<document>.txt`` beside the file); the
    document is the nearest key made of digits or ``id``/``pmid`` field; a string of tab-separated lines (start,
    end, words, HP code) is read line by line (ID-68 and GeneReviews in the form of PhenoBERT's authors)."""
    out: list[tuple[str, str, str]] = []
    texts: dict[str, str] = {}

    def text_of(doc: str) -> str:
        if doc not in texts:
            f = path.parent / "txt" / f"{doc}.txt"
            texts[doc] = f.read_text("utf-8", errors="replace") if f.is_file() else ""
        return texts[doc]

    def walk(node, doc: str) -> None:
        if isinstance(node, dict):
            for k in ("pmid", "id", "doc_id", "document"):
                if isinstance(node.get(k), (str, int)) and str(node[k]).strip() and len(str(node[k])) <= 40:
                    doc = str(node[k]).strip()
            values = list(node.values())
            for v in values:          # annotations as tab-separated lines in one string: start, end, words, HP
                if isinstance(v, str) and "\t" in v and HP.search(v):
                    for line in v.splitlines():
                        cols = line.split("\t")
                        if len(cols) >= 4 and cols[0].isdigit() and cols[1].isdigit() and HP.findall(cols[3]):
                            out.append((f"{path.name}:{doc}", cols[2].strip(), _hp(HP.findall(cols[3])[0])))
                    return
        elif isinstance(node, list):
            values = node
        else:
            return
        scalars = [v for v in values if isinstance(v, (str, int)) and not isinstance(v, bool)]
        codes = [c for v in scalars if isinstance(v, str) for c in HP.findall(v)]
        if len(codes) == 1:
            words = [v.strip() for v in scalars if isinstance(v, str) and not HP.search(v)
                     and re.search(r"[A-Za-z]{3}", v)]
            ints = [v for v in scalars if isinstance(v, int)]
            if not words and len(ints) >= 2 and text_of(doc):
                start, end = ints[0], ints[1]
                if 0 <= start < end <= len(text_of(doc)) and end - start < 200:
                    words = [text_of(doc)[start:end].strip()]
            if words:
                out.append((f"{path.name}:{doc}", words[0], _hp(codes[0])))
                return
        items = node.items() if isinstance(node, dict) else ((doc, v) for v in node)
        for k, v in items:
            walk(v, str(k) if isinstance(node, dict) and str(k).isdigit() else doc)

    walk(data, "?")
    return out


def corpora(folder: Path) -> dict[str, list[tuple[str, str, str]]]:
    """Mentions by corpus: the folder that holds the file names it (``corpus/GSC``, ``corpus/ID68``)."""
    out: dict[str, list] = defaultdict(list)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        parent = path.parent.relative_to(folder)
        name = str(parent) if str(parent) != "." else path.stem
        out[name] += mentions_in(path)
    return {k: v for k, v in out.items() if v}


def replacements(lines: list[str]) -> dict[str, str]:
    out, current, obsolete, replaced = {}, "", False, ""
    for line in lines + ["[Term]"]:
        if line.startswith(("[Term]", "[Typedef]")):
            if current and obsolete and replaced:
                out[current] = replaced
            current, obsolete, replaced = "", False, ""
        elif line.startswith("id: "):
            current = line[4:].strip()
        elif line.startswith("alt_id: ") and current:
            out[line[8:].strip()] = current
        elif line.startswith("is_obsolete: true"):
            obsolete = True
        elif line.startswith("replaced_by: "):
            replaced = line[13:].strip()
    return out


def measure(mentions, hpo: dp.Terms, labels: dict[str, frozenset[str]], moved: dict[str, str], seed: int = 1):
    rows, left_out = [], 0
    by_doc: dict[str, set[str]] = defaultdict(set)
    clean = []
    for doc, words, gold in mentions:
        gold = moved.get(gold, gold)
        if gold not in hpo.names:
            left_out += 1
            continue
        clean.append((doc, words, gold))
        by_doc[doc].add(gold)
    docs = sorted(by_doc)
    rng = random.Random(seed)

    def code_for(words: str, case_terms: set[str]) -> str:
        key = label_key(words)
        owners = {t for t in case_terms if key and key in labels.get(t, frozenset())}
        return next(iter(owners)) if len(owners) == 1 else ""

    for doc, words, gold in clean:
        above = set(hpo.ancestors(gold)) | {gold}
        own = code_for(words, by_doc[doc])
        others = [d for d in docs if d != doc]
        other_doc = rng.choice(others) if others else doc
        other = code_for(words, by_doc[other_doc])
        rows.append({"document": doc, "words": words, "gold": gold,
                     "present": "none" if not own else "correct" if own in above else "wrong", "present_code": own,
                     "absent": "none" if not other else "correct" if other in above else "false",
                     "absent_code": other, "other_document": other_doc})
    p, a = Counter(r["present"] for r in rows), Counter(r["absent"] for r in rows)
    codes = p["correct"] + p["wrong"] + a["correct"] + a["false"]
    errors = p["wrong"] + a["false"]
    return {"mentions": len(rows), "left_out_obsolete": left_out, "documents": len(docs),
            "right_term_present": dict(p), "right_term_absent": dict(a), "codes_given": codes, "errors": errors,
            "errors_upper_95": round(upper_error_bound(errors, codes), 4) if codes else 1.0,
            "coverage_present": round(p["correct"] / len(rows), 4) if rows else 0.0}, rows


def _shape(node, depth: int = 0):
    """The structure of a JSON without its words: keys, types, the first item of each list, HP codes kept."""
    if depth > 4:
        return "..."
    if isinstance(node, dict):
        keys = list(node)[:3]
        return {("<digits>" if str(k).isdigit() else k): _shape(node[k], depth + 1) for k in keys}
    if isinstance(node, list):
        return [_shape(node[0], depth + 1), f"({len(node)} items)"] if node else []
    if isinstance(node, str):
        return node if HP.fullmatch(node.strip()) else f"<str {len(node)}>"
    return type(node).__name__


def measure_pools(mentions, hpo: dp.Terms, labels: dict[str, frozenset[str]], moved: dict[str, str],
                  sizes: list[int], seed: int = 2) -> dict:
    """The opposite direction (20 December 2026): a patient's finding in words only against the codes of many
    manifestations (the first hypotheses' manifestations: a few hundred codes). A pool is the mention's own document's
    terms and other documents' terms, drawn with a fixed seed until it holds ``size`` distinct codes; the same pool
    without the own document's terms is the right term absent. The same rule: the words a label of exactly one code."""
    clean, by_doc = [], defaultdict(set)
    for doc, words, gold in mentions:
        gold = moved.get(gold, gold)
        if gold in hpo.names:
            clean.append((doc, words, gold))
            by_doc[doc].add(gold)
    docs = sorted(by_doc)
    out = {}
    for size in sizes:
        rng = random.Random(seed + size)
        p, a, pooled = Counter(), Counter(), []
        for doc, words, gold in clean:
            above = set(hpo.ancestors(gold)) | {gold}
            others, order = set(), [d for d in docs if d != doc]
            rng.shuffle(order)
            for d in order:
                if len(others | by_doc[doc]) >= size:
                    break
                others |= by_doc[d]
            key = label_key(words)
            for pool, counter, wrong in ((others | by_doc[doc], p, "wrong"), (others - by_doc[doc], a, "false")):
                owners = {t for t in pool if key and key in labels.get(t, frozenset())}
                code = next(iter(owners)) if len(owners) == 1 else ""
                counter["none" if not code else "correct" if code in above else wrong] += 1
            pooled.append(len(others | by_doc[doc]))
        codes = p["correct"] + p["wrong"] + a["correct"] + a["false"]
        errors = p["wrong"] + a["false"]
        out[str(size)] = {"pool_codes_median": sorted(pooled)[len(pooled) // 2] if pooled else 0,
                          "right_term_present": dict(p), "right_term_absent": dict(a), "codes_given": codes,
                          "errors": errors,
                          "errors_upper_95": round(upper_error_bound(errors, codes), 4) if codes else 1.0,
                          "coverage_present": round(p["correct"] / len(clean), 4) if clean else 0.0,
                          "passes": bool(codes) and upper_error_bound(errors, codes) < 0.02}
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--corpora", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", default="100,500,2000",
                    help="the opposite direction: pool sizes in distinct codes (VALIDATION: 500 decides)")
    args = ap.parse_args(argv)
    lines = args.hpo.read_text("utf-8", errors="replace").splitlines()
    hpo, labels, moved = dp.Terms.from_obo(lines), term_labels(lines), replacements(lines)
    found = corpora(args.corpora)
    if not found:
        raise SystemExit(f"no annotated mention under {args.corpora}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"corpora": {}, "json_shapes": {}}
    for f in sorted(args.corpora.rglob("*.json")):      # the shape of each JSON, for when it is not read
        try:
            summary["json_shapes"][str(f.relative_to(args.corpora))] = _shape(json.loads(f.read_text("utf-8")))
        except (ValueError, OSError):
            pass
    unseen_rows = []
    with (args.out / "matches.jsonl").open("w", encoding="utf-8") as f:
        for name, mentions in sorted(found.items()):
            s, rows = measure(mentions, hpo, labels, moved)
            seen = any(x in name.lower() for x in SEEN)
            summary["corpora"][name] = {**s, "seen_before": seen}
            if not seen:
                unseen_rows += rows
            for r in rows:
                f.write(json.dumps({"corpus": name, **r}, ensure_ascii=False) + "\n")
    p = Counter(r["present"] for r in unseen_rows)
    a = Counter(r["absent"] for r in unseen_rows)
    codes = p["correct"] + p["wrong"] + a["correct"] + a["false"]
    errors = p["wrong"] + a["false"]
    bound = upper_error_bound(errors, codes) if codes else 1.0
    summary["unseen"] = {"mentions": len(unseen_rows), "codes_given": codes, "errors": errors,
                         "errors_upper_95": round(bound, 4),
                         "coverage_present": round(p["correct"] / len(unseen_rows), 4) if unseen_rows else 0.0,
                         "passes": bool(unseen_rows) and bound < 0.02}
    unseen = [(r["document"], r["words"], r["gold"]) for r in unseen_rows]
    sizes = [int(x) for x in args.pools.split(",") if x.strip()]
    summary["opposite_direction"] = measure_pools(unseen, hpo, labels, moved, sizes) if unseen and sizes else {}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
