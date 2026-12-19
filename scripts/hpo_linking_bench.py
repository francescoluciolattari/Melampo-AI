"""The HPO linker's stages measured on the HPO gold standard corpus, GSC+ (19 December 2026).

    python3 scripts/hpo_linking_bench.py --hpo hp.obo --gold GSC+/ --out out/

GSC+ (Lobo et al. 2017, the extended version of Groza et al. 2015): 228 PubMed abstracts cited by OMIM, each
mention of a phenotype annotated by curators with its HPO term, one line per mention:
``[start::end]<tab>HP_0001792 | hypoplastic nails``. Only the annotations are read (the words of a mention and its
term); the abstracts are never read here, nor committed.

Each mention's words go to ``HpoLinker.link``; the outcome is one of three:
- correct: the gold term, or a term above it (``contained`` is meant to give a broader term: "tongue tremor" →
  tremor; it is never wrong to say less);
- wrong: any other term (a term below the gold one says more than the curators did);
- abstained: no term.
Gold terms obsolete in today's hp.obo go to their replacement (``replaced_by``, ``alt_id``), else are left out
(counted).

Criterion, fixed before the run (VALIDATION, "The HPO linker"): a stage is used when the 95% upper bound of its
errors, among the links it adds to the stages before it, is under 2%; ``contained`` is also reported by the length
of the run of the mention's words it found (one word, two or more), and only the lengths that pass are used.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.memory.hpo_linker import STAGES, HpoLinker  # noqa: E402
from melampo.utils.bounds import upper_error_bound  # noqa: E402

LINE = re.compile(r"\[(\d+)::(\d+)\]\s+(HP[_:]\d{7})\s*\|\s*(.+?)\s*$")


def gold_mentions(folder: Path) -> list[tuple[str, str, str]]:
    """(document, words, HP term) for every annotation line under the folder."""
    out = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        try:
            text = path.read_text("utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            m = LINE.match(line.strip())
            if m:
                out.append((path.name, m.group(4), m.group(3).replace("_", ":")))
    return out


def replacements(lines: list[str]) -> dict[str, str]:
    """An obsolete or secondary HP id -> the current one (``alt_id`` and ``replaced_by``)."""
    out, current, obsolete, replaced = {}, "", False, ""
    for line in lines + ["[Term]"]:
        if line.startswith("[Term]") or line.startswith("[Typedef]"):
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


def measure(mentions: list[tuple[str, str, str]], hpo: dp.Terms, moved: dict[str, str]) -> dict:
    linker = HpoLinker(hpo)
    rows, left_out = [], Counter()
    for doc, words, gold in mentions:
        gold = moved.get(gold, gold)
        if gold not in hpo.names:
            left_out["gold term obsolete without replacement"] += 1
            continue
        term, stage = linker.link(words)
        if not term:
            outcome = "abstained"
        elif term == gold:
            outcome = "correct"
        elif term in hpo.ancestors(gold):
            outcome = "correct_broader"
        else:
            outcome = "wrong"
        size = linker.last_run
        rows.append({"document": doc, "words": words, "gold": gold, "term": term, "stage": stage,
                     "outcome": outcome, "run_words": size})
    n = len(rows)
    by_stage = {}
    groups = {s: [r for r in rows if r["stage"] == s] for s in STAGES}
    groups["contained, one word"] = [r for r in groups["contained"] if r["run_words"] == 1]
    groups["contained, two words or more"] = [r for r in groups["contained"] if r["run_words"] >= 2]
    for name, group in groups.items():
        c = Counter(r["outcome"] for r in group)
        wrong = c.get("wrong", 0)
        bound = upper_error_bound(wrong, len(group))
        by_stage[name] = {"links": len(group), "correct": c.get("correct", 0),
                          "correct_broader": c.get("correct_broader", 0), "wrong": wrong,
                          "wrong_upper_95": round(bound, 4), "passes": bool(group) and bound < 0.02,
                          "share_of_mentions": round(len(group) / n, 4) if n else 0.0}
    linked_before = {s: sum(len(groups[x]) for x in STAGES[: i + 1]) for i, s in enumerate(STAGES)}
    return {"mentions": n, "left_out": dict(left_out),
            "abstained": sum(1 for r in rows if r["outcome"] == "abstained"),
            "linked_up_to": {s: round(v / n, 4) if n else 0.0 for s, v in linked_before.items()},
            "stages": by_stage}, rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True, help="the folder of GSC+ (its annotation files)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    lines = args.hpo.read_text("utf-8", errors="replace").splitlines()
    hpo = dp.Terms.from_obo(lines)
    mentions = gold_mentions(args.gold)
    if not mentions:
        raise SystemExit(f"no annotation lines under {args.gold}")
    summary, rows = measure(mentions, hpo, replacements(lines))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    with (args.out / "links.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
