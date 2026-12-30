"""Two choices of models on the same publications (30 December 2026): what each found, no model asked, no cost.

    python3 scripts/models_compare.py --adopted run_a --tried run_b [--out compare.md]

The two folders are the results of two runs of the review (``readings.jsonl``, ``measures.jsonl``,
``summary.json``), the second resumed from the first or on the same diseases. Only the texts both read whole are counted. It
says how many manifestations each accepted, how many are the same, which ones only one has, and where the two give
different numbers for the same thing in the same text: those are what a person, or a third pair of judges, looks at.
What the tried models miss can be made up by reading more texts; a wrong number cannot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NUMBERS = ("with_disease", "sensitivity", "specificity", "lr_positive", "lr_negative")


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def read_texts(run: Path) -> set[tuple[str, str]]:
    """The texts both interpreters of the run read to the end."""
    readers = set((json.loads((run / "summary.json").read_text("utf-8")).get("models") or {}).get("readers") or
                  {"nemotron": "", "muse": ""})
    seen: dict[tuple[str, str], set[str]] = {}
    for r in rows(run / "readings.jsonl"):
        if r.get("finish") == "stop":
            seen.setdefault((r["disease"], str(r["text"])), set()).add(r["reader"])
    return {k for k, v in seen.items() if readers <= v}


def accepted(run: Path, texts: set[tuple[str, str]]) -> dict[tuple[str, str, str], list[dict]]:
    out: dict[tuple[str, str, str], list[dict]] = {}
    for m in rows(run / "measures.jsonl"):
        s = m.get("source") or {}
        ids = {str(s.get(k)) for k in ("id", "pmid", "pmcid", "doi") if s.get(k)}
        text = next((t for d, t in texts if d == m["disease"] and t in ids), None)
        if text is not None and len(m.get("readers") or []) == 2:
            out.setdefault((m["disease"], text, str(m.get("key") or m["manifestation"].lower())), []).append(m)
    return out


def numbers(ms: list[dict]) -> set[str]:
    return {json.dumps({k: m[k] for k in NUMBERS if k in m}, sort_keys=True) for m in ms if any(k in m for k in NUMBERS)}


def compare(a: Path, b: Path) -> dict:
    texts = read_texts(a) & read_texts(b)
    x, y = accepted(a, texts), accepted(b, texts)
    both = set(x) & set(y)
    weighed = {k for k in x if numbers(x[k])}
    return {"texts": len(texts), "adopted": len(x), "tried": len(y), "both": len(both),
            "adopted_with_numbers": len(weighed), "of_these_tried_has": len({k for k in weighed & both if numbers(y[k])}),
            "different_numbers": [{"what": k, "adopted": sorted(numbers(x[k])), "tried": sorted(numbers(y[k])),
                                   "quote": y[k][0]["quote"]} for k in sorted(both)
                                  if numbers(x[k]) and numbers(y[k]) and not numbers(x[k]) & numbers(y[k])],
            "only_adopted": sorted(set(x) - both),
            "only_tried": [{"what": k, "quote": y[k][0]["quote"]} for k in sorted(set(y) - both)]}


def report(c: dict) -> str:
    share = lambda n, d: f"{n} of {d}" + (f" ({n / d:.0%})" if d else "")  # noqa: E731
    out = ["# Two choices of models on the same texts", "", f"- Texts both read: {c['texts']}",
           f"- Manifestations accepted: adopted {c['adopted']}, tried {c['tried']}",
           f"- Of the adopted's, the tried has: {share(c['both'], c['adopted'])}; of those with numbers: "
           f"{share(c['of_these_tried_has'], c['adopted_with_numbers'])}",
           f"- Same thing, different numbers: {len(c['different_numbers'])}", f"- Only the tried: {len(c['only_tried'])}", ""]
    for title, key in (("Different numbers", "different_numbers"), ("Only the tried models", "only_tried")):
        out += [f"## {title}", ""] + [f"- {' / '.join(r['what'])}: \"{r['quote'][:300]}\"" + (
            f" -- adopted {r['adopted']}, tried {r['tried']}" if "adopted" in r else "") for r in c[key]] + [""]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adopted", type=Path, required=True)
    ap.add_argument("--tried", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    text = report(compare(args.adopted, args.tried))
    print(text)
    if args.out:
        args.out.write_text(text, "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
