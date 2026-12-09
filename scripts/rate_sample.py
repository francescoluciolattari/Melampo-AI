#!/usr/bin/env python
"""The sample of RaTE-NER's Radiopaedia test set (8 December 2026): sentences of radiology reports of every body
part and every modality, for the bench of the one reading procedure beside the chest CT of CT-RATE.

    python scripts/rate_sample.py draw  test_span.json          # the 150 sentences, one per report
    python scripts/rate_sample.py check test_span.json          # the labels' spans exist in the reference

``test_span.json`` is the human-labelled test file of RaTE-NER (``Angelakeke/RaTE-NER``, Radiopaedia part,
CC BY-NC 4.0: https://huggingface.co/datasets/Angelakeke/RaTE-NER), downloaded by hand; its texts are never
committed (only ids and labels, ``data/gold/rate_radiopaedia/labels.txt``). Each line is one sentence with its
entities ``[start, end, type]`` (token indices, end included), types Anatomy, Abnormality, Non-Abnormality, Disease,
Non-Disease. An item is ``rate-<line>:<start>-<end>``.

The draw: seed 20261208; the reports (``note_id``) shuffled; from each one sentence at random; kept when it has an
entity that is not Anatomy and at most 60 tokens; stop at 150. One sentence per report, so no report weighs more.
The reference's labels are not truth: RaTE-NER's are noisy (present findings marked Non-Abnormality, findings marked
Anatomy). Where our label differs, the item is a proposal for the review mask (``reference_mask.py``: two people say what the sentence states of the marked words).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "gold" / "rate_radiopaedia" / "labels.txt"
SEED, SIZE, MAX_TOKENS = 20261208, 150, 60


def read(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    for i, row in enumerate(rows):
        row["idx"] = i
    return rows


def draw(rows: list[dict], seed: int = SEED, size: int = SIZE) -> list[dict]:
    by_report: dict = {}
    for row in rows:
        by_report.setdefault(row["note_id"], []).append(row)
    rng = random.Random(seed)
    reports = sorted(by_report)
    rng.shuffle(reports)
    kept = []
    for report in reports:
        row = rng.choice(by_report[report])
        if any(t != "Anatomy" for _, _, t in row["ner"][0]) and len(row["sentences"][0]) <= MAX_TOKENS:
            kept.append({"idx": row["idx"], "note_id": report})
            if len(kept) == size:
                break
    return kept


def item_of(item: str) -> tuple[int, int, int]:
    line, span = item.removeprefix("rate-").split(":")
    start, end = span.split("-")
    return int(line), int(start), int(end)


def reference(rows: list[dict], item: str) -> dict:
    """The sentence, the marked words and the reference's type of one item (for the mask, on this computer)."""
    line, start, end = item_of(item)
    tokens = rows[line]["sentences"][0]
    kind = next((t for a, b, t in rows[line]["ner"][0] if (a, b) == (start, end)), "")
    return {"tokens": tokens, "start": start, "end": end, "type": kind}


def check(rows: list[dict], labels: Path = LABELS) -> list[str]:
    """The items whose span is not an entity of the reference, or whose sentence is not in the draw."""
    drawn = {r["idx"] for r in draw(rows)}
    bad = []
    for line in labels.read_text("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        item = line.split("|", 1)[0]
        idx, _, _ = item_of(item)
        if idx not in drawn or not reference(rows, item)["type"]:
            bad.append(item)
    return bad


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("draw", "check"))
    ap.add_argument("test_span", type=Path)
    args = ap.parse_args(argv)
    rows = read(args.test_span)
    if args.action == "draw":
        print(json.dumps(draw(rows)))
        return 0
    bad = check(rows)
    print(f"{len(bad)} items not found" + (": " + ", ".join(bad) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
