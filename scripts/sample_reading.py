#!/usr/bin/env python
"""Melampo's one procedure of reading on the reports of a public sample, for people to confirm its whole output
(9 December 2026).

    python scripts/sample_reading.py read --reference test_span.json --hpo hp-full.obo --out out/ [--notes 60]
        [--budget 5] [--resume previous/]
    python scripts/sample_reading.py estimate --reference test_span.json [--notes 60]

The sample: the reports of RaTE-NER's Radiopaedia test set drawn by ``rate_sample.py`` (seed 20261208), in the
order of the draw; of each report every sentence the test set holds (in their order in the file), read as one text.
They are the sentences the test set keeps of a Radiopaedia case, not always the whole report. ``--notes`` reports
are read from the ``--start``-th of the draw. The first 60 (``--start 0``) were read on 10 December 2026 and analysed
as development (the corrections of 11 December came from them); the review of two people is on reports never seen
by a correction, from the 61st (``--start 60``).

Each report is read as a case with ``reading.read_text`` -- the same procedure, the same directive and the same two
interpreters as every other text (``reference_sources.READERS``, with reasoning), each given the knowledge of the
Kintsch reader that holds whatever the text says (``reading.knowledge``, 12 December 2026: the manual, the atlas,
its own verified examples) and checked after by the reader (``reading.checks``) -- and its whole output is written,
card by card: what the review mask (``output_mask.py``) puts before two people. Radiopaedia's cases are published
de-identified for teaching (CC BY-NC-SA); they go to OpenRouter as a public corpus (``read_text(public=True)``),
never a patient's report. The texts and the cards stay in the run's output, downloaded by hand: never committed.

The spending: the router (``reference_sources.Router``) never passes ``--budget``; a run stopped by it resumes
with ``--resume`` and asks nothing already answered. ``estimate`` gives the cost before the run, from the length of
each prompt and the cost per call measured on ctrate9 with the same two models (14 November 2026).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from rate_sample import draw, read

from melampo.models.openrouter import OverBudget
from melampo.reading import read_text

NOTES = 60
QUESTION_ROOM = 16000       # as disease_review: the question of the codes, its reasoning included
READING = "one-procedure-2026-12-09"
# USD per report, measured on the runs of 13 December 2026 (see ``estimate``): a fixed part and one per character
PER_REPORT = 0.0545
PER_CHARACTER = 0.0000827
MUSE_SHARE = 3.74 / (2.90 + 3.74)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reports(rows: list[dict], count: int = NOTES, start: int = 0) -> list[dict]:
    """``count`` reports of the draw from the ``start``-th, each with all its sentences in the test set, in file
    order."""
    by_note: dict = {}
    for row in rows:
        by_note.setdefault(row["note_id"], []).append(row["idx"])
    out = []
    for drawn in draw(rows)[start:start + count]:
        lines = sorted(by_note[drawn["note_id"]])
        out.append({"note_id": drawn["note_id"], "lines": lines,
                    "text": "\n".join(" ".join(rows[i]["sentences"][0]) for i in lines)})
    return out


def load_knowledge(uberon: Path | None, memory_items: str):
    """The knowledge of the interpreters (``reading.knowledge``): the manual, the atlas when ``uberon`` is given,
    the verified examples whose sentences the items of their samples give (CT-RATE, read in the run, never
    committed); an example whose item changed is not its sentence (``owner_probe.fingerprints``)."""
    import glob

    from melampo.memory import reading_memory as rm
    from melampo.reading.knowledge import Knowledge

    memory = None
    if memory_items:
        op = _script("owner_probe")
        texts = {}
        for f in sorted(glob.glob(memory_items)):
            known = op.fingerprints(Path(f).stem.replace("owner_items_", ""))
            for x in Path(f).read_text("utf-8").splitlines():
                if x.strip():
                    it = json.loads(x)
                    if known.get(it["item_id"], op.fingerprint(it)) == op.fingerprint(it):
                        texts[it["item_id"]] = it
        memory = rm.ReadingMemory.load(None, texts)
    return Knowledge.load(uberon, memory)


def estimate(notes: list[dict], free: bool = False) -> dict:
    # 13 December 2026: the cost of a report grows with its text, the cards and the reasoning on them; measured on
    # two runs, 60 RaTE-NER reports (4.19 USD, 4.7 cards each) and 25 CT-RATE reports (4.91 USD, 32 cards each):
    # a fixed part and a part per character. The size of the prompt alone had estimated the CT-RATE runs at less
    # than half what they cost.
    total = sum(PER_REPORT + PER_CHARACTER * len(note["text"]) for note in notes)
    if free:                    # Nemotron free: Muse's share of a call, measured on ctrate9 (3.74 of 6.64 USD)
        total *= MUSE_SHARE
    return {"reports": len(notes), "sentences": sum(len(n["lines"]) for n in notes), "usd": round(total, 2)}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def run(notes: list[dict], router, readers: dict[str, str], out: Path, hpo=None, resume: Path | None = None,
        reader_room: int = 60000, knowledge=None) -> dict:
    """Read every report not yet read; write ``readings.jsonl`` (one report per line) and ``questions.jsonl``
    (every answer, so a resumed run asks nothing twice)."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("readings.jsonl", "questions.jsonl"):
        src = (resume / name) if resume else None
        if src is not None and src.exists() and src.resolve() != (out / name).resolve():
            (out / name).write_text(src.read_text("utf-8"), "utf-8")
    done = {r["note_id"] for r in jsonl(out / "readings.jsonl") if r.get("status") == "read"}
    kept = {r["key"]: r["answer"] for r in jsonl(out / "questions.jsonl")}
    lock = threading.Lock()

    def log(name: str, row: dict) -> None:
        with lock, (out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def chat_of(reader: str):
        def chat(prompt: str) -> str:
            key = hashlib.sha1((readers[reader] + "\n" + prompt).encode()).hexdigest()
            if key in kept:
                return kept[key]
            room = reader_room if prompt.startswith(("You read", "You and another reader")) else QUESTION_ROOM
            answer, finish = router.chat(readers[reader], prompt, reasoning=True, max_tokens=room)
            if finish == "error":       # the provider broke off: asked once more
                answer, finish = router.chat(readers[reader], prompt, reasoning=True, max_tokens=room)
            if finish != "stop":        # an answer cut off is no answer: not kept, the report is read again later
                raise RuntimeError(f"{reader}: {finish or 'no answer'}")
            kept[key] = answer
            log("questions.jsonl", {"key": key, "reader": reader, "answer": answer})
            return answer
        return chat

    counts = {"read": 0, "already": len(done), "not_read": 0, "stopped_by_budget": False}

    def one(note: dict) -> None:
        if note["note_id"] in done:
            return
        def read(text: str) -> dict:
            return read_text([("", text)], "case", {r: chat_of(r) for r in readers}, hpo=hpo, public=True,
                             knowledge=knowledge)

        try:
            try:
                got = read(note["text"])
            except RuntimeError as error:
                # 13 December 2026: three long CT-RATE reports ran an interpreter out of room ("length"), and a
                # resumed run asked them again for nothing; a text out of room is read again part by part, each of
                # its parts (lines: "Findings: ...", "Impressions: ...") on its own, with the same procedure
                parts = [x for x in note["text"].split("\n") if x.strip()]
                if "length" not in str(error) or len(parts) < 2:
                    raise
                pieces = [read(x) for x in parts]
                got = {"cards": [c for g in pieces for c in g["cards"]], "knowledge": pieces[0].get("knowledge", {}),
                       "checked": sum(g.get("checked", 0) for g in pieces), "format": [g["format"] for g in pieces],
                       "not_read": [g["not_read"] for g in pieces], "asked": [a for g in pieces for a in g["asked"]],
                       "parts": len(parts)}
        except OverBudget:
            counts["stopped_by_budget"] = True
            return
        except RuntimeError as error:
            counts["not_read"] += 1
            log("readings.jsonl", {"note_id": note["note_id"], "status": "not_read", "why": str(error)})
            return
        got.pop("answers", None)       # kept in questions.jsonl
        log("readings.jsonl", {"note_id": note["note_id"], "lines": note["lines"], "reading": READING,
                               "status": got.get("status", "read"), "cards": got["cards"],
                               "knowledge": got.get("knowledge", {}), "checked": got.get("checked", 0),
                               "format": got["format"], "not_read": got["not_read"], "asked": len(got["asked"]),
                               "parts": got.get("parts", 1)})
        counts["read"] += 1

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, notes))
    counts["spent"] = round(getattr(router, "cost", 0.0), 4)
    counts["usage"] = getattr(router, "usage", {})
    (out / "summary.json").write_text(json.dumps(counts, indent=1) + "\n", "utf-8")
    return counts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("read", "estimate"))
    ap.add_argument("--reference", type=Path, required=True, help="RaTE-NER's Radiopaedia test_span.json")
    ap.add_argument("--notes", type=int, default=NOTES)
    ap.add_argument("--start", type=int, default=0, help="the first report of the draw read (0: the first)")
    ap.add_argument("--hpo", type=Path, help="hp-full.obo: the codes of the agreed cards")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--free", action="store_true", help="each interpreter by its free variant where there is one")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--uberon", type=Path, help="uberon.obo: the atlas the interpreters are given")
    ap.add_argument("--memory-items", default="",
                    help="glob of the items of the samples of the verified examples (owner_items_ctrate*.jsonl)")
    ap.add_argument("--no-knowledge", action="store_true", help="the interpreters get the text only (before 12 Dec)")
    ap.add_argument("--out", type=Path, default=Path("sample_reading"))
    args = ap.parse_args(argv)
    notes = reports(read(args.reference), args.notes, args.start)
    if args.cmd == "estimate":
        done = {r["note_id"] for r in jsonl(args.resume / "readings.jsonl")
                if r.get("status") == "read"} if args.resume else set()
        print(json.dumps(estimate([n for n in notes if n["note_id"] not in done], args.free)))
        return 0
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
    knowledge = None if args.no_knowledge else load_knowledge(args.uberon, args.memory_items)
    readers = rs.free_readers(rs.READERS) if args.free else rs.READERS
    counts = run(notes, rs.Router(key, args.budget), readers, args.out, hpo, args.resume, rs.READER_ROOM,
                 knowledge)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
