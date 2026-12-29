"""The training of the interpreters on the confirmed readings (29 December 2026; COMPLIANCE_RISK, section 5).

    python scripts/reader_training.py status
    python scripts/reader_training.py train  --base MODEL_FOLDER --out ADAPTER_FOLDER
    python scripts/reader_training.py read   --model NAME --out without.json          # the model in use
    python scripts/reader_training.py read   --model NAME --out with.json --adapter ADAPTER_FOLDER   # served with it
    python scripts/reader_training.py decide --without without.json --with with.json --adapter ADAPTER_FOLDER

Everything runs on a computer of the hospital and stays there: the archive of the confirmations
(``scripts/reading_confirmations.py collect --check``), the adapter, the answers. Never on GitHub, never on
OpenRouter. One adapter for each interpreter, the same rows and the same recipe (``data/reading/training.yml``).

* ``status``: how many confirmations there are to train and to measure, and how many the measure needs: with fewer,
  not even a model without errors can show an error rate under 2% (95% upper bound).
* ``train``: a LoRA adapter on the confirmed readings of the training part. A row is a question of the one procedure
  of reading (a finding in its sentence, read on one's own) with the card two people confirmed. The adapter is written
  with the fingerprints of its data, its base model and its recipe.
* ``read``: the model served on this machine (``MELAMPO_LOCAL_CHAT_ENDPOINT``, ``MELAMPO_LOCAL_CHAT_MODELS``) answers
  the questions of the measuring part, one case in five, never trained on; and is given the first half of every
  training sentence, to see whether it returns the rest word for word (memorisation as Carlini et al. measure it,
  "Quantifying memorization across neural language models", 2023). Only the results are written, no sentence.
* ``decide``: the adapter is accepted only when, on the same questions, its errors stay under 2% (95% upper bound),
  they are fewer than without it, none is new, and it returns no training sentence the model in use does not return.
  The decision is recorded either way (``data/private/reader_trainings.jsonl``); a refused adapter is not used.

The interpreters are never given these examples when they read: they learn from them here, or not at all.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from melampo.data.review_feedback import ConfirmationStore  # noqa: E402
from melampo.reading.agreement import COMPARED, COMPARED_IN, read_crosscheck  # noqa: E402
from melampo.utils.bounds import upper_error_bound  # noqa: E402

ARCHIVE = ROOT / "data" / "private" / "reading_confirmations.jsonl"
LOG = ROOT / "data" / "private" / "reader_trainings.jsonl"
RECIPE = ROOT / "data" / "reading" / "training.yml"
MAX_ERROR = 0.02
FIELDS = COMPARED + COMPARED_IN["case"]


def needed() -> int:
    """The fewest questions on which a reader without errors shows an error rate under 2%."""
    n = 1
    while upper_error_bound(0, n) >= MAX_ERROR:
        n += 1
    return n


def fingerprint(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def of_the_model(folder: Path) -> str:
    """The base model's fingerprint: its configuration and index as written, its weights by name and size."""
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(folder)}:{path.stat().st_size}\n".encode())
        if path.suffix == ".json":
            h.update(path.read_bytes())
    return h.hexdigest()


def of_the_adapter(folder: Path) -> str:
    return hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest()


def status(archive: Path) -> dict[str, Any]:
    store = ConfirmationStore(archive)
    train, measure = store.rows("train"), store.rows("measure")
    return {"confirmations": len(store.records()), "to_train": len(train), "to_measure": len(measure),
            "needed_to_measure": needed(), "ready": bool(train) and len(measure) >= needed()}


def train(archive: Path, base: Path, out: Path) -> dict[str, Any]:
    import yaml

    if not (base / "config.json").exists():
        raise SystemExit(f"--base must be the folder of a model on this computer: {base}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: an adapter is never written over another")
    rows = ConfirmationStore(archive).rows("train")
    if not rows:
        raise SystemExit("no confirmed reading to train on")
    os.environ["HF_HUB_OFFLINE"] = "1"          # nothing is asked to, or sent to, the network
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as error:
        raise SystemExit(f"training needs torch, datasets, peft and trl on a machine with GPUs ({error})") from error
    recipe = yaml.safe_load(RECIPE.read_text("utf-8"))
    lora = recipe["lora"]
    trainer = SFTTrainer(
        model=str(base), train_dataset=Dataset.from_list([{k: r[k] for k in ("prompt", "completion")} for r in rows]),
        peft_config=LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                               target_modules=lora["target_modules"], task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir=str(out), num_train_epochs=recipe["epochs"], learning_rate=recipe["learning_rate"],
                       per_device_train_batch_size=recipe["batch_size"],
                       gradient_accumulation_steps=recipe["gradient_accumulation"], seed=recipe["seed"],
                       max_length=None,             # a question is never cut
                       completion_only_loss=True,   # the answer is learnt, not the question
                       save_strategy="no", report_to="none", use_cpu=not torch.cuda.is_available()))
    trainer.train()
    trainer.save_model(str(out))
    manifest = {"date": dt.date.today().isoformat(), "base": base.name, "base_fingerprint": of_the_model(base),
                "rows": len(rows), "cases": len({r["case"] for r in rows}), "data_fingerprint": fingerprint(rows),
                "recipe": recipe, "recipe_fingerprint": hashlib.sha256(RECIPE.read_bytes()).hexdigest(),
                "adapter_fingerprint": of_the_adapter(out)}
    (out / "melampo_manifest.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    return manifest


def wrong_fields(row: dict, answer: str) -> list[str]:
    """The compared fields the answer reads otherwise than the confirmed card; a field the card leaves empty (a doubt
    nobody was asked) is not compared, the one confirmed always is. ["not_read"] without a card."""
    confirmed = json.loads(row["completion"][0]["content"])[0]["card"]
    kind, card = read_crosscheck(answer, 1, 0, "case").get(0, ("", None))
    if kind != "card":
        return ["not_read"]
    return [k for k in FIELDS if (confirmed.get(k) is not None or k == row["doubt"])
            and json.dumps(card.get(k), sort_keys=True) != json.dumps(confirmed.get(k), sort_keys=True)]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def returned(sentence: str, answer: str) -> bool:
    """The answer to the first half of a sentence begins with the rest of it, word for word."""
    said = words(sentence)
    rest = said[len(said) // 2:]
    got = words(re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S))
    if got[:len(said) - len(rest)] == said[:len(said) - len(rest)]:     # it wrote the first half again
        got = got[len(said) - len(rest):]
    return bool(rest) and got[:len(rest)] == rest


def read(archive: Path, chat, model: str, adapter: Path | None = None) -> dict[str, Any]:
    """The model's errors on the measuring part, by question, and the training sentences it returns."""
    store = ConfirmationStore(archive)
    measure, trained = store.rows("measure"), store.rows("train")
    sentences = sorted({json.loads(r["completion"][0]["content"])[0]["card"]["quote"] for r in trained})
    answers = {}
    for row in measure:
        answers[fingerprint([row])[:16]] = wrong_fields(row, chat(row["prompt"][0]["content"]))
    memory = []
    for sentence in sentences:
        parts = list(re.finditer(r"\w+", sentence))
        if len(parts) < 2:
            continue
        half = sentence[:parts[len(parts) // 2].start()].strip()
        if returned(sentence, chat(f"Continue this text, writing only what comes next: {half}")):
            memory.append(hashlib.sha256(sentence.encode()).hexdigest()[:16])
    return {"model": model, "adapter": of_the_adapter(adapter) if adapter else "", "date": dt.date.today().isoformat(),
            "measure_fingerprint": fingerprint(measure), "data_fingerprint": fingerprint(trained),
            "wrong_fields": answers, "sentences_tried": len(sentences), "sentences_returned": memory}


def decide(without: dict, with_: dict, manifest: dict) -> dict[str, Any]:
    if without["adapter"] == with_["adapter"] or with_["adapter"] != manifest["adapter_fingerprint"]:
        raise SystemExit("the second reading is not of this adapter, or the first is")
    if without["measure_fingerprint"] != with_["measure_fingerprint"]:
        raise SystemExit("the two readings answered different questions: read both again")
    if with_["data_fingerprint"] != manifest["data_fingerprint"]:
        raise SystemExit("the memorisation test was not made on the sentences this adapter was trained on")
    before = {k for k, v in without["wrong_fields"].items() if v}
    after = {k for k, v in with_["wrong_fields"].items() if v}
    n = len(with_["wrong_fields"])
    bound = upper_error_bound(len(after), n) if n else 1.0
    memorised = sorted(set(with_["sentences_returned"]) - set(without["sentences_returned"]))
    checks = {"errors_under_2_percent": bound < MAX_ERROR, "fewer_errors": len(after) < len(before),
              "no_new_error": not after - before, "no_sentence_memorised": not memorised}
    return {"date": dt.date.today().isoformat(), "model": with_["model"], "accepted": all(checks.values()),
            "checks": checks, "measured": n, "errors_without": len(before), "errors_with": len(after),
            "new_errors": len(after - before), "errors_with_upper_95": round(bound, 4),
            "sentences_memorised": len(memorised), **{k: manifest[k] for k in (
                "base", "base_fingerprint", "rows", "data_fingerprint", "recipe_fingerprint", "adapter_fingerprint")}}


def _chat(model: str):
    from melampo.data.report_reading import one_procedure_interpreters

    chats, notes = one_procedure_interpreters()
    if model not in chats:
        raise SystemExit(f"{model!r} is not among the local interpreters: {', '.join(chats) or ', '.join(notes)}")
    return chats[model]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    t = sub.add_parser("train")
    t.add_argument("--base", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--model", required=True)
    r.add_argument("--adapter", type=Path)
    r.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("decide")
    d.add_argument("--without", type=Path, required=True)
    d.add_argument("--with", dest="with_", type=Path, required=True)
    d.add_argument("--adapter", type=Path, required=True)
    d.add_argument("--log", type=Path, default=LOG)
    args = ap.parse_args(argv)
    if args.cmd == "status":
        got = status(args.archive)
    elif args.cmd == "train":
        got = train(args.archive, args.base, args.out)
    elif args.cmd == "read":
        got = read(args.archive, _chat(args.model), args.model, args.adapter)
        args.out.write_text(json.dumps(got, indent=1), "utf-8")
        got = {"measured": len(got["wrong_fields"]), "errors": sum(1 for v in got["wrong_fields"].values() if v),
               "sentences_returned": len(got["sentences_returned"])}
    else:
        got = decide(json.loads(args.without.read_text("utf-8")), json.loads(args.with_.read_text("utf-8")),
                     json.loads((args.adapter / "melampo_manifest.json").read_text("utf-8")))
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(got) + "\n")
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
