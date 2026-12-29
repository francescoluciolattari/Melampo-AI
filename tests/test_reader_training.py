"""29 December 2026: the training of the interpreters on the confirmed readings -- what is counted, what is accepted."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reader_training as rt  # noqa: E402

from melampo.data.review_feedback import ConfirmationStore, ReadingConfirmation  # noqa: E402


def _archive(tmp_path) -> Path:
    path = tmp_path / "archive.jsonl"
    store = ConfirmationStore(path)
    for k in range(6):
        quote = f"[NOME] presenta ectasia del rene sinistro al controllo {k}."
        store.add(ReadingConfirmation(
            case=f"c{k}", document="n", sentence=quote, doubt="side", answer="value:1", system={}, decided_by="p1",
            card={"name": "renal pelvis dilatation", "category": "manifestation", "specific": True, "side": "left",
                  "state": "present", "quote": quote}, confirmed_by="p2", deidentified=True, deidentified_checked=True,
            part="train" if k < 4 else "measure"))
    return path


def test_the_measure_says_how_many_confirmations_it_needs(tmp_path):
    got = rt.status(_archive(tmp_path))
    assert (got["to_train"], got["to_measure"], got["needed_to_measure"], got["ready"]) == (4, 2, 149, False)


def test_a_row_is_a_question_of_the_procedure_with_one_confirmed_card(tmp_path):
    row = ConfirmationStore(_archive(tmp_path)).rows("measure")[0]
    assert "read from its sentence" in row["prompt"][0]["content"]
    right = row["completion"][0]["content"]
    assert rt.wrong_fields(row, right) == []
    assert rt.wrong_fields(row, right.replace('"left"', '"right"')) == ["side"]
    assert rt.wrong_fields(row, "nothing") == ["not_read"]


def test_a_training_sentence_returned_word_for_word_is_memorised():
    sentence = "The left kidney shows a small ectasia today."
    assert rt.returned(sentence, "a small ectasia today")
    assert rt.returned(sentence, "The left kidney shows a small ectasia today.")
    assert not rt.returned(sentence, "a small stone today")


def test_an_adapter_is_accepted_only_without_a_new_error(tmp_path):
    archive = _archive(tmp_path)
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    row = {k: [] for k in map(str, range(200))}
    first = rt.read(archive, lambda prompt: "[]", "m")
    assert all(v == ["not_read"] for v in first["wrong_fields"].values()) and first["sentences_tried"] == 4
    manifest = {"base": "m", "base_fingerprint": "b", "rows": 4, "data_fingerprint": first["data_fingerprint"],
                "recipe_fingerprint": "r", "adapter_fingerprint": rt.of_the_adapter(folder)}
    without = {**first, "wrong_fields": {**row, "1": ["side"], "2": ["state"]}}
    good = {**first, "adapter": manifest["adapter_fingerprint"], "wrong_fields": row}
    assert rt.decide(without, good, manifest)["accepted"]
    new = rt.decide(without, {**good, "wrong_fields": {**row, "3": ["side"]}}, manifest)
    assert not new["accepted"] and new["new_errors"] == 1 and new["checks"]["fewer_errors"]
    assert not rt.decide(without, {**good, "sentences_returned": ["x"]}, manifest)["accepted"]
    few = {**good, "wrong_fields": dict(list(row.items())[:20])}
    assert not rt.decide(without, few, manifest)["checks"]["errors_under_2_percent"]     # too few to show it
    with pytest.raises(SystemExit):
        rt.decide(without, {**good, "measure_fingerprint": "other"}, manifest)
    with pytest.raises(SystemExit):
        rt.decide(without, first, manifest)                     # not read with the adapter


def test_the_adapter_is_trained_only_from_a_folder_and_never_over_another(tmp_path):
    archive = _archive(tmp_path)
    with pytest.raises(SystemExit):
        rt.train(archive, Path("some/model-of-the-hub"), tmp_path / "out")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    with pytest.raises(SystemExit):
        rt.train(archive, base, base)
    assert json.dumps(rt.of_the_model(base))
