"""The labels of the RaTE-NER sample (8 December 2026): drawn again from the seed, no text committed, and the answers
given on the reference's errors read as they are, with the one rule of confirmation (two people, a third decides)."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from melampo.evaluation import reference_review as rr

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS = [  # a made-up reference in RaTE-NER's form: one sentence per line
    {"note_id": 1, "sentences": [["there", "are", "bilateral", "hydroceles"]], "ner": [[[2, 3, "Non-Abnormality"]]]},
    {"note_id": 2, "sentences": [["the", "lungs", "are", "clear"]], "ner": [[[1, 1, "Anatomy"], [3, 3, "Abnormality"]]]},
    {"note_id": 2, "sentences": [["a", "small", "cyst"]], "ner": [[[2, 2, "Abnormality"]]]},
]


@pytest.fixture()
def gold(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "labels.txt").write_text(
        "# header\nrate-0:2-3|present|reference_error|ref Non-Abnormality\n"
        "rate-1:3-3|normal|reference_error|ref Abnormality ?\nrate-2:2-2|present|agree|ref Abnormality\n")
    return tmp_path


def test_the_answers_given_are_read_with_the_one_rule_of_confirmation(gold):
    assert [p["item"] for p in rr.proposals("toy", gold)] == ["rate-0:2-3", "rate-1:3-3"]
    assert rr.outcomes("toy", gold) == {"rate-0:2-3": rr.PENDING, "rate-1:3-3": rr.PENDING}
    rr.answers_path("toy", gold).write_text(json.dumps({
        "rate-0:2-3": [{"reviewer": "A", "answer": "reference_wrong"}, {"reviewer": "B", "answer": "reference_wrong"}],
        "rate-1:3-3": [{"reviewer": "A", "answer": "reference_wrong"}, {"reviewer": "B", "answer": "doubt"}]}))
    assert rr.outcomes("toy", gold) == {"rate-0:2-3": "reference_wrong", "rate-1:3-3": rr.DISPUTED}
    assert rr.status([{"answer": "a"}, {"answer": "b"}, {"answer": "b"}]) == "b"     # the third decides
    assert rr.summary("toy", gold) == {"reference_wrong": 1, rr.DISPUTED: 1}


def test_the_sample_is_drawn_again_from_the_seed_and_one_sentence_per_report():
    rs = _load("rate_sample")
    rows = [dict(r, idx=i) for i, r in enumerate(ROWS)]
    drawn = rs.draw(rows, size=10)
    assert drawn == rs.draw(rows, size=10) and len({d["note_id"] for d in drawn}) == len(drawn) == 2
    assert rs.reference(rows, "rate-1:3-3") == {"tokens": ["the", "lungs", "are", "clear"], "start": 3, "end": 3,
                                                "type": "Abnormality"}


def test_the_committed_labels_hold_no_text():
    labels = ROOT / "data" / "gold" / "rate_radiopaedia" / "labels.txt"
    items = [line for line in labels.read_text().splitlines() if line and not line.startswith("#")]
    assert len(items) == 270
    states = {"present", "absent", "normal", "uncertain", "uncertain_high", "history", "not_a_finding"}
    for line in items:
        item, state, verdict, note = line.split("|")
        assert re.fullmatch(r"rate-\d+:\d+-\d+", item) and state in states
        assert verdict in {"agree", "reference_error", "anatomy_is_a_finding", "anatomy_is_not_anatomy"}
        assert re.fullmatch(r"ref (Anatomy|Abnormality|Non-Abnormality|Disease|Non-Disease)( \?)?", note)
