"""The errors of a reference (8 December 2026): a proposal counts out of a bench only when two people give the same
answer (a third decides between two); the mask shows the reference's type, never the first labeller's label before the answer;
the sample of RaTE-NER is drawn again from the seed, and its committed labels hold no text."""

import importlib.util
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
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


def test_only_the_disagreements_are_proposals(gold):
    assert [p["item"] for p in rr.proposals("toy", gold)] == ["rate-0:2-3", "rate-1:3-3"]
    assert rr.outcomes("toy", gold) == {"rate-0:2-3": rr.PENDING, "rate-1:3-3": rr.PENDING}


def test_two_people_confirm_a_third_decides(gold):
    assert rr.answer("toy", "rate-0:2-3", "dott. Verdi", "reference_wrong", gold)["status"] == rr.PENDING
    # the same person again replaces their answer, never counts twice
    assert rr.answer("toy", "rate-0:2-3", "Dott.  Verdi", "reference_wrong", gold)["status"] == rr.PENDING
    assert rr.answer("toy", "rate-0:2-3", "dott. Bianchi", "reference_wrong", gold)["status"] == "reference_wrong"
    rr.answer("toy", "rate-1:3-3", "a", "reference_wrong", gold)
    assert rr.answer("toy", "rate-1:3-3", "b", "doubt", gold)["status"] == rr.DISPUTED
    assert rr.answer("toy", "rate-1:3-3", "c", "doubt", gold)["status"] == "doubt"
    assert rr.summary("toy", gold) == {"reference_wrong": 1, "doubt": 1}
    with pytest.raises(ValueError):
        rr.answer("toy", "rate-2:2-2", "a", "reference_wrong", gold)    # an agreement is not a proposal
    with pytest.raises(ValueError):
        rr.answer("toy", "rate-0:2-3", "", "doubt", gold)               # a name is needed
    with pytest.raises(ValueError):
        rr.answer("toy", "rate-0:2-3", "a", "maybe", gold)              # closed answers only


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
    states = _load("reference_mask").STATE_LABEL
    for line in items:
        item, state, verdict, note = line.split("|")
        assert re.fullmatch(r"rate-\d+:\d+-\d+", item) and state in states
        assert verdict in {"agree", "reference_error", "anatomy_is_a_finding", "anatomy_is_not_anatomy"}
        assert re.fullmatch(r"ref (Anatomy|Abnormality|Non-Abnormality|Disease|Non-Disease)( \?)?", note)


def test_the_mask_shows_the_reference_and_melampos_label_only_after_the_answer(gold):
    mask = _load("reference_mask")
    mask.Handler.gold, mask.Handler.name = gold, "toy"
    mask.Handler.rows = [dict(r, idx=i) for i, r in enumerate(ROWS)]
    server = ThreadingHTTPServer(("127.0.0.1", 0), mask.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert 'name="by2"' in urllib.request.urlopen(url + "/").read().decode()   # the two names first
        page = urllib.request.urlopen(url + "/?by=dott.%20Verdi&by2=Bianchi").read().decode()
        assert page.count("<form") == 1 and "restano 2 domande" in page            # one question at a time
        assert "<mark>bilateral hydroceles</mark>" in page and "nessuna anomalia" in page
        assert "Risponde: <b>dott. Verdi</b>" in page and "primo etichettatore" not in page
        skipped = urllib.request.urlopen(url + "/?by=dott.%20Verdi&by2=Bianchi&after=rate-0:2-3").read().decode()
        assert "<mark>clear</mark>" in skipped                                     # skip goes to the next

        def answer(who, value, item="rate-0:2-3"):
            data = {"item": item, "turn": who, "answer": value, "by": "dott. Verdi", "by2": "Bianchi"}
            return urllib.request.urlopen(url + "/answer", urllib.parse.urlencode(data).encode()).read().decode()

        page = answer("dott. Verdi", "reference_wrong")
        # the same question goes to the second person, who sees neither the first's answer nor the label
        assert "Risponde: <b>Bianchi</b>" in page and "<mark>bilateral hydroceles</mark>" in page
        assert "primo etichettatore" not in page and "palesemente sbagliato</b>" not in page
        page = answer("Bianchi", "reference_wrong")
        assert "confermato: il riferimento è palesemente sbagliato" in page
        assert "etichettatore (Claude, scritta prima di ogni lettura di Melampo) era: presente" in page
        assert "restano 1 domande" in page and "<mark>clear</mark>" in page and "hydroceles" not in page
        assert "hydroceles" not in urllib.request.urlopen(url + "/?by=Rossi").read().decode()   # decided: gone
        page = answer("dott. Verdi", "reference_wrong", "rate-1:3-3")
        page = answer("Bianchi", "doubt", "rate-1:3-3")
        assert "serve una terza persona" in page and "<mark>clear</mark>" not in page
        assert "<mark>clear</mark>" in urllib.request.urlopen(url + "/?by=Rossi").read().decode()  # for a third
        saved = json.loads((gold / "toy" / "reference_review.json").read_text())
        assert [g["reviewer"] for g in saved["rate-0:2-3"]] == ["dott. Verdi", "Bianchi"]
        assert "hydroceles" not in json.dumps(saved)                    # never the reference's text
        bad = urllib.parse.urlencode({"item": "rate-1:3-3", "turn": "", "answer": "doubt"}).encode()
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(url + "/answer", bad)
        assert refused.value.code == 400
    finally:
        server.shutdown()
