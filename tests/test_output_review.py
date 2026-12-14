"""Two people confirm Melampo's whole output (9 December 2026): every card and what is missing, report by report,
with the hidden checks against automation bias -- errors put in on purpose, the labels written before the reading
-- and the run that writes the output within its budget."""

import importlib.util
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from melampo.evaluation import output_review as orv
from melampo.evaluation import reference_review as rr

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MASS = {"words": "a lobulated calcified mass", "name": "calcified mass", "state": "present", "temporality": "current",
        "subject": "patient", "category": "manifestation", "site": "knee", "side": "left",
        "concept": {"code": "HP:0100577"}}
INVASION = {"words": "local invasion", "name": "local invasion", "state": "absent", "temporality": "current",
            "subject": "patient", "category": "manifestation"}


OTHER = {"words": "pleural effusion", "name": "pleural effusion", "state": "present", "temporality": "current",
         "subject": "patient", "category": "manifestation"}
TEXT_OF = "a lobulated calcified mass in the left knee without local invasion"


def _rows(note, cards):
    return orv.rows(note, cards, [OTHER, MASS], TEXT_OF)


def _note_with_a_seed(cards, start=0):
    """A report id whose rows carry an error put in on purpose (one in three), and one whose rows do not."""
    seeded = next(n for n in range(start, start + 100) if any(r["seeded"] for r in _rows(n, cards)))
    plain = next(n for n in range(start, start + 100) if not any(r["seeded"] for r in _rows(n, cards)))
    return seeded, plain


def test_the_rows_are_every_card_and_sometimes_a_finding_of_another_report():
    cards = [MASS, INVASION]
    seeded, plain = _note_with_a_seed(cards)
    assert [r["key"] for r in _rows(plain, cards)] == ["c0", "c1"]
    rows = _rows(seeded, cards)
    fake = next(r for r in rows if r["seeded"])
    assert fake["card"] == OTHER and len(rows) == 3          # never a card whose words the report has (MASS)
    assert _rows(seeded, cards) == rows                      # drawn from the seed: the same
    assert not any(r["seeded"] for r in orv.rows(seeded, cards))          # nothing to put in: no error
    share = sum(any(r["seeded"] for r in _rows(n, cards)) for n in range(300)) / 300
    assert 0.25 < share < 0.42


def test_the_hidden_checks_find_a_contradicted_state_and_a_labelled_finding_without_a_card():
    labels = [{"item": "rate-5:1-3", "state": "present", "words": "lobulated calcified mass"},
              {"item": "rate-5:9-10", "state": "absent", "words": "local invasion"},
              {"item": "rate-6:0-1", "state": "present", "words": "joint effusion"}]
    checks = orv.hidden_checks([MASS, {**INVASION, "state": "present"}], labels)
    assert checks == {"contradicting": ["c1"], "without_card": ["rate-6:0-1"]}
    assert orv.state_of({"state": "present", "interpretation": "normal"}) == "normal"
    assert orv.state_of({"state": "present", "temporality": "past"}) == "history"


def _answer(store, note, who, cards, values, missing="none", fields=()):
    rows = _rows(note, cards)
    got = {r["key"]: {"answer": values.get(r["key"], "right"), "fields": list(fields)} for r in rows}
    store.answer(note, who, cards, rows, got, missing)


def test_two_people_confirm_a_third_decides_and_a_missed_seed_voids_the_answers(tmp_path):
    cards = [MASS, INVASION]
    seeded, plain = _note_with_a_seed(cards)
    store = orv.Store("toy", tmp_path)
    no_checks = {"contradicting": [], "without_card": []}
    _answer(store, plain, "A", cards, {"c1": "wrong"}, fields=("state", "nonsense"))
    assert orv.outcome(_rows(plain, cards), store.given(plain, cards), no_checks)["cards"]["c0"] == rr.PENDING
    _answer(store, plain, "b", cards, {"c1": "doubt"})
    got = orv.outcome(_rows(plain, cards), store.given(plain, cards), no_checks)
    assert got == {"cards": {"c0": "right", "c1": rr.DISPUTED}, "missing": "none", "void": []}
    assert store.data["reports"][str(plain)]["A"]["rows"]["c1"] == {"answer": "wrong", "fields": ["state"]}
    _answer(store, plain, "C", cards, {"c1": "wrong"})
    assert orv.outcome(_rows(plain, cards), store.given(plain, cards), no_checks)["cards"]["c1"] == "wrong"
    # the hidden check: two "right" on a card the label contradicts, and "nothing missing" where a label has no card
    checks = {"contradicting": ["c0"], "without_card": ["rate-6:0-1"]}
    got = orv.outcome(_rows(plain, cards), {k: v for k, v in store.given(plain, cards).items() if k != "C"},
                      checks)
    assert got["cards"]["c0"] == orv.THIRD and got["missing"] == orv.THIRD
    # an error put in on purpose called right: that person's answers on the report do not count
    key = next(r["key"] for r in _rows(seeded, cards) if r["seeded"])
    _answer(store, seeded, "A", cards, {})
    _answer(store, seeded, "B", cards, {key: "wrong"})
    got = orv.outcome(_rows(seeded, cards), store.given(seeded, cards), no_checks)
    assert got["void"] == ["A"] and got["cards"]["c0"] == rr.PENDING and key not in got["cards"]
    # answers to other cards (another run) do not count for these
    assert store.given(plain, [MASS]) == {}
    with pytest.raises(ValueError):
        store.answer(plain, "D", cards, _rows(plain, cards), {"c0": {"answer": "right"}}, "none")          # every card needs one
    with pytest.raises(ValueError):
        _answer(store, plain, "", cards, {})


def test_the_criteria_need_150_cards_none_wrong_nothing_missing_and_a_bound_under_2_percent():
    ok = [{"cards": {f"c{i}": "right" for i in range(3)}, "missing": "none"} for _ in range(50)]
    assert orv.criteria(ok)["passes"] and orv.criteria(ok)["upper_95"] < 0.02
    assert not orv.criteria(ok[:49])["passes"]                                       # 147 cards: too few
    assert not orv.criteria(ok + [{"cards": {"c0": "wrong"}, "missing": "none"}])["passes"]
    assert not orv.criteria(ok + [{"cards": {}, "missing": "some"}])["passes"]


TEXT = [{"note_id": 7, "sentences": [["a", "lobulated", "calcified", "mass", "in", "the", "left", "knee"]],
         "ner": [[[1, 3, "Abnormality"]]]},
        {"note_id": 7, "sentences": [["without", "local", "invasion"]], "ner": [[[1, 2, "Non-Abnormality"]]]}]


@pytest.fixture()
def sample(tmp_path):
    gold = tmp_path / "gold"
    (gold / "toy").mkdir(parents=True)
    (gold / "toy" / "labels.txt").write_text("rate-0:1-3|present|agree|ref Abnormality\n"
                                             "rate-1:1-2|absent|agree|ref Non-Abnormality\n")
    reference = tmp_path / "test_span.json"
    reference.write_text("\n".join(json.dumps(r) for r in TEXT))
    _, plain = _note_with_a_seed([MASS, INVASION], 7)
    readings = tmp_path / "readings.jsonl"
    readings.write_text(json.dumps({"note_id": plain, "lines": [0, 1], "status": "read",
                                    "cards": [MASS, INVASION]}) + "\n" +
                        json.dumps({"note_id": 999, "status": "not_read"}) + "\n")
    mask = _load("output_mask")
    return mask, mask.Sample(readings, reference, "toy", gold), str(plain), tmp_path


def test_the_mask_puts_each_report_to_both_people_in_turn(sample):
    mask, smp, note, tmp = sample
    mask.Handler.sample, mask.Handler.notes = smp, tmp / "private" / "notes.json"
    server = ThreadingHTTPServer(("127.0.0.1", 0), mask.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert 'name="by2"' in urllib.request.urlopen(url + "/").read().decode()
        page = urllib.request.urlopen(url + "/?by=Verdi&by2=Bianchi").read().decode()
        assert "restano 1 referti" in page and "a lobulated calcified mass in the left knee" in page
        assert "Risponde: <b>Verdi</b>" in page and page.count('<b>Scheda ') == 2   # the two cards
        assert "presente" in page and "assente" in page and "HP:0100577" in page

        def post(who, values, missing="none", note_text=""):
            data = {"note_id": note, "turn": who, "by": "Verdi", "by2": "Bianchi", "missing": missing,
                    "note": note_text, **{f"a_{k}": v for k, v in values.items()}}
            body = urllib.parse.urlencode(data).encode()
            return urllib.request.urlopen(url + "/answer", body).read().decode()

        page = post("Verdi", {"c0": "right", "c1": "right"}, note_text="nothing to add")
        assert "Risponde: <b>Bianchi</b>" in page and "confermato" not in page        # the second, blind
        page = post("Bianchi", {"c0": "right", "c1": "right"})
        assert "scheda 1: confermato giusto" in page and "non manca nessun problema" in page
        assert "Avete risposto a tutti i referti" in page
        saved = json.loads((tmp / "gold" / "toy" / "output_review.json").read_text())
        assert set(saved["reports"][note]) == {"Verdi", "Bianchi"} and "mass" not in json.dumps(saved)
        assert json.loads((tmp / "private" / "notes.json").read_text())[note] == {"Verdi": "nothing to add"}
        with pytest.raises(urllib.error.HTTPError) as refused:
            post("Rossi", {"c0": "right"})                                         # a card without an answer
        assert refused.value.code == 400
        assert mask.summary(smp)["right"] == 2
    finally:
        server.shutdown()


def test_the_run_reads_each_report_once_within_the_budget_and_resumes(tmp_path, monkeypatch):
    sr = _load("sample_reading")
    rows = [dict(r, idx=i) for i, r in enumerate(TEXT)]
    notes = [{"note_id": 7, "lines": [0, 1], "text": "a lobulated calcified mass in the left knee\nwithout local "
                                                     "invasion"}]
    calls = []

    class Router:
        cost = 0.0

        def chat(self, model, prompt, *, reasoning, max_tokens):
            calls.append((model, prompt[:20], reasoning, max_tokens))
            if prompt.startswith("You read"):
                return json.dumps([{**MASS, "quote": "a lobulated calcified mass in the left knee",
                                    "observed_by": "imaging", "problem": "yes", "problem_why": "a sign to explain", "part": "findings",
                                    "specific": True, "what": "mass", "interpretation": "present"}]), "stop"
            return "[]", "stop"

    got = sr.run(notes, Router(), {"one": "m/one", "two": "m/two"}, tmp_path / "out")
    assert got["read"] == 1 and all(c[2] for c in calls)
    line = json.loads((tmp_path / "out" / "readings.jsonl").read_text().splitlines()[0])
    assert line["status"] == "read" and line["cards"][0]["name"] == "calcified mass"
    before = len(calls)
    again = sr.run(notes, Router(), {"one": "m/one", "two": "m/two"}, tmp_path / "again", resume=tmp_path / "out")
    assert again["already"] == 1 and len(calls) == before                          # nothing asked twice

    class Broke(Router):
        def chat(self, *a, **k):
            from melampo.models.openrouter import OverBudget
            raise OverBudget("budget")

    stopped = sr.run(notes, Broke(), {"one": "m/one"}, tmp_path / "stopped")
    assert stopped["stopped_by_budget"] and stopped["read"] == 0
    assert sr.estimate(sr.reports(rows, 1))["reports"] == 1


def test_a_case_goes_to_openrouter_only_as_a_public_corpus():
    from melampo.reading import read_text

    def far(prompt):
        return "[]"

    with pytest.raises(ValueError):
        read_text([("", "a mass")], "case", {"one": far})                 # a patient's text: never
    assert read_text([("", "a mass")], "case", {"one": far}, public=True)["status"] == "read"


def test_a_text_out_of_room_is_read_again_part_by_part(tmp_path):
    """13 December 2026: an interpreter out of room on a long report ("length") reads it again line by line."""
    sr = _load("sample_reading")
    notes = [{"note_id": 8, "lines": [], "text": "Findings: a lobulated calcified mass in the left knee.\n"
                                                "Impressions: calcified mass."}]

    class Router:
        cost = 0.0

        def chat(self, model, prompt, *, reasoning, max_tokens):
            if prompt.startswith("You read"):
                if "Findings:" in prompt and "Impressions:" in prompt:
                    return "", "length"
                return json.dumps([{**MASS, "quote": "a lobulated calcified mass in the left knee",
                                    "observed_by": "imaging", "problem": "yes", "problem_why": "a sign to explain", "part": "findings",
                                    "specific": True, "what": "mass", "interpretation": "present"}]), "stop"
            return "[]", "stop"

    got = sr.run(notes, Router(), {"one": "m/one", "two": "m/two"}, tmp_path / "out")
    line = json.loads((tmp_path / "out" / "readings.jsonl").read_text().splitlines()[0])
    assert got["read"] == 1 and line["status"] == "read" and line["parts"] == 2 and line["cards"]


def test_only_what_changes_something_for_the_patient_is_a_criterion():
    """14 December 2026: a card wrong in something that changes nothing for the patient is "minor", counted apart
    (as GREEN counts only the clinically significant errors); a wrong one, or a problem missing, fails."""
    outcomes = [{"cards": {f"c{i}": "right" for i in range(150)} | {"m": "minor"}, "missing": "none"}]
    got = orv.criteria(outcomes)
    assert got["minor"] == 1 and got["wrong"] == 0 and got["passes"]
    assert not orv.criteria([{**outcomes[0], "missing": "some"}])["passes"]
    assert not orv.criteria([{"cards": {**outcomes[0]["cards"], "w": "wrong"}, "missing": "none"}])["passes"]
    assert "minor" in orv.ANSWERS and "problem" in orv.FIELDS
