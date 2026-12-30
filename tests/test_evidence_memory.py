"""The memory of the evidence (30 December 2026): what is known, why, since when, and what changes it."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("redislite.falkordb_client")

from melampo.memory import disease_profiles as dp
from melampo.memory import evidence_memory as em
from melampo.memory import evidence_weight as ew
from melampo.memory import library_memory as lm
from melampo.memory import source_status as ss
from melampo.memory.profile_library import ProfileLibrary
from melampo.reading import Thesaurus
from melampo.reading.normalize import HpoIndex
from melampo.reading.prompt import EVERY_DISEASE, reading_prompt

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def opened(tmp_path):
    kept = []

    def new(day="2026-01-01", **more):
        if kept:
            kept.pop().close()
        kept.append(em.EvidenceMemory.open(tmp_path / "m.db", today=day, **more))
        return kept[-1]

    yield new
    for m in kept:
        m.close()


def test_every_invented_case_comes_out_as_it_must(opened):
    """Confirmation, contradiction, one study told twice, retraction, a retraction withdrawn, a new edition, a person's
    correction with and without the second person, the past, the persistence."""
    rows = _script("evidence_memory").trial(opened)
    assert len(rows) == 22 and [r for r in rows if not r[1]] == []


def test_a_curated_source_that_no_longer_holds_an_annotation_closes_it(opened):
    def profile(*terms):
        return [{"disease_id": "MONDO:1", "words": "d", "manifestations": [
            {"words": t, "concept": {"system": "HP", "code": f"HP:{t}", "label": t}, "typicality": "", "frequency": None,
             "citations": [{"source": "HPO annotations", "id": "OMIM:1", "reference": f"PMID:{i}", "frequency": f}]}
            for i, (t, f) in enumerate(terms, 1)]}]

    m = opened()
    m.learn_curated(profile(("a", "3/4"), ("b", "HP:0040282")), version="1")
    m = opened("2026-02-01")
    got = m.learn_curated(profile(("a", "3/4")), version="2")
    assert (got["evidence"], got["closed"]) == (0, 1)
    assert [(x.words, x.frequency) for x in m.profiles()[0].manifestations] == [("a", 0.75)]
    assert len(m.profiles("2026-01-15")[0].manifestations) == 2 and m.verify() == []
    lib = ProfileLibrary.from_memory(m)
    assert lib.find(words="d")[0].manifestations[0].frequency == 0.75 and len(lib.version) == 16


def test_the_diagnosis_reads_the_memory_as_its_knowledge(opened, tmp_path, monkeypatch):
    trial = _script("evidence_memory")
    m = opened()
    m.learn(trial.said("A", "fever", 40, 100))
    m.close()
    monkeypatch.setenv("MELAMPO_DISEASE_PROFILES", str(tmp_path / "m.db"))
    monkeypatch.delenv("MELAMPO_DISEASE_NAMES", raising=False)
    lib = ProfileLibrary.from_env()
    assert lib.find(words=trial.DISEASE)[0].manifestations[0].frequency == 0.4 and lib.files[0].startswith("evidence:")


def test_a_memory_of_books_is_private_and_stays_so(opened):
    book = _script("evidence_memory").said("BOOK", "tremor", 10, 20, use="research only", file="b.pdf")
    m = opened(scope="private")
    assert m.learn(book)["evidence"] == 2
    with pytest.raises(em.Refused, match="private"):
        opened(scope="open")


PUBMED = """<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>1</PMID><CommentsCorrectionsList><CommentsCorrections RefType="ErratumIn">
<RefSource>J. 2020</RefSource><PMID>8</PMID></CommentsCorrections><CommentsCorrections RefType="RetractionIn">
<RefSource>J. 2021;3:4</RefSource><PMID>9</PMID></CommentsCorrections></CommentsCorrectionsList></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>2</PMID><CommentsCorrectionsList><CommentsCorrections RefType="UpdateIn">
<RefSource>Cochrane 2026</RefSource><PMID>5</PMID></CommentsCorrections><CommentsCorrections RefType="CommentIn">
<PMID>7</PMID></CommentsCorrections></CommentsCorrectionsList></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>3</PMID></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_the_registers_say_what_became_of_a_source_and_silence_is_not_valid(opened):
    trial = _script("evidence_memory")
    m = opened()
    for n, more in (("1", {"pmid": "1"}), ("2", {"pmid": "2"}), ("3", {"pmid": "3"}), ("4", {"pmid": "4"}),
                    ("x", {"doi": "10.1/x"}), ("book", {})):
        m.learn(trial.said(n, f"finding {n}", 5, 10, **more))
    crossref = json.dumps({"message": {"updated-by": [{"type": "expression_of_concern", "DOI": "10.1/y", "label": "Concern"}]}})
    m = opened("2026-02-01")
    retracted = PUBMED.replace("<PMID>1</PMID>", f"<PMID>{ss.KNOWN_RETRACTED}</PMID>")
    get = lambda url, accept: (retracted if url.endswith("=" + ss.KNOWN_RETRACTED) else PUBMED) if "efetch" in url else crossref  # noqa: E731
    found = ss.check(m.sources(), get)
    assert found.control == "seen"
    assert ss.check(m.sources(), lambda url, accept: PUBMED).control.startswith("not seen")     # then nothing is proved
    assert {k: v.status for k, v in found.changed.items()} == {"1": "retracted", "2": "replaced", "10.1/x": "concern"}
    assert found.not_answered == ["4"] and found.no_identifier == 1 and found.changed["2"].by == "5"
    assert ss.apply(m, found) == {"retracted": 1, "replaced": 1, "concern": 1, "conclusions": 3}
    assert ss.apply(m, found) == {}                                     # told again, nothing changes
    states = {c["words"]: c["state"] for c in m.conclusions()}
    assert states == {"finding 2": "to_verify", "finding 3": "in_force", "finding 4": "in_force", "finding x": "to_verify",
                      "finding book": "in_force"}


def test_the_next_review_computes_on_what_stands(opened, tmp_path):
    trial = _script("evidence_memory")
    rows = trial.said("A", "fever", 40, 100) + trial.said("B", "fever", 90, 100)
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "measures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "k" / "profiles.json").write_text(json.dumps({"profiles": [{"words": trial.DISEASE, "disease_id": "MONDO:9"}]}))
    m = opened()
    trial.learn(m, tmp_path / "k", None, "")
    m.source_changed("B", "retracted", "fabricated")
    assert trial.standing(m, tmp_path / "k") == {"measures": 4, "standing": 2}
    assert {json.loads(x)["source"]["id"] for x in (tmp_path / "k" / "measures.jsonl").read_text().splitlines()} == {"A"}


def test_the_frequency_of_several_annotations_is_not_the_highest():
    """"1 of 1" and "0 of 7" are one patient in eight, not all of them."""
    cite = lambda ref, f: {"source": "HPO annotations", "id": "OMIM:1", "reference": ref, "frequency": f}  # noqa: E731
    assert dp.curated_frequency([cite("PMID:1", "1/1"), cite("PMID:2", "0/7")]) == 0.125
    assert dp.curated_frequency([cite("PMID:1", "3/4"), cite("PMID:1", "3/4")]) == 0.75      # one publication, once
    assert dp.curated_frequency([cite("a", "10%"), cite("b", "20%"), cite("c", "90%")]) == 0.2
    assert dp.curated_frequency([{"source": "x", "id": "1"}]) is None


def test_two_publications_of_one_study_are_one_confirmation():
    from melampo.clinical import case_graph as cg

    two = cg.Manifestation("a", "a", citations=[{"pmid": "1", "study": "NCT1"}, {"pmid": "2", "study": "NCT1"}])
    assert dp.evidence_of(two) == "reported"
    rows = [{"setting": "h", "with_disease": {"count": 4, "total": 10}, "source": {"pmid": "1", "study": "NCT1"}},
            {"setting": "h", "with_disease": {"count": 5, "total": 12}, "source": {"pmid": "2", "study": "NCT1"}},
            {"setting": "h", "with_disease": {"count": 5, "total": 12}, "source": {"pmid": "3"}}]
    kept = ew.one_per_study(rows)
    assert [m["source"]["pmid"] for m in kept] == ["2", "3"] and kept[0]["same_study"] == ["1"]


def test_a_page_is_read_once_for_every_disease_it_speaks_of(opened):
    reading = _script("library_reading")
    page = ("In gout the toe is red in 30 of 40 patients. In the disease of the king the wrist is swollen. In "
            "chondrocalcinosis the knee is swollen in 12 of 20 patients.")
    text = [lm.Passage("b.pdf", "A treatise", "Joints", 7, 7, page)]

    def card(disease, name, quote, count=None, total=None):
        return {"disease": disease, "words": name, "name": name, "category": "manifestation", "specific": True, "what": name,
                "interpretation": "present", "value": None, "threshold": None, "site": "", "side": "", "part": "other",
                "observed_by": "examination", "time": "", "direction": None, "compares": "other", "nature": "pathological",
                "measures": {"with_disease": {"count": count, "total": total}} if total else None, "quote": quote}

    first, second, third = page.split(". ")
    cards = [card("gout", "red toe", first, 30, 40), card("", "swollen wrist", second),
             card("CPPD disease", "swollen knee", third.rstrip("."), 12, 20)]
    other = [cards[0], cards[1], {**cards[2], "disease": "CPPD disease"}]
    asked = []

    def chat(answer):
        def ask(prompt):
            asked.append(prompt)
            return json.dumps(answer) if prompt.startswith("You read a passage") else "[]"
        return ask

    ids = {"gout": "MONDO:1", "CPPD disease": "MONDO:2"}
    m = opened(scope="private")

    def read():
        return reading.read(text, {"id": "b.pdf", "file": "b.pdf", "title": "A treatise"}, m,
                            {"one": chat(cards), "two": chat(other)}, lambda d, r: True, lambda n: ids.get(n, ""),
                            {"MONDO:1": "gout", "MONDO:2": "chondrocalcinosis"}, HpoIndex(), Thesaurus(), reading._review())

    got = read()
    assert got["of_no_disease_of_mondo"] == 1 and got["learned"]["evidence"] == 4
    assert {(c["disease_id"], c["words"], c["record"]["frequency"]) for c in m.conclusions()} == {
        ("MONDO:1", "red toe", 0.75), ("MONDO:2", "swollen knee", 0.6)}
    assert m.conclusions("MONDO:1")[0]["record"]["citations"][0]["pages"] == "7"
    n = len(asked)
    assert read()["learned"]["evidence"] == 0 and len(asked) == n       # nothing is asked, nothing is paid again


def test_the_directive_of_the_other_readings_has_not_changed():
    every = reading_prompt("publication", [], EVERY_DISEASE)
    assert "- disease: the disease the text says it of" in every and '"disease": "..."' in every
    assert "- disease:" not in reading_prompt("publication", [], "gout") + reading_prompt("case", [])


def test_the_memory_outlives_its_database(opened, tmp_path):
    """The neutral copy: every version, every reason, every reading, in a memory made again elsewhere."""
    _script("evidence_memory").trial(opened)
    m = opened("2026-07-04")
    before = (m.counts(), m.conclusions(), m.conclusions(day="2026-03-31"), m.revisions(), m.dossier("invented disease"))
    lines = m.dump(tmp_path / "copy.jsonl.gz")
    again = em.EvidenceMemory.restore(tmp_path / "copy.jsonl.gz", tmp_path / "again.db", today="2026-07-04")
    try:
        assert lines > 100 and again.verify() == [] and again.renew() == 0
        assert (again.counts(), again.conclusions(), again.conclusions(day="2026-03-31"), again.revisions(),
                again.dossier("invented disease")) == before
        again.source_changed("B", "retracted", "fabricated")            # and it goes on living
        assert again.verify() == []
    finally:
        again.close()
    with pytest.raises(em.Refused, match="not empty"):
        em.EvidenceMemory.restore(tmp_path / "copy.jsonl.gz", tmp_path / "again.db")


def test_an_erratum_is_said_and_is_not_a_doubt(opened):
    m = opened()
    m.learn(_script("evidence_memory").said("A", "fever", 40, 100))
    m.source_changed("A", "corrected", "an author's name")
    [c] = m.conclusions()
    assert c["state"] == "in_force" and c["record"]["notes"] == ["A was corrected: an author's name"]


def test_when_the_method_changes_every_conclusion_is_computed_again(opened, monkeypatch):
    m = opened()
    m.learn(_script("evidence_memory").said("A", "fever", 40, 100))
    assert m.renew() == 0
    plain = em.conclusion
    monkeypatch.setattr(em, "METHOD", "next")
    monkeypatch.setattr(em, "conclusion", lambda *a, **k: (plain(*a, **k)[0], {**plain(*a, **k)[1], "new": 1}))
    assert m.renew() == 1 and m.renew() == 0 and m.verify() == []


def test_every_workflow_writes_with_the_database_the_diagnosis_reads_with():
    """30 December 2026: the workflow installed the newest FalkorDBLite, whose files the locked one cannot open."""
    import re

    lock = re.search(r'name = "falkordblite"\nversion = "([^"]+)"', (ROOT / "uv.lock").read_text("utf-8")).group(1)
    found = [(p.name, v) for p in [*(ROOT / ".github/workflows").glob("*.yml"),
                                   ROOT / "data/reference/private_library/libreria.yml"]
             for v in re.findall(r"pip install [^\n]*falkordblite(\S*)", p.read_text("utf-8"))]
    assert len(found) == 4 and all(v == f"=={lock}" for _, v in found), found
