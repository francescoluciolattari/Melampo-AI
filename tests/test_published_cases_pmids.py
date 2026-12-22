"""published-cases without circularity: the PubMed ids of the cases' articles (20 December 2026)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("published_cases", ROOT / "scripts" / "published_cases.py")
pc = importlib.util.module_from_spec(spec)
sys.modules["published_cases"] = pc
spec.loader.exec_module(pc)


def test_the_cases_articles_become_pubmed_ids_50_at_a_time_asked_again_when_told_to_wait():
    import urllib.error
    import urllib.parse

    asked, refused = [], []

    def fetch(url):
        asked.append(url)
        if len(asked) == 2 and not refused:       # the second request is told to wait once
            refused.append(url)
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["query"][0]
        ids = [q.split(":")[1] for q in query.split(" OR ")]
        return {"resultList": {"result": [{"pmcid": i, "pmid": str(1000 + int(i[3:]))} for i in ids
                                          if i != "PMC3"]}}

    ids = ["PMC1", "PMC2", "PMC3", "case_7"] + [f"PMC{100 + n}" for n in range(100)]
    lines, missing = pc.case_pmids(ids, fetch=fetch, wait=lambda s: None)
    assert len(asked) == 4 and refused       # three batches, one asked again
    assert missing == ["PMC3"]
    assert len(lines) == 102 and "PMID:1001" in lines


def test_a_batch_never_answered_stops_the_run():
    import urllib.error

    import pytest

    def fetch(url):
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

    with pytest.raises(RuntimeError):
        pc.case_pmids(["PMC1"], fetch=fetch, wait=lambda s: None)


def test_a_case_whose_presentation_was_not_read_is_not_evaluated():
    class Case:
        case_id, presentation = "PMC1", "a woman with fever"

    class Pipeline:
        def run(self, payload):
            return {"case_diagnosis": {"status": "ok", "ranking": []}, "diagnostic_result": {},
                    "discordances": {"kinds": {"unread": 1}}}

    assert pc.evaluate(Case(), "MONDO:1", None, Pipeline()) == {"case": "PMC1", "disease": "MONDO:1",
                                                                "status": "not_read"}


def test_a_call_asks_no_more_than_the_model_takes():
    rs_spec = importlib.util.spec_from_file_location("reference_sources", ROOT / "scripts" / "reference_sources.py")
    rs = importlib.util.module_from_spec(rs_spec)
    sys.modules["reference_sources"] = rs
    rs_spec.loader.exec_module(rs)
    router = rs.Router("k", 5.0, prices={"m:free": (0.0, 0.0), "m": (1e-6, 1e-6)})
    router.limits = {"m:free": (131072, 32768)}
    assert router.room("m:free", "x" * 3000, 60000) == 32768
    router.limits["m:free"] = (40000, 0)
    assert router.room("m:free", "x" * 3000, 60000) == 40000 - 1000 - 64
    assert router.room("m", "x", 60000) == 60000


def test_where_a_case_is_lost_is_written_down():
    from melampo.clinical import case_graph as cg
    from melampo.memory.profile_library import ProfileLibrary

    lib = ProfileLibrary()
    lib.add(cg.Disease("MONDO:1", "candidate_diseases", "d1", "test", manifestations=[
        cg.Manifestation("m1", "Seizure", concept=cg.Concept("HPO", "HP:0001250"), frequency=0.5),
        cg.Manifestation("m2", "Fever", concept=cg.Concept("HPO", "HP:0001945"))]))
    graph = {"findings": [{"words": "focal seizures", "concept": {"system": "HPO", "code": "HP:0007359"},
                           "polarity": "affirmed"},
                          {"words": "no fever", "concept": {"system": "HPO", "code": "HP:0001945"},
                           "polarity": "negated"},
                          {"words": "raised CRP"}]}
    above = {"HP:0007359": {"HP:0001250"}}
    d = pc.case_detail(graph, "MONDO:1", lib, [{"words": "d1", "log10_odds": 1.2}], above.get)
    assert (d["findings"], d["findings_coded"], d["documented_manifestations"], d["documented_met"]) == (3, 2, 2, 1)
    assert d["documented_profile"][0]["met_by"] == ["HP:0007359"]
    assert d["first_ten"] == [{"words": "d1", "log10_odds": 1.2}]
