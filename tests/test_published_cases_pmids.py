"""published-cases without circularity: the PubMed ids of the cases' articles (20 December 2026)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("published_cases", ROOT / "scripts" / "published_cases.py")
pc = importlib.util.module_from_spec(spec)
sys.modules["published_cases"] = pc
spec.loader.exec_module(pc)


def test_the_cases_articles_become_pubmed_ids_200_at_a_time():
    asked = []

    def fetch(url):
        asked.append(url)
        ids = url.split("ids=")[1].split("&")[0].replace("%2C", ",").split(",")
        return {"records": [{"pmcid": i, "pmid": str(1000 + n)} for n, i in enumerate(ids) if i != "PMC3"]}

    ids = ["PMC1", "PMC2", "PMC3", "case_7"] + [f"PMC{100 + n}" for n in range(300)]
    lines, missing = pc.case_pmids(ids, fetch=fetch)
    assert len(asked) == 2
    assert missing == ["PMC3"]
    assert len(lines) == len(set(lines)) and all(x.startswith("PMID:") for x in lines)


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
