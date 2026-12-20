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
