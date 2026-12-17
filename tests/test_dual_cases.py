"""Two diseases in one patient (17 December 2026): the bench of the intuition engine's pairs."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dual_cases", ROOT / "scripts/dual_cases.py")
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def f(code, excluded=False):
    out = {"type": {"id": code, "label": code}}
    if excluded:
        out["excluded"] = True
    return out


def test_an_observed_feature_wins_over_the_other_cases_exclusion():
    case = dc.joined({"id": "a", "phenotypicFeatures": [f("HP:1"), f("HP:2", True)]},
                     {"id": "b", "phenotypicFeatures": [f("HP:2"), f("HP:3", True)]})
    got = {(x["type"]["id"], bool(x.get("excluded"))) for x in case["phenotypicFeatures"]}
    assert got == {("HP:1", False), ("HP:2", False), ("HP:3", True)} and case["id"] == "a+b"


def test_both_diseases_are_reached_by_a_pair_or_one_by_one():
    ranking = [{"disease": "cand:x"}, {"disease": "cand:a+cand:b"}, {"disease": "cand:a"}, {"disease": "cand:b"}]
    of = {"cand:a": "MONDO:1", "cand:b": "MONDO:2", "cand:x": "MONDO:9"}
    assert dc.both_rank(ranking, ("MONDO:1", "MONDO:2"), of, True) == (2, 2)
    # without the pairs: the singles only
    assert dc.both_rank(ranking, ("MONDO:1", "MONDO:2"), of, False) == (3, None)
