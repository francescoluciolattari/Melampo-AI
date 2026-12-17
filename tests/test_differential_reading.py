"""Step 5: the differential read by the two interpreters and fused by rank (17 December 2026)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("differential_reading", ROOT / "scripts/differential_reading.py")
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)


def test_an_interpreter_may_add_no_hypothesis_and_name_none_twice():
    assert dr.clean_order(["H2", "H9", "H2", " H1 "], ["H1", "H2", "H3"]) == ["H2", "H1"]
    assert dr.clean_order(["X"], ["H1"]) is None and dr.clean_order("H1", ["H1"]) is None


def test_the_answer_is_read_from_the_first_json_object_and_nothing_else():
    assert dr.parse('thinking...\n{"order": ["H1"]}') == {"order": ["H1"]}
    assert dr.parse("no json here") is None and dr.parse("{broken") is None


def test_reciprocal_rank_fusion_orders_by_rank_never_by_score():
    ids = ["H1", "H2", "H3"]
    # the path says H1, both interpreters H3 first: H3 leads; the path's order breaks ties
    assert dr.fuse([ids, ["H3", "H1", "H2"], ["H3", "H2", "H1"]], ids)[0] == "H3"
    assert dr.fuse([ids], ids) == ids
    # the devil's advocate's alternative alone is a list of one
    assert dr.fuse([ids, ["H2"]], ids)[0] == "H2"


def test_the_differential_says_what_the_knowledge_says_of_each_hypothesis():
    out = {"ranking": [{"disease": "cand:a", "words": "a", "explains": ["f0", "f1"], "support": {"f1": -0.2},
                        "unexplained": ["f2"],
                        "contributions": [{"state": "absent", "log10_lr": -1.0, "words": "seizure"},
                                          {"state": "absent", "log10_lr": 0.3, "words": "cataract"}]}]}
    h = dr.differential(out)[0]
    # f1 is explained in name only (its ratio <= 1); an absence weighs against only when its ratio is below 1
    assert h == {"id": "H1", "disease": "cand:a", "words": "a", "explains": ["f0"],
                 "absent_but_expected": ["seizure"], "unexplained": ["f2"]}
