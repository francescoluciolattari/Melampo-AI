"""The rules of the reading of spicules chosen on LIDC 'misura' by a rule fixed before (8 December 2026)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from spicule_rule_choice import START, category_of, choose, kind_of

SPICULE = {"length_mm": 4.0, "base_width_mm": 1.5, "taper": 0.6}


def _reading(strands, lobulation=0.0, notched=False):
    return {"status": "read", "edge_transition_mm": 0.5, "lobulation": lobulation, "notched": notched,
            "strands": strands}


def test_the_kind_follows_the_order_of_the_reading():
    assert kind_of(SPICULE | {"reaches_edge": True}, 0.5, START) == "pleural_tag"
    assert kind_of(SPICULE | {"continues": True}, 0.5, START) == "spicule"          # it goes on but tapers
    assert kind_of(SPICULE | {"continues": True}, 0.5, START | {"continues_is_vessel": True}) == "vessel"
    assert kind_of(SPICULE | {"taper": 1.2}, 0.5, START) == "not_tapering"
    assert kind_of(SPICULE | {"base_width_mm": 0.3}, 0.5, START) == "fragment"
    assert kind_of(SPICULE, 0.5, START | {"tapers_below": 0.5}) == "not_tapering"


def test_the_category_under_the_rules():
    two = _reading([SPICULE, SPICULE])
    assert category_of(two, START) == "spiculated"
    assert category_of(two, START | {"min_spicules": 3}) == "irregular"
    assert category_of(two, START | {"min_spicules": 3, "fewer_spicules": "smooth"}) == "smooth"
    assert category_of(_reading([], 0.1, True), START) == "lobulated"
    assert category_of(_reading([], 0.1, False), START) == "smooth"                # no notch: not lobes
    assert category_of({"status": "not_judged"}, START) is None


def test_the_choice_prefers_the_worst_category_then_the_fewest_changes():
    smooth = {"spiculation": 1, "lobulation": 1}
    spiculated = {"spiculation": 5, "lobulation": 2}
    rows = []
    for n in range(6):   # smooth nodules with one short strand each: the starting rules read them right
        rows.append({"id": f"s{n}", "ratings": [smooth] * 4,
                     "prompt": {"spicule_sweep": {"k3_m2": _reading([]), "k4_m2": _reading([])}}})
    for n in range(6):   # spiculated nodules with three spicules
        rows.append({"id": f"p{n}", "ratings": [spiculated] * 4,
                     "prompt": {"spicule_sweep": {"k3_m2": _reading([SPICULE] * 3),
                                                  "k4_m2": _reading([SPICULE] * 3)}}})
    out = choose(rows)
    assert out["chosen_score"]["worst"] == 1.0
    assert out["chosen"] == START                                   # nothing to change: the starting values stay
