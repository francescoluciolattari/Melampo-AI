"""The bench of the one procedure on ctrate10 (13 December 2026): which cards are about an item, and the item read
in the form the criteria of ctrate9 count. Synthetic sentences: CT-RATE's texts are never committed."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("one_bench", Path(__file__).parents[1] / "scripts/one_bench.py")
ob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ob)

LOBE = {"item_id": "x-en-0", "report": "x", "clause": "There is a 5 mm nodule in the left lower lobe of the lung.",
        "mention": "left lower lobe", "structure": "lung_lower_lobe_left"}
NODULE = {"quote": "a 5 mm nodule in the left lower lobe", "site": "left lower lobe", "side": "left",
          "name": "pulmonary nodule", "state": "present", "nature": "pathological", "doubts": []}


def test_a_card_is_about_the_structure_of_its_sentence_and_side():
    assert ob.about(NODULE, LOBE)
    assert not ob.about({**NODULE, "side": "right"}, LOBE)                        # the other side
    assert not ob.about({**NODULE, "quote": "Heart size is normal."}, LOBE)        # another sentence
    aorta = {"clause": "A lymph node adjacent to the aorta is seen.", "mention": "aorta", "structure": "aorta"}
    node = {"quote": "A lymph node adjacent to the aorta is seen", "site": "adjacent to the aorta",
            "name": "lymph node", "what": "lymph node"}
    assert not ob.about(node, aorta)                                               # the aorta only places it
    assert ob.about({**node, "site": "aorta", "name": "aortic calcification", "what": "calcification"}, aorta)


def test_the_item_as_the_criteria_count_it():
    got = ob.reading_of([NODULE], LOBE)
    assert (got["verdict"], got["statement"], got["claims"]["uncertainty"]) == ("attached", "finding", False)
    normal = {**NODULE, "name": "normal lobe", "state": "absent", "nature": "physiological", "interpretation": "normal"}
    assert ob.reading_of([normal], LOBE)["statement"] == "keep"
    hedged = ob.reading_of([{**NODULE, "state": "uncertain"}], LOBE)
    assert hedged["claims"]["uncertainty"] and hedged["claims"]["uncertain_about"] == []   # below "high"
    alone = ob.reading_of([{**NODULE, "doubts": ["one_interpreter"]}], LOBE)
    assert alone["verdict"] == "doubt" and alone["doubt"]["readings"]["other"]["outcome"] == "aside"
    assert ob.reading_of([], LOBE)["verdict"] == "elsewhere"


def test_the_score_uses_the_criteria_of_ctrate9(monkeypatch):
    op = ob._script("owner_probe")
    monkeypatch.setattr(op, "claims_labels", lambda name="claims": {"x-en-0": ({"finding"}, False)})
    monkeypatch.setattr(ob, "_script", lambda name: op)
    got = ob.score([LOBE], [{"note_id": "x", "status": "read", "cards": [NODULE]}])
    w = got["criteria"]["without_doubt"]
    assert w["2_findings_set_aside"] == 0 and w["counts"]["4_attached_otherwise"] == 0
    assert got["items_read_otherwise"] == [] and got["lost_items"] == 0
    lost = ob.score([LOBE], [])
    assert lost["lost_items"] == 1 and not lost["passed"]["lost"]
