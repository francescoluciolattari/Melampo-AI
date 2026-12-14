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


def test_the_corrections_of_the_rule_after_the_first_runs():
    # a part names its organ: "left upper lobe apicoposterior" is of the lung
    apex = {"clause": "There is a 4 mm nodule in the left lung upper lobe apicoposterior.", "mention":
            "left lung upper lobe", "structure": "lung_upper_lobe_left"}
    nodule = {"quote": "a 4 mm nodule in the left lung upper lobe apicoposterior", "site": "left upper lobe "
              "apicoposterior", "side": "left", "name": "nodule", "state": "present", "nature": "pathological"}
    assert ob.about(nodule, apex)
    # the impression repeating the sentence is not the sentence: its hypothesis is not counted on the finding
    seen = {"clause": "Ground glass densities were observed in the posterior segment of the right lung upper lobe.",
            "mention": "right lung upper lobe", "structure": "lung_upper_lobe_right"}
    ggo = {"quote": "Ground glass densities were observed in the posterior segment of the right lung upper lobe.",
           "site": "posterior segment of the right lung upper lobe", "side": "right", "name": "ground glass",
           "state": "present", "nature": "pathological"}
    guess = {"quote": "Focal ground glass densities in the right lung upper lobe, pneumonic infiltration?",
             "site": "right lung upper lobe", "side": "right", "name": "pneumonic infiltration",
             "state": "uncertain", "nature": "pathological"}
    assert not ob.reading_of([ggo, guess], seen)["claims"]["uncertainty"]
    # the sentence's hypothesis on a card of its own, placed nowhere: an uncertainty about what is seen there
    covid = {"quote": ggo["quote"], "site": "", "name": "Covid-19 pneumonia", "state": "uncertain",
             "nature": "pathological"}
    assert ob.reading_of([ggo, covid], seen)["claims"]["uncertainty"]


def test_nemotron_by_its_free_variant_and_the_estimate_of_muse_alone():
    rs = ob._script("reference_sources")
    free = rs.free_readers(rs.READERS)
    assert free["nemotron"].endswith(":free") and free["muse"] == rs.READERS["muse"]
    sr = ob._script("sample_reading")
    note = [{"note_id": "x", "lines": [], "text": "x" * 2000}]
    assert sr.estimate(note, True)["usd"] < sr.estimate(note)["usd"]


def test_what_is_another_structure_or_placed_by_the_words_is_aside():
    """14 December 2026: "small lymph nodes ... carina" (the nodes, placed at the carina) and an abscess "which looks
    adjacent to the greater curvature of the stomach" were counted as findings of the carina and the stomach."""
    ob.ANATOMY.update({"lymph node", "carina", "stomach"})
    carina = {"clause": "Small lymph nodes in the mediastinum, carina.", "mention": "carina", "structure": "carina"}
    nodes = {"quote": "Small lymph nodes in the mediastinum, carina.", "site": "carina", "what": "lymph nodes",
             "name": "small lymph nodes in carina", "words": "carina"}
    assert ob.structures_in("lymph nodes") == ["lymph node"] and not ob.about(nodes, carina)
    stomach = {"clause": "an abscess which looks adjacent to the greater curvature of the stomach",
               "mention": "stomach", "structure": "stomach"}
    abscess = {"quote": stomach["clause"], "site": "greater curvature of stomach", "what": "abscess",
               "name": "abscess adjacency to stomach",
               "words": "which looks adjacent to the greater curvature of the stomach"}
    assert not ob.about(abscess, stomach)
    wall = {**abscess, "site": "stomach", "what": "gastric wall thickening", "words": "the stomach wall is thick"}
    assert ob.about(wall, stomach)
