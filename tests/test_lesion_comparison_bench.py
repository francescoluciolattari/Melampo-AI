"""The lesion comparison bench (29 November 2026): the fifth reader per attribute, the readers' ratings read as our
categories, retrieval by diagnosis with ties against the target, the same lesion scanned again, the TCIA
diagnoses. Offline and synthetic: the measures themselves run on public data (LIDC-IDRI, RIDER)."""

import importlib.util
import json
from pathlib import Path

import pytest

from melampo.evaluation import lesion_comparison_bench as lcb
from melampo.imaging import attribute_measures as am

ROOT = Path(__file__).resolve().parents[1]


def image(composition="solid", contour="spiculated", sharpness="sharp", host="lung_upper_lobe_right",
          zone="peripheral", volume=1000.0, sphericity=0.6, bands=None, flags=(), involved=("inside",)):
    return {"status": "unchecked",
            "shape": {"sphericity": sphericity, "elongation": 0.8, "flatness": 0.7, "volume_mm3": volume},
            "density": {"units": "HU", "composition": composition, "relative": "hyper",
                        "bands": bands or {"soft_tissue": 0.9, "ground_glass": 0.1}, "flags": list(flags)},
            "margins": {"contour": contour, "sharpness": sharpness},
            "involvement": [{"structure": host, "relation": r} for r in involved],
            "position": {"host": host, "zone": zone, "touches_surface": False}}


def rating(texture=5, margin=5, spiculation=1, lobulation=1, calcification=6):
    return {"texture": texture, "margin": margin, "spiculation": spiculation, "lobulation": lobulation,
            "calcification": calcification, "sphericity": 4}


def test_the_value_of_an_attribute_in_an_abstract():
    i = image(flags=("contains_calcium",))
    assert lcb.value_of(i, "composition") == "solid" and lcb.value_of(i, "zone") == "peripheral"
    assert lcb.value_of(i, "flag:contains_calcium") is True and lcb.value_of(i, "flag:cavitated") is False
    assert lcb.value_of(i, "involvement") == frozenset({("inside", "lung_upper_lobe_right")})
    assert lcb.value_of(i, "volume") == 1000.0 and set(lcb.value_of(i, "shape")) == {"sphericity", "elongation",
                                                                                      "flatness"}
    assert lcb.value_of({"status": "not_found"}, "host") is None and lcb.value_of(None, "volume") is None
    no_hu = image()
    no_hu["density"]["units"] = "SI"
    assert lcb.value_of(no_hu, "flag:contains_calcium") is None and lcb.value_of(no_hu, "density_bands") is None


def test_the_readers_ratings_read_as_our_categories():
    table = lcb.load_ratings()
    assert [lcb.rated(rating(texture=t), "composition", table) for t in (1, 2, 3, 4, 5)] == [
        "ground_glass", "ground_glass", "part_solid", "part_solid", "solid"]
    assert [lcb.rated(rating(margin=m), "sharpness", table) for m in (1, 3, 5)] == ["blurred", None, "sharp"]
    assert lcb.rated(rating(spiculation=5, lobulation=5), "contour", table) == "spiculated"
    assert lcb.rated(rating(spiculation=2, lobulation=4), "contour", table) == "lobulated"
    assert lcb.rated(rating(spiculation=1, lobulation=2), "contour", table) == "smooth"
    assert lcb.rated(rating(spiculation=3, lobulation=1), "contour", table) is None      # medium: no judgement
    assert lcb.rated(rating(calcification=3), "flag:contains_calcium", table) is True
    assert lcb.rated(rating(calcification=6), "flag:contains_calcium", table) is False
    assert lcb.rated({}, "composition", table) is None
    # the contour's ratings carry the issue TCIA has not corrected
    assert "not corrected" in table["attributes"]["contour"]["reference_issue"]


def test_the_fifth_reader_for_a_category():
    assert lcb.as_a_reader("solid", ["solid", "solid", "part_solid", "solid"], "composition") == lcb.LIKE
    # all four readers agree and we do not: unlike
    assert lcb.as_a_reader("part_solid", ["solid"] * 4, "composition") == lcb.UNLIKE
    # a reader also departs from the others: we are no worse than that reader
    assert lcb.as_a_reader("part_solid", ["solid", "solid", "solid", "ground_glass"], "composition") == lcb.LIKE
    assert lcb.as_a_reader(None, ["solid"] * 4, "composition") == lcb.ABSTAINED
    assert lcb.as_a_reader("solid", ["solid", None, None, None], "composition") == lcb.NOT_JUDGED
    # a tie between the readers: either value is one most of them give
    assert lcb.as_a_reader("sharp", ["sharp", "sharp", "blurred", "blurred"], "sharpness") == lcb.LIKE


def test_the_fifth_reader_for_a_set_and_a_measure():
    lobe = frozenset({("inside", "lobe")})
    both = frozenset({("inside", "lobe"), ("contact", "pleura")})
    assert lcb.as_a_reader(lobe, [lobe, lobe, both, lobe], "involvement") == lcb.LIKE
    assert lcb.as_a_reader(both, [lobe] * 4, "involvement") == lcb.UNLIKE
    # the volume: our error on the readers' mean against each reader's on the mean of the others
    readers = [900.0, 1000.0, 1100.0, 1000.0]                 # the worst reader is 133 off the others' mean
    assert lcb.as_a_reader(1100.0, readers, "volume") == lcb.LIKE
    assert lcb.as_a_reader(1200.0, readers, "volume") == lcb.UNLIKE
    shapes = [{"sphericity": 0.6, "elongation": 0.8, "flatness": 0.7}] * 3 + [
        {"sphericity": 0.5, "elongation": 0.8, "flatness": 0.7}]
    assert lcb.as_a_reader({"sphericity": 0.58, "elongation": 0.8, "flatness": 0.7}, shapes, "shape") == lcb.LIKE
    bands = [{"soft_tissue": 0.9, "ground_glass": 0.1}] * 4
    assert lcb.as_a_reader({"soft_tissue": 0.5, "ground_glass": 0.5}, bands, "density_bands") == lcb.UNLIKE


def _nodule(n, ours, readers, ratings, patient=None):
    return {"id": f"n{n}", "patient": patient or f"LIDC-IDRI-{n:04d}", "prompt": {"image": ours},
            "readers_image": readers, "ratings": ratings}


def test_the_agreement_comes_out_as_a_measure_of_the_registry():
    # two categories the readers give (solid, ground glass), each read as a reader in 18 of 19 nodules
    rows = [_nodule(i, image(), [image()] * 4, [rating()] * 4) for i in range(18)]
    rows += [_nodule(18, image(composition="part_solid", host="lung_lower_lobe_left"), [image()] * 4,
                     [rating()] * 4)]
    rows += [_nodule(19 + i, image(composition="ground_glass"), [image()] * 4, [rating(texture=1)] * 4)
             for i in range(18)]
    rows += [_nodule(37, image(composition="solid"), [image()] * 4, [rating(texture=1)] * 4)]
    rows.append({"id": "broken", "error": "MemoryError"})
    out = lcb.attribute_agreement(rows, held_out=True, data="synthetic", date="2026-11-29")
    composition = out["composition"]
    assert composition["reference"] == "ratings:texture" and composition["experts"] == 4
    assert (composition["lesions"], composition["like_a_reader"], composition["unlike"]) == (38, 36, 2)
    assert composition["measure"]["by_category"] == {"ground_glass": {"lesions": 19, "like_a_reader": 18},
                                                      "solid": {"lesions": 19, "like_a_reader": 18}}
    assert composition["qualifies"] and composition["share"] == pytest.approx(36 / 38, abs=1e-4)
    assert composition["unlike_examples"] == ["n18", "n37"]
    # one category only (every host the same): the commonest answer cannot qualify, whatever the share
    assert out["host"]["reference"] == "readers_contours" and out["host"]["share"] > 0.9
    assert not out["host"]["qualifies"]
    # the contour's ratings carry a known issue: never qualifying, whatever the share
    assert out["contour"]["like_a_reader"] == 0 and not out["contour"]["qualifies"]
    assert out["contour"]["measure"]["reference_issue"]
    assert out["relative"] == {"reference": "", "note": "no reader judgement of it in LIDC-IDRI"}
    # on the group the rule was chosen on, nothing qualifies
    again = lcb.attribute_agreement(rows, held_out=False)
    assert not again["composition"]["qualifies"]
    # the measure is what is copied into the registry, and the registry's rule reads it the same way
    assert am.qualifies(composition["measure"], am.load()["rule"])
    assert set(out) == set(am.load()["attributes"])


def test_the_spicules_against_the_readers_outside_the_pilot_release():
    spiculated = image()
    spiculated["spicules"] = {"category": "spiculated", "spicules": 4, "lobulation": 0.01}
    smooth = image()
    smooth["spicules"] = {"category": "smooth", "spicules": 0, "lobulation": 0.01}
    rows = [_nodule(i, spiculated, [image()] * 4, [rating(spiculation=5)] * 4) for i in range(10)]
    rows += [_nodule(10 + i, smooth, [image()] * 4, [rating(spiculation=1)] * 4) for i in range(10)]
    for r in rows:
        r["pilot"] = False
    out = lcb.attribute_agreement(rows, held_out=True)["spicules"]
    assert out["reference"] == "ratings:spiculation+lobulation" and "reference_issue" not in out["measure"]
    assert out["measure"]["by_category"] == {"smooth": {"lesions": 10, "like_a_reader": 10},
                                             "spiculated": {"lesions": 10, "like_a_reader": 10}}
    assert out["qualifies"]
    # one nodule from the pilot release, or a selection that does not say: the issue holds
    rows[0]["pilot"] = True
    assert not lcb.attribute_agreement(rows, held_out=True)["spicules"]["qualifies"]
    del rows[0]["pilot"]
    assert "reference_issue" in lcb.attribute_agreement(rows, held_out=True)["spicules"]["measure"]
    # the reading that always says smooth: right on the smooth ones, wrong on every spiculated one
    for r in rows:
        r["pilot"] = False
        r["prompt"]["image"] = smooth
    constant = lcb.attribute_agreement(rows, held_out=True)["spicules"]
    assert constant["measure"]["by_category"]["spiculated"]["like_a_reader"] == 0 and not constant["qualifies"]


def test_retrieval_by_diagnosis_counts_ties_against_the_target():
    items = [{"id": "a", "label": "primary", "image": image(contour="spiculated", volume=2000)},
             {"id": "b", "label": "primary", "image": image(contour="spiculated", volume=2100)},
             {"id": "c", "label": "benign", "image": image(contour="smooth", volume=300)},
             {"id": "d", "label": "benign", "image": image(contour="smooth", volume=320)}]
    # nothing counts: every lesion is as similar as any other, and a tie goes against the target
    none = lcb.retrieval_by_label(items, ())
    assert none["n"] == 4 and none["recall_at_1"] == 0.0 and none["chance_at_1"] == pytest.approx(1 / 3, abs=1e-4)
    counted = lcb.retrieval_by_label(items, {"contour", "volume"})
    assert counted["recall_at_1"] == 1.0 and counted["mrr"] == 1.0
    runs = lcb.retrieval_ablation(items)
    assert runs["counted_today"]["attributes"] == [] and runs["counted_today"]["recall_at_1"] == 0.0
    assert runs["only:contour"]["recall_at_1"] == 1.0 and "only:relative" in runs
    assert lcb.retrieval_by_label(items[:1], {"contour"}) == {"n": 0}


def test_the_same_lesion_scanned_again():
    pairs = [{"id": f"p{i}", "a": image(volume=v, sphericity=s), "b": image(volume=v * 1.05, sphericity=s + 0.01)}
             for i, (v, s) in enumerate([(500, 0.4), (2000, 0.6), (8000, 0.8)])]
    pairs[2]["b"]["margins"]["sharpness"] = "blurred"
    out = lcb.reidentification(pairs, {"volume", "shape"})
    assert out["n"] == 3 and out["recall_at_1"] == 1.0 and out["triplets"]["n"] == 6
    assert out["triplets"]["accuracy"] == 1.0
    assert lcb.reidentification(pairs, ())["recall_at_1"] == 0.0           # nothing counts: all ties
    rep = lcb.repeatability(pairs, ["volume", "sharpness", "involvement"])
    assert rep["sharpness"]["same"] == 2 and rep["involvement"]["share"] == 1.0
    assert rep["volume"]["repeatability_coefficient"] == pytest.approx(2.77 * rep["volume"]["within_subject_sd"],
                                                                      abs=1e-3)
    assert rep["volume"]["within_subject_cv"] == pytest.approx(0.0345, abs=1e-3)


def test_the_tcia_diagnoses_and_a_missing_column_fail_loudly(tmp_path):
    good = tmp_path / "diagnoses.csv"
    good.write_text("TCIA Patient ID,Diagnosis at the Patient Level 0=Unknown 1=benign,Diagnosis Method\n"
                    "LIDC-IDRI-0068,3,2\nLIDC-IDRI-0071,1,1\nLIDC-IDRI-0072,0,0\nLIDC-IDRI-0088,2.0,4\n")
    assert lcb.read_diagnoses(good) == {"LIDC-IDRI-0068": "metastatic", "LIDC-IDRI-0071": "benign",
                                        "LIDC-IDRI-0088": "primary_lung_cancer"}
    bad = tmp_path / "bad.csv"
    bad.write_text("Patient,Diagnosis\nLIDC-IDRI-0068,3\n")
    with pytest.raises(ValueError, match="headers are"):
        lcb.read_diagnoses(bad)
    with pytest.raises(ValueError, match="found 2"):
        lcb.find_column(["Patient ID", "Old patient ID"], "patient id")


def test_the_script_writes_the_report(tmp_path):
    spec = importlib.util.spec_from_file_location("run_lcb", ROOT / "scripts/run_lesion_comparison_bench.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = [_nodule(i, image(), [image()] * 4, [rating()] * 4, patient=f"LIDC-IDRI-{i:04d}") for i in range(4)]
    lidc = tmp_path / "lidc.json"
    lidc.write_text(json.dumps(rows))
    diag = tmp_path / "d.csv"
    diag.write_text("TCIA Patient ID,Diagnosis at the Patient Level\n" +
                    "".join(f"LIDC-IDRI-{i:04d},{1 + i % 2}\n" for i in range(4)))
    rider = tmp_path / "rider.json"
    rider.write_text(json.dumps([{"id": "r1", "a": image(), "b": image()}, {"id": "r2", "a": image(volume=50),
                                                                           "b": image(volume=55)}]))
    out, md = tmp_path / "report.json", tmp_path / "report.md"
    assert script.main(["--lidc", str(lidc), "--group", "verifica", "--diagnoses", str(diag), "--rider", str(rider),
                        "--out", str(out), "--markdown", str(md)]) == 0
    report = json.loads(out.read_text())
    assert report["agreement"]["composition"]["measure"]["held_out"] is True
    assert report["agreement"]["composition"]["measure"]["source"].endswith("lidc.json")
    assert report["retrieval_by_diagnosis"]["lesions"] == 4 and report["same_lesion_again"]["pairs"] == 2
    text = md.read_text()
    assert "fifth reader" in text and "Retrieval by diagnosis" in text and "scanned again" in text
