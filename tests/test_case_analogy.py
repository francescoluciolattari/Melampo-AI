"""The confirmed cases in the database and the comparison with them (28 November 2026): ``memory.case_base``,
``memory.case_anonymisation``, ``reasoning.case_analogy``, the mask of the confirmed cases, and the diagnoses of the
similar cases in the lateral part of the intuition engine."""

import hashlib
import importlib.util
import json
import re
import uuid
from pathlib import Path

import pytest

from melampo.clinical import case_graph as cg
from melampo.data.case_review import CaseFolder
from melampo.data.review_feedback import part_of
from melampo.memory.case_base import PHYSICIAN, CaseBase, pseudonymise, stored_key
from melampo.memory.profile_library import ProfileLibrary
from melampo.reasoning import case_analogy as ca
from melampo.reasoning.case_diagnosis import diagnose

ROOT = Path(__file__).resolve().parents[1]
SECRET = "a-secret-of-the-controller"
SOURCE = [{"source": "review", "id": "PMC1"}]
A = cg.AFFIRMED
LUNG_LESION = {
    "status": "agree", "provider": "voxtell", "frame_of_reference": "1.2.840.113619.2.55.3.1234",
    "measures": {"volume_mm3": 2100.0, "sphericity": 0.62, "elongation": 0.8, "flatness": 0.7,
                 "longest_axial_diameter_mm": 18.4, "centroid_mm": [10.0, -40.0, 120.0],
                 "bbox_mm": [[0, 0, 0], [1, 1, 1]]},
    "density": {"units": "HU", "composition": "solid", "relative": "hyper", "flags": [],
                "bands": {"ground_glass": 0.05, "soft_tissue": 0.9, "fluid": 0.05}},
    "margins": {"contour": "spiculated", "sharpness": "sharp", "transition_mm": 1.1},
    "involvement": [{"structure": "lung_upper_lobe_right", "relation": "inside", "lesion_share": 0.97}],
    "position": {"host": "lung_upper_lobe_right", "zone": "peripheral", "touches_surface": True,
                 "gap_to_surface_mm": 0.0},
}
NODULE = ("f1", "nodulo spiculato", "HP:0033619", "lung_upper_lobe_right", A, LUNG_LESION)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    pytest.importorskip("redislite")
    from redislite.falkordb_client import FalkorDB

    return FalkorDB(str(tmp_path_factory.mktemp("db") / "cases.db"))


@pytest.fixture
def base(server):
    return CaseBase(server.select_graph(f"cases_{uuid.uuid4().hex[:8]}"), secret=SECRET, where="test")


def _id_in(part: str, start: int = 0) -> str:
    """A case id whose stored key falls in ``part`` (the part is fixed by the key)."""
    i = start
    while part_of(stored_key(f"case-{i}", SECRET)) != part:
        i += 1
    return f"case-{i}"


def _ids_in(part: str, n: int) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        cid = _id_in(part, i)
        out.append(cid)
        i = int(cid.split("-")[1]) + 1
    return out


def graph_of(case_id, findings=(), labs=(), drugs=(), present=()):
    graph = cg.CaseGraph(case_id)
    graph.documents.append(cg.Document("doc-rossi-1", "imaging_report", "TC torace (sig. Rossi)", date="2026-03-02"))
    for fid, words, code, site, polarity, image in findings:
        details = {"name": words.split(" (")[0]}
        if image is not None:
            details["image"] = json.loads(json.dumps(image))
        graph.findings.append(cg.Finding(fid, "doc-rossi-1", words, cg.Provenance("doc-rossi-1", words, 10, 10 + len(words)),
                                         site=site, polarity=polarity, certainty="certain", date="2026-03-02",
                                         concept=cg.Concept("HPO", code, words) if code else None, details=details))
    for mid, analyte, code, direction in labs:
        graph.measurements.append(cg.Measurement(mid, "doc-rossi-1", analyte, 12.0, cg.Provenance("doc-rossi-1", analyte),
                                                 interpretation=direction, code=cg.Concept("LOINC", code, analyte),
                                                 date="2026-03-10"))
    for mid, name in drugs:
        graph.medications.append(cg.Medication(mid, name, cg.Provenance("note", name), name=name, start="2025-12-01"))
    for did, words in present:
        graph.diseases.append(cg.Disease(did, cg.PRESENT_DISEASES, words, cg.NAMED_IN_DOCUMENTS))
    return graph


# -- what the image side gives the case ---------------------------------------------------------------------------
def test_the_density_and_position_reach_the_case_from_the_image_side():
    import numpy as np

    from melampo.imaging.density import DensityProfile
    from melampo.imaging.findings import ImageSide
    from melampo.reading.case_sides import _image_dict

    side = ImageSide("agree", density=DensityProfile("HU", 10, np.float64(40.0), 3.0, {"p50": 41.0}, 2.0,
                                                     bands={"soft_tissue": np.float32(1.0)}, composition="solid"),
                     position={"host": "liver", "zone": "central", "touches_surface": False},
                     doubts=("several_regions",))
    out = _image_dict(side)
    assert out["density"]["composition"] == "solid" and "margins" not in out and out["doubts"] == ["several_regions"]
    assert out["position"]["host"] == "liver"
    json.dumps(out)                                     # plain data: numbers from numpy are floats


# -- the pseudonymisation ------------------------------------------------------------------------------------------
def test_the_stored_case_is_pseudonymised_and_keeps_the_lesion():
    graph = graph_of("case-x", findings=[("doc-rossi-1#c1", "nodulo spiculato visto il 02/03/2026 (Rossi)", "HP:0033619",
                                          "lung_upper_lobe_right", A, LUNG_LESION)],
                     labs=[("m1", "CEA", "2039-6", "above")], drugs=[("d1", "warfarin")])
    graph.imprints.append(cg.Imprint("img1", "doc-rossi-1", digest="ab12"))
    graph.diseases.append(cg.Disease("cand:1", cg.CANDIDATE_DISEASES, "proposed", cg.DIAGNOSTIC_PATH,
                                     citations=[{"proposed_by": "x"}]))
    stored, kinds = pseudonymise(graph, secret=SECRET, names=["Mario Rossi"])
    # the key: an HMAC with the controller's secret, not a hash anyone can compute from the case id
    assert stored.case_id == stored_key("case-x", SECRET) != stored_key("case-x", "another secret")
    assert hashlib.sha256(b"melampo-case|case-x").hexdigest()[:16] not in stored.case_id
    f = stored.findings[0]
    assert f.finding_id == "f1" and f.document == "d1" and stored.documents[0].document_id == "d1"
    assert "Rossi" not in f.words and "[NOME]" in f.words and "Rossi" not in stored.documents[0].title
    assert "02/03/2026" not in f.words and f.provenance.start is None
    # every date moved by the same days: the intervals stay
    assert f.date != "2026-03-02" and stored.measurements[0].date != "2026-03-10"
    import datetime as dt
    gap = dt.date.fromisoformat(stored.measurements[0].date) - dt.date.fromisoformat(f.date)
    assert gap.days == 8
    image = f.details["image"]
    assert "frame_of_reference" not in image and "centroid_mm" not in image["measures"]
    assert image["margins"]["contour"] == "spiculated" and image["measures"]["sphericity"] == 0.62
    assert stored.imprints == [] and all(d.branch != cg.CANDIDATE_DISEASES for d in stored.diseases)
    assert kinds["image_digest"] == 1 and kinds["candidate_of_melampo"] == 1 and kinds["name"] >= 2
    assert stored.validate() == []
    text = json.dumps(stored.as_dict())
    assert "1.2.840" not in text and "doc-rossi" not in text and "case-x" not in text


@pytest.mark.parametrize("basis, blinded, reason", [
    ("system_suggestion_accepted", None, "confirmation_not_independent_of_system_output"),
    ("unspecified", None, "confirmation_source_not_recorded"),
    ("independent_review", None, "reviewer_saw_the_suggestion_before_confirming"),
])
def test_only_a_confirmation_independent_of_melampo_enters(base, basis, blinded, reason):
    with pytest.raises(ValueError, match=reason):
        base.add(graph_of("case-y", findings=[NODULE]), [{"words": "adenocarcinoma"}], basis, PHYSICIAN, blinded=blinded)
    assert len(base) == 0
    base.add(graph_of("case-y", findings=[NODULE]), [{"words": "adenocarcinoma"}], "independent_review", PHYSICIAN,
             blinded=True)
    assert len(base) == 1


def test_the_base_is_in_the_database_replaces_a_case_written_again_and_removes_it(base):
    one, two = _ids_in("train", 2)
    base.add(graph_of(one, findings=[NODULE]), [{"words": "first"}], "histopathology")
    base.add(graph_of(one, findings=[NODULE]), [{"words": "second"}], "histopathology")
    base.add(graph_of(two, findings=[NODULE]), [{"words": "other"}], "clinical_outcome")
    got = base.graph.query("MATCH (c:Case)-[:CONFIRMED_AS]->(d:ConfirmedDiagnosis) RETURN d.words ORDER BY d.words")
    assert [r[0] for r in got.result_set] == ["other", "second"]
    records = {r.diagnoses[0]["words"]: r for r in base.records()}
    assert set(records) == {"second", "other"}
    assert records["second"].graph.findings[0].details["image"]["margins"]["contour"] == "spiculated"
    base.remove(base.key_of(one))
    assert [r.diagnoses[0]["words"] for r in base.records()] == ["other"]
    assert list(base.retrievable(besides=base.key_of(two))) == []


def test_a_case_of_the_measure_part_is_kept_and_never_retrieved(base):
    base.add(graph_of(_id_in("measure"), findings=[NODULE]), [{"words": "x"}], "histopathology")
    assert len(base) == 1 and list(base.retrievable()) == []
    assert ca.similar(graph_of("new", findings=[NODULE]), base)["status"] == "empty_case_base"


def test_the_case_base_comes_from_its_variable(tmp_path, monkeypatch):
    pytest.importorskip("redislite")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MELAMPO_CASE_BASE", raising=False)
    assert CaseBase.from_env() is None
    monkeypatch.setenv("MELAMPO_CASE_BASE", str(tmp_path / "b.db"))
    assert CaseBase.from_env().where == f"falkordblite:{tmp_path / 'b.db'}"
    monkeypatch.setenv("MELAMPO_CASE_BASE", str(tmp_path / "b.jsonl"))
    with pytest.raises(ValueError, match="falkordb"):
        CaseBase.from_env()
    # a server over the network without TLS is refused: the cases are health data
    monkeypatch.setenv("MELAMPO_CASE_BASE", "falkordb")
    monkeypatch.setenv("MELAMPO_FALKORDB_SERVICE", "db.example.org:6379")
    with pytest.raises(ValueError, match="TLS"):
        CaseBase.from_env()


# -- MAC/FAC --------------------------------------------------------------------------------------------------------
def _fill(base):
    lung, liver, fever = _ids_in("train", 3)
    base.add(graph_of(lung, findings=[NODULE, ("f2", "tosse", "HP:0012735", "", A, None)],
                      labs=[("m1", "CEA", "2039-6", "above")]),
             [{"concept": "MONDO:0005061", "words": "adenocarcinoma polmonare"}], "histopathology")
    liver_lesion = json.loads(json.dumps(LUNG_LESION))
    liver_lesion.update(density={"units": "HU", "composition": "", "relative": "hypo", "flags": ["contains_fat"],
                                 "bands": {"fat": 0.6, "fluid": 0.4}}, margins={"contour": "smooth"},
                        involvement=[{"structure": "liver", "relation": "inside"}],
                        position={"host": "liver", "zone": "central"})
    base.add(graph_of(liver, findings=[("f1", "lesione epatica", "HP:0031015", "liver", A, liver_lesion)]),
             [{"words": "angiomiolipoma"}], "histopathology")
    base.add(graph_of(fever, findings=[("f1", "febbre", "HP:0001945", "", A, None)]),
             [{"words": "influenza"}], "clinical_outcome")
    return base


def test_mac_fac_chooses_the_case_with_the_same_lesion_and_says_what_to_look_for(base):
    _fill(base)
    lesion = json.loads(json.dumps(LUNG_LESION))
    lesion["measures"]["volume_mm3"] = 1400.0
    lesion["position"]["host"] = lesion["involvement"][0]["structure"] = "lung_upper_lobe_left"
    new = graph_of("new", findings=[("n1", "nodulo", "HP:0033619", "lung_upper_lobe_left", A, lesion)])
    out = ca.similar(new, base)
    assert out["status"] == "ran" and out["base"]["retrievable"] == 3
    (chosen,) = out["chosen"]
    assert chosen["diagnoses"][0]["words"] == "adenocarcinoma polmonare"
    (pair,) = [m for m in chosen["mapping"] if m["kind"] == "finding"]
    assert pair["new"] == "n1"                           # the fact of the new case, by its id in the case
    # the other side of the same lobe is a compatible site; the site itself is not the same. The lesion reads alike,
    # but no attribute of a lesion is measured against experts yet: they are recorded, not counted
    assert "site" not in pair["alike"] and pair["alike"] == [] and pair["score"] == 1.0
    recorded = set(pair["recorded"]["alike"])
    assert {"composition=solid", "zone=peripheral"} <= recorded
    assert not any(x.startswith(("contour", "sharpness", "spicules")) for x in recorded)   # not read on the image
    assert "volume=0.67" in recorded and "density_bands=1.00" in recorded
    assert out["rule"]["lesion_attributes_counted"] == []
    looked = {(x["kind"], x.get("analyte") or x.get("words")) for x in chosen["to_look_for"]}
    assert looked == {("measurement", "CEA"), ("finding", "tosse")}
    assert 0 < chosen["similarity"] < 1
    # an attribute that qualified would count, in FAC and in the content vector of MAC
    counted = ca.similar(new, base, counted={"composition", "volume"})
    (pair,) = [m for m in counted["chosen"][0]["mapping"] if m["kind"] == "finding"]
    assert set(pair["alike"]) == {"composition=solid", "volume=0.67"}
    assert pair["score"] == pytest.approx(2.67, abs=0.01)
    assert "zone=peripheral" in pair["recorded"]["alike"]


def test_an_attribute_counts_only_with_a_qualifying_measure(tmp_path):
    from melampo.imaging import attribute_measures as am

    registry = am.load()
    rule = registry["rule"]
    assert (rule["experts_at_least"], rule["held_out"], rule["like_a_reader_at_least"]) == (2, True, 0.9)
    four = {"experts": 4, "lesions": 38, "like_a_reader": 35, "held_out": True,
            "concordant": {"lesions": 150, "like_a_reader": 150}}
    assert am.qualifies(four, rule)
    # (8 December 2026) on the lesions where every expert agrees, the errors' upper 95% bound must be below 2%
    assert not am.qualifies({**four, "concordant": {"lesions": 100, "like_a_reader": 100}}, rule)    # 3.0%
    assert am.qualifies({**four, "concordant": {"lesions": 300, "like_a_reader": 299}}, rule)        # 1.6%
    assert not am.qualifies({**four, "concordant": {"lesions": 200, "like_a_reader": 198}}, rule)    # 3.1%
    assert not am.qualifies({k: v for k, v in four.items() if k != "concordant"}, rule)
    assert not am.qualifies({**four, "like_a_reader": 34}, rule)           # 89%
    assert not am.qualifies({**four, "held_out": False}, rule)             # the group the rule was chosen on
    assert not am.qualifies({**four, "experts": 1}, rule)                  # one contour: no readers' variability
    assert not am.qualifies({**four, "reference_issue": "inconsistent scales"}, rule)
    # a category: the share within each category the readers give (29 November 2026), at least two of them
    category = {**four, "categorical": True}
    assert not am.qualifies(category, rule)
    assert not am.qualifies({**category, "by_category": {"smooth": {"lesions": 38, "like_a_reader": 35}}}, rule)
    assert am.qualifies({**category, "by_category": {"smooth": {"lesions": 28, "like_a_reader": 27},
                                                     "spiculated": {"lesions": 10, "like_a_reader": 9}}}, rule)
    assert not am.qualifies({**category, "by_category": {"smooth": {"lesions": 28, "like_a_reader": 28},
                                                         "spiculated": {"lesions": 10, "like_a_reader": 7}}}, rule)
    assert not am.qualifies({"experts": 1, "lesions": 30, "agree": 29, "held_out": True}, rule)
    # today: the measures made (MSD against one contour, the diameter on the LIDC 'misura' group) qualify nothing
    assert am.counted() == frozenset()
    status = am.status()
    assert status["volume"]["measures"] == 1 and not status["volume"]["counts"]
    # margins are not read on the image (8 December 2026): not in the registry, with the reason
    assert {"spicules", "contour", "outline", "sharpness"} == set(registry["not_read_on_the_image"]["attributes"])
    assert all(s["to_qualify"] for s in status.values())
    # every attribute the comparison reads is in the registry (one that is not would never count, silently)
    names = {attr for _, attr in ca._CATEGORIES} | {"involvement", "density_bands", "shape", "volume"}
    density = (ROOT / "src/melampo/imaging/density.py").read_text()
    names |= {f"flag:{x}" for x in re.findall(r'flags\.append\("(\w+)"\)', density)}
    assert names == set(status)
    path = tmp_path / "r.json"
    registry["attributes"]["host"]["measures"].append({**four, "source": "a test"})
    path.write_text(json.dumps(registry))
    assert am.counted(path) == frozenset()                                  # no repeatability measure yet
    registry["attributes"]["host"]["measures"].append({"kind": "repeatability", "pairs": 30, "share": 0.97})
    both = tmp_path / "r2.json"
    both.write_text(json.dumps(registry))
    assert am.counted(both) == frozenset({"host"})


def test_what_the_new_case_denies_is_a_difference_not_a_thing_to_look_for(base):
    _fill(base)
    new = graph_of("new", findings=[NODULE, ("n2", "tosse", "HP:0012735", "", cg.NEGATED, None)],
                   labs=[("n3", "CEA", "2039-6", "within")])
    (chosen,) = ca.similar(new, base)["chosen"]
    assert chosen["to_look_for"] == []
    differ = {d["kind"]: d["differ"] for d in chosen["differences"]}
    assert differ == {"finding": "affirmed in the confirmed case, negated in the new one",
                      "measurement": "above in the confirmed case, within in the new one"}


def test_a_concept_below_corresponds_and_the_selector_keeps_those_within_ten_percent():
    pairs = {("HP:child", "HP:parent")}
    t = {"findings": [{"id": "f1", "concept": "HP:child", "site": "", "polarity": A}]}
    b = {"findings": [{"id": "f1", "concept": "HP:parent", "site": "", "polarity": A}]}
    assert ca.compare(t, b)["mapping"] == []
    assert ca.compare(t, b, below=lambda c, p: (c, p) in pairs)["similarity"] == 1.0
    assert [x for x, _ in ca._within([(1.0, "a"), (0.91, "b"), (0.89, "c"), (0.0, "d")])] == [1.0, 0.91]


def _m(mid, words, code, typicality="common"):
    return cg.Manifestation(mid, words, cg.Concept("HPO", code, words), typicality=typicality, citations=SOURCE,
                            evidence="established")


def test_the_diagnosis_of_a_similar_case_is_a_hypothesis_weighed_through_the_guard(tmp_path, base):
    thyroid = cg.Disease("MONDO:2", "hypothesized_diseases", "hyperthyroidism", "profile",
                         concept=cg.Concept("MONDO", "MONDO:2"),
                         manifestations=[_m("x", "tremor", "HP:X", "hallmark"), _m("y", "weight loss", "HP:Y")])
    other = cg.Disease("MONDO:9", "hypothesized_diseases", "unrelated", "profile", concept=cg.Concept("MONDO", "MONDO:9"),
                       manifestations=[_m("q", "rash", "HP:Q", "hallmark")])
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": [thyroid.as_dict(), other.as_dict()]}))
    library = ProfileLibrary.load(path)
    facts = [("f1", "tremore", "HP:X", "", A, None), ("f2", "calo ponderale", "HP:Y", "", A, None)]
    base.add(graph_of(_id_in("train"), findings=facts),
             [{"concept": "MONDO:2", "words": "ipertiroidismo"}, {"concept": "MONDO:9", "words": "unrelated"},
              {"words": "malattia senza profilo"}], "histopathology")
    out = diagnose(graph_of("new", findings=facts), library, case_base=base)
    analogy = out["lateral"]["analogy"]
    weighed = {d["words"]: d["weighed"] for d in analogy["chosen"][0]["diagnoses"]}
    # since 17 December 2026 hyperthyroidism is already a hypothesis of the case (from the library) and the first
    # of the ranking: the similar case supports it, and the lateral part has nothing to add beside it
    assert weighed == {"ipertiroidismo": "already_in_the_case", "unrelated": "accounts_for_no_observation",
                       "malattia senza profilo": "no_profile"}
    support = out["lateral"]["supported_by_similar_cases"]["MONDO:2"]
    assert support[0]["basis"] == "histopathology" and out["ranking"][0]["words"] == "hyperthyroidism"
    alone = diagnose(graph_of("new", findings=facts), library)
    assert alone["lateral"]["analogy"]["status"] == "no_case_base_configured"
    assert alone["lateral"]["supported_by_similar_cases"] == {}


# -- the mask of the confirmed cases -----------------------------------------------------------------------------
def _mask():
    spec = importlib.util.spec_from_file_location("review_mask_script", ROOT / "scripts/review_mask.py")
    mask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mask)
    return mask


def _case_folder(tmp_path, cid):
    folder = CaseFolder.create(cid, {"patient_name": "Mario", "patient_surname": "Rossi"}, root=tmp_path / "cases")
    folder.save_graph(graph_of(cid, findings=[("x#1", "nodulo (sig. Rossi)", "HP:0033619", "lung_upper_lobe_right", A,
                                               LUNG_LESION)]).as_dict())
    return folder


def test_the_mask_proposes_a_second_person_confirms_and_the_case_goes_pseudonymised_into_the_database(tmp_path, base):
    mask = _mask()
    folder = _case_folder(tmp_path, _id_in("train"))
    assert "Che cosa la conferma" in mask.case_page(folder)
    with pytest.raises(ValueError, match="not_independent"):
        folder.propose_diagnosis([{"words": "adenocarcinoma"}], "system_suggestion_accepted", "dott. Verdi")
    folder.propose_diagnosis([{"words": "adenocarcinoma polmonare", "concept": "MONDO:0005061"}], "histopathology",
                             "dott. Verdi")
    with pytest.raises(ValueError, match="second person"):
        folder.archive_diagnosis(base)
    with pytest.raises(ValueError, match="another person"):
        folder.confirm_diagnosis("Dott. Verdi")
    folder.confirm_diagnosis("dott.ssa Bianchi")
    assert "Metti il caso" in mask.case_page(folder)
    with pytest.raises(ValueError, match="not configured"):
        folder.archive_diagnosis(None)
    done = folder.archive_diagnosis(base)
    assert done["case"] == base.key_of(folder.id) and len(base) == 1
    (record,) = base.records()
    assert record.diagnoses == [{"concept": "MONDO:0005061", "words": "adenocarcinoma polmonare"}]
    assert len(record.by) == 2 and all(k.startswith("p-") for k in record.by)       # pseudonymous persons
    assert "Rossi" not in json.dumps(record.graph.as_dict())
    page = mask.case_page(folder)
    assert "Nell'archivio dei casi confermati" in page and done["case"] in page
    with pytest.raises(ValueError, match="remove it from there first"):
        folder.propose_diagnosis([{"words": "altro"}], "histopathology", "dott. Verdi")
    folder.unarchive_diagnosis(base)
    assert len(base) == 0 and "Metti il caso" in mask.case_page(folder)


def test_the_script_adds_lists_compares_removes_and_exports(tmp_path, base, capsys, monkeypatch):
    spec = importlib.util.spec_from_file_location("case_base_script", ROOT / "scripts/case_base.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "_base", lambda: base)
    folder = _case_folder(tmp_path, _id_in("train"))
    cases = ["--cases", str(tmp_path / "cases")]
    assert script.main(["add", "--case", folder.id, *cases]) == 1          # not confirmed yet
    assert "second person" in capsys.readouterr().out
    folder.propose_diagnosis([{"words": "adenocarcinoma"}], "histopathology", "a")
    folder.confirm_diagnosis("b")
    assert script.main(["add", "--case", folder.id, *cases]) == 0
    key = json.loads(capsys.readouterr().out)["case"]
    published = tmp_path / "published.json"
    published.write_text(json.dumps(graph_of("pmc", findings=[NODULE]).as_dict()))
    assert script.main(["add", "--graph", str(published), "--origin", "published_case:PMID:1", "--diagnosis",
                        "carcinoide", "--basis", "histopathology"]) == 0
    capsys.readouterr()
    assert script.main(["list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["cases"] == 2 and listed["by_origin"] == {"physician": 1, "published_case": 1}
    new = tmp_path / "new.json"
    new.write_text(json.dumps(graph_of("other", findings=[NODULE]).as_dict()))
    assert script.main(["similar", "--graph", str(new)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] in ("ran", "empty_case_base")
    assert script.main(["export", "--out", str(tmp_path / "out.json")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["released"] == 0 and report["withheld"] == 2        # two cases: fewer than 12 in any class
    assert script.main(["remove", "--key", key]) == 0
    capsys.readouterr()
    assert len(base) == 1


# -- the anonymisation for whoever is not the controller -----------------------------------------------------------
def test_the_anonymised_export_keeps_only_classes_of_twelve_without_keys_words_dates_or_numbers(base):
    from melampo.memory.case_anonymisation import K, anonymise

    lesion = json.loads(json.dumps(LUNG_LESION))
    for cid in _ids_in("train", K):
        base.add(graph_of(cid, findings=[("f1", "nodulo spiculato del sig. Rossi il 02/03/2026", "HP:0033619",
                                          "lung_upper_lobe_right", A, lesion)],
                          labs=[("m1", "CEA", "2039-6", "above")]),
                 [{"concept": "MONDO:0005061", "words": "adenocarcinoma"}], "histopathology", names=["Rossi"])
    base.add(graph_of("rare-1", findings=[NODULE]), [{"concept": "MONDO:9999999", "words": "rara"}], "histopathology")
    out = anonymise(base.records())
    report = out["report"]
    assert report["cases"] == K + 1 and report["released"] == K and report["withheld"] == 1
    assert report["criteria"]["no_record_isolation"]["passed"] and report["criteria"]["no_inference"]["diseases_withheld"] == 1
    text = json.dumps(out["records"])
    for absent in ("c-", "Rossi", "NOME", "2026", "12.0", "1.2.840", "MONDO:9999999", "spiculato del"):
        assert absent not in text, absent
    record = out["records"][0]
    assert record["diagnoses"] == ["MONDO:0005061"] and record["measurements"] == [
        {"analyte": "LOINC:2039-6", "interpretation": "above"}]
    lesion_out = record["findings"][0]["lesion"]
    assert "contour" not in lesion_out and lesion_out["longest_axial_mm_class"] == 15
    assert lesion_out["log10_volume_mm3"] == 3.5 and lesion_out["sphericity"] == 0.6
    assert record["findings"][0]["site"] == "lung_upper_lobe"
