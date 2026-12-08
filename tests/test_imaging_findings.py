"""Image findings: measures from a mask, the checks against the organ and the text, the graph, the follow-up
(16 October 2026). Synthetic volumes only: the segmenters are given masks."""

import math

import numpy as np
import pytest

from melampo.imaging import findings as fd
from melampo.imaging.lesion_measures import lps_to_ras_affine, measure_region
from melampo.imaging.longitudinal import Region, link_exams, load_follows, superposition
from melampo.imaging.segmenters import MaskSegmenter

AFFINE = np.array([[0.8, 0, 0, -100.0], [0, 0.8, 0, -120.0], [0, 0, 2.5, 50.0], [0, 0, 0, 1.0]])  # col,row,slice
SHAPE = (40, 128, 128)


def ball(center_mm, radius_mm, affine=AFFINE, shape=SHAPE):
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    pts = np.stack([x, y, z, np.ones_like(x)], -1) @ affine.T
    return ((pts[..., 0] - center_mm[0]) ** 2 + (pts[..., 1] - center_mm[1]) ** 2
            + (pts[..., 2] - center_mm[2]) ** 2) <= radius_mm ** 2


LIVER = ball((-50, -70, 100), 40)


def test_measures_of_a_sphere_on_an_anisotropic_grid():
    m = measure_region(ball((-50, -70, 100), 10), AFFINE)
    assert abs(m.volume_mm3 - 4 / 3 * math.pi * 1000) / (4 / 3 * math.pi * 1000) < 0.06
    assert abs(m.longest_axial_diameter_mm - 20) < 2.5 and abs(m.surface_mm2 - 4 * math.pi * 100) / 1257 < 0.12
    assert 0.85 < m.sphericity <= 1.05 and abs(m.principal_axes_mm[0] - 20) < 2.5
    assert np.allclose(m.centroid_mm, (-50, -70, 100), atol=1.0)


def test_ras_affine_flips_x_and_y():
    assert np.allclose(lps_to_ras_affine(AFFINE)[:2, 3], [100.0, 120.0])


def text(size="1,8 cm", structure="liver", start=10):
    clause = f"Lesione ipodensa di {size} nel fegato."
    return fd.TextSide("rep1", clause, "fegato", start, start + 6, structure, (), {"character": ["density:low"]},
                       fd.sizes_in_text(clause))


def seg(mask):
    return MaskSegmenter({"p": mask}).segment(None, AFFINE, ["p"])[0]


def test_sizes_written_in_the_text():
    got = fd.sizes_in_text("nodulo di 8 mm e formazione di 2,1 x 1,5 cm")
    assert [s["largest_mm"] for s in got] == [8.0, 21.0] and got[1]["mm"] == [21.0, 15.0]


def test_a_lesion_inside_the_named_organ_agrees_and_its_size_matches_the_text():
    image = fd.image_evidence(seg(ball((-50, -70, 100), 9)), AFFINE, organ_mask=LIVER,
                              text_size_mm=text().largest_size_mm)
    assert image.status == fd.AGREE and image.size_check == "consistent" and image.in_organ_share > 0.99


def test_outside_the_organ_disagrees_and_the_image_part_is_set_aside():
    image = fd.image_evidence(seg(ball((-10, -30, 100), 6)), AFFINE, organ_mask=LIVER, text_size_mm=18.0)
    assert image.status == fd.DISAGREE
    f = fd.build_finding("pt1", "st1", "2026-01-10", "CT", text(), image)
    row = f.as_row()
    assert "volume_mm3" not in row and "shape" not in f.vectors and row["image_status"] == "disagree"


@pytest.mark.parametrize("mask,status", [
    (np.zeros(SHAPE, bool), fd.NOT_FOUND),
    (ball((-60, -70, 100), 6) | ball((-30, -70, 100), 6), fd.AMBIGUOUS),
])
def test_nothing_found_or_two_regions(mask, status):
    assert fd.image_evidence(seg(mask), AFFINE, organ_mask=LIVER).status == status


def test_no_image_is_explicit_never_zeros():
    f = fd.build_finding("pt1", "st1", "2026-01-10", "CT", text(), fd.image_evidence(None, AFFINE))
    assert f.image.status == fd.NO_IMAGE and "volume_mm3" not in f.as_row() and f.vectors == {}


def _exam(study, date, radius, center=(-50, -70, 100), frame="1.2.3"):
    image = fd.image_evidence(seg(ball(center, radius)), AFFINE, organ_mask=LIVER, text_size_mm=2 * radius,
                              frame_of_reference=frame)
    t = text(size=f"{2 * radius} mm")
    t.report_id = study
    return fd.build_finding("pt1", study, date, "CT", t, image)


def test_the_same_lesion_is_followed_and_its_growth_measured():
    a, b = _exam("st1", "2026-01-10", 8), _exam("st2", "2026-04-10", 10)
    follows = link_exams([a], [b], comparable_acquisitions=True)
    assert len(follows) == 1 and follows[0].earlier == a.id and follows[0].later == b.id
    f = follows[0]
    assert f.days == 90 and 20 < f.diameter_change_pct < 30 and 1.7 < f.volume_ratio < 2.3
    assert 70 < f.doubling_time_days < 130 and not f.ambiguous


def test_a_different_structure_or_a_negated_finding_is_never_followed():
    a, b = _exam("st1", "2026-01-10", 8), _exam("st2", "2026-04-10", 8)
    b.text.structure = "spleen"
    assert link_exams([a], [b]) == []
    b.text.structure = "liver"
    b.text.qualifiers = {"polarity": "negated"}
    assert link_exams([a], [b]) == []


def test_two_equally_good_candidates_are_flagged():
    a1 = _exam("st1", "2026-01-10", 6, center=(-60, -70, 100), frame="")
    a2 = _exam("st1b", "2026-01-10", 6, center=(-40, -70, 100), frame="")
    b = _exam("st2", "2026-04-10", 6, center=(-50, -70, 100), frame="")
    follows = link_exams([a1, a2], [b])
    assert len(follows) == 1 and follows[0].ambiguous


def _region(center, radius, frame="1.2.3", organ=None):
    return Region(ball(center, radius), AFFINE, organ, frame)


def test_the_same_lesion_lies_inside_the_other_within_the_error_of_the_exams():
    # 7 December 2026: superposition, not a distance between centres
    grew = superposition(_region((-50, -70, 100), 6), _region((-50, -70, 100), 9))
    assert grew["superposed"] and grew["change"] == "grew" and grew["how"] == "same_frame"
    assert grew["earlier_in_later"] == 1.0 and grew["later_in_earlier"] < 1.0
    assert superposition(_region((-50, -70, 100), 9), _region((-50, -70, 100), 6))["change"] == "shrank"
    same = superposition(_region((-50, -70, 100), 8), _region((-50, -70, 100), 8))
    assert same["change"] == "same"
    # two lesions side by side, as large as each other: neither lies inside the other
    apart = superposition(_region((-55, -70, 100), 6), _region((-45, -70, 100), 6))
    assert not apart["superposed"] and apart["change"] == "apart"
    # a shift smaller than the error of the exams (half the coarsest spacing of each) is not a difference
    assert superposition(_region((-50, -70, 100), 8), _region((-50.5, -70, 100), 8))["superposed"]
    # different frames: placed by the host organ, which moved with the patient
    organ_a, organ_b = ((-80, -100, 80), (-20, -40, 120)), ((-70, -100, 80), (-10, -40, 120))
    moved = superposition(_region((-50, -70, 100), 6, "f1", organ_a), _region((-40, -70, 100), 8, "f2", organ_b))
    assert moved["how"] == "in_organ" and moved["change"] == "grew"
    assert superposition(_region((-50, -70, 100), 6, "f1"), _region((-40, -70, 100), 8, "f2")) is None


def test_two_lesions_not_lying_one_inside_the_other_are_never_linked():
    a = _exam("st1", "2026-01-10", 6, center=(-55, -70, 100))
    b = _exam("st2", "2026-04-10", 6, center=(-45, -70, 100))
    regions = {a.id: _region((-55, -70, 100), 6), b.id: _region((-45, -70, 100), 6)}
    assert link_exams([a], [b], regions=regions) == []
    regions[b.id] = _region((-55, -70, 100), 8)
    (f,) = link_exams([a], [b], regions=regions)
    assert any(r.startswith("superposed:same_frame:grew") for r in f.reasons)


def test_findings_and_follows_in_falkordb(tmp_path):
    pytest.importorskip("redislite")
    from redislite.falkordb_client import FalkorDB

    graph = FalkorDB(str(tmp_path / "g.db")).select_graph("findings_test")
    a, b = _exam("st1", "2026-01-10", 8), _exam("st2", "2026-04-10", 10)
    assert fd.load_findings(graph, [a, b]) == 2
    assert fd.load_findings(graph, [a, b]) == 2  # idempotent
    assert load_follows(graph, link_exams([a], [b], comparable_acquisitions=True)) == 1
    rows = fd.findings_of(graph, "pt1")
    assert [r["study"] for r in rows] == ["st1", "st2"] and rows[0]["image_status"] == "agree"
    n = graph.query("MATCH (:Finding)-[r:FOLLOWS]->(:Finding) RETURN count(r), r.days").result_set[0]
    assert n == [1, 90]


def test_the_interpreter_makes_findings_only_where_the_clause_describes_something():
    from melampo.imaging.interpreter import interpret_exam

    report = ("TC addome con mdc. Fegato di dimensioni nei limiti. Al VII segmento epatico lesione ipodensa di 18 mm. "
              "Milza nei limiti. Non lesioni focali renali.")
    def site(word, cid, roles=()):
        at = report.index(word)
        return {"mention": word, "start": at, "end": at + len(word), "cid": cid, "roles": list(roles)}
    sites = [site("addome", "abdomen", ["procedure_site"]), site("Fegato", "liver"), site("epatico", "liver"),
             site("Milza", "spleen"), site("renali", "kidney")]
    clause = "Al VII segmento epatico lesione ipodensa di 18 mm"
    lesion = MaskSegmenter({clause: ball((-50, -70, 100), 9)})
    organ = MaskSegmenter({"liver": LIVER})
    got = interpret_exam("pt1", "st1", "2026-01-10", "CT", "rep1", report, sites, volume=np.zeros(SHAPE),
                         affine=AFFINE, frame_of_reference="1.2.3", lesion_segmenter=lesion, organ_segmenter=organ)
    assert [f.text.mention for f in got] == ["epatico"]
    f = got[0]
    assert f.text.clause == clause and f.text.largest_size_mm == 18.0
    assert f.image.status == fd.AGREE and f.image.size_check == "consistent" and "shape" in f.vectors


def test_without_the_segmenter_installed_the_finding_stays_on_the_text():
    from melampo.imaging.interpreter import interpret_exam
    from melampo.imaging.segmenters import VoxTellSegmenter

    report = "Lesione ipodensa di 18 mm nel fegato."
    at = report.index("fegato")
    got = interpret_exam("pt1", "st1", "2026-01-10", "CT", "rep1", report,
                         [{"mention": "fegato", "start": at, "end": at + 6, "cid": "liver"}],
                         volume=np.zeros(SHAPE), affine=AFFINE, lesion_segmenter=VoxTellSegmenter())
    assert got[0].image.status == fd.NO_IMAGE and got[0].image.notes[0].startswith("segmenter_unavailable")


def test_the_parts_of_a_region_are_counted_without_scipy_too():
    two = ball((-60, -70, 100), 6) | ball((-30, -70, 100), 6)
    sizes = fd._components_numpy(two)
    assert len(sizes) == 2 and sizes == fd._components(two)


# --- 16 October 2026, after the Kaggle probes (lung_006: a good overlap measured 137 mm against 27 mm; the fixed
# -400 HU threshold ran along vessels and pleura on all five real tumours) ---

from melampo.imaging import density as dn  # noqa: E402
from melampo.imaging import threshold_check as tc  # noqa: E402

LUNG = ball((-50, -70, 100), 45)
CENTER = (-50, -70, 100)


def ct_with(lesion_hu=40.0, extra=None, background=-850.0, core_hu=None):
    """A synthetic chest CT: aerated lung around a lesion of radius 9 mm (optionally a different core)."""
    rng = np.random.default_rng(0)
    img = np.full(SHAPE, background) + rng.normal(0, 20, SHAPE)
    img[ball(CENTER, 9)] = lesion_hu
    if core_hu is not None:
        img[ball(CENTER, 4)] = core_hu
    if extra is not None:
        img[extra] = 30.0
    return img


def test_a_detached_speck_does_not_enter_the_size_but_is_reported():
    speck = np.zeros(SHAPE, bool)
    speck[20, 120, 120] = True                               # far from the lesion, same slice
    image = fd.image_evidence(seg(ball(CENTER, 9) | speck), AFFINE, organ_mask=LIVER, text_size_mm=18.0)
    assert abs(image.measures.longest_axial_diameter_mm - 18) < 2.5 and image.whole_axial_mm > 60
    assert len(image.fragments) == 1 and image.fragments[0]["distance_mm"] > 40
    assert not image.needs_review and image.other_regions == 0


def test_another_region_is_recorded_but_does_not_send_the_finding_to_a_person():
    image = fd.image_evidence(seg(ball(CENTER, 9) | ball((-50, -40, 100), 5)), AFFINE, organ_mask=LIVER,
                              text_size_mm=18.0)
    assert image.status == fd.AGREE and image.other_regions == 1 and not image.needs_review


def test_a_size_different_from_the_report_goes_to_a_person_and_is_not_used_for_growth():
    """Beyond the limits of agreement between two radiologists (8 December 2026: the default tolerance): an 18 mm
    lesion written 30 mm is within them for that size band, written 45 mm it is manifestly another size."""
    within = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, organ_mask=LIVER, text_size_mm=30.0)
    assert within.size_check == "consistent" and not within.review
    image = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, organ_mask=LIVER, text_size_mm=45.0)
    assert image.status == fd.AGREE and image.size_check == "inconsistent" and fd.SIZE_DIFFERS in image.review
    f = fd.build_finding("pt1", "st1", "2026-01-10", "CT", text("4,5 cm"), image)
    assert f.as_row()["needs_review"] and "shape" not in f.vectors


def test_a_single_reading_is_recorded_as_such_not_sent_to_a_person():
    image = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, organ_mask=LIVER)   # no size written, no image
    assert not image.needs_review and image.measure_support == ()
    row = fd.build_finding("pt1", "st1", "2026-01-10", "CT", text(), image).as_row()
    assert row["measure_support"] == ["single_reading"]


def test_not_found_and_outside_are_doubts_not_errors_of_the_report():
    """The segmenter not finding the lesion, or finding a region elsewhere, is a doubt on the instrument: it stays
    with the finding and goes to no one (8 December 2026)."""
    none = fd.image_evidence(seg(np.zeros(SHAPE, bool)), AFFINE)
    assert none.doubts == (fd.NOT_IN_IMAGE,) and not none.review
    out = fd.image_evidence(seg(ball((-10, -30, 100), 6)), AFFINE, organ_mask=LIVER, text_size_mm=12.0)
    assert fd.OUTSIDE_STRUCTURE in out.doubts and not out.review and out.size_check == ""


def test_the_half_way_threshold_confirms_a_solid_nodule_with_a_vessel_attached():
    z, y, x = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    vessel = (y == 50) & (z == 20) & (x > 20) & (x < 75)                     # one voxel thick
    image = ct_with(extra=vessel)
    r = tc.second_reading(ball(CENTER, 8.5), image, AFFINE, "CT", LUNG)
    assert r.status == tc.APPLIED and r.agree and r.dice > 0.7 and abs(r.second_axial_mm - 18) < 2.5
    assert -450 < r.threshold < -350
    short = tc.second_reading(ball(CENTER, 7.0), image, AFFINE, "CT", LUNG)   # first reading 4 mm short
    assert short.agree is False and short.second_axial_mm > short.first_axial_mm + 2


def test_a_ground_glass_nodule_is_read_with_its_own_threshold_and_is_not_sent_to_a_person():
    image = ct_with(lesion_hu=-600.0)
    r = tc.second_reading(ball(CENTER, 9), image, AFFINE, "CT", LUNG)
    assert r.agree and -760 < r.threshold < -690
    ev = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, image, organ_mask=LUNG, modality="CT",
                           structure="lung_lower_lobe_left", character=["composition:ground_glass"])
    assert ev.density.composition == "ground_glass" and not ev.needs_review
    assert ev.measure_support == ("second_reading",)


def test_the_chest_wall_outside_the_lung_does_not_enter_the_second_reading():
    wall = np.zeros(SHAPE, bool)
    wall[:, :, 73:] = True                                     # dense wall touching the lesion's side
    image = ct_with(extra=wall)
    lung = LUNG & ~wall
    r = tc.second_reading(ball(CENTER, 9), image, AFFINE, "CT", lung)
    assert r.agree and abs(r.second_axial_mm - r.first_axial_mm) < 2.5


def test_no_contrast_no_second_reading():
    image = np.full(SHAPE, 50.0) + np.random.default_rng(1).normal(0, 10, SHAPE)
    r = tc.second_reading(ball(CENTER, 9), image, AFFINE, "CT", LIVER)
    assert r.status == tc.NOT_APPLICABLE and "no_density_contrast" in r.notes


def test_a_liver_cyst_is_read_below_its_threshold():
    img = np.full(SHAPE, 60.0) + np.random.default_rng(2).normal(0, 8, SHAPE)
    img[ball(CENTER, 9)] = 5.0
    r = tc.second_reading(ball(CENTER, 9), img, AFFINE, "CT", LIVER)
    assert r.agree and r.core < r.surrounding
    p = dn.density_profile(img, ball(CENTER, 9), AFFINE, "CT", LIVER)
    assert p.units == "relative"   # no air in this field: values are not taken as Hounsfield units


def test_density_profile_of_a_part_solid_nodule_with_a_solid_core():
    image = ct_with(lesion_hu=-600.0, core_hu=30.0)
    p = dn.density_profile(image, ball(CENTER, 9), AFFINE, "CT", LUNG)
    assert p.units == "HU" and p.composition == "part_solid" and 5 < p.solid_axial_mm < 11
    core, rim = p.depth_profile[-1]["mean"], p.depth_profile[0]["mean"]
    assert core > 0 > -500 > rim                               # dense core, ground-glass rim
    assert p.outside_profile[-1]["mean"] < -800 and p.border_gradient > 0
    assert p.relative == "hyper" and len(p.vector()) == len(dn.BANDS_HU) + 4 + 3 + 2


def test_calcium_fat_and_cavity_flags():
    calcified = ct_with(core_hu=600.0)
    unknown = dn.density_profile(calcified, ball(CENTER, 9), AFFINE, "CT", LUNG).flags
    assert "high_density_focus" in unknown and "contains_calcium" not in unknown   # may be contrast in a vessel
    assert "contains_calcium" in dn.density_profile(calcified, ball(CENTER, 9), AFFINE, "CT", LUNG,
                                                    contrast="unenhanced").flags
    fatty = ct_with(lesion_hu=40.0, core_hu=-90.0)
    assert "contains_fat" in dn.density_profile(fatty, ball(CENTER, 9), AFFINE, "CT", LUNG).flags
    cavity = ct_with(core_hu=-990.0)
    assert "cavitated" in dn.density_profile(cavity, ball(CENTER, 9), AFFINE, "CT", LUNG).flags


def test_the_report_and_the_image_compared_only_where_clearly_opposite():
    solid = dn.density_profile(ct_with(), ball(CENTER, 9), AFFINE, "CT", LUNG)
    ggo = dn.density_profile(ct_with(lesion_hu=-600.0), ball(CENTER, 9), AFFINE, "CT", LUNG)
    assert dn.compare_with_report(["composition:solid"], solid) == []
    assert dn.compare_with_report(["composition:solid"], ggo) and dn.compare_with_report(["composition:ground_glass"], solid)
    assert dn.compare_with_report(["composition:calcified"], solid)
    assert dn.compare_with_report(["composition:not_calcified"], solid) == []
    assert dn.compare_with_report(["signal:high"], solid) == []          # nothing to judge it with
    # a composition word is a judgement radiologists disagree on: a doubt, not an error (8 December 2026)
    ev = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, ct_with(lesion_hu=-600.0), organ_mask=LUNG,
                           text_size_mm=18.0, modality="CT", character=["composition:solid"])
    assert not ev.review and not ev.character_differences and ev.doubts[0].startswith("composition:solid~")
    # "calcified" with no calcium at all is manifest
    ev = fd.image_evidence(seg(ball(CENTER, 9)), AFFINE, ct_with(), organ_mask=LUNG, text_size_mm=18.0,
                           modality="CT", character=["composition:calcified"], contrast="unenhanced")
    assert ev.review == (fd.CHARACTER_DIFFERS,) and ev.character_differences


def test_parts_are_labelled_largest_first_with_and_without_scipy():
    from melampo.imaging.lesion_measures import _label_numpy, label_parts

    m = ball(CENTER, 5) | ball((-50, -40, 100), 9)
    labels, sizes = label_parts(m)
    assert sizes[0] > sizes[1] and (labels == 1).sum() == sizes[0]
    assert _label_numpy(m)[1] == 2


# --- third probe (15 MSD lung tumours): fat flagged on 14, part-solid tumours measured on their solid part ---

def test_noise_and_a_ground_glass_rim_are_not_fat():
    rng = np.random.default_rng(3)
    noisy = np.full(SHAPE, -850.0) + rng.normal(0, 40, SHAPE)
    noisy[ball(CENTER, 9)] = 30.0 + rng.normal(0, 45, int(ball(CENTER, 9).sum()))
    assert "contains_fat" not in dn.density_profile(noisy, ball(CENTER, 9), AFFINE, "CT", LUNG).flags
    part_solid = ct_with(lesion_hu=-600.0, core_hu=30.0)
    assert "contains_fat" not in dn.density_profile(part_solid, ball(CENTER, 9), AFFINE, "CT", LUNG).flags


def test_a_part_solid_lesion_is_measured_on_the_segmenter_region_and_the_extension_is_only_recorded():
    image = ct_with(lesion_hu=-600.0, core_hu=30.0)               # solid core r 4 mm, ground glass to r 9 mm
    solid_only = ball(CENTER, 4.5)                                  # what the segmenter found
    ev = fd.image_evidence(seg(solid_only), AFFINE, image, organ_mask=LUNG, text_size_mm=18.0, modality="CT",
                           character=["composition:part_solid"])
    # the report's 18 mm does not pick the reading: the measure stays 9 mm and the finding goes to a person
    assert ev.measured_on == "segmenter_region" and abs(ev.measures.longest_axial_diameter_mm - 9) < 2.5
    assert fd.SIZE_DIFFERS in ev.review and abs(ev.with_ground_glass_axial_mm - 18) < 2.5
    agreeing = fd.image_evidence(seg(solid_only), AFFINE, image, organ_mask=LUNG, text_size_mm=9.0, modality="CT")
    assert agreeing.size_check == "consistent" and abs(agreeing.with_ground_glass_axial_mm - 18) < 2.5


def test_a_size_17_mm_short_of_a_78_mm_report_goes_to_a_person():
    big = ball(CENTER, 30)
    image = fd.image_evidence(seg(big), AFFINE, organ_mask=LUNG, text_size_mm=78.0)
    assert fd.SIZE_DIFFERS in image.review


def test_a_vessel_of_2_4_mm_leaves_the_second_reading():
    z, y, x = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    vessel = (np.abs(y - 50) <= 1) & (np.abs(z - 20) <= 1) & (x > 20) & (x < 75)   # 3 voxels wide in the plane
    r = tc.second_reading(ball(CENTER, 9), ct_with(extra=vessel), AFFINE, "CT", LUNG)
    assert r.agree and abs(r.second_axial_mm - r.first_axial_mm) < 2.5


# --- fourth probe: the halo was not found (opening, step too high); a tumour at the hilum read as outside ---

def test_a_thin_ground_glass_halo_is_grown_and_vessels_are_not_followed():
    rng = np.random.default_rng(4)
    img = np.full(SHAPE, -860.0) + rng.normal(0, 20, SHAPE)
    img[ball(CENTER, 9)] = -720.0                                   # halo 3 mm thick at -720 HU
    img[ball(CENTER, 6)] = 30.0                                     # solid part
    z, y, x = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    img[(np.abs(y - 50) <= 1) & (np.abs(z - 20) <= 1) & (x > 20) & (x < 75)] = 40.0   # a vessel through it
    ext, d = tc.ground_glass_extent(ball(CENTER, 6), img, AFFINE, "CT", LUNG)
    m = measure_region(ext, AFFINE).longest_axial_diameter_mm
    assert 16.0 < m < 21.0 and "reaches_the_search_zone_edge" not in d["notes"]
    ev = fd.image_evidence(seg(ball(CENTER, 6)), AFFINE, img, organ_mask=LUNG, text_size_mm=18.0, modality="CT")
    assert ev.measured_on == "segmenter_region" and abs(ev.with_ground_glass_axial_mm - 18) < 2.5


def test_a_solid_nodule_gains_at_most_its_partial_volume_rim():
    image = ct_with()
    ext, _ = tc.ground_glass_extent(ball(CENTER, 9), image, AFFINE, "CT", LUNG)
    assert measure_region(ext, AFFINE).longest_axial_diameter_mm < 18.0 + 3.5


def test_a_tumour_missing_from_the_lobe_mask_is_inside_the_lobe_outline():
    tumour = ball((-50, -70 + 22, 100), 20)
    lobe = LUNG & ~tumour                                            # the mask is made of parenchyma
    ev = fd.image_evidence(seg(tumour), AFFINE, organ_mask=lobe, text_size_mm=40.0, organ_parts=[lobe])
    assert ev.in_organ_share < 0.5 and ev.status == fd.AGREE and not ev.needs_review
    assert any(n.startswith("inside_the_outline") for n in ev.notes)
    outside = ball((-50, -70 + 52, 100), 12)                         # beyond the lobe, touching it
    away = fd.image_evidence(seg(outside), AFFINE, organ_mask=LUNG & ~outside, text_size_mm=24.0)
    assert away.status == fd.DISAGREE


def test_contrast_phase_from_the_dicom_header():
    from melampo.data.dicom_volume import contrast_phase

    assert contrast_phase({"ContrastBolusAgent": "Iomeron 400"}) == "enhanced"
    assert contrast_phase({"SeriesDescription": "Torace senza mdc"}) == "unenhanced"
    assert contrast_phase({"SeriesDescription": "Addome fase portale"}) == "enhanced"
    assert contrast_phase({"SeriesDescription": "Torace 1.25"}) == "unknown"


# -- only manifest errors go to a person (8 December 2026) ---------------------------------------------------------
def test_a_solid_nodule_with_a_blurred_border_is_solid_not_part_solid():
    """The border holds partial volume (a voxel half lesion and half lung): a region two voxels wider than the
    nodule has values in the ground-glass band only there. That is not a ground-glass part."""
    rng = np.random.default_rng(0)
    blurred = np.full(SHAPE, -850.0) + rng.normal(0, 20, SHAPE)
    blurred[ball(CENTER, 6.5)] = -400.0                       # half way between the nodule and the lung: the border
    blurred[ball(CENTER, 5)] = 40.0                           # a 10 mm solid nodule in a 13 mm region
    prof = dn.density_profile(blurred, ball(CENTER, 6.5), AFFINE, "CT", LUNG)
    assert prof.composition == "solid" and "non_solid_only_at_the_border" in prof.notes
    # a real ground-glass part, deep inside the region, is still a part-solid lesion
    part = ct_with(lesion_hu=-600.0, core_hu=40.0)
    assert dn.density_profile(part, ball(CENTER, 9), AFFINE, "CT", LUNG).composition == "part_solid"


def test_of_two_comparable_regions_the_one_in_the_named_structure_is_the_lesion():
    lung_left = ball((-50, -70, 100), 30)
    elsewhere = ball((-5, -70, 100), 6)
    out = fd.image_evidence(seg(ball(CENTER, 6) | elsewhere), AFFINE, organ_mask=lung_left, text_size_mm=12.0)
    assert out.status == fd.AGREE and "chosen_by_the_named_structure" in out.notes and not out.doubts
    # neither in the structure: still two candidates, a doubt for no one
    out = fd.image_evidence(seg(ball((-5, -70, 100), 6) | ball((-50, -110, 100), 6)), AFFINE, organ_mask=lung_left)
    assert out.status == fd.AMBIGUOUS and fd.SEVERAL_REGIONS in out.doubts and not out.review


def test_a_structure_the_report_says_is_involved_contradicts_only_when_clearly_apart():
    """'invade X': the lesion is not looked for inside X; only a gap beyond one voxel of each border (the coarsest
    axis, 2.5 mm here) is a manifest error."""
    near = ball((-50, -70, 100), 20)                         # the lesion's surface at 20 mm from the centre
    lesion = ball((-50, -70, 100 + 26), 6)                   # 26 - 6 - 20 = 0: in contact, partial volume aside
    ok = fd.image_evidence(seg(lesion), AFFINE, organ_mask=near, statement="involved")
    assert ok.status == fd.AGREE and not ok.review
    far = ball((-50, -70, 100 + 45), 6)                      # about 19 mm apart
    apart = fd.image_evidence(seg(far), AFFINE, organ_mask=near, statement="involved")
    assert apart.review == (fd.NOT_IN_CONTACT,)
    assert fd.image_evidence(seg(far), AFFINE, statement="involved").doubts == (fd.STRUCTURE_UNCHECKED,)
