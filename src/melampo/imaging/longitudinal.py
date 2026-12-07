"""The findings of one person, linked from one exam to the next (16 October 2026).

Two exams of the same (pseudonymous) person: which finding of the later one is the finding of the earlier one?
Each pair is scored on what both exams say, and only what they say:

* **the structure** must be the same (the linker's TotalSegmentator class): a nodule of the right upper lobe never
  follows one of the left lower lobe;
* **the place, as superposition** (7 December 2026, the owner's rule): the two lesions must lie one inside the
  other -- the later one inside the earlier (it shrank or stayed) or the earlier inside the later (it grew) --
  within the error of the exams themselves. They are set in one space: the scanner's frame of reference when the
  two images share it, otherwise the host organ of each (every point placed by where it lies inside the organ's
  bounding box, which survives a different patient position). The error is half the coarsest spacing of each exam
  (a boundary drawn on voxels is uncertain by half a voxel), plus the shift of the same lesion between two
  acquisitions once it is measured on the test-retest pairs of RIDER Lung CT (``REPOSITIONING_MM``, 0 until then).
  Two lesions that do not lie one inside the other are never the same lesion; without images, nothing is said;
* **the size**: a plausible change (a lesion that went from 8 mm to 80 mm in a month is not the same lesion
  without saying so);
* **the words**: the same character (density, signal) agrees, a different one does not rule out (a lesion can
  calcify).

Pairs are assigned one to one, best first; when two candidates are within ``TIE_MARGIN`` of each other the link is
written with ``ambiguous = true`` and goes to a person. Nothing is merged: two findings stay two nodes, linked by
``FOLLOWS`` with the interval in days, the change in the longest diameter, the volume ratio and the volume
doubling time (Schwartz: VDT = dt * ln 2 / ln(V2/V1)), and whether the two acquisitions are comparable for
measuring change (``dicom_volume.compare_acquisitions``: same thickness, kernel and scanner model, as QIBA asks).

**Not in the flow** (29 November 2026): the repositioning error is still to be measured on the test-retest pairs of
RIDER Lung CT (the repeatability of the lesion comparison bench, ``evaluation.lesion_comparison_bench``), and the
growth on the yearly screens of NLST. The other constants were accepted by the owner on 7 December 2026.
``tests/test_flow_separation.py`` keeps the flow from reaching this module until then.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from .findings import AGREE, UNCHECKED, Finding
from .lesion_measures import boundary, to_mm

MIN_SCORE = 0.5
TIE_MARGIN = 0.1
REPOSITIONING_MM = 0.0             # the shift of the same lesion between two acquisitions: to measure on RIDER
MAX_GROWTH_PER_MONTH = 3.0         # longest diameter ratio per 30 days beyond which the pair is implausible


@dataclass
class Follow:
    earlier: str
    later: str
    score: float
    days: int | None
    diameter_change_pct: float | None
    volume_ratio: float | None
    doubling_time_days: float | None
    comparable_acquisitions: bool | None
    ambiguous: bool
    reasons: tuple[str, ...]

    def as_row(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else (-1 if v is None else v)) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class Region:
    """A lesion's region in its exam: the mask (slice, row, column), the affine of the series, the bounding box of
    its host organ in patient mm (``((x0, y0, z0), (x1, y1, z1))``) and the frame of reference."""
    mask: Any
    affine: Any
    organ_bbox_mm: tuple | None = None
    frame_of_reference: str = ""


def _coarsest_spacing(affine) -> float:
    a = np.asarray(affine, dtype=float)[:3, :3]
    return float(max(np.linalg.norm(a[:, i]) for i in range(3)))


def _to_organ(points: np.ndarray, src: tuple, dst: tuple) -> np.ndarray:
    lo_s, hi_s = np.asarray(src[0], float), np.asarray(src[1], float)
    lo_d, hi_d = np.asarray(dst[0], float), np.asarray(dst[1], float)
    return lo_d + (points - lo_s) / np.where(hi_s > lo_s, hi_s - lo_s, 1.0) * (hi_d - lo_d)


def _inside_share(points: np.ndarray, region: Region, margin: float, block: int = 2000) -> float:
    """The share of ``points`` (patient mm) inside ``region`` or within ``margin`` mm of it."""
    if not len(points):
        return 0.0
    inv = np.linalg.inv(np.asarray(region.affine, dtype=float))
    crs = (np.column_stack([points, np.ones(len(points))]) @ inv.T)[:, :3]
    idx = np.rint(crs[:, ::-1]).astype(int)                     # (slice, row, column)
    shape = np.array(region.mask.shape)
    ok = ((idx >= 0) & (idx < shape)).all(1)
    inside = np.zeros(len(points), dtype=bool)
    inside[ok] = np.asarray(region.mask, dtype=bool)[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    edge = to_mm(boundary(np.asarray(region.mask, dtype=bool)), region.affine)
    rest = np.flatnonzero(~inside)
    for at in range(0, len(rest), block):
        chunk = points[rest[at:at + block]]
        d = np.sqrt(((chunk[:, None, :] - edge[None, :, :]) ** 2).sum(-1)).min(1)
        inside[rest[at:at + block]] = d <= margin
    return float(inside.mean())


def superposition(earlier: Region, later: Region) -> dict[str, Any] | None:
    """Whether one lesion lies inside the other, within the error of the exams; None when they cannot be set in
    one space (different frames of reference and no host organ for one of them)."""
    if earlier.frame_of_reference and earlier.frame_of_reference == later.frame_of_reference:
        how = "same_frame"

        def place(p):
            return p
    elif earlier.organ_bbox_mm is not None and later.organ_bbox_mm is not None:
        how = "in_organ"

        def place(p):
            return _to_organ(p, later.organ_bbox_mm, earlier.organ_bbox_mm)
    else:
        return None
    margin = (_coarsest_spacing(earlier.affine) + _coarsest_spacing(later.affine)) / 2 + REPOSITIONING_MM
    later_pts = place(to_mm(boundary(np.asarray(later.mask, dtype=bool)), later.affine))
    later_in_earlier = _inside_share(later_pts, earlier, margin)
    # the earlier lesion placed in the later exam's space: the inverse of the same mapping
    earlier_pts = to_mm(boundary(np.asarray(earlier.mask, dtype=bool)), earlier.affine)
    if how == "in_organ":
        earlier_pts = _to_organ(earlier_pts, earlier.organ_bbox_mm, later.organ_bbox_mm)
    earlier_in_later = _inside_share(earlier_pts, later, margin)
    grew, shrank = earlier_in_later == 1.0, later_in_earlier == 1.0
    return {"how": how, "margin_mm": round(margin, 2), "later_in_earlier": round(later_in_earlier, 3),
            "earlier_in_later": round(earlier_in_later, 3), "superposed": grew or shrank,
            "change": "same" if grew and shrank else ("grew" if grew else ("shrank" if shrank else "apart"))}


def _days(a: str, b: str) -> int | None:
    try:
        return (date.fromisoformat(b[:10]) - date.fromisoformat(a[:10])).days
    except (TypeError, ValueError):
        return None


def _size(f: Finding) -> float | None:
    m = f.image.measures
    # a measure the checks did not confirm is not a measure of growth: the report's own size is used instead
    if m is not None and f.image.status in (AGREE, UNCHECKED) and not f.image.needs_review:
        return m.longest_axial_diameter_mm or m.longest_diameter_mm
    return f.text.largest_size_mm


def _volume(f: Finding) -> float | None:
    m = f.image.measures
    ok = m is not None and f.image.status in (AGREE, UNCHECKED) and not f.image.needs_review
    return m.volume_mm3 if ok else None


def pair_score(a: Finding, b: Finding, regions: dict[str, Region] | None = None,
               days: int | None = None) -> tuple[float, list[str]]:
    """How much the later finding ``b`` looks like the earlier ``a`` (0 when it cannot be the same)."""
    reasons: list[str] = []
    if a.text.structure != b.text.structure:
        return 0.0, ["different_structure"]
    if a.text.qualifiers.get("polarity") == "negated" or b.text.qualifiers.get("polarity") == "negated":
        return 0.0, ["negated_finding"]
    score, weight = 0.4, 0.4   # same structure
    reasons.append("same_structure")
    regions = regions or {}
    if a.id in regions and b.id in regions:
        sup = superposition(regions[a.id], regions[b.id])
        if sup is not None:
            if not sup["superposed"]:
                # neither lies inside the other, within the error of the exams: never the same lesion
                why = (f"not_superposed:later_in_earlier_{sup['later_in_earlier']},"
                       f"earlier_in_later_{sup['earlier_in_later']},margin_mm_{sup['margin_mm']}")
                return 0.0, [why]
            score, weight = score + 0.35, weight + 0.35
            reasons.append(f"superposed:{sup['how']}:{sup['change']}:margin_mm_{sup['margin_mm']}")
    sa, sb = _size(a), _size(b)
    if sa and sb:
        ratio = max(sa, sb) / min(sa, sb)
        months = max((days or 30) / 30.0, 1.0)
        plausible = ratio <= MAX_GROWTH_PER_MONTH ** min(months, 12)
        s = 1.0 if plausible else 0.0
        score, weight = score + 0.15 * s, weight + 0.15
        reasons.append(f"size_ratio:{ratio:.2f}" + ("" if plausible else ":implausible"))
    ca, cb = set(a.text.qualifiers.get("character", [])), set(b.text.qualifiers.get("character", []))
    if ca and cb:
        s = 1.0 if ca & cb else 0.5
        score, weight = score + 0.10 * s, weight + 0.10
        reasons.append("same_character" if ca & cb else "different_character")
    return score / weight, reasons


def link_exams(earlier: list[Finding], later: list[Finding], comparable_acquisitions: bool | None = None,
               regions: dict[str, Region] | None = None) -> list[Follow]:
    """``regions``: each finding's region in its exam, by finding id (``Region``)."""
    """One-to-one links from the findings of the earlier exam to those of the later one."""
    candidates = []
    for b in later:
        for a in earlier:
            days = _days(a.study_date, b.study_date)
            s, why = pair_score(a, b, regions, days)
            if s >= MIN_SCORE:
                candidates.append((s, a, b, days, why))
    candidates.sort(key=lambda c: -c[0])
    used_a, used_b, out = set(), set(), []
    for s, a, b, days, why in candidates:
        if a.id in used_a or b.id in used_b:
            continue
        rivals = [c for c in candidates if c[0] >= s - TIE_MARGIN and (c[1] is not a or c[2] is not b)
                  and (c[1] is a or c[2] is b) and c[1].id not in used_a and c[2].id not in used_b]
        used_a.add(a.id)
        used_b.add(b.id)
        sa, sb, va, vb = _size(a), _size(b), _volume(a), _volume(b)
        change = 100.0 * (sb - sa) / sa if sa and sb else None
        ratio = vb / va if va and vb else None
        vdt = (days * math.log(2) / math.log(ratio)) if ratio and days and ratio != 1.0 else None
        out.append(Follow(a.id, b.id, round(s, 3), days, change, ratio, vdt, comparable_acquisitions,
                          bool(rivals), tuple(why)))
    return out


def load_follows(graph, follows: list[Follow]) -> int:
    rows = [f.as_row() for f in follows]
    if rows:
        graph.query(
            "UNWIND $rows AS row "
            "MATCH (a:Finding {id: row.earlier}), (b:Finding {id: row.later}) "
            "MERGE (b)-[r:FOLLOWS]->(a) SET r += row",
            params={"rows": rows},
        )
    return len(rows)


__all__ = ["Follow", "Region", "link_exams", "load_follows", "pair_score", "superposition"]
