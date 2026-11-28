"""The anonymisation of the confirmed cases, for whoever is not the controller (28 November 2026).

The confirmed cases in the database are pseudonymised (``memory.case_base.pseudonymise``): for the controller, who
keeps the case folders, they are personal data and stay so whatever is removed. They can be *anonymous* only for a
recipient without the means to identify the people, and only once that is assessed and documented: the EDPB's
draft guidelines on anonymisation (02/2026, adopted for consultation on 7 July 2026) set three criteria -- **no
record isolation**, **no linkage**, **no inference** -- assessed from each entity's means, with the controller
always among them. This module is the procedure for a set of cases that is to leave the controller (another
installation, another centre, a published dataset); the cases themselves are never sent as stored.

1. **Generalisation** of each case (``generalise``): no key, no id, no date and no interval; no words of the
   reports (a finding is its concept, or its short name when it has none and that name is no more than four
   words with nothing replaced in it); a laboratory value is its analyte and its direction, without the number;
   a drug is its ATC chemical subgroup (level 4), or its ingredient when the ATC is unknown; the lesion keeps its
   categories (composition, density relative to the surroundings, contour, sharpness, zone, structures
   involved, flags) and its measures in coarse classes (shape descriptors to one decimal, the volume to half an
   order of magnitude, the largest axial diameter to 5 mm, the density bands to a tenth).
2. **No record isolation** (``k``): the attributes someone may know of a person without their record are taken
   as quasi-identifiers -- the diseases (confirmed and already present) and the drugs. A case leaves only in a
   class of at least ``K`` cases with the same quasi-identifiers; the others are withheld. ``K = 12`` is the
   threshold of a re-identification probability of 0.09 that EMA (Policy 0070) and Health Canada set for
   clinical reports: 1/12 = 0.083.
3. **No linkage**: what links a case to a source (key, dates, words, exact measures) is not there. What cannot be
   checked here is the recipient: one that holds the records of the same patients (a hospital that treated them)
   can link the facts, and for it the cases are not anonymous. The report says so, for the controller to assess
   and document for each recipient.
4. **No inference**: a disease in fewer than ``K`` cases is withheld with them (point 2); what is common to a
   class is knowledge about the disease, at the level of the population.

The report (``anonymise``) carries the counts and the criteria; it is the documentation the guidelines ask for and
is kept with the export. The guidelines are a draft until adopted: the procedure is to be checked again then.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Iterable
from typing import Any

from .anatomy_graph import _stem
from .case_base import ConfirmedCase
from .profile_library import norm

K = 12
RISK_THRESHOLD = 0.09
SOURCES = ("EDPB Guidelines 02/2026 on Anonymisation (draft for consultation, 7 July 2026)",
           "CJEU C-413/23 P, EDPS v SRB, 4 September 2025 (identifiability assessed from each entity's means)",
           "EMA Policy 0070, anonymisation of clinical reports: re-identification probability threshold 0.09")
_CATEGORIES = (("density", "composition"), ("density", "relative"), ("margins", "contour"), ("margins", "sharpness"),
               ("position", "zone"))
MAX_NAME_WORDS = 4


def _atc4(atc: str) -> str:
    code = atc.split(":")[-1].strip().upper()
    return f"ATC:{code[:5]}" if len(code) >= 5 else ""


def _disease(d: dict[str, Any]) -> str:
    return d.get("concept") or ("w:" + norm(d.get("words") or ""))


def _lesion(image: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part, attr in _CATEGORIES:
        value = (image.get(part) or {}).get(attr)
        if value:
            out[attr] = value
    if (image.get("position") or {}).get("host"):
        out["host"] = _stem(image["position"]["host"])
    flags = (image.get("density") or {}).get("flags") or []
    if flags:
        out["flags"] = sorted(flags)
    involved = sorted({(i["relation"], _stem(i["structure"])) for i in image.get("involvement") or ()})
    if involved:
        out["involvement"] = [{"relation": r, "structure": s} for r, s in involved]
    shape = image.get("shape") or {}
    for k in ("sphericity", "elongation", "flatness"):
        if k in shape:
            out[k] = round(shape[k], 1)
    if shape.get("volume_mm3"):
        out["log10_volume_mm3"] = round(2 * math.log10(max(shape["volume_mm3"], 1e-6))) / 2
    if image.get("longest_axial_mm") is not None:
        out["longest_axial_mm_class"] = int(5 * math.floor(image["longest_axial_mm"] / 5))
    bands = (image.get("density") or {}).get("bands") or {}
    if bands:
        out["density_bands"] = {k: round(v, 1) for k, v in sorted(bands.items()) if round(v, 1) > 0}
    return out


def generalise(case: ConfirmedCase) -> tuple[dict[str, Any], dict[str, int]]:
    """One case as it may leave the controller (before the class check), and what was left out of it."""
    facts, left = case.facts, Counter()
    findings = []
    for f in facts.get("findings", ()):
        item: dict[str, Any] = {}
        if f.get("concept"):
            item["concept"] = f["concept"]
        else:
            name = norm(f.get("name") or "")
            if not name or len(name.split()) > MAX_NAME_WORDS or "[" in str(f.get("name") or ""):
                left["finding_without_concept_or_short_name"] += 1
                continue
            item["name"] = name
        item.update(polarity=f.get("polarity", ""), certainty=f.get("certainty", ""))
        if f.get("site"):
            item["site"] = _stem(f["site"])
        image = f.get("image") or {}
        if image.get("status") in ("agree", "unchecked", "ambiguous"):
            lesion = _lesion(image)
            if lesion:
                item["lesion"] = lesion
        findings.append(item)
    left["words_of_the_reports"] += sum(1 for f in facts.get("findings", ()) if f.get("words"))
    left["dates_and_intervals"] += sum(1 for f in facts.get("findings", ()) if f.get("day") is not None)
    measurements = [{"analyte": m.get("code") or ("w:" + norm(m.get("analyte") or "")),
                     "interpretation": m["interpretation"]}
                    for m in facts.get("measurements", ()) if m.get("interpretation")]
    left["laboratory_numbers"] += sum(1 for m in facts.get("measurements", ()) if m.get("value") is not None)
    drugs = sorted({_atc4(d.get("atc") or "") or ("w:" + norm(d.get("ingredient") or ""))
                    for d in facts.get("medications", ())} - {"w:"})
    out = {"diagnoses": sorted({_disease(d) for d in case.diagnoses} - {"w:"}),
           "present_diseases": sorted({_disease(d) for d in facts.get("present_diseases", ())} - {"w:"}),
           "drugs": drugs,
           "findings": sorted(findings, key=lambda x: json.dumps(x, sort_keys=True)),
           "measurements": sorted(measurements, key=lambda x: json.dumps(x, sort_keys=True)),
           "basis": case.basis}
    return out, dict(left)


def quasi_identifiers(record: dict[str, Any]) -> tuple:
    return (tuple(record["diagnoses"]), tuple(record["present_diseases"]), tuple(record["drugs"]))


def anonymise(cases: Iterable[ConfirmedCase], k: int = K) -> dict[str, Any]:
    """The cases that may leave the controller, generalised, and the report of the three criteria."""
    generalised, left = [], Counter()
    for case in cases:
        record, removed = generalise(case)
        generalised.append(record)
        left.update(removed)
    classes = Counter(quasi_identifiers(r) for r in generalised)
    kept = [r for r in generalised if classes[quasi_identifiers(r)] >= k]
    withheld = len(generalised) - len(kept)
    small = sorted({c for c, n in classes.items() if n < k}, key=str)
    diseases_withheld = sorted({d for c in small for d in c[0]})
    return {
        "records": sorted(kept, key=lambda r: json.dumps(r, sort_keys=True)),
        "report": {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cases": len(generalised), "released": len(kept), "withheld": withheld,
            "left_out": dict(sorted(left.items())),
            "criteria": {
                "no_record_isolation": {
                    "quasi_identifiers": ["confirmed diagnoses", "diseases already present", "drugs (ATC level 4)"],
                    "k": k, "risk_threshold": RISK_THRESHOLD, "classes": len(classes),
                    "classes_under_k": len(small), "passed": all(classes[quasi_identifiers(r)] >= k for r in kept)},
                "no_linkage": {
                    "removed": ["the key and every id", "dates and intervals", "the words of the reports",
                                "laboratory numbers", "exact measures (classes instead)",
                                "the ingredient (ATC level 4 instead)"],
                    "to_assess_for_each_recipient": "whether it holds records of the same patients (a hospital "
                                                    "that treated them): for it the cases are not anonymous"},
                "no_inference": {"diseases_withheld": len(diseases_withheld),
                                 "rule": f"a disease in fewer than {k} cases leaves with none of them"},
            },
            "sources": list(SOURCES),
            "status": "draft guidelines: to be checked again when the EDPB adopts them",
        },
    }


__all__ = ["RISK_THRESHOLD", "SOURCES", "K", "anonymise", "generalise", "quasi_identifiers"]
