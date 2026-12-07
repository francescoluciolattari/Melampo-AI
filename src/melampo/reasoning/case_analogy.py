"""A new case compared with the confirmed cases (28 November 2026): MAC/FAC on the explicit facts of the cases.

The comparison follows MAC/FAC (Forbus, Gentner & Law, "MAC/FAC: a model of similarity-based retrieval",
Cognitive Science 19, 1995), in two stages:

1. **MAC, many are called**: a cheap *content vector* of each case, the count of each kind of fact it holds (a
   finding's concept affirmed or negated, the same at its site, the sites with something affirmed, what the imaging
   interpreter read of a lesion at its site, a laboratory value and its direction, a structure a lesion involves and
   how, a drug, a disease already present); the cosine of two vectors is the content similarity. The best case
   passes, and every case within 10% of it (Forbus's selector).
2. **FAC, few are chosen**: the structural match of the two cases. A fact of the new case corresponds to one fact
   of the confirmed case at most (one to one): a finding to a finding of the same concept (or one below it in HPO)
   with the same polarity, at a compatible site (the same structure, its other side, or a site not given); a
   laboratory value to the same analyte in the same direction; a drug to the same ingredient; a present disease to
   the same disease. The mapping is built as SME builds it, the best correspondences first (greedy merge). What a
   correspondence scores is counted, not weighted: one for the correspondence, one for the same site, one for each
   attribute of the lesion read alike (composition, density relative to the surroundings, contour, sharpness, zone,
   host, each flag, each structure involved the same way), and for what is measured, its similarity, between 0 and
   1: the overlap of the density bands (histogram intersection), one less the mean difference of sphericity,
   elongation and flatness, the ratio of the smaller volume to the larger. The similarity of two cases is the score
   of the mapping against the self-score of each (``2 S / (S_new + S_confirmed)``); again the best and every case
   within 10% of it.

**Only the attributes of a lesion whose agreement with experts is measured count** (29 November 2026), in the content
vector and in the structural match alike: the registry ``data/imaging/attribute_measures.json`` and its rule
(``imaging.attribute_measures``). The others are recorded: each correspondence shows them apart (``recorded``: what
reads alike and what differs), and they add nothing to a similarity. An attribute that is not measured would add
noise (the contour agreed with the expert contour in 5 of 30 MSD cases). Today the registry counts none: two cases
are compared on their findings, sites, laboratory values, drugs and diseases, and the image is shown beside them.

What comes back, for each case chosen: its confirmed diagnoses, what corresponds, the **candidate inferences** (the
facts of the confirmed case the new case does not have, neither affirmed nor denied: what to look for), and the
**differences** (the same finding with the opposite polarity, the same analyte in the other direction, a lesion
read differently). The lateral part of the intuition engine weighs the diagnoses of the cases chosen like any
other hypothesis, against the whole case and through its guard (``reasoning.lateral_intuition``); a diagnosis
without a profile is reported, not weighed. Nothing here is learned: no latent space, no encoder (decision
``imaging-vector-model`` of 28 November 2026, ``melampo-assets.yaml``: the explicit vectors of the interpreter can
be compared with the words of the literature and checked; a learned latent space cannot). The confirmed cases are
read from the database, pseudonymised (``memory.case_base``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from ..clinical import case_graph as cg
from ..imaging.attribute_measures import counted as _registry_counted
from ..memory.anatomy_graph import _stem
from ..memory.case_base import CaseBase, ConfirmedCase, abstract_of
from ..memory.profile_library import norm

WITHIN = 0.10                     # Forbus, Gentner & Law 1995: the selector keeps the best and those within 10%
_CATEGORIES = (("density", "composition"), ("density", "relative"), ("margins", "contour"), ("margins", "sharpness"),
               ("position", "zone"), ("position", "host"))


# -- the keys of the facts --------------------------------------------------------------------------------------
def _finding_key(f: dict[str, Any]) -> str:
    return f.get("concept") or ("w:" + norm(f.get("name") or f.get("words") or ""))


def _site(f: dict[str, Any]) -> str:
    return _stem(str(f.get("site") or ""))


def _lab_key(m: dict[str, Any]) -> str:
    return m.get("code") or ("w:" + norm(m.get("analyte") or ""))


def _drug_key(d: dict[str, Any]) -> str:
    return d.get("atc") or ("w:" + norm(d.get("ingredient") or ""))


def _disease_key(d: dict[str, Any]) -> str:
    return d.get("concept") or ("w:" + norm(d.get("words") or ""))


def _affirmed(f: dict[str, Any]) -> bool:
    return f.get("polarity") != cg.NEGATED


def _image(f: dict[str, Any]) -> dict[str, Any]:
    image = f.get("image") or {}
    return image if image.get("status") in ("agree", "unchecked", "ambiguous") else {}


def _counting(counted: Iterable[str] | None) -> frozenset[str]:
    """The attributes of a lesion that count: those given, or those the registry qualifies."""
    return _registry_counted() if counted is None else frozenset(counted)


def _categories(image: dict[str, Any]) -> dict[str, str]:
    out = {attr: v for part, attr in _CATEGORIES if (v := (image.get(part) or {}).get(attr))}
    if spicules := (image.get("spicules") or {}).get("category"):
        out["spicules"] = spicules              # the contour read on the image (``imaging.spicules``)
    if outline := (image.get("spicules") or {}).get("outline"):
        out["outline"] = outline                # polygonal / angular / rounded, traced on the image
    return out


def _flags(image: dict[str, Any]) -> set[str]:
    return set((image.get("density") or {}).get("flags", ()))


def _involved(image: dict[str, Any]) -> set[tuple[str, str]]:
    return {(i["relation"], _stem(i["structure"])) for i in image.get("involvement", ())}


def content(facts: dict[str, Any], counted: Iterable[str] | None = None) -> Counter:
    """The content vector of a case (MAC); of a lesion, only the attributes that count."""
    counting = _counting(counted)
    v: Counter = Counter()
    for f in facts.get("findings", ()):
        key, site, sign = _finding_key(f), _site(f), "+" if _affirmed(f) else "-"
        if key in ("", "w:"):
            continue
        v[f"f{sign}{key}"] += 1
        if site:
            v[f"f{sign}{key}@{site}"] += 1
            if sign == "+":
                v[f"s:{site}"] += 1
        image = _image(f)
        for attr, value in _categories(image).items():
            if attr in counting:
                v[f"i:{site}:{attr}={value}"] += 1
        for flag in _flags(image):
            if f"flag:{flag}" in counting:
                v[f"i:{site}:flag={flag}"] += 1
        if "involvement" in counting:
            for relation, structure in _involved(image):
                v[f"r:{relation}:{structure}"] += 1
    for m in facts.get("measurements", ()):
        if m.get("interpretation"):
            v[f"l:{_lab_key(m)}:{m['interpretation']}"] += 1
    for d in facts.get("medications", ()):
        v[f"d:{_drug_key(d)}"] += 1
    for d in facts.get("present_diseases", ()):
        v[f"p:{_disease_key(d)}"] += 1
    return v


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    if not dot:
        return 0.0
    return dot / math.sqrt(sum(x * x for x in a.values()) * sum(x * x for x in b.values()))


def _within(items: list[tuple[float, Any]]) -> list[tuple[float, Any]]:
    """The best and every item within ``WITHIN`` of it (nothing when the best is zero)."""
    items = sorted((x for x in items if x[0] > 0), key=lambda x: -x[0])
    return [x for x in items if x[0] >= (1 - WITHIN) * items[0][0]] if items else []


# -- the structural match ---------------------------------------------------------------------------------------
def _sites_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    sa, sb = _site(a), _site(b)
    return not sa or not sb or sa == sb


def _same_concept(a: dict[str, Any], b: dict[str, Any], below: Callable[[str, str], bool] | None) -> bool:
    ka, kb = _finding_key(a), _finding_key(b)
    if ka in ("", "w:") or kb in ("", "w:"):
        return False
    if ka == kb:
        return True
    return bool(below and a.get("concept") and b.get("concept")
                and (below(a["concept"], b["concept"]) or below(b["concept"], a["concept"])))


def _measured(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, float]]:
    """The similarity of what is measured of two lesions, each between 0 and 1, when both have it."""
    out = []
    da, db = a.get("density") or {}, b.get("density") or {}
    if da.get("units") == db.get("units") == "HU" and da.get("bands") and db.get("bands"):
        out.append(("density_bands", sum(min(da["bands"].get(k, 0.0), db["bands"].get(k, 0.0))
                                         for k in set(da["bands"]) | set(db["bands"]))))
    sa, sb = a.get("shape") or {}, b.get("shape") or {}
    shared = [k for k in ("sphericity", "elongation", "flatness") if k in sa and k in sb]
    if shared:
        out.append(("shape", 1.0 - sum(abs(sa[k] - sb[k]) for k in shared) / len(shared)))
    if sa.get("volume_mm3") and sb.get("volume_mm3"):
        out.append(("volume", min(sa["volume_mm3"], sb["volume_mm3"]) / max(sa["volume_mm3"], sb["volume_mm3"])))
    return [(k, max(0.0, min(1.0, float(x)))) for k, x in out]


def _lesion_parts(image: dict[str, Any], counting: frozenset[str]) -> int:
    """How many things of a lesion that count can be read alike (its self-score, past the correspondence and the
    site)."""
    n = sum(1 for attr in _categories(image) if attr in counting)
    n += sum(1 for x in _flags(image) if f"flag:{x}" in counting)
    n += len(_involved(image)) if "involvement" in counting else 0
    d, s = image.get("density") or {}, image.get("shape") or {}
    n += bool("density_bands" in counting and d.get("units") == "HU" and d.get("bands"))
    n += bool("shape" in counting and any(k in s for k in ("sphericity", "elongation", "flatness")))
    n += bool("volume" in counting and s.get("volume_mm3"))
    return n


def _self_score(facts: dict[str, Any], counting: frozenset[str]) -> float:
    n = 0.0
    for f in facts.get("findings", ()):
        if _finding_key(f) in ("", "w:"):
            continue
        n += 1 + bool(_site(f)) + _lesion_parts(_image(f), counting)
    n += sum(1 for m in facts.get("measurements", ()) if m.get("interpretation"))
    n += len(facts.get("medications", ())) + len(facts.get("present_diseases", ()))
    return n


def _finding_match(a: dict[str, Any], b: dict[str, Any], counting: frozenset[str]
                   ) -> tuple[float, list[str], list[str], dict[str, list[str]]]:
    """The score of two corresponding findings, what is alike and what differs among what counts, and the attributes
    of the lesion that are recorded only (alike, differ)."""
    score, alike, differ = 1.0, [], []
    recorded: dict[str, list[str]] = {"alike": [], "differ": []}
    if a.get("site") and a.get("site") == b.get("site"):
        score += 1
        alike.append("site")
    ia, ib = _image(a), _image(b)

    def note(attr: str, same: bool, text: str) -> None:
        nonlocal score
        if attr in counting:
            score += same
            (alike if same else differ).append(text)
        else:
            recorded["alike" if same else "differ"].append(text)

    ca, cb = _categories(ia), _categories(ib)
    for attr in (a for a in [x for _, x in _CATEGORIES] + ["spicules", "outline"] if a in ca and a in cb):
        note(attr, ca[attr] == cb[attr], f"{attr}={ca[attr]}" if ca[attr] == cb[attr] else
             f"{attr}: {ca[attr]} / {cb[attr]}")
    fa, fb = _flags(ia), _flags(ib)
    for x in sorted(fa & fb):
        note(f"flag:{x}", True, f"flag={x}")
    for x in sorted(fa - fb) if ib else ():
        note(f"flag:{x}", False, f"flag {x}: only in the new case")
    for x in sorted(fb - fa) if ia else ():
        note(f"flag:{x}", False, f"flag {x}: only in the confirmed case")
    for r, s in sorted(_involved(ia) & _involved(ib)):
        note("involvement", True, f"{r} {s}")
    for name, x in _measured(ia, ib):
        if name in counting:
            score += x
            alike.append(f"{name}={x:.2f}")
        else:
            recorded["alike"].append(f"{name}={x:.2f}")
    return score, alike, differ, {k: v for k, v in recorded.items() if v}


def compare(target: dict[str, Any], base: dict[str, Any], *,
            below: Callable[[str, str], bool] | None = None, counted: Iterable[str] | None = None) -> dict[str, Any]:
    """The structural match of two abstracts (``memory.case_base.abstract_of``): the mapping, its score, the
    similarity against the self-scores, the candidate inferences and the differences. ``counted``: the attributes of
    a lesion that count (by default those the registry qualifies, ``imaging.attribute_measures``)."""
    counting = _counting(counted)
    options: list[tuple[float, str, str, str, list[str], list[str], dict[str, list[str]]]] = []
    tf, bf = target.get("findings", ()), base.get("findings", ())
    for a in tf:
        for b in bf:
            if _affirmed(a) == _affirmed(b) and _same_concept(a, b, below) and _sites_compatible(a, b):
                s, alike, differ, recorded = _finding_match(a, b, counting)
                options.append((s, "finding", a["id"], b["id"], alike, differ, recorded))
    for kind, key, items_t, items_b in (
            ("measurement", lambda m: f"{_lab_key(m)}:{m.get('interpretation')}",
             [m for m in target.get("measurements", ()) if m.get("interpretation")],
             [m for m in base.get("measurements", ()) if m.get("interpretation")]),
            ("medication", _drug_key, target.get("medications", ()), base.get("medications", ())),
            ("present_disease", _disease_key, target.get("present_diseases", ()), base.get("present_diseases", ()))):
        for a in items_t:
            for b in items_b:
                if key(a) == key(b):
                    options.append((1.0, kind, a["id"], b["id"], [], [], {}))
    # the greedy merge: the best correspondences first, each fact in one correspondence at most
    used_t: set[tuple[str, str]] = set()
    used_b: set[tuple[str, str]] = set()
    mapping = []
    for s, kind, ta, ba, alike, differ, recorded in sorted(options, key=lambda o: (-o[0], o[1], o[2], o[3])):
        if (kind, ta) in used_t or (kind, ba) in used_b:
            continue
        used_t.add((kind, ta))
        used_b.add((kind, ba))
        mapping.append({"kind": kind, "new": ta, "confirmed": ba, "score": round(s, 4), "alike": alike,
                        "differ": differ, **({"recorded": recorded} if recorded else {})})
    score = sum(m["score"] for m in mapping)
    selfs = _self_score(target, counting) + _self_score(base, counting)
    mapped_b = {m["confirmed"] for m in mapping}

    # what the confirmed case has and the new case does not: neither affirmed nor denied (to look for), or the
    # opposite (a difference)
    t_findings = {}
    for a in tf:
        t_findings.setdefault(_finding_key(a), []).append(a)
    t_labs = {}
    for m in target.get("measurements", ()):
        t_labs.setdefault(_lab_key(m), []).append(m)
    to_look_for, differences = [], []
    for b in bf:
        if b["id"] in mapped_b or _finding_key(b) in ("", "w:"):
            continue
        same = [a for a in t_findings.get(_finding_key(b), ()) if _sites_compatible(a, b)]
        if not same and below and b.get("concept"):
            same = [a for a in tf if a.get("concept") and _same_concept(a, b, below) and _sites_compatible(a, b)]
        if not same:
            to_look_for.append({"kind": "finding", "confirmed": b["id"], "concept": b.get("concept", ""),
                                "words": b.get("words") or b.get("name", ""), "site": b.get("site", ""),
                                "polarity": b.get("polarity", "")})
        elif all(_affirmed(a) != _affirmed(b) for a in same):
            differences.append({"kind": "finding", "confirmed": b["id"], "new": same[0]["id"],
                                "words": b.get("words") or b.get("name", ""),
                                "differ": f"{'affirmed' if _affirmed(b) else 'negated'} in the confirmed case, "
                                          f"{'affirmed' if _affirmed(same[0]) else 'negated'} in the new one"})
    for b in base.get("measurements", ()):
        if b["id"] in mapped_b or not b.get("interpretation"):
            continue
        same = t_labs.get(_lab_key(b), [])
        if not same:
            to_look_for.append({"kind": "measurement", "confirmed": b["id"], "analyte": b.get("analyte", ""),
                                "code": b.get("code", ""), "interpretation": b["interpretation"]})
        elif all(a.get("interpretation") != b["interpretation"] for a in same):
            differences.append({"kind": "measurement", "confirmed": b["id"], "new": same[0]["id"],
                                "words": b.get("analyte", ""),
                                "differ": f"{b['interpretation']} in the confirmed case, "
                                          f"{same[0].get('interpretation') or 'not read'} in the new one"})
    for m in mapping:
        for d in m["differ"]:
            differences.append({"kind": m["kind"], "confirmed": m["confirmed"], "new": m["new"], "differ": d})
    return {"score": round(score, 4), "similarity": round(2 * score / selfs, 4) if selfs else 0.0,
            "mapping": mapping, "to_look_for": to_look_for, "differences": differences}


def similar(graph: cg.CaseGraph, base: CaseBase | Iterable[ConfirmedCase] | None, *,
            below: Callable[[str, str], bool] | None = None, besides: str = "",
            counted: Iterable[str] | None = None) -> dict[str, Any]:
    """The confirmed cases most similar to the case of ``graph``, by MAC/FAC. ``besides``: the stored key of a case
    to leave out (by default the case itself, when the base holds its secret). ``counted``: the attributes of a
    lesion that count (by default those the registry qualifies)."""
    counting = _counting(counted)
    if base is None:
        return {"status": "no_case_base_configured"}
    if isinstance(base, CaseBase):
        if not besides and base.secret:
            besides = base.key_of(graph.case_id)
        records = list(base.retrievable(besides=besides))
    else:
        records = [r for r in base if r.retrieved and r.case != besides]
    rule = {"method": "MAC/FAC (Forbus, Gentner & Law, Cognitive Science 1995)", "within": WITHIN,
            "lesion_attributes_counted": sorted(counting),
            "lesion_attributes_registry": "data/imaging/attribute_measures.json"}
    if not records:
        return {"status": "empty_case_base", "rule": rule}
    target = abstract_of(graph, keep_ids=True)
    tv = content(target, counting)
    called = _within([(cosine(tv, content(r.facts, counting)), r) for r in records])
    chosen = _within([(c["similarity"], (cos, r, c)) for cos, r in called
                      for c in [compare(target, r.facts, below=below, counted=counting)]])
    ids = {item["id"]: item.get("fact", item["id"]) for kind in ("findings", "measurements", "medications")
           for item in target.get(kind, ())}
    out = []
    for _, (cos, r, c) in chosen:
        for m in c["mapping"]:
            m["new"] = ids.get(m["new"], m["new"])
        for d in c["differences"]:
            if "new" in d:
                d["new"] = ids.get(d["new"], d["new"])
        out.append({"case": r.case, "origin": r.origin, "basis": r.basis, "diagnoses": [dict(d) for d in r.diagnoses],
                    "content_similarity": round(cos, 4), **c})
    return {"status": "ran" if out else "no_similar_case", "rule": rule,
            "base": {"retrievable": len(records)}, "called": len(called), "chosen": out}


__all__ = ["WITHIN", "compare", "content", "cosine", "similar"]
