"""The bench of the comparison of lesions (29 November 2026): does what the imaging interpreter reads of a lesion
agree with the experts, stay the same when the same lesion is scanned again, and find similar lesions?

The comparison of cases (``reasoning.case_analogy``, MAC/FAC) counts an attribute of a lesion only when its
agreement with experts is measured (``imaging.attribute_measures``). This bench makes those measures, on public
data only, offline, without any model call:

1. **Agreement with experts, as a fifth reader** (LIDC-IDRI, four readers per nodule). For each attribute, on each
   nodule, our value is set beside the readers': their ratings read as our categories (``data/imaging/
   lidc_ratings.json``: texture as composition, calcification as the calcium flag; margins are not read on the
   image since 8 December 2026), or the same attribute read by the same code on each reader's contour (host,
   zone, the structures involved, the density bands, the shape, the volume). Our reading is *like a reader* when its
   disagreement with the readers is not beyond the disagreement of the worst reader with the others (the criterion
   of the LIDC probe, 28-29 October 2026): for a category, our value against the value most readers give, against
   each reader's against the value most of the others give; for a set, the same with the pairs most readers give
   and the Jaccard distance; for a measure, our distance from the readers' mean against each reader's distance from
   the mean of the others. Four outcomes per nodule: like a reader, unlike, abstained (we give no value: a contour
   under 8 mm), not judged (fewer than two readers give one). The nodules on which every reader gives the same
   value are counted apart (``concordant``, 8 December 2026): only there can a difference be an error. Each result
   comes out in the format of a measure of the registry, with ``qualifies`` computed by its rule; it is copied into
   the registry by hand, with its source.
2. **Retrieval by diagnosis** (LIDC-IDRI patients with a diagnosis: benign, primary lung cancer, metastatic): each
   lesion against the others with the similarity of ``case_analogy.compare``, for the attributes that count today,
   for all of them, and for each alone. The rank of the first lesion with the same diagnosis counts ties against it
   (the conservative reading); R@1, R@3, MRR, the Wilson interval of R@1 and the chance level (the share of lesions
   with the same diagnosis among the others).
3. **The same lesion scanned again** (RIDER Lung CT: two CTs fifteen minutes apart, same protocol): re-identification
   (the second scan of the same lesion among the second scans of all), triplets (same lesion against another
   patient's, with the margin), and the repeatability of each attribute: the share read the same for a category; for
   a measure the within-subject standard deviation and the repeatability coefficient 2.77 s_w (Bland & Altman,
   "Measurement error", BMJ 1996;313:744), for the volume the within-subject coefficient of variation, and Lin's
   concordance correlation coefficient (the lowest of the components of a measure), as a measure of kind
   ``repeatability`` of the registry.

Nothing here runs in the diagnostic flow: the flow reads only the registry the measures are copied into.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ..clinical import case_graph as cg
from ..imaging import attribute_measures as am
from ..reasoning import case_analogy as ca
from ..utils.bounds import wilson_interval

RATINGS = Path(__file__).resolve().parents[3] / "data" / "imaging" / "lidc_ratings.json"
LIKE, UNLIKE, ABSTAINED, NOT_JUDGED = "like_a_reader", "unlike", "abstained", "not_judged"
REPEATABILITY_FACTOR = 2.77          # Bland & Altman 1996: 1.96 * sqrt(2), the repeatability coefficient over s_w
DIAGNOSIS_CODES = {"1": "benign", "2": "primary_lung_cancer", "3": "metastatic"}   # TCIA LIDC diagnosis data; 0 unknown
_MAX_EXAMPLES = 10


def _interval(successes: int, total: int) -> list[float]:
    return [round(x, 4) for x in wilson_interval(successes, total)] if total else []


# -- what an abstract says of an attribute ------------------------------------------------------------------------
def value_of(image: dict[str, Any] | None, attribute: str) -> Any:
    """The value of one attribute in an image abstract (``memory.case_base.image_abstract``); None when not read."""
    if not image:
        return None
    d, p, s = (image.get("density") or {}), (image.get("position") or {}), (image.get("shape") or {})
    if attribute in ("composition", "relative"):
        return d.get(attribute) or None
    if attribute in ("zone", "host"):
        return p.get(attribute) or None
    if attribute.startswith("flag:"):
        return attribute[5:] in (d.get("flags") or ()) if d.get("units") == "HU" else None
    if attribute == "involvement":
        pairs = {(i["relation"], i["structure"]) for i in image.get("involvement") or ()}
        return frozenset(pairs) if pairs else None
    if attribute == "density_bands":
        return dict(d["bands"]) if d.get("units") == "HU" and d.get("bands") else None
    if attribute == "shape":
        shape = {k: float(s[k]) for k in ("sphericity", "elongation", "flatness") if s.get(k) is not None}
        return shape or None
    if attribute == "volume":
        return float(s["volume_mm3"]) if s.get("volume_mm3") else None
    raise KeyError(attribute)


# -- the readers' ratings read as our categories ------------------------------------------------------------------
def load_ratings(path: Path | str = RATINGS) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rated(rating: dict[str, Any], attribute: str, table: dict[str, Any]) -> Any:
    """One reader's rating of a nodule, read as our value of ``attribute`` (None: no judgement)."""
    entry = table["attributes"][attribute]
    raw = rating.get(entry["rating"])
    if raw is None:
        return None
    value = entry["ours"].get(str(int(raw)))
    return None if value == "" else value


# -- the fifth reader ---------------------------------------------------------------------------------------------
def _most(values: list[Any]) -> set[Any]:
    counts = Counter(values)
    top = max(counts.values())
    return {v for v, n in counts.items() if n == top}


def as_a_reader_category(ours: Any, readers: list[Any]) -> str:
    """Our category against the readers': like a reader when it is a value most of them give, or when a reader
    also gives a value most of the others do not."""
    given = [v for v in readers if v is not None]
    if len(given) < 2:
        return NOT_JUDGED
    if ours is None:
        return ABSTAINED
    if ours in _most(given):
        return LIKE
    worst = any(v not in _most(given[:i] + given[i + 1:]) for i, v in enumerate(given))
    return LIKE if worst else UNLIKE


def _jaccard_distance(a: frozenset, b: frozenset) -> float:
    union = a | b
    return 1.0 - len(a & b) / len(union) if union else 0.0


def _most_pairs(sets: list[frozenset]) -> frozenset:
    """The pairs more than half of the sets hold."""
    counts = Counter(x for s in sets for x in s)
    return frozenset(x for x, n in counts.items() if n > len(sets) / 2)


def as_a_reader_set(ours: frozenset | None, readers: list[frozenset | None]) -> str:
    given = [v for v in readers if v is not None]
    if len(given) < 2:
        return NOT_JUDGED
    if ours is None:
        return ABSTAINED
    mine = _jaccard_distance(ours, _most_pairs(given))
    worst = max(_jaccard_distance(v, _most_pairs(given[:i] + given[i + 1:])) for i, v in enumerate(given))
    return LIKE if mine <= worst else UNLIKE


def _mean_number(values: list[float]) -> float:
    return sum(values) / len(values)


def _mean_dict(values: list[dict[str, float]]) -> dict[str, float]:
    keys = set().union(*values)
    return {k: sum(v.get(k, 0.0) for v in values) / len(values) for k in keys}


def _mean_shape(values: list[dict[str, float]]) -> dict[str, float]:
    keys = set().union(*values)
    return {k: _mean_number([v[k] for v in values if k in v]) for k in keys}


def _shape_distance(a: dict[str, float], b: dict[str, float]) -> float:
    shared = [k for k in a if k in b]
    return sum(abs(a[k] - b[k]) for k in shared) / len(shared) if shared else 1.0


def _bands_distance(a: dict[str, float], b: dict[str, float]) -> float:
    return 1.0 - sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in set(a) | set(b))


MEASURES: dict[str, tuple[Callable[[list[Any]], Any], Callable[[Any, Any], float]]] = {
    "volume": (_mean_number, lambda a, b: abs(a - b)),
    "shape": (_mean_shape, _shape_distance),
    "density_bands": (_mean_dict, _bands_distance),
}


def as_a_reader_measure(ours: Any, readers: list[Any], attribute: str) -> str:
    """Our distance from the readers' mean against each reader's distance from the mean of the others."""
    given = [v for v in readers if v is not None]
    if len(given) < 2:
        return NOT_JUDGED
    if ours is None:
        return ABSTAINED
    mean, distance = MEASURES[attribute]
    mine = distance(ours, mean(given))
    worst = max(distance(v, mean(given[:i] + given[i + 1:])) for i, v in enumerate(given))
    return LIKE if mine <= worst else UNLIKE


def as_a_reader(ours: Any, readers: list[Any], attribute: str) -> str:
    if attribute in MEASURES:
        return as_a_reader_measure(ours, readers, attribute)
    if attribute == "involvement":
        return as_a_reader_set(ours, readers)
    return as_a_reader_category(ours, readers)


# -- 1. agreement with the experts --------------------------------------------------------------------------------
def readers_of(row: dict[str, Any], attribute: str, table: dict[str, Any]) -> tuple[str, list[Any]]:
    """Where the readers' values of an attribute come from for one nodule, and the values (one per reader)."""
    if attribute in table["attributes"]:
        entry = table["attributes"][attribute]
        rating = entry["rating"] if isinstance(entry["rating"], str) else "+".join(entry["rating"])
        return f"ratings:{rating}", [rated(r, attribute, table) for r in row.get("ratings") or ()]
    if attribute in table["from_the_readers_contours"]:
        return "readers_contours", [value_of(i, attribute) for i in row.get("readers_image") or ()]
    return "", []


def attribute_agreement(rows: Iterable[dict[str, Any]], *, held_out: bool, prompt: str = "prompt",
                        data: str = "", date: str = "", source: str = "", table: dict[str, Any] | None = None,
                        registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """For each attribute of the registry, the fifth-reader outcome on each nodule and the measure it makes."""
    table = table or load_ratings()
    registry = registry or am.load()
    rows = [r for r in rows if not r.get("error")]
    out: dict[str, Any] = {}
    for attribute in registry["attributes"]:
        if attribute in table["not_in_lidc"]:
            out[attribute] = {"reference": "", "note": "no reader judgement of it in LIDC-IDRI"}
            continue
        counts: Counter = Counter()
        concordant: Counter = Counter()
        experts, unlike = 0, []
        reference = ""
        by: dict[str, Counter] = {}
        categorical = attribute not in MEASURES and attribute != "involvement"
        for row in rows:
            reference, values = readers_of(row, attribute, table)
            ours = value_of((row.get(prompt) or {}).get("image"), attribute)
            outcome = as_a_reader(ours, values, attribute)
            counts[outcome] += 1
            given = [v for v in values if v is not None]
            if categorical and outcome in (LIKE, UNLIKE) and given:
                # the category most readers give (ties: each of them)
                for c in _most(given):
                    by.setdefault(str(c), Counter())[outcome] += 1
            if outcome in (LIKE, UNLIKE) and (not categorical or len(set(map(str, given))) == 1):
                # every reader gives the same value (a measure: every lesion judged): there a difference can be an
                # error; for a category, like means our value is theirs
                concordant[LIKE if (not categorical or ours in given) else UNLIKE] += 1
            experts = max(experts, sum(v is not None for v in values))
            if outcome == UNLIKE and len(unlike) < _MAX_EXAMPLES:
                unlike.append(row.get("id"))
        judged = counts[LIKE] + counts[UNLIKE]
        measure = {"date": date, "data": data, "reference": reference, "experts": experts, "lesions": judged,
                   LIKE: counts[LIKE], "held_out": held_out, "source": source,
                   "concordant": {"lesions": concordant[LIKE] + concordant[UNLIKE], LIKE: concordant[LIKE]}}
        entry = table["attributes"].get(attribute, {})
        issue = entry.get("reference_issue")
        # an issue of one part of the data (the pilot release) does not touch a selection outside it
        outside = entry.get("issue_only_in") == "pilot" and rows and all(r.get("pilot") is False for r in rows)
        if issue and not outside:
            measure["reference_issue"] = issue
        if categorical:
            measure["categorical"] = True
            measure["by_category"] = {c: {"lesions": n[LIKE] + n[UNLIKE], LIKE: n[LIKE]} for c, n in sorted(by.items())}
        out[attribute] = {**measure, UNLIKE: counts[UNLIKE], ABSTAINED: counts[ABSTAINED],
                          NOT_JUDGED: counts[NOT_JUDGED],
                          "share": round(counts[LIKE] / judged, 4) if judged else None,
                          "share_ci": _interval(counts[LIKE], judged), "unlike_examples": unlike,
                          "qualifies": am.qualifies(measure, registry["rule"]), "measure": measure}
    return out


# -- 2. retrieval by diagnosis ------------------------------------------------------------------------------------
def lesion_case(image: dict[str, Any]) -> dict[str, Any]:
    """One lesion as a case abstract, to compare lesions with the comparison of cases itself."""
    return {"findings": [{"id": "f1", "concept": "lesion", "site": "", "polarity": cg.AFFIRMED, "image": image}]}


def _similarities(items: list[dict[str, Any]], counted: frozenset[str]) -> list[list[float]]:
    cases = [lesion_case(i["image"]) for i in items]
    n = len(cases)
    sims = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sims[i][j] = sims[j][i] = ca.compare(cases[i], cases[j], counted=counted)["similarity"]
    return sims


def _rank(scores: list[float], targets: set[int], others: set[int]) -> int:
    """The rank of the best target, counting every non-target that scores as much or more (ties against it)."""
    best = max(scores[j] for j in targets)
    return 1 + sum(1 for j in others if j not in targets and scores[j] >= best)


def retrieval_by_label(items: list[dict[str, Any]], counted: Iterable[str]) -> dict[str, Any]:
    """Each item (``id``, ``label``, ``image``) against the others: is the most similar one of the same label?"""
    counted = frozenset(counted)
    sims = _similarities(items, counted)
    hits1 = hits3 = 0
    reciprocal = chance = 0.0
    n = 0
    for i, item in enumerate(items):
        others = {j for j in range(len(items)) if j != i}
        targets = {j for j in others if items[j]["label"] == item["label"]}
        if not targets or not others:
            continue
        rank = _rank(sims[i], targets, others)
        n += 1
        hits1 += rank == 1
        hits3 += rank <= 3
        reciprocal += 1 / rank
        chance += len(targets) / len(others)
    if not n:
        return {"n": 0}
    ci = _interval(hits1, n)
    return {"n": n, "recall_at_1": round(hits1 / n, 4), "recall_at_1_ci": ci, "recall_at_3": round(hits3 / n, 4),
            "mrr": round(reciprocal / n, 4), "chance_at_1": round(chance / n, 4),
            "above_chance": bool(ci and ci[0] > chance / n)}


def retrieval_ablation(items: list[dict[str, Any]], registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Retrieval with the attributes that count today, with all of them, and with each alone."""
    registry = registry or am.load()
    names = list(registry["attributes"])
    today = frozenset(n for n, s in _status(registry).items() if s)
    runs = {"counted_today": today, "all": frozenset(names)}
    runs |= {f"only:{n}": frozenset({n}) for n in names}
    return {name: {"attributes": sorted(c), **retrieval_by_label(items, c)} for name, c in runs.items()}


def _status(registry: dict[str, Any]) -> dict[str, bool]:
    rule = registry["rule"]
    return {n: any(am.qualifies(m, rule) for m in e.get("measures", ())) for n, e in registry["attributes"].items()}


# -- 3. the same lesion scanned again -----------------------------------------------------------------------------
def reidentification(pairs: list[dict[str, Any]], counted: Iterable[str]) -> dict[str, Any]:
    """The second scan of each lesion among the second scans of all (``pairs``: ``id``, ``a``, ``b``), and the
    triplets same lesion / another patient's lesion with their margins."""
    counted = frozenset(counted)
    first = [lesion_case(p["a"]) for p in pairs]
    second = [lesion_case(p["b"]) for p in pairs]
    hits1 = 0
    reciprocal = 0.0
    margins, failures = [], []
    for i in range(len(pairs)):
        scores = [ca.compare(first[i], second[j], counted=counted)["similarity"] for j in range(len(pairs))]
        rank = 1 + sum(1 for j, s in enumerate(scores) if j != i and s >= scores[i])
        hits1 += rank == 1
        reciprocal += 1 / rank
        for j, s in enumerate(scores):
            if j != i:
                margins.append(scores[i] - s)
                if scores[i] - s <= 0 and len(failures) < _MAX_EXAMPLES:
                    failures.append({"anchor": pairs[i]["id"], "negative": pairs[j]["id"],
                                     "margin": round(scores[i] - s, 4)})
    n = len(pairs)
    if not n:
        return {"n": 0}
    right = sum(1 for m in margins if m > 0)
    return {"n": n, "recall_at_1": round(hits1 / n, 4), "recall_at_1_ci": _interval(hits1, n),
            "mrr": round(reciprocal / n, 4),
            "triplets": {"n": len(margins), "accuracy": round(right / len(margins), 4) if margins else None,
                         "accuracy_ci": _interval(right, len(margins)),
                         "mean_margin": round(sum(margins) / len(margins), 4) if margins else None,
                         "failures": failures}}


def _ccc(xs: list[float], ys: list[float]) -> float | None:
    """Lin's concordance correlation coefficient of paired values (Lin, Biometrics 1989;45:255)."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs) / n
    vy = sum((y - my) ** 2 for y in ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    denominator = vx + vy + (mx - my) ** 2
    return 2 * cov / denominator if denominator > 0 else None


def _components(value: Any) -> dict[str, float]:
    return {"value": float(value)} if isinstance(value, (int, float)) else {k: float(v) for k, v in value.items()}


def repeatability(pairs: list[dict[str, Any]], attributes: Iterable[str], *, date: str = "", data: str = "",
                  source: str = "", registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """How much each attribute changes between two scans of the same lesion, with the measure of kind
    ``repeatability`` it makes for the registry."""
    rule = (registry or am.load())["rule"]
    out: dict[str, Any] = {}
    for attribute in attributes:
        values = [(value_of(p["a"], attribute), value_of(p["b"], attribute)) for p in pairs]
        both = [(a, b) for a, b in values if a is not None and b is not None]
        row: dict[str, Any] = {"pairs": len(both), "missing": len(values) - len(both)}
        if attribute in MEASURES and both:
            _, distance = MEASURES[attribute]
            sw = math.sqrt(sum(distance(a, b) ** 2 for a, b in both) / (2 * len(both)))
            row |= {"within_subject_sd": round(sw, 4), "repeatability_coefficient": round(REPEATABILITY_FACTOR * sw, 4)}
            if attribute == "volume":
                cv = math.sqrt(sum(((a - b) / ((a + b) / 2)) ** 2 for a, b in both) / (2 * len(both)))
                row["within_subject_cv"] = round(cv, 4)
            keys = set.intersection(*(set(_components(a)) & set(_components(b)) for a, b in both))
            cccs = [c for k in sorted(keys)
                    if (c := _ccc([_components(a)[k] for a, _ in both], [_components(b)[k] for _, b in both])) is not None]
            if cccs:
                row["ccc"] = round(min(cccs), 4)
        elif both:
            same = sum(1 for a, b in both if (_jaccard_distance(a, b) == 0 if attribute == "involvement" else a == b))
            row |= {"same": same, "share": round(same / len(both), 4), "share_ci": _interval(same, len(both))}
        measure = {"kind": "repeatability", "date": date, "data": data, "source": source, "pairs": row["pairs"]}
        if "ccc" in row or "share" in row:
            measure[("ccc" if "ccc" in row else "share")] = row.get("ccc", row.get("share"))
        row["measure"] = measure
        row["qualifies"] = am.qualifies(measure, rule)
        out[attribute] = row
    return out


# -- the diagnoses of LIDC-IDRI -----------------------------------------------------------------------------------
def _norm(header: str) -> str:
    return re.sub(r"\s+", " ", str(header)).strip().lower()


def find_column(headers: list[str], *words: str) -> str:
    """The one column whose header holds all ``words``; an error naming the headers when there is none or more."""
    found = [h for h in headers if all(w in _norm(h) for w in words)]
    if len(found) != 1:
        raise ValueError(f"expected one column with {words!r}, found {len(found)}: headers are {headers!r}")
    return found[0]


def read_diagnoses(path: Path | str) -> dict[str, str]:
    """The diagnosis of each patient from TCIA's LIDC-IDRI diagnosis data (CSV, or XLS/XLSX through pandas):
    benign, primary lung cancer or metastatic; unknown (0) is left out."""
    path = Path(path)
    if path.suffix.lower() in (".xls", ".xlsx"):
        import pandas as pd  # only here: the bench reads the TCIA spreadsheet as it is published

        table = pd.read_excel(path, dtype=str)
        headers = [str(c) for c in table.columns]
        rows = table.to_dict("records")
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
    patient = find_column(headers, "patient id")
    diagnosis = find_column(headers, "diagnosis at the patient level")
    out = {}
    for r in rows:
        pid, code = str(r.get(patient) or "").strip(), str(r.get(diagnosis) or "").strip().split(".")[0]
        if pid and code in DIAGNOSIS_CODES:
            out[pid] = DIAGNOSIS_CODES[code]
    if not out:
        raise ValueError(f"no patient with a known diagnosis in {path}")
    return out


# -- the report -----------------------------------------------------------------------------------------------------
def run(lidc: list[dict[str, Any]] | None = None, *, group: str = "", prompt: str = "prompt",
        diagnoses: dict[str, str] | None = None, rider: list[dict[str, Any]] | None = None,
        date: str = "", source: str = "") -> dict[str, Any]:
    registry = am.load()
    report: dict[str, Any] = {"registry_rule": registry["rule"]}
    if lidc is not None:
        report["agreement"] = attribute_agreement(lidc, held_out=group == "verifica", prompt=prompt,
                                                  data=f"LIDC-IDRI, group '{group}' ({len(lidc)} nodules)",
                                                  date=date, source=source, registry=registry)
        if diagnoses:
            items = [{"id": r["id"], "label": diagnoses[r["patient"]], "image": (r.get(prompt) or {}).get("image")}
                     for r in lidc if r.get("patient") in diagnoses and (r.get(prompt) or {}).get("image")]
            report["retrieval_by_diagnosis"] = {"lesions": len(items),
                                                "labels": dict(Counter(i["label"] for i in items)),
                                                "runs": retrieval_ablation(items, registry)}
    if rider is not None:
        counted = frozenset(n for n, s in _status(registry).items() if s)
        report["same_lesion_again"] = {"pairs": len(rider),
                                       "counted_today": reidentification(rider, counted),
                                       "all": reidentification(rider, registry["attributes"]),
                                       "repeatability": repeatability(rider, registry["attributes"])}
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["### Lesion comparison bench", ""]
    if "agreement" in report:
        lines += ["**Agreement with the readers (fifth reader)**", "",
                  ("| attribute | reference | readers | like a reader | unlike | abstained | not judged "
                   "| share (95% CI) | qualifies |"), "|---|---|---|---|---|---|---|---|---|"]
        for name, r in report["agreement"].items():
            if not r.get("reference"):
                lines.append(f"| {name} | {r.get('note', 'none')} | | | | | | | no |")
                continue
            share = "" if r["share"] is None else f"{r['share']:.2f} {r['share_ci']}"
            issue = " (known issue)" if r.get("reference_issue") else ""
            lines.append(f"| {name} | {r['reference']}{issue} | {r['experts']} | {r[LIKE]} | {r[UNLIKE]} | "
                         f"{r[ABSTAINED]} | {r[NOT_JUDGED]} | {share} | {'yes' if r['qualifies'] else 'no'} |")
        lines.append("")
    if "retrieval_by_diagnosis" in report:
        rd = report["retrieval_by_diagnosis"]
        lines += [f"**Retrieval by diagnosis** ({rd['lesions']} lesions: {rd['labels']})", "",
                  "| attributes | n | R@1 (95% CI) | chance | R@3 | MRR |", "|---|---|---|---|---|---|"]
        for name, r in rd["runs"].items():
            if r.get("n"):
                lines.append(f"| {name} | {r['n']} | {r['recall_at_1']:.2f} {r['recall_at_1_ci']} | "
                             f"{r['chance_at_1']:.2f} | {r['recall_at_3']:.2f} | {r['mrr']:.2f} |")
        lines.append("")
    if "same_lesion_again" in report:
        s = report["same_lesion_again"]
        lines += [f"**The same lesion scanned again** ({s['pairs']} pairs)", ""]
        for name in ("counted_today", "all"):
            r = s[name]
            if r.get("n"):
                lines.append(f"- {name}: R@1 {r['recall_at_1']:.2f} {r['recall_at_1_ci']}, triplets "
                             f"{r['triplets']['accuracy']} (mean margin {r['triplets']['mean_margin']})")
        lines += ["", "| attribute | pairs | same / s_w | repeatability coefficient |", "|---|---|---|---|"]
        for name, r in s["repeatability"].items():
            if "share" in r:
                lines.append(f"| {name} | {r['pairs']} | {r['share']:.2f} {r['share_ci']} | |")
            elif "within_subject_sd" in r:
                lines.append(f"| {name} | {r['pairs']} | {r['within_subject_sd']} | {r['repeatability_coefficient']} |")
        lines.append("")
    return "\n".join(lines)


__all__ = ["ABSTAINED", "LIKE", "NOT_JUDGED", "UNLIKE", "as_a_reader", "attribute_agreement", "find_column",
           "lesion_case", "read_diagnoses", "readers_of", "reidentification", "render_markdown", "repeatability",
           "retrieval_ablation", "retrieval_by_label", "run", "value_of"]
