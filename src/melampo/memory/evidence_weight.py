"""How what the sources state becomes a weight (21-24 November 2026; one module since 30 December 2026).

The review of the literature (``scripts/disease_review.py``) and the memory of the evidence (``evidence_memory``)
weigh by the same functions: no model decides a weight, it is computed from what the sources measured, by the order
of strength fixed before the first run (``scripts/disease_frequencies.py``: the method and its reasons).

**A study counts once** (30 December 2026). A source is a publication; a study is what was done on the patients, and
several publications may tell of the same one. Two publications of one study are not two confirmations: every count
of independent sources is a count of studies (``study_of``), and of the publications of one study that measure the
same thing the one on the most patients is weighed. (LLMs asked to weigh evidence count them twice even when they
recognise that the study is the same: arXiv 2610.23721.)
"""

from __future__ import annotations

import json
import math
from typing import Any

from . import disease_profiles as dp

READERS = 2                     # a measure weighs when both interpreters read it

STRONG = ("strong", "markedly", "highly", "greatly", "very", "most")


def study_of(citation: dict[str, Any]) -> str:
    """The study a citation tells of: the one it names (``study``: a trial's registration, or what a person wrote),
    otherwise the publication itself."""
    return str(citation.get("study") or "") or dp.source_key(citation)


def one_per_study(measures: list[dict]) -> list[dict]:
    """Of the publications of one study that measure the same thing (the same fields, in the same setting), the one
    on the most patients; the others stay citations of it."""
    def patients(m: dict) -> float:
        return float((m.get("with_disease") or {}).get("total") or m.get("patients") or 0)

    def fields(m: dict) -> tuple:
        return tuple(k for k in ("with_disease", "sensitivity", "specificity", "lr_positive", "lr_negative", "verbal")
                     if k in m)

    kept: dict[tuple, dict] = {}
    for m in measures:
        study = str((m.get("source") or {}).get("study") or "")
        key = (study, m.get("setting"), fields(m)) if study else (id(m),)
        have = kept.get(key)
        if have is None:
            kept[key] = m
        elif source_of(have) != source_of(m):
            most, other = (m, have) if patients(m) > patients(have) else (have, m)
            kept[key] = {**most, "same_study": sorted({*have.get("same_study", []), source_of(other)})}
        else:
            kept[(id(m),)] = m
    return list(kept.values())


def pool(pairs: list[tuple[float, float]]) -> dict | None:
    """Random-effects pooled proportion (DerSimonian-Laird, logit scale) of (events, total); 0.5 added only to a
    study with no event or all events."""
    pairs = [(x, n) for x, n in pairs if n and n > 0]
    if not pairs:
        return None
    ys, vs = [], []
    for x, n in pairs:
        # the 0.5 correction only where a study has 0 or all events (its logit is otherwise infinite)
        x0, n0 = (x + 0.5, n + 1.0) if x <= 0 or x >= n else (x, n)
        ys.append(math.log(x0 / (n0 - x0)))
        vs.append(1 / x0 + 1 / (n0 - x0))
    w = [1 / v for v in vs]
    fixed = sum(wi * yi for wi, yi in zip(w, ys)) / sum(w)
    q = sum(wi * (yi - fixed) ** 2 for wi, yi in zip(w, ys))
    k = len(pairs)
    c = sum(w) - sum(wi * wi for wi in w) / sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    wr = [1 / (v + tau2) for v in vs]
    mean = sum(wi * yi for wi, yi in zip(wr, ys)) / sum(wr)
    se = math.sqrt(1 / sum(wr))
    inv = lambda t: 1 / (1 + math.exp(-t))  # noqa: E731
    return {"value": round(inv(mean), 4), "ci": [round(inv(mean - 1.96 * se), 4), round(inv(mean + 1.96 * se), 4)],
            "studies": k, "patients": int(sum(n for _, n in pairs)),
            "i2": round(max(0.0, (q - (k - 1)) / q), 3) if k > 1 and q > 0 else 0.0}


def weigh(measures: list[dict]) -> dict:
    """The weight of one manifestation from its accepted measures, by the order of strength fixed before the run."""
    out: dict = {}
    by_setting: dict[str, list[dict]] = {}
    for m in measures:
        if any(k in m for k in ("sensitivity", "specificity", "lr_positive", "lr_negative")):
            by_setting.setdefault(m["setting"], []).append(m)
    if by_setting:
        strata = {}
        for setting, ms in by_setting.items():
            pooled = [m for m in ms if m["pooled"] or m["design"] == "meta_analysis"]
            if pooled:
                best = max(pooled, key=lambda m: m.get("patients") or 0)
                acc = {k: best[k] for k in ("sensitivity", "specificity", "lr_positive", "lr_negative") if k in best}
                acc.update(design="meta_analysis", studies=None, patients=best.get("patients"))
            else:
                acc = {"design": "pooled_studies" if len(ms) > 1 else ms[0]["design"]}
                for k in ("sensitivity", "specificity"):
                    pairs = [(m[k] * m["patients"], m["patients"]) for m in ms if k in m and m.get("patients")]
                    p = pool(pairs)
                    if p:
                        acc[k], acc[f"{k}_ci"], acc["studies"], acc["patients"] = (p["value"], p["ci"], p["studies"],
                                                                                    p["patients"])
                        acc[f"{k}_i2"] = p["i2"]
                    elif any(k in m for m in ms):
                        acc[k] = next(m[k] for m in ms if k in m)
                for k in ("lr_positive", "lr_negative"):
                    if k in acc or ("sensitivity" in acc and "specificity" in acc):
                        continue
                    vals = [m[k] for m in ms if k in m]
                    if vals:
                        acc[k] = sorted(vals)[len(vals) // 2]         # the median of the studies' ratios
            acc["setting"] = setting
            acc["comparator"] = next((m["comparator"] for m in ms if m["comparator"]), "")
            acc["sources"] = [m["source"] for m in ms][:6]
            strata[setting] = acc
        main = max(strata.values(), key=lambda a: a.get("patients") or 0)
        out["accuracy"] = {**main, "other_settings": [s for s in strata if s != main["setting"]]}
    freq = [((m["with_disease"]["count"], m["with_disease"]["total"]) if "count" in m.get("with_disease", {}) else
             (m["with_disease"]["proportion"] * m["with_disease"]["total"], m["with_disease"]["total"]))
            for m in measures if m.get("with_disease") and (m["with_disease"].get("total"))]
    freq += [(m["sensitivity"] * m["patients"], m["patients"]) for m in measures
             if "sensitivity" in m and m.get("patients") and not m.get("with_disease")]
    p = pool(freq)
    if p:
        out["frequency"], out["frequency_ci"] = p["value"], p["ci"]
        out["frequency_basis"] = "pooled_studies" if p["studies"] > 1 else "one_study"
        out["frequency_studies"], out["frequency_patients"], out["frequency_i2"] = p["studies"], p["patients"], p["i2"]
    elif any("verbal" in m for m in measures):
        v = [m["verbal"] for m in measures if "verbal" in m]
        f = sorted(x["frequency"] for x in v)[len(v) // 2]
        out["frequency"], out["frequency_basis"], out["verbal_words"] = f, "verbal", sorted({x["word"] for x in v})
    return out


def source_of(m: dict) -> str:
    src = m.get("source") or {}
    return str(src.get("pmcid") or src.get("pmid") or src.get("doi") or src.get("id") or src.get("title") or "")


def numbers_of(m: dict) -> dict:
    wd = m.get("with_disease") or {}
    out = {k: m.get(k) for k in ("sensitivity", "specificity", "lr_positive", "lr_negative")}
    out.update(count=wd.get("count"), total=wd.get("total"), proportion=wd.get("proportion"),
               verbal=(m.get("verbal") or {}).get("class"))
    return {k: v for k, v in out.items() if v is not None}


def agreed_measures(measures: list[dict], readers_needed: int = READERS) -> list[dict]:
    """The measures both interpreters read in the same source with the same numbers, one each (a measure one
    interpreter alone read stays a citation, a doubt); a source whose agreed results for one manifestation differ
    (not one contained in another) weighs nothing for it: which result is the manifestation's is a doubt."""
    groups: dict[tuple, list[dict]] = {}
    for m in measures:
        groups.setdefault((source_of(m), json.dumps(numbers_of(m), sort_keys=True)), []).append(m)
    agreed_: dict[str, list[dict]] = {}
    for (src, _), g in groups.items():
        readers = sorted({x.get("reader") for x in g if x.get("reader")})
        if len(readers) < readers_needed:
            continue
        first = {**g[0], "readers": readers,
                 "also_stated": sorted({x["quote"] for x in g[1:]} - {g[0]["quote"]})}
        agreed_.setdefault(src, []).append(first)
    out = []
    for src, ms in agreed_.items():
        widest = [m for m in ms if not any(numbers_of(m).items() < numbers_of(o).items() for o in ms)]
        if len(widest) == 1:
            out.append(widest[0])
    return out


def agreed_directions(records: list[dict], readers_needed: int = READERS) -> tuple[list[dict], int]:
    """The statements of direction both interpreters read in the same source (one per source), and how many were
    read by one alone."""
    by: dict[tuple, set] = {}
    words: dict[tuple, str] = {}
    for m in records:
        d = m.get("direction")
        if not d:
            continue
        k = (source_of(m), d["when"], d["effect"])
        by.setdefault(k, set()).add(m.get("reader") or "")
        words[k] = " ".join(sorted(set((words.get(k, "") + " " + d.get("words", "")).split())))
    agreed_ = [{"when": k[1], "effect": k[2], "words": words[k]} for k, rd in by.items()
               if len(rd - {""}) >= readers_needed]
    return agreed_, sum(1 for rd in by.values() if len(rd - {""}) < readers_needed)


def direction_summary(directions: list[dict]) -> dict:
    """(B) The statements of direction of one manifestation: for present and for absent, the effect all sources
    agree on, with how many said it and whether any said it strongly; sources that disagree leave a doubt."""
    out: dict = {}
    for when in ("present", "absent"):
        said = [d for d in directions if d["when"] == when]
        if not said:
            continue
        effects = {d["effect"] for d in said}
        out[when] = {"effect": effects.pop() if len(effects) == 1 else "doubt", "sources": len(said),
                     "strong": any(w in d["words"] for d in said for w in STRONG)}
    return out


def dedupe(measures: list[dict]) -> list[dict]:
    """(D) A result stated more than once in one article, with the same numbers, counts once; every sentence stays
    a citation of the one kept."""
    out: dict[str, dict] = {}
    for m in measures:
        src = m.get("source") or {}
        wd = m.get("with_disease") or {}
        key = json.dumps([src.get("pmcid") or src.get("pmid") or src.get("doi") or src.get("title") or "",
                          *(m.get(k) for k in ("sensitivity", "specificity", "lr_positive", "lr_negative")),
                          wd.get("count"), wd.get("total"), wd.get("proportion")], sort_keys=True)
        if key in out:
            out[key].setdefault("also_stated", []).append(m["quote"])
        else:
            out[key] = dict(m)
    return list(out.values())


def for_weights(measures: list[dict], names: list[str]) -> list[dict]:
    """(C) Only what compares patients with the disease against patients without it weighs the diagnosis: a
    comparison between forms of the same disease (complicated against uncomplicated) does not."""
    kept = []
    for m in measures:
        if m.get("compares") == "forms_of_the_disease":
            continue
        comparator = dp.norm(m.get("comparator", ""))
        if comparator and any(dp.norm(n) in comparator for n in names) and "without" not in comparator \
                and "non " not in comparator and "no " not in f" {comparator} ":
            continue
        kept.append(m)
    return kept


__all__ = ["READERS", "agreed_directions", "agreed_measures", "dedupe", "direction_summary", "for_weights",
           "numbers_of", "one_per_study", "pool", "source_of", "study_of", "weigh"]
