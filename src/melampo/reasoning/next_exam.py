"""The next exam, by the information it is expected to give (15 December 2026): the diagnostic loop.

``case_diagnosis`` ranks the hypothesized and candidate diseases of a case by likelihood ratios. Until today the
exams it proposed were the not-assessed manifestations of the first three diseases, ordered by typicality: a
number chosen by hand, and a list that did not look at which manifestation separates the hypotheses. Here every
manifestation not yet assessed in the patient, of any disease ranked, is weighed by the **expected information
gain** of observing it -- how much, on average, finding it present or absent would lower the uncertainty (Shannon
entropy, in bits) of the posterior over the hypotheses:

    EIG(m) = H(P) - [ P(m present) H(P | present) + P(m absent) H(P | absent) ]

with P the posteriors of ``likelihood_ranking.rank`` and, for each disease, the probability that a patient with it
shows the manifestation: its frequency in that disease's profile (``likelihood_ranking.frequency``), or, when the
profile does not have it, its background frequency across the library -- the same numbers the ranking uses,
clipped the same way. A manifestation every hypothesis shows equally gains nothing and is not proposed; one that
belongs to one of two even hypotheses gains the most (Gorry and Barnett 1968; the same quantity as
``discriminating_tests``, which works on the concept graph of the October path).

**The loop.** The case is read again when the exam's result arrives (the pipeline's ``merge_and_rerun``: the new
document joins the case, the graph is rebuilt, the ranking and these exams computed again). The loop stops by
itself, never by a threshold chosen by hand: when no manifestation left gains information (``stop``:
``nothing_left_to_learn``), or when nothing is left to assess (``nothing_left_to_assess``). The entropy of the
posterior is reported each time, so the course of a case can be followed.

Decision support only: it ranks observations by what they would tell, not by whether they are appropriate for the
patient (cost, risk, burden are a physician's judgement). Only manifestations of the profiles are proposed: nothing
is invented.
"""

from __future__ import annotations

import math
from typing import Any

from ..clinical import case_graph as cg
from . import likelihood_ranking as lr

# an expected gain below this is the rounding of the arithmetic, not information (a numerical tolerance, not a
# clinical threshold)
NUMERICAL_ZERO = 1e-9


def _entropy(p: list[float]) -> float:
    return -sum(x * math.log2(x) for x in p if x > 0)


def _normalise(p: list[float]) -> list[float]:
    total = sum(p)
    return [x / total for x in p] if total > 0 else p


def expected_gain(posterior: list[float], p_present: list[float]) -> tuple[float, float]:
    """The expected information gain, in bits, of observing one manifestation, and the probability it is
    present; ``posterior`` and ``p_present`` by hypothesis, in the same order."""
    present = sum(pi * qi for pi, qi in zip(posterior, p_present))
    if present <= 0 or present >= 1:
        return 0.0, present
    after_present = _normalise([pi * qi for pi, qi in zip(posterior, p_present)])
    after_absent = _normalise([pi * (1 - qi) for pi, qi in zip(posterior, p_present)])
    gain = _entropy(posterior) - (present * _entropy(after_present) + (1 - present) * _entropy(after_absent))
    return max(0.0, gain), present


def next_exams(ranked: list[lr.Ranked], diseases: dict[str, cg.Disease],
               bg: dict[str, float]) -> dict[str, Any]:
    """The manifestations not yet assessed, by expected information gain over the ranked hypotheses."""
    posterior = [r.posterior for r in ranked]
    entropy = _entropy(posterior) if ranked else 0.0
    if len(ranked) < 2:
        return {"entropy_bits": round(entropy, 4), "exams": [],
                "stop": "one_hypothesis" if ranked else "no_hypothesis"}
    # the manifestations to assess, by key: those some ranked disease has not assessed in this patient
    todo: dict[str, cg.Manifestation] = {}
    for r in ranked:
        if "+" in r.disease_id:
            # a pair (17 December 2026): its manifestations' ids are its diseases' own, not unique across them --
            # what is left to assess is read from each of its diseases
            for member in r.disease_id.split("+"):
                d = diseases.get(member)
                for m in (d.manifestations if d is not None else ()):
                    s = d.state_of(m.manifestation_id)
                    if s is None or s.state == cg.NOT_ASSESSED:
                        todo.setdefault(lr._key(m), m)
            continue
        by_id = {m.manifestation_id: m for m in diseases[r.disease_id].manifestations}
        for mid in r.not_assessed:
            m = by_id.get(mid)
            if m is not None:
                todo.setdefault(lr._key(m), m)
    if not todo:
        return {"entropy_bits": round(entropy, 4), "exams": [], "stop": "nothing_left_to_assess"}
    # each manifestation's frequency in each ranked disease, read once (16 December 2026: with the whole library
    # ranked, a search per disease and per manifestation took minutes)
    import numpy as np

    prior = np.asarray(posterior, dtype=float)
    own: dict[str, list[tuple[int, float | None]]] = {}
    for i, r in enumerate(ranked):
        for x in diseases[r.disease_id].manifestations:
            k = lr._key(x)
            if k in todo:
                own.setdefault(k, []).append((i, lr.frequency(x)))

    def bits(v: np.ndarray) -> float:
        v = v[v > 0]
        return float(-(v * np.log2(v)).sum())

    h_prior = bits(prior)
    exams = []
    for key, m in todo.items():
        q = np.full(len(ranked), lr._clip(bg.get(key, lr.BACKGROUND_DEFAULT)))
        shown_by = []
        filled: set[int] = set()
        for i, f in own.get(key, ()):
            if f is not None:
                # a hypothesis of two diseases that both have it: the noisy-OR, as the ranking (17 December 2026)
                q[i] = lr._clip(1 - (1 - q[i]) * (1 - f)) if i in filled else lr._clip(f)
                filled.add(i)
                if ranked[i].words not in shown_by:
                    shown_by.append(ranked[i].words)
        joint = prior * q
        present = float(joint.sum())
        if present <= 0 or present >= 1:
            continue
        absent = prior - joint
        gain = h_prior - (present * bits(joint / present) + (1 - present) * bits(absent / (1 - present)))
        if gain <= NUMERICAL_ZERO:
            continue
        exams.append({"manifestation": m.words, "concept": m.concept.curie if m.concept else "",
                      "region": m.region, "verified_by": m.verified_by, "in_profiles_of": shown_by,
                      "expected_gain_bits": round(gain, 4), "probability_present": round(present, 4)})
    exams.sort(key=lambda e: (-e["expected_gain_bits"], e["manifestation"]))
    return {"entropy_bits": round(entropy, 4), "exams": exams,
            "stop": "" if exams else "nothing_left_to_learn"}


__all__ = ["NUMERICAL_ZERO", "expected_gain", "next_exams"]
