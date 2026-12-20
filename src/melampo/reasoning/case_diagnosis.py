"""The diagnostic path on the case graph (20 November 2026): the profiles, the states, the candidates, the ranking.

The graph of the case (``clinical.case_graph``) holds the patient's facts and the diseases already named; the
profiles (``memory.profile_library``) hold what each disease shows, from the sources. This module joins them, in
the order of "Il grafo del caso":

1. **Profiles to the named diseases.** Each present or hypothesized disease takes its profile's manifestations
   (knowledge, with their citations), found by concept or by name; a disease without a profile stays in the graph
   and says so (``no_profile``): it is not ranked on nothing.
2. **Candidates, from the diagnostic path only.** The candidate branch is empty when the case enters; it is filled
   here, through ``CaseGraph.add_candidate``, each candidate with what proposed it:
   * the rapid part of the intuition engine: the differential the pipeline computes from the findings
     (``proposals``: the concept graph's candidates, ``memory.differential_ranking``), when the library has their
     profile;
   * the lateral part (``reasoning.lateral_intuition``, 28 November 2026): every profile that accounts for an
     observation, and pairs when the best single leaves salient observations unexplained, weighed against the
     whole case, with the diagnoses of the most similar confirmed cases (``reasoning.case_analogy``); only what
     the guard lets through, as a hypothesis to exclude. It replaces the profiles that had
     at least two manifestations present and one unexplained (``MIN_PRESENT``, ``MAX_CANDIDATES``: numbers chosen
     by hand, removed).
3. **The states.** Every manifestation of every disease is present, absent (stated, measured, silent in a covering
   exam), doubtful or not assessed in this patient (``clinical.manifestation_state``).
4. **The ranking.** Hypothesized and candidate diseases are ranked together by likelihood ratios, absences
   included (``reasoning.likelihood_ranking``), the background taken from the whole library; since 28 November 2026
   each observation of the case a disease does not account for weighs as LIRICAL's no match. Present diseases are
   not ranked: they are already established; what they do not explain is what the candidates are for.

What comes back is read manifestation by manifestation: each disease with its contributions; the doubts (principle
of doubt: kept, never resolved here); the exams to propose, by the information each is expected to give over the
ranked hypotheses (``reasoning.next_exam``, 15 December 2026: the diagnostic loop, with its entropy and why it
stops); the findings nothing explains; the version of the knowledge used. Since 28 November
2026 it is the diagnosis of the pipeline (``diagnostic_orchestrator.from_case_diagnosis``); the October path
(``DifferentialEngine``) was removed on 16 December 2026, after the evaluation on published cases.

**The whole library** (16 December 2026). LIRICAL computes a likelihood ratio for every disease of its library; the
candidates here came only from the rapid part (at most 8, a cap set for the speed of the nexus branch) and from what
the lateral guard lets through, and on Phenopacket Store the documented diagnosis was not among them in 66 cases of
84. Now every profile that has a manifestation the case shows -- the same concept, or one the finding is a kind of
(``below``), or the same words for a finding without a code -- enters the ranking as a candidate
(``add_library``), with what matched; the rapid and lateral parts keep their citations where they proposed it.
"""

from __future__ import annotations

import copy
import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import replace as dc_replace
from typing import Any

from ..clinical import case_graph as cg
from ..clinical import manifestation_state as ms
from ..memory.profile_library import ProfileLibrary
from . import lateral_intuition as li
from . import likelihood_ranking as lr
from . import next_exam as nx



_COPIES: dict[int, tuple[cg.Disease, tuple[cg.Manifestation, ...]]] = {}


def _manifestations(profile: cg.Disease) -> list[cg.Manifestation]:
    """A copy of the profile's manifestations, so that nothing of a case reaches the library. The copy is made once
    per profile (16 December 2026: copying the library's manifestations for every candidate of every case took
    most of a case's time); nothing in the diagnostic path changes a manifestation once read."""
    held = _COPIES.get(id(profile))
    if held is None or held[0] is not profile:
        held = (profile, tuple(copy.deepcopy(m) for m in profile.manifestations))
        _COPIES[id(profile)] = held
    return list(held[1])


def _concept_of(profile: cg.Disease) -> cg.Concept | None:
    if profile.concept is not None:
        return profile.concept
    if profile.disease_id.startswith("MONDO:"):
        return cg.Concept("MONDO", profile.disease_id, profile.words)
    return None


def _ids_in_graph(graph: cg.CaseGraph) -> set[str]:
    return {d.concept.curie for d in graph.diseases if d.concept is not None and d.concept.code}


def attach_profiles(graph: cg.CaseGraph, library: ProfileLibrary) -> dict[str, str]:
    """Each present or hypothesized disease without manifestations takes its profile's; returns how each was
    found (``concept``, ``name``) or why not (``no_profile``, ``ambiguous_name``)."""
    how: dict[str, str] = {}
    for disease in graph.diseases:
        if disease.branch == cg.CANDIDATE_DISEASES:
            continue
        profile, found = library.find(concept=disease.concept, words=disease.words)
        how[disease.disease_id] = found
        if profile is None:
            continue
        if not disease.manifestations:
            disease.manifestations = _manifestations(profile)
        if disease.concept is None:
            disease.concept = _concept_of(profile)
    return how


def _candidate(profile: cg.Disease, citation: dict[str, Any]) -> cg.Disease:
    digest = hashlib.sha256(profile.disease_id.encode()).hexdigest()[:12]
    return cg.Disease(disease_id=f"cand:{digest}", branch=cg.CANDIDATE_DISEASES, words=profile.words,
                      origin=cg.DIAGNOSTIC_PATH, concept=_concept_of(profile),
                      manifestations=_manifestations(profile), citations=[citation])


def add_proposed(graph: cg.CaseGraph, library: ProfileLibrary, proposals: Iterable[dict[str, Any]]) -> list[str]:
    """The differential's candidates that have a profile and are not in the graph yet; returns the notes of those
    left out."""
    notes = []
    for rank_, p in enumerate(proposals, 1):
        name = str(p.get("condition") or p.get("name") or p.get("disease") or "").strip()
        if not name:
            continue
        profile, found = library.find(words=name)
        if profile is None:
            notes.append(f"proposal {name!r}: {found}")
            continue
        concept = _concept_of(profile)
        if concept is not None and concept.curie in _ids_in_graph(graph):
            continue
        graph.add_candidate(_candidate(profile, {"proposed_by": "differential_from_findings", "name": name,
                                                 "rank": rank_,
                                                 "score": p.get("score", p.get("specificity_score"))}))
    return notes


def add_library(graph: cg.CaseGraph, library: ProfileLibrary,
                below: Callable[[str, str], bool] | None = None) -> int:
    """Every profile with a manifestation the case shows, as a candidate (16 December 2026); returns how many were
    added. A finding matches a manifestation by the same concept, by a concept the finding is a kind of (``below``),
    or, without a code, by the same words. Only findings the diagnosis must account for (``to_explain``)."""
    findings = [f for f in graph.findings if cg.to_explain(f)]
    if not findings:
        return 0
    by_code: dict[str, set[str]] = {}
    by_words: dict[str, set[str]] = {}
    for pid, profile in library.profiles.items():
        for m in profile.manifestations:
            if m.concept is not None and m.concept.code:
                by_code.setdefault(m.concept.code, set()).add(pid)
            by_words.setdefault(" ".join(m.words.lower().split()), set()).add(pid)
    matched: dict[str, list[str]] = {}
    for f in findings:
        code = f.concept.code if f.concept is not None else ""
        hits: set[str] = set()
        if code:
            hits |= by_code.get(code, set())
            if below is not None:
                for term, pids in by_code.items():
                    if term != code and below(code, term):
                        hits |= pids
        else:
            hits |= by_words.get(" ".join(f.words.lower().split()), set())
        for pid in hits:
            matched.setdefault(pid, []).append(f.finding_id)
    in_graph = _ids_in_graph(graph)
    added = 0
    for pid in sorted(matched):
        profile = library.profiles[pid]
        concept = _concept_of(profile)
        if concept is not None and concept.curie in in_graph:
            continue
        graph.add_candidate(_candidate(profile, {"proposed_by": "library", "matched": matched[pid]}))
        added += 1
    return added


def add_lateral(graph: cg.CaseGraph, library: ProfileLibrary, lateral: dict[str, Any]) -> None:
    """The profiles of the hypotheses the lateral part lets through, as candidates: each with what proposed it, what
    it would explain, and that it is a hypothesis to exclude."""
    in_graph = _ids_in_graph(graph)
    for item in lateral.get("accepted", []):
        for pid in item["diseases"]:
            profile = library.profiles.get(pid)
            if profile is None:
                continue
            concept = _concept_of(profile)
            if (concept is not None and concept.curie in in_graph) or pid in in_graph:
                continue
            graph.add_candidate(_candidate(profile, {
                "proposed_by": li.LATERAL, "kind": item["kind"], "from": item["from"],
                "together_with": [d for d in item["diseases"] if d != pid],
                "explains_salient": item["explains_salient"], "similar_cases": item.get("similar_cases", []),
                "energy": item["energy"],
                "delta_energy": item["delta_energy"], "insight": item["insight"], "status": item["status"]}))
            in_graph = _ids_in_graph(graph) | {pid}


# (20 December 2026) the opposite direction: a patient's finding in words only takes the code of the one manifestation
# of the first 20 hypotheses whose name or synonym it is, and the ranking is computed again once. case-label-bench on
# corpora not seen, pools of 500 codes: 2 wrong or false in 826 codes, 95% upper bound 0.76%, under the 2% fixed
# before (VALIDATION, "The case's own labels").
CASE_LABELS_FINDINGS = True
FIRST_HYPOTHESES = 20


def code_findings(graph: cg.CaseGraph, first: Iterable[cg.Disease],
                  below: Callable[[str, str], bool] | None) -> list[dict[str, str]]:
    """Each finding of the case with words only takes the code of the one manifestation of ``first`` it names (its
    words the name or a synonym of that code); the fact keeps its words and says where the code came from."""
    labels = getattr(below, "labels", None)
    if not CASE_LABELS_FINDINGS or labels is None:
        return []
    owner: dict[str, set[str]] = {}
    for d in first:
        for m in d.manifestations:
            if m.concept is not None and m.concept.code:
                for k in labels(m.concept.curie):
                    owner.setdefault(k, set()).add(m.concept.curie)
    coded = []
    for f in graph.findings:
        if f.concept is None:
            hits = owner.get(label_key(f.words), set())
            if len(hits) == 1:
                code = next(iter(hits))
                f.concept = cg.Concept("HPO" if code.startswith("HP:") else code.split(":", 1)[0], code)
                f.details["concept_from"] = "case_labels: a manifestation of the first hypotheses"
                coded.append({"finding": f.finding_id, "words": f.words, "code": code})
    return coded


def diagnose(graph: cg.CaseGraph, library: ProfileLibrary, *, proposals: Iterable[dict[str, Any]] = (),
             below: Callable[[str, str], bool] | None = None, case_base: Any = None) -> dict[str, Any]:
    """The diagnostic path on one case's graph; the graph is completed in place (profiles, candidates, states).
    ``case_base``: the confirmed cases (``memory.case_base.CaseBase``) the case is compared with, or None.
    A finding with words only (20 December 2026): a first pass on a copy gives the first hypotheses, the finding
    takes the code of the one manifestation of theirs it names, and the path runs once on the case."""
    proposals = list(proposals)
    coded: list[dict[str, str]] = []
    if CASE_LABELS_FINDINGS and getattr(below, "labels", None) is not None and \
            any(f.concept is None for f in graph.findings):
        trial = copy.deepcopy(graph)
        first = _diagnose(trial, library, proposals=proposals, below=below, case_base=case_base)
        by_id = {d.disease_id: d for d in trial.diseases}
        top = [by_id[i] for r in first["ranking"][:FIRST_HYPOTHESES] for i in str(r["disease"]).split("+")
               if i in by_id]
        coded = code_findings(graph, top, below)
    out = _diagnose(graph, library, proposals=proposals, below=below, case_base=case_base)
    out["coded_findings"] = coded
    return out


def _diagnose(graph: cg.CaseGraph, library: ProfileLibrary, *, proposals: Iterable[dict[str, Any]] = (),
              below: Callable[[str, str], bool] | None = None, case_base: Any = None) -> dict[str, Any]:
    from . import case_analogy as ca

    graph.snapshot.sources["disease_profiles"] = library.version
    shared = library
    library, coded = coded_by_case(library, graph, below)
    found = attach_profiles(graph, library)
    notes = add_proposed(graph, library, proposals)
    analogy = ca.similar(graph, case_base, below=below)
    from_library = add_library(graph, library, below=below)
    counts = ms.assess_case(graph, below=below)
    ranked_branches = (cg.HYPOTHESIZED_DISEASES, cg.CANDIDATE_DISEASES)
    seen = li.to_account_for(graph, below)
    observed, masked = seen["observed"], seen["masked"]
    bg = _background(shared, below)
    if coded:
        bg = lr.background_replacing(bg, len(shared.profiles), coded, getattr(below, "ancestors", None))
    codes = {f.finding_id: f.concept.curie for f in graph.findings if f.concept is not None}
    ancestors = getattr(below, "ancestors", None)

    def ranking() -> list[lr.Ranked]:
        to_rank = [d for d in graph.diseases if d.branch in ranked_branches and d.manifestations]
        return lr.rank(to_rank, background_frequencies=bg, observed=observed, masked=masked, codes=codes,
                       ancestors=ancestors)

    ranked = ranking()
    # the intuition engine's lateral part (17 December 2026, the design of 16 December): it receives the ranking --
    # the differential and what its first hypothesis leaves unexplained -- and weighs with the ranking's energy
    lateral = li.lateral_cycle(graph, library, below=below, analogy=analogy, ranked=ranked, bg=bg, codes=codes)
    lateral.pop("observed"), lateral.pop("masked_keys")
    pairs = lateral.pop("pair_rankings", [])
    before = len(graph.diseases)
    add_lateral(graph, library, lateral)
    if len(graph.diseases) > before:
        # a hypothesis only the lateral part brought (a similar confirmed case's diagnosis): ranked with the others
        for d in graph.diseases[before:]:
            ms.assess_disease(d, graph, below=below)
        ranked = ranking()
    # a pair the guard let through is one hypothesis of the ranking, with its own energy
    ranked = sorted([*ranked, *pairs], key=lambda r: (-r.log10_odds, r.disease_id))
    lr.posteriors(ranked)
    by_id = {d.disease_id: d for d in graph.diseases}
    for r in pairs:
        members = [by_id[i] for i in r.disease_id.split("+") if i in by_id]
        by_id[r.disease_id] = cg.Disease(r.disease_id, "hypothesis_set", r.words, li.LATERAL,
                                         manifestations=[m for d in members for m in d.manifestations])
    # the diagnostic loop (15 December 2026): the next exams by the information they are expected to give
    loop = nx.next_exams(ranked, by_id, bg)
    still_unexplained = ms.unexplained_findings(graph, below=below)
    return {
        "knowledge": {"disease_profiles": library.version, "files": library.files,
                      "profiles": len(library.profiles)},
        "candidates_from_library": from_library,
        "coded_by_case": [{"disease": new.disease_id, "manifestations": [
            {"words": m.words, "code": m.concept.curie} for m, o in zip(new.manifestations, old.manifestations)
            if o.concept is None and m.concept is not None]} for old, new in coded],
        "named": [{"disease": d.disease_id, "words": d.words, "branch": d.branch, "profile": found.get(d.disease_id),
                   "states": _counts(d)} for d in graph.diseases if d.branch != cg.CANDIDATE_DISEASES],
        "candidates": [{"disease": d.disease_id, "words": d.words, "proposed_by": d.citations}
                       for d in graph.branch(cg.CANDIDATE_DISEASES)],
        "ranking": [{**r.as_dict(), "origin": by_id[r.disease_id].origin} for r in ranked],
        "doubts": [{"disease": r.words, "manifestations": r.doubts} for r in ranked if r.doubts],
        "exams_to_propose": loop["exams"],
        "diagnostic_loop": {"entropy_bits": loop["entropy_bits"], "stop": loop["stop"]},
        "unexplained_findings": [{"finding": f.finding_id, "words": f.words, "document": f.document}
                                 for f in still_unexplained],
        "lateral": lateral,
        "states": counts,
        "notes": notes + [f"{d}: {how}" for d, how in found.items() if how not in ("concept", "name")],
        "graph_problems": graph.validate(),
    }


_BACKGROUND: dict[tuple[int, str, int], dict[str, float]] = {}


def _background(library: ProfileLibrary, below: Callable[[str, str], bool] | None) -> dict[str, float]:
    """The library's background, once per library and ontology: with the true-path rule when ``below`` knows the
    terms above a term (``hpo_below``), else each term as the profiles write it."""
    ancestors = getattr(below, "ancestors", None)
    key = (id(library), str(library.version), id(ancestors))
    if key not in _BACKGROUND:
        _BACKGROUND.clear()
        _BACKGROUND[key] = lr.background(library.profiles.values(), ancestors=ancestors)
    return _BACKGROUND[key]


def _counts(d: cg.Disease) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in d.states:
        out[s.state] = out.get(s.state, 0) + 1
    return out


def hpo_below(path: str) -> Callable[[str, str], bool] | None:
    """``below(child, parent)`` from an hp.obo file (is_a), or None when there is no file."""
    if not path:
        return None
    from functools import lru_cache
    from pathlib import Path

    from ..memory import disease_profiles as dp

    lines = Path(path).read_text("utf-8", errors="replace").splitlines()
    terms = dp.Terms.from_obo(lines)
    above = lru_cache(maxsize=None)(lambda term: frozenset(terms.ancestors(term)))

    def below(child: str, parent: str) -> bool:
        return parent in above(child)

    below.ancestors = above  # the terms above one term: the true-path rule of the background (16 December 2026)
    every = term_labels(lines)
    below.labels = lambda term: every.get(term, frozenset())   # name and every synonym (19 December 2026)
    return below


def label_key(words: str) -> str:
    """The content words, without order, plural or possessive: how a manifestation's words meet a label."""
    from ..memory import disease_profiles as dp

    return dp.words_key(re.sub(r"(?<=\w)['\u2019]s\b", "", str(words)))


def term_labels(lines: list[str]) -> dict[str, frozenset[str]]:
    """Each term's name and every synonym of every kind (exact, broad, narrow, related, layperson), as label
    keys: what a case's coded finding is called."""
    out: dict[str, set[str]] = {}
    current = ""
    for line in lines:
        if line.startswith(("[Term]", "[Typedef]")):
            current = ""
        elif line.startswith("id: "):
            current = line[4:].strip()
        elif current and line.startswith("name: "):
            out.setdefault(current, set()).add(label_key(line[6:].strip()))
        elif current and line.startswith("synonym: "):
            m = re.match(r'synonym: "(.*?)"', line)
            if m:
                out.setdefault(current, set()).add(label_key(m.group(1)))
    return {t: frozenset(k for k in v if k) for t, v in out.items()}


# (19 December 2026) a manifestation a text states only in words meets the case through the case's own findings:
# its words against the name and every synonym of each coded finding of this patient, never against all of HPO
# (a linker over all of HPO was wrong in 2.5 to 55% of its links on GSC+). Exploratory on GSC+: 1 wrong in 1,661
# matches, no false match in 2,773 trials with the right term absent. Measured on corpora not seen (ID-68 and
# GeneReviews, 19 December 2026): 1 wrong in 866 codes, 95% upper bound 0.55%, under the 2% fixed before: adopted
# (VALIDATION, "The case's own labels").
CASE_LABELS = True


def coded_by_case(library: ProfileLibrary, graph: cg.CaseGraph,
                  below: Callable[[str, str], bool] | None) -> tuple[ProfileLibrary, list[tuple[cg.Disease, cg.Disease]]]:
    """The library for this case: each manifestation with words only, whose words are a label of exactly one coded
    finding of the case, takes that finding's code (in a copy: the library is shared by every case)."""
    labels = getattr(below, "labels", None)
    if not CASE_LABELS or labels is None:
        return library, []
    owner: dict[str, set[str]] = {}
    for f in graph.findings:
        if f.concept is not None and f.concept.code:
            for k in labels(f.concept.curie) | {label_key(f.words)}:
                if k:
                    owner.setdefault(k, set()).add(f.concept.curie)
    if not owner:
        return library, []
    changed: list[tuple[cg.Disease, cg.Disease]] = []
    for profile in library.profiles.values():
        replaced, touched = [], False
        for m in profile.manifestations:
            codes = owner.get(label_key(m.words), set()) if m.concept is None else set()
            if len(codes) == 1:
                system, code = next(iter(codes)).split(":", 1)[0], next(iter(codes))
                replaced.append(dc_replace(m, concept=cg.Concept("HPO" if system == "HP" else system, code)))
                touched = True
            else:
                replaced.append(m)
        if touched:
            changed.append((profile, dc_replace(profile, manifestations=replaced, states=[])))
    if not changed:
        return library, []
    view = ProfileLibrary(profiles={**library.profiles, **{new.disease_id: new for _, new in changed}},
                          by_name=library.by_name, version=library.version, files=library.files)
    return view, changed


__all__ = ["CASE_LABELS", "CASE_LABELS_FINDINGS", "FIRST_HYPOTHESES", "add_lateral", "add_library", "add_proposed",
           "attach_profiles", "code_findings", "coded_by_case", "diagnose", "hpo_below", "label_key", "term_labels"]
