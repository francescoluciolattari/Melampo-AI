"""The lateral branch by analogy of mechanism, by orthologue (17 December 2026): a generator of hypotheses, apart.

Frank's decision (16-17 December): beside the intuition engine, a lateral branch that proposes hypotheses for what
no hypothesis of the differential explains, by analogy of mechanism. The first form, by family, was measured and not
adopted: what the first hypothesis leaves is what the case's own publication described first, and the sibling
diseases lack it too (``docs/en/VALIDATION.md``, 17 December). Knowledge that does not come from publications on
patients is needed: the mouse in which the disease's gene was knocked out shows phenotypes no patient report has
described yet (Exomiser, Smedley et al.: human, mouse and fish phenotypes together).

Sources, all public and curated:

- the mouse genotypes of one gene and their Mammalian Phenotype terms (MGI, ``MGI_GenePheno.rpt``);
- the human-mouse orthologues (MGI, ``HMD_HumanPhenotype.rpt``);
- the MP -> HPO mappings (``mp_to_hp``): MGI's hand-curated and lexical sets, and uPheno's logical cross-species
  set. An MP term without a mapping takes its nearest mapped terms above it (the true-path rule: a mouse with
  "absent incisors" has "abnormal incisor morphology");
- the gene -> disease associations (HPO's ``genes_to_disease``, OMIM and Orphanet).

What it does, on one case: the observations the first hypothesis of the ranking leaves unexplained (salience);
for each disease whose gene's mouse shows one of them -- the same term, a term above it, or a term below it, the
rules of the ranking -- the information content of what it accounts for (Resnik: ``-log10`` of the term's
background in the library, the more general term of the two); the diseases come out by that sum, each with the
mouse's phenotypes that account for it. Every proposal is a hypothesis to exclude, decided by the genetic test of
its gene; it adds nothing to the profiles and changes nothing of the ranking (Steel 2008: an extrapolation from a
model organism is a hypothesis whose strength depends on how directly the mechanism is shared -- here the same gene).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import likelihood_ranking as lr

BRANCH = "ortholog_analogy"
MAPPED = ("skos:exactMatch", "skos:closeMatch", "skos:broadMatch")
_MP = re.compile(r"\bMP:\d{7}\b")
_MGI = re.compile(r"\bMGI:\d+\b")


def _rows(path: Path):
    header: list[str] = []
    for line in path.read_text("utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if not header:
            if "predicate_id" in parts:
                header = parts
                continue
            # a set without its header line (MGI's reports): the columns of MGI's mapping sets
            header = ["object_id", "object_label", "predicate_id", "confidence", "subject_id", "subject_label"]
        yield dict(zip(header, parts))


def mp_to_hp(*sssom: Path) -> dict[str, set[str]]:
    """MP id -> HPO terms, from SSSOM mapping sets (17 December 2026, second try: the hand-curated set alone
    covered 1,004 MP terms, so most mouse phenotypes reached HPO only through general terms):

    - MGI's hand-curated and lexical sets: ``exactMatch``, ``closeMatch``, ``broadMatch`` (the HPO term covers the
      MP term); never ``narrowMatch`` or ``relatedMatch``;
    - uPheno's cross-species set (Matentzoglu et al., Genetics 2025): ``crossSpeciesExactMatch`` between MP and HP
      by logical reasoning, directly or through the same species-neutral uPheno term."""
    out: dict[str, set[str]] = {}
    up_mp: dict[str, set[str]] = {}
    up_hp: dict[str, set[str]] = {}
    for path in sssom:
        for row in _rows(path):
            a, b, pred = row.get("subject_id", ""), row.get("object_id", ""), row.get("predicate_id", "")
            if pred == "semapv:crossSpeciesExactMatch":
                if a.startswith("MP:") and b.startswith("HP:"):
                    out.setdefault(a, set()).add(b)
                elif a.startswith("UPHENO:") and b.startswith("MP:"):
                    up_mp.setdefault(a, set()).add(b)
                elif a.startswith("UPHENO:") and b.startswith("HP:"):
                    up_hp.setdefault(a, set()).add(b)
                continue
            if pred not in MAPPED:
                continue
            mp, hp = (a, b) if a.startswith("MP:") else (b, a)
            if mp.startswith("MP:") and hp.startswith("HP:"):
                out.setdefault(mp, set()).add(hp)
    for u, mps in up_mp.items():
        for mp in mps:
            if up_hp.get(u):
                out.setdefault(mp, set()).update(up_hp[u])
    return out


def mapped_up(mp_terms: Any, mapping: dict[str, set[str]]) -> Callable[[str], set[str]]:
    """An MP term's HPO terms: its own mapping, else those of its nearest mapped terms above it (``mp_terms``: the
    MP ontology, ``disease_profiles.Terms``)."""
    memo: dict[str, set[str]] = {}

    def hp_of(term: str) -> set[str]:
        if term in memo:
            return memo[term]
        if term in mapping:
            memo[term] = set(mapping[term])
            return memo[term]
        memo[term] = set()  # a cycle stops here
        got: set[str] = set()
        for p in mp_terms.parents.get(term, ()):
            got |= hp_of(p)
        memo[term] = got
        return got

    return hp_of


def mouse_phenotypes(gene_pheno: Path) -> dict[str, set[str]]:
    """MGI marker id -> the MP terms of its genotypes of that one gene (genotypes of several genes are left out)."""
    out: dict[str, set[str]] = {}
    for line in gene_pheno.read_text("utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        mp = _MP.search(parts[4])
        # the marker column (MGI Marker Accession ID, comma-delimited when the genotype has several genes)
        genes = _MGI.findall(parts[6])
        if mp and len(genes) == 1:
            out.setdefault(genes[0], set()).add(mp.group(0))
    return out


def orthologues(hmd: Path) -> dict[str, set[str]]:
    """Human gene symbol -> its mouse MGI marker ids."""
    out: dict[str, set[str]] = {}
    for line in hmd.read_text("utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) < 4 or not parts[0] or parts[0].lower().startswith("human"):
            continue
        for mgi in _MGI.findall("\t".join(parts[1:5])):
            out.setdefault(parts[0].strip(), set()).add(mgi)
    return out


def index(*, sssom: Path | list[Path], mp_terms: Any, gene_pheno: Path, hmd: Path,
          gene_diseases: dict[str, set[str]]) -> dict[str, Any]:
    """Disease id -> the HPO terms its gene's mouse shows, with the gene; and the counts, to see what was read."""
    sets = [sssom] if isinstance(sssom, Path) else list(sssom)
    mapping = mp_to_hp(*sets)
    hp_of = mapped_up(mp_terms, mapping)
    mouse = mouse_phenotypes(gene_pheno)
    orth = orthologues(hmd)
    by_disease: dict[str, dict[str, Any]] = {}
    for gene, diseases in gene_diseases.items():
        hp: set[str] = set()
        for mgi in orth.get(gene, ()):
            for mp in mouse.get(mgi, ()):
                hp |= hp_of(mp)
        if not hp:
            continue
        for d in diseases:
            entry = by_disease.setdefault(d, {"genes": set(), "phenotypes": set()})
            entry["genes"].add(gene)
            entry["phenotypes"] |= hp
    annotations = [mp for mps in mouse.values() for mp in mps]
    counts = {"mp_mapped": len(mapping), "mouse_genes": len(mouse), "orthologues": len(orth),
              "diseases": len(by_disease),
              # how many of the mouse's phenotype annotations reach HPO by their own term, not through one above
              "annotations": len(annotations), "annotations_mapped_directly": sum(a in mapping for a in annotations)}
    return {"diseases": by_disease, "counts": counts}


_CLOSURES: dict[tuple[int, int], dict[str, frozenset[str]]] = {}


def _closures(by_disease: dict[str, dict[str, Any]], ancestors) -> dict[str, frozenset[str]]:
    """Each disease's mouse terms with every term above them, once per index."""
    key = (id(by_disease), id(ancestors))
    if key not in _CLOSURES:
        _CLOSURES.clear()
        _CLOSURES[key] = {d: frozenset(e["phenotypes"] | {a for t in e["phenotypes"] for a in ancestors(t)})
                          for d, e in by_disease.items()}
    return _CLOSURES[key]


def propose(ranked: list[lr.Ranked], *, observed: dict[str, str], codes: dict[str, str],
            ancestors: Callable[[str], Iterable[str]] | None, bg: dict[str, float],
            by_disease: dict[str, dict[str, Any]], names: dict[str, str] | None = None) -> dict[str, Any]:
    """The diseases whose gene's mouse shows what the first hypothesis leaves, best first."""
    first = next((r for r in ranked if "+" not in r.disease_id), None)
    salient = sorted(set(observed) - set(first.explains)) if first is not None else sorted(observed)
    out: dict[str, Any] = {"branch": BRANCH, "salient": salient, "diseases": []}
    wanted = {f: codes[f] for f in salient if f in codes}
    if not wanted or not by_disease:
        out["stop"] = "nothing_salient" if by_disease else "no_model_organism_data"
        return out
    if ancestors is None:
        def ancestors(term: str) -> tuple[str, ...]:  # without the ontology: the same term only
            return ()
    up = {q: set(ancestors(q)) for q in set(wanted.values())}

    def ic(term: str) -> float:
        return -math.log10(lr._clip(bg.get(term, lr.BACKGROUND_DEFAULT)))

    closures = _closures(by_disease, ancestors)
    proposals = []
    for d, entry in by_disease.items():
        mouse, closure = entry["phenotypes"], closures[d]
        explains, score, shown = [], 0.0, []
        for f, q in wanted.items():
            best = None
            if q in mouse:
                best = (ic(q), q)
            for t in up[q]:                  # the mouse's term above the observation
                if t in mouse:
                    best = max(best or (0.0, ""), (ic(t), t))
            if best is None and q in closure:  # the mouse's term below the observation (the observation general)
                best = (ic(q), q)
            if best and best[0] > 0:
                explains.append(f)
                score += best[0]
                shown.append(best[1])
        if explains:
            proposals.append({"disease": d, "words": (names or {}).get(d, d), "score": round(score, 4),
                              "explains_salient": explains, "mouse_phenotypes": sorted(set(shown)),
                              "genes": sorted(entry["genes"]), "status": "hypothesis_to_exclude",
                              "decided_by": "the genetic test of " + ", ".join(sorted(entry["genes"])),
                              "reason": "the mouse without the gene shows what the first hypothesis leaves"})
    proposals.sort(key=lambda p: (-p["score"], p["disease"]))
    out["diseases"] = proposals
    out["stop"] = "" if proposals else "no_model_explains_the_salient"
    return out


__all__ = ["BRANCH", "MAPPED", "index", "mapped_up", "mouse_phenotypes", "mp_to_hp", "orthologues", "propose"]
