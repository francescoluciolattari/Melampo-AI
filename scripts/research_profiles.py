"""The research partition's profiles for a bench (18 December 2026): only what the reviewed texts add.

    python3 scripts/research_profiles.py --review out/profiles.json --to library/profiles/research.json

``disease_review.py --research`` (workflow ``research-knowledge``) reviews the diseases of a bench in every source
the research partition may read: Europe PMC's texts under any Creative Commons licence (PMC's non-commercial
collection, BMJ's CC BY-NC), PubMed's abstracts, NCBI Bookshelf's StatPearls and GeneReviews, the PDFs of the
index. Its profiles start from the curated layer (HPO's annotations, the Disease Ontology), which the bench's
library already holds: here every manifestation of that curated layer is left out, so that nothing is counted
twice; what only a text states is kept with its citations, marked research only. The result is
added to the bench's library as one more file of the folder (``ProfileLibrary`` joins the profiles of one
disease). Never a product's knowledge: the research partition is not published as a knowledge Release.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CURATED = ("HPO annotations", "Disease Ontology has_symptom")


def key(m: dict) -> str:
    concept = m.get("concept") or {}
    return concept.get("code") or " ".join(str(m.get("words", "")).lower().split())


def named_in_title(profile: dict, names: list[str]) -> dict:
    """The profile without the citations of a text whose title does not name the disease (19 December 2026: four
    reviews of Niemann-Pick disease type C had been read for type A); a citation without a title is kept."""
    from melampo.memory.literature_connectors import title_names

    names = names or [profile.get("words", "")]
    out = []
    for m in profile.get("manifestations", []):
        cites = [c for c in m.get("citations", []) if c.get("source") in CURATED or not c.get("title")
                 or title_names(c["title"], names)]
        if cites:
            out.append({**m, "citations": cites})
    return {**profile, "manifestations": out}


def from_texts(profile: dict) -> dict | None:
    """The profile with only the manifestations a reviewed text states and the curated layer does not: a curated
    manifestation is already in the bench's library, and a second copy of it (without its frequency) would weigh it
    again."""
    curated = {key(m) for m in profile.get("manifestations", [])
               if any(c.get("source") in CURATED for c in m.get("citations", []))}
    kept = []
    for m in profile.get("manifestations", []):
        cites = [c for c in m.get("citations", []) if c.get("source") not in CURATED]
        if cites and key(m) not in curated:
            kept.append({**m, "citations": cites, "partition": "research"})
    return {**profile, "manifestations": kept, "partition": "research"} if kept else None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    ap.add_argument("--mondo", type=Path, help="mondo.obo: the disease's synonyms, for the titles of its texts")
    args = ap.parse_args(argv)
    data = json.loads(args.review.read_text("utf-8"))
    synonyms: dict[str, list[str]] = {}
    if args.mondo:
        from melampo.memory import disease_profiles as dp

        terms = dp.Terms.from_obo(args.mondo.read_text("utf-8", errors="replace").splitlines())
        synonyms = {i: [terms.names.get(i, "")] + list(terms.synonyms.get(i, [])) for i in terms.names}
    reviewed = data.get("profiles", []) if isinstance(data, dict) else data
    profiles = [p for p in (from_texts(named_in_title(x, [x.get("words", "")] + synonyms.get(x.get("disease_id"), [])))
                            for x in reviewed) if p]
    args.to.parent.mkdir(parents=True, exist_ok=True)
    args.to.write_text(json.dumps({"profiles": profiles}, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({"diseases": len(profiles), "manifestations": sum(len(p["manifestations"]) for p in profiles)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
