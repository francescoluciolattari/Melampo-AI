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
    args = ap.parse_args(argv)
    data = json.loads(args.review.read_text("utf-8"))
    profiles = [p for p in (from_texts(x) for x in (data.get("profiles", []) if isinstance(data, dict) else data))
                if p]
    args.to.parent.mkdir(parents=True, exist_ok=True)
    args.to.write_text(json.dumps({"profiles": profiles}, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({"diseases": len(profiles), "manifestations": sum(len(p["manifestations"]) for p in profiles)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
