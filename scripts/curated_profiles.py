"""Disease profiles from curated sources only, for every disease of MONDO they cover (15 December 2026).

    python3 scripts/curated_profiles.py --mondo mondo.obo --hpo hp.obo --hpoa phenotype.hpoa \
        --doid-owl doid.owl --symp symp.obo [--release-profiles profiles.json --release-names names.json] --out dir

No model, no cost. A manifestation enters a profile only from a curated source that cites its own evidence:

* the **HPO annotations** (``phenotype.hpoa``: OMIM, Orphanet, DECIPHER; each line with its reference and its
  evidence code), reached from a MONDO disease through its OMIM and Orphanet cross-references;
* the **Disease Ontology**'s ``has_symptom`` axioms (``doid.owl``), named by the Symptom Ontology, through the
  disease's DOID cross-reference.

The same functions the systematic review starts from (``memory.disease_profiles.from_hpoa``, ``from_doid``,
``merge_profile``); the level of evidence by the number of independent sources (``established``: two or more).
The profiles of the knowledge Release (``--release-profiles``, the systematic reviews) are joined to them: a disease
in both keeps every manifestation of both, each with its citations (``ProfileLibrary.add``).

What this library is for: the evaluation on published cases (``scripts/published_cases.py``) needs profiles for
the diseases of the cases, and the systematic review covers a few. It is a version of the knowledge of its own
(``ProfileLibrary.version``: the hash of its files), recorded with every result. A known limit, said in the
result: an annotation without a frequency (most of OMIM's) is recorded and does not weigh in the ranking
(``likelihood_ranking``: a manifestation with neither a frequency nor a typicality).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from melampo.memory import disease_profiles as dp  # noqa: E402


def group_hpoa(lines: list[str], exclude: set[str] | None = None) -> dict[str, list[str]]:
    """The annotation lines by disease id (OMIM:..., ORPHA:...), read once: ``from_hpoa`` reads every line it is
    given, and twenty thousand diseases over the whole file would read it twenty thousand times. ``exclude``: the
    references (``PMID:...``) whose annotations are left out -- the publications of the cases an evaluation reads,
    so that no case is judged by a profile made from its own report."""
    out: dict[str, list[str]] = defaultdict(list)
    for line in lines:
        if line.startswith(("#", "database_id")):
            continue
        parts = line.split("\t")
        if exclude and len(parts) > 4 and set(parts[4].replace(",", ";").split(";")) & exclude:
            continue
        out[parts[0]].append(line)
    return out


def build(mondo: dp.Terms, hpo: dp.Terms, hpoa: dict[str, list[str]], doid_symptoms: dict[str, tuple[str, ...]],
          symp: dp.Terms) -> tuple[list[dict], dict[str, list[str]], dict[str, int]]:
    profiles, names = [], {}
    counts = {"diseases": 0, "manifestations": 0, "with_frequency": 0, "established": 0}
    for mondo_id, xrefs in sorted(mondo.xrefs.items()):
        if not mondo_id.startswith("MONDO:") or mondo_id not in mondo.names:
            continue
        ids = {x.replace("Orphanet:", "ORPHA:") for x in xrefs if x.startswith(("OMIM:", "Orphanet:", "ORPHA:"))}
        lines = [line for i in sorted(ids) for line in hpoa.get(i, ())]
        parts = dp.from_hpoa(lines, ids, hpo) if lines else []
        for d in sorted(x for x in xrefs if x.startswith("DOID:")):
            parts += dp.from_doid(d, doid_symptoms.get(d, ()), symp, hpo)
        if not parts:
            continue
        disease = dp.merge_profile(mondo_id, mondo.names[mondo_id], parts)
        profiles.append(disease.as_dict())
        names[mondo_id] = [n for n in [mondo.names[mondo_id], *mondo.synonyms.get(mondo_id, [])] if n]
        counts["diseases"] += 1
        counts["manifestations"] += len(disease.manifestations)
        counts["with_frequency"] += sum(1 for m in disease.manifestations if m.frequency is not None)
        counts["established"] += sum(1 for m in disease.manifestations if m.evidence == "established")
    return profiles, names, counts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("mondo", "hpo", "hpoa", "doid-owl", "symp"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--release-profiles", type=Path, help="the knowledge Release's profiles.json, joined")
    ap.add_argument("--release-names", type=Path, help="the knowledge Release's names.json, joined")
    ap.add_argument("--exclude-references", type=Path,
                    help="a file of references (PMID:..., one a line) whose annotations are left out")
    ap.add_argument("--out", type=Path, required=True,
                    help="a folder: profiles/ (MELAMPO_DISEASE_PROFILES) and names.json (MELAMPO_DISEASE_NAMES)")
    args = ap.parse_args(argv)
    from melampo.memory.symptom_sources import parse_doid_owl

    read = lambda p: p.read_text("utf-8", errors="replace").splitlines()  # noqa: E731
    mondo, hpo, symp = (dp.Terms.from_obo(read(args.mondo)), dp.Terms.from_obo(read(args.hpo)),
                        dp.Terms.from_obo(read(args.symp)))
    doid = {c.doid: c.symptom_ids for c in parse_doid_owl(args.doid_owl) if not c.deprecated}
    exclude = set(read(args.exclude_references)) - {""} if args.exclude_references else set()
    profiles, names, counts = build(mondo, hpo, group_hpoa(read(args.hpoa), exclude), doid, symp)
    counts["references_excluded"] = len(exclude)
    folder = args.out / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "curated.json").write_text(json.dumps({"profiles": profiles}) + "\n", "utf-8")
    if args.release_profiles and args.release_profiles.exists():
        (folder / "review.json").write_text(args.release_profiles.read_text("utf-8"), "utf-8")
    if args.release_names and args.release_names.exists():
        for did, words in json.loads(args.release_names.read_text("utf-8")).items():
            names[did] = list(dict.fromkeys([*names.get(did, []), *words]))
    (args.out / "names.json").write_text(json.dumps(names) + "\n", "utf-8")
    (args.out / "counts.json").write_text(json.dumps(counts) + "\n", "utf-8")
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
