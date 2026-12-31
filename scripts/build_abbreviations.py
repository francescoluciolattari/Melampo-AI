"""The meanings of the clinical abbreviations, from the Medical Abbreviation and Acronym Meta-Inventory (31 December 2026).

    git clone https://github.com/lisavirginia/clinical-abbreviations.git
    python3 scripts/build_abbreviations.py clinical-abbreviations/metainventory/Metainventory_Version1.0.0.csv

Grossman Liu L. et al., "A deep database of medical abbreviations and acronyms for natural language processing",
Scientific Data 8:149 (2021), doi:10.1038/s41597-021-00929-4, CC BY 4.0. Changed: one spelling for each group of synonyms
(the inventory's own groups, and the same words with another ending), and only the meanings found in the notes of patients (pathology, medicine, obstetrics, the
public list of medical abbreviations) or recorded by at least two of its sources; the others are of the laboratory's
literature. The order is by the number of sources that record a meaning, which says how widely it is used, never which
one a text means. American English: an Italian abbreviation is there only when it is written as the English one.
"""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from melampo.reading.told_back import says_no_other  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "reference" / "clinical_abbreviations.tsv.gz"
OF_THE_NOTES = {"Berman", "Wikipedia", "Vanderbilt Clinic Notes", "Vanderbilt Discharge Sums", "Stetson", "Columbia"}


def main(path: str) -> int:
    groups: dict[str, dict[str, dict]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="|"):
            form = row["SF"].strip().replace(".", "")
            if len(form) < 2 or sum(ch.isupper() for ch in form) < 1 or " " in form:
                continue
            g = groups.setdefault(form, {}).setdefault(row["GroupID"], {"sources": set(), "names": {}})
            g["sources"].add(row["Source"])
            name = " ".join(row["LF"].split())
            g["names"][name] = g["names"].get(name, 0) + 1
    lines = []
    for form, found in sorted(groups.items()):
        kept = [g for g in found.values() if len(g["sources"]) > 1 or g["sources"] & OF_THE_NOTES]
        kept.sort(key=lambda g: (-len(g["sources"]), min(g["names"])))
        names: list[str] = []
        for g in kept:                  # "magnetic resonance image" after "magnetic resonance imaging" is no other meaning
            name = min(g["names"], key=lambda n: (-g["names"][n], len(n), n))
            if not any(len(name.split()) == len(n.split()) and says_no_other(name, n) for n in names):
                names.append(name)
        if names:
            lines.append("\t".join([form, *(n.replace("\t", " ") for n in names)]))
    OUT.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), 9, mtime=0))
    print(len(lines), "forms,", sum(x.count("\t") for x in lines), "meanings,", OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
