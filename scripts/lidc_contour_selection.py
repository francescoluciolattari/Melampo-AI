#!/usr/bin/env python
"""The LIDC-IDRI nodules outside the pilot release (29 November 2026), first chosen to measure the contour on.

Since 8 December 2026 margins are no longer read on the image (radiologists disagree on them): the selection made on
7 December 2026 (``data/lidc/selection_contour_2026-12-07.json``) is kept as the four-reader set on which the
measures of a lesion are checked (size, volume, shape, composition, density bands, host, involvement), 'misura' to
choose and 'verifica' to qualify. The strata by spiculation stay: they spread the set over the kinds of nodule.

TCIA: for about 100 of the 399 cases of the pilot release the five sites used inconsistent scales for spiculation
and lobulation, and the issue is not corrected; which 100 is not known. The 399 are known: TCIA's table
``NBIAtoTCIA-patientIDs-official.xls`` maps the patients of the pilot release (their old NBIA IDs) to the LIDC-IDRI
IDs. Every patient in that table is left out, and on the others the ratings carry no known issue.

The selection, fixed before any run, as the one of 28 October 2026: nodules outlined by all four readers, slices up
to 2.5 mm, one nodule per patient, strata by the readers' median spiculation (1 none, 2-3 some, 4-5 marked) and mean
diameter (< 10, 10-20, >= 20 mm), order by the SHA-1 of the series UID and the annotation ids, then two groups
without patients in common: 'misura', where the thresholds of the reading are chosen, and 'verifica', kept apart.
Up to ``--per-stratum`` nodules per stratum and group; every item says ``pilot: false``.

    python scripts/lidc_contour_selection.py --pilot NBIAtoTCIA-patientIDs-official.xls \\
        --out data/lidc/selection_contour_YYYY-MM-DD.json

Needs pylidc (its annotation database) and, for an XLS table, pandas with xlrd. Fails loudly when the table does not
list 399 patients of the pilot release.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PILOT_CASES = 399            # TCIA: the pilot release
SPICULATION = (("none", 1, 1), ("some", 2, 3), ("marked", 4, 5))
DIAMETER = (("<10", 0, 10), ("10-20", 10, 20), (">=20", 20, 1e9))


def pilot_patients(path: Path | str) -> set[str]:
    """The LIDC-IDRI IDs of the patients of the pilot release, from TCIA's table (the column of the new TCIA IDs)."""
    from melampo.evaluation.lesion_comparison_bench import find_column

    path = Path(path)
    if path.suffix.lower() in (".xls", ".xlsx"):
        import pandas as pd

        table = pd.read_excel(path, dtype=str)
        headers, rows = [str(c) for c in table.columns], table.to_dict("records")
    else:
        import csv

        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers, rows = list(reader.fieldnames or []), list(reader)
    column = find_column(headers, "tcia")
    out = {str(r[column]).strip() for r in rows if str(r.get(column) or "").strip().startswith("LIDC-IDRI-")}
    if len(out) != PILOT_CASES:
        raise ValueError(f"{path}: {len(out)} patients of the pilot release, expected {PILOT_CASES}")
    return out


def _band(value: float, bands) -> str | None:
    for name, lo, hi in bands:
        if lo <= value <= hi if bands is SPICULATION else lo <= value < hi:
            return name
    return None


def candidates(pilot: set[str], max_slice_mm: float = 2.5) -> list[dict]:
    import numpy as np

    for name, kind in (("int", int), ("float", float), ("bool", bool)):     # aliases pylidc still uses
        if not hasattr(np, name):
            setattr(np, name, kind)
    import pylidc as pl

    out = []
    for scan in pl.query(pl.Scan).filter(pl.Scan.slice_thickness <= max_slice_mm):
        if scan.patient_id in pilot:
            continue
        for cluster in scan.cluster_annotations():
            if len(cluster) != 4:
                continue
            spic = median(a.spiculation for a in cluster)
            diam = sum(a.diameter for a in cluster) / 4
            s, d = _band(round(spic), SPICULATION), _band(diam, DIAMETER)
            if s is None or d is None:
                continue
            ids = sorted(a.id for a in cluster)
            key = hashlib.sha1(f"{scan.series_instance_uid}:{ids}".encode()).hexdigest()
            out.append({"patient": scan.patient_id, "series": scan.series_instance_uid, "scan_id": scan.id,
                        "slice_thickness": scan.slice_thickness, "pixel_spacing": scan.pixel_spacing, "readers": 4,
                        "annotation_ids": ids, "spiculation": spic, "lobulation": median(a.lobulation for a in cluster),
                        "texture": median(a.texture for a in cluster), "diameter_mean": diam,
                        "stratum": f"spiculation {s}, {d}", "pilot": False, "_key": key})
    return out


def select(items: list[dict], per_stratum: int) -> dict[str, list[dict]]:
    """One nodule per patient (the first by key), then per stratum alternately to 'misura' and 'verifica'."""
    first: dict[str, dict] = {}
    for item in sorted(items, key=lambda x: x["_key"]):
        first.setdefault(item["patient"], item)
    groups: dict[str, list[dict]] = {"misura": [], "verifica": []}
    by: dict[str, list[dict]] = {}
    for item in sorted(first.values(), key=lambda x: x["_key"]):
        by.setdefault(item["stratum"], []).append(item)
    for stratum in sorted(by):
        for i, item in enumerate(by[stratum][: 2 * per_stratum]):
            groups["misura" if i % 2 == 0 else "verifica"].append({k: v for k, v in item.items() if k != "_key"})
    return groups


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", required=True, help="TCIA's NBIAtoTCIA-patientIDs-official.xls (or a CSV of it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-stratum", type=int, default=12)
    args = ap.parse_args(argv)
    pilot = pilot_patients(args.pilot)
    groups = select(candidates(pilot), args.per_stratum)
    out = {"description": (
        "LIDC-IDRI (TCIA, CC BY 3.0) outside the pilot release of 399 cases (TCIA's NBIA-to-TCIA table): nodules "
        "outlined by all four radiologists, slices <= 2.5 mm, one nodule per patient, stratified by the readers' "
        "median spiculation (1 none, 2-3 some, 4-5 marked) and mean diameter; order by SHA-1 of series UID + "
        f"annotation ids; up to {args.per_stratum} per stratum and group. Fixed on "
        f"{dt.datetime.now(dt.UTC).date().isoformat()} before any run. 'misura': to choose the thresholds of the "
        "reading of the contour; 'verifica': kept apart to verify them."),
        "source": "pylidc annotation database; TCIA NBIAtoTCIA-patientIDs-official.xls", "pilot_left_out": len(pilot),
        **groups}
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print({g: len(v) for g, v in groups.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
