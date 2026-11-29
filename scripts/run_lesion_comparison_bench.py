#!/usr/bin/env python
"""The lesion comparison bench (29 November 2026): what the imaging interpreter reads of a lesion, against the
LIDC-IDRI readers (as a fifth reader), by diagnosis, and on the same lesion scanned again (RIDER Lung CT).

Offline, on the outputs of the probes (public data only; no model call):

    python scripts/run_lesion_comparison_bench.py --lidc lidc_verifica.json --group verifica \\
        [--diagnoses tcia-diagnosis-data-2012-04-20.xls] [--rider rider_pairs.json] \\
        [--out report.json] [--markdown report.md]

``--lidc``: the output of ``scripts/lidc_probe.py`` (``image`` under each prompt, ``readers_image``, ``ratings``).
``--group``: the selection group the nodules come from; only ``verifica`` is held out (the rule of the registry).
``--diagnoses``: TCIA's LIDC-IDRI diagnosis data at the patient level (CSV, XLS or XLSX).
``--rider``: a list of ``{"id", "a", "b"}``, the image abstracts of the same lesion on the two scans.

Each agreement result carries ``measure``, in the format of ``data/imaging/attribute_measures.json``: a measure is
copied there by hand, with its source; whether it qualifies is computed by the registry's rule. Exit status 0.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from melampo.evaluation import lesion_comparison_bench as lcb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lidc", help="the output of scripts/lidc_probe.py")
    ap.add_argument("--group", default="", choices=("", "misura", "verifica"))
    ap.add_argument("--prompt", default="prompt", help="the prompt key of the probe whose region is ours")
    ap.add_argument("--diagnoses", help="TCIA's LIDC-IDRI diagnosis data at the patient level")
    ap.add_argument("--rider", help="the pairs of the same lesion on two scans")
    ap.add_argument("--out", help="the report, as JSON")
    ap.add_argument("--markdown", help="the report, as Markdown")
    args = ap.parse_args(argv)
    if not args.lidc and not args.rider:
        ap.error("give --lidc, --rider or both")
    if args.lidc and not args.group:
        ap.error("--lidc needs --group: whether the nodules are held out decides whether a measure can qualify")
    lidc = json.loads(Path(args.lidc).read_text()) if args.lidc else None
    rider = json.loads(Path(args.rider).read_text()) if args.rider else None
    diagnoses = lcb.read_diagnoses(args.diagnoses) if args.diagnoses else None
    report = lcb.run(lidc, group=args.group, prompt=args.prompt, diagnoses=diagnoses, rider=rider,
                     date=dt.datetime.now(dt.UTC).date().isoformat(), source=args.lidc or "")
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    if args.markdown:
        Path(args.markdown).write_text(lcb.render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
