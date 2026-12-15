#!/usr/bin/env python
"""Point the HPO entries of the assets manifest to a new release (15 December 2026).

    TAG=2026-12-09 python scripts/pin_hpo_release.py melampo-assets.yaml

The workflow "Data and dependency updates" re-pins the HPO files with DVC to the newest release; the manifest states
each asset's source and version, and ``tests/test_assets_manifest.py`` holds the pins to it. This changes, in the
entries whose source is an HPO release, the release in the URL and the version, and nothing else: the file is edited
as text, so its comments and layout stay.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

RELEASE = re.compile(r"(human-phenotype-ontology/releases/download/)v[0-9][0-9-]*(/)")


def pin(text: str, tag: str) -> str:
    tag = tag if tag.startswith("v") else f"v{tag}"
    out, in_hpo = [], False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("- id:"):
            in_hpo = False
        if RELEASE.search(line):
            in_hpo = True
            line = RELEASE.sub(rf"\g<1>{tag}\g<2>", line)
        elif in_hpo and re.match(r"\s+version:\s", line):
            line = re.sub(r"(version:\s*).*", rf"\g<1>{tag}", line)
        out.append(line)
    return "".join(out)


def main(argv: list[str]) -> int:
    tag = os.environ.get("TAG", "")
    if not tag or len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[0])
    path.write_text(pin(path.read_text("utf-8"), tag), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
