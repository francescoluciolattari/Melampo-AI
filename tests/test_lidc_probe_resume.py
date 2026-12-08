"""A Kaggle session ends at 12 hours (8 December 2026: the contour run was cut at 72 of 80 nodules): the probe stops
starting nodules after a time, and a second run keeps the first one's rows and reads only the others."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from lidc_probe import item_id, resumed, time_left

ITEMS = [{"patient": f"LIDC-IDRI-000{n}", "annotation_ids": [n * 10, n * 10 + 1]} for n in range(1, 5)]


def test_a_second_run_reads_only_what_the_first_did_not_finish(tmp_path):
    old = tmp_path / "lidc.json"
    old.write_text(json.dumps([{"id": "LIDC-IDRI-0001_10", "readers": {}},
                               {"id": "LIDC-IDRI-0002_20", "error": "CUDA out of memory"},
                               {"id": "LIDC-IDRI-0009_90", "readers": {}}]))
    kept, left = resumed(ITEMS, old)
    assert [r["id"] for r in kept] == ["LIDC-IDRI-0001_10"]          # an error is read again; a stranger dropped
    assert [item_id(i) for i in left] == ["LIDC-IDRI-0002_20", "LIDC-IDRI-0003_30", "LIDC-IDRI-0004_40"]
    assert resumed(ITEMS, tmp_path / "none.json") == ([], ITEMS)


def test_no_nodule_is_started_after_the_time_given():
    assert time_left(time.time(), 0) and time_left(time.time(), 10)
    assert not time_left(time.time() - 11 * 3600, 10)


def test_voxtell_is_asked_as_a_report_asks():
    """8 December 2026: the term (a mass over 3 cm), the kind, the size and the lobe."""
    from lidc_probe import report_prompts

    small = report_prompts(7.6, "lung_lower_lobe_left")
    assert small == {"prompt": "nodulo di 8 mm nel lobo inferiore sinistro",
                     "prompt_en": "8 mm nodule in the left lower lobe"}
    mass = report_prompts(32.2, "lung_upper_lobe_right", "parzialmente_solido")
    assert mass["prompt"] == "massa parzialmente solida di 32 mm nel lobo superiore destro"
    assert mass["prompt_en"] == "32 mm part-solid mass in the right upper lobe"
    assert report_prompts(None, None) == {"prompt": "nodulo polmonare", "prompt_en": "lung nodule"}
