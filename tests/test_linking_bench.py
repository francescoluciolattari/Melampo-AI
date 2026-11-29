"""The linking bench (29 November 2026): the anatomy linker's deterministic stages, the one procedure's site code
and the near misses, on the linking sets -- offline, on every commit (without UBERON; the workflow adds it)."""

import importlib.util
import json
from pathlib import Path

import pytest

from melampo.data.report_reading import build_linker
from melampo.evaluation import linking_bench as lb
from melampo.reading.site import deterministic

ROOT = Path(__file__).resolve().parents[1]
# measured on 29 November 2026 (with or without the pinned UBERON the same): the floor a change may not go under
CORRECT_AT_LEAST = {"dev_it": 157, "heldout_it": 70, "heldout_en": 62, "heldout2_it": 23, "heldout2_en": 23}


@pytest.fixture(scope="module")
def linker():
    return deterministic(build_linker()[0])


@pytest.fixture(scope="module")
def sets():
    return lb.load_sets()


def test_the_dev_set_puts_each_phrase_in_a_sentence_of_its_region_that_never_names_a_structure():
    rows = lb.dev_rows()
    assert len(rows) == 189 and all(r["mention"] in r["sentence"] for r in rows)
    pool = [json.loads(x) for x in (lb.DATA_DIR / "dev_pool.jsonl").read_text("utf-8").splitlines() if x.strip()]
    contexts = json.loads((lb.DATA_DIR / "dev_contexts.json").read_text("utf-8"))
    members = [m for g in contexts["groups"].values() for m in g["members"]]
    assert sorted(members) == sorted(p["id"] for p in pool)
    labels = {p[k].lower() for p in pool for k in ("it", "en")}
    for group in contexts["groups"].values():
        for template in group["templates"]:
            text = f" {template.replace('{m}', ' ').lower()} "
            assert not any(f" {label} " in text for label in labels), template


def test_the_held_out_rows_point_at_their_mention(sets):
    for name in ("heldout2_it", "heldout2_en"):
        for row in sets[name]:
            assert row["sentence"][row["start"]:row["start"] + len(row["mention"])].lower() == row["mention"].lower()


@pytest.mark.parametrize("name", list(CORRECT_AT_LEAST))
def test_the_deterministic_linker_and_the_site_code_link_nothing_wrongly_and_lose_nothing(linker, sets, name):
    rows = sets[name]
    for report in (lb.evaluate_anatomy_linker(linker, rows, workers=1),
                   lb.evaluate_site_code(linker, rows, workers=1),
                   lb.evaluate_site_code(linker, rows, apart=True, workers=1)):
        assert report["outcomes"].get("wrong", 0) == 0, [d for d in report["details"] if d["outcome"] == "wrong"]
        assert report["outcomes"].get("correct", 0) >= CORRECT_AT_LEAST[name]
        assert report["outcomes"].get("abstained_as_expected", 0) == sum(1 for r in rows if r.get("target") is None)


def test_a_near_miss_never_gets_the_class_of_its_original(linker):
    report = lb.evaluate_near_misses(linker, lb.near_misses())
    assert report["failures"] == []
    assert sum(c["n"] for c in report["by_category"].values()) == 34


@pytest.mark.parametrize("mention, apart", [
    ("rene di dx", ("rene", "right")), ("lobo superiore sinistro", ("lobo superiore", "left")),
    ("kidney on the left", ("kidney", "left")), ("surrene", ("surrene", "")),
])
def test_the_side_is_taken_apart_as_a_card_may_give_it(mention, apart):
    assert lb.side_apart(mention) == apart


def test_the_report_counts_four_outcomes(linker):
    rows = [{"mention": "LID", "sentence": "nel LID", "target": "lung_lower_lobe_right"},
            {"mention": "LID", "sentence": "nel LID", "target": "lung_lower_lobe_left"},
            {"mention": "appendice", "sentence": "appendice", "target": None},
            {"mention": "parola ignota", "sentence": "x", "target": "spleen"}]
    report = lb.evaluate_anatomy_linker(linker, rows, workers=1)
    assert report["outcomes"] == {"correct": 1, "wrong": 1, "abstained_as_expected": 1, "abstained": 1}
    assert report["precision_of_accepted"] == 0.5
    assert "links to check" in lb.render_markdown({"linker": {"x": report}})


def test_the_script_runs_offline_and_says_so(tmp_path):
    spec = importlib.util.spec_from_file_location("run_linking_bench", ROOT / "scripts/run_linking_bench.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out, md = tmp_path / "r.json", tmp_path / "r.md"
    assert script.main(["--out", str(out), "--markdown", str(md), "--workers", "2"]) == 0
    report = json.loads(out.read_text())
    assert set(report) >= {"linker", "site_code", "site_code_side_apart", "near_misses"}
    assert "Site code of the one procedure" in md.read_text()
