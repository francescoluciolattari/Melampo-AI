"""The HPO linker's stages and their measure (19 December 2026)."""

import importlib.util
import json
import sys
from pathlib import Path

from melampo.memory import disease_profiles as dp
from melampo.memory.hpo_linker import HpoLinker

ROOT = Path(__file__).resolve().parents[1]
OBO = """format-version: 1.2

[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0001337
name: Tremor
is_a: HP:0000118

[Term]
id: HP:0031947
name: Tongue tremor
is_a: HP:0001337

[Term]
id: HP:0003676
name: Progressive

[Term]
id: HP:0030939
name: Palpebral thickening
synonym: "thickened eyelid" EXACT []
is_a: HP:0000118

[Term]
id: HP:0001250
name: Seizure
alt_id: HP:0001251
is_a: HP:0000118

[Term]
id: HP:0009999
name: Old term
is_obsolete: true
replaced_by: HP:0001250
"""


def _hpo():
    return dp.Terms.from_obo(OBO.splitlines())


def test_the_stages():
    linker = HpoLinker(_hpo())
    assert linker.link("tongue tremor") == ("HP:0031947", "exact")
    assert linker.link("thickened eyelids") == ("HP:0030939", "variant")
    assert linker.link("tremor of one side of the body") == ("HP:0001337", "contained")
    assert linker.last_run == 1
    assert linker.link("tremor of one side of the body", upto="variant") == ("", "")


def test_never_a_modifier_nor_a_finding_put_elsewhere():
    linker = HpoLinker(_hpo())
    assert linker.link("progressive") == ("", "")
    assert linker.link("progressive tremor") == ("HP:0001337", "contained")
    assert linker.link("family history of seizure") == ("", "")
    assert linker.link("absent tremor") == ("", "")


def test_the_measure_on_gold_annotations(tmp_path):
    spec = importlib.util.spec_from_file_location("hpo_linking_bench", ROOT / "scripts" / "hpo_linking_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules["hpo_linking_bench"] = bench
    spec.loader.exec_module(bench)
    (tmp_path / "hp.obo").write_text(OBO)
    gold = tmp_path / "gold" / "Annotations"
    gold.mkdir(parents=True)
    (gold / "1234").write_text("[0::13]\tHP_0031947 | tongue tremor\n"
                               "[20::40]\tHP_0031947 | tremor of the tongue\n"
                               "[50::60]\tHP_0009999 | seizures\n"
                               "[70::80]\tHP_0001251 | seizure\n"
                               "[90::99]\tHP_0001250 | tongue tremor\n"
                               "[100::120]\tHP_0031947 | tremor of one side\n"
                               "not an annotation\n")
    assert bench.main(["--hpo", str(tmp_path / "hp.obo"), "--gold", str(tmp_path / "gold"),
                       "--out", str(tmp_path / "out")]) == 0
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["mentions"] == 6
    assert s["stages"]["exact"] == {**s["stages"]["exact"], "links": 3, "correct": 2, "wrong": 1}
    assert s["stages"]["variant"] == {**s["stages"]["variant"], "links": 2, "correct": 2, "wrong": 0}
    assert s["stages"]["contained"]["correct_broader"] == 1
    assert s["stages"]["contained, one word"]["links"] == 1
