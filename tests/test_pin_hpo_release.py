"""The HPO entries of the manifest follow a new release (15 December 2026: the update re-pinned the files and the
manifest still said the old release)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pin", Path(__file__).parents[1] / "scripts/pin_hpo_release.py")
pin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin)


def test_only_the_hpo_entries_follow_the_new_release():
    text = Path(__file__).parents[1].joinpath("melampo-assets.yaml").read_text("utf-8")
    got = pin.pin(text, "2026-12-09")
    assert "releases/download/v2026-12-09/hp.obo" in got and "human-phenotype-ontology/releases/download/v2026-09-01" not in got
    assert "mondo/releases/download/v2026-09-01/mondo.obo" in got     # another source keeps its release
    changed = [(a, b) for a, b in zip(text.splitlines(), got.splitlines()) if a != b]
    assert changed and all("v2026-12-09" in b and ("source:" in b or "version:" in b) for _, b in changed)
    assert len(text.splitlines()) == len(got.splitlines())
