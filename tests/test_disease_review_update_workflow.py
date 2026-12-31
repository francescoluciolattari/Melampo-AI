"""The periodic update of the knowledge is off, for now, and says everywhere that it is to be put back (31 December 2026)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / ".github" / "workflows" / "disease-review-update.yml"


def test_it_starts_only_by_hand_or_the_notices_are_gone():
    """While it has no schedule the notices stand; put back, they must go: neither can be forgotten."""
    on = yaml.safe_load(FILE.read_text(encoding="utf-8"))[True]
    assert "workflow_dispatch" in on
    manual = "schedule" not in on
    for name, notice in (("README.md", "To be reactivated"), ("docs/en/ARCHITECTURE.md", "To be reactivated"),
                         ("docs/it/ARCHITECTURE.md", "Da riattivare"), ("docs/en/CONTRIBUTING.md", "TO BE REACTIVATED"),
                         ("docs/it/CONTRIBUTING.md", "DA RIATTIVARE"),
                         (".github/workflows/evidence-memory.yml", "To be reactivated"),
                         ("docs/assets/mappa_melampo.dot", "DA RIATTIVARE")):
        assert (notice in (ROOT / name).read_text(encoding="utf-8")) == manual, name


def test_both_schedules_are_ready_to_be_put_back():
    text = FILE.read_text(encoding="utf-8")
    assert '#   - cron: "17 3 1 * *"' in text and '#   - cron: "17 3 1 1,4,7,10 *"' in text
    for choice in ('"17 3 1 * *"', '"17 3 1 1,4,7,10 *"'):
        put_back = text.replace("  # schedule:", "  schedule:").replace(f"  #   - cron: {choice}", f"    - cron: {choice}")
        assert yaml.safe_load(put_back)[True]["schedule"] == [{"cron": choice.strip('"')}]
