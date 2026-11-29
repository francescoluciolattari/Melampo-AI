"""The contour's nodules outside the LIDC-IDRI pilot release (29 November 2026): the pilot's 399 patients from TCIA's
table, failing loudly on any other count; one nodule per patient, strata split between 'misura' and 'verifica'
without patients in common."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lidc_contour_selection", ROOT / "scripts/lidc_contour_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)


def test_the_pilot_patients_from_the_tcia_table(tmp_path):
    table = tmp_path / "map.csv"
    table.write_text("Old NBIA ID,New TCIA ID\n" + "".join(f"X{i},LIDC-IDRI-{i:04d}\n" for i in range(1, 400)))
    pilot = sel.pilot_patients(table)
    assert len(pilot) == 399 and "LIDC-IDRI-0399" in pilot
    short = tmp_path / "short.csv"
    short.write_text("Old NBIA ID,New TCIA ID\nX1,LIDC-IDRI-0001\n")
    with pytest.raises(ValueError, match="expected 399"):
        sel.pilot_patients(short)


def test_one_nodule_per_patient_and_two_groups_apart():
    items = [{"patient": f"P{i % 30}", "stratum": f"s{i % 3}", "_key": f"{i:04x}", "pilot": False}
             for i in range(90)]
    groups = sel.select(items, per_stratum=4)
    patients = [x["patient"] for g in groups.values() for x in g]
    assert len(patients) == len(set(patients)) == 24
    assert not {x["patient"] for x in groups["misura"]} & {x["patient"] for x in groups["verifica"]}
    assert all("_key" not in x and x["pilot"] is False for g in groups.values() for x in g)
    assert groups == sel.select(list(reversed(items)), per_stratum=4)        # the order is the key's, not the input's
    assert sel._band(1, sel.SPICULATION) == "none" and sel._band(3, sel.SPICULATION) == "some"
    assert sel._band(9.9, sel.DIAMETER) == "<10" and sel._band(20, sel.DIAMETER) == ">=20"
