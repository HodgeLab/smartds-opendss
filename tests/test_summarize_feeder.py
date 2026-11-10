"""Tests for the feeder summary script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from conftest import REFERENCE_FEEDER, make_feeder_case

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_feeder.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("summarize_feeder", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summarize_feeder = _load_script()

#: A feeder whose open tie strands a 3-phase primary span that Calcvoltagebases gives
#: a 120 V base. Ships no PV, so it exists only under the base scenario.
MISBASED_TIE_FEEDER = ("p15uhs0_1247", "p15uhs0_1247--p15udt508")


def _args(substation: str, feeder: str, subregion: str, scenario: str) -> list[str]:
    return [
        "--region",
        "SFO",
        "--subregion",
        subregion,
        "--scenario",
        scenario,
        "--substation",
        substation,
        "--feeder",
        feeder,
    ]


def _rows(output: str) -> dict[str, str]:
    """Label -> value, keyed on the label with surrounding whitespace dropped."""
    rows = {}
    for line in output.splitlines():
        label, _, value = line.strip().partition("  ")
        if label:
            rows[label] = value.strip()
    return rows


class TestSubstationBank:
    def test_keeps_only_units_stepping_down_to_the_primary(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "Transformers.dss"
        path.write_text(
            "New Transformer.sub_a phases=3 windings=2 wdg=1 Kv=69.0 kva=30000.0 "
            "wdg=2 Kv=12.47 kva=30000.0\n"
            "New Transformer.sub_b phases=3 windings=2 wdg=1 Kv=69.0 kva=40000.0 "
            "wdg=2 Kv=12.47 kva=40000.0\n"
            "New Transformer.tx phases=3 windings=2 wdg=1 kva=330000.0 Kv=230.0 "
            "kva=300000.0 wdg=2 Kv=69.0 kva=300000.0\n"
        )
        assert summarize_feeder.substation_bank(path, 12.47) == [
            ("sub_a", 69.0, 30000.0),
            ("sub_b", 69.0, 40000.0),
        ]

    def test_raises_when_no_unit_serves_the_primary(self, tmp_path: Path) -> None:
        path = tmp_path / "Transformers.dss"
        path.write_text(
            "New Transformer.tx phases=3 windings=2 wdg=1 Kv=230.0 kva=300000.0 "
            "wdg=2 Kv=69.0 kva=300000.0\n"
        )
        with pytest.raises(RuntimeError, match="12.47 kV primary"):
            summarize_feeder.substation_bank(path, 12.47)


@pytest.mark.needs_data
class TestEndToEnd:
    def test_reference_feeder(self, capsys, monkeypatch) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER)
        monkeypatch.setenv(summarize_feeder.ROOT_ENV_VAR, str(case.smart_ds_root))
        assert (
            summarize_feeder.main(_args(*REFERENCE_FEEDER, "P31U", case.scenario)) == 0
        )
        rows = _rows(capsys.readouterr().out)
        assert rows["Primary voltage"] == "12.47 kV line-to-line"
        assert rows["Loads"] == "1,988"
        # Every load on this feeder is a center-tap leg.
        assert rows["Customers"].startswith("994 ")
        assert rows["transformer bank"].startswith("40,000 kVA")

    def test_primary_span_behind_an_open_tie_is_not_secondary(
        self, capsys, monkeypatch
    ) -> None:
        case = make_feeder_case(
            *MISBASED_TIE_FEEDER, scenario="base_timeseries", subregion="P15U"
        )
        monkeypatch.setenv(summarize_feeder.ROOT_ENV_VAR, str(case.smart_ds_root))
        summarize_feeder.main(_args(*MISBASED_TIE_FEEDER, "P15U", "base_timeseries"))
        rows = _rows(capsys.readouterr().out)
        # Reconciled against a walk of Lines.dss from every transformer's LV bus.
        assert rows["Primary length"] == "5.72 km"
        assert rows["Secondary length"] == "4.35 km"
        assert rows["Behind open ties"].startswith("0.10 km")
        assert rows["Switches"] == "47 closed, 1 open"
