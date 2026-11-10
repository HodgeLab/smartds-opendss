"""Tests for the substation command-line entrypoint.

The run logic is shared with the feeder script and tested in ``test_run.py`` and
``test_run_feeder.py``; what is tested here is what a substation run adds: no
``--feeder``, a ``feeder`` column on every output, bank loading, and the substation's
own reconciliation.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from conftest import REFERENCE_SUBSTATION, make_substation_case
from smartds_opendss import run
from smartds_opendss.attribution import SUBSTATION

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_substation.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_substation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_substation = _load_script()


def substation_args(
    scenario: str = "solar_high_batteries_none_timeseries",
) -> list[str]:
    return [
        "--region",
        "SFO",
        "--subregion",
        "P31U",
        "--scenario",
        scenario,
        "--substation",
        REFERENCE_SUBSTATION,
    ]


class TestArguments:
    def test_no_feeder_is_needed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        args = run_substation.parse_args([*substation_args(), "--peak-snapshot"])
        assert args.substation == REFERENCE_SUBSTATION
        assert not hasattr(args, "feeder")

    def test_a_feeder_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        with pytest.raises(SystemExit):
            run_substation.parse_args(
                [*substation_args(), "--feeder", "f", "--peak-snapshot"]
            )

    def test_a_window_must_be_chosen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        with pytest.raises(SystemExit):
            run_substation.parse_args(substation_args())

    def test_no_hardcoded_dataset_path_in_the_script(self) -> None:
        assert "/Volumes/" not in SCRIPT.read_text()


@pytest.mark.needs_data
class TestEndToEnd:
    def test_peak_snapshot_writes_attributed_results_and_reconciles(
        self, tmp_path: Path, capsys, monkeypatch
    ) -> None:
        case = make_substation_case(REFERENCE_SUBSTATION)
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        output = tmp_path / "out"
        assert (
            run_substation.main(
                [*substation_args(), "--peak-snapshot", "--output", str(output)]
            )
            == 0
        )

        printed = capsys.readouterr().out
        assert f"substation  {REFERENCE_SUBSTATION}  (4 feeders)" in printed
        assert "bank        sb10_p31uhs0_1247_trans_301: max" in printed
        assert "against Summary_data.csv at 2018-07-09 15:45" in printed
        assert "this substation carries" in printed
        assert "this feeder" not in printed

        feeders = {SUBSTATION, *(feeder.feeder for feeder in case.feeders())}
        for name in ("bus_voltages.parquet", "element_flows.parquet"):
            frame = pd.read_parquet(output / name)
            assert frame.feeder.notna().all()
            assert set(frame.feeder) == feeders, name
        found = pd.read_csv(output / "violations.csv")
        assert not found.empty and found.feeder.notna().all()
        assert set(found.feeder) <= feeders
        assert len(list((output / "plots").glob("*.png"))) == 8

    def test_peak_day_runs(self, capsys, monkeypatch) -> None:
        case = make_substation_case(REFERENCE_SUBSTATION, scenario="base_timeseries")
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        assert (
            run_substation.main([*substation_args("base_timeseries"), "--peak-day"])
            == 0
        )
        printed = capsys.readouterr().out
        assert "(96 steps," in printed
        # Without PV the reconciliation is exact, so no deviation note is printed.
        assert "NOTE" not in printed

    def test_a_window_without_the_peak_offers_no_comparison(
        self, capsys, monkeypatch
    ) -> None:
        case = make_substation_case(REFERENCE_SUBSTATION, scenario="base_timeseries")
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        run_substation.main(
            [
                *substation_args("base_timeseries"),
                "--start",
                "2018-01-01 00:00",
                "--end",
                "2018-01-01 00:15",
            ]
        )
        printed = capsys.readouterr().out
        assert "(2 steps," in printed
        assert "bank        " in printed
        assert "against Summary_data.csv" not in printed
