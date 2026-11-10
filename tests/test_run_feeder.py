"""Tests for the command-line entrypoint."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from conftest import (
    OPEN_TIE_FEEDER,
    OPEN_TIE_SUBREGION,
    REFERENCE_FEEDER,
    make_feeder_case,
)
from smartds_opendss import run

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_feeder.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_feeder", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_feeder = _load_script()


def feeder_args(scenario: str = "solar_high_batteries_none_timeseries") -> list[str]:
    return [
        "--region",
        "SFO",
        "--subregion",
        "P31U",
        "--scenario",
        scenario,
        "--substation",
        "p31uhs0_1247",
        "--feeder",
        "p31uhs0_1247--p31udt6339",
    ]


FEEDER_ARGS = feeder_args()

#: The feeder whose normally-open ties leave two buses de-energized. It ships no PV,
#: so it exists only under the base scenario.
OPEN_TIE_ARGS = [
    "--region",
    "SFO",
    "--subregion",
    OPEN_TIE_SUBREGION,
    "--scenario",
    "base_timeseries",
    "--substation",
    OPEN_TIE_FEEDER[0],
    "--feeder",
    OPEN_TIE_FEEDER[1],
]


class TestArguments:
    def test_root_falls_back_to_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        args = run_feeder.parse_args([*FEEDER_ARGS, "--peak-snapshot"])
        assert args.root == Path("/somewhere")

    def test_missing_root_is_an_error_not_a_hardcoded_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(run.ROOT_ENV_VAR, raising=False)
        with pytest.raises(SystemExit):
            run_feeder.parse_args([*FEEDER_ARGS, "--peak-snapshot"])

    def test_a_window_must_be_chosen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        with pytest.raises(SystemExit):
            run_feeder.parse_args(FEEDER_ARGS)

    def test_window_modes_are_mutually_exclusive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        with pytest.raises(SystemExit):
            run_feeder.parse_args([*FEEDER_ARGS, "--peak-snapshot", "--peak-day"])

    def test_start_without_end_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(run.ROOT_ENV_VAR, "/somewhere")
        with pytest.raises(SystemExit):
            run_feeder.parse_args([*FEEDER_ARGS, "--start", "2018-07-09 16:00"])

    def test_no_hardcoded_dataset_path_in_the_script(self) -> None:
        assert "/Volumes/" not in SCRIPT.read_text()


@pytest.mark.needs_data
class TestEndToEnd:
    def test_peak_snapshot_runs_and_reconciles(self, capsys, monkeypatch) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER)
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        assert run_feeder.main([*FEEDER_ARGS, "--peak-snapshot"]) == 0
        out = capsys.readouterr().out
        assert "1 step" in out
        assert "circuit power" in out
        assert "violations  none" in out

    def test_output_directory_gets_results_and_plots(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER)
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        destination = tmp_path / "out"
        assert (
            run_feeder.main(
                [*FEEDER_ARGS, "--peak-snapshot", "--output", str(destination)]
            )
            == 0
        )
        for name in ("bus_voltages.parquet", "element_flows.parquet", "violations.csv"):
            assert (destination / name).is_file()
        plots = sorted(path.name for path in (destination / "plots").glob("*.png"))
        assert plots == [
            # Lines and transformers get a map and a histogram each: their loadings
            # differ in both scale and physical basis, so sharing an axis hides one.
            "feeder_map_loading_lines.png",
            "feeder_map_loading_transformers.png",
            "feeder_map_voltage.png",
            "loading_histogram_lines.png",
            "loading_histogram_transformers.png",
            "top_loaded_elements.png",
            "voltage_profile.png",
            "voltage_timeseries.png",
        ]

    def test_no_plots_skips_only_the_plots(self, tmp_path: Path, monkeypatch) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER)
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        destination = tmp_path / "out"
        run_feeder.main(
            [
                *FEEDER_ARGS,
                "--peak-snapshot",
                "--output",
                str(destination),
                "--no-plots",
            ]
        )
        assert (destination / "bus_voltages.parquet").is_file()
        assert not (destination / "plots").exists()

    def test_comparison_is_taken_at_the_peak_not_the_last_step(
        self, capsys, monkeypatch
    ) -> None:
        # A peak-day run ends at midnight. Reading the engine after the loop would
        # compare midnight's totals against the reported peak -- an error of hundreds
        # of percent. Run on base_timeseries, which has no PV and so reconciles
        # essentially exactly at the peak; anything but ~0% here means the wrong step.
        case = make_feeder_case(*REFERENCE_FEEDER, scenario="base_timeseries")
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        run_feeder.main([*feeder_args("base_timeseries"), "--peak-day"])
        out = capsys.readouterr().out
        assert "96 steps" in out
        line = next(l for l in out.splitlines() if "circuit power" in l)
        percent = float(line.rsplit("(", 1)[1].rstrip(")%"))
        assert abs(percent) < 1.0

    def test_open_ties_run_and_their_islanded_buses_are_named(
        self, capsys, monkeypatch
    ) -> None:
        # Capturing this feeder used to raise #15013 on a disabled tie switch. With
        # the switches excluded, the two buses behind one of them are de-energized:
        # they solve to 0 pu, so they are dropped from the voltage results and said
        # so, rather than reported as the only violations on a healthy feeder.
        case = make_feeder_case(
            *OPEN_TIE_FEEDER, scenario="base_timeseries", subregion=OPEN_TIE_SUBREGION
        )
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        assert run_feeder.main([*OPEN_TIE_ARGS, "--peak-snapshot"]) == 0
        out = capsys.readouterr().out
        assert "islanded    2 bus(es)" in out
        assert "p30udt10493-p30udt9936x" in out
        assert "violations  none" in out
        assert "WARNING" not in out  # nor a wrong-voltage-base warning from their 0 pu

    def test_storage_scenarios_say_the_batteries_are_not_dispatched(
        self, capsys, monkeypatch
    ) -> None:
        # A scenario named "batteries_high" that quietly models nothing is exactly the
        # kind of thing a reader assumes has been modelled. SMART-DS ships no battery
        # dispatch, so the summary must say so rather than let the name imply it.
        case = make_feeder_case(
            *REFERENCE_FEEDER, scenario="solar_high_batteries_high_timeseries"
        )
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        run_feeder.main(
            [*feeder_args("solar_high_batteries_high_timeseries"), "--peak-snapshot"]
        )
        out = capsys.readouterr().out
        assert "storage" in out
        assert "NOT dispatched" in out
        assert "396 unit" in out

    def test_scenarios_without_storage_say_nothing_about_it(
        self, capsys, monkeypatch
    ) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER, scenario="base_timeseries")
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        run_feeder.main([*feeder_args("base_timeseries"), "--peak-snapshot"])
        assert "NOT dispatched" not in capsys.readouterr().out

    def test_a_window_without_the_peak_offers_no_comparison(
        self, capsys, monkeypatch
    ) -> None:
        case = make_feeder_case(*REFERENCE_FEEDER)
        monkeypatch.setenv(run.ROOT_ENV_VAR, str(case.smart_ds_root))
        run_feeder.main(
            [*FEEDER_ARGS, "--start", "2018-07-09 20:00", "--end", "2018-07-09 21:00"]
        )
        out = capsys.readouterr().out
        assert "Summary_data.csv" not in out
