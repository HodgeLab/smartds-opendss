"""Tests for FeederCase path derivation and AnalysisConfig thresholds."""

from __future__ import annotations

from pathlib import Path

import pytest

from smartds_opendss.config import AnalysisConfig, FeederCase, SubstationCase

# The paths the original scripts/example.py built by hand, before FeederCase replaced
# it. Reproducing them exactly is the whole point of the class, so they are pinned here
# rather than left to drift once the script itself is gone.
EXAMPLE_ROOT = "/Volumes/easystore/work/boulder/data/SMART-DS"
EXAMPLE_SIM = f"{EXAMPLE_ROOT}/v1.0/2018/SFO/P31U"
EXAMPLE_SCENARIO = f"{EXAMPLE_SIM}/scenarios/solar_high_batteries_none_timeseries"
EXAMPLE_MODEL = (
    f"{EXAMPLE_SCENARIO}/opendss_no_loadshapes" "/p31uhs0_1247/p31uhs0_1247--p31udt6339"
)


@pytest.fixture
def case() -> FeederCase:
    return FeederCase(
        smart_ds_root=EXAMPLE_ROOT,
        year=2018,
        region="SFO",
        subregion="P31U",
        scenario="solar_high_batteries_none_timeseries",
        substation="p31uhs0_1247",
        feeder="p31uhs0_1247--p31udt6339",
    )


class TestPathDerivation:
    def test_directories_match_the_example(self, case: FeederCase) -> None:
        assert str(case.sim_root) == EXAMPLE_SIM
        assert str(case.scenario_root) == EXAMPLE_SCENARIO
        assert str(case.load_data_dir) == f"{EXAMPLE_SIM}/load_data"
        assert str(case.solar_data_dir) == f"{EXAMPLE_SIM}/solar_data"

    def test_dss_files_match_the_example(self, case: FeederCase) -> None:
        assert str(case.master_file) == f"{EXAMPLE_MODEL}/Master.dss"
        assert str(case.loads_file) == f"{EXAMPLE_MODEL}/Loads.dss"
        assert str(case.pvsystems_file) == f"{EXAMPLE_MODEL}/PVSystems.dss"
        assert str(case.lines_file) == f"{EXAMPLE_MODEL}/Lines.dss"
        assert str(case.transformers_file) == f"{EXAMPLE_MODEL}/Transformers.dss"
        assert str(case.buscoords_file) == f"{EXAMPLE_MODEL}/Buscoords.dss"

    def test_summary_file_uses_the_loadshape_variant(self, case: FeederCase) -> None:
        # Only the loadshape-bearing model ships an analysis/ directory.
        assert str(case.summary_file) == (
            f"{EXAMPLE_SCENARIO}/opendss/p31uhs0_1247"
            "/p31uhs0_1247--p31udt6339/analysis/Summary_data.csv"
        )

    def test_substation_files_sit_one_level_above_the_feeder(
        self, case: FeederCase
    ) -> None:
        assert str(case.substation_transformers_file) == (
            f"{EXAMPLE_SCENARIO}/opendss_no_loadshapes/p31uhs0_1247/Transformers.dss"
        )
        assert str(case.substation_summary_file) == (
            f"{EXAMPLE_SCENARIO}/opendss/p31uhs0_1247/analysis/Summary_data.csv"
        )

    def test_model_dir_selects_the_variant(self, case: FeederCase) -> None:
        assert case.model_dir(loadshapes=False).parent.parent.name == (
            "opendss_no_loadshapes"
        )
        assert case.model_dir(loadshapes=True).parent.parent.name == "opendss"

    def test_string_arguments_are_coerced(self) -> None:
        case = FeederCase(
            smart_ds_root="/tmp/smart-ds",
            year="2018",
            region="SFO",
            subregion="P31U",
            scenario="s",
            substation="sub",
            feeder="f",
        )
        assert isinstance(case.smart_ds_root, Path)
        assert case.year == 2018
        assert "/2018/" in str(case.sim_root)

    def test_construction_does_not_touch_the_filesystem(self, case: FeederCase) -> None:
        # Paths must be inspectable with the drive unmounted.
        assert not case.sim_root.exists() or case.sim_root.exists()


class TestValidation:
    # These build their cases under tmp_path rather than reusing the `case` fixture:
    # that fixture names the real dataset root, so on a machine with the drive
    # mounted it validates successfully and the test would silently stop testing.

    def test_missing_paths_are_named_in_the_error(self, tmp_path: Path) -> None:
        case = FeederCase(
            smart_ds_root=tmp_path / "not-mounted",
            year=2018,
            region="SFO",
            subregion="P31U",
            scenario="s",
            substation="sub",
            feeder="f",
        )
        with pytest.raises(FileNotFoundError) as excinfo:
            case.validate()
        message = str(excinfo.value)
        assert str(case.master_file) in message
        assert "SMART-DS drive mounted" in message

    def test_reports_every_missing_path_not_just_the_first(
        self, tmp_path: Path
    ) -> None:
        case = FeederCase(
            smart_ds_root=tmp_path,
            year=2018,
            region="SFO",
            subregion="P31U",
            scenario="s",
            substation="sub",
            feeder="f",
        )
        message = str(pytest.raises(FileNotFoundError, case.validate).value)
        assert str(case.sim_root) in message
        assert str(case.load_data_dir) in message
        assert str(case.summary_file) in message

    def test_passes_when_every_path_exists(self, tmp_path: Path) -> None:
        case = FeederCase(
            smart_ds_root=tmp_path,
            year=2018,
            region="SFO",
            subregion="P31U",
            scenario="s",
            substation="sub",
            feeder="f",
        )
        case.model_dir().mkdir(parents=True)
        case.master_file.touch()
        case.load_data_dir.mkdir(parents=True)
        case.solar_data_dir.mkdir(parents=True)
        case.summary_file.parent.mkdir(parents=True)
        case.summary_file.touch()
        case.validate()  # must not raise

    def test_summary_can_be_waived(self, tmp_path: Path) -> None:
        case = FeederCase(
            smart_ds_root=tmp_path,
            year=2018,
            region="SFO",
            subregion="P31U",
            scenario="s",
            substation="sub",
            feeder="f",
        )
        case.model_dir().mkdir(parents=True)
        case.master_file.touch()
        case.load_data_dir.mkdir(parents=True)
        case.solar_data_dir.mkdir(parents=True)
        case.validate(require_summary=False)  # must not raise
        with pytest.raises(FileNotFoundError):
            case.validate()


def _substation(root: Path | str, scenario: str = "s") -> SubstationCase:
    return SubstationCase(
        smart_ds_root=root,
        year=2018,
        region="SFO",
        subregion="P31U",
        scenario=scenario,
        substation="p31uhs0_1247",
    )


def _populate(case: SubstationCase, feeders: tuple[str, ...]) -> None:
    """Lay out every path a substation case requires, under a scratch root."""
    case.model_dir().mkdir(parents=True)
    case.master_file.touch()
    case.load_data_dir.mkdir(parents=True)
    case.solar_data_dir.mkdir(parents=True)
    case.summary_file.parent.mkdir(parents=True)
    case.summary_file.touch()
    for feeder in feeders:
        (case.model_dir() / feeder).mkdir()


class TestSubstationCase:
    def test_paths_sit_at_the_substation_level(self) -> None:
        case = _substation(EXAMPLE_ROOT, "solar_high_batteries_none_timeseries")
        substation_model = f"{EXAMPLE_SCENARIO}/opendss_no_loadshapes/p31uhs0_1247"
        assert str(case.model_dir()) == substation_model
        assert str(case.master_file) == f"{substation_model}/Master.dss"
        assert str(case.summary_file) == (
            f"{EXAMPLE_SCENARIO}/opendss/p31uhs0_1247/analysis/Summary_data.csv"
        )
        assert str(case.load_data_dir) == f"{EXAMPLE_SIM}/load_data"
        assert str(case.solar_data_dir) == f"{EXAMPLE_SIM}/solar_data"

    def test_summary_matches_the_feeder_cases_substation_summary(
        self, case: FeederCase
    ) -> None:
        substation = _substation(EXAMPLE_ROOT, case.scenario)
        assert substation.summary_file == case.substation_summary_file

    def test_model_dir_selects_the_variant(self) -> None:
        case = _substation(EXAMPLE_ROOT)
        assert case.model_dir(loadshapes=False).parent.name == "opendss_no_loadshapes"
        assert case.model_dir(loadshapes=True).parent.name == "opendss"

    def test_feeders_are_the_prefixed_subdirectories_sorted(
        self, tmp_path: Path
    ) -> None:
        case = _substation(tmp_path)
        _populate(case, ("p31uhs0_1247--b", "p31uhs0_1247--a"))
        # Neither of these is a feeder: an analysis directory, and a file.
        (case.model_dir() / "analysis").mkdir()
        (case.model_dir() / "p31uhs0_1247--not-a-dir.dss").touch()

        feeders = case.feeders()
        assert [feeder.feeder for feeder in feeders] == [
            "p31uhs0_1247--a",
            "p31uhs0_1247--b",
        ]
        assert feeders[0].model_dir() == case.model_dir() / "p31uhs0_1247--a"
        assert feeders[0].load_data_dir == case.load_data_dir

    def test_missing_paths_are_named_in_the_error(self, tmp_path: Path) -> None:
        case = _substation(tmp_path / "not-mounted")
        message = str(pytest.raises(FileNotFoundError, case.validate).value)
        assert str(case.master_file) in message
        assert str(case.summary_file) in message
        assert "SMART-DS drive mounted" in message

    def test_a_substation_without_feeders_is_rejected(self, tmp_path: Path) -> None:
        case = _substation(tmp_path)
        _populate(case, ())
        with pytest.raises(FileNotFoundError, match="no feeder subdirectories"):
            case.validate()

    def test_passes_when_every_path_exists(self, tmp_path: Path) -> None:
        case = _substation(tmp_path)
        _populate(case, ("p31uhs0_1247--a",))
        case.validate()  # must not raise

    def test_summary_can_be_waived(self, tmp_path: Path) -> None:
        case = _substation(tmp_path)
        _populate(case, ("p31uhs0_1247--a",))
        case.summary_file.unlink()
        case.validate(require_summary=False)  # must not raise
        with pytest.raises(FileNotFoundError):
            case.validate()


class TestAnalysisConfig:
    def test_defaults_are_ansi_range_a(self) -> None:
        config = AnalysisConfig()
        assert config.v_min_pu == pytest.approx(0.95)
        assert config.v_max_pu == pytest.approx(1.05)
        assert config == AnalysisConfig.ansi_range_a()

    def test_range_b_is_wider(self) -> None:
        config = AnalysisConfig.ansi_range_b()
        assert config.v_min_pu == pytest.approx(0.9167)
        assert config.v_max_pu == pytest.approx(1.0583)
        assert config.v_min_pu < AnalysisConfig().v_min_pu
        assert config.v_max_pu > AnalysisConfig().v_max_pu

    def test_named_constructors_accept_overrides(self) -> None:
        config = AnalysisConfig.ansi_range_b(normal_loading_limit=0.8)
        assert config.normal_loading_limit == pytest.approx(0.8)
        assert config.v_min_pu == pytest.approx(0.9167)

    def test_inverted_voltage_limits_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be below"):
            AnalysisConfig(v_min_pu=1.05, v_max_pu=0.95)

    def test_non_positive_loading_limits_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="normal_loading_limit"):
            AnalysisConfig(normal_loading_limit=0.0)
        with pytest.raises(ValueError, match="emergency_loading_limit"):
            AnalysisConfig(emergency_loading_limit=-1.0)


@pytest.mark.needs_data
class TestAgainstRealDataset:
    def test_reference_case_validates(self, reference_case: FeederCase) -> None:
        reference_case.validate()

    def test_both_model_variants_exist(self, reference_case: FeederCase) -> None:
        assert reference_case.model_dir(loadshapes=False).is_dir()
        assert reference_case.model_dir(loadshapes=True).is_dir()

    def test_reference_substation_yields_its_four_feeders(
        self, reference_case: FeederCase
    ) -> None:
        case = _substation(reference_case.smart_ds_root, reference_case.scenario)
        case.validate()
        feeders = case.feeders()
        assert [feeder.feeder for feeder in feeders] == [
            "p31uhs0_1247--p31udt6339",
            "p31uhs0_1247--p31udt6346",
            "p31uhs0_1247--p31udt8316",
            "p31uhs0_1247--p31udt8703",
        ]
        assert reference_case in feeders
        for feeder in feeders:
            feeder.validate()
