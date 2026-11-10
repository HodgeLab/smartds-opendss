"""Tests for profile resolution and windowed loading.

Fixtures are generated rather than checked in: the load profiles are parquet, and a
binary fixture in the repository would be both opaque to review and larger than the
code it exercises.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartds_opendss import profiles
from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.profiles import (
    PROFILE_INTERVAL,
    build_load_setpoints,
    build_pv_setpoints,
    parse_loads,
    parse_pvsystems,
    peak_timestamp,
    read_summary,
)

LOADS_DSS = """\
New Load.load_p31ulv2984_1 conn=wye bus1=p31ulv2984.1 kV=0.12 model=1 kW=1.3 kvar=0.4 Phases=1 !yearly=res_kw_483_pu

New Load.load_p31ulv2984_2 conn=wye bus1=p31ulv2984.2 kV=0.12 model=1 kW=1.3 kvar=0.4 Phases=1 !yearly=res_kw_483_pu

New Load.load_p31ulv9999 conn=wye bus1=p31ulv9999.1.2.3 kV=0.48 model=1 kW=50 kvar=10 Phases=3 !yearly=com_kw_1010_pu
"""

PV_DSS = """\
New PVSystem.pv_a bus1=b1.1.2 phases=1 kV=0.24 Pmpp=5.0 irradiance=1 !yearly=SFO_37.5848_-122.0908_15_180
New PVSystem.pv_b bus1=b2.1.2 phases=1 kV=0.24 Pmpp=5.0 irradiance=1 !yearly=SFO_37.5848_-122.0908_15_180
"""

# Eight 15-minute intervals starting 2018-01-01 00:00 on the interval-beginning clock.
N_INTERVALS = 8
FIRST = pd.Timestamp("2018-01-01 00:00")
LAST = FIRST + (N_INTERVALS - 1) * PROFILE_INTERVAL


def _write_load_profile(
    path: Path, kw_base: float, *, time_as_string: bool = False
) -> None:
    """Write a parquet on the dataset's interval-*ending* clock.

    ``time_as_string`` reproduces how the commercial profiles actually store Time: a
    string with a fourth, always-zero field appended to the clock time.
    """
    ending = pd.date_range(FIRST + PROFILE_INTERVAL, periods=N_INTERVALS, freq="15min")
    pd.DataFrame(
        {
            "Time": (
                [t.strftime("%Y-%m-%d %H:%M:%S") + ":00" for t in ending]
                if time_as_string
                else ending
            ),
            "total_site_electricity_kw": [kw_base + i for i in range(N_INTERVALS)],
            "total_site_electricity_kvar": [
                (kw_base + i) / 10 for i in range(N_INTERVALS)
            ],
            "building": 1,
        }
    ).to_parquet(path)


def _write_solar_profile(path: Path) -> None:
    """Write a CSV on the dataset's interval-*beginning* clock, in W/m^2."""
    beginning = pd.date_range(FIRST, periods=N_INTERVALS, freq="15min")
    pd.DataFrame(
        {
            "Year": beginning.year,
            "Month": beginning.month,
            "Day": beginning.day,
            "Hour": beginning.hour,
            "Minute": beginning.minute,
            "GHI": 0.0,
            "PoA Irradiance (W/m^2)": [100.0 * i for i in range(N_INTERVALS)],
        }
    ).to_csv(path, index=False)


@pytest.fixture
def synthetic_case(tmp_path: Path) -> FeederCase:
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
    (case.loads_file).write_text(LOADS_DSS)
    (case.pvsystems_file).write_text(PV_DSS)
    case.load_data_dir.mkdir(parents=True)
    _write_load_profile(case.load_data_dir / "res_483.parquet", kw_base=10.0)
    _write_load_profile(case.load_data_dir / "com_1010.parquet", kw_base=100.0)
    case.solar_data_dir.mkdir(parents=True)
    _write_solar_profile(case.solar_data_dir / "SFO_37.5848_-122.0908_15_180_full.csv")
    return case


class TestParseLoads:
    def test_resolves_profile_file_and_class(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        assert refs["load_p31ulv2984_1"].profile_file == "res_483.parquet"
        assert refs["load_p31ulv2984_1"].load_class == "res"
        assert refs["load_p31ulv9999"].profile_file == "com_1010.parquet"
        assert refs["load_p31ulv9999"].load_class == "com"

    def test_center_tap_legs_are_halved(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        assert refs["load_p31ulv2984_1"].multiplier == 0.5
        assert refs["load_p31ulv2984_2"].multiplier == 0.5
        assert refs["load_p31ulv9999"].multiplier == 1.0

    def test_suffix_without_a_partner_is_not_halved(self, tmp_path: Path) -> None:
        # The failure mode the partner check exists to prevent: a real load whose
        # name merely happens to end in _1 must not be silently halved.
        path = tmp_path / "Loads.dss"
        path.write_text(
            "New Load.commercial_unit_1 bus1=b.1 kV=0.48 Phases=3 "
            "!yearly=com_kw_77_pu\n"
        )
        assert parse_loads(path)["commercial_unit_1"].multiplier == 1.0

    def test_partner_legs_with_different_profiles_raise(self, tmp_path: Path) -> None:
        path = tmp_path / "Loads.dss"
        path.write_text(
            "New Load.x_1 bus1=b.1 !yearly=res_kw_1_pu\n"
            "New Load.x_2 bus1=b.2 !yearly=res_kw_2_pu\n"
        )
        with pytest.raises(ValueError, match="different profiles"):
            parse_loads(path)

    def test_missing_yearly_comment_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "Loads.dss"
        path.write_text("New Load.orphan bus1=b.1 kV=0.12 Phases=1\n")
        with pytest.raises(ValueError, match="no !yearly="):
            parse_loads(path)

    def test_unrecognised_profile_token_raises(self, tmp_path: Path) -> None:
        # 'mesh' does not occur anywhere in SFO/P31U, but if it ever appears it must
        # fail loudly rather than resolve to a filename that does not exist.
        path = tmp_path / "Loads.dss"
        path.write_text("New Load.x bus1=b.1 !yearly=mesh_profile_thing\n")
        with pytest.raises(ValueError, match="does not match the expected"):
            parse_loads(path)


class TestParsePVSystems:
    def test_appends_full_csv_suffix(self, synthetic_case: FeederCase) -> None:
        refs = parse_pvsystems(synthetic_case.pvsystems_file)
        assert refs == {
            "pv_a": "SFO_37.5848_-122.0908_15_180_full.csv",
            "pv_b": "SFO_37.5848_-122.0908_15_180_full.csv",
        }

    def test_missing_yearly_comment_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "PVSystems.dss"
        path.write_text("New PVSystem.x bus1=b.1 Pmpp=5\n")
        with pytest.raises(ValueError, match="no !yearly="):
            parse_pvsystems(path)

    def test_absent_file_means_a_scenario_without_pv(self, tmp_path: Path) -> None:
        # base_timeseries and the solar_none_* scenarios ship no PVSystems.dss at all.
        assert parse_pvsystems(tmp_path / "PVSystems.dss") == {}


def _substation_with_feeders(
    tmp_path: Path, feeders: dict[str, dict[str, str]]
) -> SubstationCase:
    """A substation tree whose feeder directories hold the given ``.dss`` files."""
    case = SubstationCase(tmp_path, 2018, "SFO", "P31U", "s", "sub")
    for feeder, files in feeders.items():
        directory = case.model_dir() / f"sub--{feeder}"
        directory.mkdir(parents=True)
        for name, text in files.items():
            (directory / name).write_text(text)
    return case


class TestSubstationRefs:
    def test_loads_are_the_union_of_every_feeders(self, tmp_path: Path) -> None:
        other = LOADS_DSS.replace("p31ulv", "p31ulvX")
        case = _substation_with_feeders(
            tmp_path, {"a": {"Loads.dss": LOADS_DSS}, "b": {"Loads.dss": other}}
        )
        refs = profiles.load_refs(case)
        assert refs == {
            **parse_loads(case.feeders()[0].loads_file),
            **parse_loads(case.feeders()[1].loads_file),
        }
        assert len(refs) == 6
        # Center-tap halving survived the union.
        assert refs["load_p31ulvX2984_1"].multiplier == 0.5

    def test_a_load_declared_by_two_feeders_raises(self, tmp_path: Path) -> None:
        case = _substation_with_feeders(
            tmp_path,
            # The same names in another case: OpenDSS names are case-insensitive.
            {
                "a": {"Loads.dss": LOADS_DSS},
                "b": {"Loads.dss": LOADS_DSS.replace("Load.load_", "Load.LOAD_")},
            },
        )
        with pytest.raises(ValueError, match="declared by both 'sub--b' and 'sub--a'"):
            profiles.load_refs(case)

    def test_pv_is_the_union_and_a_feeder_without_pv_is_fine(
        self, tmp_path: Path
    ) -> None:
        case = _substation_with_feeders(
            tmp_path,
            {
                "a": {"Loads.dss": LOADS_DSS, "PVSystems.dss": PV_DSS},
                "b": {"Loads.dss": LOADS_DSS.replace("p31ulv", "p31ulvX")},
            },
        )
        assert set(profiles.pv_refs(case)) == {"pv_a", "pv_b"}

    def test_a_pv_system_declared_by_two_feeders_raises(self, tmp_path: Path) -> None:
        case = _substation_with_feeders(
            tmp_path, {"a": {"PVSystems.dss": PV_DSS}, "b": {"PVSystems.dss": PV_DSS}}
        )
        with pytest.raises(ValueError, match="PVSystem"):
            profiles.pv_refs(case)

    def test_a_feeder_case_reads_its_own_files(
        self, synthetic_case: FeederCase
    ) -> None:
        assert profiles.load_refs(synthetic_case) == parse_loads(
            synthetic_case.loads_file
        )
        assert profiles.pv_refs(synthetic_case) == parse_pvsystems(
            synthetic_case.pvsystems_file
        )


class TestPeakTimestamp:
    def _summary(self, tmp_path: Path, day: int, hour: int, minute: int) -> pd.Series:
        path = tmp_path / "Summary_data.csv"
        pd.DataFrame(
            [
                {
                    "Total peak time real losses (kW)": 38.17,
                    "Peak load day of year": day,
                    "Peak load hour of day": hour,
                    "Peak load minute of hour": minute,
                }
            ]
        ).to_csv(path, index=False)
        return read_summary(path)

    def test_day_of_year_is_one_indexed(self, tmp_path: Path) -> None:
        # Day 190 of 2018 is 9 July, not 10 July.
        summary = self._summary(tmp_path, day=190, hour=15, minute=45)
        assert peak_timestamp(summary, 2018) == pd.Timestamp("2018-07-09 15:45")

    def test_first_day_of_year_maps_to_january_first(self, tmp_path: Path) -> None:
        summary = self._summary(tmp_path, day=1, hour=0, minute=0)
        assert peak_timestamp(summary, 2018) == pd.Timestamp("2018-01-01 00:00")

    def test_multi_row_summary_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "Summary_data.csv"
        pd.DataFrame([{"a": 1}, {"a": 2}]).to_csv(path, index=False)
        with pytest.raises(ValueError, match="exactly one row"):
            read_summary(path)


class TestLoadSetpoints:
    def test_index_is_shifted_to_interval_beginning(
        self, synthetic_case: FeederCase
    ) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        setpoints = build_load_setpoints(synthetic_case, refs, FIRST, LAST)
        assert setpoints.timestamps[0] == FIRST
        assert setpoints.timestamps[-1] == LAST

    def test_multiplier_is_applied(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        setpoints = build_load_setpoints(synthetic_case, refs, FIRST, LAST)
        # res_483 starts at 10.0; each center-tap leg takes half, and the two legs
        # together must reconstitute the building.
        assert setpoints.kw.loc[FIRST, "load_p31ulv2984_1"] == pytest.approx(5.0)
        assert setpoints.kw.loc[FIRST, "load_p31ulv2984_2"] == pytest.approx(5.0)
        assert setpoints.kw.loc[FIRST, "load_p31ulv9999"] == pytest.approx(100.0)
        assert setpoints.kvar.loc[FIRST, "load_p31ulv2984_1"] == pytest.approx(0.5)

    def test_window_is_respected(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        start = FIRST + 2 * PROFILE_INTERVAL
        end = FIRST + 4 * PROFILE_INTERVAL
        setpoints = build_load_setpoints(synthetic_case, refs, start, end)
        assert list(setpoints.timestamps) == [
            start,
            start + PROFILE_INTERVAL,
            end,
        ]

    def test_each_distinct_profile_is_read_exactly_once(
        self, synthetic_case: FeederCase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Three loads draw on two files; the naive implementation opens three.
        reads: list[str] = []
        original = profiles.pd.read_parquet

        def counting_read(path, *args, **kwargs):
            reads.append(Path(path).name)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(profiles.pd, "read_parquet", counting_read)
        refs = parse_loads(synthetic_case.loads_file)
        build_load_setpoints(synthetic_case, refs, FIRST, LAST)
        assert sorted(reads) == ["com_1010.parquet", "res_483.parquet"]

    def test_missing_profile_file_raises(self, synthetic_case: FeederCase) -> None:
        (synthetic_case.load_data_dir / "res_483.parquet").unlink()
        refs = parse_loads(synthetic_case.loads_file)
        with pytest.raises(FileNotFoundError, match="res_483.parquet"):
            build_load_setpoints(synthetic_case, refs, FIRST, LAST)

    def test_window_outside_the_data_raises(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        with pytest.raises(ValueError, match="falls outside"):
            build_load_setpoints(
                synthetic_case, refs, FIRST, pd.Timestamp("2018-06-01 00:00")
            )

    def test_inverted_window_raises(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        with pytest.raises(ValueError, match="is after end"):
            build_load_setpoints(synthetic_case, refs, LAST, FIRST)

    def test_string_time_column_is_parsed(self, synthetic_case: FeederCase) -> None:
        # Every commercial profile in SFO/P31U stores Time as "2018-01-01 00:15:00:00",
        # which neither pandas' inference nor dateutil can parse. Residential profiles
        # store a real datetime64, so this only surfaces on a feeder with commercial
        # load.
        _write_load_profile(
            synthetic_case.load_data_dir / "com_1010.parquet",
            kw_base=100.0,
            time_as_string=True,
        )
        refs = parse_loads(synthetic_case.loads_file)
        setpoints = build_load_setpoints(synthetic_case, refs, FIRST, LAST)
        assert setpoints.timestamps[0] == FIRST
        assert setpoints.kw.loc[FIRST, "load_p31ulv9999"] == pytest.approx(100.0)

    def test_string_and_datetime_profiles_land_on_one_grid(
        self, synthetic_case: FeederCase
    ) -> None:
        # The two storage formats must not produce a one-interval offset between a
        # commercial and a residential load in the same run.
        _write_load_profile(
            synthetic_case.load_data_dir / "com_1010.parquet",
            kw_base=100.0,
            time_as_string=True,
        )
        refs = parse_loads(synthetic_case.loads_file)
        kw = build_load_setpoints(synthetic_case, refs, FIRST, LAST).kw
        assert not kw.isna().any().any()
        assert kw["load_p31ulv9999"].iloc[0] == pytest.approx(100.0)
        assert kw["load_p31ulv2984_1"].iloc[0] == pytest.approx(5.0)

    def test_unparseable_time_column_raises(self, synthetic_case: FeederCase) -> None:
        path = synthetic_case.load_data_dir / "com_1010.parquet"
        frame = pd.read_parquet(path)
        frame["Time"] = ["not a datetime"] * len(frame)
        frame.to_parquet(path)
        refs = parse_loads(synthetic_case.loads_file)
        with pytest.raises(ValueError, match="could not parse the Time column"):
            build_load_setpoints(synthetic_case, refs, FIRST, LAST)

    def test_load_class_is_reported_per_load(self, synthetic_case: FeederCase) -> None:
        refs = parse_loads(synthetic_case.loads_file)
        setpoints = build_load_setpoints(synthetic_case, refs, FIRST, LAST)
        assert setpoints.load_class["load_p31ulv2984_1"] == "res"
        assert setpoints.load_class["load_p31ulv9999"] == "com"


class TestPVSetpoints:
    def test_irradiance_is_converted_to_kw_per_m2(
        self, synthetic_case: FeederCase
    ) -> None:
        refs = parse_pvsystems(synthetic_case.pvsystems_file)
        setpoints = build_pv_setpoints(synthetic_case, refs, FIRST, LAST)
        # Third interval is 200 W/m^2.
        third = FIRST + 2 * PROFILE_INTERVAL
        assert setpoints.irradiance.loc[third, "pv_a"] == pytest.approx(0.2)

    def test_solar_index_is_not_shifted(self, synthetic_case: FeederCase) -> None:
        # The CSV is already interval-beginning; shifting it would misalign PV from
        # load by one interval.
        refs = parse_pvsystems(synthetic_case.pvsystems_file)
        setpoints = build_pv_setpoints(synthetic_case, refs, FIRST, LAST)
        assert setpoints.timestamps[0] == FIRST

    def test_shared_profile_is_read_once_and_expanded(
        self, synthetic_case: FeederCase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reads: list[str] = []
        original = profiles.pd.read_csv

        def counting_read(path, *args, **kwargs):
            reads.append(Path(path).name)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(profiles.pd, "read_csv", counting_read)
        refs = parse_pvsystems(synthetic_case.pvsystems_file)
        setpoints = build_pv_setpoints(synthetic_case, refs, FIRST, LAST)
        assert len(reads) == 1
        assert list(setpoints.irradiance.columns) == ["pv_a", "pv_b"]

    def test_feeder_without_pv_is_not_an_error(
        self, synthetic_case: FeederCase
    ) -> None:
        setpoints = build_pv_setpoints(synthetic_case, {}, FIRST, LAST)
        assert setpoints.irradiance.empty


@pytest.mark.needs_data
class TestAgainstRealDataset:
    def test_reference_feeder_parses(self, reference_case: FeederCase) -> None:
        refs = parse_loads(reference_case.loads_file)
        assert len(refs) == 1988
        assert len({ref.profile_file for ref in refs.values()}) == 335
        # Every load on this feeder is one leg of a center-tap pair.
        assert {ref.multiplier for ref in refs.values()} == {0.5}
        assert {ref.load_class for ref in refs.values()} == {"res"}

    def test_reference_peak_timestamp(self, reference_case: FeederCase) -> None:
        summary = read_summary(reference_case.summary_file)
        assert peak_timestamp(summary, reference_case.year) == pd.Timestamp(
            "2018-07-09 15:45"
        )

    def test_pv_parses(self, reference_case: FeederCase) -> None:
        refs = parse_pvsystems(reference_case.pvsystems_file)
        assert len(refs) == 646
        assert all(name.endswith("_full.csv") for name in refs.values())


def _named_setpoints(names: list[str], label: str, start: pd.Timestamp = FIRST):
    index = pd.date_range(start, periods=3, freq="15min")
    frame = pd.DataFrame(1.0, index=index, columns=names)
    return profiles.LoadSetpoints(frame, frame / 10, pd.Series(label, index=names))


class TestCombinedSetpoints:
    def test_columns_and_classes_are_joined(self) -> None:
        both = _named_setpoints(["a", "b"], "res").combined(
            _named_setpoints(["ev_a"], "ev")
        )
        assert list(both.kw.columns) == ["a", "b", "ev_a"]
        assert list(both.kvar.columns) == ["a", "b", "ev_a"]
        assert both.load_class.to_dict() == {"a": "res", "b": "res", "ev_a": "ev"}

    def test_different_timestamps_raise(self) -> None:
        later = _named_setpoints(["ev_a"], "ev", FIRST + PROFILE_INTERVAL)
        with pytest.raises(ValueError, match="different timestamps"):
            _named_setpoints(["a"], "res").combined(later)

    def test_a_load_in_both_sets_raises(self) -> None:
        with pytest.raises(ValueError, match="in both sets"):
            _named_setpoints(["a"], "res").combined(_named_setpoints(["A"], "ev"))
