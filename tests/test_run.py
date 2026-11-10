"""Tests for the run driver shared by the feeder and substation scripts.

The end-to-end paths are exercised through the scripts themselves; see
``test_run_feeder.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartds_opendss import run
from smartds_opendss.config import FeederCase


@pytest.fixture
def synthetic_case(tmp_path: Path) -> FeederCase:
    """A case carrying only a Summary_data.csv, which is all window logic needs."""
    case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "f")
    case.summary_file.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "Total peak time real losses (kW)": 38.17,
                "Total peak time circuit power (kW)": 516.63,
                "Peak load day of year": 190,
                "Peak load hour of day": 15,
                "Peak load minute of hour": 45,
            }
        ]
    ).to_csv(case.summary_file, index=False)
    return case


class TestWindowResolution:
    def _args(self, **overrides):
        defaults = dict(peak_snapshot=False, peak_day=False, start=None, end=None)
        defaults.update(overrides)
        return type("Args", (), defaults)

    def test_peak_snapshot_is_a_single_timestamp(
        self, synthetic_case: FeederCase
    ) -> None:
        start, end, peak = run.resolve_window(
            self._args(peak_snapshot=True), synthetic_case
        )
        assert start == end == peak == pd.Timestamp("2018-07-09 15:45")

    def test_peak_day_spans_the_calendar_day(self, synthetic_case: FeederCase) -> None:
        start, end, peak = run.resolve_window(self._args(peak_day=True), synthetic_case)
        assert start == pd.Timestamp("2018-07-09 00:00")
        assert end == pd.Timestamp("2018-07-09 23:45")  # 96 steps, not 00:00 next day
        assert start <= peak <= end

    def test_explicit_window_is_passed_through(
        self, synthetic_case: FeederCase
    ) -> None:
        start, end, peak = run.resolve_window(
            self._args(
                start=pd.Timestamp("2018-01-01"), end=pd.Timestamp("2018-01-02")
            ),
            synthetic_case,
        )
        assert (start, end) == (pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-02"))
        assert peak == pd.Timestamp("2018-07-09 15:45")  # still reported


class TestConfig:
    def _args(self, **overrides):
        defaults = dict(
            voltage_range="a", normal_loading_limit=1.0, emergency_loading_limit=1.0
        )
        defaults.update(overrides)
        return type("Args", (), defaults)

    def test_range_a_is_the_default(self) -> None:
        config = run.build_config(self._args())
        assert config.v_min_pu == pytest.approx(0.95)

    def test_range_b_and_limits_are_honoured(self) -> None:
        config = run.build_config(
            self._args(voltage_range="b", normal_loading_limit=0.8)
        )
        assert config.v_min_pu == pytest.approx(0.9167)
        assert config.normal_loading_limit == pytest.approx(0.8)
