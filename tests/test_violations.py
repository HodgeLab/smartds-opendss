"""Tests for violation detection.

Every test here runs on synthetic frames: violation logic is pure, so it needs
neither an OpenDSS engine nor the external dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartds_opendss import violations
from smartds_opendss.config import AnalysisConfig

T0 = pd.Timestamp("2018-07-09 15:45")
T1 = pd.Timestamp("2018-07-09 16:00")


def buses(**columns) -> pd.DataFrame:
    frame = pd.DataFrame(columns)
    frame["phase"] = frame["phase"].astype("int8")
    return frame


def flows(**columns) -> pd.DataFrame:
    frame = pd.DataFrame(columns)
    frame["phase"] = frame["phase"].astype("int8")
    return frame


class TestVoltageViolations:
    def test_single_phase_undervoltage_survives_a_healthy_mean(self) -> None:
        # The failure the per-phase schema exists to prevent: mean([0.98, 1.01, 0.89])
        # is 0.96, comfortably inside ANSI Range A, while phase 3 is 6 points under.
        frame = buses(
            timestamp=T0,
            bus=["a", "a", "a"],
            phase=[1, 2, 3],
            v_pu=[0.98, 1.01, 0.89],
        )
        assert frame.v_pu.mean() > AnalysisConfig().v_min_pu  # the mean looks fine
        found = violations.voltage_violations(frame)
        assert len(found) == 1
        assert found.iloc[0].phase == 3
        assert found.iloc[0].kind == "undervoltage"

    def test_overvoltage_is_reported_with_its_limit(self) -> None:
        frame = buses(timestamp=T0, bus=["b"], phase=[1], v_pu=[1.07])
        found = violations.voltage_violations(frame)
        assert found.iloc[0].kind == "overvoltage"
        assert found.iloc[0].value == pytest.approx(1.07)
        assert found.iloc[0].limit == pytest.approx(1.05)

    def test_voltages_inside_the_band_are_not_reported(self) -> None:
        frame = buses(timestamp=T0, bus=["a", "b"], phase=[1, 2], v_pu=[0.96, 1.04])
        assert violations.voltage_violations(frame).empty

    def test_limits_are_exclusive_at_the_boundary(self) -> None:
        frame = buses(timestamp=T0, bus=["a", "b"], phase=[1, 2], v_pu=[0.95, 1.05])
        assert violations.voltage_violations(frame).empty

    def test_range_b_widens_the_band(self) -> None:
        frame = buses(timestamp=T0, bus=["a"], phase=[1], v_pu=[0.93])
        assert len(violations.voltage_violations(frame)) == 1
        assert violations.voltage_violations(frame, AnalysisConfig.ansi_range_b()).empty

    def test_buses_carry_no_terminal(self) -> None:
        frame = buses(timestamp=T0, bus=["a"], phase=[1], v_pu=[0.5])
        assert violations.voltage_violations(frame).iloc[0].terminal is pd.NA


class TestLoadingViolations:
    def test_overload_is_reported_against_the_normal_rating(self) -> None:
        frame = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l1"],
            terminal=[1],
            phase=[1],
            loading=[1.2],
            loading_emergency=[0.8],
        )
        found = violations.loading_violations(frame)
        assert found.iloc[0].severity == "normal"
        assert found.iloc[0].value == pytest.approx(1.2)
        assert found.iloc[0].limit == pytest.approx(1.0)

    def test_emergency_overload_is_escalated(self) -> None:
        frame = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l1"],
            terminal=[1],
            phase=[1],
            loading=[1.9],
            loading_emergency=[1.3],
        )
        found = violations.loading_violations(frame)
        assert found.iloc[0].severity == "emergency"
        # The reported value is the tier that set the severity.
        assert found.iloc[0].value == pytest.approx(1.3)

    def test_ground_conductors_are_excluded(self) -> None:
        # Node 0 is a neutral return, not a phase; its current is not measured
        # against a phase rating.
        frame = flows(
            timestamp=T0,
            element_type=["Transformer", "Transformer"],
            element=["t1", "t1"],
            terminal=[1, 1],
            phase=[1, 0],
            loading=[0.5, 99.0],
            loading_emergency=[0.4, 99.0],
        )
        assert violations.loading_violations(frame).empty

    def test_unrated_elements_are_never_reported(self) -> None:
        # NaN loading must not become an infinite one that reads as the worst
        # violation on the feeder.
        frame = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l2"],
            terminal=[1],
            phase=[1],
            loading=[np.nan],
            loading_emergency=[np.nan],
        )
        assert violations.loading_violations(frame).empty

    def test_transformer_terminals_are_reported_per_phase(self) -> None:
        # Loading is a terminal quantity, so a three-phase terminal yields three
        # identical rows; counting equipment means grouping by (element, terminal).
        frame = flows(
            timestamp=T0,
            element_type=["Transformer"] * 3,
            element=["t1"] * 3,
            terminal=[1, 1, 1],
            phase=[1, 2, 3],
            loading=[1.4] * 3,
            loading_emergency=[1.0] * 3,
        )
        found = violations.loading_violations(frame)
        assert len(found) == 3
        assert found.groupby(["element", "terminal"]).ngroups == 1

    def test_thresholds_come_from_the_config(self) -> None:
        frame = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l1"],
            terminal=[1],
            phase=[1],
            loading=[0.85],
            loading_emergency=[0.6],
        )
        assert violations.loading_violations(frame).empty
        strict = AnalysisConfig(normal_loading_limit=0.8)
        assert len(violations.loading_violations(frame, strict)) == 1


class TestFindViolations:
    def test_combines_both_kinds_worst_first(self) -> None:
        bus = buses(timestamp=T0, bus=["a", "b"], phase=[1, 1], v_pu=[0.94, 1.06])
        flow = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l1"],
            terminal=[1],
            phase=[1],
            loading=[1.5],
            loading_emergency=[0.9],
        )
        found = violations.find_violations(bus, flow)
        assert len(found) == 3
        # 50% over rating beats 1% under the voltage limit.
        assert found.iloc[0].kind == "overload"
        assert set(found.kind) == {"overload", "undervoltage", "overvoltage"}

    def test_sorted_within_each_timestamp(self) -> None:
        bus = buses(timestamp=[T1, T0], bus=["a", "b"], phase=[1, 1], v_pu=[0.80, 0.94])
        flow = flows(
            timestamp=[],
            element_type=[],
            element=[],
            terminal=[],
            phase=[],
            loading=[],
            loading_emergency=[],
        )
        found = violations.find_violations(bus, flow)
        assert list(found.timestamp) == [T0, T1]

    def test_a_clean_feeder_yields_an_empty_frame_with_the_schema(self) -> None:
        bus = buses(timestamp=T0, bus=["a"], phase=[1], v_pu=[1.0])
        flow = flows(
            timestamp=T0,
            element_type=["Line"],
            element=["l1"],
            terminal=[1],
            phase=[1],
            loading=[0.5],
            loading_emergency=[0.3],
        )
        found = violations.find_violations(bus, flow)
        assert found.empty
        assert list(found.columns) == violations.VIOLATION_COLUMNS

    def test_module_never_imports_the_engine(self) -> None:
        # Violation logic must stay usable on frames from any source -- including a
        # future QSTS run -- and testable with no engine present. Checked against the
        # import statements rather than the file text, which mentions the engine in
        # prose.
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(violations))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "opendssdirect" not in imported
        assert "dss" not in imported


@pytest.mark.needs_data
class TestAgainstRealDataset:
    """End-to-end wiring, which the synthetic tests above cannot cover.

    The reference feeder is clean under ANSI Range A -- zero violations across a
    whole peak day -- so real data alone would exercise none of this code. Tightening
    the limits proves the frames extracted by `results` actually flow through the
    checks, rather than leaving that verified only against hand-built frames.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def peak_frames(reference_case):
        from smartds_opendss import circuit, results
        from smartds_opendss.profiles import (
            build_load_setpoints,
            build_pv_setpoints,
            parse_loads,
            parse_pvsystems,
            peak_timestamp,
            read_summary,
        )

        peak = peak_timestamp(
            read_summary(reference_case.summary_file), reference_case.year
        )
        loads = build_load_setpoints(
            reference_case, parse_loads(reference_case.loads_file), peak, peak
        )
        pv = build_pv_setpoints(
            reference_case, parse_pvsystems(reference_case.pvsystems_file), peak, peak
        )
        circuit.solve_snapshot(reference_case, loads, pv)
        topology = results.capture_topology()
        return (
            results.extract_bus_voltages(topology, peak),
            results.extract_element_flows(topology, peak),
        )

    def test_reference_feeder_is_clean_under_ansi_range_a(self, peak_frames) -> None:
        bus, flow = peak_frames
        assert violations.find_violations(bus, flow).empty

    def test_tightened_limits_find_real_elements(self, peak_frames) -> None:
        bus, flow = peak_frames
        found = violations.find_violations(
            bus, flow, AnalysisConfig(v_max_pu=1.02, normal_loading_limit=0.3)
        )
        assert not found.empty
        assert {"overvoltage", "overload"} <= set(found.kind)
        assert set(found.element_type) <= {"Bus", "Line", "Transformer"}
        # Sorted worst-first, and every reported value really does exceed its limit.
        assert (found.value > found.limit).all()

    def test_ground_conductors_never_reach_the_report(self, peak_frames) -> None:
        # 516 of the reference feeder's transformer conductor slots are node 0.
        _, flow = peak_frames
        assert (flow.phase == 0).any()
        found = violations.loading_violations(
            flow, AnalysisConfig(normal_loading_limit=0.01)
        )
        assert not found.empty
        assert (found.phase > 0).all()
