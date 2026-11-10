"""Tests for per-phase result extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import opendssdirect as dss
import pandas as pd
import pytest

from conftest import OPEN_TIE_FEEDER, OPEN_TIE_SUBREGION, make_feeder_case
from smartds_opendss import circuit, results
from smartds_opendss.config import FeederCase

TIMESTAMP = pd.Timestamp("2018-07-09 15:45")

# A three-phase primary feeding a two-phase lateral, so phase identity cannot be
# assumed to run 1/2/3, plus a transformer whose node order includes ground.
MASTER = """\
Clear
New Circuit.tiny bus1=sourcebus basekv=12.47 pu=1.0
New Line.l(r:src-mid) bus1=sourcebus.1.2.3 bus2=mid.1.2.3 length=1 units=km normamps=100 emergamps=150
New Line.l2 bus1=mid.2.3 bus2=lat.2.3 length=1 units=km normamps=50 emergamps=75
New Transformer.t1 windings=2 buses=[mid.1.2.3, sec.1.2.3] conns=[delta wye] kvs=[12.47 0.48] kvas=[500 500] xhl=2
New Load.load_a bus1=lat.2.3 kV=12.47 phases=1 kW=10 kvar=1
New Load.load_b bus1=sec.1.2.3 kV=0.48 phases=3 kW=20 kvar=2
New energymeter.m1 element=Line.l(r:src-mid)
Set Voltagebases=[12.47, 0.48]
Calcvoltagebases
"""

# Never runs Calcvoltagebases, so every base stays at zero.
MASTER_NO_CALC = MASTER.replace("Calcvoltagebases\n", "")

# Declares only the primary base. Calcvoltagebases does NOT leave `sec` at zero -- it
# silently assigns the nearest declared base, so the 277 V secondary is measured
# against 7.2 kV and reads ~0.038 pu. Loads clean, solves clean, quietly wrong.
MASTER_MISMATCHED_BASE = MASTER.replace(
    "Set Voltagebases=[12.47, 0.48]", "Set Voltagebases=[12.47]"
)


# A normally-open tie switch, declared `enabled=n`, as SMART-DS ships on most feeders.
# OpenDSS allocates no NodeRef for an element that is out of the circuit, so
# NodeOrder() on it raises "Nodes are not initialized" (#15013) -- an error about the
# element, not about the solution.
MASTER_WITH_OPEN_SWITCH = MASTER.replace(
    "New energymeter.m1",
    "New Line.tie bus1=mid.1.2.3 bus2=tie.1.2.3 length=0.001 units=km normamps=100 "
    "enabled=n\nNew energymeter.m1",
)


def _load(tmp_path: Path, master: str = MASTER) -> FeederCase:
    case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "f")
    case.model_dir().mkdir(parents=True)
    case.master_file.write_text(master)
    circuit.load_feeder(case, cache=tmp_path / "cache")
    dss.Solution.Solve()
    return case


class TestCaptureTopology:
    def test_node_names_split_into_bus_and_phase(self, tmp_path: Path) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        lateral = topology.nodes[topology.nodes.bus == "lat"]
        # The lateral is connected on phases 2 and 3 -- not 1 and 2.
        assert sorted(lateral.phase) == [2, 3]

    def test_records_a_voltage_base_per_node(self, tmp_path: Path) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        bases = topology.nodes.groupby("bus", observed=True).kv_base.first()
        assert bases["mid"] == pytest.approx(12.47 / np.sqrt(3), rel=1e-3)
        assert bases["sec"] == pytest.approx(0.48 / np.sqrt(3), rel=1e-3)

    def test_zero_voltage_base_raises(self, tmp_path: Path) -> None:
        _load(tmp_path, MASTER_NO_CALC)
        with pytest.raises(RuntimeError, match="kVBase == 0"):
            results.capture_topology()

    def test_zero_voltage_base_check_can_be_waived(self, tmp_path: Path) -> None:
        _load(tmp_path, MASTER_NO_CALC)
        topology = results.capture_topology(require_voltage_bases=False)
        assert (topology.nodes.kv_base == 0).any()


class TestImplausibleVoltageBases:
    def test_mismatched_base_is_detected(self, tmp_path: Path) -> None:
        # The dangerous case: the model loads and solves cleanly, and every base is
        # non-zero, but the secondary is measured against the primary's base.
        _load(tmp_path, MASTER_MISMATCHED_BASE)
        topology = results.capture_topology()
        assert (topology.nodes.kv_base > 0).all()  # the zero-check would not fire

        frame = results.extract_bus_voltages(topology, TIMESTAMP)
        suspect = results.implausible_voltage_bases(frame)
        assert "sec" in set(suspect.bus.astype(str))
        assert suspect.iloc[0].v_pu_max < 0.1

    def test_a_healthy_feeder_reports_nothing(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_bus_voltages(results.capture_topology(), TIMESTAMP)
        assert results.implausible_voltage_bases(frame).empty

    def test_a_real_violation_is_not_flagged_as_a_base_problem(
        self, tmp_path: Path
    ) -> None:
        # 0.93 pu is a genuine undervoltage; it must not be mistaken for a bad base.
        frame = pd.DataFrame(
            {
                "bus": ["a", "b"],
                "phase": [1, 2],
                "v_pu": [0.93, 1.06],
                "kv_base": [7.2, 7.2],
            }
        )
        assert results.implausible_voltage_bases(frame).empty

    def test_element_names_with_parentheses_and_colons_round_trip(
        self, tmp_path: Path
    ) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        assert "l(r:src-mid)" in set(topology.slots.element.astype(str))

    def test_disabled_element_is_excluded_and_recorded(self, tmp_path: Path) -> None:
        # Capturing it would raise #15013 on NodeOrder(); it also carries no flow, so
        # it is left out -- but named, so the exclusion is not silent.
        _load(tmp_path, MASTER_WITH_OPEN_SWITCH)
        topology = results.capture_topology()
        assert "tie" in dss.Lines.AllNames()
        assert topology.disabled == (("Line", "tie"),)
        assert ("Line", "tie") not in topology.elements
        assert "tie" not in set(topology.slots.element.astype(str))

    def test_slot_order_matches_powers_order(self, tmp_path: Path) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        total = 0
        for element_type, element in topology.elements:
            dss.Circuit.SetActiveElement(f"{element_type}.{element}")
            total += len(dss.CktElement.Powers()) // 2
        assert total == len(topology.slots)


class TestBusVoltages:
    def test_one_row_per_node_with_no_averaging(self, tmp_path: Path) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        frame = results.extract_bus_voltages(topology, TIMESTAMP)
        assert len(frame) == len(dss.Circuit.AllNodeNames())
        # The source bus keeps three distinct phase rows rather than one mean.
        source = frame[frame.bus == "sourcebus"]
        assert len(source) == 3
        assert source.v_angle_deg.nunique() == 3

    def test_per_unit_is_consistent_with_volts_and_base(self, tmp_path: Path) -> None:
        # Catches a mismatch between AllBusMagPu and AllBusVolts orderings, which
        # would otherwise pair each node's per-unit value with another's volts.
        _load(tmp_path)
        topology = results.capture_topology()
        frame = results.extract_bus_voltages(topology, TIMESTAMP)
        derived = frame.v_volts / (frame.kv_base * 1000)
        assert np.allclose(derived, frame.v_pu, rtol=1e-6)

    def test_ground_never_appears_as_a_bus_phase(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_bus_voltages(results.capture_topology(), TIMESTAMP)
        assert (frame.phase > 0).all()

    def test_timestamp_is_stamped_on_every_row(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_bus_voltages(results.capture_topology(), TIMESTAMP)
        assert (frame.timestamp == TIMESTAMP).all()


class TestElementFlows:
    def test_covers_lines_and_transformers(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        assert set(frame.element_type.astype(str)) == {"Line", "Transformer"}

    def test_terminals_are_numbered_from_one(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        line = frame[frame.element.astype(str) == "l2"]
        assert sorted(line.terminal.unique()) == [1, 2]

    def test_ground_conductors_are_retained_as_phase_zero(self, tmp_path: Path) -> None:
        # Dropping them would make a terminal's conductors stop summing to its total.
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        transformer = frame[frame.element_type.astype(str) == "Transformer"]
        assert (transformer.phase == results.GROUND_NODE).any()

    def test_two_phase_line_reports_its_actual_phases(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        line = frame[frame.element.astype(str) == "l2"]
        assert sorted(line.phase.unique()) == [2, 3]

    def test_line_loading_is_current_over_ampacity(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        line = frame[frame.element.astype(str) == "l2"]
        assert np.allclose(line.loading, line.i_amps / 50.0)
        assert np.allclose(line.loading_emergency, line.i_amps / 75.0)

    def test_transformer_loading_is_apparent_power_over_kva(
        self, tmp_path: Path
    ) -> None:
        # A transformer's CktElement.NormalAmps() is referred to winding one, so
        # using it on the low-voltage winding would inflate loading by the turns
        # ratio -- 12.9 instead of 0.4 on the reference feeder.
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        transformer = frame[frame.element_type.astype(str) == "Transformer"]
        assert np.allclose(
            transformer.loading, transformer.s_kva / transformer.rating_kva
        )
        # 500 kVA nameplate -> 1.1x normal, 1.5x emergency.
        assert transformer.rating_kva.unique() == pytest.approx([550.0])
        assert transformer.emerg_kva.unique() == pytest.approx([750.0])

    def test_transformer_current_ratings_are_withheld(self, tmp_path: Path) -> None:
        # Reported as NaN rather than as a primary-referred number that would be
        # wrong on every other winding.
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        transformer = frame[frame.element_type.astype(str) == "Transformer"]
        assert transformer.norm_amps.isna().all()
        assert transformer.emerg_amps.isna().all()
        line = frame[frame.element_type.astype(str) == "Line"]
        assert line.rating_kva.isna().all()

    def test_apparent_power_is_summed_across_a_terminal(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        terminal = frame[
            (frame.element.astype(str) == "l(r:src-mid)") & (frame.terminal == 1)
        ]
        expected = np.hypot(terminal.p_kw.sum(), terminal.q_kvar.sum())
        assert terminal.s_kva.unique() == pytest.approx([expected])

    def test_unrated_element_yields_nan_not_infinite_loading(
        self, tmp_path: Path
    ) -> None:
        _load(tmp_path)
        dss.Text.Command("Edit Line.l2 normamps=0 emergamps=0")
        dss.Solution.Solve()
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        line = frame[frame.element.astype(str) == "l2"]
        assert line.loading.isna().all()
        assert not np.isinf(line.loading).any()

    def test_power_is_signed_into_the_element(self, tmp_path: Path) -> None:
        _load(tmp_path)
        frame = results.extract_element_flows(results.capture_topology(), TIMESTAMP)
        line = frame[frame.element.astype(str) == "l2"]
        # Real power enters at terminal 1 and leaves at terminal 2.
        assert line[line.terminal == 1].p_kw.sum() > 0
        assert line[line.terminal == 2].p_kw.sum() < 0

    def test_disabled_element_does_not_look_like_a_stale_topology(
        self, tmp_path: Path
    ) -> None:
        # The staleness guard counts the circuit's elements, so it has to allow for
        # the ones capture deliberately left out.
        _load(tmp_path, MASTER_WITH_OPEN_SWITCH)
        topology = results.capture_topology()
        frame = results.extract_element_flows(topology, TIMESTAMP)
        assert "tie" not in set(frame.element.astype(str))

    def test_stale_topology_is_detected(self, tmp_path: Path) -> None:
        _load(tmp_path)
        topology = results.capture_topology()
        dss.Text.Command("New Line.extra bus1=mid.1 bus2=extra.1 length=1 units=km")
        with pytest.raises(RuntimeError, match="no longer matches"):
            results.extract_element_flows(topology, TIMESTAMP)


class TestLoadKwByClass:
    def test_splits_engine_load_by_class(self, tmp_path: Path) -> None:
        _load(tmp_path)
        by_class = results.load_kw_by_class(
            pd.Series({"load_a": "res", "LOAD_B": "ev"})
        )
        assert by_class.sum() == pytest.approx(results.engine_totals()["load_kw"])
        assert by_class["res"] == pytest.approx(10, rel=1e-3)
        assert by_class["ev"] == pytest.approx(20, rel=1e-3)

    def test_a_load_without_a_class_raises(self, tmp_path: Path) -> None:
        _load(tmp_path)
        with pytest.raises(KeyError, match="no load_class"):
            results.load_kw_by_class(pd.Series({"load_a": "res"}))


# A substation bank under load, its RegControl set as SMART-DS sets them.
MASTER_WITH_REGULATOR = """\
Clear
New Circuit.reg bus1=src basekv=69 pu=1.0
New Transformer.bank phases=3 windings=2 buses=[src, lo] conns=[delta wye] kvs=[69 12.47] kvas=[10000 10000] xhl=8 numtaps=32 maxtap=1.1 mintap=0.9
New Load.l bus1=lo kV=12.47 phases=3 kW=8000 kvar=2000
New RegControl.r1 transformer=bank winding=2 vreg=123.6 band=2 ptratio=60
New energymeter.m element=Transformer.bank
Set Voltagebases=[69, 12.47]
Calcvoltagebases
"""


class TestRegControls:
    def test_taps_of_a_regulated_bank(self, tmp_path: Path) -> None:
        _load(tmp_path, MASTER_WITH_REGULATOR)
        taps = results.extract_taps(TIMESTAMP)
        assert taps.regcontrol.tolist() == ["r1"]
        # The load pulls the bus down, so the regulator boosts it back into band.
        assert taps.tap.iloc[0] > 0

    def test_a_disabled_regcontrol_is_left_out(self, tmp_path: Path) -> None:
        _load(
            tmp_path,
            MASTER_WITH_REGULATOR.replace("ptratio=60", "ptratio=60 enabled=n"),
        )
        assert results.extract_taps(TIMESTAMP).empty


@pytest.mark.needs_data
class TestAgainstRealDataset:
    @staticmethod
    @pytest.fixture(scope="class")
    def solved(reference_case: FeederCase) -> results.Topology:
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
        return results.capture_topology()

    def test_reference_feeder_has_no_zero_voltage_bases(
        self, solved: results.Topology
    ) -> None:
        assert (solved.nodes.kv_base > 0).all()

    def test_node_and_slot_counts(self, solved: results.Topology) -> None:
        assert len(solved.nodes) == 3778
        assert len(solved.elements) == 1875 + 172

    def test_two_phase_secondary_dominates(self, solved: results.Topology) -> None:
        # 1,434 of 1,875 lines are two-phase center-tap secondary, which is why
        # phase identity is read from the circuit rather than assumed.
        lines = solved.slots[solved.slots.element_type.astype(str) == "Line"]
        per_line = lines.groupby("element", observed=True).phase.nunique()
        assert (per_line == 2).sum() > (per_line == 3).sum()

    def test_no_element_is_falsely_overloaded(self, solved: results.Topology) -> None:
        # Guards the transformer-rating bug: dividing secondary current by a
        # primary-referred ampacity reported 668 slots above 1.0 on this feeder, with
        # a maximum of 12.9. The true maxima are well under unity.
        frame = results.extract_element_flows(solved, TIMESTAMP)
        assert (frame.loading.dropna() < 1.0).all()

    def test_real_element_names_survive(self, solved: results.Topology) -> None:
        names = set(solved.slots.element.astype(str))
        assert any("(r:" in name for name in names)
        assert names >= set(dss.Lines.AllNames())


@pytest.mark.needs_data
def test_open_ties_are_excluded_from_a_real_feeder() -> None:
    # This feeder is the one that surfaced #15013: capturing its two normally-open
    # tie switches raised on NodeOrder(), 880 elements into the walk.
    case = make_feeder_case(
        *OPEN_TIE_FEEDER, scenario="base_timeseries", subregion=OPEN_TIE_SUBREGION
    )
    case.validate()
    circuit.load_feeder(case)
    topology = results.capture_topology()
    assert len(topology.disabled) == 2
    assert all(kind == "Line" and "switch" in name for kind, name in topology.disabled)
    assert len(topology.elements) == (897 - 2) + 108
