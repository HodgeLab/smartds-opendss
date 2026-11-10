"""Tests for feeder attribution.

The synthetic substation below carries every shape SFO/P31U was found to contain:
a feeder head where the substation's bus work ends, a tie whose enabled span sits
beyond its own feeder's open switch and is energized by the neighbour, and a dead span
between two open switches declared by different feeders.
"""

from __future__ import annotations

from pathlib import Path

import opendssdirect as dss
import pandas as pd
import pytest

from conftest import REFERENCE_SUBSTATION, make_substation_case
from smartds_opendss import attribution, circuit, run, violations
from smartds_opendss.attribution import SUBSTATION
from smartds_opendss.config import AnalysisConfig, FeederCase, SubstationCase

MASTER = """\
Clear
New Circuit.sub bus1=src basekv=69 pu=1.0
Redirect Lines.dss
Redirect sub--a/Lines.dss
Redirect sub--b/Lines.dss
New energymeter.m1 element=Line.s1
Set Voltagebases=[69]
Calcvoltagebases
"""

SUBSTATION_LINES = """\
New Line.s1 bus1=src bus2=bw length=0.01 units=km
New Line.s2 bus1=bw bus2=heada length=0.01 units=km
New Line.s3 bus1=bw bus2=headb length=0.01 units=km
"""

#: Feeder a. ``span_a`` sits beyond a's own open switch ``sw_a`` and ends on b's bus,
#: so b serves it. ``dspan`` is dead: an open switch at each end, ``asw`` here and
#: ``bsw`` in feeder b.
FEEDER_A = """\
New Line.a1 bus1=heada bus2=a_mid length=0.1 units=km
New Line.a2 bus1=a_mid bus2=a_end length=0.1 units=km
New Line.sw_a bus1=a_end bus2=tie_x length=0.001 units=km switch=y enabled=n
New Line.span_a bus1=tie_x bus2=b_mid length=0.1 units=km
New Line.dspan bus1=dx bus2=dxx length=0.1 units=km
New Line.asw bus1=dxx bus2=a_end length=0.001 units=km switch=y enabled=n
"""

FEEDER_B = """\
New Line.b1 bus1=headb bus2=b_mid length=0.1 units=km
New Line.bsw bus1=b_mid bus2=dx length=0.001 units=km switch=y enabled=n
"""


def _substation(tmp_path: Path, feeder_a: str = FEEDER_A) -> SubstationCase:
    case = SubstationCase(tmp_path, 2018, "SFO", "P31U", "s", "sub")
    for feeder, text in (("a", feeder_a), ("b", FEEDER_B)):
        directory = case.model_dir() / f"sub--{feeder}"
        directory.mkdir(parents=True)
        (directory / "Lines.dss").write_text(text)
    case.master_file.write_text(MASTER)
    (case.model_dir() / "Lines.dss").write_text(SUBSTATION_LINES)
    return case


@pytest.fixture
def attributed(tmp_path: Path) -> attribution.Attribution:
    case = _substation(tmp_path)
    circuit.load_feeder(case, cache=tmp_path / "cache")
    return attribution.attribute(case)


class TestSyntheticSubstation:
    def test_bus_work_is_the_substations_and_each_head_its_feeders(
        self, attributed: attribution.Attribution
    ) -> None:
        assert attributed.buses["src"] == SUBSTATION
        assert attributed.buses["bw"] == SUBSTATION
        assert attributed.buses["heada"] == "sub--a"
        assert attributed.buses["headb"] == "sub--b"
        for name in ("s1", "s2", "s3"):
            assert attributed.elements[("Line", name)] == SUBSTATION

    def test_a_span_beyond_its_own_open_switch_goes_to_the_feeder_serving_it(
        self, attributed: attribution.Attribution
    ) -> None:
        # Declared by a, energized from b's bus at its far end.
        assert attributed.buses["tie_x"] == "sub--b"
        assert attributed.elements[("Line", "span_a")] == "sub--b"
        assert attributed.ties == (("Line", "span_a", "sub--a", "sub--b"),)

    def test_open_switches_keep_their_declaring_feeder(
        self, attributed: attribution.Attribution
    ) -> None:
        assert attributed.elements[("Line", "sw_a")] == "sub--a"
        assert attributed.elements[("Line", "bsw")] == "sub--b"

    def test_a_dead_span_between_two_feeders_switches_keeps_its_declarer(
        self, attributed: attribution.Attribution
    ) -> None:
        # dx is touched by b's open switch and a's enabled span; the span decides.
        assert attributed.buses["dx"] == "sub--a"
        assert attributed.buses["dxx"] == "sub--a"
        assert attributed.elements[("Line", "dspan")] == "sub--a"

    def test_every_bus_and_element_is_attributed(
        self, attributed: attribution.Attribution
    ) -> None:
        assert set(attributed.buses.index) == set(dss.Circuit.AllBusNames())
        assert len(attributed.elements) == dss.Lines.Count()

    def test_two_feeders_joined_by_closed_elements_raise(self, tmp_path: Path) -> None:
        joined = (
            FEEDER_A + "New Line.jumper bus1=a_end bus2=b_mid length=0.1 units=km\n"
        )
        case = _substation(tmp_path, feeder_a=joined)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(RuntimeError, match="joined by closed elements"):
            attribution.attribute(case)

    def test_an_element_declared_by_two_owners_raises(self, tmp_path: Path) -> None:
        case = _substation(
            tmp_path, feeder_a=FEEDER_A + FEEDER_B.splitlines()[0] + "\n"
        )
        with pytest.raises(ValueError, match="declared by both"):
            attribution._declaring_owners(case)

    def test_attribution_of_another_circuit_is_refused(self, tmp_path: Path) -> None:
        case = _substation(tmp_path)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        dss.Text.Command("New Line.stray bus1=b_mid bus2=elsewhere length=0.1 units=km")
        with pytest.raises(RuntimeError, match="declared nowhere"):
            attribution.attribute(case)


class TestAddedElements:
    """Elements a study adds after loading are declared through ``added``."""

    @staticmethod
    def _with_regulator(tmp_path: Path) -> SubstationCase:
        # Splice a 1:1 transformer into feeder b, as a line regulator is.
        case = _substation(tmp_path)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        dss.Text.Command("Edit Line.b1 bus2=b_reg")
        dss.Text.Command(
            "New Transformer.reg phases=3 windings=2 buses=(b_reg, b_mid) "
            "kvs=(12.47, 12.47) kvas=(10000, 10000)"
        )
        dss.Text.Command("MakeBusList")  # so the engine holds the new bus b_reg
        return case

    def test_an_added_element_is_labelled_by_the_same_rules(
        self, tmp_path: Path
    ) -> None:
        case = self._with_regulator(tmp_path)
        attributed = attribution.attribute(
            case, added={("Transformer", "Reg"): "sub--b"}
        )
        assert attributed.elements[("Transformer", "reg")] == "sub--b"
        assert attributed.buses["b_reg"] == "sub--b"
        assert attributed.ties == (("Line", "span_a", "sub--a", "sub--b"),)

    def test_an_undeclared_added_element_still_raises(self, tmp_path: Path) -> None:
        case = self._with_regulator(tmp_path)
        with pytest.raises(RuntimeError, match="declared nowhere"):
            attribution.attribute(case)

    def test_adding_a_declared_element_raises(self, tmp_path: Path) -> None:
        case = self._with_regulator(tmp_path)
        with pytest.raises(ValueError, match="already declares it"):
            attribution.attribute(
                case, added={("Transformer", "reg"): "sub--b", ("Line", "b1"): "sub--b"}
            )

    def test_an_owner_outside_the_case_raises(self, tmp_path: Path) -> None:
        case = self._with_regulator(tmp_path)
        with pytest.raises(ValueError, match="not 'substation' or a feeder"):
            attribution.attribute(case, added={("Transformer", "reg"): "sub--z"})


class TestFeederCase:
    def test_everything_belongs_to_the_one_feeder(self, tmp_path: Path) -> None:
        case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "sub--b")
        case.model_dir().mkdir(parents=True)
        (case.model_dir() / "Lines.dss").write_text(
            "New Line.b1 bus1=headb bus2=b_mid length=0.1 units=km\n"
        )
        case.master_file.write_text(
            "Clear\nNew Circuit.f bus1=headb basekv=12.47 pu=1.0\n"
            "Redirect Lines.dss\nNew energymeter.m1 element=Line.b1\n"
            "Set Voltagebases=[12.47]\nCalcvoltagebases\n"
        )
        circuit.load_feeder(case, cache=tmp_path / "cache")
        result = attribution.attribute(case)
        assert set(result.buses) == {"sub--b"}
        assert set(result.elements) == {"sub--b"}
        assert result.ties == ()


class TestFeederColumn:
    def test_labels_each_kind_of_frame(
        self, attributed: attribution.Attribution
    ) -> None:
        buses = pd.DataFrame({"bus": ["heada", "tie_x"]})
        flows = pd.DataFrame(
            {"element_type": ["Line", "Line"], "element": ["s1", "span_a"]}
        )
        found = pd.DataFrame(
            {"element_type": ["Bus", "Line"], "element": ["a_mid", "b1"]}
        )
        assert attribution.feeder_column(buses, attributed).tolist() == [
            "sub--a",
            "sub--b",
        ]
        assert attribution.feeder_column(flows, attributed).tolist() == [
            SUBSTATION,
            "sub--b",
        ]
        assert attribution.feeder_column(found, attributed).tolist() == [
            "sub--a",
            "sub--b",
        ]

    def test_an_unattributed_row_raises(
        self, attributed: attribution.Attribution
    ) -> None:
        with pytest.raises(KeyError, match="no attributed feeder"):
            attribution.feeder_column(pd.DataFrame({"bus": ["nowhere"]}), attributed)


@pytest.mark.needs_data
class TestAgainstRealDataset:
    def test_every_p31u_substation_attributes_and_every_move_is_explained(
        self,
    ) -> None:
        """All 20 substations, against each feeder's own model.

        A bus may leave the feeder whose model holds it only for the feeder that
        serves it, and may join a feeder whose model lacks it only by being served
        through a span the neighbour declared. Observed: 34 buses leave their model's
        feeder -- 17 of them held by both neighbours' models -- and 17 join a feeder
        whose model lacks them. None moves to or from ``substation``.
        """
        moved = joined = 0
        for index in range(20):
            case = make_substation_case(f"p31uhs{index}_1247")
            models = {}
            for feeder in case.feeders():
                circuit.load_feeder(feeder)
                models[feeder.feeder] = set(dss.Circuit.AllBusNames())
            circuit.load_feeder(case)
            result = attribution.attribute(case)
            assert set(result.buses.index) == set(dss.Circuit.AllBusNames())

            served_by_tie = {
                bus
                for element_type, element, _, served in result.ties
                for bus in _terminals(element_type, element)
            }
            for feeder, own in models.items():
                for bus in own - set(result.buses[result.buses == feeder].index):
                    assert result.buses[bus] not in (SUBSTATION, feeder), bus
                    moved += 1
            for bus, feeder in result.buses.items():
                if feeder != SUBSTATION and bus not in models[feeder]:
                    assert bus in served_by_tie, bus
                    joined += 1
        assert moved and joined

    def test_reference_substation_heads_bank_and_results(self) -> None:
        case = make_substation_case(REFERENCE_SUBSTATION)
        peak = pd.Timestamp("2018-07-09 15:45")
        bus_voltages, element_flows, _, _ = run.solve(case, peak, peak, None)
        result = attribution.attribute(case)

        for feeder in case.feeders():
            head = f"{feeder.feeder.split('--')[1]}-{case.substation}x"
            assert result.buses[head] == feeder.feeder
        assert result.elements[("Transformer", "sb10_p31uhs0_1247_trans_301")] == (
            SUBSTATION
        )

        # A threshold every bus breaks, so violations of both kinds exist to label.
        found = violations.find_violations(
            bus_voltages,
            element_flows,
            AnalysisConfig(v_min_pu=1.2, v_max_pu=1.3, normal_loading_limit=1e-6),
        )
        assert set(found.element_type) >= {"Bus", "Line", "Transformer"}
        for frame in (bus_voltages, element_flows, found):
            labels = attribution.feeder_column(frame, result)
            assert labels.notna().all()
            assert set(labels) <= {SUBSTATION, *(f.feeder for f in case.feeders())}


def _terminals(element_type: str, element: str) -> set[str]:
    dss.Circuit.SetActiveElement(f"{element_type}.{element}")
    return {bus.split(".")[0].lower() for bus in dss.CktElement.BusNames()}
