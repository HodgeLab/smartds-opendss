"""Tests for the residential customer registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REFERENCE_SUBSTATION, make_substation_case
from smartds_opendss import profiles
from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.customers import COLUMNS, residential_customers

LOADS_DSS = """\
New Load.load_lv1_1 conn=wye bus1=lv1.1 kV=0.12 model=1 kW=1.3 kvar=0.4 Phases=1 !yearly=res_kw_483_pu
New Load.load_lv1_2 conn=wye bus1=lv1.2 kV=0.12 model=1 kW=1.3 kvar=0.4 Phases=1 !yearly=res_kw_483_pu
New Load.load_lv2_1 conn=wye bus1=lv2.1 kV=0.12 model=1 kW=1.1 kvar=0.3 Phases=1 !yearly=res_kw_483_pu
New Load.load_lv2_2 conn=wye bus1=lv2.2 kV=0.12 model=1 kW=1.1 kvar=0.3 Phases=1 !yearly=res_kw_483_pu
New Load.load_lv3_1 conn=wye bus1=LV3.2 kV=0.12 model=1 kW=2.0 kvar=0.5 Phases=1 !yearly=res_kw_7_pu
New Load.load_lv4 conn=wye bus1=lv4.1.2.3 kV=0.48 model=1 kW=50 kvar=10 Phases=3 !yearly=res_kw_9_pu
New Load.load_lv5_1 conn=wye bus1=lv5.1 kV=0.12 model=1 kW=3 kvar=1 Phases=1 !yearly=com_kw_1010_pu
New Load.load_lv5_2 conn=wye bus1=lv5.2 kV=0.12 model=1 kW=3 kvar=1 Phases=1 !yearly=com_kw_1010_pu
"""


def _feeder(tmp_path: Path, text: str = LOADS_DSS) -> FeederCase:
    case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "sub--f")
    case.model_dir().mkdir(parents=True)
    case.loads_file.write_text(text)
    return case


class TestSyntheticFeeder:
    def test_one_row_per_building_and_commercial_excluded(self, tmp_path: Path) -> None:
        frame = residential_customers(_feeder(tmp_path))
        assert list(frame.columns) == COLUMNS
        assert list(frame.customer_id) == [
            "load_lv1",
            "load_lv2",
            "load_lv3_1",
            "load_lv4",
        ]
        assert set(frame.feeder) == {"sub--f"}

    def test_a_center_tap_pair_is_one_building_on_both_hot_nodes(
        self, tmp_path: Path
    ) -> None:
        row = (
            residential_customers(_feeder(tmp_path))
            .set_index("customer_id")
            .loc["load_lv1"]
        )
        assert (row.bus, row.nodes, row.legs, row.phases, row.kv) == (
            "lv1",
            (1, 2),
            2,
            1,
            0.12,
        )
        assert row.profile_id == "res_483"
        assert row.loads == ("load_lv1_1", "load_lv1_2")

    def test_a_leg_without_its_partner_is_its_own_building(
        self, tmp_path: Path
    ) -> None:
        row = (
            residential_customers(_feeder(tmp_path))
            .set_index("customer_id")
            .loc["load_lv3_1"]
        )
        assert (row.bus, row.nodes, row.legs) == ("lv3", (2,), 1)

    def test_a_three_phase_residential_load_is_listed(self, tmp_path: Path) -> None:
        row = (
            residential_customers(_feeder(tmp_path))
            .set_index("customer_id")
            .loc["load_lv4"]
        )
        assert (row.nodes, row.legs, row.phases, row.kv) == ((1, 2, 3), 1, 3, 0.48)

    def test_legs_on_different_buses_raise(self, tmp_path: Path) -> None:
        text = LOADS_DSS.replace("bus1=lv1.2", "bus1=lvX.2")
        with pytest.raises(ValueError, match="different buses"):
            residential_customers(_feeder(tmp_path, text))

    def test_legs_on_the_same_node_raise(self, tmp_path: Path) -> None:
        text = LOADS_DSS.replace("bus1=lv1.2", "bus1=lv1.1")
        with pytest.raises(ValueError, match="share a node"):
            residential_customers(_feeder(tmp_path, text))


class TestSyntheticSubstation:
    def test_union_of_feeders_each_labelled(self, tmp_path: Path) -> None:
        case = SubstationCase(tmp_path, 2018, "SFO", "P31U", "s", "sub")
        for feeder, text in (("a", LOADS_DSS), ("b", LOADS_DSS.replace("lv", "mv"))):
            directory = case.model_dir() / f"sub--{feeder}"
            directory.mkdir(parents=True)
            (directory / "Loads.dss").write_text(text)
        frame = residential_customers(case)
        assert frame.groupby("feeder").size().to_dict() == {"sub--a": 4, "sub--b": 4}
        assert frame.customer_id.is_unique


@pytest.mark.needs_data
def test_reference_substation_every_residential_leg_maps_to_one_building() -> None:
    case = make_substation_case(REFERENCE_SUBSTATION)
    frame = residential_customers(case)
    refs = profiles.load_refs(case)

    legs = frame.explode("loads")
    residential = sorted(name for name, ref in refs.items() if ref.load_class == "res")
    assert sorted(legs.loads) == residential
    # The building count is the sum of multipliers, as substation_headroom.py counts it.
    assert len(frame) == sum(refs[name].multiplier for name in residential)
    # p31udt8316 carries commercial load only, so it has no customers here.
    assert set(frame.feeder) <= {feeder.feeder for feeder in case.feeders()}
