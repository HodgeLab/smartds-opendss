"""Tests for the feeder graph."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import opendssdirect as dss
import pytest

from smartds_opendss import circuit, topology
from smartds_opendss.config import FeederCase

# A three-winding transformer whose two secondary windings share one bus, as every
# center-tap transformer in SMART-DS does.
MASTER = """\
Clear
New Circuit.tiny bus1=sourcebus basekv=12.47 pu=1.0
New Line.l1 bus1=sourcebus.1.2.3 bus2=mid.1.2.3 length=1 units=km normamps=100
New Transformer.ct windings=3 buses=[mid.1, lv.1.0, lv.0.2] conns=[wye wye wye] kvs=[7.2 0.12 0.12] kvas=[50 50 50] xhl=2 xht=2 xlt=2
New Load.la bus1=lv.1 kV=0.12 phases=1 kW=5 kvar=1
New energymeter.m1 element=Line.l1
Set Voltagebases=[12.47, 0.12]
Calcvoltagebases
Buscoords Buscoords.dss
"""

BUSCOORDS = "sourcebus, 0.0, 0.0\nmid, 1.0, 0.0\nlv, 1.0, 1.0\n"
BUSCOORDS_PARTIAL = "sourcebus, 0.0, 0.0\nmid, 1.0, 0.0\n"


def _load(tmp_path: Path, master: str = MASTER, coords: str = BUSCOORDS) -> None:
    case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "f")
    case.model_dir().mkdir(parents=True)
    case.master_file.write_text(master)
    case.buscoords_file.write_text(coords)
    circuit.load_feeder(case, cache=tmp_path / "cache")
    dss.Solution.Solve()


class TestBuildGraph:
    def test_every_bus_becomes_a_node(self, tmp_path: Path) -> None:
        _load(tmp_path)
        graph = topology.build_graph()
        assert set(graph.nodes) == set(dss.Circuit.AllBusNames())

    def test_nodes_carry_coordinates_base_and_distance(self, tmp_path: Path) -> None:
        _load(tmp_path)
        graph = topology.build_graph()
        assert graph.nodes["mid"]["x"] == pytest.approx(1.0)
        assert graph.nodes["mid"]["y"] == pytest.approx(0.0)
        assert graph.nodes["mid"]["kv_base"] > 0
        assert graph.nodes["sourcebus"]["distance_km"] == pytest.approx(0.0)

    def test_center_tap_transformer_makes_one_edge_with_one_element(
        self, tmp_path: Path
    ) -> None:
        # Both secondary windings sit on `lv`. Pairing consecutive terminals would
        # make a self-loop; connecting per terminal rather than per distinct bus
        # would record the transformer twice and look like a parallel element.
        _load(tmp_path)
        graph = topology.build_graph()
        edge = graph.edges["mid", "lv"]
        assert edge["elements"] == [("Transformer", "ct")]
        assert edge["element_type"] == "Transformer"
        assert graph.graph["self_loops_skipped"] == 0
        assert topology.parallel_elements(graph) == []

    def test_every_element_appears_exactly_once(self, tmp_path: Path) -> None:
        _load(tmp_path)
        graph = topology.build_graph()
        placed = [e for _, _, d in graph.edges(data=True) for e in d["elements"]]
        assert len(placed) == len(set(placed))
        assert len(placed) == dss.Lines.Count() + dss.Transformers.Count()

    def test_genuine_parallel_elements_are_both_kept(self, tmp_path: Path) -> None:
        master = MASTER.replace(
            "New Load.la",
            "New Line.l1b bus1=sourcebus.1.2.3 bus2=mid.1.2.3 length=1 units=km "
            "normamps=100\nNew Load.la",
        )
        _load(tmp_path, master)
        graph = topology.build_graph()
        edge = graph.edges["sourcebus", "mid"]
        assert sorted(name for _, name in edge["elements"]) == ["l1", "l1b"]
        assert len(topology.parallel_elements(graph)) == 1

    def test_disabled_elements_are_excluded(self, tmp_path: Path) -> None:
        # A disabled element carries no flow, so including it would connect parts of
        # the network that are not connected and mask a genuine island.
        _load(tmp_path, MASTER_ISLANDED, coords=ISLANDED_COORDS)
        graph = topology.build_graph(require_connected=False)
        placed = {
            name for _, _, d in graph.edges(data=True) for _, name in d["elements"]
        }
        assert "spur" not in placed
        assert "l1" in placed


# A spur that is defined, then disabled. The bus survives because a load still
# references it, so it is present in the circuit and genuinely islanded -- whereas an
# element declared `enabled=n` outright never allocates its bus at all.
MASTER_ISLANDED = MASTER.replace(
    "New energymeter.m1",
    "New Line.spur bus1=mid.1.2.3 bus2=far.1.2.3 length=1 units=km normamps=100\n"
    "New Load.lb bus1=far.1.2.3 kV=12.47 phases=3 kW=5 kvar=1\n"
    "New energymeter.m1",
).replace(
    "Buscoords Buscoords.dss", "Edit Line.spur enabled=n\nBuscoords Buscoords.dss"
)

ISLANDED_COORDS = BUSCOORDS + "far, 2.0, 0.0\n"

# A bus that no element reaches at all -- islanded with nothing to explain it. This is
# the modelling error the connectivity check exists to catch, as distinct from the
# de-energized branch behind an open switch above.
MASTER_ORPHANED = MASTER.replace(
    "New energymeter.m1",
    "New Load.lc bus1=orphan.1.2.3 kV=12.47 phases=3 kW=5 kvar=1\n"
    "New energymeter.m1",
)

ORPHANED_COORDS = BUSCOORDS + "orphan, 2.0, 0.0\n"


class TestFailsLoudly:
    def test_missing_coordinates_raise(self, tmp_path: Path) -> None:
        _load(tmp_path, coords=BUSCOORDS_PARTIAL)
        with pytest.raises(RuntimeError, match="no coordinates"):
            topology.build_graph()

    def test_missing_coordinates_can_be_waived_and_are_recorded(
        self, tmp_path: Path
    ) -> None:
        _load(tmp_path, coords=BUSCOORDS_PARTIAL)
        graph = topology.build_graph(require_coordinates=False)
        assert graph.graph["buses_without_coordinates"] == ["lv"]
        assert graph.nodes["lv"]["has_coordinates"] is False
        assert graph.nodes["lv"]["x"] is None

    def test_island_behind_an_open_switch_is_recorded_not_raised(
        self, tmp_path: Path
    ) -> None:
        # SMART-DS ships every normally-open tie as `enabled=n`, so a branch beyond
        # one is correctly de-energized rather than wrongly modelled. It is named, so
        # the caller can exclude it, but it is not an error.
        _load(tmp_path, MASTER_ISLANDED, coords=ISLANDED_COORDS)
        graph = topology.build_graph()
        assert graph.graph["de_energized_islands"] == (("far",),)

    def test_missing_coordinates_behind_an_open_switch_are_recorded_not_raised(
        self, tmp_path: Path
    ) -> None:
        # The far end of a SMART-DS tie is a bus of the neighbouring feeder, so its
        # coordinates live in that feeder's Buscoords.dss, not this one's. It is
        # de-energized and off this feeder's map, so its absence is not an error.
        _load(tmp_path, MASTER_ISLANDED, coords=BUSCOORDS)
        graph = topology.build_graph()
        assert graph.graph["buses_without_coordinates"] == ["far"]

    def test_disconnected_graph_raises(self, tmp_path: Path) -> None:
        _load(tmp_path, MASTER_ORPHANED, coords=ORPHANED_COORDS)
        with pytest.raises(RuntimeError, match="disconnected component"):
            topology.build_graph()

    def test_disconnected_graph_can_be_waived(self, tmp_path: Path) -> None:
        _load(tmp_path, MASTER_ORPHANED, coords=ORPHANED_COORDS)
        graph = topology.build_graph(require_connected=False)
        assert nx.number_connected_components(graph) == 2
        assert "orphan" in graph.nodes
        assert graph.degree("orphan") == 0
        # Nothing explains it, so it is not passed off as de-energized by design.
        assert graph.graph["de_energized_islands"] == ()


@pytest.mark.needs_data
class TestAgainstRealDataset:
    @staticmethod
    @pytest.fixture(scope="class")
    def graph(reference_case: FeederCase) -> nx.Graph:
        circuit.load_feeder(reference_case)
        dss.Solution.Solve()
        return topology.build_graph()

    def test_node_count_reconciles_with_the_circuit(self, graph: nx.Graph) -> None:
        assert graph.number_of_nodes() == 2048

    def test_feeder_is_radial_and_connected(self, graph: nx.Graph) -> None:
        assert nx.is_connected(graph)
        assert nx.is_tree(graph)
        assert graph.number_of_edges() == graph.number_of_nodes() - 1

    def test_every_bus_has_coordinates(self, graph: nx.Graph) -> None:
        assert graph.graph["buses_without_coordinates"] == []

    def test_all_elements_are_placed_without_duplication(self, graph: nx.Graph) -> None:
        placed = [e for _, _, d in graph.edges(data=True) for e in d["elements"]]
        assert len(placed) == 1875 + 172
        assert len(set(placed)) == len(placed)
        assert graph.graph["self_loops_skipped"] == 0

    def test_distances_span_the_feeder(self, graph: nx.Graph) -> None:
        distances = [graph.nodes[n]["distance_km"] for n in graph.nodes]
        assert min(distances) == pytest.approx(0.0)
        assert max(distances) == pytest.approx(1.609, abs=1e-3)


class TestDeEnergizedBuses:
    def test_reads_the_islands_the_graph_recorded(self) -> None:
        graph = nx.Graph()
        graph.graph["de_energized_islands"] = (("far", "farther"), ("elsewhere",))
        assert topology.de_energized_buses(graph) == {"far", "farther", "elsewhere"}

    def test_a_fully_connected_feeder_has_none(self) -> None:
        graph = nx.Graph()
        graph.graph["de_energized_islands"] = ()
        assert topology.de_energized_buses(graph) == set()
