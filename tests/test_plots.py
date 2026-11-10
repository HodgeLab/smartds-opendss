"""Tests for the plotting layer.

All synthetic: plots take frames and an Axes, so they need neither an engine nor the
dataset. That is the point of the layer's shape, and these tests hold it to it.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, TwoSlopeNorm

from smartds_opendss import plots
from smartds_opendss.config import AnalysisConfig

TIMES = pd.date_range("2018-07-09 15:45", periods=4, freq="15min")


@pytest.fixture
def bus_voltages() -> pd.DataFrame:
    rows = []
    for time in TIMES:
        for index, bus in enumerate(["a", "b", "c"]):
            for phase in (1, 2, 3):
                rows.append(
                    {
                        "timestamp": time,
                        "bus": bus,
                        "phase": phase,
                        "v_pu": 1.03 - 0.004 * index - 0.001 * phase,
                        "v_volts": 7200.0,
                        "v_angle_deg": 0.0,
                        "kv_base": 7.2,
                        "distance_km": 0.5 * index,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def element_flows() -> pd.DataFrame:
    rows = []
    for time in TIMES:
        for name, kind, loading in [
            ("l1", "Line", 0.9),
            ("l2", "Line", 0.4),
            ("t1", "Transformer", 0.6),
        ]:
            for phase in (1, 2):
                rows.append(
                    {
                        "timestamp": time,
                        "element_type": kind,
                        "element": name,
                        "terminal": 1,
                        "phase": phase,
                        "loading": loading,
                        "loading_emergency": loading * 0.7,
                    }
                )
            rows.append(
                {
                    "timestamp": time,
                    "element_type": kind,
                    "element": name,
                    "terminal": 1,
                    "phase": 0,  # ground
                    "loading": 9.0,
                    "loading_emergency": 9.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def graph() -> nx.Graph:
    g = nx.Graph()
    for name, x, y in [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 1.0, 1.0)]:
        g.add_node(name, x=x, y=y, has_coordinates=True, kv_base=7.2, distance_km=0.0)
    g.add_edge("a", "b", elements=[("Line", "l1")], element_type="Line", phases=3)
    g.add_edge("b", "c", elements=[("Line", "l2")], element_type="Line", phases=3)
    return g


class TestContract:
    def test_every_plot_returns_the_axes_it_was_given(
        self, bus_voltages, element_flows, graph
    ) -> None:
        for call in (
            lambda ax: plots.voltage_profile(bus_voltages, timestamp=TIMES[0], ax=ax),
            lambda ax: plots.voltage_timeseries(bus_voltages, ax=ax),
            lambda ax: plots.loading_histogram(element_flows, ax=ax),
            lambda ax: plots.loading_histogram(
                element_flows, element_type="Line", ax=ax
            ),
            lambda ax: plots.top_loaded_elements(element_flows, ax=ax),
            lambda ax: plots.feeder_map(graph, ax=ax),
        ):
            _, ax = plt.subplots()
            assert call(ax) is ax
            plt.close("all")

    def test_plots_create_their_own_axes_when_not_given_one(self, bus_voltages) -> None:
        ax = plots.voltage_profile(bus_voltages, timestamp=TIMES[0])
        assert isinstance(ax, Axes)
        plt.close("all")

    def test_nothing_shows_or_saves(
        self, bus_voltages, element_flows, graph, monkeypatch
    ) -> None:
        # Deciding what to do with a figure is the caller's, so a plot that shows or
        # writes one has taken that decision away.
        def forbidden(*args, **kwargs):
            raise AssertionError("a plot called show() or savefig()")

        monkeypatch.setattr(plt, "show", forbidden)
        monkeypatch.setattr(plt.Figure, "savefig", forbidden)
        plots.voltage_profile(bus_voltages, timestamp=TIMES[0])
        plots.voltage_timeseries(bus_voltages)
        plots.loading_histogram(element_flows)
        plots.top_loaded_elements(element_flows)
        plots.feeder_map(graph)
        plt.close("all")

    def test_module_never_imports_the_engine(self) -> None:
        tree = ast.parse(inspect.getsource(plots))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "opendssdirect" not in imported
        assert "dss" not in imported


class TestVoltageProfile:
    def test_missing_distance_raises_naming_the_energy_meter(
        self, bus_voltages
    ) -> None:
        with pytest.raises(KeyError, match="EnergyMeter"):
            plots.voltage_profile(bus_voltages.drop(columns="distance_km"))

    def test_ambiguous_timestamp_raises(self, bus_voltages) -> None:
        with pytest.raises(ValueError, match="spans 4 timestamps"):
            plots.voltage_profile(bus_voltages)

    def test_a_single_timestamp_frame_needs_no_argument(self, bus_voltages) -> None:
        one = bus_voltages[bus_voltages.timestamp == TIMES[0]]
        assert isinstance(plots.voltage_profile(one), Axes)
        plt.close("all")

    def test_phases_take_fixed_colour_slots(self, bus_voltages) -> None:
        # Colour follows the entity, never its rank: phase 2 is orange whether or not
        # phase 1 is present.
        ax = plots.voltage_profile(bus_voltages, timestamp=TIMES[0])
        labelled = {
            collection.get_label(): collection.get_facecolor()[0]
            for collection in ax.collections
        }
        assert len(labelled) == 3
        from matplotlib.colors import to_rgba

        assert tuple(labelled["Phase 2"]) == to_rgba(plots.PHASE_COLORS[2], 0.75)
        plt.close("all")

    def test_focus_keeps_the_data_legible(self, bus_voltages) -> None:
        # Data spans 1.018-1.029; anchoring to ANSI 0.95/1.05 would squeeze it into a
        # tenth of the axis and the profile's shape would disappear.
        focused = plots.voltage_profile(bus_voltages, timestamp=TIMES[0])
        low, high = focused.get_ylim()
        assert high - low < 0.05
        plt.close("all")

        widened = plots.voltage_profile(bus_voltages, timestamp=TIMES[0], focus=False)
        low, high = widened.get_ylim()
        assert low <= AnalysisConfig().v_min_pu
        assert high >= AnalysisConfig().v_max_pu
        plt.close("all")


class TestVoltageTimeseries:
    def test_envelope_by_default(self, bus_voltages) -> None:
        ax = plots.voltage_timeseries(bus_voltages)
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert "Median" in labels
        plt.close("all")

    def test_feeder_head_is_drawn_per_phase(self, bus_voltages) -> None:
        ax = plots.voltage_timeseries(bus_voltages)
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        # Bus "a" is at distance 0 in the fixture, so it is the head.
        assert [label for label in labels if label.startswith("Phase")] == [
            "Phase 1",
            "Phase 2",
            "Phase 3",
        ]
        plt.close("all")

    def test_head_phases_are_told_apart_by_colour(self, bus_voltages) -> None:
        # One linestyle, colour per phase. The head is an ideal source, so the three
        # phases coincide; overlapping is accepted rather than worked around.
        ax = plots.voltage_timeseries(bus_voltages)
        head_lines = [
            line for line in ax.lines if line.get_label().startswith("Phase ")
        ]
        assert len(head_lines) == 3
        assert len({line.get_color() for line in head_lines}) == 3
        assert len({line.get_linestyle() for line in head_lines}) == 1

    def test_head_bus_is_named_in_the_title_not_the_legend(self, bus_voltages) -> None:
        # Bus names are long enough to push the legend off the figure.
        ax = plots.voltage_timeseries(bus_voltages)
        assert "head a" in ax.get_title()
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert "Phase 1" in labels
        assert not any("a ph" in label for label in labels)
        plt.close("all")

    def test_head_can_be_pointed_at_another_bus(self, bus_voltages) -> None:
        ax = plots.voltage_timeseries(bus_voltages, head_bus="c")
        assert "head c" in ax.get_title()
        plt.close("all")

    def test_unknown_head_bus_raises(self, bus_voltages) -> None:
        with pytest.raises(ValueError, match="does not appear"):
            plots.voltage_timeseries(bus_voltages, head_bus="nowhere")

    def test_head_can_be_switched_off(self, bus_voltages) -> None:
        ax = plots.voltage_timeseries(bus_voltages, show_head=False)
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert not any(label.startswith("Phase") for label in labels)
        assert "head" not in ax.get_title()
        plt.close("all")

    def test_named_buses_are_drawn_individually(self, bus_voltages) -> None:
        ax = plots.voltage_timeseries(bus_voltages, buses=["a"])
        assert len(ax.lines) >= 3  # one per phase
        plt.close("all")

    def test_unknown_bus_raises(self, bus_voltages) -> None:
        with pytest.raises(ValueError, match="none of"):
            plots.voltage_timeseries(bus_voltages, buses=["nowhere"])


class TestLoading:
    def test_histogram_excludes_ground_conductors(self, element_flows) -> None:
        ax = plots.loading_histogram(element_flows)
        # The ground rows carry loading 9.0; if they were counted the axis would
        # have to reach them.
        assert ax.get_xlim()[1] < 2.0
        plt.close("all")

    def test_histogram_can_isolate_one_element_type(self, element_flows) -> None:
        # 6,862 line slots against 1,032 transformer ones on the reference feeder: on a
        # shared count axis the transformers all but vanish.
        ax = plots.loading_histogram(element_flows, element_type="Transformer")
        assert "Transformer" in ax.get_title()
        # One series needs no legend; the title already names it.
        assert ax.get_legend() is None
        plt.close("all")

    def test_histogram_carries_no_offscale_note(self, element_flows) -> None:
        # The axis starts at zero and is labelled as a fraction of the rating, so a
        # rating beyond its right-hand end speaks for itself.
        ax = plots.loading_histogram(element_flows, element_type="Line")
        assert not any("outside view" in text.get_text() for text in ax.texts)
        plt.close("all")

    def test_voltage_plots_keep_the_offscale_note(self, bus_voltages) -> None:
        # Kept where it is still doing work: a voltage plot's axis carries no natural
        # zero, so an ANSI limit outside the view would otherwise go unmentioned.
        ax = plots.voltage_timeseries(bus_voltages)
        assert any("outside view" in text.get_text() for text in ax.texts)
        plt.close("all")

    def test_histogram_never_shows_negative_loading(self, element_flows) -> None:
        ax = plots.loading_histogram(element_flows, element_type="Line")
        assert ax.get_xlim()[0] == 0
        plt.close("all")

    def test_histogram_needs_something_to_plot(self, element_flows) -> None:
        empty = element_flows.assign(loading=np.nan)
        with pytest.raises(ValueError, match="no rated"):
            plots.loading_histogram(empty)

    def test_top_loaded_reduces_to_one_row_per_element(self, element_flows) -> None:
        ax = plots.top_loaded_elements(element_flows)
        labels = [text.get_text() for text in ax.get_yticklabels()]
        assert sorted(labels) == ["l1", "l2", "t1"]
        plt.close("all")

    def test_top_loaded_is_ordered_worst_first(self, element_flows) -> None:
        ax = plots.top_loaded_elements(element_flows)
        # barh draws bottom-up, so the worst element is the last tick.
        assert [text.get_text() for text in ax.get_yticklabels()][-1] == "l1"
        plt.close("all")

    def test_top_loaded_respects_n(self, element_flows) -> None:
        ax = plots.top_loaded_elements(element_flows, n=2)
        assert len(ax.get_yticklabels()) == 2
        plt.close("all")


class TestFeederMap:
    def test_draws_edges_and_nodes(self, graph) -> None:
        ax = plots.feeder_map(graph)
        assert len(ax.collections) >= 2  # LineCollection + scatter
        plt.close("all")

    def test_two_slope_scale_when_the_data_straddles_the_centre(self, graph) -> None:
        straddling = pd.Series({"a": 0.97, "b": 1.0, "c": 1.03})
        ax = plots.feeder_map(graph, node_values=straddling, center=1.0)
        assert isinstance(ax.collections[-1].norm, TwoSlopeNorm)
        plt.close("all")

    def test_the_centre_is_honoured_even_when_data_sits_on_one_side(
        self, graph
    ) -> None:
        # The midpoint must stay on the reference whatever the data does, so that the
        # neutral colour always means "at nominal" and one map is comparable with the
        # next. Only the span follows the data.
        one_sided = pd.Series({"a": 1.014, "b": 1.02, "c": 1.033})
        ax = plots.feeder_map(graph, node_values=one_sided, center=1.0)
        norm = ax.collections[-1].norm
        assert isinstance(norm, TwoSlopeNorm)
        assert norm.vcenter == pytest.approx(1.0)
        assert norm.vmax == pytest.approx(1.033)
        assert norm.vmin < 1.0
        plt.close("all")

    def test_edges_can_be_coloured_by_element(self, graph) -> None:
        ax = plots.feeder_map(graph, edge_values=pd.Series({"l1": 0.4, "l2": 0.9}))
        coloured = [
            c
            for c in ax.collections
            if getattr(c, "get_array", None) is not None and c.get_array() is not None
        ]
        assert coloured, "no collection carries the value array"
        assert sorted(coloured[0].get_array().tolist()) == [0.4, 0.9]
        plt.close("all")

    def test_node_values_may_cover_only_some_buses(self, graph) -> None:
        # A transformer is a device sited at one bus, so its loading is given for its
        # own buses only. The rest of the feeder stays visible but uncoloured.
        ax = plots.feeder_map(graph, node_values=pd.Series({"b": 0.4}))
        coloured = [
            c
            for c in ax.collections
            if c.get_array() is not None and len(c.get_array()) == 1
        ]
        assert coloured and coloured[0].get_array().tolist() == [0.4]
        plt.close("all")

    def test_colouring_both_nodes_and_edges_is_refused(self, graph) -> None:
        with pytest.raises(ValueError, match="not both"):
            plots.feeder_map(
                graph,
                node_values=pd.Series({"a": 1.0}),
                edge_values=pd.Series({"l1": 0.5}),
            )

    def test_values_that_match_no_bus_raise(self, graph) -> None:
        with pytest.raises(ValueError, match="none of the graph's buses"):
            plots.feeder_map(graph, node_values=pd.Series({"elsewhere": 1.0}))

    def test_edge_values_that_match_no_element_raise(self, graph) -> None:
        with pytest.raises(ValueError, match="none of the graph's elements"):
            plots.feeder_map(graph, edge_values=pd.Series({"nosuchline": 1.0}))

    def test_a_graph_without_coordinates_raises(self) -> None:
        bare = nx.Graph()
        bare.add_node("a", x=None, y=None, has_coordinates=False)
        with pytest.raises(ValueError, match="nothing to place"):
            plots.feeder_map(bare)
