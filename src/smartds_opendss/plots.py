"""Plots over the result frames.

Every function takes a DataFrame (or the feeder graph), draws onto an Axes, and
returns it. Nothing here imports ``opendssdirect``, reads a file, calls ``show()`` or
writes an image: what to do with the figure is the caller's decision, and keeping it
that way is what makes these testable with no engine and no dataset present.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from smartds_opendss.config import AnalysisConfig
from smartds_opendss.results import GROUND_NODE

if TYPE_CHECKING:
    import networkx as nx

#: Loading maps use matplotlib's perceptually uniform sequential ramps -- monotonic in
#: lightness, so magnitude survives greyscale and colour-vision deficiency, and
#: distinct enough from each other that a line map is never mistaken for a transformer
#: one. Neither is a rainbow.
LINE_LOADING_CMAP = "viridis"
TRANSFORMER_LOADING_CMAP = "plasma"

#: Categorical slots 1-3. Phase identity is an identity encoding, not a magnitude.
PHASE_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
#: Categorical slots 1-2.
ELEMENT_COLORS = {"Line": "#2a78d6", "Transformer": "#eb6834"}

#: Share of buses that must carry a value before a map is treated as covering the
#: feeder. Below it the map is showing a scattered subset -- transformer loadings at
#: their own buses -- and the markers have to be big enough to find. Voltages cover
#: every bus except any that are de-energized, which is nowhere near this boundary.
_SPARSE_NODE_COVERAGE = 0.5

_LIMIT_COLOR = "#e34948"
_GRID_COLOR = "#dcdbd7"
_TEXT_SECONDARY = "#52514e"
_ENVELOPE_COLOR = "#2a78d6"

#: One hue, light to dark, for magnitude. Lines use this.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "smartds_sequential", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"]
)
#: A second one-hue ramp, for when two magnitudes share a figure. Transformers use
#: this, so a line map and a transformer map are never mistaken for each other.
SEQUENTIAL_ALT = LinearSegmentedColormap.from_list(
    "smartds_sequential_alt", ["#fbe0d2", "#f5a97f", "#eb6834", "#b8451c", "#7d2c0f"]
)
#: Two poles either side of a near-white midpoint, in the manner of `seismic`. The
#: extremes are deliberately dark so that the values furthest from the middle carry
#: the most visual weight.
DIVERGING = LinearSegmentedColormap.from_list(
    "smartds_diverging",
    ["#0d366b", "#2a78d6", "#9ec5f4", "#f7f7f5", "#f0a3a2", "#e34948", "#8f1d1c"],
)


def _axes(ax: Axes | None, **figure_kwargs) -> Axes:
    if ax is not None:
        return ax
    _, created = plt.subplots(**figure_kwargs)
    return created


def _style(ax: Axes) -> Axes:
    """Recessive grid and axes, so the marks carry the chart."""
    ax.grid(True, color=_GRID_COLOR, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID_COLOR)
    ax.tick_params(colors=_TEXT_SECONDARY, labelsize=9)
    return ax


def _single_timestamp(frame: pd.DataFrame, timestamp: pd.Timestamp | None):
    if timestamp is not None:
        selected = frame[frame.timestamp == timestamp]
        if selected.empty:
            raise ValueError(f"no rows at {timestamp}")
        return selected, timestamp
    unique = frame.timestamp.unique()
    if len(unique) != 1:
        raise ValueError(
            f"the frame spans {len(unique)} timestamps; pass timestamp= to choose "
            f"one, since a profile is a snapshot rather than a series"
        )
    return frame, pd.Timestamp(unique[0])


def _draw_limits(
    ax: Axes,
    values: pd.Series,
    limits: list[tuple[float, str]],
    *,
    focus: bool,
    axis: str = "y",
    note_offscale: bool = True,
) -> None:
    """Draw threshold lines, and scale the axis so the data stays legible.

    A limit far outside the data's range would otherwise set the whole scale: on a
    healthy feeder spanning 1.02-1.03 pu, anchoring to ANSI 0.95/1.05 compresses every
    mark into a tenth of the axis and the profile's shape disappears. With
    ``focus=True`` the view follows the data and a limit outside it is reported in
    words instead of silently stretching the axis. Pass ``focus=False`` to force the
    limits into view when the distance to them is the point.
    """
    low, high = float(values.min()), float(values.max())
    if focus:
        span = (high - low) or max(abs(high), 1.0) * 0.02
        view = (low - 0.18 * span, high + 0.18 * span)
    else:
        view = (
            min([low] + [limit for limit, _ in limits]),
            max([high] + [limit for limit, _ in limits]),
        )
        span = (view[1] - view[0]) or 1.0
        view = (view[0] - 0.06 * span, view[1] + 0.06 * span)

    line = ax.axhline if axis == "y" else ax.axvline
    offscale = []
    for limit, label in limits:
        if view[0] <= limit <= view[1]:
            line(limit, color=_LIMIT_COLOR, linewidth=1.2, linestyle="--", zorder=1)
            ax.annotate(
                f"{label} {limit:.4g}",
                xy=(1.0, limit) if axis == "y" else (limit, 1.0),
                xycoords=(
                    ("axes fraction", "data")
                    if axis == "y"
                    else ("data", "axes fraction")
                ),
                xytext=(-4, 3) if axis == "y" else (4, -11),
                textcoords="offset points",
                ha="right" if axis == "y" else "left",
                va="bottom",
                fontsize=8,
                color=_LIMIT_COLOR,
            )
        else:
            offscale.append(f"{label} {limit:.4g}")
    if offscale and note_offscale:
        ax.annotate(
            "outside view: " + ", ".join(offscale),
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=8,
            color=_TEXT_SECONDARY,
        )
    (ax.set_ylim if axis == "y" else ax.set_xlim)(*view)


def _legend(ax: Axes, ncol: int) -> None:
    """Place the legend above the axes, where it cannot collide with the marks."""
    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=ncol,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )


def _voltage_limit_pairs(config: AnalysisConfig) -> list[tuple[float, str]]:
    return [(config.v_min_pu, "ANSI min"), (config.v_max_pu, "ANSI max")]


def voltage_profile(
    bus_voltages: pd.DataFrame,
    *,
    timestamp: pd.Timestamp | None = None,
    config: AnalysisConfig | None = None,
    focus: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Per-phase voltage against distance from the substation, at one timestamp.

    Distance comes from ``Bus.Distance()``, which OpenDSS populates only when the
    model defines an EnergyMeter. Its absence is raised rather than plotted as a
    column of zeros at the origin.
    """
    if "distance_km" not in bus_voltages.columns:
        raise KeyError(
            "bus voltages carry no 'distance_km' column. OpenDSS populates "
            "Bus.Distance() only when the model defines an EnergyMeter at the feeder "
            "head; without one every bus would plot at distance zero."
        )
    config = config or AnalysisConfig()
    frame, moment = _single_timestamp(bus_voltages, timestamp)
    ax = _style(_axes(ax, figsize=(9, 5)))

    for phase, color in PHASE_COLORS.items():
        rows = frame[frame.phase == phase]
        if rows.empty:
            continue
        ax.scatter(
            rows.distance_km,
            rows.v_pu,
            s=9,
            color=color,
            label=f"Phase {phase}",
            edgecolors="none",
            alpha=0.75,
        )
    _draw_limits(ax, frame.v_pu, _voltage_limit_pairs(config), focus=focus)
    ax.set_xlabel("Distance from substation (km)", color=_TEXT_SECONDARY)
    ax.set_ylabel("Voltage (pu)", color=_TEXT_SECONDARY)
    ax.set_title(f"Voltage profile — {moment:%Y-%m-%d %H:%M}", pad=26)
    _legend(ax, ncol=3)
    return ax


def voltage_timeseries(
    bus_voltages: pd.DataFrame,
    *,
    buses: list[str] | None = None,
    config: AnalysisConfig | None = None,
    focus: bool = True,
    show_head: bool = True,
    head_bus: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Voltage over time: a feeder-wide envelope, or named buses.

    With no buses named this draws the min-max band across every node plus the median,
    which is what a whole-feeder view can honestly show -- one line per node would be
    thousands of overlapping traces conveying nothing.

    ``show_head`` overlays the feeder head per phase, which is the reference the rest
    of the feeder hangs off: seeing it against the envelope separates a
    substation-driven excursion from one the feeder created itself. It defaults to the
    bus nearest the substation, which in these models is an ideal source held at a
    fixed per-unit voltage -- so the traces are flat, and their flatness is the point.
    Pass ``head_bus`` to follow the first bus downstream instead, which does respond to
    the feeder.
    """
    config = config or AnalysisConfig()
    ax = _style(_axes(ax, figsize=(10, 4.5)))
    head_name = ""

    if buses is None:
        grouped = bus_voltages.groupby("timestamp").v_pu
        low, high, mid = grouped.min(), grouped.max(), grouped.median()
        ax.fill_between(
            low.index,
            low,
            high,
            color=_ENVELOPE_COLOR,
            alpha=0.18,
            linewidth=0,
            label="Min–max across feeder",
        )
        ax.plot(mid.index, mid, color=_ENVELOPE_COLOR, linewidth=2, label="Median")
    else:
        selected = bus_voltages[bus_voltages.bus.astype(str).isin(buses)]
        if selected.empty:
            raise ValueError(f"none of {buses} appear in the frame")
        for (bus, phase), rows in selected.groupby(
            [selected.bus.astype(str), "phase"], observed=True
        ):
            ax.plot(
                rows.timestamp,
                rows.v_pu,
                linewidth=2,
                color=PHASE_COLORS.get(int(phase), _ENVELOPE_COLOR),
                label=f"{bus} ph{phase}",
            )
    if show_head:
        if head_bus is not None:
            head = bus_voltages[bus_voltages.bus.astype(str) == head_bus]
            if head.empty:
                raise ValueError(f"{head_bus!r} does not appear in the frame")
        elif "distance_km" in bus_voltages.columns:
            head = bus_voltages[
                bus_voltages.distance_km == bus_voltages.distance_km.min()
            ]
        else:
            head = bus_voltages.iloc[0:0]
        head_name = str(head.bus.iloc[0]) if len(head) else ""
        for phase, rows in head.groupby("phase", observed=True):
            trace = rows.groupby("timestamp").v_pu.mean()
            ax.plot(
                trace.index,
                trace,
                linewidth=1.7,
                linestyle="--",
                color=PHASE_COLORS.get(int(phase), _TEXT_SECONDARY),
                label=f"Phase {phase}",
            )

    _draw_limits(ax, bus_voltages.v_pu, _voltage_limit_pairs(config), focus=focus)
    ax.set_xlabel("Time", color=_TEXT_SECONDARY)
    ax.set_ylabel("Voltage (pu)", color=_TEXT_SECONDARY)
    ax.set_title(
        f"Voltage over time — head {head_name}" if head_name else "Voltage over time",
        pad=26,
    )
    _legend(ax, ncol=5)
    return ax


def loading_histogram(
    element_flows: pd.DataFrame,
    *,
    bins: int = 40,
    element_type: str | None = None,
    config: AnalysisConfig | None = None,
    focus: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Distribution of element loading.

    ``element_type`` selects ``"Line"`` or ``"Transformer"``. Plotting both together
    is possible but rarely useful: the reference feeder has 6,862 line conductor slots
    against 1,032 transformer ones, so on a shared count axis the transformers all but
    vanish, and the two are rated on different physical quantities anyway.

    Ground conductors are excluded: node 0 is a neutral return, not a phase.
    """
    config = config or AnalysisConfig()
    phases = element_flows[
        (element_flows.phase > GROUND_NODE) & element_flows.loading.notna()
    ]
    if element_type is not None:
        phases = phases[phases.element_type.astype(str) == element_type]
    ax = _style(_axes(ax, figsize=(9, 4.5)))
    if phases.empty:
        raise ValueError("no rated, non-ground conductors to plot")

    upper = (
        phases.loading.max()
        if focus
        else max(phases.loading.max(), config.normal_loading_limit)
    )
    edges = np.linspace(0, upper, bins)
    wanted = [element_type] if element_type else list(ELEMENT_COLORS)
    series = [
        (name, phases[phases.element_type.astype(str) == name].loading)
        for name in wanted
    ]
    ax.hist(
        [values for _, values in series if not values.empty],
        bins=edges,
        label=[name for name, values in series if not values.empty],
        color=[ELEMENT_COLORS[name] for name, values in series if not values.empty],
        rwidth=0.85,  # a surface gap between adjacent bars
    )
    _draw_limits(
        ax,
        phases.loading,
        [(config.normal_loading_limit, "nominal")],
        focus=focus,
        axis="x",
        # The x axis runs from zero and is labelled as a fraction of nominal, so a
        # rating sitting off its right-hand end needs no note to say so.
        note_offscale=False,
    )
    # Loading starts at zero; padding the view below it shows an impossible region.
    ax.set_xlim(0, ax.get_xlim()[1])
    ax.set_xlabel("Loading level (fraction of nominal)", color=_TEXT_SECONDARY)
    ax.set_ylabel("Observations (slot × timestep)", color=_TEXT_SECONDARY)
    ax.set_title(
        (
            f"{element_type} loading distribution"
            if element_type
            else "Loading distribution"
        ),
        pad=26 if element_type is None else 10,
    )
    # One series needs no legend -- the title names it.
    if element_type is None:
        _legend(ax, ncol=2)
    return ax


def top_loaded_elements(
    element_flows: pd.DataFrame,
    *,
    n: int = 15,
    ax: Axes | None = None,
) -> Axes:
    """The most heavily loaded elements, worst at the top.

    Reduced to one row per element -- its worst phase, at its worst timestamp -- so
    the ranking counts equipment rather than conductor slots.
    """
    phases = element_flows[
        (element_flows.phase > GROUND_NODE) & element_flows.loading.notna()
    ]
    if phases.empty:
        raise ValueError("no rated, non-ground conductors to plot")
    worst = (
        phases.groupby([phases.element_type.astype(str), phases.element.astype(str)])
        .loading.max()
        .reset_index()
        .nlargest(n, "loading")
        .iloc[::-1]
    )
    ax = _style(_axes(ax, figsize=(9, max(3.0, 0.32 * len(worst)))))
    positions = np.arange(len(worst))
    ax.barh(
        positions,
        worst.loading,
        color=[ELEMENT_COLORS[kind] for kind in worst.element_type],
        height=0.72,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(worst.element, fontsize=8)
    for position, value in zip(positions, worst.loading):
        ax.annotate(
            f"{value:.0%}",
            xy=(value, position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=_TEXT_SECONDARY,
        )
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], color=color, linewidth=6, label=kind)
        for kind, color in ELEMENT_COLORS.items()
        if kind in set(worst.element_type)
    ]
    if len(handles) > 1:
        ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_xlabel("Loading level (fraction of nominal)", color=_TEXT_SECONDARY)
    ax.set_title(f"{len(worst)} most loaded elements")
    return ax


def feeder_map(
    graph: "nx.Graph",
    *,
    node_values: pd.Series | None = None,
    edge_values: pd.Series | None = None,
    cmap=None,
    center: float | None = None,
    label: str = "",
    ax: Axes | None = None,
) -> Axes:
    """The feeder drawn on its own coordinates, coloured by bus or by element.

    ``node_values`` is a Series indexed by bus name; ``edge_values`` a Series indexed
    by element name (``Line`` or ``Transformer``). Colour one or the other, not both --
    a single map with two independent scales cannot be read.

    Element quantities belong on the edges. Projecting a line's loading onto its buses
    and taking a maximum lets whichever element type runs hotter -- transformers, here
    -- claim every bus it touches, so the map ends up showing that type alone. Pass
    ``edge_values`` filtered to one element type instead, once per type.

    ``center`` marks a reference the values sit either side of, such as 1.0 pu. When
    the data genuinely straddles it, the two arms are scaled independently so the
    centre stays at the reference. When it does not -- as on this feeder, whose
    voltages run 1.014-1.033 pu -- the scale spans the data's own range instead. The
    diverging colours are kept either way: it is the normalisation, not the colour
    map, that decides whether variation is visible, and confining real spread to one
    arm of the map is what makes it look flat.
    """
    if node_values is not None and edge_values is not None:
        raise ValueError(
            "colour the nodes or the edges, not both: one map cannot carry two scales"
        )

    positioned = {
        bus: (data["x"], data["y"])
        for bus, data in graph.nodes(data=True)
        if data.get("has_coordinates", data.get("x") is not None)
    }
    if not positioned:
        raise ValueError(
            "no bus in the graph has coordinates, so there is nothing to place"
        )
    ax = _axes(ax, figsize=(8, 8))

    edges = [
        (source, target, data)
        for source, target, data in graph.edges(data=True)
        if source in positioned and target in positioned
    ]
    segments = [(positioned[source], positioned[target]) for source, target, _ in edges]

    drawn = None

    if edge_values is not None:
        wanted = {str(name) for name in edge_values.index}
        matched = [
            max(
                (edge_values[name] for _, name in data["elements"] if name in wanted),
                default=np.nan,
            )
            for _, _, data in edges
        ]
        if not np.isfinite(matched).any():
            raise ValueError("none of the graph's elements appear in `edge_values`")
        # Edges with no value are the rest of the feeder: present, but not the subject.
        blank = [seg for seg, value in zip(segments, matched) if not np.isfinite(value)]
        shown = [seg for seg, value in zip(segments, matched) if np.isfinite(value)]
        finite = np.asarray([v for v in matched if np.isfinite(v)])
        ax.add_collection(
            LineCollection(blank, colors="#e4e3df", linewidths=0.6, zorder=1)
        )
        colormap, norm = _colour_scale(finite, cmap, center)
        drawn = LineCollection(
            shown, array=finite, cmap=colormap, norm=norm, linewidths=1.8, zorder=2
        )
        ax.add_collection(drawn)

        ax.scatter(
            [x for x, _ in positioned.values()],
            [y for _, y in positioned.values()],
            s=1.5,
            color="#c6c5c0",
            zorder=1,
            edgecolors="none",
        )
    else:
        ax.add_collection(
            LineCollection(segments, colors="#c6c5c0", linewidths=0.8, zorder=1)
        )
        buses = list(positioned)
        xs = [positioned[bus][0] for bus in buses]
        ys = [positioned[bus][1] for bus in buses]
        if node_values is None:
            ax.scatter(xs, ys, s=4, color=_ENVELOPE_COLOR, zorder=2, edgecolors="none")
        else:
            aligned = node_values.reindex(buses).to_numpy(dtype=float)
            present = np.isfinite(aligned)
            if not present.any():
                raise ValueError("none of the graph's buses appear in `node_values`")
            # A device that lives at a bus -- a transformer -- is given for its own
            # buses only. The rest of the feeder stays visible but uncoloured, rather
            # than being dropped or given a value it does not have.
            sparse = present.mean() <= _SPARSE_NODE_COVERAGE
            if not present.all():
                ax.scatter(
                    [x for x, keep in zip(xs, present) if not keep],
                    [y for y, keep in zip(ys, present) if not keep],
                    s=2,
                    color="#d5d4cf",
                    zorder=2,
                    edgecolors="none",
                )
            colormap, norm = _colour_scale(aligned[present], cmap, center)
            drawn = ax.scatter(
                [x for x, keep in zip(xs, present) if keep],
                [y for y, keep in zip(ys, present) if keep],
                c=aligned[present],
                s=22 if sparse else 7,
                cmap=colormap,
                norm=norm,
                zorder=3,
                edgecolors="none",
            )

    if drawn is not None:
        # An equal-aspect map shrinks inside its bbox, so a colorbar placed against
        # the bbox floats away from the drawing. An inset tracks the axes instead.
        bar = ax.figure.colorbar(drawn, cax=ax.inset_axes([1.01, 0.12, 0.018, 0.76]))
        bar.ax.tick_params(colors=_TEXT_SECONDARY, labelsize=8)
        bar.outline.set_visible(False)

    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(label or "Feeder")
    return ax


def _colour_scale(values: np.ndarray, cmap, center: float | None):
    """Pick the colour map and normalisation for a set of values.

    A ``center`` is honoured whatever the data does: the midpoint of the map stays on
    the reference, so the neutral colour always means "at nominal" and warm always
    means "above it". That reading has to hold for a map to be comparable with the
    next one, which matters more than filling both arms.

    Only the span follows the data. When every value sits on one side -- as here,
    where voltages run 1.014-1.033 pu -- the far arm is given a token width so the
    populated side still uses the map's full range rather than being squeezed into
    half of it.
    """
    finite = values[np.isfinite(values)]
    low, high = float(finite.min()), float(finite.max())
    colormap = (
        cmap if cmap is not None else (DIVERGING if center is not None else SEQUENTIAL)
    )
    if center is None:
        return colormap, Normalize(low, high if high > low else low + 1e-9)

    span = max(high - center, center - low, 1e-9)
    return colormap, TwoSlopeNorm(
        vmin=min(low, center - 0.02 * span),
        vcenter=center,
        vmax=max(high, center + 0.02 * span),
    )
