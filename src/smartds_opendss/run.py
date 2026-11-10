"""Driving one run end to end: window, solve, extract, write, and summarise.

This is what ``scripts/run_feeder.py`` and ``scripts/run_substation.py`` share. A script
parses its own identity flags, builds a case, and hands it to :func:`run_case`; the
window, thresholds, outputs and printed summary are the same at either level.

It sits at the top of the layering: it imports from every other module, and nothing
in the library imports it.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import opendssdirect as dss
import pandas as pd

from smartds_opendss import attribution, circuit, plots, results, topology, violations
from smartds_opendss.config import AnalysisConfig, FeederCase, SubstationCase
from smartds_opendss.profiles import (
    PROFILE_INTERVAL,
    build_load_setpoints,
    build_pv_setpoints,
    load_refs,
    peak_timestamp,
    pv_refs,
    read_summary,
)

ROOT_ENV_VAR = "SMART_DS_ROOT"


# -- arguments -------------------------------------------------------------------


def add_arguments(
    parser: argparse.ArgumentParser, *, identity: tuple[str, ...] = ()
) -> None:
    """Add every flag a run takes.

    ``identity`` names the required flags that locate the case below its substation --
    ``("--feeder",)`` for a feeder run, nothing for a substation run.
    """
    location = parser.add_argument_group("location")
    location.add_argument(
        "--root",
        type=Path,
        default=os.environ.get(ROOT_ENV_VAR),
        help=f"SMART-DS dataset root (default: ${ROOT_ENV_VAR})",
    )
    location.add_argument("--version", default="v1.0", help="dataset version")
    location.add_argument("--year", type=int, default=2018, help="simulation year")
    location.add_argument("--region", required=True, help="e.g. SFO")
    location.add_argument("--subregion", required=True, help="e.g. P31U")
    location.add_argument("--scenario", required=True, help="scenario directory name")
    location.add_argument("--substation", required=True)
    for flag in identity:
        location.add_argument(flag, required=True)

    window = parser.add_argument_group("window")
    choice = window.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--peak-snapshot",
        action="store_true",
        help="solve only the peak timestamp reported by Summary_data.csv",
    )
    choice.add_argument(
        "--peak-day",
        action="store_true",
        help="solve the calendar day containing the reported peak",
    )
    choice.add_argument(
        "--start", type=pd.Timestamp, help="window start (requires --end)"
    )
    window.add_argument("--end", type=pd.Timestamp, help="window end (with --start)")

    limits = parser.add_argument_group("violation thresholds")
    limits.add_argument(
        "--voltage-range",
        choices=("a", "b"),
        default="a",
        help="ANSI C84.1 range (default: a, 0.95-1.05 pu)",
    )
    limits.add_argument("--normal-loading-limit", type=float, default=1.0)
    limits.add_argument("--emergency-loading-limit", type=float, default=1.0)

    output = parser.add_argument_group("output")
    output.add_argument(
        "--output", type=Path, help="directory for results and plots (default: none)"
    )
    output.add_argument(
        "--no-plots", action="store_true", help="skip plots when writing output"
    )
    output.add_argument(
        "--cache",
        type=Path,
        help=f"directory for patched models (default: ${circuit.CACHE_ENV_VAR})",
    )


def parse_arguments(
    parser: argparse.ArgumentParser, argv: list[str] | None = None
) -> argparse.Namespace:
    """Parse, then enforce what argparse cannot express on its own."""
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error(f"--root is required unless ${ROOT_ENV_VAR} is set")
    if args.start is not None and args.end is None:
        parser.error("--start requires --end")
    return args


def resolve_window(
    args: argparse.Namespace, case: FeederCase | SubstationCase
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return the window to solve, plus the reported peak for reference."""
    peak = peak_timestamp(read_summary(case.summary_file), case.year)
    if args.peak_snapshot:
        return peak, peak, peak
    if args.peak_day:
        start = peak.normalize()
        return start, start + pd.Timedelta(days=1) - PROFILE_INTERVAL, peak
    return args.start, args.end, peak


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    factory = (
        AnalysisConfig.ansi_range_a
        if args.voltage_range == "a"
        else AnalysisConfig.ansi_range_b
    )
    return factory(
        normal_loading_limit=args.normal_loading_limit,
        emergency_loading_limit=args.emergency_loading_limit,
    )


# -- solving ---------------------------------------------------------------------


def solve(
    case: FeederCase | SubstationCase,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache: Path | None,
    reference: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph, dict[str, float] | None]:
    loads = build_load_setpoints(case, load_refs(case), start, end)
    pv = build_pv_setpoints(case, pv_refs(case), start, end)
    circuit.load_feeder(case, cache=cache)
    static = results.capture_topology()
    graph = topology.build_graph()

    bus_frames, flow_frames = [], []
    totals = None
    for timestamp in circuit.solve_timeseries(loads, pv):
        bus_frames.append(results.extract_bus_voltages(static, timestamp))
        flow_frames.append(results.extract_element_flows(static, timestamp))
        # Totals must be read while that step is the circuit's live state. Reading
        # them after the loop would silently report the last step's numbers -- on a
        # peak-day run that is midnight, and comparing it to the reported peak was
        # wrong by 100%.
        if reference is not None and timestamp == reference:
            totals = results.engine_totals()

    # Voltages on de-energized buses are dropped; their flows are not. A zero flow on
    # an open branch is true and compares harmlessly against a loading limit, whereas
    # its zero volts would be reported as an undervoltage that no one can act on.
    bus_voltages = pd.concat(bus_frames, ignore_index=True)
    islanded = topology.de_energized_buses(graph)
    if islanded:
        bus_voltages = bus_voltages[
            ~bus_voltages.bus.astype(str).isin(islanded)
        ].reset_index(drop=True)
    return (
        bus_voltages,
        pd.concat(flow_frames, ignore_index=True),
        graph,
        totals,
    )


# -- output ----------------------------------------------------------------------


def write_outputs(
    directory: Path,
    bus_voltages: pd.DataFrame,
    element_flows: pd.DataFrame,
    found: pd.DataFrame,
    graph: nx.Graph,
    config: AnalysisConfig,
    moment: pd.Timestamp,
    *,
    with_plots: bool = True,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bus_voltages.to_parquet(directory / "bus_voltages.parquet", index=False)
    element_flows.to_parquet(directory / "element_flows.parquet", index=False)
    found.to_csv(directory / "violations.csv", index=False)
    if with_plots:
        write_plots(
            directory / "plots", bus_voltages, element_flows, graph, config, moment
        )


def write_plots(
    directory: Path,
    bus_voltages: pd.DataFrame,
    element_flows: pd.DataFrame,
    graph: nx.Graph,
    config: AnalysisConfig,
    moment: pd.Timestamp,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    at_moment = bus_voltages[bus_voltages.timestamp == moment]
    flows_at_moment = element_flows[
        (element_flows.timestamp == moment) & (element_flows.phase > 0)
    ]

    figures = {
        "voltage_profile": lambda ax: plots.voltage_profile(
            bus_voltages, timestamp=moment, config=config, ax=ax
        ),
        "voltage_timeseries": lambda ax: plots.voltage_timeseries(
            bus_voltages, config=config, ax=ax
        ),
        "loading_histogram_lines": lambda ax: plots.loading_histogram(
            element_flows, element_type="Line", config=config, ax=ax
        ),
        "loading_histogram_transformers": lambda ax: plots.loading_histogram(
            element_flows, element_type="Transformer", config=config, ax=ax
        ),
        "top_loaded_elements": lambda ax: plots.top_loaded_elements(
            element_flows, ax=ax
        ),
    }
    for name, draw in figures.items():
        figure, ax = plt.subplots(figsize=(10, 5.5))
        draw(ax)
        figure.tight_layout()
        figure.savefig(directory / f"{name}.png", dpi=140)
        plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 9))
    plots.feeder_map(
        graph,
        node_values=at_moment.groupby(at_moment.bus.astype(str)).v_pu.min(),
        center=1.0,
        label=f"Minimum voltage (pu) — {moment:%Y-%m-%d %H:%M}",
        ax=ax,
    )
    figure.tight_layout()
    figure.savefig(directory / "feeder_map_voltage.png", dpi=140)
    plt.close(figure)

    # A line connects two distinct buses, so its loading belongs on the edge between
    # them. A transformer is a device sited at one bus -- it joins that bus to its own
    # low-voltage bus at the same place -- so its loading belongs on the bus, drawn as
    # a marker. They also get a colour ramp each, so neither map is mistaken for the
    # other.
    lines = flows_at_moment[flows_at_moment.element_type.astype(str) == "Line"]
    if not lines.empty:
        figure, ax = plt.subplots(figsize=(9, 9))
        plots.feeder_map(
            graph,
            edge_values=lines.groupby(lines.element.astype(str)).loading.max(),
            cmap=plots.LINE_LOADING_CMAP,
            label=f"Line loading — {moment:%Y-%m-%d %H:%M}",
            ax=ax,
        )
        figure.tight_layout()
        figure.savefig(directory / "feeder_map_loading_lines.png", dpi=140)
        plt.close(figure)

    transformers = flows_at_moment[
        (flows_at_moment.element_type.astype(str) == "Transformer")
        & (flows_at_moment.terminal == 1)
    ]
    if not transformers.empty:
        figure, ax = plt.subplots(figsize=(9, 9))
        plots.feeder_map(
            graph,
            node_values=transformers.groupby(
                transformers.bus.astype(str)
            ).loading.max(),
            cmap=plots.TRANSFORMER_LOADING_CMAP,
            label=f"Transformer loading — {moment:%Y-%m-%d %H:%M}",
            ax=ax,
        )
        figure.tight_layout()
        figure.savefig(directory / "feeder_map_loading_transformers.png", dpi=140)
        plt.close(figure)


def summarise(
    case: FeederCase | SubstationCase,
    bus_voltages: pd.DataFrame,
    element_flows: pd.DataFrame,
    found: pd.DataFrame,
    moment: pd.Timestamp,
    totals: dict[str, float] | None,
    elapsed: float,
    de_energized: set[str],
) -> None:
    """Print the run summary.

    Storage gets an explicit line whenever it is present. A scenario named
    ``batteries_high`` that quietly does nothing is exactly the kind of thing a reader
    would otherwise assume had been modelled.
    """
    steps = bus_voltages.timestamp.nunique()
    phases = element_flows[element_flows.phase > 0]
    if isinstance(case, FeederCase):
        print(f"\nfeeder      {case.feeder}")
    else:
        print(f"\nsubstation  {case.substation}  ({len(case.feeders())} feeders)")
    print(f"scenario    {case.scenario}")
    print(
        f"window      {bus_voltages.timestamp.min()} .. {bus_voltages.timestamp.max()}"
        f"  ({steps} step{'s' if steps != 1 else ''}, {elapsed:.1f}s)"
    )
    print(
        f"voltage     {bus_voltages.v_pu.min():.4f} .. {bus_voltages.v_pu.max():.4f} pu"
    )
    print(f"loading     max {phases.loading.max():.3f} of normal rating")
    if "feeder" in element_flows:
        _print_bank_loading(element_flows)
    if found.empty:
        print("violations  none")
    else:
        print(f"violations  {len(found)} rows")
        for kind, count in found.kind.value_counts().items():
            print(f"              {kind}: {count}")

    if de_energized:
        names = sorted(de_energized)
        print(
            f"islanded    {len(names)} bus(es) behind an open switch — no voltage "
            f"results"
        )
        print(
            f"              {', '.join(names[:3])}{', ...' if len(names) > 3 else ''}"
        )

    storage_units = dss.Storages.Count()
    if storage_units:
        print(
            f"storage     {storage_units} unit(s), {totals['storage_kw']:.1f} kW idling draw "
            f"— NOT dispatched"
            if totals
            else f"storage     {storage_units} unit(s) — NOT dispatched"
        )
        print(
            "              SMART-DS ships no battery dispatch: every unit is "
            "State=IDLING with no\n              loadshape and no controller, so they "
            "never charge or discharge. Supplying\n              a dispatch is the "
            "user's job. See README."
        )

    suspect = results.implausible_voltage_bases(bus_voltages)
    if not suspect.empty:
        print(
            f"WARNING     {len(suspect)} bus(es) have per-unit voltages outside "
            f"{results.PLAUSIBLE_PU_RANGE}, which usually means a wrong voltage base"
        )

    # The summary file gives something to check against, but only at the timestamp it
    # describes -- and only from the circuit state at that step, captured during the run.
    if totals is None:
        return
    summary = read_summary(case.summary_file)
    print(f"\nagainst Summary_data.csv at {moment:%Y-%m-%d %H:%M}:")
    breakdown = f"  load {totals['load_kw']:.1f} kW"
    if totals["storage_kw"]:
        breakdown += f" + storage(idling) {totals['storage_kw']:.1f} kW"
    if totals["pv_kw"]:
        breakdown += f" - PV {totals['pv_kw']:.1f} kW"
    print(
        f"{breakdown} + losses {totals['losses_kw']:.1f} kW "
        f"= head {totals['head_kw']:.1f} kW"
    )
    deviations = []
    for label, value, column in (
        ("circuit power", totals["head_kw"], "Total peak time circuit power (kW)"),
        ("losses", totals["losses_kw"], "Total peak time real losses (kW)"),
    ):
        reported = float(summary[column])
        deviation = (value / reported - 1) * 100
        deviations.append(abs(deviation))
        print(
            f"  {label:15s} {value:10.3f} kW   reported {reported:10.3f} kW"
            f"   ({deviation:+.3f}%)"
        )
    if max(deviations) > 1.0 and dss.PVsystems.Count() > 0:
        if isinstance(case, FeederCase):
            print(
                f"  NOTE: this feeder carries {dss.PVsystems.Count()} PV systems. The "
                f"deviation grows with PV penetration -- a known engine-version "
                f"difference in volt-var dispatch, exact without PV and ~6% at high "
                f"solar. See docs/smartds.md"
            )
        else:
            print(
                f"  NOTE: this substation carries {dss.PVsystems.Count()} PV systems. "
                f"The deviation is the known engine-version difference in volt-var "
                f"dispatch, which can also move a bank regulator a tap away from "
                f"NREL's; exact without PV, and substation-dependent at high solar "
                f"(4-10% seen). See docs/smartds.md"
            )


def _print_bank_loading(element_flows: pd.DataFrame) -> None:
    """Each substation transformer's heaviest loading over the window, and when.

    Loading is apparent power through winding one over the bank's own rating; the
    window's maximum is reported rather than one moment's, so a run whose window
    misses the reported peak still says how close the bank came to its limit.
    """
    banks = element_flows[
        (element_flows.feeder == attribution.SUBSTATION)
        & (element_flows.element_type.astype(str) == "Transformer")
        & (element_flows.terminal == 1)
    ]
    for name, rows in banks.groupby(banks.element.astype(str), observed=True):
        worst = rows.loc[rows.loading.idxmax()]
        print(
            f"bank        {name}: max {worst.loading:.3f} of {worst.rating_kva:,.0f} kVA "
            f"at {worst.timestamp:%Y-%m-%d %H:%M} ({worst.s_kva:,.0f} kVA)"
        )


# -- end to end ------------------------------------------------------------------


def run_case(case: FeederCase | SubstationCase, args: argparse.Namespace) -> int:
    """Validate, solve the chosen window, write what was asked for, and summarise."""
    case.validate()
    start, end, peak = resolve_window(args, case)
    config = build_config(args)

    began = time.time()
    bus_voltages, element_flows, graph, totals = solve(
        case, start, end, args.cache, reference=peak
    )
    elapsed = time.time() - began
    found = violations.find_violations(bus_voltages, element_flows, config)
    if isinstance(case, SubstationCase):
        # Read while the solved circuit is still the one loaded.
        attributed = attribution.attribute(case)
        bus_voltages, element_flows, found = (
            frame.assign(feeder=attribution.feeder_column(frame, attributed))
            for frame in (bus_voltages, element_flows, found)
        )

    if args.output:
        moment = peak if peak in set(bus_voltages.timestamp) else start
        write_outputs(
            args.output,
            bus_voltages,
            element_flows,
            found,
            graph,
            config,
            moment,
            with_plots=not args.no_plots,
        )
        print(f"wrote {args.output}")

    summarise(
        case,
        bus_voltages,
        element_flows,
        found,
        peak,
        totals,
        elapsed,
        topology.de_energized_buses(graph),
    )
    return 0
