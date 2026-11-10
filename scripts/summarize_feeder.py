#!/usr/bin/env python3
"""Print a one-screen summary of a SMART-DS feeder's network.

Reports the primary voltage, route length split into primary and secondary, element
counts, the peak NREL reports for the feeder, and the substation transformer bank the
feeder shares with its neighbours. Nothing is solved; the model is only loaded.

Example
-------
    summarize_feeder.py --region SFO --subregion P15U --scenario base_timeseries \\
        --substation p15uhs0_1247 --feeder p15uhs0_1247--p15udt508
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

import opendssdirect as dss
from opendssdirect.enums import LineUnits

from smartds_opendss import circuit, topology
from smartds_opendss.config import FeederCase
from smartds_opendss.profiles import parse_loads, peak_timestamp, read_summary

ROOT_ENV_VAR = "SMART_DS_ROOT"

# Secondary buses carry 120 V to 277 V line-to-neutral bases; anything under this is
# secondary. A bus that is neither secondary nor at the primary base raises instead.
_SECONDARY_MAX_KV_LN = 1.0
_BASE_TOLERANCE = 0.01

_TRANSFORMER = re.compile(r"^\s*New\s+Transformer\.(\S+)", re.IGNORECASE)
_WINDING_KV = re.compile(r"\bkv=([\d.]+)", re.IGNORECASE)
_WINDING_KVA = re.compile(r"\bkva=([\d.]+)", re.IGNORECASE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=os.environ.get(ROOT_ENV_VAR),
        help=f"SMART-DS dataset root (default: ${ROOT_ENV_VAR})",
    )
    parser.add_argument("--version", default="v1.0", help="dataset version")
    parser.add_argument("--year", type=int, default=2018, help="simulation year")
    parser.add_argument("--region", required=True, help="e.g. SFO")
    parser.add_argument("--subregion", required=True, help="e.g. P15U")
    parser.add_argument("--scenario", required=True, help="scenario directory name")
    parser.add_argument("--substation", required=True)
    parser.add_argument("--feeder", required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        help=f"directory for patched models (default: ${circuit.CACHE_ENV_VAR})",
    )
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error(f"--root is required unless ${ROOT_ENV_VAR} is set")
    return args


def substation_bank(path: Path, primary_kv: float) -> list[tuple[str, float, float]]:
    """``(name, high-side kV, kVA)`` for each unit stepping down to ``primary_kv``.

    Read from text because loading the substation model would load every feeder it
    serves. A unit's first ``kva=`` is its winding-one rating.
    """
    bank = []
    for line in path.read_text().splitlines():
        match = _TRANSFORMER.match(line)
        if match is None:
            continue
        kvs = [float(kv) for kv in _WINDING_KV.findall(line)]
        kvas = [float(kva) for kva in _WINDING_KVA.findall(line)]
        if math.isclose(min(kvs), primary_kv, rel_tol=_BASE_TOLERANCE) and max(
            kvs
        ) > primary_kv * (1 + _BASE_TOLERANCE):
            bank.append((match.group(1), max(kvs), kvas[0]))
    if not bank:
        raise RuntimeError(
            f"no transformer in {path} steps down to the feeder's {primary_kv} kV "
            f"primary, so the substation bank cannot be identified"
        )
    return bank


def _voltage_level(bus: str, primary_kv_ln: float) -> str:
    dss.Circuit.SetActiveBus(bus)
    kv = dss.Bus.kVBase()
    if kv < _SECONDARY_MAX_KV_LN:
        return "secondary"
    if math.isclose(kv, primary_kv_ln, rel_tol=_BASE_TOLERANCE):
        return "primary"
    raise RuntimeError(
        f"bus {bus} has a {kv:.3f} kV line-to-neutral base, which is neither "
        f"secondary nor the {primary_kv_ln:.3f} kV primary"
    )


def network_lengths(primary_kv: float) -> dict[str, float]:
    """Route km by voltage level, plus switch and open-tie counts.

    Switches are counted rather than measured: ``switch=y`` gives a line a nominal
    1 m and discards its units. The Lines iterator skips disabled elements, so the
    normally-open ties are whatever ``AllNames`` holds beyond it.

    Lines behind an open tie are measured separately. Their far end is a bus of the
    neighbouring feeder, and ``Calcvoltagebases`` gives an unenergized bus a wrong
    base: on p15udt508 a 3-phase 1033 kcmil primary span reads a 120 V base, which
    would otherwise count it as secondary.
    """
    graph = topology.build_graph()
    de_energized = {
        bus for island in graph.graph["de_energized_islands"] for bus in island
    }
    primary_kv_ln = primary_kv / math.sqrt(3)
    km = {"primary": 0.0, "secondary": 0.0, "behind_open_ties": 0.0}
    switches = 0
    enabled = 0
    spans: set[frozenset[str]] = set()
    handle = dss.Lines.First()
    while handle > 0:
        enabled += 1
        name = dss.Lines.Name()
        if dss.Lines.IsSwitch():
            switches += 1
            handle = dss.Lines.Next()
            continue
        if dss.Lines.Units() != LineUnits.km:
            raise RuntimeError(
                f"Line.{name} has length units {dss.Lines.Units()!r}, not km"
            )
        length = dss.Lines.Length()
        buses = [bus.split(".")[0] for bus in (dss.Lines.Bus1(), dss.Lines.Bus2())]
        # Two lines on one span would be one route counted twice.
        span = frozenset(buses)
        if span in spans:
            raise RuntimeError(f"Line.{name} parallels another line on {sorted(span)}")
        spans.add(span)
        if span & de_energized:
            km["behind_open_ties"] += length
            handle = dss.Lines.Next()
            continue
        levels = {_voltage_level(bus, primary_kv_ln) for bus in buses}
        if len(levels) != 1:
            raise RuntimeError(f"Line.{name} joins buses at different voltage levels")
        km[levels.pop()] += length
        handle = dss.Lines.Next()
    return {
        **km,
        "switches": switches,
        "open_ties": len(dss.Lines.AllNames()) - enabled,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    case = FeederCase(
        smart_ds_root=args.root,
        year=args.year,
        region=args.region,
        subregion=args.subregion,
        scenario=args.scenario,
        substation=args.substation,
        feeder=args.feeder,
        version=args.version,
    )
    case.validate()
    circuit.load_feeder(case, cache=args.cache)

    dss.Vsources.First()
    primary_kv = dss.Vsources.BasekV()
    lengths = network_lengths(primary_kv)

    refs = parse_loads(case.loads_file)
    if len(refs) != dss.Loads.Count():
        raise RuntimeError(
            f"{case.loads_file} declares {len(refs)} loads but the circuit holds "
            f"{dss.Loads.Count()}"
        )
    # A center-tap leg carries half a building, so the multipliers sum to customers.
    customers = round(sum(ref.multiplier for ref in refs.values()))

    feeder = read_summary(case.summary_file)
    substation = read_summary(case.substation_summary_file)
    bank = substation_bank(case.substation_transformers_file, primary_kv)
    bank_kva = sum(kva for _, _, kva in bank)
    siblings = sum(1 for path in case.model_dir().parent.iterdir() if "--" in path.name)
    head_kw = feeder["Total peak time circuit power (kW)"]
    substation_kw = substation["Total peak time circuit power (kW)"]

    units = ", ".join(f"{kva:,.0f} kVA {kv:g}/{primary_kv:g} kV" for _, kv, kva in bank)
    rows = [
        ("Feeder", f"{case.feeder}  ({case.region}/{case.subregion}, {case.scenario})"),
        ("Primary voltage", f"{primary_kv:g} kV line-to-line"),
        ("", ""),
        ("Primary length", f"{lengths['primary']:.2f} km"),
        ("Secondary length", f"{lengths['secondary']:.2f} km"),
        ("Behind open ties", f"{lengths['behind_open_ties']:.2f} km  (de-energized)"),
        ("Switches", f"{lengths['switches']} closed, {lengths['open_ties']} open"),
        ("", ""),
        ("Loads", f"{dss.Loads.Count():,}"),
        ("Customers", f"{customers:,}  (center-tap leg pairs counted once)"),
        ("Buses", f"{dss.Circuit.NumBuses():,}"),
        ("Nodes", f"{dss.Circuit.NumNodes():,}  (phase conductors, ground excluded)"),
        ("", ""),
        ("Peak (NREL)", f"{peak_timestamp(feeder, case.year):%Y-%m-%d %H:%M}"),
        (
            "  customer load",
            f"{feeder['Total peak time real customer power (kW)']:,.1f} kW",
        ),
        ("  feeder head", f"{head_kw:,.1f} kW  (load + losses - PV)"),
        ("", ""),
        ("Substation", f"{case.substation}  ({siblings} feeders)"),
        ("  transformer bank", f"{bank_kva:,.0f} kVA  ({units})"),
        ("  peak (NREL)", f"{peak_timestamp(substation, case.year):%Y-%m-%d %H:%M}"),
        ("  substation head", f"{substation_kw:,.1f} kW"),
    ]
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"{label:<{width}}  {value}".rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
