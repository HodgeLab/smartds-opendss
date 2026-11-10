"""Acceptance tests against NREL's own published values.

``Summary_data.csv`` records what NREL's simulation produced at one timestamp. The
checks here are layered so that a failure localises: the load-sum reconciliation needs
no power flow at all and so validates timestamp resolution, profile mapping and the
center-tap multiplier on their own, before any solver is involved.
"""

from __future__ import annotations

import functools
import re

import opendssdirect as dss
import pandas as pd
import pytest

from conftest import (
    MIXED_FEEDER,
    REFERENCE_FEEDER,
    REFERENCE_SUBSTATION,
    all_scenarios,
    make_feeder_case,
    make_substation_case,
)
from smartds_opendss import circuit, results, run, topology
from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.profiles import (
    PROFILE_INTERVAL,
    build_load_setpoints,
    build_pv_setpoints,
    load_refs,
    parse_loads,
    parse_pvsystems,
    peak_timestamp,
    pv_refs,
    read_summary,
)

#: Summing ~2,000 floats in a different order than NREL did makes bit-exact equality
#: unreachable, so "machine precision" is expressed as a relative tolerance. Observed
#: error is ~1e-16 on both feeders below -- some four orders tighter than this bound,
#: which is deliberate headroom, not a fitted value.
CUSTOMER_POWER_RTOL = 1e-9

FEEDERS = [
    pytest.param(*REFERENCE_FEEDER, id="all-residential"),
    pytest.param(*MIXED_FEEDER, id="mixed-res-com"),
]


@pytest.mark.needs_data
@pytest.mark.parametrize("substation,feeder", FEEDERS)
def test_applied_load_reproduces_summary_customer_power(
    substation: str, feeder: str
) -> None:
    """Applied load at the reported peak must equal NREL's customer power.

    This runs no power flow. It is therefore a direct test of three things that are
    otherwise only observable through a solve: that the peak timestamp resolves to the
    right interval, that every load maps to the right building profile, and that
    center-tap legs are halved exactly once.
    """
    case = make_feeder_case(substation, feeder)
    case.validate()

    summary = read_summary(case.summary_file)
    peak = peak_timestamp(summary, case.year)
    refs = parse_loads(case.loads_file)
    setpoints = build_load_setpoints(case, refs, peak, peak)

    applied = setpoints.kw.loc[peak]
    by_class = applied.groupby(setpoints.load_class).sum()

    assert applied.sum() == pytest.approx(
        float(summary["Total peak time real customer power (kW)"]),
        rel=CUSTOMER_POWER_RTOL,
    )
    assert by_class.get("res", 0.0) == pytest.approx(
        float(summary["Total peak time real residential power (kW)"]),
        rel=CUSTOMER_POWER_RTOL,
        abs=1e-9,
    )
    assert by_class.get("com", 0.0) == pytest.approx(
        float(summary["Total peak time real commercial power (kW)"]),
        rel=CUSTOMER_POWER_RTOL,
        abs=1e-9,
    )


SUBSTATIONS = [
    pytest.param(REFERENCE_SUBSTATION, id="reference-substation"),
    pytest.param(MIXED_FEEDER[0], id="mixed-feeder-substation"),
]


@pytest.mark.needs_data
@pytest.mark.parametrize("substation", SUBSTATIONS)
def test_substation_load_reproduces_summary_customer_power(substation: str) -> None:
    """The same reconciliation one level up, against the substation's own summary.

    The substation summary reports its own peak, which need not be any feeder's, so
    this checks the union of every feeder's loads at that timestamp -- and both
    classes, since each substation here carries residential and commercial load.
    """
    case = make_substation_case(substation)
    case.validate()

    summary = read_summary(case.summary_file)
    peak = peak_timestamp(summary, case.year)
    setpoints = build_load_setpoints(case, load_refs(case), peak, peak)

    applied = setpoints.kw.loc[peak]
    by_class = applied.groupby(setpoints.load_class).sum()
    for column, value in (
        ("Total peak time real customer power (kW)", applied.sum()),
        ("Total peak time real residential power (kW)", by_class["res"]),
        ("Total peak time real commercial power (kW)", by_class["com"]),
    ):
        assert value == pytest.approx(float(summary[column]), rel=CUSTOMER_POWER_RTOL)


@pytest.mark.needs_data
def test_substation_setpoints_name_exactly_the_circuits_elements() -> None:
    """Every Load and PVSystem in the substation circuit, and nothing else.

    ``solve_timeseries`` raises on either kind of mismatch, but only once a run is
    under way; this pins it at the source.
    """
    case = make_substation_case(REFERENCE_SUBSTATION)
    circuit.load_feeder(case)
    assert {name.lower() for name in load_refs(case)} == set(dss.Loads.AllNames())
    assert {name.lower() for name in pv_refs(case)} == set(dss.PVsystems.AllNames())


@pytest.mark.needs_data
def test_mixed_feeder_actually_carries_both_classes() -> None:
    """Guard the test above from silently degrading.

    The reference feeder is entirely residential, so its commercial assertion is
    ``0 == 0``. The split is only genuinely tested if the second feeder really does
    carry both classes -- if that ever stops being true, this fails rather than leaving
    the split unverified.
    """
    case = make_feeder_case(*MIXED_FEEDER)
    summary = read_summary(case.summary_file)
    assert float(summary["Total peak time real residential power (kW)"]) > 0
    assert float(summary["Total peak time real commercial power (kW)"]) > 0
    assert {ref.load_class for ref in parse_loads(case.loads_file).values()} == {
        "res",
        "com",
    }


@pytest.mark.needs_data
def test_setpoints_reproduce_the_qsts_loadshape_inputs() -> None:
    """Applied kW and kvar equal what NREL's own loadshapes would have applied.

    This is the only check on our reactive power: ``Summary_data.csv`` reports no kvar.
    It compares against the QSTS model's definition directly -- each load's declared
    base times its ``mult``/``qmult`` shape at the peak index -- so it validates the
    interval-ending clock, the 1-indexed day, and the center-tap multiplier against
    NREL's model rather than against a derived total.
    """
    case = make_feeder_case(*REFERENCE_FEEDER)
    summary = read_summary(case.summary_file)
    peak = peak_timestamp(summary, case.year)
    ours = build_load_setpoints(case, parse_loads(case.loads_file), peak, peak)

    declaration = re.compile(
        r"^New Load\.(\S+).*?kW=([0-9.eE+-]+)\s+kvar=([0-9.eE+-]+).*?yearly=(\S+)"
    )
    qsts_loads = {}
    for line in (
        (case.model_dir(loadshapes=True) / "Loads.dss").read_text().splitlines()
    ):
        match = declaration.match(line)
        if match:
            qsts_loads[match.group(1)] = (
                float(match.group(2)),
                float(match.group(3)),
                match.group(4),
            )
    assert len(qsts_loads) == len(ours.kw.columns)

    times = pd.to_datetime(
        pd.read_parquet(case.load_data_dir / "res_483.parquet", columns=["Time"])[
            "Time"
        ]
    )
    index = int(times.searchsorted(peak + pd.Timedelta(minutes=15)))

    profiles = case.sim_root / "profiles"
    sample = sorted(qsts_loads)[::70]
    assert len(sample) >= 25
    for name in sample:
        base_kw, base_kvar, shape = qsts_loads[name]
        mult = pd.read_csv(profiles / f"{shape}.csv", header=None).iloc[index, 0]
        qmult = pd.read_csv(
            profiles / f"{shape.replace('_kw_', '_kvar_')}.csv", header=None
        ).iloc[index, 0]
        assert ours.kw.loc[peak, name] == pytest.approx(base_kw * mult, rel=1e-9)
        assert ours.kvar.loc[peak, name] == pytest.approx(base_kvar * qmult, rel=1e-9)


# -- solved comparisons ----------------------------------------------------------
#
# `Total peak time circuit power (kW)` is the power delivered at the FEEDER HEAD --
# load, plus losses, less generation. Established across all 15 SFO/P31U scenarios:
# read as head power it matches NREL to within 0.1% on the eight scenarios with no or
# low PV, while reading it as net customer power (load - PV) is 1.9-3.4% out on those
# same scenarios. An earlier version of this file asserted the net reading, which
# passed only on solar_high_batteries_none -- where the losses happen to be about the
# size of the gap. That was a coincidence, not agreement.

#: PV penetration low enough that volt-var dispatch does not separate this library
#: from NREL's 2021 engine. Observed deviation at most 0.10%; several are exact.
FAITHFUL_SCENARIOS = [
    "base_timeseries",
    "solar_low_batteries_none_timeseries",
    "solar_medium_batteries_none_timeseries",
    "solar_none_batteries_low_timeseries",
]

#: Scenarios where volt-var dispatch dominates. See Risk 12.
VOLT_VAR_SCENARIOS = [
    "solar_high_batteries_none_timeseries",
    "solar_extreme_batteries_none_timeseries",
]

#: Covers the 0.10% worst case with room, and stays 50x tighter than the high-solar
#: deviation it must not accidentally admit.
FAITHFUL_RTOL = 0.005


def solve_peak(case: FeederCase) -> pd.Timestamp:
    summary = read_summary(case.summary_file)
    peak = peak_timestamp(summary, case.year)
    loads = build_load_setpoints(case, parse_loads(case.loads_file), peak, peak)
    pv = build_pv_setpoints(case, parse_pvsystems(case.pvsystems_file), peak, peak)
    circuit.load_feeder(case)
    for _ in circuit.solve_timeseries(loads, pv):
        pass
    return peak


def solved_totals() -> dict[str, float]:
    generation = 0.0
    handle = dss.PVsystems.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"PVSystem.{dss.PVsystems.Name()}")
        generation += -sum(dss.CktElement.Powers()[0::2])
        handle = dss.PVsystems.Next()
    demand = 0.0
    handle = dss.Loads.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"Load.{dss.Loads.Name()}")
        demand += sum(dss.CktElement.Powers()[0::2])
        handle = dss.Loads.Next()
    # Storage is never dispatched in SMART-DS -- every unit is State=IDLING with no
    # loadshape and no controller -- but idling is not free: 396 units draw 31.7 kW
    # between them, and that power crosses the feeder head like any other load.
    storage = 0.0
    handle = dss.Storages.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"Storage.{dss.Storages.Name()}")
        storage += sum(dss.CktElement.Powers()[0::2])
        handle = dss.Storages.Next()
    return {
        "head": -dss.Circuit.TotalPower()[0],
        "load": demand,
        "pv": generation,
        "storage": storage,
        "losses": dss.Circuit.Losses()[0] / 1000,
    }


@pytest.mark.needs_data
@pytest.mark.parametrize("scenario", FAITHFUL_SCENARIOS)
def test_reproduces_summary_where_volt_var_does_not_interfere(scenario: str) -> None:
    """Head power and losses both match NREL on scenarios without heavy PV.

    This is the real end-to-end check: loads, network, power flow and loss computation
    together, against NREL's published numbers with nothing confounding them.
    ``base_timeseries`` carries no PV at all, so it isolates everything except inverter
    behaviour -- and matches to the printed digits.
    """
    case = make_feeder_case(*REFERENCE_FEEDER, scenario=scenario)
    case.validate()
    solve_peak(case)
    totals = solved_totals()
    summary = read_summary(case.summary_file)

    assert totals["head"] == pytest.approx(
        float(summary["Total peak time circuit power (kW)"]), rel=FAITHFUL_RTOL
    )
    assert totals["losses"] == pytest.approx(
        float(summary["Total peak time real losses (kW)"]), rel=FAITHFUL_RTOL
    )
    # The identity the head-power reading rests on. Idle storage counts: it draws
    # real power. The residual beyond that is the source impedance, ~1e-5 relative.
    assert totals["head"] == pytest.approx(
        totals["load"] + totals["storage"] - totals["pv"] + totals["losses"],
        rel=1e-4,
    )


@pytest.mark.needs_data
def test_head_power_beats_net_power_as_the_reading() -> None:
    """The two readings are distinguishable, and head power is the right one.

    Without this the suite could drift back to the net reading and still pass on
    solar_high, which is where the coincidence lives.
    """
    case = make_feeder_case(*REFERENCE_FEEDER, scenario="base_timeseries")
    solve_peak(case)
    totals = solved_totals()
    reported = float(
        read_summary(case.summary_file)["Total peak time circuit power (kW)"]
    )
    assert abs(totals["head"] / reported - 1) < 0.001
    assert abs((totals["load"] - totals["pv"]) / reported - 1) > 0.01


@pytest.mark.needs_data
@pytest.mark.parametrize("scenario", VOLT_VAR_SCENARIOS)
def test_volt_var_deviation_is_bounded_and_one_sided(scenario: str) -> None:
    """The known deviation stays a known deviation.

    Losses run low, and the shortfall grows with PV penetration: none without PV, 5.9%
    at high solar, 8.9% at extreme. Bounding it both ways means a change in either
    direction -- a fix or a regression -- surfaces here rather than passing quietly.
    """
    case = make_feeder_case(*REFERENCE_FEEDER, scenario=scenario)
    solve_peak(case)
    reported = float(
        read_summary(case.summary_file)["Total peak time real losses (kW)"]
    )
    shortfall = 1 - solved_totals()["losses"] / reported
    assert 0.03 < shortfall < 0.15, f"losses shortfall moved to {shortfall:.1%}"


@pytest.mark.needs_data
@pytest.mark.slow
class TestEveryScenarioRuns:
    """Every scenario SMART-DS ships for this feeder must solve.

    They differ structurally: ``base_timeseries`` has no ``PVSystems.dss`` at all,
    ``solar_none_*`` has storage but no PV, and the rest have both. The first of those
    crashed with a bare FileNotFoundError until it was tested here.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def outcomes() -> dict[str, dict]:
        collected = {}
        for scenario in all_scenarios():
            case = make_feeder_case(*REFERENCE_FEEDER, scenario=scenario)
            solve_peak(case)
            collected[scenario] = {
                **solved_totals(),
                "pv_count": dss.PVsystems.Count(),
                "storage_count": dss.Storages.Count(),
                "converged": dss.Solution.Converged(),
            }
        return collected

    def test_all_fifteen_scenarios_solve(self, outcomes) -> None:
        assert len(outcomes) == 15
        assert all(result["converged"] for result in outcomes.values())

    def test_the_three_structural_shapes_are_covered(self, outcomes) -> None:
        no_pv_no_storage = outcomes["base_timeseries"]
        storage_only = outcomes["solar_none_batteries_low_timeseries"]
        both = outcomes["solar_high_batteries_low_timeseries"]
        assert (no_pv_no_storage["pv_count"], no_pv_no_storage["storage_count"]) == (
            0,
            0,
        )
        assert storage_only["pv_count"] == 0 and storage_only["storage_count"] > 0
        assert both["pv_count"] > 0 and both["storage_count"] > 0

    def test_load_is_the_same_in_every_scenario(self, outcomes) -> None:
        # Scenarios differ only in PV and storage; customer load is the same ~2,600 kW
        # everywhere. A scenario that disagreed would mean the profile layer is picking
        # up something scenario-specific that it should not.
        #
        # The solved load is not bit-identical across scenarios -- it spans 6 ppm,
        # tracking bus voltage, which is the power-flow solution tolerance rather than
        # any difference in what was applied. The setpoints themselves are identical by
        # construction: every scenario reads the same Loads.dss and the same profiles.
        loads = [result["load"] for result in outcomes.values()]
        assert (max(loads) - min(loads)) / min(loads) < 1e-4

    def test_scenarios_without_pv_generate_nothing(self, outcomes) -> None:
        without_pv = [r for r in outcomes.values() if r["pv_count"] == 0]
        assert len(without_pv) == 3
        assert all(result["pv"] == 0.0 for result in without_pv)


# -- substation level ------------------------------------------------------------
#
# The substation circuit starts at its 69 kV source, so its head power includes the
# bank, and NREL's substation analysis/ directory carries more to check against than
# the summary: `peak_voltages.csv` (one value per bus at the peak) and
# `de-energized_nodes.csv` (the buses behind open switches).

#: The no-, low- and medium-PV scenarios, with and without storage. All match NREL's
#: head power and losses to within 0.041% at the reference substation.
SUBSTATION_FAITHFUL_SCENARIOS = [
    "base_timeseries",
    "solar_none_batteries_high_timeseries",
    "solar_low_batteries_none_timeseries",
    "solar_medium_batteries_high_timeseries",
]

#: The power-flow stopping criterion is 1e-4 pu, OpenDSS's default and what NREL
#: ran. Observed gaps on the faithful scenarios are at most 2.4e-5 pu (3.6e-9 on
#: `base_timeseries`); anything beyond the solver's own tolerance is a real difference.
VOLTAGE_ATOL_PU = 1e-4


def read_peak_voltages(case: SubstationCase) -> pd.Series:
    """NREL's per-bus voltage at the peak, indexed by lower-case bus name."""
    frame = pd.read_csv(case.summary_file.parent / "peak_voltages.csv")
    return pd.Series(
        frame["OpenDSS Value (p.u.)"].to_numpy(),
        index=frame["Bus"].str.lower(),
    )


def read_de_energized(case: SubstationCase) -> set[str]:
    frame = pd.read_csv(case.summary_file.parent / "de-energized_nodes.csv")
    return set(frame.iloc[:, 0].str.lower())


@functools.lru_cache(maxsize=None)
def substation_snapshot(scenario: str):
    """Solve the reference substation at its reported peak, once per scenario."""
    case = make_substation_case(REFERENCE_SUBSTATION, scenario=scenario)
    case.validate()
    peak = peak_timestamp(read_summary(case.summary_file), case.year)
    bus_voltages, _, graph, totals = run.solve(case, peak, peak, None, reference=peak)
    return case, bus_voltages, graph, totals


@pytest.mark.needs_data
@pytest.mark.parametrize("scenario", SUBSTATION_FAITHFUL_SCENARIOS)
def test_substation_reproduces_nrel_where_volt_var_does_not_interfere(
    scenario: str,
) -> None:
    """Head power, losses, every bus voltage and the islands, against NREL's own.

    Head power here is measured at the 69 kV source, so it includes the bank's losses
    -- and on the storage scenarios, the substation's own idling units.
    """
    case, bus_voltages, graph, totals = substation_snapshot(scenario)
    summary = read_summary(case.summary_file)

    assert totals["head_kw"] == pytest.approx(
        float(summary["Total peak time circuit power (kW)"]), rel=FAITHFUL_RTOL
    )
    assert totals["losses_kw"] == pytest.approx(
        float(summary["Total peak time real losses (kW)"]), rel=FAITHFUL_RTOL
    )
    assert totals["head_kw"] == pytest.approx(
        totals["load_kw"]
        + totals["storage_kw"]
        - totals["pv_kw"]
        + totals["losses_kw"],
        rel=1e-4,
    )

    reported = read_peak_voltages(case)
    ours = bus_voltages.groupby(bus_voltages.bus.astype(str)).v_pu.mean()
    gap = (ours.reindex(reported.index) - reported).abs()
    assert not gap.isna().any(), "a bus NREL reports is missing from the solve"
    assert gap.max() < VOLTAGE_ATOL_PU

    assert topology.de_energized_buses(graph) == read_de_energized(case)
    assert results.implausible_voltage_bases(bus_voltages).empty


@pytest.mark.needs_data
def test_peak_voltages_csv_is_the_phase_mean() -> None:
    """NREL's per-bus voltage is the average over the bus's phases.

    The file does not say so. The mean matches to 3.6e-9 pu on `base_timeseries`,
    while maximum, minimum and first phase are each ~3e-4 off at the median bus --
    enough to tell apart, so this pins which one it is. Our own results stay per
    phase; only the comparison averages.
    """
    case, bus_voltages, _, _ = substation_snapshot("base_timeseries")
    reported = read_peak_voltages(case)
    by_bus = bus_voltages.groupby(bus_voltages.bus.astype(str)).v_pu
    gaps = {
        reduction: (getattr(by_bus, reduction)().reindex(reported.index) - reported)
        .abs()
        .median()
        for reduction in ("mean", "max", "min", "first")
    }
    assert gaps["mean"] < 1e-6
    assert all(gaps[other] > 1e-4 for other in ("max", "min", "first"))


@pytest.mark.needs_data
def test_substation_peak_day_reaches_the_snapshot_answer() -> None:
    """A peak-day run arrives at the peak in the same state a snapshot solves to.

    It carries the bank regulator's tap and the capacitor states through the morning,
    where a snapshot starts cold. At the peak both hold tap 6 with every capacitor in,
    and differ only within the solver's 1e-4 pu stopping criterion: -0.002% head power
    against the snapshot's exact match. Both converge to one answer at a tolerance of
    1e-8, 0.0017% below NREL's published figure.
    """
    case = make_substation_case(REFERENCE_SUBSTATION, scenario="base_timeseries")
    peak = peak_timestamp(read_summary(case.summary_file), case.year)
    start = peak.normalize()
    end = start + pd.Timedelta(days=1) - PROFILE_INTERVAL
    bus_voltages, _, _, totals = run.solve(case, start, end, None, reference=peak)
    assert bus_voltages.timestamp.nunique() == 96

    summary = read_summary(case.summary_file)
    for key, column in (
        ("head_kw", "Total peak time circuit power (kW)"),
        ("losses_kw", "Total peak time real losses (kW)"),
    ):
        assert totals[key] == pytest.approx(float(summary[column]), rel=1e-4)

    at_peak = bus_voltages[bus_voltages.timestamp == peak]
    reported = read_peak_voltages(case)
    ours = at_peak.groupby(at_peak.bus.astype(str)).v_pu.mean()
    assert (ours.reindex(reported.index) - reported).abs().max() < VOLTAGE_ATOL_PU


#: The largest P31U substation, and the only one checked here with two banks, each
#: under its own RegControl.
TWO_BANK_SUBSTATION = "p31uhs11_1247"


@pytest.mark.needs_data
def test_two_bank_substation_matches_nrel_including_both_regulators() -> None:
    """Without PV, both bank regulators land where NREL's did.

    Each regulated bus is checked on its own: a regulator one tap step off moves
    every bus on its feeders by ~0.006 pu, which is the effect seen at high PV (see
    the next test) and is what this rules out when inverters are not involved.
    Observed: head power and losses to the printed digits, every bus within 8.2e-9 pu,
    taps 6 and 9.
    """
    case = make_substation_case(TWO_BANK_SUBSTATION, scenario="base_timeseries")
    case.validate()
    summary = read_summary(case.summary_file)
    peak = peak_timestamp(summary, case.year)
    bus_voltages, _, _, totals = run.solve(case, peak, peak, None, reference=peak)

    assert totals["head_kw"] == pytest.approx(
        float(summary["Total peak time circuit power (kW)"]), rel=FAITHFUL_RTOL
    )
    assert totals["losses_kw"] == pytest.approx(
        float(summary["Total peak time real losses (kW)"]), rel=FAITHFUL_RTOL
    )
    reported = read_peak_voltages(case)
    ours = bus_voltages.groupby(bus_voltages.bus.astype(str)).v_pu.mean()
    assert (ours.reindex(reported.index) - reported).abs().max() < VOLTAGE_ATOL_PU

    regulated = []
    handle = dss.RegControls.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"Transformer.{dss.RegControls.Transformer()}")
        regulated.append(dss.CktElement.BusNames()[1].split(".")[0].lower())
        handle = dss.RegControls.Next()
    assert len(regulated) == 2
    for bus in regulated:
        assert ours[bus] == pytest.approx(reported[bus], abs=VOLTAGE_ATOL_PU), bus


@pytest.mark.needs_data
def test_substation_volt_var_deviation_is_bounded_and_one_sided() -> None:
    """At high PV the known deviation stays a known deviation.

    Losses run 4.3% low at the reference substation, against 5.9% at its reference
    feeder. Voltages are deliberately not compared here: inverter dispatch moves the
    voltage each bank regulator sees, the regulator can then settle a tap away from
    NREL's, and that offset reaches every bus on its feeders -- a median gap of 9e-4 pu
    at this substation but 1.05e-2 pu at p31uhs11_1247, where one of two banks ends up
    ~1.25 steps off. A voltage bound would encode which substation was sampled.
    """
    case, _, _, totals = substation_snapshot("solar_high_batteries_none_timeseries")
    reported = float(
        read_summary(case.summary_file)["Total peak time real losses (kW)"]
    )
    shortfall = 1 - totals["losses_kw"] / reported
    assert 0.03 < shortfall < 0.15, f"losses shortfall moved to {shortfall:.1%}"


@pytest.mark.needs_data
def test_extreme_pv_solves_and_balances_but_is_not_compared() -> None:
    """At extreme PV the substation solves, and its own power balance holds.

    Nothing is compared against NREL: at the reference substation's peak this solve
    exports ~2.2 MW where NREL reports a 0.4 MW import -- a 2.6 MW gap, 13% of customer
    load, the same in all three battery variants. It is open, and probably
    regulator- or control-based like the high-PV gap.
    """
    case, bus_voltages, _, totals = substation_snapshot(
        "solar_extreme_batteries_none_timeseries"
    )
    assert dss.Solution.Converged()
    # Head power is near zero or negative here, so the balance is scaled by load.
    assert totals["head_kw"] == pytest.approx(
        totals["load_kw"]
        + totals["storage_kw"]
        - totals["pv_kw"]
        + totals["losses_kw"],
        abs=1e-4 * totals["load_kw"],
    )
    assert results.implausible_voltage_bases(bus_voltages).empty
