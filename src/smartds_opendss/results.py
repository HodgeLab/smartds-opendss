"""Extracting per-phase results from a solved circuit.

Nothing here advances time or touches setpoints: every function reads whatever state
the engine currently holds. That is what lets the same extraction serve a
Python-driven sequence of power flows and, later, a native QSTS run.

Schema
------
Two long frames, never a wide matrix and never a phase average:

``bus voltages``    one row per ``(timestamp, bus, phase)``
``element flows``   one row per ``(timestamp, element, terminal, phase)``

Loading is rated differently by element type, because the two ratings are different
physical quantities. A line has one current rating at one voltage, so its loading is
``i_amps / norm_amps``. A transformer's rating is an apparent power spanning windings
at different voltages: its single ``CktElement.NormalAmps()`` is referred to winding
one, and dividing a 120 V secondary current by a 7.2 kV rating inflates loading by
the turns ratio -- on the reference feeder that reported 668 slots above 1.0 with a
maximum of 12.9, none of them real. Transformer loading is therefore terminal
apparent power over ``normhkVA`` / ``emerghkVA``, OpenDSS's own normal and emergency
ratings, from which it derives ``NormalAmps`` in the first place.

Phase identity comes from the circuit itself -- ``Circuit.AllNodeNames()`` for buses
and ``CktElement.NodeOrder()`` for elements -- never from an assumption that phases
run 1/2/3. On the reference feeder 1,434 of 1,875 lines are two-phase center-tap
secondary, so that assumption would be wrong more often than right.

Node ``0`` is ground, not a phase. Per-phase analysis should filter to
``phase > 0``; :mod:`smartds_opendss.violations` does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import opendssdirect as dss
import pandas as pd

#: Node number OpenDSS uses for the ground/neutral connection.
GROUND_NODE = 0

#: Per-unit band outside which a voltage is far more likely to indicate a wrong
#: voltage base than a real operating condition. A feeder at 0.5 pu is collapsed, not
#: merely violating, so nothing inside a credible study falls outside this.
PLAUSIBLE_PU_RANGE = (0.5, 1.5)

_BUS_COLUMNS = [
    "timestamp",
    "bus",
    "phase",
    "v_pu",
    "v_volts",
    "v_angle_deg",
    "kv_base",
    "distance_km",
]
_FLOW_COLUMNS = [
    "timestamp",
    "element_type",
    "element",
    "terminal",
    "phase",
    "bus",
    "p_kw",
    "q_kvar",
    "s_kva",
    "i_amps",
    "i_angle_deg",
    "norm_amps",
    "emerg_amps",
    "rating_kva",
    "emerg_kva",
    "loading",
    "loading_emergency",
]


@dataclass(frozen=True)
class Topology:
    """Everything about a loaded circuit that does not change between timesteps.

    Captured once so that a timestep costs only the calls that actually return new
    numbers. Bus bases, distances, node orders and element ratings are all static;
    re-reading them per step would multiply the extraction cost several-fold for no
    new information.
    """

    #: One row per node, in ``Circuit.AllNodeNames()`` order.
    nodes: pd.DataFrame
    #: One row per element conductor slot, in the order ``CktElement.Powers()``
    #: reports them, concatenated across elements.
    slots: pd.DataFrame
    #: ``(element_type, element)`` in slot order -- the traversal a timestep walks.
    elements: tuple[tuple[str, str], ...]
    #: ``(element_type, element)`` for every element left out because it is disabled.
    disabled: tuple[tuple[str, str], ...] = ()


def _split_node_name(name: str) -> tuple[str, int]:
    """``"bus.2"`` -> ``("bus", 2)``. Bus names may themselves contain dots."""
    bus, _, node = name.rpartition(".")
    return bus, int(node)


def capture_topology(*, require_voltage_bases: bool = True) -> Topology:
    """Read the static structure of the currently loaded circuit.

    Call once after :func:`smartds_opendss.circuit.load_feeder`, before stepping.

    ``require_voltage_bases`` catches a model that never ran ``Calcvoltagebases``,
    leaving every base at zero.

    Note this is only half the guard. A base can also be *wrong* rather than absent:
    if a bus's nominal voltage is missing from ``Set Voltagebases``,
    ``Calcvoltagebases`` silently assigns the nearest declared base instead -- a 277 V
    bus given a 7.2 kV base reads 0.0385 pu, which is plausible-looking and wrong.
    That case is only visible after a solve; see :func:`implausible_voltage_bases`.
    """
    node_names = dss.Circuit.AllNodeNames()
    buses, phases = zip(*(_split_node_name(name) for name in node_names))

    kv_base_by_bus = {}
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        kv_base_by_bus[bus] = dss.Bus.kVBase()

    nodes = pd.DataFrame(
        {
            "node": node_names,
            "bus": pd.Categorical(buses),
            "phase": np.asarray(phases, dtype=np.int8),
            "kv_base": [kv_base_by_bus[bus] for bus in buses],
            "distance_km": dss.Circuit.AllNodeDistances(),
        }
    )

    if require_voltage_bases:
        zero = sorted({bus for bus, kv in kv_base_by_bus.items() if kv == 0})
        if zero:
            raise RuntimeError(
                f"{len(zero)} bus(es) have kVBase == 0, so their per-unit voltages "
                f"are meaningless. Master.dss most likely never ran "
                f"'Calcvoltagebases': {zero[:5]}"
            )

    slots, elements, disabled = _capture_slots()
    return Topology(nodes=nodes, slots=slots, elements=elements, disabled=disabled)


def _capture_slots() -> (
    tuple[pd.DataFrame, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]
):
    """One row per conductor slot of every enabled Line and Transformer.

    Slots are in ``Powers()`` order, which is the order a timestep reads them back in.

    Disabled elements are excluded, and returned separately so the exclusion is
    inspectable rather than silent. SMART-DS ships every normally-open tie switch as
    ``enabled=n`` -- 51 of 67 P30U feeders and 59 of 73 P31U feeders have at least one
    -- and OpenDSS never allocates a NodeRef for an element that is out of the
    circuit, so ``NodeOrder()`` raises "Nodes are not initialized" (#15013) on it. The
    message points at the solution; the cause is the element. They also carry no flow,
    so including them would only add zero-loading rows for equipment that is open.
    """
    frames = []
    elements: list[tuple[str, str]] = []
    disabled: list[tuple[str, str]] = []
    group = 0
    for element_type, names in (
        ("Line", dss.Lines.AllNames()),
        ("Transformer", dss.Transformers.AllNames()),
    ):
        is_transformer = element_type == "Transformer"
        for name in names:
            dss.Circuit.SetActiveElement(f"{element_type}.{name}")
            if not dss.CktElement.Enabled():
                disabled.append((element_type, name))
                continue
            elements.append((element_type, name))
            conductors = dss.CktElement.NumConductors()
            node_order = dss.CktElement.NodeOrder()
            bus_names = dss.CktElement.BusNames()
            terminals = [slot // conductors for slot in range(len(node_order))]
            rating, emergency = (
                _transformer_ratings(name) if is_transformer else (np.nan, np.nan)
            )
            frames.append(
                pd.DataFrame(
                    {
                        "element_type": element_type,
                        "element": name,
                        "terminal": [index + 1 for index in terminals],
                        "group": [group + index for index in terminals],
                        "phase": np.asarray(node_order, dtype=np.int8),
                        "bus": [bus_names[index].split(".")[0] for index in terminals],
                        "is_transformer": is_transformer,
                        # A transformer's single current rating is referred to winding
                        # one, so it is meaningless on the other windings and is not
                        # reported rather than inviting its misuse.
                        "norm_amps": (
                            np.nan if is_transformer else dss.CktElement.NormalAmps()
                        ),
                        "emerg_amps": (
                            np.nan if is_transformer else dss.CktElement.EmergAmps()
                        ),
                        "rating_kva": rating,
                        "emerg_kva": emergency,
                    }
                )
            )
            group += terminals[-1] + 1
    slots = pd.concat(frames, ignore_index=True)
    for column in ("element_type", "element", "bus"):
        slots[column] = slots[column].astype("category")
    return slots, tuple(elements), tuple(disabled)


def _transformer_ratings(name: str) -> tuple[float, float]:
    """A transformer's normal and emergency apparent-power ratings, in kVA."""
    ratings = []
    for prop in ("normhkVA", "emerghkVA"):
        dss.Text.Command(f"? Transformer.{name}.{prop}")
        ratings.append(float(dss.Text.Result()))
    return ratings[0], ratings[1]


def implausible_voltage_bases(
    bus_voltages: pd.DataFrame, *, band: tuple[float, float] = PLAUSIBLE_PU_RANGE
) -> pd.DataFrame:
    """Buses whose per-unit voltage suggests a wrong voltage base.

    A mismatched base is the failure this exists to catch, and it cannot be seen
    before a solve: ``Calcvoltagebases`` assigns the *nearest* declared base to a bus
    whose nominal is missing from ``Set Voltagebases``, so the model loads clean and
    the per-unit voltage is quietly off by the ratio of the two bases.

    Returns one row per offending bus, worst first. An empty frame means every base
    is at least self-consistent with the solved voltages.
    """
    low, high = band
    outside = bus_voltages[(bus_voltages.v_pu < low) | (bus_voltages.v_pu > high)]
    if outside.empty:
        return outside.head(0)
    summary = (
        outside.groupby("bus", observed=True)
        .agg(
            v_pu_min=("v_pu", "min"),
            v_pu_max=("v_pu", "max"),
            kv_base=("kv_base", "first"),
            nodes=("phase", "size"),
        )
        .reset_index()
    )
    deviation = (
        (summary.v_pu_min - 1.0).abs().combine((summary.v_pu_max - 1.0).abs(), max)
    )
    return summary.assign(deviation=deviation).sort_values(
        "deviation", ascending=False, ignore_index=True
    )


def engine_totals() -> dict[str, float]:
    """Circuit-head power, its components, and real losses, as the circuit stands.

    ``Total peak time circuit power`` in Summary_data.csv is the power delivered at the
    circuit's source -- load, plus losses, less generation -- not net customer power.
    Established across all 15 SFO/P31U scenarios: on the eight with no or low PV the
    head reading matches NREL to within 0.1%, while reading it as ``load - PV`` is
    1.9-3.4% out on those same scenarios.
    """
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
    # SMART-DS never dispatches storage -- every unit is State=IDLING with no
    # loadshape and no controller -- but idling still draws power at the head.
    storage = 0.0
    handle = dss.Storages.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"Storage.{dss.Storages.Name()}")
        storage += sum(dss.CktElement.Powers()[0::2])
        handle = dss.Storages.Next()
    return {
        "head_kw": -dss.Circuit.TotalPower()[0],
        "load_kw": demand,
        "pv_kw": generation,
        "storage_kw": storage,
        "losses_kw": dss.Circuit.Losses()[0] / 1000,
    }


def extract_taps(timestamp: pd.Timestamp) -> pd.DataFrame:
    """Each enabled ``RegControl``'s tap number, in steps from neutral, as solved."""
    rows = []
    handle = dss.RegControls.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"RegControl.{dss.RegControls.Name()}")
        if dss.CktElement.Enabled():
            rows.append(
                (timestamp, dss.RegControls.Name().lower(), dss.RegControls.TapNumber())
            )
        handle = dss.RegControls.Next()
    return pd.DataFrame(rows, columns=["timestamp", "regcontrol", "tap"])


def load_kw_by_class(load_class: pd.Series) -> pd.Series:
    """Real power the solved circuit's loads draw, summed per ``load_class``.

    ``load_class`` maps load name to class, as :class:`~smartds_opendss.profiles.
    LoadSetpoints` carries it. It splits :func:`engine_totals`' ``load_kw``, so a
    study's own load (``"ev"``) is separable from the dataset's. Every load in the
    circuit must have a class.
    """
    classes = {name.lower(): label for name, label in load_class.items()}
    totals: dict[str, float] = {}
    handle = dss.Loads.First()
    while handle > 0:
        name = dss.Loads.Name()
        if name.lower() not in classes:
            raise KeyError(f"Load.{name} has no load_class")
        dss.Circuit.SetActiveElement(f"Load.{name}")
        label = classes[name.lower()]
        totals[label] = totals.get(label, 0.0) + sum(dss.CktElement.Powers()[0::2])
        handle = dss.Loads.Next()
    return pd.Series(totals, name="kw").rename_axis("load_class")


def extract_bus_voltages(topology: Topology, timestamp: pd.Timestamp) -> pd.DataFrame:
    """Per-phase bus voltages from the solved circuit, one row per node."""
    volts = np.asarray(dss.Circuit.AllBusVolts(), dtype=float)
    real, imaginary = volts[0::2], volts[1::2]
    frame = topology.nodes.assign(
        timestamp=timestamp,
        v_pu=dss.Circuit.AllBusMagPu(),
        v_volts=np.hypot(real, imaginary),
        v_angle_deg=np.degrees(np.arctan2(imaginary, real)),
    )
    return frame[_BUS_COLUMNS]


def extract_element_flows(topology: Topology, timestamp: pd.Timestamp) -> pd.DataFrame:
    """Per-phase, per-terminal power and current for every Line and Transformer.

    Sign convention is OpenDSS's own: power is positive flowing *into* the element at
    that terminal.
    """
    live = dss.Lines.Count() + dss.Transformers.Count()
    described = len(topology.elements) + len(topology.disabled)
    if live != described:
        raise RuntimeError(
            f"the circuit holds {live} lines and transformers but the captured "
            f"topology describes {described}; it no longer matches and "
            f"must be re-captured"
        )
    powers = np.empty(len(topology.slots) * 2)
    currents = np.empty(len(topology.slots) * 2)
    offset = 0
    for element_type, element in topology.elements:
        dss.Circuit.SetActiveElement(f"{element_type}.{element}")
        element_powers = dss.CktElement.Powers()
        end = offset + len(element_powers)
        powers[offset:end] = element_powers
        currents[offset:end] = dss.CktElement.CurrentsMagAng()
        offset = end
    if offset != len(powers):
        raise RuntimeError(
            f"element data covered {offset // 2} of {len(topology.slots)} conductor "
            f"slots; the circuit no longer matches the captured topology"
        )

    p_kw, q_kvar = powers[0::2], powers[1::2]
    i_amps = currents[0::2]

    # Apparent power is a property of a whole terminal, not of one conductor, so it is
    # summed across each terminal's conductors and then broadcast back over them.
    group = topology.slots["group"].to_numpy()
    n_groups = int(group.max()) + 1
    s_kva = np.hypot(
        np.bincount(group, weights=p_kw, minlength=n_groups),
        np.bincount(group, weights=q_kvar, minlength=n_groups),
    )[group]

    frame = topology.slots.assign(
        timestamp=timestamp,
        p_kw=p_kw,
        q_kvar=q_kvar,
        s_kva=s_kva,
        i_amps=i_amps,
        i_angle_deg=currents[1::2],
    )
    is_transformer = topology.slots["is_transformer"].to_numpy()
    frame["loading"] = np.where(
        is_transformer,
        s_kva / _positive(frame["rating_kva"]),
        i_amps / _positive(frame["norm_amps"]),
    )
    frame["loading_emergency"] = np.where(
        is_transformer,
        s_kva / _positive(frame["emerg_kva"]),
        i_amps / _positive(frame["emerg_amps"]),
    )
    return frame[_FLOW_COLUMNS]


def _positive(values: pd.Series) -> np.ndarray:
    """Ratings as a divisor, with non-positive ones becoming NaN rather than inf.

    An unrated element should read as unknown loading, not as an infinite one that a
    violation check would happily report.
    """
    array = values.to_numpy(dtype=float)
    return np.where(array > 0, array, np.nan)
