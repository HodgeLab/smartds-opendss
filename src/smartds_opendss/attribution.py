"""Which feeder serves each bus and element of a loaded circuit.

A substation circuit holds every feeder it serves, but the engine keeps no record of
which feeder an element belongs to. Each element and bus is labelled with the feeder
that **serves** it: the one whose head bus reaches it through enabled elements.

The dataset's own ownership -- which feeder's directory **declares** an element -- is
usually the same thing, but not always. SMART-DS draws many normally-open ties as an
open switch (``enabled=n``) followed by an *enabled* span, both declared by one
feeder; the span sits beyond that feeder's own open switch and is energized from the
neighbour at its far end. 132 such elements exist across 19 of the 20 SFO/P31U
substations. Every element whose serving feeder differs from its declaring one is
listed in :attr:`Attribution.ties`, so the declared ownership is not lost.

Rules, in order:

- The substation's own elements, and the buses only they reach, are ``substation``.
  A feeder's head bus -- where the substation's bus work meets the feeder -- belongs
  to the feeder, as it does in the feeder's own model.
- Everything a feeder head reaches through enabled feeder elements is that feeder's.
  Two heads reaching the same bus would mean two feeders joined by closed elements,
  with no single feeder serving it. That raises; it never occurs in SFO/P31U.
- What no head reaches is de-energized -- the far side of a tie to another
  substation. No feeder serves it, so it keeps the feeder that declares it.
- A disabled element carries no flow and serves nothing; it keeps its declaring
  feeder.

Every Line and Transformer in the circuit must be declared by the case's files, and
every declared one must be in the circuit, or :func:`attribute` raises: either way the
circuit is not the case's, and its labels would be silently wrong. An element a study
adds to the loaded circuit (a line regulator, say) is declared by the caller through
``added``, with the owner it would have had in the dataset; it is then labelled by the
same rules.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import opendssdirect as dss
import pandas as pd

from smartds_opendss.config import FeederCase, SubstationCase

#: Owner label for the substation's own elements: bank, regulator, bus work.
SUBSTATION = "substation"

_DECLARATION = re.compile(
    r"^\s*New\s+(?P<kind>Line|Transformer)\.(?P<name>\S+)", re.IGNORECASE
)
_FILES = ("Lines.dss", "Transformers.dss")


@dataclass(frozen=True)
class Attribution:
    """The serving feeder of every Line, Transformer and bus in the loaded circuit."""

    #: Feeder per ``(element_type, element)``, lower-case element names.
    elements: pd.Series
    #: Feeder per lower-case bus name.
    buses: pd.Series
    #: ``(element_type, element, declared_by, served_by)`` for every element whose
    #: serving feeder is not the one whose files declare it.
    ties: tuple[tuple[str, str, str, str], ...] = ()


def _declared(directory: Path) -> list[tuple[str, str]]:
    """``(element_type, name)`` for every Line and Transformer declared in a model dir."""
    found = []
    for name in _FILES:
        path = directory / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            match = _DECLARATION.match(line)
            if match:
                found.append((match.group("kind").title(), match.group("name").lower()))
    return found


def _declaring_owners(case: FeederCase | SubstationCase) -> dict[tuple[str, str], str]:
    if isinstance(case, FeederCase):
        sources = {case.feeder: case.model_dir()}
    else:
        sources = {SUBSTATION: case.model_dir()}
        sources.update({feeder.feeder: feeder.model_dir() for feeder in case.feeders()})

    owners: dict[tuple[str, str], str] = {}
    for owner, directory in sources.items():
        for key in _declared(directory):
            if key in owners:
                raise ValueError(
                    f"{key[0]}.{key[1]} is declared by both {owners[key]!r} and "
                    f"{owner!r}; the circuit holds one element for two declarations"
                )
            owners[key] = owner
    return owners


def _owners(case: FeederCase | SubstationCase) -> set[str]:
    if isinstance(case, FeederCase):
        return {case.feeder}
    return {SUBSTATION} | {feeder.feeder for feeder in case.feeders()}


def _source_bus() -> str:
    dss.Vsources.First()
    dss.Circuit.SetActiveElement(f"Vsource.{dss.Vsources.Name()}")
    return dss.CktElement.BusNames()[0].split(".")[0].lower()


def attribute(
    case: FeederCase | SubstationCase,
    added: Mapping[tuple[str, str], str] | None = None,
) -> Attribution:
    """Attribute every Line, Transformer and bus of the circuit currently loaded.

    Call after :func:`smartds_opendss.circuit.load_feeder` with the same case.
    ``added`` declares elements added to the circuit after loading, as
    ``(element_type, name) -> owner`` (a feeder of ``case``, or ``substation``); an
    added element the case's files already declare raises. A bus the added elements
    create exists in the engine only once its bus list is rebuilt (``MakeBusList``),
    so do that before calling.
    """
    declared = _declaring_owners(case)
    for (element_type, name), owner in (added or {}).items():
        key = (element_type, name.lower())
        if key in declared:
            raise ValueError(
                f"{element_type}.{name} is added, but {declared[key]!r} already "
                f"declares it"
            )
        if owner not in _owners(case):
            raise ValueError(
                f"{element_type}.{name} is added for {owner!r}, which is not "
                f"{SUBSTATION!r} or a feeder of this case"
            )
        declared[key] = owner

    in_circuit = {
        (element_type, name.lower())
        for element_type, names in (
            ("Line", dss.Lines.AllNames()),
            ("Transformer", dss.Transformers.AllNames()),
        )
        for name in names
    }
    undeclared = sorted(in_circuit - set(declared))
    absent = sorted(set(declared) - in_circuit)
    if undeclared or absent:
        raise RuntimeError(
            f"the declaring files and the loaded circuit disagree: "
            f"{len(undeclared)} element(s) in the circuit are declared nowhere "
            f"({undeclared[:3]}), {len(absent)} declared element(s) are not in the "
            f"circuit ({absent[:3]}). Was this case the one loaded?"
        )

    terminals: dict[tuple[str, str], list[str]] = {}
    enabled: dict[tuple[str, str], bool] = {}
    for key in sorted(in_circuit):
        dss.Circuit.SetActiveElement(f"{key[0]}.{key[1]}")
        terminals[key] = list(
            dict.fromkeys(
                bus.split(".")[0].lower() for bus in dss.CktElement.BusNames()
            )
        )
        enabled[key] = dss.CktElement.Enabled()

    # The network the feeders' own enabled elements form, without the substation's.
    feeder_graph = nx.Graph()
    substation_buses: set[str] = set()
    for key, buses in terminals.items():
        if not enabled[key]:
            continue
        if declared[key] == SUBSTATION:
            substation_buses.update(buses)
            continue
        feeder_graph.add_nodes_from(buses)
        feeder_graph.add_edges_from((buses[0], other) for other in buses[1:])

    heads = _feeder_heads(case, declared, terminals, enabled, substation_buses)

    served: dict[str, str] = {}
    for feeder, head in heads.items():
        for bus in nx.node_connected_component(feeder_graph, head):
            if bus in served:
                raise RuntimeError(
                    f"bus {bus} is reached through enabled elements from the heads of "
                    f"both {served[bus]!r} and {feeder!r}: two feeders are joined by "
                    f"closed elements, so no single feeder serves it"
                )
            served[bus] = feeder

    # Only the circuit's own buses. A bus touched by nothing but a disabled element --
    # the far end of an open tie -- is never created by the engine, and naming it here
    # would describe a bus that no result can contain.
    circuit_buses = set(dss.Circuit.AllBusNames())
    buses: dict[str, str] = {}
    for bus in dss.Circuit.AllBusNames():
        if bus in served:
            buses[bus] = served[bus]
        elif bus in substation_buses:
            buses[bus] = SUBSTATION
    # De-energized: no head reaches it. It keeps whoever declares the enabled elements
    # touching it, and only failing those, the disabled ones. A tie can be drawn with
    # an open switch at each end, declared by different feeders, around a dead span:
    # the span says whose it is, and each switch only marks where a feeder stops.
    declarers: dict[str, tuple[set[str], set[str]]] = {}
    for key, element_buses in terminals.items():
        for bus in element_buses:
            if bus in circuit_buses and bus not in buses:
                live, dead = declarers.setdefault(bus, (set(), set()))
                (live if enabled[key] else dead).add(declared[key])
    for bus, (live, dead) in declarers.items():
        owners = live or dead
        if len(owners) != 1:
            raise RuntimeError(
                f"de-energized bus {bus} is touched by "
                f"{'enabled' if live else 'disabled'} elements of {sorted(owners)}, "
                f"and no feeder serves it to decide between them"
            )
        buses[bus] = next(iter(owners))
    unowned = sorted(circuit_buses - set(buses))
    if unowned:
        raise RuntimeError(
            f"{len(unowned)} bus(es) touch no Line or Transformer and cannot be "
            f"attributed: {unowned[:5]}"
        )

    elements: dict[tuple[str, str], str] = {}
    ties: list[tuple[str, str, str, str]] = []
    for key, element_buses in terminals.items():
        if (
            declared[key] == SUBSTATION
            or not enabled[key]
            or element_buses[0] not in served
        ):
            elements[key] = declared[key]
            continue
        # An enabled feeder element lies within one component, so every bus it
        # touches has the same serving feeder; the first speaks for all.
        elements[key] = served[element_buses[0]]
        if elements[key] != declared[key]:
            ties.append((*key, declared[key], elements[key]))

    return Attribution(
        elements=pd.Series(elements, name="feeder").rename_axis(
            ["element_type", "element"]
        ),
        buses=pd.Series(buses, name="feeder").rename_axis("bus"),
        ties=tuple(sorted(ties)),
    )


def _feeder_heads(
    case: FeederCase | SubstationCase,
    declared: dict[tuple[str, str], str],
    terminals: dict[tuple[str, str], list[str]],
    enabled: dict[tuple[str, str], bool],
    substation_buses: set[str],
) -> dict[str, str]:
    """Each feeder's head bus.

    In a feeder model it carries the source. In a substation model it is where the
    substation's enabled bus work meets that feeder's own enabled elements, which
    must happen at exactly one bus.
    """
    if isinstance(case, FeederCase):
        return {case.feeder: _source_bus()}

    heads = {}
    for feeder in case.feeders():
        touching = {
            bus
            for key, buses in terminals.items()
            if declared[key] == feeder.feeder and enabled[key]
            for bus in buses
        }
        meeting = sorted(touching & substation_buses)
        if len(meeting) != 1:
            raise RuntimeError(
                f"{feeder.feeder} meets the substation's bus work at {len(meeting)} "
                f"bus(es) {meeting[:3]}, not exactly one, so its head is ambiguous"
            )
        heads[feeder.feeder] = meeting[0]
    return heads


def feeder_column(frame: pd.DataFrame, attribution: Attribution) -> pd.Series:
    """The serving feeder of every row of a results or violations frame.

    Bus-voltage rows are keyed by ``bus``; element-flow rows by ``element_type`` and
    ``element``; violation rows carry both kinds, with voltage rows as element type
    ``"Bus"``. A row with no attribution raises rather than reading as missing.
    """
    if "element_type" not in frame:
        labels = frame["bus"].astype(str).map(attribution.buses)
    else:
        element_type = frame["element_type"].astype(str)
        element = frame["element"].astype(str)
        is_bus = element_type == "Bus"
        by_element = pd.Series(list(zip(element_type, element)), index=frame.index).map(
            attribution.elements
        )
        labels = by_element.where(~is_bus, element.map(attribution.buses))
    missing = labels.isna()
    if missing.any():
        raise KeyError(
            f"{int(missing.sum())} row(s) have no attributed feeder, so the "
            f"attribution does not describe this frame's circuit"
        )
    return labels.rename("feeder")
