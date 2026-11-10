"""The feeder as a graph, for network plots and connectivity checks.

The graph is built from the **loaded circuit** rather than by re-parsing the ``.dss``
files. OpenDSS has already resolved bus names, node specifications and coordinates;
re-reading the text would mean reimplementing that parser and inviting it to disagree.

Nodes are buses and carry their coordinates, voltage base and distance from the energy
meter. Edges are lines and transformers.
"""

from __future__ import annotations

import networkx as nx
import opendssdirect as dss


def build_graph(
    *, require_coordinates: bool = True, require_connected: bool = True
) -> nx.Graph:
    """Build the feeder graph from the currently loaded circuit.

    Disabled elements are excluded: they carry no flow, so including them would
    connect parts of the network that are not actually connected and mask a genuine
    islanding.

    An island left behind by a disabled element is a normal, correct model rather
    than a fault: SMART-DS ships every normally-open tie switch as ``enabled=n``, and
    whatever sits beyond one is genuinely de-energized. Those components are recorded
    in ``graph.graph["de_energized_islands"]`` and do not raise. An island with no
    disabled element to explain it still does. A bus in such an island may also lack
    coordinates -- the far end of a tie belongs to the neighbouring feeder -- and is
    recorded in ``graph.graph["buses_without_coordinates"]`` without raising.

    ``require_coordinates`` and ``require_connected`` fail loudly by default. Both
    conditions are legitimate in some models, so both can be waived -- but neither
    should pass unnoticed, since a missing coordinate silently drops a bus from a map
    and an unexpected island silently drops a whole branch.
    """
    graph = nx.Graph()
    missing_coordinates = []
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        defined = dss.Bus.Coorddefined()
        if not defined:
            missing_coordinates.append(bus)
        graph.add_node(
            bus,
            x=dss.Bus.X() if defined else None,
            y=dss.Bus.Y() if defined else None,
            has_coordinates=defined,
            kv_base=dss.Bus.kVBase(),
            distance_km=dss.Bus.Distance(),
        )

    self_loops = 0
    open_pairs: list[set[str]] = []
    for element_type, names in (
        ("Line", dss.Lines.AllNames()),
        ("Transformer", dss.Transformers.AllNames()),
    ):
        for name in names:
            dss.Circuit.SetActiveElement(f"{element_type}.{name}")
            buses = [bus.split(".")[0].lower() for bus in dss.CktElement.BusNames()]
            if not dss.CktElement.Enabled():
                open_pairs.append(set(buses))
                continue
            phases = dss.CktElement.NumPhases()
            # Connect terminal one to each *distinct* other bus. Two subtleties, both
            # of which show up on a center-tap transformer whose windings share one
            # secondary bus: pairing consecutive terminals instead would make a
            # self-loop, and connecting per terminal rather than per distinct bus
            # would record the same transformer on one edge twice, making all 172 of
            # them look like parallel elements.
            targets = dict.fromkeys(bus for bus in buses[1:] if bus != buses[0])
            self_loops += (
                len(buses) - 1 - len([bus for bus in buses[1:] if bus != buses[0]])
            )
            for other in targets:
                _add_element(graph, buses[0], other, element_type, name, phases)

    source = _source_bus()
    explained, unexplained = [], []
    for part in nx.connected_components(graph):
        if source in part:
            continue
        # A disabled element explains the island when it spans the cut: one end
        # inside, one end out. Anything else leaves the branch unreachable for a
        # reason the model does not state, which is what this check exists to catch.
        cut_by = any(pair & part and pair - part for pair in open_pairs)
        (explained if cut_by else unexplained).append(part)

    graph.graph["self_loops_skipped"] = self_loops
    graph.graph["buses_without_coordinates"] = missing_coordinates
    graph.graph["de_energized_islands"] = tuple(
        tuple(sorted(part)) for part in explained
    )

    # The far end of a tie is a bus of the neighbouring feeder, whose coordinates are
    # in that feeder's Buscoords.dss rather than this one's. Behind an open switch it
    # is off this feeder's map, so only an energized bus without coordinates raises.
    de_energized = set().union(*explained)
    unplaced = [bus for bus in missing_coordinates if bus not in de_energized]
    if require_coordinates and unplaced:
        raise RuntimeError(
            f"{len(unplaced)} of {graph.number_of_nodes()} buses have no "
            f"coordinates, so a network plot would silently omit them: "
            f"{unplaced[:5]}"
        )
    if require_connected and unexplained:
        sizes = sorted((len(part) for part in unexplained), reverse=True)
        raise RuntimeError(
            f"the feeder graph has {len(unexplained)} disconnected component(s) "
            f"(sizes {sizes[:5]}) with no path to {source} and no disabled element "
            f"to explain it; they carry no flow from the substation"
        )
    return graph


def de_energized_buses(graph: nx.Graph) -> set[str]:
    """Buses an open switch cuts off from the source, and so from any voltage.

    SMART-DS ships every normally-open tie as ``enabled=n``, and whatever sits beyond
    one solves to exactly 0 pu at every step. Comparing that against a service-voltage
    limit is a category error, not a finding: on p30udt7863 the two buses behind one
    open tie produced 576 undervoltage rows over a peak day -- every violation the run
    reported -- and pulled the profile plots' axes and the map's colour scale down to
    zero.
    """
    return {bus for island in graph.graph["de_energized_islands"] for bus in island}


def _source_bus() -> str:
    """The bus carrying the circuit's voltage source: the root of what is energized."""
    dss.Vsources.First()
    dss.Circuit.SetActiveElement(f"Vsource.{dss.Vsources.Name()}")
    return dss.CktElement.BusNames()[0].split(".")[0].lower()


def _add_element(
    graph: nx.Graph,
    source: str,
    target: str,
    element_type: str,
    name: str,
    phases: int,
) -> None:
    """Add or extend an edge, keeping every element that shares it.

    Parallel elements between the same pair of buses collapse onto one edge in a
    simple graph. Accumulating them in a list means none is silently dropped, and the
    edge still styles as a transformer if any of them is one.
    """
    if graph.has_edge(source, target):
        edge = graph.edges[source, target]
        edge["elements"].append((element_type, name))
        edge["phases"] = max(edge["phases"], phases)
        if element_type == "Transformer":
            edge["element_type"] = "Transformer"
        return
    graph.add_edge(
        source,
        target,
        elements=[(element_type, name)],
        element_type=element_type,
        phases=phases,
    )


def parallel_elements(graph: nx.Graph) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Edges carrying more than one element, which a simple graph draws only once."""
    return [
        (source, target, edge["elements"])
        for source, target, edge in graph.edges(data=True)
        if len(edge["elements"]) > 1
    ]
