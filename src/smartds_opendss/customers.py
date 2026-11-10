"""Residential customers: one row per building, not per ``Load``.

SMART-DS models most residential buildings as a center-tap pair -- two 120 V legs,
``<stem>_1`` and ``<stem>_2``, on the two hot nodes of one secondary bus, sharing one
building profile. Downstream tasks that assigns something per customer (an EV, a heat
pump) needs the building, so this groups the legs back together. The pair rule is
:func:`smartds_opendss.profiles.parse_loads`'s: two loads form one building only when
both legs exist, never on the strength of the suffix alone.

A profile file is **not** a building: one residential profile is shared by up to 118
loads on ``SFO/P15U`` ``p15uhs0_1247``. The building is the pair's stem, or the load's
own name when it has no partner.

Not every residential building is a center-tap pair. ``p15uhs0_1247`` also has 43
three-phase 480 V residential loads (multi-unit buildings, 40--66 kW). They are listed
here, as one-load buildings with ``phases == 3``.
"""

from __future__ import annotations

import re

import pandas as pd

from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.profiles import _CENTER_TAP_LEG, _LOAD_DECLARATION, parse_loads

#: Columns of :func:`residential_customers`, in order.
COLUMNS = [
    "customer_id",  # the pair's stem, or the load's name when it stands alone
    "feeder",  # the feeder whose Loads.dss declares it
    "bus",  # lower-case bus name, without nodes
    "nodes",  # tuple of the phase nodes its loads occupy, e.g. (1, 2)
    "legs",  # number of Load elements that model it: 2 for a center-tap pair
    "phases",  # Phases= of each of those loads
    "kv",  # kV= of each of those loads
    "profile_id",  # profile stem, e.g. "res_13335"; shared by many buildings
    "loads",  # tuple of the Load names, in leg order
]

_BUS1 = re.compile(r"\bbus1=(\S+)", re.IGNORECASE)
_KV = re.compile(r"\bkv=(\S+)", re.IGNORECASE)
_PHASES = re.compile(r"\bphases=(\d+)", re.IGNORECASE)


def _declarations(path) -> dict[str, tuple[str, tuple[int, ...], int, float]]:
    """``name -> (bus, nodes, phases, kv)`` for every ``Load`` in a ``Loads.dss``."""
    found = {}
    for line in path.read_text().splitlines():
        match = _LOAD_DECLARATION.match(line)
        if match is None:
            continue
        name = match.group(1)
        tokens = {}
        for key, pattern in (("bus1", _BUS1), ("kV", _KV), ("Phases", _PHASES)):
            token = pattern.search(line)
            if token is None:
                raise ValueError(f"Load.{name} in {path} declares no {key}=")
            tokens[key] = token.group(1)
        bus, *nodes = tokens["bus1"].lower().split(".")
        found[name] = (
            bus,
            tuple(int(node) for node in nodes),
            int(tokens["Phases"]),
            float(tokens["kV"]),
        )
    return found


def _feeder_customers(feeder: FeederCase) -> list[dict]:
    path = feeder.loads_file
    refs = parse_loads(path)
    declared = _declarations(path)

    legs: dict[str, list[str]] = {}
    for name, ref in refs.items():
        if ref.load_class != "res":
            continue
        # parse_loads halves exactly the legs whose partner exists.
        paired = ref.multiplier == 0.5
        stem = _CENTER_TAP_LEG.match(name).group("stem") if paired else name
        legs.setdefault(stem, []).append(name)

    rows = []
    for customer_id, names in legs.items():
        names = sorted(names)
        buses = {declared[name][0] for name in names}
        if len(buses) != 1:
            raise ValueError(
                f"center-tap legs {names} in {path} sit on different buses "
                f"{sorted(buses)}; a building's legs must share one secondary bus"
            )
        nodes = tuple(node for name in names for node in declared[name][1])
        if len(set(nodes)) != len(nodes):
            raise ValueError(
                f"center-tap legs {names} in {path} share a node {nodes}; the two "
                f"legs of a building must be on different hot nodes"
            )
        _, _, phases, kv = declared[names[0]]
        rows.append(
            {
                "customer_id": customer_id,
                "feeder": feeder.feeder,
                "bus": buses.pop(),
                "nodes": nodes,
                "legs": len(names),
                "phases": phases,
                "kv": kv,
                "profile_id": refs[names[0]].profile_file.removesuffix(".parquet"),
                "loads": tuple(names),
            }
        )
    return rows


def residential_customers(case: FeederCase | SubstationCase) -> pd.DataFrame:
    """One row per residential building the case's circuit holds; see :data:`COLUMNS`.

    Commercial loads are excluded. A substation's customers are the union of its
    feeders', each feeder's ``Loads.dss`` grouped on its own. Rows are sorted by
    feeder, then ``customer_id``, which is unique.
    """
    feeders = (case,) if isinstance(case, FeederCase) else case.feeders()
    rows = [row for feeder in feeders for row in _feeder_customers(feeder)]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    duplicated = frame.customer_id.str.lower().duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            f"customer ids are declared by more than one feeder: "
            f"{sorted(frame.customer_id[duplicated])[:5]}"
        )
    return frame.sort_values(["feeder", "customer_id"], ignore_index=True)
