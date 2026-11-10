"""Loading a feeder into OpenDSS, applying setpoints, and stepping through time.

This module owns the engine and nothing else: it knows how to get a feeder loaded,
how to push one timestep's load and PV setpoints into it, and how to advance. It
deliberately knows nothing about results, so the extraction layer stays usable
unchanged when a native QSTS run replaces the Python-driven loop here.

Engine compatibility
--------------------
SMART-DS was written against a 2021-era OpenDSS and uses two property names the
current engine rejects outright, so no feeder loads verbatim. Rather than mutate the
dataset -- which is read-only shared source data -- the model is copied into a local
cache with the renames applied, and the cached copy is what gets redirected. See
:data:`PROPERTY_RENAMES`.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import opendssdirect as dss
import pandas as pd

from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.profiles import LoadSetpoints, PVSetpoints

#: Environment variable overriding where patched models are cached. Worth setting on
#: an HPC node, where the home directory is usually the wrong filesystem.
CACHE_ENV_VAR = "SMARTDS_OPENDSS_CACHE"
_DEFAULT_CACHE = Path.home() / ".cache" / "smartds-opendss"

#: Property renames applied to every ``.dss`` file on the way into the cache.
#:
#: ``kvarlimit`` -> ``kvarMax``
#:     PVSystem's reactive-power limit, renamed as part of the IEEE 1547-2018
#:     property alignment. The engine reports the old name as simply unknown, so it
#:     would otherwise be dropped -- and dropping it is not cosmetic: on the
#:     reference feeder it moves total P by 27% and Q by 56%.
#: ``VV_RefReactivePower`` -> ``RefReactivePower``
#:     InvControl's volt-var reference. The engine names this replacement itself:
#:     "VV_RefReactivePower was deprecated in 2020. Use RefReactivePower instead."
PROPERTY_RENAMES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bkvarlimit\s*=", re.IGNORECASE), "kvarMax="),
    (re.compile(r"\bVV_RefReactivePower\b", re.IGNORECASE), "RefReactivePower"),
)

#: Columns :func:`add_loads` requires.
ADD_LOADS_COLUMNS = ("name", "bus1", "phases", "kv")


def cache_root() -> Path:
    """Directory holding patched copies of feeder models."""
    return Path(os.environ.get(CACHE_ENV_VAR, _DEFAULT_CACHE))


def prepare_model(
    case: FeederCase | SubstationCase,
    *,
    loadshapes: bool = False,
    cache: Path | None = None,
) -> Path:
    """Copy a feeder's or substation's model into the cache with property renames applied.

    Returns the path of the cached ``Master.dss``. The copy is refreshed whenever a
    source file is newer than its cached counterpart, so editing the dataset does not
    leave a stale model behind.

    The copy is recursive because a substation's ``Master.dss`` redirects into its
    feeder subdirectories. A feeder model has no subdirectories of its own in the
    variant v1 solves, so for a feeder the copy is what it always was.
    """
    source = case.model_dir(loadshapes=loadshapes)
    if not source.is_dir():
        raise FileNotFoundError(f"model directory {source} does not exist")
    destination = (cache or cache_root()) / source.relative_to(case.smart_ds_root)

    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        target = destination / path.relative_to(source)
        if target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".dss":
            text = path.read_text()
            for pattern, replacement in PROPERTY_RENAMES:
                text = pattern.sub(replacement, text)
            target.write_text(text)
        else:
            shutil.copy2(path, target)

    master = destination / "Master.dss"
    if not master.exists():
        raise FileNotFoundError(f"no Master.dss in {source}")
    return master


def load_feeder(
    case: FeederCase | SubstationCase,
    *,
    loadshapes: bool = False,
    cache: Path | None = None,
) -> None:
    """Load a feeder or a whole substation into the engine, solved-ready but unsolved."""
    master = prepare_model(case, loadshapes=loadshapes, cache=cache)
    try:
        dss.Text.Command(f"Redirect {master}")
    except Exception as error:
        raise RuntimeError(
            f"OpenDSS rejected {master}. If this names an unknown or deprecated "
            f"property, it is an engine-compatibility gap that belongs in "
            f"PROPERTY_RENAMES rather than being worked around at the call site.\n"
            f"  {error}"
        ) from error
    dss.Text.Command("Set mode=snapshot")

    if dss.Meters.Count() == 0:
        raise RuntimeError(
            f"{master} defines no EnergyMeter, so Bus.Distance() is unpopulated "
            f"and distance-based analysis would silently read zero. Expected one at "
            f"the feeder head, or on the substation's bus work."
        )


def add_loads(loads: pd.DataFrame, **properties: object) -> None:
    """Add ``Load`` elements to the loaded circuit, at zero power.

    Call after :func:`load_feeder` and before the first solve; :func:`solve_timeseries`
    then needs a setpoint column for each new load, like any other (see
    :meth:`smartds_opendss.profiles.LoadSetpoints.combined`, which also carries the
    loads' ``load_class``). Adding loads mid-run is caught there.

    ``loads`` has one row per element with columns :data:`ADD_LOADS_COLUMNS`:
    ``bus1`` with its nodes (``"lv1.1.2"``), ``phases``, and ``kv`` as OpenDSS reads
    it for that connection. ``properties`` are appended to every declaration
    (``model=1``, ``Vminpu=0.8``, ...).

    Raises if a name already exists, which OpenDSS would treat as an edit to that
    element, or if a bus is not in the circuit, which it would silently create as
    an island.
    """
    missing = [column for column in ADD_LOADS_COLUMNS if column not in loads]
    if missing:
        raise KeyError(f"add_loads needs columns {missing}")
    names = loads["name"].str.lower()
    existing = {name.lower() for name in dss.Loads.AllNames()}
    clashes = sorted(set(names) & existing) + sorted(names[names.duplicated()])
    if clashes:
        raise ValueError(f"{len(clashes)} load name(s) already taken: {clashes[:5]}")
    buses = loads["bus1"].str.split(".").str[0].str.lower()
    unknown = sorted(set(buses) - set(dss.Circuit.AllBusNames()))
    if unknown:
        raise ValueError(
            f"{len(unknown)} bus(es) are not in the circuit, so OpenDSS would create "
            f"each as an island: {unknown[:5]}"
        )

    extra = " ".join(f"{key}={value}" for key, value in properties.items())
    for row in loads.itertuples(index=False):
        dss.Text.Command(
            f"New Load.{row.name} bus1={row.bus1} phases={row.phases} kV={row.kv} "
            f"kW=0 kvar=0 {extra}"
        )


# -- applying setpoints ----------------------------------------------------------


def _ordered_values(
    frame: pd.DataFrame, engine_names: list[str], kind: str
) -> np.ndarray:
    """Reorder a setpoint frame's columns to the engine's iteration order.

    Doing this once per run rather than per timestep is what keeps the loop free of
    per-element lookups. Element names are matched case-insensitively because OpenDSS
    does not promise to echo back the case used in the ``.dss`` file.
    """
    lookup = {column.lower(): column for column in frame.columns}
    missing = [name for name in engine_names if name.lower() not in lookup]
    if missing:
        raise KeyError(
            f"{len(missing)} {kind}(s) in the circuit have no setpoints, so they "
            f"would silently keep their static .dss values: {missing[:5]}"
        )
    extra = set(lookup) - {name.lower() for name in engine_names}
    if extra:
        raise KeyError(
            f"{len(extra)} {kind} setpoint(s) do not correspond to anything in the "
            f"circuit: {sorted(extra)[:5]}"
        )
    return frame[[lookup[name.lower()] for name in engine_names]].to_numpy()


def _apply_loads(kw: np.ndarray, kvar: np.ndarray) -> None:
    index = 0
    handle = dss.Loads.First()
    while handle > 0:
        dss.Loads.kW(kw[index])
        dss.Loads.kvar(kvar[index])
        index += 1
        handle = dss.Loads.Next()


def _apply_pv(irradiance: np.ndarray) -> None:
    index = 0
    handle = dss.PVsystems.First()
    while handle > 0:
        dss.PVsystems.Irradiance(irradiance[index])
        index += 1
        handle = dss.PVsystems.Next()


def _verify_unchanged(kind: str, expected: list[str], actual: list[str]) -> None:
    """Confirm the circuit's element list still matches the one setpoints were built against.

    Called once per timestep. The setpoint arrays are indexed positionally, so any
    reordering or membership change would hand every element another element's
    setpoint -- a plausible-looking wrong answer with no error anywhere. One
    ``AllNames()`` call costs ~0.8 ms against a ~4 ms solve; a silent 20% is a good
    trade for eliminating a failure mode that would otherwise be invisible.
    """
    if actual == expected:
        return
    changed = [
        f"position {i}: expected {e!r}, found {a!r}"
        for i, (e, a) in enumerate(zip(expected, actual))
        if e != a
    ]
    raise RuntimeError(
        f"the circuit's {kind} list changed mid-run "
        f"({len(expected)} -> {len(actual)} elements); positional setpoint "
        f"application is no longer valid.\n  " + "\n  ".join(changed[:3])
    )


def _check_iteration_order(
    kind: str,
    engine_names: list[str],
    first: Callable[[], int],
    next_: Callable[[], int],
    name: Callable[[], str],
) -> None:
    """Confirm First/Next walks the circuit in the order AllNames reports.

    The setpoint arrays are indexed positionally against that order, so if the two
    ever diverged, every element would receive another element's setpoint -- a wrong
    answer with no error. Checking once at setup costs a single pass; checking inside
    the loop would cost a call per element per timestep.
    """
    walked = []
    handle = first()
    while handle > 0:
        walked.append(name())
        handle = next_()
    if walked != engine_names:
        raise RuntimeError(
            f"{kind} iteration order does not match AllNames(); positional setpoint "
            f"application is unsafe on this engine build."
        )


def solve_timeseries(
    load_setpoints: LoadSetpoints, pv_setpoints: PVSetpoints | None = None
) -> Iterator[pd.Timestamp]:
    """Apply each timestep's setpoints, solve, and yield the timestamp.

    The circuit is left in its solved state at each yield, so the caller extracts
    whatever it needs before advancing. Nothing here reads a file: every value comes
    from arrays built before the first solve.
    """
    load_names = dss.Loads.AllNames()
    _check_iteration_order(
        "Load", load_names, dss.Loads.First, dss.Loads.Next, dss.Loads.Name
    )
    kw = _ordered_values(load_setpoints.kw, load_names, "Load")
    kvar = _ordered_values(load_setpoints.kvar, load_names, "Load")

    timestamps = load_setpoints.timestamps
    pv_names = dss.PVsystems.AllNames() if dss.PVsystems.Count() > 0 else []
    irradiance: np.ndarray | None = None
    if pv_names:
        if pv_setpoints is None or pv_setpoints.irradiance.empty:
            raise ValueError(
                f"the circuit has {len(pv_names)} PVSystem(s) but no irradiance "
                f"setpoints were supplied; they would hold a static value all run"
            )
        if not pv_setpoints.timestamps.equals(timestamps):
            raise ValueError(
                "load and PV setpoints cover different timestamps; they must share "
                "one clock (see profiles.PROFILE_INTERVAL)"
            )
        _check_iteration_order(
            "PVSystem",
            pv_names,
            dss.PVsystems.First,
            dss.PVsystems.Next,
            dss.PVsystems.Name,
        )
        irradiance = _ordered_values(pv_setpoints.irradiance, pv_names, "PVSystem")

    for step, timestamp in enumerate(timestamps):
        _verify_unchanged("Load", load_names, dss.Loads.AllNames())
        _apply_loads(kw[step], kvar[step])
        if irradiance is not None:
            _verify_unchanged("PVSystem", pv_names, dss.PVsystems.AllNames())
            _apply_pv(irradiance[step])
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(
                f"power flow did not converge at {timestamp} after "
                f"{dss.Solution.Iterations()} iterations and "
                f"{dss.Solution.ControlIterations()} control iterations"
            )
        yield timestamp


def solve_snapshot(
    case: FeederCase | SubstationCase,
    load_setpoints: LoadSetpoints,
    pv_setpoints: PVSetpoints | None = None,
) -> pd.Timestamp:
    """Load the feeder and solve the single timestamp the setpoints describe."""
    if len(load_setpoints.timestamps) != 1:
        raise ValueError(
            f"solve_snapshot expects exactly one timestamp, got "
            f"{len(load_setpoints.timestamps)}"
        )
    load_feeder(case)
    (timestamp,) = solve_timeseries(load_setpoints, pv_setpoints)
    return timestamp
