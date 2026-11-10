"""Resolving loads and PV systems to their timeseries profiles, and loading them.

SMART-DS ships the OpenDSS model with profiles stripped out; each ``Load`` and
``PVSystem`` declaration carries only a ``!yearly=`` comment naming the profile that
belongs to it. This module turns those comments into concrete files, then loads each
distinct file exactly once over a requested time window.

Timestamp convention
--------------------
Three clocks meet here and two of them disagree:

- ``load_data/*.parquet`` labels an interval by its **end** (first row ``00:15``,
  last ``2019-01-01 00:00``).
- ``solar_data/*_full.csv`` labels an interval by its **start** (first row ``00:00``,
  last ``2018-12-31 23:45``).
- ``Summary_data.csv`` reports its peak with a 1-indexed day-of-year and an
  interval-**start** hour and minute.

This module normalises everything to **interval-beginning**, shifting the load index
back by one interval on read. After that, one timestamp addresses the same physical
interval in load, solar, and summary data alike. Verified against SFO/P31U: the sum
of load kW at the resulting peak timestamp reproduces the summary's customer power
exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from smartds_opendss.config import FeederCase, SubstationCase

#: Resolution of every SMART-DS profile, load and solar alike.
PROFILE_INTERVAL = pd.Timedelta(minutes=15)

_KW_COLUMN = "total_site_electricity_kw"
_KVAR_COLUMN = "total_site_electricity_kvar"
_IRRADIANCE_COLUMN = "PoA Irradiance (W/m^2)"
_SOLAR_TIME_COLUMNS = ["Year", "Month", "Day", "Hour", "Minute"]

# Commercial profiles store Time as a string with a fourth, always-zero field
# appended to the clock time ("2018-01-01 00:15:00:00"), which neither pandas' format
# inference nor dateutil can parse. Residential profiles use a proper datetime64.
_STRING_TIME_FORMAT = "%Y-%m-%d %H:%M:%S:%f"

_LOAD_DECLARATION = re.compile(r"^\s*New\s+Load\.(\S+)", re.IGNORECASE)
_PV_DECLARATION = re.compile(r"^\s*New\s+PVSystem\.(\S+)", re.IGNORECASE)
_YEARLY_COMMENT = re.compile(r"!yearly=(\S+)")
# A load profile token looks like ``res_kw_483_pu`` and names ``res_483.parquet``.
# Matching strictly means an unrecognised token raises instead of resolving to a
# plausible-looking filename that does not exist.
_LOAD_PROFILE_TOKEN = re.compile(r"^(?P<load_class>res|com)_kw_(?P<building>\d+)_pu$")
_CENTER_TAP_LEG = re.compile(r"^(?P<stem>.+)_(?P<leg>[12])$")


@dataclass(frozen=True)
class LoadProfileRef:
    """What a single ``Load`` object draws its kW and kvar from."""

    profile_file: str
    #: 0.5 for one leg of a center-tap pair, 1.0 otherwise. See :func:`parse_loads`.
    multiplier: float
    #: ``"res"`` or ``"com"``, taken from the profile prefix rather than the load name.
    load_class: str


@dataclass(frozen=True)
class LoadSetpoints:
    """Per-load kW and kvar over a time window.

    Both frames are indexed by timestamp with one column per load name, already
    multiplied, so applying a timestep is a single row lookup rather than any
    per-load arithmetic.
    """

    kw: pd.DataFrame
    kvar: pd.DataFrame
    #: Load class per load name, for reconciling the residential/commercial split.
    load_class: pd.Series

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self.kw.index

    def combined(self, other: LoadSetpoints) -> LoadSetpoints:
        """These setpoints and ``other``'s, for a circuit holding both sets of loads.

        How a study's own loads (see :func:`smartds_opendss.circuit.add_loads`) join
        the dataset's, with their own ``load_class``. Both must cover the same
        timestamps and share no load name.
        """
        if not other.timestamps.equals(self.timestamps):
            raise ValueError("the two setpoint sets cover different timestamps")
        shared = sorted(
            {name.lower() for name in self.kw.columns}
            & {name.lower() for name in other.kw.columns}
        )
        if shared:
            raise ValueError(
                f"{len(shared)} load(s) have setpoints in both sets: {shared[:5]}"
            )
        return LoadSetpoints(
            kw=pd.concat([self.kw, other.kw], axis=1),
            kvar=pd.concat([self.kvar, other.kvar], axis=1),
            load_class=pd.concat([self.load_class, other.load_class]),
        )


@dataclass(frozen=True)
class PVSetpoints:
    """Per-PVSystem irradiance in kW/m^2, indexed by timestamp."""

    irradiance: pd.DataFrame

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self.irradiance.index


# -- parsing --------------------------------------------------------------------


def _yearly_token(line: str, element: str, path: Path) -> str:
    match = _YEARLY_COMMENT.search(line)
    if match is None:
        raise ValueError(
            f"{element} in {path} has no !yearly= profile comment; cannot resolve a "
            f"timeseries for it.\n  {line.strip()}"
        )
    return match.group(1)


def parse_loads(path: Path) -> dict[str, LoadProfileRef]:
    """Map every ``Load`` in ``Loads.dss`` to its profile, multiplier, and class.

    Center-tap customers appear as two 120 V single-phase loads, ``<stem>_1`` and
    ``<stem>_2``, that between them represent one building -- while the parquet file
    holds that building's *whole* demand. Each leg therefore takes half.

    A load is treated as center-tap only when its partner leg actually exists. The
    suffix alone is not sufficient evidence: on a feeder with commercial loads that
    happen to end in ``_1``, halving on the strength of the name would quietly halve
    a real load. Requiring the partner costs nothing (SFO/P31U has 167,360 legs and
    zero orphans) and removes the failure mode.
    """
    declared: dict[str, str] = {}
    for line in path.read_text().splitlines():
        match = _LOAD_DECLARATION.match(line)
        if match is None:
            continue
        name = match.group(1)
        declared[name] = _yearly_token(line, f"Load.{name}", path)

    refs: dict[str, LoadProfileRef] = {}
    for name, token in declared.items():
        token_match = _LOAD_PROFILE_TOKEN.match(token)
        if token_match is None:
            raise ValueError(
                f"Load.{name} in {path} has profile token {token!r}, which does not "
                f"match the expected '<res|com>_kw_<building>_pu' form."
            )
        load_class = token_match.group("load_class")
        profile_file = f"{load_class}_{token_match.group('building')}.parquet"

        multiplier = 1.0
        leg = _CENTER_TAP_LEG.match(name)
        if leg is not None:
            partner = f"{leg.group('stem')}_{'2' if leg.group('leg') == '1' else '1'}"
            if partner in declared:
                if declared[partner] != token:
                    raise ValueError(
                        f"Center-tap legs Load.{name} and Load.{partner} in {path} "
                        f"reference different profiles ({token!r} vs "
                        f"{declared[partner]!r}); they must share one building."
                    )
                multiplier = 0.5

        refs[name] = LoadProfileRef(profile_file, multiplier, load_class)
    return refs


def parse_pvsystems(path: Path) -> dict[str, str]:
    """Map every ``PVSystem`` to its irradiance CSV filename.

    A scenario with no PV ships no ``PVSystems.dss`` at all -- ``base_timeseries`` and
    the ``solar_none_*`` scenarios -- so a missing file means no systems rather than an
    error. That cannot hide a real problem: :func:`smartds_opendss.circuit.solve_timeseries`
    raises if the loaded circuit contains PVSystems no setpoints were supplied for, so a
    file that is missing when it should not be still fails loudly, one step later.
    """
    if not path.exists():
        return {}
    refs: dict[str, str] = {}
    for line in path.read_text().splitlines():
        match = _PV_DECLARATION.match(line)
        if match is None:
            continue
        name = match.group(1)
        refs[name] = f"{_yearly_token(line, f'PVSystem.{name}', path)}_full.csv"
    return refs


def load_refs(case: FeederCase | SubstationCase) -> dict[str, LoadProfileRef]:
    """Every ``Load`` the case's circuit holds, mapped to its profile.

    A substation's loads are the union of its feeders'. Each feeder's ``Loads.dss`` is
    parsed on its own, which keeps center-tap partner detection within the file where
    both legs are declared.
    """
    if isinstance(case, FeederCase):
        return parse_loads(case.loads_file)
    return _union(
        {feeder.feeder: parse_loads(feeder.loads_file) for feeder in case.feeders()},
        "Load",
    )


def pv_refs(case: FeederCase | SubstationCase) -> dict[str, str]:
    """Every ``PVSystem`` the case's circuit holds, mapped to its irradiance file."""
    if isinstance(case, FeederCase):
        return parse_pvsystems(case.pvsystems_file)
    return _union(
        {
            feeder.feeder: parse_pvsystems(feeder.pvsystems_file)
            for feeder in case.feeders()
        },
        "PVSystem",
    )


def _union(by_feeder: dict[str, dict], kind: str) -> dict:
    """Merge per-feeder refs, raising if any name is declared by two feeders.

    OpenDSS would quietly redefine a duplicated element, leaving one circuit element
    for two declarations -- and merging the dicts would quietly keep whichever came
    last, handing it the other's profile. Neither happens on SFO/P31U, so this guards
    a case the data does not currently exercise.
    """
    merged: dict = {}
    owner: dict[str, str] = {}
    for feeder, refs in by_feeder.items():
        clashes = sorted(name for name in refs if name.lower() in owner)
        if clashes:
            raise ValueError(
                f"{len(clashes)} {kind}(s) are declared by both {feeder!r} and "
                f"{owner[clashes[0].lower()]!r}, so the substation circuit cannot hold "
                f"both: {clashes[:5]}"
            )
        merged.update(refs)
        owner.update({name.lower(): feeder for name in refs})
    return merged


# -- summary and the peak timestamp ---------------------------------------------


def read_summary(path: Path) -> pd.Series:
    """Read NREL's single-row ``Summary_data.csv`` as a Series."""
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError(f"expected exactly one row in {path}, found {len(frame)}")
    return frame.iloc[0]


def peak_timestamp(summary: pd.Series, year: int) -> pd.Timestamp:
    """The interval-beginning timestamp of the peak the summary reports.

    The day-of-year is 1-indexed (day 190 of 2018 is July 9), and the hour and minute
    label the start of the interval. Both were established empirically: this is the
    only convention under which the summed load kW reproduces the summary's
    ``Total peak time real customer power (kW)`` exactly.

    Note this is the peak *NREL reports*, which need not be the maximum of the
    feeder's own customer load -- on SFO/P31U the annual maximum falls on a different
    day. "Peak" here always means the reported one.
    """
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(
        days=int(summary["Peak load day of year"]) - 1,
        hours=int(summary["Peak load hour of day"]),
        minutes=int(summary["Peak load minute of hour"]),
    )


# -- windowed profile loading ----------------------------------------------------


def _check_window(
    index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, path: Path
) -> None:
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if start < index[0] or end > index[-1]:
        raise ValueError(
            f"requested window {start} .. {end} falls outside {path.name}, which "
            f"covers {index[0]} .. {index[-1]}"
        )


def _parse_time_column(values: pd.Series, path: Path) -> pd.Series:
    """Coerce a profile's ``Time`` column to datetimes.

    The dataset is not internally consistent about this: residential profiles carry a
    real ``datetime64``, while commercial ones carry a string with an extra trailing
    field. Both grids are identical once parsed, so the difference is normalised here
    rather than left for every caller to trip over.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    try:
        return pd.to_datetime(values, format=_STRING_TIME_FORMAT)
    except ValueError as error:
        raise ValueError(
            f"could not parse the Time column of {path}: expected datetimes or "
            f"strings of the form {_STRING_TIME_FORMAT!r}, got {values.iloc[0]!r}"
        ) from error


def _read_load_profile(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Read one building's kW/kvar over the window, on the interval-beginning clock."""
    if not path.exists():
        raise FileNotFoundError(f"load profile {path} does not exist")
    frame = pd.read_parquet(path, columns=["Time", _KW_COLUMN, _KVAR_COLUMN])
    frame["Time"] = _parse_time_column(frame["Time"], path)
    frame = frame.set_index("Time", verify_integrity=True).sort_index()
    # The parquet labels each interval by its end; every other clock in this project
    # labels it by its start.
    frame.index = frame.index - PROFILE_INTERVAL
    _check_window(frame.index, start, end, path)
    return frame.loc[start:end]


def _read_solar_profile(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    """Read one irradiance profile over the window, converted to kW/m^2."""
    if not path.exists():
        raise FileNotFoundError(f"solar profile {path} does not exist")
    frame = pd.read_csv(path, usecols=[*_SOLAR_TIME_COLUMNS, _IRRADIANCE_COLUMN])
    frame = frame.set_index(
        pd.to_datetime(frame[_SOLAR_TIME_COLUMNS]), verify_integrity=True
    ).sort_index()
    _check_window(frame.index, start, end, path)
    # Already interval-beginning; only the unit needs changing.
    return frame.loc[start:end, _IRRADIANCE_COLUMN] / 1000.0


def build_load_setpoints(
    case: FeederCase | SubstationCase,
    refs: dict[str, LoadProfileRef],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> LoadSetpoints:
    """Load every distinct building profile once and expand it across its loads.

    Many loads share a building -- SFO/P31U's reference feeder has 1,988 loads drawn
    from 335 profiles -- so reading per load would open each file six times over.
    Reading per distinct file and then expanding is what keeps a timestep loop free
    of file I/O entirely.
    """
    by_file = {
        name: _read_load_profile(case.load_data_dir / name, start, end)
        for name in sorted({ref.profile_file for ref in refs.values()})
    }
    kw = pd.DataFrame(
        {
            name: by_file[ref.profile_file][_KW_COLUMN] * ref.multiplier
            for name, ref in refs.items()
        }
    )
    kvar = pd.DataFrame(
        {
            name: by_file[ref.profile_file][_KVAR_COLUMN] * ref.multiplier
            for name, ref in refs.items()
        }
    )
    load_class = pd.Series(
        {name: ref.load_class for name, ref in refs.items()}, name="load_class"
    )
    return LoadSetpoints(kw=kw, kvar=kvar, load_class=load_class)


def build_pv_setpoints(
    case: FeederCase | SubstationCase,
    refs: dict[str, str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> PVSetpoints:
    """Load every distinct irradiance profile once and expand it across its systems.

    Returns an empty frame when the feeder carries no PV, which is a legitimate
    configuration rather than an error.
    """
    if not refs:
        return PVSetpoints(irradiance=pd.DataFrame())
    by_file = {
        name: _read_solar_profile(case.solar_data_dir / name, start, end)
        for name in sorted(set(refs.values()))
    }
    return PVSetpoints(
        irradiance=pd.DataFrame({name: by_file[file] for name, file in refs.items()})
    )
