"""Threshold checks over extracted results.

Everything here is a pure function of the frames :mod:`smartds_opendss.results` produces.
Nothing imports ``opendssdirect``, so violation logic is testable on synthetic frames
with no engine and no dataset -- and the same functions apply unchanged to results
from a QSTS run.

Checks are per phase, never against a phase average. On an unbalanced secondary the
mean of ``[0.98, 1.01, 0.89]`` is a healthy-looking 0.96, and averaging would hide
exactly the single-phase undervoltage these limits exist to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smartds_opendss.config import AnalysisConfig
from smartds_opendss.results import GROUND_NODE

VIOLATION_COLUMNS = [
    "timestamp",
    "kind",
    "element_type",
    "element",
    "terminal",
    "phase",
    "value",
    "limit",
    "severity",
]

_EMPTY = pd.DataFrame(
    {
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "kind": pd.Series(dtype="object"),
        "element_type": pd.Series(dtype="object"),
        "element": pd.Series(dtype="object"),
        "terminal": pd.Series(dtype="Int64"),
        "phase": pd.Series(dtype="int8"),
        "value": pd.Series(dtype="float64"),
        "limit": pd.Series(dtype="float64"),
        "severity": pd.Series(dtype="object"),
    }
)


def voltage_violations(
    bus_voltages: pd.DataFrame, config: AnalysisConfig | None = None
) -> pd.DataFrame:
    """Per-phase bus voltages outside the configured band.

    Severity is always ``"normal"``: the configured band *is* the limit. To test
    against ANSI Range B, pass :meth:`AnalysisConfig.ansi_range_b` rather than looking
    for a second severity tier here.
    """
    config = config or AnalysisConfig()
    return _combine(
        [
            _voltage_rows(
                bus_voltages[bus_voltages.v_pu < config.v_min_pu],
                "undervoltage",
                config.v_min_pu,
            ),
            _voltage_rows(
                bus_voltages[bus_voltages.v_pu > config.v_max_pu],
                "overvoltage",
                config.v_max_pu,
            ),
        ]
    )


def loading_violations(
    element_flows: pd.DataFrame, config: AnalysisConfig | None = None
) -> pd.DataFrame:
    """Lines and transformers loaded beyond their normal or emergency rating.

    Ground conductors are excluded: node 0 is a neutral return, not a phase, and its
    current is not measured against a phase rating.

    A row is emitted per violating conductor slot. Transformer loading is a *terminal*
    quantity -- apparent power over the winding rating -- so a three-phase transformer
    terminal produces three identical rows. Group by ``(element, terminal)`` to count
    equipment rather than phases.

    Elements with no rating yield NaN loading and are never reported, rather than
    producing an infinite loading that would read as the worst violation on the feeder.
    """
    config = config or AnalysisConfig()
    phases = element_flows[element_flows.phase > GROUND_NODE]
    over_normal = phases.loading > config.normal_loading_limit
    over_emergency = phases.loading_emergency > config.emergency_loading_limit
    violating = phases[over_normal | over_emergency]
    if violating.empty:
        return _EMPTY.copy()

    emergency = (
        violating.loading_emergency > config.emergency_loading_limit
    ).to_numpy()
    return pd.DataFrame(
        {
            "timestamp": violating.timestamp.to_numpy(),
            "kind": "overload",
            "element_type": violating.element_type.astype(str).to_numpy(),
            "element": violating.element.astype(str).to_numpy(),
            "terminal": pd.array(violating.terminal.to_numpy(), dtype="Int64"),
            "phase": violating.phase.to_numpy(),
            "value": np.where(
                emergency, violating.loading_emergency, violating.loading
            ),
            "limit": np.where(
                emergency,
                config.emergency_loading_limit,
                config.normal_loading_limit,
            ),
            "severity": np.where(emergency, "emergency", "normal"),
        }
    )[VIOLATION_COLUMNS]


def find_violations(
    bus_voltages: pd.DataFrame,
    element_flows: pd.DataFrame,
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    """Every violation in one frame, worst first within each timestamp."""
    config = config or AnalysisConfig()
    combined = _combine(
        [
            voltage_violations(bus_voltages, config),
            loading_violations(element_flows, config),
        ]
    )
    if combined.empty:
        return combined
    excess = (combined.value / combined.limit - 1).abs()
    return (
        combined.assign(_excess=excess)
        .sort_values(["timestamp", "_excess"], ascending=[True, False])
        .drop(columns="_excess")
        .reset_index(drop=True)
    )


def _voltage_rows(frame: pd.DataFrame, kind: str, limit: float) -> pd.DataFrame:
    if frame.empty:
        return _EMPTY.copy()
    return pd.DataFrame(
        {
            "timestamp": frame.timestamp.to_numpy(),
            "kind": kind,
            "element_type": "Bus",
            # Bus names arrive as a categorical carrying every bus on the feeder;
            # violations are a handful of rows and should not drag that along.
            "element": frame.bus.astype(str).to_numpy(),
            "terminal": pd.array([pd.NA] * len(frame), dtype="Int64"),
            "phase": frame.phase.to_numpy(),
            "value": frame.v_pu.to_numpy(),
            "limit": limit,
            "severity": "normal",
        }
    )[VIOLATION_COLUMNS]


def _combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    populated = [part for part in parts if not part.empty]
    if not populated:
        return _EMPTY.copy()
    return pd.concat(populated, ignore_index=True)[VIOLATION_COLUMNS]
