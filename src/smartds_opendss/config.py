"""Configuration objects for a SMART-DS feeder or substation analysis.

Three dataclasses live here:

``FeederCase``
    Identifies one feeder within the SMART-DS directory tree and derives every path
    the rest of the library needs. Nothing outside this module should join path
    components by hand.

``SubstationCase``
    The same, one level up: a substation and every feeder it serves, solved as one
    circuit.

``AnalysisConfig``
    Holds the numeric thresholds that decide what counts as a violation. These are
    study parameters, not constants, so they are configurable rather than inline
    literals at the point of comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# The two OpenDSS model variants SMART-DS ships for every scenario. The
# ``opendss`` variant has yearly loadshapes attached to loads and PV systems and is
# what a native OpenDSS QSTS run consumes. The ``opendss_no_loadshapes`` variant has
# the profiles stripped and only the ``!yearly=`` comment left behind, which is what
# a Python-driven sequence of power flows wants: setpoints come from us, not the engine.
_MODEL_WITH_LOADSHAPES = "opendss"
_MODEL_NO_LOADSHAPES = "opendss_no_loadshapes"

# ANSI C84.1 service voltage limits, stated in per-unit as the standard itself states
# them -- ratios of nominal, not of any particular base. They are therefore applied
# unchanged at every voltage level in the feeder; the base is supplied per bus at
# comparison time (see AnalysisConfig).
_ANSI_A_MIN_PU, _ANSI_A_MAX_PU = 0.95, 1.05
_ANSI_B_MIN_PU, _ANSI_B_MAX_PU = 0.9167, 1.0583


@dataclass(frozen=True)
class FeederCase:
    """One feeder in one scenario of one SMART-DS region.

    Construction never touches the filesystem, so a case can be built and its paths
    inspected without the dataset mounted. Call :meth:`validate` before handing a
    case to anything that reads files.
    """

    smart_ds_root: Path
    year: int
    region: str
    subregion: str
    scenario: str
    substation: str
    feeder: str
    version: str = "v1.0"

    def __post_init__(self) -> None:
        # Accept str for convenience at call sites and in CLI parsing.
        object.__setattr__(self, "smart_ds_root", Path(self.smart_ds_root))
        object.__setattr__(self, "year", int(self.year))

    # -- directories ------------------------------------------------------------

    @property
    def sim_root(self) -> Path:
        """Region/subregion root, holding the shared profile data and the scenarios."""
        return (
            self.smart_ds_root
            / self.version
            / str(self.year)
            / self.region
            / self.subregion
        )

    @property
    def scenario_root(self) -> Path:
        return self.sim_root / "scenarios" / self.scenario

    @property
    def load_data_dir(self) -> Path:
        """Per-building load profiles, ``res_<id>.parquet`` / ``com_<id>.parquet``."""
        return self.sim_root / "load_data"

    @property
    def solar_data_dir(self) -> Path:
        """Per-orientation irradiance profiles, ``<site>_<tilt>_<azimuth>_full.csv``."""
        return self.sim_root / "solar_data"

    def model_dir(self, *, loadshapes: bool = False) -> Path:
        """Directory holding the ``.dss`` files for this feeder.

        ``loadshapes=False`` (the default) selects the variant used by the
        Python-driven solver; ``loadshapes=True`` selects the variant a native QSTS
        run needs.
        """
        variant = _MODEL_WITH_LOADSHAPES if loadshapes else _MODEL_NO_LOADSHAPES
        return self.scenario_root / variant / self.substation / self.feeder

    # -- files ------------------------------------------------------------------
    #
    # These name the no-loadshapes variant, which is the only one v1 solves against.

    @property
    def master_file(self) -> Path:
        return self.model_dir() / "Master.dss"

    @property
    def loads_file(self) -> Path:
        return self.model_dir() / "Loads.dss"

    @property
    def pvsystems_file(self) -> Path:
        return self.model_dir() / "PVSystems.dss"

    @property
    def lines_file(self) -> Path:
        return self.model_dir() / "Lines.dss"

    @property
    def transformers_file(self) -> Path:
        return self.model_dir() / "Transformers.dss"

    @property
    def buscoords_file(self) -> Path:
        return self.model_dir() / "Buscoords.dss"

    @property
    def summary_file(self) -> Path:
        """NREL's peak-timestamp summary, used as the v1 acceptance reference.

        Only the loadshape-bearing variant carries an ``analysis`` directory, so this
        path does not follow :meth:`model_dir`.
        """
        return (
            self.scenario_root
            / _MODEL_WITH_LOADSHAPES
            / self.substation
            / self.feeder
            / "analysis"
            / "Summary_data.csv"
        )

    @property
    def substation_transformers_file(self) -> Path:
        """The substation's own ``Transformers.dss``, holding its HV/MV bank.

        A feeder model starts at an ideal source on its head bus, downstream of the
        substation transformer, so the bank is only found one level up and is shared
        by every feeder the substation serves.
        """
        return self.model_dir().parent / "Transformers.dss"

    @property
    def substation_summary_file(self) -> Path:
        """NREL's peak summary for the whole substation. See :attr:`summary_file`."""
        return (
            self.scenario_root
            / _MODEL_WITH_LOADSHAPES
            / self.substation
            / "analysis"
            / "Summary_data.csv"
        )

    # -- validation -------------------------------------------------------------

    def validate(self, *, require_summary: bool = True) -> None:
        """Raise if anything this case points at is missing.

        The dataset lives on external storage and is routinely absent. Failing here,
        naming the path, beats failing later inside OpenDSS with an opaque message.
        """
        required = [
            ("SMART-DS root", self.smart_ds_root),
            ("region/subregion root", self.sim_root),
            ("scenario", self.scenario_root),
            ("feeder model", self.model_dir()),
            ("master file", self.master_file),
            ("load profile directory", self.load_data_dir),
            ("solar profile directory", self.solar_data_dir),
        ]
        if require_summary:
            required.append(("summary file", self.summary_file))

        missing = [(label, path) for label, path in required if not path.exists()]
        if missing:
            detail = "\n".join(f"  {label}: {path}" for label, path in missing)
            raise FileNotFoundError(
                f"{len(missing)} path(s) for feeder {self.feeder!r} do not exist. "
                f"Is the SMART-DS drive mounted?\n{detail}"
            )


@dataclass(frozen=True)
class SubstationCase:
    """One substation, with every feeder it serves, in one scenario of one region.

    The substation's ``Master.dss`` starts at its 69 kV source and redirects its own
    bank, regulator and storage together with each feeder subdirectory's elements, so
    it models the whole substation as one circuit. Paths mirror :class:`FeederCase` at
    one level up; :meth:`feeders` hands back the per-feeder cases, so per-feeder paths
    are still derived only in :class:`FeederCase`.

    Construction never touches the filesystem; :meth:`feeders` and :meth:`validate`
    do.
    """

    smart_ds_root: Path
    year: int
    region: str
    subregion: str
    scenario: str
    substation: str
    version: str = "v1.0"

    def __post_init__(self) -> None:
        object.__setattr__(self, "smart_ds_root", Path(self.smart_ds_root))
        object.__setattr__(self, "year", int(self.year))

    # -- directories ------------------------------------------------------------

    @property
    def sim_root(self) -> Path:
        return (
            self.smart_ds_root
            / self.version
            / str(self.year)
            / self.region
            / self.subregion
        )

    @property
    def scenario_root(self) -> Path:
        return self.sim_root / "scenarios" / self.scenario

    @property
    def load_data_dir(self) -> Path:
        return self.sim_root / "load_data"

    @property
    def solar_data_dir(self) -> Path:
        return self.sim_root / "solar_data"

    def model_dir(self, *, loadshapes: bool = False) -> Path:
        """Directory holding the substation's own ``.dss`` files and its feeders."""
        variant = _MODEL_WITH_LOADSHAPES if loadshapes else _MODEL_NO_LOADSHAPES
        return self.scenario_root / variant / self.substation

    # -- files ------------------------------------------------------------------

    @property
    def master_file(self) -> Path:
        return self.model_dir() / "Master.dss"

    @property
    def summary_file(self) -> Path:
        """NREL's peak summary for the whole substation. See :attr:`FeederCase.summary_file`."""
        return (
            self.scenario_root
            / _MODEL_WITH_LOADSHAPES
            / self.substation
            / "analysis"
            / "Summary_data.csv"
        )

    # -- feeders ----------------------------------------------------------------

    def feeders(self) -> tuple[FeederCase, ...]:
        """One :class:`FeederCase` per feeder subdirectory, sorted by name.

        Feeder directories are named ``<substation>--<feeder head>``. Matching on that
        prefix rather than taking every subdirectory keeps anything else a variant
        ships alongside them -- the loadshape variant has an ``analysis`` directory
        here -- from being read as a feeder.
        """
        prefix = f"{self.substation}--"
        return tuple(
            FeederCase(
                smart_ds_root=self.smart_ds_root,
                year=self.year,
                region=self.region,
                subregion=self.subregion,
                scenario=self.scenario,
                substation=self.substation,
                feeder=path.name,
                version=self.version,
            )
            for path in sorted(self.model_dir().iterdir())
            if path.is_dir() and path.name.startswith(prefix)
        )

    # -- validation -------------------------------------------------------------

    def validate(self, *, require_summary: bool = True) -> None:
        """Raise if anything this case points at is missing, or it has no feeders."""
        required = [
            ("SMART-DS root", self.smart_ds_root),
            ("region/subregion root", self.sim_root),
            ("scenario", self.scenario_root),
            ("substation model", self.model_dir()),
            ("master file", self.master_file),
            ("load profile directory", self.load_data_dir),
            ("solar profile directory", self.solar_data_dir),
        ]
        if require_summary:
            required.append(("summary file", self.summary_file))

        missing = [(label, path) for label, path in required if not path.exists()]
        if missing:
            detail = "\n".join(f"  {label}: {path}" for label, path in missing)
            raise FileNotFoundError(
                f"{len(missing)} path(s) for substation {self.substation!r} do not "
                f"exist. Is the SMART-DS drive mounted?\n{detail}"
            )
        if not self.feeders():
            raise FileNotFoundError(
                f"substation {self.substation!r} has no feeder subdirectories "
                f"('{self.substation}--*') in {self.model_dir()}"
            )


@dataclass(frozen=True)
class AnalysisConfig:
    """Thresholds that define a violation.

    Voltage limits are per-unit and carry no base of their own. Each bus is
    normalised by its own ``kVBase`` when the per-unit voltage is computed, so one
    config applies unchanged across the 0.12 kV secondary and the 12.47 kV primary of
    the same feeder. Nothing here should be rewritten in volts.

    They are compared per phase — never against a phase-averaged value, which would
    hide the single-phase undervoltages these limits exist to catch.

    Loading limits are dimensionless fractions of an element's own rating
    (``NormAmps`` / ``EmergAmps`` for lines, kVA for transformers), so the same
    config applies across a feeder of mixed equipment.
    """

    v_min_pu: float = _ANSI_A_MIN_PU
    v_max_pu: float = _ANSI_A_MAX_PU
    normal_loading_limit: float = 1.0
    emergency_loading_limit: float = 1.0

    def __post_init__(self) -> None:
        if self.v_min_pu >= self.v_max_pu:
            raise ValueError(
                f"v_min_pu ({self.v_min_pu}) must be below v_max_pu ({self.v_max_pu})"
            )
        for name in ("normal_loading_limit", "emergency_loading_limit"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    @classmethod
    def ansi_range_a(cls, **overrides: float) -> AnalysisConfig:
        """ANSI C84.1 Range A: 0.95-1.05 pu. The default."""
        return cls(v_min_pu=_ANSI_A_MIN_PU, v_max_pu=_ANSI_A_MAX_PU, **overrides)

    @classmethod
    def ansi_range_b(cls, **overrides: float) -> AnalysisConfig:
        """ANSI C84.1 Range B: 0.9167-1.0583 pu."""
        return cls(v_min_pu=_ANSI_B_MIN_PU, v_max_pu=_ANSI_B_MAX_PU, **overrides)
