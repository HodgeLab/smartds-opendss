"""Tests for model preparation, setpoint application, and the timestep loop.

OpenDSS is a process-global singleton, so every test that loads a circuit starts
from a ``Clear``. The synthetic circuits here are deliberately tiny: they exist to
exercise the library's own logic, not the solver's.
"""

from __future__ import annotations

from pathlib import Path

import opendssdirect as dss
import pandas as pd
import pytest

from smartds_opendss import circuit
from smartds_opendss.config import FeederCase, SubstationCase
from smartds_opendss.profiles import LoadSetpoints, PVSetpoints

MASTER_WITH_METER = """\
Clear
New Circuit.tiny bus1=sourcebus basekv=12.47 pu=1.0
New Line.l1 bus1=sourcebus bus2=b1 length=1 units=km
New Load.load_a bus1=b1 kV=12.47 phases=3 kW=10 kvar=1
New Load.load_b bus1=b1 kV=12.47 phases=3 kW=10 kvar=1
New energymeter.m1 element=Line.l1
Set Voltagebases=[12.47]
Calcvoltagebases
"""

MASTER_WITHOUT_METER = MASTER_WITH_METER.replace(
    "New energymeter.m1 element=Line.l1\n", ""
)

TIMESTAMPS = pd.date_range("2018-07-09 15:45", periods=3, freq="15min")


def _make_case(
    tmp_path: Path, master: str, extra: dict[str, str] | None = None
) -> FeederCase:
    case = FeederCase(
        smart_ds_root=tmp_path,
        year=2018,
        region="SFO",
        subregion="P31U",
        scenario="s",
        substation="sub",
        feeder="f",
    )
    case.model_dir().mkdir(parents=True)
    case.master_file.write_text(master)
    for name, text in (extra or {}).items():
        (case.model_dir() / name).write_text(text)
    return case


def _setpoints(names: list[str], kw: float = 5.0) -> LoadSetpoints:
    frame = pd.DataFrame(
        {name: [kw] * len(TIMESTAMPS) for name in names}, index=TIMESTAMPS
    )
    return LoadSetpoints(
        kw=frame,
        kvar=frame / 10,
        load_class=pd.Series({name: "res" for name in names}),
    )


class TestPrepareModel:
    def test_applies_property_renames(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path,
            MASTER_WITH_METER,
            {
                "PVSystems.dss": (
                    "New PVSystem.p bus1=b1 kVA=4.1 kvarlimit=1.83 Pmpp=5\n"
                    "New InvControl.c mode=VOLTVAR VV_RefReactivePower=VARMAX_VARS\n"
                )
            },
        )
        prepared = circuit.prepare_model(case, cache=tmp_path / "cache")
        text = (prepared.parent / "PVSystems.dss").read_text()
        assert "kvarMax=1.83" in text
        assert "kvarlimit" not in text.lower()
        assert "RefReactivePower=VARMAX_VARS" in text
        assert "vv_refreactivepower" not in text.lower()

    def test_leaves_the_source_dataset_untouched(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path,
            MASTER_WITH_METER,
            {"PVSystems.dss": "New PVSystem.p kvarlimit=1.83\n"},
        )
        circuit.prepare_model(case, cache=tmp_path / "cache")
        assert "kvarlimit" in (case.model_dir() / "PVSystems.dss").read_text()

    def test_non_dss_files_are_copied_verbatim(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path, MASTER_WITH_METER, {"Intermediates.txt": "kvarlimit=1.83\n"}
        )
        prepared = circuit.prepare_model(case, cache=tmp_path / "cache")
        assert (prepared.parent / "Intermediates.txt").read_text() == "kvarlimit=1.83\n"

    def test_stale_cache_is_refreshed(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        case = _make_case(tmp_path, MASTER_WITH_METER)
        prepared = circuit.prepare_model(case, cache=cache)
        assert "Line.l1" in prepared.read_text()

        case.master_file.write_text(MASTER_WITH_METER.replace("l1", "renamed"))
        # mtime resolution is coarse enough that an immediate rewrite can tie.
        import os
        import time

        os.utime(case.master_file, (time.time() + 10, time.time() + 10))
        assert "renamed" in circuit.prepare_model(case, cache=cache).read_text()

    def test_missing_model_directory_raises(self, tmp_path: Path) -> None:
        case = FeederCase(tmp_path, 2018, "SFO", "P31U", "s", "sub", "absent")
        with pytest.raises(FileNotFoundError, match="does not exist"):
            circuit.prepare_model(case, cache=tmp_path / "cache")

    def test_substation_feeder_subdirectories_are_copied_and_patched(
        self, tmp_path: Path
    ) -> None:
        # A substation Master.dss redirects into its feeders' directories, so a copy
        # of the top level alone would leave every Redirect dangling.
        case = SubstationCase(tmp_path, 2018, "SFO", "P31U", "s", "sub")
        feeder_dir = case.model_dir() / "sub--f"
        feeder_dir.mkdir(parents=True)
        case.master_file.write_text(MASTER_WITH_METER)
        (feeder_dir / "PVSystems.dss").write_text("New PVSystem.p kvarlimit=1.83\n")

        prepared = circuit.prepare_model(case, cache=tmp_path / "cache")
        assert prepared.parent.name == "sub"
        copied = prepared.parent / "sub--f" / "PVSystems.dss"
        assert copied.read_text() == "New PVSystem.p kvarMax=1.83\n"

    def test_cache_root_honours_the_environment_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(circuit.CACHE_ENV_VAR, str(tmp_path / "elsewhere"))
        assert circuit.cache_root() == tmp_path / "elsewhere"


class TestLoadFeeder:
    def test_loads_a_feeder_with_a_meter(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        assert dss.Meters.Count() == 1
        assert dss.Loads.Count() == 2

    def test_missing_energy_meter_raises(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITHOUT_METER)
        with pytest.raises(RuntimeError, match="no EnergyMeter"):
            circuit.load_feeder(case, cache=tmp_path / "cache")

    def test_loads_a_substation_whose_master_redirects_into_feeders(
        self, tmp_path: Path
    ) -> None:
        case = SubstationCase(tmp_path, 2018, "SFO", "P31U", "s", "sub")
        feeder_dir = case.model_dir() / "sub--f"
        feeder_dir.mkdir(parents=True)
        loads = "".join(
            line + "\n" for line in MASTER_WITH_METER.splitlines() if "Load." in line
        )
        (feeder_dir / "Loads.dss").write_text(loads)
        case.master_file.write_text(
            MASTER_WITH_METER.replace(loads, "Redirect sub--f/Loads.dss\n")
        )
        circuit.load_feeder(case, cache=tmp_path / "cache")
        assert dss.Loads.Count() == 2

    def test_engine_rejection_is_reported_with_context(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path, MASTER_WITH_METER + "New Load.bad bus1=b1 nonsense=1\n"
        )
        with pytest.raises(RuntimeError, match="PROPERTY_RENAMES"):
            circuit.load_feeder(case, cache=tmp_path / "cache")


class TestEngineAssumptions:
    """Engine behaviours the library depends on but does not control."""

    def test_kvarmax_alone_also_bounds_absorption(self) -> None:
        # SMART-DS supplies a single kvarlimit, which PROPERTY_RENAMES maps to
        # kvarMax. That is only faithful to the original if the engine applies the
        # same bound to absorption; it currently does, and both fall back to kVA when
        # neither is given. If a future engine stops propagating, this fails and
        # PROPERTY_RENAMES must emit kvarMaxAbs explicitly.
        dss.Text.Command("Clear")
        dss.Text.Command("New Circuit.t basekv=12.47")

        def prop(name: str, key: str) -> str:
            dss.Text.Command(f"? PVSystem.{name}.{key}")
            return dss.Text.Result()

        dss.Text.Command(
            "New PVSystem.only bus1=sourcebus phases=1 kV=0.24 kVA=4.1666 "
            "Pmpp=5 kvarMax=1.8333"
        )
        assert float(prop("only", "kvarMax")) == pytest.approx(1.8333)
        assert float(prop("only", "kvarMaxAbs")) == pytest.approx(1.8333)

        dss.Text.Command(
            "New PVSystem.neither bus1=sourcebus phases=1 kV=0.24 kVA=4.1666 Pmpp=5"
        )
        assert float(prop("neither", "kvarMaxAbs")) == pytest.approx(4.1666)


class TestSolveTimeseries:
    def test_setpoints_reach_the_engine(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        setpoints = _setpoints(["load_a", "load_b"], kw=7.0)
        for _ in circuit.solve_timeseries(setpoints):
            pass
        dss.Loads.First()
        assert dss.Loads.kW() == pytest.approx(7.0)

    def test_yields_every_timestamp_in_order(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        yielded = list(circuit.solve_timeseries(_setpoints(["load_a", "load_b"])))
        assert yielded == list(TIMESTAMPS)

    def test_circuit_is_solved_at_each_yield(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        for _ in circuit.solve_timeseries(_setpoints(["load_a", "load_b"])):
            assert dss.Solution.Converged()

    def test_load_without_setpoints_raises(self, tmp_path: Path) -> None:
        # The failure this prevents is silent: an unlisted load simply keeps the
        # static kW from its .dss declaration for the whole run.
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(KeyError, match="have no setpoints"):
            list(circuit.solve_timeseries(_setpoints(["load_a"])))

    def test_setpoints_for_absent_elements_raise(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(KeyError, match="do not correspond"):
            list(
                circuit.solve_timeseries(_setpoints(["load_a", "load_b", "load_ghost"]))
            )

    def test_element_names_match_case_insensitively(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        setpoints = _setpoints(["LOAD_A", "Load_B"], kw=3.0)
        list(circuit.solve_timeseries(setpoints))
        dss.Loads.First()
        assert dss.Loads.kW() == pytest.approx(3.0)

    def test_pv_present_without_setpoints_raises(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path,
            MASTER_WITH_METER
            + "New PVSystem.p bus1=b1 phases=3 kV=12.47 Pmpp=5 kVA=5 irradiance=1\n",
        )
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(ValueError, match="no irradiance setpoints"):
            list(circuit.solve_timeseries(_setpoints(["load_a", "load_b"])))

    def test_mismatched_clocks_raise(self, tmp_path: Path) -> None:
        case = _make_case(
            tmp_path,
            MASTER_WITH_METER
            + "New PVSystem.p bus1=b1 phases=3 kV=12.47 Pmpp=5 kVA=5 irradiance=1\n",
        )
        circuit.load_feeder(case, cache=tmp_path / "cache")
        shifted = pd.DataFrame({"p": [0.5] * 3}, index=TIMESTAMPS + pd.Timedelta("1h"))
        with pytest.raises(ValueError, match="different timestamps"):
            list(
                circuit.solve_timeseries(
                    _setpoints(["load_a", "load_b"]), PVSetpoints(irradiance=shifted)
                )
            )

    def test_element_list_changing_mid_run_raises(self, tmp_path: Path) -> None:
        # Guards the failure the positional indexing would otherwise make silent:
        # if the circuit's element list changes, every load receives another load's
        # setpoint and the run completes with plausible, wrong numbers.
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        steps = circuit.solve_timeseries(_setpoints(["load_a", "load_b"]))
        next(steps)
        dss.Text.Command("New Load.load_c bus1=b1 kV=12.47 phases=3 kW=1 kvar=0")
        with pytest.raises(RuntimeError, match="changed mid-run"):
            next(steps)

    def test_snapshot_rejects_multiple_timestamps(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        with pytest.raises(ValueError, match="exactly one timestamp"):
            circuit.solve_snapshot(case, _setpoints(["load_a", "load_b"]))


def _new_loads(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"name": name, "bus1": bus1, "phases": 3, "kv": 12.47} for name, bus1 in rows]
    )


class TestAddLoads:
    def test_added_loads_start_at_zero_and_take_setpoints(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        circuit.add_loads(_new_loads(("ev_a", "b1")), model=1, Vminpu=0.8)
        dss.Loads.Name("ev_a")
        assert (dss.Loads.kW(), dss.Loads.kvar(), dss.Loads.Model()) == (0, 0, 1)

        base = _setpoints(["load_a", "load_b"])
        ev = _setpoints(["ev_a"], kw=2.0)
        ev = LoadSetpoints(ev.kw, ev.kvar, pd.Series({"ev_a": "ev"}))
        list(circuit.solve_timeseries(base.combined(ev)))
        dss.Loads.Name("ev_a")
        assert dss.Loads.kW() == pytest.approx(2.0)

    def test_a_taken_name_raises(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(ValueError, match="already taken"):
            circuit.add_loads(_new_loads(("LOAD_A", "b1")))
        with pytest.raises(ValueError, match="already taken"):
            circuit.add_loads(_new_loads(("ev", "b1"), ("ev", "b1")))

    def test_a_bus_not_in_the_circuit_raises(self, tmp_path: Path) -> None:
        case = _make_case(tmp_path, MASTER_WITH_METER)
        circuit.load_feeder(case, cache=tmp_path / "cache")
        with pytest.raises(ValueError, match="island"):
            circuit.add_loads(_new_loads(("ev_a", "nowhere.1.2.3")))
        assert dss.Loads.Count() == 2


@pytest.mark.needs_data
class TestAgainstRealDataset:
    def test_reference_feeder_loads_and_solves(
        self, reference_case: FeederCase
    ) -> None:
        from smartds_opendss.profiles import (
            build_load_setpoints,
            build_pv_setpoints,
            parse_loads,
            parse_pvsystems,
            peak_timestamp,
            read_summary,
        )

        peak = peak_timestamp(
            read_summary(reference_case.summary_file), reference_case.year
        )
        loads = build_load_setpoints(
            reference_case, parse_loads(reference_case.loads_file), peak, peak
        )
        pv = build_pv_setpoints(
            reference_case, parse_pvsystems(reference_case.pvsystems_file), peak, peak
        )
        assert circuit.solve_snapshot(reference_case, loads, pv) == peak
        assert dss.Solution.Converged()
        # Volt-var control is active on this feeder, so the solve does real control
        # work rather than converging on the first pass.
        assert dss.Solution.ControlIterations() > 1
        assert dss.Circuit.NumBuses() == 2048

    def test_reference_substation_loads_every_declared_element(
        self, reference_substation: SubstationCase
    ) -> None:
        """The circuit holds exactly what the substation tree declares.

        Nothing is lost in the recursive copy, nothing is declared twice, and the
        feeders' own Master.dss files -- each with its own source -- stay out.
        """
        import re

        circuit.load_feeder(reference_substation)
        declared = [
            path.read_text()
            for path in reference_substation.model_dir().rglob("*.dss")
            if path.name != "Master.dss"
        ]
        for kind, count in (
            ("Load", dss.Loads.Count),
            ("PVSystem", dss.PVsystems.Count),
            ("Storage", dss.Storages.Count),
            ("Line", dss.Lines.Count),
            ("Transformer", dss.Transformers.Count),
        ):
            pattern = re.compile(rf"^\s*New\s+{kind}\.", re.IGNORECASE | re.MULTILINE)
            assert count() == sum(len(pattern.findall(text)) for text in declared), kind
        assert dss.Vsources.Count() == 1
        assert dss.Meters.Count() == 1
        assert dss.RegControls.Count() == 1
        # 9,124 buses in NREL's peak_voltages.csv plus the 14 it lists as de-energized.
        assert dss.Circuit.NumBuses() == 9138

        dss.Solution.Solve()
        assert dss.Solution.Converged()
        zero = []
        for bus in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(bus)
            if dss.Bus.kVBase() == 0:
                zero.append(bus)
        assert zero == []
        # The source is the 69 kV side, not the 12.47 kV feeder head.
        dss.Circuit.SetActiveBus("p31uhs0_69")
        assert dss.Bus.kVBase() == pytest.approx(69 / 3**0.5)
