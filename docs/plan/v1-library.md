# Implementation Plan: dwc-smart-ds v1 library

## Overview

Turn `scripts/example.py` — a linear, single-purpose script — into a library under
`src/smartds_opendss/` that loads one SMART-DS feeder into OpenDSS, drives a sequence of
power flows from Python over an arbitrary time window, and returns per-phase tidy
DataFrames of bus voltages, line/transformer flows and loadings, plus violations and
plots over them. Snapshot analysis is the degenerate one-timestamp case of the same
code path.

The v1 acceptance test is reproduction of
`scenarios/<scenario>/opendss/<substation>/<feeder>/analysis/Summary_data.csv`
at the peak timestamp of a peak-day run.

## Confirmed scope

**In:** one feeder; Python-driven sequential power flow; snapshot + arbitrary time
window; `opendssdirect` only; per-phase long/tidy results; voltage / line-overload /
transformer-overload violations; four plot types; CLI entrypoints.

**Out:** QSTS, fuses and fuse violations, multi-feeder, multi-scenario sweeps, annual
runs, result-reduction machinery, `altdss`, DWC injection, contingency/fault studies.

## Architecture decisions

| Decision | Rationale |
|---|---|
| Results extraction is solver-agnostic — it reads circuit state after a solve and never knows who advanced the clock | QSTS is phase 2 and must reuse this layer unchanged |
| Long/tidy results: one row per `(timestamp, bus, phase)`, one per `(timestamp, element, terminal, phase)` | Phase averaging destroys the single-phase undervoltage signal that violation detection exists to find; wide views are a pivot, never the source of truth |
| Profiles loaded once per unique file, windowed to `[start, end]`, then vectorized lookup per step | The example re-reads a parquet per load per step; inverting this is the difference between seconds and hours |
| `opendssdirect` only | One binding in the codebase. 96 steps x 1,875 lines is ~180k FFI calls — likely under a minute. Revisit `altdss` only if measured too slow |
| Plots are `(DataFrame, ax) -> ax`, never touch `dss`, never `show()`/`savefig()` | Plots stay testable with no engine and no external drive mounted |
| Thresholds live in one config object, not as literals | ANSI Range A/B is a study parameter, not a constant |
| Fail loudly on missing EnergyMeter, missing paths, unmapped loads | Data is not in the repo; silent wrong answers are the failure mode to design against |

## Module layout

```
src/smartds_opendss/
  config.py      FeederCase (identity -> paths) + AnalysisConfig (thresholds)
  profiles.py    .dss parsing, load/PV profile maps, windowed profile loading
  circuit.py     model load, setpoint application, solve, timestep loop
  results.py     per-phase tidy extraction (buses, lines, transformers)
  violations.py  threshold checks over results frames
  topology.py    networkx graph + Buscoords positions
  plots.py       the four plot types
scripts/
  run_feeder.py  argparse CLI: snapshot or window
tests/
  fixtures/      small .dss and profile snippets, checked in
```

## Dataset facts this plan depends on

Verified against `SFO/P31U/.../p31uhs0_1247--p31udt6339` on 2026-09-02:

- Profiles are **15-minute** (35,040 rows/year). A peak day is **96 timesteps**.
- Load parquet is **interval-ending**: starts `2018-01-01 00:15`, ends `2019-01-01 00:00`.
- Solar CSV is **interval-beginning**: starts `2018-01-01 00:00`.
- `Summary_data.csv` is one row, nine columns, describing the **peak timestamp only**.
- **Day-of-year in the summary is 1-indexed**, and its hour/minute label the interval
  **start**. Day 190 of 2018 is 9 July. The library normalises everything to
  interval-beginning, shifting the load parquet index back one interval on read;
  after that one timestamp addresses the same physical interval everywhere.
- **NREL's "peak" is the reported one, not the argmax.** The reference feeder's annual
  customer-load maximum is 2656.3 kW on 23 June, higher than the 2600.4 kW at the
  timestamp the summary calls the peak.
- **SMART-DS does not load in the current engine without patching.** It uses two
  property names DSS C-API 0.14.5 rejects: `kvarlimit` (PVSystem, renamed `kvarMax`
  under IEEE 1547-2018) and `VV_RefReactivePower` (InvControl, renamed
  `RefReactivePower`, deprecated 2020). `kvarlimit` is reported only as *unknown*, so
  ignoring it is not an option: dropping it moves feeder P by 27% and Q by 56%.
- **The reference feeder has active volt-var control**: 299 `InvControl` objects in
  `mode=VOLTVAR`, and 198 of 646 PV systems at `pf=-0.95`. A solve takes ~16 control
  iterations. Control state does carry between timesteps — at the peak, a warm
  timeseries step gives -554.5 kW against a cold snapshot's -552.3 kW (~0.4%).
- **`kvarMax` alone also bounds absorption.** Setting `kvarMax` propagates to
  `kvarMaxAbs`; with neither given, both default to `kVA`. So mapping SMART-DS's
  single `kvarlimit` to `kvarMax` is faithful to the original — verified bit-identical
  across all 299 PV systems on the reference feeder. Pinned by
  `test_kvarmax_alone_also_bounds_absorption`, which fails if a future engine stops
  propagating and `kvarMaxAbs` must then be emitted explicitly.
- **The reference feeder is a strict radial tree**: 2,048 buses, 2,047 edges, one
  connected component, `nx.is_tree` true. Bus coordinates are geographic (longitude,
  latitude), and all 2,048 are defined. Distance from the energy meter spans 0 to
  1.609 km.
- **Center-tap transformers put both secondary windings on one bus**
  (`buses=[mid.1, lv.1.0, lv.0.2]`). Pairing consecutive terminals makes a self-loop;
  connecting per terminal rather than per distinct bus records the same transformer
  on one edge twice, which reads as 172 parallel elements that do not exist.
- **`Total peak time circuit power` is FEEDER-HEAD power** — load, plus losses, less
  generation. *(Corrected 2026-09-03; Task 6 originally concluded it was net customer
  power, `load − PV`.)* Settled by sweeping all 15 scenarios: read as head power it
  matches NREL to within **0.1% on the eight scenarios with no or low PV**, while the
  net reading is 1.9–3.4% out on those same scenarios. The net reading appeared to fit
  `solar_high_batteries_none` to 0.046% purely because that scenario's losses happen to
  be about the size of the gap — a coincidence, and the only scenario where it holds.
- **`base_timeseries` ships no `PVSystems.dss` at all**, and the `solar_none_*`
  scenarios ship storage but no PV. Three structural shapes in total.
- **Batteries are sited and sized but never dispatched — by NREL's design, not by
  omission on our side.** SMART-DS's documentation states plainly: *"Timeseries
  dispatch of batteries is not presently included in the datasets."* Verified at every
  level: all units `State=IDLING` with no loadshape; no `StorageController` anywhere in
  the substation tree (which does carry `CapControl`, `RegControl` and 1,322
  `InvControl`, so controllers were used where wanted); all 1,322 `InvControl` objects
  list only PVSystems; OpenDSS defaults are `DispMode=Default` with both triggers at 0;
  and the CYME source agrees — `[BESS SETTINGS]` carries only `InitialSOC`, and
  `[DGGENERATIONMODEL]` has 55,222 PV rows and **zero** storage rows.
  Sizing matches the documentation: 49 units = 5.4% of customers (`batteries_low`, doc
  5%), 396 = 43.6% (`batteries_high`, doc 35%), 100% co-located with PV, all 8 kW with
  `kWhRated / kWRated == 2.0`.
  **A `batteries_high` run therefore models battery presence, not battery behaviour.**
- **Idling is not free.** Units draw `%IdlingkW=1` of `kWRated` — 0.08 kW each, 3.9 kW
  across 49, 31.7 kW across 396 — and that crosses the feeder head like any other load.
  The identity is `head = load + storage − PV + losses`, with a further ~1e-5 relative
  residual from the source impedance.
- **The two model variants are the same network.** `Lines.dss`, `LineCodes.dss`,
  `Transformers.dss` and `Buscoords.dss` are byte-identical; `Loads.dss` and
  `PVSystems.dss` differ only in `!yearly=` versus `yearly=`; `Master.dss` differs only
  by the LoadShapes redirect and `Solve mode=yearly stepsize=15m number=35040`. So
  NREL's published numbers come from a full-year QSTS on exactly this network.
- **Load loadshapes carry a separate `qmult`.** kW and kvar are scaled independently
  (`res_kw_<id>_pu.csv` and `res_kvar_<id>_pu.csv`), so reactive power does not follow
  the declared power factor. Our setpoints reproduce both to the last digit.
- **PV irradiance sources are interchangeable.** The QSTS model's loadshape reads
  `profiles/<name>.csv`; the example reads `solar_data/<name>_full.csv` and divides
  `PoA Irradiance (W/m^2)` by 1000. The two agree to 2.2e-16. No temperature shapes
  are used, so irradiance is the only PV driver.
- **The dataset is not internally consistent about `Time`.** Residential profiles
  carry a real `datetime64[ms]`; commercial profiles carry a *string* with a fourth,
  always-zero field appended (`2018-01-01 00:15:00:00`) that neither pandas' format
  inference nor `dateutil` can parse. Both grids are identical once parsed.
- Across all 73 feeders in the scenario, profile tokens take only two forms,
  `res_kw_<id>_pu` and `com_kw_<id>_pu`; `mesh` never appears and every load
  declaration carries a `!yearly=` comment.
- 167,360 loads are center-tap legs (all `kV=0.12`, 1-phase) with **zero orphans and
  zero partner-profile mismatches**; the 3,524 that are not are 0.48 kV / 12.47 kV
  three-phase. Many loads share a building: the reference feeder's 1,988 loads draw
  on 335 distinct profiles.
- Load class comes from the profile prefix: `res_*.parquet` / `com_*.parquet`.
- Feeder scale: 1,988 loads (all `kV=0.12`, all center-tap pairs), 1,875 lines
  (380 1-phase, 1,434 2-phase, 61 3-phase), 172 transformers, 646 PV, 2,048 buses.
- `energymeter.m3` exists on the head line, so `Bus.Distance()` is populated.
- No regulators, no capacitors, PV at `pf=1.0` with no `InvControl` — negligible
  control state, so a cold snapshot solve should closely match the QSTS summary.

---

## Task list

### Phase 1: Foundation and the no-solve acceptance test

#### Task 1: `config.py` — FeederCase and AnalysisConfig  ✅ DONE
**Description:** A `FeederCase` dataclass carrying `(smart_ds_root, year, region, subregion,
scenario, substation, feeder)` with derived path properties for the two model variants,
`load_data/`, `solar_data/`, and `Summary_data.csv`. An `AnalysisConfig` dataclass holding
voltage limits (ANSI Range A default 0.95/1.05, Range B available), and the loading
severity tiers. Add `pytest` to dev dependencies and a `needs_data` marker.

**Acceptance criteria:**
- [x] `FeederCase` derives every path used by the example; no hardcoded path constants remain in the library
- [x] A missing root or feeder directory raises with the offending path in the message
- [x] `AnalysisConfig` defaults to ANSI Range A; Range B available as a named constructor

**Verification:** `pytest tests/test_config.py` — pure, no drive needed.
**Dependencies:** None. **Scope:** S (2-3 files).

#### Task 2: `profiles.py` — parsing and windowed loading  ✅ DONE
**Description:** Parse `Loads.dss` and `PVSystems.dss` into `{name: (profile_file, multiplier,
load_class)}` and `{name: profile_file}`. Read `Summary_data.csv` and resolve the peak
timestamp. Load each **unique** profile file **once**, windowed to `[start, end]`, into a
time-indexed frame.

**Acceptance criteria:**
- [x] Center-tap detection does not rely on the `_1`/`_2` suffix alone — a load is center-tap only if its partner exists (see Risk 3)
- [x] `res_`/`com_` prefix yields a `load_class` column
- [x] Each unique profile file is opened exactly once per run, asserted by a test
- [x] A load with no resolvable profile raises rather than being silently skipped

**Verification:** `pytest tests/test_profiles.py` against checked-in fixture `.dss` snippets — no drive needed.
**Dependencies:** Task 1. **Scope:** M (3-4 files).

#### Task 3: Load-sum acceptance test (HIGH RISK — fail fast)  ✅ DONE
**Description:** Assert that the sum of applied load kW at the peak timestamp equals
`Total peak time real customer power (kW)`, and that the res/com split matches the
corresponding columns. **This requires no power flow at all** and is the single highest-value
check in the plan: it independently validates timestamp resolution, profile mapping, and the
center-tap multiplier — the three most bug-prone pieces.

**Acceptance criteria:**
- [x] Σ load kW at peak matches `customer power` to machine precision (`rtol=1e-9`) — observed ~1e-16
- [x] Residential and commercial sums match their columns to the same tolerance — run on a mixed feeder, not just the all-residential reference
- [x] The day-of-year indexing convention is settled and documented in `profiles.py`

**Verification:** `pytest -m needs_data tests/test_acceptance.py::test_load_sum`
**Dependencies:** Task 2. **Scope:** S (1-2 files).

> ### Checkpoint A  — reached
> - [x] Load sum reconciles against `Summary_data.csv` (~1e-16 on both feeders)
> - [x] Off-by-one in day-of-year is resolved, not assumed
> - [ ] Review before building anything on top

### Phase 2: Solve and results

#### Task 4: `circuit.py` — load, apply, solve, step  ✅ DONE
**Description:** Redirect the chosen model variant, apply per-timestep load kW/kvar and PV
irradiance from the windowed profile frames, solve, and iterate over a list of timestamps.
Snapshot is a one-element list.

**Acceptance criteria:**
- [x] Loading a feeder and solving at the peak timestamp converges (`Solution.Converged()`)
- [x] Applying setpoints is vectorized against the pre-loaded frames — no file I/O inside the timestep loop
- [x] A missing EnergyMeter raises at load time with a clear message
- [x] *(added)* Engine-incompatible property names are patched into a local cache; the dataset is never mutated
- [x] *(added)* The element list is re-verified against its baseline every timestep, not only at setup

**Verification:** `pytest -m needs_data tests/test_circuit.py`
**Dependencies:** Task 2. **Scope:** M (2-3 files).

#### Task 5: `results.py` — per-phase tidy extraction  ✅ DONE
**Description:** Extract one row per `(timestamp, bus, phase)` for voltages (pu, magnitude,
angle, distance) and one row per `(timestamp, element, terminal, phase)` for lines and
transformers (P, Q, current magnitude, loading fraction against `NormAmps`/`EmergAmps`/kVA).

**Acceptance criteria:**
- [x] Phase identity comes from actual node order (`Circuit.AllNodeNames()`, element `NodeOrder`), never assumed to be 1/2/3 — 1,434 of 1,875 lines are 2-phase
- [x] Bus voltages use the bulk `AllNodeNames()`/**`AllBusMagPu()`** getters, not per-bus `SetActiveBus` (the getter is *not* named `AllBusVmagPu` in opendssdirect 0.9.4)
- [x] Element names containing `(`, `)` and `:` round-trip correctly
- [x] No phase averaging anywhere
- [x] Zero `kVBase` raises at capture; **mismatched** bases — the worse case — are caught after a solve by `implausible_voltage_bases()` (see revised Risk 8)
- [x] *(added)* Ground conductors (node `0`) are retained as `phase == 0` so a terminal's conductors still sum to its total; per-phase analysis filters `phase > 0`
- [x] *(added)* Transformer loading is apparent power over `normhkVA`/`emerghkVA`, not current over a primary-referred ampacity

**Verification:** `pytest -m needs_data tests/test_results.py` — schema, row counts, and no-NaN checks.
**Dependencies:** Task 4. **Scope:** M (3-4 files).

#### Task 6: Full acceptance test against Summary_data.csv  ✅ DONE (losses: known deviation)
**Description:** Run a peak-day window and compare feeder-head real power and total real
losses at the peak timestamp against the summary file, with per-column tolerances.

**Acceptance criteria:**
- [x] **Net** kW matches `Total peak time circuit power` within 0.5% — observed 0.046%. The criterion as written said *head* kW, which was wrong: the column is net customer power (load − PV), not feeder-head power
- [x] Losses compared, and the deviation diagnosed rather than absorbed
- [ ] ~~Losses match within 2%~~ — **not achievable in this environment: −5.9%.** Diagnosed as an engine-version difference in volt-var dispatch, not a pipeline error. Guarded at 7% with a companion assertion that disabling InvControl lands within 0.75%, which is what localises the cause
- [x] Load/PV timestamp alignment is settled and documented (see Risk 2)
- [x] *(added)* Applied kW **and kvar** are checked against the QSTS model's own `mult`/`qmult` loadshapes — the only validation of reactive power, since the summary reports no kvar

**Verification:** `pytest -m needs_data tests/test_acceptance.py`
**Dependencies:** Task 5. **Scope:** S (1-2 files).

> ### Checkpoint B — reached, with one documented deviation
> - [x] Peak-day run reproduces `Summary_data.csv`: **net circuit power to 0.046%**;
>   **losses −5.9%**, diagnosed as an engine-version volt-var difference (Risk 12) and
>   guarded rather than absorbed
> - [x] Runtime for 96 timesteps measured: **0.6 s of solve (6 ms/step)** against
>   **~34 s of profile I/O**, which is **constant with respect to window length**
>   (whole-year columns are read, then sliced): 34.1 s for 1 step, 38.4 s for 2,976.
>   With the per-timestep order check the solve is 5.18 ms/step, so the solver
>   overtakes I/O at **~6,600 steps ≈ 68 days of simulated time**. A full year would be
>   181 s of solve against 34 s of I/O — but its setpoint frames would be **~1.1 GB**,
>   so memory binds at roughly the same scale, which is why annual runs are deferred.
>   **`altdss` is not revisited**: at v1's peak-day scale it would optimise the wrong
>   layer by 50:1.
> - [x] Reviewed. **The losses deviation is accepted as documented** (decision taken
>   2026-09-03): it affects loss figures only, not the voltages, flows or violations
>   the analysis exists to produce. See "Known deviations" below.

### Phase 3: Violations, plots, entrypoints

#### Task 7: `violations.py`  ✅ DONE
**Description:** Threshold checks over the results frames: per-phase voltage against ANSI
limits, line current against `NormAmps`/`EmergAmps`, transformer through-kVA against rating.
Returns a tidy violation frame (`timestamp`, `element`, `phase`, `kind`, `value`, `limit`, `severity`).

**Acceptance criteria:**
- [x] Pure functions over DataFrames — no `dss` calls, asserted against the module's import statements rather than its text
- [x] Thresholds read from `AnalysisConfig`
- [x] An unbalanced synthetic case where the phase mean is healthy but one phase violates is caught — `[0.98, 1.01, 0.89]` means 0.96 and is flagged on phase 3
- [x] *(added)* Ground conductors (node 0) never reach the report
- [x] *(added)* Unrated elements yield NaN loading and are never reported, rather than an infinite loading that would read as the worst violation on the feeder

**Verification:** `pytest tests/test_violations.py` — synthetic frames, no drive needed.
**Dependencies:** Task 5. **Scope:** S (2 files).

#### Task 8: `topology.py`  ✅ DONE
**Description:** Build a `networkx` graph from `Lines.dss` and `Transformers.dss` with node
positions from `Buscoords.dss`, for the feeder map plot.

**Acceptance criteria:**
- [x] Graph node count reconciles with `Circuit.AllBusNames()` — 2,048
- [x] Buses absent from `Buscoords.dss` are reported, not silently dropped (raises by default, waivable, and recorded on the graph either way). Reference feeder: all 2,048 have coordinates
- [x] Graph is connected, or the disconnected components are reported
- [x] *(added)* Built from the **loaded circuit**, not by re-parsing `.dss` — OpenDSS has already resolved bus names, node specs and coordinates
- [x] *(added)* Disabled elements are excluded, so a genuine island cannot be masked by an element that carries no flow
- [x] *(added)* Every element appears on exactly one edge; genuine parallels accumulate rather than overwrite

**Verification:** `pytest -m needs_data tests/test_topology.py`
**Dependencies:** Task 1. **Scope:** S (2 files).

#### Task 9: `plots.py` — all four plot types  ✅ DONE
**Description:** (a) voltage profile vs. distance from substation, colored by phase;
(b) time-series traces for selected buses and feeder-head P/Q; (c) loading distribution —
histogram and top-N most-loaded elements; (d) networkx feeder map colored by voltage or loading.

**Acceptance criteria:**
- [x] Every function signature is `(df, ..., ax=None) -> Axes`
- [x] No `show()`, no `savefig()`, no `dss` import in the module — the first two asserted by monkeypatching them to raise, the third against the module's import statements
- [x] (a) raises clearly if the `distance_km` column is absent, naming the EnergyMeter as the cause
- [x] *(added)* Categorical hues are assigned in fixed slot order from a validated palette (worst all-pairs CVD ΔE 9.2, normal-vision ΔE 24.0), never cycled
- [x] *(added)* Threshold lines scale adaptively (`focus=True`), so a limit far from the data does not compress every mark into a tenth of the axis
- [x] *(added)* The map falls back from diverging to single-hue when the data does not straddle the centre

**Verification:** `pytest tests/test_plots.py` with the `Agg` backend on synthetic frames — no drive needed.
**Dependencies:** Tasks 5, 7, 8. **Scope:** M (2-3 files).

#### Task 10: `scripts/run_feeder.py` CLI  ✅ DONE
**Description:** An argparse entrypoint taking feeder identity, `--start`/`--end` or
`--peak-snapshot`, output directory, and which plots to write. Replaces `scripts/example.py`.

**Acceptance criteria:**
- [x] `--peak-snapshot` reproduces the original example's analysis, and prints the reconciliation against `Summary_data.csv`
- [x] `--start`/`--end` runs an arbitrary window; `--peak-day` covers the reported peak's calendar day
- [x] `--help` documents every argument; no hardcoded paths (`--root` falls back to `$SMART_DS_ROOT` and errors if neither is given, asserted by a test that greps the script for `/Volumes/`)
- [x] *(added)* The reconciliation is captured **during** the run at the peak step, not read from the engine afterwards — see Risk 14

**Verification:** Run both modes end-to-end against P31U; confirm results and plot files are written.
**Dependencies:** Task 9. **Scope:** S (1-2 files).

#### Task 11: Documentation  ✅ DONE
**Description:** Delete `scripts/example.py`. Rewrite the stale "Project Orientation" section of `.claude/CLAUDE.md`, which
currently describes an unrelated traffic-detector project (`utils/constants.py`, a
`download -> calibrate -> build -> train -> analyze` pipeline, `NB/SB_LINK_TO_STATION_OVERRIDE`).
Add a README section on library layout and how to run.

**Acceptance criteria:**
- [x] No reference in `.claude/CLAUDE.md` describes anything absent from this repo — note `.claude/` is **gitignored**, so that file is local-only and not shared with the lab
- [x] README documents the module map and all three window modes
- [x] Dataset facts are recorded in the README under "things that cause silent mistakes", with the full evidence in this plan
- [x] `scripts/example.py` deleted

**Verification:** Read both files; every path and module named exists.
**Dependencies:** Task 10. **Scope:** S (2 files).

> ### Checkpoint C
> - [ ] All acceptance criteria met
> - [ ] `scripts/example.py` deleted
> - [ ] Ready for QSTS as phase 2

---

## Risks and mitigations

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | ~~**Day-of-year off-by-one.**~~ **RESOLVED in Task 2.** The example's `days=190` (Jul 10) was wrong by one day; the index is 1-based, giving Jul 9. Confirmed by exhaustive search: only `2018-07-09 16:00` (parquet label) reproduces the summary's customer power | — | Encoded in `peak_timestamp()`; asserted by `test_day_of_year_is_one_indexed` |
| 2 | ~~**Load/PV timestamp convention mismatch.**~~ **RESOLVED in Task 2.** Real and one full interval wide, not half: the parquet labels an interval by its end, the solar CSV and the summary by its start | — | `profiles.py` shifts the load index back one interval on read, so one clock addresses everything |
| 3 | ~~**Center-tap detection via `_1`/`_2` suffix.**~~ **RESOLVED in Task 2.** Partner-existence is now required before halving, and mismatched partner profiles raise | — | `test_suffix_without_a_partner_is_not_halved` pins the failure mode |
| 4 | **Phase assumptions.** 1,434 of 1,875 lines are 2-phase; assuming 3 phases silently corrupts the results schema | High | Task 5 derives phase identity from actual node order |
| 5 | **Element names contain `(`, `)`, `:`** (e.g. `Line.l(r:p31udt6339-p31uhs0_1247)`) | Medium | Prefer the object API over string `Text.Command`; test round-tripping |
| 6 | **Tolerance tuning.** Easy to widen tolerances until the acceptance test passes, defeating its purpose | Medium | Tolerances justified in comments and reviewed at Checkpoint B |
| 7 | **Drive not mounted.** All data is external | Low | `needs_data` marker; the pure-logic suite runs anywhere |
| 12 | **Engine-version volt-var deviation.** Losses run 5.9% below NREL's published figure. Everything under our control is exact — byte-identical network, and applied P and Q matching the QSTS loadshapes to the last digit — but SMART-DS was generated against a 2021 OpenDSS whose InvControl dispatch differs. Disabling InvControl moves losses to −0.75%, localising the entire residual to inverter reactive dispatch. Neither `InvControl9611` nor any combination of `WattPriority`, `PFPriority`, `VarFollowInverter`, curve reference or reactive-power reference reconciles net power and losses together; the default already gives the closest net power | Medium — affects loss figures, not voltages or flows | Documented and guarded at 7% with a companion assertion pinning the diagnosis at 0.75%. Resolving it properly would need a 2021-era engine |
| 11 | **Rating semantics differ by element type.** A transformer's `CktElement.NormalAmps()` is referred to winding one; using it on a low-voltage winding inflates loading by the turns ratio. It reported 668 slots above 1.0 with a maximum of 12.9 on the reference feeder — none real | High | Transformer loading is apparent power over `normhkVA`/`emerghkVA`; transformer current ratings are reported as NaN rather than inviting reuse. Real maxima: lines 0.373, transformers 0.448 |
| 10 | **Engine/dataset version drift.** The renames in `PROPERTY_RENAMES` are pinned to DSS C-API 0.14.5; a future engine may rename more, or restore these | Medium | `load_feeder` wraps any engine rejection with a message pointing at `PROPERTY_RENAMES`, so the next gap surfaces as a named cause rather than a raw parse error |
| 18 | **A scenario name can imply behaviour it does not model.** `batteries_high` sites 396 batteries that never charge or discharge. Reading the scenario name as "batteries are operating" would silently mis-frame any conclusion drawn from it | Medium | Established across the OpenDSS models, the CYME source and NREL's own documentation; `run_feeder.py` prints it in the summary whenever storage is present |
| 17 | **Idle is not zero.** Storage is never dispatched, so it was initially treated as absent altogether. Its idling draw is real — up to 31.7 kW — and omitting it from the power identity made four acceptance tests fail against a correct solve | Low | `head = load + storage − PV + losses` is asserted directly, so the identity cannot quietly drift again |
| 16 | **Scenario coverage.** The library was built against one of 15 scenarios. `base_timeseries` ships no `PVSystems.dss` and crashed with a bare `FileNotFoundError`; the `solar_none_*` scenarios have storage but no PV | Medium | `parse_pvsystems` treats an absent file as "no PV", which `solve_timeseries` still catches if the circuit actually has PV. `TestEveryScenarioRuns` solves all 15 |
| 15 | **The right answer for the wrong reason.** Task 6 concluded `circuit power == load − PV` from a single scenario, where it fit to 0.046%. Sweeping all 15 showed that was a coincidence: it is head power, and the net reading is 1.9–3.4% out everywhere else | High | `test_head_power_beats_net_power_as_the_reading` asserts the two readings are distinguishable on `base_timeseries` and that head power is the one that fits |
| 14 | **Engine state is the last step, not the interesting one.** The CLI's reconciliation against `Summary_data.csv` first read `Circuit.Losses()` and the load/PV totals *after* the timestep loop. On a `--peak-day` run that is midnight, so it compared midnight's totals against the reported 15:45 peak and printed **+99.8%** — a confidently wrong number | High | Totals are captured inside the loop at the step matching the reported peak, and no comparison is offered when the window excludes it. Pinned by `test_comparison_is_taken_at_the_peak_not_the_last_step` |
| 13 | **Clean feeder hides violation logic.** The reference feeder has **zero** violations across a whole peak day under both ANSI Range A and B (v_pu spans 1.0079–1.0442), so real data exercises none of the detection path | Low | Logic is covered by synthetic frames; a `needs_data` test tightens the limits to prove the extracted frames actually flow through the checks end to end |
| 9 | **Silent single-feeder bias.** The reference feeder is all-residential with uniformly `datetime64` profiles, so neither the res/com split nor the commercial `Time` format is exercised by it. Both bugs were found only by adding a second, mixed feeder | Medium | Acceptance tests are parametrised over an all-residential and a mixed feeder, with a guard test that fails if the mixed feeder ever stops carrying both classes |
| 8 | **Wrong voltage base** (revised in Task 5 — the original framing was incorrect). `Calcvoltagebases` does **not** assign 0 to a bus whose nominal is absent from `Set Voltagebases`; it silently assigns the **nearest declared base**. A 277 V bus given a 7.2 kV base reads 0.0385 pu — plausible-looking, wrong, and invisible to a zero-check. A base of 0 arises separately, when `Calcvoltagebases` is never run at all | High | Both are covered: `capture_topology` raises on a zero base at load time, and `implausible_voltage_bases()` flags per-unit values outside 0.5–1.5 after a solve, a band no credible operating condition reaches. Reference feeder: zero offenders |

## Post-v1: scenario coverage (2026-09-03)

v1 was built against one of the 15 scenarios SMART-DS ships. Running all of them found
one crash and one wrong conclusion.

**The crash.** `base_timeseries` ships no `PVSystems.dss` at all — nor do the three
`solar_none_*` scenarios — and `parse_pvsystems` failed on the missing file. An absent
file now means "no PV", which cannot mask a real problem because `solve_timeseries`
still raises if the loaded circuit contains PV with no setpoints supplied.

**The wrong conclusion.** Task 6 concluded from a single scenario that
`Total peak time circuit power` is net customer power. It is feeder-head power. The net
reading fits `solar_high_batteries_none` to 0.046% and is 1.9–3.4% out on every low-PV
scenario; the apparent fit was a coincidence of that scenario's losses being about the
size of the gap. Corrected, `base_timeseries` reconciles to **+0.000% on both circuit
power and losses**, which is a far stronger claim than the one it replaced.

All 15 scenarios solve, converge, and report zero violations under ANSI Range A.
Voltages span 1.0015–1.0354 pu and loading peaks at 0.685 across the whole set.

| PV systems | scenarios | ΔP | Δlosses |
|---|---|---|---|
| 0 | `base`, `solar_none_*` | ≤0.05% | ≤0.03% |
| 83 | `solar_low_*` | ≤0.06% | ≤0.03% |
| 347 | `solar_medium_*` | ≤0.10% | ≤0.02% |
| 646 | `solar_high_*` | 6.3–6.9% | 5.8% |
| 844 | `solar_extreme_*` | 106–119% | 8.9–9.0% |

## Plot design notes

Rendering the plots and looking at them caught two things no validator would:

1. **Threshold lines were setting the scale.** On a healthy feeder spanning 1.02–1.03
   pu, anchoring the axis to ANSI 0.95/1.05 compressed every mark into a tenth of the
   plot and the profile's shape vanished. Limits are now drawn only when they fall
   within a data-driven view, and reported in words when they do not. `focus=False`
   restores the compliance-oriented view where distance to the limit is the point.
2. **A diverging map needs data on both sides.** Colouring the feeder map by voltage
   about a 1.0 pu centre produced a uniformly red map, because every bus sits above
   nominal (1.014–1.033). It now falls back to the single-hue ramp over the data's own
   range, which is what a one-sided quantity actually is — a magnitude, not a polarity.

**Revised after review (2026-09-03).**

3. **A line is an edge; a transformer is a bus.** A line connects two distinct buses,
   so its loading belongs on the edge between them. A transformer is a device sited at
   a bus — it joins that bus to its own low-voltage bus at the same coordinates — so
   its loading belongs on the bus, drawn as a marker. An earlier attempt drew both as
   edges and patched over the consequence with a "short edge gets a midpoint marker"
   rule; that was a workaround for having chosen the wrong encoding, and it is gone.
   `node_values` may now cover a subset of buses, with the rest of the feeder left
   visible but uncoloured.
4. **The colour scale's centre is pinned, whatever the data does.** `center=1.0` always
   puts the neutral colour on nominal, so the same colour means the same thing in every
   map and one run is comparable with the next. Only the span follows the data: when
   every value sits on one side, the far arm is given a token width so the populated
   side still uses the map's full range. An earlier version abandoned the centre when
   the data failed to straddle it, which bought contrast at the cost of the reading.
5. **Loading maps use matplotlib's perceptually uniform ramps** — `viridis` for lines,
   `plasma` for transformers — monotonic in lightness, distinct from each other, and
   neither a rainbow.
6. **Lines and transformers need separate histograms.** 6,862 line conductor slots
   against 1,032 transformer ones puts them on incomparable count axes, and their
   loadings are rated on different physical quantities anyway. With one series per
   plot the legend goes: the title names it.
7. **The feeder head is an ideal source**, held at a fixed per-unit voltage (std
   5.6e-8), so its three phases coincide exactly. They are drawn in one linestyle and
   told apart by phase colour, overlapping and all; the bus name goes in the title,
   because it is long enough to push the legend off the figure. `head_bus=` follows a
   downstream bus instead.

Colour assignments were checked with the palette validator on the all-pairs list:
phases take categorical slots 1–3 (worst CVD ΔE 9.2, normal-vision ΔE 24.0), element
types slots 1–2. Aqua sits below 3:1 against the surface, so the relief rule applies —
every plot using it carries a legend rather than relying on colour alone.

## Where v1 leaves phase 2

v1 is complete as of 2026-09-04. What was deliberately deferred, and what already
exists to support it:

**QSTS (native OpenDSS time-stepping).** The layering was built for this from Task 4
onward: `results.py`, `violations.py`, `topology.py` and `plots.py` never touch the
solver — they read circuit state or consume frames — so they apply unchanged to a
native run. `config.model_dir(loadshapes=True)` already selects the model variant it
needs, and `circuit.PROPERTY_RENAMES` already patches that variant. Fuses were left out
of v1 specifically because a fuse is a time-overcurrent device: it only becomes
meaningful once there is a clock and control iterations. The natural shape is a second
driver alongside `solve_timeseries` that yields timestamps the same way.

**Battery dispatch.** SMART-DS ships none — see Known deviations — so a
`batteries_high` run models battery *presence*, not behaviour. Adding it is a real
scope item, not a fix. Two routes: `StorageController` objects injected through the
same patched-model mechanism as `PROPERTY_RENAMES`, or Python-driven `Storage.State`
and `kW` setpoints applied in the timestep loop alongside load and PV. The second fits
the existing design better and gives arbitrary dispatch logic, which is what a
self-consumption or peak-shaving study needs.

**DWC load injection**, the actual goal. This is why the Python-driven solver exists at
all: a DWC profile is computed, not shipped with the dataset, so it cannot come from a
loadshape. It enters exactly where PV setpoints do.

**Multi-feeder and annual runs.** Annual is memory-bound, not solver-bound: ~1.1 GB of
setpoint frames against 181 s of solve. Streaming the window in chunks is the fix, not
a faster binding.

**Multi-feeder now exists as a whole substation** (2026-10-01): `SubstationCase` and
`scripts/run_substation.py` solve a substation's own `Master.dss` — 69 kV source,
bank(s), regulators and every feeder — through the same `run.py` driver, with each
result labelled by the feeder that serves it. QSTS, battery dispatch and DWC injection
should therefore be built against `run.py` and accept either case. A substation peak
day already peaks at 1.8–2.5 GB of process memory, so the annual memory bound above
will bind sooner at this level. See [substation-level.md](substation-level.md).

**Headroom to work with.** The reference feeder has zero violations under ANSI Range A
*or* B across a full peak day, with loading peaking at 0.82 and voltages spanning
1.0015–1.0354 pu. That margin is what a charging load will consume, and it means early
DWC scenarios will need to be substantial before anything violates.

## Known deviations from NREL's published results

**The deviation scales with PV penetration. Accepted 2026-09-03; quantified across all
15 scenarios 2026-09-03.**

Without PV the library reproduces NREL **exactly**. With PV the gap grows with the
number of inverters, because SMART-DS was generated against a 2021 OpenDSS whose
InvControl volt-var dispatch has since changed:

| Scenario group | PV systems | circuit power | losses |
|---|---|---|---|
| `base` (no PV) | 0 | **+0.000%** | **−0.000%** |
| `solar_none_batteries_*` | 0 | −0.01 … −0.05% | −0.00 … −0.03% |
| `solar_low_*` | 83 | −0.06 … 0.00% | −0.03 … 0.00% |
| `solar_medium_*` | 347 | −0.10 … 0.00% | −0.02 … 0.00% |
| `solar_high_*` | 646 | +6.3 … +6.9% | −5.8% |
| `solar_extreme_*` | 844 | −106 … −119% | −8.9 … −9.0% |

At extreme penetration our PV produces 2,684 kW against a 2,600 kW load — the feeder
exports — while NREL reports it still importing 256–290 kW, implying their inverters
curtailed some 335 kW more than ours. **Results from the `solar_extreme_*` scenarios
should not be compared against NREL's published figures at all.**

The whole residual is inverter dispatch: disabling InvControl moves the high-solar
losses from −5.9% to −0.75%. No compatibility flag (`InvControl9611`) or
inverter-priority setting reconciles power and losses together. Everything else is
exact — byte-identical network files, and applied P and Q equal to what the QSTS
`mult`/`qmult` loadshapes would have applied to the last digit.

Guarded by `test_reproduces_summary_where_volt_var_does_not_interfere` (the four
low-PV scenarios, 0.5% tolerance) and
`test_volt_var_deviation_is_bounded_and_one_sided` (bounds the shortfall both ways, so
a fix or a regression both surface).

## Resolved decisions

- **Task 6 tolerances:** machine precision on customer power, 2% on losses.
  "Machine precision" is implemented as `rtol=1e-9`, not literal `eps`: summing ~2,000
  floats in a different order than NREL did makes bit-exact equality unachievable, while
  1e-9 is still ~4 orders tighter than any real modelling discrepancy.
- **`scripts/example.py` is deleted at Task 11.**
