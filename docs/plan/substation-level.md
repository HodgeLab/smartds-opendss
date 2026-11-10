# Implementation Plan: substation-level simulation

## Overview

Load and solve one substation's `Master.dss` — the 69 kV source, the 69/12.47 kV bank,
its `RegControl`, substation-owned storage, and every feeder the substation serves —
with v1's Python-driven loop over the same three windows, through a new
`scripts/run_substation.py`.

A feeder model starts at an ideal 12.47 kV source on its head bus, so it cannot answer
the two questions this exists for:

- **(a)** substation bank loading and 69 kV head power;
- **(b)** feeder-to-feeder interaction through the shared bank and regulator — how load
  on one feeder moves voltages on its neighbours.

It lands before phase 2 so QSTS, battery dispatch and DWC injection are built once and
work at both levels.

## Confirmed scope (interview, 2026-09-30)

**In:** one substation `Master.dss`; v1's Python-driven sequential power flow;
`--peak-snapshot`, `--peak-day`, `--start`/`--end`; the same `bus_voltages.parquet`,
`element_flows.parquet`, `violations.csv` and plots as a feeder run, with a `feeder`
column added (substation-owned rows tagged `substation`); reconciliation against the
substation's own `analysis/Summary_data.csv`, failing loudly.

**Out:** the subregion `Full_Network` and 230 kV subtransmission; several substations at
once; QSTS, battery dispatch, DWC injection; a dedicated bank/regulator summary output;
new plot types; `summarize_feeder.py`.

**Constraint:** `run_feeder.py` and its reproduction of NREL's feeder figures are
unchanged. The full existing suite passes after every task.

## Dataset facts this plan depends on

Verified against `SFO/P31U` on 2026-09-30, `solar_high_batteries_high_timeseries`
unless noted:

- `opendss_no_loadshapes/<substation>/Master.dss` defines
  `Circuit.substation_<sub>_69` at **69 kV** and then redirects, relative to itself,
  the substation's own `LineCodes/Lines/Transformers/Regulators/Storage.dss` and each
  feeder subdirectory's `LineCodes/Lines/Transformers/Loads/Capacitors/Storage/PVSystems.dss`.
  It **does not** redirect the feeder `Master.dss` files, so no second circuit or
  voltage source is created.
- **Nothing is dropped.** On all 20 P31U substations, every file a feeder `Master.dss`
  redirects is also redirected by the substation `Master.dss`.
- All 20 substations ship the same top-level file set: `Buscoords`, `LineCodes`, `Lines`,
  `Master`, `Regulators`, `Storage`, `Transformers.dss`, plus `Intermediates.txt`.
  Substation-level `Lines.dss` holds ~30 lines (the bus work down to each feeder head);
  no substation owns a `Load` or `PVSystem`.
- **Substation-owned storage exists** — `p31uhs0_1247` sites three 1 MW / 2 MWh units on
  the 12.47 kV bus, `State=IDLING`, never dispatched. At `%IdlingkW=1` that is ~30 kW
  of idling draw no feeder run has ever seen.
- **The bank has a `RegControl`** (`winding=2`, `vreg=123.6`, `band≈2`, `ptratio=60`),
  which no feeder model contains.
- **No name collisions.** Zero `Load` names and zero `Line` names are declared in more
  than one feeder of the same substation, on any of the 20 substations.
- Substations serve 1–8 feeders and 118–20,807 loads (`p31uhs11_1247`); the reference
  substation `p31uhs0_1247` has 4 feeders and 8,717 loads.
- The substation `Buscoords.dss` (9,141 lines) covers the union of its feeders' (9,126)
  plus the substation's own buses.
- The single `EnergyMeter` sits on substation line `sb10_p31uhs0_1247_349`.
- `Set Voltagebases` includes 69.0 kV. It also differs by scenario: `base_timeseries`
  declares `[0.12, 0.208, 0.48, 7.2, 12.47, 69]`, `solar_high_*` adds `0.24`.
- The substation summary lives at `opendss/<substation>/analysis/Summary_data.csv`, same
  columns as the feeder one. `p31uhs0_1247` at `solar_high_batteries_high`: peak day 190
  15:45 (the same as its reference feeder), head 2,910.5 kW, losses 339.2 kW (11.65%),
  customer 20,168.2 kW.
- **The `analysis/` directory records no tap positions**, but it holds more reference
  data than v1 ever used. Checked on 2026-09-30:
  - `peak_voltages.csv` gives one per-unit voltage per bus at the peak, for all 9,124
    buses. That includes the regulated bus `sb10_p31uhs0_1247_node_10_7` at 1.02723 pu
    and the 69 kV side `node_10_6` at 0.99999 pu. Which per-phase reduction it uses
    (max, min, or first phase) is not stated and has to be established.
  - `de-energized_nodes.csv` lists the 14 buses NREL found de-energized behind open
    switches.
  - `peak_line_overloads.csv`, `peak_transformer_overloads.csv`,
    `peak_over_voltages.csv` and `peak_under_voltages.csv` list NREL's own violations at
    the peak.

## Architecture decisions

| Decision | Rationale |
|---|---|
| A sibling `SubstationCase` in `config.py`, not an optional `feeder` on `FeederCase` | An optional field would make every existing `FeederCase` path conditional. The sibling exposes the attributes the engine and profile layers actually use (`smart_ds_root`, `year`, `model_dir()`, `master_file`, `summary_file`, `load_data_dir`, `solar_data_dir`, `validate()`), and `feeders()` returns one `FeederCase` per subdirectory, so per-feeder paths are derived once, in one place |
| `circuit.prepare_model` copies the model tree recursively | The substation `Master.dss` redirects into feeder subdirectories. A feeder directory has no subdirectories, so for a feeder the copy is unchanged |
| Loads and PV setpoints are the union of each feeder's parsed files; a name found in two feeders raises | Center-tap partner detection stays per file, where it is correct. Collisions are zero today; if one ever appears, merging silently would hand one load another's profile |
| ~~Feeder attribution comes from the file that **declares** an element~~ **Revised in Task 6 (Rob, 2026-10-01): an element or bus is labelled with the feeder that *serves* it**, i.e. whose head reaches it through enabled elements | Declaration was the plan, and holds for almost everything, but SMART-DS draws many ties as an open switch followed by an *enabled* span, both declared by one feeder, with the span energized from the neighbour: 132 such elements across 19 of 20 substations. Labelling by declaration would credit a neighbour's voltages to the wrong feeder, which is exactly what question (b) asks about. Declared ownership is kept in `Attribution.ties` wherever it differs |
| `results.py` and `violations.py` are unchanged; the `feeder` column is joined on afterwards | `results.py` stays solver- and level-agnostic. `violations.csv` rows carry `(element_type, element)` (buses as `"Bus"`), which is enough to join the same map |
| The code shared by the two scripts moves into the library under `src/` before `run_substation.py` exists *(Rob, 2026-09-30)* | Both levels then run one implementation, and the substation acceptance test (Task 5) can call it directly rather than reaching into a script. `run_feeder.py` keeps its behaviour and CLI; its tests are the guard |

## Task list

### Phase 1: Foundation and the no-solve acceptance test

#### Task 1: `config.py` — `SubstationCase`  ✅ DONE
**Description:** A frozen `SubstationCase(smart_ds_root, year, region, subregion,
scenario, substation, version)` with the same path properties `FeederCase` has where
they make sense, plus `feeders()` → `tuple[FeederCase, ...]` discovered from the model
directory's subdirectories, and `validate()`.

**Acceptance criteria:**
- [x] Construction never touches the filesystem; paths are inspectable with the dataset unmounted
- [x] `master_file` and `summary_file` point at the substation level, not at any feeder — and `summary_file` equals `FeederCase.substation_summary_file`
- [x] `feeders()` returns every feeder subdirectory, sorted, as `FeederCase`s that validate
- [x] `validate()` names every missing path and fails when the substation has no feeder subdirectories
- [x] `FeederCase` is unchanged
- [x] *(added)* Feeders are matched on the `<substation>--` prefix, not taken as every subdirectory: the loadshape variant ships an `analysis/` directory at the substation level

**Verification:** `pytest tests/test_config.py`; `needs_data` test that `p31uhs0_1247` yields its 4 feeders.
**Dependencies:** None. **Scope:** S.

#### Task 2: `circuit.py` — load a substation  ✅ DONE
**Description:** `prepare_model` copies subdirectories; `load_feeder` accepts either
case. Load `p31uhs0_1247`, solve once at static `.dss` values, and characterise what the
engine sees.

**Acceptance criteria:**
- [x] The substation model loads in DSS C-API 0.14.5. No new property was rejected; `PROPERTY_RENAMES` is unchanged
- [x] Element counts equal the sum of the feeders' plus the substation's own (Loads, PVSystems, Storages, Lines, Transformers). Checked on all 20 P31U substations under `base_timeseries` and `solar_high_batteries_high`; one `Vsource` and one `EnergyMeter` on each
- [x] One snapshot solve converges; no bus has `kVBase == 0` (all 20 substations, both scenarios). The source bus carries the 69 kV base
- [x] The feeder cache is unchanged: a feeder directory has no subdirectories in the no-loadshapes variant, and the circuit/config/results suites pass
- [x] *(added)* `p31uhs0_1247` holds 9,138 buses: exactly `peak_voltages.csv`'s 9,124 plus the 14 in `de-energized_nodes.csv`

**Finding: a static solve is not a convergence test.** At `solar_high_batteries_high`,
5 of 20 substations (`p31uhs1`, `2`, `11`, `17`, `18`) exceed `maxcontroliter=50` at the
`.dss` files' static values, which are not an operating point. Every one of the 20
converges at its real peak setpoints (built ad hoc by unioning each feeder's refs, ahead
of Task 3), using 21–46 control iterations. The `needs_data` test solves statically only
on `p31uhs0_1247`, which converges either way; convergence at real setpoints is Task 3's
and Task 5's to assert. See Risk 7.

**Verification:** `pytest -m needs_data tests/test_circuit.py`
**Dependencies:** Task 1. **Scope:** S–M.

#### Task 3: Substation load-sum acceptance (HIGH RISK — fail fast)  ✅ DONE
**Description:** Union each feeder's `Loads.dss`/`PVSystems.dss` refs into one setpoint
set, and assert Σ load kW at the substation's reported peak equals its
`Total peak time real customer power (kW)`, res/com split included. No power flow.

**Acceptance criteria:**
- [x] Matches to `rtol=1e-9` on `p31uhs0_1247` and on one substation whose feeders carry commercial load. Observed error ≤7.5e-15 on customer power, residential and commercial, on both `p31uhs0_1247` (8,717 loads from 758 profiles) and `p31uhs15_1247` (8,658 from 1,059). Both carry both classes, so neither commercial check is `0 == 0`
- [x] A load or PV name declared in two feeders raises, compared case-insensitively as OpenDSS does
- [x] Setpoints cover exactly the circuit's Load and PVSystem list, asserted directly against the loaded reference substation

`profiles.load_refs(case)` / `pv_refs(case)` take either case; for a feeder they are
exactly `parse_loads` / `parse_pvsystems` on its own files.

**Not yet exercised:** both substations' reported peaks (9 July 15:45) coincide with
their feeders' peaks, so nothing here yet shows the substation summary using its *own*
peak timestamp where that differs from a feeder's.

**Verification:** `pytest -m needs_data tests/test_acceptance.py -k substation`
**Dependencies:** Tasks 1–2. **Scope:** S.

> ### Checkpoint A — reached
> - [x] Load sum reconciles against the substation `Summary_data.csv` (≤7.5e-15 on two substations)
> - [x] Full suite green after Tasks 1–3: 233 passed in 27 min, all 15 feeder scenarios included
> - [x] Review before solving (Rob, 2026-10-01: "Go to task 4")

### Phase 2: Shared run code, solve and reconcile

#### Task 4: Move the shared run code out of `run_feeder.py` into the library
**Description:** A behaviour-preserving refactor, with no substation code in it. What
moves, and where:

| From `run_feeder.py` | To | Why there |
|---|---|---|
| `engine_totals` | `results.py` | It reads the solved engine's state and nothing else, like every other function there |
| `de_energized_buses` | `topology.py` | It is a pure function of the graph `build_graph()` returns |
| `resolve_window`, `build_config`, `solve`, `write_plots`, the output writing and the printed summary with its `Summary_data.csv` reconciliation | a new `run.py` | Driving one run end to end is its own job. `plots.py` stays free of file I/O, and the layering stays top to bottom: `run.py` sits above everything and nothing imports it |

Anything that names a feeder (`case.feeder` in the summary, `load_feeder`'s EnergyMeter
message) is typed for either case, not special-cased. `run_feeder.py` reduces to argparse
plus building a `FeederCase`.

**Acceptance criteria:**
- [x] `run_feeder.py`'s CLI, printed summary and output files are unchanged: a `--peak-day` run on the reference feeder gives `assert_frame_equal(check_exact=True)` on both parquet frames (362,688 and 757,824 rows), a byte-identical `violations.csv`, and identical summary text with run time and output path masked. The one visible change is the `--help` group heading, `feeder:` → `location:`, because the same group now serves the substation script
- [x] Tests follow the functions to their new modules: window and config tests to `tests/test_run.py`, de-energized buses to `test_topology.py`. `test_run_feeder.py` keeps only what belongs to the script: its arguments and end-to-end runs
- [x] ~~The full suite passes~~ Revised (Rob, 2026-10-01): every pure test (183) plus the `needs_data` tests of the four files that reach the moved code — `test_run_feeder`, `test_run`, `test_topology`, `test_results` (19) — all pass. `test_acceptance.py` is ~27 min of the suite and calls `circuit`/`profiles`/`results` directly, never `run.py` or a script, so it cannot see this refactor. It last ran green at Checkpoint A; the full suite runs again at Task 5
- [x] README's module table lists `run.py`, and `SubstationCase` from Task 1

**As built:** `run.add_arguments(parser, identity=("--feeder",))` adds every shared flag
and slots the script's identity flags in after `--substation`, so the usage line is
unchanged; `run.parse_arguments` enforces the two checks argparse cannot express;
`run.run_case(case, args)` is everything `main()` used to do after building the case.
`solve` now takes refs from `profiles.load_refs` / `pv_refs`, so it already accepts a
`SubstationCase`. `summarise` prints a `substation` identity line for one, but the PV
deviation note still says "this feeder"; Task 7 owns the substation wording.

**Verification:** full `pytest`, plus the before/after diff above.
**Dependencies:** Checkpoint A. **Scope:** M.

#### Task 5: Full substation acceptance against `Summary_data.csv` and `peak_voltages.csv`  ✅ DONE
**Description:** Peak-day run through `run.py`. Compare head power and losses at the peak
step against the substation summary, across scenarios, and every bus voltage against
`peak_voltages.csv`.

**Acceptance criteria:**
- [x] `base_timeseries`: head power and losses match to the printed digits, as the feeder level does. True on `p31uhs0_1247` and on `p31uhs11_1247`
- [x] Power identity `head = load + storage − PV + losses` holds, with substation storage included (residual ≤1.1e-5 relative)
- [x] Across all 15 scenarios the deviation is diagnosed, not tolerated. See *Findings* below: it follows the feeder pattern without PV, but at high PV a regulator settling on a different tap amplifies it, which the feeder level could not show
- [x] Per-bus voltages at the peak match `peak_voltages.csv`. **That file is the phase mean**: it matches to 3.6e-9 pu, while max, min and first phase are each ~3e-4 off at the median bus. The regulated bus matches on its own, so the tap does too (tap 6 at `p31uhs0_1247`; taps 6 and 9 on the two banks of `p31uhs11_1247`)
- [x] `implausible_voltage_bases()` is empty; `build_graph()` passes; the de-energized islands equal `de-energized_nodes.csv` exactly, in all 15 scenarios
- [x] Wall time and peak memory for a peak day: `p31uhs0_1247` 83 s / 1.8 GB; `p31uhs11_1247` (20,807 loads, `solar_high_batteries_high`) 159 s / 2.5 GB, with all 96 steps converged. Profile reads off the external drive dominate a cold run, not the solve

**Findings (2026-10-01).** Snapshot reconciliation at `p31uhs0_1247`, all 15 scenarios:

| Scenarios | PV | Head power | Losses | Worst bus \|Δv\| | Tap |
|---|---|---|---|---|---|
| `base`, `solar_low_batteries_none`, `solar_medium_batteries_none` | 0 / 397 / 1,538 | ±0.000% | ±0.000% | ≤3.6e-9 | 6 |
| the same with batteries, `solar_none_batteries_*` | ≤1,538 | −0.001 to −0.041% | −0.001 to −0.011% | ≤2.4e-5 | 6 |
| `solar_high_*` | 2,861 | +4.3 to +4.8% | −4.3% | 6.4e-2 | 5 |
| `solar_extreme_*` | 3,740 | NREL imports ~0.4 MW, we export ~2.2 MW | −1.7 to −1.9% | 8.8e-2 | 4 |

- **Snapshot and peak day agree to within the solver tolerance.** At the peak both hold tap 6 and the same six capacitor states. The peak-day run is −0.002% / −0.003% off where the snapshot is exact, because it starts from the previous step's solution and stops at the default 1e-4 pu criterion at a different point. At `set tolerance=1e-8` both converge to 20,796.23 kW, 0.0017% below NREL's printed 20,796.58: NREL's number is itself a default-tolerance answer. The library keeps the default tolerance, which is what NREL ran.
- **At high PV a regulator amplifies the inverter deviation.** Inverter dispatch moves the voltage a bank regulator sees, and it can settle on a different tap. At `p31uhs0_1247` the median bus gap is 9e-4 pu; the worst (0.064 pu) is one PV secondary, `p31ulv38104`, behind a line NREL's own `peak_line_overloads.csv` lists at 150%. At `p31uhs11_1247` (`solar_high_batteries_high`) bank `trans_263`'s regulated bus sits 0.0078 pu (~1.25 steps) above NREL's, and its three feeders inherit that offset: median gap 1.05e-2 pu, head +9.8%, losses −10.1%. NREL's own value there (1.01905) is *below* the regulator's band (~1.0217–1.0383), so their regulator was not settled at that instant. Without PV the same substation matches exactly, both regulators included. Rob (2026-10-01): high and extreme PV are probably regulator- or control-based; not pursued further now.
- **`solar_extreme` is open.** We export ~2.2 MW where NREL imports ~0.4 MW: a 2.6 MW gap, 13% of customer load, the same in all three battery variants, and the opposite direction to `solar_high`'s gap.

**Tests:** low-PV scenarios on head power, losses, the power balance, every bus voltage
(within the 1e-4 pu solver tolerance) and the islands; the phase-mean reduction; peak
day against snapshot; `p31uhs11_1247` on `base_timeseries` with both regulated buses; a
v1-style losses guard at high PV (3–15% short); convergence and the power balance only
at `solar_extreme`. No voltage is compared at high or extreme PV: a bound would encode
which substation was sampled. Full suite: 242 passed. The background run hit its time
limit inside `test_violations.py` after 239 passes, and that file was re-run alone (19
passed).

**Verification:** `pytest -m needs_data tests/test_acceptance.py -k substation`
**Dependencies:** Task 4. **Scope:** M.

#### Task 6: Feeder attribution  ✅ DONE
**Description:** Label every Line, Transformer and bus with the feeder that serves it,
or `substation`, in a new `attribution.py`, plus `feeder_column(frame, attribution)`
to put that label on any results or violations frame.

**Acceptance criteria:**
- [x] Every row of `bus_voltages`, `element_flows` and `violations` gets exactly one `feeder`; an unlabelled row raises
- [x] The bank and substation bus work read `substation`; each feeder head bus reads its feeder. A head is found as the one bus where the substation's enabled elements meet that feeder's own, which must be exactly one
- [x] A bus claimed by two feeders is examined, not just rejected (Rob's review): only a bus that two feeder heads reach through **enabled** elements raises. That never happens in SFO/P31U. Every two-feeder claim found there is a tie
- [x] Against each feeder's own model, every difference is explained, across all 20 substations (below)

**As built.** The rules, in order:
1. The substation's elements, and the buses only they reach, are `substation`.
2. Everything a feeder head reaches through enabled feeder elements belongs to that feeder.
3. What no head reaches is de-energized. It keeps the declarer of the enabled elements touching it, or failing those, of the disabled ones.
4. Disabled elements keep their declarer.

**Findings (2026-10-01):**
- **Ties are drawn three ways in SFO/P31U, two of which defeat a declaration-only rule:**
  - an open switch on its own;
  - an open switch followed by an enabled span energized from the neighbour (`elbswitch(r:p31udt8316-p31udt8969)` → `l(r:p31udt8316-p31udt8969)`, served by `p31udt6346`). These 132 elements across 19 substations made 9 of the 20 raise under the first rule;
  - a dead span between two open switches declared by *different* feeders (`padswitch …94916` in `p31udt8703`, span and `padswitch …94917` in `p31udt8316`). This made 6 raise under the second rule.
- **Against each feeder's own model**, over all 20 substations: 34 buses leave the feeder whose model holds them, 17 of them held by both neighbours' models, and 17 join a feeder whose model lacks them, every one through a span the neighbour declared. None moves to or from `substation`. Ties (served ≠ declared): 17.
- **A bus touched only by a disabled element does not exist in the engine**, in either model. A first version labelled such buses by walking disabled elements' terminals, inventing 18 buses no result can contain. Attribution now covers exactly `Circuit.AllBusNames()`.

**Verification:** `pytest tests/test_attribution.py`: a synthetic substation with every
tie shape (11 pure tests), and all 20 P31U substations plus labelled results on the
reference substation (`needs_data`).

### Phase 3: Entrypoint and docs

#### Task 7: `scripts/run_substation.py`  ✅ DONE
**Description:** Argparse plus building a `SubstationCase`, over `run.py`. The same flags
as `run_feeder.py` minus `--feeder`, the same windows, outputs and plots, a summary
reconciled against the substation's `Summary_data.csv`, and bank loading in the printed
summary.

**Acceptance criteria:**
- [x] `--peak-snapshot`, `--peak-day` and `--start/--end` all run on `p31uhs0_1247`
- [x] Output files carry the `feeder` column; plots render (all 8, the map spanning the whole substation)
- [x] Storage, islands and the PV-deviation note are reported the same way as for a feeder; the note names the substation and points at this plan, not v1's ~6% figure
- [x] `run_feeder.py`'s behaviour is unchanged and its tests pass

**As built:** `run.run_case` attributes a `SubstationCase` while its solved circuit is
still loaded and adds `feeder` to all three frames before anything is written; a feeder
run's frames are untouched. The summary prints one `bank` line per substation
transformer: its **maximum** loading over the window, against `normhkVA`, and when. That
is a deliberate change from "at the peak step": a window that misses the reported peak
still says how close the bank came, and for `--peak-snapshot` the two are the same. At
`solar_high_batteries_high`'s peak the reference bank carries 3,826 kVA of 44,000
(OpenDSS's `normhkVA` default, 110% of the 40 MVA nameplate): 0.087.

#### Task 8: Documentation  ✅ DONE
**Description:** README (layout, running, new dataset gotchas), this plan's findings,
and a note in `v1-library.md`'s phase-2 handoff that both levels now exist.

**As built:** the README gains `run_substation.py` under *Running*, `attribution.py`
and `run.py` in the module table, five substation-level gotchas (a substation is more
than its feeders; switch-plus-span ties; buses that only a disabled element touches
do not exist; `peak_voltages.csv` is the phase mean; a static solve is not a
convergence test), and the substation half of *Known deviation*. `v1-library.md`'s
handoff now says multi-feeder exists as a whole substation, and that phase 2 should
build against `run.py` and accept either case.

## Status (2026-10-01)

All eight tasks are done on `feature/substation-level`. What stays open:

- **`solar_extreme` at the substation level** exports ~2.2 MW where NREL imports
  ~0.4 MW. Probably regulator- or control-based, like `solar_high` (Rob); not run down.
- **NREL's regulator below its own band** on `p31uhs11_1247` bank `trans_263` at
  `solar_high_batteries_high` (1.01905 against a ~1.0217 lower edge). Explaining it would
  need NREL's control timing, i.e. a QSTS run.
- **A substation whose reported peak differs from its feeders'** has not been exercised;
  both substations checked peak at the same 15:45 as their feeders.
- **Only P31U was surveyed** for tie shapes, bank counts and convergence; other
  subregions may draw ties another way, and attribution raises rather than guesses if so.

## Risks and mitigations

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | ~~**Regulator tap state.**~~ **Resolved without PV, real at high PV (Task 5).** Snapshot and peak day reach the same tap as NREL on `base_timeseries`, on one bank and on two. At high PV inverter dispatch moves the regulator a tap away; see Task 5 *Findings*. Original framing: NREL's summary comes from a yearly QSTS, where taps carry history into 15:45. A `--peak-snapshot` run starts from neutral taps. `Set mode=snapshot` resolves controls within one solve, so it may land on a different, equally valid tap | Medium — head power and losses at the peak | The `analysis/` directory records no taps, but `peak_voltages.csv` gives NREL's regulated-bus voltage (1.02723 pu on `p31uhs0_1247`). One tap step is 0.00625 pu at the OpenDSS default. If `base_timeseries` voltages otherwise agree much more closely than that, which is expected given it matches power and losses to the printed digits but not yet shown, matching that voltage pins the tap. At high PV the volt-var deviation may blur this, so the check is made without PV first. Reconcile on `--peak-day` first (taps settle through the morning), then compare the snapshot. If they differ, record that rather than tolerating it |
| 2 | **Substation-owned storage** was never in any feeder run | Low | Included in `engine_totals` automatically (it iterates all Storages); asserted in the Task 4 power identity |
| 3 | **Scale.** Up to ~20k loads and ~10× the element count of a feeder. v1's element-flow extraction is one FFI call per element per step | Medium — peak day may be slow or memory-heavy | Measured in Task 4 before optimising anything |
| 4 | **Ties within the substation.** A tie between two of its feeders was an island in both feeder models. Here both ends are energized from their own feeders, so the islands should shrink to ties that leave the substation | Low — but a changed island count is a finding | Asserted in Task 4 |
| 5 | **Distance is measured from the substation meter.** Buses upstream of it (69 kV side, bank) read 0 km, and feeder distances now include the bus work | Low | Noted in the README; profile plots remain correct |
| 7 | **Little control-iteration headroom.** `Master.dss` sets `maxcontroliter=50`, and at the peak on `solar_high_batteries_high` the 20 substations use 21–46 control iterations. At the `.dss` files' static values `p31uhs11_1247` exceeds the limit outright, though that is not a real operating point | Medium — one step of a long window could fail to converge | `solve_timeseries` already raises on non-convergence. If it happens, find which controller is cycling (bank `RegControl`, `CapControl`s, or `InvControl`s) rather than raising the limit. **Task 5:** a full peak day on the largest substation at `solar_high_batteries_high` converged at every step |
| 6 | **Summing feeder summaries is not the substation summary.** Each feeder's peak time is its own, and the bank adds losses | Low | Reconcile only against the substation's own `Summary_data.csv` |
