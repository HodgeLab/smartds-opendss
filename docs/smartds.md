# SMART-DS
SMART-DS is a synthetic, realistic, large-scale distribution system dataset.
See the [official website](https://www.nlr.gov/grid/smart-ds) or the [submission on the Open Energy 
Data Initiative](https://data.openei.org/submissions/2981).

## Downloading SMART-DS files
OEDI provides several jupyter notebooks with examples for accessing OEDI data lakes (see 
[here](https://github.com/openEDI/open-data-access-tools/tree/master/examples)).
Follow these examples to deploy the data lake in your own S3 bucket.

Alternatively, you may download the files locally. See 
[here](https://docs.aws.amazon.com/AmazonS3/latest/userguide/download-objects.html).

As an example, the following command will download the 2018 timeseries scenarios (excluding the 
`cyme_profiles` directory) for the P13U region of the SFO dataset to a directory in `~/Downloads`.

```
DATA_LAKE_PATH_TO_DOWNLOAD=SMART-DS/v1.0/2018/SFO/P13U
aws s3 cp s3://oedi-data-lake/${DATA_LAKE_PATH_TO_DOWNLOAD} \
    ~/Downloads/${DATA_LAKE_PATH_TO_DOWNLOAD} --recursive --exclude "cyme_profiles/*"
```

To download files on the Alpine high-performance computer, set up `rclone` by following the
instructions 
[here](https://curc.readthedocs.io/en/latest/compute/data-transfer.html#how-to-use-rclone-with-curc),
and then run the following command:

```
DATA_LAKE_PATH_TO_DOWNLOAD=SMART-DS/v1.0/2018/SFO/P13U
LOCAL_PATH=/scratch/alpine/rost5691
rclone copy remote:oedi-data-lake/${DATA_LAKE_PATH_TO_DOWNLOAD} ${LOCAL_PATH}/${DATA_LAKE_PATH_TO_DOWNLOAD} --exclude-if-present "cyme_profiles"
```

## Working with SMART-DS: things to know

- **The dataset does not load in a current OpenDSS.** It uses two property names DSS
  C-API 0.14.5 rejects: `kvarlimit` (now `kvarMax`) and `VV_RefReactivePower` (now
  `RefReactivePower`). `circuit.py` patches copies into a local cache; the dataset is
  never modified
- **Profiles are 15-minute, and two clocks disagree.** `load_data/*.parquet` labels an
  interval by its **end**; `solar_data/*.csv` and `Summary_data.csv` label it by its
  **start**. `profiles.py` normalises everything to interval-beginning.
- **`Summary_data.csv`'s day-of-year is 1-indexed.** Day 190 of 2018 is 9 July.
- **`Total peak time circuit power` is measured at the source** — load, plus losses, less
  generation, measured at the circuit's source: the feeder head in a feeder's summary,
  the 69 kV side of the bank in a substation's.
- **Scenarios differ structurally.** `base_timeseries` ships no `PVSystems.dss` at all;
  `solar_none_*` ships storage but no PV.
- **Batteries are sited and sized but never dispatched.** SMART-DS's own documentation
  is explicit: *"Timeseries dispatch of batteries is not presently included in the
  datasets."* Every unit is `State=IDLING` with no loadshape and no controller, in both
  model variants, in the CYME source, and at the substation level. OpenDSS defaults
  (`DispMode=Default`, both triggers 0) mean nothing moves them. **A `batteries_high`
  run models battery *presence*, not battery *behaviour*** — supplying a dispatch is the
  user's job. Both run scripts say so in their summary whenever storage is present.
- **Battery idling is not free.** Batteries in `State=IDLING` draw `%IdlingkW=1` of
  `kWRated`, which adds to the circuit like any other load.
- **Commercial load profiles store `Time` as an unparseable string**
  (`2018-01-01 00:15:00:00`); residential ones store a real `datetime64`.
- **A transformer's `NormalAmps` is referred to winding one.** Using it on a
  low-voltage winding inflates loading by the turns ratio. Transformer loading is
  apparent power over `normhkVA`/`emerghkVA`.
- **A line's emergency rating is not data.** SMART-DS linecodes set `normamps` and
  never `emergamps`, so every line gets OpenDSS's default `EmergAmps=600`, whatever
  the conductor. On a line rated above 600 A that is *below* the normal rating: on
  `SFO/P15U` `p15uhs0_1247`, 61 lines, including the substation's breakers and bus
  work (1,200–1,500 A normal), read as emergency overloads at 0.93–0.97 of their
  normal rating under the default `AnalysisConfig`. Check lines against normal
  ratings only: `AnalysisConfig(emergency_loading_limit=float("inf"))`.
- **A missing voltage base does not read as zero.** `Calcvoltagebases` assigns the
  *nearest declared* base, so a 277 V bus can silently be measured against 7.2 kV.
  `results.implausible_voltage_bases()` catches it after a solve.
- **Center-tap loads appear as two 120 V legs sharing one building profile**, so each
  takes half -- but only when its partner leg actually exists.
- **Most feeders ship normally-open tie switches, declared `enabled=n`** — 51 of 67
  `P30U` and 59 of 73 `P31U` feeders have at least one. OpenDSS allocates no `NodeRef`
  for an element that is out of the circuit, so `CktElement.NodeOrder()` on one raises
  *"Nodes are not initialized. Try solving the system first."* (#15013): an error about
  the element, not about the solution. `results.capture_topology()` excludes them and
  names them in `Topology.disabled`. Whatever lies beyond an open tie is de-energized
  and solves to exactly 0 pu — `topology.build_graph()` records those buses in
  `graph.graph["de_energized_islands"]` instead of raising, and the run scripts keep
  them out of the voltage results and say so. On `p30udt7863` they would otherwise
  be the only violations a healthy feeder reports: 576 undervoltage rows over a peak
  day, plus a false wrong-voltage-base warning, since `Calcvoltagebases` gives a bus at
  0 V the nearest declared base. That base can be absurd: on `p15udt508` a 3-phase
  1033 kcmil primary span behind a tie reads 120 V, so classifying lines by voltage
  base must leave the islands out.
- **A feeder model has no substation transformer.** All 626 feeder `Master.dss` files
  in SFO's `base_timeseries` start at an ideal 12.47 kV source on the feeder-head bus.
  The 69/12.47 kV bank is in the substation's own `Transformers.dss`, one directory up,
  and is shared by every feeder under that substation. `run_substation.py` solves the
  substation's own `Master.dss`, which starts at a 69 kV source and includes it.
- **A substation is more than its feeders.** Its `Master.dss` redirects into each
  feeder's directory and adds the substation's own bus work and bank(s), each under a
  `RegControl` — `p31uhs11_1247` has two — plus, in the battery scenarios, its own
  storage: `p31uhs0_1247` sites three idle 1 MW units on its 12.47 kV bus. None of it
  appears in any feeder model.
- **Many ties are an open switch followed by an *enabled* span**, both declared by one
  feeder, with the span energized from the neighbour at its far end — 132 such elements
  across 19 of the 20 `P31U` substations. Some ties put an open switch at each end, one
  declared by each feeder, around a dead span. So the directory that declares an element
  is not always the feeder that serves it. `attribution.py` labels each bus and element
  with the feeder that serves it, and keeps the declared owner wherever the two differ.
- **Some feeders have single-phase line regulators** (none in `P15U`;
  `p28uhs5_1247--p28udt7557` has one): a 1:1 `Transformer` spliced in at the end of a
  span on one phase, under a `RegControl`. Its `PTPhase=1` is the winding's first
  *conductor* — node 2 on a regulator connected to `bus.2` — not bus node 1.
- **A bus touched only by a disabled element does not exist in the engine** — it is
  absent from `Circuit.AllBusNames()` in feeder and substation models alike. The far end
  of a tie to another substation is one; nothing can or should report on it.
- **A substation's `analysis/` directory holds more than `Summary_data.csv`.**
  `peak_voltages.csv` gives one voltage per bus at the peak, and it is the **mean over
  the bus's phases** — it matches that to ~1e-9 pu, while the maximum, minimum and first
  phase are each ~3e-4 off. `de-energized_nodes.csv` lists the buses behind open
  switches. Neither records tap positions.
- **A solve at the `.dss` files' static values is not a convergence test.** Five of the
  20 `P31U` substations exceed `maxcontroliter=50` there at `solar_high_batteries_high`;
  every one converges at its real peak setpoints, using 21–46 control iterations.
- **Without PV this library reproduces NREL's results exactly** — `base_timeseries` matches both
circuit power and losses to the printed digits. With PV a gap opens that grows with the
number of inverters.
The cause is likely attributed to SMART-DS being generated against a 2021 OpenDSS whose volt-var dispatch has since changed.
Deviations on `P31U` are:

| Scenario group | PV systems | circuit power | losses |
|---|---|---|---|
| `base`, `solar_none_*` | 0 | ≤0.05% | ≤0.03% |
| `solar_low_*` | 83 | ≤0.06% | ≤0.03% |
| `solar_medium_*` | 347 | ≤0.10% | ≤0.02% |
| `solar_high_*` | 646 | ~6.9% | ~5.9% |
| `solar_extreme_*` | 844 | >100% | ~9% |

The residual is entirely inverter dispatch: disabling `InvControl` moves high-solar
losses from −5.9% to −0.75%. 
