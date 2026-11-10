# smartds-opendss
Load, solve, and extract results from SMART-DS circuits in OpenDSS.

## Repository layout

`src/smartds_opendss/` is the library; `scripts/` holds CLI entrypoints.

| Module | Role |
|---|---|
| `config.py` | `FeederCase` turns a feeder's identity into every path the library needs; `SubstationCase` does the same one level up and lists its feeders; `AnalysisConfig` defines common performance indices and their limits for operational analysis |
| `profiles.py` | Resolves each `Load` and `PVSystem` to the timeseries named in its `!yearly=` comment, and loads each distinct file once over a requested window |
| `circuit.py` | Owns the OpenDSS engine: loads a feeder, optionally adds new load, applies one timestep's setpoints, solves, advances |
| `attribution.py` | Labels every bus and element of a loaded circuit with the feeder that serves it, or `substation`; elements a study adds after loading are declared through `added` |
| `customers.py` | One row per residential building: bus, nodes and feeder. No engine |
| `results.py` | Extracts per-phase dataframes from a solved circuit. Agnostic to the solution method |
| `violations.py` | Performance index checks over circuit results. Pure functions, no engine |
| `topology.py` | The feeder as a `networkx` graph, for network plots and connectivity checks |
| `plots.py` | Four plot types as `(frame, ..., ax=None) -> Axes`. No engine, no file I/O, no `show()` |
| `run.py` | Drives one run end to end — shared flags, window, solve, output files and plots, the printed summary — for a `FeederCase` or a `SubstationCase`. The scripts are argparse over it; nothing in the library imports it |

## Usage

### Installation & Setup

To use it from another project, install a tagged release:

```
pip install "smartds-opendss @ git+https://git@github.com/HodgeLab/smartds-opendss@v1.0.0"
```

To develop it:

```
pip install -e ".[dev]"
```

To check formatting and run the tests before every push, turn on the hook once per
clone:

```
git config core.hooksPath .githooks
```

Point the library at your copy of the dataset:

```
export SMART_DS_ROOT=<your local path to SMART-DS dataset, e.g., ~/data/SMART-DS>
```

### Running

```
python scripts/run_feeder.py \
    --region SFO --subregion P31U \
    --scenario solar_high_batteries_none_timeseries \
    --substation p31uhs0_1247 --feeder p31uhs0_1247--p31udt6339 \
    --peak-day --output results/p31udt6339
```

Three ways to choose a window:

| Flag | Window |
|---|---|
| `--peak-snapshot` | the single timestamp `Summary_data.csv` reports as the peak |
| `--peak-day` | the calendar day containing it (96 steps) |
| `--start` / `--end` | anything, at the profiles' 15-minute resolution |

With `--output` it writes `bus_voltages.parquet`, `element_flows.parquet`,
`violations.csv` and eight plots; without it, a summary only. `--help` documents the rest.

To solve a whole substation as one circuit -- its 69 kV source, bank(s), regulators and
every feeder it serves -- drop `--feeder` and use `run_substation.py`:

```
python scripts/run_substation.py \
    --region SFO --subregion P31U \
    --scenario solar_high_batteries_none_timeseries \
    --substation p31uhs0_1247 --peak-day --output results/p31uhs0_1247
```

It takes the same windows, writes the same files, and adds a `feeder` column to all
three: the feeder that serves each bus and element, or `substation` for the bank and bus
work. The summary adds each bank's peak loading and reconciles against the substation's
own `Summary_data.csv`. A peak day measured 83 s and 1.8 GB on `p31uhs0_1247`, and
159 s and 2.5 GB on the largest P31U substation (`p31uhs11_1247`, 20,807 loads).
Reading profiles cold off an external drive can take longer than the solve itself.

`scripts/summarize_feeder.py` takes the same feeder flags and prints the network at a
glance, without solving: primary voltage, primary/secondary route length, load,
customer and bus counts, NREL's reported peak, and the substation transformer bank.

Tests:

```
pytest                       # everything the mounted dataset allows
pytest -m "not needs_data"   # pure logic only, no dataset required
```