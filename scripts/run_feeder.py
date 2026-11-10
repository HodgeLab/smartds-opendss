#!/usr/bin/env python3
"""Run a power flow over one SMART-DS feeder and write results, violations and plots.

Three ways to choose the window:

    --peak-snapshot      the single timestamp Summary_data.csv reports as the peak
    --peak-day           the calendar day containing that timestamp (96 steps)
    --start / --end      any window, at the profiles' 15-minute resolution

With no --output the run prints a summary and writes nothing.

Examples
--------
    run_feeder.py --region SFO --subregion P31U \\
        --scenario solar_high_batteries_none_timeseries \\
        --substation p31uhs0_1247 --feeder p31uhs0_1247--p31udt6339 \\
        --peak-snapshot

    run_feeder.py ... --peak-day --output results/p31udt6339
"""

from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # a batch run has no display attached

from smartds_opendss import run  # noqa: E402
from smartds_opendss.config import FeederCase  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_arguments(parser, identity=("--feeder",))
    return run.parse_arguments(parser, argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    case = FeederCase(
        smart_ds_root=args.root,
        year=args.year,
        region=args.region,
        subregion=args.subregion,
        scenario=args.scenario,
        substation=args.substation,
        feeder=args.feeder,
        version=args.version,
    )
    return run.run_case(case, args)


if __name__ == "__main__":
    sys.exit(main())
