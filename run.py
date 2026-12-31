"""Run reproducible experiment suites from a source checkout."""

import argparse
import os
import runpy
from pathlib import Path

SUITES = {
    "four": ["reproduce", "compare", "plot_compare"],
    "screen": ["ideal"],
    "finite": ["finite", "plot_gbd"],
    "structured": ["thirtytwo"],
    "stress": ["stress"],
    "gbd": ["gbd"],
    "diagnostic": ["algorithm1"],
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[*SUITES, "all"])
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    os.chdir(args.out)
    os.environ.setdefault("MPLBACKEND", "Agg")
    print("Writing to", Path.cwd(), flush=True)
    for key, modules in SUITES.items():
        if args.suite == key or (args.suite == "all" and key != "diagnostic"):
            for mod in modules:
                print("Running", mod, flush=True)
                runpy.run_module("irs_gbd." + mod, run_name="__main__")
