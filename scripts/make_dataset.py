"""Regenerate data/banking_l1 from the pinned ServeLearnBench version and print its counts.

    python scripts/make_dataset.py [OUT_DIR]     (default: data/banking_l1)

The files in the repository were made with this script; running it again gives the same bytes.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roversi import dataset  # noqa: E402
from roversi.benchmark import Scenario  # noqa: E402


def main(argv):
    out = Path(argv[0]) if argv else ROOT / "data" / "banking_l1"
    scenario = Scenario("banking_l1")
    dataset.export(out, scenario)
    print(json.dumps(dataset.stats(dataset.rows(scenario)), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
