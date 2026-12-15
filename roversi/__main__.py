"""RoVeRSI on ServeLearnBench: prepare, run and score runs.

  python -m roversi prepare RUN_DIR --config configs/roversi-systematic30.json
  python -m roversi run RUN_DIR [--stop-after N]
  python -m roversi score RUN_DIR [RUN_DIR ...]

`run` resumes an interrupted run: finished batches and cached episodes are never rerun. On an
infrastructure error it stops with exit code 3 and nothing of the current batch is finalized; run the
same command again. A usage error (a missing setting, a bad configuration, an existing or unfinished
run) exits with code 2.
"""
import argparse
import json
import sys

from . import score
from .store import read


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m roversi", description=__doc__.split("\n\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="create a run: configuration and replaced feedback references")
    p.add_argument("run_dir")
    p.add_argument("--config", help="JSON file with configuration overrides (default: the reported configuration)")
    p = sub.add_parser("run", help="run or resume a prepared run")
    p.add_argument("run_dir")
    p.add_argument("--stop-after", type=_count, default=None, help="stop after this many batches (smoke test)")
    p = sub.add_parser("score", help="held-out and online results of finished runs")
    p.add_argument("run_dirs", nargs="+")
    args = parser.parse_args(argv)
    try:
        return {"prepare": _prepare, "run": _run, "score": _score}[args.command](args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


class UsageError(Exception):
    pass


def _usage(function, *args):
    """Setup steps: a missing or bad file, configuration or setting is the user's to fix."""
    from .harness import SetupError
    try:
        return function(*args)
    except (FileExistsError, FileNotFoundError, ValueError, SetupError) as exc:
        raise UsageError(str(exc)) from exc


def _count(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def _score(args):
    print(_usage(score.table, args.run_dirs))
    return 0


def _prepare(args):
    from . import harness   # needs ServeLearnBench
    overrides = _usage(read, args.config) if args.config else {}
    manifest = _usage(harness.prepare, args.run_dir, overrides)
    print(json.dumps({"run": args.run_dir, "condition": manifest["config"]["condition"],
                      "replaced_references": manifest["noise"]["replaced"]}))
    return 0


def _run(args):
    from . import driver, harness   # needs ServeLearnBench
    _, scenario, services = _usage(harness.open_run, args.run_dir)
    try:
        summary = driver.run(args.run_dir, scenario, services, stop_after=args.stop_after)
    except harness.Pause as exc:
        print(f"paused: {exc}. Run the same command again to resume.", file=sys.stderr)
        return 3
    if summary is None:
        print(f"stopped after {args.stop_after} batches")
    else:
        print(score.table([args.run_dir]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
