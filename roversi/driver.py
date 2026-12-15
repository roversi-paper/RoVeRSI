"""The serving stream: batches of each window, then the window's held-out test."""
from pathlib import Path
import statistics

from . import harness, method
from .store import read, write


def run(root, scenario=None, services=None, stop_after=None):
    """Run (or resume) the run in `root`. Batches already finished are read back, not rerun.
    Returns the summary, or None when stopped after `stop_after` batches."""
    root = Path(root)
    manifest, scenario, services = harness.open_run(root, scenario, services)
    cfg = manifest["config"]
    work = harness.Run(root, manifest, scenario, services)
    state, position, windows = method.initial_state(), 0, {}
    try:
        for window in manifest["windows"]:
            tasks = scenario.serving_in(window)
            blocks = [tasks[i:i + cfg["batch_size"]] for i in range(0, len(tasks), cfg["batch_size"])]
            for k, block in enumerate(blocks, 1):
                if stop_after is not None and position >= stop_after:
                    return None
                position += 1
                bdir = root / "stream" / f"w{window}" / f"b{k:02d}"
                if (bdir / "state-after.json").exists():
                    state = read(bdir / "state-after.json")
                    continue
                state, report, scores, rewards = method.batch(work, bdir, block, position, state)
                harness.log(root, (
                    f"W{window} b{k:02d} (#{position}): feedback {statistics.mean(scores['main'].values()):.2f} "
                    f"reward {statistics.mean(rewards['main'].values()):.2f} | removed {report['removed']} "
                    f"merged {report['merged']} rejected {report['rejected']} expired {report['expired']} "
                    f"opened {report['opened']} | rules {report['components']}"))
            if stop_after is not None and position >= stop_after:
                return None   # the window's held-out test runs when the run continues
            summary = harness.evaluate_window(work, state["components"], window)
            windows[str(window)] = {k: v for k, v in summary.items() if k != "rows"}
            harness.log(root, f"W{window} test: " + " | ".join(
                f"{cat} {summary[cat]:.3f} (n={summary['n_' + cat]})"
                for cat in ("hidden", "fully_specified") if cat in summary) + f" | {len(summary['rules'])} rules")
    finally:
        work.close()
    result = {"windows": windows, "state": state}
    write(root / "summary.json", result)
    return result
