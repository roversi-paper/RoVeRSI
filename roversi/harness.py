"""Run harness: the run manifest, cached episodes, and the held-out test of each window.

  - `prepare` writes the manifest: the configuration and the replaced serving references, fixed (by
    hash) before any episode runs;
  - `Run` executes episodes and caches each one on disk; an episode on disk is never run again, so an
    interrupted run resumes where it stopped;
  - `evaluate_window` runs a window's held-out test tasks with the agent's rules at the end of that
    window, scored against the official reference.
Every score the method sees while learning is feedback against the (possibly replaced) serving
reference. Test tasks are always scored against the official reference and never reach the method.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import threading
import time

from . import __version__, feedback
from .config import config
from .guidance import render
from .store import read, sha256, utc, write

RUN_FORMAT = "roversi-run-v1"


class SetupError(RuntimeError):
    """A setting the user has to provide is missing (for example the OpenAI API key)."""


class Pause(RuntimeError):
    """An infrastructure error (an episode or a learner call failed after its retries). Nothing of the
    current batch is finalized; run the same command again to resume."""


def log(root, line):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {line}", flush=True)
    with open(Path(root) / "run.log", "a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {line}\n")


def load_scenario(name):
    from .benchmark import Scenario
    return Scenario(name)


def make_services(scenario, cfg):
    from .benchmark import Services
    return Services(scenario, cfg)


def prepare(root, cfg, scenario=None):
    """Write the manifest of a new run: configuration, serving stream and replaced references."""
    root = Path(root)
    if (root / "manifest.json").exists():
        raise FileExistsError(f"{root} already holds a run")
    cfg = config(cfg)
    if scenario is None:
        scenario = load_scenario(cfg["scenario"])
    refs = feedback.references(scenario.serving, cfg["condition"], cfg["noise_seed"], cfg["noise_rate"])
    by_window = {}
    for task in scenario.serving:
        entry = by_window.setdefault(str(task.z["window"]), {"serving": 0, "replaced": 0})
        entry["serving"] += 1
        entry["replaced"] += task.task_id in refs
    manifest = {
        "format": RUN_FORMAT, "roversi_version": __version__, "created_at": utc(),
        "scenario": scenario.name, "config": cfg, "windows": scenario.windows,
        "serving": [t.task_id for t in scenario.serving], "references": refs,
        "noise": {"condition": cfg["condition"], "rate": cfg["noise_rate"], "replaced": len(refs),
                  "by_window": by_window,
                  "wrong_policy": feedback.WRONG_POLICY if cfg["condition"] == "systematic" else None},
    }
    write(root / "manifest.json", manifest)
    return manifest


def open_run(root, scenario=None, services=None):
    """(manifest, scenario, services) of a prepared run; the serving stream must be unchanged."""
    manifest = read(Path(root) / "manifest.json")
    if manifest.get("format") != RUN_FORMAT:
        raise ValueError(f"{root}: not a {RUN_FORMAT} run")
    config(manifest["config"])
    if scenario is None:
        scenario = load_scenario(manifest["scenario"])
    if [t.task_id for t in scenario.serving] != manifest["serving"]:
        raise ValueError("the scenario's serving stream differs from the one the run was prepared with")
    if services is None:
        services = make_services(scenario, manifest["config"])
    return manifest, scenario, services


class Run:
    """The episodes of one run, each cached at its own path."""

    def __init__(self, root, manifest, scenario, services):
        self.root, self.manifest, self.cfg = Path(root), manifest, manifest["config"]
        self.scenario, self.services = scenario, services
        self.refs = manifest["references"]
        self.pool = ThreadPoolExecutor(max_workers=self.cfg["workers"])
        self._inflight, self._lock = {}, threading.Lock()

    def close(self):
        self.pool.shutdown(wait=True)

    def job(self, path, task, extra_system, serving=True):
        """One episode, cached at `path`. A serving task is scored against its replaced reference if
        it has one; a test task (serving=False) always against the official one. A failure is
        returned as {"error"} and not cached, so a rerun retries it."""
        path = Path(path)
        if path.exists():
            return read(path)
        given = self.refs.get(task.task_id, {}).get("given") if serving else None
        attempts, last = self.cfg["episode_attempts"], None
        for attempt in range(attempts):
            try:
                result = self.services.episode(task, extra_system, given)
                break
            except Exception as exc:  # noqa: BLE001  (any infrastructure failure)
                last = exc
                if attempt + 1 < attempts:
                    time.sleep(min(20 * (attempt + 1), 60))
        else:
            return {"error": f"{type(last).__name__}: {str(last)[:300]}", "task_id": task.task_id}
        result = {**result, "task_id": task.task_id, "given": given, "extra_sha256": sha256(extra_system)}
        write(path, result)
        return result

    def submit(self, path, task, extra_system, serving=True):
        """Future of `job`; a job already in flight for the same path is shared, not run twice."""
        key = str(Path(path))
        with self._lock:
            future = self._inflight.get(key)
            if future is None or future.done():
                future = self.pool.submit(self.job, path, task, extra_system, serving)
                self._inflight[key] = future
            return future


def evaluate_window(run, rules, window):
    """The held-out test of `window` with `rules` (the agent at the end of the window), scored against
    the official reference. Cached in tests/w<window>.json."""
    out = run.root / "tests" / f"w{window}.json"
    if out.exists():
        return read(out)
    tests = run.scenario.tests(window)
    text = render(rules)
    key = sha256(text)[:12]
    futures = {task.task_id: run.submit(run.root / "tests" / f"w{window}" / f"{key}__{task.task_id}.json",
                                        task, text, serving=False) for task in tests}
    results = {tid: f.result() for tid, f in futures.items()}
    failed = {tid: r["error"] for tid, r in sorted(results.items()) if "error" in r}
    if failed:
        raise Pause(f"{len(failed)} test episode(s) failed in window {window}, e.g. {next(iter(failed.values()))}")
    rows = [{"task_id": t.task_id, "category": run.scenario.category(t), "reward": results[t.task_id]["reward"]}
            for t in tests]
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row["reward"])
    summary = {"window": window, "rules": sorted(rules), "policy_sha256": sha256(text), "n": len(rows),
               "mean": statistics.mean(r["reward"] for r in rows),
               **{cat: statistics.mean(v) for cat, v in sorted(by_category.items())},
               **{f"n_{cat}": len(v) for cat, v in sorted(by_category.items())}, "rows": rows}
    write(out, summary)
    return summary
