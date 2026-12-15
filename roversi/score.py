"""Results of finished runs: the held-out test score over all windows (each window's test run with the
agent at the end of that window), by task category, and the online score on the serving stream."""
from pathlib import Path
import re
import statistics

from .store import read


def result(root):
    root = Path(root)
    manifest = read(root / "manifest.json")
    rows, windows = [], {}
    for window in manifest["windows"]:
        path = root / "tests" / f"w{window}.json"
        if not path.exists():
            raise FileNotFoundError(f"{root}: window {window} has no test result yet")
        summary = read(path)
        rows += summary["rows"]
        windows[str(window)] = {"mean": summary["mean"], "n": summary["n"], "rules": len(summary["rules"])}
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row["reward"])
    main = [read(path)["rewards"]["main"] for path in sorted((root / "stream").glob("w*/b*/boundary.json"))
            if re.fullmatch(r"w\d+", path.parent.parent.name) and re.fullmatch(r"b\d+", path.parent.name)]
    online = [value for batch in main for value in batch.values()]
    return {"run": root.name, "condition": manifest["config"]["condition"],
            "verification": manifest["config"]["verification"], "monitoring": manifest["config"]["monitoring"],
            "test": 100 * statistics.mean(r["reward"] for r in rows), "n": len(rows),
            **{cat: 100 * statistics.mean(v) for cat, v in sorted(by_category.items())},
            **{f"n_{cat}": len(v) for cat, v in sorted(by_category.items())},
            "online": 100 * statistics.mean(online), "n_online": len(online), "windows": windows}


def table(roots):
    lines = ["| Run | Feedback | Held-out test (n) | Hidden rules | Fully specified | Online |",
             "| --- | --- | --- | --- | --- | --- |"]
    for root in roots:
        r = result(root)
        hidden, specified = r.get("hidden", float("nan")), r.get("fully_specified", float("nan"))
        lines.append(f"| {r['run']} | {r['condition']} | {r['test']:.2f} ({r['n']}) | {hidden:.2f} "
                     f"| {specified:.2f} | {r['online']:.2f} |")
    return "\n".join(lines)
