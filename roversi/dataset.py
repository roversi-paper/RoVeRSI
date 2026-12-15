"""The Banking L1 feedback dataset: every serving task with the reference its feedback is computed
against (clean and systematic-30), and every held-out test task with its official reference.

The environment itself (accounts, merchants, payees, documents, tools) is generated deterministically
by the pinned ServeLearnBench version and is not copied here; these files add the feedback references.
"""
from collections import Counter
import json
from pathlib import Path

from . import feedback
from .config import DEFAULTS

CONDITIONS = [("clean", "clean"), ("systematic30", "systematic")]
CASE_FIELDS = ("case_id", "account_id", "amount", "category", "region", "payee_id", "verification", "standing",
               "tenure")


def _action(decision, reason):
    return {"tool": f"{decision}_case", "reason": reason}


def row(task, scenario, given=None, serving=False):
    z = task.z
    out = {"task_id": task.task_id, "window": z["window"], "stream_pos": z.get("stream_pos"),
           "family": z["family"], "kind": z["kind"], "category": scenario.category(task),
           "instruction": task.instruction, "case": {k: z.get(k) for k in CASE_FIELDS},
           "official_reference": _action(*feedback.truth(task))}
    if serving:
        out["feedback_reference"] = _action(*(given or feedback.truth(task)))
        out["replaced"] = given is not None
    return out


def rows(scenario):
    """{file name: [rows]} for test.jsonl and serving-<condition>.jsonl."""
    out = {"test.jsonl": [row(t, scenario) for w in scenario.windows for t in scenario.tests(w)]}
    for label, condition in CONDITIONS:
        refs = feedback.references(scenario.serving, condition, DEFAULTS["noise_seed"], DEFAULTS["noise_rate"])
        out[f"serving-{label}.jsonl"] = [
            row(t, scenario, tuple(refs[t.task_id]["given"]) if t.task_id in refs else None, serving=True)
            for t in scenario.serving]
    return out


def lines(values):
    return "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values)


def export(out, scenario):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = rows(scenario)
    for name, values in files.items():
        (out / name).write_text(lines(values), encoding="utf-8", newline="\n")
    return {name: len(values) for name, values in files.items()}


def stats(files):
    """Counts reported in the dataset card."""
    test = files["test.jsonl"]
    out = {"test": {"n": len(test), "by_category": dict(Counter(r["category"] for r in test)),
                    "by_window": dict(Counter(str(r["window"]) for r in test))}}
    for label, _ in CONDITIONS:
        serving = files[f"serving-{label}.jsonl"]
        replaced = [r for r in serving if r["replaced"]]
        out[label] = {"serving": len(serving), "replaced": len(replaced),
                      "replaced_by_window": dict(Counter(str(r["window"]) for r in replaced))}
    return out
