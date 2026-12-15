"""Proposal and screening (step 4 of a batch): the learner proposes changes, the host screens them.

One learner call per batch reads every case of the batch (right and wrong) and the window's earlier
wrong cases, and proposes up to `max_changes` changes, each with the cases it should fix ("fixes")
and a scope (literal strings that select cases of the same type). Each change is screened on a panel:
its claimed fixes plus cases of the same type that arrived in the window so far (or, when the scope
selects fewer than two such cases, cases of the batch the agent already got right). If the learner's
outcome gains fewer than n/2 cases on its fixes, n = min(`sweep_cases`, #fixes), the host runs the
other documented outcomes for the same condition on the first n fixes (the sweep) and switches to the
best one if it turns at least min(2, n) of them right and more than the learner's outcome. A change
passes screening if its net gain on its fixes is at least `screen_min_gain` and its net gain on the
other panel cases at least `screen_other_min`.

Screening only selects candidates. Its cases are the candidate's own source cases, so a candidate
that passes still has to be verified on later, unseen tasks (`method.py`) before it can enter the agent.
Every score used here is feedback.
"""
from pathlib import Path
import re

from . import learner
from .guidance import render
from .store import rank, read, write

INFRASTRUCTURE_ERRORS = {"learner_error", "screening_error"}


def terms(scope):
    """The usable scope strings of a change (at most three, 2-60 characters, lower case)."""
    if not isinstance(scope, list):
        return []
    return [t.strip().lower() for t in scope if isinstance(t, str) and 2 <= len(t.strip()) <= 60][:3]


def case_text(task, record):
    """What scope strings are matched against: the case instruction and the serving episode (tool calls,
    documents read, observations), lower case. The episode's final score line is left out, so the
    choice of tasks never depends on feedback."""
    lines = (record or "").split("\n")
    if lines and lines[-1].startswith("Score:"):
        lines = lines[:-1]
    return (task.instruction + " " + "\n".join(lines)).lower()


def facts(record, limit=3):
    """The first tool observations of an episode (case, account, merchant or payee)."""
    observations = re.findall(r"observation: (\{.*\})", record or "")[:limit]
    return " | ".join(o[:260] for o in observations)


_WINDOW_DIR, _BATCH_DIR = re.compile(r"w\d+"), re.compile(r"b\d+")


def _index(path):
    """The number of a window (w<n>) or batch (b<nn>) directory."""
    return int(Path(path).name[1:])


def _earlier_batches(bdir, reverse=False):
    """Finished batches of this window before `bdir`, in stream order (or reversed)."""
    bdir = Path(bdir)
    priors = [p for p in bdir.parent.iterdir() if _BATCH_DIR.fullmatch(p.name) and p.is_dir()
              and _index(p) < _index(bdir) and (p / "boundary.json").exists()]
    return sorted(priors, key=_index, reverse=reverse)


def _earlier_failures(bdir, limit):
    """(task id, serving run) of the window's earlier cases judged wrong, most recent batch first."""
    out = []
    for prior in _earlier_batches(bdir, reverse=True):
        for task_id, score in sorted(read(prior / "boundary.json")["scores"]["main"].items()):
            if score < 1.0 and len(out) < limit:
                out.append((task_id, read(prior / "jobs" / f"main__{task_id}.json")))
    return out


def _window_arrivals(bdir, block, main):
    """(task id, serving run) of every case of the window so far: earlier batches and this one."""
    out = []
    for prior in _earlier_batches(bdir):
        for task_id in sorted(read(prior / "boundary.json")["scores"]["main"]):
            out.append((task_id, read(prior / "jobs" / f"main__{task_id}.json")))
    out += [(t.task_id, main[t.task_id]) for t in block if "error" not in main[t.task_id]]
    return out


def _attempt_history(bdir, limit):
    """Changes screened in earlier batches of the run (all windows), oldest first, at most `limit`."""
    if limit <= 0:
        return []
    stream = Path(bdir).parent.parent
    here = (_index(Path(bdir).parent), _index(bdir))
    paths = [p for p in stream.glob("w*/b*/proposal/records.json")
             if _WINDOW_DIR.fullmatch(p.parent.parent.parent.name) and _BATCH_DIR.fullmatch(p.parent.parent.name)]
    out = []
    for path in sorted(paths, key=lambda p: (_index(p.parent.parent.parent), _index(p.parent.parent))):
        batch = path.parent.parent
        if (_index(batch.parent), _index(batch)) >= here:
            continue
        for r in read(path):
            if r["outcome"] not in ("admitted", "not_admitted", "rejected"):
                continue
            change, screening = r.get("change") or {}, r.get("screening") or {}
            entry = {"where": f"{batch.parent.name}/{batch.name}", "rule": change.get("component"),
                     "op": change.get("op"), "condition": _cut(change.get("condition"), 300),
                     "text": _cut(r.get("text") or change.get("text"), 300),
                     "outcome": r.get("code") if r.get("code") == "lost_to_alternative" else r["outcome"],
                     "code": r.get("code"), "gain_on_fixes": screening.get("support_gain"),
                     "gain_on_other_cases": screening.get("other_gain"), "panel": screening.get("panel")}
            if r.get("sweep"):
                entry["outcomes_tried_by_host"] = [
                    {"decision": s["decision"], "reason": s["reason"], "right": s["right"], "of": s["of"]}
                    for s in r["sweep"]["tried"]]
                entry["host_choice"] = r["sweep"].get("chosen")
            if r.get("detail"):
                entry["cases"] = r["detail"][:4]
            out.append(entry)
    return out[-limit:]


def _cut(value, n):
    """A learner-supplied field shown back to it: the first n characters of a string, else ""."""
    return value[:n] if isinstance(value, str) else ""


def _rules_for_prompt(state):
    """Deployed rules with their monitoring counts."""
    out = []
    for name, value in sorted(state["components"].items()):
        stack = state["stacks"].get(name) or []
        unit = state["units"][stack[-1]] if stack else None
        out.append({"component": name, "text": value["text"],
                    "helped": unit["helped"] if unit else 0, "hurt": unit["hurt"] if unit else 0,
                    "since_batch": unit["created"] if unit else 0})
    return out


def _candidates_for_prompt(state):
    return [{"component": c["unit"]["component"], "op": c["unit"]["op"], "text": c.get("text"),
             "net": c["net"], "compared": len(c["rows"])}
            for c in state["candidates"].values() if c["status"] == "open"]


def _detail(panel, cand, base, limit=6):
    """Panel cases where the change altered the decision or the score (shown in the attempt history)."""
    out = []
    for tid in panel:
        c, b = cand[tid], base[tid]
        if list(c["decision"] or []) != list(b["decision"] or []) or c["feedback"] != b["feedback"]:
            out.append({"facts": facts(b["record"]), "decision_without_change": b["decision"],
                        "decision_with_change": c["decision"], "judged_without_change": b["feedback"],
                        "judged_with_change": c["feedback"]})
    return out[:limit]


def _panel(cfg, bdir, change, support, arrivals, by_id, passed):
    """Screening panel: the claimed fixes plus same-type cases of the window (all scope strings in the
    case), or plus cases of the batch already right when the scope matches fewer than two cases."""
    scope = terms(change.get("scope"))
    if scope:
        matched = [tid for tid, rec in arrivals if tid not in support
                   and all(t in case_text(by_id[tid], rec["record"]) for t in scope)]
        if len(matched) >= 2:
            matched.sort(key=lambda tid: rank(cfg["seed"], "scope", Path(bdir).name, tid))
            return support + matched[:max(0, cfg["panel_scope_max"] - len(support))], "scope"
    return support + [tid for tid in passed if tid not in support][:cfg["panel_passed"]], "batch"


def _runs(run, directory, tids, by_id, text, reuse=None):
    reuse = reuse or {}
    futures = {tid: run.submit(Path(directory) / f"candidate__{tid}.json", by_id[tid], text)
               for tid in tids if tid not in reuse}
    out = {tid: f.result() for tid, f in futures.items()}
    out.update({tid: reuse[tid] for tid in tids if tid in reuse})
    return out


def _screen(run, pdir, k, change, labels, rules, removed, base_text, passed, arrivals, by_id, main):
    """Screen one proposed change. Returns its record ("outcome": admitted / not_admitted / rejected,
    or screening_error on an infrastructure failure)."""
    cfg = run.cfg
    bdir = Path(pdir).parent
    record = {"task_id": f"{bdir.name}-change-{k + 1}", "change": change}
    text, structured = None, False
    if change.get("op") in ("ADD", "REPLACE"):
        text = learner.compose(change)
        structured = text is not None
        if text is None and isinstance(change.get("text"), str):   # a plain rule text instead of
            text = change["text"]                                    # condition + outcome: no sweep
        if text is None:
            return {**record, "outcome": "rejected", "code": "invalid_outcome"}
    try:
        unit = learner.check({**change, "text": text}, rules, removed, cfg)
    except ValueError as exc:
        return {**record, "outcome": "rejected", "code": str(exc)}
    support = []
    for label in change["fixes"]:
        if label in labels and labels[label][1]["feedback"] < 1.0 and labels[label][0] not in support:
            support.append(labels[label][0])
    support = support[:cfg["panel_support"]]
    if not support:
        return {**record, "outcome": "not_admitted", "unit": unit, "code": "no_wrong_case_claimed"}
    panel, kind = _panel(cfg, bdir, change, support, arrivals, by_id, passed)
    cdir = Path(pdir) / f"change-{k + 1}"
    base_jobs = {tid: run.submit(Path(pdir) / "current" / f"current__{tid}.json", by_id[tid], base_text)
                 for tid in panel if tid not in main}
    cand = _runs(run, cdir, panel, by_id, render(learner.apply(rules, unit)))
    base = {tid: main[tid] for tid in panel if tid in main}
    base.update({tid: f.result() for tid, f in base_jobs.items()})
    failed = [t for t in panel if "error" in cand[t] or "error" in base[t]]
    if failed:
        return {**record, "outcome": "screening_error", "unit": unit,
                "error": cand[failed[0]].get("error") or base[failed[0]].get("error")}

    def gain(runs, tids):
        return sum(runs[t]["feedback"] - base[t]["feedback"] for t in tids)

    sweep = None
    sweep_ids = support[:cfg["sweep_cases"]]
    if structured and cfg["sweep"] and gain(cand, support) * 2 < len(sweep_ids):
        own = (change.get("decision"), change.get("reason") if change.get("decision") != "approve" else None)
        futures = {}
        for decision, reason in learner.OUTCOMES:
            if (decision, reason) == own:
                continue
            policy = render({**rules, unit["component"]: {"text": learner.compose(change, (decision, reason))}})
            sdir = cdir / "sweep" / f"{decision}-{reason or 'none'}"
            futures[(decision, reason)] = {tid: run.submit(sdir / f"candidate__{tid}.json", by_id[tid], policy)
                                           for tid in sweep_ids}
        results = {o: {tid: f.result() for tid, f in fs.items()} for o, fs in futures.items()}
        if any("error" in r for rs in results.values() for r in rs.values()):
            return {**record, "outcome": "screening_error", "unit": unit, "error": "sweep episode failed"}
        own_right = sum(cand[t]["feedback"] for t in sweep_ids)
        tried = [{"decision": decision, "reason": reason, "right": sum(r["feedback"] for r in rs.values()),
                  "of": len(sweep_ids), "i": i} for i, ((decision, reason), rs) in enumerate(results.items())]
        best = max(tried, key=lambda s: (s["right"], -s["i"]))
        sweep = {"own": {"decision": own[0], "reason": own[1], "right": own_right, "of": len(sweep_ids)},
                 "tried": [{key: v for key, v in s.items() if key != "i"} for s in tried], "chosen": None}
        if best["right"] > own_right and best["right"] >= min(2, len(sweep_ids)):
            swept = {**change, "decision": best["decision"], "reason": best["reason"],
                     "swept_from": [own[0], own[1]]}
            swept_text = learner.compose(swept)
            try:
                unit = learner.check({**swept, "text": swept_text}, rules, removed, cfg)
            except ValueError as exc:
                return {**record, "outcome": "rejected", "code": str(exc), "sweep": sweep}
            sweep["chosen"] = {"decision": best["decision"], "reason": best["reason"]}
            change, text = swept, swept_text
            record["change"] = change
            cand = _runs(run, cdir / "swept", panel, by_id, render(learner.apply(rules, unit)),
                         reuse=results[(best["decision"], best["reason"])])
            if any("error" in cand[t] for t in panel):
                return {**record, "outcome": "screening_error", "unit": unit, "error": "swept panel failed"}
    support_gain = gain(cand, support)
    other = [t for t in panel if t not in support]
    other_gain = gain(cand, other)
    passed_screening = support_gain >= cfg["screen_min_gain"] and other_gain >= cfg["screen_other_min"]
    return {**record, "outcome": "admitted" if passed_screening else "not_admitted", "unit": unit, "text": text,
            "exclusion": panel, "sweep": sweep, "detail": _detail(panel, cand, base),
            "screening": {"delta": support_gain + other_gain, "support_gain": support_gain,
                          "other_gain": other_gain, "panel": len(panel), "panel_kind": kind, "support": support,
                          "feedback": sum(cand[t]["feedback"] for t in panel),
                          "reward": sum(cand[t]["reward"] for t in panel)}}


def propose(run, bdir, block, main, state):
    """Records of this batch's proposed changes. Cached in proposal/records.json once final (a record
    with an infrastructure error is not cached, so a rerun retries it)."""
    cfg = run.cfg
    pdir = Path(bdir) / "proposal"
    if (pdir / "records.json").exists():
        return read(pdir / "records.json")
    by_id = {t.task_id: t for t in run.scenario.serving}
    cases = [(t.task_id, main[t.task_id], "latest") for t in block]
    cases += [(tid, rec, "earlier") for tid, rec in _earlier_failures(bdir, cfg["prior_failures"])]
    labels = {f"case-{i + 1:02d}": (tid, rec, src) for i, (tid, rec, src) in enumerate(cases)}
    label_ids = {label: v[0] for label, v in labels.items()}
    if (pdir / "response.json").exists():
        response = read(pdir / "response.json")
        if response.get("labels") != label_ids:
            raise RuntimeError(f"{pdir}: the cached learner response was made for other cases")
    else:
        text = learner.prompt(
            [{"label": label, "instruction": by_id[tid].instruction, "record": rec["record"],
              "score": rec["feedback"], "batch": src} for label, (tid, rec, src) in labels.items()],
            _rules_for_prompt(state), state["memory"], _attempt_history(bdir, cfg["attempt_memory"]),
            _candidates_for_prompt(state), cfg)
        try:
            response = run.services.learner(text)
        except Exception as exc:  # noqa: BLE001  (any infrastructure failure)
            return [{"task_id": f"{Path(bdir).name}-batch", "outcome": "learner_error",
                     "error": f"{type(exc).__name__}: {str(exc)[:300]}"}]
        write(pdir / "response.json", {**response, "labels": label_ids})
    if response.get("status") not in (None, "completed"):   # e.g. cut off at the output token limit
        return _save(pdir, [{"task_id": f"{Path(bdir).name}-batch", "outcome": "invalid_response",
                             "code": f"response_{response.get('status')}"}])
    try:
        analysis, changes = learner.parse(response["text"], cfg["max_changes"])
    except ValueError as exc:
        return _save(pdir, [{"task_id": f"{Path(bdir).name}-batch", "outcome": "invalid_response",
                             "code": str(exc)}])
    if not changes:
        return _save(pdir, [{"task_id": f"{Path(bdir).name}-batch", "outcome": "no_change",
                             "analysis": analysis[:2000]}])
    rules = state["components"]
    removed = learner.removed_changes(state["memory"])
    passed = sorted((t.task_id for t in block if main[t.task_id]["feedback"] >= 1.0),
                    key=lambda tid: rank(cfg["seed"], "panel", Path(bdir).name, tid))
    arrivals = _window_arrivals(bdir, block, main)
    base_text = render(rules)
    records = [_screen(run, pdir, k, change, labels, rules, removed, base_text, passed, arrivals, by_id, main)
               for k, change in enumerate(changes)]
    best = {}   # alternatives: one passing change per "group", the one with the highest total gain
    for r in records:
        group = (r.get("change") or {}).get("group")
        if r["outcome"] == "admitted" and isinstance(group, str) and group.strip():
            if group in best and best[group]["screening"]["delta"] >= r["screening"]["delta"]:
                r.update(outcome="not_admitted", code="lost_to_alternative")
            else:
                if group in best:
                    best[group].update(outcome="not_admitted", code="lost_to_alternative")
                best[group] = r
    return _save(pdir, records)


def _save(pdir, records):
    if not any(r["outcome"] in INFRASTRUCTURE_ERRORS for r in records):
        write(Path(pdir) / "records.json", records)
    return records
