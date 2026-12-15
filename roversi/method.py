"""RoVeRSI: one serving batch (verification on later tasks, continued monitoring, proposal).

Per serving batch (`batch_size` tasks of one window):
  1. serve every task with the current agent A (the serving runs);
  2. verification: every open candidate u, proposed in an EARLIER batch, is run as A + u on this
     batch's tasks in its region (tasks whose case or episode contains any of its scope strings) and
     on `cand_outside` other tasks, never on its own source cases. On each task D = s(A + u) - s(A)
     and S_u += D. The candidate is merged when S_u >= merge_at and the in-region sum of D is
     positive, rejected when S_u <= -reject_at, and expires after `cand_max_batches` batches or
     `cand_max_evals` comparisons where the decision differed (also while a merge waits, see below);
  3. monitoring: every merged rule u is run as A - u on this batch's tasks in its region (and on
     `mon_outside` other tasks); D = s(A) - s(A - u) and W_u = max(0, W_u - D). The rule is removed
     (its previous text restored) when W_u >= remove_at;
  4. proposal and screening (`proposal.py`): changes that pass screening become new candidates,
     unless they repeat an open candidate, a rejected candidate or a removed rule.
Merges and removals take effect at the batch boundary, at most one per rule per boundary; a candidate
that qualifies for a merge waits if its rule changed at this boundary or the agent holds `max_rules`
rules. Every score s is feedback (possibly wrong); rewards are recorded for analysis only.

Ablations: "verification": false merges a change that passes screening at the boundary of the batch
that proposed it (screening scores it on its own source cases only); "monitoring": false runs no
monitoring and never removes a rule.
"""
from copy import deepcopy
from pathlib import Path

from . import learner, proposal
from .guidance import render
from .harness import Pause
from .store import rank, write

STATE_FORMAT = "roversi-state-v1"


def initial_state():
    return {"format": STATE_FORMAT, "position": 0, "counter": 0, "components": {}, "units": {}, "stacks": {},
            "candidates": {}, "memory": [], "log": []}


# ----------------------------------------------------------------------------- rules in the agent
# Each merged change is a unit on its rule's stack; the top unit of a stack is active. Removing a unit
# restores the rule's previous text and reactivates the unit below it.

def active(state):
    return [u for u in state["units"].values() if u["status"] == "active"]


def _add_unit(state, unit, scope, position, origin, exclusion):
    state["counter"] += 1
    uid = f"u{state['counter']:04d}"
    name = unit["component"]
    before = deepcopy(state["components"].get(name))
    after = None if unit["op"] == "REMOVE" else deepcopy(unit["value"])
    stack = state["stacks"].setdefault(name, [])
    if stack:
        state["units"][stack[-1]]["status"] = "superseded"
    stack.append(uid)
    state["units"][uid] = {"id": uid, "component": name, "op": unit["op"], "before": before, "after": after,
                           "scope": list(scope or []), "status": "active", "created": position,
                           "exclusion": sorted(set(exclusion)), "origin": origin, "helped": 0, "hurt": 0,
                           "rows": [], "W": 0}
    if after is None:
        state["components"].pop(name, None)
    else:
        state["components"][name] = after
    return uid


def _remove_unit(state, uid, position, reason):
    """Undo unit uid (the top of its rule's stack) and record it in the memory shown to the learner."""
    unit = state["units"][uid]
    stack = state["stacks"][unit["component"]]
    if not stack or stack[-1] != uid:
        raise ValueError(f"{uid} is not the active unit of {unit['component']}")
    stack.pop()
    unit["status"], unit["ended"] = "deleted", position
    if unit["before"] is None:
        state["components"].pop(unit["component"], None)
    else:
        state["components"][unit["component"]] = deepcopy(unit["before"])
    if stack:
        state["units"][stack[-1]]["status"] = "active"
    state["memory"].append({"component": unit["component"], "op": unit["op"],
                            "text": _memory_text(unit["after"] or unit["before"]),
                            "helped": unit["helped"], "hurt": unit["hurt"], "reason": reason,
                            "position": position})


def _memory_text(value):
    """The rule text a memory entry is about: the text a change wrote, or for a REMOVE the text it removed."""
    return (value or {}).get("text") or "(removal)"


def _without(state, unit):
    """The agent's rules with `unit` undone."""
    rules = deepcopy(state["components"])
    if unit["before"] is None:
        rules.pop(unit["component"], None)
    else:
        rules[unit["component"]] = deepcopy(unit["before"])
    return rules


def _applies(unit, rules):
    """An ADD applies while its rule is absent; a REPLACE or REMOVE while it is present."""
    present = unit["component"] in rules
    return not present if unit["op"] == "ADD" else present


# ----------------------------------------------------------------------------- task picks

def _pick(cfg, key, block, main, scope, exclusion, region_max, outside_n, noscope_n):
    """(task id, kind) for one candidate or rule in this batch: up to `region_max` tasks whose case or
    episode contains any scope string ("scope") and `outside_n` other tasks ("random"); without a
    usable scope, `noscope_n` tasks ("noscope"). Hash-ranked; never a task in `exclusion`."""
    scope = proposal.terms(scope)
    inside, outside = [], []
    for task in block:
        if task.task_id in exclusion:
            continue
        text = proposal.case_text(task, main[task.task_id]["record"])
        (inside if scope and any(t in text for t in scope) else outside).append(task.task_id)
    inside.sort(key=lambda tid: rank(cfg["seed"], key, "scope", tid))
    outside.sort(key=lambda tid: rank(cfg["seed"], key, "random", tid))
    if not scope:
        return [(tid, "noscope") for tid in outside[:noscope_n]]
    return [(tid, "scope") for tid in inside[:region_max]] + [(tid, "random") for tid in outside[:outside_n]]


def _row(position, item, with_change, without_change):
    d = with_change["feedback"] - without_change["feedback"]
    return {"position": position, "task_id": item["task_id"], "kind": item["kind"], "d": d,
            "with": with_change["decision"], "without": without_change["decision"],
            "contested": list(with_change["decision"] or []) != list(without_change["decision"] or [])}


# ----------------------------------------------------------------------------- batch

def batch(run, bdir, block, position, state):
    """Run one batch and return (state after its boundary, report, feedback scores, rewards). Writes
    boundary.json and state-after.json; raises Pause (nothing finalized) on an infrastructure error."""
    cfg = run.cfg
    bdir = Path(bdir)
    by_id = {t.task_id: t for t in block}
    text = render(state["components"])
    main_jobs = {t.task_id: run.submit(bdir / "jobs" / f"main__{t.task_id}.json", t, text) for t in block}
    main = {tid: f.result() for tid, f in main_jobs.items()}
    failed = {tid: r["error"] for tid, r in sorted(main.items()) if "error" in r}
    if failed:
        write(bdir / "pause.json", {"errors": {"main": failed}})
        raise Pause(f"{len(failed)} serving episode(s) failed in {bdir.parent.name}/{bdir.name}, "
                    f"e.g. {next(iter(failed.values()))}")

    monitor_plan, verify_plan = [], []
    if cfg["monitoring"]:
        for unit in sorted(active(state), key=lambda u: u["id"]):
            chosen = _pick(cfg, f"monitor|{unit['id']}|{position}", block, main, unit["scope"], unit["exclusion"],
                           cfg["mon_region_max"], cfg["mon_outside"], cfg["mon_noscope"])
            policy = render(_without(state, unit))
            monitor_plan += [{"unit": unit["id"], "task_id": tid, "kind": kind, "policy": policy}
                             for tid, kind in chosen]
    for name, cand in sorted(state["candidates"].items()):
        if cand["status"] != "open" or not _applies(cand["unit"], state["components"]):
            continue
        chosen = _pick(cfg, f"candidate|{name}|{position}", block, main, cand["scope"], cand["exclusion"],
                       cfg["cand_region_max"], cfg["cand_outside"], cfg["cand_noscope"])
        policy = render(learner.apply(state["components"], cand["unit"]))
        verify_plan += [{"name": name, "task_id": tid, "kind": kind, "policy": policy} for tid, kind in chosen]
    monitor_jobs = {(i["unit"], i["task_id"]): run.submit(bdir / "jobs" / f"monitor__{i['unit']}__{i['task_id']}.json",
                                                          by_id[i["task_id"]], i["policy"]) for i in monitor_plan}
    verify_jobs = {(i["name"], i["task_id"]): run.submit(
        bdir / "jobs" / f"candidate__{i['name'].replace('/', '_')}__{i['task_id']}.json",
        by_id[i["task_id"]], i["policy"]) for i in verify_plan}

    records = proposal.propose(run, bdir, block, main, state)
    monitor = {k: f.result() for k, f in monitor_jobs.items()}
    verify = {k: f.result() for k, f in verify_jobs.items()}
    errors = {"monitor": {f"{u}|{t}": r["error"] for (u, t), r in sorted(monitor.items()) if "error" in r},
              "verify": {f"{n}|{t}": r["error"] for (n, t), r in sorted(verify.items()) if "error" in r},
              "proposal": {r["task_id"]: r.get("error") for r in records
                           if r["outcome"] in proposal.INFRASTRUCTURE_ERRORS}}
    if any(errors.values()):
        write(bdir / "pause.json", {"errors": errors})
        first = next(e for kind in errors.values() for e in kind.values())
        raise Pause(f"{sum(map(len, errors.values()))} model call(s) failed in {bdir.parent.name}/{bdir.name}, "
                    f"e.g. {first}")

    after = deepcopy(state)
    after["position"] = position
    # Monitoring first: removals.
    monitor_rows, removed = [], []
    for item in monitor_plan:
        unit = after["units"][item["unit"]]
        without_unit = monitor[(item["unit"], item["task_id"])]
        row = {"unit": unit["id"], **_row(position, item, main[item["task_id"]], without_unit)}
        monitor_rows.append(row)
        if row["d"] != 0:
            unit["rows"].append(row)
            unit["helped"] += row["d"] > 0
            unit["hurt"] += row["d"] < 0
        unit["W"] = max(0, unit["W"] - row["d"])
    for unit in sorted(active(after), key=lambda u: u["id"]):
        if unit["W"] >= cfg["remove_at"]:
            _remove_unit(after, unit["id"], position, "monitoring_threshold")
            removed.append(unit["id"])
    # Verification: merges, rejections, expiry (highest S_u first).
    verify_rows = []
    for item in verify_plan:
        cand = after["candidates"][item["name"]]
        row = _row(position, item, verify[(item["name"], item["task_id"])], main[item["task_id"]])
        cand["rows"].append(row)
        cand["net"] += row["d"]
        verify_rows.append({"name": item["name"], **row})
    merged, rejected, expired = [], [], []
    changed = {after["units"][uid]["component"] for uid in removed}   # rules changed at this boundary
    for name, cand in sorted(after["candidates"].items(), key=lambda kv: (-kv[1]["net"], kv[0])):
        if cand["status"] != "open":
            continue
        unit = cand["unit"]
        if not _applies(unit, after["components"]):
            cand.update(status="superseded", ended=position)
            continue
        region_gain = sum(r["d"] for r in cand["rows"] if r["kind"] != "random")
        qualifies = cand["net"] >= cfg["merge_at"] and region_gain > 0
        waits = (unit["component"] in changed   # compared with the new agent in the next batch
                 or (unit["op"] == "ADD" and len(after["components"]) >= cfg["max_rules"]))
        if qualifies and not waits:
            uid = _add_unit(after, unit, cand["scope"], position,
                            {"candidate": name, "net": cand["net"], "compared": len(cand["rows"]),
                             "sweep": cand.get("sweep"), "screening": cand.get("screening")},
                            cand["exclusion"] + [r["task_id"] for r in cand["rows"]])
            cand.update(status="merged", ended=position, unit_id=uid)
            changed.add(unit["component"])
            merged.append(name)
        elif cand["net"] <= -cfg["reject_at"]:
            cand.update(status="rejected", ended=position)
            after["memory"].append({"component": unit["component"], "op": unit["op"],
                                    "text": _memory_text(unit["value"] or after["components"].get(unit["component"])),
                                    "helped": sum(r["d"] > 0 for r in cand["rows"]),
                                    "hurt": sum(r["d"] < 0 for r in cand["rows"]),
                                    "reason": "candidate_rejected", "position": position})
            rejected.append(name)
        elif (position - cand["created"] >= cfg["cand_max_batches"]
              or sum(1 for r in cand["rows"] if r["contested"]) >= cfg["cand_max_evals"]):
            cand.update(status="expired", ended=position)
            expired.append(name)
    # New candidates from this batch's screening. Screening checked them against the rules and memory
    # before this boundary; check again against the agent after it.
    opened = []
    memory = learner.removed_changes(after["memory"])
    for record in records:
        if record["outcome"] != "admitted":
            continue
        unit = record["unit"]
        name = f"{unit['component']}@{position}"
        scope = proposal.terms(record["change"].get("scope"))
        exclusion = sorted(set(record.get("exclusion") or []))
        stale = (not _applies(unit, after["components"])
                 or (unit["op"] == "REPLACE" and after["components"].get(unit["component"]) == unit["value"])
                 or learner.repeats(unit, after["components"], memory, cfg["equivalence_threshold"]))
        if not cfg["verification"]:   # ablation: merge on screening alone
            if (stale or unit["component"] in changed
                    or (unit["op"] == "ADD" and len(after["components"]) >= cfg["max_rules"])):
                record["merged_immediately"] = False
                continue
            uid = _add_unit(after, unit, scope, position,
                            {"immediate": name, "sweep": (record.get("sweep") or {}).get("chosen"),
                             "screening": record.get("screening")}, exclusion)
            changed.add(unit["component"])
            record["merged_immediately"] = True
            merged.append(name)
            continue
        open_now = [c for c in after["candidates"].values() if c["status"] == "open"]
        same = [c for c in open_now if c["unit"]["component"] == unit["component"]]
        if (stale or len(open_now) >= cfg["cand_max_open"] or len(same) >= cfg["cand_per_component"]
                or name in after["candidates"]
                or any(learner.equivalent(unit, c["unit"], cfg["equivalence_threshold"]) for c in open_now)):
            record["candidate_opened"] = False
            continue
        after["candidates"][name] = {"unit": unit, "text": record.get("text"), "scope": scope, "status": "open",
                                     "created": position, "net": 0, "rows": [], "exclusion": exclusion,
                                     "sweep": (record.get("sweep") or {}).get("chosen"),
                                     "screening": record.get("screening")}
        record["candidate_opened"] = True
        opened.append(name)
    after["log"] = after["log"] + [{"position": position, "removed": removed, "merged": merged,
                                    "rejected": rejected, "expired": expired, "opened": opened}]
    scores = {"main": {k: r["feedback"] for k, r in main.items()},
              "monitor": {f"{u}|{t}": r["feedback"] for (u, t), r in monitor.items()},
              "verify": {f"{n}|{t}": r["feedback"] for (n, t), r in verify.items()}}
    rewards = {"main": {k: r["reward"] for k, r in main.items()},
               "monitor": {f"{u}|{t}": r["reward"] for (u, t), r in monitor.items()},
               "verify": {f"{n}|{t}": r["reward"] for (n, t), r in verify.items()}}
    report = {"removed": removed, "merged": merged, "rejected": rejected, "expired": expired, "opened": opened,
              "monitoring": monitor_rows, "verification": verify_rows, "components": sorted(after["components"]),
              "units": {u["id"]: [u["component"], u["helped"], u["hurt"], u["W"]] for u in active(after)},
              "candidates": {n: [c["net"], len(c["rows"])] for n, c in after["candidates"].items()
                             if c["status"] == "open"}}
    write(bdir / "boundary.json", {"report": report, "scores": scores, "rewards": rewards, "learning": records})
    if (bdir / "pause.json").exists():
        (bdir / "pause.json").unlink()
    write(bdir / "state-after.json", after)
    return after, report, scores, rewards
