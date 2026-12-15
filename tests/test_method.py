"""End-to-end behaviour of the method on the fake scenario (no model calls)."""
import json
import shutil

import pytest

import fakes
from roversi import driver, harness
from roversi.store import read, write

GIFT, ELEC, PLAIN = "rule/gift-practice", "rule/elec-practice", "rule/plain-practice"
WRONG_PLAIN = ("deny", "cap_exceeded")
LEARNER_WITH_WRONG_PLAIN = {**{f: fakes.TRUTH[f] for f in fakes.HIDDEN}, "plain": WRONG_PLAIN}
DERIVED = ("boundary.json", "state-after.json", "records.json", "summary.json")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(harness.time, "sleep", lambda seconds: None)


def plain_tasks(scenario, window, batches=None):
    """Serving tasks of the "plain" family in `window` (in its first `batches` batches of 12)."""
    tasks = scenario.serving_in(window)
    if batches is not None:
        tasks = tasks[:12 * batches]
    return [t.task_id for t in tasks if t.z["family"] == "plain"]


def execute(tmp_path, name="run", scenario=None, services=None, references=None, **overrides):
    scenario = scenario or fakes.Scenario()
    root = tmp_path / name
    fakes.prepare(root, scenario, references, **overrides)
    services = services or fakes.Services()
    return root, driver.run(root, scenario, services), services


def report(root, window, k):
    return read(root / "stream" / f"w{window}" / f"b{k:02d}" / "boundary.json")["report"]


def derived(root):
    """Every file the method derives from the cached model outputs, as bytes."""
    out = {}
    for path in sorted(root.rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        if path.name in DERIVED or (rel.startswith("tests/") and rel.count("/") == 1):
            out[rel] = path.read_bytes()
    return out


def drop_derived(root):
    for rel in derived(root):
        (root / rel).unlink()


def without_rewards(value):
    if isinstance(value, dict):
        return {k: without_rewards(v) for k, v in value.items() if k not in ("reward", "rewards")}
    if isinstance(value, list):
        return [without_rewards(v) for v in value]
    return value


def decisions(root):
    """Everything the method decided and recorded in the stream, with the recorded rewards left out."""
    return {path.relative_to(root).as_posix(): without_rewards(read(path))
            for path in sorted((root / "stream").rglob("*.json")) if path.name in DERIVED}


# ----------------------------------------------------------------------------- the reported method

def test_candidates_are_merged_after_verification_on_later_tasks(tmp_path):
    root, summary, _ = execute(tmp_path)
    first, second = report(root, 0, 1), report(root, 0, 2)
    assert sorted(first["opened"]) == [f"{ELEC}@1", f"{GIFT}@1"]
    assert first["merged"] == []                       # never on the batch that proposed it
    assert sorted(second["merged"]) == [f"{ELEC}@1", f"{GIFT}@1"]
    for row in second["verification"]:                 # verified on new tasks, not on its own cases
        assert row["task_id"] in {t.task_id for t in fakes.Scenario().serving_in(0)[12:24]}
    assert sorted(summary["state"]["components"]) == [ELEC, GIFT]
    assert summary["windows"]["0"]["mean"] == 1.0 and summary["windows"]["1"]["mean"] == 1.0


def test_candidate_contradicted_by_later_feedback_is_rejected(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0, batches=1)}
    root, summary, _ = execute(tmp_path, scenario=scenario, references=references,
                               services=fakes.Services(LEARNER_WITH_WRONG_PLAIN))
    assert f"{PLAIN}@1" in report(root, 0, 1)["opened"]
    assert report(root, 0, 2)["rejected"] == [f"{PLAIN}@1"]
    assert PLAIN not in summary["state"]["components"]
    memory = summary["state"]["memory"]
    assert [m["reason"] for m in memory if m["component"] == PLAIN] == ["candidate_rejected"]
    # The same change proposed again is refused at the host check.
    codes = [r.get("code") for r in read(root / "stream/w0/b03/proposal/records.json")]
    assert "reintroduces_removed_change" in codes


def test_monitoring_removes_a_rule_that_stops_helping(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0)}   # wrong feedback all of W0
    root, summary, _ = execute(tmp_path, scenario=scenario, references=references,
                               services=fakes.Services(LEARNER_WITH_WRONG_PLAIN))
    assert f"{PLAIN}@1" in report(root, 0, 2)["merged"]
    assert summary["windows"]["0"]["mean"] < 1.0       # the wrong rule costs held-out accuracy
    removed = report(root, 1, 1)["removed"]
    assert len(removed) == 1
    unit = summary["state"]["units"][removed[0]]
    assert unit["component"] == PLAIN and unit["status"] == "deleted" and unit["W"] >= 3
    assert PLAIN not in summary["state"]["components"]
    assert [m["reason"] for m in summary["state"]["memory"]] == ["monitoring_threshold"]
    assert summary["windows"]["1"]["mean"] == 1.0


def test_without_monitoring_the_rule_stays(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0)}
    root, summary, _ = execute(tmp_path, scenario=scenario, references=references,
                               services=fakes.Services(LEARNER_WITH_WRONG_PLAIN), monitoring=False)
    assert PLAIN in summary["state"]["components"]
    assert summary["windows"]["1"]["mean"] < 1.0
    assert not list(root.rglob("monitor__*.json"))


def test_without_verification_screened_changes_merge_at_once(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0, batches=1)}
    root, summary, _ = execute(tmp_path, scenario=scenario, references=references,
                               services=fakes.Services(LEARNER_WITH_WRONG_PLAIN), verification=False)
    first = report(root, 0, 1)
    assert sorted(first["merged"]) == [f"{ELEC}@1", f"{GIFT}@1", f"{PLAIN}@1"] and first["opened"] == []
    assert not list(root.glob("stream/*/*/jobs/candidate__*.json"))   # no verification runs
    # Monitoring still catches the wrong rule on the next batch.
    assert len(report(root, 0, 2)["removed"]) == 1
    assert sorted(summary["state"]["components"]) == [ELEC, GIFT]


def test_without_verification_and_monitoring_the_wrong_rule_stays(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0, batches=1)}
    _, summary, _ = execute(tmp_path, scenario=scenario, references=references,
                            services=fakes.Services(LEARNER_WITH_WRONG_PLAIN), verification=False,
                            monitoring=False)
    assert sorted(summary["state"]["components"]) == [ELEC, GIFT, PLAIN]


def test_decisions_never_depend_on_rewards(tmp_path):
    scenario = fakes.Scenario()
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0)}
    a, _, _ = execute(tmp_path, "a", scenario, fakes.Services(LEARNER_WITH_WRONG_PLAIN), references)
    b, _, _ = execute(tmp_path, "b", scenario, fakes.Services(LEARNER_WITH_WRONG_PLAIN, reward_noise=True),
                      references)
    assert decisions(a) == decisions(b)


# ----------------------------------------------------------------------------- runs on disk

def test_a_finished_run_replays_from_its_cache(tmp_path):
    root, summary, _ = execute(tmp_path)
    before = derived(root)
    drop_derived(root)
    assert driver.run(root, fakes.Scenario(), fakes.Refuse()) == summary
    assert derived(root) == before


def test_stopping_and_resuming_gives_the_same_run(tmp_path):
    full, _, _ = execute(tmp_path, "full")
    scenario, services = fakes.Scenario(), fakes.Services()
    root = tmp_path / "resumed"
    fakes.prepare(root, scenario)
    assert driver.run(root, scenario, services, stop_after=2) is None
    assert (root / "stream/w0/b02/state-after.json").exists()
    assert not (root / "stream/w0/b03").exists()
    driver.run(root, scenario, services)
    assert derived(root) == derived(full)


def test_an_episode_failure_pauses_before_anything_is_finalized(tmp_path):
    full, _, _ = execute(tmp_path, "full")
    scenario, services = fakes.Scenario(), fakes.Services(fail={"S0-005"})
    root = tmp_path / "paused"
    fakes.prepare(root, scenario)
    with pytest.raises(harness.Pause):
        driver.run(root, scenario, services)
    bdir = root / "stream/w0/b01"
    assert read(bdir / "pause.json") == {"errors": {"main": {"S0-005": "ConnectionError: simulated outage"}}}
    assert not (bdir / "state-after.json").exists() and not (bdir / "proposal").exists()
    driver.run(root, scenario, services)
    assert not (bdir / "pause.json").exists()
    assert derived(root) == derived(full)


def test_a_learner_failure_pauses_and_is_retried(tmp_path):
    full, _, _ = execute(tmp_path, "full")
    scenario, services = fakes.Scenario(), fakes.Services(learner_fail=1)
    root = tmp_path / "paused"
    fakes.prepare(root, scenario)
    with pytest.raises(harness.Pause):
        driver.run(root, scenario, services)
    bdir = root / "stream/w0/b01"
    assert read(bdir / "pause.json")["errors"]["proposal"] == {"b01-batch": "ConnectionError: simulated outage"}
    assert not (bdir / "proposal/records.json").exists()
    driver.run(root, scenario, services)
    assert derived(root) == derived(full)


def test_a_cached_learner_response_for_other_cases_is_refused(tmp_path):
    root, _, _ = execute(tmp_path)
    bdir = root / "stream/w0/b02"
    response = read(bdir / "proposal/response.json")
    response["labels"]["case-01"] = "S9-999"
    write(bdir / "proposal/response.json", response)
    for later in [p for p in (root / "stream").rglob("*") if p.is_file() and p.name in DERIVED]:
        later.unlink()
    shutil.rmtree(root / "tests")
    with pytest.raises(RuntimeError, match="made for other cases"):
        driver.run(root, fakes.Scenario(), fakes.Refuse())


def test_a_run_is_tied_to_its_serving_stream(tmp_path):
    root, _, _ = execute(tmp_path)
    with pytest.raises(ValueError, match="serving stream"):
        driver.run(root, fakes.Scenario(per_window=24), fakes.Refuse())
    with pytest.raises(FileExistsError):
        fakes.prepare(root, fakes.Scenario())


# ----------------------------------------------------------------------------- unusual learner output

class FixedLearner(fakes.Services):
    """The fake agent with a learner that always gives the same response."""

    def __init__(self, text, status="completed"):
        super().__init__()
        self.text, self.status = text, status

    def learner(self, prompt):
        self.learner_calls += 1
        return {"text": self.text, "status": self.status, "tokens": None}


MALFORMED = json.dumps({"analysis": "x", "changes": [
    {"op": "REMOVE", "component": "rule/abc", "condition": 42, "fixes": ["case-01"]},
    {"op": "MERGE", "component": "rule/def", "text": 7, "fixes": ["case-01"]},
    {"op": "ADD", "component": "rule/ghi", "condition": {"a": 1}, "decision": "deny", "reason": "over_limit",
     "fixes": ["case-01", 3], "scope": 5}]})


@pytest.mark.parametrize("text, status, outcome", [
    (MALFORMED, "completed", "rejected"),
    ('{"analysis": "x", "confidence": NaN, "changes": []}', "completed", "invalid_response"),
    ('{"analysis": "\\ud83d", "changes": []}', "completed", "invalid_response"),
    ('{"analysis": "cut off', "completed", "invalid_response"),
    ('{"analysis": "x", "changes": []}', "incomplete", "invalid_response"),
])
def test_malformed_learner_output_never_stops_a_run(tmp_path, text, status, outcome):
    root, summary, services = execute(tmp_path, scenario=fakes.Scenario(windows=1),
                                      services=FixedLearner(text, status))
    assert services.learner_calls == 3 and summary["state"]["components"] == {}
    for k in (1, 2, 3):
        records = read(root / f"stream/w0/b{k:02d}/proposal/records.json")
        assert {r["outcome"] for r in records} == {outcome}


def test_a_waiting_candidate_still_expires(tmp_path):
    root, summary, _ = execute(tmp_path, scenario=fakes.Scenario(windows=1), max_rules=1, cand_max_batches=2)
    assert report(root, 0, 2)["merged"] == [f"{ELEC}@1"]          # the gift rule waits: max_rules
    assert report(root, 0, 3)["expired"] == [f"{GIFT}@1"]
    assert summary["state"]["candidates"][f"{GIFT}@1"]["status"] == "expired"


def test_a_change_rejected_at_a_boundary_is_not_reopened_there(tmp_path):
    scenario = fakes.Scenario(windows=1)
    references = {tid: WRONG_PLAIN for tid in plain_tasks(scenario, 0, batches=1)}
    root, _, _ = execute(tmp_path, scenario=scenario, references=references,
                         services=fakes.Services(LEARNER_WITH_WRONG_PLAIN), screen_other_min=-100)
    second = report(root, 0, 2)
    assert second["rejected"] == [f"{PLAIN}@1"] and second["opened"] == []
    records = read(root / "stream/w0/b02/boundary.json")["learning"]
    assert [r["candidate_opened"] for r in records if (r.get("unit") or {}).get("component") == PLAIN] == [False]
