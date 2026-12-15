"""The released dataset: its counts, its feedback references, and that the code reproduces it.

The first two tests need nothing but this repository. The last two rebuild the Banking tasks with
ServeLearnBench and are skipped without it.
"""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roversi import feedback
from roversi.config import DEFAULTS

DATA = Path(__file__).resolve().parents[1] / "data" / "banking_l1"
FILES = ("test.jsonl", "serving-clean.jsonl", "serving-systematic30.jsonl")
CONDITIONS = {"clean": "clean", "systematic30": "systematic"}


def jsonl(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


def task(row):
    """A task with the attributes the feedback conditions read."""
    case, ref = row["case"], row["official_reference"]
    z = {"kind": row["kind"], "amount": case["amount"], "category": case["category"], "region": case["region"],
         "standing": case["standing"], "decision": ref["tool"].split("_")[0], "reason": ref["reason"]}
    return SimpleNamespace(task_id=row["task_id"], z=z)


def test_dataset_counts():
    test = jsonl("test.jsonl")
    assert len(test) == 178 and len({r["task_id"] for r in test}) == 178
    assert Counter(r["category"] for r in test) == {"hidden": 84, "fully_specified": 94}
    assert Counter(r["window"] for r in test) == {0: 41, 1: 47, 2: 42, 3: 48}
    clean, noisy = jsonl("serving-clean.jsonl"), jsonl("serving-systematic30.jsonl")
    assert len(clean) == len(noisy) == 336
    assert [r["task_id"] for r in clean] == [r["task_id"] for r in noisy]
    assert [r["stream_pos"] for r in clean] == list(range(1, 337))
    assert Counter(r["window"] for r in clean) == {0: 84, 1: 84, 2: 84, 3: 84}
    assert not any(r["replaced"] for r in clean)
    replaced = [r for r in noisy if r["replaced"]]
    assert len(replaced) == 28 and Counter(r["window"] for r in replaced) == {0: 10, 1: 6, 2: 6, 3: 6}
    assert not {r["task_id"] for r in test} & {r["task_id"] for r in clean}


def test_feedback_references_follow_from_the_conditions():
    disagree = 0
    for label, condition in CONDITIONS.items():
        for row in jsonl(f"serving-{label}.jsonl"):
            given = feedback.reference(task(row), condition, DEFAULTS["noise_seed"], DEFAULTS["noise_rate"])
            expected = row["official_reference"] if given is None else {"tool": f"{given[0]}_case",
                                                                       "reason": given[1]}
            assert row["feedback_reference"] == expected
            assert row["replaced"] == (given is not None)
            if row["replaced"]:
                assert row["feedback_reference"] != row["official_reference"]
            if condition == "systematic":
                disagree += feedback.wrong_policy(task(row).z) != feedback.truth(task(row))
    assert disagree == 101


@pytest.fixture(scope="module")
def scenario():
    pytest.importorskip("servelearnbench")
    from roversi.benchmark import Scenario
    return Scenario("banking_l1")


def test_the_dataset_is_regenerated_byte_for_byte(scenario, tmp_path):
    from roversi import dataset
    dataset.export(tmp_path, scenario)
    for name in FILES:
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), name


@pytest.mark.parametrize("label", CONDITIONS)
def test_a_prepared_run_uses_the_dataset_references(label, scenario, tmp_path):
    from roversi import harness
    manifest = harness.prepare(tmp_path / label, {"condition": CONDITIONS[label]}, scenario)
    rows = jsonl(f"serving-{label}.jsonl")
    assert manifest["serving"] == [r["task_id"] for r in rows]
    expected = {r["task_id"]: [r["feedback_reference"]["tool"].split("_")[0], r["feedback_reference"]["reason"]]
                for r in rows if r["replaced"]}
    assert {tid: ref["given"] for tid, ref in manifest["references"].items()} == expected
    assert manifest["config"] == {**DEFAULTS, "condition": CONDITIONS[label]}
