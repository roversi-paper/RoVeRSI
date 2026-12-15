"""Learner prompt, response parsing and host checks on a proposed change."""
import json
from types import SimpleNamespace

import pytest

from roversi import learner, proposal
from roversi.config import config

CFG = config()


def change(**fields):
    base = {"op": "ADD", "component": "rule/gift-cards", "condition": "Gift-card transactions on basic accounts",
            "decision": "deny", "reason": "verification_required", "fixes": ["case-01"]}
    return {**base, **fields}


def test_prompt_states_the_configured_limits_and_carries_the_data():
    text = learner.prompt([{"label": "case-01", "instruction": "i", "record": "r", "score": 0.0,
                            "batch": "latest"}], [], [], [], [], CFG)
    assert "{max_changes}" not in text and "at most 3 changes" in text
    instructions, data = text.split("\nDATA:\n")
    assert "at most 1,200 characters" in instructions and CFG["rule_chars"] == 1200
    assert set(json.loads(data)) == {"cases", "learned_rules", "audit_memory", "attempt_history", "open_candidates"}


def test_prompt_shows_only_the_most_recent_memory_entries():
    memory = [{"component": f"rule/r{i}", "reason": "candidate_rejected"} for i in range(20)]
    data = json.loads(learner.prompt([], [], memory, [], [], CFG).split("\nDATA:\n")[1])
    assert data["audit_memory"] == memory[-CFG["memory_entries"]:]
    data = json.loads(learner.prompt([], [], memory, [], [], {**CFG, "memory_entries": 0}).split("\nDATA:\n")[1])
    assert data["audit_memory"] == []


@pytest.mark.parametrize("text, code", [("no json here", "response_not_json"), ("{not json}", "response_not_json"),
                                        ('{"changes": {}}', "response_schema"), ("", "response_not_json")])
def test_parse_rejects_malformed_responses(text, code):
    with pytest.raises(ValueError, match=code):
        learner.parse(text, 3)


def test_parse_keeps_at_most_k_changes_on_distinct_rules():
    changes = [change(component="rule/a"), change(component="rule/a"), "junk", change(component=["rule/b"]),
               change(component={"x": 1}), change(component="rule/c", fixes=["case-02", 7, None]),
               change(component="rule/d")]
    text = "```json\n" + json.dumps({"analysis": "why", "changes": changes}) + "\n```"
    analysis, parsed = learner.parse(text, 4)
    assert analysis == "why"
    assert [c["component"] for c in parsed] == ["rule/a", ["rule/b"], {"x": 1}, "rule/c"]
    assert parsed[3]["fixes"] == ["case-02"] and all(c["analysis"] == "why" for c in parsed)


def test_compose_writes_condition_and_outcome():
    assert learner.compose(change()) == ("Gift-card transactions on basic accounts: deny with reason "
                                         "verification_required.")
    assert learner.compose(change(decision="approve", reason="over_limit", condition="X.")) == "X: approve."
    assert learner.compose(change(note="  Check twice. ")).endswith("verification_required. Check twice.")
    assert learner.compose(change(), ("escalate", "over_limit")).endswith("escalate with reason over_limit.")
    assert learner.compose(change(reason="made_up")) is None
    assert learner.compose(change(decision="refund")) is None
    assert learner.compose(change(condition="  ")) is None
    assert learner.compose(change(condition=None)) is None


@pytest.mark.parametrize("fields, rules, code", [
    ({"op": "MERGE"}, {}, "invalid_op"),
    ({"component": "Rule/Bad"}, {}, "invalid_rule_name"),
    ({"component": "rule/x"}, {}, "invalid_rule_name"),
    ({}, {"rule/gift-cards": {"text": "t"}}, "rule_exists"),
    ({"op": "REPLACE"}, {}, "rule_absent"),
    ({"op": "REMOVE"}, {}, "rule_absent"),
    ({"text": " "}, {}, "invalid_rule_text"),
    ({"text": "x" * 1201}, {}, "invalid_rule_text"),
    ({"op": "REPLACE", "text": "same"}, {"rule/gift-cards": {"text": "same"}}, "replace_without_change"),
    ({"text": "Deny TXN-123456 and similar."}, {}, "names_case_or_account_id"),
    ({"text": "Accounts like ACC-172127: deny."}, {}, "names_case_or_account_id"),
])
def test_check_refuses_invalid_changes(fields, rules, code):
    with pytest.raises(ValueError, match=code):
        learner.check({**change(text="A valid rule: deny with reason over_limit."), **fields}, rules, [], CFG)


def test_check_refuses_a_change_that_was_removed_or_rejected_before():
    text = "Gift-card transactions on basic accounts: deny with reason verification_required."
    removed = [{"component": "rule/gift-cards", "op": "ADD", "value": {"text": text.upper()}}]
    with pytest.raises(ValueError, match="reintroduces_removed_change"):
        learner.check(change(text=text + " "), {}, removed, CFG)
    other = [{"component": "rule/gift-cards", "op": "ADD", "value": {"text": "Electronics over 650: escalate."}}]
    unit = learner.check(change(text=text), {}, other, CFG)
    assert unit["value"] == {"text": text} and unit["op"] == "ADD"


def test_apply_does_not_change_its_input():
    rules = {"rule/a": {"text": "a"}}
    added = learner.apply(rules, {"component": "rule/b", "op": "ADD", "value": {"text": "b"}})
    removed = learner.apply(rules, {"component": "rule/a", "op": "REMOVE", "value": None})
    assert rules == {"rule/a": {"text": "a"}} and set(added) == {"rule/a", "rule/b"} and removed == {}


def test_scope_terms_and_the_text_they_are_matched_against():
    assert proposal.terms(["Gift_Cards ", "x", "y" * 61, 5, "MER-138", "payee", "extra"]) == \
        ["gift_cards", "mer-138", "payee"]
    assert proposal.terms("gift_cards") == [] and proposal.terms(None) == [] and proposal.terms({"a": 1}) == []
    task = SimpleNamespace(instruction="Card queue entry TXN-1")
    record = "INSTRUCTION: x\n[step 1]\n  observation: {\"category\": \"gift_cards\"}\n\nScore: 0/100."
    text = proposal.case_text(task, record)
    assert "gift_cards" in text and "txn-1" in text and "score" not in text   # feedback is never matched


def test_a_remove_repeats_only_a_removal_of_the_same_text():
    removed = learner.removed_changes([{"component": "rule/gift-cards", "op": "REMOVE", "text": "Old text: deny."}])
    unit = {"component": "rule/gift-cards", "op": "REMOVE", "value": None}
    assert learner.repeats(unit, {"rule/gift-cards": {"text": "Old text: deny."}}, removed, 0.9)
    assert not learner.repeats(unit, {"rule/gift-cards": {"text": "Electronics over 650: escalate."}}, removed, 0.9)


def test_the_prompt_states_the_configured_rule_length():
    text = learner.prompt([], [], [], [], [], {**CFG, "rule_chars": 800})
    assert "at most 800 characters" in text and "{rule_chars}" not in text
