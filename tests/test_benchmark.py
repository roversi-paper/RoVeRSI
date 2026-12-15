"""The ServeLearnBench adapter (needs ServeLearnBench; no model access)."""
from types import SimpleNamespace

import pytest

pytest.importorskip("servelearnbench")

from roversi import benchmark, responses_api  # noqa: E402


def test_the_decision_is_the_one_left_on_the_case():
    data = {"transactions": {"TXN-100001": {"status": "denied", "reason": "over_limit"}},
            "transfers": {"TRF-100002": {"status": "pending", "reason": None}},
            "limit_requests": {"LIM-100003": {"status": "approved", "reason": None}}}
    assert benchmark.decision(data, "TXN-100001") == ["deny", "over_limit"]
    assert benchmark.decision(data, "LIM-100003") == ["approve", None]
    assert benchmark.decision(data, "TRF-100002") is None
    assert benchmark.decision(data, "TXN-999999") is None


def response(status, items, reason=None):
    return SimpleNamespace(status=status, output=items, usage=None,
                           incomplete_details=SimpleNamespace(reason=reason) if reason else None)


def call(name):
    return SimpleNamespace(type="function_call", call_id="c1", name=name, arguments='{"case_id": "TXN-1"}')


def message(text):
    return SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)])


@pytest.mark.parametrize("result, finish, calls", [
    (response("completed", [call("deny_case")]), "tool_calls", 1),
    (response("completed", [message("done")]), "stop", 0),
    (response("incomplete", [call("deny_case")], "max_output_tokens"), "length", 1),
    (response("incomplete", [message("cut")], "max_output_tokens"), "length", 0),
])
def test_responses_api_turns(result, finish, calls):
    sent = []
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **request: sent.append(request) or result))
    model = SimpleNamespace(cfg=SimpleNamespace(model="m", reasoning_effort="medium", retries=2),
                            _responses_client=client)
    out = responses_api.complete(model, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                                 tools=[{"type": "function", "function": {"name": "deny_case", "parameters": {}}}])
    assert out.finish_reason == finish and len(out.tool_calls) == calls
    assert sent[0]["reasoning"] == {"effort": "medium"} and sent[0]["tools"][0]["name"] == "deny_case"
    assert sent[0]["input"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_a_missing_key_is_a_setup_error(monkeypatch):
    from roversi.harness import SetupError
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SetupError, match="OPENAI_API_KEY"):
        benchmark.Services(scenario=None, cfg={})
