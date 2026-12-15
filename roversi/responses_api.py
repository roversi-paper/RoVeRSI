"""Send ServeLearnBench's agent model calls through the OpenAI Responses API.

The reported runs made every agent model call through the Responses API. This module replaces
ServeLearnBench's `LLM.complete` (chat messages in; content, reasoning, tool calls and finish reason
out) with a Responses API call that sends the messages, function tools and reasoning effort (no
sampling arguments), with the output limit and retries the reported runs used. As in
ServeLearnBench's own client, a turn cut off at the output limit is reported as "length", so its tool
calls are not executed. The ServeLearnBench package itself is not modified; importing this module
installs the replacement.
"""
import threading
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIError, OpenAI, RateLimitError
from servelearnbench import llm as L

MAX_OUTPUT_TOKENS = 32_768
_client_lock = threading.Lock()


def _text(content):
    if isinstance(content, str) or content is None:
        return content or ""
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def to_input(messages):
    """Chat-completions messages -> Responses API input items."""
    items = []
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            items.append({"role": role, "content": _text(m.get("content"))})
        elif role == "assistant":
            if _text(m.get("content")):
                items.append({"role": "assistant", "content": _text(m.get("content"))})
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                items.append({"type": "function_call", "call_id": call["id"],
                              "name": fn.get("name") or call.get("name"),
                              "arguments": fn.get("arguments") or call.get("arguments") or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": _text(m.get("content"))})
        else:
            raise ValueError(f"unsupported message role {role!r}")
    return items


def to_tools(tools):
    """Chat-completions tool specs -> Responses API function tools."""
    out = []
    for t in tools or []:
        fn = t.get("function", t)
        out.append({"type": "function", "name": fn["name"], "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}}})
    return out


def _record(usage, judge):
    if usage is None:
        return
    idet, odet = getattr(usage, "input_tokens_details", None), getattr(usage, "output_tokens_details", None)
    L._record_usage(SimpleNamespace(
        prompt_tokens=usage.input_tokens, completion_tokens=usage.output_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=getattr(idet, "cached_tokens", 0) or 0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=getattr(odet, "reasoning_tokens", 0) or 0)),
        judge)


def complete(self, messages, *, tools=None, temperature=None, top_p=None, judge=False):
    """Drop-in replacement for `servelearnbench.llm.LLM.complete` (sampling arguments are not sent)."""
    cfg = self.cfg
    with _client_lock:   # one client per LLM object, shared by the worker threads
        if not hasattr(self, "_responses_client"):
            self._responses_client = OpenAI(base_url=cfg.base_url, api_key=cfg.resolved_key(),
                                            timeout=httpx.Timeout(cfg.call_timeout_s, connect=15.0),
                                            max_retries=0)
    request = {"model": cfg.model, "input": to_input(messages), "store": False,
               "max_output_tokens": MAX_OUTPUT_TOKENS}
    if cfg.reasoning_effort:
        request["reasoning"] = {"effort": cfg.reasoning_effort}
    if tools:
        request["tools"] = to_tools(tools)
        request["parallel_tool_calls"] = False
    attempts = max(1, cfg.retries)
    for attempt in range(attempts):
        try:
            response = self._responses_client.responses.create(**request)
            break
        except (RateLimitError, APIConnectionError, httpx.HTTPError):
            if attempt == attempts - 1:
                raise
        except APIError as exc:
            if (getattr(exc, "status_code", 500) or 500) < 500 or attempt == attempts - 1:
                raise
        L._backoff(attempt)
    _record(response.usage, judge)
    content, reasoning, calls = [], [], []
    for item in response.output or []:
        if item.type == "message":
            content.extend(part.text for part in item.content if getattr(part, "type", "") == "output_text")
        elif item.type == "function_call":
            calls.append({"id": item.call_id, "name": item.name, "arguments": item.arguments or "{}"})
        elif item.type == "reasoning":
            reasoning.extend(s.text for s in (getattr(item, "summary", None) or []) if getattr(s, "text", None))
    incomplete = getattr(response, "incomplete_details", None)
    if response.status == "incomplete" and getattr(incomplete, "reason", "") == "max_output_tokens":
        finish = "length"
    elif calls:
        finish = "tool_calls"
    else:
        finish = "stop"
    return SimpleNamespace(content="".join(content), reasoning="".join(reasoning) or None,
                           tool_calls=calls, finish_reason=finish)


L.LLM.complete = complete
