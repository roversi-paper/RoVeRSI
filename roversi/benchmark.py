"""ServeLearnBench access: scenario data, agent episodes, feedback against a (possibly replaced)
reference, and the learner model call."""
import os
import threading

from openai import OpenAI
from servelearnbench import agent, llm, protocol
from servelearnbench.domains.banking.tools import CASE_TABLES
from servelearnbench.engine.types import Action
from servelearnbench.scenarios import get_bundle, n_windows
from servelearnbench.scoring import category

from . import responses_api  # noqa: F401  (agent model calls go through the Responses API)
from .harness import SetupError

# `agent.run_episode` creates its environment through `agent.new_env` and does not return it. The
# environment's final state is needed to score the same episode against a replaced reference, so
# the environment created on this thread is recorded here.
_local = threading.local()
_new_env = agent.new_env


def _recording_new_env(bundle):
    env = _new_env(bundle)
    _local.env = env
    return env


agent.new_env = _recording_new_env


class Scenario:
    """A ServeLearnBench scenario: the serving stream (by window) and each window's test tasks."""

    def __init__(self, name):
        self.name = name
        self.bundle = get_bundle(name, fresh=True)
        self.domain = self.bundle["meta"]["domain"]
        self.serving = list(self.bundle["serving"])
        protocol.stamp_serving(self.serving)
        self.windows = list(range(n_windows(self.bundle)))
        self._tests = {}

    def serving_in(self, window):
        return [t for t in self.serving if t.z["window"] == window]

    def tests(self, window):
        if window not in self._tests:
            tests = self.bundle["test_set"](window)
            protocol.stamp_test(tests, self.bundle["serving"], window)
            self._tests[window] = tests
        return self._tests[window]

    def category(self, task):
        """"hidden" (depends on an unwritten rule) or "fully_specified"."""
        return category(self.domain, task.z.get("slice"))


STATUS_DECISION = {"approved": "approve", "denied": "deny", "escalated": "escalate"}


def decision(data, case_id):
    """[decision, reason] the episode left on its case (decisions are final, so this is the first
    valid decision call), or None if the case is still pending."""
    for table in CASE_TABLES:
        case = data.get(table, {}).get(case_id)
        if case is not None:
            verdict = STATUS_DECISION.get(case.get("status"))
            return [verdict, case.get("reason")] if verdict else None
    return None


def reference_action(case_id, verdict, reason):
    kwargs = {"case_id": case_id}
    if reason:
        kwargs["reason"] = reason
    return Action(name=f"{verdict}_case", kwargs=kwargs)


class Services:
    """Model access for the agent's episodes and the learner's calls.

    Calls go to the OpenAI API (Responses API) with the user's own key, OPENAI_API_KEY. OPENAI_BASE_URL
    (optional) points them to another endpoint that serves the same API.
    """

    def __init__(self, scenario, cfg):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SetupError("set OPENAI_API_KEY to your OpenAI API key")
        base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.scenario, self.cfg = scenario, cfg
        self.model = llm.LLM(llm.ModelConfig(model=cfg["actor_model"], base_url=base_url, api_key=api_key,
                                             reasoning_effort=cfg["actor_effort"]))
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=600, max_retries=3)

    def episode(self, task, extra_system, given=None):
        """One episode with `extra_system` appended to the agent's system prompt.

        "feedback" is the score the method sees: against `given` = [decision, reason] when the
        task's reference is replaced, else against the official reference. "reward" is always
        against the official reference; it is recorded for analysis and never used by the method.
        """
        _local.env = None
        result, trace, usage, _ = agent.run_episode(self.model, self.scenario.bundle, task,
                                                    extra_system=extra_system)
        env = _local.env
        if env is None:
            raise RuntimeError("the episode's environment was not recorded")
        feedback = result.reward
        if given is not None:
            replaced = task.model_copy(update={"actions": [reference_action(task.z["case_id"], *given)]})
            feedback = env.verifier.compute(agent_data=env.data, task=replaced, load_data=env.load_data,
                                            tools_map=env.tools_map, trajectory=env.trajectory).reward
        return {"reward": float(result.reward), "feedback": float(feedback),
                "decision": decision(env.data, task.z["case_id"]), "tokens": usage,
                "record": protocol.episode_record(task.instruction, trace, feedback)}

    def learner(self, prompt):
        """One learner call (plain text out)."""
        response = self.client.responses.create(
            model=self.cfg["learner_model"], input=[{"role": "user", "content": prompt}], store=False,
            reasoning={"effort": self.cfg["learner_effort"]},
            max_output_tokens=self.cfg["learner_max_output_tokens"])
        text = "".join(part.text for item in response.output or [] if item.type == "message"
                       for part in item.content if getattr(part, "type", "") == "output_text")
        usage = response.usage
        return {"text": text, "status": response.status,
                "tokens": {"input": usage.input_tokens, "output": usage.output_tokens} if usage else None}
