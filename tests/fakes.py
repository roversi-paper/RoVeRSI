"""A small deterministic stand-in for ServeLearnBench, for offline tests (no model calls).

Four case families. Two are "hidden": the documents give the wrong decision and only a learned rule
makes the agent right. A rule names a family ("family=<name>") and an outcome; the fake agent applies
the outcome of the rule for its case's family, otherwise the documents' decision. The fake learner
proposes a rule for every family with wrong cases, with the outcome given in its `policy`.
"""
from dataclasses import dataclass, field
import json
import re

from roversi import harness
from roversi.store import write

TRUTH = {"gift": ("deny", "verification_required"), "elec": ("approve", None),
         "plain": ("approve", None), "cap": ("deny", "cap_exceeded")}
DOCUMENTS = {"gift": ("approve", None), "elec": ("escalate", "over_limit"),
             "plain": ("approve", None), "cap": ("deny", "cap_exceeded")}
HIDDEN = {"gift", "elec"}
FAMILIES = ("gift", "elec", "plain", "cap")
RULE = re.compile(r"family=(\w+)[^:\n]*: (approve|deny with reason (\w+)|escalate with reason (\w+))\.")


@dataclass
class Task:
    task_id: str
    instruction: str
    z: dict = field(default_factory=dict)


class Scenario:
    """`windows` windows of `per_window` serving tasks (families in turn) and `tests_per_window` test tasks."""

    def __init__(self, windows=2, per_window=36, tests_per_window=8):
        self.name = "fake_banking"
        self.windows = list(range(windows))
        self.serving, self._tests = [], {}
        position = 0
        for w in self.windows:
            for i in range(per_window):
                position += 1
                self.serving.append(self._task(f"S{w}-{i:03d}", FAMILIES[i % 4], w, position))
            self._tests[w] = [self._task(f"T{w}-{i:03d}", FAMILIES[i % 4], w, None)
                              for i in range(tests_per_window)]

    @staticmethod
    def _task(task_id, family, window, position):
        decision, reason = TRUTH[family]
        z = {"window": window, "family": family, "decision": decision, "reason": reason,
             "case_id": "X-" + task_id, "stream_pos": position}
        return Task(task_id, f"Review case {task_id} (family={family}).", z)

    def serving_in(self, window):
        return [t for t in self.serving if t.z["window"] == window]

    def tests(self, window):
        return self._tests[window]

    def category(self, task):
        return "hidden" if task.z["family"] in HIDDEN else "fully_specified"


def agent_decision(task, extra_system):
    family = task.z["family"]
    for match in RULE.finditer(extra_system or ""):
        if match.group(1) == family:
            if match.group(2) == "approve":
                return ["approve", None]
            return [match.group(2).split()[0], match.group(3) or match.group(4)]
    return list(DOCUMENTS[family])


class Services:
    """Fake agent and learner.

    policy: family -> (decision, reason) the learner proposes for that family's wrong cases;
    fail: task ids whose next episode raises (an infrastructure error), once each;
    learner_fail: number of learner calls that raise before the learner answers;
    reward_noise: replace every reward by an arbitrary value (the method must never read rewards).
    """

    def __init__(self, policy=None, fail=(), learner_fail=0, reward_noise=False):
        self.policy = dict(policy if policy is not None else {f: TRUTH[f] for f in HIDDEN})
        self.fail = set(fail)
        self.learner_fail = learner_fail
        self.reward_noise = reward_noise
        self.episodes = 0
        self.learner_calls = 0

    def episode(self, task, extra_system, given=None):
        if task.task_id in self.fail:
            self.fail.discard(task.task_id)
            raise ConnectionError("simulated outage")
        self.episodes += 1
        decision = agent_decision(task, extra_system)
        truth = [task.z["decision"], task.z["reason"]]
        feedback = float(decision == (list(given) if given is not None else truth))
        reward = float(decision == truth)
        if self.reward_noise:
            reward = float(len(task.task_id + (extra_system or "")) % 2)
        record = (f"INSTRUCTION: {task.instruction}\n\n[step 1]\n  action: get_case_details({{}})\n"
                  f"  observation: {{\"family\": \"{task.z['family']}\"}}\n\n[step 2]\n"
                  f"  action: {decision[0]}_case({{}})\n\nScore: {int(100 * feedback)}/100.")
        return {"reward": reward, "feedback": feedback, "decision": decision, "tokens": {}, "record": record}

    def learner(self, prompt):
        if self.learner_fail > 0:
            self.learner_fail -= 1
            raise ConnectionError("simulated outage")
        self.learner_calls += 1
        data = json.loads(prompt.split("\nDATA:\n", 1)[1])
        deployed = {r["component"] for r in data["learned_rules"]}
        changes = []
        for family in FAMILIES:
            wrong = [c["label"] for c in data["cases"]
                     if c["score"] < 1 and f"family={family}" in c["case_instruction"]]
            name = f"rule/{family}-practice"
            if not wrong or family not in self.policy or name in deployed:
                continue
            decision, reason = self.policy[family]
            changes.append({"op": "ADD", "component": name, "condition": f"Cases with family={family}",
                            "decision": decision, "reason": reason, "hypothesis": "h", "fixes": wrong,
                            "group": family, "scope": [f"family={family}"]})
        return {"text": json.dumps({"analysis": "fake", "changes": changes}), "status": "completed", "tokens": None}


class Refuse:
    """Services for a replay from cache: any model call is an error."""

    def episode(self, *args, **kwargs):
        raise AssertionError("cache miss: episode")

    def learner(self, *args, **kwargs):
        raise AssertionError("cache miss: learner call")


def prepare(root, scenario, references=None, **overrides):
    """A prepared run on the fake scenario. `references` = {task_id: [decision, reason]} replaces the
    feedback reference of those serving tasks (the fake cases have no Banking attributes, so the
    systematic condition's W* cannot be computed for them; tests give the replaced references directly)."""
    manifest = harness.prepare(root, {"workers": 4, "episode_attempts": 1, **overrides}, scenario)
    if references:
        manifest["references"] = {tid: {"truth": None, "given": list(given), "family": None, "window": None}
                                  for tid, given in references.items()}
        manifest["noise"]["replaced"] = len(references)
        write(root / "manifest.json", manifest)
    return manifest
