"""Run configuration: defaults (the reported RoVeRSI configuration on ServeLearnBench) and checks."""
import math

from .feedback import CONDITIONS

DEFAULTS = {
    # Benchmark and feedback.
    "scenario": "banking_l1",
    "condition": "clean",            # "clean" or "systematic" (a consistent wrong policy W*)
    "noise_rate": 0.3,               # "systematic": chance that a serving reference W* disagrees with is replaced
    "noise_seed": "slb-noise-v1",    # which references are replaced (fixed before any run)
    "seed": "slb-ours-seed-s1",      # the method's task picks (hash-ranked, no random generator)
    # Models (agent and learner; OpenAI API model ids) and execution.
    "actor_model": "gpt-5.6-terra", "actor_effort": "medium",
    "learner_model": "gpt-5.6-terra", "learner_effort": "medium", "learner_max_output_tokens": 8192,
    "workers": 16,                   # parallel episodes
    "episode_attempts": 3,           # retries of an episode on infrastructure errors
    "batch_size": 12,                # serving tasks per batch
    # Proposal and screening (proposal.py).
    "max_changes": 3,                # changes the learner may propose per batch
    "prior_failures": 24,            # earlier wrong cases of the window shown to the learner
    "attempt_memory": 12,            # earlier screened changes shown to the learner
    "memory_entries": 8,             # rejected candidates / removed rules shown to the learner
    "panel_support": 8,              # claimed fixes on a screening panel
    "panel_passed": 8,               # cases already right added to a panel without a usable scope
    "panel_scope_max": 20,           # size of a same-type (scope) screening panel
    "screen_min_gain": 1,            # cases a change must turn right among its claimed fixes
    "screen_other_min": 0,           # least net change on the other panel cases
    "sweep": True,                   # host outcome sweep
    "sweep_cases": 3,                # claimed fixes the sweep runs on
    "rule_chars": 1200,              # longest rule text
    "equivalence_threshold": 0.9,    # text similarity at which a change repeats a removed one
    "max_rules": 12,                 # most rules in the agent
    # Verification of candidates on later tasks.
    "verification": True,            # False (ablation): merge right after screening
    "merge_at": 1,                   # merge when S_u >= merge_at (and the in-region sum is positive)
    "reject_at": 1.5,                # reject when S_u <= -reject_at
    "cand_max_batches": 10,          # a candidate expires after this many batches ...
    "cand_max_evals": 12,            # ... or this many comparisons where the decision differed
    "cand_max_open": 12,             # open candidates at a time
    "cand_per_component": 2,         # open candidates per rule name
    "cand_region_max": 12,           # in-region tasks per candidate and batch
    "cand_outside": 1,               # out-of-region tasks per candidate and batch
    "cand_noscope": 6,               # tasks per batch for a candidate without a usable scope
    # Monitoring of merged rules.
    "monitoring": True,              # False (ablation): no monitoring runs and no removal
    "remove_at": 3,                  # remove when W_u >= remove_at
    "mon_region_max": 6,
    "mon_outside": 1,
    "mon_noscope": 4,
}

_TEXT = ("scenario", "noise_seed", "seed", "actor_model", "actor_effort", "learner_model", "learner_effort")
_FLAGS = ("sweep", "verification", "monitoring")
_INTEGERS = {
    "learner_max_output_tokens": (256, 1_000_000), "workers": (1, 256), "episode_attempts": (1, 10),
    "batch_size": (1, 1000), "max_changes": (1, 20), "prior_failures": (0, 1000), "attempt_memory": (0, 1000),
    "memory_entries": (0, 1000), "panel_support": (1, 100), "panel_passed": (0, 100),
    "panel_scope_max": (1, 1000), "screen_min_gain": (1, 100), "screen_other_min": (-100, 100),
    "sweep_cases": (1, 100), "rule_chars": (1, 100_000), "max_rules": (1, 1000),
    "cand_max_batches": (1, 10_000), "cand_max_evals": (1, 10_000), "cand_max_open": (1, 1000),
    "cand_per_component": (1, 100), "cand_region_max": (0, 1000), "cand_outside": (0, 1000),
    "cand_noscope": (0, 1000), "mon_region_max": (0, 1000), "mon_outside": (0, 1000), "mon_noscope": (0, 1000),
}
_NUMBERS = {"noise_rate": (0.0, 0.5), "equivalence_threshold": (0.5, 1.0), "merge_at": (0.0, 1000.0),
            "reject_at": (0.0, 1000.0), "remove_at": (0.0, 1000.0)}


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def config(overrides=None):
    """The full configuration: DEFAULTS updated with `overrides`, checked. Raises ValueError."""
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("configuration overrides must be a JSON object")
    overrides = dict(overrides)
    unknown = sorted(set(overrides) - set(DEFAULTS))
    if unknown:
        raise ValueError("unknown configuration keys: " + ", ".join(unknown))
    cfg = {**DEFAULTS, **overrides}
    if cfg["condition"] not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    for key in _TEXT:
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"{key} must be a non-empty string")
    for key in _FLAGS:
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key, (low, high) in _INTEGERS.items():
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    for key, (low, high) in _NUMBERS.items():
        if not _is_number(cfg[key]) or not low <= cfg[key] <= high:
            raise ValueError(f"{key} must be a number in [{low}, {high}]")
    if cfg["noise_rate"] >= 0.5:
        raise ValueError("noise_rate must be below 0.5 (a replaced reference must stay the exception)")
    if cfg["merge_at"] <= 0 or cfg["reject_at"] <= 0 or cfg["remove_at"] <= 0:
        raise ValueError("merge_at, reject_at and remove_at must be positive")
    return cfg
