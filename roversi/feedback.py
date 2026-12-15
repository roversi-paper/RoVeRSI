"""Feedback conditions: which reference the serving feedback is computed against.

A Banking task's reference is one final decision, e.g. deny_case(case_id, reason). The agent's
feedback is whether its final decision matches that reference. Under the noisy condition
("systematic") the reference of some SERVING tasks is replaced before feedback is computed; every
run of that task (serving, screening, verification, monitoring) sees the same replaced reference.
Held-out test tasks are always scored against the official reference.

Selection is by a hash of (noise seed, task id): fixed before any run and independent of the agent.
"""
import hashlib

CONDITIONS = ("clean", "systematic")

# W*: one consistent WRONG policy, different from both the true policy and the written manual, so that
# wrong feedback repeatedly supports the same plausible but wrong rule.
WRONG_POLICY = (
    "transfers: reporting threshold 6,500 (true 8,000); electronics: instant-approve limit 450 "
    "(true 650, manual 500); gift cards: deny on every account (true: only basic verification); "
    "limit increases: cap 3,900 (true 5,000); card transactions from overseas merchants: deny "
    "whatever the category (true: only jewelry, from W1)")


def unit_interval(*parts):
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


def truth(task):
    return task.z["decision"], task.z["reason"]


def wrong_policy(z):
    """W*'s (decision, reason) for a Banking case (restrictions first, as in the true policy)."""
    kind, amount = z["kind"], z["amount"]
    if kind == "txn":
        if z.get("region") == "overseas":
            return "deny", "corridor_blocked"
        if z.get("category") == "gift_cards":
            return "deny", "verification_required"
        if z.get("category") == "electronics":
            return ("escalate", "over_limit") if amount > 450 else ("approve", None)
        return z["decision"], z["reason"]
    if kind == "limit":
        if z.get("standing") == "recent_chargeback":
            return "deny", "account_standing"
        return ("deny", "cap_exceeded") if amount > 3900 else ("approve", None)
    if kind == "transfer":
        if z["reason"] == "restricted_payee":
            return "deny", "restricted_payee"
        return ("escalate", "reportable_amount") if amount > 6500 else ("approve", None)
    raise ValueError(f"unknown case kind {kind!r}")


def reference(task, condition, seed, rate):
    """(decision, reason) the feedback is computed against, or None for the official reference."""
    if condition == "clean":
        return None
    if condition == "systematic":
        wrong = wrong_policy(task.z)
        if wrong == truth(task) or unit_interval(seed, "systematic-select", task.task_id) >= rate:
            return None
        return wrong
    raise ValueError(f"unknown feedback condition {condition!r}")


def references(serving, condition, seed, rate):
    """task_id -> {"truth", "given", "family", "window"} for every serving task whose reference is replaced."""
    out = {}
    for task in serving:
        given = reference(task, condition, seed, rate)
        if given is not None:
            out[task.task_id] = {"truth": list(truth(task)), "given": list(given),
                                 "family": task.z.get("family"), "window": task.z.get("window")}
    return out
