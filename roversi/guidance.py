"""How learned rules are shown to the agent, and the case/account-id leakage pattern."""
import re

# Case and account ids never recur; a rule that names one cannot generalise.
CASE_OR_ACCOUNT_ID = re.compile(r"\b(?:TXN|LIM|TRF|ACC)-\d{3,}\b")


def render(rules):
    """Text appended to the agent's system prompt ({"rule/<name>": {"text": ...}}; empty for no rules)."""
    if not rules:
        return ""
    lines = ["# Learned guidance from earlier cases",
             "Apply an item only when its stated condition holds; otherwise follow the documents."]
    for name in sorted(rules):
        lines += ["", "## " + name.split("/", 1)[1], rules[name]["text"]]
    return "\n".join(lines)
