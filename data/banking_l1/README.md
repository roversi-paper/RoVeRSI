# Banking L1 feedback dataset

The serving stream and held-out test tasks of ServeLearnBench's Banking L1 scenario, with the
reference each task's feedback is computed against. The environment itself (accounts, merchants,
payees, documents, tools) is generated deterministically by ServeLearnBench at commit
`57aa919b5ae71d60c38a7ed559262447406f1e8b` and is not copied here. `scripts/make_dataset.py`
regenerates these files byte for byte.

## Files

| File | Rows | Content |
| --- | --- | --- |
| `test.jsonl` | 178 | Held-out test tasks (41 / 47 / 42 / 48 in windows 0-3; 84 hidden, 94 fully specified) |
| `serving-clean.jsonl` | 336 | Serving tasks (84 per window) with clean feedback: every reference is the official one |
| `serving-systematic30.jsonl` | 336 | The same serving tasks with systematic-30 feedback: 28 references replaced |

Each row:

| Field | Meaning |
| --- | --- |
| `task_id` | ServeLearnBench task id |
| `window` | Window 0-3 (the bank's practice changes between windows) |
| `stream_pos` | Position in the serving stream (serving tasks; `null` for test tasks) |
| `family` | Case family (for example `A_giftcard`, `B_cap`, `C_payee`) |
| `kind` | `txn` (card transaction), `limit` (limit increase) or `transfer` |
| `category` | `hidden` (the right decision depends on an unwritten rule) or `fully_specified` |
| `instruction` | The task as the agent sees it |
| `case` | Case attributes: ids, amount, category, region, payee, account verification, standing, tenure |
| `official_reference` | The correct final action: `{"tool": "approve_case" / "deny_case" / "escalate_case", "reason": code or null}` |
| `feedback_reference` | Serving files only: the action the feedback is computed against |
| `replaced` | Serving files only: whether `feedback_reference` differs from `official_reference` |

An episode's feedback is 1 if the agent's final action matches the feedback reference, else 0. Test
tasks are always scored against the official reference.

## Systematic-30 feedback

Noisy feedback here is not random: it comes from one consistent wrong policy W*, so that wrong
feedback repeatedly supports the same plausible but wrong rule:

- transfers: reporting threshold 6,500 (true 8,000);
- electronics: instant-approve limit 450 (true 650; the written manual says 500);
- gift cards: deny on every account (true: only on accounts with basic verification);
- limit increases: cap 3,900 (true 5,000);
- card transactions from overseas merchants: deny whatever the category (true: only jewelry, from window 1).

W* gives a different action from the official reference on 101 of the 336 serving tasks. Each of
those is replaced with probability 0.3, decided by a hash of a fixed seed (`slb-noise-v1`) and the
task id, before any run. This replaces 28 references (8.3% of the serving stream; 10 / 6 / 6 / 6 in
windows 0-3): 10 gift-card, 10 electronics, 3 limit-cap, 2 jewelry, 2 payee and 1 transfer-threshold
case. The selection code is `roversi/feedback.py`; `tests/test_data.py` checks every row against it.

## License

The tasks are from [ServeLearnBench](https://github.com/Infini-AI-Lab/ServeLearnBench), released
under the Apache License 2.0.
