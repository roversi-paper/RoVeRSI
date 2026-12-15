# RoVeRSI on ServeLearnBench

Code and data for the ServeLearnBench experiments of **RoVeRSI: Rolling-Verified Recursive
Self-Improvement from Noisy Feedback in Batched Data Streams**.

RoVeRSI improves a fixed LLM agent while it serves a stream of tasks. The agent's model never
changes; only a set of short rules appended to its system prompt does. After each task the agent
receives one bit of feedback (was the final decision judged correct?), and that feedback can be
wrong. RoVeRSI proposes rule changes from the stream, verifies each one on later tasks before it
enters the agent, and keeps checking merged rules so that a rule that stops helping is removed.

This repository contains:

| Path | What |
| --- | --- |
| `roversi/` | The method, the ServeLearnBench adapter, and the command line |
| `configs/` | The reported configurations and the ablations |
| `data/banking_l1/` | The feedback dataset: serving tasks with their (clean or noisy) feedback reference, and the held-out test tasks |
| `tests/` | Offline tests (no model access) |
| `scripts/make_dataset.py` | Regenerates `data/banking_l1` from ServeLearnBench |

## Results in the paper

ServeLearnBench Banking L1, 4 windows. Held-out test: each window's test tasks run with the agent's
rules at the end of that window (178 tasks), scored against the official reference. Online: the
official-reference accuracy of the agent's serving runs over the stream (336 tasks).

| Feedback | Held-out test | Hidden-rule tasks (84) | Fully specified tasks (94) | Online |
| --- | --- | --- | --- | --- |
| Clean | 97.75 | 97.62 | 97.87 | 89.58 |
| Systematic-30 (noisy) | 92.70 | 88.10 | 96.81 | 87.80 |

LLM outputs are not deterministic, so a new run of the same configuration gives different numbers.

## The method

Serving tasks arrive in batches of 12. For each batch, with the current agent `A` fixed:

1. **Serve.** Run `A` on every task of the batch.
2. **Verify candidates on later tasks.** Each open candidate change `u` (proposed in an earlier
   batch) is run as `A + u` on this batch's tasks in its region. On each task
   `D = s(A + u) - s(A)` and `S_u += D`. The candidate is merged when `S_u >= H_merge` and its
   in-region differences sum to a positive value, and rejected when `S_u <= -H_reject`. It expires
   after 10 batches or after 12 comparisons in which it changed the agent's decision.
3. **Monitor merged rules.** Each merged rule `u` is checked by running `A - u` (the agent with that
   rule's previous version restored) on this batch's tasks in its region:
   `D = s(A) - s(A - u)` and `W_u = max(0, W_u - D)`. The rule is removed when `W_u >= H_remove`.
   Each rule keeps a version stack; only its current version is monitored, and removing it restores
   the version below.
4. **Propose and screen.** One learner call reads every case of the batch (right and wrong) and the
   window's earlier wrong cases, and proposes up to 3 changes (ADD, REPLACE or REMOVE of one rule,
   each written as a condition plus one decision and reason code), each with the cases it should
   fix and a scope (1-3 literal strings that select cases of the same type). The host screens each
   change on a panel: its claimed fixes plus same-type cases of the window so far (cases that
   contain all its scope strings), or, when there are fewer than two, cases of the batch the agent
   already got right. When the learner's outcome gains fewer than n/2 cases on the claimed fixes,
   n = min(3, #fixes), the host also runs the other documented outcomes for the same condition on
   n of the fixes and switches to the best one if it turns at least min(2, n) of them right and
   more than the learner's outcome did. A change with a net gain of at least one case on its claimed
   fixes and no net loss on the other panel cases becomes a candidate. The panel is the change's own
   source cases, so screening only selects candidates; merging needs step 2.

Merges and removals take effect at the batch boundary, at most one per rule. A candidate that
qualifies for a merge waits if its rule changed at this boundary or the agent already holds 12 rules;
it can still be rejected or expire while it waits. A change that repeats an open candidate, a rejected
candidate or a removed rule is not opened as a candidate. Every score `s` the method uses is
**feedback**, which may be wrong; the official-reference score ("reward") is recorded for analysis
only and never read by the method (`tests/test_method.py::test_decisions_never_depend_on_rewards`).

**Regions.** A task is in the region of a change if its case instruction or its serving episode
(tool calls, documents read, observations; not the feedback) contains one of the change's scope
strings. Verification uses up to 12 region tasks and 1 task outside the region per batch;
monitoring uses up to 6 and 1. A change without a usable scope uses 6 (verification) or 4
(monitoring) tasks of the batch. Tasks are picked by a seeded hash, and a change is never verified
or monitored on the cases it was screened on.

| Paper | Configuration key | Reported value |
| --- | --- | --- |
| `H_merge` | `merge_at` | 1 |
| `H_reject` | `reject_at` | 1.5 |
| `H_remove` | `remove_at` | 3 |

All settings, with a comment each, are in `roversi/config.py`; the defaults are the reported
configuration.

## Install

Python 3.12 or later.

```bash
pip install -e ".[test]"
```

This installs ServeLearnBench from GitHub at the pinned commit
`57aa919b5ae71d60c38a7ed559262447406f1e8b`.

## Run

The agent and the learner are OpenAI models, called through the OpenAI Responses API with your own
API key. The reported configuration uses `gpt-5.6-terra` with medium reasoning effort for both;
`actor_model`, `actor_effort`, `learner_model` and `learner_effort` in a configuration file choose
others.

```bash
export OPENAI_API_KEY=sk-...    # your OpenAI API key
```

```bash
python -m roversi prepare runs/my-run --config configs/roversi-systematic30.json
python -m roversi run runs/my-run
python -m roversi score runs/my-run
```

`prepare` writes the run's manifest: the full configuration and the replaced feedback references,
fixed before any episode runs. `run` executes the stream and caches every episode and learner
response on disk. An interrupted run resumes where it stopped with the same command: cached outputs
are never requested again, and nothing of an unfinished batch is finalized. On an infrastructure
error (an episode or learner call that still fails after its retries) `run` stops with exit code 3;
run the same command again; `pause.json` in the batch directory lists the failed calls and their
errors. `--stop-after N` stops after N batches (a smoke test). A full run of the reported
configuration makes roughly 2,000-3,000 agent episodes and 28 learner calls. Run one `run` command per
run directory at a time. On Windows, keep run directories short (job file names include rule names)
or enable long paths.

A run directory holds:

```
manifest.json                  configuration, serving stream, replaced references
stream/w<window>/b<batch>/
  jobs/main__<task>.json       serving episodes of the current agent
  jobs/candidate__<rule>__<task>.json   verification episodes (A + u)
  jobs/monitor__<unit>__<task>.json     monitoring episodes (A - u)
  proposal/response.json       the learner's response (and the case labels it was given)
  proposal/change-<k>/...      screening episodes (and the outcome sweep)
  proposal/records.json        screening results
  boundary.json                the batch's decisions, scores and screening results
  state-after.json             the method's state after the batch boundary
tests/w<window>/<rules-hash>__<task>.json   held-out test episodes
tests/w<window>.json           held-out test result of the window
summary.json                   per-window results and the final state
```

Each episode file has the agent's final `decision`, its `feedback` (the score the method sees),
its `reward` (against the official reference; analysis only), the full episode `record`, and
`extra_sha256`, the hash of the rules it ran with.

## Configurations

| File | Run |
| --- | --- |
| `configs/roversi-clean.json` | RoVeRSI, clean feedback (reported) |
| `configs/roversi-systematic30.json` | RoVeRSI, systematic-30 feedback (reported) |
| `configs/ablation-monitoring-only-*.json` | No verification: a change that passes screening merges at once; monitoring stays on |
| `configs/ablation-neither-*.json` | No verification and no monitoring |
| `configs/ablation-verification-only-systematic30.json` | Verification without removal (`remove_at` above any reachable value; monitoring still runs and its counts are still shown to the learner) |

In the paper, the verification-only result continues the reported systematic-30 run from window 3,
batch 1 with removal disabled (the run before that point is the same, since no rule was removed
before it); this configuration runs the whole stream that way.

## Data

`data/banking_l1/` is described in its own [README](data/banking_l1/README.md). In short: 336
serving tasks in 4 windows and 178 held-out test tasks (84 that depend on an unwritten rule, 94
fully specified by the documents). Under systematic-30 feedback, a consistent wrong policy W*
replaces the feedback reference of 28 serving tasks (8.3%): of the 101 serving tasks on which W*
disagrees with the official reference, each is replaced with probability 0.3, chosen by a seeded
hash before any run. Test tasks are always scored against the official reference.

## Tests

```bash
pytest
```

The tests need no model access. `tests/test_method.py` runs the method end to end on a small
deterministic fake benchmark (`tests/fakes.py`): verification merges and rejections, monitoring
removal, the ablations, that decisions never depend on rewards, resuming after an interruption or an
infrastructure failure, and replay of a finished run from its cache. `tests/test_data.py` checks the
dataset against the feedback conditions and, with ServeLearnBench installed, that the code
regenerates it byte for byte and that a prepared run uses exactly its references.

## Acknowledgements

The Banking L1 environment, tasks and agent harness are from
[ServeLearnBench](https://github.com/Infini-AI-Lab/ServeLearnBench) (Apache-2.0), used unmodified at
the pinned commit; the dataset files here add the feedback references. `roversi/responses_api.py`
routes ServeLearnBench's agent model calls through the OpenAI Responses API without changing the
package.
