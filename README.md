# ARGO: Autonomous RAG Graph Optimizer

ARGO is a team of agents, coordinated by a LangGraph supervisor, that turns RAG
evaluation from "run a script, read a table, guess the next change" into a
closed loop: analyse failures, propose a change, run it, judge it, and either
adopt it or try again, within a hard budget.

It is built to drive the WixQA-RAG
pipeline, which already has the measurement base: a 6,221-article corpus, the
200-question `golden-001` set, configs in `evals/configs/`, runs in
`evals/runs/`, LLM judges in `evals/judges/` and a tagged baseline in
`evals/baseline.json`.

> **Status:** the graph, shared state, routing and safeguards are real and
> tested. The Judge reads WixQA-RAG's recorded runs (`ARGO_WIXQA_ROOT`), the
> Optimizer proposes with `gpt-6.1-terra` and the Runner starts WixQA-RAG runs by
> label. The first full session is recorded under [First session](#first-session).

## Architecture

```
                     ┌──────────────────────────┐
                     │    LangGraph Supervisor  │
                     │   (orchestrator, router) │
                     └─────────────┬────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Experiment      │     │  RAG Judge &     │     │  Prompt & Arch   │
│  Runner Agent    │     │  Metric Agent    │     │  Optimizer Agent │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

Every worker returns to the supervisor, and only the supervisor decides what
happens next.

| Agent | Responsibility | Tools (planned) |
|---|---|---|
| **Supervisor** | Takes the developer's goal, routes between agents, enforces the cost cap and iteration limit, decides `adopted` or `rejected`. | None. Plain, deterministic code, no model. |
| **Experiment Runner** | Writes a config to `evals/configs/`, runs `python -m wixqa_rag run ...` on `golden-001`, stores output in `evals/runs/`, records cost and latency. | Project CLI, JSON config editing. |
| **RAG Judge & Metric Evaluator** | Runs the calibrated judge from `evals/judges/`, compares against the `baseline` tag, breaks results down by single- vs multi-article, tracks "No answer" and hallucination, and samples questions the baseline passed but the new run failed. | Judge CLI, baseline file. |
| **Prompt & Arch Optimizer** | Reflects on the failing questions and proposes the next change: generator prompt, chunking, RRF weights, `k`, reranking, or a patch to `src/`. | LLM reflection. |

The supervisor's routing is intentionally not an LLM call. Agents may be as
creative as they like, but the decision to spend more money or stop is plain
code that is unit-tested.

## Workflow

Example goal: *"Improve multi-article questions; accuracy there is only 39%.
Keep latency under 2.5 s."*

1. **Supervisor → Judge.** Read the `Baseline (10 passages)` metrics and
   sample the multi-article questions that fail.
2. **Supervisor → Optimizer.** Study the failures and propose a change, for
   example retrieve 20 passages then rerank, or change the passage prefix.
3. **Supervisor → Runner.** Write `exp-k20-rerank.json`, run it on
   `golden-001`, report cost and latency.
4. **Supervisor → Judge.** Score the run, compute Δ vs baseline, and check
   that single-article questions did not regress.
5. **Supervisor decides.**
   - Target metric up, guarded metrics flat, latency within limit → **adopted**.
   - Otherwise → back to the Optimizer with the failures, until a limit is hit,
     then **rejected** with the best run found so far.

## First session

Session `20261215T113350Z-multi-article`, run in CI on 2026-12-15
([ARGO workflow run](https://github.com/s-nahornyi-tech/ARGO/actions/runs/49530472230)).

**Goal.** Raise `multi_article_gold_found`, the share of multi-article questions
of `golden-001` whose gold articles are all retrieved, over the baseline run
`20261203T154719Z-baseline-k10`, without a median latency above 2.5 s, within
the cap of 1.50 US dollars and 3 cycles.

**Hypotheses.**

| Cycle | Change | WixQA-RAG run | Verdict |
|---|---|---|---|
| 1 | `retrieval.top_k` 10 → 20 | `20261215T113636Z-argo-retrieval-top-k-20` | adopted |

**The run against the baseline.** Share of questions with all gold articles
retrieved, from each run's `summary.json`:

| | Baseline `…-baseline-k10` | Candidate `…-top-k-20` |
|---|---|---|
| Multi-article (41 questions), target | 0.390 (16) | 0.634 (26) |
| Single-article (159 questions), guarded | 0.786 (125) | 0.830 (132) |
| All (200 questions) | 0.705 (141) | 0.790 (158) |
| Median latency, all questions | 1.61 s | 1.53 s |
| p95 latency, all questions | 2.38 s | 2.55 s |
| Cost of the WixQA-RAG run | 0.0650 USD | 0.1208 USD |

The latency limit applies to the median; the candidate's p95 is above 2.5 s.

**Decision.** `adopted` after 1 of 3 cycles, stop reason
"20261215T113636Z-argo-retrieval-top-k-20 beats the baseline". Best run:
`20261215T113636Z-argo-retrieval-top-k-20`.

**Cost.** The session spent 0.124747 US dollars of the 1.50 cap: 0.12077062 for
the WixQA-RAG run, the rest for the Optimizer's and the Judge's model calls.

**Trace.** [LangSmith trace `01a2797a-f429-7750-af6a-ad6ad6049da5`](https://eu.smith.langchain.com/o/23c4f590-91d1-49c0-b93e-17c0752106b7/projects/p/8aacc9e1-53bf-489c-8fac-b0da27cfeec2/trace/01a2797a-f429-7750-af6a-ad6ad6049da5)
(EU instance, project `argo-acceptance`; opening it needs access to that
workspace) shows the hypothesis, its run and the supervisor's verdict.

**Records.** The run is recorded in WixQA-RAG under
`evals/runs/20261215T113636Z-argo-retrieval-top-k-20/` on the session's branch
`012-argo-20261215t113350z-multi-article`
([WixQA-RAG#52](https://github.com/s-nahornyi-tech/WixQA-RAG/pull/52)). The
baseline's figures are from `evals/runs/20261203T154719Z-baseline-k10/` on
WixQA-RAG's `main`. Making the candidate WixQA-RAG's new baseline is the owner's
decision in WixQA-RAG; ARGO does not change `evals/baseline.json`.

## Shared state

`src/argo/state.py` defines the `EvaluationState` that flows through the graph:

```python
class EvaluationState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    target_metric: str                 # e.g. "multi_article_gold_found"
    current_baseline: dict             # contents of evals/baseline.json
    active_config_path: str            # config under test
    latest_run_id: str                 # run id under evals/runs/
    metrics_history: Annotated[list[RunEvaluation], operator.add]
    total_cost_spent: float            # cumulative $
    iteration_count: int               # completed optimize -> run -> judge cycles
    next_node: str                     # runner | judge | optimizer | FINISH
    # added so routing and stopping are explicit
    hypothesis: str
    candidate: dict | None             # optimizer's proposed change
    last_node: str                     # which agent just ran
    failure_sample: list[str]          # question ids for the optimizer
    best_run: RunEvaluation | None
    decision: str                      # adopted | rejected
    stop_reason: str
```

## Safeguards

Defined in `ArgoSettings` (`src/argo/settings.py`) and enforced in
`src/argo/guards.py`:

- **Cost cap.** Default $1.50 for a whole session. The supervisor checks spend
  before every dispatch, and will not start a new cycle if the estimated cost of
  that cycle would cross the cap. When it stops, it reports the best run found.
- **Loop control.** At most 3 optimize → run → judge cycles by default. A
  LangGraph `recursion_limit` derived from that number is a second line of
  defence.
- **Acceptance rule.** A run is adopted only if the target metric gains at
  least `min_improvement`, no guarded metric (by default
  `single_article_gold_found`) drops more than `max_regression`, and latency
  stays within `max_latency_s`.
- **Traceability.** Every session gets an id, its start time in UTC and a short
  name, for example `20261219T101500Z-multi-article`, the form of `Run:` in a
  pull request. With the LangSmith variables of `.env.example` exported in the
  shell (ARGO does not read `.env` itself), the session is traced to the
  LangSmith agent `my-github-agent`, environment `local`, in the EU region,
  under that id, tagged `target:<metric>` and `verdict:<decision>`, with every
  supervisor decision and agent step inside, and flushed before the CLI exits.
  Without `LANGSMITH_TRACING=true` nothing is sent. How to trace and find
  traces: `.claude/skills/langchain-agent-tracing/SKILL.md` (from
  langchain-ai/langchain-skills, MIT). A trace showing the
  supervisor decide on a hypothesis is linked under [First session](#first-session).

## Quick start

[uv](https://docs.astral.sh/uv/) manages the environment; `uv.lock` is the lock file and
`.python-version` names the Python version.

```bash
uv sync --locked
uv run pytest -q

# end-to-end dry run with stub agents on the baseline of tests/data/wixqa,
# a trimmed copy of WixQA-RAG's records
uv run argo "Improve multi-article recall without exceeding 2.5s latency"

# judge a recorded WixQA-RAG run against the current baseline, at no cost
ARGO_WIXQA_ROOT=../WixQA-RAG uv run argo "Improve multi-article recall" \
    --replay 20261130T080441Z-exp-rerank-n50 --max-iterations 1
```

A live session (issue #11) uses the real team: the Optimizer and the Judge call their models,
and the Runner starts each WixQA-RAG run only after a yes for that run, typed on the terminal or,
with `--approve label`, given as the label `run:<name>` on the session's WixQA-RAG pull request.
It needs `OPENAI_API_KEY`, `ARGO_WIXQA_TOKEN` and a clean clone of WixQA-RAG, which the session
moves to its WixQA-RAG branch to read the runs recorded there. In CI it runs under the label
`acceptance:session`.

```bash
uv run argo "Raise multi-article recall without median latency above 2.5 s" \
    --live --wixqa-root ../WixQA-RAG --name multi-article --summary session.json
```

The experiment on correct answers (`experiments/001-answer-correctness.md`) gives the Optimizer
and a random draw the same number of attempts on one closed list of changes, and repeats the best
candidate. Its free check needs no key and simulates the runs; the real one runs in CI under the
label `acceptance:correct`.

```bash
uv run python -m argo.correctness --dry-run --out record.json
```

The CLI `argo` exits with 0 when a config is adopted and 1 when the loop stops
without one.

## Layout

```
src/argo/
  state.py          EvaluationState and initial_state()
  settings.py       ArgoSettings: cost cap, iteration limit, acceptance thresholds
  guards.py         pure functions for budget, loop and acceptance checks
  supervisor.py     routing and stop decisions
  graph.py          LangGraph wiring and recursion limit
  session.py        session id and LangSmith trace of a session
  agents/
    base.py         Agent protocol and Team
    stubs.py        deterministic Runner, Judge and Optimizer stand-ins
  correctness/      the experiment on correct answers
    catalog.py      the closed list of changes
    rule.py         the decision rule and its noise estimate
    analysis.py     the cause of each wrong answer
    proposers.py    the Optimizer's model and the random draw
    experiment.py   attempts, repeat and the record
  cli.py            `argo` command
tests/
  test_guards.py    cost cap, iteration limit, acceptance rule
  test_graph.py     end-to-end routing with scripted judge results
  test_session.py   session id and tracing against a mock LangSmith client
```

## Contributing

`PROJECT.md` holds the project's facts, limits and open decisions. Pull requests follow the
convention there (Conventional Commits titles, `<type>/<short-name>` branches and `Run:` /
`Compared-With:` closing lines), checked by the `pr-convention` workflow. Work is tracked in
issues. The agent roles that build this repository live in `.claude/agents/`; an experiment is
written from `docs/templates/experiment.md` before it runs.

## Roadmap

- [x] Map the real `evals/baseline.json` and `evals/runs/` schemas from WixQA-RAG.
- [x] Experiment Runner: write the config and start its WixQA-RAG run by label, read cost and latency from the record.
- [x] Judge: read recorded runs, compute Δ per breakdown vs baseline, list lost questions.
- [x] Optimizer: propose one config change per cycle from the failing questions, with `gpt-6.1-terra` through `langchain-openai`.
- [x] LangSmith trace link of a session in this README ([First session](#first-session)).
- [ ] Graph screenshot in this README.
