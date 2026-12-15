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

> **Status:** scaffold. The graph, shared state, routing and safeguards are
> real and tested. The Judge reads WixQA-RAG's recorded runs (`ARGO_WIXQA_ROOT`);
> the Runner and the Optimizer are still deterministic stubs (see [Roadmap](#roadmap)).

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
  supervisor reject one hypothesis and adopt the next will be linked here.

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

The CLI exits with 0 when a config is adopted and 1 when the loop stops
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
- [ ] Experiment Runner: write configs and call the WixQA-RAG CLI via subprocess, parse cost and latency.
- [x] Judge: read recorded runs, compute Δ per breakdown vs baseline, list lost questions.
- [ ] Optimizer: LLM reflection over failing questions with a structured hypothesis output, through `langchain-openai`.
- [ ] LangSmith trace link and graph screenshot in this README.
