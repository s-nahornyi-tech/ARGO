# ARGO: Autonomous RAG Graph Optimizer

ARGO searches for configuration changes to the [WixQA-RAG](https://github.com/s-nahornyi-tech/WixQA-RAG)
pipeline that improve its metrics on the golden set `golden-001` (200 questions over a corpus of
6,221 Wix help articles), within hard limits on cost, iterations and latency. A team of agents
under a LangGraph supervisor analyses failures, proposes one change, runs it, judges it against
the baseline, and adopts it or tries again. Every decision names the recorded run behind it.

- [Results on golden-001](#results-on-golden-001)
- [How a decision is made](#how-a-decision-is-made)
- [Cost control](#cost-control)
- [Rejected experiments: regressions caught before adoption](#rejected-experiments-regressions-caught-before-adoption)
- [Quick start](#quick-start)
- [Records](#records)

## Results on golden-001

### ARGO's first session: retrieval of multi-article questions

Session `20261215T113350Z-multi-article` was given the goal *"raise the share of multi-article
questions whose gold articles all reach the generator, without median latency above 2.5 s"*.
In its first cycle the Optimizer proposed `retrieval.top_k` 10 → 20, the Runner measured it, and
the Supervisor adopted it.

| | Baseline `top_k` 10 | ARGO candidate `top_k` 20 | Change |
|---|---:|---:|---:|
| **Multi-article, all gold articles found** (41 questions, target) | 16 (39.0 %) | **26 (63.4 %)** | **+10** |
| Single-article, gold article found (159 questions, guarded) | 125 (78.6 %) | 132 (83.0 %) | +7 |
| All questions (200) | 141 (70.5 %) | 158 (79.0 %) | +17 |
| Median latency | 1.61 s | 1.53 s | −0.08 s |
| Cost of the WixQA-RAG run | $0.065 | $0.121 | +$0.056 |
| **Cost of the whole session** | | **$0.125 of the $1.50 cap** | 1 of 3 cycles |

```mermaid
---
config:
  themeVariables:
    xyChart:
        plotColorPalette: "#4C78A8, #E45756"
---
xychart-beta
    title "Multi-article questions with every gold article retrieved (of 41)"
    x-axis ["Baseline top_k 10", "ARGO: top_k 20"]
    y-axis "Questions" 0 --> 41
    bar [16, 26]
```

The candidate's p95 latency is 2.55 s; the limit applies to the median.

### Answer quality: the latest experiments on the pipeline

The pipeline has since moved on to a larger embedding model, and its answers are now judged on
*correct* by a calibrated LLM judge (`judge-002`, TPR 100 of 100 and TNR 95 of 100 on its
calibration set). The current reference answers **98 of 200** questions correctly. The three
experiments below were each one change against that reference, measured by a full run on
`golden-001` and judged. They were made in WixQA-RAG under the same one-change rule and acceptance
thresholds that ARGO enforces, not by an ARGO session: an ARGO session today scores retrieval
metrics and does not judge answers.

| Experiment | Change against the reference | Correct (of 200) | "No answer" | Run cost | Decision |
|---|---|---:|---:|---:|---|
| Reference | `top_k` 20, no article selection | **98** | 11 | $0.132 | current baseline config |
| Neighbor passages ±1 | the passage before and after each passage | 97 | 14 | $0.203 | not adopted |
| 30 passages | `top_k` 20 → 30 | 97 | 17 | $0.190 | not adopted |
| 40 passages | `top_k` 20 → 40 | 92 | 12 | $0.247 | not adopted |

```mermaid
---
config:
  themeVariables:
    xyChart:
        plotColorPalette: "#4C78A8, #E45756"
---
xychart-beta
    title "Correct answers on golden-001 (of 200), reference = 98"
    x-axis ["Reference", "Neighbors ±1", "30 passages", "40 passages"]
    y-axis "Correct answers" 85 --> 100
    bar [98, 97, 97, 92]
    line [98, 98, 98, 98]
```

The bars are the judged runs; the red line is the reference of 98. The axis starts at 85. None of the three changes cleared
the bar of +2 correct answers (+0.01), so the baseline config stays as it is.

## How a decision is made

```mermaid
flowchart LR
    G([Goal in plain words]) --> S
    S{{"Supervisor<br/>plain code, no model"}}
    S -->|"1 · analyse the baseline"| J["Judge<br/>reads recorded runs,<br/>lists failing questions"]
    J --> S
    S -->|"2 · propose"| O["Optimizer<br/>gpt-6.1-terra<br/>one parameter per cycle"]
    O --> S
    S -->|"3 · measure"| R["Runner<br/>starts a WixQA-RAG run<br/>after the owner's yes"]
    R --> S
    S -->|"4 · judge the run"| J
    S -->|"gain, no regression,<br/>latency within limit"| A([adopted])
    S -->|"cap or cycle limit reached"| X([rejected, best run reported])
```

- **No config is accepted without a run.** The Optimizer only proposes. A candidate is adopted
  only from the metrics of its recorded WixQA-RAG run, compared with the baseline run.
- **The decision is code, not a model.** Routing, spending, adopting and stopping are
  deterministic functions in `src/argo/supervisor.py` and `src/argo/guards.py`, covered by tests.
- **One change per experiment,** always compared with the baseline, never with the previous
  candidate, so every gain can be traced to one parameter.
- **Every metric in three breakdowns:** all, single-article and multi-article questions. A gain
  on the target that costs single-article questions is not a gain.
- **Every session is traced** in LangSmith, and its verdict names its run.

| Agent | Role | Model |
|---|---|---|
| Supervisor | Routes between agents, enforces limits, decides `adopted` or `rejected` | none |
| Runner | Writes the candidate config to a WixQA-RAG branch and starts its run by label | none |
| Judge | Reads the run's records, computes Δ against the baseline per breakdown, lists lost questions | `gpt-6-luna`, only to explain failures |
| Optimizer | Proposes the next one-parameter change from the failing questions | `gpt-6.1-terra` |

What the Optimizer may change today: `retrieval.top_k` (1 to 50), `retrieval.method`
(`dense`, `hybrid-rrf-v1`), `reranking.enabled` (`false`, `ce-minilm-l6-n50`) and `index`
(`wixqa-001`, `wixqa-002`). Models, prompts and generation stay as in the baseline.

## Cost control

| Limit | Value | Where it is enforced |
|---|---|---|
| Cost cap of one session | $1.50 | The Supervisor checks spend before every step and does not start a cycle whose estimated cost would cross the cap |
| Cycles per session | 3 | Supervisor; a LangGraph recursion limit derived from it is a second line of defence |
| Latency for adoption | median ≤ 2.5 s | Acceptance rule |
| Gain on the target metric | ≥ +0.01 | Acceptance rule |
| Drop on single-article questions | ≤ 0.01 | Acceptance rule |
| Model spend on the Judge's explanations | ≤ $0.01 per judging | Judge; the Runner reserves it before starting a run |
| Paid runs | the owner's yes to each run | Runner waits for the label `run:<name>` (40 min), no label means no run and the end of the session |

These values were chosen as starting points, without a run. Defined in `ArgoSettings`
(`src/argo/settings.py`).

What was actually spent:

| | Spent | Limit |
|---|---:|---:|
| ARGO session `20261215T113350Z-multi-article` | $0.125 | $1.50 |
| WixQA-RAG experiments on neighbor passages, 30 and 40 passages (runs and judgings) | $1.92 | $3.00 |

The $1.92 includes $0.246 for a first attempt of the 40-passage run that completed but was not
recorded (its branch moved while it ran); the result rests on the second attempt.

## Rejected experiments: regressions caught before adoption

Each of these changes looked promising before its run, and each was predicted to add 2 to 8
correct answers (an estimate, without a run). The runs showed otherwise, and the acceptance
rule rejected them before they reached the baseline.

| Experiment | What the run showed | Why it was rejected |
|---|---|---|
| **Neighbor passages ±1** | Correct 97 vs 98; single-article 86 vs 88; "no answer" 14 vs 11; context +58 % tokens; cost $0.203 vs $0.132 (+54 %) | No gain; single-article fell by more than 0.01; more questions left unanswered |
| **30 passages** | Correct 97 vs 98; "no answer" 17 vs 11; cost $0.190 | No gain of +2 |
| **40 passages** | Correct 92 vs 98; single-article 80 vs 88; cost $0.247; p95 latency 5.77 s vs 3.55 s | Correct fell by 6; single-article fell by 8 of 159 |

More passages put more gold articles in front of the generator (every gold article present for
**172 → 183 → 188** of 200 questions at 20, 30 and 40 passages), yet correct answers did not rise.
A retrieval metric alone would have counted this as a gain; judging the answers caught the
regression. Gained and lost questions roughly cancel (15 gained / 16 lost at 30 passages, sign
test p = 1.0), so the measured differences are mostly the variation of generation between runs,
and none is large enough to justify a dearer pipeline.

## Quick start

[uv](https://docs.astral.sh/uv/) manages the environment; `uv.lock` is the lock file and
`.python-version` names the Python version (3.14).

```bash
uv sync --locked
uv run pytest -q

# end-to-end dry run with stub agents, at no cost, on a trimmed copy of WixQA-RAG's records
uv run argo "Improve multi-article recall without exceeding 2.5s latency"

# judge a recorded WixQA-RAG run against the current baseline, at no cost
ARGO_WIXQA_ROOT=../WixQA-RAG uv run argo "Improve multi-article recall" \
    --replay 20261130T080441Z-exp-rerank-n50 --max-iterations 1
```

A live session uses the real team: the Optimizer and the Judge call their models, and the Runner
starts each WixQA-RAG run only after a yes for that run, typed on the terminal or, with
`--approve label`, given as the label `run:<name>` on the session's WixQA-RAG pull request. It
needs `OPENAI_API_KEY`, `ARGO_WIXQA_TOKEN` and a clean clone of WixQA-RAG. In CI it runs under
the label `acceptance:session`.

```bash
uv run argo "Raise multi-article recall without median latency above 2.5 s" \
    --live --wixqa-root ../WixQA-RAG --name multi-article --summary session.json
```

The CLI exits with 0 when a config is adopted and 1 when the loop stops without one.

## Records

Every number above comes from a recorded run; ARGO reads these records and never edits them.

| What | Record |
|---|---|
| ARGO session `20261215T113350Z-multi-article` | [CI run](https://github.com/s-nahornyi-tech/ARGO/actions/runs/49530472230), [LangSmith trace `01a2797a…`](https://eu.smith.langchain.com/o/23c4f590-91d1-49c0-b93e-17c0752106b7/projects/p/8aacc9e1-53bf-489c-8fac-b0da27cfeec2/trace/01a2797a-f429-7750-af6a-ad6ad6049da5) (EU instance, project `argo-acceptance`, needs access to that workspace) |
| Its candidate run `20261215T113636Z-argo-retrieval-top-k-20` | WixQA-RAG branch [`012-argo-20261215t113350z-multi-article`](https://github.com/s-nahornyi-tech/WixQA-RAG/tree/012-argo-20261215t113350z-multi-article/evals/runs/20261215T113636Z-argo-retrieval-top-k-20), [WixQA-RAG#52](https://github.com/s-nahornyi-tech/WixQA-RAG/pull/52) |
| Its baseline `20261203T154719Z-baseline-k10` | [`evals/runs/`](https://github.com/s-nahornyi-tech/WixQA-RAG/tree/main/evals/runs/20261203T154719Z-baseline-k10) on WixQA-RAG `main` |
| Reference of 98, `20261217T052126Z-exp-noselect-large` | [`evals/runs/`](https://github.com/s-nahornyi-tech/WixQA-RAG/tree/main/evals/runs/20261217T052126Z-exp-noselect-large), judging `20261217T053234Z-judge-002-noselect` |
| 30 and 40 passages | [`specs/028-exp-more-passages/experiment.md`](https://github.com/s-nahornyi-tech/WixQA-RAG/blob/main/specs/028-exp-more-passages/experiment.md); runs `20261218T060835Z-exp-passages-k30`, `20261218T064925Z-exp-passages-k40` |
| Neighbor passages ±1 | [`specs/027-exp-neighbor-passages/experiment.md`](https://github.com/s-nahornyi-tech/WixQA-RAG/blob/027-exp-neighbor-passages/specs/027-exp-neighbor-passages/experiment.md) on branch `027-exp-neighbor-passages` (not yet on WixQA-RAG `main`); run `20261218T060332Z-exp-neighbor-passages` |

Making a candidate WixQA-RAG's new baseline is the owner's decision in WixQA-RAG; ARGO does not
change `evals/baseline.json`.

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
    hypothesis: str
    candidate: dict | None             # optimizer's proposed change
    last_node: str                     # which agent just ran
    failure_sample: list[str]          # question ids for the optimizer
    best_run: RunEvaluation | None
    decision: str                      # adopted | rejected
    stop_reason: str
```

## Tracing

Every session gets an id, its start time in UTC and a short name, for example
`20261219T101500Z-multi-article`, the form of `Run:` in a pull request. With the LangSmith
variables of `.env.example` exported in the shell (ARGO does not read `.env` itself), the session
is traced to the LangSmith agent `my-github-agent`, environment `local`, in the EU region, under
that id, tagged `target:<metric>` and `verdict:<decision>`, with every supervisor decision and
agent step inside, and flushed before the CLI exits. Without `LANGSMITH_TRACING=true` nothing is
sent. How to trace and find traces: `.claude/skills/langchain-agent-tracing/SKILL.md` (from
langchain-ai/langchain-skills, MIT).

## Layout

```
src/argo/
  state.py          EvaluationState and initial_state()
  settings.py       ArgoSettings: cost cap, iteration limit, acceptance thresholds
  guards.py         pure functions for budget, loop and acceptance checks
  supervisor.py     routing and stop decisions
  graph.py          LangGraph wiring and recursion limit
  session.py        session id and LangSmith trace of a session
  costs.py          prices and cost estimates
  live.py           the live team
  records.py        reading WixQA-RAG run records
  agents/           Runner, Judge, Optimizer, their stubs and replay
  wixqa/            WixQA-RAG branches, configs, approval labels and records
  cli.py            `argo` command
tests/              guards, graph routing, sessions, records; tests/data/wixqa holds trimmed records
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
- [x] LangSmith trace link of a session in this README ([Records](#records)).
- [ ] Graph screenshot in this README.
