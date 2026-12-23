# Project: ARGO, an autonomous RAG optimizer

The single source of project facts for agents. The owner may revise it; a change is a pull request that the owner approves.

Stack: Python 3.14; LangGraph for the graph and its state; LangChain with `langchain-openai` for the agents' models (`langchain-core` for messages and interfaces).

## Goal

Turn the manual loop of improving a RAG pipeline (change a setting, run it, read the metrics, decide) into a closed loop run by a team of agents under a LangGraph supervisor, within hard limits on cost and iterations, with every decision traceable to a run.

The project succeeds when a reader can see, for a goal given in plain words, which hypotheses the team tried, which run justified each verdict, what it cost, and why the supervisor stopped.

## Context

- ARGO drives **WixQA-RAG**, the owner's separate repository, which holds the measurement base: the WixQA corpus of 6,221 articles, the golden set `golden-001` of 200 questions, pipeline configs in `evals/configs/`, recorded runs in `evals/runs/`, judges in `evals/judges/` and the baseline in `evals/baseline.json`.
- ARGO reads those records and starts runs there; it never edits them.
- The project is led by its **owner**, who approves issues, limits and every paid run. Agents write the code.
- Purpose: a working agent that improves the WixQA-RAG pipeline. Its verdicts are trusted only as far as its safeguards and records allow.

## Invariants

Binding on every issue.

1. **Hard cost cap.** One optimization session spends at most the cap of "Decided". The supervisor checks spend before every step and does not start a cycle whose estimated cost would cross the cap. When it stops, it reports the best run found.
2. **Iteration limit.** At most the number of optimize → run → judge cycles of "Decided". A graph recursion limit derived from it is a second line of defence.
3. **Deterministic decisions.** Agents may use models to propose; the decision to spend more, adopt, reject or stop is plain code with tests.
4. **One change per experiment.** A candidate differs from the baseline in one parameter, and is compared with the baseline run, not with the previous candidate.
5. **Acceptance relative to the baseline.** A candidate is adopted only when the target metric gains, no guarded metric (by default single-article questions) regresses, and latency stays within the limit.
6. **Breakdowns.** Every metric is reported for all, single-article and multi-article questions.
7. **Cost and latency are part of a result.**
8. **Traceability.** Every session is traced in LangSmith, and every verdict names its run.

## Work and experiments

ARGO has no specs (owner's decision of 2026-12-14). The unit of work is a **GitHub issue**: what has to hold and why, acceptance checks of the form "command → observable result", and tasks given to roles, tests first. The plan agent writes it; the owner approves it by opening or accepting it.

Two kinds of experiment are kept apart:

- **A RAG experiment** changes the WixQA-RAG pipeline (k, reranker, chunking, RRF weights). ARGO's Optimizer proposes it and the Runner measures it as a WixQA-RAG run against WixQA-RAG's baseline. It is a result of a session, not a change to this repository.
- **An ARGO experiment** changes one setting of ARGO itself: the Optimizer's prompt, the model of an agent, a limit of the supervisor. It is measured by running sessions with the same goal and comparing them with a reference session. Its document `experiments/<NNN-short-name>.md` is written from `docs/templates/experiment.md` before the run: hypothesis, the one change and the decision rule.

## Pull requests

Taken over from WixQA-RAG and adapted; `.github/scripts/check_pr.py` holds the exact rules and the workflow `pr-convention` checks them.

- Changes reach `main` through pull requests, squash-merged; who may merge is under "Merging".
- Title: Conventional Commits, `type(scope): summary`, type one of `feat`, `fix`, `docs`, `test`, `refactor`, `ci`, `chore`, `exp`.
- Branch: `<type>/<short-name>`, with the type of the title.
- Description: a short note in the shape of `.claude/skills/pr-description/SKILL.md`, ending with the closing lines `Experiment:`, `Closes #<n>`, `Run:`, `Compared-With:` that the type needs: `exp` needs `Experiment:` with its document, a run id and the run it is compared with; `feat` and `fix` need `Run:` (`none` when no decision of the agents can change); the other types need none. `Closes #<n>` names the issue the pull request completes.
- A run id names an ARGO session: start time in UTC, a hyphen and a name, for example `20261219T101500Z-multi-article`, the form of WixQA-RAG's run ids. Its record is the session's LangSmith trace and the WixQA-RAG runs it made.
- Not taken over from WixQA-RAG: the `Spec:` and `Judge-Run:` lines and spec branches (ARGO has no specs, and a judging is part of a session), and the rule that a change to `uv.lock` needs a run (ARGO's lock pins the orchestrator; WixQA-RAG's lock pins the pipeline).
- No commit message or description carries a link to a private agent session: no `claude.ai/code/session_...` link and no `Claude-Session:` line. `pr-convention` refuses a pull request whose description or any commit carries one, since a squash merge can copy commit messages to `main`.

## Merging

Owner's decision of 2026-12-14: Claude may squash-merge a pull request when all of these hold:

- it completes an issue the owner opened or accepted, and names it on a line `Closes #<n>`;
- the checks `lint, format, tests` and `pr-convention` passed on its head commit, and it has no merge conflict;
- the code review agent found no blocking finding on that head commit, and the review is posted on the pull request.

The owner still merges a pull request that changes a decision or a limit in `PROJECT.md`, a workflow that receives a secret, or the rules in `.claude/agents/`, and any pull request the owner marks as theirs to merge. A paid run still needs the owner's yes for each run; permission to merge is not permission to spend.

The title of the squash commit is the pull request's title, and its body is the description from its first paragraph to the closing lines.

## CI

- `checks` starts by itself on every pull request and on `main`, receives no secret, installs from `uv.lock`, runs lint, format and every test not marked `paid`, and fails when the tests leave a file behind. Tests are skipped only when every changed file is on the list in `.github/scripts/tests-needed.sh`.
- `acceptance` runs the tests marked `paid` only for the label `acceptance:paid` on a pull request of this repository, after the owner's yes (`.claude/agents/run-agent.md`). It searches its output for the keys before publishing it.
- `acceptance:correct` starts the experiment on correct answers in the same workflow, after the owner's yes to its stage.
- Every action is pinned to a full commit.

## Roles and cycle

- **Owner** approves issues, limits and paid runs, and merges what "Merging" leaves to the owner.
- **Plan agent** writes the issue and, for an ARGO experiment, its document.
- **Testing agent** writes the tests first; they are red.
- **Coding agent** writes the implementation until the tests are green.
- **Code review agent** checks the diff against the issue and this file.
- **DevOps agent** owns CI/CD.
- **Run agent** starts paid runs by label, after the owner's yes to that one label.

Models and effort of each: `docs/agent-models.md`.

## Decisions

### Decided

- Approach: a LangGraph supervisor with three workers, Experiment Runner, RAG Judge and Metric Evaluator, and Prompt and Architecture Optimizer, sharing one `EvaluationState` (owner's design of 2026-12-10, in `README.md`).
- Cost cap of one session: 1.50 US dollars. Chosen as a starting point, no run.
- Iteration limit: 3 cycles. Chosen as a starting point, no run.
- Latency limit for adoption: 2.5 seconds. Chosen as a starting point, no run.
- Acceptance thresholds: a gain of at least 0.01 on the target metric, a drop of at most 0.01 on single-article questions. Chosen as a starting point, no run.
- No specs and no GitHub Spec Kit: work is tracked in issues (owner's decisions of 2026-12-14).
- The README went to `main` directly; all later changes come through pull requests (owner's decision of 2026-12-14).
- Language: Python 3.14, as WixQA-RAG; uv with `uv.lock`; pytest; ruff; CI on GitHub Actions.
- Model provider of ARGO's agents: OpenAI, through LangChain's `langchain-openai` (owner's decision of 2026-12-14). The key is the secret `OPENAI_API_KEY`, as in WixQA-RAG. Models (owner's decision of 2026-12-14, `ArgoSettings` in `src/argo/settings.py`):
  - Optimizer: `gpt-6.1-terra`, the main user of a model, whose reasoning decides the result.
  - Judge: `gpt-6-luna`, only to explain why questions failed; scoring is done by WixQA-RAG's calibrated judges.
  - Supervisor and Runner: no model; plain code and tools.
  - Prices on 2026-12-14 (developers.openai.com/api/docs/pricing, standard tier, per million tokens): `gpt-6.1-terra` 1.00 input, 5.00 output; `gpt-6-luna` 0.10 input, 0.50 output, in US dollars.
  - Cost of one cycle: about 0.03 for the Optimizer and under 0.01 for the Judge's explanation, plus the WixQA-RAG run (0.065 for the baseline run). An estimate from assumed sizes (about 20,000 tokens in, 2,000 out per call), no run.
- Texts in the repository are in English.
- Where the Runner starts WixQA-RAG runs (owner's decision of 2026-12-14, issue #3): through WixQA-RAG's labels `run:<name>` on GitHub Actions. The Runner prepares a WixQA-RAG branch with the config and its entry in `runs.json`, the owner says yes to each label, and the Runner reads the recorded run from that branch. No WixQA-RAG run starts on a local machine.
- Cost cap against WixQA-RAG's budgets (owner's decision of 2026-12-14, issue #4): the cap stays 1.50 US dollars per session, and a session makes no judging. Goals are on retrieval metrics from `summary.json`; a judging of answer quality is a separate step the owner starts in WixQA-RAG.
- What the Optimizer may propose (owner's decision of 2026-12-14, issue #5): one parameter of a WixQA-RAG pipeline config per cycle. No code patches.
  - The parameters and values (issue #8, `ALLOWED_PARAMETERS` in `src/argo/agents/optimizer.py`), taken from what WixQA-RAG's `src/wixqa_rag/pipelineconfig.py`, `evals/rerankers/` and `evals/indexes/` accept on 2026-12-14: `retrieval.top_k`, a whole number from 1 to 50; `retrieval.method`, `dense` (the field left out) or `hybrid-rrf-v1`; `reranking.enabled`, `false` or `ce-minilm-l6-n50`; `index`, `wixqa-001` or `wixqa-002`. Other fields (models, prompts, generation, limits) stay as in the baseline, because goals are on retrieval metrics.
  - The upper bound 50 of `retrieval.top_k` is the number of candidates of the reranking recipe `ce-minilm-l6-n50`. Chosen as a starting point, no run.
  - A new recipe or index in WixQA-RAG joins the list by a pull request that changes the code and this entry together.
- Reserving the Judge's explanations (owner's decision of 2026-12-14, issue #21): one judging spends at most 0.01 US dollar on explanations (chosen as a starting point, no run). The Runner starts a run only when the rest of the cap covers WixQA-RAG's run budget plus this reserve, and the Judge makes no call whose worst cost would cross the reserve or the cap.
- How a session's runs get their yes (owner's decisions of 2026-12-15, issue #11): a whole session runs in CI under the label `acceptance:session` of the workflow `acceptance`, after the owner's yes to that label. Inside it, each WixQA-RAG run starts only when its label `run:<name>` is on the session's WixQA-RAG pull request, put there by the owner or by an agent after the owner's yes to that one run; the Runner asks on that pull request and waits 40 minutes (chosen as a starting point, no run), and no label means no run and the end of the session. Run locally, `argo --live` asks on the terminal instead.
- The records the Judge reads (owner's decision of 2026-12-15, open question 5): WixQA-RAG's own layout, as `src/argo/records.py` and `src/argo/wixqa/records.py` read it since #17. `evals/baseline.json` holds `baselines`, a list of `{run, accepted, replaced}`; the current baseline is the one entry whose `replaced` is null. A run's `summary.json` holds `run_id`, `question_set` and `breakdowns` with `all`, `single_article` and `multi_article`, each with `status`, `generation_list`, `retrieved_list`, `cost_usd` and `latency_seconds`; `run.json` holds `run_id`, `pipeline_config` and `spent_usd`. Checked against the records of runs `20261203T154719Z-baseline-k10` and `20261215T055749Z-argo-retrieval-top-k-20`. The stub team and the tests read the same layout, from the trimmed copy of those records in `tests/data/wixqa`; the example baseline of another schema under `examples/` was removed.

- Sessions on correct answers (owner's decisions of 2026-12-23, issue #32, `experiments/001-answer-correctness.md`). They change the decisions above only for the experiment `python -m argo.correctness`:
  - The goal is the number of answers that `judge-002` finds *correct* on `golden-001`, and a session makes judgings.
  - The cost cap is 6.00 US dollars for the whole experiment, its held-out runs included.
  - The Optimizer and a random draw choose from the closed list of `src/argo/correctness/catalog.py`, which holds generation prompts, the reasoning effort and search parameters. Each gets 3 attempts and uses all of them.
  - A candidate needs a gain of 8 over the mean of the baseline's judged runs, on its first run and on the mean with its repeat, and may lose at most 7 on single-article questions. The values follow from the spread between two runs of the baseline config; the rule is in `src/argo/correctness/rule.py`.
  - The latency limit is 4.0 seconds. Chosen as a starting point, no run.
  - The owner's yes is given per stage, not per run. The label `acceptance:correct` starts the stage of the attempts and the repeat, at most 7 runs and 7 judgings; `PlanApprover` refuses every label outside the list.
  - `held-out-001` is run only when there is a winner, once for the baseline and once for the winner.

### Open

The owner decides. Answers move to "Decided".

| # | Decision | Why it matters |
|---|---|---|

## Glossary

- **Session** — one invocation of ARGO's graph for one goal, from the baseline analysis to the supervisor's FINISH.
- **Cycle** — one optimize → run → judge round inside a session.
- **Candidate** — the config change the Optimizer proposes for one cycle.
- **Run** — one execution of the WixQA-RAG pipeline on a question set, recorded under its `evals/runs/`.
- **Baseline** — the run that WixQA-RAG's `evals/baseline.json` names as current; every candidate is compared with it.
- **Adopted / rejected** — the supervisor's verdict on a session: a candidate passed the acceptance rule, or none did before a limit was reached.
- **Judging** — one execution of a judge over the answers of a run, made by the Judge agent inside a session.
