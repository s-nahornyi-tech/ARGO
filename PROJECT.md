# Project: ARGO, an autonomous RAG optimizer

The single source of project facts for agents. The owner may revise it; a change is a pull request that the owner approves.

## Goal

Turn the manual loop of improving a RAG pipeline (change a setting, run it, read the metrics, decide) into a closed loop run by a team of agents under a LangGraph supervisor, within hard limits on cost and iterations, with every decision traceable to a run.

The project succeeds when a reader can see, for a goal given in plain words, which hypotheses the team tried, which run justified each verdict, what it cost, and why the supervisor stopped.

## Context

- ARGO drives **WixQA-RAG**, the owner's separate repository, which holds the measurement base: the WixQA corpus of 6,221 articles, the golden set `golden-001` of 200 questions, pipeline configs in `evals/configs/`, recorded runs in `evals/runs/`, judges in `evals/judges/` and the baseline in `evals/baseline.json`.
- ARGO reads those records and starts runs there; it never edits them.
- The project is led by its **owner**, who approves specs, limits and every paid run. Agents write the code.
- Positioning: a portfolio project that shows an agent system with real safeguards, not a toy loop.

## Invariants

Binding on every spec.

1. **Hard cost cap.** One optimization session spends at most the cap of "Decided". The supervisor checks spend before every step and does not start a cycle whose estimated cost would cross the cap. When it stops, it reports the best run found.
2. **Iteration limit.** At most the number of optimize → run → judge cycles of "Decided". A graph recursion limit derived from it is a second line of defence.
3. **Deterministic decisions.** Agents may use models to propose; the decision to spend more, adopt, reject or stop is plain code with tests.
4. **One change per experiment.** A candidate differs from the baseline in one parameter, and is compared with the baseline run, not with the previous candidate.
5. **Acceptance relative to the baseline.** A candidate is adopted only when the target metric gains, no guarded metric (by default single-article questions) regresses, and latency stays within the limit.
6. **Breakdowns.** Every metric is reported for all, single-article and multi-article questions.
7. **Cost and latency are part of a result.**
8. **Traceability.** Every session is traced in LangSmith, and every verdict names its run.

## Specs and experiments

ARGO does not use GitHub Spec Kit (owner's decision of 2026-12-14). A spec is a plain folder `specs/<NNN-short-name>/` with:

- `spec.md`: what has to hold and why, the acceptance checks as "command → observable result", and the tasks, each given to one role, tests first;
- for an experiment, `experiment.md`, written from `docs/templates/experiment.md`: hypothesis, the one changed parameter, and the decision rule, all fixed before the run.

## Pull requests

Taken over from WixQA-RAG; `.github/scripts/check_pr.py` holds the exact rules and the workflow `pr-convention` checks them.

- Changes reach `main` through pull requests, squash-merged by the owner.
- Title: Conventional Commits, `type(scope): summary`, type one of `feat`, `fix`, `docs`, `test`, `refactor`, `ci`, `chore`, `exp`.
- Branch: `<type>/<short-name>` for a change outside any spec, with the type of the title; `NNN-short-name` for a spec, named like its folder under `specs/`.
- Description: a short note in the shape of `.claude/skills/pr-description/SKILL.md`, ending with the closing lines `Spec:`, `Closes #<n>`, `Run:`, `Compared-With:`, `Judge-Run:` that the type needs: `exp` needs a spec folder, a run id and the run it is compared with; `feat` and `fix` need `Spec:` and `Run:` (`none` allowed); `refactor` and `test` need `Spec:`; `docs`, `ci` and `chore` need none.
- A run id has the form of WixQA-RAG's: start time in UTC, a hyphen and a name, for example `20261203T154719Z-baseline-k10`.
- Not taken over: the rule that a change to `uv.lock` needs a run. ARGO's lock pins the orchestrator; WixQA-RAG's lock pins the pipeline.
- No commit message or description carries a link to a private agent session.

## CI

- `checks` starts by itself on every pull request and on `main`, receives no secret, installs from `uv.lock`, runs lint, format and every test not marked `paid`, and fails when the tests leave a file behind. Tests are skipped only when every changed file is on the list in `.github/scripts/tests-needed.sh`.
- `acceptance` runs the tests marked `paid` only for the label `acceptance:paid` on a pull request of this repository, after the owner's yes (`.claude/agents/run-agent.md`). It searches its output for the keys before publishing it.
- Every action is pinned to a full commit.

## Roles and cycle

- **Owner** approves specs, limits and paid runs, and merges.
- **Spec agent** writes the spec and the experiment document.
- **Testing agent** writes the tests first; they are red.
- **Coding agent** writes the implementation until the tests are green.
- **Code review agent** checks the diff against the spec and this file.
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
- No GitHub Spec Kit (owner's decision of 2026-12-14).
- The README went to `main` directly; all later changes come through pull requests (owner's decision of 2026-12-14).
- Language: Python 3.14, as WixQA-RAG; uv with `uv.lock`; pytest; ruff; CI on GitHub Actions.
- Texts in the repository are in English.

### Open

The owner decides. Answers move to "Decided".

| # | Decision | Why it matters |
|---|---|---|
| 1 | Where the Runner starts WixQA-RAG runs: on a local checkout, or through WixQA-RAG's `run:<name>` labels on GitHub Actions | WixQA-RAG decided on 2026-11-24 that every command that calls the provider runs on GitHub Actions; a local run would break that rule |
| 2 | Model provider and model for ARGO's own agents (judge reflection, optimizer) | Cost per cycle, and which secret `acceptance` needs |
| 3 | Cost cap against WixQA-RAG's budgets: one judging there may spend up to 2.00 US dollars, above ARGO's cap of 1.50 | With the cap as it is, the Judge cannot run a full judging |
| 4 | What the Optimizer may propose: config changes only, or also patches to WixQA-RAG's `src/` | A patch is no longer "one parameter" and needs review in WixQA-RAG |
| 5 | The exact schema of `evals/baseline.json` and of a run's `summary.json` that the Judge reads | The example under `examples/` uses assumed keys |

## Glossary

- **Session** — one invocation of ARGO's graph for one goal, from the baseline analysis to the supervisor's FINISH.
- **Cycle** — one optimize → run → judge round inside a session.
- **Candidate** — the config change the Optimizer proposes for one cycle.
- **Run** — one execution of the WixQA-RAG pipeline on a question set, recorded under its `evals/runs/`.
- **Baseline** — the run that WixQA-RAG's `evals/baseline.json` names as current; every candidate is compared with it.
- **Adopted / rejected** — the supervisor's verdict on a session: a candidate passed the acceptance rule, or none did before a limit was reached.
- **Judging** — one execution of a judge over the answers of a run; not a run, and named on a `Judge-Run:` line.
