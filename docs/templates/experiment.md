# Experiment: [NAME]

**Issue**: #[number]
**Created**: [DATE]
**Status**: [Planned | Run recorded | Decided by the owner on DATE]

<!--
  A light version of WixQA-RAG's experiment template. Copy it to
  experiments/<NNN-short-name>.md; the exp pull request names it on its line "Experiment:".

  What an experiment of ARGO changes: one setting of ARGO itself, such as the optimizer's
  prompt, the model of an agent, or a limit of the supervisor. A change to the RAG pipeline
  (k, reranker, chunking) is not an ARGO experiment: ARGO proposes it, and it is measured as a
  run of WixQA-RAG.

  - Sections 1 to 4 are written and approved by the owner BEFORE the run, and are not changed
    after it. A change is an amendment with its day and the owner's approval, listed at the end.
    The decision rule is fixed before anybody has seen the result.
  - Sections 5 and 6 are written after the run. Every number is copied from a record or from the
    output of a command named next to it.
  - An experiment differs from its baseline in exactly ONE parameter.
  - No sentence states an estimate as a measurement. A value no run supports is written
    "chosen as a starting point, no run".
-->

## 1. Hypothesis

[What changes, which number it is expected to move, in which direction, and why. Name the
questions it is about: all, single-article or multi-article.]

[The result that would show the hypothesis is wrong.]

## 2. The one change

| Parameter | Value in the baseline | Value in this experiment | Origin of the new value |
|---|---|---|---|
| `[e.g. the optimizer's prompt, the judge's model]` | `[ ]` | `[ ]` | [e.g. "chosen as a starting point, no run"] |

Reference session: `[run id]`, with the same goal, the same WixQA-RAG baseline and the same
limits. Goal given to both: "[the goal in plain words]".

## 3. Decision rule

[Fixed before the run, relative to the reference session, never an absolute target. For
example: adopted when the session reaches an adopted config in no more cycles than the reference
and spends no more, or finds a better target metric within the same cost cap. Otherwise not
adopted.]

## 4. Budget

[The most this experiment may spend, in US dollars: the cost cap of each session times the
number of sessions.]

## 5. Result

| | Reference | Experiment |
|---|---|---|
| Session | `[run id]` | `[run id]` |
| Verdict and stop reason | [ ] | [ ] |
| Cycles | [ ] | [ ] |
| Best target metric found, all / single / multi | [ ] | [ ] |
| Spent (US dollars) | [ ] | [ ] |
| LangSmith trace | [link] | [link] |

Verdict of the rule of section 3: [adopted / not adopted], because [which conditions held].

## 6. Decision

[Decided by the owner on DATE: adopted / not adopted. One sentence of reason.]

## Amendments

[None. Or: DATE, the section changed, the reason, the owner's approval.]
