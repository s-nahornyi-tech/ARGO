# Experiment: [NAME]

**Spec**: [`specs/[NNN-short-name]/spec.md`](spec.md)
**Created**: [DATE]
**Status**: [Planned | Run recorded | Decided by the owner on DATE]

<!--
  A light version of WixQA-RAG's experiment template. Copy it to
  specs/<NNN-short-name>/experiment.md.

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
| `[e.g. retrieval.top_k, or the optimizer's prompt]` | `[ ]` | `[ ]` | [e.g. "chosen as a starting point, no run"] |

Baseline: run `[run id]`, config `[config]`, question set `golden-001`.

## 3. Decision rule

[Fixed before the run, relative to the baseline, never an absolute target. For example: adopted
when, over all questions, gained > lost on "all gold articles found"; among multi-article
questions lost is not greater than gained; latency stays within the limit of PROJECT.md; and the
session stays within its cost cap. Otherwise not adopted.]

## 4. Budget

[The most this experiment may spend, in US dollars, and the cost cap of the ARGO session.]

## 5. Result

| | Baseline | Experiment |
|---|---|---|
| Run | `[run id]` | `[run id]` |
| Target metric, all / single / multi | [ ] | [ ] |
| Gained / lost, with question ids | | [ ] |
| Cost (US dollars) | [ ] | [ ] |
| Latency, median and p95 (seconds) | [ ] | [ ] |

Verdict of the rule of section 3: [adopted / not adopted], because [which conditions held].

## 6. Decision

[Decided by the owner on DATE: adopted / not adopted. One sentence of reason.]

## Amendments

[None. Or: DATE, the section changed, the reason, the owner's approval.]
