# Experiment: The Optimizer's model against a random draw, on correct answers

**Issue**: #32
**Created**: 2026-12-23
**Status**: Planned

## 1. Hypothesis

The Optimizer's model, which sees why the baseline's answers are wrong, finds a change of the pipeline that raises the number of correct answers on `golden-001`, and finds a better one than a random draw from the same list with the same number of attempts.

It is wrong when no choice of the model passes the rule of section 3, or when the random draw does as well. With three attempts each and one run per attempt, only a large difference between the two can be seen.

The baseline config `baseline-006` was run twice with the same contexts: `20261217T055646Z-baseline-noselect` got 89 of 200 correct and `20261217T052126Z-exp-noselect-large` 98. An earlier reading of the second run (75 rejected answers with every gold article in the context) found the needed text in the context in 40 cases, so the largest group of errors is incomplete answers.

## 2. The one change

| Parameter | Reference | Experiment | Origin of the new value |
|---|---|---|---|
| Who proposes the next change | A random draw without repeats, seed 20261223 | `gpt-6.1-terra`, given the causes of the baseline's wrong answers and the results of its own attempts | Owner's decision of 2026-12-23 |

Both choose from the closed list in `src/argo/correctness/catalog.py`, written before the runs: four generation prompts, `generation.reasoning_effort` low, `retrieval.top_k` 10, 15 and 25, and no reranker. Values of `top_k` 30 and 40 are left out because they were already measured (97 and 92 correct). The model does not write prompts of its own: the random draw could not do the same, and the two would not be comparable.

An option that both choose is measured once and counts for both.

## 3. Decision rule

Fixed before the runs, in `src/argo/correctness/rule.py`. No model takes part in it. A candidate passes when all three hold:

1. at least **102** correct answers of 200: the mean of the two baseline runs, 93.5, plus 8, rounded up;
2. at least **76** correct answers on the 159 single-article questions: the mean of 83 minus 7;
3. median latency of at most **4.0 s** (chosen as a starting point, no run).

Every option is run once. The best first run that passes is run once more, and it wins when the mean of its two runs passes the same rule. Without a winner nothing else is run.

**Why 8.** The two baseline runs differ in the verdict of 25 questions, so one run against the mean of two has a standard deviation of about sqrt(1.5 × 25 / 2) = 4.3. By this estimate noise alone passes the first run in about 4% of cases, and a real gain of 6 passes it in about one case of three. The estimate rests on one pair of runs.

**Held-out.** The winner and the baseline are run once each on `held-out-001`. A gain of at least 9 is "confirmed" (two single runs: standard deviation about 5), a smaller gain is "same direction, not proven", no gain is "not confirmed". `held-out-001` was run once before, on 2026-12-16, with an earlier baseline and without a judging.

## 4. Budget

At most 6.00 US dollars for everything: analysis, proposals, runs, judgings, the repeat and held-out. A run starts only when the rest of the cap covers its worst cost: 1.00 for the run, 0.50 for its judging and 0.05 for the analysis of its errors. Expected: about 0.48 per run with its judging, 4.32 for nine of them (an estimate from recorded runs).

## 5. Result

Not run yet.

## 6. Decision

Open.

## Amendments

None.
