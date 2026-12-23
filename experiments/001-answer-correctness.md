# Experiment: The Optimizer's model against a random draw, on correct answers

**Issue**: #32
**Created**: 2026-12-23
**Status**: Run on 2026-12-23, no winner; the hand check of 20 cases is open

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

**No candidate passed its first run, so there is no proven gain.** By the rule nothing was repeated and `held-out-001` was not touched. The closest candidate got 101 correct answers where 102 were needed; the threshold stays as it was fixed.

Session `20261223T014812Z-answer-correctness`, [workflow run](https://github.com/s-nahornyi-tech/ARGO/actions/runs/51221817741), [record](records/20261223T014812Z-answer-correctness.json) with every hypothesis, run id and list of changed questions. The runs are on the branch of [WixQA-RAG #72](https://github.com/s-nahornyi-tech/WixQA-RAG/pull/72). No run failed.

**Why the baseline is wrong.** The 111 rejected answers of `20261217T055646Z-baseline-noselect`: 64 incomplete, 21 with no gold article found, 20 that contradict the reference, 6 needless refusals. `gpt-6-luna` told incomplete from contradicting; code found the other two groups. How often this split and the judge are wrong is not known yet: the owner's hand check of 20 cases (14 rejected, 6 accepted, seed 20261223) is not done.

| Attempt | Option | Correct (102 needed) | Single / multi | Refusals | Median latency | Gained / lost | p |
|---|---|---|---|---|---|---|---|
| Baseline, two runs | `baseline-006` | 89 and 98 | 78 / 11 and 88 / 10 | | | | |
| Model 1 | `prompt-complete` | 97 | 84 / 13 | 7 | 2.90 s | 24 / 16 | 0.27 |
| Model 2 | `reasoning-low` | 90 | 82 / 8 | 12 | 2.58 s | 14 / 13 | 1.00 |
| Model 3 | `prompt-all-parts` | **101** | 87 / 14 | 5 | 2.99 s | 20 / 8 | 0.04 |
| Random 1 | `reranking-off` | 94 | 81 / 13 | 15 | 1.58 s | 23 / 18 | 0.53 |
| Random 2 | `prompt-situation` | 92 | 81 / 11 | 24 | 2.41 s | 18 / 15 | 0.73 |
| Random 3 | `reasoning-low` | 90 | 82 / 8 | 12 | 2.58 s | 14 / 13 | 1.00 |

Gained, lost and p (sign test, not corrected for several attempts) are against the baseline run with 89. That is the lower of the two, and it flatters every candidate: against the run with 98, `prompt-all-parts` gains 18 questions and loses 15, p = 0.73. Random 3 is the model's run 2, measured once.

**What the changes did.** `prompt-all-parts` cut incomplete answers from 64 to 50, while contradictions went from 20 to 24. `prompt-complete` did the same more weakly: 56 and 23. Articles not found stayed at 20 to 21 for the model's options, because none of them touches the search. `reasoning-low` hardly tested its hypothesis: 3 of 200 answers used any reasoning tokens, so it is close to one more baseline run.

**Model against random.** Best of three: 101 against 94. The difference of 7 comes from single runs with a standard deviation of about 5 between two of them, and from one pair of proposers, so it does not show that the model chooses better.

**Cost.** 2.44 of 6.00 US dollars: 2.40 for five runs with their judgings, the rest for the analysis of errors and the model's proposals.

**Limits of this result.**

- One run per option. By the estimate of section 3, a real gain of 6 would be missed in about two cases of three: "not proven" is not "no effect".
- The noise comes from one pair of baseline runs.
- `top_k` 10, 15 and 25 and `prompt-not-possible` were not chosen by either side and were not measured. The random draw's `reranking-off` is the only search change that was.
- The judge's own error rate is unknown until the hand check.

**Not done, and how it would be.** The held-out comparison: `judge make` in WixQA-RAG refuses `held-out-001` in code, so it needs a separate pull request there, then one run and judging each for the winner and the baseline.

**AI tools.** Claude Code wrote the code, the tests and this report. `gpt-6.1-terra` proposed the model's options, `gpt-6-luna` split the errors, WixQA-RAG's `judge-002` gave the verdicts unchanged. Code alone decided.

## 6. Decision

By the rule of section 3: every candidate is rejected and the baseline config stays. By section 1 the hypothesis is not supported, since no choice of the model passed.

Open, for the owner: whether to test `prompt-all-parts` further. It would be a new experiment with its own rule fixed before the runs: several new runs of the option and of the baseline side by side, without counting the 101 above, because that run is the reason for choosing it. At about 0.48 US dollars per run with its judging, four runs of each cost about 3.9 (an estimate).

## Amendments

None.
