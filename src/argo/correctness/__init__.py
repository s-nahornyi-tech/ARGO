"""Improving the correctness of WixQA-RAG's answers (experiments/001-answer-correctness.md).

Two proposers, the Optimizer's model and a random draw, get the same number of attempts on the
same closed list of changes. The best candidate that passes the rule is run once more. Which
candidate passes is plain code (``rule``); no model takes part in it.
"""
