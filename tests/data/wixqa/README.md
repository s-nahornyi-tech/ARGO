# A small copy of WixQA-RAG's records

Read by `tests/test_judge_records.py` (issue #6), by the `baseline` fixture of `tests/conftest.py`
and by the stub team of `argo` when no WixQA-RAG checkout is given. Laid out like a WixQA-RAG checkout, so that
`ARGO_WIXQA_ROOT` can point at this folder.

- Source: s-nahornyi-tech/WixQA-RAG at commit `1a45a026c2da686eedd4b8b6cf4e183a4492e9e8`.
- `evals/baseline.json`, `evals/golden/golden-001.json`, and `summary.json` and `run.json` of
  the runs `20261203T154719Z-baseline-k10` and `20261130T080441Z-exp-rerank-n50`: copied as
  they are.
- `results.jsonl` of both runs: every entry, with only the keys `question_id`, `status` and
  `generation_list`; the context, answers and token counts are left out to keep the copy small.
  WixQA-RAG's `run check` therefore does not pass on this copy; it passes on the originals.
- `run-compare.txt`: the output of
  `python -m wixqa_rag run compare --first 20261203T154719Z-baseline-k10 --second 20261130T080441Z-exp-rerank-n50`
  in that checkout, made on 2026-12-14. The tests compare the Judge's counts with it.
