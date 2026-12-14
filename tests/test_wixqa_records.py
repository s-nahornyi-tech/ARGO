"""Reading a recorded WixQA-RAG run: its id, cost, latency, and whether it is complete."""

import json

import pytest

from argo.wixqa.records import RecordError, current_baseline, read_outcome

from wixqa_fakes import BASELINE_RUN, DATA, recorded_run

RUN_DIR = DATA / "evals" / "runs" / BASELINE_RUN


def test_current_baseline_is_the_entry_not_replaced():
    assert current_baseline((DATA / "evals" / "baseline.json").read_text()) == BASELINE_RUN


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "not json",
        json.dumps({"baselines": [{"run": "a", "replaced": None}, {"run": "b", "replaced": None}]}),
        json.dumps({"baselines": [{"run": "a", "replaced": "2026-12-01"}]}),
    ],
)
def test_current_baseline_refuses_a_file_without_exactly_one(text):
    with pytest.raises(RecordError):
        current_baseline(text)


def test_read_outcome_of_the_recorded_baseline_run():
    outcome = read_outcome(
        (RUN_DIR / "run.json").read_text(), (RUN_DIR / "summary.json").read_text()
    )
    assert outcome.run_id == BASELINE_RUN
    assert outcome.config == "baseline-002"
    assert outcome.cost_usd == pytest.approx(0.06496252)
    assert outcome.latency_median_s == pytest.approx(1.6145752975000107)
    assert outcome.complete is True
    assert outcome.reason == ""


def test_read_outcome_of_an_incomplete_run_says_so():
    files = recorded_run("20261214T120000Z-argo-x", spent=1.0, latency=1.7, not_asked=12)
    run, summary = files.values()
    outcome = read_outcome(run, summary)
    assert outcome.complete is False
    assert "12" in outcome.reason and "not asked" in outcome.reason
    assert outcome.cost_usd == 1.0


def test_read_outcome_refuses_a_record_of_two_runs():
    files = recorded_run("20261214T120000Z-argo-x", spent=0.1, latency=1.7)
    run, _ = files.values()
    with pytest.raises(RecordError, match="different runs"):
        read_outcome(run, (RUN_DIR / "summary.json").read_text())


def test_read_outcome_refuses_a_record_without_its_numbers():
    with pytest.raises(RecordError):
        read_outcome(json.dumps({"run_id": "x"}), json.dumps({"run_id": "x"}))
