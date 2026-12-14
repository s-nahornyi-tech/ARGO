"""The Judge on WixQA-RAG's records (issue #6).

The records are a small copy of two recorded runs under tests/data/wixqa (see its README.md).
No model and no cost: every test here runs in `checks`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from argo import records
from argo.agents.judge import RecordsJudge
from argo.agents.replay import RecordedRunner
from argo.agents.stubs import StubOptimizer
from argo.cli import main
from argo.graph import build_graph, recursion_limit
from argo.settings import ArgoSettings
from argo.state import initial_state

DATA = Path(__file__).resolve().parent / "data" / "wixqa"
BASELINE = "20261203T154719Z-baseline-k10"
CANDIDATE = "20261130T080441Z-exp-rerank-n50"
TARGET = "multi_article_gold_found"


def passed(root: Path, run_id: str) -> str | None:
    """A run check that passes every run: the copy is trimmed, so WixQA-RAG's own check would
    fail on it."""
    return None


def recorded_compare() -> dict[str, object]:
    """The counts and lists of `run compare` as recorded in run-compare.txt."""
    out: dict[str, object] = {}
    current: list[str] | None = None
    for line in (DATA / "run-compare.txt").read_text().splitlines():
        if line.startswith("  "):
            assert current is not None
            current.append(line.strip())
            continue
        key, _, value = line.partition(": ")
        if key in ("compared", "left out", "gained", "lost"):
            out[key] = int(value)
            if key != "compared":
                current = []
                out[key + " ids"] = current
    return out


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A writable copy of the records, for the tests that break one."""
    copy = tmp_path / "wixqa"
    shutil.copytree(DATA, copy)
    return copy


def baseline_state() -> dict:
    return initial_state("lift multi-article questions", TARGET, {})


def judged_baseline(judge: RecordsJudge) -> dict:
    state = baseline_state()
    state.update(judge(state))
    return state


# --- reading the records ------------------------------------------------------------------------


def test_current_baseline_is_the_entry_not_replaced():
    assert records.current_baseline_run(DATA) == BASELINE


def test_baseline_without_a_current_entry_is_an_error(root: Path):
    path = root / "evals" / "baseline.json"
    document = json.loads(path.read_text())
    for entry in document["baselines"]:
        entry["replaced"] = "2026-12-14"
    path.write_text(json.dumps(document))
    with pytest.raises(records.RecordsError, match="no current baseline"):
        records.current_baseline_run(root)


def test_baseline_with_two_current_entries_is_an_error(root: Path):
    path = root / "evals" / "baseline.json"
    document = json.loads(path.read_text())
    for entry in document["baselines"]:
        entry["replaced"] = None
    path.write_text(json.dumps(document))
    with pytest.raises(records.RecordsError, match="2 current baselines"):
        records.current_baseline_run(root)


def test_metrics_come_from_the_breakdowns_of_summary_json():
    run = records.read_run(DATA, BASELINE)
    metrics = records.metrics_of(run.summary)
    assert metrics["multi_article_gold_found"] == pytest.approx(0.3902439024390244)
    assert metrics["single_article_gold_found"] == pytest.approx(0.7861635220125787)
    assert metrics["all_gold_found"] == pytest.approx(0.705)
    assert metrics["latency_p50_s"] == pytest.approx(1.6145752975000107)
    assert metrics["cost_usd"] == pytest.approx(0.06496252)
    # Invariant 6: every metric for all, single-article and multi-article questions.
    for kind in ("all", "single_article", "multi_article"):
        assert f"{kind}_gold_found" in metrics
        assert f"{kind}_latency_p50_s" in metrics
        assert f"{kind}_cost_usd" in metrics
    assert metrics["multi_article_latency_p50_s"] == pytest.approx(1.7051392199999782)
    assert metrics["single_article_cost_usd"] == pytest.approx(0.05115422)


def test_comparison_matches_wixqa_run_compare():
    question_set = records.read_question_set(DATA, "golden-001")
    first = records.read_run(DATA, BASELINE)
    second = records.read_run(DATA, CANDIDATE)
    comparison = records.compare(question_set, first, second)
    expected = recorded_compare()
    assert comparison.compared == expected["compared"]
    assert len(comparison.left_out) == expected["left out"]
    assert comparison.gained == expected["gained ids"]
    assert comparison.lost == expected["lost ids"]
    assert (comparison.compared, len(comparison.gained), len(comparison.lost)) == (200, 6, 37)


def test_failing_questions_of_one_breakdown():
    question_set = records.read_question_set(DATA, "golden-001")
    run = records.read_run(DATA, BASELINE)
    multi = records.failing_questions(question_set, run, "multi_article")
    everything = records.failing_questions(question_set, run, None)
    # 41 multi-article questions, 16 with all gold articles found.
    assert len(multi) == 25
    # summary.json lists the same failures of all questions as retrieval_misses.
    assert everything == run.summary["retrieval_misses"]
    assert set(multi) <= set(everything)
    gold = dict(question_set.questions)
    assert all(len(set(gold[q])) > 1 for q in multi)


def test_complete_run_has_no_incomplete_reason():
    question_set = records.read_question_set(DATA, "golden-001")
    assert records.incomplete_reason(records.read_run(DATA, CANDIDATE), question_set) is None


def test_run_with_a_question_not_asked_is_incomplete(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "results.jsonl"
    lines = path.read_text().splitlines()
    entry = json.loads(lines[3])
    entry["status"] = "not_asked"
    entry["generation_list"] = None
    lines[3] = json.dumps(entry)
    path.write_text("\n".join(lines) + "\n")
    question_set = records.read_question_set(root, "golden-001")
    reason = records.incomplete_reason(records.read_run(root, CANDIDATE), question_set)
    assert reason == "an incomplete run: 199 of 200 questions asked"


def test_run_with_missing_entries_is_incomplete(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:150]) + "\n")
    question_set = records.read_question_set(root, "golden-001")
    reason = records.incomplete_reason(records.read_run(root, CANDIDATE), question_set)
    assert reason is not None and "150 of 200" in reason


def test_missing_run_is_an_error():
    with pytest.raises(records.RecordsError, match="20990101T000000Z-nothing"):
        records.read_run(DATA, "20990101T000000Z-nothing")


# --- the Judge ----------------------------------------------------------------------------------


def test_judge_analyses_the_current_baseline():
    update = RecordsJudge(DATA, check=passed)(baseline_state())
    assert update["last_node"] == "judge"
    assert update.get("stop_reason", "") == ""
    baseline = update["current_baseline"]
    assert baseline["run_id"] == BASELINE
    assert baseline["metrics"][TARGET] == pytest.approx(0.3902439024390244)
    # Failing questions of the target breakdown, for the Optimizer.
    assert len(update["failure_sample"]) == 25
    assert BASELINE in update["messages"][0].content


def test_judge_records_a_candidate_against_the_baseline():
    judge = RecordsJudge(DATA, check=passed)
    state = judged_baseline(judge)
    state["latest_run_id"] = CANDIDATE
    update = judge(state)
    assert update.get("stop_reason", "") == ""
    (run,) = update["metrics_history"]
    assert run["run_id"] == CANDIDATE
    assert run["config_path"] == "evals/configs/exp-rerank-n50.json"
    assert run["metrics"][TARGET] == pytest.approx(0.2682926829268293)
    assert run["metrics"]["single_article_gold_found"] == pytest.approx(0.6226415094339622)
    assert run["metrics"]["latency_p50_s"] == pytest.approx(2.9505406015000233)
    assert run["cost_usd"] == pytest.approx(0.04083912)
    expected = recorded_compare()
    assert run["failed_question_ids"] == expected["lost ids"]
    assert run["gained_question_ids"] == expected["gained ids"]
    assert run["compared"] == 200
    # The Judge uses no model: it adds nothing to the spend.
    assert "total_cost_spent" not in update
    text = update["messages"][0].content
    assert "compared 200, gained 6, lost 37" in text
    for kind in ("all", "single_article", "multi_article"):
        assert kind in text


def test_judge_does_not_compare_an_incomplete_run(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:150]) + "\n")
    judge = RecordsJudge(root, check=passed)
    state = judged_baseline(judge)
    state["latest_run_id"] = CANDIDATE
    update = judge(state)
    assert "metrics_history" not in update
    assert CANDIDATE in update["stop_reason"]
    assert "incomplete" in update["stop_reason"]


def test_judge_does_not_compare_a_run_that_failed_its_check():
    def failing(root: Path, run_id: str) -> str | None:
        return "the run check failed" if run_id == CANDIDATE else None

    judge = RecordsJudge(DATA, check=failing)
    state = judged_baseline(judge)
    state["latest_run_id"] = CANDIDATE
    update = judge(state)
    assert "metrics_history" not in update
    assert update["stop_reason"] == f"{CANDIDATE} is not compared: the run check failed"


def test_judge_stops_when_the_baseline_failed_its_check():
    def failing(root: Path, run_id: str) -> str | None:
        return "the run check failed"

    update = RecordsJudge(DATA, check=failing)(baseline_state())
    assert update["stop_reason"] == f"{BASELINE} is not compared: the run check failed"


def test_judge_does_not_compare_runs_on_different_records_of_the_set(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "summary.json"
    summary = json.loads(path.read_text())
    summary["question_set"]["fingerprint"] = "0" * 64
    path.write_text(json.dumps(summary))
    judge = RecordsJudge(root, check=passed)
    state = judged_baseline(judge)
    state["latest_run_id"] = CANDIDATE
    update = judge(state)
    assert "metrics_history" not in update
    assert "question set" in update["stop_reason"]


# --- a session ----------------------------------------------------------------------------------


def session(root: Path, judge_check=passed) -> dict:
    settings = ArgoSettings(max_iterations=1, est_run_cost_usd=0.0)
    from argo.agents.base import Team

    team = Team(
        runner=RecordedRunner([CANDIDATE]),
        judge=RecordsJudge(root, check=judge_check),
        optimizer=StubOptimizer(),
    )
    graph = build_graph(team, settings)
    return graph.invoke(baseline_state(), config={"recursion_limit": recursion_limit(settings)})


def test_session_over_the_recorded_runs_reports_the_counts_of_run_compare():
    final = session(DATA)
    (run,) = final["metrics_history"]
    expected = recorded_compare()
    assert len(run["gained_question_ids"]) == expected["gained"]
    assert len(run["failed_question_ids"]) == expected["lost"]
    assert run["compared"] == expected["compared"]
    # Reranking with 50 candidates loses multi-article questions: rejected.
    assert final["decision"] == "rejected"
    assert final["total_cost_spent"] == 0.0


def test_session_ends_with_a_reason_for_an_incomplete_run(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:150]) + "\n")
    final = session(root)
    assert final["metrics_history"] == []
    assert final["decision"] == "rejected"
    assert "incomplete" in final["stop_reason"]
    assert final["messages"][-1].name == "supervisor"
    assert "incomplete" in final["messages"][-1].content


@pytest.fixture
def check_passes(monkeypatch):
    """WixQA-RAG's run check cannot pass on the trimmed copy; the CLI tests stand in for it."""
    monkeypatch.setattr(records, "wixqa_run_check", passed)


def test_cli_session_over_the_recorded_runs(capsys, check_passes):
    code = main(
        [
            "lift multi-article questions",
            "--wixqa-root",
            str(DATA),
            "--replay",
            CANDIDATE,
            "--max-iterations",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1  # rejected
    assert "compared 200, gained 6, lost 37" in out
    assert BASELINE in out


def test_cli_reads_the_root_from_the_environment(capsys, monkeypatch, check_passes):
    monkeypatch.setenv("ARGO_WIXQA_ROOT", str(DATA))
    main(["goal", "--replay", CANDIDATE, "--max-iterations", "1"])
    assert "compared 200, gained 6, lost 37" in capsys.readouterr().out


def test_cli_without_replay_keeps_the_stub_dry_run(capsys, monkeypatch):
    monkeypatch.setenv("ARGO_WIXQA_ROOT", str(DATA))
    main(["goal", "--max-iterations", "1"])
    assert "Baseline multi_article_gold_found=0.39" in capsys.readouterr().out


def test_cli_session_stops_when_the_run_check_fails(capsys, monkeypatch):
    monkeypatch.setattr(records, "wixqa_run_check", lambda root, run_id: "the run check failed")
    code = main(["goal", "--wixqa-root", str(DATA), "--replay", CANDIDATE])
    out = capsys.readouterr().out
    assert code == 1
    assert "is not compared: the run check failed" in out
    assert "compared 200" not in out


def test_malformed_results_line_is_a_records_error(root: Path):
    path = root / "evals" / "runs" / CANDIDATE / "results.jsonl"
    path.write_text("[1, 2]\n")
    with pytest.raises(records.RecordsError, match="line 1"):
        records.read_run(root, CANDIDATE)


# --- against a real WixQA-RAG checkout ----------------------------------------------------------

REAL = os.environ.get("ARGO_WIXQA_ROOT")
needs_checkout = pytest.mark.skipif(
    not REAL or not (Path(REAL) / "src" / "wixqa_rag").is_dir() or shutil.which("uv") is None,
    reason="needs ARGO_WIXQA_ROOT pointing at a WixQA-RAG checkout, and uv",
)


@needs_checkout
def test_real_records_pass_wixqa_run_check():
    root = Path(REAL)
    assert records.wixqa_run_check(root, BASELINE) is None
    assert records.wixqa_run_check(root, CANDIDATE) is None


@needs_checkout
def test_real_comparison_matches_run_compare():
    root = Path(REAL)
    out = subprocess.run(
        ["uv", "run", "--frozen", "python", "-m", "wixqa_rag", "run", "compare"]
        + ["--first", BASELINE, "--second", CANDIDATE],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lost = int(next(line for line in out.splitlines() if line.startswith("lost: ")).split()[1])
    gained = int(next(line for line in out.splitlines() if line.startswith("gained: ")).split()[1])
    question_set = records.read_question_set(root, "golden-001")
    comparison = records.compare(
        question_set, records.read_run(root, BASELINE), records.read_run(root, CANDIDATE)
    )
    assert (len(comparison.gained), len(comparison.lost)) == (gained, lost)
