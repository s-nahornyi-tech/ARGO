"""The whole experiment on stand-ins: scripted models, an in-memory WixQA-RAG and records built
for 200 questions (150 single-article, 50 multi-article). Nothing reaches the network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from argo import records
from argo.correctness import __main__ as command
from argo.correctness.analysis import Label
from argo.correctness.catalog import BY_ID
from argo.correctness.experiment import correct_settings, run_experiment
from argo.correctness.judge import read_baseline
from argo.correctness.judgings import judged_repeats, read_judging
from argo.correctness.proposers import Choice, RandomProposer
from argo.records import RecordsError
from argo.wixqa.github import PreparedBranch, WorkflowResult

BASE_RUN = "20261217T055646Z-baseline"
TWIN_RUN = "20261217T052126Z-twin"
IDS = [f"q-{i:03d}" for i in range(200)]
SINGLE = 150
GOLDEN = {
    "questions": [
        {"id": q, "article_ids": [f"a{i}"] if i < SINGLE else [f"a{i}", f"b{i}"]}
        for i, q in enumerate(IDS)
    ]
}
CONFIG = {
    "name": "baseline-006",
    "prompts": {"instructions": "Answer from the passages.", "no_answer": "I don't know."},
    "retrieval": {"top_k": 20},
    "reranking": {"enabled": "ce-minilm"},
    "generation": {"reasoning_effort": "none"},
}
JUDGE_CONFIG = {"name": "judge-002", "rubric": {"correct": "..."}}


def fingerprint() -> str:
    import hashlib

    return hashlib.sha256(json.dumps(GOLDEN).encode()).hexdigest()


def run_files(run_id: str, config: str, latency: float = 2.5) -> dict[str, str]:
    """A recorded run. The last question misses an article, the one before it is refused."""
    entries = []
    for i, q in enumerate(GOLDEN["questions"]):
        found = q["article_ids"][:1] if i == 199 else q["article_ids"]
        status = "no_answer" if i == 198 else "answered"
        entries.append(
            {"question_id": q["id"], "status": status, "generation_list": found, "answer": "text"}
        )
    part = {
        "questions": 200,
        "status": {"answered": 199, "no_answer": 1},
        "generation_list": {"share_all_found": 0.995},
        "latency_seconds": {"median": latency},
        "cost_usd": {"total": 0.13},
    }
    question_set = {"version": "golden-001", "fingerprint": fingerprint()}
    prefix = f"evals/runs/{run_id}"
    return {
        f"{prefix}/run.json": json.dumps(
            {"run_id": run_id, "pipeline_config": config, "spent_usd": 0.13}
        ),
        f"{prefix}/summary.json": json.dumps(
            {
                "run_id": run_id,
                "question_set": question_set,
                "breakdowns": dict.fromkeys(records.BREAKDOWNS, part),
            }
        ),
        f"{prefix}/results.jsonl": "".join(json.dumps(e) + "\n" for e in entries),
    }


def judging_files(run_id: str, correct: int, **changes: Any) -> dict[str, str]:
    """A judging that accepts the first ``correct`` questions."""
    judging_id = f"20261221T000000Z-judge-{run_id[17:]}"
    good = changes.get("good_accepted", 10)
    items = [
        {"item_id": f"i{n}/correct/known-good", "verdict": "accept" if n < good else "reject"}
        for n in range(10)
    ] + [{"item_id": f"i{n}/correct/known-bad", "verdict": "reject"} for n in range(10)]
    questions = []
    for i, q in enumerate(IDS):
        entry: dict[str, Any] = {
            "question_id": q,
            "question": f"question number {i}",
            "gold_answer": f"reference number {i}",
            "status": "not_answered" if i == 198 else "judged",
        }
        if i != 198:
            verdict = "accept" if i < correct else "reject"
            entry["verdicts"] = {"correct": {"verdict": verdict, "reason": f"reason {i}"}}
        questions.append(entry)
    document = {
        "judging_id": judging_id,
        "run_id": run_id,
        "judge_config": changes.get("judge_config", JUDGE_CONFIG),
        "calibration_set": {"name": "calibration-001"},
        "question_set": {"version": "golden-001", "fingerprint": fingerprint()},
        "spent_usd": 0.35,
    }
    prefix = f"evals/runs/{run_id}/judgings/{judging_id}"
    return {
        f"{prefix}/judging.json": json.dumps(document),
        f"{prefix}/items.jsonl": "".join(json.dumps(e) + "\n" for e in items),
        f"{prefix}/questions.jsonl": "".join(json.dumps(e) + "\n" for e in questions),
        f"{prefix}/summary.json": json.dumps({"complete": changes.get("complete", True)}),
    }


def main_files() -> dict[str, str]:
    twin = CONFIG | {"name": "twin"}
    other = json.loads(json.dumps(CONFIG)) | {"name": "other"}
    other["retrieval"]["top_k"] = 30
    entries = [{"run": BASE_RUN, "accepted": "2026-12-18", "replaced": None}]
    return {
        "evals/baseline.json": json.dumps({"baselines": entries}),
        "evals/golden/golden-001.json": json.dumps(GOLDEN),
        "evals/calibration/threshold.json": json.dumps({"tpr": 0.9, "tnr": 0.9}),
        "evals/configs/baseline-006.json": json.dumps(CONFIG),
        "evals/configs/twin.json": json.dumps(twin),
        "evals/configs/other.json": json.dumps(other),
        "specs/029-x/spec.md": "spec",
        **run_files(BASE_RUN, "baseline-006"),
        **judging_files(BASE_RUN, 89),
        **run_files(TWIN_RUN, "twin"),
        **judging_files(TWIN_RUN, 98),
        **run_files("20261218T060835Z-other", "other"),
        **judging_files("20261218T060835Z-other", 97),
    }


def write(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)


class World:
    """WixQA-RAG on GitHub: a label records the run or the judging it names.

    ``correct`` maps a run name to the correct answers its judging finds."""

    def __init__(self, correct: dict[str, int], **changes: Any):
        self.main = main_files()
        self.branch: dict[str, str] = dict(self.main)
        self.name = ""
        self.correct = correct
        self.changes = changes
        self.labels: list[str] = []

    def _tree(self, ref: str) -> dict[str, str]:
        return self.main if ref == "main" else self.branch

    def read_file(self, ref: str, path: str) -> str | None:
        return self._tree(ref).get(path)

    def list_dir(self, ref: str, path: str) -> list[str]:
        prefix = path.rstrip("/") + "/"
        return sorted(
            {p[len(prefix) :].split("/")[0] for p in self._tree(ref) if p.startswith(prefix)}
        )

    def list_branches(self) -> list[str]:
        return ["main"]

    def prepare(self, branch: str, files: dict[str, str], title: str) -> PreparedBranch:
        self.name = branch
        self.branch.update(files)
        return PreparedBranch(branch, 80, f"sha-{len(self.labels)}")

    def add_label(self, pull: int, label: str) -> None:
        self.labels.append(label)
        requests = json.loads(self.branch[f"specs/{self.name}/runs.json"])["runs"]
        entry = next(r for r in requests if f"run:{r['name']}" == label)
        number = len(self.labels)
        if entry.get("kind") == "judging":
            name = entry["run"].split("-", 1)[1]
            self.branch |= judging_files(entry["run"], self.correct[name], **self.changes)
        else:
            run_id = f"20261223T10{number:02d}00Z-{entry['name']}"
            self.branch |= run_files(run_id, entry["config"])

    def wait_for_run(self, pull: int, head_sha: str, label: str) -> WorkflowResult:
        return WorkflowResult("success", f"https://example.test/{label}")


class Checkout:
    def __init__(self, world: World, root: Path):
        self.world, self.root = world, root

    def follow(self, branch: str) -> str:
        assert branch == self.world.name
        write(self.root, self.world.branch)
        return "sha"


class Structured:
    """A model with scripted structured replies; keeps the prompts it was given."""

    def __init__(self, reply, tokens=(1_000, 100)):
        self.reply, self.tokens, self.prompts = reply, tokens, []

    def with_structured_output(self, schema, *, include_raw=False):
        return self

    def invoke(self, prompt):
        self.prompts.append("\n".join(m.content for m in prompt))
        usage = {"input_tokens": self.tokens[0], "output_tokens": self.tokens[1]}
        usage["total_tokens"] = sum(self.tokens)
        return {"raw": AIMessage(content="{}", usage_metadata=usage), "parsed": self.reply()}


class Experiment:
    def __init__(self, tmp_path: Path, correct: dict[str, int], choices: list[str], **options):
        self.root = tmp_path / "wixqa"
        self.world = World(correct, **options.pop("changes", {}))
        write(self.root, self.world.main)
        self.choices = iter(choices)
        self.chooser = Structured(self._choose)
        self.labeller = Structured(lambda: Label(cause="incomplete", note="A step is missing."))
        self.out = tmp_path / "record.json"
        repeats = judged_repeats(self.root, BASE_RUN)
        baseline = read_baseline(self.root, repeats, records.no_check)
        rule = command.rule_of(baseline)
        settings = correct_settings(rule, options.pop("cap", 6.0))
        spent = options.pop("spent", 0.0)
        parts = command.live_parts(
            self.root,
            settings,
            baseline,
            "20261223T100000Z-test",
            self.world,
            analysis_model=self.labeller,
            choice_model=self.chooser,
            seed=options.pop("seed", 1),
            spent_usd=spent,
            check=records.no_check,
            checkout=Checkout(self.world, self.root),
        )
        self.record = run_experiment(
            parts, rule, settings, "20261223T100000Z-test", self.out, spent, say=lambda _: None
        )

    def _choose(self) -> Choice:
        return Choice(
            option_id=next(self.choices),
            causes=["incomplete"],
            hypothesis="Steps are missing.",
            expected_effect="+10",
        )


class EveryCount(dict):
    """The same count for every run that is not named."""

    def __init__(self, default: int, **named: int):
        super().__init__({k.replace("_", "-"): v for k, v in named.items()})
        self.default = default

    def __missing__(self, key: str) -> int:
        return self.default


def drawn(seed: int) -> list[str]:
    return RandomProposer(seed).order[:3]


def others(seed: int) -> list[str]:
    """Three options the random draw does not try."""
    return [o for o in BY_ID if o not in drawn(seed)][:3]


def test_the_noise_comes_from_every_judged_run_of_the_baseline_config(tmp_path):
    write(tmp_path, main_files())
    assert judged_repeats(tmp_path, BASE_RUN) == [BASE_RUN, TWIN_RUN]


def test_no_candidate_passes_so_there_is_no_repeat_and_no_winner(tmp_path):
    e = Experiment(tmp_path, EveryCount(101), others(1))
    assert e.record["winner"] is None
    assert e.record["repeat"] is None
    assert "no held-out run" in e.record["outcome"]
    assert len(e.world.labels) == 12
    for arm in ("model", "random"):
        attempts = e.record["proposers"][arm]["attempts"]
        assert [a["verdict"] for a in attempts] == ["rejected"] * 3
        assert all(a["correct"] == 101 and a["run_id"] and a["judging_id"] for a in attempts)


def test_the_best_passing_candidate_is_repeated_once_and_wins_on_the_mean(tmp_path):
    first, second, third = others(1)
    counts = EveryCount(95)
    counts |= {f"argo-{first}": 103, f"argo-{second}": 110, f"argo-{second}-repeat": 99}
    e = Experiment(tmp_path, counts, [first, second, third])
    # a first pass does not end the attempts
    assert len(e.record["proposers"]["model"]["attempts"]) == 3
    assert e.record["repeat"]["option"] == second
    assert e.record["repeat"]["correct"] == 99
    assert e.record["winner"] == {"option": second, "proposer": "model"}
    assert e.world.labels[-2:] == [
        f"run:argo-{second}-repeat",
        f"run:judge-argo-{second}-repeat",
    ]
    assert len(e.world.labels) == 14
    config = json.loads(e.world.branch[f"evals/configs/argo-{second}-repeat.json"])
    assert config | {"name": ""} == json.loads(
        e.world.branch[f"evals/configs/argo-{second}.json"]
    ) | {"name": ""}


def test_a_first_run_that_does_not_hold_is_no_winner(tmp_path):
    first, *rest = others(1)
    counts = EveryCount(90)
    counts |= {f"argo-{first}": 108, f"argo-{first}-repeat": 93}
    e = Experiment(tmp_path, counts, [first, *rest])
    assert e.record["winner"] is None
    assert e.record["repeat"]["reasons"] == ["100.5 correct, 102 needed"]


def test_an_option_of_both_proposers_is_measured_once_and_counts_for_both(tmp_path):
    e = Experiment(tmp_path, EveryCount(90), drawn(1))
    assert len(e.world.labels) == 6
    runs = [
        [a["run_id"] for a in e.record["proposers"][p]["attempts"]] for p in ("model", "random")
    ]
    assert runs[0] == runs[1]


def test_a_refused_choice_uses_an_attempt_and_starts_nothing(tmp_path):
    first = others(1)[0]
    e = Experiment(tmp_path, EveryCount(90), [first, first, "top-k-99"])
    verdicts = [a["verdict"] for a in e.record["proposers"]["model"]["attempts"]]
    assert verdicts == ["rejected", "refused", "refused"]
    assert len(e.world.labels) == 2 + 6


def test_the_spend_never_crosses_the_cap_and_the_stop_is_recorded(tmp_path):
    e = Experiment(tmp_path, EveryCount(90), others(1), cap=2.6)
    assert e.record["spent_usd"] <= 2.6
    # 1.55 has to be left for a run: three pairs of 0.48 fit, a fourth does not
    assert len(e.world.labels) == 6
    attempt = e.record["proposers"]["random"]["attempts"][0]
    assert attempt["verdict"] == "not measured"
    assert "does not cover" in attempt["reasons"][0]


def test_money_spent_before_counts_against_the_cap(tmp_path):
    e = Experiment(tmp_path, EveryCount(90), others(1), spent=4.5)
    assert e.world.labels == []
    assert e.record["spent_usd"] < 6.0


def test_the_wrong_answers_get_their_causes(tmp_path):
    e = Experiment(tmp_path, EveryCount(90), others(1))
    counts = e.record["baseline"]["error_analysis"]["counts"]
    assert counts == {
        "article_not_found": 1,
        "needless_refusal": 1,
        "incomplete": 109,
        "contradicts_reference": 0,
        "unlabelled": 0,
    }
    prompt = e.chooser.prompts[0]
    assert "'incomplete': 109" in prompt
    assert "A step is missing." in prompt
    # the proposer sees no question and no reference answer
    assert not any("reference number" in p or "question number" in p for p in e.chooser.prompts)


def test_the_record_is_on_disk_and_complete(tmp_path):
    e = Experiment(tmp_path, EveryCount(90), others(1))
    saved = json.loads(e.out.read_text())
    assert saved["finished"] is True
    assert saved["rule"]["needed_all"] == 102
    assert len(saved["launches"]) == 12
    # six pairs of 0.48, the labels and the choices
    assert saved["spent_usd"] == pytest.approx(6 * 0.48, abs=0.12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"judge_config": {"name": "judge-002", "rubric": "softer"}}, "another judge"),
        ({"good_accepted": 8}, "missed its calibration"),
    ],
)
def test_a_judging_that_cannot_be_trusted_stops_the_attempts(tmp_path, changes, message):
    e = Experiment(tmp_path, EveryCount(150), others(1), changes=changes)
    assert message in e.record["proposers"]["model"]["stop_reason"]
    assert e.record["winner"] is None


def test_an_incomplete_judging_is_no_result_but_its_cost_counts(tmp_path):
    e = Experiment(tmp_path, EveryCount(150), others(1), changes={"complete": False})
    verdicts = {a["verdict"] for a in e.record["proposers"]["model"]["attempts"]}
    assert verdicts == {"not measured"}
    assert e.record["spent_usd"] > 6 * 0.48
    assert e.record["winner"] is None


def test_a_missing_verdict_is_an_error(tmp_path):
    files = main_files()
    path = next(p for p in files if BASE_RUN in p and p.endswith("questions.jsonl"))
    files[path] = files[path].replace('"status": "judged"', '"status": "error"', 1)
    write(tmp_path, files)
    with pytest.raises(RecordsError, match="ended as error"):
        read_judging(tmp_path, BASE_RUN)


# --- the command -------------------------------------------------------------------------------


def test_the_dry_run_needs_no_key_and_says_that_it_is_simulated(tmp_path, monkeypatch, capsys):
    for name in ("OPENAI_API_KEY", "ARGO_WIXQA_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    out = tmp_path / "record.json"
    assert command.main(["--dry-run", "--out", str(out)]) == 0
    assert "simulated, none is a measurement" in capsys.readouterr().out
    record = json.loads(out.read_text())
    assert record["simulated"] is True
    assert record["spent_usd"] <= 6.0


@pytest.mark.parametrize(
    "arguments",
    [["--live"], ["--live", "--yes-to-stage"], ["--dry-run", "--cost-cap", "6.01"]],
)
def test_the_command_refuses_a_run_without_its_conditions(arguments):
    with pytest.raises(SystemExit):
        command.main(arguments)


def test_a_prompt_that_repeats_a_question_stops_the_experiment(tmp_path, monkeypatch):
    write(tmp_path, main_files())
    judging = read_judging(tmp_path, BASE_RUN)
    command.check_prompts(judging)
    option = BY_ID["prompt-complete"]
    leaky = type(option)(option.id, option.parameter, "Say reference number 7 now.", "")
    monkeypatch.setattr(command, "CATALOG", (leaky,))
    with pytest.raises(RecordsError, match="repeats the question set"):
        command.check_prompts(judging)
