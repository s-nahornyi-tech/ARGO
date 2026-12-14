"""The GitHub client of the Runner, over a scripted transport: no request leaves the process."""

import base64
import json

import pytest

from argo.wixqa.github import GitHubError, GitHubWixQA

REPO = "s-nahornyi-tech/WixQA-RAG"


class Transport:
    """Answers requests from a table of (method, path) -> list of (status, body)."""

    def __init__(self, answers):
        self.answers = {k: list(v) for k, v in answers.items()}
        self.calls = []

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        key = (method, path.split("?")[0])
        queue = self.answers.get(key)
        if not queue:
            return 404, {"message": "Not Found"}
        return queue.pop(0) if len(queue) > 1 else queue[0]


def client(answers):
    t = Transport(answers)
    return GitHubWixQA(REPO, token="t", request=t, sleep=lambda _s: None), t


def b64(text):
    return base64.b64encode(text.encode()).decode()


def test_without_a_token_it_refuses_to_start(monkeypatch):
    monkeypatch.delenv("ARGO_WIXQA_TOKEN", raising=False)
    with pytest.raises(GitHubError, match="ARGO_WIXQA_TOKEN"):
        GitHubWixQA(REPO)


def test_read_file_decodes_the_content_and_answers_none_when_missing():
    gh, t = client(
        {("GET", f"repos/{REPO}/contents/evals/baseline.json"): [(200, {"content": b64("{}")})]}
    )
    assert gh.read_file("main", "evals/baseline.json") == "{}"
    assert "ref=main" in t.calls[0][1]
    assert gh.read_file("main", "evals/nothing.json") is None


def test_list_dir_names_the_entries():
    gh, _ = client(
        {("GET", f"repos/{REPO}/contents/specs"): [(200, [{"name": "001-a"}, {"name": "002-b"}])]}
    )
    assert gh.list_dir("main", "specs") == ["001-a", "002-b"]


def test_prepare_creates_the_branch_writes_the_files_and_opens_a_pull_request():
    gh, t = client(
        {
            ("GET", f"repos/{REPO}/git/ref/heads/011-argo-x"): [
                (404, {}),
                (200, {"object": {"sha": "head1"}}),
            ],
            ("GET", f"repos/{REPO}/git/ref/heads/main"): [(200, {"object": {"sha": "main1"}})],
            ("POST", f"repos/{REPO}/git/refs"): [(201, {})],
            ("GET", f"repos/{REPO}/contents/evals/configs/argo-x.json"): [(404, {})],
            ("GET", f"repos/{REPO}/contents/specs/011-argo-x/runs.json"): [(200, {"sha": "old"})],
            ("PUT", f"repos/{REPO}/contents/evals/configs/argo-x.json"): [(201, {})],
            ("PUT", f"repos/{REPO}/contents/specs/011-argo-x/runs.json"): [(200, {})],
            ("GET", f"repos/{REPO}/pulls"): [(200, [])],
            ("POST", f"repos/{REPO}/pulls"): [(201, {"number": 77})],
        }
    )
    files = {"evals/configs/argo-x.json": "{}", "specs/011-argo-x/runs.json": "[]"}
    prepared = gh.prepare("011-argo-x", files, "exp: argo-x")

    assert (prepared.branch, prepared.pull, prepared.head_sha) == ("011-argo-x", 77, "head1")
    sent = {(m, p.split("?")[0]): b for m, p, b in t.calls}
    assert sent[("POST", f"repos/{REPO}/git/refs")] == {
        "ref": "refs/heads/011-argo-x",
        "sha": "main1",
    }
    put_runs = sent[("PUT", f"repos/{REPO}/contents/specs/011-argo-x/runs.json")]
    assert put_runs["sha"] == "old" and put_runs["branch"] == "011-argo-x"
    assert "sha" not in sent[("PUT", f"repos/{REPO}/contents/evals/configs/argo-x.json")]
    pr = sent[("POST", f"repos/{REPO}/pulls")]
    assert pr["head"] == "011-argo-x" and pr["base"] == "main" and pr["draft"] is True


def test_prepare_reuses_the_open_pull_request():
    gh, t = client(
        {
            ("GET", f"repos/{REPO}/git/ref/heads/011-argo-x"): [(200, {"object": {"sha": "h"}})],
            ("GET", f"repos/{REPO}/contents/a.json"): [(404, {})],
            ("PUT", f"repos/{REPO}/contents/a.json"): [(201, {})],
            ("GET", f"repos/{REPO}/pulls"): [(200, [{"number": 5}])],
        }
    )
    assert gh.prepare("011-argo-x", {"a.json": "{}"}, "t").pull == 5
    assert not any(m == "POST" for m, _, _ in t.calls)


def test_add_label_puts_exactly_that_label():
    gh, t = client({("POST", f"repos/{REPO}/issues/77/labels"): [(200, [])]})
    gh.add_label(77, "run:argo-x")
    assert t.calls == [("POST", f"repos/{REPO}/issues/77/labels", {"labels": ["run:argo-x"]})]


def test_wait_for_run_follows_the_run_of_the_label_to_its_end():
    runs_path = f"repos/{REPO}/actions/workflows/acceptance.yml/runs"
    other = {"id": 1, "display_title": "acceptance, label run:other", "head_sha": "h"}
    queued = {
        "id": 2,
        "display_title": "acceptance, label run:argo-x",
        "head_sha": "h",
        "status": "queued",
        "html_url": "u",
    }
    done = {**queued, "status": "completed", "conclusion": "success"}
    gh, t = client(
        {
            ("GET", runs_path): [
                (200, {"workflow_runs": []}),
                (200, {"workflow_runs": [other, queued]}),
                (200, {"workflow_runs": [other, done]}),
            ]
        }
    )
    result = gh.wait_for_run(77, "h", "run:argo-x")
    assert (result.conclusion, result.url) == ("success", "u")
    assert "head_sha=h" in t.calls[0][1] and "event=pull_request" in t.calls[0][1]


def test_wait_for_run_gives_up_after_its_timeout():
    runs_path = f"repos/{REPO}/actions/workflows/acceptance.yml/runs"
    t = Transport({("GET", runs_path): [(200, {"workflow_runs": []})]})
    gh = GitHubWixQA(REPO, token="t", request=t, sleep=lambda _s: None, poll_s=60, timeout_s=300)
    result = gh.wait_for_run(77, "h", "run:argo-x")
    assert result.conclusion == "timed_out"
    assert len(t.calls) <= 6


def test_an_unexpected_answer_is_an_error_not_a_guess():
    gh, _ = client({("POST", f"repos/{REPO}/issues/77/labels"): [(403, {"message": "denied"})]})
    with pytest.raises(GitHubError, match="403"):
        gh.add_label(77, "run:argo-x")


def test_every_body_is_json_serialisable():
    gh, t = client({("POST", f"repos/{REPO}/issues/1/labels"): [(200, [])]})
    gh.add_label(1, "run:x")
    json.dumps(t.calls)


def test_the_wait_outlasts_wixqa_rags_run_job():
    # WixQA-RAG's job "make a run" may take up to 240 minutes
    gh = GitHubWixQA(REPO, token="t", request=Transport({}))
    assert gh.timeout_s > 240 * 60
