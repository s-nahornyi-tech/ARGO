"""Issue #20, paid acceptance check: one real WixQA-RAG run started by the Runner.

Runs only with the label acceptance:paid, which needs the owner's yes for that run; that label is
the yes the Runner asks for, so the approver here says yes once and records the request. The
candidate is retrieval.top_k 10 -> 20 on golden-001. Spends at most WixQA-RAG's budget of one run
(1.00 US dollar); about 0.1 expected, an estimate, no run. Needs ARGO_WIXQA_TOKEN.
"""

import os

import pytest

from argo.wixqa.approval import RunRequest
from argo.wixqa.github import GitHubWixQA
from argo.wixqa.run_one import main


class LabelApprover:
    """The owner's yes is the label acceptance:paid on this pull request: one yes, one run."""

    def __init__(self) -> None:
        self.requests: list[RunRequest] = []

    def approve(self, request: RunRequest) -> bool:
        self.requests.append(request)
        return len(self.requests) == 1


@pytest.mark.paid
def test_runner_one_real_wixqa_run(capsys):
    if not os.environ.get("ARGO_WIXQA_TOKEN"):
        pytest.fail("the secret ARGO_WIXQA_TOKEN is not set; nothing was started")
    approver = LabelApprover()

    code = main(
        ["--parameter", "retrieval.top_k", "--value", "20", "--session", "runner-check"],
        repo=GitHubWixQA(),
        approver=approver,
    )
    out = capsys.readouterr().out
    with capsys.disabled():  # shown in the acceptance log even when the test passes
        print(f"\n{out}")
        for r in approver.requests:
            print(f"runner request: {r.repository} #{r.pull} {r.branch} {r.label}")

    assert len(approver.requests) == 1
    request = approver.requests[0]
    assert request.branch != "main"
    assert (request.parameter, request.old_value, request.new_value) == ("retrieval.top_k", 10, 20)
    assert code == 0, out
    assert out.strip().splitlines()[-1].startswith("run ")
