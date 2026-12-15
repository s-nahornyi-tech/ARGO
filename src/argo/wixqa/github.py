"""WixQA-RAG on GitHub, as the Runner uses it, over the REST API.

The Runner writes a config and a ``runs.json`` entry to a spec-named branch, keeps a draft pull
request open for it, adds the label ``run:<name>`` after the owner's yes, and follows the run of
WixQA-RAG's workflow ``acceptance`` that the label starts. The workflow records the run on the
branch; it is read from there. Nothing here merges, and nothing is written to ``main``.

The token comes from ``ARGO_WIXQA_TOKEN``: contents and pull requests read and write on
WixQA-RAG, actions read. It is never printed.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote, urlencode

API = "https://api.github.com"
WORKFLOW = "acceptance.yml"

Request = Callable[..., tuple[int, Any]]


class GitHubError(RuntimeError):
    """An answer of GitHub that the Runner does not act on by guessing."""


@dataclass(frozen=True)
class PreparedBranch:
    branch: str
    pull: int
    head_sha: str


@dataclass(frozen=True)
class WorkflowResult:
    conclusion: str  # success, failure, cancelled, timed_out, ...
    url: str


class WixQARepo(Protocol):
    """What the Runner needs of WixQA-RAG. Tests give an in-memory one."""

    def read_file(self, ref: str, path: str) -> str | None: ...
    def list_dir(self, ref: str, path: str) -> list[str]: ...
    def list_branches(self) -> list[str]: ...
    def prepare(self, branch: str, files: dict[str, str], title: str) -> PreparedBranch: ...
    def add_label(self, pull: int, label: str) -> None: ...
    def wait_for_run(self, pull: int, head_sha: str, label: str) -> WorkflowResult: ...


def _urllib_request(token: str) -> Request:
    def request(method: str, path: str, body: Any = None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{API}/{path}", data=data, method=method)
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw) if raw else None
            except json.JSONDecodeError:
                return e.code, {"message": raw.decode(errors="replace")[:200]}

    return request


class GitHubWixQA:
    def __init__(
        self,
        repository: str = "s-nahornyi-tech/WixQA-RAG",
        token: str | None = None,
        request: Request | None = None,
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 30.0,
        timeout_s: float = 250 * 60.0,  # WixQA-RAG's job "make a run" allows 240 min
    ):
        token = token or os.environ.get("ARGO_WIXQA_TOKEN")
        if not token and request is None:
            raise GitHubError("set ARGO_WIXQA_TOKEN to a token that may write to WixQA-RAG")
        self.repository = repository
        self._request = request or _urllib_request(token or "")
        self.sleep = sleep
        self.poll_s = poll_s
        self.timeout_s = timeout_s

    # --- plumbing ---
    def _call(self, method: str, path: str, body: Any = None, ok=(200, 201)) -> Any:
        status, data = self._request(method, f"repos/{self.repository}/{path}", body)
        if status not in ok:
            message = data.get("message") if isinstance(data, dict) else data
            raise GitHubError(f"{method} {path}: {status} {message}")
        return data

    def _get_or_none(self, path: str) -> Any:
        status, data = self._request("GET", f"repos/{self.repository}/{path}", None)
        if status == 404:
            return None
        if status != 200:
            raise GitHubError(f"GET {path}: {status}")
        return data

    @staticmethod
    def _contents(path: str, ref: str) -> str:
        return f"contents/{quote(path)}?{urlencode({'ref': ref})}"

    # --- reading ---
    def read_file(self, ref: str, path: str) -> str | None:
        data = self._get_or_none(self._contents(path, ref))
        if data is None:
            return None
        return base64.b64decode(data["content"]).decode()

    def list_dir(self, ref: str, path: str) -> list[str]:
        data = self._get_or_none(self._contents(path, ref))
        return sorted(e["name"] for e in data or [])

    def list_branches(self) -> list[str]:
        names: list[str] = []
        for page in range(1, 50):
            batch = self._call("GET", f"branches?per_page=100&page={page}")
            names += [b["name"] for b in batch]
            if len(batch) < 100:
                break
        return names

    # --- writing ---
    def prepare(self, branch: str, files: dict[str, str], title: str) -> PreparedBranch:
        if branch == "main":
            raise GitHubError("the Runner never writes to main")
        if self._get_or_none(f"git/ref/heads/{quote(branch)}") is None:
            main = self._call("GET", "git/ref/heads/main")["object"]["sha"]
            self._call("POST", "git/refs", {"ref": f"refs/heads/{branch}", "sha": main})
        for path, text in files.items():
            existing = self._get_or_none(self._contents(path, branch))
            body = {
                "message": f"exp({branch}): {path}",
                "content": base64.b64encode(text.encode()).decode(),
                "branch": branch,
            }
            if existing is not None:
                body["sha"] = existing["sha"]
            self._call("PUT", f"contents/{quote(path)}", body)
        owner = self.repository.split("/")[0]
        open_pulls = self._call(
            "GET", f"pulls?{urlencode({'head': f'{owner}:{branch}'})}&state=open"
        )
        if open_pulls:
            number = open_pulls[0]["number"]
        else:
            number = self._call(
                "POST",
                "pulls",
                {
                    "title": title,
                    "head": branch,
                    "base": "main",
                    "draft": True,
                    "body": "Runs of an ARGO session. Each label run:<name> is added only after "
                    "the owner's yes to that run. Not for merging.",
                },
            )["number"]
        head = self._call("GET", f"git/ref/heads/{quote(branch)}")["object"]["sha"]
        return PreparedBranch(branch=branch, pull=number, head_sha=head)

    def add_label(self, pull: int, label: str) -> None:
        self._call("POST", f"issues/{pull}/labels", {"labels": [label]})

    # --- the owner's yes on GitHub (argo.wixqa.approval.LabelApprover) ---
    def ensure_label(self, label: str) -> None:
        """Create the label in WixQA-RAG when it does not exist, so that the owner can pick it.

        Creating a label starts nothing; only adding it to a pull request does."""
        self._call("POST", "labels", {"name": label, "color": "ededed"}, ok=(201, 422))

    def comment(self, pull: int, body: str) -> None:
        self._call("POST", f"issues/{pull}/comments", {"body": body})

    def pull_labels(self, pull: int) -> list[str]:
        return [x["name"] for x in self._call("GET", f"issues/{pull}/labels?per_page=100")]

    def wait_for_run(self, pull: int, head_sha: str, label: str) -> WorkflowResult:
        """Follow the run of ``acceptance`` started by ``label`` on ``head_sha`` to its end."""
        query = urlencode({"event": "pull_request", "head_sha": head_sha, "per_page": 50})
        title = f"label {label}"
        waited = 0.0
        while True:
            runs = self._call("GET", f"actions/workflows/{WORKFLOW}/runs?{query}")["workflow_runs"]
            mine = [
                r
                for r in runs
                if r.get("head_sha") == head_sha and r.get("display_title", "").endswith(title)
            ]
            if mine:
                run = max(mine, key=lambda r: r["id"])
                if run.get("status") == "completed":
                    return WorkflowResult(
                        conclusion=run.get("conclusion") or "", url=run["html_url"]
                    )
            if waited >= self.timeout_s:
                url = mine[0]["html_url"] if mine else ""
                return WorkflowResult(conclusion="timed_out", url=url)
            self.sleep(self.poll_s)
            waited += self.poll_s
