"""A WixQA-RAG checkout that follows the session's branch, so the Judge reads the runs on it.

The Runner's runs are recorded on the session's WixQA-RAG branch, not on ``main``. Before a
candidate run is judged, this checkout fetches that branch and moves to its head (a detached
HEAD), so that the records and WixQA-RAG's own ``run check`` see the new run. The branch starts
from ``main``, so the baseline and the question set are the same there.

The checkout must be a git clone of WixQA-RAG with no local changes; it is the session's to move.
Nothing is written to WixQA-RAG and nothing is pushed.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

Git = Callable[[Sequence[str]], str]


class CheckoutError(RuntimeError):
    """The checkout cannot be moved to the branch; the message is the reason."""


def _git_in(root: Path) -> Git:
    def git(args: Sequence[str]) -> str:
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CheckoutError(f"git {args[0]} could not be started: {error}") from None
        if done.returncode != 0:
            last = (done.stderr.strip().splitlines() or ["no output"])[-1]
            raise CheckoutError(f"git {args[0]} failed in {root}: {last}")
        return done.stdout

    return git


class RecordsCheckout:
    def __init__(self, root: Path, git: Git | None = None):
        self.root = Path(root)
        self._git = git or _git_in(self.root)
        self.branch: str | None = None

    def follow(self, branch: str) -> str:
        """Fetch ``branch`` from ``origin`` and move the checkout to its head; return the commit."""
        if self._git(["status", "--porcelain", "--untracked-files=no"]).strip():
            raise CheckoutError(f"{self.root} has local changes; the session will not move it")
        self._git(["fetch", "--quiet", "--depth=1", "origin", branch])
        self._git(["checkout", "--quiet", "--detach", "FETCH_HEAD"])
        self.branch = branch
        return self._git(["rev-parse", "HEAD"]).strip()
