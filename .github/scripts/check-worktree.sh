#!/usr/bin/env bash
# Fails when a file of the checkout was added or changed, outside the folders that Git ignores.
#
# The workflows run this after the tests: a test must never leave a file in the repository.
# Taken over from WixQA-RAG, without its switches for recorded runs: ARGO records no run in this
# repository yet. When it does, a switch that allows exactly that record is added here.
#
#   bash .github/scripts/check-worktree.sh
#
# Exit codes: 0 nothing added or changed, 1 a file was added or changed, 2 wrong arguments.

set -euo pipefail

if [ $# -ne 0 ]; then
  echo "usage: check-worktree.sh" >&2
  exit 2
fi

changes="$(git status --porcelain=v1 --untracked-files=all)"
if [ -z "${changes}" ]; then
  echo "worktree: clean, no file added or changed"
  exit 0
fi

echo "worktree: files added or changed by the steps before this one:"
printf '%s\n' "${changes}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "## Worktree: files added or changed"
    echo
    echo '```text'
    printf '%s\n' "${changes}"
    echo '```'
  } >> "${GITHUB_STEP_SUMMARY}"
fi
exit 1
