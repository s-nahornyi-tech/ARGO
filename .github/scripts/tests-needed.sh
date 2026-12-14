#!/usr/bin/env bash
# Decides whether the tests of the workflow "checks" run (taken over from WixQA-RAG): they are skipped only for a pull request
# whose every changed file lies on the list NOT_READ_BY_TESTS below; in every other case they run.
#
#   bash .github/scripts/tests-needed.sh pull_request <base commit> <head commit>
#   bash .github/scripts/tests-needed.sh push
#
# The changed files of a pull request are those of `git diff --name-only --no-renames
# <base>...<head>`: the files that differ between the head and its merge base with the base
# branch, as the "Files changed" tab of the pull request shows them. --no-renames lists a moved
# file under both its old and its new path, so that moving a file out of a folder that tests read
# is seen as a change there. The checkout needs the history of both commits.
#
# Any event other than pull_request, above all a push to main, runs every test. A pull request
# that changes no file runs every test too.
#
# It prints every changed file, marked "on the list" or "not on the list", and the decision with its reason. When it runs
# in GitHub Actions it also writes
#   tests=true or tests=false, reason=<one line>,
#   and files=<the marked list, one file a line>        to $GITHUB_OUTPUT
#   the same report                                     to $GITHUB_STEP_SUMMARY
# A failure (exit code other than 0) writes no decision; the job "lint, format, tests" then runs
# every test.
#
# Exit codes: 0 decided, 1 git could not list the changed files, 2 wrong arguments.

set -euo pipefail

# The paths that no test reads, neither directly nor through the code a test runs. Each entry was
# shown by a search of tests/, src/, .github/scripts/ and pyproject.toml; the evidence is in the
# pull request that added the entry. An entry is a bash pattern in which `*` also matches `/`. A
# path in doubt is not on the list. This file is not on the list itself: a pull request that
# changes the list runs every test. .github/scripts/check_pr.py is not on the list either: a test
# reads it (tests/test_check_pr.py). The example baseline under examples/ is read by the tests.
NOT_READ_BY_TESTS=(
  '.claude/*'
  'docs/*'
  'experiments/*'
  '.env.example'
  'README.md'
  'PROJECT.md'
  '.github/pull_request_template.md'
  '.github/workflows/pr-convention.yml'
)

usage() {
  echo "usage: tests-needed.sh pull_request <base commit> <head commit>" >&2
  echo "       tests-needed.sh push" >&2
  exit 2
}

# Writes the decision where GitHub Actions reads it, and prints it.
decide() {
  local tests="$1" reason="$2"
  local verb
  if [ "${tests}" = true ]; then verb=run; else verb=skipped; fi
  echo
  echo "Tests: ${verb}. ${reason}"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    # The marked list as a value of several lines; the delimiter is random, so that no file
    # name can end the value early.
    local delimiter
    delimiter="END_$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
    {
      echo "tests=${tests}"
      echo "reason=${reason}"
      echo "files<<${delimiter}"
      cat "${report}"
      echo "${delimiter}"
    } >> "${GITHUB_OUTPUT}"
  fi
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
      echo "Tests: **${verb}**. ${reason}"
      echo
      if [ -s "${report}" ]; then
        echo '```text'
        cat "${report}"
        echo '```'
      fi
    } >> "${GITHUB_STEP_SUMMARY}"
  fi
  exit 0
}

not_read_by_tests() {
  local file="$1" pattern
  for pattern in "${NOT_READ_BY_TESTS[@]}"; do
    # shellcheck disable=SC2053 # the pattern is matched as a pattern on purpose
    if [[ "${file}" == ${pattern} ]]; then
      return 0
    fi
  done
  return 1
}

report="$(mktemp)"
trap 'rm -f "${report}"' EXIT

[ $# -ge 1 ] || usage
event="$1"

if [ "${event}" != pull_request ]; then
  [ $# -eq 1 ] || usage
  echo "Event: ${event}."
  decide true "Every test runs for an event other than a pull request (event: ${event})."
fi

[ $# -eq 3 ] || usage
base="$2"
head="$3"
for commit in "${base}" "${head}"; do
  if ! [[ "${commit}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "not a full commit id: '${commit}'" >&2
    usage
  fi
done

listing="$(mktemp)"
trap 'rm -f "${report}" "${listing}"' EXIT
if ! git diff --name-only --no-renames -z "${base}...${head}" > "${listing}"; then
  echo "git could not list the files changed between ${base} and ${head}" >&2
  exit 1
fi
files=()
mapfile -d '' -t files < "${listing}"

echo "Changed files of the pull request (git diff --name-only --no-renames ${base:0:12}...${head:0:12}): ${#files[@]}"

if [ "${#files[@]}" -eq 0 ]; then
  decide true "The pull request changes no file; every test runs."
fi

read_files=()
for file in "${files[@]}"; do
  if not_read_by_tests "${file}"; then
    printf '  on the list      %s\n' "${file}" | tee -a "${report}"
  else
    printf '  not on the list  %s\n' "${file}" | tee -a "${report}"
    read_files+=("${file}")
  fi
done

if [ "${#read_files[@]}" -eq 0 ]; then
  decide false "Every changed file (${#files[@]}) lies on the list of paths that no test reads: $(
    IFS=' '; echo "${NOT_READ_BY_TESTS[*]}")."
fi

first="${read_files[0]}"
if [ "${#read_files[@]}" -eq 1 ]; then
  decide true "1 of ${#files[@]} changed files is not on the list of paths that no test reads: ${first}."
fi
decide true "${#read_files[@]} of ${#files[@]} changed files are not on the list of paths that no test reads, the first: ${first}."
