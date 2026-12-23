"""The candidate config: the baseline config of WixQA-RAG plus exactly one change.

Pure functions, no I/O. A parameter is a dotted path to a leaf of the config, such as
``retrieval.top_k``; ``name`` is not a parameter, it names the config.
"""

from __future__ import annotations

import copy
import re
from typing import Any

# WixQA-RAG's name of a run or a config: lower-case letters, digits and single hyphens, at most
# 40 characters (WixQA-RAG specs/002-evaluation-harness/data-model.md).
NAME_MAX = 40
_SPEC_BRANCH = re.compile(r"^(\d{3})-[a-z0-9]+(-[a-z0-9]+)*$")


class CandidateError(ValueError):
    """A candidate that is not exactly one change of the baseline config."""


def parse_candidate(candidate: Any) -> tuple[str, Any]:
    """Return (parameter, value) of a candidate ``{"parameter": ..., "value": ...}``."""
    if not isinstance(candidate, dict) or set(candidate) - {
        "parameter",
        "value",
        "hypothesis",
        "expected_effect",
        "name",
    }:
        raise CandidateError(f"a candidate names one parameter and one value, got {candidate!r}")
    parameter = candidate.get("parameter")
    if not isinstance(parameter, str) or not parameter or "value" not in candidate:
        raise CandidateError(f"a candidate names one parameter and one value, got {candidate!r}")
    return parameter, candidate["value"]


def _leaves(config: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(config, dict) and config:
        out: dict[str, Any] = {}
        for key, value in config.items():
            out.update(_leaves(value, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): config}


def changed_parameters(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """Every leaf path whose value differs between two configs, the name left out."""
    a = {k: v for k, v in _leaves(baseline).items() if k != "name"}
    b = {k: v for k, v in _leaves(candidate).items() if k != "name"}
    paths = {k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]}
    # a key added under a path that was a leaf shows as both; report the shorter one only
    return sorted(p for p in paths if not any(p.startswith(q + ".") for q in paths))


def apply_change(baseline: dict[str, Any], parameter: str, value: Any, name: str) -> dict[str, Any]:
    """The baseline config with ``parameter`` set to ``value`` and its name set to ``name``."""
    if parameter == "name":
        raise CandidateError("name is not a parameter of the pipeline")
    keys = parameter.split(".") if parameter else [""]
    node: Any = baseline
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            raise CandidateError(f"{parameter!r} is not in the baseline config")
        node = node[key]
    if isinstance(node, dict) or isinstance(value, dict):
        raise CandidateError(f"{parameter!r} is not a single parameter")
    if node == value and type(node) is type(value):
        raise CandidateError(f"{parameter!r} already has the value {value!r}")

    config = copy.deepcopy(baseline)
    parent = config
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = value
    config["name"] = name
    changed = changed_parameters(baseline, config)
    if changed != [parameter]:  # a second line of defence for invariant 4
        raise CandidateError(f"the config would change {changed}, not only {parameter!r}")
    return config


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def run_name(parameter: str, value: Any) -> str:
    """WixQA-RAG run and config name of a candidate, e.g. ``argo-retrieval-top-k-20``."""
    shown = str(value).lower() if isinstance(value, bool) else str(value)
    name = _slug(f"argo-{parameter}-{shown}")
    return name[:NAME_MAX].rstrip("-")


def next_spec_branch(spec_dirs: list[str], branches: list[str], session: str) -> str:
    """A WixQA-RAG branch named like a spec directory, with the next free number.

    WixQA-RAG starts a ``run:<name>`` label only on a branch ``NNN-name`` with its requests in
    ``specs/<branch>/runs.json``; the number is the next after every spec and branch in use.
    """
    numbers = [int(m.group(1)) for n in [*spec_dirs, *branches] if (m := _SPEC_BRANCH.match(n))]
    slug = _slug(session) or "session"
    branch = f"{max(numbers, default=0) + 1:03d}-argo-{slug}"
    return branch
