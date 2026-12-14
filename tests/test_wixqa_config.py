"""The candidate config: the baseline config plus exactly one change and a new name."""

import copy
import json

import pytest

from argo.wixqa.config import (
    CandidateError,
    apply_change,
    changed_parameters,
    next_spec_branch,
    parse_candidate,
    run_name,
)

from wixqa_fakes import DATA


@pytest.fixture
def baseline_002() -> dict:
    return json.loads((DATA / "evals" / "configs" / "baseline-002.json").read_text())


def test_apply_change_differs_in_the_one_parameter_and_the_name(baseline_002):
    original = copy.deepcopy(baseline_002)
    config = apply_change(baseline_002, "retrieval.top_k", 20, "argo-retrieval-top-k-20")

    assert config["retrieval"]["top_k"] == 20
    assert config["name"] == "argo-retrieval-top-k-20"
    assert changed_parameters(baseline_002, config) == ["retrieval.top_k"]
    assert baseline_002 == original  # the baseline config is not touched


def test_changed_parameters_lists_every_leaf_that_differs_except_the_name(baseline_002):
    other = copy.deepcopy(baseline_002)
    other["name"] = "x"
    other["retrieval"]["top_k"] = 20
    other["reranking"]["enabled"] = True
    assert changed_parameters(baseline_002, other) == ["reranking.enabled", "retrieval.top_k"]


def test_changed_parameters_sees_added_and_removed_keys(baseline_002):
    other = copy.deepcopy(baseline_002)
    other["retrieval"]["extra"] = 1
    del other["seeds"]
    assert changed_parameters(baseline_002, other) == ["retrieval.extra", "seeds"]


@pytest.mark.parametrize(
    ("parameter", "value", "why"),
    [
        ("retrieval.unknown", 3, "not in the baseline config"),
        ("retrieval.top_k", 10, "already has the value"),
        ("retrieval", {"top_k": 20}, "not a single parameter"),
        ("name", "other", "not a parameter"),
        ("", 1, "not in the baseline config"),
    ],
)
def test_apply_change_refuses(baseline_002, parameter, value, why):
    with pytest.raises(CandidateError, match=why):
        apply_change(baseline_002, parameter, value, "argo-x")


def test_parse_candidate_takes_one_parameter_and_one_value():
    assert parse_candidate({"parameter": "retrieval.top_k", "value": 20}) == ("retrieval.top_k", 20)


@pytest.mark.parametrize(
    "candidate",
    [
        None,
        {},
        {"parameter": "retrieval.top_k"},
        {"value": 20},
        {"parameter": "", "value": 20},
        {"name": "k20-rerank", "retrieval": {"k": 20, "rerank_top": 10}},
    ],
)
def test_parse_candidate_refuses_anything_else(candidate):
    with pytest.raises(CandidateError):
        parse_candidate(candidate)


@pytest.mark.parametrize(
    ("parameter", "value", "expected"),
    [
        ("retrieval.top_k", 20, "argo-retrieval-top-k-20"),
        ("reranking.enabled", "ce-minilm-l6-n50", "argo-reranking-enabled-ce-minilm-l6-n50"),
        ("generation.temperature", 0.2, "argo-generation-temperature-0-2"),
        ("reranking.enabled", True, "argo-reranking-enabled-true"),
    ],
)
def test_run_name_is_a_wixqa_run_name(parameter, value, expected):
    assert run_name(parameter, value) == expected


def test_run_name_stays_within_40_characters():
    name = run_name("context.passage_text", "a-very-long-value-that-goes-on-and-on")
    assert len(name) <= 40
    assert not name.endswith("-")
    assert name.startswith("argo-")


def test_next_spec_branch_takes_the_next_free_number():
    specs = ["001-corpus-and-audit", "010-baseline-k10-judged", "README.md"]
    branches = ["main", "011-something", "feat/x", "012"]
    assert next_spec_branch(specs, branches, "multi-article") == "012-argo-multi-article"


def test_next_spec_branch_keeps_the_branch_a_spec_name():
    assert next_spec_branch([], [], "Multi Article!") == "001-argo-multi-article"
