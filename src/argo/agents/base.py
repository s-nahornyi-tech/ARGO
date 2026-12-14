from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from argo.state import EvaluationState


class Agent(Protocol):
    def __call__(self, state: EvaluationState) -> dict[str, Any]: ...


@dataclass
class Team:
    """The three worker agents the supervisor routes between."""

    runner: Agent  # writes evals/configs/*.json, runs the pipeline, records cost/latency
    judge: Agent  # runs evals/judges/, compares to baseline, samples failures
    optimizer: Agent  # reflects on failures, proposes the next one-parameter config change
