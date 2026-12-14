"""Agent interfaces and stub implementations.

An agent is any callable that takes the EvaluationState and returns a partial
state update. Each agent must set ``last_node`` to its own name so the
supervisor knows what just happened.
"""

from argo.agents.base import Agent, Team
from argo.agents.runner import WixQARunner
from argo.agents.stubs import StubJudge, StubOptimizer, StubRunner, stub_team

__all__ = ["Agent", "StubJudge", "StubOptimizer", "StubRunner", "Team", "WixQARunner", "stub_team"]
