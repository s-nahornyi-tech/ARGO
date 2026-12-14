"""Issue #8, paid acceptance check: one real proposal from a recorded failure sample.

Runs only with the label acceptance:paid, which needs the owner's yes for that run.
One call to gpt-6.1-terra, about 0.03 US dollars by the estimate of PROJECT.md (no run yet).
"""

import json
from pathlib import Path

import pytest

from argo.agents.optimizer import make_optimizer
from argo.settings import ArgoSettings
from argo.state import initial_state

SAMPLE = Path(__file__).parent / "data" / "optimizer_failure_sample.json"


@pytest.mark.paid
def test_optimizer_one_real_proposal_with_cost_recorded(capsys):
    sample = json.loads(SAMPLE.read_text())
    settings = ArgoSettings()
    agent = make_optimizer(settings, baseline_config=sample["baseline_config"])

    state = initial_state(
        sample["hypothesis"],
        sample["target_metric"],
        {"metrics": sample["baseline_metrics"]},
    )
    state["last_node"] = "judge"
    state["failure_explanations"] = sample["failure_explanations"]
    state["failure_sample"] = [e["question_id"] for e in sample["failure_explanations"]]

    update = agent(state)
    record = update["proposals"][0]
    cost = update["total_cost_spent"]
    with capsys.disabled():  # shown in the acceptance log even when the test passes
        print(f"\noptimizer proposal: {json.dumps(record)}")
        print(f"optimizer candidate: {json.dumps(update['candidate'])}")
        print(f"optimizer cost_usd: {cost:.6f}")

    assert 0 < cost < settings.cost_cap_usd
    assert update["iteration_count"] == 1
    assert record["status"] in ("accepted", "refused")
    assert record["parameter"] != "", "the reply was not read as a one-parameter proposal"
