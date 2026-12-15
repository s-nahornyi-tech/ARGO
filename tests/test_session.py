"""Session ids and LangSmith tracing of a session (issue #10).

No test here sends anything: tracing is checked against a mock LangSmith client.
"""

import importlib.util
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import langsmith
import pytest

from argo import cli
from argo.agents import stub_team
from argo.graph import build_graph, recursion_limit
from argo.session import run_session, session_config, session_id, tracing_enabled
from argo.settings import ArgoSettings
from argo.state import initial_state

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_pr.py"
_spec = importlib.util.spec_from_file_location("check_pr", SCRIPT)
check_pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_pr)

TARGET = "multi_article_gold_found"
NOW = datetime(2026, 12, 19, 10, 15, 0, tzinfo=UTC)
TRACING_VARS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2")


@pytest.fixture
def no_tracing_env(monkeypatch):
    for name in TRACING_VARS:
        monkeypatch.delenv(name, raising=False)
    # langsmith caches what it reads from the environment; each test sets its own
    langsmith.utils.get_env_var.cache_clear()
    langsmith.utils.get_tracer_project.cache_clear()
    yield
    langsmith.utils.get_env_var.cache_clear()
    langsmith.utils.get_tracer_project.cache_clear()


# --- the session id -------------------------------------------------------------------------


def test_session_id_has_the_run_id_form():
    sid = session_id("multi-article", now=NOW)
    assert sid == "20261219T101500Z-multi-article"
    assert check_pr.is_run_id(sid)


def test_session_id_turns_any_name_into_a_short_name():
    sid = session_id("  Multi_Article gold found!! ", now=NOW)
    assert sid == "20261219T101500Z-multi-article-gold-found"
    assert check_pr.is_run_id(sid)


def test_session_id_name_is_cut_to_40_characters():
    sid = session_id("a" * 30 + " " + "b" * 30, now=NOW)
    name = sid.split("-", 1)[1]
    assert len(name) <= 40
    assert not name.endswith("-")
    assert check_pr.is_run_id(sid)


def test_session_id_without_usable_name_is_session():
    assert session_id("!!!", now=NOW) == "20261219T101500Z-session"


def test_session_id_converts_time_to_utc():
    kyiv = timezone(timedelta(hours=2))
    assert session_id("x", now=datetime(2026, 12, 19, 12, 15, tzinfo=kyiv)).startswith(
        "20261219T101500Z-"
    )


def test_session_id_rejects_naive_time():
    with pytest.raises(ValueError):
        session_id("x", now=datetime(2026, 12, 19, 10, 15))


def test_session_id_defaults_to_now_in_utc():
    before = datetime.now(UTC).replace(microsecond=0)
    sid = session_id("x")
    after = datetime.now(UTC)
    started = datetime.strptime(sid.split("-", 1)[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    assert before <= started <= after


# --- the graph config -----------------------------------------------------------------------


def test_session_config_passes_the_id_to_the_graph():
    settings = ArgoSettings()
    sid = "20261219T101500Z-multi-article"
    config = session_config(sid, TARGET, settings)
    assert config["run_name"] == sid
    assert config["metadata"]["session_id"] == sid
    assert f"target:{TARGET}" in config["tags"]
    assert config["recursion_limit"] == recursion_limit(settings)


def test_run_session_hands_the_config_to_the_graph(baseline, no_tracing_env):
    graph = MagicMock()
    graph.invoke.return_value = {"decision": "rejected"}
    sid = "20261219T101500Z-multi-article"
    state = initial_state("Improve multi-article recall", TARGET, baseline)
    run_session(graph, state, sid, ArgoSettings())
    config = graph.invoke.call_args.kwargs["config"]
    assert config["run_name"] == sid
    assert config["metadata"]["session_id"] == sid


# --- tracing --------------------------------------------------------------------------------


def _session(baseline, client, scripted=()):
    settings = ArgoSettings()
    sid = "20261219T101500Z-multi-article"
    graph = build_graph(stub_team(scripted), settings)
    state = initial_state("Improve multi-article recall", TARGET, baseline)
    final = run_session(graph, state, sid, settings, client=client)
    return sid, final


def test_tracing_is_off_when_the_variable_is_unset(no_tracing_env):
    assert tracing_enabled() is False


@pytest.mark.parametrize("value", ["true", "True", "TRUE"])
def test_tracing_is_on_when_the_variable_is_true(monkeypatch, no_tracing_env, value):
    monkeypatch.setenv("LANGSMITH_TRACING", value)
    assert tracing_enabled() is True


def test_no_trace_is_sent_when_tracing_is_unset(baseline, no_tracing_env):
    client = MagicMock(spec=langsmith.Client)
    _, final = _session(baseline, client)
    assert final["decision"] == "rejected"
    assert client.method_calls == []


def _created(client):
    return [c.kwargs for c in client.create_run.call_args_list]


def _updated(client):
    return [c.kwargs for c in client.update_run.call_args_list]


def test_trace_is_named_by_the_session_id_and_tagged(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    better = {**baseline["metrics"], TARGET: 0.47}
    sid, final = _session(baseline, client, [better])
    assert final["decision"] == "adopted"

    roots = [r for r in _created(client) if not r.get("parent_run_id")]
    assert [r["name"] for r in roots] == [sid]
    root_id = roots[0]["id"]
    assert f"target:{TARGET}" in roots[0]["tags"]
    assert roots[0]["extra"]["metadata"]["session_id"] == sid

    root_end = [u for u in _updated(client) if u["run_id"] == root_id]
    assert root_end, "the root run is never closed"
    assert "verdict:adopted" in root_end[-1]["tags"]
    assert root_end[-1]["outputs"]["decision"] == "adopted"


def test_trace_tags_a_rejected_session(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    sid, final = _session(baseline, client)
    root_id = next(r["id"] for r in _created(client) if r["name"] == sid)
    root_end = [u for u in _updated(client) if u["run_id"] == root_id][-1]
    assert "verdict:rejected" in root_end["tags"]
    assert root_end["outputs"]["stop_reason"] == final["stop_reason"]


def test_trace_shows_supervisor_decisions_and_each_agent_step(
    baseline, monkeypatch, no_tracing_env
):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    _session(baseline, client)
    created = _created(client)
    trace_ids = {r["trace_id"] for r in created}
    assert len(trace_ids) == 1, "every step belongs to the session's one trace"
    names = [r["name"] for r in created]
    for node in ("supervisor", "runner", "judge", "optimizer"):
        assert node in names
    supervisor_ids = {r["id"] for r in created if r["name"] == "supervisor"}
    supervisor_outputs = [u["outputs"] for u in _updated(client) if u["run_id"] in supervisor_ids]
    assert any("next_node" in (o or {}) for o in supervisor_outputs)


# --- the command line -----------------------------------------------------------------------


def test_cli_prints_the_session_id(capsys, no_tracing_env, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    cli.main(["Improve multi-article recall", "--name", "multi-article"])
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("session "))
    assert check_pr.is_run_id(line.split()[1])
    assert line.split()[1].endswith("-multi-article")


def test_cli_stub_team_needs_wixqa_records(tmp_path, capsys, no_tracing_env):
    with pytest.raises(SystemExit):
        cli.main(["Improve multi-article recall", "--wixqa-root", str(tmp_path)])
    assert f"no WixQA-RAG records at {tmp_path}" in capsys.readouterr().err


def test_trace_tags_a_session_that_fails(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    graph = MagicMock()
    graph.invoke.side_effect = RuntimeError("boom")
    sid = "20261219T101500Z-multi-article"
    state = initial_state("Improve multi-article recall", TARGET, baseline)
    with pytest.raises(RuntimeError):
        run_session(graph, state, sid, ArgoSettings(), client=client)
    root_id = next(r["id"] for r in _created(client) if r["name"] == sid)
    root_end = [u for u in _updated(client) if u["run_id"] == root_id][-1]
    assert "verdict:error" in root_end["tags"]


def test_cli_replay_session_goes_through_run_session(tmp_path, monkeypatch, no_tracing_env):
    (tmp_path / "evals").mkdir()
    seen = {}

    def fake_run_session(graph, state, sid, settings, client=None):
        seen["sid"] = sid
        return {"messages": [], "total_cost_spent": 0.0, "iteration_count": 0, "decision": ""}

    monkeypatch.setattr(cli, "run_session", fake_run_session)
    cli.main(["goal", "--wixqa-root", str(tmp_path), "--replay", "some-run", "--name", "replay"])
    assert check_pr.is_run_id(seen["sid"])
    assert seen["sid"].endswith("-replay")


def test_trace_is_flushed_before_the_session_returns(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    _session(baseline, client)
    assert client.method_calls[-1][0] == "flush"


def test_trace_goes_to_the_agent_named_in_the_environment(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    monkeypatch.setenv("LANGSMITH_AGENT_ID", "my-github-agent")
    monkeypatch.setenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
    client = MagicMock(spec=langsmith.Client)
    _session(baseline, client)
    for run in _created(client):
        assert run["address"]["id"] == "my-github-agent"
        assert run["address"]["environment"] == "LOCAL"


def _env_example() -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / ".env.example"
    pairs = [ln.split("=", 1) for ln in path.read_text().splitlines() if "=" in ln]
    return {k.strip(): v.strip() for k, v in pairs if not k.lstrip().startswith("#")}


def test_env_example_addresses_the_eu_agent_and_holds_no_key():
    env = _env_example()
    assert env["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"
    assert env["LANGSMITH_AGENT_ID"] == "my-github-agent"
    assert env["LANGSMITH_AGENT_ENVIRONMENT"] == "local"
    # an agent address and a project in one environment is an error in the SDK
    assert "LANGSMITH_PROJECT" not in env and "LANGCHAIN_PROJECT" not in env
    assert env["LANGSMITH_API_KEY"] == ""


def test_trace_of_a_failed_session_is_flushed(baseline, monkeypatch, no_tracing_env):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    client = MagicMock(spec=langsmith.Client)
    graph = MagicMock()
    graph.invoke.side_effect = RuntimeError("boom")
    state = initial_state("Improve multi-article recall", TARGET, baseline)
    with pytest.raises(RuntimeError):
        run_session(graph, state, "20261219T101500Z-x", ArgoSettings(), client=client)
    assert client.method_calls[-1][0] == "flush"
