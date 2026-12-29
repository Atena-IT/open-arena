# License Apache 2.0: (c) 2026 Atena-Reply

"""What a Harbor trial cost when its agent did not say (ABC-421), and what an ACP agent counted (ABC-257). Faked trials."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest
import yaml
from harbor.models.agent.context import AgentContext

from openarena import harbor_agents
from openarena.harbor_versions import version_line
from openarena.lookups import prices
from openarena.programs import harbor_program
from test_harbor_window import _harbor_config, _row, _tasks, _trajectory

MODEL = "openai/gpt-4o"


@pytest.fixture(autouse=True)
def price(monkeypatch):
    """`MODEL` at 1e-6 in, 2e-6 out and 1e-7 a cached read, one model with no cache rate, a local one free, any other unpriced."""
    table = {
        MODEL: prices.Price(1e-6, 2e-6, "litellm", 1e-7),
        "openai/no-cache-rate": prices.Price(1e-6, 2e-6, "litellm"),
        "ollama/qwen3": prices.Price(0.0, 0.0, "local"),
    }
    monkeypatch.setattr(prices, "model_price", table.get)
    monkeypatch.setattr(harbor_agents, "_PRICES", {})


def _agents(monkeypatch, context_of):
    """Every trial faked: its agent reports `context_of(task)`."""
    from harbor.trial.trial import Trial

    async def create(config):
        class Ran:
            async def run(self):
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}), agent_result=context_of(config.trial_name.split("__")[0]))

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "docker")


def _task(tmp_path, model=MODEL):
    return harbor_program.HarborTask(model=model, spec={"agent": "terminus-2", "dataset": "d", "tasks": True}, work_dir=str(tmp_path / "work"))


def test_a_cost_with_no_call_counted_has_no_cost_per_call(tmp_path):
    task = _task(tmp_path)
    metric = harbor_program.COST_METRICS["avg_cost_per_call"]()
    metric.bind_program(task)
    task._book_line({"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.5})  # no trajectory, so no calls
    assert metric.result() is None


def _trial(monkeypatch, tmp_path, context, model=MODEL):
    """One faked trial whose agent reports `context`: its task, and its line in `trials.jsonl`."""
    _agents(monkeypatch, lambda task: context)
    _tasks(tmp_path, ["a"])
    task = _task(tmp_path, model)
    asyncio.run(task.call(_row(tmp_path, "a")))
    return task, json.loads((tmp_path / "work" / harbor_program.TRIALS_LOG).read_text().splitlines()[-1])


def test_token_cost_prices_cached_reads_at_their_rate():
    cost = harbor_agents.token_cost
    assert cost(MODEL, 1000, 100) == pytest.approx(1000e-6 + 200e-6)  # no cached count: the whole input, as before
    assert cost(MODEL, 1000, 100, 900) == pytest.approx(100e-6 + 900e-7 + 200e-6)
    assert cost(MODEL, 8, 100, 900) == pytest.approx(8e-6 + 900e-7 + 200e-6)  # an input that leaves its cache out
    assert cost("openai/no-cache-rate", 1000, 100, 900) is None
    assert cost("openai/no-cache-rate", 1000, 100, 0) == pytest.approx(1200e-6)
    assert cost("ollama/qwen3", 1000, 100, 900) == 0.0


@pytest.mark.parametrize(
    ("model", "said", "cost"),
    [
        # Not said: fresh input at the input rate, cached at the cache rate.
        (MODEL, {"n_input_tokens": 20_000, "n_cache_tokens": 18_000, "n_output_tokens": 300}, 2000e-6 + 18_000e-7 + 600e-6),
        # A $0 with tokens is not said either.
        (MODEL, {"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.0}, 120e-6),
        # What the agent says above 0 stands.
        (MODEL, {"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.5}, 0.5),
        # Cached reads and no cache rate, no price, nothing counted by an agent that ran: unknown.
        ("openai/no-cache-rate", {"n_input_tokens": 100, "n_cache_tokens": 90, "n_output_tokens": 10}, None),
        ("openai/unpriced", {"n_input_tokens": 100, "n_output_tokens": 10}, None),
        (MODEL, {}, None),
        (MODEL, {"n_input_tokens": 0, "n_output_tokens": 0}, None),
        # A model with no bill costs 0, said or not.
        ("ollama/qwen3", {}, 0.0),
    ],
)
def test_a_trial_costs_what_its_agent_says_else_its_tokens_else_unknown(monkeypatch, tmp_path, model, said, cost):
    task, line = _trial(monkeypatch, tmp_path, AgentContext(**said), model)
    assert line["cost_usd"] == (None if cost is None else pytest.approx(cost))
    assert getattr(task.language_model, "unpriced", 0) == (cost is None)
    assert task.language_model.inference_cumulated_cost == pytest.approx(cost or 0.0)
    assert line.get("cached_tokens") == said.get("n_cache_tokens")
    assert getattr(task.language_model, "inference_cumulated_cached_tokens", 0) == said.get("n_cache_tokens", 0)


def test_an_agent_that_never_ran_spent_nothing(monkeypatch, tmp_path):
    task, line = _trial(monkeypatch, tmp_path, None)
    assert "cost_usd" not in line and not getattr(task.language_model, "unpriced", 0)


@pytest.mark.parametrize(
    ("model", "line", "unknown"),
    [
        (MODEL, {"input_tokens": 100, "output_tokens": 10}, True),  # written before: a cost it lacked was dropped
        (MODEL, {"input_tokens": 8, "output_tokens": 120, "cost_usd": 0.0}, True),  # an old ACP line
        (MODEL, {"cost_usd": None}, True),
        (MODEL, {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.5}, False),
        (MODEL, {}, False),  # its agent never ran
        ("ollama/qwen3", {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0}, False),
    ],
)
def test_a_resumed_line_with_no_cost_is_unknown_never_0(tmp_path, model, line, unknown):
    task = _task(tmp_path, model)
    task._book_line(line)
    assert getattr(task.language_model, "unpriced", 0) == unknown
    assert task.language_model.inference_cumulated_cost == pytest.approx(line.get("cost_usd") or 0.0)


def test_a_cut_trial_with_nothing_on_disk_is_unknown_and_a_partly_priced_log_is_not_summed(tmp_path):
    began = tmp_path / "t"
    began.mkdir()
    (began / "config.json").write_text("{}")
    assert harbor_program.cut_usage(began, MODEL) == {"cost_usd": None}
    (began / "agent").mkdir()
    final = {"total_prompt_tokens": 1000, "total_completion_tokens": 100, "total_cached_tokens": 900}
    (began / "agent" / "trajectory.json").write_text(json.dumps({**_trajectory(), "final_metrics": final}))
    assert harbor_program.cut_usage(began, MODEL)["cost_usd"] == pytest.approx(100e-6 + 900e-7 + 200e-6)
    (began / harbor_program.CALLS).write_text(
        json.dumps({"prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001}) + "\n"
        + json.dumps({"prompt_tokens": 900, "completion_tokens": 90, "cost_usd": None}) + "\n"
    )
    assert harbor_program.cut_usage(began, MODEL)["cost_usd"] == pytest.approx(1000e-6 + 200e-6)
    assert harbor_program.cut_usage(began, "openai/unpriced")["cost_usd"] is None

    # The trajectory's steps, one priced and one not: the priced one's cost is not the trial's.
    (began / harbor_program.CALLS).unlink()
    steps = [{"source": "agent", "metrics": m} for m in ({"prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001}, {"prompt_tokens": 900, "completion_tokens": 90})]
    (began / "agent" / "trajectory.json").write_text(json.dumps({**_trajectory(), "final_metrics": None, "steps": [*steps, {"source": "agent"}]}))
    assert harbor_program.cut_usage(began, MODEL)["cost_usd"] == pytest.approx(1000e-6 + 200e-6)


@pytest.mark.parametrize(
    ("second", "metric", "value"),
    [
        ({"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.25}, "cost", 0.75),
        ({}, "cost", None),
        ({}, {"class": "avg_cost_per_call", "alias": "per_call"}, None),
        # An objective is added up with the others and cannot be empty: it keeps the known sum.
        ({}, {"class": "cost", "objective": True, "direction": "min"}, 0.5),
    ],
)
def test_a_cell_with_a_trial_of_unknown_cost_has_no_cost(monkeypatch, tmp_path, second, metric, value):
    from openarena.evaluate import run_sweep

    said = {"t0": {"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.5}, "t1": second}
    _agents(monkeypatch, lambda task: AgentContext(**said[task]))
    path = _harbor_config(tmp_path, _tasks(tmp_path, ["t0", "t1"]), models=("gpt-4o",), batch_size=1)
    raw = yaml.safe_load(path.read_text())
    raw["datasets"]["hello-tasks"]["metrics"] = [metric]
    path.write_text(yaml.safe_dump(raw))
    events = []
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=events.append))
    rows = {r["metric"]: r for r in result["rows"]}
    name = metric if isinstance(metric, str) else metric.get("alias", metric["class"])
    assert rows[name]["value"] == (None if value is None else pytest.approx(value))
    assert (rows["reward"]["value"], rows["reward"]["status"]) == (1.0, "COMPLETED")
    # A live event keeps no partial figure either: the platform keeps the last one for a cell that fails or stops.
    last = [e for e in events if e["event"] == "trial"][-1]["usage"]
    assert last.get("cost") == (pytest.approx(0.75) if second else None)


@pytest.mark.parametrize(
    ("usage", "counted"),
    [
        # OpenCode: input without its cache, output without its thinking.
        ({"inputTokens": 8, "outputTokens": 120, "thoughtTokens": 30, "cachedReadTokens": 20_000, "cachedWriteTokens": 500, "totalTokens": 20_658}, (20_508, 20_000, 150)),
        # Output with its thinking, input without its cache.
        ({"inputTokens": 8, "outputTokens": 150, "thoughtTokens": 30, "cachedReadTokens": 20_000, "totalTokens": 20_158}, (20_008, 20_000, 150)),
        # The cache inside the input, or no total to tell by: as said.
        ({"inputTokens": 20_008, "outputTokens": 150, "cachedReadTokens": 20_000, "totalTokens": 20_158}, (20_008, 20_000, 150)),
        ({"inputTokens": 8, "outputTokens": 120, "cachedReadTokens": 20_000}, (8, 20_000, 120)),
    ],
)
def test_an_acp_trial_counts_its_cache_and_says_its_version(tmp_path, usage, counted):
    summary = {"agent_info": {"name": "OpenCode", "version": "2.4.3"}, "prompt_response": {"usage": usage}}
    (tmp_path / "acp-summary.json").write_text(json.dumps(summary))
    context = AgentContext()
    harbor_agents.Acp(logs_dir=tmp_path, model_name=MODEL, registry_spec="opencode").populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_cache_tokens, context.n_output_tokens) == counted
    assert version_line(None, None, tmp_path)["detected"] == "2.4.3"
