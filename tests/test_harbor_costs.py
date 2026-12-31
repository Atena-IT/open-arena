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
    assert task.language_model.inference_cumulated_cost == task.language_model.cumulated_cost == pytest.approx(cost or 0.0)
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


def test_a_cut_trial_with_nothing_on_disk_is_unknown_and_an_unpriced_call_is_never_left_out(tmp_path):
    began = tmp_path / "t"
    began.mkdir()
    (began / "config.json").write_text("{}")
    assert harbor_program.cut_usage(began, MODEL) == {"cost_usd": None, "usage_source": "agent"}
    (began / "agent").mkdir()
    final = {"total_prompt_tokens": 1000, "total_completion_tokens": 100, "total_cached_tokens": 900}
    (began / "agent" / "trajectory.json").write_text(json.dumps({**_trajectory(), "final_metrics": final}))
    assert harbor_program.cut_usage(began, MODEL)["cost_usd"] == pytest.approx(100e-6 + 900e-7 + 200e-6)
    (began / harbor_program.CALLS).write_text(
        json.dumps({"prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001}) + "\n"
        + json.dumps({"prompt_tokens": 900, "completion_tokens": 90, "cost_usd": None}) + "\n"
    )
    # The call with no cost is its tokens at the arena's price, beside what the other one cost.
    assert harbor_program.cut_usage(began, MODEL)["cost_usd"] == pytest.approx(0.001 + 900e-6 + 180e-6)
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
        ({}, {"class": "cost", "objective": True, "direction": "min"}, None),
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
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=events.append, verbose=1))  # its progress bar shows no cost either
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
# What a task's own rewards spend (ABC-237): a judge's or an embedding model's calls, faked at litellm so the models count them.


@pytest.fixture
def defaults(monkeypatch):
    """The run's default models start unset, are not saved to the framework's config, and are gone after the test."""
    from synalinks.src.backend import config

    monkeypatch.setattr(config, "_persist_config", lambda: None)
    for name in ("LANGUAGE", "EMBEDDING"):
        monkeypatch.setattr(config, f"_DEFAULT_{name}_MODEL", None)
        monkeypatch.setattr(config, f"_DEFAULT_{name}_MODEL_IDENTIFIER", None)


def _billed(monkeypatch, cost=0.001):
    """Each judge or embedding call answered and billed `cost` (None: the provider said no price); the models called."""
    import litellm

    calls = []

    async def acompletion(**kwargs):
        calls.append(kwargs["model"])
        response = litellm.ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"critique": "fine", "reward": 1.0}',
                    }
                }
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        )
        response._hidden_params["response_cost"] = cost
        return response

    async def aembedding(**kwargs):
        calls.append(kwargs["model"])
        response = litellm.EmbeddingResponse(
            data=[
                {"embedding": [1.0, 0.0], "index": i, "object": "embedding"}
                for i in range(len(kwargs["input"]))
            ],
            usage={"prompt_tokens": 7, "total_tokens": 7},
        )
        response._hidden_params["response_cost"] = cost
        return response

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    monkeypatch.setattr(litellm, "aembedding", aembedding)
    return calls


def _judged_sweep(monkeypatch, tmp_path, rewards, metrics, judge=None, **evaluation):
    """A sweep of three tasks at once, each scored by `rewards`, its agent billed 0.5: the result's rows and the live events."""
    from openarena.evaluate import run_sweep

    _agents(
        monkeypatch,
        lambda task: AgentContext(n_input_tokens=100, n_output_tokens=10, cost_usd=0.5),
    )
    tasks = _tasks(tmp_path, ["t0", "t1", "t2"])
    for task in tasks.iterdir():
        (task / "tests").mkdir()
        (task / "tests" / "rewards.yaml").write_text(
            yaml.safe_dump({"rewards": rewards})
        )
        (task / "tests" / "expected.txt").write_text("done")
    path = _harbor_config(tmp_path, tasks, models=("gpt-4o",), batch_size=3)
    raw = yaml.safe_load(path.read_text())
    raw["models"]["judge"] = {"model": "openai/judge", **(judge or {})}
    raw["models"]["unpriced"] = {"model": "openai/unpriced"}
    raw["models"]["embed"] = {
        "model": "openai/text-embedding-3-small",
        "type": "embedding",
    }
    raw["datasets"]["hello-tasks"]["metrics"] = metrics
    raw["evaluation"].update(evaluation)
    path.write_text(yaml.safe_dump(raw))
    events = []
    result = asyncio.run(
        run_sweep(str(path), state_dir=tmp_path / "state", on_event=events.append)
    )
    rows = {r["metric"]: r["value"] for r in result["rows"]}
    return rows, [e["usage"] for e in events if e["event"] == "trial"][-1]


@pytest.mark.parametrize(
    ("config", "evaluation"),
    [
        # One judge that two tasks share, named; and the run's default model, which is one object for the whole process.
        ({"language_model": "judge"}, {}),
        ({}, {"default_language_model": "judge"}),
    ],
)
def test_a_tasks_judge_is_counted_once_a_row_live_and_at_the_end(
    monkeypatch, tmp_path, defaults, config, evaluation
):
    calls = _billed(monkeypatch)
    rewards = {"judge": {"type": "lm_as_judge", "config": config}}
    rows, live = _judged_sweep(
        monkeypatch,
        tmp_path,
        rewards,
        ["cost", "reward_cost", "reward_embedding_cost"],
        **evaluation,
    )
    assert calls == ["openai/judge"] * 3
    assert rows["reward_cost"] == live["reward_cost"] == pytest.approx(0.003)
    assert (
        rows["cost"] == live["cost"] == pytest.approx(1.5)
    )  # the agent's own figure does not move
    assert not rows["reward_embedding_cost"] and "reward_embedding_cost" not in live


@pytest.mark.parametrize("evaluation", [{}, {"default_embedding_model": "embed"}])
def test_a_tasks_similarity_reward_is_embedding_spend(
    monkeypatch, tmp_path, defaults, evaluation
):
    calls = _billed(monkeypatch)
    config = {} if evaluation else {"embedding_model": "embed"}
    rewards = {"similar": {"type": "cosine_similarity", "config": config}}
    rows, live = _judged_sweep(
        monkeypatch,
        tmp_path,
        rewards,
        ["reward_cost", "reward_embedding_cost"],
        **evaluation,
    )
    assert len(calls) >= 3 and set(calls) == {"openai/text-embedding-3-small"}
    assert (
        rows["reward_embedding_cost"]
        == live["reward_embedding_cost"]
        == pytest.approx(0.001 * len(calls))
    )
    assert not rows["reward_cost"] and "reward_cost" not in live


@pytest.mark.parametrize(
    ("judge", "per_call"), [("gpt-4o", 100e-6 + 20e-6), ("unpriced", None)]
)
def test_a_judge_call_billed_nothing_is_priced_by_the_arena_else_unknown(
    monkeypatch, tmp_path, defaults, judge, per_call
):
    _billed(monkeypatch, cost=None)
    rewards = {"judge": {"type": "lm_as_judge", "config": {"language_model": judge}}}
    rows, live = _judged_sweep(
        monkeypatch,
        tmp_path,
        rewards,
        ["cost", "reward_cost"],
    )
    assert rows["cost"] == pytest.approx(1.5)
    if per_call is None:
        assert rows["reward_cost"] is None and "reward_cost" not in live
    else:
        assert rows["reward_cost"] == live["reward_cost"] == pytest.approx(3 * per_call)


def test_a_judge_with_params_is_counted_once_a_row_too(monkeypatch, tmp_path, defaults):
    """An entry with params reaches the reward as a mapping it builds the model from, not as a bare id."""
    calls = _billed(monkeypatch)
    rewards = {"judge": {"type": "lm_as_judge", "config": {"language_model": "judge"}}}
    rows, _ = _judged_sweep(
        monkeypatch, tmp_path, rewards, ["reward_cost"], judge={"params": {"temperature": 0}}
    )
    assert len(calls) == 3
    assert rows["reward_cost"] == pytest.approx(0.003)


def _judged_task(tmp_path, **rewards):
    """A `HarborTask` whose task `a` is scored by `rewards`."""
    spec = {
        "agent": "terminus-2",
        "dataset": "d",
        "tasks": True,
        "task_rewards": {"a": {"rewards": rewards, "expected": None}},
    }
    return harbor_program.HarborTask(
        model=MODEL, spec=spec, work_dir=str(tmp_path / "work")
    )


def test_the_copy_of_a_default_judge_keeps_its_key(defaults):
    """`get_config` leaves secrets out, and a judge called without its key scores nothing."""
    import synalinks

    synalinks.set_default_language_model(
        synalinks.LanguageModel(model="openai/judge", api_key="not-a-key")
    )
    own = harbor_program._own_models({"name": "lm_as_judge"})["language_model"]
    assert own is not synalinks.default_language_model()
    assert own.default_kwargs == {"api_key": "not-a-key"}


def test_a_cache_hit_does_not_hide_a_judge_call_with_no_price():
    """A hit returns before anything is counted, so the tokens are a real call's: with no price, its cost is unknown."""
    import synalinks

    model = synalinks.LanguageModel(model="openai/unpriced")
    model.cumulated_prompt_tokens, model.cumulated_completion_tokens = 100, 10
    model.cumulated_tokens, model.cumulated_cache_hits = 110, 1
    spent = harbor_program._judge_usage([SimpleNamespace(language_model=model)])
    assert spent["llm"]["cost"] is None


JUDGE = {"name": "lm_as_judge", "language_model": "openai/judge"}


def _lines(tmp_path):
    return [
        json.loads(line)
        for line in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]


def test_a_resumed_row_books_its_judge_spend_and_calls_no_judge(monkeypatch, tmp_path):
    calls = _billed(monkeypatch)
    _agents(
        monkeypatch,
        lambda task: AgentContext(n_input_tokens=100, n_output_tokens=10, cost_usd=0.5),
    )
    _tasks(tmp_path, ["a"])
    asyncio.run(_judged_task(tmp_path, judge=JUDGE).call(_row(tmp_path, "a")))
    assert _lines(tmp_path)[-1]["reward_usage"]["llm"]["cost"] == pytest.approx(0.001)

    resumed = _judged_task(tmp_path, judge=JUDGE)
    output = asyncio.run(resumed.call(_row(tmp_path, "a")))
    assert output.get_json()["rewards"]["judge"] == 1.0 and calls == ["openai/judge"]
    assert resumed.language_model.reward_cumulated_cost == pytest.approx(0.001)
    assert not getattr(resumed.language_model, "reward_unpriced", 0)


@pytest.mark.parametrize(
    ("line", "unknown"),
    [
        (
            {"task": "a", "rewards": {"judge": 1.0}},
            1,
        ),  # written before lines kept what the judge spent
        (
            {"task": "a", "rewards": {"judge": 1.0}, "reward_usage": {}},
            0,
        ),  # the judge was not called
        (
            {"task": "b", "rewards": {"reward": 1.0}},
            0,
        ),  # a task with no rewards of the arena's
        ({"task": "a"}, 0),  # never scored
    ],
)
def test_a_judged_line_that_does_not_say_what_the_judge_spent_is_unknown(
    tmp_path, line, unknown
):
    task = _judged_task(tmp_path, judge=JUDGE)
    task._book_line(line)
    assert getattr(task.language_model, "reward_unpriced", 0) == unknown


def test_a_scoring_stopped_after_one_judge_keeps_what_that_judge_spent(
    monkeypatch, tmp_path
):
    import synalinks

    async def stopped(self, y_true, y_pred):
        raise asyncio.CancelledError

    _billed(monkeypatch)
    monkeypatch.setattr(synalinks.rewards.ExactMatch, "__call__", stopped)
    _agents(
        monkeypatch,
        lambda task: AgentContext(n_input_tokens=100, n_output_tokens=10, cost_usd=0.5),
    )
    _tasks(tmp_path, ["a"])
    task = _judged_task(tmp_path, judge=JUDGE, then={"name": "exact_match"})
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(task.call(_row(tmp_path, "a")))
    assert _lines(tmp_path)[-1]["cut"] and _lines(tmp_path)[-1]["reward_usage"]["llm"][
        "cost"
    ] == pytest.approx(0.001)
    assert task.language_model.reward_cumulated_cost == pytest.approx(0.001)


@pytest.mark.parametrize(("provider", "usd"), [("e2b", None), ("docker", 0.0)])
def test_a_sandbox_that_never_started_is_unpriced_not_billed(tmp_path, provider, usd):
    """The traceback is Harbor's own: the test fails if Harbor renames the step that starts the sandbox."""
    import traceback
    from datetime import datetime, timedelta, timezone

    from harbor.models.trial.config import EnvironmentConfig
    from harbor.trial.trial import Trial

    async def refused(force_build):
        raise RuntimeError("template build failed")

    stub = SimpleNamespace(
        agent_environment=SimpleNamespace(start=refused),
        _environment_build_timeout_sec=60,
        config=SimpleNamespace(environment=SimpleNamespace(force_build=False)),
    )
    try:
        asyncio.run(Trial._start_agent_environment(stub))
    except RuntimeError:
        said = traceback.format_exc()
    began = datetime(2026, 12, 29, tzinfo=timezone.utc)
    result = SimpleNamespace(
        config=SimpleNamespace(environment=EnvironmentConfig(type=provider)),
        environment_setup=SimpleNamespace(started_at=began),
        finished_at=began + timedelta(seconds=30),
        exception_info=SimpleNamespace(exception_traceback=said),
    )
    sandbox = harbor_program.trial_sandbox(result, tmp_path)
    assert sandbox["usd"] == usd and sandbox.get("unpriced", False) == (usd is None)
    # A sandbox that started and failed later is billed as any.
    result.exception_info = SimpleNamespace(
        exception_traceback="Traceback ...: the agent crashed"
    )
    assert harbor_program.trial_sandbox(result, tmp_path)["usd"] is not None
