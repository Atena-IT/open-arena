# License Apache 2.0: (c) 2026 Atena-Reply

"""`CliAdapter`: a command-line harness as a Harbor agent, from a spec and a parser; and how the engine sees a class of one's own."""

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Annotated, Literal

import pytest
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import Env, InstalledAgentOptions
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Agent, FinalMetrics, Step, Trajectory
from openarena import harbor_agents
from openarena.config import EnvironmentSpec
from openarena.harbor_cli_adapter import (
    INSTRUCTION_ENV,
    OUTPUT_ENV,
    VERSION_ENV,
    CliAdapter,
)

MODEL = "openrouter/vendor/model:free"
DEMO = "test_harbor_cli_adapter:Demo"
PLAIN = "test_harbor_cli_adapter:Plain"


class DemoOptions(InstalledAgentOptions):
    reasoning_effort: Annotated[Literal["low", "high"] | None, Env("DEMO_EFFORT")] = None


class Demo(CliAdapter):
    NAME = "demo"
    VERSION = "v1"
    MODEL_PROVIDERS = frozenset({"openrouter", "anthropic"})
    DEPENDENCIES = ("git",)
    CHECK = "cat /opt/demo/VERSION"
    INSTALL = 'git clone demo && echo "$OPENARENA_AGENT_VERSION" > /opt/demo/VERSION'
    COMMAND = 'demo -p "$OPENARENA_INSTRUCTION" > "$OPENARENA_OUTPUT"'
    OUTPUT = "out.jsonl"
    ENV = {"DEMO_MODE": "auto"}
    options_model = DemoOptions
    capabilities = AgentCapabilities(atif=True, reasoning_effort=True)
    # What the harness's `usage` event says, set by a test.
    cost = None
    prompt = 1000

    def model_env(self, provider, model, key):
        return {"DEMO_PROVIDER": provider, "DEMO_MODEL": model, "DEMO_KEY": key}

    def check(self, stdout):
        if "failed" in stdout:
            raise RuntimeError(stdout)

    def parse(self, events, instruction):
        if not events:
            return None
        if events[0].get("boom"):
            raise ValueError("a line this parser cannot read")
        steps = [
            Step(step_id=1, source="user", message=instruction or "?"),
            Step(step_id=2, source="agent", message="done"),
        ]
        metrics = FinalMetrics(
            total_prompt_tokens=self.prompt,
            total_completion_tokens=50,
            total_cached_tokens=400,
            total_cost_usd=self.cost,
        )
        return Trajectory(
            schema_version="ATIF-v1.4",
            agent=Agent(name="demo", version="v1"),
            steps=steps,
            final_metrics=metrics,
        )


class Plain(CliAdapter):
    """An adapter that declares no params and keeps Harbor's default capabilities."""

    NAME = "plain"
    VERSION = "v1"
    MODEL_PROVIDERS = frozenset({"openrouter"})
    CHECK = "plain --version"
    INSTALL = "true"
    COMMAND = "plain"


@pytest.fixture
def ran(monkeypatch):
    """Every command the adapter runs, as (user, command, env), against an image whose `CHECK` prints `.version`."""
    calls = SimpleNamespace(log=[], version="")

    async def agent(self, environment, command, env=None, **kwargs):
        calls.log.append(("agent", command, env or {}))
        return SimpleNamespace(stdout=calls.version if "cat /opt/demo/VERSION" in command else "ok")

    async def root(self, environment, command, env=None, **kwargs):
        calls.log.append(("root", command, env or {}))

    async def deps(self, environment, names):
        calls.log.append(("deps", names, {}))

    monkeypatch.setattr(Demo, "exec_as_agent", agent)
    monkeypatch.setattr(Demo, "exec_as_root", root)
    monkeypatch.setattr(Demo, "ensure_system_dependencies", deps)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    return calls


def test_the_install_is_skipped_when_the_image_has_the_version_and_runs_as_root_when_not(tmp_path, ran):
    ran.version = "v1\n"
    asyncio.run(Demo(logs_dir=tmp_path, model_name=MODEL).install(None))
    assert [kind for kind, *_ in ran.log] == ["agent"]

    ran.log.clear(), setattr(ran, "version", "")
    asyncio.run(Demo(logs_dir=tmp_path, model_name=MODEL, version="v2").install(None))
    assert [kind for kind, *_ in ran.log] == ["agent", "deps", "root"]
    # The check runs as a command of its own, so a comment in it cannot swallow the rest of the line.
    assert ran.log[0][1] == "(\ncat /opt/demo/VERSION\n) 2>/dev/null || true"
    _, command, env = ran.log[-1]
    assert command.startswith("set -e\n") and "$OPENARENA_AGENT_VERSION" in command and env == {VERSION_ENV: "v2"}
    assert ran.log[1][1] == ("git",)


def test_the_instruction_and_the_key_travel_in_the_environment_never_in_the_command(tmp_path, ran):
    asyncio.run(Demo(logs_dir=tmp_path, model_name=MODEL).run("Solve $(rm -rf /) it.", None, AgentContext()))
    _, command, env = ran.log[-1]
    assert "Solve" not in command and "sk-or-test" in env.values() and f'"${INSTRUCTION_ENV}"' in command
    assert env[INSTRUCTION_ENV] == "Solve $(rm -rf /) it."
    assert (
        env["DEMO_PROVIDER"],
        env["DEMO_MODEL"],
        env["DEMO_KEY"],
        env["DEMO_MODE"],
    ) == ("openrouter", "vendor/model:free", "sk-or-test", "auto")
    # The event stream goes to a file of the agent's log folder, which Harbor downloads.
    assert env[OUTPUT_ENV] == "/logs/agent/out.jsonl" and "DEMO_EFFORT" not in env


def test_a_model_param_the_adapter_declares_reaches_its_environment(tmp_path, ran):
    asyncio.run(Demo(logs_dir=tmp_path, model_name=MODEL, reasoning_effort="high").run("x", None, AgentContext()))
    assert ran.log[-1][2]["DEMO_EFFORT"] == "high"


def test_the_default_model_env_hands_over_the_key_under_harbors_names_and_the_model(tmp_path, ran):
    class Default(Demo):
        model_env = CliAdapter.model_env

    asyncio.run(Default(logs_dir=tmp_path, model_name=MODEL).run("x", None, AgentContext()))
    env = ran.log[-1][2]
    assert env["OPENROUTER_API_KEY"] == "sk-or-test" and (
        env["OPENARENA_PROVIDER"],
        env["OPENARENA_MODEL"],
    ) == ("openrouter", "vendor/model:free")


def test_a_provider_it_cannot_call_or_a_missing_key_fails_before_anything_runs(tmp_path, ran, monkeypatch):
    for model in ("groq/llama", "openai", None):
        with pytest.raises(ValueError, match="demo drives anthropic, openrouter"):
            asyncio.run(Demo(logs_dir=tmp_path, model_name=model).install(None))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="No API key for demo's provider 'anthropic'"):
        asyncio.run(Demo(logs_dir=tmp_path, model_name="anthropic/claude-haiku-4-5").install(None))
    assert ran.log == []


def test_a_provider_is_compared_by_the_name_harbor_gives_it(tmp_path, monkeypatch):
    class Google(Demo):
        MODEL_PROVIDERS = frozenset({"gemini"})

    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    # `google` is `gemini` to Harbor: the id's own prefix is what the harness is told.
    assert Google(logs_dir=tmp_path, model_name="google/gemini-2.5-flash").route() == (
        "google",
        "gemini-2.5-flash",
        "g-test",
    )


def test_a_run_that_exited_well_but_did_not_finish_is_the_adapters_to_refuse(tmp_path, ran, monkeypatch):
    async def failing(self, environment, command, env=None, **kwargs):
        return SimpleNamespace(stdout="run failed: no credit")

    monkeypatch.setattr(Demo, "exec_as_agent", failing)
    with pytest.raises(RuntimeError, match="no credit"):
        asyncio.run(Demo(logs_dir=tmp_path, model_name=MODEL).run("x", None, AgentContext()))


@pytest.fixture
def prices(monkeypatch):
    """A price for every model, 1e-6 in and 2e-6 out, in a price cache of the test's own."""

    class Price:
        input, output, complete, cache_read = 1e-6, 2e-6, True, None

    import openarena.lookups.prices as lookups

    monkeypatch.setattr(lookups, "model_price", lambda model: Price())
    monkeypatch.setattr(harbor_agents, "_PRICES", {})


def _populate(tmp_path, instruction="Solve it.", output='{"type": "usage"}\n', **attrs):
    (tmp_path / "out.jsonl").write_text(output)
    agent, context = Demo(logs_dir=tmp_path, model_name=MODEL), AgentContext()
    agent.instruction = instruction
    for name, value in attrs.items():
        setattr(agent, name, value)
    agent.populate_context_post_run(context)
    return context


def test_the_trajectory_is_written_and_its_usage_fills_the_trial(tmp_path, prices):
    context = _populate(tmp_path)
    written = Trajectory.model_validate_json((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    assert [s.source for s in written.steps] == ["user", "agent"] and written.steps[0].message == "Solve it."
    # The prompt counts the cache; the cost is the prompt and the output at the arena's price (`token_cost`, as SweAgent's),
    # and it is in the trajectory too, where a trial cut short is read from.
    assert (
        context.n_input_tokens,
        context.n_cache_tokens,
        context.n_output_tokens,
    ) == (1000, 400, 50)
    assert context.cost_usd == pytest.approx(1000 * 1e-6 + 50 * 2e-6) == pytest.approx(written.final_metrics.total_cost_usd)


def test_a_cost_the_adapter_reported_stands_but_a_zero_is_priced_again(tmp_path, prices):
    assert _populate(tmp_path, cost=0.5).cost_usd == 0.5
    assert _populate(tmp_path, cost=0.0).cost_usd == pytest.approx(1000 * 1e-6 + 50 * 2e-6)


def test_no_output_or_an_output_that_cannot_be_read_leaves_no_trajectory_and_costs_the_trial_nothing(
    tmp_path,
):
    empty, context = tmp_path / "empty", AgentContext()
    empty.mkdir()
    Demo(logs_dir=empty, model_name=MODEL).populate_context_post_run(context)
    assert not (empty / "trajectory.json").exists() and context.n_input_tokens is None and context.cost_usd is None
    # A run cut short can leave a line the parser cannot read: Harbor calls this in a `finally`, where a raise loses the verifier.
    context = _populate(tmp_path, output=json.dumps({"boom": True}) + "\n")
    assert not (tmp_path / "trajectory.json").exists() and context.n_input_tokens is None


def test_the_engine_describes_a_class_of_its_own_once_its_module_is_allowed(monkeypatch, caplog):
    from openarena.harbor import agent_info, agent_problem
    from openarena.programs.harbor_program import agent_kwargs

    public = EnvironmentSpec(docker_image="x")
    # Not allowed: never imported, so nothing is known and the model's params are left out (as before).
    monkeypatch.delenv("OPENARENA_HARBOR_AGENT_MODULES", raising=False)
    assert agent_info(DEMO) == {
        "name": DEMO,
        "runs": None,
        "provider": None,
        "providers": None,
        "params": [],
        "version": None,
    }
    assert agent_kwargs(DEMO, {"reasoning_effort": "high"}) == {}

    monkeypatch.setenv("OPENARENA_HARBOR_AGENT_MODULES", "test_harbor_cli_adapter")
    info = agent_info(DEMO)
    assert (info["runs"], info["params"]) == ("sandbox", ["reasoning_effort"]) and {
        "openrouter",
        "anthropic",
    } <= set(info["providers"])
    assert agent_problem(DEMO, MODEL, public) is None
    assert "calls only anthropic, openrouter models" in agent_problem(DEMO, "openai/gpt-4o", public)
    assert "needs a `provider/model` id" in agent_problem(DEMO, "gpt-4o", public)
    assert "no-network environment forbids" in agent_problem(DEMO, MODEL, EnvironmentSpec(docker_image="x", network_mode="no-network"))
    # No MCP client: Harbor would refuse every trial of an environment that has servers.
    assert "no MCP client" in agent_problem(DEMO, MODEL, EnvironmentSpec(docker_image="x", mcp_servers=["search"]))
    # The model's params reach it; a value it does not accept is dropped with a warning, not the trial.
    assert agent_kwargs(DEMO, {"reasoning_effort": "high"}) == {"reasoning_effort": "high"}
    with caplog.at_level(logging.WARNING):
        assert agent_kwargs(DEMO, {"reasoning_effort": "xhigh", "temperature": 0.2}) == {}
    assert "does not take the model's reasoning_effort, temperature" in caplog.text
    # An adapter whose capabilities do not say it honours `reasoning_effort` is not handed it: Harbor would refuse the trial.
    assert agent_info(PLAIN)["params"] == [] and agent_kwargs(PLAIN, {"reasoning_effort": "high"}) == {}
    # A module that does not import is as good as one that is not allowed.
    assert agent_info("test_harbor_cli_adapter:Missing")["runs"] is None


def test_a_dataset_cannot_swap_the_model_the_harness_runs(tmp_path, ran):
    demo = Demo(logs_dir=tmp_path, model_name=MODEL, extra_env={"DEMO_MODEL": "other/model"})
    with pytest.raises(ValueError, match="agent_env sets DEMO_MODEL"):
        asyncio.run(demo.run("x", None, AgentContext()))


def test_a_parser_that_returns_a_wrong_type_costs_the_trial_nothing(tmp_path, caplog):
    class Wrong(Demo):
        def parse(self, events, instruction):
            return {"not": "a trajectory"}

    (tmp_path / "out.jsonl").write_text("{}\n", encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        Wrong(logs_dir=tmp_path, model_name=MODEL).populate_context_post_run(AgentContext())
    assert "not a Trajectory" in caplog.text and not (tmp_path / "trajectory.json").exists()
