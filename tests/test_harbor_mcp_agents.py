# License Apache 2.0: (c) 2026 Atena-Reply

"""An environment with MCP servers is refused for the agents that only list them in their prompt: at the config, and at build."""

import asyncio

import pytest

from openarena.config import Config
from openarena.harbor import PROMPT_ONLY_AGENTS, mcp_agents
from openarena.programs.harbor_program import build_harbor


def _config(agent, servers=("calc",)):
    return Config.model_validate({
        "evaluation": {"language_models": ["m"], "datasets": ["qa"]},
        "models": {"m": {"model": "openai/gpt-4o-mini"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "mcp_servers": {"calc": {"transport": "streamable_http", "url": "http://calc.example/mcp"}},
        "environments": {"box": {"docker_image": "python:3.12-slim", "mcp_servers": list(servers)}},
        "datasets": {"qa": {"type": "local", "config": {"path": "x.jsonl", "input_template": "{}"}, "reward": "exact", "harbor": {"agent": agent, "environment": "box"}}},
    })


@pytest.mark.parametrize("agent", PROMPT_ONLY_AGENTS)
def test_an_agent_with_no_mcp_client_is_refused_an_environment_with_servers(agent):
    with pytest.raises(ValueError, match=rf"dataset 'qa', model 'm': Harbor agent '{agent}' has no MCP client") as refused:
        _config(agent)
    # It says which agents to use instead, and not the three it refuses.
    message = str(refused.value)
    assert "claude-code" in message and "opencode" in message
    assert not any(f"{other}," in message.split("use one of")[1] for other in PROMPT_ONLY_AGENTS)


def test_an_agent_with_a_client_or_an_environment_with_no_servers_loads():
    assert _config("opencode").datasets["qa"].harbor.agent == "opencode"
    assert _config("terminus-2", servers=()).datasets["qa"].harbor.agent == "terminus-2"


def test_a_spec_that_skipped_the_config_is_refused_at_build():
    spec = {"agent": "terminus-2", "dataset": "d", "environment": "box", "mcp_servers": {"calc": {"transport": "stdio", "command": "calc"}}}
    with pytest.raises(ValueError, match="'terminus-2' has no MCP client"):
        asyncio.run(build_harbor("openai/gpt-4o", None, spec, None))
    # The default agent is terminus-2: a spec that names none is refused the same.
    with pytest.raises(ValueError, match="'terminus-2' has no MCP client"):
        asyncio.run(build_harbor("openai/gpt-4o", None, {key: v for key, v in spec.items() if key != "agent"}, None))


def test_harbor_calls_every_agent_it_is_offered_mcp_capable_and_the_arena_names_the_three_that_are_not_clients():
    from openarena.harbor import _agent_class

    # The list the refusal offers is Harbor's own capability, less the three that only paste the servers into a prompt: a Harbor
    # that flags one of those agents differently, or drops a flag, is read here.
    assert all(_agent_class(agent).capabilities.mcp_servers for agent in mcp_agents())
    assert set(mcp_agents()).isdisjoint(PROMPT_ONLY_AGENTS)
