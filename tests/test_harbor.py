# License Apache 2.0: (c) 2026 Atena-Reply

import json
import os
import posixpath
import shutil
import subprocess
import time
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import openarena
import pytest
import yaml
from openarena.config import ClockSpec, EnvironmentSpec
from openarena.config.entries import AGENT_VERSIONS
from openarena.config.check import check_file
from openarena.config.errors import Invalid
from openarena.harbor import (
    CLOCK_FILE,
    PROBE_NOTES,
    arm_task,
    armed_healthcheck_command,
    clock_arm_command,
    clock_jump_command,
    probe_facts,
    probe_notes,
    task_clock,
    task_files,
    virtual_now,
)
from openarena.programs.harbor_program import agent_kwargs, copy_task
from pydantic import ValidationError



def _write(folder, section, entries):
    path = folder / f"{section}.yaml"
    path.write_text(yaml.safe_dump({section: entries}, sort_keys=False))
    return path


def test_an_environment_needs_one_image():
    with pytest.raises(ValidationError, match="needs an image"):
        EnvironmentSpec()
    with pytest.raises(ValidationError, match="not both"):
        EnvironmentSpec(docker_image="python:3.12", dockerfile="FROM python:3.12")
    assert EnvironmentSpec(docker_image="python:3.12").target == "python:3.12"
    assert EnvironmentSpec(dockerfile="# base\nFROM ubuntu:24.04\nRUN true").target == "Dockerfile (FROM ubuntu:24.04)"


def test_allowed_hosts_go_with_an_allowlist():
    with pytest.raises(ValidationError, match="lets nothing through"):
        EnvironmentSpec(docker_image="x", network_mode="allowlist")
    with pytest.raises(ValidationError, match="only read with"):
        EnvironmentSpec(docker_image="x", allowed_hosts=["pypi.org"])
    assert EnvironmentSpec(docker_image="x", network_mode="allowlist", allowed_hosts=[" pypi.org ", ""]).allowed_hosts == ["pypi.org"]


def test_a_clock_has_an_aware_start_and_a_bounded_rate():
    clock = ClockSpec(start="2026-01-05T10:00:00+01:00", rate=60)
    assert clock.start == datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
    assert ClockSpec(start="2026-01-05T09:00:00Z").rate == 0
    assert ClockSpec(start="2026-01-05T09:00:00Z", rate=86400).rate == 86400
    for rate in (-1, 86400.5):
        with pytest.raises(ValidationError):
            ClockSpec(start="2026-01-05T09:00:00Z", rate=rate)
    with pytest.raises(ValidationError, match="offset"):
        ClockSpec(start="2026-01-05T09:00:00")
    with pytest.raises(ValidationError):
        ClockSpec(start="2026-01-05T09:00:00Z", speed=2)


def test_a_clock_needs_a_posix_sandbox():
    with pytest.raises(ValidationError, match="Windows"):
        EnvironmentSpec(docker_image="x", os="windows", clock={"start": "2026-01-05T09:00:00Z"})
    assert EnvironmentSpec(docker_image="x").clock is None


POSIX_SH = pytest.mark.skipif(shutil.which("sh") is None, reason="the arm is a POSIX shell command")


@POSIX_SH
def test_the_arm_writes_the_clock_once(tmp_path):
    path = tmp_path / "arena" / "clock.json"
    command = clock_arm_command(ClockSpec(start="2026-01-05T09:00:00Z", rate=60), str(path))
    assert subprocess.run(["sh", "-c", command]).returncode == 0
    first = json.loads(path.read_text())
    assert first["t0"] == 1767603600 and first["rate"] == 60 and first["ahead"] == 0
    assert abs(first["anchor"] - time.time()) < 5
    assert oct(path.stat().st_mode & 0o777) == "0o644"
    time.sleep(1.1)
    assert subprocess.run(["sh", "-c", command]).returncode == 0
    assert json.loads(path.read_text()) == first  # a healthcheck retry does not move the anchor


@POSIX_SH
@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="root writes anywhere")
def test_an_arm_that_cannot_write_fails(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o555)
    command = clock_arm_command(ClockSpec(start="2026-01-05T09:00:00Z"), str(locked / "arena" / "clock.json"))
    assert subprocess.run(["sh", "-c", command]).returncode != 0


def test_virtual_time_follows_the_formula():
    clock = {"t0": 1000.0, "rate": 60.0, "anchor": 500.0, "ahead": 30.0}
    assert virtual_now(clock, 510.0) == 1000 + 10 * 60 + 30
    assert virtual_now({**clock, "rate": 0.0}, 9999.0) == 1030


CLOCK = {"start": "2026-01-05T09:00:00Z", "rate": 60}


def test_a_clock_arms_in_the_healthcheck_and_keeps_theirs():
    spec = EnvironmentSpec(docker_image="x", clock=CLOCK, healthcheck={"command": "false || true", "retries": 7})
    hc = tomllib.loads(task_files(spec)["task.toml"])["environment"]["healthcheck"]
    # Theirs in a subshell: an arm that failed cannot be rescued by an `||` of theirs.
    assert hc["command"] == clock_arm_command(spec.clock) + " && (false || true\n)"
    assert hc["retries"] == 7
    bare = tomllib.loads(task_files(EnvironmentSpec(docker_image="x", clock=CLOCK))["task.toml"])["environment"]["healthcheck"]
    assert bare["command"] == clock_arm_command(ClockSpec(**CLOCK)) and bare["retries"] == 3
    assert spec.healthcheck.command == "false || true"  # the entry keeps what was written


def test_no_clock_writes_the_same_task_as_before():
    spec = EnvironmentSpec(docker_image="x", healthcheck={"command": "test -d /app"})
    assert task_files(spec)["task.toml"] == (
        '[environment]\nbuild_timeout_sec = 600\ndocker_image = "x"\nos = "linux"\nnetwork_mode = "public"\n\n'
        '[environment.healthcheck]\ncommand = "test -d /app"\ninterval_sec = 5\ntimeout_sec = 30\nstart_period_sec = 0\n'
        "start_interval_sec = 5\nretries = 3\n"
    )


def test_the_check_reads_the_sandbox_clock():
    out = 'os: Debian\nclock: 1000 {"t0": 1767603600, "rate": 60, "anchor": 990, "ahead": 0}\n'
    assert probe_facts(out) == {"os": "Debian", "clock": "2026-01-05T09:10:00Z (rate 60)"}
    assert "clock" not in probe_facts("os: Debian\n")
    assert probe_facts("clock: garbage\n") == {"clock": "unreadable"}


def test_task_files_read_back_as_harbor_toml():
    spec = EnvironmentSpec(
        dockerfile="FROM python:3.12-slim\nWORKDIR /app",
        cpus=2,
        memory_mb=4096,
        network_mode="allowlist",
        allowed_hosts=["pypi.org"],
        env={"PIP_NO_CACHE": "1"},
        workdir="/app",
        healthcheck={"command": "test -d /app"},
        mcp_servers=["sandbox", "search"],
    )
    servers = {
        "sandbox": {"transport": "stdio", "command": "python", "args": ["server.py"]},
        "search": {"transport": "streamable_http", "url": "http://search:8000/mcp"},
    }
    files = task_files(spec, servers)
    assert files["environment/Dockerfile"] == "FROM python:3.12-slim\nWORKDIR /app\n"
    env = tomllib.loads(files["task.toml"])["environment"]
    assert env["cpus"] == 2 and env["memory_mb"] == 4096 and env["build_timeout_sec"] == 600
    assert env["network_mode"] == "allowlist" and env["allowed_hosts"] == ["pypi.org"]
    assert env["env"] == {"PIP_NO_CACHE": "1"} and "docker_image" not in env
    assert env["healthcheck"]["command"] == "test -d /app" and env["healthcheck"]["retries"] == 3
    assert env["mcp_servers"] == [
        {"name": "sandbox", "transport": "stdio", "command": "python", "args": ["server.py"]},
        {"name": "search", "transport": "streamable-http", "url": "http://search:8000/mcp"},
    ]
    assert "environment/Dockerfile" not in task_files(EnvironmentSpec(docker_image="python:3.12"))


def test_task_files_refuse_a_server_harbor_cannot_reach():
    spec = EnvironmentSpec(docker_image="x", mcp_servers=["ws"])
    with pytest.raises(Invalid, match="no MCP server"):
        task_files(spec, {})
    with pytest.raises(Invalid, match="over 'websocket'"):
        task_files(spec, {"ws": {"transport": "websocket", "url": "ws://x"}})


def test_check_reports_environments_and_their_servers(tmp_path):
    _write(tmp_path, "mcp_servers", {"sandbox": {"transport": "stdio", "command": "python"}})
    report = check_file(
        _write(
            tmp_path,
            "environments",
            {
                "ok": {"docker_image": "python:3.12", "mcp_servers": ["sandbox"]},
                "no-image": {"cpus": 2},
                "typo": {"docker_image": "x", "mcp_servers": ["sandbx"], "cpu": 2},
            },
        ))
    assert {(p.level, p.where) for p in report.problems} == {
        ("error", "environments.no-image"),
        ("error", "environments.typo.cpu"),
        ("error", "environments.typo.mcp_servers[0]"),
    }


def _trajectory():
    """A trajectory built from Harbor's own models, so the scorer reads the format Harbor writes."""
    from harbor.models.trajectories import Agent, Observation, ObservationResult, Step, ToolCall, Trajectory

    return Trajectory(
        session_id="s",
        agent=Agent(name="terminus-2", version="1"),
        steps=[
            Step(step_id=1, source="user", message="What is in /app/out.txt?"),
            Step(
                step_id=2, source="agent", message="Reading it.",
                tool_calls=[ToolCall(tool_call_id="c1", function_name="bash", arguments={"cmd": "cat /app/out.txt"})],
                observation=Observation(results=[ObservationResult(source_call_id="c1", content="hello")]),
            ),
            Step(step_id=3, source="agent", message="hello"),
        ],
    ).model_dump(mode="json")


def test_a_trajectory_reads_as_chat_messages_and_its_last_word(tmp_path):
    import json

    from openarena.harbor import final_answer, find_trajectory, trajectory_messages

    logs = tmp_path / "agent"
    (logs / "nested").mkdir(parents=True)
    (logs / "nested" / "trajectory.json").write_text(json.dumps(_trajectory()))
    messages = trajectory_messages(find_trajectory(logs))
    assert final_answer(messages) == "hello"
    assert messages == [
        {"role": "user", "content": "What is in /app/out.txt?"},
        {"role": "assistant", "content": "Reading it.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "cat /app/out.txt"}}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "hello"},
        {"role": "assistant", "content": "hello"},
    ]
    with pytest.raises(FileNotFoundError):
        find_trajectory(tmp_path / "none")


def test_an_agent_refuses_a_model_or_a_network_it_cannot_work_with():
    from openarena.harbor import agent_problem, agents

    by_name = {a["name"]: a for a in agents()}
    assert by_name["terminus-2"]["runs"] == "host" and by_name["claude-code"] == {
        "name": "claude-code", "runs": "sandbox", "provider": "anthropic", "providers": ["anthropic"], "params": ["reasoning_effort"],
        "version": AGENT_VERSIONS["claude-code"],
    }
    public, offline = EnvironmentSpec(docker_image="x"), EnvironmentSpec(docker_image="x", network_mode="no-network")
    assert agent_problem("claude-code", "anthropic/claude-sonnet-4-5", public) is None
    assert "anthropic models only" in agent_problem("claude-code", "openai/gpt-4o", public)
    assert "no-network" in agent_problem("codex", "openai/gpt-4o", offline)
    assert "cannot reach 'ollama/qwen3'" in agent_problem("opencode", "ollama/qwen3", public)
    assert "cannot reach 'sglang/kev'" in agent_problem("opencode", "sglang/kev", public)
    # terminus-2 calls its model from the arena: any model, any network.
    assert agent_problem("terminus-2", "ollama/qwen3", offline) is None


ALLOWED = "OPENARENA_HARBOR_AGENT_MODULES"


def test_an_acp_registry_agent_or_a_class_is_named_by_shape_and_a_class_needs_the_operators_go(monkeypatch):
    import sys

    from openarena.config import HarborBlock

    monkeypatch.delenv(ALLOWED, raising=False)
    assert HarborBlock(agent="acp:claude-acp").agent == "acp:claude-acp"
    assert HarborBlock(agent=" acp:gemini@0.4.1 ").agent == "acp:gemini@0.4.1"
    # A class is off until whoever runs the arena lists its module, and refused by name: nothing is imported.
    with pytest.raises(ValidationError, match="a module the arena does not allow"):
        HarborBlock(agent="our_agents.harbor:OurAgent")
    monkeypatch.setenv(ALLOWED, "our_agents, other")
    block = HarborBlock(agent="our_agents.harbor:OurAgent", agent_version="1.2.0", agent_env={"OUR_FLAG": "1"})
    assert (block.agent_version, block.agent_env) == ("1.2.0", {"OUR_FLAG": "1"})
    with pytest.raises(ValidationError, match="does not allow"):
        HarborBlock(agent="our_agents_evil.x:Agent")
    assert "our_agents" not in sys.modules
    # `acp:` is the registry's: `acp:Claude` is a malformed id, never the class `Claude` of a module `acp`.
    monkeypatch.setenv(ALLOWED, "acp")
    for bad in ("nope", "acp:Claude ACP", "acp:", "acp:Claude", "our_agents.OurAgent", "our-agents:Agent"):
        with pytest.raises(ValidationError, match="no Harbor agent"):
            HarborBlock(agent=bad)
    with pytest.raises(ValidationError, match="pinned in its name"):
        HarborBlock(agent="acp:gemini", agent_version="0.4.1")
    # Harbor puts the version in an install command: no shell character gets there.
    for bad in ("1.0; curl x | sh", "1.0 rc", "$(id)", "-1"):
        with pytest.raises(ValidationError, match="is not a version"):
            HarborBlock(agent="claude-code", agent_version=bad)
    # A dataset without the new keys reads as before.
    assert HarborBlock().model_dump()["agent"] == "terminus-2" and HarborBlock().agent_env == {}


@pytest.mark.parametrize(
    "name",
    [
        "MY KEY", "ANTHROPIC_API_KEY", "CURSOR_API_KEY", "GITHUB_TOKEN", "DB_PASSWORD", "APP_SECRET",
        "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE", "AZURE_API_VERSION", "AWS_REGION",
        "HTTPS_PROXY", "http_proxy", "NO_PROXY", "NODE_OPTIONS", "PATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH", "SSL_CERT_FILE", "HARBOR_ACP_REQUESTED_MODEL", "OPENARENA_HARBOR_AGENT_MODULES",
    ],
)
def test_agent_env_holds_an_agents_flags_never_a_key_an_endpoint_or_a_loader(name):
    from openarena.config import HarborBlock

    with pytest.raises(ValidationError, match="not environment variable names|may not set"):
        HarborBlock(agent="acp:gemini", agent_env={name: "x"})


def test_agent_env_holds_values_never_the_arenas_own():
    from openarena.config import HarborBlock

    assert HarborBlock(agent="acp:gemini", agent_env={"DISABLE_AUTOUPDATER": "1"}).agent_env == {"DISABLE_AUTOUPDATER": "1"}
    with pytest.raises(ValidationError, match="read the arena's environment"):
        HarborBlock(agent="acp:gemini", agent_env={"MY_FLAG": "${OPENAI_API_KEY}"})


def test_an_acp_agent_runs_in_the_sandbox_and_a_class_is_checked_by_harbor_itself(monkeypatch):
    import sys

    from openarena.harbor import agent_info, agent_problem

    public = EnvironmentSpec(docker_image="x")
    assert agent_info("acp:claude-acp")["runs"] == "sandbox"
    assert agent_info("our_agents.harbor:OurAgent") == {"name": "our_agents.harbor:OurAgent", "runs": None, "provider": None, "providers": None, "params": [], "version": None}
    assert agent_info("nope") is None and agent_info("acp:Claude") is None
    # Harbor's ACP runner splits the id into provider and model, and calls it from the sandbox.
    assert "names no provider" in agent_problem("acp:claude-acp", "claude-sonnet-4-5", public)
    assert "cannot reach 'ollama/qwen3'" in agent_problem("acp:opencode", "ollama/qwen3", public)
    assert agent_problem("acp:claude-acp", "anthropic/claude-sonnet-4-5", public) is None
    # A class of one's own whose module is not allowed: where it runs is unknown, and it is never imported.
    assert agent_problem("our_agents.harbor:OurAgent", "ollama/qwen3", public) is None
    assert "our_agents" not in sys.modules
    # It gets none of the model's settings, and nothing is imported to find out what it takes.
    assert agent_kwargs("our_agents.harbor:OurAgent", {"temperature": 0.2}) == {}
    assert "our_agents" not in sys.modules


def test_a_class_is_imported_only_from_an_allowed_module_and_must_be_a_harbor_agent(monkeypatch):
    import sys

    from openarena.programs.harbor_program import agent_class_problem

    monkeypatch.delenv(ALLOWED, raising=False)
    sys.modules.pop("this", None)
    # Not allowed: refused by name, so the module's code never runs (`this` prints on import).
    assert "does not allow" in agent_class_problem("this:Anything")
    assert "this" not in sys.modules
    monkeypatch.setenv(ALLOWED, "pathlib")
    assert "must subclass BaseAgent" in agent_class_problem("pathlib:Path")
    assert agent_class_problem("acp:gemini") is None and agent_class_problem("terminus-2") is None


def test_a_trial_hands_harbor_the_agents_name_version_and_environment(tmp_path, monkeypatch):
    import asyncio

    from harbor.trial.trial import Trial

    from openarena.programs import harbor_program

    seen = {}

    class Ran:
        async def run(self):
            return "done"

    async def create(config):
        seen["agent"] = config.agent
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    out = asyncio.run(
        harbor_program.run_trial(
            tmp_path / "task", tmp_path / "trials", "t1", "acp:gemini@0.4.1", "google/gemini-2.5-pro",
            kwargs={"version": "x"}, provider="docker", env={"GEMINI_FLAG": "1"},
        )
    )
    assert out == "done"
    assert (seen["agent"].name, seen["agent"].env, seen["agent"].kwargs) == (
        "openarena.harbor_agents:Acp", {"GEMINI_FLAG": "1"}, {"version": "x", "registry_spec": "gemini@0.4.1"}
    )
    # A class whose module is not allowed never reaches Harbor, whoever calls the trial.
    monkeypatch.delenv(ALLOWED, raising=False)
    with pytest.raises(ValueError, match="does not allow"):
        asyncio.run(harbor_program.run_trial(tmp_path / "task", tmp_path / "trials", "t2", "pathlib:Path", "openai/gpt-4o", provider="docker"))
    assert len(seen) == 1


def test_a_version_goes_only_to_an_agent_harbor_installs(monkeypatch):
    from openarena.programs.harbor_program import version_kwargs

    assert version_kwargs("claude-code", "2.1.0") == {"version": "2.1.0"}
    # terminus-2 runs in the arena, and so does a class that is not an installed agent: the version is dropped.
    assert version_kwargs("terminus-2", "2.0") == {}
    monkeypatch.setenv(ALLOWED, "harbor")
    assert version_kwargs("harbor.agents.terminus_2:Terminus2", "1.0") == {}
    assert version_kwargs("harbor.agents.installed.codex:Codex", "1.0") == {"version": "1.0"}
    assert version_kwargs("cline-cli", "3.0.76") == {"cline_version": "3.0.76"}
    assert version_kwargs("codex", "latest") == {}
    assert version_kwargs("hermes", "latest") == {"version": "main"}
    assert version_kwargs("cline-cli", "latest") == {"cline_version": "latest"}


def test_a_trial_says_which_version_was_asked_for_and_which_ran(monkeypatch, tmp_path):
    import asyncio

    from harbor.agents.factory import AgentFactory
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.trial.trial import Trial
    from harbor.models.trial.config import AgentConfig
    from openarena.harbor_versions import CLASSES, FILE, MAX_VERSION, Detects, agent_path, version_line
    from openarena.programs import harbor_program
    from synalinks.src.backend import JsonDataModel

    # A built-in agent Harbor installs runs as the engine's class, the same agent; the others as named.
    cls = AgentFactory.get_agent_class_from_config(AgentConfig(name=agent_path("claude-code")))
    assert issubclass(cls, Detects) and issubclass(cls, ClaudeCode) and cls.name() == "claude-code"
    assert [agent_path(a) for a in ("terminus-2", "acp:claude-acp", "pkg.mod:Agent")] == ["terminus-2", "openarena.harbor_agents:Acp", "pkg.mod:Agent"]

    # After its setup the agent's version command runs, pinned or not, and what it says is written down.
    class Installed:
        logs_dir = tmp_path

        async def setup(self, environment):
            pass

        def get_version_command(self):
            return "claude --version"

        def parse_version(self, stdout):
            return stdout.strip()

    class Said:
        return_code, stdout = 0, "FutureWarning: grpcio < 1.83.0 does not support PQC\n2.1.326 (Claude Code)\n"

    class Environment:
        async def exec(self, command, **kwargs):
            return Said()

    asyncio.run(type("Agent", (Detects, Installed), {})().setup(Environment()))
    assert (tmp_path / FILE).read_text() == "2.1.326 (Claude Code)"
    assert version_line("2.1.326", "arena", tmp_path) == {"requested": "2.1.326", "detected": "2.1.326 (Claude Code)", "origin": "arena"}
    assert version_line("v2.1.326", "harness", tmp_path)["detected"] == "2.1.326 (Claude Code)"
    assert version_line("2.1.300", "harness", tmp_path)["warning"] == "2.1.300 was asked for, 2.1.326 (Claude Code) ran"
    assert "warning" not in version_line("latest", "latest", tmp_path)
    assert "warning" not in version_line("main", "harness", tmp_path)  # a branch, not a version
    assert "warning" not in version_line("8fc0374447313e276f6b9a2764bfc750190c966a", "harness", tmp_path)
    (tmp_path / FILE).write_text("x" * 500 + "\x1b[31m")
    assert version_line(None, None, tmp_path) == {"detected": "x" * MAX_VERSION}
    (tmp_path / FILE).write_text("\x1b[32m1.2.0\x1b[0m\n")
    assert version_line("1.2.0", "harness", tmp_path) == {"requested": "1.2.0", "detected": "1.2.0", "origin": "harness"}
    (tmp_path / FILE).write_text("2.1.326")
    assert version_line("2.1.3", "harness", tmp_path)["warning"] == "2.1.3 was asked for, 2.1.326 ran"
    assert version_line(None, None, tmp_path / "none") == {}

    # Through Harbor's own Claude Code: already installed at the pin, its setup installs nothing and the version is read.
    class Installed:
        def __init__(self, hang=False, fail=False):
            self.hang, self.fail, self.ran = hang, fail, []

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            self.ran.append(command)
            if timeout_sec is not None:  # the engine's read after setup; Harbor's own check passes none
                if self.hang:
                    await asyncio.sleep(60)
                if self.fail:
                    raise RuntimeError("the sandbox went away")
            return type("Said", (), {"return_code": 0, "stdout": "2.1.326 (Claude Code)\n", "stderr": ""})()

    def claude(folder):
        folder.mkdir()
        return CLASSES["claude-code"](logs_dir=folder, model_name="anthropic/claude-sonnet-4-5", version="2.1.326")

    asyncio.run(claude(tmp_path / "real").setup(Installed()))
    assert version_line("2.1.326", "arena", tmp_path / "real") == {"requested": "2.1.326", "detected": "2.1.326", "origin": "arena"}
    # A version command that hangs or fails leaves no version, and the setup goes on.
    monkeypatch.setattr("openarena.harbor_versions.VERSION_TIMEOUT", 0.1)
    for case, environment in (("hung", Installed(hang=True)), ("failed", Installed(fail=True))):
        asyncio.run(claude(tmp_path / case).setup(environment))
        assert not (tmp_path / case / FILE).exists() and version_line("2.1.326", "arena", tmp_path / case) == {"requested": "2.1.326", "origin": "arena"}

    # The trial's line says it, failed or not: the arena's pin, and what the setup found.
    def create(config):
        agent_dir = config.trials_dir / config.trial_name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / FILE).write_text("1.5.0")

        class Ran:
            async def run(self):
                raise RuntimeError("no sandbox in tests")

        async def made():
            return Ran()

        return made()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    entry = EnvironmentSpec(docker_image="python:3.12-slim", sandbox="docker").model_dump(mode="json")
    spec = {"agent": "openhands", "dataset": "d", "environment": "py", "environment_entry": entry, "mcp_servers": {}}
    task = harbor_program.HarborTask(model="openai/gpt-4o", spec=spec, work_dir=str(tmp_path / "work"))
    row = JsonDataModel(json={"question": "What is 2+2?"}, schema={"type": "object", "properties": {}})
    assert asyncio.run(task.call(row)) is None
    [line] = [json.loads(x) for x in (tmp_path / "work" / harbor_program.TRIALS_LOG).read_text().splitlines() if '"started"' not in x]
    assert line["agent_version"] == {
        "requested": AGENT_VERSIONS["openhands"], "detected": "1.5.0", "origin": "arena",
        "warning": f"{AGENT_VERSIONS['openhands']} was asked for, 1.5.0 ran",
    }
    asked = harbor_program.HarborTask(model="openai/gpt-4o", spec={**spec, "agent_version": "latest"}, work_dir=str(tmp_path))
    assert (asked.version_asked, asked.version_origin) == ("latest", "latest")
    terminus = harbor_program.HarborTask(model="openai/gpt-4o", spec={**spec, "agent": "terminus-2"}, work_dir=str(tmp_path))
    assert (terminus.version_asked, terminus.version_origin) == (None, None)


def test_an_agent_installs_the_arenas_pin_unless_its_dataset_asks(tmp_path):
    from openarena.config.entries import AGENT_VERSION, HARBOR_AGENTS
    from openarena.harbor_hermes import RELEASE
    from openarena.programs.harbor_program import HarborTask

    def kwargs(**spec):
        return HarborTask(model="openai/gpt-4o", spec={"dataset": "d", **spec}, work_dir=str(tmp_path)).agent_kwargs

    assert kwargs(agent="openhands")["version"] == AGENT_VERSIONS["openhands"]
    assert kwargs(agent="openhands", agent_version="1.5.0")["version"] == "1.5.0"
    assert "version" not in kwargs(agent="openhands", agent_version="latest")
    assert kwargs(agent="cline-cli")["cline_version"] == AGENT_VERSIONS["cline-cli"]
    # Hermes installs its pin from a commit, not a `--branch`; terminus-2 and cursor-cli have none.
    assert "version" not in kwargs(agent="hermes") and RELEASE == AGENT_VERSIONS["hermes"]
    assert "version" not in kwargs(agent="terminus-2") and "version" not in kwargs(agent="cursor-cli")
    assert set(AGENT_VERSIONS) <= set(HARBOR_AGENTS) and all(AGENT_VERSION.match(v) for v in AGENT_VERSIONS.values())
    # Every agent Harbor installs has a pin, or a reason it has none.
    from harbor.agents.installed.base import BaseInstalledAgent
    from openarena.harbor import _agent_class
    from openarena.harbor_hermes import COMMIT, COMMITS

    unpinned = {"cursor-cli": "Harbor's cursor-cli never puts its version in the install command"}
    installed = {a for a in HARBOR_AGENTS if issubclass(_agent_class(a), BaseInstalledAgent)}
    assert installed == set(AGENT_VERSIONS) | set(unpinned)
    assert COMMIT == COMMITS[AGENT_VERSIONS["hermes"]]


def test_hermes_is_an_agent_in_the_sandbox_on_its_providers():
    from openarena.config import HarborBlock
    from openarena.harbor import agent_problem, agents

    assert HarborBlock(agent="hermes").agent == "hermes"
    hermes = next(a for a in agents() if a["name"] == "hermes")
    assert hermes == {"name": "hermes", "runs": "sandbox", "provider": None, "providers": hermes["providers"], "params": ["reasoning_effort"], "version": AGENT_VERSIONS["hermes"]}
    # As ids name them: `together_ai` is Harbor's `together`; Gemini is refused.
    assert {"anthropic", "openrouter", "together_ai", "kimi"} <= set(hermes["providers"])
    assert not {"together", "gemini", "anthropic_text"} & set(hermes["providers"])
    public, offline = EnvironmentSpec(docker_image="x"), EnvironmentSpec(docker_image="x", network_mode="no-network")
    assert agent_problem("hermes", "openrouter/qwen/qwen3-vl-8b-instruct", public) is None
    assert agent_problem("hermes", "deepseek/deepseek-chat", public) is None
    # Harbor 0.27 refuses a provider Hermes neither serves itself nor reaches through an OpenAI-compatible endpoint.
    assert "calls only anthropic" in agent_problem("hermes", "gemini/gemini-2.5-flash", public)
    assert "no-network" in agent_problem("hermes", "anthropic/claude-sonnet-4-5", offline)
    assert "'ollama/qwen3' is a ollama model" in agent_problem("hermes", "ollama/qwen3", public)
    assert "names no provider" in agent_problem("hermes", "gpt-4o", public)
    assert "names no provider" in agent_problem("opencode", "gpt-4o", public)
    # Of the model's params it takes only Harbor's shared reasoning_effort (0.26): the rest are dropped, not passed.
    assert agent_kwargs("hermes", {"temperature": 0.2, "max_tokens": 512}) == {}


def test_hermes_installs_where_the_trial_runs_it_and_lets_the_command_decide(
    monkeypatch, tmp_path
):
    # It patches Harbor's internals (`_exec`, `ensure_system_dependencies`, `Trial.create`): a Harbor bump may break it.
    import asyncio
    import types

    from harbor.agents.factory import AgentFactory
    from harbor.trial.trial import Trial
    from openarena import harbor_hermes
    from openarena.harbor_hermes import ASK, FOUND, Hermes
    from openarena.programs import harbor_program

    ran = []

    async def record(self, environment, command, **kwargs):
        ran.append(command)
        return types.SimpleNamespace(
            stdout="0" if command == ASK else "", stderr="", return_code=0
        )

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(Hermes, "_exec", record)
    monkeypatch.setattr(Hermes, "ensure_system_dependencies", nothing)
    hermes = Hermes(logs_dir=tmp_path)
    asyncio.run(hermes.install(None))
    found, start, ask, check = ran
    assert found == FOUND
    # Started on the disk and detached, asked about with short commands, then linked where Harbor's run looks and checked there.
    assert start.index("export HERMES_HOME=$HOME/.hermes") < start.index("nohup bash")
    assert ask == ASK and "--skip-setup" not in check
    assert (
        check.index('ln -s "$HERMES_HOME" /tmp/hermes')
        < check.index("export HERMES_HOME=/tmp/hermes")
        < check.index("hermes sessions list")
    )
    assert (
        "/v0.23.4/scripts/install.sh" in start
        and "--commit 8fc0374447313e276f6b9a2764bfc750190c966a" in start
    )
    assert "hermes version" not in start + check and "--branch" not in start
    assert Hermes.DEFAULT_SETUP_TIMEOUT_SEC > 1200
    assert hermes.get_version_command().endswith(
        "HERMES_HOME=/tmp/hermes; hermes --version"
    )
    assert (
        hermes.parse_version("Hermes Agent v0.23.4\nInstall directory: /root\n")
        == "Hermes Agent v0.23.4"
    )
    # A second setup keeps the pin, though the first filled the version with what `--version` printed.
    hermes._version = "Hermes Agent v0.23.4 (2026.9.24)"
    asyncio.run(hermes.install(None))
    assert ran[-3] == start
    asyncio.run(Hermes(logs_dir=tmp_path, version="v0.23.4").install(None))
    assert "--branch v0.23.4 </dev/null" in ran[-3] and "--commit" not in ran[-3]

    # The shell decides as installed, each command run here as the sandbox would. An installer failing on an optional
    # product passes when hermes runs; a hermes that does not run fails with what the installer reported last; a failed
    # download fails with curl's own error; an installer that ends with no exit code says so.
    home, logs, run = tmp_path / "home", tmp_path / "logs", tmp_path / "run"
    home.mkdir()

    def outcome(installer: str, hermes_rc: int = 0) -> tuple[str | None, list[str]]:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        body = {
            "slow": "sleep 2; echo installed",
            "killed": "kill -9 \\$PPID",  # escaped: the curl stub writes it, the installer runs it
            "fails": "echo 'error: unable to write file tests/test_rate_limit.py'; echo '  web UI build failed: exited 137'; exit 1",
            "full": "echo 'error: unable to write file a.py'; echo 'fatal: sha1 file write error. Out of diskspace'; "
            "echo 'error: unable to write file tests/test_failover.py'; echo '✗ could not check out 8fc0374'; exit 1",
        }.get(installer, "true")
        page = {
            "empty": "",
            "html": "<html><body>Sign in to the network</body></html>",
        }.get(installer, f"#!/bin/sh\n{body}")
        download = {
            "404": "echo 'curl: (22) The requested URL returned error: 404' >&2; exit 22",
            "offline": "echo 'curl: (6) Could not resolve host: raw.githubusercontent.com' >&2; exit 6",
        }.get(
            installer,
            f'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done; printf "%s" "{page}" > "$out"',
        )
        (bin_dir / "curl").write_text(f"#!/bin/sh\n{download}\n")
        (bin_dir / "hermes").write_text(f"#!/bin/sh\nexit {hermes_rc}\n")
        for tool in bin_dir.iterdir():
            tool.chmod(0o755)
        sent = []

        async def sandbox(self, environment, command, **kwargs):
            sent.append(command)
            script = command.replace("/logs/agent", str(logs)).replace(
                "/tmp/hermes", str(run)
            )
            done = subprocess.run(
                ["bash", "-c", f'export PATH="{bin_dir}:$PATH"; {script}'],
                capture_output=True,
                text=True,
                env={**os.environ, "HOME": str(home)},
                timeout=60,
            )
            if done.returncode:  # as Harbor's `_exec` raises it
                raise RuntimeError(
                    f"Command failed (exit {done.returncode}): stdout: {done.stdout} stderr: {done.stderr}"
                )
            return types.SimpleNamespace(
                stdout=done.stdout, stderr=done.stderr, return_code=0
            )

        monkeypatch.setattr(Hermes, "_exec", sandbox)
        monkeypatch.setattr(harbor_hermes, "POLL", 0.2)
        try:
            asyncio.run(Hermes(logs_dir=tmp_path).install(None))
            return None, sent
        except RuntimeError as e:
            return str(e), sent

    if os.name == "posix" and shutil.which("bash") and shutil.which("nohup"):
        error, sent = outcome("fails")
        assert error is None
        assert not [f.name for f in home.iterdir() if f.name.startswith(".hermes-install") and f.name != ".hermes-install.log"]
        assert not (home / ".hermes-installer.sh").exists()
        error, _ = outcome("fails", 1)
        assert (
            error.rstrip().endswith("web UI build failed: exited 137")
            and error.count("reported:") == 1
        )
        # The installer's file names stay in its log: Harbor would call the failure a rate limit.
        assert "rate_limit" not in error
        error, _ = outcome("full", 127)
        assert error.rstrip().endswith(
            "Out of diskspace" + chr(10) + "✗ could not check out 8fc0374"
        )
        assert "test_failover" not in error
        # The installer's log is where Harbor downloads the agent's logs, whatever the outcome.
        assert "Out of diskspace" in (logs / "hermes-install.log").read_text()
        # An installer longer than a poll: asked about until it ends, each command short, then checked once.
        error, sent = outcome("slow")
        assert error is None and sent.count(ASK) >= 2
        assert (
            sent.index(ASK) > 0
            and sent[-1].count("hermes sessions list") == 1
            and ASK not in sent[-1]
        )
        # An installer killed before it wrote its exit code: said, not waited on until the setup times out.
        error, _ = outcome("killed")
        assert "stopped without an exit code" in error
        # A /tmp/hermes left by an earlier setup, a folder or a stale link, becomes the link to the install, not a link inside it.
        for earlier in ("folder", "stale link"):
            if run.is_symlink() or run.is_file():
                run.unlink()
            elif run.exists():
                shutil.rmtree(run)
            if earlier == "folder":
                (run / "sessions").mkdir(parents=True)
            else:
                run.symlink_to(tmp_path / "gone")
            assert outcome("passes")[0] is None
            assert run.is_symlink() and run.resolve() == (home / ".hermes").resolve()
        error, _ = outcome("404")
        assert "(exit 22)" in error and error.rstrip().endswith(
            "curl: (22) The requested URL returned error: 404"
        )
        error, _ = outcome("offline")
        assert "(curl exit 6): curl: (6) Could not resolve host" in error
        error, _ = outcome("empty")
        assert error.rstrip().endswith("is empty or not a script; it begins:")
        error, _ = outcome("html")
        assert error.rstrip().endswith(
            "it begins: <html><body>Sign in to the network</body></html>"
        )
    seen = {}

    class Ran:
        async def run(self):
            return "result"

    async def create(config):
        seen["config"] = config
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "sandbox", lambda name=None: "docker")
    (tmp_path / "task").mkdir()
    asyncio.run(harbor_program.run_trial(tmp_path / "task", tmp_path / "trials", "t", "hermes", "openrouter/x/y"))
    cls = AgentFactory.get_agent_class_from_config(seen["config"].agent)
    assert issubclass(cls, Hermes) and cls.name() == "hermes"


def test_an_acp_agent_runs_on_the_sdk_its_runner_needs_with_its_models_key(monkeypatch, tmp_path):
    # Harbor 0.27 installs the newest ACP SDK, whose 1.x fails its runner's import, and hands an ACP agent no key.
    import asyncio
    import re

    from harbor.agents.factory import AgentFactory
    from harbor.trial.trial import Trial
    from openarena.harbor_agents import ACP_SDK, Acp
    from openarena.programs import harbor_program

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = Acp(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5", registry_spec="opencode@1.2.3")
    for kind in ("npx", "uvx", "binary"):
        installs = re.findall(r"pip install --python \S+ (\S+)", agent._build_dependencies_command(kind))
        assert installs[0] == ACP_SDK and "agent-client-protocol" not in installs
    assert agent.extra_env["OPENROUTER_API_KEY"] == "sk-or-test"
    # Another provider's key stays out, and a key the trial already set is kept.
    assert "OPENROUTER_API_KEY" not in Acp(logs_dir=tmp_path, model_name="anthropic/claude-haiku-4.5", registry_spec="x").extra_env
    kept = Acp(logs_dir=tmp_path, model_name="openrouter/x/y", registry_spec="x", extra_env={"OPENROUTER_API_KEY": "own"})
    assert kept.extra_env["OPENROUTER_API_KEY"] == "own"
    # A key held under one of its provider's names reaches the agent under each: Gemini CLI reads GEMINI_API_KEY.
    for name in ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    env = Acp(logs_dir=tmp_path, model_name="gemini/gemini-2.5-flash", registry_spec="gemini").extra_env
    assert env["GEMINI_API_KEY"] == env["GOOGLE_API_KEY"] == "g-test"
    assert Acp(logs_dir=tmp_path, model_name="google/x", registry_spec="gemini").extra_env["GEMINI_API_KEY"] == "g-test"

    # A trial of `acp:<id>[@version]` runs the engine's class, handed the id.
    seen = {}

    class Ran:
        async def run(self):
            return "result"

    async def create(config):
        seen["config"] = config
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "sandbox", lambda name=None: "docker")
    (tmp_path / "task").mkdir()
    asyncio.run(harbor_program.run_trial(tmp_path / "task", tmp_path / "trials", "t", "acp:opencode@1.2.3", "openrouter/x/y"))
    config = seen["config"].agent
    assert AgentFactory.get_agent_class_from_config(config) is Acp and config.kwargs["registry_spec"] == "opencode@1.2.3"


def test_an_acp_agents_registry_entry_is_written_in_its_trial_wherever_the_process_stands(monkeypatch, tmp_path):
    # Harbor 0.27 writes it under the working directory: `/` once a sandbox of the process mounted a folder (libfuse).
    import asyncio

    from harbor.agents.installed import acp_registry
    from openarena.harbor_agents import Acp

    entry = {"id": "opencode", "name": "OpenCode", "version": "1.2.3", "description": "", "distribution": {"npx": {"package": "opencode-ai"}}}
    monkeypatch.setattr(acp_registry, "_fetch_json", lambda url: entry)
    elsewhere, logs = tmp_path / "elsewhere", tmp_path / "trial" / "agent"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    agent = Acp(logs_dir=logs, model_name="openrouter/x/y", registry_spec="opencode")
    assert asyncio.run(agent._ensure_registry_entry()).version == "1.2.3"
    assert not list(elsewhere.iterdir())
    assert [p.name for p in logs.rglob("agent.json")] == ["agent.json"]


def test_harbor_agents_are_for_harbor_0_27():
    # On a bump, check each fix again against the new Harbor, then move this pin:
    # - openarena.harbor_agents.SweAgent: Harbor 0.27 neither commits a task folder for SWE-agent (harbor-framework/harbor#3713),
    #   nor reads more than one trajectory, SWE-agent's version (`pip show swe-agent`) or its `info.model_stats` usage,
#   nor gives its venv the pip SWE-agent's tools install with (`SWE_VENV_PIP`);
    # - openarena.harbor_agents.OpenCode: Harbor 0.27 runs `opencode run ... | tee` under pipefail and fails a finished run
    #   on OpenCode's exit 1;
    # - openarena.harbor_hermes.Hermes: Harbor 0.27 installs Hermes from `main` and checks it with `hermes version`, gone;
    # - openarena.harbor_agents.Acp: Harbor 0.27 installs its ACP runner's SDK unpinned (1.x fails the runner's import of
    #   `text_block`) and hands an ACP agent no key;
    # - openarena.harbor_agents.PROVIDERS: Hermes's are read off Harbor's own lists;
    # - openarena.harbor_versions: Harbor 0.27 reads the version after an install only when none was pinned
    #   (`BaseInstalledAgent.setup`); drop the module once it reads a pinned install too.
    # Every private name of Harbor these reach is in `harbor_agents.HARBOR_PRIVATE`, with what it serves and its upstream
    # source: each must still exist and mean the same, and no other engine module may reach one.
    import importlib
    import inspect
    import re
    from importlib.metadata import version
    from pathlib import Path

    from openarena import harbor_agents

    assert version("harbor").startswith("0.27."), "Harbor moved: openarena.harbor_agents, harbor_hermes and harbor_versions were checked against 0.27"
    for name, (serves, upstream) in harbor_agents.HARBOR_PRIVATE.items():
        assert serves and upstream.startswith("https://github.com/harbor-framework/harbor/blob/v0.27.0/"), name
        module, _, path = name.partition(":")
        owner, _, attr = path.rpartition(".")
        found = importlib.import_module(module)
        if owner:
            found = getattr(found, owner)
            # An attribute set on the instance is found in the class's source.
            assert hasattr(found, attr) or f"self.{attr}" in inspect.getsource(found) or any(
                f"self.{attr}" in inspect.getsource(base) for base in found.__mro__[1:] if base.__module__.startswith("harbor.")
            ), name
        else:
            assert hasattr(found, attr), name
    from test_public_names import private_uses

    # Imported or read off a Harbor module (`private_uses`, by the syntax tree), or an instance attribute listed above
    # (`self._version`), which no import names.
    names = {name.rpartition(".")[2].rpartition(":")[2] for name in harbor_agents.HARBOR_PRIVATE}
    listed = re.compile(r"\.(" + "|".join(map(re.escape, sorted(names))) + r")\b")
    src = Path(harbor_agents.__file__).parent
    elsewhere = {
        str(path.relative_to(src)): found
        for path in sorted(src.rglob("*.py")) if path.name != "harbor_agents.py"
        if (text := path.read_text(encoding="utf-8"))
        and (found := private_uses(text, ("harbor",)) + listed.findall(text))
    }
    assert elsewhere == {}, f"Harbor's private names belong in openarena.harbor_agents only: {elsewhere}"


def test_the_provider_tables_are_harbors_own_and_a_rename_is_one_change_here(monkeypatch):
    from harbor.agents import agent_auth_resolution

    from openarena import harbor_agents
    from openarena.harbor import LOCAL_PROVIDERS, agent_problem, agents, model_provider, provider_tables

    # pi refuses a provider whose endpoint is set (`pi_problem`): none is, whatever the shell running this has.
    for env in [e for e in os.environ if e.endswith(("_BASE_URL", "_API_BASE"))]:
        monkeypatch.delenv(env)
    real = agent_auth_resolution.provider_aliases()
    assert provider_tables() == {"aliases": real, "local": list(LOCAL_PROVIDERS)} and real["google"] == "gemini"
    by_name = {a["name"]: a for a in agents()}
    assert by_name["goose"]["providers"] == sorted(harbor_agents.GOOSE_PROVIDERS)
    # One provider or many, `providers` are what model ids start with: Codex's `openai`, never `litellm_proxy` too.
    assert by_name["gemini-cli"]["providers"] == ["gemini"] and by_name["terminus-2"]["providers"] is None
    assert by_name["codex"]["providers"] == ["openai"] and by_name["claude-code"]["providers"] == ["anthropic"]
    # A Copilot id is read off its prefix: litellm's router would start GitHub's device login and wait minutes on it.
    from harbor.agents.agent_auth_resolution import PROVIDERS as HARBOR_ACCESS

    assert model_provider("github_copilot/gpt-4o") == real["github_copilot"] and real["github_copilot"] in HARBOR_ACCESS
    assert by_name["cursor-cli"]["providers"] == []
    public = EnvironmentSpec(docker_image="x")
    for name in ("goose", "hermes", "cline-cli", "pi"):
        assert all(agent_problem(name, f"{p}/some-model", public) is None for p in by_name[name]["providers"]), name

    # Harbor names Google's models `google` again: its table changes, and the one edit here is Goose's set. Every check
    # follows, and the prefixes an id is written with stay what they were.
    monkeypatch.setattr(agent_auth_resolution, "provider_aliases", lambda: {**{k: v for k, v in real.items() if k != "google"}, "gemini": "google"})
    monkeypatch.setitem(harbor_agents.PROVIDERS, "goose", harbor_agents.GOOSE_PROVIDERS - {"gemini"} | {"google"})
    assert provider_tables()["aliases"]["gemini"] == "google" and model_provider("gemini/gemini-2.5-flash") == "google"
    goose = next(a for a in agents() if a["name"] == "goose")
    assert "gemini" in goose["providers"] and agent_problem("goose", "gemini/gemini-2.5-flash", public) is None


def test_goose_swe_agent_and_cline_take_the_arenas_ids_and_tasks(monkeypatch, tmp_path):
    # Goose and Cline are Harbor's own since 0.25 (harbor-framework/harbor#3551, #3474), SWE-agent the engine's on Harbor
    # 0.27's command. It patches Harbor's internals (`exec_as_agent`, `Trial.create`): a Harbor bump may break it.
    import asyncio

    from harbor.agents.factory import AgentFactory
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.agents.installed.cline.cline import ClineCli
    from harbor.agents.installed.goose import Goose
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial
    from openarena import harbor_agents
    from openarena.harbor import agent_problem
    from openarena.programs import harbor_program

    ran = []

    async def record(self, environment, command, env=None, **kwargs):
        ran.append((command, env or {}))

    monkeypatch.setattr(BaseInstalledAgent, "exec_as_agent", record)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    model, public = "openrouter/qwen/qwen3-coder:free", EnvironmentSpec(docker_image="x")

    # Goose: Harbor hands it openrouter, with its key; the check refuses a provider Harbor does not hand it.
    asyncio.run(Goose(logs_dir=tmp_path, model_name=model).run("hi", None, AgentContext()))
    command, env = ran[-1]
    assert "goose run --recipe" in command
    assert (env["GOOSE_PROVIDER"], env["GOOSE_MODEL"], env["OPENROUTER_API_KEY"]) == ("openrouter", "qwen/qwen3-coder:free", "sk-or-test")
    # Harbor writes the recipe through `<< 'EOF'`: an instruction holding that line (or Harbor's other delimiter) stays whole,
    # since PyYAML indents a quoted scalar's continuation lines.
    instruction = "first\nEOF\nINNEREOF\nlast"
    asyncio.run(Goose(logs_dir=tmp_path, model_name=model).run(instruction, None, AgentContext()))
    write = next(c for c, _ in reversed(ran) if "runtime-recipe.yaml << " in c)
    if os.name == "posix" and shutil.which("bash"):
        recipe = tmp_path / "recipe.yaml"
        subprocess.run(["bash", "-c", write.replace("~/runtime-recipe.yaml", str(recipe))], check=True)
        assert yaml.safe_load(recipe.read_text())["prompt"] == instruction
    assert agent_problem("goose", model, public) is None
    assert "calls only anthropic, databricks" in agent_problem("goose", "fireworks_ai/accounts/fireworks/models/qwen3", public)
    # Harbor 0.27 names Google's models `gemini`, and hands them to Goose as its `google`.
    assert agent_problem("goose", "gemini/gemini-2.5-flash", public) is None
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    asyncio.run(Goose(logs_dir=tmp_path, model_name="gemini/gemini-2.5-flash").run("hi", None, AgentContext()))
    assert ran[-1][1]["GOOSE_PROVIDER"] == "google"

    # Cline: the arena's `provider/model` goes as Cline's `provider:model-id`, and the agent keeps the arena's id.
    cline = ClineCli(logs_dir=tmp_path, model_name=model)
    env = [step.env for step in cline.create_run_agent_commands("hi") if step.env][-1]
    assert (env["PROVIDER"], env["MODELID"], env["API_KEY"]) == ("openrouter", "qwen/qwen3-coder:free", "sk-or-test")
    assert cline.model_name == model
    # Cline's own form (`provider:model-id`) goes as it is.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    cline.model_name = "anthropic:claude-haiku-4-5"
    env = [step.env for step in cline.create_run_agent_commands("hi") if step.env][-1]
    assert (env["PROVIDER"], env["MODELID"]) == ("anthropic", "claude-haiku-4-5")
    assert "names no provider" in agent_problem("cline-cli", "gpt-4o", public)
    assert "calls only anthropic" in agent_problem("cline-cli", "deepseek/deepseek-chat", public)

    # SWE-agent: the working directory, a git repository with its files committed, is SWE-agent's repository as it is.
    ran.clear()
    asyncio.run(harbor_agents.SweAgent(logs_dir=tmp_path, model_name=model).run("hi", None, AgentContext()))
    command = next(c for c, _ in ran if "sweagent run" in c)
    assert command.startswith(harbor_agents.SWE_GIT_INIT) and harbor_agents.SWE_REPO in command and "'--env.repo.path=$(pwd)'" not in command
    # SWE-agent runs only as root: an environment whose Dockerfile ends as another user is refused at check time.
    as_user = EnvironmentSpec(dockerfile="FROM python:3.12\nUSER root\nRUN true\nUSER app:app\n")
    assert "runs only as root" in agent_problem("swe-agent", model, as_user)
    for dockerfile in ("FROM python:3.12\nUSER 0\n", "FROM b AS build\nUSER app\nFROM python:3.12\nRUN true\n"):
        assert agent_problem("swe-agent", model, EnvironmentSpec(dockerfile=dockerfile)) is None, dockerfile
    # A Harbor whose command names another repository fails loudly, not silently uncommitted.
    with pytest.raises(RuntimeError, match="repository argument"):
        asyncio.run(harbor_agents.SweAgent(logs_dir=tmp_path, model_name=model).exec_as_agent(None, "sweagent run --env.repo.path=."))
    if os.name == "posix" and shutil.which("bash") and shutil.which("git"):
        bin_dir, app, empty = tmp_path / "bin", tmp_path / "app", tmp_path / "empty"
        for folder in (bin_dir, app, empty):
            folder.mkdir()
        (app / "hello.txt").write_text("hi\n")
        (bin_dir / "sweagent").write_text('#!/bin/sh\nprintf "%s\n" "$@"\n')
        for tool in bin_dir.iterdir():
            tool.chmod(0o755)
        script = command.replace("/logs/agent", str(tmp_path / "logs"))
        for _ in range(2):  # the second run finds the repository the first made
            out = subprocess.run(["bash", "-c", f'export PATH="{bin_dir}:$PATH"; {script}'], cwd=app, capture_output=True, text=True)
            assert out.returncode == 0, out.stderr
            assert "--env.repo.type=preexisting" in out.stdout and f"--env.repo.repo_name={app}" in out.stdout.splitlines()
        def git(*args):
            return subprocess.run(["git", *args], cwd=app, capture_output=True, text=True).stdout

        assert git("ls-files").split() == ["hello.txt"] and git("status", "--porcelain") == "" and len(git("log", "--oneline").splitlines()) == 1
        # SWE-agent's reset (`git restore .`) needs a file in the commit: an empty folder gets one.
        subprocess.run(["bash", "-c", f'export PATH="{bin_dir}:$PATH"; {script}'], cwd=empty, check=True, capture_output=True)
        assert subprocess.run(["git", "ls-files"], cwd=empty, capture_output=True, text=True).stdout.split() == [".gitkeep"]
        # With /testbed (here a stand-in), SWE-agent's repository is /testbed and the working directory is left alone.
        testbed, plain = tmp_path / "testbed", tmp_path / "plain"
        testbed.mkdir()
        plain.mkdir()
        out = subprocess.run(["bash", "-c", f'export PATH="{bin_dir}:$PATH"; {script.replace("/testbed", str(testbed))}'], cwd=plain, capture_output=True, text=True)
        assert f"--env.repo.repo_name={testbed}" in out.stdout.splitlines() and not (plain / ".git").exists()
        # A folder inside another repository becomes its own, so SWE-agent's reset stays in it.
        inner = app / "inner"
        inner.mkdir()
        (inner / "task.txt").write_text("x")
        subprocess.run(["bash", "-c", f'export PATH="{bin_dir}:$PATH"; {script}'], cwd=inner, check=True, capture_output=True)
        assert subprocess.run(["git", "ls-files"], cwd=inner, capture_output=True, text=True).stdout.split() == ["task.txt"]

    # `run_trial` runs the engine's class for each, under Harbor's name.
    seen = {}

    class Ran:
        def add_hook(self, event, hook):
            pass

        async def run(self):
            return "result"

    async def create(config):
        seen["config"] = config
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "sandbox", lambda name=None: "docker")
    (tmp_path / "task").mkdir()
    for agent, cls in (("goose", Goose), ("swe-agent", harbor_agents.SweAgent), ("cline-cli", ClineCli), ("opencode", harbor_agents.OpenCode)):
        asyncio.run(harbor_program.run_trial(tmp_path / "task", tmp_path / "trials", "t", agent, model))
        # The engine's class, under the one that writes down the version it ran.
        assert issubclass(AgentFactory.get_agent_class_from_config(seen["config"].agent), cls) and cls.name() == agent


# Recorded by pi: lines 746 to 751 of packages/coding-agent/test/fixtures/large-session.jsonl in pi v1.6.0 (MIT), after its
# header, moved to the session format pi 1.6 writes (version 3: each entry an `id` and its `parentId`), as pi migrates them.
PI_SESSION = [
    {'type': 'session', 'id': 'd703a1a9-1b7b-4fb1-b512-c9738b1fe617', 'timestamp': '2025-11-20T23:33:50.805Z', 'cwd': '/Users/badlogic/workspaces/pi-mono', 'provider': 'anthropic', 'modelId': 'claude-sonnet-4-5', 'thinkingLevel': 'off', 'version': 3},
    {'type': 'message', 'id': 'a1b2c3d4', 'parentId': None, 'timestamp': '2025-11-21T01:33:30.786Z', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': 'delete the file'}], 'timestamp': 1763688810764}},
    {'type': 'message', 'id': 'b2c3d4e5', 'parentId': 'a1b2c3d4', 'timestamp': '2025-11-21T01:33:37.208Z', 'message': {'role': 'assistant', 'content': [{'type': 'toolCall', 'id': 'toolu_01Kh71uh1ch6ko73QcHPuPAJ', 'name': 'bash', 'arguments': {'command': 'rm ~/.pi/agent/themes/test.json'}}], 'api': 'anthropic-messages', 'provider': 'anthropic', 'model': 'claude-sonnet-4-5', 'usage': {'input': 3, 'output': 61, 'cacheRead': 0, 'cacheWrite': 135129, 'cost': {'input': 9e-06, 'output': 0.000915, 'cacheRead': 0, 'cacheWrite': 0.50673375, 'total': 0.50765775}}, 'stopReason': 'toolUse', 'timestamp': 1763688810766}},
    {'type': 'message', 'id': 'c3d4e5f6', 'parentId': 'b2c3d4e5', 'timestamp': '2025-11-21T01:33:37.225Z', 'message': {'role': 'toolResult', 'toolCallId': 'toolu_01Kh71uh1ch6ko73QcHPuPAJ', 'toolName': 'bash', 'content': [{'type': 'text', 'text': '(no output)'}], 'isError': False, 'timestamp': 1763688817218}},
    {'type': 'message', 'id': 'd4e5f6a7', 'parentId': 'c3d4e5f6', 'timestamp': '2025-11-21T01:33:40.875Z', 'message': {'role': 'assistant', 'content': [{'type': 'toolCall', 'id': 'toolu_013q2kM3qFk8PAXFhBqsj3t3', 'name': 'bash', 'arguments': {'command': 'ls ~/.pi/agent/themes/'}}], 'api': 'anthropic-messages', 'provider': 'anthropic', 'model': 'claude-sonnet-4-5', 'usage': {'input': 5, 'output': 58, 'cacheRead': 135129, 'cacheWrite': 74, 'cost': {'input': 1.5e-05, 'output': 0.00087, 'cacheRead': 0.0405387, 'cacheWrite': 0.0002775, 'total': 0.041701199999999994}}, 'stopReason': 'toolUse', 'timestamp': 1763688817218}},
    {'type': 'message', 'id': 'e5f6a7b8', 'parentId': 'd4e5f6a7', 'timestamp': '2025-11-21T01:33:40.901Z', 'message': {'role': 'toolResult', 'toolCallId': 'toolu_013q2kM3qFk8PAXFhBqsj3t3', 'toolName': 'bash', 'content': [{'type': 'text', 'text': '(no output)'}], 'isError': False, 'timestamp': 1763688820896}},
    {'type': 'message', 'id': 'f6a7b8c9', 'parentId': 'e5f6a7b8', 'timestamp': '2025-11-21T01:33:45.787Z', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Done! The `test.json` theme file has been deleted. If you had it selected when it was deleted, Pi should have automatically fallen back to the dark theme and logged: `[theme] Theme file deleted, falling back to dark theme`'}], 'api': 'anthropic-messages', 'provider': 'anthropic', 'model': 'claude-sonnet-4-5', 'usage': {'input': 4, 'output': 54, 'cacheRead': 135203, 'cacheWrite': 73, 'cost': {'input': 1.2e-05, 'output': 0.0008100000000000001, 'cacheRead': 0.0405609, 'cacheWrite': 0.00027375, 'total': 0.04165665}}, 'stopReason': 'stop', 'timestamp': 1763688820896}},
]


def _pi_trial(tmp_path, events, output=""):
    """A pi trial's folder after Harbor's own pi agent turned its session into `trajectory.json`, as it does after a run."""
    from harbor.agents.installed.pi import Pi
    from harbor.models.agent.context import AgentContext

    logs = tmp_path / "trial" / "agent"
    (logs / "pi" / "sessions").mkdir(parents=True)
    (logs / "pi" / "sessions" / "session.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (logs / "pi.txt").write_text(output)
    Pi(logs_dir=logs, model_name="anthropic/claude-sonnet-4-5").populate_context_post_run(AgentContext())
    return tmp_path / "trial"


def test_a_recorded_pi_session_reads_as_its_trajectory_and_last_word(tmp_path):
    from types import SimpleNamespace

    from openarena.harbor import find_trajectory, trajectory_messages
    from openarena.programs.harbor_program import prediction, run_error

    trial = _pi_trial(tmp_path, PI_SESSION)
    messages = trajectory_messages(find_trajectory(trial / "agent"))
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["function"] == {"name": "bash", "arguments": {"command": "rm ~/.pi/agent/themes/test.json"}}
    predicted = prediction(trial, SimpleNamespace(exception_info=None))
    assert predicted["agent"]["name"] == "pi" and predicted["answer"].startswith("Done! The `test.json` theme file has been deleted.")
    assert run_error(predicted, trial / "agent") is None


def test_hermes_sends_openrouter_its_own_model_id(monkeypatch, tmp_path):
    # Harbor 0.27's own `run`, its commands recorded: an `openrouter/` id reaches Hermes as `--provider openrouter` and the
    # model without the prefix, in the flag and the config alike (Hermes v0.23.4 passes a `vendor/model` to OpenRouter as it
    # is); a native id goes as Harbor writes it. It patches Harbor's internals (`_exec`): a Harbor bump may break it.
    import asyncio
    import types

    from harbor.models.agent.context import AgentContext
    from openarena.harbor_hermes import Hermes

    sent = []

    async def record(self, environment, command, **kwargs):
        sent.append(command)
        return types.SimpleNamespace(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(Hermes, "_exec", record)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    asyncio.run(Hermes(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5").run("hi", None, AgentContext()))
    every = chr(10).join(sent)
    assert "--model anthropic/claude-haiku-4.5" in every and "model: anthropic/claude-haiku-4.5" in every
    assert "openrouter/anthropic" not in every and "--provider openrouter" in every
    # The route stays OpenRouter's even with the vendor's own key in the arena: the id names OpenRouter, Harbor routes it there.
    sent.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    asyncio.run(Hermes(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5").run("hi", None, AgentContext()))
    every = chr(10).join(sent)
    assert "--model anthropic/claude-haiku-4.5" in every and "--provider openrouter" in every and "sk-ant-test" not in every
    # An id PyYAML quotes in the config (it holds `: `): the prefix goes there too, not only from the flag.
    sent.clear()
    quoted = "openrouter/acme/model: free"
    asyncio.run(Hermes(logs_dir=tmp_path, model_name=quoted).run("hi", None, AgentContext()))
    every = chr(10).join(sent)
    assert "openrouter/" not in every and "acme/model: free" in every
    # An OpenAI id with its key: native, as Harbor writes it.
    sent.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    asyncio.run(Hermes(logs_dir=tmp_path, model_name="openai/gpt-4.1-mini").run("hi", None, AgentContext()))
    assert "--model gpt-4.1-mini" in chr(10).join(sent) and "--provider openai-api" in chr(10).join(sent)
    # A native id with its key: Harbor's own routing, untouched.
    sent.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    asyncio.run(Hermes(logs_dir=tmp_path, model_name="anthropic/claude-haiku-4.5").run("hi", None, AgentContext()))
    assert "--model claude-haiku-4.5" in chr(10).join(sent) and "--provider anthropic" in chr(10).join(sent)


def test_hermes_already_in_the_image_is_linked_not_installed(monkeypatch, tmp_path):
    # It patches Harbor's internals (`_exec`, `ensure_system_dependencies`): a Harbor bump may break it.
    import asyncio
    import types

    from openarena.harbor_hermes import FOUND, IMAGE, Hermes

    def image(says: str):
        sent = []

        async def sandbox(self, environment, command, **kwargs):
            sent.append(command)
            return types.SimpleNamespace(stdout=says if command == FOUND else "0", stderr="", return_code=0)

        monkeypatch.setattr(Hermes, "_exec", sandbox)
        return sent

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(Hermes, "ensure_system_dependencies", nothing)
    # The image's Hermes is the pinned release: one command links it where Harbor's run looks and checks it.
    sent = image("Hermes Agent v0.23.4 (2026.9.24) · stable · local 8fc037444731")
    asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    assert len(sent) == 2 and 'ln -s "$HERMES_HOME" /tmp/hermes' in sent[1] and f"HERMES_HOME={IMAGE}" in sent[1]
    assert "install.sh" not in "".join(sent) and "hermes sessions list" in sent[1]
    # Another release in the image, none at all, or a version the trial asks for that is not the image's: installed as ever.
    for says, version in (("Hermes Agent v0.23.3 (2026.9.18)", None), ("", None), ("Hermes Agent v0.23.4 (2026.9.24)", "main")):
        sent = image(says)
        asyncio.run(Hermes(logs_dir=tmp_path, version=version).install(None))
        assert "install.sh" in sent[1], (says, version)
    # `v0.23.4` is not `v0.23.41`: a whole version only.
    sent = image("Hermes Agent v0.23.41 (2027.1.1)")
    asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    assert "install.sh" in sent[1]

    if os.name == "posix" and shutil.which("bash"):
        # The probe runs in any sandbox and never fails the setup: no image install, no output, exit 0.
        done = subprocess.run(["bash", "-c", FOUND], capture_output=True, text=True)
        assert done.returncode == 0 and done.stdout == ""
        # With an image install of the user's own (here a folder and a `hermes` that says its release), it says the release.
        image_dir, bin_dir = tmp_path / "image", tmp_path / "bin"
        (image_dir / "hermes-agent").mkdir(parents=True)
        bin_dir.mkdir()
        (bin_dir / "hermes").write_text('#!/bin/sh\necho "Hermes Agent v0.23.4 (2026.9.24) home=$HERMES_HOME"\necho second line\n')
        (bin_dir / "hermes").chmod(0o755)
        probe = FOUND.replace(IMAGE, str(image_dir)).replace('PATH="/usr/local/bin:$PATH"', f'PATH="{bin_dir}:$PATH"')
        done = subprocess.run(["bash", "-c", probe], capture_output=True, text=True)
        assert done.returncode == 0 and done.stdout.strip() == f"Hermes Agent v0.23.4 (2026.9.24) home={image_dir}"


def test_hermes_asks_about_its_installer_until_a_poll_says_it_ended(monkeypatch, tmp_path):
    # It patches Harbor's internals (`_exec`, `ensure_system_dependencies`): a Harbor bump may break it.
    import asyncio
    import types

    from openarena import harbor_hermes
    from openarena.harbor_hermes import ASK, Hermes, asked

    # Only a poll's last line counts (a login shell may print before it), and only an exit code, `running` or `gone`.
    assert asked("Welcome to the sandbox\nrunning") == "running" and asked("motd\n0\n") == "0" and asked("gone") == "gone"
    assert asked("bash: warning: setlocale") is None and asked("") is None and asked(None) is None

    def answers(*said):
        sent, script = [], list(said)

        async def sandbox(self, environment, command, **kwargs):
            sent.append(command)
            if command != ASK:
                return types.SimpleNamespace(stdout="", stderr="", return_code=0)
            out = script.pop(0)
            if isinstance(out, Exception):
                raise out
            return types.SimpleNamespace(stdout=out, stderr="", return_code=0)

        monkeypatch.setattr(Hermes, "_exec", sandbox)
        return sent

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(Hermes, "ensure_system_dependencies", nothing)
    monkeypatch.setattr(harbor_hermes, "POLL", 0)
    # Noise and a poll that said nothing it knows are asked again, not taken for an end.
    sent = answers("motd\nrunning", "bash: warning: setlocale", "motd\n1")
    asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    assert sent.count(ASK) == 3 and "hermes sessions list" in sent[-1]
    # One poll the sandbox did not answer is retried; `ASK_TRIES` in a row end the install with the error.
    sent = answers(RuntimeError("Command failed (exit 255)"), "0")
    asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    assert sent.count(ASK) == 2
    answers(*[RuntimeError("Command failed (exit 255)")] * harbor_hermes.ASK_TRIES)
    with pytest.raises(RuntimeError, match="exit 255"):
        asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    # A stuck poll does not outlive the setup: the install's own deadline ends the asking.
    monkeypatch.setattr(Hermes, "DEFAULT_SETUP_TIMEOUT_SEC", 0)
    sent = answers()
    asyncio.run(Hermes(logs_dir=tmp_path).install(None))
    assert sent.count(ASK) == 0 and "stopped without an exit code" in sent[-1]

    if os.name == "posix" and shutil.which("sh"):
        # The poll is POSIX: under `sh` (dash on Debian images) as under bash. With nothing started, it says `gone`;
        # with an exit code written, that code; with a live process and no code yet, `running`.
        home = tmp_path / "home"
        home.mkdir()
        env = {**os.environ, "HOME": str(home)}
        for shell in ("sh", "bash"):
            assert subprocess.run([shell, "-c", ASK], capture_output=True, text=True, env=env).stdout.strip() == "gone"
        (home / ".hermes-install.pid").write_text(str(os.getpid()))
        assert subprocess.run(["sh", "-c", ASK], capture_output=True, text=True, env=env).stdout.strip() == "running"
        (home / ".hermes-install.rc").write_text("1\n")
        assert subprocess.run(["sh", "-c", ASK], capture_output=True, text=True, env=env).stdout.strip() == "1"


def test_swe_agent_gives_its_venv_a_pip_for_its_tools(monkeypatch, tmp_path):
    # It patches Harbor's internals (`exec_as_root`, `exec_as_agent`, `ensure_system_dependencies`): a Harbor bump may break it.
    import asyncio

    from harbor.agents.installed.base import BaseInstalledAgent
    from openarena import harbor_agents

    ran = []

    async def record(self, environment, command, **kwargs):
        ran.append(command)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(BaseInstalledAgent, "exec_as_root", record)
    monkeypatch.setattr(BaseInstalledAgent, "exec_as_agent", record)
    monkeypatch.setattr(BaseInstalledAgent, "ensure_system_dependencies", nothing)
    asyncio.run(harbor_agents.SweAgent(logs_dir=tmp_path, model_name="openrouter/x/y").install(None))
    # After Harbor's venv exists, pip goes into it: the tools' bare `pip` then installs where their `python3` runs, on
    # Python 3.12, whatever Python the task image has (tree-sitter-languages has no wheel for 3.13).
    venv = next(i for i, c in enumerate(ran) if "uv venv /opt/sweagent-venv" in c)
    assert ran[-1] == harbor_agents.SWE_VENV_PIP and venv < len(ran) - 1
    assert "--python /opt/sweagent-venv/bin/python pip" in ran[-1]


def test_swe_agent_counts_its_usage_and_reads_its_version(monkeypatch, tmp_path):
    # SWE-agent 1.1.0's trajectory: its usage under `info.model_stats`, as a staging trial of 18 steps wrote it.
    from harbor.models.agent.context import AgentContext
    from openarena import harbor_agents
    from openarena.lookups import prices

    agent = harbor_agents.SweAgent(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5")
    assert "m.version('sweagent')" in agent.get_version_command() and "python3" in agent.get_version_command()
    assert agent.parse_version("1.1.0") == "1.1.0"
    traj = tmp_path / "swe-agent.trajectory.json"
    asked = []

    def price(model):
        asked.append(model)
        return prices.Price(1e-06, 5e-06, "openrouter")

    monkeypatch.setattr(prices, "model_price", price)
    harbor_agents._PRICES.clear()

    def read(info) -> tuple:
        traj.write_text(info if isinstance(info, str) else json.dumps({"info": info}))
        context = AgentContext()
        agent.populate_context_post_run(context)
        return context.n_input_tokens, context.n_output_tokens, context.cost_usd

    # SWE-agent's own cost when it has one; its tokens at the arena's price when it wrote 0, never both.
    assert read({"model_stats": {"instance_cost": 0.0312, "tokens_sent": 28541, "tokens_received": 1210}}) == (28541, 1210, 0.0312)
    assert asked == []
    tokens_in, tokens_out, cost = read({"model_stats": {"instance_cost": 0, "tokens_sent": 28541, "tokens_received": 1210}})
    assert (tokens_in, tokens_out) == (28541, 1210) and cost == pytest.approx(28541e-06 + 1210 * 5e-06)
    assert asked == ["openrouter/anthropic/claude-haiku-4.5"]
    # A trajectory that says it Harbor's way keeps Harbor's numbers.
    assert read({"input_tokens": 5, "output_tokens": 6, "total_cost": 0.5, "model_stats": {"tokens_sent": 9}}) == (5, 6, 0.5)
    # Nothing reported stays unknown: no model_stats, a trajectory cut short, numbers that are not numbers, no file at all.
    assert read({"exit_status": "submitted"}) == (None, None, None)
    assert read('{"info": {"model_stats": {"tokens_se') == (None, None, None)
    assert read({"model_stats": {"tokens_sent": "many", "tokens_received": True, "instance_cost": -1}}) == (None, None, None)
    assert read({"model_stats": ["not", "a", "dict"]}) == (None, None, None)
    assert read({"model_stats": {"tokens_sent": float("inf"), "tokens_received": 3}}) == (None, 3, None)
    assert agent.parse_version("Traceback (most recent call last):\n  ModuleNotFoundError: x") == ""
    # Two trajectories (a retried run): the newest is read, and Harbor's assert never reaches the trial.
    out = tmp_path / "swe-agent-output"
    (out / "a").mkdir(parents=True)
    (out / "b").mkdir()
    (out / "a" / "x.traj").write_text(json.dumps({"info": {"model_stats": {"tokens_sent": 1, "tokens_received": 1}}}))
    (out / "b" / "y.traj").write_text(json.dumps({"info": {"model_stats": {"tokens_sent": 7, "tokens_received": 8}}}))
    os.utime(out / "a" / "x.traj", (1, 1))
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (7, 8)
    shutil.rmtree(out)
    # A price that could not be read now is asked again later, never kept: OpenRouter back, the cost is there.
    harbor_agents._PRICES.clear()
    monkeypatch.setattr(prices, "model_price", lambda model: None)
    assert read({"model_stats": {"instance_cost": 0, "tokens_sent": 10, "tokens_received": 2}}) == (10, 2, None)
    monkeypatch.setattr(prices, "model_price", price)
    assert read({"model_stats": {"instance_cost": 0, "tokens_sent": 10, "tokens_received": 2}})[2] == pytest.approx(2e-05)
    traj.unlink()
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens, context.cost_usd) == (None, None, None)
    # No whole price anywhere: the tokens are kept and the cost stays unknown, not 0.
    monkeypatch.setattr(prices, "model_price", lambda model: None)
    harbor_agents._PRICES.clear()
    assert read({"model_stats": {"instance_cost": 0, "tokens_sent": 10, "tokens_received": 2}}) == (10, 2, None)


# Recorded by Hermes v0.23.4 on staging (2026-11-30, trial rv-h8-hermes/2, claude-haiku-4.5 on one GSM8K row): its
# `hermes sessions export` record, the long fields (system prompt, tool list, timings) and the script's body left out.
HERMES_SESSION = {
    'id': 'local-b9d10988b6990e397d5f7c07acb27be6441d4cb6e9f369aa205ac48ef78b3bcc', 'source': 'oneshot', 'model': 'anthropic/claude-haiku-4.5',
    'end_reason': 'cli_close', 'message_count': 4, 'tool_call_count': 1, 'api_call_count': 2,
    'input_tokens': 15, 'output_tokens': 467, 'cache_read_tokens': 9744, 'cache_write_tokens': 10306, 'reasoning_tokens': 160,
    'billing_provider': 'openrouter', 'estimated_cost_usd': 0.0162069, 'actual_cost_usd': None, 'cost_status': 'estimated',
    'cost_source': 'provider_models_api',
    'messages': [
        {'id': 1, 'role': 'user', 'content': 'Solve the math problem. [...] write your final answer, and nothing else, to the file /app/answer.txt.\n', 'tool_calls': None, 'finish_reason': None},
        {'id': 2, 'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'toolu_bdrk_01MQP245grZaaahtxDsZ8994', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"command": "python3 << EOF\\n[...]\\nEOF\\n"}'}}], 'finish_reason': 'tool_calls'},
        {'id': 3, 'role': 'tool', 'content': '{"output": "[...] Answer written to /app/answer.txt: 18", "exit_code": 0, "error": null}', 'tool_call_id': 'toolu_bdrk_01MQP245grZaaahtxDsZ8994', 'tool_name': 'terminal'},
        {'id': 4, 'role': 'assistant', 'content': '18', 'tool_calls': None, 'finish_reason': 'stop'},
    ],
}


def test_hermes_counts_the_usage_its_session_records(monkeypatch, tmp_path):
    # Harbor read 0 tokens and no cost off this trial: Hermes keeps its usage on the session, not on each message.
    from harbor.models.agent.context import AgentContext
    from openarena import harbor_agents
    from openarena.harbor_hermes import Hermes
    from openarena.lookups import prices

    agent = Hermes(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5")
    monkeypatch.setattr(prices, "model_price", lambda model: prices.Price(1e-06, 5e-06, "openrouter"))
    harbor_agents._PRICES.clear()

    def read(*records) -> tuple:
        (tmp_path / "hermes-session.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        context = AgentContext()
        agent.populate_context_post_run(context)
        return context.n_input_tokens, context.n_cache_tokens, context.n_output_tokens, context.cost_usd

    # Input with the cache read and written, as Harbor counts it; Hermes's own estimate, which is Haiku 4.5's list price.
    assert read(HERMES_SESSION) == (15 + 9744 + 10306, 9744, 467, 0.0162069)
    assert (tmp_path / "trajectory.json").exists()  # Harbor's trajectory is still written
    # Two sessions in the export: both counted. A provider's actual cost wins over the estimate.
    assert read(HERMES_SESSION, {**HERMES_SESSION, "actual_cost_usd": 0.02})[::2] == (2 * 20065, 2 * 467)
    assert read({**HERMES_SESSION, "actual_cost_usd": 0.02})[3] == 0.02
    # No price Hermes knew (0 or none): its fresh input and output at the arena's price, the cache left out.
    cost = read({**HERMES_SESSION, "estimated_cost_usd": 0, "cost_status": "unknown"})[3]
    assert cost == pytest.approx(15e-06 + 467 * 5e-06)
    monkeypatch.setattr(prices, "model_price", lambda model: None)
    harbor_agents._PRICES.clear()
    assert read({**HERMES_SESSION, "estimated_cost_usd": None})[3] is None
    # Nothing recorded stays unknown, never made up: no usage fields, numbers that are not numbers, no export at all.
    assert read({"id": "s", "messages": []}) == (None, None, None, None)
    assert read({**HERMES_SESSION, "input_tokens": "many", "output_tokens": -1, "estimated_cost_usd": None})[::2] == (None, None)
    (tmp_path / "hermes-session.jsonl").unlink()
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens, context.cost_usd) == (None, None, None)


def test_hermes_counts_its_subagents_and_auxiliary_calls(monkeypatch, tmp_path):
    # Hermes's database, as the run copies it: the session export leaves out a subagent's session and the auxiliary calls.
    import asyncio
    import sqlite3

    from harbor.agents.installed.hermes import Hermes as HarborHermes
    from harbor.models.agent.context import AgentContext
    from openarena.harbor_hermes import COPY_STATE, STATE, USAGE, Hermes

    (tmp_path / STATE).mkdir()
    db = sqlite3.connect(tmp_path / STATE / "state.db")
    db.execute(f"CREATE TABLE sessions (id, source, {USAGE})")
    db.execute(f"CREATE TABLE session_model_usage (session_id, task, {USAGE})")
    run = [HERMES_SESSION[k] for k in USAGE.split(", ")]
    db.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        ("run", "oneshot", *run),
        ("child", "subagent", 100, 50, 0, 0, 0.0004, None),
        ("placeholder", "unknown", 0, 0, 0, 0, 0, None),  # no call: left out, and its 0 cost with it
    ])
    db.executemany("INSERT INTO session_model_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
        ("run", "", *run),  # the run's own calls again, per model: not counted twice
        ("run", "compression", 1000, 200, 0, 0, 0.002, None),
    ])
    db.commit()
    db.close()
    agent = Hermes(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5")
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_cache_tokens, context.n_output_tokens) == (20065 + 100 + 1000, 9744, 467 + 50 + 200)
    assert context.cost_usd == pytest.approx(0.0162069 + 0.0004 + 0.002)

    # The run copies the database after Hermes ends, even when the run failed.
    commands = []

    async def failed(*args):
        raise RuntimeError("the run timed out")

    async def record(self, environment, command, **kwargs):
        commands.append(command)

    monkeypatch.setattr(HarborHermes, "run", failed)
    monkeypatch.setattr(Hermes, "exec_as_agent", record)
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(agent.run("solve it", None, AgentContext()))
    assert commands == [COPY_STATE]


def test_a_pi_run_that_ended_on_an_error_did_not_answer_whatever_its_exit_code(tmp_path):
    from types import SimpleNamespace

    from openarena.programs.harbor_program import COLLECTED_ANSWER, prediction, run_error

    failed = {"role": "assistant", "content": [], "api": "anthropic-messages", "provider": "anthropic", "model": "claude-sonnet-4-5",
              "stopReason": "error", "errorMessage": "401 invalid x-api-key", "timestamp": 1763688820896}
    events = [*PI_SESSION[:2], {"type": "message", "id": "b2c3d4e5", "parentId": "a1b2c3d4", "timestamp": "2025-11-21T01:33:37.208Z", "message": failed}]
    # pi's JSON events, as Harbor tees them into pi.txt; pi exits 0 all the same.
    output = json.dumps({"type": "message_end", "message": failed}) + "\n" + json.dumps({"type": "agent_settled", "aborted": False}) + "\n"
    trial = _pi_trial(tmp_path, events, output)
    with pytest.raises(ValueError, match="the agent's last model call failed: 401 invalid x-api-key"):
        prediction(trial, SimpleNamespace(exception_info=None))
    # No model call went through, so the agent did nothing a task folder's own tests could score either.
    with pytest.raises(ValueError, match="the agent's last model call failed: 401 invalid x-api-key"):
        prediction(trial, SimpleNamespace(exception_info=None), verified=True)
    # The model's own error says why, not what Harbor met afterwards.
    after = SimpleNamespace(exception_info=SimpleNamespace(exception_type="VerifierTimeoutError", exception_message="too slow"))
    with pytest.raises(ValueError, match="^the agent's last model call failed: 401 invalid x-api-key$"):
        prediction(trial, after, verified=True)
    # After a call that went through, a task folder's own tests score what the agent did in the sandbox, answer or not.
    later = {"type": "message", "id": "d4e5f6a7", "parentId": "c3d4e5f6", "timestamp": "2025-11-21T01:33:40.875Z", "message": failed}
    worked = _pi_trial(tmp_path / "worked", [*PI_SESSION[:4], later], output)
    assert prediction(worked, SimpleNamespace(exception_info=None), verified=True)["answer"] == ""
    with pytest.raises(ValueError, match="the agent's last model call failed"):
        prediction(worked, SimpleNamespace(exception_info=None))
    # A log that cannot be read leaves the trajectory's own word.
    (trial / "agent" / "pi.txt").unlink()
    (trial / "agent" / "pi.txt").mkdir()
    assert run_error(json.loads((trial / "agent" / "trajectory.json").read_text()), trial / "agent") == "the agent's last model call failed"
    (trial / "agent" / "pi.txt").rmdir()
    (trial / "agent" / "pi.txt").write_text(output)
    # What it wrote before the error is still its answer, scored; the error goes to the trial's line.
    (trial / "verifier").mkdir()
    (trial / "verifier" / COLLECTED_ANSWER).write_text("4\n")
    predicted = prediction(trial, SimpleNamespace(exception_info=None), "/app/answer.txt")
    assert predicted["answer"] == "4"
    assert run_error(predicted, trial / "agent") == "the agent's last model call failed: 401 invalid x-api-key"


def _stepless_trial(folder, exception=None, tokens=None, rewards=None):
    """A trial whose trajectory holds the instruction alone, as Terminus 2 leaves it before its first step, and its result."""
    from types import SimpleNamespace

    logs = folder / "agent"
    logs.mkdir(parents=True)
    (logs / "trajectory.json").write_text(json.dumps({**_trajectory(), "steps": _trajectory()["steps"][:1]}))
    return folder, SimpleNamespace(
        exception_info=SimpleNamespace(exception_type=exception, exception_message="it stopped") if exception else None,
        agent_result=SimpleNamespace(n_input_tokens=tokens, n_output_tokens=tokens, cost_usd=None),
        verifier_result=SimpleNamespace(rewards=rewards) if rewards else None,
    )


def test_a_trial_with_no_step_fails_only_when_no_model_call_went_through(tmp_path):
    from openarena.programs.harbor_program import prediction

    # Terminus 2 records a step once its reply's commands ran: a time limit that ran out in the first commands leaves
    # the instruction alone, tokens spent, and Harbor's verifier still scores what those commands did.
    trial, result = _stepless_trial(tmp_path / "worked", "AgentTimeoutError", tokens=380, rewards={"reward": 1.0})
    assert prediction(trial, result, verified=True)["rewards"] == {"reward": 1.0}
    # A time limit before the first reply is an unfinished trial like any other: scored, not failed.
    trial, result = _stepless_trial(tmp_path / "slow", "AgentTimeoutError", tokens=0)
    assert prediction(trial, result)["answer"] == ""
    # Tokens spent, then the trial broke: the model spoke, and what it did is scored.
    trial, result = _stepless_trial(tmp_path / "broke", "RuntimeError", tokens=12, rewards={"reward": 0.5})
    assert prediction(trial, result, verified=True)["rewards"] == {"reward": 0.5}
    # Nothing the trial knows of went wrong: an empty answer, scored.
    trial, result = _stepless_trial(tmp_path / "quiet")
    assert prediction(trial, result)["answer"] == ""
    # The call raised before any token came back, whether the agent counts none or reports none: the model never answered.
    for tokens in (0, None):
        trial, result = _stepless_trial(tmp_path / f"refused-{tokens}", "BadRequestError", tokens=tokens, rewards={"reward": 1.0})
        with pytest.raises(ValueError, match="^BadRequestError: it stopped$"):
            prediction(trial, result, verified=True)


def test_a_trial_without_a_trajectory_says_what_the_agent_printed(tmp_path):
    from types import SimpleNamespace

    from openarena.programs.harbor_program import prediction

    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    (logs / "pi.txt").write_text('Unknown provider "nebius". Use --list-models to see available providers/models.\n')
    with pytest.raises(ValueError, match='left no trajectory: the agent\'s output ends: Unknown provider "nebius"'):
        prediction(tmp_path / "trial", SimpleNamespace(exception_info=None))


def test_pi_calls_only_the_providers_it_knows_and_takes_the_reasoning_effort(monkeypatch):
    from openarena.config import HarborBlock
    from openarena.harbor import agent_problem, agents

    for env in [e for e in os.environ if e.endswith(("_BASE_URL", "_API_BASE"))]:
        monkeypatch.delenv(env)
    assert HarborBlock(agent="pi").agent == "pi"
    pi = next(a for a in agents() if a["name"] == "pi")
    assert pi == {"name": "pi", "runs": "sandbox", "provider": None, "providers": pi["providers"], "params": ["reasoning_effort"], "version": AGENT_VERSIONS["pi"]}
    # Harbor hands pi `gemini` for a `google/` or `gemini/` id, a name pi does not know: neither is offered.
    assert {"anthropic", "openai", "openrouter"} <= set(pi["providers"]) and not {"google", "gemini"} & set(pi["providers"])
    assert all(agent_problem("pi", f"{p}/m", None) is None for p in pi["providers"])
    # pi's `thinking` answers to `reasoning_effort` too; the rest it does not take.
    assert agent_kwargs("pi", {"reasoning_effort": "high", "temperature": 0.2}) == {"reasoning_effort": "high"}
    assert agent_kwargs("pi", {"reasoning_effort": "disable"}) == {"reasoning_effort": "off"}
    public = EnvironmentSpec(docker_image="x")
    for model in ("openrouter/qwen/qwen3-vl-8b-instruct", "openai/gpt-4.1-mini", "together_ai/x/y"):
        assert agent_problem("pi", model, public) is None, model
    # Harbor 0.27 names Google's models `gemini` (it named them `google` before 0.25), which pi does not know.
    assert "knows no provider 'gemini'" in agent_problem("pi", "gemini/gemini-2.5-flash", public)
    assert "knows no provider 'nebius'" in agent_problem("pi", "nebius/meta-llama/x", public)
    assert "knows no provider 'fireworks_ai'" in agent_problem("pi", "fireworks_ai/accounts/x", public)
    assert "names no provider" in agent_problem("pi", "gpt-4o", public)
    assert "cannot reach 'hosted_vllm/x'" in agent_problem("pi", "hosted_vllm/x", public)
    # Harbor reads the first of OPENAI_BASE_URL and OPENAI_API_BASE that is set: a blank one is no endpoint, and hides the other.
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    assert agent_problem("pi", "openai/gpt-4.1-mini", public) is None
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    assert "custom endpoint OPENAI_BASE_URL sets" in agent_problem("pi", "openai/gpt-4.1-mini", public)


def test_a_sandbox_provider_refuses_what_it_cannot_give():
    from openarena.harbor import environment_problems, sandbox_capabilities

    assert sandbox_capabilities("e2b") == {"installed": True, "gpus": False, "no_network": True, "allowlist": True}
    assert environment_problems(EnvironmentSpec(docker_image="x", gpus=1), "e2b") == ["e2b sandboxes have no GPUs, and the environment asks for 1"]
    assert environment_problems(EnvironmentSpec(docker_image="x", network_mode="allowlist", allowed_hosts=["pypi.org"]), "e2b") == []
    # Docker decides per host: nothing refused up front.
    assert environment_problems(EnvironmentSpec(docker_image="x", gpus=1), "docker") == []


def test_a_provider_is_installed_only_when_its_sdk_imports(monkeypatch):
    import importlib.machinery
    import sys
    import types

    import harbor.environments.e2b
    from openarena.harbor import environment_problems, sandbox_capabilities, sandbox_not_installed

    # E2B's SDK comes with the engine; Docker needs none.
    assert sandbox_capabilities("e2b")["installed"] and sandbox_capabilities("docker")["installed"]
    # Harbor loads its E2B module without the SDK and records the failed import as `_HAS_E2B`.
    monkeypatch.setattr(harbor.environments.e2b, "_HAS_E2B", False)
    assert sandbox_capabilities("e2b")["installed"] is False
    assert environment_problems(EnvironmentSpec(docker_image="x"), "e2b") == ["e2b's SDK is not installed (pip install 'harbor[e2b]')"]
    # Harbor's Kubernetes module imports its SDK as it loads: without it, the module itself fails, and the reason is kept.
    monkeypatch.delitem(sys.modules, "harbor.environments.ack", raising=False)
    monkeypatch.setitem(sys.modules, "kubernetes", None)
    assert sandbox_capabilities("ack")["installed"] is False
    assert sandbox_not_installed("ack").startswith("ack cannot be loaded: ") and "kubernetes" in sandbox_not_installed("ack")
    # cua-cloud imports its SDK only once a sandbox starts: there, missing, or a stub with no spec to tell.
    sdk = types.ModuleType("cua_train")
    sdk.__spec__ = importlib.machinery.ModuleSpec("cua_train", None)
    monkeypatch.setitem(sys.modules, "cua_train", sdk)
    assert sandbox_capabilities("cua-cloud")["installed"] is True
    monkeypatch.setitem(sys.modules, "cua_train", None)
    assert sandbox_not_installed("cua-cloud") == "cua-cloud's SDK is not installed (pip install 'harbor[cua]')"
    monkeypatch.setitem(sys.modules, "cua_train", types.ModuleType("cua_train"))
    assert sandbox_capabilities("cua-cloud")["installed"] is False
    # A provider Harbor does not have.
    assert sandbox_capabilities("nope")["installed"] is False
    assert "'nope' is not a valid EnvironmentType" in sandbox_not_installed("nope")


def test_an_environment_on_a_provider_without_its_sdk_says_so(monkeypatch):
    import harbor.environments.e2b
    from openarena.harbor import environment_problems
    from openarena.programs import harbor_program

    # The environment names E2B, whose key is set but whose SDK is missing.
    spec = EnvironmentSpec(docker_image="x", sandbox="e2b")
    monkeypatch.setattr(harbor.environments.e2b, "_HAS_E2B", False)
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    missing = "e2b's SDK is not installed (pip install 'harbor[e2b]')"
    # Its tasks run on the local Docker, and the note gives that reason, not missing credentials.
    assert harbor_program.sandbox(spec.sandbox) == "docker"
    assert harbor_program.sandbox_note(spec.sandbox) == f"{missing}, so tasks run on the local Docker instead"
    assert harbor_program.sandbox_issue(spec.sandbox) is None
    # Asked of E2B itself, the environment check refuses it for the same reason.
    assert environment_problems(spec, spec.sandbox) == [missing]
    # With no Docker to fall back to either, no task can start, and the reason is the same.
    monkeypatch.setattr(harbor_program, "ready", lambda name: False)
    assert harbor_program.sandbox_issue(spec.sandbox) == f"{missing}, and the local Docker it falls back to is not available to the backend either"


def test_a_provider_whose_sdk_breaks_on_import_falls_back_with_the_reason(monkeypatch, tmp_path):
    from harbor.environments import factory
    from harbor.models.environment_type import EnvironmentType
    from openarena.harbor import sandbox_capabilities
    from openarena.programs import harbor_program

    # An SDK installed but broken: the provider's module raises something other than ImportError as it loads.
    (tmp_path / "broken_modal_env.py").write_text('raise TypeError("protobuf clash")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(factory._ENVIRONMENT_REGISTRY, EnvironmentType.MODAL, factory._EnvEntry("broken_modal_env", "ModalEnvironment", "modal"))
    monkeypatch.setattr(harbor_program, "ready", lambda name: name == "docker")
    assert sandbox_capabilities("modal")["installed"] is False
    assert harbor_program.sandbox("modal") == "docker"
    assert harbor_program.sandbox_note("modal") == "modal cannot be loaded: protobuf clash (pip install 'harbor[modal]'), so tasks run on the local Docker instead"
    assert harbor_program.sandbox_issue("modal") is None


def test_a_provider_needs_the_sdk_of_its_base_class_too(monkeypatch, tmp_path):
    import importlib

    from harbor.environments import factory
    from harbor.models.environment_type import EnvironmentType
    from openarena.harbor import sandbox_not_installed

    # A provider built on another's class, each module with its own SDK flag (as wandb on cwsandbox, before Harbor 0.24).
    (tmp_path / "base_env.py").write_text(
        "from harbor.environments.base import BaseEnvironment\n_HAS_BASE_SDK = False\nclass BaseEnv(BaseEnvironment):\n    pass\n"
    )
    (tmp_path / "child_env.py").write_text("from base_env import BaseEnv\n_HAS_CHILD_SDK = True\nclass ChildEnv(BaseEnv):\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(factory._ENVIRONMENT_REGISTRY, EnvironmentType.MODAL, factory._EnvEntry("child_env", "ChildEnv", "modal"))
    assert sandbox_not_installed("modal") == "modal's SDK is not installed (pip install 'harbor[modal]')"
    monkeypatch.setattr(importlib.import_module("base_env"), "_HAS_BASE_SDK", True)
    assert sandbox_not_installed("modal") is None


def test_every_harbor_provider_with_an_sdk_records_whether_it_imports():
    import sys

    from harbor.environments.factory import _ENVIRONMENT_REGISTRY, _load_environment_class
    from openarena.harbor import _LAZY_SDKS

    # A module found with no `_HAS_*` flag counts as installed: a Harbor that renames a flag must fail here, not
    # call that provider installed again. A provider with no extra needs no SDK; a module that imports its SDK as it
    # loads fails without it, and is skipped, or loads with it and is named here.
    eager = {"islo", "tensorlake", "runta", "prime", "smol", "sbx"}
    unflagged = []
    for kind, entry in _ENVIRONMENT_REGISTRY.items():
        if entry.pip_extra is None or kind.value in _LAZY_SDKS or kind.value in eager:
            continue
        try:
            cls = _load_environment_class(kind)
        except ImportError:
            continue
        if not any(key.startswith("_HAS_") for key in vars(sys.modules[cls.__module__])):
            unflagged.append(kind.value)
    assert unflagged == []


def test_the_configured_provider_runs_with_its_options_and_the_fallback_without(monkeypatch):
    from openarena.harbor import environment_config

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "ack")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"namespace": "arena-sandboxes", "node_selector": {"pool": "sandbox"}}')
    assert environment_config("ack").kwargs == {"namespace": "arena-sandboxes", "node_selector": {"pool": "sandbox"}}
    # The local Docker a trial falls back to is another provider: those settings are not its own.
    assert environment_config("docker").kwargs == {}
    monkeypatch.delenv("ARENA_HARBOR_SANDBOX_OPTIONS")
    assert environment_config("ack").kwargs == {}


@pytest.mark.parametrize("raw", ['{"namespace": ', '["arena-sandboxes"]', '"arena-sandboxes"'])
def test_sandbox_options_are_a_json_object_or_refused(monkeypatch, raw):
    from openarena.harbor import sandbox_options

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", raw)
    with pytest.raises(ValueError, match="ARENA_HARBOR_SANDBOX_OPTIONS"):
        sandbox_options()


def test_malformed_options_stop_the_run_before_any_row_whichever_provider_runs(monkeypatch):
    import asyncio

    from openarena.programs import harbor_program

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '["arena-sandboxes"]')
    # E2B has no key here, so trials would fall back to the local Docker, which gets no options:
    # the mistake is still reported, not hidden by the fallback.
    monkeypatch.setattr(harbor_program, "ready", lambda name: name == "docker")
    issue = harbor_program.sandbox_issue()
    assert issue is not None and "ARENA_HARBOR_SANDBOX_OPTIONS" in issue and "list" in issue
    # And the cell fails before its first row, as an unknown provider does.
    with pytest.raises(ValueError, match="ARENA_HARBOR_SANDBOX_OPTIONS"):
        asyncio.run(harbor_program.build_harbor("openai/gpt-4o", None, {}, None))
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"namespace": "arena-sandboxes"}')
    assert harbor_program.sandbox_issue() is None


def test_a_trial_hands_its_provider_the_options(monkeypatch, tmp_path):
    import asyncio

    from harbor.trial.trial import Trial
    from openarena.programs import harbor_program

    seen = {}

    class Ran:
        async def run(self):
            return "result"

    async def create(config):
        seen["config"] = config
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "sandbox", lambda name=None: "ack")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "ack")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"namespace": "arena-sandboxes"}')
    (tmp_path / "task").mkdir()
    result = asyncio.run(harbor_program.run_trial(tmp_path / "task", tmp_path / "trials", "t", "terminus-2", "openai/gpt-4o"))
    assert result == "result"
    assert seen["config"].environment.type == "ack"
    assert seen["config"].environment.kwargs == {"namespace": "arena-sandboxes"}


@POSIX_SH
def test_their_healthcheck_runs_after_the_arm_even_with_a_comment(tmp_path):
    folder = str(tmp_path / "arena")
    for theirs, code in (("true  # wait for the API", 0), ("false  # wait for the API", 1)):
        spec = EnvironmentSpec(docker_image="x", clock=CLOCK, healthcheck={"command": theirs})
        hc = tomllib.loads(task_files(spec)["task.toml"])["environment"]["healthcheck"]
        assert subprocess.run(["sh", "-c", hc["command"].replace(posixpath.dirname(CLOCK_FILE), folder)]).returncode == code


@POSIX_SH
def test_the_arm_replaces_a_clock_left_with_other_settings(tmp_path):
    path = tmp_path / "arena" / "clock.json"
    path.parent.mkdir()
    path.write_text('{"t0": 0, "rate": 1, "anchor": 0, "ahead": 0}\n')  # baked into the image, say
    assert subprocess.run(["sh", "-c", clock_arm_command(ClockSpec(**CLOCK), str(path))]).returncode == 0
    clock = json.loads(path.read_text())
    assert clock["t0"] == 1767603600 and clock["rate"] == 60 and abs(clock["anchor"] - time.time()) < 5


@POSIX_SH
def test_arms_started_together_all_succeed(tmp_path):
    path = tmp_path / "arena" / "clock.json"
    command = clock_arm_command(ClockSpec(**CLOCK), str(path))
    runs = [subprocess.Popen(["sh", "-c", command], stderr=subprocess.DEVNULL) for _ in range(30)]
    assert [run.wait() for run in runs] == [0] * 30
    assert json.loads(path.read_text())["t0"] == 1767603600
    assert sorted(p.name for p in path.parent.iterdir()) == ["clock.json"]


def test_the_init_template_names_the_clock():
    template = Path(openarena.__file__).parent / "cli" / "templates" / "default" / "configs" / "environments.yaml"
    assert "#     clock: {start:" in template.read_text()


def test_the_check_notes_an_unreadable_clock():
    assert any("clock" in note for note in probe_notes({"clock": "unreadable"}))
    assert probe_notes({"clock": "2026-01-05T09:00:00Z (rate 0)", "tmux": "tmux 3.4"}) == []
    assert probe_notes({"tmux": "missing"}) == [PROBE_NOTES["tmux"]]


STEPPED = '''
[metadata.arena.clock]
start = "2026-03-02T08:00:00Z"
rate = 0
[metadata.arena.clock.steps]
day2 = "2026-03-03T08:00:00Z"
day3 = "2026-03-04T08:00:00Z"
[[steps]]
name = "day1"
[[steps]]
name = "day2"
[[steps]]
name = "day3"
'''


def _task(folder, toml_text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "task.toml").write_text(toml_text)
    return folder


def test_a_task_declares_a_clock_and_its_step_times(tmp_path):
    clock = task_clock(_task(tmp_path / "week", STEPPED))
    assert clock.rate == 0 and clock.steps["day3"] == datetime(2026, 3, 4, 8, tzinfo=timezone.utc)
    assert task_clock(_task(tmp_path / "plain", "[agent]\ntimeout_sec = 60\n")) is None


@pytest.mark.parametrize(("change", "says"), [
    (('day2 = "2026-03-03T08:00:00Z"', 'day9 = "2026-03-03T08:00:00Z"'), "day9"),  # not a step
    (('day3 = "2026-03-04T08:00:00Z"', 'day3 = "2026-03-02T09:00:00Z"'), "day3"),  # before day2
    (('day2 = "2026-03-03T08:00:00Z"', 'day2 = "2026-03-01T08:00:00Z"'), "start"),  # before start
    (("rate = 0", "rate = 60"), "rate"),  # a running clock with steps
    (("rate = 0", "rate = 0\nspeed = 2"), "speed"),  # an unknown key
    (('day2 = "2026-03-03T08:00:00Z"', 'day2 = "2026-03-03T08:00:00"'), "offset"),  # no offset
    (('name = "day2"', 'name = "day2"\n[steps.agent]\nuser = "agent"'), "user"),  # a non-root agent
])
def test_a_wrong_task_clock_is_refused_naming_the_task(tmp_path, change, says):
    folder = _task(tmp_path / "week", STEPPED.replace(*change))
    with pytest.raises(Invalid, match=says) as refused:
        task_clock(folder)
    assert str(refused.value).startswith("task 'week': ")


TUESDAY = datetime(2026, 3, 3, 8, tzinfo=timezone.utc)


def _armed(tmp_path):
    path = tmp_path / "arena" / "clock.json"
    assert subprocess.run(["sh", "-c", clock_arm_command(ClockSpec(start="2026-03-02T08:00:00Z"), str(path))]).returncode == 0
    return path


@POSIX_SH
def test_the_jump_moves_a_frozen_clock_to_the_step_time_once(tmp_path):
    path = _armed(tmp_path)
    armed_text = path.read_text()
    before = json.loads(armed_text)
    jump = clock_jump_command(TUESDAY, str(path))
    assert subprocess.run(["sh", "-c", jump]).returncode == 0
    after = json.loads(path.read_text())
    assert virtual_now(after, time.time()) == TUESDAY.timestamp()
    assert {k: after[k] for k in ("t0", "rate", "anchor")} == {k: before[k] for k in ("t0", "rate", "anchor")}
    assert path.read_text().startswith(armed_text[: armed_text.index(' "anchor"')])  # the arm's check of t0 and rate still matches
    assert subprocess.run(["sh", "-c", jump]).returncode == 0 and json.loads(path.read_text()) == after
    assert sorted(p.name for p in path.parent.iterdir()) == ["clock.json"]


@POSIX_SH
def test_the_jump_never_goes_back_and_needs_the_clock(tmp_path):
    path = _armed(tmp_path)
    assert subprocess.run(["sh", "-c", clock_jump_command(TUESDAY, str(path))]).returncode == 0
    back = subprocess.run(["sh", "-c", clock_jump_command(TUESDAY - timedelta(hours=1), str(path))], capture_output=True, text=True)
    assert back.returncode != 0 and "past" in back.stderr
    assert subprocess.run(["sh", "-c", clock_jump_command(TUESDAY, str(tmp_path / "none.json"))], capture_output=True).returncode != 0
    (tmp_path / "garbage.json").write_text("not a clock")
    assert subprocess.run(["sh", "-c", clock_jump_command(TUESDAY, str(tmp_path / "garbage.json"))], capture_output=True).returncode != 0
    assert sorted(p.name for p in path.parent.iterdir()) == ["clock.json"]


@pytest.mark.skipif(shutil.which("busybox") is None, reason="busybox is not installed")
def test_the_jump_runs_under_busybox(tmp_path):
    path = _armed(tmp_path)
    assert subprocess.run(["busybox", "sh", "-c", clock_jump_command(TUESDAY, str(path))]).returncode == 0
    assert virtual_now(json.loads(path.read_text()), time.time()) == TUESDAY.timestamp()


def _stepped_task(folder):
    """A three-day task with a clock, the author's healthcheck, other config and a day3 setup.sh with no shebang."""
    _task(folder, STEPPED + '\n[environment.healthcheck]\ncommand = "test -d /app"\nretries = 5\n\n[verifier.env]\nTOKEN = "x"\n\n[metadata]\nowner = "qa"\n')
    (folder / "steps" / "day3" / "workdir").mkdir(parents=True)
    (folder / "steps" / "day3" / "workdir" / "setup.sh").write_text("echo day3\n")
    return folder


def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_copy_is_armed_and_the_source_left_alone(tmp_path):
    from harbor.models.task.config import TaskConfig

    source = _stepped_task(tmp_path / "src")
    before = _files(source)
    copy = copy_task(source, tmp_path / "copy")
    assert _files(source) == before
    armed = TaskConfig.model_validate_toml((copy / "task.toml").read_text())
    original = TaskConfig.model_validate_toml((source / "task.toml").read_text())
    clock = task_clock(source)
    assert armed.environment.healthcheck.command == armed_healthcheck_command(clock, "test -d /app")
    assert armed.environment.healthcheck.retries == original.environment.healthcheck.retries == 5
    assert armed.model_dump(exclude={"environment": {"healthcheck"}}) == original.model_dump(exclude={"environment": {"healthcheck"}})
    assert (copy / "steps/day2/workdir/setup.sh").read_text() == f"#!/bin/bash\n{clock_jump_command(clock.steps['day2'])}\n"
    assert (copy / "steps/day3/workdir/setup.sh").read_text() == f"{clock_jump_command(clock.steps['day3'])}\necho day3\n"
    assert not (copy / "steps/day1/workdir/setup.sh").exists()
    assert oct((copy / "steps/day2/workdir/setup.sh").stat().st_mode & 0o777) == "0o755"


def test_the_jump_goes_after_the_authors_shebang(tmp_path):
    source = _task(tmp_path / "src", STEPPED)
    (source / "steps" / "day2" / "workdir").mkdir(parents=True)
    (source / "steps" / "day2" / "workdir" / "setup.sh").write_text("#!/bin/sh\necho hi\n")
    copy = copy_task(source, tmp_path / "copy")
    jump = clock_jump_command(task_clock(source).steps["day2"])
    assert (copy / "steps/day2/workdir/setup.sh").read_text() == f"#!/bin/sh\n{jump}\necho hi\n"


def test_arming_twice_changes_nothing_and_a_plain_task_is_copied_as_is(tmp_path):
    copy = copy_task(_stepped_task(tmp_path / "src"), tmp_path / "copy")
    once = _files(copy)
    assert arm_task(copy) is False
    assert _files(copy) == once
    plain = _task(tmp_path / "plain", "[agent]\ntimeout_sec = 60\n")
    assert _files(copy_task(plain, tmp_path / "plain-copy")) == _files(plain)


def test_rearming_with_a_changed_clock_replaces_the_old_arm_and_jumps(tmp_path):
    from harbor.models.task.config import TaskConfig

    copy = copy_task(_stepped_task(tmp_path / "src"), tmp_path / "copy")  # an export, armed for Monday
    toml_path = copy / "task.toml"
    toml_path.write_text(toml_path.read_text().replace("2026-03-02T08:00:00Z", "2026-03-01T08:00:00Z").replace("2026-03-04T08:00:00Z", "2026-03-05T08:00:00Z"))
    assert arm_task(copy) is True  # re-imported and edited: armed for the new clock
    clock = task_clock(copy)
    healthcheck = TaskConfig.model_validate_toml(toml_path.read_text()).environment.healthcheck
    assert healthcheck.command == armed_healthcheck_command(clock, "test -d /app")  # one arm, the author's check kept
    assert (copy / "steps/day3/workdir/setup.sh").read_text() == f"{clock_jump_command(clock.steps['day3'])}\necho day3\n"
    assert (copy / "steps/day2/workdir/setup.sh").read_text() == f"#!/bin/bash\n{clock_jump_command(clock.steps['day2'])}\n"


def test_other_arena_metadata_is_not_a_clock(tmp_path):
    assert task_clock(_task(tmp_path / "label", '[metadata]\narena = "benchmark-a"\n')) is None
    assert task_clock(_task(tmp_path / "table", '[metadata.arena]\nsuite = "mail"\n')) is None


@pytest.mark.parametrize(("change", "says"), [
    (('[[steps]]\nname = "day1"', '[environment]\nos = "windows"\n\n[[steps]]\nname = "day1"'), "Windows"),  # a POSIX clock
    (('day2 = "2026-03-03T08:00:00Z"', 'day2 = "2026-03-03T08:00:00.750Z"'), "second"),  # a fraction of a second
    (('start = "2026-03-02T08:00:00Z"', 'start = "2026-03-02T08:00:00.5Z"'), "second"),
])
def test_a_task_clock_needs_linux_and_whole_seconds(tmp_path, change, says):
    folder = _task(tmp_path / "week", STEPPED.replace(*change))
    with pytest.raises(Invalid, match=says) as refused:
        task_clock(folder)
    assert str(refused.value).startswith("task 'week': ")


# -- a sandbox provider per environment ----------------------------------------


def test_an_environment_names_its_sandbox_or_keeps_the_configured_one():
    assert EnvironmentSpec(docker_image="x").sandbox is None
    assert EnvironmentSpec(docker_image="x", sandbox=" Docker ").sandbox == "docker"
    assert EnvironmentSpec(docker_image="x", sandbox="  ").sandbox is None
    with pytest.raises(ValidationError, match="Harbor has no sandbox 'dokcer'"):
        EnvironmentSpec(docker_image="x", sandbox="dokcer")


def test_check_refuses_an_unknown_sandbox_with_the_known_ones(tmp_path):
    report = check_file(_write(tmp_path, "environments", {"ok": {"docker_image": "x", "sandbox": "kata"}, "typo": {"docker_image": "x", "sandbox": "dokcer"}}))
    [problem] = report.problems
    assert (problem.level, problem.where) == ("error", "environments.typo.sandbox")
    assert problem.message == "Harbor has no sandbox 'dokcer'"
    assert "docker" in problem.fix and "e2b" in problem.fix and "kata" in problem.fix


def test_a_named_provider_wins_over_the_configured_one(monkeypatch):
    from openarena.programs import harbor_program

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "modal")
    assert harbor_program.configured_sandbox() == "modal"
    assert harbor_program.configured_sandbox("Daytona") == "daytona"
    assert harbor_program.configured_sandbox("") == "modal"
    monkeypatch.delenv("ARENA_HARBOR_SANDBOX")
    assert harbor_program.configured_sandbox() == "e2b"
    with pytest.raises(ValueError, match="no sandbox 'nope'; use one of: .*docker"):
        harbor_program.configured_sandbox("nope")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "nope")
    with pytest.raises(ValueError, match="set ARENA_HARBOR_SANDBOX to one of"):
        harbor_program.configured_sandbox()


def test_a_named_provider_falls_back_to_docker_on_its_own(monkeypatch):
    from openarena.programs import harbor_program

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    monkeypatch.setattr(harbor_program, "ready", lambda name: name in ("e2b", "docker"))
    monkeypatch.setattr(harbor_program, "sandbox_not_installed", lambda name: None)  # every SDK here: this is about keys
    assert harbor_program.sandbox() == "e2b" and harbor_program.sandbox_note() is None
    # Daytona has no key here: its tasks run on the local Docker, whatever the configured provider does.
    assert harbor_program.sandbox("daytona") == "docker"
    assert harbor_program.sandbox_note("daytona") == "daytona has no credentials set, so tasks run on the local Docker instead"
    assert harbor_program.sandbox_issue("daytona") is None
    assert "no sandbox 'nope'" in harbor_program.sandbox_issue("nope")
    monkeypatch.setattr(harbor_program, "ready", lambda name: False)
    assert "daytona has no credentials set" in harbor_program.sandbox_issue("daytona")
    assert "the docker sandbox provider cannot start" in harbor_program.sandbox_issue("docker")


def test_options_go_only_to_the_configured_provider(monkeypatch):
    from openarena.harbor import environment_config

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "ack")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"namespace": "arena-sandboxes"}')
    # An environment naming the configured provider gets its options; one naming another provider gets none.
    assert environment_config("ack").kwargs == {"namespace": "arena-sandboxes"}
    assert environment_config("daytona").kwargs == {}


def _ran_trials(monkeypatch, tmp_path, spec):
    """Run one row of `spec` through `HarborTask`, the trial faked: what each trial was configured with."""
    import asyncio

    from harbor.trial.trial import Trial
    from openarena.programs import harbor_program
    from synalinks.src.backend import JsonDataModel

    seen = []

    class Ran:
        async def run(self):
            raise RuntimeError("no sandbox in tests")

    async def create(config):
        seen.append({"config": config, "task_toml": (Path(config.task.path) / "task.toml").read_text()})
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    task = harbor_program.HarborTask(model="openai/gpt-4o", spec=spec, work_dir=str(tmp_path / "work"))
    row = JsonDataModel(json={"question": "What is 2+2?", "path": str(tmp_path / "source")}, schema={"type": "object", "properties": {}})
    assert asyncio.run(task.call(row)) is None  # the faked trial fails: the row is unanswered
    return seen


def test_a_run_uses_its_environments_sandbox_everywhere(monkeypatch, tmp_path):
    import asyncio

    from openarena.programs import harbor_program

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"template": "arena"}')
    entry = EnvironmentSpec(docker_image="python:3.12-slim", sandbox="docker").model_dump(mode="json")
    spec = {"agent": "terminus-2", "dataset": "d", "environment": "py", "environment_entry": entry, "mcp_servers": {}}
    asked = []
    real = harbor_program.sandbox
    monkeypatch.setattr(harbor_program, "sandbox", lambda name=None: asked.append(name) or real(name))
    [trial] = _ran_trials(monkeypatch, tmp_path, spec)
    assert trial["config"].environment.type == "docker"
    assert trial["config"].environment.kwargs == {}  # the options are E2B's, the configured provider
    # The task was written for the local Docker: the CPUs and memory the entry leaves blank get its defaults.
    assert {"cpus", "memory_mb"} <= set(tomllib.loads(trial["task_toml"])["environment"])
    assert asked and set(asked) == {"docker"}
    # And the cell's pre-check asks the environment's provider too.
    asked.clear()
    with pytest.raises(ValueError, match="no sandbox 'nope'"):
        asyncio.run(harbor_program.build_harbor("openai/gpt-4o", None, {"environment_entry": {**entry, "sandbox": "nope"}}, None))
    assert asked == ["nope"]


def test_harbor_tasks_keep_the_configured_sandbox(monkeypatch, tmp_path):
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX_OPTIONS", '{"template": "arena"}')
    source = tmp_path / "source"
    (source / "environment").mkdir(parents=True)
    (source / "task.toml").write_text('[environment]\ndocker_image = "python:3.12-slim"\n')
    (source / "instruction.md").write_text("Say hi.\n")
    [trial] = _ran_trials(monkeypatch, tmp_path, {"agent": "terminus-2", "dataset": "d", "tasks": True})
    assert trial["config"].environment.type == "e2b"
    assert trial["config"].environment.kwargs == {"template": "arena"}


def test_terminus_2_records_no_terminal_session_unless_asked(monkeypatch, tmp_path):
    import asyncio

    from harbor.trial.trial import Trial
    from openarena.programs.harbor_program import run_trial

    seen = []

    class Ran:
        async def run(self):
            return None

    async def create(config):
        seen.append(config.agent)
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    for agent, kwargs in (("terminus-2", None), ("terminus-2", {"record_terminal_session": True}), ("claude-code", None)):
        asyncio.run(run_trial(tmp_path / "task", tmp_path / "trials", "t", agent, "openai/gpt-4o", kwargs=kwargs))
    # Off by default (asciinema would be installed in the sandbox, which a no-network task cannot do); kept when set.
    assert [a.kwargs for a in seen] == [{"record_terminal_session": False}, {"record_terminal_session": True}, {}]


def test_openhands_runs_with_at_least_2_gib(monkeypatch, tmp_path):
    import asyncio

    from harbor.trial.trial import Trial
    from openarena.programs.harbor_program import run_trial

    seen = []

    class Ran:
        async def run(self):
            return None

    async def create(config):
        seen.append(config.environment.override_memory_mb)
        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    for name, memory in (("small", "memory_mb = 1024\n"), ("big", "memory_mb = 8192\n"), ("blank", "")):
        _task(tmp_path / name, f"[environment]\n{memory}")
    for agent, task in (("openhands", "small"), ("openhands", "blank"), ("openhands", "big"), ("terminus-2", "small")):
        asyncio.run(run_trial(tmp_path / task, tmp_path / "trials", "t", agent, "openai/gpt-4o"))
    # Its action server is killed in 1 GiB without swap; a task that asks for more keeps it, and other agents get the task's.
    assert seen == [2048, 2048, None, None]


def test_a_failed_commands_error_keeps_the_end_of_its_output_not_the_command(tmp_path):
    from types import SimpleNamespace

    from openarena.programs.harbor_program import MAX_OUTPUT, failure

    def said(message, kind="NonZeroAgentExitCodeError"):
        return failure(SimpleNamespace(exception_info=SimpleNamespace(exception_type=kind, exception_message=message)))

    # Harbor 0.24's wording: the whole command, then stdout and stderr, each cut to its head and tail, an empty one `None`.
    # The command may span lines, one of them starting `stdout: `.
    command = "set -euo pipefail; curl -fsSL https://example.invalid/install.sh | bash -s -- --skip-setup\nstdout: x\n" + "x " * 400
    cause = "agent: 'run' is not a command. Did you mean: start?"
    stdout = f"{'progress ' * 120} ... [2000 chars truncated] ... {'progress ' * 80}"
    stderr = f"{'warn ' * 50} ... [900 chars truncated] ... {'warn ' * 100}{cause}"
    got = said(f"Command failed (exit 2): {command}\nstdout: {stdout}\nstderr: {stderr}")
    assert got.startswith("NonZeroAgentExitCodeError: exit 2: …") and got.endswith(cause)
    assert "curl" not in got and "x x" not in got and len(got) < MAX_OUTPUT + 60
    # Short output is kept whole; with none, the exit code alone.
    assert said("Command failed (exit 1): agent --version\nstdout: None\nstderr: no dependency environment", "E") == "E: exit 1: stderr: no dependency environment"
    assert said("Command failed (exit 1): agent --version\nstdout: None\nstderr: None") == "NonZeroAgentExitCodeError: exit 1"
    # The older `Command: ...` form still loses its command.
    assert said("Command: apt-get install tmux. Return code: 100. Stdout: None. Stderr: unable to locate", "E") == "E: . Return code: 100. Stderr: unable to locate"

    # Guard: Harbor still words a failed command so (`_classify_exec_error`, private, shared by its installed agents).
    from harbor.agents.installed.claude_code import ClaudeCode

    error = ClaudeCode(logs_dir=tmp_path)._classify_exec_error("agent run", SimpleNamespace(return_code=2, stdout=None, stderr=cause))
    assert str(error) == f"Command failed (exit 2): agent run\nstdout: None\nstderr: {cause}"


# Cut from a staging trial's stream (OpenCode 1.19.6, Harbor 0.27, 2026-11-30, rv-h9-agents/1): its first and last
# events, the run having finished (`reason: stop`) before OpenCode exited 1.
OPENCODE_STREAM = [
    {"type": "step_start", "timestamp": 1796055512655, "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "part": {"id": "prt_22d403645001XBZZehnr1fe411", "messageID": "msg_22d403140001877QyxgvptiCVf", "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "snapshot": "4b825dc642cb6eb9a060e54bf8d69288fbee4904", "type": "step-start"}},
    {"type": "text", "timestamp": 1796055514207, "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "part": {"id": "prt_22d403c10001NdSYlgghy2zCY7", "messageID": "msg_22d4037f2001jg0Qb3kSM0K3r3", "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "type": "text", "text": 'Done. The file `/app/hello.txt` now contains "Hello, world!".', "time": {"start": 1796055514128, "end": 1796055514207}}},
    {"type": "step_finish", "timestamp": 1796055514367, "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "part": {"id": "prt_22d403c6d001wyVhUJHg72BDcO", "reason": "stop", "snapshot": "9cd5d7534ab825c0f54fafaa28d2e80ed1501cab", "messageID": "msg_22d4037f2001jg0Qb3kSM0K3r3", "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "type": "step-finish", "tokens": {"total": 8048, "input": 5, "output": 22, "reasoning": 0, "cache": {"write": 91, "read": 7930}}, "cost": 0.00102175}},
]


def test_opencode_that_exits_1_after_a_finished_run_answers_and_any_other_exit_fails_readably(monkeypatch, tmp_path):
    # Harbor 0.27's own OpenCode `run`, its commands answered by a stand-in sandbox: OpenCode's run command exits 1 with the
    # stream on its stdout, as `tee` copies it. It patches nothing of Harbor's; a Harbor bump may change the command.
    import asyncio
    from types import SimpleNamespace

    from harbor.agents.installed.base import NonZeroAgentExitCodeError
    from harbor.models.agent.context import AgentContext
    from openarena import harbor_agents
    from openarena.programs.harbor_program import failure

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")

    class Sandbox:
        def __init__(self, events, code=1, stderr=None):
            self.stdout, self.code, self.stderr, self.ran = "\n".join(json.dumps(e) for e in events) + "\n", code, stderr, []

        async def exec(self, command, **kwargs):
            self.ran.append(command)
            if " run --format=json " in command:
                return SimpleNamespace(return_code=self.code, stdout=self.stdout, stderr=self.stderr)
            return SimpleNamespace(return_code=0, stdout="", stderr=None)

    def run(sandbox):
        agent = harbor_agents.OpenCode(logs_dir=tmp_path, model_name="openrouter/anthropic/claude-haiku-4.5")
        return asyncio.run(agent.run("Write hello.", sandbox, AgentContext()))

    # Finished, then exit 1: the run stands.
    done = Sandbox(OPENCODE_STREAM)
    run(done)
    assert any(" run --format=json " in c for c in done.ran)

    # Cut off mid-step (no `step_finish`), then exit 1: still an error, said from the stream, not as raw JSON.
    with pytest.raises(NonZeroAgentExitCodeError) as cut:
        run(Sandbox(OPENCODE_STREAM[:2]))
    said = failure(SimpleNamespace(exception_info=SimpleNamespace(exception_type="NonZeroAgentExitCodeError", exception_message=str(cut.value))))
    assert said.startswith("NonZeroAgentExitCodeError: exit 1: stdout: last event text; last text: Done.") and '{"type"' not in said
    # An error event is named by its message, and a finished stream that still holds one is an error.
    error = {"type": "error", "timestamp": 1796055514400, "sessionID": "ses_dd2bfd293ffeAMwmONQ2gRKgws", "error": {"name": "APIError", "data": {"message": "Insufficient credits"}}}
    with pytest.raises(NonZeroAgentExitCodeError) as failed:
        run(Sandbox([*OPENCODE_STREAM, error]))
    said = failure(SimpleNamespace(exception_info=SimpleNamespace(exception_type="NonZeroAgentExitCodeError", exception_message=str(failed.value))))
    assert said == "NonZeroAgentExitCodeError: exit 1: stdout: error event: Insufficient credits"
    # Only exit 1 after a finished stream is taken as done: another exit code (a kill, 137) stays an error.
    with pytest.raises(NonZeroAgentExitCodeError, match="exit 137"):
        run(Sandbox(OPENCODE_STREAM, code=137))


def test_what_the_framework_is_told_about_a_model_is_never_passed_to_a_harbor_agent():
    params = {"temperature": 0.0, "reasoning_effort": "high", "supports_reasoning": True, "supports_vision": True, "supports_audio": True}
    assert agent_kwargs("terminus-2", params) == {"temperature": 0.0, "reasoning_effort": "high"}


def test_a_trial_whose_model_never_answered_fails_and_a_cell_of_them_fails_with_the_first_error(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from harbor.trial.trial import Trial
    from openarena.evaluate import keras_tuner  # the sweep's import: it picks the framework's backend first
    from openarena.programs import harbor_program
    from synalinks.src.backend import JsonDataModel

    # What Terminus 2 leaves when its model call raises (an id the provider does not know, a key, an outage):
    # Harbor's exception, no tokens, and a trajectory holding the instruction alone.
    said = 'litellm.BadRequestError: OpenrouterException - {"error":{"message":"rv/does-not-exist is not a valid model ID","code":400}}'
    asked = {**_trajectory(), "steps": _trajectory()["steps"][:1]}
    outcomes = [
        (asked, SimpleNamespace(exception_type="BadRequestError", exception_message=said)),
        (asked, SimpleNamespace(exception_type="AuthenticationError", exception_message="no key")),
        (_trajectory(), None),
    ]

    async def create(config):
        trajectory, exception = outcomes.pop(0)

        class Ran:
            async def run(self):
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(trajectory))
                usage = SimpleNamespace(n_input_tokens=0, n_output_tokens=0, cost_usd=None)
                return SimpleNamespace(exception_info=exception, agent_result=usage, verifier_result=None)

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    source = tmp_path / "source"
    (source / "environment").mkdir(parents=True)
    (source / "task.toml").write_text('[environment]\ndocker_image = "python:3.12-slim"\n')
    (source / "instruction.md").write_text("Say hi.\n")
    # A task folder, as on the run that showed it: its own tests would have scored the trial, and none ran.
    task = harbor_program.HarborTask(model="openai/gpt-4o", spec={"agent": "terminus-2", "dataset": "d", "tasks": True}, work_dir=str(tmp_path / "work"))
    row = JsonDataModel(json={"task": "hello", "path": str(source)}, schema={"type": "object", "properties": {}})
    guard = harbor_program.NoAnswerGuard([task])

    assert asyncio.run(task.call(row)) is None and asyncio.run(task.call(row)) is None
    lines = [json.loads(line) for line in (tmp_path / "work" / harbor_program.TRIALS_LOG).read_text().splitlines() if '"started"' not in line]
    assert [line["status"] for line in lines] == ["failed", "failed"]
    assert lines[0]["error"].startswith("BadRequestError: ") and "not a valid model ID" in lines[0]["error"]
    with pytest.raises(keras_tuner.errors.FailedTrialError, match=r"none of the 2 Harbor task\(s\) got an answer; the first: BadRequestError: .*not a valid model ID"):
        guard.on_test_end()
    # One trial that answered and the cell is scored, the unanswered ones at 0.
    assert asyncio.run(task.call(row)).get_json()["answer"] == "hello"
    guard.on_test_end()


def test_a_sandbox_costs_its_seconds_times_its_cpus_and_memory_at_its_providers_rate():
    from openarena.lookups.sandbox_prices import RATES, sandbox_spend

    e2b = RATES["e2b"]
    hour = sandbox_spend("e2b", 3600, 1, 1024)
    assert hour["usd"] == pytest.approx(3600 * (e2b.vcpu_second + e2b.gib_second))
    assert hour["usd"] == pytest.approx(0.0666, abs=1e-4)  # E2B's 1 vCPU / 1 GiB, read 2026-12-01
    assert hour == {**hour, "provider": "e2b", "seconds": 3600, "cpus": 1, "memory_gib": 1.0, "rates": f"e2b@{e2b.read_on}"}
    # Twice the CPUs, twice the CPU part; a task that asks for nothing gets the provider's default size.
    assert sandbox_spend("e2b", 60, 2, 1024)["usd"] == pytest.approx(60 * (2 * e2b.vcpu_second + e2b.gib_second))
    unsized = sandbox_spend("e2b", 60, None, None)
    assert (unsized["cpus"], unsized["memory_gib"]) == (e2b.default_cpus, e2b.default_memory_mb / 1024)
    # The local Docker is free; a provider with no rates is said unpriced, rather than free, with why.
    assert sandbox_spend("docker", 600, 2, 2048)["usd"] == 0
    nowhere = sandbox_spend("nowhere", 600, 2, 2048)
    assert (nowhere["usd"], nowhere["unpriced"], nowhere["why"]) == (None, True, "no rates for nowhere")
    assert (nowhere["seconds"], nowhere["cpus"], nowhere["memory_gib"]) == (600, 2, 2.0)
    # Its disk too, when the task gave one: the line keeps the whole size to be priced later.
    assert sandbox_spend("nowhere", 60, 2, 4096, storage_mb=10240)["disk_gib"] == 10.0


def test_a_sandbox_is_priced_on_any_provider_the_rates_know_disk_and_gpus_included():
    from openarena.lookups.sandbox_prices import RATES, sandbox_spend

    # Daytona: an unsized sandbox gets its default 1 vCPU, 1 GiB and 3 GiB of disk, and the disk is priced too.
    hour = sandbox_spend("daytona", 3600, None, None)
    assert hour["usd"] == pytest.approx(0.0504 + 0.0162 + 3 * 0.000108)
    assert (hour["cpus"], hour["memory_gib"], hour["disk_gib"], hour["rates"]) == (1, 1.0, 3.0, "daytona@2026-12-01")
    # Modal: cores, memory and the GPU the task names first, per second.
    modal = RATES["modal"]
    gpu = sandbox_spend("modal", 60, 2, 4096, gpus=1, gpu_type="H100")
    assert gpu["usd"] == pytest.approx(60 * (2 * modal.vcpu_second + 4 * modal.gib_second + modal.gpu_second["h100"]))
    assert (gpu["gpus"], gpu["gpu_type"]) == (1, "H100")
    # A GPU of no priced type, or any GPU, is not guessed; nor is a size neither the task nor the provider gives.
    assert sandbox_spend("modal", 60, 2, 4096, gpus=1, gpu_type=None)["why"] == "no price for 1 GPU of type any on modal"
    assert sandbox_spend("daytona", 60, 1, 1024, gpus=1, gpu_type="H100")["unpriced"] is True
    unsized = sandbox_spend("runloop", 60, None, None)
    assert (unsized["usd"], unsized["why"], unsized["rates"]) == (None, "the sandbox's size is not known", "runloop@2026-12-01")
    assert sandbox_spend("runloop", 60, 2, 4096, storage_mb=10240)["usd"] == pytest.approx(60 * (2 * 0.00003 + 4 * 0.000007 + 10 * 0.0000000951))
    # The local Docker costs nothing, a GPU task's included.
    assert sandbox_spend("docker", 60, 2, 2048, gpus=1, gpu_type="H100")["usd"] == 0
    # E2B and Docker read as before: no disk or GPU fields on their lines.
    assert set(sandbox_spend("e2b", 60, 1, 1024)) == {"provider", "seconds", "cpus", "memory_gib", "rates", "usd"}
    # A run names it as a metric like any other, a cost: better lower.
    from openarena.config.entries import MetricEntry
    from openarena.evaluate import USAGE_METRICS, _instantiate_metrics
    from openarena.programs.harbor_program import SandboxCost

    [(alias, metric, direction, _)] = _instantiate_metrics([MetricEntry.model_validate("sandbox_cost")], context="metrics")
    assert (alias, type(metric), direction) == ("sandbox_cost", SandboxCost, "min")
    assert "sandbox_cost" in USAGE_METRICS
    # An alias names it, and its own settings reach it.
    entry = MetricEntry.model_validate({"class": "sandbox_cost", "alias": "machines", "description": "E2B time"})
    [(alias, metric, _, _)] = _instantiate_metrics([entry], context="metrics")
    assert (alias, metric.name, metric.description) == ("machines", "machines", "E2B time")


def test_a_trial_records_its_sandboxs_cost_and_the_cell_sums_it(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.result import TimingInfo
    from harbor.trial.trial import Trial
    from openarena.lookups.sandbox_prices import RATES
    from openarena.programs import harbor_program
    from synalinks.src.backend import JsonDataModel

    start = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    async def create(config):
        class Ran:
            async def run(self):
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                return SimpleNamespace(
                    config=config, exception_info=None, verifier_result=None,
                    agent_result=SimpleNamespace(n_input_tokens=10, n_output_tokens=5, cost_usd=0.01),
                    started_at=start - timedelta(seconds=30), environment_setup=TimingInfo(started_at=start),
                    finished_at=start + timedelta(seconds=600),
                )

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    source = tmp_path / "source"
    (source / "environment").mkdir(parents=True)
    (source / "task.toml").write_text('[environment]\ndocker_image = "python:3.12-slim"\ncpus = 2\nmemory_mb = 1024\n')
    (source / "instruction.md").write_text("Say hi.\n")
    dataset = SimpleNamespace(input_schema={"type": "object", "properties": {"task": {"type": "string"}, "path": {"type": "string"}}}, input_data_model=None)
    for agent, gib in (("terminus-2", 1.0), ("openhands", 2.0)):
        work = tmp_path / agent
        program = asyncio.run(
            harbor_program.build_harbor("openai/gpt-4o", dataset, {"agent": agent, "dataset": "d", "tasks": True}, None, metrics=[harbor_program.SandboxCost()], work_dir=work)
        )
        [metric] = [m for m in program._compile_metrics._user_metrics if isinstance(m, harbor_program.SandboxCost)]
        [task] = [m for m in program._flatten_modules() if isinstance(m, harbor_program.HarborTask)]
        row = JsonDataModel(json={"task": "hello", "path": str(source)}, schema={"type": "object", "properties": {}})
        assert asyncio.run(task.call(row)).get_json()["answer"] == "hello"
        [line] = [json.loads(x) for x in (work / harbor_program.TRIALS_LOG).read_text().splitlines() if '"started"' not in x]
        # The sandbox lived from the environment's setup to the trial's end: 600 s, at the task's 2 CPUs and its memory,
        # OpenHands' 2 GiB floor included, with what it was computed from.
        usd = 600 * (2 * RATES["e2b"].vcpu_second + gib * RATES["e2b"].gib_second)
        assert line["sandbox"] == {"provider": "e2b", "seconds": 600.0, "cpus": 2, "memory_gib": gib, "rates": f"e2b@{RATES['e2b'].read_on}", "usd": pytest.approx(usd)}
        assert line["cost_usd"] == 0.01  # the model's spend stays apart
        # The cell's metric is the sum of its rows' sandboxes, counted from its bind.
        assert metric.result() == pytest.approx(usd)
        asyncio.run(task.call(row))
        assert metric.result() == pytest.approx(2 * usd)
        metric.reset_state()
        assert metric.result() == 0.0

    # A trial with no timing (it never started) records no sandbox, and a failed one with timing still does.
    assert harbor_program.trial_sandbox(SimpleNamespace(config=SimpleNamespace(environment=EnvironmentConfig(type="e2b"))), source) is None
    # A GPU task on Modal: its GPUs and their type come from the task; with no size, it is unpriced, and the cell adds 0.
    (source / "task.toml").write_text('[environment]\ndocker_image = "python:3.12-slim"\ngpus = 1\ngpu_types = ["H100"]\n')
    timed = SimpleNamespace(
        config=SimpleNamespace(environment=EnvironmentConfig(type="modal")), environment_setup=TimingInfo(started_at=start),
        finished_at=start + timedelta(seconds=60),
    )
    line = harbor_program.trial_sandbox(timed, source)
    assert (line["gpus"], line["gpu_type"], line["usd"], line["why"]) == (1, "H100", None, "the sandbox's size is not known")

def _resumable_task(monkeypatch, tmp_path, runs: list):
    """A `HarborTask` over task folders whose trials are faked: each answers `hello` for 10 + 5 tokens and 0.01 USD.

    `runs` gets each trial's name as it starts; a name in `cancel` raises `CancelledError` instead, as a stopped sweep does.
    """
    from types import SimpleNamespace

    from harbor.trial.trial import Trial
    from openarena.programs import harbor_program

    async def create(config):
        class Ran:
            async def run(self):
                runs.append(config.trial_name)
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                return SimpleNamespace(
                    exception_info=None,
                    verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
                    agent_result=SimpleNamespace(
                        n_input_tokens=10, n_output_tokens=5, cost_usd=0.01
                    ),
                )

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    for name in ("a", "b"):
        source = tmp_path / "source" / name
        (source / "environment").mkdir(parents=True)
        (source / "task.toml").write_text(
            '[environment]\ndocker_image = "python:3.12-slim"\n'
        )
        (source / "instruction.md").write_text("Say hi.\n")
    return lambda: harbor_program.HarborTask(
        model="openai/gpt-4o",
        spec={"agent": "terminus-2", "dataset": "d", "tasks": True},
        work_dir=str(tmp_path / "work"),
    )


def _row(tmp_path, name):
    from synalinks.src.backend import JsonDataModel

    return JsonDataModel(
        json={"task": name, "path": str(tmp_path / "source" / name)},
        schema={"type": "object", "properties": {}},
    )


def test_a_resumed_harbor_cell_keeps_its_answered_trials_and_records_the_cut_ones(
    monkeypatch, tmp_path
):
    """ABC-258: a resume runs only the rows with no answer, and the cut trial's spend is counted once."""
    import asyncio

    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    first = new_task()
    assert asyncio.run(first.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    assert len(runs) == 1
    # Row b began, and the backend was killed under it: a `started` line, a trajectory with two calls so far, no end.
    cut = "b__openai_gpt-4o__deadbeef"
    trial_dir = tmp_path / "work" / "trials" / cut
    (trial_dir / "agent").mkdir(parents=True)
    partial = _trajectory()
    for step, (prompt, completion, usd) in zip(
        partial["steps"][1:], ((100, 20, 0.002), (200, 30, 0.003))
    ):
        step["metrics"] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cost_usd": usd,
        }
    (trial_dir / "agent" / "trajectory.json").write_text(json.dumps(partial))
    (tmp_path / "work" / "tasks" / cut).mkdir(parents=True)
    with (tmp_path / "work" / harbor_program.TRIALS_LOG).open("a") as f:
        f.write(
            json.dumps(
                {
                    "trial": cut,
                    "dir": str(trial_dir),
                    "dataset": "d",
                    "model": "openai/gpt-4o",
                    "agent": "terminus-2",
                    "task": "b",
                    "question": "",
                    "status": "started",
                }
            )
            + "\n"
        )

    # The resumed attempt: row a reads its answer back, its rewards with it, and runs no trial; row b runs again.
    second = new_task()
    kept = asyncio.run(second.call(_row(tmp_path, "a"))).get_json()
    assert (kept["answer"], kept["rewards"]) == ("hello", {"reward": 1.0})
    assert len(runs) == 1
    assert asyncio.run(second.call(_row(tmp_path, "b"))).get_json()["answer"] == "hello"
    assert len(runs) == 2 and runs[-1].startswith("b__")
    lines = [
        json.loads(x)
        for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    # The cut trial is recorded as failed with what it spent, and its leftover task folder is gone.
    [ended] = [x for x in lines if x["trial"] == cut and x["status"] != "started"]
    assert (ended["status"], ended["cut"], ended["error"]) == (
        "failed",
        True,
        harbor_program.CUT,
    )
    assert (ended["input_tokens"], ended["output_tokens"], ended["cost_usd"]) == (
        300,
        50,
        pytest.approx(0.005),
    )
    assert not (tmp_path / "work" / "tasks" / cut).exists()
    # The resumed cell counts every trial once: the kept one, the cut one and the new one, and the calls of both answered.
    ledger = second.language_model
    assert ledger.inference_cumulated_cost == pytest.approx(0.01 + 0.005 + 0.01)
    assert ledger.inference_cumulated_tokens == 15 + 350 + 15
    assert ledger.inference_cumulated_calls == 4  # each answered trial's two agent steps; the cut one's are not known
    assert (second.rows_answered, second.rows_unanswered) == (2, 0)
    # A third attempt finds every row answered: no trial runs, and nothing is recorded as cut again.
    third = new_task()
    assert [
        asyncio.run(third.call(_row(tmp_path, n))).get_json()["answer"]
        for n in ("a", "b")
    ] == ["hello", "hello"]
    assert len(runs) == 2
    assert (
        sum(
            1
            for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
            .read_text()
            .splitlines()
            if '"cut": true' in x
        )
        == 1
    )
    assert third.language_model.inference_cumulated_cost == pytest.approx(
        0.01 + 0.005 + 0.01
    )
    # Nothing ran, and the cell still has the calls of its two answers: its latency and per-call metrics are not 0.
    assert third.language_model.inference_cumulated_calls == 4


def test_two_long_questions_that_share_their_first_characters_are_two_rows():
    from openarena.programs.harbor_program import MAX_QUESTION, row_key

    document = "x" * MAX_QUESTION
    first, second = {"question": document + " first?"}, {"question": document + " second?"}
    assert row_key(first, False) != row_key(second, False)
    assert row_key(first, False) == row_key(dict(first), False)
    assert row_key({"task": "a", "question": "q"}, True) != row_key({"task": "b", "question": "q"}, True)


def test_an_answer_recorded_before_rows_were_named_is_kept(monkeypatch, tmp_path):
    """The deploy of ABC-258 interrupts runs whose lines have no `row`: their answered task trials are kept all the same."""
    import asyncio

    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    asyncio.run(new_task().call(_row(tmp_path, "a")))
    log_path = tmp_path / "work" / harbor_program.TRIALS_LOG
    old = [
        {k: v for k, v in json.loads(x).items() if k != "row"}
        for x in log_path.read_text().splitlines()
        if '"started"' not in x
    ]
    # A resume before this version ran the task again: a second answer, whose spend counts once.
    [answered] = old
    old.append({**answered, "trial": answered["trial"] + "-again", "cost_usd": 0.02})
    log_path.write_text("".join(json.dumps(x) + "\n" for x in old))
    again = new_task()
    assert asyncio.run(again.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    assert len(runs) == 1
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.01 + 0.02)
    # A question row is told by its question while the line kept it whole, not once it was cut.
    short = {"question": "Say hi."}
    assert harbor_program.legacy_row(short) == harbor_program.row_key(short, False)
    assert harbor_program.legacy_row({"question": "x" * harbor_program.MAX_QUESTION}) is None


def test_a_resumed_cell_with_repeat_gives_each_answered_row_its_own_trial(monkeypatch, tmp_path):
    """ABC-340: `repeat` makes one task's rows identical, so they share a `row`; a resume must not run an answered one again."""
    import asyncio

    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    first = new_task()
    for _ in range(3):
        asyncio.run(first.call(_row(tmp_path, "a")))
    assert len(runs) == 3
    log_path = tmp_path / "work" / harbor_program.TRIALS_LOG
    lines = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert len({x["row"] for x in lines}) == 1  # the three rows of one task share their key

    again = new_task()
    answers = [asyncio.run(again.call(_row(tmp_path, "a"))).get_json()["answer"] for _ in range(3)]
    assert answers == ["hello"] * 3
    assert len(runs) == 3  # no trial ran again
    assert (again.rows_answered, again.rows_unanswered) == (3, 0)
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.03)
    # A fourth row (`repeat` raised) has no kept trial left: it, and only it, runs.
    assert asyncio.run(again.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    assert len(runs) == 4


def test_a_resumed_cell_with_repeat_runs_only_the_rows_a_cut_left_unanswered(monkeypatch, tmp_path):
    import asyncio

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    first = new_task()
    for _ in range(2):
        asyncio.run(first.call(_row(tmp_path, "a")))
    again = new_task()
    for _ in range(3):
        asyncio.run(again.call(_row(tmp_path, "a")))
    assert len(runs) == 3  # the two answered rows were read back, the third ran
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.03)


def test_lines_without_a_row_stay_spare_copies_of_the_one_row_they_answered(monkeypatch, tmp_path):
    """Before `row` was recorded a task's answers could only be told apart by its task: one is kept, the others' spend counts."""
    import asyncio

    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    first = new_task()
    for _ in range(3):
        asyncio.run(first.call(_row(tmp_path, "a")))
    log_path = tmp_path / "work" / harbor_program.TRIALS_LOG
    old = [
        {k: v for k, v in json.loads(x).items() if k != "row"}
        for x in log_path.read_text().splitlines()
        if '"started"' not in x
    ]
    log_path.write_text("".join(json.dumps(x) + "\n" for x in old))
    again = new_task()
    for _ in range(3):
        asyncio.run(again.call(_row(tmp_path, "a")))
    assert len(runs) == 3 + 2  # one row read back, the two others ran, as they did before
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.03 + 0.02)


def test_a_line_a_crash_cut_short_is_not_glued_to_the_next(monkeypatch, tmp_path):
    import asyncio

    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    log_path = tmp_path / "work" / harbor_program.TRIALS_LOG
    log_path.parent.mkdir(parents=True)
    log_path.write_text('{"trial": "x", "status": "ans')
    asyncio.run(new_task().call(_row(tmp_path, "a")))
    [torn, *rest] = log_path.read_text().splitlines()
    assert torn == '{"trial": "x", "status": "ans'
    assert [json.loads(x)["status"] for x in rest] == ["started", "answered"]


def test_a_kept_trial_whose_folder_is_gone_runs_again_and_its_spend_still_counts(
    monkeypatch, tmp_path
):
    import asyncio

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    asyncio.run(new_task().call(_row(tmp_path, "a")))
    shutil.rmtree(tmp_path / "work" / "trials")
    again = new_task()
    assert asyncio.run(again.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    assert len(runs) == 2
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.02)


def test_a_trial_stopped_by_its_sweep_records_what_it_spent_and_its_row_runs_again(
    monkeypatch, tmp_path
):
    """A drain cancels the sweep: Harbor stops the trial (its trajectory so far on disk), the line says cut, the next attempt books it."""
    import asyncio

    from harbor.trial.trial import Trial
    from openarena.programs import harbor_program

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    finished = Trial.create

    async def stopped(config):
        class Ran:
            async def run(self):
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                partial = {
                    **_trajectory(),
                    "final_metrics": {
                        "total_prompt_tokens": 40,
                        "total_completion_tokens": 4,
                        "total_cost_usd": 0.004,
                    },
                }
                (logs / "trajectory.json").write_text(json.dumps(partial))
                raise asyncio.CancelledError

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(stopped))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(new_task().call(_row(tmp_path, "a")))
    [started, ended] = [
        json.loads(x)
        for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    assert started["status"] == "started"
    assert (
        ended["status"],
        ended["cut"],
        ended["input_tokens"],
        ended["cost_usd"],
    ) == ("failed", True, 40, 0.004)
    monkeypatch.setattr(Trial, "create", finished)
    again = new_task()
    assert asyncio.run(again.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    assert len(runs) == 1
    assert again.language_model.inference_cumulated_cost == pytest.approx(0.004 + 0.01)


def test_a_row_stopped_by_a_validation_error_says_which_field_and_never_its_value(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from openarena.programs import harbor_program

    secret = "hunter2hunter2"

    async def refused(*args, **kwargs):
        EnvironmentSpec.model_validate({"docker_image": "python:3.12-slim", "colour": secret})

    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "docker")
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setattr(harbor_program, "run_trial", refused)
    entry = EnvironmentSpec(docker_image="python:3.12-slim").model_dump(mode="json")
    spec = {"agent": "terminus-2", "dataset": "d", "environment": "py", "environment_entry": entry, "mcp_servers": {}}
    task = harbor_program.HarborTask(model="openai/gpt-4o", spec=spec, work_dir=str(tmp_path / "work"))
    assert asyncio.run(task.call(SimpleNamespace(get_json=lambda: {"question": "What is 2+2?"}))) is None
    assert task.first_failure == "EnvironmentSpec refused: colour: Extra inputs are not permitted"
    log = (tmp_path / "work" / harbor_program.TRIALS_LOG).read_text()
    assert task.first_failure in log and secret not in log


SECRET_KEY = "sk-proj-0123456789abcdef"


def _trial_that(monkeypatch, tmp_path, *, raises=None, exception_info=None):
    """A `HarborTask` whose faked trial raises `raises`, or finishes with `exception_info` after answering `hello`."""
    from types import SimpleNamespace

    from harbor.trial.trial import Trial

    runs: list[str] = []
    new_task = _resumable_task(monkeypatch, tmp_path, runs)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET_KEY)

    async def create(config):
        class Ran:
            async def run(self):
                if raises:
                    raise raises
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                return SimpleNamespace(
                    exception_info=exception_info,
                    verifier_result=None,
                    agent_result=SimpleNamespace(n_input_tokens=10, n_output_tokens=5, cost_usd=0.01),
                )

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    return new_task()


def test_the_error_of_a_failed_trial_is_masked_in_its_line_its_log_and_the_cells_failure(monkeypatch, tmp_path, caplog):
    """ABC-338: a provider's 401 repeats the key it refused; the key is in none of what the run records or says."""
    import asyncio

    from openarena.programs import harbor_program

    task = _trial_that(monkeypatch, tmp_path, raises=RuntimeError(f"401: Incorrect API key provided: {SECRET_KEY}."))
    with caplog.at_level("WARNING"):
        assert asyncio.run(task.call(_row(tmp_path, "a"))) is None
    recorded = (tmp_path / "work" / harbor_program.TRIALS_LOG).read_text()
    assert SECRET_KEY not in recorded
    [failed] = [json.loads(x) for x in recorded.splitlines() if '"failed"' in x]
    assert failed["error"] == "401: Incorrect API key provided: ***."
    assert SECRET_KEY not in caplog.text and SECRET_KEY not in task.first_failure


def test_the_error_of_an_answered_trial_is_masked_in_its_line(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from openarena.programs import harbor_program

    info = SimpleNamespace(exception_type="RuntimeError", exception_message=f"the model refused {SECRET_KEY}")
    task = _trial_that(monkeypatch, tmp_path, exception_info=info)
    assert asyncio.run(task.call(_row(tmp_path, "a"))).get_json()["answer"] == "hello"
    recorded = (tmp_path / "work" / harbor_program.TRIALS_LOG).read_text()
    [answered] = [json.loads(x) for x in recorded.splitlines() if '"answered"' in x]
    assert SECRET_KEY not in recorded
    assert answered["error"] == "RuntimeError: the model refused ***"


def test_a_secret_the_length_limit_would_cut_is_masked_before_the_cut(tmp_path):
    from types import SimpleNamespace

    from openarena.programs import harbor_program

    # The key starts ten characters before the limit: cut first, its first ten characters would be left in the error.
    message = "x" * (harbor_program.MAX_REASON - 1 - 10) + SECRET_KEY
    result = SimpleNamespace(exception_info=SimpleNamespace(exception_type="RuntimeError", exception_message=message))
    said = harbor_program.failure(result, [SECRET_KEY])
    assert SECRET_KEY[:10] not in said and "***" in said
    logs = tmp_path / "agent"
    logs.mkdir()
    (logs / "pi.txt").write_text("y" * (harbor_program.MAX_REASON - 1 - 10) + SECRET_KEY + "\n")
    printed = harbor_program.last_output(logs, [SECRET_KEY])
    assert SECRET_KEY[:10] not in printed and "***" in printed
