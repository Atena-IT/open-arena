# License Apache 2.0: (c) 2026 Atena-Reply

"""An environment entry, written the way a Harbor task holds it, and what the arena knows of Harbor.

A Harbor task is a folder: `task.toml`, `instruction.md`, `environment/`,
`tests/` (run by Harbor's verifier after the agent, writing
`/logs/verifier/reward.txt` or `reward.json`), `solution/` (run by the oracle
agent), and optionally `steps/`. A workspace's own tasks are such folders
(`type: harbor_tasks` datasets run them, scored by their tests).
An `environments.<name>:` entry is the sandbox part of a task generated from rows, `task.toml`'s
`[environment]` section (with its `healthcheck` and `mcp_servers`) and,
when the entry builds its image, `environment/Dockerfile`. `task_files`
returns both, for a task to be assembled around them.

An MCP server is passed as its connection (`McpServerSpec.connection()`);
Harbor reads `stdio`, `sse` and `streamable-http`, so a `websocket` server
is refused. Harbor's server entry is only a name, a transport and a command
or URL: a connection that needs `headers` (a key) or a stdio `env` / `cwd`
would reach the agent without them, so it is refused too. A stdio command
runs inside the sandbox, so the image must hold it.

Every trial runs Harbor's verifier. A task folder's own tests score it; a
task generated from rows gets the arena's default tests, which collect the
agent's answer for the dataset's reward to score on the arena's side. What
the agent did is read back from its ATIF trajectory (`trajectory_messages`,
`final_answer`) into the prediction, `HarborTrajectory`. `agents()` says where each agent runs and which
provider it calls, `agent_problem` refuses a model or a network it cannot
work with, and `sandbox_capabilities` / `environment_problems` an entry a
sandbox provider cannot start. `environment_config` is what a trial runs on:
the provider, with its own settings (`ARENA_HARBOR_SANDBOX_OPTIONS`).
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import os
import posixpath
import re
import shlex
import threading
import time
import tomllib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from openarena.config.entries import ClockSpec, EnvironmentSpec, HealthcheckSpec, TaskClock
from openarena.config.errors import Invalid

# Our transport name -> Harbor's.
HARBOR_TRANSPORTS = {"stdio": "stdio", "sse": "sse", "streamable_http": "streamable-http"}


def _value(value: Any) -> str:
    """A TOML value: JSON's strings, numbers and arrays are TOML's too."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items()) + " }" if value else "{}"
    if isinstance(value, list):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value)


def _key(key: str) -> str:
    return key if key.replace("_", "").replace("-", "").isalnum() else json.dumps(key)


def _table(header: str, fields: dict[str, Any]) -> str:
    lines = [header] + [f"{_key(k)} = {_value(v)}" for k, v in fields.items() if v is not None]
    return "\n".join(lines)


def mcp_server(name: str, connection: dict[str, Any]) -> dict[str, Any]:
    """One `[[environment.mcp_servers]]` table from an MCP connection."""
    transport = connection.get("transport")
    if transport not in HARBOR_TRANSPORTS:
        raise Invalid(
            f"Harbor cannot reach MCP server {name!r} over {transport!r}",
            f"serve it over {', '.join(HARBOR_TRANSPORTS)}, or remove it from `mcp_servers:`",
        )
    lost = [field for field in ("headers", "env", "cwd") if connection.get(field)]
    if lost:
        # Harbor's task takes `headers` for an HTTP server since 0.27 (`${VAR}` references only), but the engine does not pass
        # them on yet; a stdio server's `env` and `cwd` have no field in a task at all.
        raise Invalid(
            f"the engine cannot hand MCP server {name!r} its {', '.join(f'`{f}`' for f in lost)} in a Harbor task yet: it passes only a command or a URL",
            "move a stdio server's variables to the environment's `env:`, serve an HTTP one without headers, or remove it from `mcp_servers:`",
        )
    server: dict[str, Any] = {"name": name, "transport": HARBOR_TRANSPORTS[transport]}
    if transport == "stdio":
        server["command"] = connection.get("command")
        server["args"] = list(connection.get("args") or [])
    else:
        server["url"] = connection.get("url")
    return server


# Where an environment's virtual clock lives in the sandbox: one fixed path, so every process finds it,
# whoever started it (an agent's MCP client may not pass its variables on to the servers it starts).
CLOCK_FILE = "/run/arena/clock.json"


def clock_arm_command(clock: ClockSpec, path: str = CLOCK_FILE) -> str:
    """The POSIX shell command that writes the clock to `path` once: `t0` and `rate` from the entry, `anchor` the real time now.

    Written beside and moved into place, so a reader never sees half a file; a file already
    there is left alone, so a healthcheck retry does not move the anchor. It fails when `path`
    cannot be written, and the healthcheck with it, rather than letting a trial run on real time.
    """
    head = '{"t0": %d, "rate": %s,' % (int(clock.start.timestamp()), json.dumps(clock.rate))
    line = head + ' "anchor": %s, "ahead": 0}\\n'
    folder, target = (shlex.quote(p) for p in (posixpath.dirname(path) or ".", path))
    # Each run writes its own file beside (`$$`, its process id), so runs that overlap never share one.
    tmp = shlex.quote(f"{path}.tmp") + ".$$"
    # Kept only when it holds this entry's start and rate: a retry keeps its anchor, a file left by anything else is replaced.
    return f'mkdir -p {folder} && {{ grep -qsF {shlex.quote(head)} {target} || {{ printf {shlex.quote(line)} "$(date +%s)" > {tmp} && chmod 644 {tmp} && mv {tmp} {target}; }}; }}'


def virtual_now(clock: dict[str, float], real_now: float) -> float:
    """The virtual time, in epoch seconds, of a clock file read at `real_now`: AgentEnv's formula."""
    return clock["t0"] + (real_now - clock["anchor"]) * clock["rate"] + clock.get("ahead", 0)


# The jump's awk, on one line: read the clock file's four numbers (keeping the text of t0, rate and anchor),
# exit 3 when the clock is already at the target, 2 when past it, 4 when the file does not read; else print it moved.
_JUMP_AWK = (
    r'function field(k, f) { if (!match(text, "\"" k "\": *-?[0-9][0-9.eE+-]*")) { bad = 1; return 0 } '
    r'f = substr(text, RSTART, RLENGTH); sub(/^"[a-z0-9]+": */, "", f); return f } '
    r"{ text = text $0 } "
    r'END { t0 = field("t0"); rate = field("rate"); anchor = field("anchor"); ahead = field("ahead"); '
    r'if (bad) { print "arena clock: " path " cannot be read" > "/dev/stderr"; exit 4 } '
    r"current = t0 + (now - anchor) * rate + ahead; "
    r'if (current > target) { print "arena clock: already past this step\047s time, left as it is" > "/dev/stderr"; exit 2 } '
    r"if (current == target) exit 3; "
    r'printf "{\"t0\": %s, \"rate\": %s, \"anchor\": %s, \"ahead\": %.0f}\n", t0, rate, anchor, target - t0 - (now - anchor) * rate }'
)


def clock_jump_command(target: datetime, path: str = CLOCK_FILE) -> str:
    """The POSIX shell command (`sh` and `awk`) that moves the clock at `path` forward to `target`, the time a step begins.

    Already there (a rerun): nothing changes. Past it, or no clock that reads: it fails, so the step fails
    and says why (Harbor drops what a step's setup prints when it succeeds). Written beside and moved into
    place, a temporary file per process, keeping t0, rate and anchor as written for the arm's check.
    """
    file = shlex.quote(path)
    tmp = shlex.quote(f"{path}.jump") + ".$$"
    return (
        f'( awk -v now="$(date +%s)" -v target={int(target.timestamp())} -v path={file} {shlex.quote(_JUMP_AWK)} {file} > {tmp}; '
        f"case $? in 0) chmod 644 {tmp} && mv {tmp} {file} ;; 3) rm -f {tmp} ;; *) rm -f {tmp}; exit 1 ;; esac ) || exit 1"
    )


def task_clock(folder: Path) -> TaskClock | None:
    """The clock a Harbor task folder declares in `[metadata.arena.clock]`, checked against the whole task; None without one.

    Raises `Invalid` naming the task. Step times must name its `[[steps]]`, in the order they run,
    and need its agent to run as root, the user that armed the clock: each step's `setup.sh`,
    which moves the clock, runs as that step's agent.
    """
    config = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))
    # `metadata` is free: an `arena` label of another kind is not a clock.
    metadata = config.get("metadata")
    arena = metadata.get("arena") if isinstance(metadata, dict) else None
    declared = arena.get("clock") if isinstance(arena, dict) else None
    if declared is None:
        return None

    def refuse(message: str, fix: str | None = None) -> Invalid:
        return Invalid(f"task {folder.name!r}: {message}", fix)

    try:
        clock = TaskClock.model_validate(declared)
    except ValidationError as e:
        said = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'clock'}: {err['msg']}" for err in e.errors())
        raise refuse(f"`[metadata.arena.clock]`: {said}") from e
    if (config.get("environment") or {}).get("os") == "windows":
        raise refuse("a clock is armed by POSIX shell commands, which a Windows sandbox cannot run", "set `os = \"linux\"` in `[environment]`, or remove `[metadata.arena.clock]`")
    steps = config.get("steps") or []
    order = [step.get("name") for step in steps]
    unknown = [name for name in clock.steps if name not in order]
    if unknown:
        raise refuse(f"step {unknown[0]!r} in `[metadata.arena.clock.steps]` is not one of its steps ({', '.join(map(str, order)) or 'none'})", "name one of the task's `[[steps]]`")
    timed = [(name, clock.steps[name]) for name in order if name in clock.steps]
    for (before, at), (after, then) in zip(timed, timed[1:]):
        if then <= at:
            raise refuse(f"step {after!r} begins at or before step {before!r}: step times follow the order the steps run", f"give {after!r} a time after {before!r}'s")
    users = [(config.get("agent") or {}).get("user")] + [(step.get("agent") or {}).get("user") for step in steps]
    others = [user for user in users if user not in (None, "root", 0, "0")]
    if clock.steps and others:
        raise refuse(f"step times need the agent to run as root, not as user {others[0]!r}: each step's setup.sh, which moves the clock, runs as the step's agent", "remove `user` from `[agent]` and the steps, or remove `[metadata.arena.clock.steps]`")
    return clock


def armed_healthcheck_command(clock: ClockSpec, theirs: str | None) -> str:
    """The healthcheck command that arms `clock`, then runs `theirs` when there is one.

    Theirs runs in a subshell after the arm, so an `||` of theirs cannot pass a healthcheck whose arm failed,
    and closes on a line of its own, so a trailing `# comment` of theirs cannot swallow the `)`.
    """
    arm = clock_arm_command(clock)
    return f"{arm} && ({theirs}\n)" if theirs is not None else arm


# What an earlier arming wrote, recognized so that arming again replaces it rather than stacking on it (an export,
# re-imported, its clock then changed): the arm with the author's check after it, and a step's jump line.
_ARMED = re.compile(r"^mkdir -p \S+ && \{ grep -qsF .+? \|\| \{ printf .+?; \}; \}(?: && \((?P<theirs>.*)\n\))?$", re.S)
_JUMP_LINE = re.compile(r'^\( awk -v now="\$\(date \+%s\)" -v target=-?\d+ -v path=.*$')


def _authors_healthcheck(command: str) -> str | None:
    """The author's own healthcheck inside a command earlier armings wrapped: the command itself when none did."""
    while (armed := _ARMED.match(command)) is not None:
        if armed.group("theirs") is None:
            return None
        command = armed.group("theirs")
    return command


def arm_task(folder: Path) -> bool:
    """Arm, in place, the clock a Harbor task folder declares: the copy made for one trial, check or export.

    The healthcheck arms it (`armed_healthcheck_command`), written back through Harbor's own `TaskConfig`
    so Harbor reads the same task; each step with a declared time jumps it at the top of its `setup.sh`,
    after the author's shebang. What an earlier arming wrote is replaced, so arming again changes nothing
    and an edited clock leaves no trace of the old one. False, writing nothing, without a declaration or
    when already armed for it.
    """
    clock = task_clock(folder)
    if clock is None:
        return False
    from harbor.models.task.config import HealthcheckConfig, TaskConfig

    changed = False
    toml_path = folder / "task.toml"
    config = TaskConfig.model_validate_toml(toml_path.read_text(encoding="utf-8"))
    theirs = config.environment.healthcheck
    command = armed_healthcheck_command(clock, _authors_healthcheck(theirs.command) if theirs is not None else None)
    if theirs is None or theirs.command != command:
        config.environment.healthcheck = theirs.model_copy(update={"command": command}) if theirs is not None else HealthcheckConfig(command=command)
        toml_path.write_text(config.model_dump_toml(), encoding="utf-8", newline="\n")
        changed = True
    for step in config.steps or []:
        setup = folder / "steps" / step.name / "workdir" / "setup.sh"
        at = clock.steps.get(step.name)
        if at is None and not setup.is_file():
            continue
        text = setup.read_text(encoding="utf-8") if setup.is_file() else "#!/bin/bash\n"
        kept = "".join(line for line in text.splitlines(keepends=True) if not _JUMP_LINE.match(line))
        jump = f"{clock_jump_command(at)}\n" if at is not None else ""
        if kept.startswith("#!"):
            shebang, _, rest = kept.partition("\n")
            new = f"{shebang}\n{jump}{rest}"
        else:
            new = f"{jump}{kept}"
        if new == text:
            continue
        setup.parent.mkdir(parents=True, exist_ok=True)
        setup.write_text(new, encoding="utf-8", newline="\n")
        setup.chmod(0o755)
        changed = True
    return changed


def environment_toml(spec: EnvironmentSpec, servers: dict[str, dict[str, Any]] | None = None) -> str:
    """The `[environment]` section of `task.toml`, with its sub-tables.

    `servers` maps each of `spec.mcp_servers` to its connection; a name it
    lacks is refused, so a task never names a server it cannot reach.
    """
    servers = servers or {}
    missing = [n for n in spec.mcp_servers if n not in servers]
    if missing:
        raise Invalid(f"no MCP server named {', '.join(map(repr, missing))}", "register it on the MCP tools page, or remove it from `mcp_servers:`")
    fields = {
        "build_timeout_sec": spec.build_timeout_sec,
        "docker_image": spec.docker_image,
        "os": spec.os,
        "cpus": spec.cpus,
        "memory_mb": spec.memory_mb,
        "storage_mb": spec.storage_mb,
        "gpus": spec.gpus,
        "gpu_types": spec.gpu_types or None,
        "network_mode": spec.network_mode,
        "allowed_hosts": spec.allowed_hosts or None,
        "workdir": spec.workdir,
        "env": spec.env or None,
    }
    healthcheck = spec.healthcheck
    if spec.clock is not None:
        command = armed_healthcheck_command(spec.clock, healthcheck.command if healthcheck is not None else None)
        healthcheck = (healthcheck or HealthcheckSpec(command=command)).model_copy(update={"command": command})
    parts = [_table("[environment]", fields)]
    if healthcheck is not None:
        parts.append(_table("[environment.healthcheck]", healthcheck.model_dump()))
    for name in spec.mcp_servers:
        parts.append(_table("[[environment.mcp_servers]]", mcp_server(name, servers[name])))
    return "\n\n".join(parts) + "\n"


def task_files(spec: EnvironmentSpec, servers: dict[str, dict[str, Any]] | None = None) -> dict[str, str]:
    """`{path in the task folder: content}`: the `task.toml` section, and `environment/Dockerfile` when one is built."""
    files = {"task.toml": environment_toml(spec, servers)}
    if spec.dockerfile:
        files["environment/Dockerfile"] = spec.dockerfile.rstrip("\n") + "\n"
    return files


# -- Harbor's agents -------------------------------------------------------------

# Providers served from the arena's own machine by default: a sandbox cannot reach them.
LOCAL_PROVIDERS = ("ollama", "ollama_chat", "lm_studio", "hosted_vllm", "vllm", "sglang")
# Agents whose Harbor wrapper splits the model id at its first `/` and fails every trial of an id without one.
PROVIDER_PREFIXED = ("gemini-cli", "goose", "opencode", "mini-swe-agent", "cursor-cli", "hermes", "pi", "cline-cli")
# The providers pi knows (`KnownProvider` in pi's packages/ai/src/types.ts); it refuses any other `--provider`.
# shortcut: pi 1.6.0's list, copied; add a name when a pi release adds a provider the arena needs.
PI_PROVIDERS = frozenset({
    "amazon-bedrock", "ant-ling", "anthropic", "google", "google-vertex", "openai", "azure", "openai-codex", "radius",
    "typesafe", "nvidia", "deepseek", "github-copilot", "xai", "groq", "cerebras", "openrouter", "vercel-ai-gateway", "zai",
    "zai-coding-cn", "mistral", "minimax", "minimax-cn", "moonshotai", "moonshotai-cn", "huggingface", "fireworks",
    "together", "baseten", "opencode", "opencode-go", "kimi-coding", "meta", "cloudflare-workers-ai",
    "cloudflare-ai-gateway", "qwen-token-plan", "qwen-token-plan-cn", "qwen-token-plan-individual",
    "qwen-token-plan-individual-cn", "xiaomi", "xiaomi-token-plan-cn", "xiaomi-token-plan-ams", "xiaomi-token-plan-sgp",
})


def provider_aliases() -> dict[str, str]:
    """Harbor's name for each provider a litellm id prefix names otherwise (`google` is `gemini`, `together_ai` is
    `together`): Harbor's own table, which every check here reads and `provider_tables` serves, so a rename upstream
    needs no edit anywhere else."""
    from harbor.agents.agent_auth_resolution import provider_aliases as harbors

    return harbors()


def provider_tables() -> dict[str, Any]:
    """The tables a client holding the arena's drive rule reads (its backend and frontend, `GET /catalog/harbor-providers`):
    `aliases` (`provider_aliases`) and `local`, the providers served from the arena's own machine (`LOCAL_PROVIDERS`)."""
    return {"aliases": provider_aliases(), "local": list(LOCAL_PROVIDERS)}


def driven_prefixes(providers) -> list[str]:
    """The model id prefixes whose provider, as Harbor names it, is one of `providers`: the litellm providers Harbor names
    so (`together_ai` for `together`; not `anthropic_text`, a second name of a provider litellm routes as itself), then
    the names litellm does not route that an id reaches as written (`kimi`; not `google`, which Harbor reads `gemini`)."""
    import litellm

    aliases, routed = provider_aliases(), {str(getattr(p, "value", p)) for p in litellm.provider_list}
    ids = {p for p in routed if (name := aliases.get(p, p)) in providers and (name == p or name not in routed)}
    reached = {aliases.get(p, p) for p in ids}
    return sorted(ids | {n for n in providers if n not in routed and aliases.get(n, n) == n and n not in reached})


def option_fields(agent: str, cls) -> set[str]:
    """The options a Harbor agent takes (`option_names`). A class of one's own takes `reasoning_effort` only when its
    capabilities say so: Harbor's options models all inherit the field and its constructor refuses it otherwise."""
    from openarena.config.entries import agent_kind

    fields = option_names(cls.options_model)
    return fields if agent_kind(agent) != "class" or cls.capabilities.reasoning_effort else fields - {"reasoning_effort"}


def option_names(options) -> set[str]:
    """The names a Harbor agent's options model takes: each field's, and the aliases it also answers to (pi's `thinking` is `reasoning_effort` too)."""
    names: set[str] = set()
    for name, field in (options.model_fields.items() if options else ()):
        alias = field.validation_alias
        names |= {name, *(c for c in getattr(alias, "choices", [alias]) if isinstance(c, str))}
    return names


def agents() -> list[dict[str, Any]]:
    """Each agent a `harbor:` block may name: `{name, runs, provider, providers, params, version}`.

    `runs` is `host` (it calls the model from the arena, typing into the
    sandbox) or `sandbox` (it is installed in the sandbox and calls the
    model from there); `provider` the one provider it calls, or None for
    any; `providers` the model id prefixes it drives (`driven_prefixes`),
    None for any; `params` the model settings it takes of `temperature`,
    `reasoning_effort` and `max_tokens`; `version` the one it installs when
    its dataset asks for none (`AGENT_VERSIONS`), None when it has no pin.
    """
    from openarena.config.entries import HARBOR_AGENTS

    return [_described(name, _agent_class(name)) for name in HARBOR_AGENTS]


def _agent_class(agent: str):
    """The Harbor class behind a built-in agent, or behind an ACP registry agent (Harbor's one ACP runner)."""
    from harbor.agents.factory import AgentFactory
    from harbor.models.agent.name import AgentName

    from openarena.config.entries import agent_kind

    return AgentFactory.get_agent_class(AgentName.ACP if agent_kind(agent) == "acp" else AgentName(agent))


def _described(name: str, cls) -> dict[str, Any]:
    from harbor.agents.installed.base import BaseInstalledAgent

    from openarena.config.entries import AGENT_VERSIONS
    from openarena.harbor_agents import PROVIDERS

    fields = option_fields(name, cls)
    params = [p for p in ("temperature", "reasoning_effort", "max_tokens") if p in fields or ("llm_call_kwargs" in fields and p == "max_tokens")]
    provider = cls.MODEL_CONNECTION.default_provider if cls.MODEL_CONNECTION else None
    known = {**PROVIDERS, "pi": PI_PROVIDERS}.get(name, getattr(cls, "MODEL_PROVIDERS", None))
    return {
        "name": name,
        "runs": "sandbox" if issubclass(cls, BaseInstalledAgent) else "host",
        "provider": provider,
        "providers": driven_prefixes({provider}) if provider else None if known is None else driven_prefixes(known),
        "params": params,
        "version": AGENT_VERSIONS.get(name),
    }


def own_class(agent: str):
    """The class a `harbor.agent` of `module.path:ClassName` names, imported once the operator allows its module
    (`OPENARENA_HARBOR_AGENT_MODULES`), never before; None when it is not allowed, not importable or not a Harbor agent."""
    from harbor.agents.base import BaseAgent
    from harbor.utils.import_path import import_class

    from openarena.config.entries import agent_kind, agent_module_allowed

    if agent_kind(agent) != "class" or not agent_module_allowed(agent):
        return None
    try:
        return import_class(agent, base=BaseAgent, label="agent")
    except Exception:  # noqa: BLE001 - the module is the operator's: whatever it raises, `agent_class_problem` says why at the build
        return None


def agent_info(agent: str) -> dict[str, Any] | None:
    """What `agents()` says of one, for any `harbor.agent`: a built-in, an ACP registry agent (Harbor's ACP runner,
    installed in the sandbox), or a class of one's own: described as the others when its module is allowed and it imports,
    else never imported here, so where it runs is unknown (`runs` None) and it takes none of the model's settings. None
    for a name that is none of these.
    """
    from openarena.config.entries import agent_kind

    kind = agent_kind(agent)
    if kind is None:
        return None
    if kind == "class":
        cls = own_class(agent)
        return _described(agent, cls) if cls else {"name": agent, "runs": None, "provider": None, "providers": None, "params": [], "version": None}
    return _described(agent, _agent_class(agent))


def model_provider(model_id: str) -> str | None:
    """The provider of a litellm id as Harbor names it (`google` is `gemini`), or None when litellm cannot route it."""
    import litellm

    # litellm's router starts GitHub's device login for a Copilot id and waits minutes on it: its prefix says it all.
    if model_id.split("/", 1)[0] == "github_copilot":
        return provider_aliases().get("github_copilot", "github_copilot")
    try:
        provider = litellm.get_llm_provider(model_id)[1]
    except Exception:  # noqa: BLE001 - an id litellm cannot route has no provider to compare
        return None
    return provider_aliases().get(provider, provider)


# Harbor reports every agent as MCP-capable (`capabilities.mcp_servers`), but these three only paste an environment's server
# list into their prompt: no MCP client calls it, so a score with them says nothing about the tools.
# Reported upstream: https://github.com/harbor-framework/harbor/issues/4765 (drop the entries here once Harbor fixes it).
PROMPT_ONLY_AGENTS = ("terminus-2", "mini-swe-agent", "swe-agent")


def mcp_agents() -> list[str]:
    """The built-in Harbor agents that carry an MCP client: all of `HARBOR_AGENTS` but `PROMPT_ONLY_AGENTS`."""
    from openarena.config.entries import HARBOR_AGENTS

    return [a for a in HARBOR_AGENTS if a not in PROMPT_ONLY_AGENTS]


def mcp_problem(agent: str, servers: bool) -> str | None:
    """Why `agent` cannot be given an environment that has MCP servers (`servers`), as one sentence, or None."""
    if servers and (agent in PROMPT_ONLY_AGENTS or ((cls := own_class(agent)) is not None and not cls.capabilities.mcp_servers)):
        listed = " (it only lists the environment's MCP servers in its prompt)" if agent in PROMPT_ONLY_AGENTS else ""
        return f"Harbor agent {agent!r} has no MCP client{listed}; use one of {', '.join(mcp_agents())}, or remove `mcp_servers:` from the environment"
    return None


def agent_problem(agent: str, model_id: str, environment: EnvironmentSpec | None) -> str | None:
    """Why `agent` cannot work with `model_id` in `environment` (None: a task folder's own, not known here), as one sentence, or None.

    An agent bound to a provider calls only its models; one installed in the
    sandbox calls its model from there, so it needs the network, and a model
    served from the arena's machine is out of its reach.
    """
    from openarena.config.entries import agent_kind

    if environment is not None and (problem := mcp_problem(agent, bool(environment.mcp_servers))):
        return problem
    info = agent_info(agent)
    if info is None:
        return None
    # Harbor's ACP runner splits the id into provider and model, like the agents that take a provider.
    if (agent in PROVIDER_PREFIXED or agent_kind(agent) == "acp" or getattr(own_class(agent), "MODEL_PROVIDERS", None)) and "/" not in model_id:
        return f"Harbor agent {agent!r} needs a `provider/model` id such as 'openai/gpt-4o', and {model_id!r} names no provider"
    provider = model_provider(model_id)
    if refused := _provider_problem(agent, model_id, provider):
        return refused
    if info["provider"] and provider and provider != info["provider"]:
        return f"Harbor agent {agent!r} calls {info['provider']} models only, and {model_id!r} is a {provider} model"
    if info["runs"] == "sandbox":
        if environment is not None and environment.network_mode == "no-network":
            return f"Harbor agent {agent!r} runs inside the sandbox and calls its model from there, which a no-network environment forbids"
        if (provider or "") in LOCAL_PROVIDERS or model_id.split("/", 1)[0] in LOCAL_PROVIDERS:
            return f"Harbor agent {agent!r} runs inside the sandbox, which cannot reach {model_id!r} on the arena's machine"
    if agent == "swe-agent" and environment is not None and (user := dockerfile_user(environment.dockerfile)):
        return f"Harbor agent 'swe-agent' runs only as root, and the environment's Dockerfile runs its commands as {user!r}"
    return pi_problem(model_id) if agent == "pi" else None


def dockerfile_user(dockerfile: str | None) -> str | None:
    """The user other than root a Dockerfile's final stage runs as (its last `USER` after its last `FROM`), or None.

    Harbor runs a task's commands as that user (E2B since Harbor 0.26, Docker
    always). A prebuilt `docker_image` is not read: its user is unknown here.
    """
    final = re.split(r"(?im)^\s*FROM\s", dockerfile or "")[-1]
    users = re.findall(r"(?im)^\s*USER\s+(\S+)", final)
    user = users[-1].split(":")[0] if users else None
    return None if user in (None, "root", "0") else user


def _provider_problem(agent: str, model_id: str, provider: str | None) -> str | None:
    """Why `agent` cannot call `model_id`, for an agent Harbor hands only some providers (`harbor_agents.PROVIDERS`)."""
    from openarena.harbor_agents import PROVIDERS

    known = PROVIDERS.get(agent) or getattr(own_class(agent), "MODEL_PROVIDERS", None)
    if known and provider and provider not in known:
        return f"Harbor agent {agent!r} calls only {', '.join(sorted(known))} models, and {model_id!r} is a {provider} model"
    return None


def pi_problem(model_id: str) -> str | None:
    """Why pi cannot call `model_id` (a `provider/model` id), as one sentence, or None.

    Harbor hands pi the id's provider, as Harbor names it (`google` is
    `gemini`), and pi refuses one it does not know. A provider whose base URL
    is set in the environment is a custom endpoint, which Harbor runs only
    with a `model_api` option the arena does not pass.
    """
    from harbor.agents.agent_auth_resolution import PROVIDERS

    prefix = model_id.split("/", 1)[0]
    provider = provider_aliases().get(prefix, prefix)
    if provider not in PI_PROVIDERS:
        return f"Harbor agent 'pi' knows no provider {provider!r}; it calls only its own, such as openai, anthropic, google or openrouter, under its own names (fireworks, not fireworks_ai)"
    access = PROVIDERS.get(provider)
    urls = access.base_url_candidate_names if access else (f"{provider.upper().replace('-', '_')}_BASE_URL",)
    # As Harbor reads it: the first of these that is set, even blank, and a blank one is no endpoint.
    if (custom := next((env for env in urls if env in os.environ), None)) and os.environ[custom]:
        return f"Harbor agent 'pi' would call the custom endpoint {custom} sets, which needs a `model_api` option the arena does not pass; unset {custom} or use another agent"
    return None


# -- the local Docker ----------------------------------------------------------------

# The provider that runs on the arena's own machine, beside the backend, the browser and often a model server.
LOCAL_SANDBOX = "docker"
# What a task there gets when its entry asks for nothing: Docker would give it the whole machine,
# and a few containers at once (with an Ollama model loading) freeze it.
LOCAL_CPUS = 2
LOCAL_MEMORY_MB = 2048
# Trials there at once, environment checks included.
LOCAL_TRIALS = 1


def _setting(name: str, default: int) -> int:
    """A positive integer from the environment, else `default`."""
    try:
        value = int(os.environ.get(name, "").strip())
    except ValueError:
        return default
    return value if value >= 1 else default


def local_limits(spec: EnvironmentSpec, sandbox: str) -> EnvironmentSpec:
    """`spec` with the local Docker's default CPUs and memory where it leaves them blank; unchanged on any other provider.

    `ARENA_HARBOR_LOCAL_CPUS` and `ARENA_HARBOR_LOCAL_MEMORY_MB` change the
    defaults; what the entry itself asks for is kept.
    """
    if sandbox != LOCAL_SANDBOX:
        return spec
    cpus = min(_setting("ARENA_HARBOR_LOCAL_CPUS", LOCAL_CPUS), os.cpu_count() or 1)
    memory = _setting("ARENA_HARBOR_LOCAL_MEMORY_MB", LOCAL_MEMORY_MB)
    return spec.model_copy(update={"cpus": spec.cpus or cpus, "memory_mb": spec.memory_mb or memory})


# -- trial slots ---------------------------------------------------------------------

# Trials at once on a cloud sandbox provider, across every run of the process (ABC-266): under the provider's plan
# (E2B's Hobby plan runs 10 to 20 sandboxes at once, depending on the source; Pro 100). `ARENA_HARBOR_<PROVIDER>_TRIALS`.
CLOUD_TRIALS = 8
# Seconds between two sandboxes starting on one cloud provider: E2B's Hobby plan creates one a second.
START_SPACING = 1.0
# How often a wait for a slot looks again.
POLL = 0.5


class Stopped(Exception):
    """A trial's wait for its sandbox provider's slot gave up: the run it is part of stopped (`Slots.hold(watch=...)`)."""


class Slots:
    """`limit` holders at a time, first come first served, across threads and their event loops.

    Polled: sweeps, their Harbor cells and environment checks run on event loops of their own threads, and a cancelled
    wait never holds a slot or a turn. Two holders start `spacing` seconds apart at least. `halve` lowers the limit
    for the holders still to come; `stop` lets none more in, and each wait then raises why once no slot is held.
    Slots made `beside` others start `spacing` seconds apart from theirs too; the rest is their own.
    """

    def __init__(self, limit: int, spacing: float = 0.0, beside: "Slots | None" = None):
        self.limit = max(1, limit)
        self.spacing = spacing
        self.held = 0
        # The last start and the lock it is read under, one for all the slots beside each other.
        self._lock: threading.Lock = beside._lock if beside else threading.Lock()
        self._last: list[float] = beside._last if beside else [float("-inf")]
        self._tickets = itertools.count()
        self._queue: list[int] = []
        self._halved = float("-inf")
        self._stop: BaseException | None = None

    # Shared by every copy of the program pieces that hold it: synalinks deep-copies them while it evaluates.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def halve(self, since: float) -> int | None:
        """Half the slots from now on, never below one, for a holder that began at `since` (`time.monotonic`): the new
        limit, or None when one that began after it already halved them (one burst halves once) or they are at one."""
        with self._lock:
            if since < self._halved or self.limit == 1:
                return None
            self.limit //= 2
            self._halved = time.monotonic()
            return self.limit

    def stop(self, why: BaseException) -> None:
        """Let no holder in from now on; every wait raises `why` once the holders in are done."""
        with self._lock:
            self._stop = self._stop or why

    async def drained(self) -> None:
        """Return at once unless the slots stopped; then wait for the last holder and raise why they stopped."""
        while self._stop is not None:
            if not self.held:
                raise copy.copy(self._stop)
            await asyncio.sleep(POLL)

    def _take(self, ticket: int) -> bool:
        with self._lock:
            now = time.monotonic()
            if self._stop or self._queue[0] != ticket or self.held >= self.limit or now - self._last[0] < self.spacing:
                return False
            self._queue.pop(0)
            self.held += 1
            self._last[0] = now
            return True

    @asynccontextmanager
    async def hold(self, watch: "Slots | None" = None):
        """Hold one slot; with `watch` (a run's slots, while one of them is held), give up with `Stopped` once it stops,
        waiting or as the slot comes, these slots left as they are."""
        with self._lock:
            ticket = next(self._tickets)
            self._queue.append(ticket)
        try:
            while not self._take(ticket):
                if watch is not None and watch._stop is not None:
                    raise Stopped()
                await self.drained()
                await asyncio.sleep(POLL)
        except BaseException:
            with self._lock:
                if ticket in self._queue:
                    self._queue.remove(ticket)
            raise
        try:
            if watch is not None and watch._stop is not None:
                raise Stopped()
            yield
        finally:
            with self._lock:
                self.held -= 1


# Names the pool a provider's slots are counted in, for a process that runs for several accounts at once: each pool has
# its own slots and reads its own limit, and their sandboxes still start `START_SPACING` apart: pools may share a key.
# Unset, every run of the process shares one, as every run on the local Docker does: it is one machine.
SANDBOX_POOL = "ARENA_HARBOR_SANDBOX_POOL"
_provider_slots: dict[tuple[str, str], Slots] = {}
_provider_slots_lock = threading.Lock()


def provider_slots(sandbox: str) -> Slots:
    """The process's slots on `sandbox`, or those of the pool the environment names (`SANDBOX_POOL`):
    `ARENA_HARBOR_LOCAL_TRIALS` on the local Docker (one by default), else `ARENA_HARBOR_<PROVIDER>_TRIALS`
    (`CLOUD_TRIALS`), read again each time so a changed setting applies."""
    local = sandbox == LOCAL_SANDBOX
    name = "ARENA_HARBOR_LOCAL_TRIALS" if local else f"ARENA_HARBOR_{re.sub(r'[^A-Z0-9]', '_', sandbox.upper())}_TRIALS"
    with _provider_slots_lock:
        slots = _provider_slots.setdefault((sandbox, ""), Slots(1))
        if (pool := os.environ.get(SANDBOX_POOL, "").strip()) and not local:
            slots = _provider_slots.setdefault((sandbox, pool), Slots(1, beside=slots))
        slots.limit = _setting(name, LOCAL_TRIALS if local else CLOUD_TRIALS)
        slots.spacing = 0.0 if local else START_SPACING
        return slots


@asynccontextmanager
async def sandbox_slot(sandbox: str, run: Slots | None = None):
    """Hold one of `sandbox`'s trial slots (`provider_slots`) while a trial or an environment check runs there; a trial
    of a `run` that stops meanwhile gives up with `Stopped`, before its sandbox starts."""
    async with provider_slots(sandbox).hold(watch=run):
        yield


# -- sandbox providers -------------------------------------------------------------

# The configured provider's own settings: a JSON object, handed to its Harbor environment.
SANDBOX_OPTIONS = "ARENA_HARBOR_SANDBOX_OPTIONS"


def sandbox_options() -> dict[str, Any]:
    """`ARENA_HARBOR_SANDBOX_OPTIONS`: the configured provider's settings, as Harbor's environment takes them; `{}` when unset.

    Only trials on `ARENA_HARBOR_SANDBOX`'s provider get them
    (`environment_config`); an environment's own `sandbox:`, when another
    provider, runs with none.

    A JSON object of the keyword arguments Harbor passes the provider's
    environment class (what `harbor run --ek` sets): the namespace, registry
    and node selector of the Kubernetes environment (`ack`), for instance.
    Which keys a provider takes is Harbor's to say. A value that is not a JSON
    object raises `ValueError` naming the variable: every trial would
    otherwise fail on it, and each failed row scores 0.
    """
    raw = (os.environ.get(SANDBOX_OPTIONS) or "").strip()
    if not raw:
        return {}
    try:
        options = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{SANDBOX_OPTIONS} is not JSON ({e}); it holds a JSON object of the provider's settings") from None
    if not isinstance(options, dict):
        raise ValueError(f"{SANDBOX_OPTIONS} must be a JSON object of the provider's settings, not {type(options).__name__}")
    return options


def environment_config(sandbox: str):
    """Harbor's `EnvironmentConfig` for a trial on provider `sandbox`: with `sandbox_options()` when it is the configured one.

    The options are the process-wide provider's (`ARENA_HARBOR_SANDBOX`'s)
    settings. Any other provider gets none: the local Docker a trial falls
    back to when the configured one cannot start, and a provider an
    environment names with `sandbox:` that is not the configured one.
    """
    from harbor.models.trial.config import EnvironmentConfig

    from openarena.programs.harbor_program import configured_sandbox

    return EnvironmentConfig(type=sandbox, kwargs=sandbox_options() if sandbox == configured_sandbox() else {})


# Harbor loads most providers' modules without their SDK and records the import as a `_HAS_<SDK>` flag of the
# module (or of its base class's module, whose SDK it needs too); cua-cloud's alone imports its SDK only as a sandbox
# starts, with no flag, so it is named here.
_LAZY_SDKS = {"cua-cloud": "cua_train"}


def sandbox_not_installed(name: str) -> str | None:
    """Why sandbox provider `name` is not installed here, its vendor SDK not importable, as one sentence; None when it is.

    A provider that needs no SDK (Docker) is always installed. The sentence
    names Harbor's extra for the provider when it has one.
    """
    import importlib.util

    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    from openarena.harbor_agents import pip_extra, sdk_flags

    extra = pip_extra(name)
    hint = f" (pip install 'harbor[{extra}]')" if extra else ""
    try:
        cls = EnvironmentFactory.get_environment_class(EnvironmentType(name))
    except Exception as e:  # noqa: BLE001 - an SDK the module imports as it loads, missing or broken, or a name Harbor does not have
        return f"{name} cannot be loaded: {e.__cause__ or e}{hint}"
    sdk = _LAZY_SDKS.get(name)
    try:
        found = sdk is None or importlib.util.find_spec(sdk) is not None
    except (ImportError, ValueError):  # a broken module, or a stub without a spec, under that name
        found = False
    return None if all(sdk_flags(cls)) and found else f"{name}'s SDK is not installed{hint}"


def sandbox_capabilities(name: str) -> dict[str, Any]:
    """What sandbox provider `name` can give: `{installed, gpus, no_network, allowlist}`.

    `installed` is True when the provider's vendor SDK can be imported here
    (always, for one that needs none, such as Docker); False when it cannot,
    or Harbor has no such provider (`sandbox_not_installed` says why).
    Whether the provider's credentials are set is `harbor_program.ready`'s
    to say. Each other flag is True, False, or None when the provider
    decides per sandbox (Docker's GPUs depend on the host).
    """
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    installed = sandbox_not_installed(name) is None
    try:
        cls = EnvironmentFactory.get_environment_class(EnvironmentType(name))
    except Exception:  # noqa: BLE001 - not installed: `sandbox_not_installed` says why
        return {"installed": False, "gpus": None, "no_network": None, "allowlist": None}
    try:
        caps = object.__new__(cls).capabilities  # a class constant for most providers
    except Exception:  # noqa: BLE001 - one that reads its instance decides per sandbox
        return {"installed": installed, "gpus": None, "no_network": None, "allowlist": None}
    return {"installed": installed, "gpus": caps.gpus, "no_network": caps.disable_internet, "allowlist": caps.network_allowlist}


def environment_problems(spec: EnvironmentSpec, sandbox: str) -> list[str]:
    """What of `spec` sandbox provider `sandbox` cannot give, one sentence each: every trial would fail on it."""
    caps = sandbox_capabilities(sandbox)
    missing = sandbox_not_installed(sandbox)
    problems = [missing] if missing else []
    if spec.gpus and caps["gpus"] is False:
        problems.append(f"{sandbox} sandboxes have no GPUs, and the environment asks for {spec.gpus}")
    if spec.network_mode == "no-network" and caps["no_network"] is False:
        problems.append(f"{sandbox} sandboxes cannot be cut off the network")
    if spec.network_mode == "allowlist" and caps["allowlist"] is False:
        problems.append(f"{sandbox} sandboxes cannot restrict the network to an allowlist")
    return problems


# -- what the agent did --------------------------------------------------------------


def _text(message: Any) -> str:
    """An ATIF `message` or observation `content`: a string, or content parts of which the text ones count."""
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    return "\n".join(part.get("text") or "" for part in message if isinstance(part, dict) and part.get("type") == "text")


def trajectory_messages(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """An ATIF trajectory's steps as chat messages: an agent step's tool calls, then one `tool` message per observation result."""
    roles = {"system": "system", "user": "user", "agent": "assistant"}
    messages: list[dict[str, Any]] = []
    for step in trajectory.get("steps") or []:
        if step.get("is_copied_context"):
            continue
        message: dict[str, Any] = {"role": roles.get(step.get("source"), "user"), "content": _text(step.get("message"))}
        calls = step.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [
                {"id": c.get("tool_call_id"), "type": "function", "function": {"name": c.get("function_name"), "arguments": c.get("arguments") or {}}}
                for c in calls
            ]
        messages.append(message)
        for result in (step.get("observation") or {}).get("results") or []:
            messages.append({"role": "tool", "tool_call_id": result.get("source_call_id"), "content": _text(result.get("content"))})
    return messages


def final_answer(messages: list[dict[str, Any]]) -> str:
    """The agent's last word: its last message with text."""
    return next((m["content"] for m in reversed(messages) if m["role"] == "assistant" and m["content"].strip()), "")


def find_trajectory(logs: Path) -> dict[str, Any]:
    """The agent's ATIF trajectory: `trajectory.json` in its logs, else the first one below them; `FileNotFoundError` without."""
    path = logs / "trajectory.json"
    if not path.is_file():
        path = next(iter(sorted(logs.rglob("trajectory.json"))), None) if logs.is_dir() else None
    if path is None:
        raise FileNotFoundError(f"the agent left no trajectory.json under {logs}")
    return json.loads(path.read_text())


# -- trying an environment -------------------------------------------------------------

PROBE_SH = """#!/bin/sh
# The arena's environment check: what the sandbox holds, one `name: value` line each.
echo "os: $( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || uname -s)"
echo "user: $(id -un 2>/dev/null || id -u)"
echo "workdir: $(pwd)"
for tool in python3 tmux git curl; do
  if command -v "$tool" >/dev/null 2>&1; then
    if [ "$tool" = tmux ]; then version=$(tmux -V 2>&1); else version=$("$tool" --version 2>&1 | head -n 1); fi
    echo "$tool: $version"
  else
    echo "$tool: missing"
  fi
done
"""
PROBE_SH += f'if [ -f {CLOCK_FILE} ]; then echo "clock: $(date +%s) $(tr -d \'\\n\' < {CLOCK_FILE})"; fi\n'
# The facts a check reports, by the name `PROBE_SH` prints each under.
PROBE_FACTS = ("os", "user", "workdir", "python3", "tmux", "git", "curl", "clock")


def probe_facts(output: str) -> dict[str, str]:
    """`PROBE_SH`'s `name: value` lines as facts, `clock` turned into the virtual time it read (or `unreadable`, never real time)."""
    facts = {}
    for line in output.splitlines():
        key, sep, value = line.partition(": ")
        if sep and key in PROBE_FACTS:
            facts[key] = value.strip()
    if "clock" in facts:
        try:
            read_at, _, raw = facts["clock"].partition(" ")
            clock = json.loads(raw)
            at = datetime.fromtimestamp(virtual_now(clock, float(read_at)), timezone.utc)
            facts["clock"] = f"{at:%Y-%m-%dT%H:%M:%SZ} (rate {clock['rate']:g})"
        except (ValueError, TypeError, KeyError, OverflowError, OSError):
            facts["clock"] = "unreadable"
    return facts


# What a check reports beside the probe's facts, by tool missing.
PROBE_NOTES = {
    "tmux": "tmux is missing: terminus-2 installs it at the start of every task, which needs a package manager and the network, and fails without; install it in the Dockerfile.",
    "python3": "python3 is missing: an agent that runs Python (most do) will fail; start from an image that has it.",
}


def probe_notes(facts: dict[str, str]) -> list[str]:
    """What of the probe's facts will trouble an agent, one sentence each."""
    notes = [note for tool, note in PROBE_NOTES.items() if facts.get(tool) == "missing"]
    if facts.get("clock") == "unreadable":
        notes.append(f"the clock at {CLOCK_FILE} cannot be read: something in the image or its healthcheck changed it, and every server that reads it will fail.")
    return notes


async def probe(spec: EnvironmentSpec, servers: dict[str, dict[str, Any]], context: Path | None, work: Path, sandbox: str) -> dict[str, Any]:
    """Start `spec` the way a task would, look inside, and stop it: `{ok, sandbox, seconds, facts, notes, error}`.

    One Harbor trial with the `oracle` agent, whose solution is `PROBE_SH`: the
    image is built or pulled, the healthcheck waited for and the network policy
    applied exactly as for an evaluation's rows, and the sandbox torn down.
    `context` is the environment's build context (its `environment/` folder).
    """
    import shutil
    import time
    import uuid

    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig
    from harbor.trial.trial import Trial

    problems = environment_problems(spec, sandbox)
    if problems:
        return {"ok": False, "sandbox": sandbox, "seconds": 0.0, "facts": {}, "notes": [], "error": "; ".join(problems)}
    name = f"check__{uuid.uuid4().hex[:8]}"
    task = work / "tasks" / name
    began = time.monotonic()
    try:
        for path, text in task_files(local_limits(spec, sandbox), servers).items():
            (task / path).parent.mkdir(parents=True, exist_ok=True)
            (task / path).write_text(text)
        (task / "instruction.md").write_text("The arena's environment check.\n")
        if context is not None and context.is_dir():
            shutil.copytree(context, task / "environment", dirs_exist_ok=True)
        (task / "environment").mkdir(exist_ok=True)
        (task / "solution").mkdir()
        (task / "solution" / "solve.sh").write_text(PROBE_SH)
        (task / "solution" / "solve.sh").chmod(0o755)
        # Harbor wants a task's tests even with the verifier off: one that runs nothing.
        (task / "tests").mkdir()
        (task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        (task / "tests" / "test.sh").chmod(0o755)
        config = TrialConfig(
            task=TaskConfig(path=task),
            trial_name=name,
            trials_dir=work / "trials",
            agent=AgentConfig(name="oracle"),
            environment=environment_config(sandbox),
            verifier=VerifierConfig(disable=True),
        )
        async with sandbox_slot(sandbox):
            result = await (await Trial.create(config)).run()
        out =work / "trials" / name / "agent" / "oracle.txt"
        facts = probe_facts(out.read_text() if out.is_file() else "")
        info = result.exception_info
        error = None
        if info is not None:
            said = " ".join((info.exception_message or "").split())
            error = f"{info.exception_type}: {said[:600]}" if said else info.exception_type
        elif not facts:
            code_file = work / "trials" / name / "agent" / "exit-code.txt"
            code = code_file.read_text().strip() if code_file.is_file() else ""
            if spec.workdir and not spec.dockerfile:
                # Every command starts in the working directory: one the prebuilt image lacks fails them all, agents' included.
                error = f"nothing could run in the sandbox (exit {code or '?'}): the image likely has no {spec.workdir}; create it in a Dockerfile (WORKDIR {spec.workdir}), or clear the working directory"
            else:
                error = f"the sandbox started, but nothing could run in it (exit {code or '?'})"
        notes = probe_notes(facts)
        return {"ok": error is None, "sandbox": sandbox, "seconds": round(time.monotonic() - began, 1), "facts": facts, "notes": notes, "error": error}
    except Exception as e:  # noqa: BLE001 - whatever stopped the check is its answer
        return {"ok": False, "sandbox": sandbox, "seconds": round(time.monotonic() - began, 1), "facts": {}, "notes": [], "error": f"{type(e).__name__}: {e}"}
    finally:
        shutil.rmtree(work / "tasks" / name, ignore_errors=True)
        shutil.rmtree(work / "trials" / name, ignore_errors=True)
