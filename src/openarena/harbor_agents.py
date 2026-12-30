# License Apache 2.0: (c) 2026 Atena-Reply

"""Harbor 0.27's SWE-agent, OpenCode and ACP runner, fixed for the arena's tasks, and the providers Harbor hands Goose and Cline.

Harbor 0.27 runs SWE-agent on the task's working directory as a repository it resets, which an arena task's folder
rarely is; it reads one trajectory file at most, asks `pip show swe-agent` for the version and leaves SWE-agent 1.x's
usage unread. It fails an OpenCode run that finished, on the exit code OpenCode gives it. Its ACP runner fails to start
on the SDK it installs, and its ACP agent gets no key for the model it drives and writes in the working directory.
`run_trial` runs these classes instead of Harbor's (`OWN_AGENTS`). `test_harbor_agents_are_for_harbor_0_27`
fails on any other Harbor, so a bump has to check each fix again.

This is the one module that reaches Harbor's private names (`HARBOR_PRIVATE`, each with the upstream change that would
make it public or unneeded); the rest of the engine goes through it. Removing a fix once Harbor ships it is one change here.
"""

import contextlib
import json
import math
import os
import re
from pathlib import Path

from harbor.agents.agent_auth_resolution import PROVIDERS as HARBOR_ACCESS
from harbor.agents.installed.acp import AcpAgent as HarborAcp
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.cline.cline import ClineCli as HarborCline
from harbor.agents.installed.hermes import _NATIVE_PROVIDERS as HERMES_NATIVE
from harbor.agents.installed.hermes import _OPENAI_COMPATIBLE_PROVIDERS as HERMES_COMPATIBLE
from harbor.agents.installed.opencode import OpenCode as HarborOpenCode
from harbor.agents.installed.swe_agent import SweAgent as HarborSweAgent

# Every private name of Harbor 0.27 the engine reaches, from this module only: what it serves, and where upstream it lives
# (the v0.27.0 source; the fix to propose is drafted under ABC-254, never filed without the user's go). A name Harbor makes
# public, or a fix it ships, leaves this table and its use here. `test_harbor_agents_are_for_harbor_0_27` checks each still exists.
_V027 = "https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor"
HARBOR_PRIVATE: dict[str, tuple[str, str]] = {
    "harbor.agents.installed.base:BaseInstalledAgent._exec": (
        "OpenCode: exit 1 after a finished run, failed under pipefail (harbor#4277)", f"{_V027}/agents/installed/base.py#L1044"),
    "harbor.agents.installed.base:BaseInstalledAgent._classify_exec_error": (
        "OpenCode: the command's output, read back in `_exec`", f"{_V027}/agents/installed/base.py#L1006"),
    "harbor.agents.installed.swe_agent:SweAgent._find_trajectory_file": (
        "SWE-agent: the newest trajectory, where Harbor asserts one at most", f"{_V027}/agents/installed/swe_agent.py#L589"),
    "harbor.agents.installed.acp:AcpAgent._build_dependencies_command": (
        "ACP runner: its SDK pinned to the last 0.x", f"{_V027}/agents/installed/acp.py#L648"),
    "harbor.agents.base:BaseAgent._extra_env": (
        "ACP agent: the key of the model it drives", f"{_V027}/agents/base.py#L172"),
    "harbor.agents.installed.hermes:_NATIVE_PROVIDERS": ("Hermes: the providers it calls", f"{_V027}/agents/installed/hermes.py#L46"),
    "harbor.agents.installed.hermes:_OPENAI_COMPATIBLE_PROVIDERS": (
        "Hermes: the providers it reaches through their OpenAI-compatible endpoint", f"{_V027}/agents/installed/hermes.py#L57"),
    "harbor.agents.installed.base:BaseInstalledAgent._version": (
        "Hermes: the branch or tag a trial asked for", f"{_V027}/agents/installed/base.py#L737"),
    "harbor.agents.installed.hermes:Hermes._version_was_pinned": (
        "Hermes: whether a trial asked for a version", f"{_V027}/agents/installed/hermes.py#L256"),
    "harbor.environments.factory:_ENVIRONMENT_REGISTRY": (
        "Sandboxes: the pip extra a provider's SDK comes with", f"{_V027}/environments/factory.py#L33"),
    "harbor.environments.e2b:_HAS_E2B": (
        "Sandboxes: whether a provider's SDK imports (every provider module's `_HAS_*`)", f"{_V027}/environments/e2b.py#L89"),
}


def asked_version(agent) -> str | None:
    """The version a trial's config asked of an installed agent (a branch, tag or release), or None: its own pin applies."""
    return agent._version if agent._version_was_pinned else None


def pip_extra(sandbox: str) -> str | None:
    """Harbor's pip extra for sandbox provider `sandbox` (`e2b` for E2B), or None: one that needs none, or no such provider."""
    from harbor.environments.factory import _ENVIRONMENT_REGISTRY

    return next((e.pip_extra for t, e in _ENVIRONMENT_REGISTRY.items() if t.value == sandbox), None)


def sdk_flags(cls) -> list[bool]:
    """The `_HAS_*` flags of the modules behind a sandbox provider's class: each says whether an SDK it needs imports."""
    import sys

    modules = {sys.modules[base.__module__] for base in cls.__mro__}
    return [value for module in modules for key, value in vars(module).items() if key.startswith("_HAS_")]


# The providers Harbor 0.27 hands to Goose without a `model_api` option the arena does not pass, as Harbor names them
# (`gemini`, which it passes to Goose as `google`).
GOOSE_PROVIDERS = frozenset({"anthropic", "databricks", "gemini", "openai", "openrouter", "tetrate"})
# The providers each agent can call, as Harbor names them: Cline's are those whose key Harbor 0.27 hands it.
# Hermes's are its own providers, OpenRouter, and those Harbor reaches through their OpenAI-compatible endpoint: Harbor 0.27
# refuses any other (before 0.25 it sent them to OpenRouter whole).
PROVIDERS = {
    "goose": GOOSE_PROVIDERS,
    # Cursor's own models, with a Cursor key: no provider litellm routes, and none refused, as Harbor names none.
    "cursor-cli": frozenset(),
    "cline-cli": frozenset(HarborCline.PROVIDER_API_KEY_ENVS),
    "hermes": frozenset(HERMES_NATIVE) | {"openrouter"} | HERMES_COMPATIBLE,
}

# Harbor 0.27's repository argument (harbor-framework/harbor#3715): the working directory, as it is, like /testbed.
SWE_REPO = '--env.repo.type=preexisting "--env.repo.repo_name=$(if [ -d /testbed ]; then echo /testbed; else pwd; fi)"'
# SWE-agent resets the repository and builds its patch with git, and an arena task's folder is rarely a repository
# (harbor-framework/harbor#3713, left open upstream): it becomes one, its files committed, so the reset keeps them. The reset's
# `git restore .` fails on a commit without a file, so an empty folder gets a `.gitkeep`. Only a repository rooted here
# counts: SWE-agent would reset a parent one whole. The verifier then finds a `.git` (and maybe a `.gitkeep`) in the
# folder: harmless, since a task whose tests read git state ships a repository, for which nothing is made.
SWE_GIT_INIT = (
    '[ -d /testbed ] || [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ] || { git init -q && git add -A && '
    '{ [ -n "$(git ls-files)" ] || { touch .gitkeep && git add .gitkeep; }; } && '
    "git -c user.name=arena -c user.email=arena@localhost commit -qm task; } || "
    'echo "arena: could not make $(pwd) a git repository with its files committed, which SWE-agent needs" >&2\n'
)
# SWE-agent's default tools (`edit_anthropic`) run a bare `pip install tree-sitter-languages`, which has no wheel past
# Python 3.12, and then run with the PATH's `python3`: the venv Harbor's install makes (uv, Python 3.12). That venv has no
# pip, so the bare `pip` was the task image's (Python 3.13 on 41 of Terminal Bench 2.0's 89 tasks, none on ubuntu:24.04)
# and the tools' setup failed before the first model call. With its own pip, the venv takes their packages.
SWE_VENV_PIP = (
    'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; '
    "uv pip install --python /opt/sweagent-venv/bin/python pip"
)


def _count(value) -> float | None:
    """A usage number SWE-agent wrote, or None for anything that is not one (a string, a bool, a negative, an infinity)."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    return value if ok else None


def _model_stats(agent: "SweAgent") -> dict | None:
    """`info.model_stats` of the trial's SWE-agent trajectory, or None: none written, unreadable, cut short, another shape."""
    try:
        path = agent._find_trajectory_file() or Path(agent.logs_dir) / "swe-agent.trajectory.json"
        info = json.loads(Path(path).read_text()).get("info")
    except (OSError, ValueError, AttributeError):
        return None
    stats = info.get("model_stats") if isinstance(info, dict) else None
    return stats if isinstance(stats, dict) else None


# Whole prices per token already read, by model: a found price is kept for the process (its first read may wait on
# OpenRouter, and every SWE-agent trial of a run asks the same model); a failed or partial read is never kept, so the next
# trial asks again. shortcut: a price that changes upstream is seen at the backend's next start; add an expiry if runs span days.
_PRICES: dict[str, tuple[float, float, float | None]] = {}


def _unit_price(model: str) -> tuple[float, float, float | None] | None:
    """The arena's whole price per token for `model` (`lookups.prices.model_price`): input, output, and a cached input
    token's when its source has one; None when no source has a whole price now."""
    if model in _PRICES:
        return _PRICES[model]
    try:
        from openarena.lookups.prices import model_price

        price = model_price(model)
    except Exception:  # noqa: BLE001 - a price unread costs the cell its cost, never the trial
        return None
    if price is None or not price.complete:
        return None
    _PRICES[model] = (price.input, price.output, price.cache_read)
    return _PRICES[model]


def token_cost(model: str | None, tokens_in: int | None, tokens_out: int | None, cached: int | None = None) -> float | None:
    """Tokens at the arena's price for `model`, or None when no source has a whole price or a side's tokens are unknown.
    Without `cached`, `tokens_in` is billed whole at the input rate: an agent that reports its cache reads apart passes the
    fresh input, a floor, and one that does not passes all it sent. With it, those reads are billed at the price source's
    cache rate and the rest of `tokens_in` at the input rate; None when the source has no cache rate for them."""
    if not model or tokens_in is None or tokens_out is None or not (tokens_in or tokens_out) or not (price := _unit_price(model)):
        return None
    rate_in, rate_out, rate_cached = price
    cached = cached or 0
    if cached and rate_cached is None and rate_in:
        return None
    # More cache reads than input is an input that leaves them out: both are billed.
    fresh = tokens_in - cached if cached <= tokens_in else tokens_in
    return fresh * rate_in + cached * (rate_cached or 0.0) + tokens_out * rate_out


# A version SWE-agent's package says (`1.1.0`): anything else its command printed (a traceback) is no version.
VERSION = re.compile(r"^\d+(\.\d+)+\S*$")


def json_events(output: str | None) -> list[dict]:
    """The JSON objects of an agent's line-by-line event stream (OpenCode's `run --format=json`), read as Harbor's
    `OpenCode._parse_stdout` reads its log: one per line, a line that is not one skipped."""
    events = []
    for line in (output or "").splitlines():
        try:
            event = json.loads(line.strip())
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def finished(events: list[dict]) -> bool:
    """Whether an OpenCode stream ended as a finished run: no `error` event, the last a `step_finish` with reason `stop`."""
    last = events[-1] if events else {}
    part = last.get("part") if isinstance(last.get("part"), dict) else {}
    return last.get("type") == "step_finish" and part.get("reason") == "stop" and not any(e.get("type") == "error" for e in events)


class OpenCode(HarborOpenCode):
    # Harbor 0.27 runs every command under pipefail (harbor-framework/harbor#4277), so `opencode run ... | tee` fails on
    # OpenCode's own exit code, which `tee` hid before; OpenCode 1.19.6 exits 1 after a run that finished. Exit 1 is taken for
    # the success it is when the run's stream (the command's stdout, which `tee` copies whole) ended finished; any other exit
    # code, and any other error Harbor names from the output, stays the error it was.
    def _classify_exec_error(self, command, result):
        error = super()._classify_exec_error(command, result)
        error.result = result  # read by `_exec`, which raises the error and has no other way to the output
        return error

    async def _exec(self, environment, command, *args, **kwargs):
        try:
            return await super()._exec(environment, command, *args, **kwargs)
        except NonZeroAgentExitCodeError as error:
            result = getattr(error, "result", None)
            if type(error) is not NonZeroAgentExitCodeError or " run --format=json " not in command or result is None:
                raise
            if result.return_code != 1 or not finished(json_events(result.stdout)):
                raise
            self.logger.warning(f"OpenCode exited {result.return_code} after a finished run: taken as done")
            return result


# The ACP SDK Harbor 0.27's runner (`acp_runner.py`) is written against: 1.0 dropped `text_block`, which it imports.
ACP_SDK = "agent-client-protocol==0.12.1"


def provider_keys(model: str | None) -> dict[str, str]:
    """The key of `model`'s provider (a `provider/model` id) from the arena's environment, under every name Harbor knows
    it by (`google` is `gemini`: GOOGLE_API_KEY, GEMINI_API_KEY...); empty when none is set. Each ACP agent reads its own
    name, which Harbor does not say: Gemini CLI reads GEMINI_API_KEY where the arena may hold GOOGLE_API_KEY."""
    from openarena.harbor import provider_aliases

    prefix = (model or "").split("/", 1)[0]
    access = HARBOR_ACCESS.get(provider_aliases().get(prefix, prefix))
    names = access.api_key_candidate_names if access else []
    value = next((os.environ[name] for name in names if os.environ.get(name)), None)
    return dict.fromkeys(names, value) if value else {}


class Acp(HarborAcp):
    # Harbor 0.27 installs its runner's SDK unpinned, and every release since 1.0 fails the runner's import: it is pinned
    # to the last 0.x. Harbor hands an ACP agent no key (`MODEL_CONNECTION` is None), so the agent could not call the
    # model it drives: the key of the model's provider is handed to it, as Harbor hands one to its own agents. And it writes
    # the agent's registry entry, which it never reads back, under the working directory: `/` once a sandbox of this process
    # mounted a folder (libfuse moves it there). It goes in the trial's own logs.
    def __init__(self, *args, logs_dir, **kwargs):
        kwargs.setdefault("registry_cache_dir", Path(logs_dir) / "acp-registry")
        super().__init__(*args, logs_dir=logs_dir, **kwargs)
        for name, value in provider_keys(self.model_name).items():
            self._extra_env.setdefault(name, value)

    def _build_dependencies_command(self, kind):
        command, pinned = re.subn(
            r"(pip install --python \S+) agent-client-protocol$", rf"\1 {ACP_SDK}", super()._build_dependencies_command(kind), flags=re.M
        )
        if pinned != 1:
            raise RuntimeError("Harbor's ACP runner install changed: check the SDK it needs (openarena.harbor_agents.ACP_SDK)")
        return command

    # Harbor 0.27 copies the agent's `inputTokens` and `outputTokens`, which OpenCode sends without its cache and its
    # thinking, though Harbor's own counts hold both; and it keeps the agent's version in `metadata` alone. What the
    # agent's total says is outside the two is put back, and the version written where a trial's line reads it.
    def populate_context_post_run(self, context) -> None:
        super().populate_context_post_run(context)
        said = (context.metadata or {}).get("acp") or {}
        usage = (said.get("prompt_response") or {}).get("usage") or {}
        total, sent, got = (_count(usage.get(key)) for key in ("totalTokens", "inputTokens", "outputTokens"))
        if None not in (total, sent, got):
            cache = sum(_count(usage.get(key)) or 0 for key in ("cachedReadTokens", "cachedWriteTokens"))
            extra = total - sent - got
            if extra in (cache, cache + (_count(usage.get("thoughtTokens")) or 0)):
                context.n_input_tokens, context.n_output_tokens = int(sent + cache), int(got + extra - cache)
        if version := (said.get("agent_info") or {}).get("version"):
            from openarena.harbor_versions import FILE

            with contextlib.suppress(OSError):  # a version unsaid, never a trial failed
                (self.logs_dir / FILE).write_text(str(version))


class SweAgent(HarborSweAgent):
    # Harbor 0.27's finder asserts one trajectory at most, which would raise into the trial: the newest one is read, by
    # modification time, and between two of the same time the last by path.
    def _find_trajectory_file(self) -> Path | None:
        try:
            found = sorted(Path(self.logs_dir, "swe-agent-output").glob("**/*.traj"), key=lambda p: (p.stat().st_mtime, str(p)))
        except OSError:
            return None
        return found[-1] if found else None

    def parse_version(self, stdout: str) -> str:
        lines = stdout.strip().splitlines()
        return lines[-1].strip() if lines and VERSION.match(lines[-1].strip()) else ""

    # harbor/agents/installed/swe_agent.py asks `pip show swe-agent`: the venv uv made has no pip, and the package is `sweagent`.
    # The venv is Harbor's install's; a SWE-agent the image brings elsewhere is read with the PATH's python.
    def get_version_command(self) -> str | None:
        return (
            'p=/opt/sweagent-venv/bin/python; [ -x "$p" ] || p=python3; '
            "\"$p\" -c \"import importlib.metadata as m; print(m.version('sweagent'))\""
        )

    # Harbor 0.27 reads `info.total_cost`, `input_tokens` and `output_tokens`; SWE-agent 1.x writes its usage under
    # `info.model_stats` (`instance_cost`, `tokens_sent`, `tokens_received`). Harbor's numbers stand when it found any. The
    # cost is SWE-agent's own when above 0, else its tokens at the arena's price: litellm, which SWE-agent asks, has no price
    # for an `openrouter/...` id and SWE-agent then writes 0. Nothing reported stays None, never 0.
    def populate_context_post_run(self, context) -> None:
        super().populate_context_post_run(context)
        stats = _model_stats(self) or {}
        sent, received, cost = (_count(stats.get(key)) for key in ("tokens_sent", "tokens_received", "instance_cost"))
        context.n_input_tokens = context.n_input_tokens or (int(sent) if sent is not None else None)
        context.n_output_tokens = context.n_output_tokens or (int(received) if received is not None else None)
        if not context.cost_usd:
            context.cost_usd = cost if cost else token_cost(self.model_name, context.n_input_tokens, context.n_output_tokens)

    async def install(self, environment) -> None:
        await super().install(environment)
        await self.exec_as_root(environment, command=SWE_VENV_PIP)

    # Makes the working directory the repository harbor/agents/installed/swe_agent.py `SweAgent.run` (Harbor 0.27.0) names.
    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if "sweagent run" in command:
            if SWE_REPO not in command:  # a Harbor that names another repository: the commit would be for nothing, silently
                raise RuntimeError(f"SWE-agent's command no longer holds Harbor 0.27's repository argument {SWE_REPO!r}: "
                                   "update openarena.harbor_agents.SweAgent")
            command = SWE_GIT_INIT + command
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
