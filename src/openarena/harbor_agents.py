# License Apache 2.0: (c) 2026 Atena-Reply

"""Harbor 0.27's SWE-agent, fixed for the arena's tasks, and the providers Harbor hands Goose and Cline.

Harbor 0.27 runs SWE-agent on the task's working directory as a repository it resets, which an arena task's folder
rarely is; it reads one trajectory file at most, asks `pip show swe-agent` for the version and leaves SWE-agent 1.x's
usage unread. `run_trial` runs this class instead of Harbor's (`OWN_AGENTS`). `test_harbor_agents_are_for_harbor_0_27`
fails on any other Harbor, so a bump has to check each fix again.
"""

import json
import math
import re
from pathlib import Path

from harbor.agents.installed.cline.cline import ClineCli as HarborCline
from harbor.agents.installed.hermes import _NATIVE_PROVIDERS as HERMES_NATIVE
from harbor.agents.installed.hermes import _OPENAI_COMPATIBLE_PROVIDERS as HERMES_COMPATIBLE
from harbor.agents.installed.swe_agent import SweAgent as HarborSweAgent

# The providers Harbor 0.27 hands to Goose without a `model_api` option the arena does not pass, as Harbor names them
# (`gemini`, which it passes to Goose as `google`).
GOOSE_PROVIDERS = frozenset({"anthropic", "databricks", "gemini", "openai", "openrouter", "tetrate"})
# The providers each agent can call, as Harbor names them: Cline's are those whose key Harbor 0.27 hands it.
# Hermes's are its own providers, OpenRouter, and those Harbor reaches through their OpenAI-compatible endpoint: Harbor 0.27
# refuses any other (before 0.25 it sent them to OpenRouter whole).
PROVIDERS = {
    "goose": GOOSE_PROVIDERS,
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
_PRICES: dict[str, tuple[float, float]] = {}


def _unit_price(model: str) -> tuple[float, float] | None:
    """The arena's whole price per token for `model` (`lookups.prices.model_price`), or None when no source has one now."""
    if model in _PRICES:
        return _PRICES[model]
    try:
        from openarena.lookups.prices import model_price

        price = model_price(model)
    except Exception:  # noqa: BLE001 - a price unread costs the cell its cost, never the trial
        return None
    if price is None or not price.complete:
        return None
    _PRICES[model] = (price.input, price.output)
    return _PRICES[model]


def _priced(model: str | None, tokens_in: int | None, tokens_out: int | None) -> float | None:
    """Tokens at the arena's price for `model`, or None when no source has a whole price or a side's tokens are unknown."""
    if not model or tokens_in is None or tokens_out is None or not (tokens_in or tokens_out) or not (price := _unit_price(model)):
        return None
    return tokens_in * price[0] + tokens_out * price[1]


# A version SWE-agent's package says (`1.1.0`): anything else its command printed (a traceback) is no version.
VERSION = re.compile(r"^\d+(\.\d+)+\S*$")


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
            context.cost_usd = cost if cost else _priced(self.model_name, context.n_input_tokens, context.n_output_tokens)

    # Makes the working directory the repository harbor/agents/installed/swe_agent.py `SweAgent.run` (Harbor 0.27.0) names.
    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if "sweagent run" in command:
            if SWE_REPO not in command:  # a Harbor that names another repository: the commit would be for nothing, silently
                raise RuntimeError(f"SWE-agent's command no longer holds Harbor 0.27's repository argument {SWE_REPO!r}: "
                                   "update openarena.harbor_agents.SweAgent")
            command = SWE_GIT_INIT + command
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
