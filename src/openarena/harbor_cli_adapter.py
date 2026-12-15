# License Apache 2.0: (c) 2026 Atena-Reply

"""An adapter that runs a command-line harness Harbor does not ship as a Harbor agent: a spec of class attributes and three hooks.

Harbor installs and runs the agents it ships (about fifty, each a `BaseInstalledAgent` written by hand: it has no generic
command-line agent); any other command-line harness needs the same parts every time: install it unless the image has it, run
it with the model and its key, turn what it printed into the ATIF trajectory, count its tokens and cost. `CliAdapter` is those
parts. An adapter for one harness subclasses it, fills in the attributes (`NAME`, `VERSION`, `MODEL_PROVIDERS`, `CHECK`,
`INSTALL`, `COMMAND`, `ENV`...) and writes `parse`, a function of the harness's events. It is named in a dataset's
`harbor.agent` as `module.path:ClassName` (the module is allowed by `OPENARENA_HARBOR_AGENT_MODULES`, as for any class of
one's own), and works the same through the Python SDK. The harness itself is used as published: through its command line, its
environment and the files it writes, never patched.

What the base class takes care of, so an adapter does not:

- **Install**: `INSTALL` runs as root with the version in `$OPENARENA_AGENT_VERSION`, unless `CHECK` already prints that version.
- **The model**: its provider must be one of `MODEL_PROVIDERS` and the arena must hold a key for it, checked when the install
  starts. `model_env` says how the harness is told the model and the key (by default, the key under the names Harbor knows its
  provider by, and the model as `$OPENARENA_PROVIDER` and `$OPENARENA_MODEL`).
- **The instruction** reaches the command in `$OPENARENA_INSTRUCTION`, not in the command string Harbor runs and logs or a shell
  parses. (A harness that takes it as an argument, `-p "$OPENARENA_INSTRUCTION"`, has it in its own process's arguments.)
- **Logs**: the command writes its event stream to `$OPENARENA_OUTPUT`, a file of `OUTPUT` in the agent's log folder
  (`$OPENARENA_LOGS`), which Harbor downloads, a timed-out run's too. The base class reads it as lines of JSON (`json_events`).
- **Params**: an adapter declares the model params it honours as fields of its `options_model`, each marked `Env("NAME")`
  (`harbor.agents.options`), and says so in its `capabilities` (`AgentCapabilities(atif=True, reasoning_effort=True)`, which
  Harbor checks); the model entry's `reasoning_effort` and the like reach the harness, a value it does not accept is left out.
- **Trajectory and usage**: `parse` returns the ATIF trajectory; it is written where Harbor reads it, and its final metrics fill
  the trial's tokens and cost. A cost the harness left out (or reported as 0) is its prompt and completion tokens at the arena's
  price (`harbor_agents.token_cost`, as SweAgent's): the one rule for every agent, so a cache-aware price is a change there.
"""

import json
from pathlib import Path
from typing import Any, ClassVar

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory

from openarena.harbor_agents import json_events, provider_keys, token_cost

# The environment a harness's command reads. `OPENARENA_` is a prefix a dataset's `agent_env` may not set.
INSTRUCTION_ENV = "OPENARENA_INSTRUCTION"
VERSION_ENV = "OPENARENA_AGENT_VERSION"
OUTPUT_ENV = "OPENARENA_OUTPUT"
LOGS_ENV = "OPENARENA_LOGS"


class CliAdapter(BaseInstalledAgent):
    capabilities = AgentCapabilities(atif=True)
    options_model = InstalledAgentOptions
    instruction: str | None = None

    NAME: ClassVar[str]
    # The version installed when the dataset asks for none: a commit, tag or release as `INSTALL` takes it.
    VERSION: ClassVar[str]
    # The providers the harness can call, as Harbor names them (`gemini`, not `google`; the ids' prefixes in litellm's names).
    MODEL_PROVIDERS: ClassVar[frozenset[str]]
    # Harbor's names for the system packages `INSTALL` needs (`git`, `python3`...), made sure of before it runs.
    DEPENDENCIES: ClassVar[tuple[str, ...]] = ()
    # Prints the installed version, and fails or prints nothing when there is none: when it prints the wanted one, nothing is installed.
    CHECK: ClassVar[str]
    # A root shell script that installs `$OPENARENA_AGENT_VERSION` (it runs under `set -e`); `CHECK` prints that version afterwards.
    INSTALL: ClassVar[str]
    # The shell command of a run, as the agent user: the instruction is `$OPENARENA_INSTRUCTION`, the event stream goes to
    # `$OPENARENA_OUTPUT`, and a non-zero exit fails the trial (a harness whose exit code says less ends with `; exit 0`, see `check`).
    COMMAND: ClassVar[str]
    # The file of the agent's log folder the command writes its events to, one JSON object a line.
    OUTPUT: ClassVar[str] = "output.jsonl"
    # The environment every run gets (what is the same for every model).
    ENV: ClassVar[dict[str, str]] = {}

    @classmethod
    def name(cls) -> str:
        return cls.NAME

    def get_version_command(self) -> str | None:
        return self.CHECK

    def model_env(self, provider: str, model: str, key: str) -> dict[str, str]:
        """The environment that tells the harness its model (`model` is the id without the `provider/`) and the key.
        By default the key under the names Harbor knows its provider by, and the model as `OPENARENA_PROVIDER` and
        `OPENARENA_MODEL`: a harness that reads its model from elsewhere overrides this, or it runs its own default."""
        return {
            **provider_keys(self.model_name),
            "OPENARENA_PROVIDER": provider,
            "OPENARENA_MODEL": model,
        }

    def check(self, stdout: str) -> None:
        """Raise when the run, which exited 0, did not finish; `stdout` is what the command printed."""

    def parse(self, events: list[dict[str, Any]], instruction: str | None) -> Trajectory | None:
        """The ATIF trajectory of the run from its `events` (what the command wrote to `$OPENARENA_OUTPUT`, as JSON objects) and the
        `instruction` it was given; None when the run left none. Anything else the harness leaves in the log folder is `self.logs_dir`."""
        raise NotImplementedError

    def route(self) -> tuple[str, str, str]:
        """`(provider, model id, key)` of the model under test, or a ValueError that says what is missing."""
        from openarena.harbor import provider_aliases

        prefix, _, model = (self.model_name or "").partition("/")
        if provider_aliases().get(prefix, prefix) not in self.MODEL_PROVIDERS or not model:
            raise ValueError(
                f"{self.NAME} drives {', '.join(sorted(self.MODEL_PROVIDERS))} models, as `provider/model`; {self.model_name!r} is none of them"
            )
        if not (keys := provider_keys(self.model_name)):
            raise ValueError(f"No API key for {self.NAME}'s provider {prefix!r}: set it in the arena's settings or its environment")
        return prefix, model, next(iter(keys.values()))

    async def install(self, environment) -> None:
        self.route()
        wanted = self.version() or self.VERSION
        found = await self.exec_as_agent(environment, command=f"(\n{self.CHECK}\n) 2>/dev/null || true")
        if self.parse_version(found.stdout or "") == wanted:
            self.logger.debug(f"{self.NAME} {wanted} is in the image: its install is skipped")
            return
        if self.DEPENDENCIES:
            await self.ensure_system_dependencies(environment, self.DEPENDENCIES)
        await self.exec_as_root(environment, command=f"set -e\n{self.INSTALL}", env={VERSION_ENV: wanted})

    @with_prompt_template
    async def run(self, instruction: str, environment, context: AgentContext) -> None:
        self.instruction = instruction
        logs = str(self.environment_logs_dir)
        model = self.model_env(*self.route())
        # A dataset's `agent_env` is applied on top of this environment: it must not swap the model the cell is recorded under.
        if clash := sorted(self.extra_env.keys() & model.keys()):
            raise ValueError(f"The dataset's agent_env sets {', '.join(clash)}, which {self.NAME} takes from the model under test")
        env = {
            **self.ENV,
            **self.resolve_env_vars(),
            **model,
            INSTRUCTION_ENV: instruction,
            LOGS_ENV: logs,
            OUTPUT_ENV: f"{logs}/{self.OUTPUT}",
        }
        done = await self.exec_as_agent(environment, command=self.COMMAND, env=env)
        self.check(done.stdout or "")

    def populate_context_post_run(self, context: AgentContext) -> None:
        logs = Path(self.logs_dir)
        try:
            # A harness cut short leaves what it wrote so far: a trajectory that cannot be read must not cost the trial its score.
            output = (logs / self.OUTPUT).read_text(encoding="utf-8", errors="replace")
            trajectory = self.parse(json_events(output), self.instruction)
        except OSError:
            return
        except Exception:  # noqa: BLE001 - the adapter's parser is its author's
            self.logger.exception(f"{self.NAME}: its output could not be read as a trajectory")
            return
        if not isinstance(trajectory, Trajectory):
            if trajectory is not None:
                self.logger.error(f"{self.NAME}: parse returned {type(trajectory).__name__}, not a Trajectory")
            return
        if (metrics := trajectory.final_metrics) is not None:
            prompt, completion = metrics.total_prompt_tokens, metrics.total_completion_tokens
            if prompt is not None and completion is not None:
                context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens = prompt, completion, metrics.total_cached_tokens or 0
                # A reported 0 is priced again, as SweAgent's: a harness that asks litellm writes 0 for an id it has no price for.
                metrics.total_cost_usd = metrics.total_cost_usd or token_cost(self.model_name, prompt, completion)
            context.cost_usd = metrics.total_cost_usd
        # After the cost, so that a trial cut short (`cut_usage` reads `final_metrics`) finds it in the file too.
        try:
            (logs / "trajectory.json").write_text(json.dumps(trajectory.to_json_dict(), indent=2), encoding="utf-8")
        except OSError:  # the usage is already in the context: an unwritable log folder must not cost the trial its score
            self.logger.exception(f"{self.NAME}: its trajectory could not be written")
