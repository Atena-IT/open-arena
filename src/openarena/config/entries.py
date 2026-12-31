# License Apache 2.0: (c) 2026 Atena-Reply

"""The strict schema of every registry entry: what a `configs/<registry>.yaml` may hold under a name.

One model per registry, each refusing a field it does not know:
`ModelEntry`, `RewardEntry`, `DatasetEntry`, `McpServerEntry`,
`A2aAgentEntry`, `EnvironmentEntry`, `EvaluationEntry`, `LeaderboardEntry`. The same models
read a run's `config.yaml` (`Config`), back `openarena check`
(`check.py`, which turns their errors into fixes) and are what the app's
API models extend (`data_models`, adding the registry `name` and what the
server works out). A validator that refuses something raises `Invalid`,
carrying how to fix it.

The `*Spec` models are the part of an entry that says how to reach the
thing (a model id and its params, an MCP connection, an A2A agent's address, a
Harbor sandbox, a sweep's grid), which the app also takes alone to check or launch it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, computed_field, field_validator, model_validator

from openarena.config.errors import Invalid
from openarena.config.model_types import MODEL_TYPES, Modality, ModelKind, clean_modalities
from openarena.config.tags import TagFilter, Tags

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
NAME_MAX_LENGTH = 128
# A registry key: what other entries name this one by.
Name = Annotated[str, Field(pattern=NAME_PATTERN, max_length=NAME_MAX_LENGTH)]
_NAME = TypeAdapter(Name)


def is_name(value: Any) -> bool:
    """Whether `value` is a registry key, by the very rule every `Name` of the schema applies."""
    try:
        _NAME.validate_python(value, strict=True)
    except ValueError:
        return False
    return True

Direction = Literal["max", "min"]

# The blocks that say what answers a dataset's rows; at most one is set.
KIND_BLOCKS = ("generator", "agent", "a2a", "embedding", "tools", "harbor")
# Keys the engine reads at a dataset's top level; they cannot be provider kwargs.
ARENA_KEYS = ("type", *KIND_BLOCKS, "reward", "metrics")

# What each MCP transport reads, per the MCP client's sessions; what a transport does not read is refused.
TRANSPORT_FIELDS: dict[str, tuple[str, ...]] = {
    "stdio": ("command", "args", "env", "cwd"),
    "streamable_http": ("url", "headers"),
    "sse": ("url", "headers"),
    "websocket": ("url",),
}
McpTransport = Literal["stdio", "streamable_http", "sse", "websocket"]

# Keys a reward's block carries itself; they cannot double as constructor kwargs.
RESERVED_REWARD_KEYS = ("name", "direction")


def _blank_is_none(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _clean_args(args: list[str]) -> list[str]:
    return [a for a in (x.strip() for x in args) if a]


def sandbox_types() -> list[str]:
    """The sandbox providers Harbor knows (its `EnvironmentType`s: docker, e2b, daytona, modal, ...), read off Harbor when asked."""
    from harbor.models.environment_type import EnvironmentType

    return [t.value for t in EnvironmentType]


def _http_url(url: str, example: str) -> str:
    if not url.lower().startswith(("http://", "https://")):
        raise Invalid(f"`url` must start with http:// or https://, got {url!r}", f"write the full address, e.g. `url: {example}`")
    return url.rstrip("/")


def _clean_mapping(mapping: dict[str, str], what: str) -> dict[str, str]:
    cleaned = {k.strip(): v for k, v in mapping.items() if k.strip()}
    for key in cleaned:
        if any(c.isspace() for c in key):
            raise Invalid(f"{what} {key!r} must not contain whitespace", f"rename {key!r} without spaces, e.g. {key.replace(' ', '_')!r}")
    return cleaned


# -- metrics and the agent block ---------------------------------------------

# The measurements where less is better: what the calls spend (tokens, money,
# time) and how often they fail, read off the metric's snake_case name, so the
# reward / embedding / optimizer / per-call variants (`reward_cost`,
# `avg_embedding_latency`, `avg_output_tokens_per_call`) follow. Rates
# (`throughput`, `tokens_per_second`, `cache_hit_rate`) and cached tokens are
# better higher.
_LOWER_IS_BETTER = re.compile(
    r"((?<!cached_)tokens|token_share|cost|latency|time_to_[a-z_]+|elapsed_time|error_rate|failed_calls|fallback_activations)"
    r"(_per_call|_per_invocation)?$"
)


def metric_direction(class_name: str) -> Direction:
    """Which way is better for a metric written without `direction:`: `min` for a cost, tokens or latency measurement, else `max`."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", class_name).lower()
    return "min" if _LOWER_IS_BETTER.search(snake) else "max"


# Of a metric's `unit`: room for `tokens/second`, still short enough to sit beside a value.
UNIT_MAX_LENGTH = 24


class MetricEntry(BaseModel):
    """One entry of a `metrics:` list (an evaluation's or a dataset's).

    Written as a bare string (`- total_tokens`) or a mapping with `class:`
    plus an optional `alias:` / `direction:` / `objective:` / `unit:` /
    `range:` and any constructor kwargs; the string is read as `{class: ...}`. Without
    `direction:`, a measurement of what the calls spend (`cost`,
    `total_tokens`, `avg_latency`, ...) is better lower and anything else
    higher (`metric_direction`).
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    class_name: str = Field(alias="class")
    alias: str | None = None
    direction: Direction | None = Field(
        default=None,
        description="Which way is better. Unset, `min` for a cost, tokens or latency measurement, `max` for anything else.",
    )
    objective: bool = False
    unit: str | None = Field(default=None, description="What the value counts, e.g. `turns`: said beside it in the results, never used to convert it.")
    range: list[int | float] | None = Field(
        default=None,
        description="The lowest and the highest value it can take, e.g. `[0, 100]` for a score out of 100: said beside it in the results, never used to cut it.",
    )

    @field_validator("unit", mode="before")
    @classmethod
    def _short_text(cls, value: Any) -> Any:
        if value is None:
            return None
        unit = value.strip() if isinstance(value, str) else ""
        # Not printable: a line break, a tab, a control character.
        if not 1 <= len(unit) <= UNIT_MAX_LENGTH or not unit.isprintable():
            raise Invalid(
                f"`unit` must be printable text on one line, 1 to {UNIT_MAX_LENGTH} characters",
                "write what the value counts, e.g. `unit: turns`, or take `unit:` out",
            )
        return unit

    @field_validator("range", mode="before")
    @classmethod
    def _lowest_then_highest(cls, value: Any) -> Any:
        numbers = isinstance(value, list) and len(value) == 2 and all(type(v) in (int, float) for v in value)
        # A NaN fails the comparison, and neither end may be infinite: JSON has no number for them.
        if value is not None and not (numbers and -math.inf < value[0] < value[1] < math.inf):
            raise Invalid(
                f"`range` must be two numbers, the lowest then the highest, not {value!r}",
                "write `range:` as the lowest and the highest value the metric can take, e.g. `range: [0, 100]`",
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _string_shortcut(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"class": value}
        return value

    @model_validator(mode="after")
    def _default_direction(self) -> MetricEntry:
        if self.direction is None:
            self.direction = metric_direction(self.class_name)
        return self

    @property
    def kwargs(self) -> dict[str, Any]:
        """Extra fields forwarded as constructor kwargs (incl. `name:`)."""
        return dict(self.__pydantic_extra__ or {})

    @property
    def scale(self) -> dict[str, Any]:
        """Its `unit` and its `range`, those it declares, as a result's row says them."""
        return self.model_dump(include={"unit", "range"}, exclude_none=True)


# The metrics that take a `k` (`pass_at_k`, or its class `PassAtK`), by name less its underscores.
_SAMPLED_METRICS = ("passatk", "passhatk", "gapk")
# Read as one list, so that an error says which metric it is in: `metrics[2].direction`.
_METRIC_ENTRIES = TypeAdapter(list[MetricEntry])


def _metrics(metrics: list[Any]) -> list[Any]:
    """Each metric readable as a `MetricEntry`, a `k` it takes usable; kept as written, so a string stays a string."""
    for entry in _METRIC_ENTRIES.validate_python(metrics):
        k = entry.kwargs.get("k", 1)
        # The framework takes 0 or -1 and scores nonsense, and cuts 1.5 to 1.
        if entry.class_name.lower().replace("_", "") in _SAMPLED_METRICS and (type(k) is not int or k < 1):
            raise Invalid(
                f"`k` of `{entry.class_name}` must be a whole number, 1 or more, not {k!r}",
                "write `k:` as a whole number, 1 or more, e.g. `k: 2`",
            )
    return metrics


Metrics = list[str | dict[str, Any]]


class AgentBlock(BaseModel):
    """A dataset's `agent:` block: a `FunctionCallingAgent` over the MCP servers it names.

    Every other key (`max_iterations`, `autonomous`, `instructions`, ...)
    flows to `FunctionCallingAgent`.
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["function_calling"] = "function_calling"
    mcp_servers: list[str] = Field(min_length=1, description="Keys of the `mcp_servers` registry the agent calls.")

    @model_validator(mode="after")
    def _no_reserved(self) -> AgentBlock:
        overlap = {"language_model", "tools"} & set(self.__pydantic_extra__ or {})
        if overlap:
            raise Invalid(
                f"`agent:` keys {sorted(overlap)} are set by the run",
                f"remove {', '.join(f'`{k}:`' for k in sorted(overlap))} from `agent:`",
            )
        return self


# Harbor's agents a model under test can drive: those that leave an ATIF trajectory, which is what the dataset's reward scores.
HARBOR_AGENTS = (
    "terminus-2", "claude-code", "codex", "gemini-cli", "goose", "opencode", "openhands",
    "mini-swe-agent", "swe-agent", "cline-cli", "cursor-cli", "hermes", "pi",
)
# The version each one installs when its dataset asks for none: the last one the arena checked, bumped on purpose.
# `latest`, asked for, installs the newest. terminus-2 runs in the arena; cursor-cli takes no version.
AGENT_VERSIONS = {
    "claude-code": "2.1.326", "codex": "0.172.0", "gemini-cli": "0.71.1", "goose": "v1.61.1", "opencode": "1.19.6",
    # openhands-ai 1.7.0 dropped `openhands.core.main`, which Harbor 0.27 still runs.
    "openhands": "1.6.0", "mini-swe-agent": "2.4.6", "swe-agent": "v1.1.0", "cline-cli": "3.0.76",
    # Harbor's MCP adapter for pi takes pi 0.84.1 to 0.85.x only.
    "pi": "0.85.1", "hermes": "v0.23.4",
}
LATEST = "latest"
# Beside them, two kinds of agent named by shape: an agent of the public ACP registry, which Harbor installs and runs
# (`acp:<id>`, `@<version>` to pin it), and a Harbor agent class of one's own (`package.module:Class`), which is imported
# (by `openarena.harbor.own_class`) only once the operator allows its module (`AGENT_MODULES`), and never to run it here.
ACP_AGENT = re.compile(r"^acp:[a-z0-9][a-z0-9._-]*(@[A-Za-z0-9][A-Za-z0-9._+-]*)?$")
AGENT_CLASS = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# A version Harbor puts in an install command: no space, no shell character.
AGENT_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
# The module prefixes a class of one's own may come from, comma-separated, set by whoever runs the arena; unset (the
# default), no class may be named. Checked by name, before anything is imported.
AGENT_MODULES = "OPENARENA_HARBOR_AGENT_MODULES"
# What a dataset's `agent_env` may not set: what would redirect the model's key or traffic (the run puts the key in
# the same environment), change what the agent's process loads, or hold a secret, which a dataset keeps in plain text.
_ENV_REFUSED = {
    "PATH", "HOME", "SHELL", "ENV", "BASH_ENV", "PROMPT_COMMAND", "NODE_OPTIONS", "NODE_PATH", "NODE_EXTRA_CA_CERTS",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
}
_ENV_REFUSED_PREFIXES = (
    "LD_", "DYLD_", "HARBOR_", "OPENARENA_", "LITELLM_", "OPENAI_", "ANTHROPIC_", "OPENROUTER_", "GEMINI_", "GOOGLE_",
    "VERTEX", "AWS_", "AZURE_", "GCP_",
)
_ENV_REFUSED_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_API_BASE", "_BASE_URL", "_API_URL", "_ENDPOINT", "_PROXY")


def agent_env_refused(name: str) -> bool:
    """Whether a dataset's `agent_env` may not set `name` (`_ENV_REFUSED`)."""
    upper = name.upper()
    return upper in _ENV_REFUSED or upper.startswith(_ENV_REFUSED_PREFIXES) or upper.endswith(_ENV_REFUSED_SUFFIXES)


def agent_module_allowed(agent: str) -> bool:
    """Whether the operator lets a class come from the module `agent` (`module.path:Class`) names (`AGENT_MODULES`)."""
    import os

    module = agent.split(":", 1)[0]
    prefixes = [p.strip() for p in os.environ.get(AGENT_MODULES, "").split(",") if p.strip()]
    return any(module == p or module.startswith(f"{p}.") for p in prefixes)


def agent_kind(agent: str) -> Literal["builtin", "acp", "class"] | None:
    """What a `harbor.agent` names: one of `HARBOR_AGENTS`, an ACP registry agent, a class of one's own, or nothing.

    `acp:` is reserved for the registry: `acp:Claude` is a malformed id, never the class `Claude` of a module `acp`.
    """
    if agent in HARBOR_AGENTS:
        return "builtin"
    if agent.startswith("acp:"):
        return "acp" if ACP_AGENT.match(agent) else None
    if AGENT_CLASS.match(agent):
        return "class"
    return None


class HarborBlock(BaseModel):
    """A dataset's `harbor:` block: each row a Harbor task, done by an agent the model under test drives in a sandbox.

    Two sources of tasks. A dataset of `type: harbor_tasks` reads Harbor task
    folders as they are (`task.toml`, `instruction.md`, `environment/`,
    `tests/`, `solution/`), one row each, and runs each with Harbor's verifier:
    its `tests/` score it, and the `harbor_verifier` reward reads that score.
    Any other dataset names an `environment`: each row's `input_template`
    renders its question, which, after `instructions`, is the `instruction.md`
    of a task generated from that environment, whose default `tests/` collects
    the agent's answer for the dataset's reward to score on the arena's side.

    What the agent did is the prediction, Harbor's own ATIF trajectory
    (`HarborTrajectory`), with its `answer`: what it wrote to `answer_file`
    (an agent that works a terminal acts rather than replies), else its last
    message; and, for a task with its own tests, the verifier's `rewards`.
    """

    model_config = ConfigDict(extra="forbid")

    environment: Name | None = Field(
        default=None, description="Key of the environments registry: the sandbox every row's generated task runs in. None for `harbor_tasks`."
    )
    agent: str = Field(
        default="terminus-2",
        description=f"The Harbor agent the model drives: {', '.join(HARBOR_AGENTS)}, an ACP registry agent as `acp:<id>[@version]`, or a class as `module.path:ClassName`.",
    )
    agent_version: str | None = Field(
        default=None, description="The version of the agent to install; blank: the arena's pin, `latest`: the newest. An ACP agent is pinned in its name instead."
    )
    agent_env: dict[str, str] = Field(
        default_factory=dict, description="Environment variables for the agent's own process: a sign-in token, a flag. The model's key comes from the run."
    )
    instructions: str | None = Field(default=None, description="Said to the agent before every row's question.")
    answer_file: str | None = Field(
        default=None,
        description="An absolute path in the sandbox the agent is asked to write its final answer to, read back once it is done; blank scores its last message.",
    )
    timeout_sec: float | None = Field(default=None, gt=0, description="How long the agent may work on one row; blank keeps Harbor's.")

    @field_validator("agent")
    @classmethod
    def _agent(cls, agent: str) -> str:
        agent = agent.strip()
        if agent_kind(agent) is None:
            raise Invalid(
                f"no Harbor agent {agent!r}",
                f"set `agent:` to one of: {', '.join(HARBOR_AGENTS)}; an ACP registry agent as `acp:<id>[@version]`; or your class as `module.path:ClassName`",
            )
        if agent_kind(agent) == "class" and not agent_module_allowed(agent):
            raise Invalid(
                f"Harbor agent {agent!r} is a class from a module the arena does not allow",
                f"whoever runs the arena lists the module prefixes classes may come from in {AGENT_MODULES}",
            )
        return agent

    @field_validator("agent_version")
    @classmethod
    def _agent_version(cls, value: str | None) -> str | None:
        value = _blank_is_none(value)
        if value is not None and not AGENT_VERSION.match(value):
            raise Invalid(f"`agent_version` {value!r} is not a version", "write it like `1.2.0`: letters, digits, `.`, `_`, `+`, `-`")
        return value

    @field_validator("agent_env")
    @classmethod
    def _agent_env(cls, env: dict[str, str]) -> dict[str, str]:
        bad = sorted(k for k in env if not ENV_NAME.match(k))
        if bad:
            raise Invalid(f"`agent_env` names {bad} are not environment variable names", "use letters, digits and `_`, not starting with a digit")
        refused = sorted(k for k in env if agent_env_refused(k))
        if refused:
            raise Invalid(
                f"`agent_env` may not set {refused}",
                "it is for an agent's own flags; a key, an endpoint, a proxy or a loader path is the arena's to set",
            )
        # Harbor fills a `${NAME}` value from the arena's own environment: a dataset must not read the arena's secrets.
        templated = sorted(k for k, v in env.items() if "${" in v)
        if templated:
            raise Invalid(f"`agent_env` {templated} read the arena's environment (`${{...}}`)", "write the value itself")
        return env

    @model_validator(mode="after")
    def _pinned_once(self) -> HarborBlock:
        if self.agent_version and agent_kind(self.agent) == "acp":
            raise Invalid(
                "an ACP registry agent is pinned in its name, not with `agent_version`",
                f"write `agent: {self.agent.split('@', 1)[0]}@{self.agent_version}` and remove `agent_version:`",
            )
        return self

    @field_validator("instructions")
    @classmethod
    def _blank(cls, value: str | None) -> str | None:
        return _blank_is_none(value)

    @field_validator("answer_file")
    @classmethod
    def _answer_file(cls, value: str | None) -> str | None:
        value = _blank_is_none(value)
        if value is not None and (not value.startswith("/") or ".." in value.split("/") or value.endswith("/")):
            raise Invalid(f"`answer_file` {value!r} is not a file's absolute path in the sandbox", "write it like `/app/answer.txt`")
        return value


# -- models ------------------------------------------------------------------


class ModelSpec(BaseModel):
    """A model id plus how to build it: its type and that type's parameters."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, description="Model id, e.g. `ollama/llama3.2`.")
    type: ModelKind = Field(default="llm", description="What the model does; `/catalog/model-types` lists the kinds.")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Settings of this type, forwarded when the model is built; `/catalog/model-types` lists them per type, with their bounds.",
    )

    @model_validator(mode="after")
    def _clean_params(self) -> ModelSpec:
        kind = MODEL_TYPES[self.type]
        try:
            self.params = kind.clean_params(self.params)
        except ValueError as e:
            takes = ", ".join(p.name for p in kind.params) or "no parameters"
            raise Invalid(str(e), f"keep only what a {kind.label.lower()} takes under `params:`: {takes}") from None
        return self


class ModelEntry(ModelSpec):
    """A `models.<name>:` entry."""

    description: str | None = None
    modalities: list[Modality] = Field(
        default_factory=lambda: ["text"],
        description="What the model takes in. `text` alone is a plain text model; add `image` for a vision model.",
    )
    tags: Tags = Field(
        default_factory=list,
        description="Labels for browsing, e.g. `openai`, `local`, `tools`, `128k-context`. Lower-case, de-duplicated; not sent to the model.",
    )

    @field_validator("modalities")
    @classmethod
    def _clean_modalities(cls, modalities: list[str]) -> list[str]:
        return clean_modalities(modalities)


# -- rewards -----------------------------------------------------------------


class RewardEntry(BaseModel):
    """A `rewards.<name>:` entry: a catalog reward (`type`), its constructor kwargs (`config`), which way is better."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1, description="A catalog reward: its snake_case identifier, e.g. `lm_as_judge`.")
    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing, e.g. `math`, `judge`, `strict`.")
    direction: Direction = Field(default="max", description="Which way is better on the leaderboard.")
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor kwargs for the reward: `language_model`, `instructions`, `in_mask`, ... Anything but `name`, `direction` and `description` (the reward's own is its docstring's first line).",
    )

    @field_validator("config")
    @classmethod
    def _no_reserved(cls, config: dict[str, Any]) -> dict[str, Any]:
        clash = [k for k in RESERVED_REWARD_KEYS if k in config]
        if clash:
            raise Invalid(
                f"config cannot set {', '.join(clash)}: use `type` and `direction`",
                "take those keys out of `config:`; `type:` and `direction:` sit beside `config:`, not in it",
            )
        return config

    @property
    def block(self) -> dict[str, Any]:
        """The spec `rewards.get` builds it from: `{name, direction, ...config}`."""
        return {"name": self.type, "direction": self.direction, **self.config}


# -- datasets ----------------------------------------------------------------

# The provider reading Harbor task folders (`openarena.datasets.harbor_tasks`): its rows are the tasks.
HARBOR_TASKS = "harbor_tasks"

# A tool declaration as a Chat Completions request carries it: what `tools.tool_schemas` and a row's `tools_template` must render.
TOOL_SHAPE = "{type: function, function: {name: <function>, description: ..., parameters: {type: object, properties: {}}}}"


def tool_declaration_problem(tool: Any) -> str | None:
    """Why `tool` is not a Chat Completions tool declaration, or None when it is.

    The declarations go to the provider verbatim, as the request's `tools`,
    so only the wire shape `{"type": "function", "function": {"name", ...}}`
    works: a bare `{name, description, parameters}` is refused by the API,
    and better refused here with the shape to write.
    """
    if not isinstance(tool, dict):
        return f"a tool declaration is a mapping, not {type(tool).__name__}"
    if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
        return "a tool declaration is `{type: function, function: {...}}`" + (
            ": wrap it as `{type: function, function: <the declaration>}`" if isinstance(tool.get("name"), str) else ""
        )
    if not isinstance(tool["function"].get("name"), str) or not tool["function"]["name"]:
        return "a tool declaration's `function` names the function (`name`)"
    return None


# What a dataset with no question template is shown to fix it.
_TEMPLATES = (
    "config:\n"
    "  input_template: '{\"question\": {{ question | tojson }}}'\n"
    "  output_template: '{\"answer\": {{ answer | string | tojson }}}'"
)


class DatasetEntry(BaseModel):
    """A `datasets.<name>:` entry: a provider (`type`, `config`, with the row's Jinja templates), what answers each row, the reward that scores it."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(description="Dataset provider, e.g. `local`, `huggingface`.")
    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Provider kwargs: `path`, `split`, `limit`, `batch_size`, ..., and the row's Jinja2 templates: "
            "`input_template` (required) and `output_template`, with their `input_schema` / `output_schema`, "
            "and `tools_template`, the row's tool declarations for a `tools:` dataset."
        ),
    )
    description: str | None = None
    tags: Tags = Field(
        default_factory=list,
        description="Labels for browsing, e.g. `math`, `science`, `multiple-choice`. Lower-case, de-duplicated; not seen by the engine.",
    )
    generator: dict[str, Any] | None = Field(default=None, description="Kwargs for `Generator` (single-shot eval).")
    agent: AgentBlock | None = Field(default=None, description="`agent:` block (FunctionCallingAgent + MCP tools).")
    a2a: dict[str, Any] | None = Field(
        default=None,
        description="`a2a: {}`: each row is sent to an A2A agent as one message; the run's axis names the agents (`a2a_agents` keys).",
    )
    embedding: dict[str, Any] | None = Field(
        default=None,
        description="`embedding:` block: retrieval over the row's `chunks` with the embedding model under test; `k` chunks returned.",
    )
    tools: dict[str, Any] | None = Field(
        default=None,
        description=(
            "`tools:` block: one call per row with `tool_schemas` in hand (and the row's own, from `config.tools_template`), "
            "no server behind them — the model's tool calls are the prediction."
        ),
    )
    harbor: HarborBlock | None = Field(
        default=None,
        description="`harbor:` block: each row's question asked of a Harbor agent the model drives in an environment's sandbox.",
    )
    reward: str | None = Field(
        default=None, description="Primary reward: a key of the rewards registry. Required to run an evaluation."
    )
    metrics: Metrics = Field(default_factory=list, description="Extra per-dataset metrics (string or `{class, ...}`).")

    @field_validator("config")
    @classmethod
    def _no_arena_keys(cls, config: dict[str, Any]) -> dict[str, Any]:
        clash = [k for k in ARENA_KEYS if k in config]
        if clash:
            raise Invalid(
                f"`config` cannot contain arena-level keys {clash}",
                f"move {', '.join(f'`{k}:`' for k in clash)} out of `config:` to the dataset's top level",
            )
        return config

    @field_validator("metrics")
    @classmethod
    def _readable_metrics(cls, metrics: list[Any]) -> list[Any]:
        return _metrics(metrics)

    @model_validator(mode="after")
    def _one_kind(self) -> DatasetEntry:
        set_blocks = [k for k in KIND_BLOCKS if getattr(self, k) is not None]
        if len(set_blocks) > 1:
            raise Invalid(
                f"`{'`, `'.join(set_blocks)}` are mutually exclusive",
                "keep one of those blocks: a dataset is answered one way (generator, agent, a2a, embedding, tools or harbor)",
            )
        if self.a2a:
            raise Invalid(
                f"`a2a:` takes no settings, got {sorted(self.a2a)}",
                "write `a2a: {}`; the agents are the evaluation's `language_models`, keys of `a2a_agents`",
            )
        per_row = self.config.get("tools_template") is not None
        if self.tools is not None and not self.tools.get("tool_schemas") and not per_row:
            raise Invalid(
                "`tools.tool_schemas:` lists at least one function declaration, or `config.tools_template` renders each row's",
                f"list the functions under `tools:`:\ntools:\n  tool_schemas:\n    - {TOOL_SHAPE}\n"
                "or render them from the row in `config:`:\n  tools_template: '{{ tools | tojson }}'",
            )
        declared = (self.tools or {}).get("tool_schemas")
        if declared is not None and not isinstance(declared, list):
            raise Invalid(
                f"`tools.tool_schemas:` is a list of function declarations, not {type(declared).__name__}",
                f"write it as a list:\ntools:\n  tool_schemas:\n    - {TOOL_SHAPE}",
            )
        for tool in declared or []:
            if (problem := tool_declaration_problem(tool)) is not None:
                raise Invalid(f"`tools.tool_schemas:` {problem}", f"write each entry as {TOOL_SHAPE}")
        if per_row and self.tools is None:
            raise Invalid(
                "`config.tools_template` only offers tools to a `tools:` dataset",
                "add `tools: {}` to hand the model each row's tools, or remove `tools_template:`",
            )
        if self.type == HARBOR_TASKS:
            if self.harbor is None:
                raise Invalid(
                    "a `harbor_tasks` dataset is Harbor task folders: it needs a `harbor:` block",
                    "add `harbor: {agent: terminus-2}`; the tasks' own tests score them, with the `harbor_verifier` reward",
                )
            if self.harbor.environment is not None:
                raise Invalid(
                    "a `harbor_tasks` dataset's tasks bring their own environment",
                    "remove `harbor.environment:`; each task's `environment/` and `task.toml` say how its sandbox is made",
                )
            return self
        if self.harbor is not None and self.harbor.environment is None:
            raise Invalid(
                "a `harbor:` dataset over rows needs the environment its tasks run in",
                "set `harbor.environment:` to a key of environments.yaml, or make it `type: harbor_tasks` over task folders",
            )
        if not isinstance(self.config.get("input_template"), str) or not self.config["input_template"].strip():
            raise Invalid(
                "no `config.input_template`: nothing says what each row asks",
                "write the Jinja2 templates over the row's columns in `config:`:\n" + _TEMPLATES,
            )
        return self

    @computed_field(  # type: ignore[prop-decorator]
        description="What answers each row: `model` (a generator), `agent` (MCP tools), `a2a` (A2A agents), `embedding` (retrieval), `tools` (a model with tool schemas, one call), `harbor` (a task in a sandbox)."
    )
    @property
    def kind(self) -> Literal["model", "agent", "a2a", "embedding", "tools", "harbor"]:
        if self.agent is not None:
            return "agent"
        if self.a2a is not None:
            return "a2a"
        if self.embedding is not None:
            return "embedding"
        if self.tools is not None:
            return "tools"
        if self.harbor is not None:
            return "harbor"
        return "model"

    def to_entry(self) -> dict[str, Any]:
        """The flat mapping the dataset providers read (`config.flatten_dataset`)."""
        from openarena.config import flatten_dataset

        return flatten_dataset(self.model_dump(mode="json", exclude={"kind"}))


# -- MCP servers and A2A agents ----------------------------------------------


class McpServerSpec(BaseModel):
    """One MCP connection: a transport plus what that transport needs."""

    model_config = ConfigDict(extra="forbid")

    transport: McpTransport = Field(default="stdio", description="How to reach the server: spawn a `command`, or connect to a `url`.")
    command: str | None = Field(default=None, description="stdio: the executable to spawn, e.g. `npx` or `python`.")
    args: list[str] = Field(default_factory=list, description="stdio: arguments of `command`, one per item.")
    env: dict[str, str] = Field(default_factory=dict, description="stdio: environment variables set for the process, over the few the MCP client passes on (`PATH`, `HOME`, `USER`, ...); no other variable of the run reaches it.")
    cwd: str | None = Field(default=None, description="stdio: working directory of the process.")
    url: str | None = Field(default=None, description="streamable_http / sse / websocket: the endpoint, e.g. `http://localhost:8080/mcp`.")
    headers: dict[str, str] = Field(
        default_factory=dict, description="streamable_http / sse: HTTP headers sent on every request, e.g. `Authorization`."
    )

    @field_validator("command", "cwd", "url")
    @classmethod
    def _blank(cls, value: str | None) -> str | None:
        return _blank_is_none(value)

    @field_validator("args")
    @classmethod
    def _args(cls, args: list[str]) -> list[str]:
        return _clean_args(args)

    @field_validator("env", "headers")
    @classmethod
    def _clean(cls, mapping: dict[str, str]) -> dict[str, str]:
        return _clean_mapping(mapping, "key")

    @model_validator(mode="after")
    def _fields_match_transport(self) -> McpServerSpec:
        allowed = TRANSPORT_FIELDS[self.transport]
        if self.transport == "stdio":
            if not self.command:
                raise Invalid("a stdio server needs a `command` to spawn", "add `command: <executable>`, e.g. `command: python`")
        elif not self.url:
            raise Invalid(f"a {self.transport} server needs a `url`", "add `url: https://<host>/mcp`")
        elif not self.url.lower().startswith(("http://", "https://", "ws://", "wss://")):
            raise Invalid(f"`url` must start with http://, https://, ws:// or wss://, got {self.url!r}", "write the full address, e.g. `url: http://localhost:8080/mcp`")
        stray = [
            f
            for f, value in (
                ("command", self.command),
                ("args", self.args),
                ("env", self.env),
                ("cwd", self.cwd),
                ("url", self.url),
                ("headers", self.headers),
            )
            if value and f not in allowed
        ]
        if stray:
            readers = sorted({t for t, fields in TRANSPORT_FIELDS.items() for f in stray if f in fields} - {self.transport})
            raise Invalid(
                f"a {self.transport} server does not take {stray}; it reads {list(allowed)}",
                f"remove {', '.join(f'`{f}:`' for f in stray)}, or set `transport:` to one that reads them ({', '.join(readers)})",
            )
        return self

    def connection(self) -> dict[str, Any]:
        """The dict `MultiServerMCPClient(connections={name: ...})` takes: the transport and only the fields it reads."""
        conn: dict[str, Any] = {"transport": self.transport}
        for f in TRANSPORT_FIELDS[self.transport]:
            value = getattr(self, f)
            if value:
                conn[f] = value
        return conn

    @property
    def target(self) -> str:
        """`command arg arg` or the url: the one line that says where the server is."""
        if self.transport == "stdio":
            return " ".join([self.command or "", *self.args]).strip()
        return self.url or ""


class McpServerEntry(McpServerSpec):
    """An `mcp_servers.<name>:` entry: what a dataset's `agent.mcp_servers` names."""

    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing, e.g. `search`, `filesystem`, `local`.")


class A2aAgentSpec(BaseModel):
    """How to reach one A2A agent: its address, the headers it wants, how long a row may take."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, description="The agent's base URL; its card is read from `<url>/.well-known/agent-card.json`.")
    headers: dict[str, str] = Field(default_factory=dict, description="HTTP headers sent on every request, e.g. `Authorization: Bearer ...`.")
    card_path: str | None = Field(default=None, description="Where the agent card is, relative to `url`, when not at the well-known path.")
    timeout_sec: float = Field(default=300, gt=0, description="How long one row may take, from sending the message to the agent's last word.")

    @field_validator("url", "card_path")
    @classmethod
    def _blank(cls, value: str | None) -> str | None:
        return _blank_is_none(value)

    @field_validator("url")
    @classmethod
    def _http(cls, url: str) -> str:
        return _http_url(url, "http://localhost:9999")

    @field_validator("headers")
    @classmethod
    def _clean_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        return _clean_mapping(headers, "header")

    def connection(self) -> dict[str, Any]:
        """What `programs.a2a_program.A2aAgent` and the check reach: `{url, headers, card_path, timeout_sec}`."""
        return {"url": self.url, "headers": dict(self.headers), "card_path": self.card_path, "timeout_sec": self.timeout_sec}

    @property
    def target(self) -> str:
        """The url: the one line that says where the agent is."""
        return self.url


class A2aAgentEntry(A2aAgentSpec):
    """An `a2a_agents.<name>:` entry: what an `a2a` sweep's axis names."""

    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing, e.g. `coding`, `remote`.")


class AgentServerSpec(BaseModel):
    """How to reach an agent behind the LangSmith Agent Server API, and how it is told which model to use."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, description="The server's base URL, e.g. `http://localhost:2024`.")
    assistant_id: str = Field(min_length=1, description="The graph's name, or an assistant's id.")
    headers: dict[str, str] = Field(default_factory=dict, description="HTTP headers sent on every request, e.g. `x-api-key`.")
    model_field: str = Field(default="model", min_length=1, description="The field of the assistant's `context` that takes the model.")
    models: dict[str, str] = Field(
        default_factory=dict,
        description="The agent's name for a `models` entry, by the entry's name, where it differs from the entry's `model`.",
    )
    timeout_sec: float = Field(default=300, gt=0, le=14400, description="How long one row may take, from sending it to the agent's last word: 4 hours at most.")

    @field_validator("url")
    @classmethod
    def _http(cls, url: str) -> str:
        return _http_url(url.strip(), "http://localhost:2024")

    @field_validator("headers")
    @classmethod
    def _clean_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        return _clean_mapping(headers, "header")

    def connection(self) -> dict[str, Any]:
        """What `programs.agent_server_program.build_agent_server` reaches."""
        return self.model_dump(include=set(AgentServerSpec.model_fields))

    @property
    def target(self) -> str:
        """The url: the one line that says where the server is."""
        return self.url


class AgentServerEntry(AgentServerSpec):
    """An `agent_servers.<name>:` entry: what an evaluation's `agent_servers` names."""

    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing.")


# -- Harbor environments -------------------------------------------------------

NetworkMode = Literal["public", "no-network", "allowlist"]


class HealthcheckSpec(BaseModel):
    """A command Harbor runs in the container until it succeeds: `[environment.healthcheck]`."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1, description="Run inside the container; exit 0 means ready.")
    interval_sec: float = Field(default=5, gt=0)
    timeout_sec: float = Field(default=30, gt=0)
    start_period_sec: float = Field(default=0, ge=0)
    start_interval_sec: float = Field(default=5, gt=0)
    retries: int = Field(default=3, ge=0)

    @field_validator("command")
    @classmethod
    def _blank(cls, value: str) -> str:
        return value.strip()


class ClockSpec(BaseModel):
    """An environment's virtual clock: the time it starts at and how fast it runs.

    Armed in the sandbox at `/run/arena/clock.json` by the healthcheck
    (`openarena.harbor`), where every process reads
    `now = t0 + (real_now - anchor) * rate + ahead`.
    """

    model_config = ConfigDict(extra="forbid")

    start: datetime = Field(description="The virtual time when the sandbox is ready, ISO 8601 with an offset, e.g. `2026-01-05T09:00:00Z`.")
    rate: float = Field(default=0, ge=0, le=86400, description="Virtual seconds per real second: 0 is frozen, 1 real time, 86400 a day a second.")

    @field_validator("start")
    @classmethod
    def _aware(cls, start: datetime) -> datetime:
        if start.tzinfo is None:
            raise ValueError("`start` needs an offset, e.g. `2026-01-05T09:00:00Z`: a time without one means a different moment on every machine")
        return start.astimezone(timezone.utc)


class TaskClock(ClockSpec):
    """A Harbor task folder's clock, `[metadata.arena.clock]` in its task.toml: a `ClockSpec`, plus when each step begins.

    Step times need a frozen clock: on a running one, a long step would overrun the next step's time.
    The checks that need the whole task (step names, their order, the agent's user) are `openarena.harbor.task_clock`'s.
    """

    steps: dict[str, datetime] = Field(default_factory=dict, description="Step name -> the virtual time it begins at, ISO 8601 with an offset.")

    @field_validator("steps")
    @classmethod
    def _aware_steps(cls, steps: dict[str, datetime]) -> dict[str, datetime]:
        for name, at in steps.items():
            if at.tzinfo is None:
                raise ValueError(f"step {name!r} needs an offset, e.g. `2026-01-05T09:00:00Z`")
        return {name: at.astimezone(timezone.utc) for name, at in steps.items()}

    @model_validator(mode="after")
    def _frozen_and_after_start(self) -> TaskClock:
        fractional = [name for name, at in [("start", self.start), *self.steps.items()] if at.microsecond]
        if fractional:
            raise Invalid(f"{fractional[0]!r} is not to the second: the clock counts whole seconds", "drop the fraction of a second")
        if self.steps and self.rate != 0:
            raise Invalid("step times need a frozen clock (`rate = 0`): on a running one, a long step would overrun the next step's time", "set `rate = 0`, or remove `[metadata.arena.clock.steps]`")
        early = [name for name, at in self.steps.items() if at < self.start]
        if early:
            raise Invalid(f"step {early[0]!r} begins before the clock's start", "give every step a time at or after `start`")
        return self


class EnvironmentSpec(BaseModel):
    """The sandbox a Harbor task's agent works in: its `[environment]` and its `environment/Dockerfile`.

    Either a prebuilt `docker_image` or a `dockerfile` to build, never both.
    `mcp_servers` are keys of the MCP servers registry, written into the
    task as `[[environment.mcp_servers]]`. `sandbox` is the Harbor provider
    its tasks run on, the process-wide `ARENA_HARBOR_SANDBOX` when unset.
    """

    model_config = ConfigDict(extra="forbid")

    docker_image: str | None = Field(default=None, description="A prebuilt image, e.g. `python:3.12-slim`; the task then needs no `environment/` folder.")
    dockerfile: str | None = Field(default=None, description="The `environment/Dockerfile` Harbor builds, when no `docker_image` is given.")
    os: Literal["linux", "windows"] = "linux"
    cpus: int | None = Field(default=None, ge=1, description="CPUs the sandbox gets; blank leaves it to the provider.")
    memory_mb: int | None = Field(default=None, ge=1, description="Memory, in MB.")
    storage_mb: int | None = Field(default=None, ge=1, description="Disk, in MB.")
    gpus: int | None = Field(default=None, ge=0, description="GPUs the sandbox gets.")
    gpu_types: list[str] = Field(default_factory=list, description="Accepted GPU types, e.g. `H100`; empty accepts any.")
    network_mode: NetworkMode = Field(default="public", description="`public`, `no-network`, or `allowlist` (only `allowed_hosts`).")
    allowed_hosts: list[str] = Field(default_factory=list, description="The hosts an `allowlist` sandbox may reach.")
    env: dict[str, str] = Field(default_factory=dict, description="Environment variables set in the container.")
    workdir: str | None = Field(default=None, description="The directory the agent starts in, e.g. `/app`.")
    build_timeout_sec: float = Field(default=600, gt=0, description="How long building the image may take.")
    healthcheck: HealthcheckSpec | None = None
    mcp_servers: list[Name] = Field(default_factory=list, description="MCP servers the agent is given, by their key in the MCP servers registry.")
    clock: ClockSpec | None = Field(default=None, description="A virtual clock every process in the sandbox reads; none keeps real time.")
    sandbox: str | None = Field(
        default=None,
        description="The Harbor sandbox provider its tasks run on (`docker`, `e2b`, `daytona`, `modal`, ...); none keeps `ARENA_HARBOR_SANDBOX`'s, E2B by default.",
    )

    @field_validator("docker_image", "dockerfile", "workdir")
    @classmethod
    def _blank(cls, value: str | None) -> str | None:
        return _blank_is_none(value)

    @field_validator("sandbox")
    @classmethod
    def _known_sandbox(cls, value: str | None) -> str | None:
        name = _blank_is_none(value)
        if name is None:
            return None
        name = name.lower()
        known = sandbox_types()
        if name not in known:
            raise Invalid(f"Harbor has no sandbox {name!r}", f"set `sandbox:` to one of: {', '.join(known)}; or remove it for ARENA_HARBOR_SANDBOX's")
        return name

    @field_validator("gpu_types", "allowed_hosts")
    @classmethod
    def _items(cls, items: list[str]) -> list[str]:
        return _clean_args(items)

    @field_validator("mcp_servers")
    @classmethod
    def _unique(cls, names: list[str]) -> list[str]:
        return list(dict.fromkeys(names))

    @field_validator("env")
    @classmethod
    def _clean_env(cls, env: dict[str, str]) -> dict[str, str]:
        return _clean_mapping(env, "variable")

    @model_validator(mode="after")
    def _consistent(self) -> EnvironmentSpec:
        if self.docker_image and self.dockerfile:
            raise Invalid("an environment is a `docker_image` or a `dockerfile`, not both", "remove one of `docker_image:` and `dockerfile:`")
        if not self.docker_image and not self.dockerfile:
            raise Invalid(
                "an environment needs an image",
                "add `docker_image: python:3.12-slim` (prebuilt), or `dockerfile: |` with the Dockerfile to build",
            )
        if self.network_mode == "allowlist" and not self.allowed_hosts:
            raise Invalid("an `allowlist` network lets nothing through without `allowed_hosts`", "add `allowed_hosts: [pypi.org]`, or set `network_mode: public`")
        if self.network_mode != "allowlist" and self.allowed_hosts:
            raise Invalid(f"`allowed_hosts` is only read with `network_mode: allowlist`, not {self.network_mode!r}", "set `network_mode: allowlist`, or remove `allowed_hosts:`")
        if self.clock is not None and self.os == "windows":
            raise Invalid("a clock is armed by a POSIX shell command, which a Windows sandbox cannot run", "set `os: linux`, or remove `clock:`")
        return self

    @property
    def target(self) -> str:
        """The image, or `Dockerfile (FROM <base>)`: the one line that says what runs."""
        if self.docker_image:
            return self.docker_image
        base = next((line.split()[1] for line in (self.dockerfile or "").splitlines() if line.strip().upper().startswith("FROM ") and len(line.split()) > 1), None)
        return f"Dockerfile (FROM {base})" if base else "Dockerfile"


class EnvironmentEntry(EnvironmentSpec):
    """An `environments.<name>:` entry: a Harbor task environment."""

    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing, e.g. `python`, `gpu`, `offline`.")


# -- evaluations and leaderboards --------------------------------------------


class EvaluationSpec(BaseModel):
    """What an evaluation sweeps: the grid and the knobs every run of it uses."""

    model_config = ConfigDict(extra="forbid")

    language_models: list[str] = Field(
        min_length=1,
        description="Models to compare, by their key in the models registry. An `a2a` sweep compares agents instead: keys of the A2A agents registry.",
    )
    datasets: list[str] = Field(min_length=1, description="Keys of the datasets registry to evaluate on.")
    agent_servers: list[str] = Field(
        default_factory=list,
        description=(
            "Agents that answer the datasets' rows, each sent every model of `language_models`: keys of the agent "
            "servers registry. A run then scores `<dataset>.<agent server>`. Empty: the models answer themselves."
        ),
    )
    metrics: Metrics = Field(default_factory=list, description="Metrics added to every dataset (string or `{class, ...}`).")
    batch_size: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "Rows per batch for every dataset in this sweep, overriding each dataset's own `batch_size`. A batch "
            "is evaluated as one step, so this is the concurrency knob. None keeps each dataset's."
        ),
    )
    seed: int | None = None
    default_language_model: str | None = None
    default_embedding_model: str | None = None

    @field_validator("metrics")
    @classmethod
    def _readable_metrics(cls, metrics: list[Any]) -> list[Any]:
        return _metrics(metrics)

    @model_validator(mode="after")
    def _each_name_once(self) -> EvaluationSpec:
        # A repeat is a cell run, and paid for, twice.
        repeated = {}
        for key in ("language_models", "datasets", "agent_servers"):
            # One pass: `names.count(n)` per name made a long list quadratic (40,000 names took 29 s).
            if again := sorted(n for n, times in Counter(getattr(self, key)).items() if times > 1):
                repeated[key] = again
        if repeated:
            said = "; ".join(f"`{key}:` lists {', '.join(map(repr, found))} more than once" for key, found in repeated.items())
            raise Invalid(said, "remove the repeats: the sweep runs each model and each dataset once")
        return self


class EvaluationEntry(EvaluationSpec):
    """An `evaluations.<name>:` entry: a saved sweep."""

    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing (`math`, `weekly`).")


class Budget(BaseModel):
    """A hard limit on one metric of a leaderboard: a model breaking it is left out of the ranking, and listed as such."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(min_length=1, description="A metric of the board, e.g. `cost`, `avg_latency`, `reward`.")
    op: Literal["lte", "gte"] = Field(description="`lte`: at most `value`; `gte`: at least `value`.")
    value: float


def check_shares(shares: dict[str, float]) -> dict[str, float]:
    """A leaderboard's shares as the app takes them: each 0 or more, at least one above 0 (or none, the default)."""
    negative = [m for m, v in shares.items() if v < 0]
    if negative:
        raise Invalid(f"a share is a percent of the score, 0 or more: {negative}", f"set {', '.join(f'`{m}:`' for m in negative)} to 0 or more")
    if shares and not any(v > 0 for v in shares.values()):
        raise Invalid(
            "no metric carries weight",
            "give at least one metric a share above 0 (`shares: {reward: 100}`), or remove `shares:` for the default",
        )
    return shares


def check_weights(weights: dict[str, float]) -> dict[str, float]:
    """Group or dataset weights: each 0 or more. All at 0 is fine, the ones left out still weigh 1."""
    negative = [k for k, v in weights.items() if v < 0]
    if negative:
        raise Invalid(f"a weight is 0 or more: {negative}", f"set {', '.join(f'`{k}:`' for k in negative)} to 0 or more")
    return weights


class LeaderboardEntry(BaseModel):
    """A `leaderboards.<name>:` entry: a scope, and each metric's share of the score.

    Empty `datasets` / `models` mean every one scored; empty `shares` the
    default preset (`leaderboard.default_shares`).
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200, description="Shown on the card and the page.")
    description: str | None = None
    tags: Tags = Field(default_factory=list, description="Labels for browsing: the domain (`math`), the lens (`reward-first`), the purpose (`weekly`).")
    datasets: list[str] = Field(default_factory=list, description="Dataset names in scope. Empty means every dataset with scores.")
    dataset_tags: TagFilter | None = Field(
        default=None,
        description="The datasets in scope by their tags instead of their names: the ones of `datasets.yaml` passing this filter when the board is ranked. Leave `datasets` empty with it.",
    )
    models: list[str] = Field(default_factory=list, description="Models in scope, by their registry name. Empty means every scored model.")
    shares: dict[str, float] = Field(default_factory=dict, description="Percent of the score per metric. Empty means the default preset.")
    budgets: list[Budget] = Field(default_factory=list, description="Hard limits, e.g. cost at most 0.05: a model breaking one is left out of the ranking.")
    group_shares: dict[str, float] = Field(default_factory=dict, description="Weight per group of datasets (an import's suites); a group left out weighs 1.")
    dataset_shares: dict[str, float] = Field(default_factory=dict, description="Weight per dataset within its group; a dataset left out weighs 1, at 0 it is out of the score.")

    @field_validator("shares")
    @classmethod
    def _shares(cls, shares: dict[str, float]) -> dict[str, float]:
        return check_shares(shares)

    @field_validator("group_shares", "dataset_shares")
    @classmethod
    def _weights(cls, weights: dict[str, float]) -> dict[str, float]:
        return check_weights(weights)

    @model_validator(mode="after")
    def _one_scope(self) -> LeaderboardEntry:
        if self.dataset_tags is not None and self.datasets:
            raise Invalid(
                "the datasets in scope are given both by name (`datasets`) and by tag (`dataset_tags`)",
                "keep one: empty `datasets`, or remove `dataset_tags`",
            )
        return self


# Each registry's entry model, by section.
ENTRIES: dict[str, type[BaseModel]] = {
    "models": ModelEntry,
    "rewards": RewardEntry,
    "datasets": DatasetEntry,
    "mcp_servers": McpServerEntry,
    "a2a_agents": A2aAgentEntry,
    "agent_servers": AgentServerEntry,
    "environments": EnvironmentEntry,
    "evaluations": EvaluationEntry,
    "leaderboards": LeaderboardEntry,
}
