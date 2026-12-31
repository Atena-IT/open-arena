# License Apache 2.0: (c) 2026 Atena-Reply

"""Harbor program: each row a Harbor task, done by an agent the model under test drives in a sandbox.

Used for a dataset that declares a `harbor:` block, which takes its tasks
from one of two places:

- **Task folders** (`type: harbor_tasks`): each row is a Harbor task as
  Harbor defines it, `task.toml`, `instruction.md`, `environment/`, `tests/`,
  `solution/`, run as it is with Harbor's verifier on. The task's `tests/`
  score it; what they wrote (`reward.txt` / `reward.json`) comes back as the
  prediction's `rewards`, which the `harbor_verifier` reward reads.
- **Rows over an environment**: each row's question (its `input_template`,
  `{"question": ...}`), after the block's `instructions`, becomes the
  `instruction.md` of a task generated from the environment the block names
  (`openarena.harbor`, the environment's folder copied beside the run's
  config). Its `tests/` are the arena's default (`DEFAULT_TEST_SH`): the
  verifier collects the agent's answer into `/logs/verifier/` and the
  dataset's reward, serialized beside it (`tests/rewards.yaml`), scores
  it on the arena's side, Mirage sandbox and all, with no second sandbox.

Harbor runs one trial of each task: it starts the sandbox (the
environment's `sandbox:`, else `ARENA_HARBOR_SANDBOX`, else E2B) and lets the block's agent work with
the model the sweep's axis names. The prediction is Harbor's own ATIF
trajectory, as a framework data model (`HarborTrajectory`), with the
`answer` (what the agent wrote to `answer_file`, else its last message) and
the verifier's `rewards`. The arena's rewards read `answer` unless a reward
names masks of its own. Success is read from the trajectory, not from how the
agent exited (pi exits 0 after a model error): a run whose last model call
failed and that left no answer predicts nothing, and neither does a trial
that failed before any model call went through (an id the provider does not
know, a key, an outage), a task folder's included. That is read off the
shapes Terminus 2 and pi leave; an agent that writes the provider's error as
its answer is scored on it.

The model entry's params go to the agent where its options take them
(`agent_kwargs`): `temperature`, `reasoning_effort`, and, for an agent that
passes litellm call kwargs, `max_tokens`. A row whose trial left no
trajectory (the sandbox would not start, the agent crashed before its first
step) is logged with what Harbor said and predicts nothing, which scores 0:
one flaky sandbox does not cost the cell. A cell none of whose rows got an
answer fails, though (`NoAnswerGuard`), with the error of the first row to fail: that is
the sandbox, the image, a key or the provider failing, not the model, and a 0
would rank it as if it were.

Each row's trial keeps its logs under the run's state, `harbor/trials/<trial>/`,
and a line in `harbor/trials.jsonl` (`TRIALS_LOG`) says which dataset, model
and question it was, what came of it and why, and which version of the
agent ran (`agent_version`): what the app's trial viewer reads. The task folder is removed once its trial is done.

The line's tokens and cost are the agent's own count, or, for the agents `openarena.harbor_recorder` covers, what their
model calls used, read on the way to the provider; `usage_source` says which.

What a trial's sandbox cost is on its line too (`sandbox`, `trial_sandbox`): the seconds it lived times
its size at its provider's rate (`openarena.lookups.sandbox_prices`), with each of those, so it can be
recomputed, or `unpriced` with why when the rates cannot tell. A cell's sandboxes are its `sandbox_cost`
metric (`SandboxCost`), beside the models' `cost`; an unpriced one adds nothing to it.

A task's own rewards (`score_answer`) call their own models: what those counted is on the trial's line (`reward_usage`)
and in the cell's `reward_cost` and `reward_embedding_cost` (`_book_rewards`), never in its `cost`.

A resumed cell never pays twice for a trial (ABC-258). Each trial writes a `started` line as it begins, and
before a cell's first trial `HarborTask` reads what earlier attempts of the cell left in `trials.jsonl`:

- an answered trial is kept: the row it answered gets its answer back from the trial's folder, and runs no
  trial (`_reuse`);
- an answered trial whose task's tests changed since (`UNSCORED`) is first scored by them, from what its agent did and
  left, and no agent runs (`_rescore`, ABC-433);
- a trial cut short (a cancelled sweep, whose trial Harbor stopped and recorded, or a `started` line with no
  end, the backend killed under it) is recorded as failed with what it spent, read from Harbor's
  `result.json`, else from the calls an agent in the arena's process wrote down (`CALLS`), else from its
  trajectory (`cut_usage`), and its row runs again. A killed trial's sandbox is priced up to the last write
  in its folder (`killed_result`);
- every trial has its spend, model calls and their time added to this attempt's counters (`_book_line`): the cell's
  `cost`, `reward_cost`, `sandbox_cost` and latency count what earlier attempts did as well, since a resumed cell's
  metrics replace theirs.

A row is known on its line by `row` (`row_key`): its task, or a hash of its whole question. `run_sweep(no_cache=True)`
sets `trials.jsonl` aside, so starting over replays nothing.

Trials run in a sliding window (ABC-266): the sweep hands a Harbor cell all its rows at once, and each trial holds
one of the run's `slots` (`openarena.harbor.Slots`) and one of its sandbox provider's (`sandbox_slot`), so a new trial
starts as soon as one ends. A row whose trial the provider rate-limited halves the run's slots and runs once more, at
the back of the queue (`rate_limited`). `on_trial` hears each row's outcome as it ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import synalinks
import yaml
from harbor.models.trajectories.trajectory import Trajectory
from pydantic import Field
from synalinks.src.backend import JsonDataModel, SymbolicDataModel
from synalinks.src.metrics.metrics_utils import embedding_models, language_models
from synalinks.src.modules.module import Module

from openarena import masking
from openarena.config.entries import AGENT_VERSIONS, LATEST, EnvironmentSpec, sandbox_types
from openarena.harbor import (
    LOCAL_SANDBOX,
    Slots,
    Stopped,
    arm_task,
    environment_config,
    environment_toml,
    final_answer,
    find_trajectory,
    local_limits,
    option_fields,
    sandbox_not_installed,
    sandbox_options,
    sandbox_slot,
    trajectory_messages,
)
from openarena.harbor_recorder import with_calls
from openarena.programs.utils import safe_name

class HarborTrajectory(Trajectory, synalinks.DataModel):
    """What an agent did in a Harbor trial: Harbor's ATIF trajectory, as a framework data model.

    Harbor's own `Trajectory` (its `agent`, `steps`, `final_metrics`, ...),
    plus what the arena reads off the trial: the `answer`, and the scores the
    task's verifier gave.
    """

    answer: str = Field(default="", description="What the agent wrote to the answer file, else its last message")
    rewards: dict[str, float] | None = Field(
        default=None, description="What the task's verifier wrote (reward.txt as `reward`, or reward.json's keys); none when no verifier scored"
    )


OUTPUT_SCHEMA = HarborTrajectory.get_schema()
DEFAULT_SANDBOX = "e2b"
# One line per row's trial, beside the trials' folders.
TRIALS_LOG = "trials.jsonl"
# How much of Harbor's error a row's log line quotes; the trial's own logs keep all of it.
MAX_REASON = 400
# How much of the end of a failed command's output is kept: the cause is printed last, after banners and progress.
MAX_OUTPUT = 1500
# How much of the question a trial's line keeps.
MAX_QUESTION = 2000
# The arena's "no thinking" is `disable`; Harbor's agents call it `none`, pi `off`.
_NO_THINKING = {"pi": "off"}
# How much of the end of an agent's own log is read for what went wrong: the log of a run with images is hundreds of MB.
LOG_TAIL = 64 * 1024
# Each model call an agent made in the arena's process (Terminus 2), one line a call, in its trial's folder (`CALLS_LOG`).
CALLS = "calls.jsonl"
# The `status` of an answered trial whose task's tests changed since they scored it: they score it again before it is read back.
UNSCORED = "unscored"
# What a trial stopped before its end says on its line.
CUT = "cut short: the sweep stopped while the trial ran (a restart of the backend, or a cancel); its row runs again on resume"
# What the line of a stopped scoring's judge calls says (`_rescore`).
CUT_SCORING = "cut short: the sweep stopped while the task's changed tests scored a finished trial; they score it again on resume, and no agent runs"

log = logging.getLogger("uvicorn.error")



def configured_sandbox(name: str | None = None) -> str:
    """The provider asked for: `name` (an environment's `sandbox:`), else `ARENA_HARBOR_SANDBOX`, else E2B.

    A Harbor environment type: e2b, docker, daytona, modal, ... A name Harbor
    does not know raises `ValueError` with the ones it does: every trial
    would fail on it, and each failed row scores 0, so a typo would pass for
    every model failing every task.
    """
    given = bool(name and name.strip())
    chosen = (name if given else os.environ.get("ARENA_HARBOR_SANDBOX") or DEFAULT_SANDBOX).strip().lower()
    known = sandbox_types()
    if chosen not in known:
        where = "use" if given else "set ARENA_HARBOR_SANDBOX to"
        raise ValueError(f"Harbor has no sandbox {chosen!r}; {where} one of: {', '.join(known)}")
    return chosen


def ready(name: str) -> bool:
    """Whether provider `name` can start a sandbox: Harbor's own pre-flight (its credentials, Docker's daemon) passes."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    try:
        EnvironmentFactory.run_preflight(EnvironmentType(name))
    except (SystemExit, Exception):  # noqa: BLE001 - a provider's pre-flight exits, or raises, when it cannot start
        return False
    return True


def sandbox(name: str | None = None) -> str:
    """Where trials on provider `name` (the configured one when None) run: that provider, or the local Docker when it is not installed or lacks its credentials.

    A cloud provider without its SDK or its key (E2B with no `E2B_API_KEY`)
    is no reason to run nothing: the tasks run on this machine's Docker
    instead, which needs neither. `sandbox_issue` says when neither can start.
    """
    name = configured_sandbox(name)
    if name != LOCAL_SANDBOX and (sandbox_not_installed(name) or not ready(name)):
        return LOCAL_SANDBOX
    return name


def sandbox_note(name: str | None = None) -> str | None:
    """One sentence when tasks on provider `name` do not run there (its SDK or its key is missing), else None."""
    name = configured_sandbox(name)
    if sandbox(name) == name:
        return None
    why = sandbox_not_installed(name) or f"{name} has no credentials set"
    return f"{why}, so tasks run on the local Docker instead"


def sandbox_issue(name: str | None = None) -> str | None:
    """Why no task on provider `name` (the configured one when None) can start, as one sentence, or None.

    An unknown provider or malformed options, or a provider without its SDK
    or credentials and no Docker to fall back to. The options are checked
    whichever provider ends up running: a malformed
    `ARENA_HARBOR_SANDBOX_OPTIONS` is a mistake to fix, not one the Docker
    fallback (which gets none) should hide.
    """
    try:
        name = configured_sandbox(name)
        sandbox_options()
    except ValueError as e:
        return str(e)
    used = sandbox(name)
    if ready(used):
        return None
    if used != name:
        why = sandbox_not_installed(name) or f"{name} has no credentials set"
        return f"{why}, and the local Docker it falls back to is not available to the backend either"
    return f"the {name} sandbox provider cannot start: Harbor's pre-flight check refused it"


def spec_sandbox(spec: dict[str, Any]) -> str | None:
    """The provider a Harbor run's environment names (`sandbox:`), or None: the configured one, as for `harbor_tasks`, which has no environment."""
    return (spec.get("environment_entry") or {}).get("sandbox") or None


def docker_is_snap() -> bool:
    """Whether `docker` is the snap package, which reads neither /tmp nor a hidden folder of the home directory."""
    found = shutil.which("docker")
    return bool(found) and (found.startswith("/snap/") or os.path.realpath(found).startswith("/snap/") or os.path.realpath(found).endswith("/usr/bin/snap"))


_tempdir_set = False


def work_root(default: Path, name: str | None = None) -> Path:
    """Where Harbor's task folders and trials go: `ARENA_HARBOR_WORKDIR`, else `default`, unless a snap Docker (trials on provider `name`) cannot reach it.

    A snap Docker cannot read the run's state (under a hidden `.arena`) nor
    Harbor's temporary files in /tmp, so its tasks, trials and temporary
    files go under a visible `~/arena-harbor/` instead, one folder per
    `default` so runs stay apart.
    """
    if os.environ.get("ARENA_HARBOR_WORKDIR", "").strip():
        root = Path(os.environ["ARENA_HARBOR_WORKDIR"].strip()).expanduser()
    elif sandbox(name) == LOCAL_SANDBOX and docker_is_snap() and any(part.startswith(".") for part in Path(default).resolve().parts):
        root = Path.home() / "arena-harbor"
    else:
        return Path(default)
    tmp = root / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    global _tempdir_set
    if not _tempdir_set:  # once per process: `tempfile.tempdir` is the process's, not one run's
        tempfile.tempdir = str(tmp)  # Harbor writes its compose files with `tempfile`; Docker must read them.
        _tempdir_set = True
    return root / hashlib.sha1(str(Path(default).resolve()).encode()).hexdigest()[:10]


# Where an `answer_file` lands among the trial's artifacts.
ANSWER_ARTIFACT = "answer.txt"


def instruction(row: dict[str, Any], spec: dict[str, Any]) -> str:
    """What the agent is told: the block's `instructions`, the row's question, and where to write its answer when it is asked to."""
    question = str(row.get("question") or "").strip()
    if not question:
        raise ValueError("the row has no question: the agent would be told nothing")
    parts = [str(spec.get("instructions") or "").strip(), question]
    if spec.get("answer_file"):
        parts.append(f"When you are done, write your final answer, and nothing else, to the file {spec['answer_file']}.")
    return "\n\n".join(p for p in parts if p)


# A task folder scored by the arena's reward system: `tests/test.sh` collects the agent's answer into
# `/logs/verifier/answer.txt`, and `tests/rewards.yaml`, written like the workspace's own rewards.yaml
# (`rewards: {<name>: {type, config, direction}}`, models by their models.yaml key), says which rewards of the
# catalog score it, on the arena's side after the trial, against `tests/expected.txt` when the task has one. Each
# reward is one named score of the trial, as reward.json's keys are; the first is also `reward`.
REWARDS_FILE = "rewards.yaml"
EXPECTED = "expected.txt"

# The default `tests/` of a task generated from rows: Harbor's verifier collects the agent's answer, the arena scores it.
# The answer file, when the dataset names one, is copied where the trial's verifier logs are downloaded from; the
# number written is only that something was collected: the score is the dataset's reward, on the arena's side.
DEFAULT_TEST_SH = """#!/bin/sh
# The arena's default test: collect the agent's answer; the arena scores it with tests/rewards.yaml.
mkdir -p /logs/verifier
if [ -n "$ARENA_ANSWER_FILE" ] && [ -f "$ARENA_ANSWER_FILE" ]; then
  cp "$ARENA_ANSWER_FILE" /logs/verifier/answer.txt
  echo '{"answer_collected": 1}' > /logs/verifier/reward.json
else
  echo '{"answer_collected": 0}' > /logs/verifier/reward.json
fi
"""
COLLECTED_ANSWER = "answer.txt"


def task_toml(spec: dict[str, Any], provider: str) -> str:
    """A row's `task.toml`: the environment's section (with `provider`'s defaults, `local_limits`), the agent's timeout, the answer file to collect."""
    environment = EnvironmentSpec.model_validate(
        {k: v for k, v in spec["environment_entry"].items() if k in EnvironmentSpec.model_fields}
    )
    toml = environment_toml(local_limits(environment, provider), spec.get("mcp_servers") or {})
    if spec.get("timeout_sec"):
        toml += f"\n[agent]\ntimeout_sec = {float(spec['timeout_sec'])}\n"
    if spec.get("answer_file"):
        # Collected from the sandbox once the agent is done, into the trial's artifacts.
        toml += f"\n[[artifacts]]\nsource = {json.dumps(spec['answer_file'])}\ndestination = {json.dumps(ANSWER_ARTIFACT)}\n"
    # The default test collects the answer file; the verifier's own env tells it where.
    toml += f"\n[verifier.env]\nARENA_ANSWER_FILE = {json.dumps(spec.get('answer_file') or '')}\n"
    return toml


def write_task(folder: Path, row: dict[str, Any], spec: dict[str, Any], contexts: Path | None) -> Path:
    """The row as a Harbor task folder under `folder`: task.toml, instruction.md and the environment's build context."""
    told = instruction(row, spec)
    folder.mkdir(parents=True, exist_ok=True)
    environment = EnvironmentSpec.model_validate(
        {k: v for k, v in spec["environment_entry"].items() if k in EnvironmentSpec.model_fields}
    )
    (folder / "task.toml").write_text(task_toml(spec, sandbox(spec_sandbox(spec))))
    (folder / "instruction.md").write_text(told + "\n")
    context = folder / "environment"
    source = contexts / spec["environment"] / "environment" if contexts else None
    if source is not None and source.is_dir():
        shutil.copytree(source, context, dirs_exist_ok=True)
    # Harbor wants the folder even for a prebuilt image.
    context.mkdir(exist_ok=True)
    if environment.dockerfile:
        (context / "Dockerfile").write_text(environment.dockerfile.rstrip("\n") + "\n")
    # The arena's default tests: collect the answer; the reward that scores it, serialized beside them.
    tests = folder / "tests"
    tests.mkdir(exist_ok=True)
    (tests / "test.sh").write_text(DEFAULT_TEST_SH)
    (tests / "test.sh").chmod(0o755)
    if spec.get("reward"):
        # Plain data (the config's lists may be wrappers YAML cannot write).
        block = json.loads(json.dumps(spec["reward"], default=list))
        kind = block.pop("name")
        (tests / REWARDS_FILE).write_text(
            "# The dataset's reward, which scores the collected answer on the arena's side (models as resolved for this run).\n"
            + yaml.safe_dump({"rewards": {spec.get("reward_name") or kind: {"type": kind, "config": block}}}, sort_keys=False, allow_unicode=True)
        )
    return folder


def task_reward(task: Path, resolve) -> dict[str, Any] | None:
    """A task folder's arena rewards: `{rewards: {name: spec}, expected}` from `tests/rewards.yaml` (and `tests/expected.txt`), or None.

    The file is written like the workspace's rewards.yaml, each entry read with
    the registry's own model (`RewardEntry`). `resolve(kwargs, where)` turns the
    models an entry names (models.yaml keys) into ids, refusing an unknown one;
    what is not a reward of the catalog is a `ValueError` saying what to fix.
    """
    from openarena.config.entries import RewardEntry
    from openarena.rewards import _REWARD_TYPES

    path = task / "tests" / REWARDS_FILE
    if not path.is_file():
        return None
    where = f"task {task.name!r}: tests/{REWARDS_FILE}"
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{where} is not valid YAML: {e}") from None
    entries = data.get("rewards") if isinstance(data, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{where} lists the rewards under `rewards:`, as the workspace's rewards.yaml does: `rewards: {{judge: {{type: lm_as_judge, config: {{...}}}}}}`")
    rewards = {}
    for name, raw in entries.items():
        try:
            entry = RewardEntry.model_validate(raw)
        except Exception as e:  # noqa: BLE001 - pydantic's ValidationError: the registry's own refusal
            raise ValueError(f"{where}: reward {name!r}: {str(e).splitlines()[-1].strip()}") from None
        if entry.type not in _REWARD_TYPES:
            raise ValueError(f"{where}: reward {name!r}: no reward {entry.type!r} in the catalog (lm_as_judge, exact_match, ...)")
        rewards[str(name)] = {"name": entry.type, **resolve(entry.config, f"tasks.{task.name}.tests.rewards.{name}.config")}
    expected = task / "tests" / EXPECTED
    return {"rewards": rewards, "expected": expected.read_text(errors="replace").strip() if expected.is_file() else None}


# A row of a `harbor` dataset over rows is the question the agent is told (`instruction`), its target the answer the reward
# compares (`reward_spec` reads `answer`): the shapes a dataset that names no schema gets (`datasets.provider_settings`).
QUESTION_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}


async def score_answer(scoring: dict[str, Any], answer: str, spent: dict[str, Any] | None = None) -> dict[str, float]:
    """Each of the task's arena rewards on the agent's `answer`, against `scoring["expected"]` when there is one: `{name: score}`, the first also as `reward`.

    `spent`, when given, gets what the rewards' models were billed (`_judge_usage`), the calls before a failure included.
    """
    from openarena.rewards import get

    y_pred = JsonDataModel(json={"answer": answer}, schema=ANSWER_SCHEMA)
    y_true = JsonDataModel(json={"answer": scoring["expected"]}, schema=ANSWER_SCHEMA) if scoring.get("expected") is not None else None
    rewards, scores = [], {}
    try:
        for name, spec in scoring["rewards"].items():
            rewards.append(get(_own_models(spec)))
            scores[name] = float(await rewards[-1](y_true, y_pred) or 0.0)
    finally:
        if spent is not None:
            spent.update(_judge_usage(rewards))
    return {"reward": next(iter(scores.values())), **scores} if "reward" not in scores else scores


def _own_models(spec: dict[str, Any]) -> dict[str, Any]:
    """`spec` with a copy of the run's default model where it names none: the default is one object for the whole
    process, and only a model of this scoring's own counts its calls alone."""
    from openarena.rewards import REWARD_TYPES

    cls = REWARD_TYPES.get(spec["name"])
    takes = inspect.signature(cls.__init__).parameters if cls else {}
    for key, default in (("language_model", synalinks.default_language_model), ("embedding_model", synalinks.default_embedding_model)):
        if key in takes and not spec.get(key) and not spec.get("decision_model") and (model := default()) is not None:
            # `get_config` leaves the secrets of `default_kwargs` out: put back, or the copy would call with no key.
            spec = {**spec, key: type(model).from_config({**model.get_config(), **model.default_kwargs})}
    return spec


def _judge_usage(rewards: list) -> dict[str, dict[str, Any]]:
    """What the models of `rewards`, one scoring's own, counted: `{"llm": {...}, "embedding": {...}}`, for the trial's line.

    A `cost` of None is unknown: calls billed nothing, on a model with a bill and no price to work one out.
    """
    # What the library's metrics walk to find a compiled reward's models, their fallbacks included.
    judged = SimpleNamespace(_compile_reward=SimpleNamespace(_user_reward=rewards))
    spent: dict[str, dict[str, Any]] = {}
    for kind, models in (("llm", language_models(judged)), ("embedding", embedding_models(judged))):
        for model in models:
            counted = {k.removeprefix("cumulated_"): v for k, v in vars(model).items() if k.startswith("cumulated_") and isinstance(v, (int, float)) and v}
            if counted.get("tokens") and not counted.get("cost"):
                usage = {"input_tokens": counted.get("prompt_tokens", 0), "output_tokens": counted.get("completion_tokens", 0), "cached_tokens": counted.get("cached_tokens")}
                counted["cost"] = _costed(usage, model.model)["cost_usd"]
            for key, value in counted.items():
                total = spent.setdefault(kind, {})
                total[key] = None if value is None or total.get(key, 0) is None else total.get(key, 0) + value
    return spent


def copy_task(source: Path, folder: Path) -> Path:
    """A Harbor task folder copied for one trial, so the trial never writes into the source."""
    if not (source / "task.toml").is_file():
        raise ValueError(f"{source} is not a Harbor task: it has no task.toml")
    shutil.copytree(source, folder, dirs_exist_ok=True)
    # The copy, never the source, gets the clock the task declares.
    arm_task(folder)
    return folder


def reason(error: BaseException) -> str:
    """What stopped a row, as one line: `str(error)`, but a pydantic validation error says which fields it refused
    (`loc: message`), not the values it was handed, which can hold an environment's variables or a header."""
    from pydantic import ValidationError

    if not isinstance(error, ValidationError):
        return str(error)
    refused = "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors(include_url=False, include_input=False, include_context=False)
    )
    return f"{error.title} refused: {refused}"


def failure(result, secrets: Iterable[str] = ()) -> str | None:
    """What Harbor said went wrong in a trial, as one line, or None; `secrets` (`masking.trial_secrets`) masked before it is cut."""
    info = result.exception_info
    if info is None:
        return None
    message = masking.mask(info.exception_message or "", secrets)
    # A failed command quotes its whole command line first; what it printed says why, so the command goes.
    # Harbor 0.27: `Command failed (exit N): <command>` then `stdout: ...` and `stderr: ...`, an empty one `None`. Greedy,
    # so a multi-line command holding a `stdout: ` line stays in the command; a stdout holding one loses its head, not the tail.
    if failed := re.match(r"Command failed \(exit (-?\d+)\): .*\n(?=stdout: .*\nstderr: )", message, flags=re.S):
        rest = message[failed.end() :]
        stdout, _, stderr = rest.removeprefix("stdout: ").partition("\nstderr: ")
        # An agent's JSON event stream (OpenCode's) says what happened in its last events, not in raw JSON.
        if said := stream_said(stdout):
            rest = f"stdout: {said}\nstderr: {stderr}"
        output = " ".join(re.sub(r"(?m)^(stdout|stderr): None$", "", rest).split())
        output = output if len(output) <= MAX_OUTPUT else "…" + output[-(MAX_OUTPUT - 1) :]
        said = f"exit {failed[1]}" + (f": {output}" if output else "")
    else:
        said = re.sub(r"Command: .*?(?=\. Return code|$)", "", message, flags=re.S)
        said = re.sub(r"\s*(Stderr|Stdout): None\.?", "", said)
        said = " ".join(said.split())
        said = said if len(said) <= MAX_REASON else said[: MAX_REASON - 1] + "…"
    return f"{info.exception_type}" + (f": {said}" if said else "")


def stream_said(output: str) -> str | None:
    """What an agent's JSON event stream (OpenCode's `run --format=json`) last said, as one line: its last error event's
    message, else its last event and its last text; None when no line of `output` is an event. Harbor cuts a long output
    to its head and tail, so this reads the events still whole there."""
    from openarena.harbor_agents import json_events

    events = [e for e in json_events(output) if isinstance(e.get("type"), str)]
    if not events:
        return None
    for event in reversed(events):
        if event["type"] == "error":
            error = event.get("error")
            data = error.get("data") if isinstance(error, dict) else None
            named = (data.get("message") if isinstance(data, dict) else None) or (error.get("name") if isinstance(error, dict) else None)
            return f"error event: {named or error}"
    parts = [e["part"] for e in events if isinstance(e.get("part"), dict)]
    reason = events[-1]["part"].get("reason") if isinstance(events[-1].get("part"), dict) else None
    text = next((p["text"] for p in reversed(parts) if p.get("type") == "text" and isinstance(p.get("text"), str)), None)
    return f"last event {events[-1]['type']}" + (f" ({reason})" if isinstance(reason, str) else "") + (f"; last text: {text}" if text else "")


def last_output(logs: Path, secrets: Iterable[str] = ()) -> str | None:
    """What the agent last said went wrong in its own output (`<agent>.txt` in its logs), as one line, or None; `secrets` masked.

    An event's `errorMessage` (pi's JSON events), else the last line that is
    not JSON (what the agent wrote to stderr).
    """
    for path in sorted(logs.glob("*.txt")) if logs.is_dir() else []:
        try:
            with path.open("rb") as f:
                start = max(f.seek(0, os.SEEK_END) - LOG_TAIL, 0)
                f.seek(start)
                lines = f.read().decode(errors="replace").splitlines()[1 if start else 0 :]  # the first may be cut
        except OSError:  # a log that cannot be read says nothing; the row's outcome does not hang on it
            continue
        for line in reversed(lines):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                said = " ".join(line.split())
            else:
                message = event.get("message") if isinstance(event, dict) else None
                said = str(message.get("errorMessage") or "") if isinstance(message, dict) else ""
            said = masking.mask(said, secrets)  # before the cut, which could leave half a key
            if said:
                return said if len(said) <= MAX_REASON else said[: MAX_REASON - 1] + "…"
    return None


def agent_steps(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """The steps of an ATIF trajectory that are the agent's own: what the model said and did."""
    return [s for s in trajectory.get("steps") or [] if s.get("source") == "agent" and not s.get("is_copied_context")]


def stopped_on_error(step: dict[str, Any]) -> bool:
    return (step.get("extra") or {}).get("stop_reason") == "error"


def run_error(trajectory: dict[str, Any], logs: Path, secrets: Iterable[str] = ()) -> str | None:
    """Why the agent's run ended on an error its exit code may hide (pi's exits 0 after one), as one line, or None.

    Read from the trajectory: its last agent step stopped on an error (pi
    records a failed model call as such a step, after its retries).
    """
    steps = agent_steps(trajectory)
    if not steps or not stopped_on_error(steps[-1]):
        return None
    said = last_output(logs, secrets)
    return "the agent's last model call failed" + (f": {said}" if said else "")


def verifier_rewards(result) -> dict[str, float] | None:
    """What the trial's verifier wrote, `{name: score}`, or None when no verifier scored it."""
    verified = getattr(result, "verifier_result", None)
    rewards = getattr(verified, "rewards", None) if verified is not None else None
    return {str(k): float(v) for k, v in rewards.items()} if rewards else None


def prediction(trial_dir: Path, result, answer_file: str | None = None, verified: bool = False, secrets: Iterable[str] = ()) -> dict[str, Any]:
    """What the agent did: its ATIF trajectory from the downloaded logs, as a `HarborTrajectory`; `ValueError` saying why when there is none.

    With an `answer_file`, the answer is what the agent wrote there (the
    verifier's collected copy, else the artifact; empty when it wrote
    nothing); else its last message. `rewards` are the verifier's. A run that
    ended on a model error with no answer did not answer (`ValueError`),
    unless the task is `verified`: its own tests score what the agent did.
    A trial that failed with no model call gone through and no answer did
    not answer either, `verified` or not: every agent step stopped on an
    error, or there is no step, no output token and an error that is not the
    time limit (an unfinished trial is scored, and Harbor's verifier ran).
    """
    try:
        raw = find_trajectory(trial_dir / "agent")
        messages = trajectory_messages(raw)
    except (OSError, ValueError) as e:
        printed = last_output(trial_dir / "agent", secrets)
        said = failure(result, secrets) or (f"the agent's output ends: {printed}" if printed else None)
        raise ValueError("the Harbor trial left no trajectory" + (f": {said}" if said else f" ({e})")) from None
    collected = trial_dir / "verifier" / COLLECTED_ANSWER
    if collected.is_file():
        answer = collected.read_text(errors="replace").strip()
    elif answer_file:
        written = trial_dir / "artifacts" / ANSWER_ARTIFACT
        answer = written.read_text(errors="replace").strip() if written.is_file() else ""
    else:
        answer = final_answer(messages)
    if not answer:
        steps = agent_steps(raw)
        if not steps:
            # Terminus 2 records a step once its reply's commands ran, so no step is no reply only when the agent
            # counted no output token. The time limit is left out: an unfinished trial is scored, by Harbor's verifier too.
            timed_out = getattr(result.exception_info, "exception_type", None) == "AgentTimeoutError"
            why = None if timed_out or _usage(result).get("output_tokens") else failure(result, secrets)
        elif verified and not all(stopped_on_error(s) for s in steps):
            # After a call that went through, a task's own tests score what the agent did, answer or not.
            why = None
        else:
            # A run that ended on an error and left no answer did not answer: the row fails, and says why.
            why = run_error(raw, trial_dir / "agent", secrets)
        if why:
            raise ValueError(why)
    try:
        trajectory = HarborTrajectory.model_validate({**raw, "answer": answer, "rewards": verifier_rewards(result)})
    except Exception as e:  # noqa: BLE001 - pydantic's ValidationError: a trajectory Harbor's own schema refuses
        raise ValueError(f"the agent's trajectory is not a valid ATIF trajectory: {str(e).splitlines()[0]}") from None
    return trajectory.model_dump(mode="json", exclude_none=True)


def agent_kwargs(agent: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """The model entry's `params` as the options Harbor's `agent` takes; what it does not take is logged and left out."""
    from harbor.agents.factory import AgentFactory
    from harbor.models.agent.name import AgentName

    from openarena.config.entries import agent_kind
    from openarena.config.model_types import CAPABILITY_FLAGS
    from openarena.harbor import own_class

    # What the framework is told about the model is not a call option: the agent calls the model itself.
    params = {
        k: _NO_THINKING.get(agent, "none") if k == "reasoning_effort" and v == "disable" else v
        for k, v in (params or {}).items()
        if v is not None and k not in CAPABILITY_FLAGS
    }
    if not params:
        return {}
    if agent_kind(agent) == "class":
        # Imported only once the operator allows its module: what it takes is its `options_model`, as for a built-in agent.
        if (cls := own_class(agent)) is None:
            log.warning("Harbor agent %r is a class of its own; running without the model's %s.", agent, ", ".join(sorted(params)))
            return {}
    else:
        cls = AgentFactory.get_agent_class(AgentName.ACP if agent_kind(agent) == "acp" else AgentName(agent))
    options = cls.options_model
    fields = option_fields(agent, cls)
    kwargs: dict[str, Any] = {}
    for key, value in params.items():
        if key in fields:
            kwargs[key] = value
        elif "llm_call_kwargs" in fields:
            kwargs.setdefault("llm_call_kwargs", {})[key] = value
    # A value the agent refuses (an effort level it does not know) is dropped, not the trial.
    refused = set(params) - set(kwargs) - (set(kwargs.get("llm_call_kwargs") or {}))
    if options is not None and kwargs:
        try:
            options.model_validate(kwargs)
        except Exception as e:  # noqa: BLE001 - pydantic's ValidationError, without importing it
            bad = {str(err["loc"][0]) for err in getattr(e, "errors", lambda: [])() if err.get("loc")}
            refused |= bad
            kwargs = {k: v for k, v in kwargs.items() if k not in bad}
    if refused:
        log.warning("Harbor agent %r does not take the model's %s; running without.", agent, ", ".join(sorted(refused)))
    return kwargs


def version_kwargs(agent: str, version: str) -> dict[str, Any]:
    """The version to install, for an agent Harbor installs: a built-in one, or a class of one's own as written (an ACP
    agent carries its own in its name). One that runs in the arena installs nothing: the version is logged and dropped.
    `latest` is no version: Harbor installs the newest.
    """
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.utils.import_path import import_class

    from openarena.config.entries import agent_kind
    from openarena.harbor import _agent_class

    kind = agent_kind(agent)
    # A class is imported only once the operator allows its module (`agent_class_problem`, at the program's build).
    cls = import_class(agent, label="agent") if kind == "class" else _agent_class(agent) if kind == "builtin" else None
    if cls is not None and not issubclass(cls, BaseInstalledAgent):
        log.warning("Harbor agent %r runs in the arena and installs nothing; running without `agent_version` %r.", agent, version)
        return {}
    if version == LATEST:
        # Hermes installs the engine's pinned commit when given none, Cline its nightly: their newest are Hermes's main
        # branch and Cline's npm `latest` release.
        return {"version": "main"} if agent == "hermes" else {"cline_version": LATEST} if agent == "cline-cli" else {}
    # Harbor's Cline reads its own kwarg; without it, it installs `cline@nightly`.
    return {"cline_version" if agent == "cline-cli" else "version": version}


def agent_class_problem(agent: str) -> str | None:
    """For a class of one's own: why it cannot run, or None. Its module is checked against the operator's list by name
    first, so nothing is imported from a module the arena does not allow; then it is imported and must be a Harbor agent.
    """
    from harbor.agents.base import BaseAgent
    from harbor.utils.import_path import import_class

    from openarena.config.entries import AGENT_MODULES, agent_kind, agent_module_allowed

    if agent_kind(agent) != "class":
        return None
    if not agent_module_allowed(agent):
        return f"Harbor agent {agent!r} is a class from a module the arena does not allow ({AGENT_MODULES})"
    try:
        import_class(agent, base=BaseAgent, label="agent")
    except (ValueError, TypeError) as e:
        return f"Harbor agent {agent!r}: {e}"
    return None


# The engine's own classes for Harbor agents whose 0.27 wrapper fails today's agent or the arena's tasks.
OWN_AGENTS = {
    "hermes": "openarena.harbor_hermes:Hermes",
    "swe-agent": "openarena.harbor_agents:SweAgent",
    "opencode": "openarena.harbor_agents:OpenCode",
}

# OpenHands starts its own action server in the sandbox, beside itself: in 1 GiB with no swap (an E2B VM) the kernel
# kills it before it answers, and the trial fails on "Connection refused". 2 GiB runs it.
OPENHANDS_MEMORY_MB = 2048


def agent_memory_mb(agent: str, task: Path) -> int | None:
    """The memory a trial of `agent` gets instead of what `task` asks for, when the agent needs more; None to keep the task's."""
    from harbor.models.task.config import TaskConfig

    if agent != "openhands":
        return None
    asked = TaskConfig.model_validate_toml((task / "task.toml").read_text()).environment.memory_mb
    return OPENHANDS_MEMORY_MB if (asked or 0) < OPENHANDS_MEMORY_MB else None


async def run_trial(
    task: Path, trials: Path, name: str, agent: str, model: str | None, timeout_sec: float | None = None,
    kwargs: dict[str, Any] | None = None, provider: str | None = None, env: dict[str, str] | None = None,
    run: Slots | None = None, source: Path | None = None,
):
    """One Harbor trial of `task`, named `name` under `trials`, on sandbox `provider` (the configured one when None); its `TrialResult`.
    Part of a `run` that stops while it waits for the provider, it raises `Stopped` instead of starting.

    Its verifier runs the task's `tests/`. With `source`, a finished trial's folder, no agent runs: Harbor copies what that
    trial's agent did and left, and runs the tests on it (its "regrade").
    """
    from harbor.models.trial.config import AgentConfig, SourceTrialConfig, TaskConfig, TrialConfig, VerifierConfig
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial

    from openarena.config.entries import AGENT_MODULES, agent_kind, agent_module_allowed
    from openarena.harbor_mcp import check_servers, task_servers
    from openarena.harbor_recorder import record
    from openarena.harbor_versions import agent_path
    from openarena.list_price import CALLS_LOG  # here: importing it prices the process's calls, as a run does

    # The class itself was checked at the program's build; its module is checked again here, by name, at no cost.
    if agent_kind(agent) == "class" and not agent_module_allowed(agent):
        raise ValueError(f"Harbor agent {agent!r} is a class from a module the arena does not allow ({AGENT_MODULES})")
    provider = sandbox(provider)
    kwargs = dict(kwargs or {})
    if agent == "terminus-2":
        # Recording installs asciinema in the sandbox, which hangs a no-network task; the arena shows the trajectory instead.
        kwargs.setdefault("record_terminal_session", False)
    environment = environment_config(provider)
    environment.override_memory_mb = agent_memory_mb(agent, task)
    if agent_kind(agent) == "acp":
        # The engine's ACP runner (`harbor_agents.Acp`, by `agent_path`) is handed the id, as Harbor's own reads `acp:<id>`.
        kwargs["registry_spec"] = agent.removeprefix("acp:")
    config = TrialConfig(
        task=TaskConfig(path=task),
        trial_name=name,
        trials_dir=trials,
        # Harbor reads `module:Class` as an import path, imported here, in the trial; an ACP registry agent runs as the engine's
        # ACP runner (`harbor_agents.Acp`).
        # A built-in agent Harbor installs runs as the engine's class, which writes down the version it ran
        # (openarena.harbor_versions), over the engine's own class where it has one (`OWN_AGENTS`).
        agent=AgentConfig(name=agent_path(agent), model_name=model, override_timeout_sec=timeout_sec, kwargs=dict(kwargs or {}), env=dict(env or {})),
        environment=environment,
        verifier=VerifierConfig(),
        source_trial=SourceTrialConfig(action="regrade", type="local", path=source) if source else None,
    )
    # An agent that calls the model in this process writes each call's spend into the trial's folder as it goes.
    logged = CALLS_LOG.set(trials / name / CALLS)
    try:
        # Never more trials on a provider than its cap (`sandbox_slot`): on the local Docker one at a time, by default.
        async with sandbox_slot(provider, run):
            trial = await Trial.create(config)
            record(trial, agent, model)
            if servers := task_servers(task):
                # The agent is installed and about to start: a server the sandbox cannot reach fails the cell, named, not the score.
                async def reachable(event):
                    await check_servers(trial.agent_environment, servers)

                trial.add_hook(TrialEvent.AGENT_START, reachable)
            return await trial.run()
    finally:
        CALLS_LOG.reset(logged)


# What a rate-limited trial says: the provider's 429, as litellm, an agent or its stderr put it.
# A word of its own: `RateLimitError`, `rate_limit_exceeded` and `rate-limited` are, `tests/test_rate_limit.py` is not.
RATE_LIMITED = re.compile(
    r"\b429\b|(?<![a-z0-9_])rate[ _-]?limit(?:ed|ing|s|error|_exceeded)?(?![a-z0-9_])|too many requests", re.I
)


def rate_limited(error: str | None) -> bool:
    """Whether a trial failed because the model's provider rate-limited it."""
    return bool(error and RATE_LIMITED.search(error))


# `trials.jsonl` is written by the cells of a run at once, each on its own thread.
_LOG_LOCK = threading.Lock()


def model_calls(trajectory: dict[str, Any]) -> int:
    """The model calls an ATIF trajectory records: each agent step's `llm_call_count`, one when it does not say."""
    return sum(int(step.get("llm_call_count") or 1) for step in agent_steps(trajectory))


def _seconds(timing) -> float:
    start, end = getattr(timing, "started_at", None), getattr(timing, "finished_at", None)
    return max((end - start).total_seconds(), 0.0) if start and end else 0.0


def _book(ledger, result, usage: dict[str, Any], trial_dir: Path | None = None) -> dict[str, Any]:
    """Add a trial's `usage` (`trial_usage`) to the ledger model's inference counters; its `calls` and `agent_seconds`,
    which its line keeps for a later attempt to book.

    Tokens as `usage` has them. Calls are the trajectory's model
    calls, or the recorded ones when there are more, and their time the agent's whole run: a Harbor cell's
    latency is the agent's seconds per model call, the commands it ran in
    between included, which is what a task costs in waiting.
    """
    if ledger is None or result is None:
        return {}
    try:
        calls = model_calls(find_trajectory(trial_dir / "agent")) if trial_dir is not None else 0
    except (OSError, ValueError):
        calls = 0
    calls = max(calls, usage.get("calls") or 0)  # recorded: a second model's included
    elapsed = _seconds(getattr(result, "agent_execution", None)) if calls else 0.0
    _add(
        ledger, prompt_tokens=usage.get("input_tokens") or 0, completion_tokens=usage.get("output_tokens") or 0,
        cached_tokens=usage.get("cached_tokens") or 0, cost=usage.get("cost_usd", 0.0), calls=calls, elapsed_s=elapsed,
    )
    return {"calls": calls, "agent_seconds": round(elapsed, 3)}


def _add(
    ledger, *, prompt_tokens: int, completion_tokens: int, cost: float | None, cached_tokens: int = 0, calls: int = 0, elapsed_s: float = 0.0
) -> None:
    """Add usage to the ledger model's inference counters, which the cell's token, cost and latency metrics sum. A `cost`
    of None is unknown: counted apart (`unpriced`), so that the cell says no cost rather than a part of it."""
    if cost is None:
        ledger.unpriced = getattr(ledger, "unpriced", 0) + 1
    for suffix, value in (
        ("prompt_tokens", prompt_tokens), ("completion_tokens", completion_tokens), ("tokens", prompt_tokens + completion_tokens),
        ("cached_tokens", cached_tokens), ("cost", cost or 0.0), ("calls", calls), ("elapsed_s", elapsed_s),
    ):
        attr = f"inference_cumulated_{suffix}"
        setattr(ledger, attr, getattr(ledger, attr, 0) + value)
    ledger.cumulated_cost = getattr(ledger, "cumulated_cost", 0.0) + (cost or 0.0)  # of every phase: what `program_cost` reads


def _usage(result) -> dict[str, Any]:
    ctx = getattr(result, "agent_result", None)
    if ctx is None:
        return {}
    usage = {
        "input_tokens": ctx.n_input_tokens, "cached_tokens": getattr(ctx, "n_cache_tokens", None),
        "output_tokens": ctx.n_output_tokens, "cost_usd": ctx.cost_usd,
    }
    return {k: v for k, v in usage.items() if v is not None}


def _costed(usage: dict[str, Any], model: str) -> dict[str, Any]:
    """`usage` of an agent that ran, with what it cost on `model`: its own figure above 0, else its tokens at the arena's
    price (`token_cost`), else None, which is unknown. 0 only for a model with no bill."""
    from openarena.harbor_agents import token_cost

    cost = usage.get("cost_usd") or token_cost(model, usage.get("input_tokens"), usage.get("output_tokens"), usage.get("cached_tokens"))
    if cost is None and token_cost(model, 1, 1) == 0:
        cost = 0.0
    return {**usage, "cost_usd": cost}


def trial_usage(result, model: str, trial_dir: Path) -> dict[str, Any]:
    """What a trial's line says it used: what its recorded model calls did (`with_calls`), else what its agent counted
    (`_usage`, `_costed`); empty when its agent never ran."""
    if getattr(result, "agent_result", None) is None:
        return {}
    return with_calls(_costed(_usage(result), model), trial_dir, model)


def trial_result(trial_dir: Path):
    """Harbor's `TrialResult` of a trial, from its `result.json` (written as the trial ends, a cancelled one's too), or None."""
    from harbor.models.trial.result import TrialResult

    try:
        return TrialResult.model_validate_json((trial_dir / "result.json").read_text())
    except (OSError, ValueError):
        return None


def cut_usage(trial_dir: Path, model: str) -> dict[str, Any]:
    """What a trial stopped before its end spent, as `trial_usage` says it: Harbor's `result.json`, else the calls an agent
    in the arena's process wrote down (`logged_usage`: every call, the one whose commands still ran included), else the
    agent's trajectory so far (its `final_metrics`, else its steps' metrics summed); over any of these, its recorded model
    calls (`with_calls`). Empty when its agent never ran; an
    unknown cost when nothing is on disk (the backend was killed while the agent ran in a cloud sandbox, whose logs it
    never downloaded)."""
    result = trial_result(trial_dir)
    usage = (_usage(result) if result is not None else {}) or logged_usage(trial_dir) or _trajectory_usage(trial_dir)
    never_ran = result.agent_result is None if result is not None else not (trial_dir / "config.json").is_file()
    return with_calls({} if never_ran and not usage else _costed(usage, model), trial_dir, model)


def _trajectory_usage(trial_dir: Path) -> dict[str, Any]:
    try:
        raw = find_trajectory(trial_dir / "agent")
    except (OSError, ValueError):
        return {}
    unpriced = False
    final = raw.get("final_metrics") or {}
    if final:
        usage = {
            "input_tokens": final.get("total_prompt_tokens"), "cached_tokens": final.get("total_cached_tokens"),
            "output_tokens": final.get("total_completion_tokens"), "cost_usd": final.get("total_cost_usd"),
        }
    else:
        metrics = [s.get("metrics") or {} for s in agent_steps(raw)]
        usage = {
            key: sum(m[field] for m in metrics if m.get(field) is not None) if any(m.get(field) is not None for m in metrics) else None
            for key, field in (
                ("input_tokens", "prompt_tokens"), ("cached_tokens", "cached_tokens"),
                ("output_tokens", "completion_tokens"), ("cost_usd", "cost_usd"),
            )
        }
        # A step with usage and no price: the others' sum is not the trial's cost.
        unpriced = not all(m.get("cost_usd") for m in metrics if any(m.get(f) for f in ("prompt_tokens", "completion_tokens", "cost_usd")))
    return {k: v for k, v in usage.items() if v is not None and not (unpriced and k == "cost_usd")}


def logged_usage(trial_dir: Path) -> dict[str, Any]:
    """What the model calls the trial's agent made in the arena's process spent, summed from its `CALLS`; empty without."""
    try:
        text = (trial_dir / CALLS).read_text()
    except OSError:
        return {}
    calls = []
    for raw in text.splitlines():
        with contextlib.suppress(ValueError):  # the last line, torn by the kill
            calls.append(json.loads(raw))
    calls = [c for c in calls if isinstance(c, dict)]
    if not calls:
        return {}
    costs = [c.get("cost_usd") for c in calls]
    return {
        "input_tokens": sum(int(c.get("prompt_tokens") or 0) for c in calls),
        "output_tokens": sum(int(c.get("completion_tokens") or 0) for c in calls),
        **({"cost_usd": sum(costs)} if all(costs) else {}),  # a call with no price: the others' sum is not the cost
    }


def killed_result(trial_dir: Path):
    """What `trial_sandbox` reads off a trial killed before Harbor wrote its result.json: the trial's config, begun when
    Harbor wrote it and ended at the last write under the trial's folder; None when the trial never began.

    shortcut: the last write is a lower bound of the end: an agent in a cloud sandbox may write nothing on the host for
    minutes, and E2B keeps a sandbox whose host died until its own timeout; ask the provider if that matters.
    """
    from types import SimpleNamespace

    from harbor.models.trial.config import TrialConfig

    try:
        config = TrialConfig.model_validate_json((trial_dir / "config.json").read_text())
        began = (trial_dir / "config.json").stat().st_mtime
        ended = max(p.stat().st_mtime for p in trial_dir.rglob("*") if p.is_file())
    except (OSError, ValueError):
        return None
    return SimpleNamespace(
        config=config, environment_setup=None,
        started_at=datetime.fromtimestamp(began, timezone.utc), finished_at=datetime.fromtimestamp(ended, timezone.utc),
    )


def row_key(row: dict[str, Any], tasks: bool) -> str:
    """Which row a trial is of, on its line as `row`: its task for a task folder's row, else a hash of its whole question
    (the line keeps only its first `MAX_QUESTION` characters, which two long questions can share)."""
    said = f"task:{row.get('task')}" if tasks else f"question:{row.get('question') or ''}"
    return hashlib.sha256(said.encode()).hexdigest()[:16]


def legacy_row(line: dict[str, Any]) -> str | None:
    """The `row` of a line written before lines kept one: its task, or its question when the line kept it whole (shorter
    than `MAX_QUESTION`); None when a longer question was cut, and two rows could share it."""
    if line.get("task") is not None:
        return row_key(line, True)
    question = line.get("question")
    return row_key(line, False) if isinstance(question, str) and len(question) < MAX_QUESTION else None


def trial_sandbox(result, task: Path) -> dict[str, Any] | None:
    """What the sandbox of a finished trial of `task` cost (`sandbox_spend`, `unpriced` when the rates cannot tell, or the
    sandbox did not start), or None when the trial has no timing.

    It lived from the environment's setup to the trial's end, its stop included, which is what the provider
    bills; the setup also holds a template's first build, a small overcount. Its size (CPUs, memory, disk, GPUs)
    is the run's override (OpenHands' memory floor), else what the task's `task.toml` asks for, else the
    provider's default; its GPU type is the first the task names, as Harbor asks the provider for it.
    """
    from harbor.models.task.config import TaskConfig

    from openarena.lookups.sandbox_prices import sandbox_spend

    environment = getattr(getattr(result, "config", None), "environment", None)
    failed = getattr(result, "exception_info", None)
    setup = getattr(result, "environment_setup", None)
    start, end = getattr(setup, "started_at", None) or getattr(result, "started_at", None), getattr(result, "finished_at", None)
    if environment is None or not (start and end):
        return None
    try:
        asked = TaskConfig.model_validate_toml((task / "task.toml").read_text()).environment
    except (OSError, ValueError):
        asked = None
    cpus = environment.override_cpus or getattr(asked, "cpus", None)
    memory_mb = environment.override_memory_mb or getattr(asked, "memory_mb", None)
    storage_mb = environment.override_storage_mb or getattr(asked, "storage_mb", None)
    gpus = environment.override_gpus or getattr(asked, "gpus", None) or 0
    gpu_type = next(iter(getattr(asked, "gpu_types", None) or []), None)
    provider = str(getattr(environment.type, "value", environment.type))
    sandbox = sandbox_spend(provider, (end - start).total_seconds(), cpus, memory_mb, storage_mb, gpus, gpu_type)
    # Harbor times a start that failed as any other. Unknown rather than 0: a provider can fail after creating the sandbox.
    if sandbox["usd"] and failed is not None and "_start_agent_environment" in failed.exception_traceback:
        return {**sandbox, "usd": None, "unpriced": True, "why": "the sandbox did not start"}
    return sandbox


class CannotRescore(Exception):
    """What a finished trial left is not enough for its task's tests to score it again (Harbor's `RegradeError`), and why."""


def own_folder(line: dict[str, Any]) -> Path:
    """The folder a line's trial ran in, beside the copy its last scoring left (the line's `dir`); that copy when it is gone."""
    own = Path(line["dir"]).with_name(line["trial"])
    return own if own.is_dir() else Path(line["dir"])


def _drop_uncollected(task: Path, source: Path) -> None:
    """Take out of `task`, a trial's copy, the artifacts the trial in `source` tried to collect and could not: its agent never
    wrote them. The first tests ran without them, and so do the new ones, where Harbor would refuse."""
    from harbor.models.task.config import TaskConfig
    from harbor.trial.regrade import RegradeError, read_artifact_manifest

    try:
        last = {(e.service or "main", e.source.rstrip("/")): e.status for e in read_artifact_manifest(source)}
    except RegradeError:
        return  # Harbor refuses it next, and says why
    toml = task / "task.toml"
    config = TaskConfig.model_validate_toml(toml.read_text(encoding="utf-8"))
    kept = [a for a in config.artifacts if last.get(("main", a.rstrip("/")) if isinstance(a, str) else (a.service or "main", a.source.rstrip("/"))) != "failed"]
    if len(kept) < len(config.artifacts):
        config.artifacts = kept
        toml.write_text(config.model_dump_toml(), encoding="utf-8", newline="\n")


class HarborTask(Module):
    """Ask each row of an agent the model drives in a sandbox; what the agent did is the output.

    Args:
        model (str): The litellm id the agent calls.
        spec (dict): `Config.harbor_spec`: the block, the environment's entry, its MCP connections, the dataset's name.
        contexts (str | None): Where the environments' folders were copied for the run.
        work_dir (str): Where task folders, trials and `trials.jsonl` are written.
        params (dict | None): The model entry's params, handed to the agent where it takes them.
        model_name (str | None): The model's registry name, for the trials' log.
    """

    def __init__(self, model, spec, contexts=None, work_dir="harbor", params=None, model_name=None, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.model_name = model_name or model
        self.params = dict(params or {})
        # A class of one's own is checked once, here: its module allowed, then imported, then a Harbor agent.
        if problem := agent_class_problem(spec.get("agent") or "terminus-2"):
            raise ValueError(problem)
        agent = spec.get("agent") or "terminus-2"
        self.agent_kwargs = agent_kwargs(agent, self.params)
        # The version asked for, else the arena's pin; Hermes installs its pin itself, from a commit (harbor_hermes).
        # Read here, at the cell's build, from the engine running it: a run resumed on an engine whose pin moved installs the
        # new pin for the rows left, as it runs that engine's code for them; each trial's line says which version ran.
        if version := spec.get("agent_version") or (AGENT_VERSIONS.get(agent) if agent != "hermes" else None):
            self.agent_kwargs.update(version_kwargs(agent, version))
        # What each trial's line says of the version: the one asked for, and where from.
        asked = spec.get("agent_version")
        self.version_asked = asked or AGENT_VERSIONS.get(agent)
        self.version_origin = (LATEST if asked == LATEST else "harness") if asked else "arena" if self.version_asked else None
        self.spec = dict(spec)
        self.contexts = str(contexts) if contexts else None
        self.work_dir = str(work_dir)
        # The rows tried, by outcome, and what the first unanswered one said: `NoAnswerGuard` reads them.
        self.rows_answered = 0
        self.rows_unanswered = 0
        self.first_failure: str | None = None
        # What the rows' sandboxes cost so far, USD: `SandboxCost` reads it.
        self.sandbox_cost = 0.0
        # The answered trials earlier attempts of this cell left, by row (`row_key`): read once, before the first trial.
        self._kept: dict[str, list[dict[str, Any]]] | None = None
        # The run's trial slots, set by the sweep (`Slots`): each trial holds one; None runs every row at once.
        self.slots = None
        # Told each row's outcome (its answer's json, or None) as the row ends, set by the sweep.
        self.on_trial = None
        # Set by the sweep for a finished cell run only to score its unscored trials: a row with no kept trial keeps its 0.
        self.only_kept = False
        # The agent calls the model itself, not through the framework, so the cell's token and cost metrics would read
        # nothing. This model is never called: each trial's usage is added to its counters (`_book`), which those
        # metrics sum like any program's.
        self.language_model = synalinks.LanguageModel(model=model)
        # The tasks' own rewards call their own models after the agent (`score_answer`): what those were billed is added to
        # the reward counters of these two, which `reward_cost` and `reward_embedding_cost` read (`_book_rewards`).
        self.embedding_model = synalinks.EmbeddingModel(model=model)
        self.built = True

    async def compute_output_spec(self, inputs, training=False):
        return SymbolicDataModel(schema=OUTPUT_SCHEMA, name=self.name)

    def _record(self, line: dict[str, Any]) -> None:
        from openarena.harbor_versions import version_line

        if version := version_line(self.version_asked, self.version_origin, Path(line["dir"]) / "agent"):
            line = {**line, "agent_version": version}
        self._append(line)

    def _append(self, line: dict[str, Any]) -> None:
        path = Path(self.work_dir) / TRIALS_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, path.open("a+b") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")  # a crash cut the last line short: it stays unreadable on its own, not glued to this one
            f.write((json.dumps(line, default=str) + "\n").encode())

    def _cell_lines(self) -> list[dict[str, Any]]:
        """This cell's trials (its dataset, model and agent) as `trials.jsonl` last recorded each, in the order they began."""
        path = Path(self.work_dir) / TRIALS_LOG
        cell = (self.spec.get("dataset"), self.model_name, self.spec.get("agent") or "terminus-2")
        last: dict[str, dict[str, Any]] = {}
        for text in path.read_text().splitlines() if path.is_file() else []:
            try:
                line = json.loads(text)
            except ValueError:
                continue  # a line cut short by a crash
            if isinstance(line, dict) and (line.get("dataset"), line.get("model"), line.get("agent")) == cell:
                last[str(line.get("trial"))] = line
        return list(last.values())

    def _book_rewards(self, spent: dict[str, Any]) -> None:
        """Add what a trial's rewards spent (`score_answer`) to the reward counters; an unknown `cost` is counted apart."""
        for kind, ledger in (("llm", self.language_model), ("embedding", self.embedding_model)):
            for key, value in (spent.get(kind) or {}).items():
                attr, value = ("reward_unpriced", 1) if value is None else (f"reward_cumulated_{key}", value)
                setattr(ledger, attr, getattr(ledger, attr, 0) + value)

    def _take_over(self) -> None:
        """What earlier attempts of this cell left, read before its first trial: no await, so the batch's rows read it once.

        Answered trials are kept for their rows; a trial with no end is recorded as cut, with what it spent; what every
        trial not kept spent is added to this attempt's counters.
        """
        if self._kept is not None:
            return
        self._kept = {}
        for line in self._cell_lines():
            try:
                if line.get("status") == "started":
                    trial_dir = Path(line["dir"])
                    result = trial_result(trial_dir) or killed_result(trial_dir)
                    task = trial_dir.parent.parent / "tasks" / line["trial"]
                    sandbox = trial_sandbox(result, task) if result is not None else None
                    line = {**line, "status": "failed", "error": CUT, "cut": True, **cut_usage(trial_dir, self.model), **({"sandbox": sandbox} if sandbox else {})}
                    self._record(line)
                    shutil.rmtree(task, ignore_errors=True)  # the task folder its row's `finally` never removed
                # A line from before `row` was written (`legacy_row`) whose row cannot be told runs again, its spend counted.
                if line.get("status") in ("answered", UNSCORED) and (row := line.get("row") or legacy_row(line)):
                    self._kept.setdefault(row, []).append(line)
                else:
                    self._book_line(line)
            except Exception as e:  # noqa: BLE001 - one unreadable trial costs its own spend, not the cell's takeover
                log.warning("Harbor trial %s of an earlier attempt could not be read: %s", line.get("trial"), e)

    def _book_line(self, line: dict[str, Any]) -> None:
        """Add what an earlier attempt's trial spent, as its line says, to this attempt's counters: tokens, cost, the model
        calls and their time (a cut trial's are not known), what its task's rewards spent, its sandbox."""
        cost = line.get("cost_usd")
        if not cost and not (cost == 0 and line.get("cost_source")):  # a recorded 0 is what was charged
            from openarena.harbor_agents import token_cost

            # No usage at all: its agent never ran. Else a cost not above 0 is unknown (a line from before this dropped a
            # cost it did not have), unless the model has no bill.
            ran = any(k in line for k in ("input_tokens", "output_tokens", "cost_usd"))
            cost = None if ran and token_cost(self.model, 1, 1) != 0 else 0.0
        _add(
            self.language_model, prompt_tokens=line.get("input_tokens") or 0, completion_tokens=line.get("output_tokens") or 0,
            cached_tokens=line.get("cached_tokens") or 0, cost=cost, calls=line.get("calls") or 0,
            elapsed_s=line.get("agent_seconds") or 0.0,
        )
        self.sandbox_cost += (line.get("sandbox") or {}).get("usd") or 0.0
        self._book_line_rewards(line)

    def _book_line_rewards(self, line: dict[str, Any]) -> None:
        if "reward_usage" in line:
            self._book_rewards(line["reward_usage"])
        elif line.get("rewards"):  # written before lines kept it: what a model reward of its task spent is unknown
            from openarena.rewards import REWARD_TYPES, needs

            rewards = ((self.spec.get("task_rewards") or {}).get(str(line.get("task"))) or {}).get("rewards") or {}
            for spec in rewards.values():
                if kind := {"language_model": "llm", "embedding_model": "embedding"}.get(needs(REWARD_TYPES[spec["name"]])):
                    self._book_rewards({kind: {"cost": None}})

    def _reuse(self, line: dict[str, Any]) -> JsonDataModel | None:
        """The answer an earlier attempt's trial gave, read back from its folder with its spend booked; None when its folder is gone."""
        from types import SimpleNamespace

        self._book_line(line)
        try:
            # What `prediction` reads off Harbor's result: an answered trial raised nothing, and its rewards are its line's.
            done = SimpleNamespace(exception_info=None, agent_result=None, verifier_result=None)
            predicted = prediction(Path(line["dir"]), done, self.spec.get("answer_file"), bool(self.spec.get("tasks")), masking.trial_secrets(self.spec))
        except ValueError as e:
            log.warning("Harbor trial %s of an earlier attempt cannot be read back (%s); its row runs again.", line["trial"], e)
            return None
        if line.get("rewards"):
            predicted["rewards"] = line["rewards"]
        return JsonDataModel(json=predicted, schema=OUTPUT_SCHEMA, name=self.name)

    async def _rescore(self, line: dict[str, Any], row: dict[str, Any]) -> tuple[JsonDataModel | None, str | None]:
        """What an earlier attempt's trial did, scored by its task's tests as they are now, no agent run: its answer, or None
        and why the tests gave no score. `CannotRescore` when what the trial left is not enough for them.

        The trial keeps its name and what it spent; its line says the new folder, answer and rewards. Until that line is
        written the old one stands, so a run stopped here scores it again.
        """
        space = work_root(Path(self.work_dir), spec_sandbox(self.spec))
        secrets = masking.trial_secrets(self.spec)
        before, source = Path(line["dir"]), own_folder(line)
        folder = copy = space / "trials" / f"{line['trial']}__{uuid.uuid4().hex[:8]}"
        # Harbor scores a trial again only under the task name it ran as: this folder's, for a task that names none itself.
        task = space / "tasks" / copy.name / line["trial"]
        scored: dict[str, Any] = {}
        try:
            try:
                find_trajectory(source / "agent")
            except (OSError, ValueError) as e:
                raise CannotRescore(f"its trajectory cannot be read: {e}") from None
            result = trial_result(source)
            if result is not None and result.verifier is None and result.exception_info is not None and not result.exception_info.policy.should_grade:
                folder = source  # Harbor ran no tests on it, for how its agent failed: nor do the new ones
            else:
                copy_task(Path(str(row.get("path") or "")), task)
                _drop_uncollected(task, source)
                result = await run_trial(
                    task, copy.parent, copy.name, line["agent"], self.model, provider=spec_sandbox(self.spec), run=self.slots, source=source.resolve(),
                )
                if getattr(result.exception_info, "exception_type", None) == "RegradeError":
                    raise CannotRescore(failure(result, secrets))
                if result.verifier_result is None:
                    raise ValueError(failure(result, secrets) or "they wrote no reward")
            predicted = prediction(folder, result, self.spec.get("answer_file"), verified=True, secrets=secrets)
            await self._own_rewards(row, predicted, scored, secrets)
        except (CannotRescore, Stopped, asyncio.CancelledError, KeyboardInterrupt):
            shutil.rmtree(copy, ignore_errors=True)
            if scored.get("reward_usage"):  # a line of its own: the trial's next scoring says only what its own judge spends
                cell = {k: line.get(k) for k in ("dataset", "model", "agent", "question", "task", "row", "started_at")}
                self._append({**cell, "trial": copy.name, "dir": str(source), "status": "failed", "cut": True, **scored, "error": CUT_SCORING})
            raise
        except Exception as e:  # noqa: BLE001 - a row its new tests cannot score scores 0; the cell goes on
            said = f"the task's changed tests gave no score: {masking.mask(reason(e), secrets)}"
            log.warning("Harbor trial %s: %s", line["trial"], said)
            if source.name == line["trial"] and copy.is_dir():
                line["dir"] = str(copy)  # what the tests printed; the next scoring reads the trial's own folder
                self._drop_scoring(before, line)
            else:
                shutil.rmtree(copy, ignore_errors=True)
            line.update(status=UNSCORED, error=said)
            self._append(line)
            return None, said
        finally:
            shutil.rmtree(task.parent, ignore_errors=True)
        said = "; ".join(filter(None, [scored.get("error"), failure(result, secrets), run_error(predicted, folder / "agent", secrets)]))
        self._append({
            **{k: v for k, v in line.items() if k not in ("rewards", "error", "reward_usage")}, **scored,
            "status": "answered", "dir": str(folder), "answer": predicted["answer"][:MAX_QUESTION],
            **({"rewards": predicted["rewards"]} if predicted.get("rewards") else {}), **({"error": said} if said else {}),
        })
        self.rows_answered += 1
        self._drop_scoring(before, line)
        return JsonDataModel(json=predicted, schema=OUTPUT_SCHEMA, name=self.name), None

    @staticmethod
    def _drop_scoring(folder: Path, line: dict[str, Any]) -> None:
        """Delete the copy an earlier scoring of the trial left; the trial's own folder stays."""
        if folder.name.startswith(f"{line['trial']}__"):
            shutil.rmtree(folder, ignore_errors=True)

    async def _own_rewards(self, row: dict[str, Any], predicted: dict[str, Any], line: dict[str, Any], secrets: Iterable[str]) -> None:
        """For a task scored by the arena's reward system: its tests collected the answer, its rewards score it here, on `predicted`."""
        scoring = (self.spec.get("task_rewards") or {}).get(str(row.get("task"))) if self.spec.get("tasks") else None
        if scoring is None:
            return
        judged: dict[str, Any] = {}
        try:
            scores = await score_answer(scoring, predicted.get("answer") or "", judged)
        except Exception as e:  # noqa: BLE001 - a reward that cannot score leaves the row at 0, and says why
            scores, line["error"] = {"reward": 0.0}, f"the task's rewards.yaml could not score: {masking.mask(str(e), secrets)}"
        finally:  # on the line whatever happens next, a cut included: a resume books it and calls no judge
            line["reward_usage"] = judged
            self._book_rewards(judged)
        predicted["rewards"] = {**(predicted.get("rewards") or {}), **scores}

    async def call(self, inputs, training=False):
        if inputs is None:
            return None
        row = inputs.get_json()
        self._take_over()
        key = row_key(row, bool(self.spec.get("tasks")))
        if self.only_kept and not self._kept.get(key):
            self._ended(None, "its agent gave no answer when the cell ran")
            return None
        while self._kept.get(key):
            line = self._kept[key].pop(0)
            # An answered trial whose last scoring's copy is gone is scored again too, from the folder of its own.
            unscored = line.get("status") == UNSCORED or (not Path(line["dir"]).is_dir() and own_folder(line).is_dir())
            kept = None if unscored else self._reuse(line)
            if kept is None and not unscored:
                continue
            others = self._kept.pop(key)
            for spare in others:
                if not spare.get("row"):
                    self._book_line(spare)  # the row answered again by a resume before ABC-258: its spend counts, not its answer
            # The other answers of a `repeat`'s identical rows share this key: each is kept for its own row.
            if kept_rows := [x for x in others if x.get("row")]:
                self._kept[key] = kept_rows
            if kept is not None:
                self.rows_answered += 1
                self._report(kept)
                return kept
            # Scored again, a trial is billed what its new scoring's judge calls spend, not what the old one's did.
            self._book_line({**line, "reward_usage": {}})
            try:
                return await self._in_slot(lambda: self._rescore(line, row))
            except CannotRescore as e:
                log.warning("Harbor trial %s cannot be scored again (%s); its row runs again.", line["trial"], e)
                self._book_line_rewards(line)
                self._append({**line, "status": "failed", "error": f"its task's tests changed and it cannot be scored again: {e}"})
        return await self._in_slot(lambda: self._trial(row, key))

    async def _in_slot(self, attempt) -> JsonDataModel | None:
        """The row's outcome from `attempt`, a trial or its new scoring, in one of the run's slots. One the provider
        rate-limited halves the slots and runs once more, at the back of the queue."""
        for retry in (False, True):
            try:
                async with self.slots.hold() if self.slots is not None else contextlib.nullcontext():
                    began = time.monotonic()
                    output, error = await attempt()
                    if output is not None or retry or not rate_limited(error):
                        self._ended(output, error)  # in its slot: a drain the report starts lets no other trial take it first
                        return output
            except Stopped:
                await self.slots.drained()  # the run stopped while the row waited for its sandbox: why, once none runs
                raise
            if self.slots is not None and (limit := self.slots.halve(began)) is not None:
                log.warning("Harbor: %s was rate-limited; the run now runs %d trial(s) at once.", self.model_name, limit)

    def _ended(self, output: JsonDataModel | None, error: str | None) -> None:
        """Count and report the row a trial, or its new scoring, ended with `output`, or with none and why."""
        if output is None:
            self.rows_unanswered += 1
            self.first_failure = self.first_failure or error
        self._report(output)

    def _report(self, output: JsonDataModel | None) -> None:
        if self.on_trial is not None:
            self.on_trial(output.get_json() if output is not None else None)

    async def _trial(self, row: dict[str, Any], key: str) -> tuple[JsonDataModel | None, str | None]:
        """One trial of `row`: its answer, or None and why it gave none."""
        work = Path(self.work_dir)
        # Tasks and trials where the sandbox can reach them; the trials' log stays in the run's state.
        space = work_root(work, spec_sandbox(self.spec))
        # A task folder's row names it: its name says which task in the trial's name too.
        label = row.get("task") if self.spec.get("tasks") else self.spec.get("dataset")
        name = f"{safe_name(label or 'harbor')}__{safe_name(self.model_name)}__{uuid.uuid4().hex[:8]}"
        secrets = masking.trial_secrets(self.spec)  # what an error may quote: masked before it is recorded, logged or traced
        task = space / "tasks" / name
        line: dict[str, Any] = {
            "trial": name,
            "dir": str(space / "trials" / name),
            "dataset": self.spec.get("dataset"),
            "model": self.model_name,
            "agent": self.spec.get("agent") or "terminus-2",
            "question": str(row.get("question") or "")[:MAX_QUESTION],
            **({"task": row.get("task")} if self.spec.get("tasks") else {}),
            "row": key,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        began = time.monotonic()
        result = None
        usage: dict[str, Any] = {}
        spent: dict[str, Any] = {}
        effort: dict[str, Any] = {}
        try:
            if self.spec.get("tasks"):
                copy_task(Path(str(row.get("path") or "")), task)
            else:
                write_task(task, row, self.spec, Path(self.contexts) if self.contexts else None)
            # Said before it runs: a trial the backend is killed under leaves this line alone, and a resume records it as cut.
            self._append({**line, "status": "started"})
            result = await run_trial(
                task, space / "trials", name, line["agent"], self.model, self.spec.get("timeout_sec"), self.agent_kwargs,
                spec_sandbox(self.spec), self.spec.get("agent_env"), run=self.slots,
            )
            usage = await asyncio.to_thread(trial_usage, result, self.model, space / "trials" / name)  # off the loop: a price may be fetched
            if sandbox := trial_sandbox(result, task):
                spent = {"sandbox": sandbox}
                self.sandbox_cost += sandbox["usd"] or 0.0  # an unpriced sandbox is said on its line, not counted
            effort = _book(self.language_model, result, usage, space / "trials" / name)
            predicted = prediction(space / "trials" / name, result, self.spec.get("answer_file"), bool(self.spec.get("tasks")), secrets)
            await self._own_rewards(row, predicted, line, secrets)
        except (asyncio.CancelledError, Stopped):
            # The sweep was stopped (a drain at the backend's shutdown, a cancel): Harbor stopped the sandbox and wrote what
            # the trial spent into its result.json. Recorded as cut, so a resume books it and runs the row again.
            trial_dir = space / "trials" / name
            stopped = trial_result(trial_dir) or killed_result(trial_dir)
            sandbox = trial_sandbox(stopped, task) if stopped is not None else None
            self._record({
                **line, "status": "failed", "error": CUT, "cut": True, "seconds": round(time.monotonic() - began, 1),
                **cut_usage(trial_dir, self.model), **({"sandbox": sandbox} if sandbox else {}),
            })
            raise
        except Exception as e:  # noqa: BLE001 - a row that could not be answered scores 0; the cell goes on
            said = masking.mask(reason(e), secrets)
            log.warning("Harbor task for %s answered nothing: %s", self.model, said)
            self._record({**line, "status": "failed", "error": said, "seconds": round(time.monotonic() - began, 1), **usage, **spent, **effort})
            if result is not None:
                await asyncio.to_thread(self._trace, space / "trials" / name, result, line, error=said or type(e).__name__)
            return None, said or type(e).__name__
        finally:
            shutil.rmtree(task, ignore_errors=True)
        self.rows_answered += 1
        # A trial the agent did not finish (its time ran out) still answered: what it did is scored, and the line says why it stopped.
        said = "; ".join(filter(None, [failure(result, secrets), run_error(predicted, space / "trials" / name / "agent", secrets)]))
        if self.spec.get("answer_file") and not predicted.get("answer"):
            said = "; ".join(filter(None, [said, f"the agent wrote nothing to {self.spec['answer_file']}"]))
        self._record({
            **line, "status": "answered", "answer": predicted["answer"][:MAX_QUESTION], "steps": len(predicted.get("steps") or []),
            **({"rewards": predicted["rewards"]} if predicted.get("rewards") else {}),
            "seconds": round(time.monotonic() - began, 1), **({"error": said} if said else {}), **usage, **spent, **effort,
        })
        # Off the loop (it waits for MLflow's uploads), and awaited: the call's span, and the root's, end after it.
        await asyncio.to_thread(self._trace, space / "trials" / name, result, {**line, "steps": len(predicted.get("steps") or [])}, rewards=predicted.get("rewards"), answer=predicted.get("answer"))
        return JsonDataModel(json=predicted, schema=OUTPUT_SCHEMA, name=self.name), None

    def _trace(self, trial_dir: Path, result, line: dict[str, Any], rewards: dict[str, float] | None = None, **kwargs) -> None:
        """The trial's trajectory as spans under this call's, in MLflow and the trace destinations (`hooks.atif`)."""
        from openarena import masking
        from openarena.hooks import atif

        attributes = {
            "arena.harbor.trial": line["trial"], "arena.harbor.dataset": line.get("dataset") or "",
            **({"arena.harbor.task": line["task"]} if line.get("task") else {}),
            **({"arena.harbor.environment": self.spec["environment"]} if self.spec.get("environment") else {}),
            **{f"arena.reward.{k}": v for k, v in (rewards or {}).items()},
        }
        secrets = masking.trial_secrets(self.spec)
        atif.trace_trial(trial_dir / "agent", result, secrets=secrets, attributes=attributes, **kwargs)
        if (answer := kwargs.get("answer")) is not None:
            # The call's own output is the whole trajectory: its spans show what the row came to, the steps are the trial's spans.
            atif.trace_output({"answer": answer, "rewards": rewards, "trial": line["trial"], "steps": line.get("steps")}, secrets)

    def get_config(self):
        return {
            "model": self.model, "spec": self.spec, "contexts": self.contexts, "work_dir": self.work_dir,
            "params": self.params, "model_name": self.model_name, "name": self.name,
        }


def harbor_tasks(program) -> list[HarborTask]:
    """The Harbor tasks `program` runs."""
    return [m for m in program._flatten_modules() if isinstance(m, HarborTask)]


class NoAnswerGuard(synalinks.callbacks.Callback):
    """Fail a Harbor cell none of whose rows got an answer, with what the first one said.

    Every row failing is the sandbox, the image, a key or the provider, not the
    model under test; scored 0 it would sit on the leaderboard as the model's result.
    Raised at the end of the cell's evaluation, it fails the cell's trial.
    """

    def __init__(self, tasks: list[HarborTask]):
        super().__init__()
        self.tasks = tasks

    def on_test_end(self, logs=None):
        from keras_tuner.errors import FailedTrialError

        answered = sum(t.rows_answered for t in self.tasks)
        unanswered = sum(t.rows_unanswered for t in self.tasks)
        if unanswered and not answered:
            first = next((t.first_failure for t in self.tasks if t.first_failure), None)
            raise FailedTrialError(f"none of the {unanswered} Harbor task(s) got an answer; the first: {first}")


class SandboxCost(synalinks.metrics.ProgramOperationalMetric):
    """USD the program's Harbor sandboxes cost while its rows ran: each trial's seconds times its CPUs and memory at
    its provider's rate (`trial_sandbox`). 0 for a program with no Harbor task, and for one on the local Docker.
    """

    def __init__(self, name="sandbox_cost", description=None):
        super().__init__(name=name, description=description)
        self._tasks: list[HarborTask] = []
        self._baseline = 0.0

    def bind_program(self, program):
        self._tasks = harbor_tasks(program)
        super().bind_program(program)

    def _spent(self) -> float:
        return sum(t.sandbox_cost for t in getattr(self, "_tasks", []))

    def _snapshot(self):
        super()._snapshot()
        self._baseline = self._spent()

    def result(self):
        return float(self._spent() - self._baseline)


class _OnlyWhenPriced:
    """A cost metric with no value once a Harbor trial of its program, or a run on an agent server, has an unknown cost,
    the agent's or a task reward's (`_ledger`, `_unpriced`): the sum of the others would read as the whole. Only the
    ledger of such a program counts one (`_add`): any other keeps its value."""

    _ledger, _unpriced = "language_model", "unpriced"

    def bind_program(self, program):
        self._ledgers = [ledger for m in program._flatten_modules() if (ledger := getattr(m, self._ledger, None)) is not None]
        super().bind_program(program)

    def result(self):
        if any(getattr(ledger, self._unpriced, 0) for ledger in getattr(self, "_ledgers", [])):
            return None
        return super().result()


class Cost(_OnlyWhenPriced, synalinks.metrics.Cost):
    pass


class AvgCostPerCall(_OnlyWhenPriced, synalinks.metrics.AvgCostPerCall):
    def result(self):
        # Money spent and no call counted (a trial with no trajectory): no cost per call, not 0.
        if not (self._delta("calls") or self._delta("failed_calls")) and self._delta("cost"):
            return None
        return super().result()


class ProgramCost(_OnlyWhenPriced, synalinks.metrics.ProgramCost):
    pass


class ProgramAvgCostPerInvocation(_OnlyWhenPriced, synalinks.metrics.ProgramAvgCostPerInvocation):
    pass


class RewardCost(_OnlyWhenPriced, synalinks.metrics.RewardCost):
    _unpriced = "reward_unpriced"


class RewardEmbeddingCost(_OnlyWhenPriced, synalinks.metrics.RewardEmbeddingCost):
    _ledger, _unpriced = "embedding_model", "reward_unpriced"


COST_METRICS = {
    "cost": Cost, "avg_cost_per_call": AvgCostPerCall, "reward_cost": RewardCost, "reward_embedding_cost": RewardEmbeddingCost,
    "program_cost": ProgramCost, "program_avg_cost_per_invocation": ProgramAvgCostPerInvocation,
}


def no_answer_guard(program) -> NoAnswerGuard | None:
    """The guard for `program`'s Harbor tasks, or None when it runs none."""
    tasks = harbor_tasks(program)
    return NoAnswerGuard(tasks) if tasks else None


async def build_harbor(model_id: str, dataset, spec: dict, reward, metrics=None, contexts=None, work_dir="harbor", lm_kwargs=None, model_name=None):
    """Build (and compile) a program that asks each row of a Harbor agent driven by `model_id` with its entry's `lm_kwargs`."""
    from openarena.harbor import mcp_problem

    if problem := mcp_problem(spec.get("agent") or "terminus-2", bool(spec.get("mcp_servers"))):
        raise ValueError(problem)  # a config that skipped `Config`'s check (a saved spec, a caller's own) is refused here too
    sandbox(spec_sandbox(spec))  # an unknown sandbox fails the cell, not each of its rows
    sandbox_options()  # and so do malformed options, whichever provider the rows run on
    inputs = synalinks.Input(
        schema=dataset.input_schema,
        data_model=dataset.input_data_model if dataset.input_schema is None else None,
    )
    module = HarborTask(
        model=model_id, spec=spec, contexts=contexts, work_dir=work_dir, params=lm_kwargs, model_name=model_name,
        name=f"harbor_{safe_name(model_id)}",
    )
    outputs = await module(inputs)
    program = synalinks.Program(inputs=inputs, outputs=outputs, name=f"harbor_{safe_name(model_id)}")
    program.compile(reward=reward, metrics=metrics or None)
    return program
