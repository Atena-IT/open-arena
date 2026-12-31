# License Apache 2.0: (c) 2026 Atena-Reply

"""Run the open-arena evaluation sweep.

The program graphs live in `libraries/openarena/src/openarena/programs/`. Two entry points there:
`build_program()` (Generator-based, used when a dataset declares
`generator:`) and `build_agent()` (FunctionCallingAgent + MCP tools,
used when a dataset declares `agent:`). The two are mutually
exclusive per dataset; this file dispatches between them based on
which block is set in YAML.

This module is the engine-side sweep: `run_sweep()` plus the result
rendering / TSV helpers. The user-facing `arena` CLI now lives in the
`open-arena-cli` package (`open_arena_cli.main`); its default sweep
command imports `run_sweep()` and the rendering helpers from here.

Run a sweep with:

    uv run arena -c config.yaml
    uv run arena -v                # show the progress bar
"""

import asyncio
import contextlib
import contextvars
import copy
import csv
import functools
import hashlib
import inspect
import ipaddress
import json
import sys
import threading
import traceback
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np
import synalinks
import yaml
from synalinks.src import ops, tree
from synalinks.src.metrics import ALL_OBJECTS_DICT

synalinks.disable_keras_backend()  # MUST precede `import keras_tuner`

import keras_tuner.errors  # noqa: E402
from keras_tuner.src.engine import metrics_tracking, trial as trial_module  # noqa: E402
from keras_tuner.src.engine import tuner_utils  # noqa: E402

from synalinks.src.utils.naming import to_snake_case  # noqa: E402
from synalinks.src.utils.keras_tuner_utils import run_trial_async  # noqa: E402

from openarena.callbacks.otel import OtelCallback  # noqa: E402
from openarena.leaderboard import LATENCY, measured_value  # noqa: E402
from openarena.config import Config, MetricEntry  # noqa: E402
from openarena.config.model_types import MODEL_TYPES  # noqa: E402
from openarena.datasets import load_dataset_from_config  # noqa: E402
from openarena.datasets.dataset import MediaError, content_hash  # noqa: E402
from openarena.folders import file_digest  # noqa: E402
from openarena.harbor import Slots  # noqa: E402
from openarena.lookups.prices import ensure_priced  # noqa: E402
from openarena import list_price  # noqa: E402, F401 (a call billed at $0 costs its tokens, ABC-264)
from openarena import masking, telemetry  # noqa: E402
from openarena.run_prices import RunPrices, judge_keys  # noqa: E402
from openarena.programs import build_a2a, build_agent, build_agent_server, build_embedding, build_harbor, build_program, build_tools  # noqa: E402
from openarena.programs.utils import OLLAMA_DEFAULT_BASE, ollama_base  # noqa: E402
from openarena.programs.harbor_program import COST_METRICS, TRIALS_LOG, UNSCORED, SandboxCost, harbor_tasks, no_answer_guard  # noqa: E402
from openarena.programs.a2a_program import CHAT_MESSAGE_SCHEMA, A2aAgent  # noqa: E402
from openarena.programs.agent_server_program import AgentServerAgent, AgentServerUnavailable, answer_schema  # noqa: E402
from synalinks.src.modules.module import release_resource  # noqa: E402
from openarena.programs.agent_program import McpToolsUnavailable  # noqa: E402
from openarena.programs.utils import answer_layout, template_keys, with_provider_routing  # noqa: E402
from openarena.prompts import bound_prompts  # noqa: E402
from openarena.rendering import RenderError  # noqa: E402
from openarena.results import SweepResults  # noqa: E402
from openarena.rewards import _REWARD_TYPES, ANSWER_FIELDS, SCALE_ADVICE, build_models, get as get_reward, states_scale  # noqa: E402
from openarena.rewards.harbor_verifier import HarborVerifier, VerifierMetric  # noqa: E402


class SweepCancelled(keras_tuner.errors.FatalError):
    """Raised from an `on_event` callback to abort the sweep.

    Subclasses keras-tuner's `FatalError` so the tuner re-raises it instead
    of recording a failed trial and moving on to the next model.
    """


# What a cell has spent so far, forwarded with every batch so a run page can
# show where the money goes while it goes: the cost metrics (USD, cumulative
# over the cell, as the framework counts them) and the tokens behind them.
# A reward's embedding calls (a similarity reward) are counted apart, as `reward_embedding_cost`; Harbor's
# sandboxes as `sandbox_cost`.
USAGE_METRICS = ("cost", "reward_cost", "embedding_cost", "reward_embedding_cost", "sandbox_cost", "input_tokens", "output_tokens")


def _usage(logs) -> dict[str, float]:
    return {
        k: float(logs[k])
        for k in USAGE_METRICS
        if isinstance(logs.get(k), (int, float))
    }


def _number(value) -> float | None:
    """A metric's value as a number: a list, one score per output field, is averaged. `None` when it is no number."""
    try:
        return float(np.mean(value)) if np.size(value) else None
    except (TypeError, ValueError):
        return None


def _scalars(metrics: dict, where: str) -> dict[str, float]:
    """`metrics` with a number each: a list is averaged and anything else left out, each with a warning.

    keras-tuner stores a value with `float()`, which raises on a list and fails
    the whole cell, every other metric with it. A value the cell cannot keep
    must not cost it the rest, and must not go unseen: `where` names the cell.
    """
    out = {}
    for name, value in metrics.items():
        # `_evaluate_only` copies every metric under a `val_` name: one line for the pair.
        quiet = name.startswith("val_") and name[4:] in metrics
        number = _number(value)
        if number is None:
            if not quiet:
                warnings.warn(f"{where}: metric {name!r} is {value!r}, not a number: left out.")
            continue
        if np.ndim(value) and not quiet:
            warnings.warn(f"{where}: metric {name!r} gave {value!r}, a list: kept as its mean, {number}.")
        out[name] = number
    return out


class _ProgressBar(synalinks.callbacks.ProgbarLogger):
    """The framework's progress bar, which divides each metric: one with no value (an unknown cost) is `nan`. Left out, it
    would keep the last value it had."""

    def on_test_batch_end(self, batch, logs=None):
        super().on_test_batch_end(batch, {k: float("nan") if v is None else v for k, v in (logs or {}).items()})

    def on_test_end(self, logs=None):
        super().on_test_end({k: float("nan") if v is None else v for k, v in (logs or {}).items()})


class _ProgressCallback(synalinks.callbacks.Callback):
    """Forward `program.evaluate` batch events to `on_event` for one cell; not `per_batch`, only its end (a Harbor
    cell is one batch, and tells each row as it ends: `_trial_events`)."""

    def __init__(self, on_event, ds_name, model, ds, per_batch=True, latency=LATENCY):
        super().__init__()
        self._latency = latency
        self._on_event = on_event
        self._ds_name = ds_name
        self._model = model
        self._ds = ds
        self._per_batch = per_batch
        self._batches_total = None

    def _emit(self, event, **fields):
        self._on_event(
            {"event": event, "dataset": self._ds_name, "model": self._model, **fields}
        )

    def on_test_begin(self, logs=None):
        self._batches_total = _num_batches(self._ds)

    def on_test_batch_end(self, batch, logs=None):
        if not self._per_batch:
            return
        logs = logs or {}
        reward = logs.get("reward")
        self._emit(
            "batch",
            batch=int(batch) + 1,
            batches_total=self._batches_total,
            reward=float(reward) if isinstance(reward, (int, float)) else None,
            usage=_usage(logs),
        )

    def on_test_end(self, logs=None):
        metrics = _scalars(logs or {}, f"{self._ds_name} · {self._model}")
        # A latency nothing timed is left out, not sent as 0.
        self._emit("cell_end", metrics={k: v for k, v in metrics.items() if measured_value(k.removeprefix("val_"), v, self._latency) is not None})


class _RunMonitor(synalinks.callbacks.Monitor):
    """The framework's MLflow callback, pinned to the sweep's experiment.

    The default `Monitor` the framework adds when observability is on names
    its experiment after the program (`eval_<model>`), which scatters one
    sweep across experiments. This one logs every trial's evaluate metrics
    into the run's own experiment, one MLflow run per `(dataset, model)`,
    named and tagged so the MLflow UI reads like the arena.
    """

    def __init__(self, experiment_name, tracking_uri, ds_name, model, tags, on_event=None):
        self._on_event = on_event
        super().__init__(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            tags=tags,
            log_program_plot=False,
            log_program_model=False,
        )
        self._ds_name = ds_name
        self._model = model
        self._completed = False  # the cell reached its end: a run still open after that did not fail

    def on_test_begin(self, logs=None):
        model = self._model
        self.run_name = f"{self._ds_name} · {model}"
        self.tags = {**self.tags, "dataset": self._ds_name, "language_model": model}
        self.close_open_run()
        # Tracing must never decide whether a cell gets evaluated: an MLflow
        # problem is worth a line in the log, not a failed trial.
        try:
            super().on_test_begin(logs)
        except Exception as e:  # noqa: BLE001
            self._run = None
            warnings.warn(
                f"MLflow: no run for {self.run_name} ({e}); evaluating untraced."
            )
            return
        # Which MLflow run holds this cell's traces, so the app links a cell (and its rows) straight to them.
        info = getattr(getattr(self, "_run", None), "info", None)
        if info is not None and self._on_event is not None:
            self._on_event({
                "event": "cell_traced", "dataset": self._ds_name, "model": self._model,
                "mlflow_run_id": info.run_id, "mlflow_experiment_id": info.experiment_id,
            })

    def on_test_end(self, logs=None):
        self._completed = True
        try:
            super().on_test_end(logs)
        except Exception as e:  # noqa: BLE001
            self._run = None
            warnings.warn(f"MLflow: could not close the run for {self.run_name} ({e}).")

    def close_open_run(self):
        """End a run that a trial left open: FAILED, or FINISHED if the cell reached its end.

        A cell that completes ends its own run (`on_test_end`), so one still
        open belongs to a cell that failed: a `_NoAnswerGuard` raises at the
        end of the evaluation, where the framework no longer reports an error
        to the callbacks, and the run is never told. The exception is a cell
        that reached `on_test_end` but whose run MLflow would not close then:
        it completed, and its run ends FINISHED.

        The framework tells the monitor of an error raised mid-batch
        (`on_test_error`), but not of one raised while the evaluation ends, as
        a guard's does. That run stays open, and the next trial meets an active run and
        `start_run` refuses it — "Run with UUID ... is already active" — so
        that trial fails too, and three of those in a row make keras-tuner
        abort the sweep. One bad batch would take the whole matrix with it.

        Every run active on this thread belongs to this sweep (one cell is
        evaluated at a time), so closing what is open is safe here.
        """
        import mlflow

        try:
            for _ in range(8):  # bounded: nested runs, not an unbounded stack
                if mlflow.active_run() is None:
                    break
                mlflow.end_run(status="FINISHED" if self._completed else "FAILED")
            else:
                return
        except Exception:  # noqa: BLE001 — tracing must not break the sweep
            pass
        self._run = None


class _Tally(synalinks.hooks.Hook):
    """Keep the first error an answering module's call met, for `_NoAnswerGuard` to say why no row got an answer."""

    def __init__(self, guard):
        super().__init__()
        self._guard = guard

    def on_call_end(self, call_id, parent_call_id=None, outputs=None, exception=None):
        if outputs is None and self._guard.first_error is None:
            self._guard.first_error = exception or self._why()

    def _why(self) -> str | None:
        # Read in the calling task right after the call: a model's failed call leaves its error there,
        # an A2A agent, or one behind an agent server, the last row it did not answer.
        if isinstance(self.module, (A2aAgent, AgentServerAgent)):
            return self.module.last_failure
        if isinstance(self.module, synalinks.LanguageModel):
            from synalinks.src.modules.language_models.language_model import current_call_usage

            return (current_call_usage() or {}).get("error")
        return None


class _NoAnswerGuard(synalinks.callbacks.Callback):
    """Fail a cell none of whose rows got an answer, with the first error a call met.

    Every row unanswered is a missing key, a model server that is down, a
    model id the provider does not know or an agent that cannot be reached,
    not the model under test; scored 0 it would be cached and sit on the
    leaderboard as the model's result. Rows are counted on the program's
    predictions (`compute_metrics`, as `_tee_samples` reads them), so an agent
    whose tool calls went through but whose final answers all failed counts
    as unanswered; the hooks on the modules that answer (language and
    embedding models, an A2A agent, one behind an agent server) only keep the first error. A cell where
    some row got an answer keeps its 0 for the rows that did not, as a flaky
    call. Raised at the end of the cell's evaluation, it fails the cell's
    trial, which a resume runs again. A Harbor cell has its own guard
    (`no_answer_guard`).
    """

    def __init__(self, program):
        super().__init__()
        self.answered = 0
        self.unanswered = 0
        self.first_error: str | None = None
        answering = (synalinks.LanguageModel, synalinks.EmbeddingModel, A2aAgent, AgentServerAgent)
        for module in {id(m): m for m in program._flatten_modules()}.values():
            if isinstance(module, answering):
                tally = _Tally(self)
                tally.set_module(module)
                module.add_hook(tally)
        inner = program.compute_metrics
        # As in `_tee_samples`: the framework's build-time call on the first batch is not a row answered.
        builds = not all(m.built for m in program._flatten_modules())

        async def compute_metrics(x, y, y_pred):
            compiled = getattr(program, "_compile_metrics", None)
            building = builds and compiled is not None and not compiled.built
            rows = len(x) if x is not None else 0
            if not building and rows > 0 and _as_json(x[0]) is not None:
                for i in range(rows):
                    answer = _as_json(y_pred[i]) if y_pred is not None and i < len(y_pred) else None
                    if answer is None:
                        self.unanswered += 1
                    else:
                        self.answered += 1
            return await inner(x, y, y_pred)

        program.compute_metrics = compute_metrics

    def on_test_end(self, logs=None):
        if self.unanswered and not self.answered:
            # Masked first, then made one line: a secret that holds a newline, a tab or two spaces is spelled as the environment holds it.
            why = " ".join(masking.mask(str(self.first_error or "see the warnings above"), masking.secrets_of()).split())  # before the cut: a key at it is not left half shown
            raise keras_tuner.errors.FailedTrialError(
                f"no row got an answer: all {self.unanswered} row(s) failed; the first error: {why[:MAX_FIRST_ERROR]}"
            )


# How much of the first row's error a failed cell quotes: a Harbor trial's keeps the end of what the command printed.
MAX_FIRST_ERROR = 2000

# How long a connection to an `ollama/` model's address may take; the address is `ollama_base`, as the calls read it.
OLLAMA_CONNECT_S = 3.0


def _loopback(host: str | None) -> bool:
    if host is None or host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def ollama_down(model_id: str) -> str | None:
    """Why an `ollama/` (or `ollama_chat/`) model cannot be called, when no Ollama answers at its address; else None.

    Every row's call would fail to connect, each after the framework's retries: minutes before the cell fails, with
    LiteLLM's text that names neither the address nor the fix (ABC-377). Asked once, as the cell is built.
    """
    provider, _, name = model_id.partition("/")
    if provider not in ("ollama", "ollama_chat") or not name:
        return None
    base = ollama_base(model_id) or OLLAMA_DEFAULT_BASE
    try:  # a base that is no URL (`http://[::1`) fails this cell, not the whole sweep
        url = urllib.parse.urlsplit(base)
        port = url.port or (443 if url.scheme == "https" else 80)
    except ValueError:
        return f"OLLAMA_API_BASE is not a valid URL ({base}): set it to Ollama's address, e.g. {OLLAMA_DEFAULT_BASE}."
    # Through a proxy, litellm's calls reach hosts this connection may not: another machine's Ollama is not asked then.
    # A proxy cannot reach this machine's own Ollama, so a local address is always asked.
    proxies = urllib.request.getproxies()
    if not _loopback(url.hostname) and (url.scheme in proxies or "all" in proxies) and not urllib.request.proxy_bypass(url.hostname or ""):
        return None
    try:
        # Next address after 0.25 s, as litellm's HTTP clients do: a dead IPv6 address must not use the whole limit.
        connecting = asyncio.open_connection(url.hostname, port, happy_eyeballs_delay=0.25)
        _, writer = await asyncio.wait_for(connecting, OLLAMA_CONNECT_S)
    except TypeError:  # a loop with no happy eyeballs (uvloop): not asked, as for a proxy
        return None
    except (OSError, ValueError, asyncio.TimeoutError):
        return f"cannot reach Ollama at {base}. Start it (ollama serve), pull the model (ollama pull {name}), or set OLLAMA_API_BASE."
    writer.close()
    return None


def _num_batches(ds):
    try:
        return int(len(ds))
    except (NotImplementedError, TypeError, ValueError, csv.Error):
        # A row that does not parse (`ValueError`, a `JSONDecodeError` too, or a CSV error) is the cell's to fail on,
        # as it reads it.
        return None


# Default directory for trial state. Override per run with `--state-dir` so
# multiple runs can be kept side by side without clobbering each other's
# trial cache.
DEFAULT_STATE_DIR = Path(".open-arena")


_MASK_KEYS = ("in_mask", "out_mask", "in_mask_pattern", "out_mask_pattern")


def _scope_to_answer(spec: dict, target: list[str]) -> dict:
    """A deterministic reward's `spec`, scoped to the fields of the target.

    `target` is what the dataset's output template renders
    (`template_keys`), so the fields every target row has. A rule-based
    reward (exact match, ...) compares the prediction to the target field by
    field; scoped to the target's own fields (`answer_fields`, read by
    `rewards.get`) it never sees what else the program returns (returned
    inputs, a chain of thought, an agent's trajectory), whatever that is,
    while each field's value is compared whole, nested objects and all. A
    judge keeps seeing all of it, that is what it is for, and a mask the
    user set is theirs.
    """
    if not target or any(spec.get(k) for k in _MASK_KEYS):
        return spec
    from openarena.rewards import ANSWER_FIELDS, SELF_SCORED, category

    if spec.get("name") in SELF_SCORED:
        return spec  # it reads a score the program produced, not the target's fields
    try:
        deterministic = category(spec.get("name")) == "deterministic"
    except KeyError:
        return spec  # an unknown reward fails where it is built, with the list of known ones
    if not deterministic:
        return spec
    # Not `in_mask`: a mask keeps the names it lists at every level, emptying a field that holds objects.
    return {**spec, ANSWER_FIELDS: list(target)}


def _leaving_out_trace(spec: dict) -> dict:
    """`spec`, a reward's, with `thinking` masked out of what it reads, unless it is scoped to fields or masked already."""
    from openarena.rewards import ANSWER_FIELDS, SELF_SCORED, output_field

    if spec.get("name") in SELF_SCORED or ANSWER_FIELDS in spec or any(k in spec for k in _MASK_KEYS):
        return spec
    return {**spec, "out_mask": [output_field(spec.get("name"), "thinking")]}


def _beside(entry: dict, base: Path) -> dict:
    """A Harbor task folders dataset's `path` read against the run's config: the run copies the tasks beside it (`tasks/`)."""
    if entry.get("type") == "harbor_tasks" and entry.get("path") and not Path(entry["path"]).is_absolute():
        return {**entry, "path": str(base / entry["path"])}
    return entry


def _leaving_out(metric, fields: list[str]):
    """`metric` rebuilt to compare both sides without the top-level `fields`, what is nested in the others kept whole.

    As `rewards.AnswerFields` does for a reward. The metric's own `out_mask`
    would drop the names at every nesting level, so a returned input named
    `text` would also take the `text` out of an answer object, and a wrong
    answer could score as right. A subclass that keeps `fields` in its config,
    not a patched `update_state`: `compile` clones every metric through
    `from_config(get_config())`.
    """
    base = type(metric)

    class LeavingOut(base):
        def __init__(self, *args, leave_out=(), **kwargs):
            super().__init__(*args, **kwargs)
            self.leave_out = list(leave_out)

        async def update_state(self, y_true, y_pred):
            def drop(data):
                return None if data is None else ops.convert_to_json_data_model(data).out_mask(mask=list(self.leave_out), recursive=False)

            await super().update_state(tree.map_structure(drop, y_true), tree.map_structure(drop, y_pred))

        def get_config(self):
            return {**super().get_config(), "leave_out": list(self.leave_out)}

    LeavingOut.__name__ = base.__name__
    return LeavingOut.from_config({**metric.get_config(), "leave_out": fields})


def _instantiate_metrics(entries: list[MetricEntry], *, context: str, target=None, beside=None, trace=False, owned=None):
    """Resolve validated `MetricEntry` rows into `[(alias, Metric, direction, is_objective)]`.

    Identifiers resolve in two registries: the project rewards (auto-wrapped
    in `MeanMetricWrapper` so they ride the primary `evaluate()` pass — no
    extra LM calls per "reward") and `metrics.get(...)` for plain
    metrics. `name=` on the wrapper flows to the wrapping metric (whose
    `.name` is the evaluate() result-dict key), not the inner reward —
    that's how the user's `alias:` survives into the matrix.

    Both compare the answer alone, as the reward does. A rule-based reward is
    scoped to the `target` fields. A plain metric that takes masks leaves out
    `beside`, what the program returns beside the answer (a chain of thought's
    `thinking`, an agent's `messages`): the target has no such field, so scored
    against nothing it makes the metric a list, one score per field. A mask the
    entry sets, even an empty one, is the user's and leaves the metric as written.
    `trace` is a model's native reasoning trace the dataset did not ask for: a reward
    named as a metric leaves `thinking` out too, as the dataset's reward does.

    `owned`, when given, receives each reward and metric as it is built, before
    anything about it is checked: an agent judge holds a sandbox, so the caller
    can close what was built even when a later entry, or this one's alias, fails.
    """
    owned = [] if owned is None else owned
    out = []
    for entry in entries:
        key = to_snake_case(entry.class_name)
        if key in _REWARD_TYPES:
            spec = {"name": key, **entry.kwargs}
            scoped = _scope_to_answer(spec, target) if target else spec
            reward = get_reward(_leaving_out_trace(scoped) if trace else scoped)
            owned.append(reward)
            if type(reward) is HarborVerifier:
                # A task's own numbers keep their scale as a metric, where the reward cuts them to 0..1.
                instance = VerifierMetric(reward.key, name=entry.alias or key, missing=0.0 if entry.objective else None)
            else:
                instance = synalinks.metrics.MeanMetricWrapper(
                    reward,
                    name=entry.alias or key,
                )
        elif key == "sandbox_cost":
            # The engine's own metric, which synalinks does not know: what a Harbor cell's sandboxes cost, named as aliased.
            instance = SandboxCost(**{**entry.kwargs, "name": entry.alias or entry.kwargs.get("name") or key})
        elif key in COST_METRICS:
            # No value once a Harbor trial's cost, or an agent server run's, is unknown.
            instance = COST_METRICS[key](**{**entry.kwargs, "name": entry.alias or entry.kwargs.get("name") or key})
        elif entry.kwargs:
            # A model with params (`{model, ...params}`) is built here; the framework would read it as a saved config.
            kwargs = build_models(entry.kwargs)
            cls = ALL_OBJECTS_DICT.get(entry.class_name.lower())
            # The entry's arguments are the constructor's. `get` with a `config` rebuilds a saved metric, and
            # `pass_at_k` and its like ask that for the `reward` they were saved with (ABC-364). An entry that writes
            # that `reward` out is such a saved metric, and `get` rebuilds it.
            built = inspect.isclass(cls) and "reward" not in kwargs
            instance = cls(**kwargs) if built else synalinks.metrics.get({"class_name": entry.class_name, "config": kwargs})
        else:
            instance = synalinks.metrics.get(entry.class_name)
        if instance is not None:
            owned.append(instance)
        if instance is None:
            raise ValueError(
                f"{context}: identifier {entry.class_name!r} resolved to None — "
                f"not a known metric or reward class."
            )
        if entry.alias and isinstance(instance, synalinks.metrics.Metric):
            instance.name = entry.alias  # a result is read by the metric's own name: under another, the column is empty
        if (
            beside
            and key not in _REWARD_TYPES
            and not any(k in entry.kwargs for k in _MASK_KEYS)
            and "out_mask" in inspect.signature(type(instance).__init__).parameters
        ):
            instance = _leaving_out(instance, list(beside))
            owned.append(instance)
        resolved_alias = (
            entry.alias or getattr(instance, "name", None) or entry.class_name
        )
        if resolved_alias == "reward":
            raise ValueError(
                f"{context}: metric alias 'reward' collides with the primary "
                f"metric. Pick a different `alias:`."
            )
        out.append((resolved_alias, instance, entry.direction, entry.objective))
    return out


def _names_of(kinds, *entry_lists) -> set[str]:
    """The names a dataset's metrics of `kinds` (`LATENCY`, `COST_METRICS`) report under, aliases included; a name's first entry wins, as in `_first_by_alias`."""
    named: dict[str, str] = {}
    for entries in entry_lists:
        for entry in entries:
            key = to_snake_case(entry.class_name)
            named.setdefault(entry.alias or entry.kwargs.get("name") or key, key)
    return {name for name, key in named.items() if key in kinds}


async def _release(resources) -> None:
    """Close each of `resources` (a reward, a metric), never raising: teardown must not replace the error it follows."""
    for resource in resources:
        await release_resource(resource)


def _not_held(built: list, reward, program) -> list:
    """What of `built` (a cell's reward and metrics) its compiled `program` does not hold, to close."""
    compiled = getattr(program, "_compile_metrics", None)
    shared = {id(getattr(m, "_fn", None)) for m in tree.flatten(getattr(compiled, "_user_metrics", None) or [])}
    shared.discard(id(None))
    return [
        m for m in built
        # A metric clone that wraps its original's callable holds it: that callable stays open.
        if program is None or (m is not reward and id(m) not in shared and id(getattr(m, "_fn", None)) not in shared)
    ]


async def _metric_layout(entries: list[MetricEntry], **kwargs):
    """`_instantiate_metrics`' aliases, directions and objective flags, without the instances, and each entry's `scale`.

    Reading them builds each metric, and a judge named as a metric opens what
    it holds (an agent judge's sandbox): the instances are closed at once, and
    the tuples keep `None` in their place. A cell's program builds its own.
    """
    built: list = []
    try:
        layout = _instantiate_metrics(entries, owned=built, **kwargs)
    finally:
        # Closed whatever happens: an entry that fails leaves those built before it open otherwise.
        await _release(built)
    return [(alias, None, direction, is_objective, entry.scale) for entry, (alias, _, direction, is_objective) in zip(entries, layout)]


def _first_by_alias(*lists):
    """The metric tuples of `lists`, one per alias: the first list's wins (a dataset's entry over the evaluation's)."""
    merged = {}
    for entries in lists:
        for entry in entries:
            merged.setdefault(entry[0], entry)
    return list(merged.values())


def _as_json(item):
    """The JSON behind one data model, or `None` when there is none.

    `SymbolicDataModel.get_json()` raises by design: the metrics are built
    once with symbolic placeholders before any row is evaluated, and that is
    how those probe calls are told apart from real batches.
    """
    if item is None:
        return None
    try:
        value = item.get_json()
    except Exception:  # noqa: BLE001 — symbolic model, or no json to give
        return None
    return value if isinstance(value, dict) else None


def _b64_size(data: str) -> int:
    return len(data) * 3 // 4 - data[-2:].count("=")


def _sample_input(value):
    """A sample's input without the bytes of an inlined image or clip: a `data:` URL or `input_audio.data` becomes
    a placeholder with its kind and size (`<image/png, 1234 bytes>`), a remote URL stays. A copy: the message the
    model gets keeps its bytes, and a sample of a folder dataset would otherwise carry every file in base64."""
    if isinstance(value, list):
        return [_sample_input(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: _sample_input(v) for k, v in value.items()}
    image, audio = value.get("image_url"), value.get("input_audio")
    if value.get("type") == "image_url" and isinstance(image, dict) and str(image.get("url", "")).startswith("data:"):
        head, _, data = image["url"].partition(",")
        out["image_url"] = {**image, "url": f"<{head[5:].split(';')[0] or 'image'}, {_b64_size(data)} bytes>"}
    elif value.get("type") == "input_audio" and isinstance(audio, dict) and isinstance(audio.get("data"), str):
        out["input_audio"] = {**audio, "data": f"<audio/{audio.get('format') or 'wav'}, {_b64_size(audio['data'])} bytes>"}
    return out


def _tee_samples(program, sink, *, limit):
    """Copy the first `limit` rows' (input, target, prediction, score) out of `evaluate`.

    `Trainer.compute_metrics(x, y, y_pred)` is the only hook in the evaluate
    loop that sees all three at once — rewards and metrics are handed
    `(y_true, y_pred)` without the input, and callbacks get neither — so the
    recorder wraps it on the program instance and passes everything through
    untouched. The batch's per-row rewards are on the program by then
    (`Trainer.test_on_batch` computes them first), so each row carries its
    `reward`. A row the program answered nothing for (the provider failed)
    is kept with `output: null`: it scored 0, and the run's answers say so.

    Rows are numbered from 0 in dataset order. Every model evaluates the same
    dataset in the same order, so the same index means the same row across
    models, which is what lets two models' answers be shown side by side.

    the framework also calls `compute_metrics` once while it builds the program,
    on the real first batch, before evaluating that batch again. That call is
    skipped: recorded, it would number the first batch twice and shift every
    later index by one batch — by a different amount per batch size, so two
    runs' "row 4" would be different questions. It only does so for a program
    with an unbuilt module; one built from the start has its first real batch
    recorded like the others.
    """
    inner = program.compute_metrics
    index = 0
    # Whether `evaluate` will make that build-time call: only when a module is unbuilt, its own test. A
    # module built from the start (A2A, embedding, Harbor) gets none, and its metrics build on the first real
    # batch, which must be recorded. A program that cannot say is assumed to build.
    flatten = getattr(program, "_flatten_modules", None)
    builds = flatten is None or not all(m.built for m in flatten())

    async def compute_metrics(x, y, y_pred):
        nonlocal index
        rows = len(x) if x is not None else 0
        # The build-time call comes while the compiled metrics are unbuilt
        # (that is why the framework makes it); every evaluated batch comes after.
        compiled = getattr(program, "_compile_metrics", None)
        building = builds and compiled is not None and not compiled.built
        # A symbolic batch carries no json at all; a real one always does.
        if not building and index < limit and rows > 0 and _as_json(x[0]) is not None:
            rewards = list(getattr(program, "_per_sample_rewards", None) or [])
            for i in range(rows):
                if index >= limit:
                    break
                output = (
                    _as_json(y_pred[i])
                    if y_pred is not None and i < len(y_pred)
                    else None
                )
                reward = rewards[i] if len(rewards) == rows else None
                sink(
                    {
                        "index": index,
                        "input": _sample_input(_as_json(x[i])),
                        "target": _as_json(y[i])
                        if y is not None and i < len(y)
                        else None,
                        "output": _sample_input(output),  # a program that returns its inputs echoes the bytes
                        "reward": float(reward) if isinstance(reward, (int, float)) else None,
                    }
                )
                # Advance even on a row the provider failed: the index is the
                # row's position, and it has to mean the same thing for every
                # model or the pairing breaks.
                index += 1
        return await inner(x, y, y_pred)

    program.compute_metrics = compute_metrics


def _hand_out(oracle, models):
    """Make the grid oracle issue one trial per model in `models`, all at once.

    `GridSearchOracle` derives each trial's values from the trial that ended
    before it and answers IDLE meanwhile, which is why keras-tuner runs a grid
    strictly one trial after another. This grid has one axis with values we
    already know, so nothing needs deriving: the oracle hands them out from a
    list. Retried trials (`_resume_grid`) come first, from kt's own retry
    queue, and are not in `models`.
    """
    queue = list(models)

    def populate_space(_trial_id):
        if not queue:
            return {"status": trial_module.TrialStatus.STOPPED, "values": None}
        return {
            "status": trial_module.TrialStatus.RUNNING,
            "values": {"language_model": queue.pop(0)},
        }

    oracle.populate_space = populate_space


# What a sweep sets for the whole process and puts back: the framework's default models (the instance and the
# identifier it was made from) and the seed. The first sweep running keeps what was there, the last one to end restores it.
_DEFAULTS = ("_DEFAULT_LANGUAGE_MODEL", "_DEFAULT_LANGUAGE_MODEL_IDENTIFIER", "_DEFAULT_EMBEDDING_MODEL", "_DEFAULT_EMBEDDING_MODEL_IDENTIFIER")
_running = {"sweeps": 0, "defaults": {}, "lock": threading.Lock()}


def _restoring_framework_defaults(run):
    """Wrap `run_sweep` so the framework's process-wide defaults it sets are put back when it ends, however it ends.

    Sweeps that overlap in a process share these globals and are not isolated from each other: this only makes
    sure that, once the last one ends, the process is as it was before the first (not left on a run's default model).
    The framework also writes a default model's id into its config file; that is left as it is.
    """
    from synalinks.src.backend import config as framework

    @functools.wraps(run)
    async def wrapper(*args, **kwargs):
        with _running["lock"]:
            if not _running["sweeps"]:
                _running["defaults"] = {**{name: getattr(framework, name) for name in _DEFAULTS}, "seed": framework.get_seed()}
            _running["sweeps"] += 1
        try:
            return await run(*args, **kwargs)
        finally:
            with _running["lock"]:
                _running["sweeps"] -= 1
                if not _running["sweeps"]:
                    for name in _DEFAULTS:
                        setattr(framework, name, _running["defaults"][name])
                    if framework.get_seed() != _running["defaults"]["seed"]:  # reseeding restarts numpy's stream: only if a run changed it
                        synalinks.set_seed(_running["defaults"]["seed"])

    return wrapper


# keras-tuner writes a tuner's state file as each trial begins and ends, and Harbor cells end on threads of their own.
_TUNER = threading.Lock()


async def _run_cell(tuner, trial, note: Callable[[], str] | None = None, **fit_kwargs) -> None:
    """One trial, awaited: what `Tuner._try_run_and_update_trial` does, without the synchronous run.

    keras-tuner runs a trial synchronously on the calling thread; awaiting
    the framework's own `run_trial_async` instead keeps the sweep on its own
    event loop. Outcomes land
    on the trial the way kt records them: COMPLETED with its metrics, FAILED
    for a `FailedTrialError`, INVALID for any other error (which `end_trial`
    turns into FAILED when no retry is left, as here: `max_retries_per_trial`
    is 0), while a `FatalError` (cancellation) propagates and ends the sweep,
    as before.

    A metric kept as a list (one score per output field) is averaged first, and
    one that is no number left out, each with a warning (`_scalars`): kt would
    `float()` it, and the error would fail the cell with every other metric.
    A list-valued *objective* is not covered: with several objectives the
    framework adds them up inside `run_trial_async`, ahead of this.
    """
    with _TUNER:
        tuner.on_trial_begin(trial)
    message = trial.message
    try:
        results = await run_trial_async(tuner, trial, **fit_kwargs)
        objective = tuner.oracle.objective
        tuner_utils.validate_trial_results(results, objective, "Tuner.run_trial()")
        metrics = _scalars(
            tuner_utils.convert_to_metrics_dict(results, objective),
            f"{tuner.project_name} · {trial.hyperparameters.values.get('language_model')}",
        )
        # `update_trial` would raise for a missing objective with the oracle's lock held, and keras-tuner keeps it then:
        # the same check, made here, raises with the lock free.
        tuner.oracle._check_objective_found(metrics)
        tuner.oracle.update_trial(
            trial.trial_id,
            metrics,
            step=tuner_utils.get_best_step(results, objective),
        )
        status = trial_module.TrialStatus.COMPLETED
        if note is not None:
            # What the cell records beside its scores, in the one free field of a trial's record: nothing else reads
            # a completed trial's `message`, and a cell served from the cache keeps it.
            message = note()
    except keras_tuner.errors.FatalError:
        raise
    except Exception as e:  # noqa: BLE001 - a failed cell is a result, recorded on its trial
        failed = isinstance(e, keras_tuner.errors.FailedTrialError)
        status = (
            trial_module.TrialStatus.FAILED
            if failed
            else trial_module.TrialStatus.INVALID
        )
        # What a cell recorded is said wherever it goes (the result, the events, `trial.json`): a secret the error quotes is masked once, here.
        message = masking.mask(traceback.format_exc(), masking.secrets_of())
    with _TUNER:
        # `end_trial` ranks every COMPLETED trial of the oracle: one marked so before it is scored raises there, and
        # keras-tuner keeps the oracle's lock, so the other cells wait for ever. The status goes on with the end that scores it.
        trial.status, trial.message = status, message
        tuner.on_trial_end(trial)


# Trials at once in a Harbor run whose run and evaluation set no `batch_size` (ABC-266).
HARBOR_TRIALS = 8


def _trial_events(task, emit, dataset: str, model: str, total: int | None, slots: Slots):
    """What a Harbor cell's `task` tells as each of its rows ends: a `trial` event with the rows done of its rows (in a
    batch event's fields), the running reward of the rows its verifier scored and what the cell has spent so far. A
    sweep stopped meanwhile (`SweepCancelled`: a drain, a cancel) stops the run's slots instead: the trials in flight
    finish, and no other starts."""
    done = scored = 0
    rewards = 0.0

    def on_trial(answer: dict | None) -> None:
        nonlocal done, scored, rewards
        done += 1
        reward = ((answer or {}).get("rewards") or {}).get("reward")
        if isinstance(reward, (int, float)):
            scored, rewards = scored + 1, rewards + float(reward)
        ledger = task.language_model
        usage = {
            "cost": getattr(ledger, "inference_cumulated_cost", 0.0),
            "input_tokens": getattr(ledger, "inference_cumulated_prompt_tokens", 0),
            "output_tokens": getattr(ledger, "inference_cumulated_completion_tokens", 0),
            "sandbox_cost": task.sandbox_cost,
        }
        if getattr(ledger, "unpriced", 0):
            del usage["cost"]  # the known part would stay as the cell's cost if it failed or stopped
        for key, judge in (("reward_cost", ledger), ("reward_embedding_cost", task.embedding_model)):  # the tasks' own rewards
            if (billed := getattr(judge, "reward_cumulated_cost", 0.0)) and not getattr(judge, "reward_unpriced", 0):
                usage[key] = billed
        try:
            emit({
                "event": "trial", "dataset": dataset, "model": model, "batch": done, "batches_total": total,
                "reward": rewards / scored if scored else None, "usage": usage,
            })
        except SweepCancelled as e:
            slots.stop(e)

    return on_trial


async def _on_own_thread(make: Callable[[], Awaitable], name: str):
    """Await `make()` on an event loop of a thread of its own, with this task's context; cancelling the wait cancels it
    there, and waits for it to end.

    A Harbor cell runs so (ABC-266): MLflow keeps one active run per thread, and each cell's run holds its traces.
    """
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    inner: list = []  # the thread's loop and task, once it runs

    async def main():
        inner.extend([asyncio.get_running_loop(), asyncio.current_task()])
        return await make()

    def settle(outcome, value):
        if not done.done():
            outcome(value)

    def target():
        try:
            result = asyncio.run(main())
        except BaseException as e:  # noqa: BLE001 - handed to the awaiting task, which raises it
            loop.call_soon_threadsafe(settle, done.set_exception, e)
        else:
            loop.call_soon_threadsafe(settle, done.set_result, result)

    threading.Thread(target=contextvars.copy_context().run, args=(target,), name=name, daemon=True).start()
    try:
        return await asyncio.shield(done)
    except asyncio.CancelledError:
        # A cancel may come again (`gather` ends with its first cell cancelled, and the sweep then cancels the rest):
        # it must not end this wait, or the sweep closes its loop under a thread still ending.
        asked = False  # once: a second one there would cut its cleanup short
        while not done.done():
            if inner and not asked:
                asked = True
                with contextlib.suppress(RuntimeError):  # its loop has closed: it is ending anyway
                    inner[0].call_soon_threadsafe(inner[1].cancel)
            with contextlib.suppress(asyncio.CancelledError):
                # `wait`, not `await done`: a cancel would cancel the future itself. Polls until the thread has a task.
                await asyncio.wait([done], timeout=None if asked else 0.01)
        done.exception()  # read, so asyncio does not log it as never retrieved: the cancel is what is raised
        raise


def _resume_grid(oracle, models=None):
    """Let a reloaded grid tuner finish the cells its previous attempt missed.

    `GridSearchOracle` walks the grid with a cursor it keeps in memory only
    — `_ordered_ids` (the trials it has issued, in hyperparameter order) and
    `_populate_next` (the ones whose successor is still to be derived).
    Neither is part of `get_state`, so a tuner rebuilt from an existing
    `state_dir` comes back with the trials but an empty cursor, and its
    `populate_space` then either declares the search over (no trial to
    derive a successor from) or raises `KeyError` on the first one it does
    derive, because `_ordered_ids` has never heard of that trial. Rebuilding
    the cursor from the reloaded trials, ordered the way the oracle itself
    orders them, is what makes a resumed sweep reach the models the
    interrupted attempt never got to.

    Trials that did not complete — the one in flight when the process died,
    plus any that errored — go back on the oracle's retry queue, so those
    cells are re-run instead of carrying a stale failure into the matrix.

    A trial of a model that is not in `models` (the evaluation's list now) is no cell: not retried, not counted, not ordered.
    It stays in `oracle.trials`, so its score is on disk when the model is listed again (ABC-362).

    Returns `(scored, retrying)`: the models whose cell is already
    COMPLETED (nothing to do for them), and those queued for another go.
    """
    trials = list(oracle.trials.values())
    if not trials:
        return [], []  # fresh project, or `overwrite=True` just wiped it
    # A trial of another search space (state an older engine left), or of a model no longer listed, is no cell: kt must not
    # hand it back from its retry queue (it would take a pending cell's turn) nor count it against `max_trials` (it would
    # leave that cell without a trial). Its files stay: kt makes the next trial's id from how many there are.
    foreign = {
        t.trial_id for t in trials
        if (model := t.hyperparameters.values.get("language_model")) is None or (models is not None and model not in models)
    }
    oracle._retry_queue[:] = [i for i in oracle._retry_queue if i not in foreign]
    oracle.ongoing_trials = {k: t for k, t in oracle.ongoing_trials.items() if t.trial_id not in foreign}
    oracle.max_trials += len(foreign)
    trials = [t for t in trials if t.trial_id not in foreign]  # nor is it ordered with the real ones: `_compare` reads the model of both
    # The saved space lists the models of the run that saved it: one added since is not in it, and `_compare` raises (ABC-358).
    for hp in oracle.hyperparameters.space:
        if hp.name == "language_model":
            hp.values.extend(m for m in dict.fromkeys(t.hyperparameters.values.get("language_model") for t in trials) if m is not None and m not in hp.values)
    ordered = sorted(
        trials,
        key=functools.cmp_to_key(
            lambda a, b: oracle._compare(
                a.hyperparameters.values, b.hyperparameters.values
            )
        ),
    )
    oracle._ordered_ids = type(oracle._ordered_ids)()
    for trial in ordered:
        oracle._ordered_ids.insert(trial.trial_id)
    oracle._populate_next = [trial.trial_id for trial in ordered]

    scored, retrying = [], []
    for trial in ordered:
        model = trial.hyperparameters.values.get("language_model")
        if model is None:
            continue  # stale cache from a different HP space
        if trial.status == "COMPLETED":
            scored.append(model)
        else:
            if trial.trial_id not in oracle._retry_queue:
                oracle._retry_queue.append(trial.trial_id)
            retrying.append(model)
    return scored, retrying


# What a cell's cached score depends on, kept beside the tuner's state: `<state_dir>/<dataset>/cells.json`,
# `{"version": CELLS_VERSION, "cells": {model: {part: hash}}}`, with what is only recorded beside them (`_UNRECORDED`, `_COMMIT`).
CELLS_FILE = "cells.json"
# Changes when a part is hashed another way. A file of another version is read as state with no hash: reused, and taken to
# today's config. A new part needs no new version: a cell stored without it takes today's (`_follow_config`).
CELLS_VERSION = 1

# What no score depends on, by exclusion: a key not listed here, one this code has not heard of included, is hashed.
# A rerun too many costs minutes; a score served for a config it was not made with is wrong.
_NOT_SCORED = ("description", "tags")  # how an entry is browsed; the engine never reads them (`entries.py`)
# A dataset's `config.batch_size`: how many rows run at once, the knob `evaluation.batch_size` and `--batch-size` already are, and those are not hashed.
_NOT_SCORED_BY_DATASET = ("batch_size",)
_NOT_SCORED_BY_METRIC = ("unit", "range")  # how a metric's value is read, once it is measured

# The constructor kwargs through which a reward or a metric is given a language model, and an embedding model; one left unset falls back to the evaluation's default.
_LANGUAGE_KWARGS = ("language_model", "panel_language_models", "smart_language_model", "sub_language_model")
_EMBEDDING_KWARGS = ("embedding_model",)
_METRIC_KEYS = ("class", "class_name", "alias", "direction", "objective", *_NOT_SCORED_BY_METRIC)
# Metrics the framework scores differently since a release, by class: a cell scored before it holds the older number. Never drop one.
_RESCORED = {
    synalinks.metrics.Accuracy: "atena-synalinks 0.11.7.post2: the mean of the rows",
    synalinks.metrics.CategoricalAccuracy: "atena-synalinks 0.11.7.post2: the mean of the rows",
}


def _scored_metrics(metrics, bare=None):
    """A `metrics:` list less what no score depends on (`_NOT_SCORED_BY_METRIC`); a `{class: X}` with nothing else left is read as the `X` it means,
    or only where `bare(metric)` says so."""

    def one(metric):
        if not isinstance(metric, dict):
            return metric
        scored = {k: v for k, v in metric.items() if k not in _NOT_SCORED_BY_METRIC}
        return scored["class"] if scored.keys() == {"class"} and (bare is None or bare(metric)) else scored

    return [one(m) for m in metrics] if metrics else metrics


# How 1.4.0 may have hashed the metrics: `{class: X}` as written, not as `X`; the same, but `X` where a unit or a range was added since.
# shortcut: other respellings of such a list run its cells again, though no score changes (`[X, {class: Y}]` with a unit added to both, `{class: X}`
# written as `X`); a run before the edit stores today's hash, which has one spelling. Try each spelling if that is not enough.
_BARE_IN_1_4 = (lambda metric: False, lambda metric: len(metric) > 1)


def _scoring(entry, *, dataset: bool = False, bare=None):
    """A registry entry less what no score depends on (`_NOT_SCORED`); `dataset`: a dataset's, with its `config` less `_NOT_SCORED_BY_DATASET` and its `_scored_metrics`."""
    if not isinstance(entry, dict):
        return entry
    entry = {k: v for k, v in entry.items() if k not in _NOT_SCORED}
    if dataset and isinstance(entry.get("config"), dict):
        entry["config"] = {k: v for k, v in entry["config"].items() if k not in _NOT_SCORED_BY_DATASET}
    if dataset and "metrics" in entry:
        entry["metrics"] = _scored_metrics(entry["metrics"], bare)
    return entry


def _scale_part(reward) -> list:
    """What a judge is told of its scale beyond its entry, when `get` tells it: the cells scored before it did are not this reward's.

    `reward` is a registry reward, or a `metrics:` item as `{type, config}`: a judge there is told its scale too.

    Nothing for any other reward, so its hash, and the cells cached under it, stay as they were.
    """
    cls = _REWARD_TYPES.get(reward.get("type")) if isinstance(reward, dict) else None
    config = reward.get("config") if isinstance(reward, dict) else None
    return [SCALE_ADVICE] if cls is not None and isinstance(config, dict) and states_scale(cls, config) else []


def _rescored_part(name) -> list:
    """What the framework changed in how the metric `name` scores (`_RESCORED`): the cells scored before are not this metric's.

    Nothing for any other metric, nor for a reward (`answer_accuracy` grades each row alone, as before), so their cells stay cached.
    """
    from synalinks.src.metrics import ALL_OBJECTS_DICT

    cls = ALL_OBJECTS_DICT.get(name.lower())
    return [_RESCORED[cls]] if cls in _RESCORED else []


def _defaults_used(name, kwargs: dict) -> set[str]:
    """Which of the evaluation's default models (`language`, `embedding`) the reward or metric `name` falls back to.

    Those it takes a model through and its entry leaves unset. A class this cannot find or read may use either.
    """
    from synalinks.src.metrics import ALL_OBJECTS_DICT

    cls = (_REWARD_TYPES.get(to_snake_case(name)) or ALL_OBJECTS_DICT.get(name.lower())) if isinstance(name, str) else None
    try:
        params = inspect.signature(cls.__init__).parameters if inspect.isclass(cls) else None
    except (TypeError, ValueError):
        params = None
    if params is None:
        return {"language", "embedding"}
    unset = lambda keys: any(k in params and not kwargs.get(k) for k in keys)  # noqa: E731
    return {kind for kind, keys in (("language", _LANGUAGE_KWARGS), ("embedding", _EMBEDDING_KWARGS)) if unset(keys)}


def _metric_spec(metric) -> tuple:
    """A `metrics:` item as `(class, kwargs)`: a bare string is the class alone."""
    if isinstance(metric, dict):
        return metric.get("class") or metric.get("class_name"), {k: v for k, v in metric.items() if k not in _METRIC_KEYS}
    return metric, {}


def _declared(raw: dict, *roots) -> dict:
    """`roots`, as written in the config, and every registry entry they name (a judge model, an MCP server, an environment).

    Found by walking the strings of `roots`, so one that merely matches an entry's name counts too: a rerun too many, never a stale score.
    """
    found, todo = {}, list(roots)
    while todo:
        node = todo.pop()
        if isinstance(node, str):
            for section in ("models", "mcp_servers", "environments"):
                entries = raw.get(section) or {}
                if node in entries and f"{section}.{node}" not in found:
                    found[f"{section}.{node}"] = entry = _scoring(entries[node])
                    todo.append(entry)
        elif isinstance(node, dict):
            todo.extend(node.values())
        elif isinstance(node, list):
            todo.extend(node)
    return found


def _written(config_path: str) -> dict:
    """The config as it is written, once per run: `${NAME}`s kept, not the secrets they stand for (a rotated key reruns nothing)."""
    return yaml.load(Path(config_path).read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}


def _fingerprints(
    raw: dict, ds_name: str, model_ids: list[str], files: dict | None = None, agent_server: str | None = None, bare=None
) -> dict[str, dict]:
    """Per model of the axis, a hash of each part its cell on `ds_name` is scored from: its `model`, the `dataset`, the `reward`,
    and `files`, the content of the local files the dataset reads, when it reads any (`Dataset.files_parts`: task folders
    also have `task` and `tests`, so that a change to their tests alone can be told), and the `agent server` that answers it,
    when one does. A Harbor dataset also has `answers`: its entry less its `reward` and `metrics`, so that a change to those
    alone can be told from one to what the agent was given.

    The model's entry, the dataset's entry with the metrics every dataset gets, the reward's entry with the default models it falls back to,
    each with the registry entries they name, all less what no score depends on (`_NOT_SCORED`). An evaluation's default model is
    in the reward's hash only when the reward, or a metric, takes a model it does not name. `bare` is `_scored_metrics`'.
    """
    evaluation = raw.get("evaluation") or {}
    dataset = (raw.get("datasets") or {}).get(ds_name)
    reward = (raw.get("rewards") or {}).get((dataset or {}).get("reward"))
    metrics = [*((dataset or {}).get("metrics") or []), *(evaluation.get("metrics") or [])]
    used = set()
    for name, kwargs in [*([(reward.get("type"), reward.get("config") or {})] if isinstance(reward, dict) else []), *map(_metric_spec, metrics)]:
        used |= _defaults_used(name, kwargs if isinstance(kwargs, dict) else {})
    dataset_part = [_scoring(dataset, dataset=True, bare=bare), _scored_metrics(evaluation.get("metrics"), bare)]
    # A judge under `metrics:` is told its scale as a reward is (`_instantiate_metrics` builds it through `get`).
    metric_changes = [part for name, kwargs in map(_metric_spec, metrics) if isinstance(name, str)
                     for part in (*_scale_part({"type": to_snake_case(name), "config": kwargs}), *_rescored_part(name))]
    reward_part = [_scoring(reward), evaluation.get("default_language_model") if "language" in used else None,
                   evaluation.get("default_embedding_model") if "embedding" in used else None, *_scale_part(reward), *metric_changes]
    digest = lambda *value: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]  # noqa: E731
    shared = {"dataset": digest(dataset_part, _declared(raw, *dataset_part)), "reward": digest(reward_part, _declared(raw, *reward_part))}
    if agent_server is None and isinstance(dataset, dict) and dataset.get("harbor") is not None:
        # What a Harbor agent's answers depend on: the entry less the reward and the metrics, which only read them.
        asked = {k: v for k, v in _scoring(dataset, dataset=True).items() if k not in ("reward", "metrics")}
        shared["answers"] = digest(asked, _declared(raw, asked))
    if files:
        shared.update(files)  # apart from `dataset`: a cell stored before files were hashed keeps the hash it has (ABC-361)
    entry = lambda m: _scoring((raw.get("models") or {}).get(m) or (raw.get("a2a_agents") or {}).get(m))  # noqa: E731
    parts = {m: {"model": digest(entry(m), _declared(raw, m)), **shared} for m in model_ids}
    if agent_server is not None:
        server = _scoring((raw.get("agent_servers") or {}).get(agent_server))
        # Of the entry's `models`, only the name a cell's own model goes by: mapping another one reruns nothing.
        names = server.pop("models", None) or {}
        for m in model_ids:
            parts[m]["agent server"] = digest(server, names.get(m), _declared(raw, server))
    return parts


def _reward_version(raw: dict, ds_name: str, model_id: str) -> str:
    """What a result row says its reward by: the `reward` hash of `_fingerprints` with no metric listed, so no metric moves it."""
    bare = lambda entry: {**(entry or {}), "metrics": []}  # noqa: E731
    raw = {**raw, "evaluation": bare(raw.get("evaluation")), "datasets": {ds_name: bare((raw.get("datasets") or {}).get(ds_name))}}
    return _fingerprints(raw, ds_name, [model_id])[model_id]["reward"]


# The hashes that only tell how a cell changed: `dataset` covers all that `answers` does, `files` all that `task` and `tests` do.
_TELLING = ("answers", "task", "tests")
# Beside a cell's hashes: the tests that scored it were not recorded, so its rows say no `verifier_version`.
_UNRECORDED = "tests unrecorded"
# Beside them too, and no hash: the commit of the Hub its rows were read at. A new one there runs nothing again.
_COMMIT = "dataset revision"


def _rescoring(stored: dict, now: dict, parts: list[str], tasks: Path | None) -> tuple[set[str] | None, str | None]:
    """Whether a cell whose `parts` changed can keep its Harbor trials: the tasks whose `tests/` changed, for which they are
    scored again (none when only the reward or the metrics changed), or None when its agents run again, with why when their
    tests alone changed or could have.

    Harbor scores a finished trial again from the files it collected from the agent's sandbox, so only for a task whose
    tests run in a sandbox of their own (`environment_mode = "separate"`).
    """
    if "answers" not in stored or "answers" not in now or not set(parts) <= {"dataset", "reward", "files", "tests"}:
        return None, None
    if "files" not in parts:
        return set(), None
    if tasks is None or "tests" not in now:
        return None, None
    if "task" not in stored or not isinstance(stored.get("tests"), dict):
        return None, "its state is from an earlier version, which does not say whether only the tasks' tests changed"
    changed = {task for task in {*stored["tests"], *now["tests"]} if stored["tests"].get(task) != now["tests"].get(task)}
    from harbor.trial.regrade import check_task_regradable

    for name in sorted(changed):
        try:
            shared = check_task_regradable(tasks / name) is not None
        except (OSError, ValueError):
            continue  # a task.toml that cannot be read fails its trial, which says why
        if shared:
            return None, f"the tests of task {name!r} run in the agent's own sandbox, which is gone"
    return changed or None, None


def _follow_config(
    tuner, fingerprints: dict[str, dict], state_dir: Path, ds_name: str, tasks: Path | None = None,
    same_dataset: set[str] = frozenset(), commit: str | None = None,
) -> tuple[dict[str, list[str]], set[str], dict[str, str], set[str], dict[str, str]]:
    """Make a dataset's cached cells follow their config: a cell whose stored hash differs is taken back to run again.

    A Harbor cell whose `answers` hash is stored and unchanged differs in its reward or metrics alone, or in the tests of
    its task folders (in `tasks`) when `task` is too: it keeps its Harbor trials, so running it again reads them back and
    scores them, and no agent runs (ABC-433). The trials of a task whose tests changed are marked for them (`_unscore_harbor_trials`).
    So is a finished cell that still has trials so marked: its new tests gave them no score (a sandbox that would not start).
    `same_dataset`: the other hashes of today's `dataset` part, as 1.4.0 stored it (`_BARE_IN_1_4`); a cell with one is kept, and takes today's.
    `commit`: the one this run read the dataset's rows at, when it comes from the Hub: a finished cell keeps its own.

    Returns `({model: parts that changed}, the models that keep their trials, {model: what else to say of why}, the models
    whose cell was scored by tests nobody recorded, {model: the commit its cell is scored on})`. A cell with no stored hash (state from before this existed, or a file of
    another `CELLS_VERSION`) is kept as it is and takes today's. The order is what a crash can survive: the trial is wiped and saved, its Harbor trials set aside,
    and only then is the new hash stored; at any point before that the next run finds the old hash and does it again.
    """
    cells = Path(tuner.project_dir) / CELLS_FILE
    try:
        file = json.loads(cells.read_text())
        stored = file["cells"] if file["version"] == CELLS_VERSION else {}
    except (OSError, ValueError, KeyError, TypeError):
        stored = {}
    if not isinstance(stored, dict):
        stored = {}
    # A part the stored cell has none of is taken as it is today, as a cell with no hash at all is.
    was = lambda m, k, v: v if k == "dataset" and stored[m].get(k) in same_dataset else stored[m].get(k, v)  # noqa: E731
    changed = {m: [k for k, v in found.items() if was(m, k, v) != v] for m, found in fingerprints.items() if isinstance(stored.get(m), dict)}
    # A telling part alone is no change: only the way it is computed differs.
    changed = {m: parts for m, parts in changed.items() if set(parts) - {*_TELLING}}
    found = {m: _rescoring(stored[m], fingerprints[m], parts, tasks) for m, parts in changed.items()}
    kept, cannot = {m for m, (tests, _) in found.items() if tests is not None}, {m: why for m, (_, why) in found.items() if why}
    # Said as `tests` when no other file of the tasks changed.
    changed = {m: ["tests" if k == "files" and "tests" in parts and "task" not in parts else k for k in parts if k not in _TELLING] for m, parts in changed.items()}
    unscored = _unscored_harbor_cells(state_dir, ds_name) if any("tests" in parts for parts in fingerprints.values()) else set()
    for trial in tuner.oracle.trials.values():
        model = trial.hyperparameters.values.get("language_model")
        if model in unscored and model in fingerprints and model not in changed and trial.status == trial_module.TrialStatus.COMPLETED:
            changed[model], cannot[model] = ["tests"], "its changed tests have not scored all its trials"
            kept.add(model)
        if model in changed:
            # The score it holds is not this config's: no metrics to average into, so the rerun is a first run.
            trial.metrics, trial.score, trial.best_step = metrics_tracking.MetricsTracker(), None, 0
            trial.status, trial.message = trial_module.TrialStatus.INVALID, f"its {' and '.join(changed[model])} changed since it last ran"
            tuner.oracle._save_trial(trial)
    rerun = [m for m in changed if m not in kept]
    for model in rerun:
        _set_aside_harbor_trials(state_dir, ds_name, model)
    for model in kept:
        if tests := found.get(model, (None, None))[0]:
            _unscore_harbor_trials(state_dir, ds_name, model, tests)
    # `files` this run could not read stays as stored, so that the next run still compares it; a cell that runs again drops it.
    held = {m: {k: p[k] for k in ("files", "task", "tests", _UNRECORDED) if k in p} for m, p in stored.items() if m not in rerun and isinstance(p, dict)}
    # State from before files were hashed takes today's, but does not say which tests scored it.
    for trial in tuner.oracle.trials.values():
        model = trial.hyperparameters.values.get("language_model")
        if model in fingerprints and model not in rerun and "tests" in fingerprints[model] and "files" not in (stored.get(model) or {}):
            held.setdefault(model, {})[_UNRECORDED] = True
    # A cell not finished runs on today's rows, or on rows of a commit nobody knows: never on the one it was stored with.
    finished = {t.hyperparameters.values.get("language_model") for t in tuner.oracle.trials.values() if t.status == trial_module.TrialStatus.COMPLETED}
    commits = {m: (stored.get(m) or {}).get(_COMMIT) if m in finished else commit for m in fingerprints}
    commits = {m: said for m, said in commits.items() if said}
    stamped = {m: {**held.get(m, {}), **parts, **({_COMMIT: commits[m]} if m in commits else {})} for m, parts in fingerprints.items()}
    if {**stored, **stamped} != stored:
        # Written whole and put in place, so a crash leaves the file as it was or as it is now, never half.
        new = cells.with_suffix(".json.new")
        new.write_text(json.dumps({"version": CELLS_VERSION, "cells": {**stored, **stamped}}, indent=1))
        new.replace(cells)
    return changed, kept, cannot, {m for m, parts in stamped.items() if _UNRECORDED in parts}, commits


def _unscored_harbor_cells(state_dir: Path, ds_name: str) -> set[str]:
    """The models with a trial on `ds_name` that its task's changed tests have not scored (`UNSCORED`), as the log last says."""
    log, last = Path(state_dir) / "harbor" / TRIALS_LOG, {}
    for text in log.read_bytes().splitlines() if log.is_file() else []:
        with contextlib.suppress(ValueError):  # a line a crash cut short
            if isinstance(line := json.loads(text), dict) and line.get("dataset") == ds_name and line.get("row"):
                last[line.get("trial")] = line
    return {line.get("model") for line in last.values() if line.get("status") == UNSCORED}


def _unscore_harbor_trials(state_dir: Path, ds_name: str, model: str, tasks: set[str]) -> None:
    """Mark in `harbor/trials.jsonl` the answered trials a cell has of `tasks`, whose tests changed: the cell scores each again
    before it reads it back (`HarborTask._rescore`). The mark outlives a crash, and an older engine takes no such trial for an answer."""
    log, lines = Path(state_dir) / "harbor" / TRIALS_LOG, []
    for text in log.read_bytes().splitlines(keepends=True) if log.is_file() else []:
        with contextlib.suppress(ValueError):  # a line a crash cut short stays as it is
            line = json.loads(text)
            if isinstance(line, dict) and (line.get("dataset"), line.get("model"), line.get("status")) == (ds_name, model, "answered") and line.get("task") in tasks:
                text = (json.dumps({**line, "status": UNSCORED}) + "\n").encode()
        lines.append(text)
    if lines:
        new = log.with_suffix(".jsonl.new")
        new.write_bytes(b"".join(lines))
        new.replace(log)


def _set_aside_harbor_trials(state_dir: Path, ds_name: str, model: str) -> None:
    """Take a cell's lines out of `harbor/trials.jsonl` into an archive beside it: its answered trials are of the config it had (ABC-258)."""
    log = Path(state_dir) / "harbor" / TRIALS_LOG
    kept, aside = [], []
    for line in log.read_bytes().splitlines(keepends=True) if log.is_file() else []:
        try:
            cell = json.loads(line)
            ours = isinstance(cell, dict) and (cell.get("dataset"), cell.get("model")) == (ds_name, model)
        except ValueError:
            ours = False  # a line a crash cut short stays where it is
        (aside if ours else kept).append(line)
    if not aside:
        return
    stamp, n = int(log.stat().st_mtime), 0
    while (archive := log.with_suffix(f".{stamp}.{n}.jsonl" if n else f".{stamp}.jsonl")).exists():
        n += 1
    archive.write_bytes(b"".join(aside))
    kept_log = log.with_suffix(".jsonl.new")
    kept_log.write_bytes(b"".join(kept))
    kept_log.replace(log)


async def run_sweep(
    config_path: str,
    *,
    no_cache: bool = False,
    verbose: int = 0,
    state_dir: Path = DEFAULT_STATE_DIR,
    on_event: Callable[[dict], None] | None = None,
    on_sample: Callable[[dict], None] | None = None,
    samples_per_cell: int = 0,
    batch_size: int | None = None,
    mlflow_experiment: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_tags: dict | None = None,
) -> dict:
    """Run the full sweep and return the JSON-serializable result dict.

    `on_event`, when given, receives progress dicts as the sweep advances:
    `sweep_start` (models, datasets), `dataset_start`, `cell_stale` (a
    cached cell whose config changed, so it runs again: dataset, model,
    `changed` parts, `why`; before `dataset_resumed`), `dataset_resumed`
    (models already scored / queued for a retry, only when a previous
    attempt left state behind), `dataset_ready` (batches), `cell_build`
    (model, just before the cell's program is built), `cell_start`
    (model), `batch` (batch, batches_total, running reward; a Harbor cell
    sends a `trial` with the same fields as each row ends), `cell_end`
    (metrics), `dataset_end` (statuses per model) and `sweep_end` (what
    each model paid per token, `last_run_prices`, also in the result).
    Raising `SweepCancelled` from it aborts the sweep.

    `on_sample`, with `samples_per_cell > 0`, receives the first rows of each
    `(model, dataset)` cell as `{dataset, model, index, input, target,
    output}` — what the model was asked and what it answered, which the
    aggregate matrix throws away. Rows are numbered in dataset order, so the
    same `index` is the same row for every model.

    `mlflow_experiment`, when given (and observability is enabled), attaches
    an MLflow `Monitor` callback that logs each trial's evaluate metrics as
    one run of that experiment, tagged with `mlflow_tags`, the dataset and
    the model. Without it the framework still adds its default Monitor, which
    files metrics under an experiment named after the program.

    Programmatic entry point (e.g. for an API endpoint that needs the
    matrix without going through stdout). One `GridSearch` tuner
    runs per dataset over `Choice("language_model", ...)` — model is the
    only HP axis; the dataset is a fixed search context. Each tuner
    persists trial state under `<state_dir>/<dataset>/` (default
    `.open-arena`, override with `state_dir`), the same cache the CLI
    reads, and distinct `state_dir`s never collide.

    That cache is also what makes a sweep resumable: point a new call at
    the `state_dir` of an interrupted one (with `no_cache=False`, which is
    the default) and every cell that completed is skipped — its scores are
    read back from the trial — while the cells that failed or were in
    flight are re-run along with the ones never reached. Programs are only
    built for the cells that still have to run. See `_resume_grid`.

    The cells run in turn, model-major, on this event loop (`_run_cell`),
    each with a view of its dataset batched to the run's `batch_size` (else
    the dataset's own): the batch is what the framework sends at once. A
    Harbor cell is one batch, its rows' trials in a sliding window of the
    run's slots (`Slots`: its `batch_size`, else its evaluation's, else
    `HARBOR_TRIALS`), and runs on a thread of its own, started once the cell
    before it is built: every Harbor cell runs at once, sharing those slots
    (ABC-266). Stopped by `on_event`, the run lets its trials in flight
    finish and starts no other. A
    cell's program, with its own reward and metrics, is built as the cell
    starts and closed when its trial ends (the tuner's `Program.close`), so
    what it opens (an agent judge's sandbox, an A2A agent's client) lives for
    that one cell, and memory does not grow with the grid. Whatever a
    cancellation or an error left open is closed before the sweep returns.

    A cell that cannot give a score ends FAILED (or INVALID) with why, and the
    other cells still run: an agent whose MCP servers gave no tools, a cell
    none of whose rows got an answer (`_NoAnswerGuard`), any error raised
    while it ran. A row that alone got no answer scores 0 and the cell goes
    on. The result's rows carry each cell's `status`.

    Each cell is saved with a hash of the config it was computed from (its
    model's entry, its dataset's entry, its reward's entry, with the entries
    they name, as written: `_fingerprints`, in `<dataset>/cells.json`). A
    cell whose hash differs runs again, and `cell_stale` / a warning say why (a
    Harbor cell whose reward or metrics alone differ is scored again from its
    trials, with no agent run; so is one whose tasks' tests alone differ, when they
    run in a sandbox of their own);
    state with no hash is reused as it is. So does a cell whose dataset's local
    files (`local`, `folder`, Harbor task folders) hold something else now: their
    content, not their path, time or line endings.

    `no_cache=True` drops every per-dataset cache before starting — use
    it to redo cells the hash cannot tell changed (rows that changed behind a
    platform's or the Hub's name) or whose rows scored 0. It is also what makes a run un-resumable,
    so a resume must never set it.
    `verbose` is forwarded to `Program.evaluate` (0 silent,
    1 progress bar, 2 per-batch).
    """
    cfg = Config.load(config_path)
    written = _written(config_path)
    config_hash = file_digest(config_path)  # now, as the run reads it: another launch rewrites the file
    # What the sweep scores the models on: each dataset, or each dataset once per agent server that answers it. A
    # variant says where it came from in fields of its own, in every event, sample, row and MLflow run.
    variants = cfg.variants()
    origin = {name: {"source_dataset": source, "agent_server": server} for name, source, server in variants if server}
    trials = Path(state_dir) / "harbor" / TRIALS_LOG
    if no_cache and trials.is_file():
        # Starting over replays no Harbor trial of an earlier run either (ABC-258): its lines are set aside, kept.
        stamp, n = int(trials.stat().st_mtime), 0
        while (aside := trials.with_suffix(f".{stamp}.{n}.jsonl" if n else f".{stamp}.jsonl")).exists():
            n += 1  # two starts over in the same second: the earlier archive is never overwritten
        trials.rename(aside)
    # Events and samples come from the Harbor cells' threads too: one at a time.
    told = threading.Lock()

    def emit(event: dict) -> None:
        if on_event is not None:
            with told:
                on_event({**event, **origin.get(event.get("dataset"), {})})

    def sample(row: dict) -> None:
        with told:
            on_sample({**row, **origin.get(row["dataset"], {})})

    # One anonymous usage event, in the background (README "Telemetry"; off with ARENA_TELEMETRY=0).
    telemetry.capture_run(cfg)

    # The run's spend is litellm's price of each call: every model it may call
    # (the ones under test, the judges) is priced from the first source that
    # knows it, not only litellm's live table (lookups/prices.py).
    for entry in cfg.models.values():
        ensure_priced(entry.model, MODEL_TYPES[entry.type].litellm_mode)
    # What each model paid per token, from the calls it was billed for, by registry entry
    # (run_prices.py); a judge's calls count for the entry its model is built from.
    prices = RunPrices(judge_keys(cfg.judge_models()))

    # Optional process-wide reproducibility seed. `set_seed`
    # seeds both `numpy.random` and `random` — LM sampling temperature is
    # not affected (that's the provider's RNG).
    if cfg.seed is not None:
        synalinks.set_seed(int(cfg.seed))

    # Apply optional process-wide framework defaults BEFORE building any
    # rewards / programs, so reward specs that omit `language_model:` or
    # `embedding_model:` pick these up. The framework persists the identifier
    # into the framework's config file in the home folder as a side effect — that's the
    # library's documented behavior for string identifiers.
    if (default := cfg.default_language_model) is not None:
        named = cfg.evaluation.default_language_model
        if isinstance(default, synalinks.LanguageModel) and not cfg.lm_kwargs(named):
            # An `openrouter/` entry with no params is built with its routing (`Config._id`). Handed
            # over as that instance, the framework would rewrite its home config without a default
            # model; handed over as the id it is, the id is persisted as before, and the routing is
            # put on the model the framework builds from it.
            synalinks.set_default_language_model(cfg.model_id(named))
            built = synalinks.default_language_model()
            built.default_kwargs = with_provider_routing(built.model, built.default_kwargs)
        else:
            synalinks.set_default_language_model(default)
    if (default_embedding := cfg.default_embedding_model) is not None:
        named = cfg.evaluation.default_embedding_model
        if isinstance(default_embedding, synalinks.EmbeddingModel) and not cfg.lm_kwargs(named):
            default_embedding = cfg.model_id(named)  # an Ollama's, built for its address: handed over as the id it is, as before
        synalinks.set_default_embedding_model(default_embedding)
    # A default the framework holds (set above, or saved in its config and built on first use) is called where
    # `OLLAMA_API_BASE` says, as every other model the engine builds is.
    for held_by in (synalinks.default_language_model, synalinks.default_embedding_model):
        try:
            held = held_by()
        except Exception:  # noqa: BLE001 - a saved default that cannot be built fails the reward that falls back to it, as before, not every sweep
            continue
        if held is not None and held.api_base == OLLAMA_DEFAULT_BASE and (base := ollama_base(held.model)):  # only the framework's own fill-in: one a caller set is theirs
            held.api_base = base

    model_ids = cfg.language_models
    dataset_names = cfg.selected_dataset_names()
    emit(
        {
            "event": "sweep_start",
            "models": list(model_ids),
            "datasets": [name for name, _, _ in variants],
        }
    )
    if cfg.evaluation.agent_servers:
        for model in model_ids:
            if any(v is not None for v in cfg.models[model].params.values()):
                warnings.warn(f"{model}: its `params` are not sent to an agent server, which calls the model its own way")
    # Every dataset is built from the config parsed once above, each from its
    # flat entry (`Config.dataset_entry`: a registry entry's `config`, its
    # provider kwargs and templates, beside its kind block). Re-reading
    # the file per dataset is O(datasets × filesize) — for a 12 MB /
    # 450-dataset config (~21 s/parse) that alone added hours to startup.
    datasets = {
        n: load_dataset_from_config(
            {"datasets": {n: _beside(cfg.dataset_entry(n), Path(config_path).parent)}}, name=n, yaml_path=str(config_path)
        )
        for n in dataset_names
    }

    # Pre-resolve the global metric list so unknown identifiers fail fast,
    # before the first trial.
    global_metrics = await _metric_layout(cfg.metrics, context="metrics")

    # One `GridSearch` tuner per dataset — model is the only HP
    # axis, dataset is a fixed search context. Per-dataset `project_name`
    # partitions the trial cache so changing one dataset's config doesn't
    # invalidate the others.
    results = SweepResults(model_ids, [name for name, _, _ in variants], origin)
    digests: dict[str, str] = {}  # each local file's content, read once however many datasets read it
    # What is a dataset's alone, found once however many agent servers answer it: its files' hash, and a bad media file.
    hashed: dict[str, dict] = {}
    checked: dict[str, MediaError | None] = {}

    # Every dataset is prepared — tuner, programs, callbacks — before any
    # trial runs, so the grid can then be walked model by model: all of one
    # model's cells, then the next model's. Dataset-major would make a local
    # server reload every model for every dataset.
    prepared: list[dict] = []
    # Every program the sweep builds is closed by the end, however it ends: the tuner closes a cell's
    # program when its trial ends, and this `finally` closes the rest (cells a cancellation or an error
    # left unrun), with what they opened: an agent judge's sandbox, an A2A agent's client.
    # The billed calls count while the cells run, and only for this run: its hooks come off at the end.
    prices.start()
    try:
        for name, ds_name, server in variants:
            # `name` is what is scored and recorded, `ds_name` the dataset the config declares: the same without agent servers.
            emit({"event": "dataset_start", "dataset": name})
            ds = datasets[ds_name]
            gen_kwargs = cfg.generator_kwargs(ds_name)
            agent_cfg = cfg.resolved_agent(ds_name)
            kind = "agent_server" if server else cfg.dataset_kind(ds_name)
            # What each prediction holds: fails the run here, before any trial,
            # when returned inputs would clash with the answer's field names.
            block = {"model": gen_kwargs, "agent": agent_cfg}.get(kind)
            if kind == "tools":
                block = cfg.tools_kwargs(ds_name)
            if server:
                # As an `agent:` dataset: the answer's fields, and the run's `messages` beside them.
                block = {"schema": answer_schema(ds, gen_kwargs) or CHAT_MESSAGE_SCHEMA, "return_inputs": gen_kwargs.get("return_inputs")}
            answer, beside = answer_layout(ds, "agent" if server else kind, block)
            if server and "messages" in answer:
                raise ValueError(f"dataset {ds_name!r}: its output has a `messages` field, which holds the agent's steps: rename it")
            # A model that reasons natively at a level keeps its trace in `thinking` whether or not the
            # dataset asks for a chain of thought (`build_program`): it is left out of what the metrics
            # compare and the rewards read, as a chain of thought is, so a judge sees what it always saw.
            trace = kind == "model" and "thinking" not in answer + beside
            if trace:
                beside = [*beside, "thinking"]
            # A rule-based reward compares the fields the output template renders.
            target = template_keys(getattr(ds, "output_template", None))
            reward_spec = _scope_to_answer(cfg.reward_spec(ds_name), target)
            # A reward scoped to the target's fields already leaves the steps out, and the returned inputs with them.
            if server and ANSWER_FIELDS not in reward_spec:
                reward_spec = cfg.reward_spec(ds_name, agent_server=True)
            # Built per cell, as the metrics are: a program closes the reward it was compiled with (an agent
            # judge's sandbox), so one shared by the dataset's cells would be closed with the first.
            reward_spec = _leaving_out_trace(reward_spec) if trace else reward_spec
            reward_direction = cfg.reward_direction(ds_name)
            ds_metrics = _first_by_alias(
                await _metric_layout(cfg.dataset_metrics(ds_name), context=f"datasets.{ds_name}.metrics", target=target, beside=beside, trace=trace),
                global_metrics,
            )
            # `ds_metrics` (and its instances) is used only for the aliases /
            # directions / objectives metadata below. It must NOT be reused as the
            # per-model programs' metrics: operational metrics are stateful — each
            # binds to its program's LanguageModel on compile, and bind_program
            # OVERWRITES the previous binding — so a single instance shared across
            # the per-model programs ends up bound to the LAST model only, and every
            # other model's trial then reads that LM's counters and records zero ops
            # (tokens/latency/cost). Each program gets its own freshly-instantiated
            # set instead (below).

            # `programs` is filled *after* the tuner exists: on a resume the
            # tuner's reloaded trials say which cells are already scored, and
            # building a program is real work (an agent dataset opens every MCP
            # server it declares). kt's HP-discovery call and every real trial
            # then resolve `hypermodel(hp)` to a pre-built Program by lookup —
            # no async acrobatics inside a sync callback.
            programs: dict[str, synalinks.Program] = {}
            # Why a cell's program could not be built (an agent's MCP servers gave
            # no tools): raised in that cell's trial, so it fails alone.
            broken: dict[str, Exception] = {}

            def hypermodel(hp, programs=programs, broken=broken):
                # kt's discovery probe calls this once at tuner construction, before
                # any program exists, and discards the result; every real trial
                # then resolves to a pre-built program.
                model = hp.Choice("language_model", values=model_ids)
                if model in broken:
                    raise broken[model]
                return programs.get(model)

            objectives = [synalinks.tuners.Objective("reward", direction=reward_direction)]
            objective_axes = [("reward", reward_direction)]
            costs = _names_of(COST_METRICS, cfg.dataset_metrics(ds_name), cfg.metrics)
            for alias, _, direction, is_obj, _ in ds_metrics:
                if is_obj:
                    objective_axes.append((alias, direction))
                    # The tuner adds its objectives up, and an unknown cost is no number. A grid runs every model whatever
                    # they say, so a cost is only an axis of the frontier, which leaves out a model without one.
                    if alias not in costs:
                        objectives.append(synalinks.tuners.Objective(alias, direction=direction))

            tuner = synalinks.tuners.GridSearch(
                hypermodel,
                objective=objectives if len(objectives) > 1 else objectives[0],
                max_trials=len(model_ids),
                directory=str(state_dir),
                project_name=name,
                overwrite=no_cache,
                # kt gives up after 3 failures in a row, raising out of the sweep,
                # which would cost the whole matrix and every other dataset. A cell
                # that failed is a result too (`SweepResults.read` records it,
                # a resume runs it again), so the limit is never reached: the run
                # reports every failure instead.
                max_consecutive_failed_trials=sys.maxsize,
            )
            # `overwrite=no_cache` above wiped the project when the caller asked
            # for a clean run; otherwise the tuner has just reloaded whatever the
            # previous attempt left behind, and this decides what is left to do.
            # A cell cached under another config (its model, dataset or reward changed) runs again: said, a line each.
            if ds_name not in hashed:
                try:
                    hashed[ds_name] = ds.files_parts(digests, skip=state_dir)
                except OSError as e:
                    hashed[ds_name] = {}  # `_follow_config` keeps what each cell was stored with
                    warnings.warn(f"{ds_name}: {e}, so a change to its files is not noticed by this run")
            fingerprints = _fingerprints(written, ds_name, model_ids, hashed[ds_name], server)
            same = {_fingerprints(written, ds_name, model_ids[:1], bare=bare)[model_ids[0]]["dataset"] for bare in _BARE_IN_1_4}
            changed, kept, notes, unrecorded, commits = _follow_config(
                tuner, fingerprints, Path(state_dir), name, getattr(ds, "path", None), same, getattr(ds, "commit", None)
            )
            for model, parts in changed.items():
                since = f"its {' and '.join(parts)} changed since it last ran"
                if model in kept:
                    since = notes.get(model, since)
                    then = "it is scored again from its Harbor trials, with no agent run" + ("" if model in notes else " (a row with no answer there runs)")
                else:
                    then = "it runs again (not served from the cache)" + (f": {notes[model]}" if model in notes else "")
                why = f"{name} · {model}: {since}, so {then}"
                warnings.warn(why)
                emit({"event": "cell_stale", "dataset": name, "model": model, "changed": parts, "why": why})
            scored, retrying = _resume_grid(tuner.oracle, model_ids)
            pending = [m for m in model_ids if m not in scored]
            if scored or retrying:
                emit(
                    {
                        "event": "dataset_resumed",
                        "dataset": name,
                        "scored": scored,
                        "retrying": retrying,
                    }
                )

            async def build(
                model_id, name=name, ds_name=ds_name, server=server, ds=ds, kind=kind, agent_cfg=agent_cfg, gen_kwargs=gen_kwargs,
                reward_spec=reward_spec, target=target, beside=beside, trace=trace, programs=programs, broken=broken,
            ):
                """Build the cell's program, as the cell starts: one cell's program (and its judge's sandbox) is open at a time."""
                # No Ollama at the model's address fails the cell at once, saying so, not after every row's retries.
                # A Harbor agent calls the model from its sandbox, where the address may mean another machine.
                if kind not in ("a2a", "harbor", "agent_server") and (down := await ollama_down(cfg.model_id(model_id))):
                    broken[model_id] = keras_tuner.errors.FailedTrialError(down)
                    return
                # What this builds is its to close until a program holds it: a build that fails or is
                # cancelled, or a metric an alias of the dataset's overrides, would otherwise leave an
                # agent judge's sandbox open.
                owned: list = []
                try:
                    # Fresh, per-model metric instances (see note above): each program's
                    # operational metrics must bind to that program's own LanguageModel.
                    # Registered as each is built, so a later one that fails still lets these be closed.
                    ours = _instantiate_metrics(cfg.dataset_metrics(ds_name), context=f"datasets.{ds_name}.metrics", target=target, beside=beside, trace=trace, owned=owned)
                    theirs = _instantiate_metrics(cfg.metrics, context="metrics", target=target, beside=beside, trace=trace, owned=owned)
                    model_metrics = [m for _, m, _, _ in _first_by_alias(ours, theirs)]
                    reward = get_reward(reward_spec)
                    owned.append(reward)
                    lm_kwargs = cfg.lm_kwargs(model_id)
                    # The axis names the model (a registry entry); the program calls its id.
                    calls = cfg.model_id(model_id)
                    if kind == "a2a":
                        # The axis names the agent itself; there is no model id to call.
                        programs[model_id] = await build_a2a(
                            model_id, ds, cfg.a2a_connection(model_id), reward,
                            metrics=model_metrics or None,
                        )
                    elif kind == "agent_server":
                        # The axis names the model; the agent the variant names calls it, with keys of its own.
                        try:
                            programs[model_id] = await build_agent_server(
                                server, ds, cfg.agent_server_connection(server), reward, metrics=model_metrics or None,
                                model_id=calls, model_name=model_id, generator=gen_kwargs,
                            )
                        except AgentServerUnavailable as e:
                            broken[model_id] = keras_tuner.errors.FailedTrialError(str(e))
                            await _release(owned)
                            return
                    elif kind == "harbor":
                        # Each row asked of a Harbor agent in a sandbox; the environments' folders were copied beside the run's config.
                        # The reward goes along, serialized into a generated task's default tests/ (it scores here, on the arena's side).
                        spec = {**cfg.harbor_spec(ds_name), "dataset": ds_name, "reward": cfg.reward_spec(ds_name), "reward_name": cfg.datasets[ds_name].reward}
                        if spec.get("tasks"):
                            # Each task scored by the arena's reward system lists its rewards in tests/rewards.yaml: read and resolved once.
                            from openarena.datasets.harbor_tasks_dataset import task_folders
                            from openarena.programs.harbor_program import task_reward

                            entry = _beside(cfg.dataset_entry(ds_name), Path(config_path).parent)
                            spec["task_rewards"] = {
                                folder.name: scoring
                                for folder in task_folders(entry["path"], entry.get("tasks"))
                                if (scoring := task_reward(folder, cfg._resolve)) is not None
                            }
                        programs[model_id] = await build_harbor(
                            calls, ds, spec, reward,
                            metrics=model_metrics or None,
                            contexts=Path(config_path).parent / "environments",
                            work_dir=Path(state_dir) / "harbor",
                            lm_kwargs=lm_kwargs,
                            model_name=model_id,
                        )
                    elif kind == "embedding":
                        programs[model_id] = await build_embedding(
                            calls, ds, cfg.embedding_kwargs(ds_name), reward,
                            metrics=model_metrics or None, lm_kwargs=lm_kwargs,
                        )
                    elif kind == "tools":
                        programs[model_id] = await build_tools(
                            calls, ds, cfg.tools_kwargs(ds_name), reward,
                            metrics=model_metrics or None, lm_kwargs=lm_kwargs,
                        )
                    elif agent_cfg is not None:
                        # A server that is down fails this cell, not the run: the trial raises it.
                        try:
                            programs[model_id] = await build_agent(
                                calls,
                                ds,
                                agent_cfg,
                                reward,
                                metrics=model_metrics or None,
                                lm_kwargs=lm_kwargs,
                            )
                        except McpToolsUnavailable as e:
                            broken[model_id] = e
                            await _release(owned)
                            return
                    else:
                        programs[model_id] = await build_program(
                            calls,
                            ds,
                            gen_kwargs,
                            reward,
                            metrics=model_metrics or None,
                            lm_kwargs=lm_kwargs,
                        )
                    try:
                        bound_prompts(programs[model_id])
                    except RenderError as e:
                        broken[model_id] = keras_tuner.errors.FailedTrialError(f"dataset '{ds_name}': {e}")
                        await programs.pop(model_id).close()
                        await _release(owned)
                        return
                    if on_sample is not None and samples_per_cell > 0:
                        _tee_samples(
                            programs[model_id],
                            lambda row, d=name, m=model_id: sample(
                                {**row, "dataset": d, "model": m}
                            ),
                            limit=samples_per_cell,
                        )
                except BaseException:
                    await _release(owned)
                    raise
                # `compile` keeps the reward and clones each metric: the program holds the reward and the
                # clones, so the metrics built here are closed now (one an alias overrode included). A
                # clone that shares its original's wrapped callable keeps it open.
                await _release(_not_held(owned, reward, programs.get(model_id)))

            batches_total = _num_batches(ds)
            if batches_total == 0:
                # A dataset with no rows fails each of its cells before anything is built (`run_cell` builds no model
                # that is `broken`): said with its name, where the framework would name an object at an address, and
                # with no program to close (only a trial closes one). One exception per model: a raised one keeps its trace.
                where = getattr(ds, "path", None)
                why = (
                    f"dataset '{ds_name}' has no rows within its limit 0: raise its limit"
                    if getattr(ds, "limit", None) == 0
                    else f"dataset '{ds_name}' has no rows: check " + (f"its path '{where}'" if where else "its source")
                )
                broken.update({m: keras_tuner.errors.FailedTrialError(why) for m in model_ids})
            elif pending:
                # A bad image or audio file would end its cell at that row, with the rows before it paid for (ABC-360).
                if ds_name not in checked:
                    try:
                        ds.check_media()
                        checked[ds_name] = None
                    except MediaError as e:
                        checked[ds_name] = e
                if (bad := checked[ds_name]) is not None:
                    broken.update({m: keras_tuner.errors.FailedTrialError(f"dataset '{ds_name}', {bad}") for m in pending})
            emit(
                {
                    "event": "dataset_ready",
                    "dataset": name,
                    "batches_total": batches_total,
                }
            )

            results.latency[name] = _names_of(LATENCY, cfg.dataset_metrics(ds_name), cfg.metrics)
            results.scales[name] = {alias: scale for alias, *_, scale in ds_metrics}
            prepared.append(
                {
                    "name": name,
                    "kind": kind,
                    "ds": ds,
                    "tuner": tuner,
                    "pending": pending,
                    "retrying": retrying,
                    "ds_metrics": ds_metrics,
                    "reward_direction": reward_direction,
                    "reward_version": _reward_version(written, ds_name, model_ids[0]),
                    "only_kept": kept & {*notes},  # finished cells, taken back for their unscored trials alone
                    "verifier_versions": {m: content_hash(sorted(tests.items())) for m in model_ids if m not in unrecorded} if (tests := hashed[ds_name].get("tests")) else {},
                    "dataset_revisions": commits,
                    "objectives": objective_axes,
                    "programs": programs,
                    "broken": broken,
                    "build": build,
                }
            )

        # One trial per pending cell, issued up front (`_hand_out`), then the
        # cells in turn, model-major; a dataset is viewed per cell so each cell
        # gets its own batch size.
        active = [item for item in prepared if item["pending"]]
        work: list[dict] = []
        for item in active:
            tuner = item["tuner"]
            tuner.on_search_begin()
            _hand_out(
                tuner.oracle, [m for m in item["pending"] if m not in item["retrying"]]
            )
            for n in range(len(item["pending"])):
                trial = tuner.oracle.create_trial(f"{tuner.tuner_id}/{n}")
                if trial.status != trial_module.TrialStatus.RUNNING:
                    break
                # A retried trial from the queue may be one of another search space (as `_resume_grid` skips): no model, no cell.
                if (model := trial.hyperparameters.values.get("language_model")) is None:
                    continue
                work.append({"item": item, "trial": trial, "model": model})
        work.sort(key=lambda c: (model_ids.index(c["model"]), prepared.index(c["item"])))
        # A Harbor run's trial slots, shared by its cells: its `batch_size`, else its evaluation's, else `HARBOR_TRIALS`.
        slots = Slots(batch_size or cfg.batch_size or HARBOR_TRIALS)

        async def run_cell(cell: dict, ready: threading.Event | None = None) -> None:
            """Build the cell and run it; `ready` is set once it is built (or could not be)."""
            item, model_id = cell["item"], cell["model"]
            harbor = item["kind"] == "harbor"
            view = copy.copy(item["ds"])
            # A Harbor cell is one batch, its trials in the run's slots. Elsewhere the run's `batch_size` (else its
            # evaluation's) overrides the dataset's own; with neither, one row.
            view.batch_size = None if harbor else batch_size or cfg.batch_size or view.batch_size or 1
            rows = copy.copy(item["ds"])
            rows.batch_size = 1
            total = _num_batches(rows if harbor else view)
            # The trace destinations' hook, on the program and its judges: idle outside `use_tracing`.
            callbacks = [OtelCallback(), _ProgressCallback(emit, item["name"], model_id, view, per_batch=not harbor, latency=results.latency[item["name"]])]
            if verbose:
                callbacks.append(_ProgressBar())
            monitor = None
            try:
                # Built as the cell starts, not with the grid: a program and what it opens live for one cell.
                # Announced first, built or not: what the caller sets process-wide (its MLflow experiment) is fixed in
                # each module as it is built.
                emit({"event": "cell_build", "dataset": item["name"], "model": model_id})
                if model_id not in item["programs"] and model_id not in item["broken"]:
                    await item["build"](model_id)
                # A cell none of whose rows got an answer fails, ahead of the progress callback's `cell_end`.
                # A cell whose program could not be built has no program: its trial raises why.
                if (program := item["programs"].get(model_id)) is not None:
                    callbacks.insert(0, no_answer_guard(program) or _NoAnswerGuard(program))
                    for task in harbor_tasks(program):
                        task.slots, task.on_trial = slots, _trial_events(task, emit, item["name"], model_id, total, slots)
                        task.only_kept = model_id in item["only_kept"]
                # The billed calls of the cell's model and of its judges, for what each paid per token.
                if (watch := prices.callback(model_id, item["kind"])) is not None:
                    callbacks.append(watch)
                if mlflow_experiment and synalinks.is_observability_enabled():
                    monitor = _RunMonitor(
                        mlflow_experiment,
                        mlflow_tracking_uri,
                        item["name"],
                        model_id,
                        {**(mlflow_tags or {}), **origin.get(item["name"], {})},
                        on_event=emit,
                    )
                    callbacks.append(monitor)
                emit(
                    {
                        "event": "cell_start",
                        "dataset": item["name"],
                        "model": model_id,
                        "batches_total": total,
                    }
                )
            except SweepCancelled as e:
                if not harbor:
                    raise
                # Stopped while the run's other Harbor cells have trials in flight: those finish first.
                slots.stop(e)
                if ready is not None:
                    ready.set()
                await slots.drained()
                raise
            finally:
                if ready is not None:
                    ready.set()
            # The models an agent server's replies named, kept with the cell once it completes.
            answering = getattr(item["programs"].get(model_id), "_arena_agent_server_module", None)
            note = None if answering is None else lambda: json.dumps({"answered_by": sorted(answering.answered_by)})
            try:
                # The view's own batch size, for the callbacks to log: `evaluate()` says 32 when it is not told.
                await _run_cell(
                    item["tuner"], cell["trial"], note, x=view, batch_size=view.batch_size, verbose=verbose, callbacks=callbacks
                )
            finally:
                if monitor is not None:
                    monitor.close_open_run()

        async def in_turn(cell: dict, ready: threading.Event | None = None) -> None:
            await run_cell(cell, ready)
            # The tuner closed the cell's program when its trial ended; let it go.
            cell["item"]["programs"].pop(cell["model"], None)

        # The cells in turn, model-major, on this loop; a Harbor cell on a thread of its own, the next cell started
        # once it is built (builds stay one at a time, as the caller's setup lock expects): every Harbor cell runs at once.
        threads: list[asyncio.Future] = []
        try:
            for cell in work:
                if cell["item"]["kind"] != "harbor":
                    await in_turn(cell)
                    continue
                ready = threading.Event()
                threads.append(asyncio.ensure_future(_on_own_thread(
                    functools.partial(in_turn, cell, ready), f"harbor {cell['item']['name']} {cell['model']}"
                )))
                while not ready.is_set() and not threads[-1].done():
                    await asyncio.sleep(0.01)
                if threads[-1].done():
                    threads[-1].result()  # raises what stopped it
            await asyncio.gather(*threads)
            # A stop no waiting row raised (it came with the last rows, each already in a slot) stops the sweep too.
            await slots.drained()
        except SweepCancelled as e:
            # Stopped (a drain, a cancel): the Harbor cells' trials in flight finish, and none starts.
            slots.stop(e)
            await asyncio.gather(*threads, return_exceptions=True)
            raise
        finally:
            for thread in threads:
                thread.cancel()
            await asyncio.gather(*threads, return_exceptions=True)
        for item in active:
            item["tuner"].on_search_end()
    finally:
        prices.stop()
        for item in prepared:
            for program in item["programs"].values():
                await program.close()

    for item in prepared:
        ds_name = item["name"]
        results.read(
            ds_name,
            item["tuner"].oracle,
            [(alias, direction) for alias, _, direction, _, _ in item["ds_metrics"]],
            item["reward_direction"],
            item["objectives"],
            item["reward_version"],
            item["verifier_versions"],
            item["dataset_revisions"],
        )
        emit(
            {
                "event": "dataset_end",
                "dataset": ds_name,
                "statuses": {m: results.status(m, ds_name) for m in model_ids},
                "rewards": {m: results.value(m, ds_name) for m in model_ids},
                # Why a cell failed, so the run can say it rather than only that it did.
                "errors": results.errors[ds_name],
            }
        )

    # Off the event loop: a host's price ratio may wait on OpenRouter.
    last_run_prices = await asyncio.to_thread(prices.estimates)
    emit({"event": "sweep_end", "last_run_prices": last_run_prices})
    finished_at = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    meta = {**results.meta(config_path), "config_hash": config_hash, "finished_at": finished_at}
    return {"meta": meta, "rows": results.rows(), "last_run_prices": last_run_prices}


# Wrapped here, after its definition, so the decorator is not a line beside the code that other changes add before it.
run_sweep = _restoring_framework_defaults(run_sweep)
