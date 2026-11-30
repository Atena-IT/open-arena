# License Apache 2.0: (c) 2026 Atena-Reply

"""A Harbor trial's ATIF trajectory as GenAI spans, under the trial's span in MLflow and in the trace destinations.

The agent runs in a sandbox and calls its model itself, so no module call of
the engine sees its steps: they come back as Harbor's ATIF trajectory. After
each trial, `trace_trial` turns it into OpenTelemetry GenAI spans (design: ABC-253) and writes them twice, once
each under the `HarborTask` call's own span:

    invoke_agent <agent>          the trial: agent, version, model, rewards, totals
      chat <model>                an agent step: tokens, cost, reasoning, the calls it asked for
      execute_tool <tool>         a call of that step: its arguments, its observation
        invoke_agent <subagent>   a subagent the call ran, the same inside

- MLflow, through its client, as a child of the Monitor's span: the trial's
  trace is still open in the process, so the spans join it and its experiment.
- The trace destinations (`hooks.otel`), as children of the OtelHook's span,
  with the same attributes the hook writes (`gen_ai.*`, the run's, the cost's).

A cost sits on one level only, as MLflow and Datadog sum a trace's spans: on the
steps when they have metrics, else on the trial span (Harbor's totals; Hermes
records none per step). Secrets the run handed the sandbox are masked in every
string, whatever `ARENA_TRACE_CONTENT` says, and each content attribute is cut
to `CONTENT_BUDGET`. Times are ATIF's: a step is stamped once, so a `chat` span
runs from the previous step to its own and a tool call has no length.
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from harbor.models.trajectories.trajectory import Trajectory
from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from openarena.hooks import otel

log = logging.getLogger("uvicorn.error")

# Bytes per content attribute; the trial's folder keeps the whole trajectory.
CONTENT_BUDGET = 16 * 1024
# Environment variables whose values are secrets, by name; shorter values are left alone (they would mask ordinary words).
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|CREDENTIAL|AUTH|DSN", re.I)
# The password of a URL's userinfo (`postgres://user:password@host/db`), under whatever name the URL is.
_URL_PASSWORD = re.compile(r"[a-z][a-z0-9+.-]*://[^/:@\s]*:([^@\s]+)@", re.I)
_SECRET_MIN = 8
MASK = "***"


@dataclass
class SpanSpec:
    """One span to write, whoever writes it: the GenAI operation, the times, the parent (an index; None is the trial's span)."""

    op: str
    name: str
    start_ns: int
    end_ns: int
    parent: int | None
    attributes: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    # synalinks' usage keys (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cost`), as `hooks.otel` reads them.
    usage: dict[str, Any] | None = None
    # Already masked and cut: a chat's messages ({role, parts}), a tool's arguments and result, an agent's input and answer.
    inputs: Any = None
    outputs: Any = None
    error: str | None = None


def secrets_of(*variables: dict[str, str] | None) -> list[str]:
    """The values to mask, longest first, from `variables` (the agent's `agent_env`, the environment's `env`) and the
    deployment's environment: a value whose name says secret (`_SECRET_NAME`), and the password of any URL's userinfo.

    A path or an id under an ordinary name stays readable. Left visible: a secret under an ordinary name that is not
    a URL's password, and a value shorter than `_SECRET_MIN`.
    """
    named = [os.environ, *(v or {} for v in variables)]
    pairs = [(k, v) for env in named for k, v in env.items() if isinstance(v, str)]
    values = {v for k, v in pairs if _SECRET_NAME.search(k)}
    values |= {m for _, v in pairs for m in _URL_PASSWORD.findall(v)}
    return sorted((v for v in values if len(v) >= _SECRET_MIN), key=len, reverse=True)


class _Cleaner:
    """Masks the secrets in a string, and cuts it to a byte budget."""

    def __init__(self, secrets: list[str]):
        self.secrets = secrets

    def mask(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, MASK)
        return text

    def __call__(self, value: Any, budget: int = CONTENT_BUDGET) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        return _cut(self.mask(text), budget)


def _cut(text: str, budget: int) -> str:
    raw = text.encode()
    if len(raw) <= budget:
        return text
    return raw[:budget].decode(errors="ignore") + f"...[cut {len(raw) - budget} bytes]"


_TEXT_KEYS = ("content", "response", "arguments")


def _fit(messages: list[dict], budget: int = CONTENT_BUDGET) -> list[dict]:
    """`messages` whose JSON stays within about `budget`: when they do not fit, each text gets an equal share."""
    if len(json.dumps(messages).encode()) <= budget:
        return messages
    texts = sum(isinstance(part.get(k), str) for m in messages for part in m["parts"] for k in _TEXT_KEYS)
    bare = [{**m, "parts": [{**part, **{k: "" for k in _TEXT_KEYS if isinstance(part.get(k), str)}} for part in m["parts"]]} for m in messages]
    share = max(budget - len(json.dumps(bare).encode()), 0) // max(1, texts)
    return [
        {**m, "parts": [{**part, **{k: _cut(part[k], share) for k in _TEXT_KEYS if isinstance(part.get(k), str)}} for part in m["parts"]]}
        for m in messages
    ]


def _text(message) -> str:
    """An ATIF message as text: a multimodal one keeps its text and the kind of each image or clip."""
    if isinstance(message, str):
        return message
    return "\n".join(
        part.text
        if getattr(part, "type", None) == "text" and part.text
        else f"[{getattr(part, 'type', 'part')}]"
        for part in message or []
    )


def _ns(stamp: str | None) -> int | None:
    if not stamp:
        return None
    return int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1e9)


def _usage(metrics) -> dict[str, Any] | None:
    if metrics is None:
        return None
    usage = {
        "input_tokens": metrics.prompt_tokens,
        "output_tokens": metrics.completion_tokens,
        "cache_read_input_tokens": metrics.cached_tokens,
        "cost": metrics.cost_usd,
    }
    usage = {k: v for k, v in usage.items() if v is not None}
    return usage or None


def has_step_metrics(trajectory: Trajectory) -> bool:
    """Whether any agent step, a subagent's included, recorded tokens or cost."""
    return any(_usage(s.metrics) for s in trajectory.steps) or any(
        has_step_metrics(t) for t in trajectory.subagent_trajectories or []
    )


class _Builder:
    def __init__(self, clean: _Cleaner, root: Trajectory, agent_dir: Path | None):
        self.clean = clean
        self.specs: list[SpanSpec] = []
        self.embedded = {
            t.trajectory_id: t
            for t in root.subagent_trajectories or []
            if t.trajectory_id
        }
        self.agent_dir = agent_dir

    def add(self, spec: SpanSpec) -> int:
        self.specs.append(spec)
        return len(self.specs) - 1

    def subagent(self, ref) -> Trajectory | None:
        if ref.trajectory_id and ref.trajectory_id in self.embedded:
            return self.embedded[ref.trajectory_id]
        if ref.trajectory_path and self.agent_dir is not None:
            path = self.agent_dir / ref.trajectory_path
            if path.is_file():
                try:
                    return Trajectory.model_validate(json.loads(path.read_text()))
                except Exception:  # noqa: BLE001 - a subagent's file that does not parse is left out, the rest is traced
                    return None
        return None

    def agent(
        self,
        trajectory: Trajectory,
        parent: int | None,
        start: int,
        end: int,
        attributes: dict,
    ) -> int:
        """The agent span of `trajectory` and everything below it."""
        a = trajectory.agent
        steps = [s for s in trajectory.steps if not s.is_copied_context]
        user = [self.clean(_text(s.message)) for s in steps if s.source == "user"]
        attrs = {
            "gen_ai.agent.name": a.name,
            "gen_ai.agent.version": a.version,
            **(
                {"gen_ai.agent.id": trajectory.trajectory_id}
                if trajectory.trajectory_id
                else {}
            ),
            **(
                {"gen_ai.conversation.id": trajectory.session_id}
                if trajectory.session_id
                else {}
            ),
            "arena.atif.schema_version": trajectory.schema_version,
            "arena.atif.timing": "approximate",
            **attributes,
        }
        me = self.add(
            SpanSpec(
                "invoke_agent",
                f"invoke_agent {a.name}",
                start,
                end,
                parent,
                attrs,
                model=a.model_name,
                inputs=user[0] if user else None,
            )
        )
        # A turn of its own for each user message after the agent acted, when there is more than one.
        turns, current = [], []
        for step in steps:
            if step.source == "user" and any(s.source == "agent" for s in current):
                turns.append(current)
                current = []
            current.append(step)
        turns.append(current)
        previous = start
        for n, turn in enumerate(turns, 1):
            under = me
            if len(turns) > 1:
                first = _ns(turn[0].timestamp) or previous
                last = max([_ns(s.timestamp) or first for s in turn] + [first])
                under = self.add(
                    SpanSpec(
                        "invoke_agent",
                        f"invoke_agent {a.name}",
                        first,
                        last,
                        me,
                        {"gen_ai.agent.name": a.name, "arena.atif.turn": n},
                        model=a.model_name,
                    )
                )
            previous = self.steps(trajectory, turn, under, previous)
        return me

    def steps(self, trajectory: Trajectory, steps, parent: int, previous: int) -> int:
        """The spans of `steps` under `parent`; the time the last one ended."""
        pending: list[
            dict
        ] = []  # what the model is told next: user and system messages, the last calls' results
        system: list[str] = []
        for step in steps:
            at = _ns(step.timestamp) or previous
            if step.source == "system":
                system.append(self.clean(_text(step.message)))
            elif step.source == "user":
                pending.append(
                    {
                        "role": "user",
                        "parts": [
                            {"type": "text", "content": self.clean(_text(step.message))}
                        ],
                    }
                )
            else:
                pending = self.agent_step(
                    trajectory, step, parent, previous, at, pending, system
                )
                system = []
            previous = max(previous, at)
        return previous

    def agent_step(
        self, trajectory, step, parent, previous, at, pending, system
    ) -> list[dict]:
        ids = {"arena.atif.step_id": step.step_id}
        calls = step.tool_calls or []
        if step.llm_call_count != 0:
            model = step.model_name or trajectory.agent.model_name
            parts = []
            if step.reasoning_content:
                parts.append(
                    {"type": "reasoning", "content": self.clean(step.reasoning_content)}
                )
            if text := _text(step.message):
                parts.append({"type": "text", "content": self.clean(text)})
            parts += [
                {
                    "type": "tool_call",
                    "id": c.tool_call_id,
                    "name": c.function_name,
                    "arguments": self.clean(c.arguments),
                }
                for c in calls
            ]
            attrs = dict(ids)
            if step.llm_call_count and step.llm_call_count > 1:
                attrs["arena.atif.llm_call_count"] = step.llm_call_count
            inputs = [
                {"role": "system", "parts": [{"type": "text", "content": t}]}
                for t in system
            ] + pending
            self.add(
                SpanSpec(
                    "chat",
                    f"chat {model}",
                    previous,
                    at,
                    parent,
                    attrs,
                    model=model,
                    usage=_usage(step.metrics),
                    inputs=_fit(inputs),
                    outputs=_fit([{"role": "assistant", "parts": parts}]),
                )
            )
        results = {
            r.source_call_id: r
            for r in (step.observation.results if step.observation else [])
        }
        told = []
        for call in calls:
            result = results.get(call.tool_call_id)
            # Masked, and cut once: on the call's span to the budget, in the next chat's input to its share (`_fit`).
            content = (
                self.clean.mask(_text(result.content))
                if result is not None and result.content is not None
                else None
            )
            me = self.add(
                SpanSpec(
                    "execute_tool",
                    f"execute_tool {call.function_name}",
                    at,
                    at,
                    parent,
                    {
                        **ids,
                        "gen_ai.tool.name": call.function_name,
                        "gen_ai.tool.call.id": call.tool_call_id,
                        "gen_ai.tool.type": "function",
                    },
                    inputs=self.clean(call.arguments),
                    outputs=_cut(content, CONTENT_BUDGET) if content is not None else None,
                )
            )
            for ref in (
                (result.subagent_trajectory_ref or []) if result is not None else []
            ):
                if (sub := self.subagent(ref)) is not None:
                    times = [t for s in sub.steps if (t := _ns(s.timestamp))]
                    self.agent(
                        sub, me, min(times, default=at), max(times, default=at), {}
                    )
            if content is not None:
                told.append(
                    {
                        "role": "tool",
                        "parts": [
                            {
                                "type": "tool_call_response",
                                "id": call.tool_call_id,
                                "response": content,
                            }
                        ],
                    }
                )
        return told


def trajectory_spans(
    trajectory: Trajectory,
    *,
    started_ns: int | None = None,
    finished_ns: int | None = None,
    totals: dict[str, Any] | None = None,
    secrets: list[str] | None = None,
    error: str | None = None,
    answer: str | None = None,
    attributes: dict[str, Any] | None = None,
    agent_dir: Path | None = None,
) -> list[SpanSpec]:
    """The spans of a trial's trajectory, the trial's `invoke_agent` first; pure.

    `totals` is Harbor's count for the trial (synalinks' usage keys): the trial
    span's usage and cost when no step recorded any, else `arena.trial.*`
    attributes only, so no cost is counted twice.
    """
    clean = _Cleaner(secrets or [])
    times = [t for s in trajectory.steps if (t := _ns(s.timestamp))]
    start = started_ns or min(times, default=0)
    end = max(finished_ns or 0, max(times, default=start), start)
    builder = _Builder(clean, trajectory, agent_dir)
    root = builder.agent(trajectory, None, start, end, dict(attributes or {}))
    spec = builder.specs[root]
    spec.outputs = clean(answer) if answer else None
    spec.error = clean.mask(error) if error else None
    totals = {k: v for k, v in (totals or {}).items() if v is not None}
    if totals and not has_step_metrics(trajectory):
        spec.usage = totals
    else:
        spec.attributes |= {
            f"arena.trial.{'cost_usd' if k == 'cost' else k}": v
            for k, v in totals.items()
        }
    return builder.specs


# -- the writers --------------------------------------------------------------------

_MLFLOW_TYPES = {"invoke_agent": "AGENT", "chat": "CHAT_MODEL", "execute_tool": "TOOL"}


def _model_attributes(model: str | None) -> dict[str, Any]:
    if not model:
        return {}
    attributes = {"gen_ai.request.model": model, "gen_ai.response.model": model}
    if "/" in model:
        provider = model.split("/")[0]
        attributes |= {"gen_ai.provider.name": provider, "gen_ai.system": provider}
    return attributes


def _content(spec: SpanSpec) -> dict[str, Any]:
    """The content attributes of the GenAI conventions, as `hooks.otel` writes a module call's."""
    if spec.op == "execute_tool":
        out = {"gen_ai.tool.call.arguments": spec.inputs}
        return out | (
            {"gen_ai.tool.call.result": spec.outputs}
            if spec.outputs is not None
            else {}
        )
    if spec.op == "chat":
        system = [m for m in spec.inputs or [] if m["role"] == "system"]
        out = {
            "gen_ai.input.messages": json.dumps(
                [m for m in spec.inputs or [] if m["role"] != "system"]
            ),
            "gen_ai.output.messages": json.dumps(spec.outputs or []),
        }
        if system:
            out["gen_ai.system_instructions"] = json.dumps(
                [p for m in system for p in m["parts"]]
            )
        return out
    return {
        k: v
        for k, v in (("input.value", spec.inputs), ("output.value", spec.outputs))
        if v is not None
    }


def write_otel(specs: list[SpanSpec], parent, active) -> None:
    """Write `specs` to the destinations of `active` (`hooks.otel`'s `use_tracing`), under the OpenTelemetry span `parent`."""
    spans = []
    for spec in specs:
        under = parent if spec.parent is None else spans[spec.parent]
        attributes = {
            **spec.attributes,
            "gen_ai.operation.name": spec.op,
            **_model_attributes(spec.model),
        }
        if active.run:
            for destination in active.config.destinations:
                attributes |= destination.run_attributes(active.run)
        if spec.usage:
            attributes |= otel._usage_attributes(spec.usage)
        if active.config.content:
            attributes |= _content(spec)
        kind = SpanKind.INTERNAL if spec.op == "execute_tool" else SpanKind.CLIENT
        spans.append(
            active.tracer.start_span(
                spec.name,
                context=trace.set_span_in_context(under),
                kind=kind,
                attributes=attributes,
                start_time=spec.start_ns,
            )
        )
    for spec, span in zip(specs, spans):
        if spec.error:
            span.set_status(Status(StatusCode.ERROR, spec.error))
            span.set_attribute("error.type", "_OTHER")
        span.end(end_time=spec.end_ns)


def write_mlflow(specs: list[SpanSpec], parent) -> None:
    """Write `specs` into the MLflow trace of `parent` (a live span), through MLflow's client.

    Content included whatever `ARENA_TRACE_CONTENT` says: the switch is the trace destinations', as for the Monitor's
    spans of every other call. Secrets are masked and content cut all the same.
    """
    import mlflow

    spans = []
    for spec in specs:
        under = parent if spec.parent is None else spans[spec.parent]
        attributes = {**spec.attributes, "gen_ai.operation.name": spec.op}
        if spec.model:
            attributes["mlflow.llm.model"] = spec.model
            if "/" in spec.model:
                attributes["mlflow.llm.provider"] = spec.model.split("/")[0]
        if usage := spec.usage:
            tokens = {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens")
                if k in usage
            }
            if tokens:
                tokens["total_tokens"] = tokens.get("input_tokens", 0) + tokens.get(
                    "output_tokens", 0
                )
                attributes["mlflow.chat.tokenUsage"] = tokens
            if usage.get("cost") is not None:
                attributes["mlflow.llm.cost"] = {"total_cost": usage["cost"]}
        spans.append(
            mlflow.start_span_no_context(
                spec.name,
                span_type=_MLFLOW_TYPES[spec.op],
                parent_span=under,
                inputs=spec.inputs,
                attributes=attributes,
                start_time_ns=spec.start_ns,
            )
        )
    for spec, span in zip(specs, spans):
        span.end(
            outputs=spec.outputs,
            status="ERROR" if spec.error else "OK",
            end_time_ns=spec.end_ns,
        )


def _parents():
    """The current module call's spans: MLflow's (the Monitor's) and the destinations' (the OtelHook's), each or None."""
    from synalinks.src.hooks.monitor import _GLOBAL_SPANS_REGISTRY
    from synalinks.src.modules.module import _CURRENT_CALL_ID

    call_id = _CURRENT_CALL_ID.get()
    entry = otel._SPANS.get(call_id) if call_id else None
    return _GLOBAL_SPANS_REGISTRY.get(call_id) if call_id else None, entry[
        0
    ] if entry else None


# The MLflow attribute a call's own traced output rides on, until `own_outputs` puts it in the span's outputs.
OWN_OUTPUT = "arena.trace_output"


def trace_output(summary: dict[str, Any], secrets: list[str]) -> None:
    """Trace the current call's output as `summary` (masked, cut), not as the module's whole output.

    A Harbor call's output is the whole trajectory, unmasked: the Monitor and the
    OtelHook would export it as the call's output. MLflow takes this one through
    the `own_outputs` span processor, the destinations through `hooks.otel.OWN_OUTPUTS`.
    """
    from synalinks.src.modules.module import _CURRENT_CALL_ID

    clean = _Cleaner(secrets)
    summary = {k: clean(v) if isinstance(v, str) else v for k, v in summary.items()}
    mlflow_parent, _ = _parents()
    if mlflow_parent is not None:
        import mlflow
        from mlflow.tracing.config import get_config

        # Registered here, not once: MLflow drops its span processors whenever its tracking URI changes (the Monitor sets it).
        if own_outputs not in (processors := get_config().span_processors):
            mlflow.tracing.configure(span_processors=[*processors, own_outputs])
        mlflow_parent.set_attribute(OWN_OUTPUT, summary)
    # Only for a call the OtelHook traces, which takes it back at the call's end: else it would stay for good.
    if (call_id := _CURRENT_CALL_ID.get()) in otel._SPANS:
        otel.OWN_OUTPUTS[call_id] = summary


def own_outputs(span) -> None:
    """MLflow span processor: a span that carries its own traced output exports that one (`trace_output`)."""
    if (own := span.get_attribute(OWN_OUTPUT)) is not None:
        span.set_outputs(own)


def trace_trial(agent_dir: Path, result, **kwargs) -> None:
    """Write the trajectory a trial left in `agent_dir` under the current module call's spans; nothing without one.

    Called from inside the `HarborTask` call. `kwargs` go to `trajectory_spans`;
    `result` is Harbor's `TrialResult` (its times and totals). Never raises:
    tracing never costs the row.
    """
    from openarena.harbor import find_trajectory

    try:
        mlflow_parent, otel_parent = _parents()
        active = otel._ACTIVE.get()
        if mlflow_parent is None and (otel_parent is None or active is None):
            return
        try:
            trajectory = Trajectory.model_validate(find_trajectory(agent_dir))
        except (OSError, ValueError):
            return  # no trajectory, or one Harbor's schema refuses: nothing to trace
        execution = getattr(result, "agent_execution", None)
        ctx = getattr(result, "agent_result", None)
        totals = {
            "input_tokens": getattr(ctx, "n_input_tokens", None),
            "output_tokens": getattr(ctx, "n_output_tokens", None),
            "cache_read_input_tokens": getattr(ctx, "n_cache_tokens", None),
            "cost": getattr(ctx, "cost_usd", None),
        }
        stamp = lambda t: int(t.timestamp() * 1e9) if t else None  # noqa: E731
        specs = trajectory_spans(
            trajectory,
            started_ns=stamp(getattr(execution, "started_at", None)),
            finished_ns=stamp(getattr(execution, "finished_at", None)),
            totals=totals,
            agent_dir=agent_dir,
            **kwargs,
        )
        if mlflow_parent is not None:
            write_mlflow(specs, mlflow_parent)
        if otel_parent is not None and active is not None:
            write_otel(specs, otel_parent, active)
    except Exception as e:  # noqa: BLE001
        log.warning("The trial's trajectory could not be traced: %s", e)
