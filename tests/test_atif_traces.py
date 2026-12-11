# License Apache 2.0: (c) 2026 Atena-Reply

"""A Harbor trial's ATIF trajectory as GenAI spans (`hooks.atif`): the tree, the costs, the secrets, the cuts, the writers."""

import asyncio
import copy
import itertools
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import mlflow
import pytest
import synalinks
from harbor.models.trajectories.trajectory import Trajectory
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from synalinks.src.backend import JsonDataModel

from openarena import masking
from openarena.hooks import atif, otel
from openarena.hooks.otel import (
    OtelHook,
    TraceConfig,
    langsmith,
    provider_for,
    use_tracing,
)

T0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
SECRET = "sk-or-v1-0123456789abcdef"
MODEL = "openrouter/qwen/qwen3.8-27b"


def _at(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def _trajectory(metrics: bool = True) -> dict:
    """Terminus-like: a system prompt, the task, a shell call (long output), a delegation to a subagent, the answer."""

    def m(prompt, completion, cost, cached=None):
        return (
            {
                "metrics": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "cost_usd": cost,
                    **({"cached_tokens": cached} if cached else {}),
                }
            }
            if metrics
            else {}
        )

    return {
        "schema_version": "ATIF-v1.8",
        "session_id": "s-1",
        "trajectory_id": "root",
        "agent": {"name": "terminus-2", "version": "2.0.0", "model_name": MODEL},
        "steps": [
            {
                "step_id": 1,
                "timestamp": _at(0),
                "source": "system",
                "message": "You are a careful engineer.",
            },
            {
                "step_id": 2,
                "timestamp": _at(1),
                "source": "user",
                "message": f"Fix the bug. The key is {SECRET}.",
            },
            {
                "step_id": 3,
                "timestamp": _at(5),
                "source": "agent",
                "model_name": MODEL,
                "message": "Let me look.",
                "reasoning_content": "Read the file first.",
                "tool_calls": [
                    {
                        "tool_call_id": "c1",
                        "function_name": "bash",
                        "arguments": {"cmd": f"echo {SECRET}; cat big.log"},
                    }
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "c1", "content": SECRET + "x" * 40000}
                    ]
                },
                **m(100, 20, 0.01, cached=10),
            },
            {
                "step_id": 4,
                "timestamp": _at(9),
                "source": "agent",
                "model_name": MODEL,
                "message": "Delegating.",
                "tool_calls": [
                    {
                        "tool_call_id": "c2",
                        "function_name": "delegate",
                        "arguments": {"goal": "find it"},
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c2",
                            "content": "found",
                            "subagent_trajectory_ref": [{"trajectory_id": "sub"}],
                        }
                    ]
                },
                **m(200, 30, 0.02),
            },
            {
                "step_id": 5,
                "timestamp": _at(12),
                "source": "agent",
                "model_name": MODEL,
                "message": "Done.",
                **m(300, 5, 0.03),
            },
        ],
        "subagent_trajectories": [
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "s-1",
                "trajectory_id": "sub",
                "agent": {"name": "explorer", "version": "1.0.0", "model_name": MODEL},
                "steps": [
                    {
                        "step_id": 1,
                        "timestamp": _at(6),
                        "source": "user",
                        "message": "find it",
                    },
                    {
                        "step_id": 2,
                        "timestamp": _at(8),
                        "source": "agent",
                        "model_name": MODEL,
                        "message": "found",
                        **m(50, 5, 0.004),
                    },
                ],
            }
        ],
    }


TOTALS = {"input_tokens": 650, "output_tokens": 60, "cost": 0.064}


def _specs(metrics=True, **kwargs):
    return atif.trajectory_spans(
        Trajectory.model_validate(_trajectory(metrics)),
        totals=TOTALS,
        secrets=[SECRET],
        **kwargs,
    )


def _cost(specs):
    return round(sum((s.usage or {}).get("cost", 0) for s in specs), 9)


def test_the_tree_is_the_trial_its_steps_calls_and_subagent():
    specs = _specs()
    shape = [(s.name, s.parent, s.attributes.get("arena.atif.step_id")) for s in specs]
    assert shape == [
        ("invoke_agent terminus-2", None, None),
        (f"chat {MODEL}", 0, 3),
        ("execute_tool bash", 0, 3),
        (f"chat {MODEL}", 0, 4),
        ("execute_tool delegate", 0, 4),
        ("invoke_agent explorer", 4, None),  # under the call that ran it
        (f"chat {MODEL}", 5, 2),
        (f"chat {MODEL}", 0, 5),
    ]
    trial, first_chat, bash = specs[0], specs[1], specs[2]
    assert (
        trial.attributes["gen_ai.agent.version"] == "2.0.0"
        and trial.attributes["gen_ai.conversation.id"] == "s-1"
    )
    # A chat runs from the step before to its own; a call has no length; the trial spans them all.
    assert (first_chat.start_ns, first_chat.end_ns) == (
        int((T0 + timedelta(seconds=1)).timestamp() * 1e9),
        int((T0 + timedelta(seconds=5)).timestamp() * 1e9),
    )
    assert bash.start_ns == bash.end_ns == first_chat.end_ns
    assert trial.start_ns <= min(s.start_ns for s in specs) and trial.end_ns >= max(
        s.end_ns for s in specs
    )
    # What the model was told and said: the system prompt, the task; its reasoning, its text, the call it asked for.
    assert [m["role"] for m in first_chat.inputs] == ["system", "user"]
    assert [p["type"] for p in first_chat.outputs[0]["parts"]] == [
        "reasoning",
        "text",
        "tool_call",
    ]
    # The next chat is told the call's result, masked, and cut once to its share of the budget.
    [response] = specs[3].inputs[0]["parts"]
    assert response["id"] == "c1" and response["response"].startswith(masking.MASK)
    assert response["response"].endswith("bytes]") and response["response"].count("[cut ") == 1
    assert first_chat.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 10,
        "cost": 0.01,
    }


def test_the_cost_sits_on_one_level_and_adds_up_to_the_trial():
    # Steps with metrics: the cost on the chats only; the trial's totals are informational.
    specs = _specs()
    assert _cost(specs) == TOTALS["cost"]
    assert (
        specs[0].usage is None
        and specs[0].attributes["arena.trial.cost_usd"] == TOTALS["cost"]
    )
    # No step with metrics (Hermes): the trial span carries Harbor's totals, and nothing else a cost.
    bare = _specs(metrics=False)
    assert _cost(bare) == TOTALS["cost"]
    assert bare[0].usage == TOTALS and all(s.usage is None for s in bare[1:])


def test_what_the_trial_spent_beyond_its_steps_is_on_the_trial_span():
    short = {**TOTALS, "input_tokens": 650 + 1028, "output_tokens": 60 + 51, "cost": 0.064 + 0.00003}
    specs = atif.trajectory_spans(Trajectory.model_validate(_trajectory()), totals=short)
    assert specs[0].usage == {"input_tokens": 1028, "output_tokens": 51, "cost": pytest.approx(0.00003)}
    assert _cost(specs) == pytest.approx(short["cost"])
    # Steps that add up to the trial leave its span bare, as before.
    assert _specs()[0].usage is None


def test_a_failed_tool_call_of_mini_swe_agent_is_in_its_trace(tmp_path):
    """abc154-spend/1 on staging: Harbor 0.27 gave the failed call's usage to the totals only, the trace came 20% short."""
    from harbor.agents.installed.mini_swe_agent import convert_mini_swe_agent_to_atif

    def reply(prompt, completion, **extra):
        return {"extra": {"response": {"usage": {"prompt_tokens": prompt, "completion_tokens": completion}}, **extra}}

    call = lambda n: [{"id": n, "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]  # noqa: E731
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "write it", "tool_calls": call("c1"), **reply(820, 115)},
        {"role": "tool", "tool_call_id": "c1", "content": '{"returncode": 0}'},
        # An unknown tool: mini-swe-agent keeps the reply's usage on the user message it appends, no assistant message.
        {"role": "user", "content": "Unknown tool 'echo'.", **reply(1028, 51, interrupt_type="FormatError")},
        {"role": "assistant", "content": "done", "tool_calls": call("c2"), **reply(952, 53)},
        {"role": "tool", "tool_call_id": "c2", "content": '{"returncode": 0}'},
    ]
    raw = {"trajectory_format": "mini-swe-agent-1.1", "messages": messages, "info": {"model_stats": {"instance_cost": 0.0001}}}
    trajectory = convert_mini_swe_agent_to_atif(raw, "s")
    totals = {"input_tokens": 820 + 1028 + 952, "output_tokens": 115 + 51 + 53, "cost": 0.0001}  # what the agent's usage sums to
    specs = atif.trajectory_spans(trajectory, totals=totals)
    assert _cost(specs) == pytest.approx(0.0001)
    assert sum(s.usage.get("input_tokens", 0) for s in specs if s.usage) == totals["input_tokens"]


def test_secrets_are_masked_everywhere_and_content_is_cut():
    specs = _specs(error=f"401 for key {SECRET}", answer="Done.")
    dumped = json.dumps(
        [[s.inputs, s.outputs, s.error, s.attributes] for s in specs], default=str
    )
    assert SECRET not in dumped and masking.MASK in dumped
    bash = specs[2]
    assert bash.outputs.startswith(masking.MASK) and bash.outputs.endswith("bytes]")
    assert len(bash.outputs.encode()) < atif.CONTENT_BUDGET + 40


def test_a_chat_attribute_stays_within_the_budget_however_many_results_it_carries():
    raw = _trajectory()
    step = raw["steps"][2]
    step["tool_calls"] = [{"tool_call_id": f"c{n}", "function_name": "bash", "arguments": {"cmd": "cat"}} for n in range(5)]
    step["observation"] = {"results": [{"source_call_id": f"c{n}", "content": "y" * 10000} for n in range(5)]}
    specs = atif.trajectory_spans(Trajectory.model_validate(raw), totals=TOTALS)
    [told] = [s for s in specs if s.op == "chat" and s.attributes["arena.atif.step_id"] == 4]
    # Five results of 10 KB each are told to the next chat: together they are cut to the budget.
    assert len(json.dumps(told.inputs).encode()) < atif.CONTENT_BUDGET + 2048


# -- through a HarborTask call, with MLflow's Monitor and the destinations' hook on it -----------------------


@pytest.fixture
def harbor_call(monkeypatch, tmp_path):
    """Run one HarborTask row whose faked trial leaves `trajectory`; the spans MLflow and the destinations got."""
    from openarena.programs import harbor_program

    def run(trajectory: dict, program: bool = False, **spec):
        monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "docker")
        monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
        monkeypatch.setattr(harbor_program, "ready", lambda name: True)
        source = tmp_path / "source"
        (source / "environment").mkdir(parents=True, exist_ok=True)
        (source / "task.toml").write_text(
            '[environment]\ndocker_image = "python:3.12-slim"\n'
        )
        (source / "instruction.md").write_text("Fix the bug.\n")

        async def fake_trial(task, trials, name, *args, **kwargs):
            agent = trials / name / "agent"
            agent.mkdir(parents=True)
            (agent / "trajectory.json").write_text(json.dumps(trajectory))
            return SimpleNamespace(
                exception_info=None,
                verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
                agent_result=SimpleNamespace(
                    n_input_tokens=650,
                    n_output_tokens=60,
                    n_cache_tokens=10,
                    cost_usd=0.064,
                ),
                agent_execution=SimpleNamespace(
                    started_at=T0, finished_at=T0 + timedelta(seconds=13)
                ),
            )

        monkeypatch.setattr(harbor_program, "run_trial", fake_trial)
        exporter = InMemorySpanExporter()
        monkeypatch.setattr(otel, "_exporter", lambda destination: exporter)
        monkeypatch.setattr(otel, "_providers", {})
        monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
        from openarena.programs.observability import enable_observability

        assert enable_observability("atif")
        try:
            task = harbor_program.HarborTask(
                model=MODEL,
                spec={"agent": "terminus-2", "dataset": "d", "tasks": True, **spec},
                work_dir=str(tmp_path / "work"),
            )
            config = TraceConfig(destinations=(langsmith("k"),))
            row = JsonDataModel(
                json={"question": "Fix it", "task": "bug", "path": str(source)},
                schema={"type": "object", "properties": {}},
            )
            called = task
            if program:
                # As a run builds it: the task inside a program, every module hooked.
                async def build():
                    inputs = synalinks.Input(schema=row.get_schema())
                    return synalinks.Program(inputs=inputs, outputs=await task(inputs))

                called = asyncio.run(build())
                otel.attach(called)
            else:
                hook = OtelHook()
                hook.set_module(task)
                task.add_hook(hook)

            async def call():
                with use_tracing(config, run="r1"):
                    return await called(row)

            answer = asyncio.run(call())
            provider_for(config).force_flush()
            mlflow.flush_trace_async_logging()
        finally:
            from openarena.programs.observability import _switch_off

            _switch_off()
        traces = mlflow.search_traces(
            locations=[mlflow.get_experiment_by_name("atif").experiment_id], return_type="list"
        )
        # The row's trace; building a program traces its symbolic call apart.
        [found] = [t for t in traces if any(s.name.startswith("invoke_agent") for s in t.data.spans)]
        run.info = found.info
        return answer, found.data.spans, exporter.get_finished_spans()

    return run


def _by_name(spans, name):
    return [s for s in spans if s.name == name]


def test_a_trial_is_traced_under_its_call_in_mlflow_and_the_destinations(harbor_call):
    answer, mlflow_spans, otel_spans = harbor_call(_trajectory())
    assert answer is not None
    # MLflow: the trial is a child of the HarborTask call's span, the rest below it, all in one trace.
    [call] = [s for s in mlflow_spans if s.parent_id is None]
    [trial] = _by_name(mlflow_spans, "invoke_agent terminus-2")
    assert trial.parent_id == call.span_id
    assert len(_by_name(mlflow_spans, f"chat {MODEL}")) == 4
    [sub] = _by_name(mlflow_spans, "invoke_agent explorer")
    [delegate] = _by_name(mlflow_spans, "execute_tool delegate")
    assert sub.parent_id == delegate.span_id
    costs = [
        (s.attributes.get("mlflow.llm.cost") or {}).get("total_cost", 0)
        for s in mlflow_spans
    ]
    assert round(sum(costs), 9) == 0.064  # once, on the chats
    assert trial.attributes["arena.reward.reward"] == 1.0
    # Masked in every span this writes (the call's own span is the Monitor's, which records the module's output as it is).
    assert SECRET not in json.dumps([s.to_dict() for s in mlflow_spans if s.parent_id], default=str)
    # The destinations: the same tree under the OtelHook's span of the call.
    [hooked] = [
        s
        for s in otel_spans
        if s.attributes.get("gen_ai.operation.name") == "invoke_workflow"
    ]
    [otrial] = _by_name(otel_spans, "invoke_agent terminus-2")
    assert (
        otrial.parent.span_id == hooked.context.span_id
        and otrial.context.trace_id == hooked.context.trace_id
    )
    assert {s.context.trace_id for s in otel_spans} == {hooked.context.trace_id}
    assert (
        round(
            sum(s.attributes.get("gen_ai.usage.cost.amount", 0) for s in otel_spans), 9
        )
        == 0.064
    )
    assert otrial.attributes["langsmith.trace.session_name"] == "r1"


def test_a_failed_trial_that_left_a_trajectory_is_traced_with_its_error(harbor_call):
    failed = copy.deepcopy(_trajectory())
    # Every model call failed and nothing answered: the row fails, and says why.
    for step in failed["steps"]:
        if step["source"] == "agent":
            step |= {"message": "", "extra": {"stop_reason": "error"}}
    answer, mlflow_spans, otel_spans = harbor_call(failed)
    assert answer is None
    [trial] = _by_name(mlflow_spans, "invoke_agent terminus-2")
    assert trial.status.status_code == "ERROR"
    [otrial] = _by_name(otel_spans, "invoke_agent terminus-2")
    assert otrial.status.status_code.name == "ERROR"


def test_the_environments_variables_printed_by_the_agent_are_masked(harbor_call):
    token = "svc-0123456789abcdef"
    printed = copy.deepcopy(_trajectory())
    # A connection string under no secret name, and none the run handed: masked by its password all the same.
    content = f"SERVICE_TOKEN={token} ANSWER_FILE=/app/answer.txt DATABASE_URL=postgres://arena:pa55@db/arena"
    printed["steps"][2]["observation"]["results"][0]["content"] = content
    spec = {"environment_entry": {"env": {"SERVICE_TOKEN": token}}, "agent_env": {"ANSWER_FILE": "/app/answer.txt"}}
    _, mlflow_spans, otel_spans = harbor_call(printed, **spec)
    [bash] = _by_name(mlflow_spans, "execute_tool bash")
    [obash] = _by_name(otel_spans, "execute_tool bash")
    # The same masked text in MLflow, in the destinations, and in what the arena's trial viewer shows of it.
    shown = masking.mask(content, masking.trial_secrets(spec))
    assert bash.outputs == obash.attributes["gen_ai.tool.call.result"] == shown
    assert shown == f"SERVICE_TOKEN={masking.MASK} ANSWER_FILE=/app/answer.txt DATABASE_URL=postgres://arena:{masking.MASK}@db/arena"


def test_an_observation_that_names_no_call_is_the_last_calls_output(harbor_call):
    # Terminus 2: two commands and task_complete in one step, one observation (the terminal after all of them) naming no call.
    terminus = copy.deepcopy(_trajectory())
    step = terminus["steps"][2]
    step["tool_calls"] = [
        {"tool_call_id": "call_0_1", "function_name": "bash_command", "arguments": {"keystrokes": "echo hi > a.txt\n"}},
        {"tool_call_id": "call_0_2", "function_name": "bash_command", "arguments": {"keystrokes": "cat a.txt\n"}},
        {"tool_call_id": "call_0_task_complete", "function_name": "mark_task_complete", "arguments": {}},
    ]
    step["observation"] = {"results": [{"source_call_id": None, "content": f"New Terminal Output:\n/app $ cat a.txt\nhi {SECRET}"}]}
    _, mlflow_spans, otel_spans = harbor_call(terminus)
    shown = f"New Terminal Output:\n/app $ cat a.txt\nhi {masking.MASK}"
    for spans, output in ((mlflow_spans, lambda s: s.outputs), (otel_spans, lambda s: s.attributes.get("gen_ai.tool.call.result"))):
        assert [output(s) for s in _by_name(spans, "execute_tool bash_command")] == [None, None]
        [done] = _by_name(spans, "execute_tool mark_task_complete")
        assert output(done) == shown
    # And the next chat reads it as that call's response, as the model did.
    chats = [s for s in mlflow_spans if s.name.startswith("chat ")]
    response = {"type": "tool_call_response", "id": "call_0_task_complete", "response": shown}
    assert {"role": "tool", "parts": [response]} in chats[1].inputs
    # The results that name their call keep their own: the delegation's.
    [delegate] = _by_name(mlflow_spans, "execute_tool delegate")
    assert delegate.outputs == "found"


def test_the_calls_own_span_shows_a_masked_summary_not_the_whole_trajectory(harbor_call):
    _, mlflow_spans, otel_spans = harbor_call(_trajectory())
    [call] = [s for s in mlflow_spans if s.parent_id is None]
    assert call.outputs == {"answer": "Done.", "rewards": {"reward": 1.0}, "trial": call.outputs["trial"], "steps": 5}
    [hooked] = [s for s in otel_spans if s.attributes.get("gen_ai.operation.name") == "invoke_workflow"]
    assert json.loads(hooked.attributes["output.value"]) == call.outputs
    # Nothing of the trajectory, so nothing of what it printed, in any span.
    assert SECRET not in json.dumps([s.to_dict() for s in mlflow_spans], default=str)
    assert SECRET not in json.dumps([dict(s.attributes) for s in otel_spans], default=str)


def test_the_programs_root_span_shows_the_same_summary(harbor_call):
    _, mlflow_spans, otel_spans = harbor_call(_trajectory(), program=True)
    [root] = [s for s in mlflow_spans if s.parent_id is None]
    [call] = [s for s in mlflow_spans if s.parent_id == root.span_id]
    assert root.outputs == call.outputs == {"answer": "Done.", "rewards": {"reward": 1.0}, "trial": call.outputs["trial"], "steps": 5}
    assert SECRET not in json.dumps([s.to_dict() for s in mlflow_spans], default=str)
    assert SECRET not in json.dumps(harbor_call.info.to_dict(), default=str)  # the trace's own preview of its output
    [oroot] = [s for s in otel_spans if s.parent is None]
    [otrial] = _by_name(otel_spans, "invoke_agent terminus-2")
    [ocall] = [s for s in otel_spans if s.context.span_id == otrial.parent.span_id]
    assert json.loads(oroot.attributes["output.value"]) == json.loads(ocall.attributes["output.value"]) == call.outputs
    assert SECRET not in json.dumps([dict(s.attributes) for s in otel_spans], default=str)


def test_the_traces_cost_counts_every_step_however_late_mlflow_uploads_them(harbor_call, monkeypatch):
    from mlflow.tracing.client import TracingClient

    upload, order = TracingClient.log_spans, itertools.count(1)

    def late(self, location, spans):
        # The steps reach the server one by one after the rest of the trace, as MLflow's export threads may send them.
        if any(s.name.startswith("chat") for s in spans):
            time.sleep(0.3 * next(order))
        return upload(self, location, spans)

    monkeypatch.setattr(TracingClient, "log_spans", late)
    harbor_call(_trajectory())
    assert round(harbor_call.info.cost["total_cost"], 9) == 0.064


def test_a_call_sampling_left_out_still_gets_its_summary():
    from opentelemetry.trace import INVALID_SPAN_CONTEXT, NonRecordingSpan
    from synalinks.src.modules.module import _CURRENT_CALL_ID

    # With OTEL_TRACES_SAMPLER=always_off the OtelHook holds spans that record nothing, not even their parent.
    otel._SPANS["unsampled-call"] = (NonRecordingSpan(INVALID_SPAN_CONTEXT), None, "invoke_workflow", True)
    token = _CURRENT_CALL_ID.set("unsampled-call")
    try:
        atif.trace_output({"answer": "Done."}, [])
        assert otel.OWN_OUTPUTS["unsampled-call"] == {"answer": "Done."}
    finally:
        _CURRENT_CALL_ID.reset(token)
        otel._SPANS.pop("unsampled-call")
        otel.OWN_OUTPUTS.pop("unsampled-call", None)


def test_tracing_a_calls_output_never_raises(monkeypatch):
    monkeypatch.setattr(atif, "_Cleaner", None)  # anything that breaks inside
    atif.trace_output({"answer": "Done."}, [])


def test_a_summary_is_kept_only_for_a_call_the_otel_hook_traces():
    from synalinks.src.modules.module import _CURRENT_CALL_ID

    token = _CURRENT_CALL_ID.set("untraced-call")
    try:
        atif.trace_output({"answer": "Done."}, [])
    finally:
        _CURRENT_CALL_ID.reset(token)
    # No destination, no OtelHook span: nothing would ever take it back.
    assert "untraced-call" not in otel.OWN_OUTPUTS
