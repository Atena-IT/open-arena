# License Apache 2.0: (c) 2026 Atena-Reply

"""A Harbor trial says what every model call its agent made in the arena's process spent: one the backend is killed under
(ABC-258), and one whose agent leaves a paid call out of its own count."""

import asyncio
import contextlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import pytest
from synalinks.src.backend import JsonDataModel

import openarena.evaluate  # noqa: F401 (installs the engine's pricing, as a run does)
from openarena.harbor_recorder import with_calls
from openarena.list_price import CALLS_LOG, priced
from openarena.programs import harbor_program
from test_harbor_window import _row, _tasks, _trajectory

MODEL = "openai/gpt-4o-mini"
USAGE = {"prompt_tokens": 138, "completion_tokens": 790, "total_tokens": 928}
LISTED = sum(
    litellm.cost_per_token(model=MODEL, prompt_tokens=138, completion_tokens=790)
)


class Killed(BaseException):
    """The backend killed under the trial: no `except` of the engine's runs, as none runs on a SIGKILL."""


def _reply():
    response = litellm.ModelResponse(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ls"},
                "finish_reason": "stop",
            }
        ],
        usage=USAGE,
    )
    response._hidden_params = {
        "response_cost": 0.0
    }  # OpenRouter's $0: the engine prices it at list price
    return response


def test_a_terminus_2_trial_killed_mid_way_carries_the_cost_of_the_calls_it_made(
    monkeypatch, tmp_path
):
    """Terminus 2 calls the model in the arena's process: each call lands in the trial's folder as it is made, so a trial
    killed before Harbor wrote its result.json, and before its trajectory took the last call, is booked whole on resume.
    """
    from harbor.trial.trial import Trial

    async def transport(**kwargs):
        return _reply()

    monkeypatch.setattr(litellm, "acompletion", priced(transport))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")

    async def create(config):
        class Ran:
            async def run(self):
                trial = Path(config.trials_dir) / config.trial_name
                trial.mkdir(parents=True)
                (trial / "config.json").write_text(config.model_dump_json())
                # Two episodes' calls, the second one's commands still running: no step of the trajectory took them.
                for _ in range(2):
                    await litellm.acompletion(
                        model=MODEL, messages=[{"role": "user", "content": "next?"}]
                    )
                (trial / "trial.log").write_text("running the commands\n")
                began = (trial / "config.json").stat().st_mtime
                os.utime(trial / "trial.log", (began + 600, began + 600))
                raise Killed

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    source = tmp_path / "source" / "b"
    (source / "environment").mkdir(parents=True)
    (source / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim"\ncpus = 2\nmemory_mb = 4096\n'
    )
    (source / "instruction.md").write_text("Install Windows.\n")
    row = JsonDataModel(
        json={"task": "b", "path": str(source)},
        schema={"type": "object", "properties": {}},
    )

    def new_task():
        return harbor_program.HarborTask(
            model=MODEL,
            spec={"agent": "terminus-2", "dataset": "d", "tasks": True},
            work_dir=str(tmp_path / "work"),
        )

    async def killed():
        with pytest.raises(Killed):
            await new_task().call(row)
        # The trial's file is named only while it runs: a later call in the same task lands nowhere.
        assert CALLS_LOG.get() is None

    asyncio.run(killed())

    # The resumed attempt records the trial as cut, with both calls at list price and its sandbox up to its last write.
    resumed = new_task()
    resumed._take_over()
    lines = [
        json.loads(x)
        for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    [cut] = [x for x in lines if x["status"] != "started"]
    assert (cut["status"], cut["cut"]) == ("failed", True)
    assert (cut["input_tokens"], cut["output_tokens"]) == (2 * 138, 2 * 790)
    assert cut["cost_usd"] == pytest.approx(2 * LISTED) and LISTED > 0
    assert (cut["sandbox"]["provider"], cut["sandbox"]["seconds"]) == ("e2b", 600.0)
    assert cut["sandbox"]["usd"] > 0
    # And the cell counts it: its cost, its tokens and its sandboxes.
    assert resumed.language_model.inference_cumulated_cost == pytest.approx(2 * LISTED)
    assert resumed.language_model.inference_cumulated_tokens == 2 * (138 + 790)
    assert not getattr(resumed.language_model, "inference_cumulated_calls", 0)  # their time is not known: no latency from them
    assert resumed.sandbox_cost == pytest.approx(cut["sandbox"]["usd"])


def test_a_line_torn_by_the_kill_is_skipped_and_a_trial_that_never_began_spent_nothing_known(
    tmp_path,
):
    """The kill can tear the last call's line: the others still count. A trial with no folder (it waited for its
    sandbox when the backend died) spent nothing the engine can know. The lines are 1.5.0's, which a resume still reads: they
    hold the replies alone, so a call left open cannot be told, and the figures are never said to be whole."""
    trial = tmp_path / "t"
    trial.mkdir()
    (trial / harbor_program.CALLS).write_text(
        json.dumps({"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 1.0})
        + '\n{"prompt_tok'
    )
    cut = harbor_program.cut_usage(trial, "openai/gpt-4o")
    assert (cut["input_tokens"], cut["output_tokens"], cut["cost_usd"], cut["usage_source"]) == (1, 1, 1.0, "partial")
    assert "cost_source" not in cut and "agent_usage" not in cut
    assert harbor_program.cut_usage(tmp_path / "never", "openai/gpt-4o") == {}
    assert harbor_program.killed_result(tmp_path / "never") is None


def _charged(cost, finish="stop"):
    """A reply the provider says it charged `cost` for, as OpenRouter does."""
    response = litellm.ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": "ls"}, "finish_reason": finish}],
        usage=litellm.Usage(prompt_tokens=100, completion_tokens=30, prompt_tokens_details={"cached_tokens": 40},
                            completion_tokens_details={"reasoning_tokens": 20}, **({"cost": cost} if cost is not None else {})),
    )
    response._hidden_params = {"response_cost": cost}
    return response


def _terminus(monkeypatch, tmp_path, replies):
    """Task `a` done by a faked trial that talks through Harbor's own client, as Terminus 2 does: its count is Harbor's."""
    from harbor.llms.base import OutputLengthExceededError
    from harbor.llms.chat import Chat
    from harbor.llms.lite_llm import LiteLLM
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial

    left = iter(replies)

    async def transport(**kwargs):
        return next(left)

    async def create(config):
        class Ran:
            async def run(self):
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                chat = Chat(LiteLLM(model_name=MODEL))
                for _ in replies:
                    with contextlib.suppress(OutputLengthExceededError):
                        await chat.chat("next?")
                said = AgentContext(n_input_tokens=chat.total_input_tokens, n_cache_tokens=chat.total_cache_tokens,
                                    n_output_tokens=chat.total_output_tokens, cost_usd=chat.total_cost or None)
                return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}), agent_result=said)

        return Ran()

    monkeypatch.setattr(litellm, "acompletion", priced(transport))
    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "docker")
    _tasks(tmp_path, ["a"])

    def task():
        return harbor_program.HarborTask(
            model=MODEL, spec={"agent": "terminus-2", "dataset": "d", "tasks": True}, work_dir=str(tmp_path / "work")
        )

    def line():
        return json.loads((tmp_path / "work" / harbor_program.TRIALS_LOG).read_text().splitlines()[-1])

    return task, line


def test_a_reply_cut_by_max_tokens_is_counted_on_the_trials_line_and_in_its_cell(monkeypatch, tmp_path):
    task, line = _terminus(monkeypatch, tmp_path, [_charged(0.25), _charged(0.5, finish="length")])
    first = task()
    asyncio.run(first.call(_row(tmp_path, "a")))
    said = line()
    assert (said["usage_source"], said["cost_source"], said["cost_usd"], said["calls"]) == ("calls", "charged", 0.75, 2)
    assert (said["input_tokens"], said["cached_tokens"], said["output_tokens"], said["reasoning_tokens"]) == (200, 80, 60, 40)
    # The agent's count left the cut reply out: the line says what it was.
    assert said["agent_usage"] == {"input_tokens": 100, "cached_tokens": 40, "output_tokens": 30, "cost_usd": 0.25}
    resumed = task()
    asyncio.run(resumed.call(_row(tmp_path, "a")))
    for booked in (first.language_model, resumed.language_model):
        assert (booked.inference_cumulated_cost, booked.inference_cumulated_tokens, booked.inference_cumulated_calls) == (0.75, 260, 2)


SAID = {"input_tokens": 100, "output_tokens": 30, "cost_usd": 0.25}  # the count of an agent that made one call, for 0.25


@pytest.mark.parametrize(
    ("second", "asked", "line"),
    [
        # A second model is counted under its own name, at its own charge.
        (_charged(0.5), {"model": "anthropic/other"}, {"usage_source": "calls", "cost_usd": 0.75, "calls": 2}),
        # Perplexity says its charge by part.
        (_charged({"input_tokens_cost": 0.1, "total_cost": 0.5}), {"model": "perplexity/sonar"}, {"usage_source": "calls", "cost_source": "charged", "cost_usd": 0.75}),
        # No charge said: the list price, and the line says it is one.
        (_charged(None), {}, {"usage_source": "calls", "cost_source": "mixed", "cost_usd": pytest.approx(0.250033, abs=1e-9)}),
        # No charge and no price: the trial's cost is unknown.
        (_charged(None), {"model": "openai/arena-unpriced"}, {"usage_source": "calls", "cost_usd": None, "cost_source": None}),
        # Refused: nothing billed.
        (litellm.RateLimitError("no", "openai", MODEL), {}, {"usage_source": "calls", "cost_usd": 0.25, "calls": 1, "agent_usage": None}),
        # Left with no answer, streamed, or answered with no usage: it may be billed, and the line does not say it is whole.
        (litellm.Timeout("late", MODEL, "openai"), {}, {"usage_source": "partial", "cost_usd": 0.25}),
        (asyncio.CancelledError(), {}, {"usage_source": "partial", "cost_usd": 0.25}),
        (_charged(0.5), {"stream": True}, {"usage_source": "partial", "cost_usd": 0.25}),
        (litellm.ModelResponse(), {}, {"usage_source": "partial", "cost_usd": 0.25}),
    ],
)
def test_a_line_is_whole_only_when_each_call_that_left_came_back(tmp_path, second, asked, line):
    replies = iter([_charged(0.25), second])

    async def transport(**kwargs):
        if isinstance(reply := next(replies), BaseException):
            raise reply
        return reply

    async def agent():
        CALLS_LOG.set(tmp_path / harbor_program.CALLS)
        call = priced(transport)
        await call(model=MODEL, messages=[])
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await call(**{"model": MODEL, "messages": [], **asked})

    asyncio.run(agent())
    got = with_calls(SAID, tmp_path, MODEL)
    assert {key: got.get(key) for key in line} == line
    if "anthropic/other" in asked.values():
        assert {name: m["cost_usd"] for name, m in got["models"].items()} == {MODEL: 0.25, "anthropic/other": 0.5}


USED = {"usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130, "cost": 0.25}}
REPLY = (200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m", **USED,
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "ls"}, "finish_reason": "stop"}]})
FAILED = {"error": {"message": "upstream died", "code": 502}}
DROP, STALL = "drop", "stall"


@pytest.mark.parametrize(
    ("provider", "answers", "asked", "source", "cost"),
    [
        ("openai", [REPLY], 1, "calls", 0.25),
        # The OpenAI SDK sends again by itself, and so does litellm's own client: the request before may be billed.
        ("openai", [DROP, REPLY], 2, "partial", 0.25),
        ("openai", [STALL, REPLY], 2, "partial", 0.25),
        ("openai", [(500, FAILED), REPLY], 2, "partial", 0.25),
        ("openrouter", [DROP, REPLY], 2, "partial", 0.25),
        # A call that failed for good is free only when the provider refused it.
        ("openai", [DROP, DROP, DROP], 3, "partial", 0.25),
        ("openrouter", [(503, FAILED)], 1, "partial", 0.25),
        ("openrouter", [(200, FAILED)], 1, "partial", 0.25),
        ("openrouter", [(429, FAILED)], 1, "agent", 0.25),
        # An error that says what it used is counted.
        ("openrouter", [(200, {**FAILED, **USED})], 1, "calls", 0.25),
    ],
)
def test_each_request_that_left_is_answered_refused_or_said(tmp_path, provider, answers, asked, source, cost):
    """Through litellm's own clients, to a provider on this machine that drops, stalls or fails."""
    seen = []

    async def serve(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        await reader.readexactly(int(next(x.split(b":")[1] for x in head.lower().split(b"\r\n") if x.startswith(b"content-length"))))
        answer = answers[len(seen)]
        seen.append(answer)
        if answer is STALL:
            await asyncio.sleep(3)
        if answer in (DROP, STALL):
            return writer.transport.abort()
        body = json.dumps(answer[1]).encode()
        writer.write(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (answer[0], len(body), body))
        await writer.drain()
        writer.close()

    async def agent():
        CALLS_LOG.set(tmp_path / harbor_program.CALLS)
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        with contextlib.suppress(Exception):
            await litellm.acompletion(model=f"{provider}/m", messages=[{"role": "user", "content": "?"}], api_base=url, api_key="k", timeout=1.5)
        server.close()

    asyncio.run(agent())
    got = with_calls(SAID, tmp_path, f"{provider}/m")
    assert (len(seen), got["usage_source"], got["cost_usd"]) == (asked, source, cost)


def _timed(*seconds):
    """Harbor's result of a trial whose agent ran `seconds`, once a step."""
    from harbor.models.trial.result import StepResult, TimingInfo, TrialResult

    began = datetime(2026, 1, 1, tzinfo=timezone.utc)
    runs = [TimingInfo(started_at=began, finished_at=began + timedelta(seconds=s)) for s in seconds]
    if len(runs) == 1:
        return TrialResult.model_construct(agent_execution=runs[0])
    return TrialResult.model_construct(step_results=[StepResult(step_name=str(n), agent_execution=run) for n, run in enumerate(runs)])


def test_the_calls_of_a_task_of_several_steps_are_booked_with_the_time_of_its_steps():
    ledger = SimpleNamespace()
    assert harbor_program._book(ledger, _timed(3, 5), {"calls": 4}) == {"calls": 4, "agent_seconds": 8.0}
    assert (ledger.inference_cumulated_calls, ledger.inference_cumulated_elapsed_s) == (4, 8.0)


def test_a_cut_trials_calls_are_booked_with_their_time_or_not_at_all(monkeypatch, tmp_path):
    task, _ = _terminus(monkeypatch, tmp_path, [])

    def booked(line):
        cell = task()
        cell._book_line(line)
        return cell.language_model.inference_cumulated_calls, cell.language_model.inference_cumulated_elapsed_s

    (tmp_path / harbor_program.CALLS).write_text("".join(json.dumps(x) + "\n" for x in CALL))
    monkeypatch.setattr(harbor_program, "trial_result", lambda folder: _timed(6))
    assert booked(harbor_program.cut_usage(tmp_path, MODEL)) == (1, 6.0)  # stopped by Harbor, which timed it
    monkeypatch.setattr(harbor_program, "trial_result", lambda folder: None)
    assert booked(harbor_program.cut_usage(tmp_path, MODEL)) == (0, 0.0)  # killed: no time, so no latency from it
    assert booked({"cut": True, "calls": 10, "cost_usd": 1.0}) == (10, 0.0)  # a line of 1.5.0's stays as it was booked


CALL = [{"id": "0", "model": MODEL}, {"id": "0", "status": 200, "input": 100, "output": 30, "cost": 0.25}]


def test_a_record_that_cannot_be_whole_says_so(tmp_path):
    def source(said, *lines, torn=""):
        (tmp_path / harbor_program.CALLS).write_text("".join(json.dumps(x) + "\n" for x in lines) + torn)
        return with_calls(said, tmp_path, MODEL)["usage_source"]

    assert source(SAID, *CALL) == "calls"
    assert source(SAID, *CALL, torn='{"id": "1", "mo') == "calls"  # killed before the call left
    assert source(SAID, *CALL, {"id": "1", "model": MODEL}, torn='{"id": "1", "sta') == "partial"  # and as it came back
    assert source(SAID, *CALL, {"id": "1", "status": 200, "input": 1, "output": 1, "cost": 0.5}) == "partial"  # its first line lost
    assert source({**SAID, "input_tokens": 101}, *CALL) == "partial"  # the agent made calls the arena did not see
    assert source({"cost_usd": None}, *CALL) == "partial"  # and may have, when it counted nothing
    # A task of several steps has no count of its agent's: its calls are its figures, no longer none at all.
    assert harbor_program.trial_usage(SimpleNamespace(agent_result=None), MODEL, tmp_path)["cost_usd"] == 0.25


def test_a_trial_that_ended_before_the_upgrade_keeps_its_figures_on_resume(monkeypatch, tmp_path):
    """Its record says more than its line does: no cell changes until it runs again."""
    task, line = _terminus(monkeypatch, tmp_path, [_charged(0.25), _charged(0.5, finish="length")])
    asyncio.run(task().call(_row(tmp_path, "a")))
    old = {k: v for k, v in line().items() if k not in ("agent_usage", "models", "cost_source", "reasoning_tokens")}
    old.update(SAID, usage_source="agent", calls=1)
    log = tmp_path / "work" / harbor_program.TRIALS_LOG
    log.write_text(json.dumps(old) + "\n")
    resumed = task()
    assert asyncio.run(resumed.call(_row(tmp_path, "a"))) is not None
    assert line() == old and resumed.language_model.inference_cumulated_cost == 0.25
