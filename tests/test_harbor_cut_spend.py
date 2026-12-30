# License Apache 2.0: (c) 2026 Atena-Reply

"""A Harbor trial the backend is killed under still says what it spent (ABC-258)."""

import asyncio
import json
import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import pytest
from synalinks.src.backend import JsonDataModel

import openarena.evaluate  # noqa: F401 (installs the engine's pricing, as a run does)
from openarena.list_price import CALLS_LOG, priced
from openarena.programs import harbor_program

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
    assert resumed.sandbox_cost == pytest.approx(cut["sandbox"]["usd"])


def test_a_line_torn_by_the_kill_is_skipped_and_a_trial_that_never_began_spent_nothing_known(
    tmp_path,
):
    """The kill can tear the last call's line: the others still count. A trial with no folder (it waited for its
    sandbox when the backend died) spent nothing the engine can know."""
    trial = tmp_path / "t"
    trial.mkdir()
    (trial / harbor_program.CALLS).write_text(
        json.dumps({"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 1.0})
        + '\n{"prompt_tok'
    )
    assert harbor_program.cut_usage(trial, "openai/gpt-4o") == {
        "input_tokens": 1,
        "output_tokens": 1,
        "cost_usd": 1.0,
        "usage_source": "agent",
    }
    assert harbor_program.cut_usage(tmp_path / "never", "openai/gpt-4o") == {}
    assert harbor_program.killed_result(tmp_path / "never") is None
