# License Apache 2.0: (c) 2026 Atena-Reply

"""`LocalExecutor`: the run `openarena evaluations run` makes, as a library call."""

import json

import pytest

from openarena.cli.main import init
from openarena.executors import Executor, LocalExecutor, Refused

RESULT = {
    "meta": {"models": ["qwen25"], "datasets": ["gsm8k-5"], "metrics": ["reward"]},
    "rows": [
        {"model": "qwen25", "dataset": "gsm8k-5", "metric": "reward", "value": 0.75}
    ],
}


def test_a_local_run_returns_the_result_and_keeps_its_state(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    seen = {}

    async def fake_sweep(config_path, **kwargs):
        seen.update(kwargs)
        kwargs["on_event"]({"event": "dataset_start", "dataset": "gsm8k-5"})
        return RESULT

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    state, events = tmp_path / "state", []
    executor: Executor = LocalExecutor(
        tmp_path / "configs", state, no_cache=True, verbose=1
    )

    assert executor.run("smoke", batch_size=4, on_event=events.append) == RESULT

    assert (
        seen["no_cache"],
        seen["verbose"],
        seen["batch_size"],
        seen["state_dir"],
    ) == (True, 1, 4, state / "smoke")
    assert [e["event"] for e in events] == ["run_start", "dataset_start"]
    assert events[0]["name"] == "smoke" and events[0]["config"] == str(
        state / "smoke" / "config.yaml"
    )
    assert json.loads((state / "smoke" / "result.json").read_text()) == RESULT


def test_a_run_without_a_listener_still_runs(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        kwargs["on_event"]({"event": "cell_start"})
        return RESULT

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)

    assert (
        LocalExecutor(tmp_path / "configs", tmp_path / "state").run("smoke") == RESULT
    )


def test_an_evaluation_that_is_not_there_is_refused_with_the_reason(tmp_path):
    init(tmp_path)

    with pytest.raises(Refused, match="smoke"):
        LocalExecutor(tmp_path / "configs", tmp_path / "state").run("nope")
    assert not (tmp_path / "state" / "nope").exists()
