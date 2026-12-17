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


def _harbor_workspace(tmp_path, path, monkeypatch):
    """The init workspace with its `hello-tasks` dataset reading `path`, and a sweep that only records it ran."""
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        return RESULT

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    datasets = tmp_path / "configs" / "datasets.yaml"
    text = datasets.read_text()
    assert "path: tasks " in text  # the template's `hello-tasks` entry, which this rewrites
    datasets.write_text(text.replace("path: tasks ", f"path: {path} ", 1))
    return LocalExecutor(tmp_path / "configs", tmp_path / ".open-arena")


def test_a_harbor_tasks_folder_is_copied_into_the_run(tmp_path, monkeypatch):
    executor = _harbor_workspace(tmp_path, "tasks", monkeypatch)

    executor.run("harbor")

    assert (tmp_path / ".open-arena/harbor/tasks/hello-world/task.toml").is_file()


@pytest.mark.parametrize("path", ["..", "../other-run", ".", "tasks/../.."])
def test_a_harbor_tasks_path_that_leaves_the_run_folder_is_refused_before_anything_is_deleted(
    tmp_path, monkeypatch, path
):
    executor = _harbor_workspace(tmp_path, path, monkeypatch)
    other = tmp_path / ".open-arena/other-run/result.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}")

    with pytest.raises(Refused, match="leaves the run folder"):
        executor.run("harbor")

    assert other.is_file()
    assert (tmp_path / ".open-arena/harbor/config.yaml").is_file()


@pytest.mark.parametrize("key", ["..", "../victim", "a/b", ".hidden", "a" * 129])
def test_an_evaluation_keyed_like_a_path_is_refused_before_its_run_folder_is_built(
    tmp_path, monkeypatch, key
):
    executor = _harbor_workspace(tmp_path, "tasks", monkeypatch)
    evaluations = tmp_path / "configs" / "evaluations.yaml"
    evaluations.write_text(
        evaluations.read_text()
        + f'  "{key}":\n    language_models: [gpt-4o-mini]\n    datasets: [hello-tasks]\n'
    )

    with pytest.raises(Refused, match="its name is the run's folder"):
        executor.run(key)

    # The project's own tasks are still there, and no run folder was built where the key pointed.
    assert (tmp_path / "tasks/hello-world/task.toml").is_file()
    assert not (tmp_path / "config.yaml").exists()
    assert not (tmp_path / "victim").exists()
    assert not (tmp_path / ".open-arena/.hidden").exists()


@pytest.mark.parametrize(
    "path, state",
    [
        ("harbor", "harbor/trials.jsonl"),
        ("hello-tasks", "hello-tasks/cell.json"),
        ("Harbor/tasks", "harbor/trials.jsonl"),
    ],
)
def test_a_harbor_tasks_path_cannot_land_on_the_runs_own_state(
    tmp_path, monkeypatch, path, state
):
    executor = _harbor_workspace(tmp_path, path, monkeypatch)
    kept = tmp_path / ".open-arena/harbor" / state  # the run is `harbor`: its folder holds the Harbor trials and each dataset's cells
    kept.parent.mkdir(parents=True)
    kept.write_text("{}")

    with pytest.raises(Refused, match="keeps its own state"):
        executor.run("harbor")

    assert kept.is_file()
