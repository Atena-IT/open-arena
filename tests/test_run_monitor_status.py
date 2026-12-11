# License Apache 2.0: (c) 2026 Atena-Reply

"""What a sweep's MLflow run says about its cell: FAILED when the cell failed, the batch size the cell used (ABC-177).

A cell none of whose rows got an answer fails in `_NoAnswerGuard.on_test_end`,
which the framework calls outside the `try` that reports an evaluation error to
the callbacks: the cell's run was never told, stayed open, and the next cell's
cleanup (or the end of the process) closed it as FINISHED, with no metrics.
"""

import json

import mlflow
import pytest
import synalinks
import yaml

from openarena.evaluate import _RunMonitor, run_sweep

_SCHEMAS = {
    "input_template": '{"question": {{ question | tojson }}}',
    "output_template": '{"answer": {{ answer | tojson }}}',
    "input_schema": {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
    },
    "output_schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    },
}


def _config(tmp_path, models):
    (tmp_path / "rows.jsonl").write_text(
        "".join(
            json.dumps({"question": f"{i} + {i}?", "answer": str(2 * i)}) + "\n"
            for i in range(6)
        )
    )
    config = {
        # Every call is faked to fail (`mlflow_runs`): no network, no bill.
        "models": {name: {"model": f"openai/{name}"} for name in models},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {
            "qa": {
                "type": "local",
                "config": {
                    "path": str(tmp_path / "rows.jsonl"),
                    "batch_size": 4,
                    **_SCHEMAS,
                },
                "reward": "exact",
            }
        },
        "evaluation": {"name": "e", "language_models": list(models), "datasets": ["qa"]},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture
def mlflow_runs(tmp_path, monkeypatch):
    """Sweep `e` over `models` into a throwaway MLflow store; returns the experiment's runs by model."""

    async def unanswered(self, messages, schema=None, **kwargs):
        return None  # a call that failed, as the framework reports it: no answer, no wait for retries

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", unanswered)
    monkeypatch.setattr(synalinks, "is_observability_enabled", lambda: True)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    events = []

    def sweep(models, **kwargs):
        path = _config(tmp_path, models)
        import asyncio

        asyncio.run(
            run_sweep(
                str(path),
                state_dir=tmp_path / "state",
                no_cache=True,
                mlflow_experiment="sweep",
                mlflow_tracking_uri=uri,
                on_event=events.append,
                **kwargs,
            )
        )
        assert mlflow.active_run() is None
        client = mlflow.MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name("sweep")
        runs = client.search_runs([experiment.experiment_id])
        return {run.data.tags["language_model"]: run for run in runs}

    sweep.events = events
    return sweep


def test_a_failed_cell_is_a_failed_run_even_when_it_is_the_last_cell(mlflow_runs):
    runs = mlflow_runs(["alpha", "beta"])
    assert {m: r.info.status for m, r in runs.items()} == {
        "alpha": "FAILED",
        "beta": "FAILED",
    }


@pytest.mark.parametrize(
    "kwargs, logged, steps",
    [
        # The dataset says 4: its 6 rows are 2 batches, and the framework's `evaluate()` default (32) is not what ran.
        ({}, "4", 2),
        # The run's own batch size overrides the dataset's, and it is the one logged: 3 batches.
        ({"batch_size": 2}, "2", 3),
    ],
)
def test_a_cell_logs_the_batch_size_it_ran_with(mlflow_runs, kwargs, logged, steps):
    (run,) = mlflow_runs(["alpha"], **kwargs).values()
    assert run.data.params["batch_size"] == logged
    # Passing it to `evaluate()` does not batch the batched view again: its steps are the view's.
    assert len([e for e in mlflow_runs.events if e["event"] == "batch"]) == steps


def _monitor(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    return _RunMonitor("sweep", uri, "qa", "alpha", tags={}), mlflow.MlflowClient(tracking_uri=uri)


def test_a_cell_that_reached_its_end_is_not_failed_when_its_run_would_not_close(tmp_path, monkeypatch):
    monitor, client = _monitor(tmp_path)
    monitor.on_test_begin({})
    run_id = monitor._run.info.run_id

    def hiccup(self, logs=None):
        raise RuntimeError("mlflow hiccup")

    monkeypatch.setattr(synalinks.callbacks.Monitor, "on_test_end", hiccup)
    with pytest.warns(UserWarning, match="could not close the run"):
        monitor.on_test_end({})
    monitor.close_open_run()
    assert client.get_run(run_id).info.status == "FINISHED"


def test_a_cell_that_never_reached_its_end_is_failed(tmp_path):
    monitor, client = _monitor(tmp_path)
    monitor.on_test_begin({})
    run_id = monitor._run.info.run_id
    monitor.close_open_run()
    assert client.get_run(run_id).info.status == "FAILED"


def test_a_cell_with_no_batch_size_logs_none(tmp_path):
    # A Harbor cell is one batch: `run_sweep` passes `batch_size=None`, not the framework's 32.
    monitor, client = _monitor(tmp_path)
    monitor.set_params({"batch_size": None, "epochs": 1})
    monitor.on_test_begin({})
    run_id = monitor._run.info.run_id
    monitor.on_test_end({"reward": 1.0})
    assert "batch_size" not in client.get_run(run_id).data.params
