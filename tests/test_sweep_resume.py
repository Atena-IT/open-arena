# License Apache 2.0: (c) 2026 Atena-Reply

"""A sweep resumed from saved state that holds more than its models: a trial of another search space, a model added since."""

import asyncio
import os

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import yaml
from test_sweep import _cells, _config, _fake_model

from openarena.evaluate import run_sweep


@pytest.mark.parametrize("order", ["ascending", "descending"])
@pytest.mark.parametrize("stale", [0, 1])
def test_a_retried_trial_without_a_model_is_skipped_and_the_sweep_goes_on(tmp_path, monkeypatch, stale, order):
    """ABC-357: a trial left in flight by a search space with no `language_model` comes back from the retry queue, and is not read.

    keras-tuner lists the trial files in the filesystem's order, and compares each pair of trials: the order is pinned
    here, in both directions and with the stale trial first and last, since a comparison of a real trial with a stale one raises.
    """
    import json

    import keras_tuner  # after the engine, which sets the Keras backend

    pending = ["right", "wrong"][stale]
    model = {"right": "openai/gpt-4o-mini", "wrong": "openai/gpt-4o"}[pending]
    listed = lambda names: sorted(names, reverse=order == "descending")  # noqa: E731
    glob = keras_tuner.src.backend.io.glob
    monkeypatch.setattr(keras_tuner.src.backend.io, "glob", lambda pattern: listed(glob(pattern)))
    calls = []
    _fake_model(monkeypatch, calls)
    config, state = str(_config(tmp_path)), tmp_path / "state"
    asyncio.run(run_sweep(config, state_dir=state))
    # One cell's trial as an older engine could have left it: in flight, with no model in its values.
    trial_file, oracle_file = state / "qa" / f"trial_{stale}" / "trial.json", state / "qa" / "oracle.json"
    trial, oracle = json.loads(trial_file.read_text()), json.loads(oracle_file.read_text())
    trial.update(status="RUNNING", hyperparameters={"space": [], "values": {}})
    oracle["ongoing_trials"] = {f"tuner0/{stale}": str(stale)}
    trial_file.write_text(json.dumps(trial))
    oracle_file.write_text(json.dumps(oracle))
    again = asyncio.run(run_sweep(config, state_dir=state))
    # The stale trial is no cell: it takes no pending cell's turn, so that model is run and scored, and then cached.
    assert _cells(again)[("right", "reward")] == (1.0, "COMPLETED", "max") and _cells(again)[("wrong", "reward")] == (0.0, "COMPLETED", "max")
    assert calls[6:] == [model] * 3, pending
    assert _cells(asyncio.run(run_sweep(config, state_dir=state))) == _cells(again) and len(calls) == 9


def test_a_model_added_to_an_evaluation_that_already_ran_is_scored_once_and_resumes(tmp_path, monkeypatch):
    """ABC-358: the saved search space lists the models the first run had; a longer list must not break the runs after it."""
    calls = []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    full = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**full, "evaluation": {**full["evaluation"], "language_models": ["right"]}}))
    asyncio.run(run_sweep(str(path), state_dir=state))
    assert calls == ["openai/gpt-4o-mini"] * 3
    path.write_text(yaml.safe_dump(full))  # `wrong` added
    second = asyncio.run(run_sweep(str(path), state_dir=state))
    assert _cells(second)[("wrong", "reward")] == (0.0, "COMPLETED", "max") and calls[3:] == ["openai/gpt-4o"] * 3
    third = asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 6 and _cells(third) == _cells(second)  # nothing runs again
