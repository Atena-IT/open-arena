# License Apache 2.0: (c) 2026 Atena-Reply

"""`run_sweep`, end to end on a faked model, and the pieces that turn its trials into the result.

The sweep is run on a local dataset with the language model's call replaced:
no provider, no key. What is held: the result's rows (one per model, dataset
and metric, with its status and direction), the events a run page is told,
the samples it is handed, that a second run on the same state re-runs
nothing, and that `no_cache` does. Then the helpers under it, each on its
own: the long-form rows, the Pareto frontier, the cells and errors read off
a tuner's trials, the metric merge, the grid hand-out.
"""

import asyncio
import contextlib
import copy
import errno
import hashlib
import json
import os
import pathlib
import re
import shutil
import threading
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import pytest
import synalinks
import yaml
from synalinks.src.backend import JsonDataModel

from openarena import evaluate
from openarena.evaluate import (
    SweepCancelled,
    _as_json,
    _first_by_alias,
    _hand_out,
    _num_batches,
    _ProgressCallback,
    _scalars,
    _usage,
    run_sweep,
)
from openarena.results import SweepResults

Q_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}
A_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
ROWS = [{"question": "2 + 2?", "answer": "4"}, {"question": "3 + 3?", "answer": "6"}, {"question": "5 + 5?", "answer": "10"}]


def _fake_model(monkeypatch, calls, *, thinking=False):
    """The model's call replaced: `openai/gpt-4o-mini` answers right, every other model answers "0".

    `thinking` adds the field a chain of thought answers with beside the answer.
    """

    async def fake_call(self, messages, schema=None, **kwargs):
        calls.append(self.model)
        question = messages.get_json()["messages"][-1]["content"]
        right = next(r["answer"] for r in ROWS if r["question"] in question)
        answer = right if self.model == "openai/gpt-4o-mini" else "0"
        return JsonDataModel(json={"thinking": "Let me think.", "answer": answer} if thinking else {"answer": answer}, schema=schema)

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", fake_call)


def _config(tmp_path, *, generator=None, metrics=None, reasoning=None):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(__import__("json").dumps(r) for r in ROWS) + "\n")
    config = {
        "models": {
            "right": {"model": "openai/gpt-4o-mini", **({"params": {"reasoning_effort": reasoning}} if reasoning else {})},
            "wrong": {"model": "openai/gpt-4o", "params": {"temperature": 0.0, **({"reasoning_effort": reasoning} if reasoning else {})}},
        },
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {
            "qa": {
                "type": "local",
                "config": {
                    "path": str(rows),
                    "input_template": '{"question": {{ question | tojson }}}',
                    "output_template": '{"answer": {{ answer | tojson }}}',
                    "input_schema": Q_SCHEMA,
                    "output_schema": A_SCHEMA,
                },
                "reward": "exact",
                "metrics": metrics or [{"class": "answer_accuracy", "alias": "acc"}],
                **({"generator": generator} if generator else {}),
            }
        },
        "evaluation": {"name": "e", "language_models": ["right", "wrong"], "datasets": ["qa"], "batch_size": 2},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _cells(result):
    return {(r["model"], r["metric"]): (r["value"], r["status"], r["direction"]) for r in result["rows"]}


def test_a_sweep_scores_every_model_on_every_dataset_and_tells_the_run_as_it_goes(tmp_path, monkeypatch):
    calls, events, samples = [], [], []
    _fake_model(monkeypatch, calls)
    result = asyncio.run(
        run_sweep(str(_config(tmp_path)), state_dir=tmp_path / "state", on_event=events.append, on_sample=samples.append, samples_per_cell=2)
    )
    assert result["meta"]["models"] == ["right", "wrong"] and result["meta"]["datasets"] == ["qa"]
    assert result["meta"]["metrics"] == ["reward", "acc"]
    assert result["meta"]["directions"] == {"qa": "max"} and result["meta"]["metric_directions"] == {"acc": "max"}
    assert result["meta"]["objectives_by_ds"] == {"qa": [["reward", "max"]]} and result["meta"]["frontier_by_ds"] == {"qa": []}
    cells = _cells(result)
    assert set(cells) == {("right", "reward"), ("right", "acc"), ("wrong", "reward"), ("wrong", "acc")}
    assert all(status == "COMPLETED" and direction == "max" for _, status, direction in cells.values())
    assert {key: value for key, (value, _, _) in cells.items()} == pytest.approx(
        {("right", "reward"): 1.0, ("right", "acc"): 1.0, ("wrong", "reward"): 0.0, ("wrong", "acc"): 0.0}, abs=1e-6
    )
    assert all(r["dataset"] == "qa" and r["on_frontier"] is False for r in result["rows"])
    # Each model was asked each row, by its own id; the model with params was built with them.
    assert sorted(calls) == ["openai/gpt-4o"] * 3 + ["openai/gpt-4o-mini"] * 3

    names = [e["event"] for e in events]
    assert names[:3] == ["sweep_start", "dataset_start", "dataset_ready"] and names[-2:] == ["dataset_end", "sweep_end"]
    # The run's batch size, 2, over 3 rows: two batches per cell, model-major.
    cells = [(e["model"], e["batches_total"]) for e in events if e["event"] == "cell_start"]
    assert cells == [("right", 2), ("wrong", 2)]
    assert [(e["model"], e["batch"]) for e in events if e["event"] == "batch"] == [("right", 1), ("right", 2), ("wrong", 1), ("wrong", 2)]
    ends = {e["model"]: e["metrics"] for e in events if e["event"] == "cell_end"}
    assert ends["right"]["reward"] == 1.0 and ends["wrong"]["reward"] == 0.0 and "acc" in ends["right"]
    [end] = [e for e in events if e["event"] == "dataset_end"]
    assert end["statuses"] == {"right": "COMPLETED", "wrong": "COMPLETED"} and end["rewards"] == {"right": 1.0, "wrong": 0.0} and end["errors"] == {}
    # The first rows of each cell: the same index is the same row for every model.
    assert [(s["model"], s["index"], s["output"]["answer"], s["reward"]) for s in samples] == [
        ("right", 0, "4", 1.0), ("right", 1, "6", 1.0), ("wrong", 0, "0", 0.0), ("wrong", 1, "0", 0.0),
    ]
    assert samples[0]["input"] == {"question": "2 + 2?"} and samples[0]["target"] == {"answer": "4"} and samples[0]["dataset"] == "qa"


def test_each_cell_announces_its_build_before_building_and_starting(tmp_path, monkeypatch):
    # A caller that sets process-wide state for what is built (the MLflow experiment a module traces to)
    # needs to know when each cell's program is built: as the cell starts, not with the grid (ABC-255).
    _fake_model(monkeypatch, [])
    order = []
    real = evaluate.build_program

    async def build_program(model, *args, **kwargs):
        order.append(("built", model))
        if model == "openai/gpt-4o":
            raise RuntimeError("no program")
        return await real(model, *args, **kwargs)

    monkeypatch.setattr(evaluate, "build_program", build_program)
    events = lambda e: e["event"] in ("cell_build", "cell_start") and order.append((e["event"], e["model"]))  # noqa: E731
    with pytest.raises(RuntimeError, match="no program"):
        asyncio.run(run_sweep(str(_config(tmp_path)), state_dir=tmp_path / "state", on_event=events))
    # The second cell's build fails, and was announced all the same.
    assert order == [
        ("cell_build", "right"), ("built", "openai/gpt-4o-mini"), ("cell_start", "right"),
        ("cell_build", "wrong"), ("built", "openai/gpt-4o"),
    ]


def test_the_run_ends_with_what_each_model_paid_per_token(tmp_path, monkeypatch):
    from openarena import run_prices

    calls, events, watched = [], [], []
    _fake_model(monkeypatch, calls)
    paid = {"right": {"input": 2.2e-7, "output": 2.2e-7, "kinds": ["structured"]}}
    inner = run_prices.RunPrices.callback

    def callback(self, entry, dataset_kind):
        watched.append((entry, dataset_kind))
        return inner(self, entry, dataset_kind)

    monkeypatch.setattr(run_prices.RunPrices, "callback", callback)
    monkeypatch.setattr(run_prices.RunPrices, "estimates", lambda self: paid)
    result = asyncio.run(run_sweep(str(_config(tmp_path)), state_dir=tmp_path / "state", on_event=events.append))
    # Each cell's models are watched under the registry entry the axis names, with the dataset's kind.
    assert watched == [("right", "model"), ("wrong", "model")]
    assert events[-1] == {"event": "sweep_end", "last_run_prices": paid}
    assert result["last_run_prices"] == paid


def test_an_openrouter_default_model_is_kept_on_disk_as_its_id_and_routed(tmp_path, monkeypatch):
    import json

    from synalinks.src.backend import config as framework_config

    # The framework's home config in a folder of the test's own, and its process-wide default put back after.
    home = tmp_path / "synalinks-home"
    home.mkdir()
    monkeypatch.setattr(framework_config, "_synalinks_DIR", str(home))
    monkeypatch.setattr(framework_config, "_config_path", str(home / "synalinks.json"))
    monkeypatch.setattr(framework_config, "_DEFAULT_LANGUAGE_MODEL", framework_config._DEFAULT_LANGUAGE_MODEL)
    monkeypatch.setattr(framework_config, "_DEFAULT_LANGUAGE_MODEL_IDENTIFIER", framework_config._DEFAULT_LANGUAGE_MODEL_IDENTIFIER)
    _fake_model(monkeypatch, [])
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["models"]["or"] = {"model": "openrouter/acme/judge"}
    config["evaluation"]["default_language_model"] = "or"
    path.write_text(yaml.safe_dump(config))
    during = []
    on_event = lambda e: e["event"] == "sweep_start" and during.append(synalinks.default_language_model().default_kwargs)  # noqa: E731
    asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=on_event))
    # Persisted as the id it is, as the framework does for any id, not erased.
    assert json.loads((home / "synalinks.json").read_text())["language_model"] == "openrouter/acme/judge"
    # And the model a judge falls back to, while the run lasts, carries the routing every OpenRouter call needs.
    assert during[0]["provider"] == {"require_parameters": True}


def test_a_sweep_records_each_billed_call_for_its_entry(tmp_path, monkeypatch):
    from openarena import run_prices

    async def answer(self, formatted_messages, **kwargs):
        # The provider answered by litellm's mock: real usage and litellm's price, hooks and all.
        kwargs.pop("timeout", None)
        return await litellm.acompletion(model=self.model, messages=formatted_messages, mock_response='{"answer": "4"}', **kwargs)

    monkeypatch.setattr(synalinks.LanguageModel, "_acompletion", answer)
    recorded = []
    inner = run_prices.RunPrices.record

    def record(self, entry, call):
        recorded.append((entry, call.kind, call.cost > 0))
        inner(self, entry, call)

    monkeypatch.setattr(run_prices.RunPrices, "record", record)
    # The prices are worked out off the sweep's event loop: a host's ratio may wait on OpenRouter.
    threads, estimates = [], run_prices.RunPrices.estimates

    def off_the_loop(self):
        threads.append(threading.current_thread())
        return estimates(self)

    monkeypatch.setattr(run_prices.RunPrices, "estimates", off_the_loop)
    result = asyncio.run(run_sweep(str(_config(tmp_path)), state_dir=tmp_path / "state"))
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert sorted(recorded) == [("right", "structured", True)] * 3 + [("wrong", "structured", True)] * 3
    # Three calls each: fewer than a trusted fit needs, so each model gets two approximate prices.
    paid = result["last_run_prices"]
    assert set(paid) == {"right", "wrong"}
    assert all(
        set(p) == {"input", "output", "kinds", "approx"} and p["approx"] is True and p["kinds"] == ["structured"]
        and p["input"] >= 0 and p["output"] >= 0 and p["input"] + p["output"] > 0
        for p in paid.values()
    )


def test_a_similarity_rewards_embedding_spend_is_forwarded_with_every_batch(tmp_path, monkeypatch):
    """The reward's embedding calls, priced by the provider, reach the run page as `reward_embedding_cost`:
    per batch and at the cell's end, apart from a retrieval dataset's `embedding_cost`."""
    price, embedded = 0.001, []  # a fake price per embedding call, in USD

    class _Response(dict):
        _hidden_params = {"response_cost": price}

    async def aembedding(model, input, **kwargs):
        embedded.append(model)
        return _Response(data=[{"embedding": [1.0, float(len(t))]} for t in input], usage={"prompt_tokens": len(input)})

    monkeypatch.setattr(litellm, "aembedding", aembedding)
    _fake_model(monkeypatch, [])
    path = _config(tmp_path, metrics=["reward_embedding_cost"])
    config = yaml.safe_load(path.read_text())
    config["models"]["vec"] = {"model": "openai/text-embedding-3-small", "type": "embedding"}
    config["rewards"] = {"similar": {"type": "cosine_similarity", "config": {"embedding_model": "vec"}}}
    config["datasets"]["qa"]["reward"] = "similar"
    path.write_text(yaml.safe_dump(config))
    events = []
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=events.append))

    batches = [e for e in events if e["event"] == "batch"]
    assert batches and all(e["usage"]["reward_embedding_cost"] > 0 and "embedding_cost" not in e["usage"] for e in batches)
    ends = {e["model"]: e["metrics"] for e in events if e["event"] == "cell_end"}
    for model in ("right", "wrong"):
        # Cumulative over the cell: its last batch says what the cell spent.
        [*_, last] = [e for e in batches if e["model"] == model]
        assert last["usage"]["reward_embedding_cost"] == pytest.approx(ends[model]["reward_embedding_cost"])
    # Every call the reward made, at the provider's price, and nothing else.
    assert sum(ends[m]["reward_embedding_cost"] for m in ends) == pytest.approx(price * len(embedded))
    assert {r["metric"] for r in result["rows"]} == {"reward", "reward_embedding_cost"}


def test_a_second_run_on_the_same_state_reads_the_scores_back_and_no_cache_runs_again(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    config, state = str(_config(tmp_path)), tmp_path / "state"
    first = asyncio.run(run_sweep(config, state_dir=state))
    assert len(calls) == 6
    again = asyncio.run(run_sweep(config, state_dir=state, on_event=events.append))
    assert len(calls) == 6  # nothing re-run
    assert again["rows"] == first["rows"]
    [resumed] = [e for e in events if e["event"] == "dataset_resumed"]
    assert resumed == {"event": "dataset_resumed", "dataset": "qa", "scored": ["right", "wrong"], "retrying": []}
    assert not any(e["event"] == "cell_start" for e in events)
    # A Harbor trial of the earlier run would be kept by a resume (ABC-258); starting over sets the log aside instead.
    (state / "harbor").mkdir()
    (state / "harbor" / "trials.jsonl").write_text('{"trial": "t", "status": "answered"}\n')
    fresh = asyncio.run(run_sweep(config, state_dir=state, no_cache=True))
    assert len(calls) == 12 and fresh["rows"] == first["rows"]
    assert not (state / "harbor" / "trials.jsonl").exists()
    assert [p.read_text() for p in (state / "harbor").glob("trials.*.jsonl")] == ['{"trial": "t", "status": "answered"}\n']
    # Starting over again within the same second keeps both: an archive's name is never reused.
    (state / "harbor" / "trials.jsonl").write_text('{"trial": "u", "status": "answered"}\n')
    [aside] = (state / "harbor").glob("trials.*.jsonl")
    os.utime(state / "harbor" / "trials.jsonl", (aside.stat().st_mtime, aside.stat().st_mtime))
    asyncio.run(run_sweep(config, state_dir=state, no_cache=True))
    assert sorted(p.read_text() for p in (state / "harbor").glob("trials.*.jsonl")) == [
        '{"trial": "t", "status": "answered"}\n', '{"trial": "u", "status": "answered"}\n',
    ]


def test_a_result_says_when_it_was_written_and_which_config_it_came_from(tmp_path, monkeypatch):
    _fake_model(monkeypatch, [])
    path = _config(tmp_path)
    read = hashlib.sha256(path.read_bytes()).hexdigest()
    before = datetime.now(timezone.utc).replace(microsecond=0)

    def rewrite(event):
        if event["event"] == "sweep_end":
            path.write_text("another: config\n")  # by another launch, while this run was going

    meta = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=rewrite))["meta"]
    assert meta["config_hash"] == read  # what `sha256sum config.yaml` says of the file the run read
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", meta["finished_at"])
    assert before <= datetime.fromisoformat(meta["finished_at"]) <= datetime.now(timezone.utc)


def test_a_plain_metric_scores_the_answer_alone_when_the_model_thinks_first(tmp_path, monkeypatch):
    """`chain_of_thought` returns `thinking` beside the answer. `accuracy` once scored it too, against no target field:
    a list, which keras-tuner could not store, so the whole cell failed, its reward with it."""
    _fake_model(monkeypatch, [], thinking=True)
    result = asyncio.run(
        run_sweep(str(_config(tmp_path, generator={"chain_of_thought": True}, metrics=["accuracy"])), state_dir=tmp_path / "state")
    )
    cells = _cells(result)
    assert {status for _, status, _ in cells.values()} == {"COMPLETED"}
    assert {key: value for key, (value, _, _) in cells.items()} == pytest.approx(
        {("right", "reward"): 1.0, ("right", "accuracy"): 1.0, ("wrong", "reward"): 0.0, ("wrong", "accuracy"): 0.0}, abs=1e-6
    )


def test_a_plain_metric_scores_the_answer_alone_when_a_model_keeps_its_native_trace_without_the_toggle(tmp_path, monkeypatch):
    """A model that reasons natively at a level returns `thinking` beside the answer whether or not the dataset asks for it."""
    for model in ("openai/gpt-4o-mini", "openai/gpt-4o"):
        monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "openai", "mode": "chat", "supports_reasoning": True})
    _fake_model(monkeypatch, [], thinking=True)
    result = asyncio.run(run_sweep(str(_config(tmp_path, metrics=["accuracy"], reasoning="low")), state_dir=tmp_path / "state"))
    cells = _cells(result)
    assert {status for _, status, _ in cells.values()} == {"COMPLETED"}
    assert {key: value for key, (value, _, _) in cells.items()} == pytest.approx(
        {("right", "reward"): 1.0, ("right", "accuracy"): 1.0, ("wrong", "reward"): 0.0, ("wrong", "accuracy"): 0.0}, abs=1e-6
    )


def test_a_reward_leaves_a_kept_trace_out_unless_it_is_scoped_masked_or_self_scored():
    assert evaluate._leaving_out_trace({"name": "lm_as_judge"}) == {"name": "lm_as_judge", "out_mask": ["output_thinking"]}
    assert evaluate._leaving_out_trace({"name": "exact_match"}) == {"name": "exact_match", "out_mask": ["thinking"]}
    for spec in ({"name": "harbor_verifier"}, {"name": "exact_match", "answer_fields": ["answer"]}, {"name": "lm_as_judge", "out_mask": ["x"]}, {"name": "lm_as_judge", "out_mask": []}):
        assert evaluate._leaving_out_trace(spec) == spec


def test_a_metric_that_still_returns_a_list_is_averaged_with_a_warning_and_the_cell_keeps_its_metrics(tmp_path, monkeypatch):
    """A mask of the metric's own is left alone, so here `thinking` is scored against nothing: `[answer, 0.0]`."""
    _fake_model(monkeypatch, [], thinking=True)
    metrics = [{"class": "accuracy", "out_mask": ["unused"]}]
    with pytest.warns(UserWarning, match=r"qa · right: metric 'accuracy' gave \[1\.0, 0\.0\]"):
        result = asyncio.run(
            run_sweep(str(_config(tmp_path, generator={"chain_of_thought": True}, metrics=metrics)), state_dir=tmp_path / "state")
        )
    cells = _cells(result)
    assert {status for _, status, _ in cells.values()} == {"COMPLETED"}
    assert {key: value for key, (value, _, _) in cells.items()} == pytest.approx(
        {("right", "reward"): 1.0, ("right", "accuracy"): 0.5, ("wrong", "reward"): 0.0, ("wrong", "accuracy"): 0.0}, abs=1e-6
    )


def test_an_event_callback_can_cancel_the_sweep(tmp_path, monkeypatch):
    import keras_tuner  # after the engine, which sets the Keras backend

    _fake_model(monkeypatch, [])

    def cancel(event):
        if event["event"] == "cell_start":
            raise SweepCancelled("stop")

    with pytest.raises(SweepCancelled):
        asyncio.run(run_sweep(str(_config(tmp_path)), state_dir=tmp_path / "state", on_event=cancel))
    assert issubclass(SweepCancelled, keras_tuner.errors.FatalError)  # what makes the tuner re-raise it


# -- the pieces ------------------------------------------------------------------


def _edited(path, edit):
    """The config at `path` read, `edit`ed (given the parsed mapping) and written back."""
    config = yaml.safe_load(path.read_text())
    edit(config)
    path.write_text(yaml.safe_dump(config))


def test_a_cell_whose_config_is_unchanged_is_served_from_the_cache(tmp_path, monkeypatch):
    """ABC-345: the hash of what a cell is scored from is stored beside its state, and the same config is reused."""
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    config, state = str(_config(tmp_path)), tmp_path / "state"
    asyncio.run(run_sweep(config, state_dir=state))
    stored = json.loads((state / "qa" / "cells.json").read_text())
    assert set(stored["cells"]) == {"right", "wrong"} and all(set(parts) == {"model", "dataset", "reward", "files"} for parts in stored["cells"].values())
    asyncio.run(run_sweep(config, state_dir=state, on_event=events.append))
    assert len(calls) == 6 and not any(e["event"] in ("cell_start", "cell_stale") for e in events)
    assert json.loads((state / "qa" / "cells.json").read_text()) == stored


def test_a_cell_whose_model_changed_under_the_same_entry_name_runs_again_and_says_why(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    first = asyncio.run(run_sweep(str(path), state_dir=state))
    assert _cells(first)[("right", "reward")][0] == 1.0
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini-next"))
    with pytest.warns(UserWarning, match="qa · right: its model changed since it last ran"):
        again = asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    # Only the changed cell ran, and its score is the new model's alone: the old 1.0 is not averaged in.
    assert calls[6:] == ["openai/gpt-4o-mini-next"] * 3
    assert _cells(again)[("right", "reward")] == (0.0, "COMPLETED", "max") and _cells(again)[("wrong", "reward")] == (0.0, "COMPLETED", "max")
    [stale] = [e for e in events if e["event"] == "cell_stale"]
    assert (stale["dataset"], stale["model"], stale["changed"]) == ("qa", "right", ["model"])
    assert [e["model"] for e in events if e["event"] == "cell_start"] == ["right"]
    [resumed] = [e for e in events if e["event"] == "dataset_resumed"]
    assert resumed["scored"] == ["wrong"] and resumed["retrying"] == ["right"]
    # It is now cached under the new config.
    asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 9


def test_every_cell_of_a_dataset_runs_again_when_its_reward_or_dataset_changed(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    _edited(path, lambda c: c["rewards"]["exact"].update(config={"in_mask": ["answer"]}))
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == 12 and [(e["model"], e["changed"]) for e in events if e["event"] == "cell_stale"] == [("right", ["reward"]), ("wrong", ["reward"])]
    events.clear()
    _edited(path, lambda c: c["datasets"]["qa"]["config"].update(input_template='{"question": {{ question | tojson }}} '))
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == 18 and {tuple(e["changed"]) for e in events if e["event"] == "cell_stale"} == {("dataset",)}


def test_a_judge_model_a_reward_names_is_part_of_what_the_reward_is_scored_from(tmp_path, monkeypatch):
    calls = []
    _fake_model(monkeypatch, calls)
    path = _config(tmp_path)
    _edited(path, lambda c: (c["models"].update(judge={"model": "openai/gpt-4o-mini"}), c["rewards"]["exact"].update(config={"language_model": "judge"})))
    raw = yaml.safe_load(path.read_text())
    before = evaluate._fingerprints(raw, "qa", ["right"])
    raw["models"]["judge"]["model"] = "openai/gpt-4o"
    after = evaluate._fingerprints(raw, "qa", ["right"])
    assert before["right"]["reward"] != after["right"]["reward"] and before["right"]["model"] == after["right"]["model"] and before["right"]["dataset"] == after["right"]["dataset"]


def test_a_row_edited_in_place_in_a_local_datasets_file_runs_its_cells_again(tmp_path, monkeypatch):
    """ABC-361: the stored hash covered the config alone, so the old score was shown as the edited file's."""
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state, rows = _config(tmp_path), tmp_path / "state", tmp_path / "rows.jsonl"
    asyncio.run(run_sweep(str(path), state_dir=state))
    rows.write_text(rows.read_text().replace('"answer": "4"', '"answer": "0"'))
    with pytest.warns(UserWarning, match="qa · right: its files changed since it last ran"):
        again = asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == 12 and [e["changed"] for e in events if e["event"] == "cell_stale"] == [["files"], ["files"]]
    assert _cells(again)[("right", "reward")][0] == pytest.approx(2 / 3)


def _hub_config(tmp_path, hub, models=("right", "wrong")):
    """`_config` with its rows in a repository of the `hub` fixture; run with `_commits`."""
    path = _config(tmp_path)
    shutil.copy(tmp_path / "rows.jsonl", hub.folder / "test.jsonl")

    def edit(config):
        config["datasets"]["qa"]["type"] = "huggingface"
        config["datasets"]["qa"]["config"].update(path="org/bench", split="test")
        config["evaluation"]["language_models"] = list(models)

    _edited(path, edit)
    return path


def _commits(path, state, **kwargs):
    """The run's `dataset_revision` per model: every row of a cell says the same, or none does."""
    found = {}
    for row in asyncio.run(run_sweep(str(path), state_dir=state, **kwargs))["rows"]:
        found.setdefault(row["model"], set()).add(row.get("dataset_revision", "not said"))
    return {model: commit for model, [commit] in found.items()}


def test_each_row_says_which_commit_of_a_hub_dataset_its_cell_was_scored_on(tmp_path, monkeypatch, hub):
    calls = []
    _fake_model(monkeypatch, calls)
    old, new = "a" * 40, "b" * 40
    path, state = _hub_config(tmp_path, hub, ["right"]), tmp_path / "state"
    assert _commits(path, state) == {"right": old} and len(calls) == 3
    hub.commit = new
    # The Hub moved: the finished cell is not run again, and says the commit it was scored on. A model added now is asked today's rows.
    _hub_config(tmp_path, hub, ["right", "wrong"])
    for _ in range(2):
        assert _commits(path, state) == {"right": old, "wrong": new} and len(calls) == 6
    _edited(path, lambda c: c["models"]["right"].update(params={"temperature": 0.5}))
    with pytest.warns(UserWarning, match="qa · right: its model changed"):
        assert _commits(path, state) == {"right": new, "wrong": new} and len(calls) == 9
    hub.commit = old
    assert _commits(path, state, no_cache=True) == {"right": old, "wrong": old} and len(calls) == 15


def test_a_cell_saved_before_commits_were_recorded_is_kept_and_says_none(tmp_path, monkeypatch, hub):
    calls = []
    _fake_model(monkeypatch, calls)
    path, state = _hub_config(tmp_path, hub), tmp_path / "state"
    _commits(path, state)
    cells = state / "qa" / "cells.json"
    stored = json.loads(cells.read_text())
    assert {parts.pop("dataset revision") for parts in stored["cells"].values()} == {hub.commit}
    assert all(set(parts) == {"model", "dataset", "reward"} for parts in stored["cells"].values())  # what the engine before this wrote
    cells.write_text(json.dumps(stored))
    for _ in range(2):  # nor on the next run
        assert _commits(path, state) == {"right": "not said", "wrong": "not said"} and len(calls) == 6


def test_a_hub_that_cannot_say_its_commit_stops_nothing_and_no_older_commit_is_said(tmp_path, monkeypatch, hub):
    calls = []
    _fake_model(monkeypatch, calls)
    path, state = _hub_config(tmp_path, hub), tmp_path / "state"

    def stop(event):
        if event["event"] == "cell_start" and event["model"] == "wrong":
            raise SweepCancelled("stop")

    with pytest.raises(SweepCancelled):
        asyncio.run(run_sweep(str(path), state_dir=state, on_event=stop))
    hub.commit = None
    assert _commits(path, state) == {"right": "a" * 40, "wrong": "not said"} and len(calls) == 6


def test_a_workspace_copied_or_checked_out_again_runs_nothing_again(tmp_path, monkeypatch):
    """ABC-361: a copy or a branch switch changes where a file is, its time and maybe its line endings, not what it says."""
    calls = []
    _fake_model(monkeypatch, calls)
    first = tmp_path / "first"
    first.mkdir()
    _edited(_config(first), lambda c: c["datasets"]["qa"]["config"].update(path="rows.jsonl"))
    monkeypatch.chdir(first)
    asyncio.run(run_sweep("config.yaml", state_dir="state"))
    shutil.copytree(first, tmp_path / "copy")
    monkeypatch.chdir(tmp_path / "copy")
    rows = tmp_path / "copy" / "rows.jsonl"
    rows.write_bytes(rows.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    os.utime(rows, (0, 0))
    asyncio.run(run_sweep("config.yaml", state_dir="state"))
    assert len(calls) == 6


def test_files_that_cannot_be_read_this_time_invalidate_nothing(tmp_path, monkeypatch):
    """ABC-361: a read error that passes must not drop scores already paid for."""
    from openarena.datasets import dataset

    calls = []
    _fake_model(monkeypatch, calls)
    path, state, rows = _config(tmp_path), tmp_path / "state", tmp_path / "rows.jsonl"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "qa" / "cells.json"
    stored = json.loads(cells.read_text())

    def lost(file):
        raise OSError(errno.EIO, "Input/output error", str(file))

    with monkeypatch.context() as patch:
        patch.setattr(dataset, "file_digest", lost)
        with pytest.warns(UserWarning, match="qa: .*a change to its files is not noticed"):
            asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 6 and json.loads(cells.read_text()) == stored
    rows.write_text(rows.read_text().replace('"answer": "4"', '"answer": "0"'))
    with pytest.warns(UserWarning, match="its files changed"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 12


def test_state_stored_before_files_were_hashed_is_reused_and_still_notices_a_changed_model(tmp_path, monkeypatch):
    """ABC-361: a run resumed after a deploy pays for no finished cell twice."""
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "qa" / "cells.json"
    stored = json.loads(cells.read_text())
    for parts in stored["cells"].values():
        parts.pop("files", None)  # what 1.2.0 stored
    cells.write_text(json.dumps(stored))
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini-next"))
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert calls[6:] == ["openai/gpt-4o-mini-next"] * 3
    assert [(e["model"], e["changed"]) for e in events if e["event"] == "cell_stale"] == [("right", ["model"])]
    assert all("files" in parts for parts in json.loads(cells.read_text())["cells"].values())


def test_state_from_before_the_hash_existed_is_reused_and_takes_the_current_config(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    (state / "qa" / "cells.json").unlink()  # what an earlier version left: trials, no hash
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini-next"))
    again = asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == 6 and not any(e["event"] in ("cell_start", "cell_stale") for e in events)  # reused, as before
    assert _cells(again)[("right", "reward")][0] == 1.0
    # From then on a change is noticed.
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini"))
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 9


def test_a_changed_cells_harbor_trials_are_set_aside_and_the_others_stay(tmp_path):
    """The answered trials of an earlier attempt are replayed for a cell (ABC-258): not for one whose config changed."""
    log = tmp_path / "harbor" / "trials.jsonl"
    log.parent.mkdir()
    lines = [
        {"dataset": "qa", "model": "right", "trial": "1", "status": "answered"},
        {"dataset": "qa", "model": "wrong", "trial": "2", "status": "answered"},
        {"dataset": "other", "model": "right", "trial": "3", "status": "answered"},
    ]
    log.write_text("".join(json.dumps(line) + "\n" for line in lines) + '{"dataset": "qa", "mod')  # a crash cut the last one short
    evaluate._set_aside_harbor_trials(tmp_path, "qa", "right")
    assert [json.loads(t)["trial"] for t in log.read_text().splitlines()[:-1]] == ["2", "3"] and log.read_text().endswith('"mod')
    [archive] = [p for p in log.parent.glob("trials.*.jsonl")]
    assert [json.loads(t)["trial"] for t in archive.read_text().splitlines()] == ["1"]


# Keys no score depends on: changing one reruns nothing. Anything not listed in `evaluate._NOT_SCORED` is hashed.
_NOT_SCORED_EDITS = {
    "model description": lambda c: c["models"]["right"].update(description="a note"),
    "model tags": lambda c: c["models"]["right"].update(tags=["fast"]),
    "reward description": lambda c: c["rewards"]["exact"].update(description="a note"),
    "reward tags": lambda c: c["rewards"]["exact"].update(tags=["strict"]),
    "dataset description": lambda c: c["datasets"]["qa"].update(description="a note"),
    "dataset tags": lambda c: c["datasets"]["qa"].update(tags=["math"]),
    "dataset config.batch_size": lambda c: c["datasets"]["qa"]["config"].update(batch_size=4),
    "metric unit": lambda c: c["datasets"]["qa"]["metrics"][0].update(unit="points"),
    "metric range": lambda c: c["datasets"]["qa"]["metrics"][0].update(range=[0, 1]),
}


def test_editing_what_no_score_depends_on_reruns_nothing(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    for edit in _NOT_SCORED_EDITS.values():
        _edited(path, edit)
    asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == 6 and not any(e["event"] in ("cell_start", "cell_stale") for e in events)


@pytest.mark.parametrize("name", list(_NOT_SCORED_EDITS))
def test_each_key_no_score_depends_on_is_out_of_the_hash(tmp_path, name):
    raw = yaml.safe_load(_config(tmp_path).read_text())
    before = evaluate._fingerprints(raw, "qa", ["right", "wrong"])
    _NOT_SCORED_EDITS[name](raw)
    assert evaluate._fingerprints(raw, "qa", ["right", "wrong"]) == before


def test_a_unit_is_out_of_the_hash_whatever_else_its_metric_says_and_wherever_it_is_listed(tmp_path):
    raw = yaml.safe_load(_config(tmp_path, metrics=[{"class": "cost"}, "total_tokens"]).read_text())
    raw["evaluation"]["metrics"] = [{"class": "avg_latency"}]
    before = evaluate._fingerprints(raw, "qa", ["right"])
    raw["datasets"]["qa"]["metrics"][0]["unit"] = "USD"
    raw["evaluation"]["metrics"][0]["unit"] = "s"
    assert evaluate._fingerprints(raw, "qa", ["right"]) == before


_BARE, _MAPPED, _LABELLED = "answer_accuracy", {"class": "answer_accuracy"}, {"class": "answer_accuracy", "unit": "points", "range": [0, 1]}


@pytest.mark.parametrize(
    "saved_by, where, before, after, runs_again",
    [
        ("this engine", "datasets", [_BARE], [_LABELLED], False),
        ("this engine", "evaluation", [_LABELLED], [_BARE], False),
        ("1.4.0", "evaluation", [_BARE], [_LABELLED], False),
        ("1.4.0", "datasets", [_MAPPED], [_LABELLED], False),
        ("1.4.0", "datasets", [{"class": "exact_match"}, _BARE], [{"class": "exact_match"}, _LABELLED], False),
        ("this engine", "datasets", [_BARE], [{**_LABELLED, "alias": "acc"}], True),
        ("1.4.0", "datasets", [_BARE], [{**_LABELLED, "direction": "min"}], True),
    ],
    ids=["bare to labelled", "labelled to bare", "old bare", "old mapping", "old, beside a mapping", "an alias too", "old, a direction too"],
)
def test_a_first_unit_on_a_metric_runs_nothing_again(tmp_path, monkeypatch, where, before, after, runs_again, saved_by):
    """However the metric was written, its finished cells are kept; 1.4.0 hashed `metrics:` as written, and had no unit to write."""
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"

    def listing(metrics):
        def edit(c):
            (c["datasets"]["qa"] if where == "datasets" else c["evaluation"])["metrics"] = metrics

        return edit

    _edited(path, listing(before))
    with monkeypatch.context() as old:
        if saved_by == "1.4.0":
            old.setattr(evaluate, "_scored_metrics", lambda metrics, *_: metrics)
        asyncio.run(run_sweep(str(path), state_dir=state))
    _edited(path, listing(after))
    for _ in range(2):  # the second time, from the hash the first one stored
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(calls) == (12 if runs_again else 6)
    assert [e["changed"] for e in events if e["event"] == "cell_stale"] == ([["dataset"]] * 2 if runs_again else [])


def test_a_run_with_nothing_changed_stores_the_hash_of_one_spelling(tmp_path, monkeypatch):
    """What the evaluations guide says to do after 1.4.0: any respelling of the metrics then runs nothing again."""
    calls = []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path, metrics=["exact_match", _MAPPED]), tmp_path / "state"
    with monkeypatch.context() as old:
        old.setattr(evaluate, "_scored_metrics", lambda metrics, *_: metrics)
        asyncio.run(run_sweep(str(path), state_dir=state))
    asyncio.run(run_sweep(str(path), state_dir=state))
    _edited(path, lambda c: c["datasets"]["qa"].update(metrics=[{"class": "exact_match", "unit": "points"}, _LABELLED]))
    asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 6


def test_a_key_the_hash_has_no_exclusion_for_is_in_it(tmp_path):
    """A missed change is worse than a rerun: a `limit`, a metric's `direction` and a key nobody knows all count."""
    raw = yaml.safe_load(_config(tmp_path).read_text())
    before = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    for edit, part in (
        (lambda c: c["datasets"]["qa"]["config"].update(limit=1), "dataset"),
        (lambda c: c["datasets"]["qa"]["config"].update(fetch_batch_size=1), "dataset"),
        (lambda c: c["datasets"]["qa"]["metrics"][0].update(direction="min"), "dataset"),
        (lambda c: c["datasets"]["qa"].update(a_key_nobody_knows=1), "dataset"),
        (lambda c: c["rewards"]["exact"].update(direction="min"), "reward"),
        (lambda c: c["models"]["right"].update(modalities=["text", "image"]), "model"),
    ):
        changed = copy.deepcopy(raw)
        edit(changed)
        after = evaluate._fingerprints(changed, "qa", ["right"])["right"]
        assert [k for k in before if before[k] != after[k]] == [part], edit


@pytest.mark.parametrize(
    "reward, runs_again",
    [
        ({"type": "lm_as_judge", "config": {"language_model": "judge", "instructions": "Assegna un voto da 1 a 5."}}, True),
        ({"type": "multi_judge_panel", "config": {"panel_language_models": ["judge"], "smart_language_model": "judge", "instructions": "Grade 1 to 5."}}, True),
        ({"type": "lm_as_judge", "config": {"language_model": "judge"}}, False),  # the framework's own instructions say the scale
        ({"type": "lm_as_judge", "config": {"language_model": "judge", "instructions": "  "}}, False),
        ({"type": "rlm_as_judge", "config": {"language_model": "judge", "instructions": "Grade 1 to 5."}}, False),  # another scale: not advised
        ({"type": "exact_match", "config": {}}, False),
    ],
    ids=["judge", "panel", "no instructions", "blank instructions", "rating judge", "deterministic"],
)
def test_the_cells_of_a_judge_told_its_scale_run_again_and_no_other_reward_does(tmp_path, monkeypatch, reward, runs_again):
    """A cell cached before `get` ended a judge's instructions with its scale was scored without it: its reward entry is the same, its prompt is not."""
    raw = yaml.safe_load(_config(tmp_path).read_text())
    raw["models"]["judge"] = {"model": "openai/gpt-4o-mini"}
    raw["rewards"]["exact"] = reward
    now = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    monkeypatch.setattr(evaluate, "_scale_part", lambda reward: [])  # the hash as it was before
    stored = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    assert [k for k in now if now[k] != stored[k]] == (["reward"] if runs_again else [])


@pytest.mark.parametrize(
    "metric, runs_again",
    [
        ({"class": "lm_as_judge", "language_model": "judge", "instructions": "Assegna un voto da 1 a 5."}, True),
        ({"class": "LMAsJudge", "language_model": "judge", "instructions": "Grade 1 to 5."}, True),  # the class as written in a config
        ({"class": "multi_judge_panel", "panel_language_models": ["judge"], "smart_language_model": "judge", "instructions": "Grade 1 to 5."}, True),
        ({"class": "lm_as_judge", "language_model": "judge"}, False),  # the framework's own instructions say the scale
        ({"class": "rlm_as_judge", "language_model": "judge", "instructions": "Grade 1 to 5."}, False),  # another scale: not advised
        ({"class": "total_tokens"}, False),
        ("cost", False),
    ],
    ids=["judge", "judge as written", "panel", "no instructions", "rating judge", "plain metric", "bare metric"],
)
@pytest.mark.parametrize("where", ["dataset", "evaluation"])
def test_the_cells_of_a_judge_under_metrics_told_its_scale_run_again_and_no_other_metric_does(tmp_path, monkeypatch, metric, runs_again, where):
    """The cell of a dataset whose `reward` is such a judge ran again; a metric is told its scale the same way, so its finished cells must too."""
    raw = yaml.safe_load(_config(tmp_path).read_text())
    raw["models"]["judge"] = {"model": "openai/gpt-4o-mini"}
    if where == "dataset":
        raw["datasets"]["qa"]["metrics"] = [metric]
    else:
        raw["evaluation"]["metrics"] = [metric]
    now = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    monkeypatch.setattr(evaluate, "_scale_part", lambda reward: [])  # the hash as it was before
    stored = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    assert [k for k in now if now[k] != stored[k]] == (["reward"] if runs_again else [])


@pytest.mark.parametrize(
    "metric, runs_again",
    [
        ("accuracy", True),
        ({"class": "Accuracy", "alias": "words"}, True),  # the class as written in a config
        ({"class": "categorical_accuracy"}, True),
        ({"class": "CategoricalAccuracy", "average": "macro"}, True),
        ("binary_accuracy", False),
        ("answer_accuracy", False),  # a reward: each row graded alone, as before
        ("f1_score", False),
        ("cost", False),
    ],
    ids=str,
)
@pytest.mark.parametrize("where", ["dataset", "evaluation"])
def test_the_cells_scored_by_a_metric_the_framework_changed_run_again_and_no_other_does(tmp_path, monkeypatch, metric, runs_again, where):
    """synalinks 0.11.7.post2 averages the rows where it pooled them: a cell kept from before beside a new one would compare two counts."""
    raw = yaml.safe_load(_config(tmp_path).read_text())
    raw["datasets"]["qa"]["metrics"], raw["evaluation"]["metrics"] = ([metric], []) if where == "dataset" else ([], [metric])
    now = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    monkeypatch.setattr(evaluate, "_RESCORED", {})  # the hash as it was before
    stored = evaluate._fingerprints(raw, "qa", ["right"])["right"]
    assert [k for k in now if now[k] != stored[k]] == (["reward"] if runs_again else [])


def test_accuracy_is_the_mean_of_the_rows_as_the_datasets_guide_says():
    """The four rows of docs/guides/datasets.md: pooled, they read 0.5556."""

    class Answer(synalinks.DataModel):
        answer: str

    async def run(metric) -> float:
        for right, said in (("red green blue", "red green"), ("Paris", "Paris is the capital of France"), ("cat", "cat"), ("blue sky", "blue")):
            await metric.update_state(Answer(answer=right), Answer(answer=said))
        return float(metric.result())

    assert asyncio.run(run(synalinks.metrics.Accuracy(average="macro"))) == pytest.approx(0.625, abs=1e-3)
    assert asyncio.run(run(synalinks.metrics.F1Score(average="macro"))) == pytest.approx(0.7143, abs=1e-3)


def test_the_description_of_an_entry_a_model_names_is_out_of_the_hash_too(tmp_path):
    raw = yaml.safe_load(_config(tmp_path).read_text())
    raw["models"]["judge"] = {"model": "openai/gpt-4o-mini"}
    raw["rewards"]["exact"]["config"] = {"language_model": "judge"}
    before = evaluate._fingerprints(raw, "qa", ["right"])
    raw["models"]["judge"]["description"] = "the judge"
    assert evaluate._fingerprints(raw, "qa", ["right"]) == before


def _with_default(raw, *, reward=None, metrics=None, **defaults):
    """`raw` with a judge and an embedder in the registry, the evaluation's defaults, and optionally another reward or metrics."""
    raw = copy.deepcopy(raw)
    raw["models"]["judge"] = {"model": "openai/gpt-4o-mini"}
    raw["models"]["embedder"] = {"model": "openai/text-embedding-3-small", "type": "embedding"}
    raw["evaluation"].update(defaults)
    if reward is not None:
        raw["rewards"]["exact"] = reward
    if metrics is not None:
        raw["datasets"]["qa"]["metrics"] = metrics
    return raw


def _reward_hash(raw):
    return evaluate._fingerprints(raw, "qa", ["right"])["right"]["reward"]


def test_the_evaluations_default_models_are_in_the_reward_hash_only_when_the_reward_falls_back_to_them(tmp_path):
    raw = yaml.safe_load(_config(tmp_path).read_text())
    # A reward with no model, and a metric with none: neither default is read.
    plain = _with_default(raw, default_language_model="judge", default_embedding_model="embedder")
    assert _reward_hash(plain) == _reward_hash(_with_default(raw, default_language_model="right", default_embedding_model="wrong"))
    assert _reward_hash(plain) == _reward_hash(raw)
    # A judge that names no model takes the default language model, not the embedding one.
    judge = {"type": "lm_as_judge"}
    assert _reward_hash(_with_default(raw, reward=judge, default_language_model="judge")) != _reward_hash(_with_default(raw, reward=judge, default_language_model="right"))
    assert _reward_hash(_with_default(raw, reward=judge, default_embedding_model="embedder")) == _reward_hash(_with_default(raw, reward=judge, default_embedding_model="wrong"))
    # One that names its own does not.
    own = {"type": "lm_as_judge", "config": {"language_model": "judge"}}
    assert _reward_hash(_with_default(raw, reward=own, default_language_model="right")) == _reward_hash(_with_default(raw, reward=own, default_language_model="wrong"))
    # An embedding reward that names none takes the default embedding model.
    cosine = {"type": "cosine_similarity"}
    assert _reward_hash(_with_default(raw, reward=cosine, default_embedding_model="embedder")) != _reward_hash(_with_default(raw, reward=cosine, default_embedding_model="wrong"))
    assert _reward_hash(_with_default(raw, reward=cosine, default_language_model="judge")) == _reward_hash(_with_default(raw, reward=cosine, default_language_model="right"))


def test_a_metric_that_falls_back_to_a_default_model_puts_it_in_the_hash(tmp_path):
    raw = yaml.safe_load(_config(tmp_path).read_text())
    counted = [{"class": "total_tokens"}, "cost"]
    assert _reward_hash(_with_default(raw, metrics=counted, default_language_model="judge")) == _reward_hash(_with_default(raw, metrics=counted, default_language_model="right"))
    judged = [{"class": "lm_as_judge"}]
    assert _reward_hash(_with_default(raw, metrics=judged, default_language_model="judge")) != _reward_hash(_with_default(raw, metrics=judged, default_language_model="right"))
    # A metric the engine cannot place may use either: the default stays in.
    unknown = [{"class": "NotAMetricAnyoneKnows"}]
    assert _reward_hash(_with_default(raw, metrics=unknown, default_language_model="judge")) != _reward_hash(_with_default(raw, metrics=unknown, default_language_model="right"))


def test_cells_of_another_scheme_version_are_reused_and_take_the_current_config(tmp_path, monkeypatch):
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "qa" / "cells.json"
    current = json.loads(cells.read_text())
    assert current["version"] == evaluate.CELLS_VERSION and set(current["cells"]) == {"right", "wrong"}
    # A version of the code to come, and the layout this one had before it was versioned: neither is read.
    for stored in ({"version": evaluate.CELLS_VERSION + 1, "cells": {"right": {"model": "0"}}}, {"right": {"model": "0"}}, {"version": 1, "cells": []}, []):
        cells.write_text(json.dumps(stored))
        asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
        assert json.loads(cells.read_text()) == current
    assert len(calls) == 6 and not any(e["event"] in ("cell_start", "cell_stale") for e in events)
    # The change made on the run that took the new version is not noticed, the one after it is.
    cells.write_text(json.dumps({"version": 0, "cells": {}}))
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini-next"))
    asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 6
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini"))
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(calls) == 9


def test_cells_json_is_put_in_place_whole_or_not_at_all(tmp_path, monkeypatch):
    calls = []
    _fake_model(monkeypatch, calls)
    path, state = _config(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "qa" / "cells.json"
    stored = cells.read_text()
    assert not list(cells.parent.glob("cells.json.*"))  # nothing left beside it
    _edited(path, lambda c: c["models"]["right"].update(model="openai/gpt-4o-mini-next"))
    replace = pathlib.Path.replace

    def crash(self, target):
        if self.name == "cells.json.new":
            raise OSError("the disk went away")
        return replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", crash)
    with pytest.raises(OSError, match="the disk went away"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert cells.read_text() == stored  # the old one, whole: the next run finds the change again
    monkeypatch.undo()
    _fake_model(monkeypatch, calls)
    with pytest.warns(UserWarning, match="its model changed"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert json.loads(cells.read_text())["cells"]["right"]["model"] != json.loads(stored)["cells"]["right"]["model"]


class _Metrics:
    def __init__(self, values):
        self.values = values

    def get_best_value(self, key):
        if key not in self.values:
            raise KeyError(key)
        return self.values[key]


def _hyperparameters(model):
    """A real tuner `HyperParameters` holding a trial's model, none for `None`: its `.get` raises `KeyError` for a name it does not hold."""
    import keras_tuner  # after the engine, which sets the Keras backend

    hyperparameters = keras_tuner.HyperParameters()
    if model is not None:
        hyperparameters.Fixed("language_model", model)
    return hyperparameters


def _oracle(**trials):
    """A dataset's tuner: `model=(status, values, message)` per trial, plus one of another search space."""
    stale = SimpleNamespace(hyperparameters=_hyperparameters(None), status="COMPLETED", metrics=_Metrics({"reward": 1.0}), message=None)
    return SimpleNamespace(trials={
        **{model: SimpleNamespace(hyperparameters=_hyperparameters(model), status=status, metrics=_Metrics(values), message=message) for model, (status, values, message) in trials.items()},
        "stale": stale,
    })


def test_every_trial_is_read_into_one_row_per_model_dataset_and_metric():
    results = SweepResults(["a", "b", "c"], ["d", "e"])
    results.read(
        "d",
        _oracle(
            a=("COMPLETED", {"reward": 0.5, "acc": 0.25}, None),
            b=("FAILED", {}, "Traceback (most recent call last):\n  File x\nRuntimeError: no row got an answer\n"),
            c=("INVALID", {}, "  "),
        ),
        [("acc", "max"), ("cost", "min")],
        "min",
        [("reward", "min")],
    )
    assert results.metrics == ["reward", "acc", "cost"] and results.errors == {"d": {"b": "RuntimeError: no row got an answer", "c": "  "}}
    assert results.status("a", "d") == "COMPLETED" and results.status("b", "d") == "FAILED" and results.status("a", "e") is None
    assert results.value("a", "d") == 0.5 and results.value("a", "d", "acc") == 0.25 and results.value("a", "d", "cost") is None
    rows = results.rows()
    assert [(r["model"], r["dataset"], r["metric"]) for r in rows[:4]] == [("a", "d", "reward"), ("a", "d", "acc"), ("a", "d", "cost"), ("b", "d", "reward")]
    assert len(rows) == 3 * 2 * 3 and [r["dataset"] for r in rows[9:12]] == ["e"] * 3
    assert rows[0] == {"model": "a", "dataset": "d", "metric": "reward", "value": 0.5, "status": "COMPLETED", "direction": "min", "on_frontier": False}
    assert rows[2]["direction"] == "min" and rows[3]["value"] is None and rows[3]["status"] == "FAILED"
    assert rows[9]["status"] is None and rows[9]["direction"] == "max"  # a dataset never read: no reward direction either
    assert results.meta("c.yaml") == {
        "config": "c.yaml", "models": ["a", "b", "c"], "datasets": ["d", "e"], "metrics": ["reward", "acc", "cost"],
        "directions": {"d": "min"}, "metric_directions": {"acc": "max", "cost": "min"},
        "objectives_by_ds": {"d": [["reward", "min"]]}, "frontier_by_ds": {"d": []},
    }


def test_the_frontier_keeps_the_models_no_other_dominates_and_leaves_out_the_unscored():
    results = SweepResults(["cheap", "good", "bad", "tie", "half"], ["d"])
    results.read(
        "d",
        _oracle(
            cheap=("COMPLETED", {"reward": 0.5, "cost": 0.1}, None),
            good=("COMPLETED", {"reward": 0.9, "cost": 1.0}, None),
            bad=("COMPLETED", {"reward": 0.4, "cost": 2.0}, None),
            tie=("COMPLETED", {"reward": 0.9, "cost": 1.0}, None),
            half=("COMPLETED", {"reward": 1.0}, None),  # no cost: cannot be compared
        ),
        [("cost", "min")],
        "max",
        [("reward", "max"), ("cost", "min")],
    )
    assert results.frontier("d") == ["cheap", "good", "tie"] and results.frontier("e") == []
    assert {r["model"] for r in results.rows() if r["on_frontier"]} == {"cheap", "good", "tie"}
    assert results.meta("c.yaml")["frontier_by_ds"] == {"d": ["cheap", "good", "tie"]}
    alone = SweepResults(["bad"], ["d"])
    alone.read("d", _oracle(bad=("COMPLETED", {"reward": 0.4, "cost": 2.0}, None)), [("cost", "min")], "max", [("reward", "max")])
    assert alone.frontier("d") == []  # one objective: no frontier to speak of


def test_a_metrics_unit_and_range_are_its_datasets_own(tmp_path, monkeypatch):
    """Two datasets may give one alias two scales, and the evaluation's is for the ones that give none."""
    _fake_model(monkeypatch, [])
    path = _config(tmp_path, metrics=[{"class": "answer_accuracy", "alias": "acc", "unit": "points", "range": [0, 1]}])

    def two_more(config):
        qa = config["datasets"]["qa"]
        config["datasets"]["other"] = {**qa, "metrics": [{"class": "answer_accuracy", "alias": "acc", "unit": "marks"}]}
        config["datasets"]["bare"] = {k: v for k, v in qa.items() if k != "metrics"}
        config["evaluation"].update(datasets=["qa", "other", "bare"], metrics=[{"class": "answer_accuracy", "alias": "acc", "range": [0, 10]}])

    _edited(path, two_more)
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state"))
    said = {(r["dataset"], r["metric"]): {k: r[k] for k in ("unit", "range") if k in r} for r in result["rows"]}
    assert said == {
        ("qa", "reward"): {}, ("qa", "acc"): {"unit": "points", "range": [0, 1]},
        ("other", "reward"): {}, ("other", "acc"): {"unit": "marks"},
        ("bare", "reward"): {}, ("bare", "acc"): {"range": [0, 10]},
    }
    assert json.loads(json.dumps(result["rows"])) == result["rows"]


def test_metric_lists_merge_by_alias_first_wins():
    per_dataset = [("acc", "ds-acc", "max", True), ("cost", "ds-cost", "min", False)]
    everywhere = [("acc", "global-acc", "max", False), ("latency", "global-latency", "min", False)]
    assert _first_by_alias(per_dataset, everywhere) == [per_dataset[0], per_dataset[1], everywhere[1]]
    assert _first_by_alias([], []) == []


def test_the_grid_hands_out_one_trial_per_model_then_stops():
    oracle = SimpleNamespace()
    _hand_out(oracle, ["a", "b"])
    assert oracle.populate_space("t0") == {"status": "RUNNING", "values": {"language_model": "a"}}
    assert oracle.populate_space("t1") == {"status": "RUNNING", "values": {"language_model": "b"}}
    assert oracle.populate_space("t2") == {"status": "STOPPED", "values": None}


def test_a_cell_is_not_ranked_before_it_is_scored(monkeypatch, tmp_path):
    """Harbor cells end on threads of their own. keras-tuner's `end_trial` ranks every completed trial, and one not yet
    scored raised there with the oracle's lock held: the other cells waited for it for ever."""
    from keras_tuner import Objective
    from keras_tuner.src.tuners.gridsearch import GridSearchOracle

    oracle = GridSearchOracle(objective=Objective("reward", "max"))
    oracle._set_project_dir(tmp_path, "grid")
    _hand_out(oracle, ["a", "b"])
    trials = [oracle.create_trial("0"), oracle.create_trial("1")]
    tuner = SimpleNamespace(oracle=oracle, project_name="grid", on_trial_begin=lambda trial: None, on_trial_end=oracle.end_trial)

    async def scored(tuner, trial, **kwargs):
        return {"reward": 1.0}

    lock = evaluate._TUNER

    class AnotherCellEnding:
        """The sweep's lock, the trials ranked first: what the cell holding it does while this one waits."""

        def __enter__(self):
            oracle.get_best_trials()
            return lock.__enter__()

        def __exit__(self, *error):
            return lock.__exit__(*error)

    monkeypatch.setattr(evaluate, "run_trial_async", scored)
    monkeypatch.setattr(evaluate, "_TUNER", AnotherCellEnding())

    for trial in trials:
        asyncio.run(evaluate._run_cell(tuner, trial))
    assert [t.status for t in trials] == ["COMPLETED", "COMPLETED"]


def test_a_cell_without_its_objective_leaves_the_oracle_free(monkeypatch, tmp_path):
    """keras-tuner keeps its lock when `update_trial` raises: a Harbor cell on another thread would wait for ever."""
    from keras_tuner import Objective
    from keras_tuner.src.engine.oracle import LOCKS
    from keras_tuner.src.tuners.gridsearch import GridSearchOracle

    oracle = GridSearchOracle(objective=Objective("reward", "max"))
    oracle._set_project_dir(tmp_path, "grid")
    _hand_out(oracle, ["a"])
    trial = oracle.create_trial("0")
    tuner = SimpleNamespace(oracle=oracle, project_name="grid", on_trial_begin=lambda trial: None, on_trial_end=oracle.end_trial)

    async def unscored(tuner, trial, **kwargs):
        return {"reward": None, "other": 1.0}

    monkeypatch.setattr(evaluate, "run_trial_async", unscored)
    with pytest.warns(UserWarning, match="not a number"):
        asyncio.run(evaluate._run_cell(tuner, trial))
    assert trial.status == "FAILED" and "Objective value missing" in trial.message
    assert not LOCKS[oracle].locked()


def test_a_dataset_without_a_length_has_no_batch_count():
    class Unknown:
        def __len__(self):
            raise NotImplementedError

    assert _num_batches(Unknown()) is None and _num_batches(object()) is None and _num_batches([1, 2]) == 2


def test_the_progress_callback_reports_each_batch_with_its_usage_and_the_cell_with_its_metrics():
    events = []
    callback = _ProgressCallback(events.append, "d", "m", [1, 2, 3])
    callback.on_test_begin()
    callback.on_test_batch_end(0, {"reward": 0.5, "cost": 0.01, "input_tokens": 12, "note": "text"})
    callback.on_test_batch_end(1, {})
    with pytest.warns(UserWarning, match="d · m: metric 'name' is 'x', not a number: left out"):
        callback.on_test_end({"reward": 0.75, "acc": 1, "name": "x"})
    assert events == [
        {"event": "batch", "dataset": "d", "model": "m", "batch": 1, "batches_total": 3, "reward": 0.5, "usage": {"cost": 0.01, "input_tokens": 12.0}},
        {"event": "batch", "dataset": "d", "model": "m", "batch": 2, "batches_total": 3, "reward": None, "usage": {}},
        {"event": "cell_end", "dataset": "d", "model": "m", "metrics": {"reward": 0.75, "acc": 1.0}},
    ]
    assert _usage({"cost": "1", "reward_cost": 2, "other": 3}) == {"reward_cost": 2.0}


def test_a_metric_value_is_a_number_a_list_is_averaged_and_anything_else_left_out_with_a_warning():
    import numpy as np

    assert _scalars({"a": 1, "b": 0.5, "c": np.float32(0.25), "d": True}, "d · m") == {"a": 1.0, "b": 0.5, "c": 0.25, "d": 1.0}
    with pytest.warns(UserWarning, match=r"d · m: metric 'acc' gave \[1\.0, 0\.0\], a list: kept as its mean, 0\.5"):
        assert _scalars({"acc": [1.0, 0.0], "reward": 1.0}, "d · m") == {"acc": 0.5, "reward": 1.0}
    with pytest.warns(UserWarning) as caught:  # the `val_` copy of a metric is not warned about twice
        assert _scalars({"acc": [1.0, 0.0], "val_acc": [1.0, 0.0]}, "d · m") == {"acc": 0.5, "val_acc": 0.5}
    assert len(caught) == 1
    for bad in ([], "text", None, [1, "a"], [[1], [1, 2]]):
        with pytest.warns(UserWarning, match="metric 'm' is .*, not a number: left out"):
            assert _scalars({"m": bad, "reward": 1.0}, "d · m") == {"reward": 1.0}


def test_a_symbolic_batch_has_no_json():
    assert _as_json(None) is None
    assert _as_json(synalinks.SymbolicDataModel(schema=Q_SCHEMA)) is None
    assert _as_json(JsonDataModel(json={"question": "q"}, schema=Q_SCHEMA)) == {"question": "q"}
    assert evaluate.DEFAULT_STATE_DIR.name == ".open-arena"


def test_a_cell_that_failed_is_run_again_on_resume_and_scores_once_the_model_answers(tmp_path, monkeypatch):
    """A model down on the first run: its cell FAILED, with why; the resume retries that cell alone."""
    calls, events = [], []
    _fake_model(monkeypatch, calls)
    down = {"openai/gpt-4o"}
    real_call = synalinks.LanguageModel.__call__

    async def flaky(self, messages, schema=None, **kwargs):
        if self.model in down:
            raise RuntimeError("connection refused")
        return await real_call(self, messages, schema=schema, **kwargs)

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", flaky)
    config, state = str(_config(tmp_path)), tmp_path / "state"
    first = asyncio.run(run_sweep(config, state_dir=state, on_event=events.append))
    cells = _cells(first)
    assert cells[("right", "reward")] == (1.0, "COMPLETED", "max") and cells[("wrong", "reward")][:2] == (None, "FAILED")
    [end] = [e for e in events if e["event"] == "dataset_end"]
    assert end["statuses"] == {"right": "COMPLETED", "wrong": "FAILED"} and end["errors"] == {"wrong": "RuntimeError: connection refused"}
    down.clear()
    events.clear()
    again = asyncio.run(run_sweep(config, state_dir=state, on_event=events.append))
    [resumed] = [e for e in events if e["event"] == "dataset_resumed"]
    assert resumed["scored"] == ["right"] and resumed["retrying"] == ["wrong"]
    assert [e["model"] for e in events if e["event"] == "cell_start"] == ["wrong"]
    assert _cells(again)[("wrong", "reward")] == (0.0, "COMPLETED", "max") and calls.count("openai/gpt-4o-mini") == 3


def test_metrics_are_built_from_the_rewards_or_the_frameworks_and_a_bad_one_fails_early():
    from openarena.config import MetricEntry
    from openarena.evaluate import _instantiate_metrics

    entries = [MetricEntry.model_validate(m) for m in ("cost", {"class": "exact_match", "alias": "em"}, {"class": "avg_latency", "direction": "max"})]
    built = _instantiate_metrics(entries, context="metrics", target=["answer"])
    assert [(alias, direction, objective) for alias, _, direction, objective in built] == [("cost", "min", False), ("em", "max", False), ("avg_latency", "max", False)]
    assert isinstance(built[0][1], synalinks.metrics.Cost) and isinstance(built[1][1], synalinks.metrics.MeanMetricWrapper)
    assert built[1][1]._fn.fields == ["answer"]  # a reward metric is scoped to the answer like the reward
    judged = _instantiate_metrics([MetricEntry.model_validate({"class": "lm_as_judge", "language_model": {"model": "openai/gpt-4o", "temperature": 0.0}})], context="metrics")
    assert judged[0][1]._fn.name == "lm_as_judge"
    with pytest.raises(ValueError, match="Could not interpret metric identifier: nope"):
        _instantiate_metrics([MetricEntry.model_validate("nope")], context="metrics")
    with pytest.raises(ValueError, match="metrics: metric alias 'reward' collides with the primary metric"):
        _instantiate_metrics([MetricEntry.model_validate({"class": "exact_match", "alias": "reward"})], context="metrics")


def test_a_plain_metric_leaves_out_what_the_program_returns_beside_the_answer_unless_it_has_a_mask_of_its_own():
    from openarena.config import MetricEntry
    from openarena.evaluate import _instantiate_metrics

    def build(entry, **kwargs):
        return _instantiate_metrics([MetricEntry.model_validate(entry)], context="metrics", **kwargs)[0][1]

    def scoped(entry, **kwargs):
        return hasattr(build(entry, **kwargs), "leave_out")

    assert scoped("accuracy", beside=["thinking"]) and scoped({"class": "f1_score", "average": "macro"}, beside=["thinking"])
    assert not scoped("accuracy")  # nothing is returned beside the answer
    for own in ({"out_mask": ["x"]}, {"out_mask": []}, {"in_mask": ["answer"]}, {"out_mask_pattern": "x"}):
        assert not scoped({"class": "accuracy", **own}, beside=["thinking"])  # a mask of the user's, even an empty one, is left as written
    assert not scoped("cost", beside=["thinking"])  # takes no masks
    assert not scoped("exact_match", beside=["thinking"])  # a reward is scoped to the target

    def score(true, pred, schema, **kwargs):
        metric = build({"class": "accuracy", "average": "macro"}, **kwargs)
        asyncio.run(metric.update_state(JsonDataModel(json=true, schema=schema), JsonDataModel(json=pred, schema=schema)))
        return metric.result()

    # Only the extra top-level field is left out: the answer is compared whole, nested objects included.
    obj = {"type": "object", "properties": {"text": {"type": "string"}, "label": {"type": "string"}}}
    schema = {"type": "object", "properties": {"thinking": {"type": "string"}, "text": {"type": "string"}, "answer": obj}}
    assert score({"answer": {"text": "alpha", "label": "beta"}}, {"thinking": "hm", "answer": {"text": "alpha", "label": "beta"}}, schema, beside=["thinking"]) == pytest.approx(1.0, abs=1e-6)
    # A returned input named like a field inside the answer does not take that field out of it.
    wrong = {"text": "the question", "answer": {"text": "WRONG", "label": "beta"}}
    assert score({"answer": {"text": "right", "label": "beta"}}, wrong, schema, beside=["text"]) == pytest.approx(0.5, abs=1e-3)  # text wrong, label right


def test_an_unknown_reward_is_left_for_the_builder_to_refuse():
    from openarena.evaluate import _scope_to_answer

    assert _scope_to_answer({"name": "nope"}, ["answer"]) == {"name": "nope"}
    assert _scope_to_answer({"name": "harbor_verifier"}, ["answer"]) == {"name": "harbor_verifier"}  # self-scored: reads no target
    assert _scope_to_answer({"name": "exact_match"}, []) == {"name": "exact_match"}  # no target fields known


def test_a_cells_error_keeps_every_line_of_its_exceptions_message():
    import traceback

    from openarena.results import MAX_ERROR, _last_line

    import keras_tuner  # after the engine, which sets the Keras backend

    def failed(message):
        try:
            try:
                raise ValueError("the first one")
            except ValueError:
                raise keras_tuner.errors.FailedTrialError(message) from None
        except keras_tuner.errors.FailedTrialError:
            return traceback.format_exc()

    # What a refused field looks like in pydantic's own words: the field is on a line before the last one.
    refused = "none of the 1 Harbor task(s) got an answer; the first: 1 validation error for X\nfield\n  Extra inputs are not permitted [type=extra_forbidden]\n    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden"
    said = _last_line(failed(refused))
    assert said.startswith("none of the 1 Harbor task(s) got an answer; the first: 1 validation error for X field Extra inputs are not permitted")
    assert "\n" not in said and said.endswith("extra_forbidden")
    # The value pydantic quotes is left out: a row's text, or a secret, is not the cell's error.
    leaked = failed("1 validation error for X\nfield\n  Extra inputs are not permitted [type=extra_forbidden, input_value='hunter2, and more', input_type=str]")
    assert "hunter2" not in _last_line(leaked) and "[type=extra_forbidden, input_type=str]" in _last_line(leaked)
    # A one-line message reads as `<model> failed: <why>` does, without the exception's path (ABC-377), and a long one is cut.
    assert _last_line(failed("no row got an answer")) == "no row got an answer"
    try:
        raise ValueError("bad")
    except ValueError:
        assert _last_line(traceback.format_exc()) == "ValueError: bad"  # any other exception keeps its name
    assert len(_last_line(failed("x" * 5000))) == MAX_ERROR


# Of the batch's two rows one is answered right: the number each metric gives says which `k` it was built with.
@pytest.mark.parametrize("name, at_1, at_2", [("pass_at_k", 0.25, 0.5), ("pass_hat_k", 0.25, 0.0), ("gap_k", 0.0, 0.5)])
def test_a_sampled_metric_written_with_k_builds_and_scores_with_it(tmp_path, monkeypatch, name, at_1, at_2):
    async def one_right(self, messages, schema=None, **kwargs):
        right = "2 + 2?" in messages.get_json()["messages"][-1]["content"]
        return JsonDataModel(json={"answer": "4" if right else "0"}, schema=schema)

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", one_right)
    metrics = [name, {"class": name, "k": 2, "name": f"{name}_2"}]
    result = asyncio.run(run_sweep(str(_config(tmp_path, metrics=metrics)), state_dir=tmp_path / "state"))
    cells = _cells(result)
    assert cells[("right", "reward")][1] == "COMPLETED"
    assert cells[("right", name)][0] == pytest.approx(at_1) and cells[("right", f"{name}_2")][0] == pytest.approx(at_2)


def test_each_plain_metrics_alias_names_its_own_column(tmp_path, monkeypatch):
    """Two `pass_at_k` with different `k` are told apart by `alias`, which left the column empty."""
    _fake_model(monkeypatch, [])
    metrics = [{"class": "pass_at_k", "alias": "at_1"}, {"class": "pass_at_k", "k": 2, "alias": "at_2"}, {"class": "accuracy", "alias": "words"}, {"class": "total_tokens", "alias": "tok"}]
    cells = _cells(asyncio.run(run_sweep(str(_config(tmp_path, metrics=metrics)), state_dir=tmp_path / "state")))
    assert [cells[("right", name)][0] for name in ("at_1", "at_2", "words")] == [1.0, 1.0, 1.0]
    assert [cells[("wrong", name)][0] for name in ("at_1", "at_2", "words")] == [0.0, 0.0, 0.0]
    assert cells[("right", "tok")][0] is not None


def test_a_sampled_metric_given_its_reward_as_the_framework_saves_it_still_takes_it():
    from openarena.config import MetricEntry
    from openarena.evaluate import _instantiate_metrics

    reward = synalinks.saving.serialize_synalinks_object(synalinks.rewards.ExactMatch(in_mask=["answer"]))
    [(_, metric, _, _)] = _instantiate_metrics([MetricEntry.model_validate({"class": "pass_at_k", "k": 2, "reward": reward})], context="metrics")
    assert metric.k == 2 and isinstance(metric.reward, synalinks.rewards.ExactMatch)


@pytest.mark.parametrize("class_name", ["PassAtK", "PassHatK", "GapK"])
def test_a_sampled_metric_named_by_its_class_takes_k_too(class_name):
    from openarena.config import MetricEntry
    from openarena.evaluate import _instantiate_metrics

    [(_, metric, _, _)] = _instantiate_metrics([MetricEntry.model_validate({"class": class_name, "k": 2})], context="metrics")
    assert metric.k == 2


def test_a_bad_media_file_stops_a_cell_before_its_first_call(tmp_path, monkeypatch):
    calls, events = [], []

    async def answer(self, messages, schema=None, **kwargs):
        calls.append(self.model)
        return JsonDataModel(json={"answer": "4"}, schema=schema)

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", answer)
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "ok.png").write_bytes(b"\x89PNG")
    for number, image in enumerate(("ok.png", "ok.png", "gone.png"), 1):
        (photos / f"{number}.json").write_text(json.dumps({"q": "What is shown?", "image": image, "answer": "4"}))
    config = yaml.safe_load(_config(tmp_path).read_text())
    config["datasets"]["qa"] = {
        "type": "folder",
        "config": {
            "path": str(photos),
            "input_template": '{"messages": [{"role": "user", "content": [{{ image | as_image | tojson }}]}]}',
            "output_template": '{"answer": {{ answer | tojson }}}',
            "output_schema": A_SCHEMA,
        },
        "reward": "exact",
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state", on_event=events.append))
    assert calls == []
    assert {status for _, status, _ in _cells(result).values()} == {"FAILED"}
    [end] = [e for e in events if e["event"] == "dataset_end"]
    for model in ("right", "wrong"):
        assert "dataset 'qa', row 3 (3.json): " in end["errors"][model] and "gone.png" in end["errors"][model]


def test_a_latency_nothing_timed_is_no_value_under_any_name(tmp_path, monkeypatch):
    events = []
    _fake_model(monkeypatch, [])  # answers with no call to time, so synalinks reads 0.0
    metrics = [{"class": "avg_time_to_first_token", "alias": "ttft", "objective": True}, {"class": "avg_time_to_last_token"}]
    result = asyncio.run(run_sweep(str(_config(tmp_path, metrics=metrics)), state_dir=tmp_path / "state", on_event=events.append))
    cells = _cells(result)
    assert cells[("right", "ttft")] == (None, "COMPLETED", "min")
    assert cells[("right", "avg_time_to_last_token")] == (None, "COMPLETED", "min")
    ends = [e["metrics"] for e in events if e["event"] == "cell_end"]
    assert len(ends) == 2 and all("reward" in m and not [k for k in m if k.endswith(("ttft", "last_token"))] for m in ends)
    assert result["meta"]["frontier_by_ds"] == {"qa": []}  # a value missing on an objective


# -- a Harbor cell scored again from its trials (ABC-433) -------------------------


def _trials(monkeypatch, runs, fails=()):
    """Harbor's trial faked: each answers `hello` for 10 + 5 tokens and 0.01 USD, and its verifier wrote `reward` 1 and `half` 0.5.

    `runs` gets each trial's task as it starts; a task in `fails` gets no answer. A trial leaves what Harbor needs to score it
    again (`_rescored`), and that is Harbor's own code.
    """
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Agent, Step, Trajectory
    from harbor.models.trial.result import AgentInfo, TrialResult
    from harbor.trial.trial import Trial
    from openarena.programs import harbor_program

    harbors = Trial.create
    steps = [Step(step_id=1, source="user", message="Say hi."), Step(step_id=2, source="agent", message="hello")]
    trajectory = Trajectory(session_id="s", agent=Agent(name="terminus-2", version="1"), steps=steps).model_dump(mode="json")

    async def create(config):
        if config.source_trial is not None:
            return await harbors(config)
        task = config.trial_name.split("__")[0]

        class Ran:
            async def run(self):
                runs.append(task)
                if task in fails:
                    raise RuntimeError("the sandbox is gone")
                folder = pathlib.Path(config.trials_dir) / config.trial_name
                (folder / "agent").mkdir(parents=True)
                (folder / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
                (folder / "artifacts" / "app").mkdir(parents=True)
                (folder / "artifacts" / "app" / "hello.txt").write_text("hello")
                collected = [("/logs/artifacts", "artifacts/logs/artifacts", "directory", "empty"), ("/app/hello.txt", "artifacts/app/hello.txt", "file", "ok")]
                entries = [dict(zip(("source", "destination", "type", "status"), entry)) for entry in collected]
                (folder / "artifacts" / "manifest.json").write_text(json.dumps(entries))
                record = TrialResult(
                    task_name=config.trial_name, trial_name=config.trial_name, trial_uri="", task_id=config.task.get_task_id(), task_checksum="",
                    config=config, agent_info=AgentInfo(name="terminus-2", version="1"), agent_result=AgentContext(n_input_tokens=10, n_output_tokens=5),
                )
                (folder / "result.json").write_text(record.model_dump_json())
                return SimpleNamespace(
                    exception_info=None,
                    verifier_result=SimpleNamespace(rewards={"reward": 1.0, "half": 0.5}),
                    agent_result=SimpleNamespace(n_input_tokens=10, n_output_tokens=5, cost_usd=0.01),
                )

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")


def _games(tmp_path, reward="whole"):
    """A config over two Harbor task folders, `a` and `b`, scored by their verifiers."""
    for name in ("a", "b"):
        folder = tmp_path / "tasks" / name
        (folder / "environment").mkdir(parents=True)
        (folder / "task.toml").write_text('[environment]\ndocker_image = "python:3.12-slim"\n')
        (folder / "instruction.md").write_text("Say hi.\n")
    config = {
        "models": {"m": {"model": "openai/gpt-4o"}},
        "rewards": {"whole": {"type": "harbor_verifier"}, "half": {"type": "harbor_verifier", "config": {"key": "half"}}},
        "datasets": {"games": {"type": "harbor_tasks", "config": {"path": str(tmp_path / "tasks")}, "harbor": {"agent": "terminus-2"}, "reward": reward}},
        "evaluation": {
            "name": "e",
            "language_models": ["m"],
            "datasets": ["games"],
            "metrics": [{"class": "cost"}, {"class": "total_tokens"}, {"class": "avg_latency"}, {"class": "sandbox_cost"}],
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize(
    "edit",
    [lambda c: c["datasets"]["games"].update(reward="half"), lambda c: c["rewards"]["whole"].update(config={"key": "half"})],
    ids=["another reward", "the reward's entry"],
)
def test_a_changed_reward_scores_a_harbor_cell_again_from_its_trials(tmp_path, monkeypatch, edit):
    """No agent runs: what it did is what it was. Its cost, tokens and latency stay the first run's."""
    runs, events = [], []
    _trials(monkeypatch, runs)
    path, state = _games(tmp_path), tmp_path / "state"
    first = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert sorted(runs) == ["a", "b"] and first["m", "reward"][0] == 1.0 and first["m", "total_tokens"][0] == 30
    _edited(path, edit)
    with pytest.warns(UserWarning, match="games · m: its .*changed since it last ran, so it is scored again from its Harbor trials"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append)))
    assert len(runs) == 2 and again["m", "reward"][:2] == (0.5, "COMPLETED")
    assert {key: cell for key, cell in again.items() if key[1] != "reward"} == {key: cell for key, cell in first.items() if key[1] != "reward"}
    assert [e["model"] for e in events if e["event"] == "cell_start"] == ["m"]
    assert not list((state / "harbor").glob("trials.*.jsonl"))  # no trial was set aside


def test_a_metric_over_another_value_the_verifier_wrote_needs_no_trial(tmp_path, monkeypatch):
    runs = []
    _trials(monkeypatch, runs)
    path, state = _games(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    _edited(path, lambda c: c["datasets"]["games"].update(metrics=[{"class": "harbor_verifier", "alias": "halved", "key": "half"}]))
    with pytest.warns(UserWarning, match="its dataset changed since it last ran, so it is scored again"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert len(runs) == 2 and again["m", "halved"][0] == 0.5


@pytest.mark.parametrize(
    "edit",
    [
        lambda root, c: (root / "tasks" / "a" / "instruction.md").write_text("Say bye.\n"),
        lambda root, c: c["models"]["m"].update(model="openai/gpt-4o-mini"),
        lambda root, c: c["datasets"]["games"]["harbor"].update(timeout_sec=60),
    ],
    ids=["a task file", "the model", "the harbor block"],
)
def test_a_harbor_cell_whose_answers_would_differ_runs_again(tmp_path, monkeypatch, edit):
    runs = []
    _trials(monkeypatch, runs)
    path, state = _games(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    _edited(path, lambda c: edit(tmp_path, c))
    with pytest.warns(UserWarning, match="so it runs again"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert sorted(runs) == ["a", "a", "b", "b"]


def test_a_harbor_cell_stored_with_no_answers_hash_runs_again_until_an_unchanged_run_adds_it(tmp_path, monkeypatch):
    """Without it, a change to the reward alone cannot be told from one to what the agent was given."""
    runs = []
    _trials(monkeypatch, runs)
    path, state = _games(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "games" / "cells.json"

    def forget():
        stored = json.loads(cells.read_text())
        assert stored["cells"]["m"].pop("answers", None)
        cells.write_text(json.dumps(stored))

    forget()
    _edited(path, lambda c: c["datasets"]["games"].update(reward="half"))
    with pytest.warns(UserWarning, match="so it runs again"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert len(runs) == 4
    forget()
    asyncio.run(run_sweep(str(path), state_dir=state))  # nothing changed: nothing runs, and the hash is added
    _edited(path, lambda c: c["datasets"]["games"].update(reward="whole"))
    with pytest.warns(UserWarning, match="so it is scored again"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert len(runs) == 4 and again["m", "reward"][0] == 1.0


def test_scoring_a_harbor_cell_again_runs_only_the_rows_with_no_answer(tmp_path, monkeypatch):
    runs, fails = [], {"b"}
    _trials(monkeypatch, runs, fails)
    path, state = _games(tmp_path, reward="half"), tmp_path / "state"
    assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward"][0] == 0.25
    fails.clear()
    _edited(path, lambda c: c["datasets"]["games"].update(reward="whole"))
    with pytest.warns(UserWarning, match="scored again"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert sorted(runs) == ["a", "b", "b"] and again["m", "reward"][0] == 1.0


def test_an_answers_hash_that_differs_alone_runs_nothing_again(tmp_path, monkeypatch):
    """`answers` only says whether trials can be kept: an engine that computes it another way must not pay for every cell again."""
    runs, events = [], []
    _trials(monkeypatch, runs)
    path, state = _games(tmp_path), tmp_path / "state"
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "games" / "cells.json"
    stored = json.loads(cells.read_text())
    stored["cells"]["m"]["answers"] = "computed another way"
    cells.write_text(json.dumps(stored))
    asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(runs) == 2 and not [e for e in events if e["event"] == "cell_stale"]
    assert json.loads(cells.read_text())["cells"]["m"]["answers"] != "computed another way"


def test_each_row_says_which_version_of_the_reward_scored_it(tmp_path, monkeypatch):
    _trials(monkeypatch, [])
    path, state = _games(tmp_path), tmp_path / "state"

    def versions():
        return {row.get("reward_version") for row in asyncio.run(run_sweep(str(path), state_dir=state))["rows"]}

    [first] = versions()
    assert first
    _edited(path, lambda c: c["datasets"]["games"].update(metrics=[{"class": "harbor_verifier", "alias": "halved", "key": "half"}]))
    with pytest.warns(UserWarning):
        assert versions() == {first}  # a metric added is not another reward
    # Nor is one that changes what the cell's `reward` hash covers (`_RESCORED`: the framework's `accuracy`).
    _edited(path, lambda c: c["evaluation"]["metrics"].append({"class": "accuracy"}))
    with pytest.warns(UserWarning):
        assert versions() == {first}
    _edited(path, lambda c: c["rewards"]["whole"].update(config={"key": "half"}))
    with pytest.warns(UserWarning):
        assert versions() != {first}


# -- a Harbor cell scored again by its tasks' changed tests (ABC-433) -------------


SEPARATE = 'artifacts = ["/app/hello.txt"]\n\n[verifier]\nenvironment_mode = "separate"\n\n[environment]\ndocker_image = "python:3.12-slim"\n'


def _tests(tmp_path, task, **rewards):
    """The task's tests, as the faked sandbox of `_rescored` runs them: they say their rewards."""
    folder = tmp_path / "tasks" / task / "tests"
    folder.mkdir(exist_ok=True)
    (folder / "test.sh").write_text(json.dumps(rewards))


def _rescored(tmp_path, monkeypatch, runs, tested, toml=SEPARATE):
    """`_games` run once, each task scored by its own tests in a sandbox of their own: the config and the state.

    From then on `tested` gets each task whose new tests ran, and a model call fails the test.
    """
    from harbor.models.verifier.result import VerifierResult
    from harbor.trial.trial import Trial

    async def verify(self, **kwargs):
        tested.append(self.config.trial_name.split("__")[0])
        assert (self.paths.artifacts_dir / "app" / "hello.txt").read_text() == "hello"  # what the agent left
        return VerifierResult(rewards=json.loads((self.task.paths.tests_dir / "test.sh").read_text()))

    async def called(*args, **kwargs):
        raise AssertionError("a model was called")

    _trials(monkeypatch, runs)
    monkeypatch.setattr(Trial, "_run_separate_verifier", verify)
    for name in ("completion", "acompletion"):
        monkeypatch.setattr(litellm, name, called)
    path, state = _games(tmp_path), tmp_path / "state"
    for task in ("a", "b"):
        (tmp_path / "tasks" / task / "task.toml").write_text(toml)
        _tests(tmp_path, task, reward=1.0)
    return path, state


def test_a_changed_test_scores_its_finished_trials_again_with_no_agent_and_no_model(tmp_path, monkeypatch):
    """Only the task whose tests changed is scored again. Tokens, cost and latency stay the first run's."""
    runs, tested, events = [], [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    first = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert sorted(runs) == ["a", "b"] and first["m", "reward"][0] == 1.0 and first["m", "total_tokens"][0] == 30
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="games · m: its tests changed since it last ran, so .*no agent"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append)))
    assert len(runs) == 2 and tested == ["a"] and again["m", "reward"][:2] == (0.75, "COMPLETED")
    assert {key: cell for key, cell in again.items() if key[1] != "reward"} == {key: cell for key, cell in first.items() if key[1] != "reward"}
    assert [e["changed"] for e in events if e["event"] == "cell_stale"] == [["tests"]]
    assert _cells(asyncio.run(run_sweep(str(path), state_dir=state))) == again and (len(runs), tested) == (2, ["a"])  # and it is kept


def test_a_changed_test_that_runs_in_the_agents_sandbox_runs_the_cell_again_and_says_why(tmp_path, monkeypatch):
    """What every task does unless its task.toml says otherwise."""
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested, toml='[environment]\ndocker_image = "python:3.12-slim"\n')
    asyncio.run(run_sweep(str(path), state_dir=state))
    _tests(tmp_path, "b", reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed since it last ran, so it runs again .*: the tests of task 'b' run in the agent's own sandbox, which is gone"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (sorted(runs), tested) == (["a", "a", "b", "b"], [])


def test_state_of_1_4_0_is_kept_after_the_upgrade_and_can_be_scored_again_from_then_on(tmp_path, monkeypatch):
    runs, tested, events = [], [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    cells = state / "games" / "cells.json"

    def as_1_4_0():
        stored = json.loads(cells.read_text())
        stored["cells"]["m"] = {part: stored["cells"]["m"][part] for part in ("model", "dataset", "reward", "answers", "files")}
        cells.write_text(json.dumps(stored))

    as_1_4_0()
    asyncio.run(run_sweep(str(path), state_dir=state, on_event=events.append))
    assert len(runs) == 2 and not [e for e in events if e["event"] == "cell_stale"]
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="no agent run"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (len(runs), tested) == (2, ["a"])
    as_1_4_0()  # upgraded with a test already changed: which file changed is not known, so nothing stale is served
    _tests(tmp_path, "a", reward=0.25)
    with pytest.warns(UserWarning, match="its files changed since it last ran, so it runs again .*: its state is from an earlier version"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (len(runs), tested) == (4, ["a"])


def test_a_run_stopped_while_it_scores_again_goes_on_from_there(tmp_path, monkeypatch):
    """At every point the next run knows which trials the new tests have not scored: none is served with its old score, none runs."""
    from harbor.trial.trial import Trial

    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    for task in ("a", "b"):
        _tests(tmp_path, task, reward=0.5)
    replace, verify = pathlib.Path.replace, Trial._run_separate_verifier

    def full(self, target):
        if self.name == "cells.json.new":
            raise OSError(errno.ENOSPC, "No space left on device")
        return replace(self, target)

    async def killed(self, **kwargs):
        if self.config.trial_name.startswith("b"):
            await asyncio.sleep(0.5)  # `a` is scored by then
            raise KeyboardInterrupt
        return await verify(self, **kwargs)

    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(pathlib.Path, "replace", full)  # the trials marked, the new hashes not stored
        asyncio.run(run_sweep(str(path), state_dir=state))
    with monkeypatch.context() as m, pytest.warns(UserWarning, match="no agent run"), pytest.raises(BaseException):
        m.setattr(Trial, "_run_separate_verifier", killed)
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert tested == ["a"]
    again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), tested, again["m", "reward"][:2]) == (2, ["a", "b"], (0.5, "COMPLETED"))


def test_a_trial_whose_collected_files_are_gone_runs_its_agent_again_and_says_why(tmp_path, monkeypatch, caplog):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    [collected] = (state / "harbor" / "trials").glob("a__*/artifacts/app/hello.txt")
    collected.unlink()
    for task in ("a", "b"):
        _tests(tmp_path, task, reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (sorted(runs), tested) == (["a", "a", "b"], ["b"])
    assert "cannot be scored again (RegradeError" in caplog.text and "/app/hello.txt: collected artifact no longer exists" in caplog.text


def test_tests_that_give_no_score_fail_the_cell_and_the_next_edit_scores_it_with_no_agent(tmp_path, monkeypatch):
    """A broken test, or a sandbox that would not start, costs no agent run: the trials wait for the next run."""
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    for task in ("a", "b"):
        (tmp_path / "tasks" / task / "tests" / "test.sh").write_text("not a reward")
    with pytest.warns(UserWarning, match="its tests changed"):
        broken = asyncio.run(run_sweep(str(path), state_dir=state))
    assert {row["status"] for row in broken["rows"]} == {"FAILED"}
    lines = [json.loads(line) for line in (state / "harbor" / "trials.jsonl").read_text().splitlines()]
    assert {(line["status"], "gave no score: JSONDecodeError" in line["error"]) for line in lines[-2:]} == {("unscored", True)}
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed"):
        half = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))  # `b`'s are still broken: its row scores 0
    assert half["m", "reward"][:2] == (0.25, "COMPLETED")
    with pytest.warns(UserWarning, match="its changed tests have not scored all its trials, so it is scored again"):
        assert _cells(asyncio.run(run_sweep(str(path), state_dir=state))) == half  # tried again, and still broken
    _tests(tmp_path, "b", reward=1.0)
    with pytest.warns(UserWarning, match="its tests changed"):
        fixed = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert fixed["m", "reward"][:2] == (0.75, "COMPLETED") and len(runs) == 2


def test_each_new_scoring_replaces_the_one_before_and_the_trial_itself_stays(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    folders = lambda: sorted(p.name for p in (state / "harbor" / "trials").iterdir())  # noqa: E731
    first = folders()
    for reward in (0.5, 0.25):
        _tests(tmp_path, "a", reward=reward)
        with pytest.warns(UserWarning, match="its tests changed"):
            asyncio.run(run_sweep(str(path), state_dir=state))
        [scored] = set(folders()) - {*first}
        assert {*first} < {*folders()} and scored.startswith(first[0])
        last = json.loads((state / "harbor" / "trials.jsonl").read_text().splitlines()[-1])
        assert (last["trial"], pathlib.Path(last["dir"]).name, last["rewards"], last["input_tokens"]) == (first[0], scored, {"reward": reward}, 10)
    assert not list((state / "harbor" / "tasks").iterdir())


def test_the_rewards_of_a_tasks_own_rewards_yaml_are_scored_again_with_its_tests(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    own = tmp_path / "tasks" / "a" / "tests"
    own.mkdir(exist_ok=True)
    (own / "rewards.yaml").write_text(yaml.safe_dump({"rewards": {"right": {"type": "exact_match"}}}))
    (own / "expected.txt").write_text("bye")
    _tests(tmp_path, "a", collected=1.0)
    first = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert first["m", "reward"][0] == 0.5  # `b`'s 1, and `a`'s "hello" is not "bye"
    (own / "expected.txt").write_text("hello")
    with pytest.warns(UserWarning, match="its tests changed"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), tested, again["m", "reward"][0]) == (2, ["a"], 1.0)


def test_a_repeated_tasks_trials_are_each_scored_again_beside_a_changed_reward(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    _edited(path, lambda c: c["datasets"]["games"]["config"].update(repeat=3))
    asyncio.run(run_sweep(str(path), state_dir=state))
    assert sorted(runs) == ["a"] * 3 + ["b"] * 3
    _tests(tmp_path, "a", reward=1.0, half=0.0)
    _tests(tmp_path, "b", reward=1.0, half=0.5)
    _edited(path, lambda c: c["datasets"]["games"].update(reward="half"))
    with pytest.warns(UserWarning, match="changed since it last ran, so it is scored again"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), sorted(tested), again["m", "reward"][0]) == (6, ["a"] * 3 + ["b"] * 3, 0.25)


def test_tests_that_cannot_be_read_this_time_are_compared_by_the_next_run(tmp_path, monkeypatch):
    from openarena.datasets import dataset

    def lost(path):
        raise OSError(errno.EIO, "Input/output error", str(path))

    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    _tests(tmp_path, "a", reward=0.5)
    with monkeypatch.context() as m, pytest.warns(UserWarning, match="not noticed by this run"):
        m.setattr(dataset, "file_digest", lost)
        asyncio.run(run_sweep(str(path), state_dir=state))
    with pytest.warns(UserWarning, match="its tests changed"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (len(runs), tested) == (2, ["a"])


def test_each_row_says_which_version_of_the_tests_scored_it(tmp_path, monkeypatch):
    path, state = _rescored(tmp_path, monkeypatch, [], [])

    def versions():
        rows = asyncio.run(run_sweep(str(path), state_dir=state))["rows"]
        [found] = {(row["reward_version"], row["verifier_version"]) for row in rows}
        return found

    reward, tests = versions()
    assert versions() == (reward, tests)
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning):
        same, changed = versions()
    assert same == reward and changed != tests
    _tests(tmp_path, "a", reward=1.0)
    with pytest.warns(UserWarning):
        assert versions() == (reward, tests)  # the tests of before, by their content


def _folder(state, task):
    """The folder the task's trial ran in."""
    [folder] = [p for p in (state / "harbor" / "trials").glob(f"{task}__*") if p.name.count("__") == 2]
    return folder


def _lines(state):
    return [json.loads(line) for line in (state / "harbor" / "trials.jsonl").read_text().splitlines()]


def test_a_file_the_agent_never_wrote_is_missing_for_the_new_tests_too_and_runs_no_agent(tmp_path, monkeypatch):
    """Else the rows that fail would get another attempt after each change of the tests, and those that pass would not."""
    runs, tested = [], []
    toml = SEPARATE.replace('"/app/hello.txt"', '"/app/hello.txt", {source = "/app/report.json"}')
    path, state = _rescored(tmp_path, monkeypatch, runs, tested, toml=toml)
    asyncio.run(run_sweep(str(path), state_dir=state))
    for task in ("a", "b"):
        manifest = _folder(state, task) / "artifacts" / "manifest.json"
        lost = {"source": "/app/report.json", "destination": "artifacts/app/report.json", "type": "file", "status": "failed"}
        manifest.write_text(json.dumps([*json.loads(manifest.read_text()), lost]))
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), tested, again["m", "reward"][0]) == (2, ["a"], 0.75)


def test_a_sandbox_that_fails_once_under_the_new_tests_costs_a_plain_rerun_and_no_score(tmp_path, monkeypatch):
    from harbor.trial.trial import Trial

    runs, tested, tries = [], [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    verify = Trial._run_separate_verifier

    def failing(said, times):
        async def flaky(self, **kwargs):
            if self.config.trial_name.startswith("a__"):
                tries.append(said)
                if len(tries) <= times:
                    raise RuntimeError(said)
            return await verify(self, **kwargs)

        return flaky

    for task in ("a", "b"):
        _tests(tmp_path, task, reward=0.5)
    with monkeypatch.context() as m, pytest.warns(UserWarning, match="its tests changed"):
        m.setattr(Trial, "_run_separate_verifier", failing("Docker is down", 1))
        assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward"][:2] == (0.25, "COMPLETED")
    [waiting] = [line for line in _lines(state) if line["status"] == "unscored" and "Docker is down" in line.get("error", "")]
    assert pathlib.Path(waiting["dir"]).is_dir() and waiting["dir"] != str(_folder(state, "a"))  # what the tests left, to debug them
    with pytest.warns(UserWarning, match="its changed tests have not scored all its trials"):
        assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward"][0] == 0.5
    assert not pathlib.Path(waiting["dir"]).exists() and tested == ["b", "a"]
    tries.clear()
    _tests(tmp_path, "a", reward=1.0)
    with monkeypatch.context() as m, pytest.warns(UserWarning, match="its tests changed"):
        m.setattr(Trial, "_run_separate_verifier", failing("429 Too Many Requests", 1))
        assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward"][0] == 0.75
    assert (len(tries), len(runs)) == (2, 2)  # tried again within the run
    # The trial's own folder and one scoring's copy, for each.
    assert len(list((state / "harbor" / "trials").iterdir())) == 4


def test_a_trial_harbor_ran_no_tests_on_gets_no_score_from_the_new_ones(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    result = _folder(state, "a") / "result.json"
    refused = {"exception_type": "AuthenticationError", "exception_message": "no key", "exception_traceback": "", "occurred_at": "2026-12-31T10:00:00Z"}
    result.write_text(json.dumps({**json.loads(result.read_text()), "exception_info": refused}))
    _tests(tmp_path, "a", reward=1.0, more=1.0)
    with pytest.warns(UserWarning, match="its tests changed"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    last = _lines(state)[-1]
    assert (len(runs), tested, again["m", "reward"][0]) == (2, [], 0.5)
    assert last["status"] == "answered" and "rewards" not in last and "AuthenticationError" in last["error"]


def test_a_change_outside_the_tests_beside_one_in_them_runs_every_agent(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    (tmp_path / "tasks" / "a" / "instruction.md").write_text("Say bye.\n")
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="its files changed since it last ran, so it runs again"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert (sorted(runs), tested) == (["a", "a", "b", "b"], [])


def test_a_lost_scoring_is_done_again_from_the_trials_own_folder(tmp_path, monkeypatch):
    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning):
        asyncio.run(run_sweep(str(path), state_dir=state))
    shutil.rmtree(_lines(state)[-1]["dir"])
    _tests(tmp_path, "b", reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed"):
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), sorted(tested), again["m", "reward"][0]) == (2, ["a", "a", "b"], 0.5)


def test_two_runs_at_once_on_one_state_do_not_take_each_others_task(tmp_path, monkeypatch):
    from harbor.trial.trial import Trial

    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    asyncio.run(run_sweep(str(path), state_dir=state))
    _tests(tmp_path, "a", reward=0.5)
    folders, verify = [], Trial._run_separate_verifier

    async def seen(self, **kwargs):
        folders.append(self.task.task_dir)
        shutil.rmtree(state / "harbor" / "tasks" / _folder(state, "a").name, ignore_errors=True)  # what the other run deletes as it ends
        return await verify(self, **kwargs)

    monkeypatch.setattr(Trial, "_run_separate_verifier", seen)
    with pytest.warns(UserWarning):
        assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward"][0] == 0.75
    assert folders[0].name == _folder(state, "a").name and folders[0].parent.name.startswith(f"{folders[0].name}__")


@pytest.mark.parametrize("how", ["stopped in the judge's call", "its files are gone"])
def test_what_a_judge_spent_on_a_scoring_that_did_not_last_is_still_counted(tmp_path, monkeypatch, how):
    from openarena.programs import harbor_program

    runs, tested = [], []
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    _edited(path, lambda c: c["evaluation"]["metrics"].append({"class": "reward_cost"}))
    own = tmp_path / "tasks" / "a" / "tests"
    own.mkdir(exist_ok=True)
    (own / "rewards.yaml").write_text(yaml.safe_dump({"rewards": {"right": {"type": "exact_match"}}}))
    stop = []

    async def judge(scoring, answer, spent):
        spent["llm"] = {"calls": 1, "cost": 0.25}
        if stop:
            stop.clear()
            raise asyncio.CancelledError
        return {"reward": 1.0}

    monkeypatch.setattr(harbor_program, "score_answer", judge)
    assert _cells(asyncio.run(run_sweep(str(path), state_dir=state)))["m", "reward_cost"][0] == 0.25
    _tests(tmp_path, "a", reward=0.5)
    if how == "its files are gone":
        (_folder(state, "a") / "artifacts" / "app" / "hello.txt").unlink()
    else:
        stop.append(True)
        with pytest.warns(UserWarning), pytest.raises(BaseException):
            asyncio.run(run_sweep(str(path), state_dir=state))
    with pytest.warns(UserWarning) if how == "its files are gone" else contextlib.nullcontext():
        again = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    # The run that did not last and the one that did: 0.25 each.
    assert again["m", "reward_cost"][0] == 0.5 and len(runs) == (3 if how == "its files are gone" else 2)


def test_a_cell_from_before_files_were_hashed_does_not_say_which_tests_scored_it(tmp_path, monkeypatch):
    path, state = _rescored(tmp_path, monkeypatch, [], [])
    first = asyncio.run(run_sweep(str(path), state_dir=state))["rows"]
    assert all("verifier_version" in row for row in first)
    cells = state / "games" / "cells.json"
    stored = json.loads(cells.read_text())
    stored["cells"]["m"] = {part: stored["cells"]["m"][part] for part in ("model", "dataset", "reward")}
    cells.write_text(json.dumps(stored))
    for _ in range(2):  # nor once it took today's hashes
        assert not any("verifier_version" in row for row in asyncio.run(run_sweep(str(path), state_dir=state))["rows"])
    (tmp_path / "tasks" / "a" / "instruction.md").write_text("Say bye.\n")
    with pytest.warns(UserWarning, match="so it runs again"):
        assert all("verifier_version" in row for row in asyncio.run(run_sweep(str(path), state_dir=state))["rows"])


def test_a_plain_rerun_for_an_unscored_trial_starts_no_agent_for_a_row_that_had_no_answer(tmp_path, monkeypatch):
    from harbor.trial.trial import Trial

    runs, tested, down = [], [], [True]
    path, state = _rescored(tmp_path, monkeypatch, runs, tested)
    shutil.copytree(tmp_path / "tasks" / "a", tmp_path / "tasks" / "c")
    fails = {"b"}
    _trials(monkeypatch, runs, fails)
    asyncio.run(run_sweep(str(path), state_dir=state))
    verify = Trial._run_separate_verifier

    async def flaky(self, **kwargs):
        if down and self.config.trial_name.startswith("a__"):
            raise RuntimeError("Docker is down")
        return await verify(self, **kwargs)

    monkeypatch.setattr(Trial, "_run_separate_verifier", flaky)
    _tests(tmp_path, "a", reward=0.5)
    with pytest.warns(UserWarning, match="its tests changed"):
        asyncio.run(run_sweep(str(path), state_dir=state))
    assert sorted(runs) == ["a", "b", "b", "c"]  # after an edit, a row with no answer runs
    for _ in range(2):
        with pytest.warns(UserWarning, match="have not scored all its trials"):
            cells = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
        assert len(runs) == 4 and cells["m", "reward"][:2] == (pytest.approx(1 / 3), "COMPLETED")
    down.clear()
    with pytest.warns(UserWarning, match="have not scored all its trials"):
        cells = _cells(asyncio.run(run_sweep(str(path), state_dir=state)))
    assert (len(runs), tested) == (4, ["a"]) and cells["m", "reward"][:2] == (0.5, "COMPLETED")
