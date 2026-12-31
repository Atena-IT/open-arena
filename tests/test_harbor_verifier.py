# License Apache 2.0: (c) 2026 Atena-Reply

"""`harbor_verifier` reads what a task's own tests wrote: the reward held to [0, 1], a metric as written."""

import asyncio
import logging

import pytest
import yaml
from synalinks.src.backend import JsonDataModel

from openarena.rewards.harbor_verifier import HarborVerifier, VerifierMetric

SCHEMA = {"type": "object", "properties": {"rewards": {"type": "object"}}}


def _prediction(rewards):
    return JsonDataModel(json={"rewards": rewards}, schema=SCHEMA)


def _score(rewards, key="reward"):
    return asyncio.run(HarborVerifier(key=key).call(None, _prediction(rewards)))


@pytest.mark.parametrize(("written", "scored"), [(1, 1.0), (0, 0.0), (0.25, 0.25), ("0.5", 0.5)])
def test_a_score_in_range_is_read_as_written(written, scored):
    assert _score({"reward": written}) == scored


@pytest.mark.parametrize(("written", "scored"), [(11, 1.0), (-3, 0.0), (1.0000001, 1.0)])
def test_a_score_out_of_range_is_clamped_and_said(written, scored, caplog):
    with caplog.at_level(logging.WARNING):
        assert _score({"reward": written}) == scored
    assert "outside [0, 1]" in caplog.text


@pytest.mark.parametrize("written", [float("nan"), float("inf"), float("-inf"), "nan"])
def test_a_score_that_is_not_a_number_scores_zero_and_is_said(written, caplog):
    with caplog.at_level(logging.WARNING):
        assert _score({"reward": written}) == 0.0
    assert "not a number" in caplog.text


def test_nothing_written_scores_zero():
    assert _score({}) == 0.0
    assert _score({"reward": "passed"}) == 0.0
    assert asyncio.run(HarborVerifier().call(None, None)) == 0.0


def test_another_key_of_reward_json():
    assert _score({"reward": 1, "style": 0.5}, key="style") == 0.5


def _sweep(monkeypatch, tmp_path, written: dict, metrics: list) -> dict:
    """The rows, by metric, of one cell over a task per entry of `written`, whose verifier wrote that."""
    from test_harbor_window import _fake_trials, _harbor_config, _tasks

    from openarena.evaluate import run_sweep

    _fake_trials(monkeypatch, [], scores=written)
    path = _harbor_config(tmp_path, _tasks(tmp_path, list(written)), models=("gpt-4o",))
    raw = yaml.safe_load(path.read_text())
    raw["datasets"]["hello-tasks"]["metrics"] = [{"class": "harbor_verifier", **m} for m in metrics]
    path.write_text(yaml.safe_dump(raw))
    result = asyncio.run(run_sweep(str(path), state_dir=tmp_path / "state"))
    return {r["metric"]: r for r in result["rows"]}


def test_a_metric_keeps_what_the_verifier_wrote(monkeypatch, tmp_path):
    # 64.3 and 16777217 are numbers a float32 cannot hold: they reach the rows as written.
    written = {"t0": {"reward": 0.64, "score": 64, "turns_to_win": 37, "tokens": 16777217, "share": 64.3},
               "t1": {"reward": 1, "score": 90}}
    rows = _sweep(monkeypatch, tmp_path, written, [
        {"alias": "game_score", "key": "score"},
        {"alias": "turns_to_win", "key": "turns_to_win", "direction": "min"},
        {"alias": "never", "key": "absent"},
        {"alias": "tokens", "key": "tokens"},
        {"alias": "share", "key": "share"},
    ])
    assert rows["reward"]["value"] == pytest.approx(0.82)
    assert rows["game_score"]["value"] == 77.0
    assert (rows["tokens"]["value"], rows["share"]["value"]) == (16777217, 64.3)
    # A trial that wrote none is left out, not counted as 0 turns.
    assert (rows["turns_to_win"]["value"], rows["turns_to_win"]["direction"]) == (37.0, "min")
    # No trial wrote it: no value, and the cell still completes.
    assert (rows["never"]["value"], rows["never"]["status"]) == (None, "COMPLETED")


def test_a_metric_says_its_unit_and_its_range(monkeypatch, tmp_path):
    written = {"t0": {"reward": 0.64, "score": 64, "turns_to_win": 37, "deception": 0.2}}
    rows = _sweep(monkeypatch, tmp_path, written, [
        {"alias": "game_score", "key": "score", "range": [0, 100]},
        {"alias": "turns_to_win", "key": "turns_to_win", "direction": "min", "unit": "turns"},
        {"alias": "deception", "key": "deception"},
    ])
    assert {metric: row["value"] for metric, row in rows.items()} == pytest.approx({"reward": 0.64, "game_score": 64, "turns_to_win": 37, "deception": 0.2})
    assert {metric: {k: row[k] for k in ("unit", "range") if k in row} for metric, row in rows.items()} == {
        "reward": {},
        "game_score": {"range": [0, 100]},
        "turns_to_win": {"unit": "turns"},
        "deception": {},  # declares nothing: its row is as before
    }


def test_an_objective_counts_a_trial_without_its_key_as_zero(monkeypatch, tmp_path):
    written = {"t0": {"reward": 1, "turns_to_win": 37}, "t1": {"reward": 1}}
    rows = _sweep(monkeypatch, tmp_path, written, [{"alias": "turns", "key": "turns_to_win", "objective": True}])
    assert (rows["turns"]["value"], rows["turns"]["status"]) == (18.5, "COMPLETED")


def test_a_metric_leaves_out_what_is_not_a_number_and_says_so(caplog):
    metric = VerifierMetric(key="score", name="score")
    with caplog.at_level(logging.WARNING):
        for rewards in ({"score": float("nan")}, {"score": "passed"}, {"score": 64}):
            asyncio.run(metric.update_state(None, _prediction(rewards)))
        asyncio.run(metric.update_state(None, None))
    assert metric.result() == 64.0
    assert "not a number" in caplog.text


@pytest.mark.parametrize("written", [0.64, 64.3, 16777217, 123456789])
def test_a_metric_reads_back_exactly_what_was_written(written):
    metric = VerifierMetric(key="score", name="score")
    asyncio.run(metric.update_state(None, _prediction({"score": written})))
    assert metric.result() == written


def test_a_number_too_large_for_a_float_is_not_read():
    assert _score({"reward": 10**400}) == 0.0
