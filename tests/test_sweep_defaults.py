# License Apache 2.0: (c) 2026 Atena-Reply

"""What a sweep sets for the whole process and puts back: the framework's default models and seed, and Harbor's temp folder."""

import asyncio
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest
import synalinks
import yaml
from test_sweep import _config, _fake_model

from openarena.evaluate import SweepCancelled, run_sweep


def _framework_at_rest(monkeypatch, tmp_path):
    """The framework's home config in a folder of the test's own, no default model or embedding set, its seed and defaults put back after."""
    from synalinks.src.backend import config as framework

    home = tmp_path / "synalinks-home"
    home.mkdir()
    monkeypatch.setattr(framework, "_synalinks_DIR", str(home))
    monkeypatch.setattr(framework, "_config_path", str(home / "synalinks.json"))
    for name in ("_DEFAULT_LANGUAGE_MODEL", "_DEFAULT_LANGUAGE_MODEL_IDENTIFIER", "_DEFAULT_EMBEDDING_MODEL", "_DEFAULT_EMBEDDING_MODEL_IDENTIFIER"):
        monkeypatch.setattr(framework, name, None)
    monkeypatch.setattr(framework, "_RANDOM_SEED", 123)
    return framework


def _config_with_defaults(tmp_path, *, default, seed):
    """`_config` in its own folder, with the evaluation's default model (a registry entry) and seed when given."""
    tmp_path.mkdir()
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["models"]["judge"] = {"model": "openai/gpt-4o-mini"}
    config["evaluation"].update({"default_language_model": "judge", "seed": seed} if default else {})
    path.write_text(yaml.safe_dump(config))
    return str(path)


def test_a_sweep_puts_the_frameworks_defaults_back_so_the_next_one_does_not_see_them(tmp_path, monkeypatch):
    """ABC-346: the default model and the seed a sweep sets for the process are its own; a later sweep starts from what was there."""
    framework = _framework_at_rest(monkeypatch, tmp_path)
    _fake_model(monkeypatch, [])
    seen = []
    on_event = lambda e: e["event"] == "sweep_start" and seen.append((synalinks.default_language_model(), synalinks.get_seed()))  # noqa: E731
    with_default = _config_with_defaults(tmp_path / "a", default=True, seed=7)
    without = _config_with_defaults(tmp_path / "b", default=False, seed=None)
    asyncio.run(run_sweep(with_default, state_dir=tmp_path / "state-a", on_event=on_event))
    assert seen[0][0].model == "openai/gpt-4o-mini" and seen[0][1] == 7  # the first run had its own
    assert synalinks.default_language_model() is None and synalinks.get_seed() == 123
    asyncio.run(run_sweep(without, state_dir=tmp_path / "state-b", on_event=on_event))
    assert seen[1] == (None, 123)  # a reward with no model of its own would have had the first run's
    # A run that ends early, before its first cell, puts them back too.
    def stop(event):
        if event["event"] == "sweep_start":
            raise SweepCancelled("stop")

    with pytest.raises(SweepCancelled):
        asyncio.run(run_sweep(with_default, state_dir=tmp_path / "state-c", on_event=stop))
    assert synalinks.default_language_model() is None and framework._DEFAULT_LANGUAGE_MODEL_IDENTIFIER is None and synalinks.get_seed() == 123


def test_sweeps_that_overlap_leave_the_process_as_it_was_when_the_last_one_ends(tmp_path, monkeypatch):
    """ABC-346: two sweeps at once share the framework's defaults (not isolated), but neither leaves its own behind."""
    _framework_at_rest(monkeypatch, tmp_path)
    _fake_model(monkeypatch, [])
    one = _config_with_defaults(tmp_path / "a", default=True, seed=7)
    two = _config_with_defaults(tmp_path / "b", default=True, seed=8)

    async def both():
        await asyncio.gather(run_sweep(one, state_dir=tmp_path / "state-a"), run_sweep(two, state_dir=tmp_path / "state-b"))

    asyncio.run(both())
    assert synalinks.default_language_model() is None and synalinks.get_seed() == 123


def test_harbor_points_tempfile_at_its_folder_once_per_process(tmp_path, monkeypatch):
    """ABC-346: `tempfile.tempdir` is the process's: the first run that needs a folder sets it, a later run does not move it."""
    import tempfile

    from openarena.programs import harbor_program

    monkeypatch.setattr(tempfile, "tempdir", tempfile.gettempdir())
    monkeypatch.setattr(harbor_program, "_tempdir_set", False, raising=False)
    monkeypatch.setenv("ARENA_HARBOR_WORKDIR", str(tmp_path / "first"))
    harbor_program.work_root(tmp_path / "run-1")
    assert tempfile.tempdir == str(tmp_path / "first" / "tmp")
    monkeypatch.setenv("ARENA_HARBOR_WORKDIR", str(tmp_path / "second"))
    harbor_program.work_root(tmp_path / "run-2")
    assert tempfile.tempdir == str(tmp_path / "first" / "tmp")
