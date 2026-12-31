# License Apache 2.0: (c) 2026 Atena-Reply

"""The engine's tests: no backend, no network."""

import os

import pytest

# litellm fetches its pricing table from GitHub at import unless told to use
# the copy it ships with; tests must not depend on the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# No test sends a usage event (README "Telemetry"); tests/test_telemetry.py fakes the transport.
os.environ["ARENA_TELEMETRY"] = "0"


@pytest.fixture(autouse=True)
def _telemetry_goes_nowhere(monkeypatch):
    """A test that turns telemetry back on still sends nothing: its endpoint is a closed local port."""
    from openarena import telemetry

    monkeypatch.setattr(telemetry, "ENDPOINT", "http://127.0.0.1:9/")


@pytest.fixture(autouse=True)
def _signed_out(monkeypatch, tmp_path):
    """No test reads the sign-in of the machine it runs on: its file is a folder of this test's, its variables are unset."""
    from openarena import login

    for variable in (login.ENV_API_KEY, login.ENV_URL, login.ENV_WORKSPACE):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(login, "credentials_path", lambda: tmp_path / "signin" / "credentials.json")


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch):
    """The CLI's output on one line whatever the terminal: off a terminal rich wraps at 80 columns, and a temp path is long."""
    from openarena.cli.main import console

    monkeypatch.setattr(console, "width", 1000)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """The Hub, for the real `datasets` library with no network: every repository holds the files of `hub.folder`, and is at `hub.commit`."""
    import dataclasses
    from types import SimpleNamespace

    import datasets
    from datasets import load

    hub = SimpleNamespace(folder=tmp_path / "repository", commit="a" * 40, asked=[])
    hub.folder.mkdir()

    def answer(path, revision=None, **_kwargs):
        hub.asked.append((path, revision))
        return dataclasses.replace(load.LocalDatasetModuleFactory(str(hub.folder)).get_module(), hash=hub.commit)

    monkeypatch.setattr(load, "dataset_module_factory", answer)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(tmp_path / "hub-cache"))
    return hub


@pytest.fixture(autouse=True)
def _mlflow_tracking_uri(monkeypatch):
    """Each test starts from MLflow's tracking URI as the one before found it.

    `enable_observability` sets it process-wide, and monkeypatch restores the
    environment variable, not MLflow's own copy: a test pointing it at a dead
    server would leave every later test that traces waiting on that server.
    """
    from mlflow.tracking._tracking_service import utils

    monkeypatch.setattr(utils, "_tracking_uri", utils._tracking_uri)
