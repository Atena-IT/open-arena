# License Apache 2.0: (c) 2026 Atena-Reply

"""A cell's error is masked like any other content: the secrets of the environment never reach what a run records or says (ABC-356).

A model's error, an A2A agent's URL and an MCP server's URL are each made to carry a secret the environment holds
under a name that says so; what the run kept (its result, its events, the state folder) and what it warned must not.
"""

import asyncio
import json
import warnings

import pytest
import synalinks
import yaml
from test_sweep import ROWS, _config

from openarena.evaluate import run_sweep

SECRET = "sk-live-0123456789abcdef"


@pytest.fixture(autouse=True)
def _a_secret_in_the_environment(monkeypatch):
    monkeypatch.setenv("PROVIDER_API_KEY", SECRET)


class _Refused(RuntimeError):
    """A provider refusing the key: its 401 is not retried, so the cell fails at once."""

    status_code = 401


def _kept(result, events, state) -> str:
    """Everything a run kept or said, as one text: its result, its events, each file of its state folder."""
    files = [p.read_text(errors="replace") for p in state.rglob("*") if p.is_file()]
    return json.dumps([result, events]) + "\n".join(files)


def _run(config, state):
    events = []
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        result = asyncio.run(run_sweep(str(config), state_dir=state, on_event=events.append))
    return result, events, [str(w.message) for w in warned]


def _errors(events):
    [end] = [e for e in events if e["event"] == "dataset_end"]
    return end["errors"]


def test_a_models_error_that_quotes_a_secret_reaches_the_cell_masked(tmp_path, monkeypatch):
    async def refused(self, messages, **kwargs):
        raise _Refused(f"401 Incorrect API key provided: {SECRET}")

    monkeypatch.setattr(synalinks.LanguageModel, "_acompletion", refused)
    result, events, _ = _run(_config(tmp_path), tmp_path / "state")
    errors = _errors(events)
    assert set(errors) == {"right", "wrong"} and all("no row got an answer" in e and "Incorrect API key provided: ***" in e for e in errors.values())
    assert SECRET not in _kept(result, events, tmp_path / "state")


def test_a_key_the_guards_cut_would_split_is_masked_before_the_cut(tmp_path, monkeypatch):
    from openarena.evaluate import MAX_FIRST_ERROR

    async def refused(self, messages, **kwargs):
        raise _Refused("x" * (MAX_FIRST_ERROR - 10) + f" {SECRET}")

    monkeypatch.setattr(synalinks.LanguageModel, "_acompletion", refused)
    result, events, _ = _run(_config(tmp_path), tmp_path / "state")
    assert SECRET[:8] not in _kept(result, events, tmp_path / "state")


@pytest.mark.parametrize("secret", ["line-one-abcdefgh\nline-two-ijklmnop", "two  spaces  secret", "tab\tsecret-xyz"])
def test_a_secret_that_holds_whitespace_is_masked_as_the_environment_spells_it(tmp_path, monkeypatch, secret):
    """The guard shortens the error to one line: it masks first, or a secret with a newline, a tab or a double space is no longer found."""
    monkeypatch.setenv("SIGNING_PRIVATE_KEY", secret)

    async def refused(self, messages, **kwargs):
        raise _Refused(f"401 the key {secret} is refused")

    monkeypatch.setattr(synalinks.LanguageModel, "_acompletion", refused)
    result, events, _ = _run(_config(tmp_path), tmp_path / "state")
    assert all("the key *** is refused" in e for e in _errors(events).values())  # in the guard's message
    kept = _kept(result, events, tmp_path / "state")
    # and in what the state folder kept, `trial.json` among it: as it is, as JSON writes it, and collapsed
    assert not any(form in kept for form in (secret, json.dumps(secret)[1:-1], " ".join(secret.split())))


def _a2a_config(tmp_path, url):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["datasets"]["qa"]["a2a"] = {}
    config["a2a_agents"] = {"bot": {"url": url}}
    config["evaluation"]["language_models"] = ["bot"]
    path.write_text(yaml.safe_dump(config))
    return path


def test_an_a2a_agent_whose_url_carries_a_secret_is_masked_in_the_cell_and_the_warning(tmp_path, monkeypatch):
    from openarena.programs import a2a_program

    url = f"http://agent.invalid/rpc?token={SECRET}"

    async def unreachable(self, text):
        raise ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(a2a_program.A2aAgent, "ask", unreachable)
    result, events, warned = _run(_a2a_config(tmp_path, url), tmp_path / "state")
    assert "token=***" in _errors(events)["bot"] and any("A2A agent" in w for w in warned)
    assert SECRET not in _kept(result, events, tmp_path / "state") and not any(SECRET in w for w in warned)


def test_an_mcp_server_whose_url_carries_a_secret_is_masked_in_the_cell(tmp_path, monkeypatch):
    url = f"https://tools.invalid/mcp?token={SECRET}"

    class Client:
        def __init__(self, connections):
            pass

        async def get_tools(self):
            raise RuntimeError(f"Client error '401 Unauthorized' for url '{url}'")

    monkeypatch.setattr(synalinks, "MultiServerMCPClient", Client)
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["mcp_servers"] = {"tools": {"transport": "streamable_http", "url": url}}
    config["datasets"]["qa"]["agent"] = {"mcp_servers": ["tools"]}
    config["datasets"]["qa"].pop("generator", None)
    path.write_text(yaml.safe_dump(config))
    result, events, warned = _run(path, tmp_path / "state")
    assert all("could not load the MCP tools" in e and "token=***" in e for e in _errors(events).values())
    assert SECRET not in _kept(result, events, tmp_path / "state") and not any(SECRET in w for w in warned)


def test_the_a2a_warning_for_a_row_the_agent_did_not_answer_masks_the_url():
    from openarena.programs.a2a_program import A2aAgent

    class Input:
        def get_json(self):
            return {"question": "2 + 2?"}

    url = f"http://agent.invalid/rpc?token={SECRET}"
    agent = A2aAgent(url=url, schema={"type": "object", "properties": {"answer": {"type": "string"}}}, timeout_sec=5)

    async def unreachable(text):
        raise ConnectionError(f"cannot reach {url}")

    agent.ask = unreachable
    with pytest.warns(UserWarning, match=r"A2A agent .*token=\*\*\*") as warned:
        assert asyncio.run(agent.call(Input())) is None
    assert SECRET not in "".join(str(w.message) for w in warned)
