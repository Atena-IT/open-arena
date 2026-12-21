# License Apache 2.0: (c) 2026 Atena-Reply

"""What a run does when a call, a row or a cell cannot be answered: a row scores 0, a cell fails alone, the run says so."""

import asyncio
import json

import pytest
import yaml
from click.testing import CliRunner

from openarena.cli.main import cli, init
from openarena.programs.a2a_program import A2aAgent

_SCHEMAS = {
    "input_template": '{"question": {{ question | tojson }}}',
    "output_template": '{"answer": {{ answer | tojson }}}',
    "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
}


def test_a_row_the_a2a_agent_does_not_answer_predicts_nothing():
    class Input:
        def get_json(self):
            return {"question": "2 + 2?"}

    agent = A2aAgent(url="http://agent.invalid", schema=_SCHEMAS["output_schema"], timeout_sec=5)

    async def times_out(text):
        raise TimeoutError

    agent.ask = times_out
    assert asyncio.run(agent.call(Input())) is None
    assert agent.last_failure == "no answer within 5s"


def _workspace(tmp_path):
    (tmp_path / "rows.jsonl").write_text(json.dumps({"question": "2 + 2?", "answer": "4"}) + "\n")
    registries = {
        # openai without a key fails every call locally: no network, no bill.
        "models": {"nokey": {"model": "openai/gpt-4o-mini"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "mcp_servers": {"ghost": {"transport": "stdio", "command": "not-a-command-on-any-path", "args": []}},
        "datasets": {
            "qa": {"type": "local", "config": {"path": str(tmp_path / "rows.jsonl"), **_SCHEMAS}, "reward": "exact"},
            "tooled": {
                "type": "local",
                "config": {"path": str(tmp_path / "rows.jsonl"), **_SCHEMAS},
                "agent": {"mcp_servers": ["ghost"]},
                "reward": "exact",
            },
        },
        "evaluations": {"e": {"language_models": ["nokey"], "datasets": ["qa", "tooled"]}},
    }
    configs = tmp_path / "configs"
    configs.mkdir()
    for section, entries in registries.items():
        (configs / f"{section}.yaml").write_text(yaml.safe_dump({section: entries}))
    return configs


def test_cells_that_cannot_answer_fail_alone_and_the_run_exits_1(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    configs, state = _workspace(tmp_path), tmp_path / "state"
    run = CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(state)])
    said = " ".join(run.output.split())
    assert run.exit_code == 1, run.output
    # Every call failed: the cell fails with the provider's error, not a 0 a resume would keep.
    assert "no row got an answer" in said and "OPENAI_API_KEY" in said
    # A server that cannot start fails its own cell; the run went on and wrote the other.
    assert "could not load the MCP tools of ['ghost']" in said
    assert "2 cell(s) failed" in said
    rows = json.loads((state / "e" / "result.json").read_text())["rows"]
    assert {(r["dataset"], r["status"], r["value"]) for r in rows} == {("qa", "FAILED", None), ("tooled", "FAILED", None)}


def _closed_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _listening():
    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    return server


def test_an_ollama_model_with_no_ollama_fails_its_cell_at_once_saying_how_to_start_it(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    # The engine's calls go to `localhost:<OLLAMA_PORT>`, here a port nothing listens on; an Ollama that answers at
    # `OLLAMA_API_BASE` is no help, as the call never goes there.
    port = _closed_port()
    monkeypatch.setattr(evaluate, "OLLAMA_PORT", port)
    server = _listening()
    monkeypatch.setenv("OLLAMA_API_BASE", f"http://127.0.0.1:{server.getsockname()[1]}")
    configs, state = _workspace(tmp_path), tmp_path / "state"
    models = configs / "models.yaml"
    models.write_text(yaml.safe_dump({"models": {"qwen25": {"model": "ollama/qwen2.5:3b"}}}))
    (configs / "evaluations.yaml").write_text(yaml.safe_dump({"evaluations": {"e": {"language_models": ["qwen25"], "datasets": ["qa"]}}}))
    run = CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(state)])
    said = " ".join(run.output.split())
    assert run.exit_code == 1, run.output
    server.close()
    assert f"qwen25 failed: cannot reach Ollama at http://localhost:{port}. Start it (ollama serve) and pull the model (ollama pull qwen2.5:3b)." in said
    assert "OLLAMA_API_BASE" not in said
    assert "FailedTrialError" not in said and "LiteLLM" not in said  # no row was called
    rows = json.loads((state / "e" / "result.json").read_text())["rows"]
    assert {(r["dataset"], r["status"]) for r in rows} == {("qa", "FAILED")}


def test_only_an_ollama_model_whose_server_does_not_answer_is_said_down(monkeypatch):
    import openarena.evaluate as evaluate
    from openarena.evaluate import ollama_down

    assert asyncio.run(ollama_down("openai/gpt-4o-mini")) is None
    monkeypatch.setattr(evaluate, "OLLAMA_PORT", _closed_port())
    down = asyncio.run(ollama_down("ollama_chat/llama3.2"))
    assert f"cannot reach Ollama at http://localhost:{evaluate.OLLAMA_PORT}" in down and "OLLAMA_API_BASE" not in down
    with _listening() as server:
        monkeypatch.setattr(evaluate, "OLLAMA_PORT", server.getsockname()[1])
        assert asyncio.run(ollama_down("ollama/llama3.2")) is None


def test_the_ollama_check_asks_where_the_call_goes_whatever_ollama_api_base_says(monkeypatch):
    import openarena.evaluate as evaluate
    from openarena.evaluate import ollama_down

    # An Ollama answers where the call goes: an `OLLAMA_API_BASE` nothing answers at does not fail the cell.
    with _listening() as there:
        monkeypatch.setattr(evaluate, "OLLAMA_PORT", there.getsockname()[1])
        monkeypatch.setenv("OLLAMA_API_BASE", f"http://127.0.0.1:{_closed_port()}")
        assert asyncio.run(ollama_down("ollama/llama3.2")) is None
    # Nothing answers where the call goes: an Ollama at `OLLAMA_API_BASE` does not pass the cell.
    with _listening() as elsewhere:
        monkeypatch.setenv("OLLAMA_API_BASE", f"http://127.0.0.1:{elsewhere.getsockname()[1]}")
        monkeypatch.setattr(evaluate, "OLLAMA_PORT", _closed_port())
        assert "cannot reach Ollama" in asyncio.run(ollama_down("ollama/llama3.2"))


def test_a_proxy_does_not_leave_the_local_ollama_unasked(monkeypatch):
    import openarena.evaluate as evaluate
    from openarena.evaluate import ollama_down

    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setattr(evaluate, "OLLAMA_PORT", _closed_port())
    assert "cannot reach Ollama" in asyncio.run(ollama_down("ollama/llama3.2"))


@pytest.mark.parametrize("limit", [{}, {"limit": 5}], ids=["no limit", "limit"])
def test_a_dataset_with_no_rows_fails_its_cell_naming_the_dataset_and_its_file(tmp_path, monkeypatch, limit):
    import openarena.evaluate as evaluate

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    built = []
    build_program = evaluate.build_program

    async def watched(*args, **kwargs):
        built.append(args[0])
        return await build_program(*args, **kwargs)

    monkeypatch.setattr(evaluate, "build_program", watched)
    configs, state = _workspace(tmp_path), tmp_path / "state"
    (tmp_path / "empty.jsonl").write_text("")
    datasets = yaml.safe_load((configs / "datasets.yaml").read_text())
    datasets["datasets"]["empty"] = {"type": "local", "config": {"path": str(tmp_path / "empty.jsonl"), **limit, **_SCHEMAS}, "reward": "exact"}
    (configs / "datasets.yaml").write_text(yaml.safe_dump(datasets))
    (configs / "evaluations.yaml").write_text(yaml.safe_dump({"evaluations": {"e": {"language_models": ["nokey"], "datasets": ["empty"]}}}))
    run = CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(state)])
    said = " ".join(run.output.split())
    assert run.exit_code == 1, run.output
    assert f"dataset 'empty' has no rows: check its path '{tmp_path / 'empty.jsonl'}'" in said
    assert "Synalinks program" not in said and " object at 0x" not in said
    assert built == []  # nothing was built, so nothing is left open
    rows = json.loads((state / "e" / "result.json").read_text())["rows"]
    assert [(r["dataset"], r["status"], r["value"]) for r in rows] == [("empty", "FAILED", None)]


def test_a_limit_of_zero_says_the_limit_emptied_the_dataset_not_its_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    configs, state = _workspace(tmp_path), tmp_path / "state"
    datasets = yaml.safe_load((configs / "datasets.yaml").read_text())
    datasets["datasets"]["none"] = {"type": "local", "config": {"path": str(tmp_path / "rows.jsonl"), "limit": 0, **_SCHEMAS}, "reward": "exact"}
    (configs / "datasets.yaml").write_text(yaml.safe_dump(datasets))
    (configs / "evaluations.yaml").write_text(yaml.safe_dump({"evaluations": {"e": {"language_models": ["nokey"], "datasets": ["none"]}}}))
    run = CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(state)])
    said = " ".join(run.output.split())
    assert run.exit_code == 1, run.output
    assert "dataset 'none' has no rows within its limit 0: raise its limit" in said and "rows.jsonl" not in said
    rows = json.loads((state / "e" / "result.json").read_text())["rows"]
    assert [(r["dataset"], r["status"], r["value"]) for r in rows] == [("none", "FAILED", None)]


@pytest.mark.parametrize(
    ("name", "text", "error"),
    [
        ("bad.jsonl", json.dumps({"question": "2 + 2?", "answer": "4"}) + "\nnot json\n", "JSONDecodeError"),
        # A field over `csv.field_size_limit()` (131,072 characters) raises `csv.Error`, which is no `ValueError`.
        ("bad.csv", "question,answer\n2 + 2?,4\n" + "x" * 200_000 + ",4\n", "field larger than field limit"),
    ],
    ids=["jsonl", "csv"],
)
def test_a_row_that_does_not_parse_within_the_limit_fails_the_cell_not_the_run(tmp_path, monkeypatch, name, text, error):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    configs, state = _workspace(tmp_path), tmp_path / "state"
    (tmp_path / name).write_text(text)
    datasets = yaml.safe_load((configs / "datasets.yaml").read_text())
    datasets["datasets"]["bad"] = {"type": "local", "config": {"path": str(tmp_path / name), "limit": 5, **_SCHEMAS}, "reward": "exact"}
    (configs / "datasets.yaml").write_text(yaml.safe_dump(datasets))
    (configs / "evaluations.yaml").write_text(yaml.safe_dump({"evaluations": {"e": {"language_models": ["nokey"], "datasets": ["bad"]}}}))
    run = CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(state)])
    assert run.exit_code == 1 and isinstance(run.exception, SystemExit), run.output  # the cell failed; the sweep did not raise
    assert error in " ".join(run.output.split())
    rows = json.loads((state / "e" / "result.json").read_text())["rows"]
    assert [(r["dataset"], r["status"]) for r in rows] == [("bad", "FAILED")]


def test_the_ollama_probe_tries_the_next_address_early_like_litellm_does(monkeypatch):
    from openarena.evaluate import ollama_down

    seen = {}

    async def fake_open_connection(host, port, **kwargs):
        seen.update(kwargs, host=host, port=port)
        raise OSError("down")

    monkeypatch.setattr(asyncio, "open_connection", fake_open_connection)
    monkeypatch.setenv("OLLAMA_API_BASE", "http://elsewhere.invalid:1234")
    assert "cannot reach Ollama at http://localhost:11434" in asyncio.run(ollama_down("ollama/llama3.2"))
    # The framework's default address, not `OLLAMA_API_BASE`; a dead IPv6 address must not use the whole 3 s.
    assert seen == {"host": "localhost", "port": 11434, "happy_eyeballs_delay": 0.25}


def test_an_event_loop_with_no_happy_eyeballs_leaves_the_ollama_unchecked(monkeypatch):
    from openarena.evaluate import ollama_down

    async def uvloop_like(host, port, **kwargs):
        raise TypeError("create_connection() got an unexpected keyword argument 'happy_eyeballs_delay'")

    monkeypatch.setattr(asyncio, "open_connection", uvloop_like)
    assert asyncio.run(ollama_down("ollama/llama3.2")) is None  # not said down: the sweep goes on


def test_a_run_whose_cells_all_scored_exits_0(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        return {
            "meta": {"models": ["qwen38"], "datasets": ["gsm8k-20"], "metrics": ["reward"]},
            "rows": [{"model": "qwen38", "dataset": "gsm8k-20", "metric": "reward", "value": 0.0, "status": "COMPLETED"}],
        }

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    run = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state")])
    assert run.exit_code == 0, run.output


def test_a_cell_is_judged_on_its_rows_answers_not_on_its_model_calls():
    import keras_tuner
    import pytest
    from synalinks.src.backend import JsonDataModel

    from openarena.evaluate import _NoAnswerGuard

    class Program:
        """An agent's program, built: its model calls (tool requests) went through, its final answers did not."""

        _compile_metrics = None

        def _flatten_modules(self):
            return []

        async def compute_metrics(self, x, y, y_pred):
            return {}

    row = JsonDataModel(json={"question": "2 + 2?"}, schema=_SCHEMAS["input_schema"])
    program = Program()
    guard = _NoAnswerGuard(program)
    asyncio.run(program.compute_metrics([row, row], [None, None], [None, None]))
    with pytest.raises(keras_tuner.errors.FailedTrialError, match=r"all 2 row\(s\) failed"):
        guard.on_test_end()

    answered = Program()
    guard = _NoAnswerGuard(answered)
    asyncio.run(answered.compute_metrics([row, row], [None, None], [None, JsonDataModel(json={"answer": "4"}, schema=_SCHEMAS["output_schema"])]))
    guard.on_test_end()  # one row answered: the cell keeps its score
