# License Apache 2.0: (c) 2026 Atena-Reply

"""`OLLAMA_API_BASE` is where every `ollama/` model the engine builds is called, and the check before a cell asks the same address.

A model entry takes no `api_base`, so the variable is the only way to put Ollama elsewhere than `http://localhost:11434`, and the
framework, given a bare id, calls that. The fake here answers what litellm asks of Ollama and records each call: its path and model.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import synalinks
import yaml
from click.testing import CliRunner

from test_sweep_defaults import _framework_at_rest

from openarena.cli.main import cli
from openarena.evaluate import ollama_down
from openarena.programs.embedding_program import EmbeddingRetriever
from openarena.programs.utils import (
    OLLAMA_DEFAULT_BASE,
    language_model,
    ollama_base,
    with_ollama_base,
)
from openarena.rewards import build_models


class FakeOllama:
    """An Ollama on a free local port: `/api/chat` answers a JSON for any schema in this file, `/api/embed` three-number vectors."""

    def __init__(self):
        calls = self.calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(
                    self.rfile.read(int(self.headers.get("content-length") or 0))
                    or b"{}"
                )
                calls.append((self.path, body.get("model")))
                if self.path.endswith("/api/chat"):
                    said = {"answer": "4", "reward": 1.0, "critique": "ok"}
                    answer = {
                        "model": body.get("model"),
                        "created_at": "2026-01-01T00:00:00Z",
                        "done": True,
                        "done_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(said)},
                        "prompt_eval_count": 1,
                        "eval_count": 1,
                    }
                elif self.path.endswith("/api/embed"):
                    answer = {
                        "model": body.get("model"),
                        "embeddings": [[0.1, 0.2, 0.3]] * len(body.get("input") or [1]),
                        "prompt_eval_count": 1,
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama(monkeypatch, tmp_path):
    # A sweep writes the framework's home config (its default model's id): the test's own, not the developer's.
    framework = _framework_at_rest(monkeypatch, tmp_path)
    # A proxy in the environment must not stand between the run and this machine's fake.
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost,::1")
    fake = FakeOllama()
    fake.framework = framework
    monkeypatch.setenv("OLLAMA_API_BASE", fake.base)
    yield fake
    fake.close()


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
_TOOL = {
    "type": "function",
    "function": {
        "name": "f",
        "description": "d",
        "parameters": {"type": "object", "properties": {}},
    },
}
_ROW = {
    "question": "2 + 2?",
    "answer": "4",
    "query": "q",
    "passages": ["a", "b"],
    "gold": ["a"],
}


def _run(tmp_path, registries, evaluation="e"):
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "rows.jsonl").write_text(json.dumps(_ROW) + "\n")
    for section, entries in registries.items():
        (configs / f"{section}.yaml").write_text(yaml.safe_dump({section: entries}))
    run = CliRunner().invoke(
        cli,
        [
            "evaluations",
            "run",
            evaluation,
            "--configs",
            str(configs),
            "--state-dir",
            str(tmp_path / "state"),
        ],
    )
    rows = json.loads((tmp_path / "state" / evaluation / "result.json").read_text())[
        "rows"
    ]
    return run, rows


def _dataset(tmp_path, **block):
    return {
        "type": "local",
        "config": {"path": str(tmp_path / "rows.jsonl"), **_SCHEMAS},
        "reward": "exact",
        **block,
    }


@pytest.mark.parametrize(
    ("kind", "block", "model", "path"),
    [
        ("model", {}, {"model": "ollama/llama3.2"}, "/api/chat"),
        ("model, ollama_chat", {}, {"model": "ollama_chat/llama3.2"}, "/api/chat"),
        (
            "model with params",
            {},
            {"model": "ollama/llama3.2", "params": {"temperature": 0}},
            "/api/chat",
        ),
        (
            "tools",
            {"tools": {"tool_schemas": [_TOOL]}},
            {"model": "ollama/llama3.2"},
            "/api/chat",
        ),
        (
            "embedding",
            {"embedding": {"k": 1}},
            {"model": "ollama/mxbai-embed-large", "type": "embedding"},
            "/api/embed",
        ),
        (
            "embedding with params",
            {"embedding": {"k": 1}},
            {
                "model": "ollama/mxbai-embed-large",
                "type": "embedding",
                "params": {"dimensions": 3},
            },
            "/api/embed",
        ),
    ],
)
def test_a_cell_calls_its_ollama_model_at_the_variable(
    tmp_path, ollama, kind, block, model, path
):
    """Case (b) of the review: nothing on `localhost:11434`, an Ollama at `OLLAMA_API_BASE`: the cell scores."""
    dataset = _dataset(tmp_path, **block)
    if "embedding" in block:
        dataset["config"]["input_template"] = (
            '{"query": {{ query | tojson }}, "chunks": {{ passages | tojson }}}'
        )
        dataset["config"]["output_template"] = '{"chunks": {{ gold | tojson }}}'
        dataset["config"].pop("input_schema"), dataset["config"].pop("output_schema")
        dataset["reward"] = "recall"
    registries = {
        "models": {"m": model},
        "rewards": {
            "exact": {"type": "exact_match"},
            "recall": {"type": "retrieval_recall"},
        },
        "datasets": {"d": dataset},
        "evaluations": {"e": {"language_models": ["m"], "datasets": ["d"]}},
    }
    run, rows = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    assert [r["status"] for r in rows] == ["COMPLETED"]
    assert any(
        p.endswith(path) and m == model["model"].partition("/")[2]
        for p, m in ollama.calls
    ), ollama.calls


def test_the_models_a_judge_and_an_embedding_reward_default_to_are_called_at_the_variable_too(
    tmp_path, ollama
):
    """A judge and an embedding metric that name no model take the evaluation's defaults: both must reach the variable's address."""
    registries = {
        "models": {
            "cell": {"model": "ollama/cell"},
            "judge": {"model": "ollama/judge"},
            "emb": {"model": "ollama/emb", "type": "embedding"},
        },
        "rewards": {"graded": {"type": "lm_as_judge"}},
        "datasets": {
            "d": {
                **_dataset(tmp_path),
                "reward": "graded",
                "metrics": [{"class": "cosine_similarity"}],
            }
        },
        "evaluations": {
            "e": {
                "language_models": ["cell"],
                "datasets": ["d"],
                "default_language_model": "judge",
                "default_embedding_model": "emb",
            }
        },
    }
    run, rows = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    called = {(p.rsplit("/", 1)[1], m) for p, m in ollama.calls}
    assert {("chat", "cell"), ("chat", "judge"), ("embed", "emb")} <= called, (
        ollama.calls
    )


def test_a_judge_that_names_its_ollama_model_is_called_at_the_variable(
    tmp_path, ollama
):
    registries = {
        "models": {
            "cell": {"model": "ollama/cell"},
            "judge": {"model": "ollama/judge"},
        },
        "rewards": {
            "graded": {"type": "lm_as_judge", "config": {"language_model": "judge"}}
        },
        "datasets": {"d": {**_dataset(tmp_path), "reward": "graded"}},
        "evaluations": {"e": {"language_models": ["cell"], "datasets": ["d"]}},
    }
    run, rows = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    assert ("/api/chat", "judge") in ollama.calls, ollama.calls


def test_the_check_before_a_cell_and_the_call_agree_on_the_address(
    tmp_path, ollama, monkeypatch
):
    """Case (a): nothing at `OLLAMA_API_BASE` fails the cell at once, naming it; an Ollama there does not need one on 11434."""
    assert asyncio.run(ollama_down("ollama/llama3.2")) is None
    ollama.close()
    down = asyncio.run(ollama_down("ollama/llama3.2"))
    assert f"cannot reach Ollama at {ollama.base}" in down


def test_build_models_builds_an_ollama_model_at_the_variable_a_bare_id_included(ollama):
    built = build_models(
        {
            "language_model": "ollama/llama3.2",
            "smart_language_model": {"model": "ollama_chat/llama3.2", "temperature": 0},
            "panel_language_models": ["ollama/a", "openai/gpt-4o-mini"],
            "embedding_model": "ollama/mxbai-embed-large",
            "sub_language_model": "openai/gpt-4o-mini",
        }
    )
    assert (
        built["language_model"].api_base == ollama.base
        and built["language_model"].model == "ollama_chat/llama3.2"
    )
    assert built["smart_language_model"].api_base == ollama.base
    assert (
        built["panel_language_models"][0].api_base == ollama.base
        and built["panel_language_models"][1] == "openai/gpt-4o-mini"
    )
    assert (
        isinstance(built["embedding_model"], synalinks.EmbeddingModel)
        and built["embedding_model"].api_base == ollama.base
    )
    assert (
        built["sub_language_model"] == "openai/gpt-4o-mini"
    )  # not an Ollama: left to the framework
    mapped = build_models(
        {"embedding_model": {"model": "ollama/mxbai-embed-large", "dimensions": 3}}
    )["embedding_model"]
    assert mapped.api_base == ollama.base


def test_with_no_variable_an_ollama_model_is_left_to_the_frameworks_default(
    monkeypatch,
):
    for name in ("OLLAMA_API_BASE",):
        monkeypatch.delenv(name, raising=False)
    assert ollama_base("ollama/llama3.2") is None
    assert with_ollama_base("ollama/llama3.2", {"temperature": 0}) == {"temperature": 0}
    assert (
        language_model("ollama/llama3.2") == "ollama/llama3.2"
    )  # the bare id: the framework calls its default
    assert build_models({"language_model": "ollama/llama3.2"}) == {
        "language_model": "ollama/llama3.2"
    }
    assert (
        EmbeddingRetriever("ollama/mxbai-embed-large").embedding_model.api_base
        == OLLAMA_DEFAULT_BASE
    )
    monkeypatch.setenv("OLLAMA_API_BASE", "")  # set and empty is not set
    assert ollama_base("ollama/llama3.2") is None


@pytest.mark.parametrize(
    ("value", "base"),
    [
        ("http://h:11434", "http://h:11434"),
        ("http://h:11434/", "http://h:11434/"),
        ("http://h:11434/ollama", "http://h:11434/ollama"),
        ("h:11434", "http://h:11434"),
        ("  http://h:1  ", "http://h:1"),
    ],
    ids=["url", "trailing slash", "path", "no scheme", "spaces"],
)
def test_the_variable_is_read_as_a_url_and_only_for_ollama_models(
    monkeypatch, value, base
):
    monkeypatch.setenv("OLLAMA_API_BASE", value)
    assert (
        ollama_base("ollama/llama3.2") == base and ollama_base("ollama_chat/x") == base
    )
    assert (
        ollama_base("openai/gpt-4o-mini") is None
        and ollama_base("hosted_vllm/x") is None
    )


def test_an_ollama_model_with_params_keeps_them_beside_the_address(ollama):
    lm = language_model("ollama/llama3.2", {"temperature": 0.5})
    assert lm.api_base == ollama.base and lm.default_kwargs["temperature"] == 0.5


@pytest.mark.parametrize("suffix", ["/", "/ollama"], ids=["trailing slash", "path"])
def test_a_base_with_a_trailing_slash_or_a_path_is_called_under_it(
    tmp_path, ollama, monkeypatch, suffix
):
    monkeypatch.setenv("OLLAMA_API_BASE", ollama.base + suffix)
    registries = {
        "models": {"m": {"model": "ollama/llama3.2"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {"d": _dataset(tmp_path)},
        "evaluations": {"e": {"language_models": ["m"], "datasets": ["d"]}},
    }
    run, rows = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    assert (
        "/api/chat" if suffix == "/" else "/ollama/api/chat",
        "llama3.2",
    ) in ollama.calls, ollama.calls


def test_an_ollama_decision_model_is_built_at_the_variable_too(ollama):
    """A `type: decision` entry as the `decision_model` of a rubric judge: the framework would call its provider default."""
    by_id = build_models({"decision_model": "ollama/laya"})["decision_model"]
    mapped = build_models({"decision_model": {"model": "ollama/laya", "timeout": 5.0}})["decision_model"]
    assert isinstance(by_id, synalinks.DecisionModel) and by_id.api_base == ollama.base
    assert mapped.api_base == ollama.base and mapped.timeout == 5.0


def test_an_api_base_the_caller_gives_is_not_replaced_by_the_variable(ollama):
    assert language_model("ollama/x", {"api_base": "http://a:11434"}).api_base == "http://a:11434"
    assert with_ollama_base("ollama/x", {"api_base": "http://a:11434"}) == {"api_base": "http://a:11434"}
    assert build_models({"embedding_model": {"model": "ollama/e", "api_base": "http://a:11434"}})["embedding_model"].api_base == "http://a:11434"
    assert with_ollama_base("ollama/x", {"api_base": None, "temperature": 0}) == {"api_base": ollama.base, "temperature": 0}


def test_a_default_model_the_framework_saved_is_called_at_the_variable_too(tmp_path, ollama):
    """A judge or an embedding metric that names no model, in an evaluation with no default of its own, takes what the
    framework's home config holds (`openarena` writes it for a default entry with no params): that one is not built here."""
    ollama.framework._DEFAULT_LANGUAGE_MODEL_IDENTIFIER = "ollama/judge"
    ollama.framework._DEFAULT_EMBEDDING_MODEL_IDENTIFIER = "ollama/emb"
    registries = {
        "models": {"cell": {"model": "ollama/cell"}},
        "rewards": {"graded": {"type": "lm_as_judge"}},
        "datasets": {"d": {**_dataset(tmp_path), "reward": "graded", "metrics": [{"class": "cosine_similarity"}]}},
        "evaluations": {"e": {"language_models": ["cell"], "datasets": ["d"]}},
    }
    run, rows = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    called = {(p.rsplit("/", 1)[1], m) for p, m in ollama.calls}
    assert {("chat", "judge"), ("embed", "emb")} <= called, ollama.calls


def test_an_ollama_default_embedding_model_with_no_params_is_handed_to_the_framework_as_its_id(tmp_path, ollama):
    """Built for its address it would be an instance, which the framework persists as no `embedding_model` at all."""
    import openarena.evaluate as evaluate

    registries = {
        "models": {"cell": {"model": "ollama/cell"}, "emb": {"model": "ollama/emb", "type": "embedding"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {"d": {**_dataset(tmp_path), "metrics": [{"class": "cosine_similarity"}]}},
        "evaluations": {"e": {"language_models": ["cell"], "datasets": ["d"], "default_embedding_model": "emb"}},
    }
    run, _ = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    framework = ollama.framework
    seen = []
    on_event = lambda e: e["event"] == "sweep_start" and seen.append((framework._DEFAULT_EMBEDDING_MODEL_IDENTIFIER, synalinks.default_embedding_model().api_base))  # noqa: E731
    asyncio.run(evaluate.run_sweep(str(tmp_path / "state" / "e" / "config.yaml"), state_dir=tmp_path / "state-again", on_event=on_event))
    assert seen == [("ollama/emb", ollama.base)]


def test_a_default_model_a_caller_set_with_its_own_address_keeps_it(tmp_path, ollama):
    """A library caller's default (the platform's) is theirs: only the address the framework filled in is replaced."""
    import openarena.evaluate as evaluate

    registries = {
        "models": {"cell": {"model": "ollama/cell"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {"d": _dataset(tmp_path)},
        "evaluations": {"e": {"language_models": ["cell"], "datasets": ["d"]}},
    }
    run, _ = _run(tmp_path, registries)
    assert run.exit_code == 0, run.output
    mine = synalinks.LanguageModel(model="ollama/judge", api_base="http://callers-host:11434")
    mine_embedding = synalinks.EmbeddingModel(model="ollama/emb", api_base="http://callers-host:11434")
    synalinks.set_default_language_model(mine)
    synalinks.set_default_embedding_model(mine_embedding)
    asyncio.run(evaluate.run_sweep(str(tmp_path / "state" / "e" / "config.yaml"), state_dir=tmp_path / "state-again"))
    assert mine.api_base == mine_embedding.api_base == "http://callers-host:11434"
