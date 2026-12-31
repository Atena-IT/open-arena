# License Apache 2.0: (c) 2026 Atena-Reply

"""A sweep whose datasets agent servers answer, the servers faked: the variants it scores, what each records, what the
cache keeps, and what no header of an entry may reach."""

import json
import re
import warnings

import httpx
import pytest
import yaml

import openarena.programs.agent_server_program as module
from openarena.executors import LocalExecutor
from openarena.leaderboard import board, rank

UUID = "fe096781-5601-53d2-b2f6-0d3403f7e9ca"
ANSWERS = {"What is 17*23?": "391", "Capital of Italy?": "Rome"}
ROWS = [{"q": q, "a": a} for q, a in ANSWERS.items()]
DATASET = {
    "type": "local",
    "config": {
        "path": "rows.jsonl",
        "input_template": '{"question": {{ q | tojson }}}',
        "output_template": '{"answer": {{ a | tojson }}}',
        "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False},
        "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False},
    },
    "reward": "exact",
}
HEADER = "literal-header-value-9z"  # written in the entry itself: no environment variable says it is a secret


class Servers:
    """One Agent Server per host. It answers each question right, names the model it was asked for, and keeps what it was asked."""

    def __init__(self):
        self.runs: list[tuple[str, str, str]] = []  # (host, model, question)
        self.asked: list[str] = []  # every path requested
        self.refuse: dict[str, str] = {}  # host -> the text of its run's `error` event
        self.plain = False  # the answer as free text, not as JSON
        self.silent: set[str] = set()  # the models, or the questions, whose tokens are not reported
        self.answering: str | None = None  # the model every reply names, whichever was asked for

    def __call__(self, request):
        self.asked.append(request.url.path)
        if request.url.path == "/assistants/search":
            return httpx.Response(200, json=[{"assistant_id": UUID}])
        if request.url.path.endswith("/schemas"):
            return httpx.Response(200, json={"context_schema": {"properties": {"model": {"type": "string"}}}})
        body = json.loads(request.content)
        model = body["context"]["model"]
        sent = body["input"]["messages"][0]["content"]
        question = sent if sent in ANSWERS else json.loads(sent[sent.index("{") :])["question"]
        self.runs.append((request.url.host, model, question))
        if said := self.refuse.get(request.url.host):
            return self._stream(("error", {"error": "AuthError", "message": f"{said} {request.headers.get('x-api-key')}"}), ("end", {"status": "error"}))
        usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        content = ANSWERS[question] if self.plain else json.dumps({"answer": ANSWERS[question]})
        answer = {"type": "ai", "id": f"a-{len(self.runs)}", "content": content,
                  "usage_metadata": None if {model, question} & self.silent else usage, "response_metadata": {"model_name": self.answering or model.split("/")[-1]}}
        human = {"type": "human", "id": "h", "content": sent}
        return self._stream(("values", {"messages": [human, answer]}), ("end", {"status": "success"}))

    def _stream(self, *events):
        return httpx.Response(200, content="".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode())


@pytest.fixture
def servers(monkeypatch, tmp_path):
    fake = Servers()

    def client(connection, timeout=None):
        return httpx.AsyncClient(headers=dict(connection.get("headers") or {}), transport=httpx.MockTransport(fake))

    monkeypatch.setattr(module, "http_client", client)
    monkeypatch.delenv("ARENA_TRACE_DESTINATIONS", raising=False)
    monkeypatch.chdir(tmp_path)  # the dataset's `path`
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return fake


def _write(tmp_path, *, datasets=None, agent_servers=None, evaluation=None, models=None):
    registries = {
        "models": models or {"mini": {"model": "openai/gpt-5-mini"}, "nano": {"model": "openai/gpt-5-nano"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": datasets or {"questions": DATASET},
        "agent_servers": agent_servers or {
            "helpdesk": {"url": "http://helpdesk.example", "assistant_id": "agent"},
            "other": {"url": "http://other.example", "assistant_id": "agent"},
        },
        "evaluations": {"e": evaluation or {
            "datasets": ["questions"], "language_models": ["mini", "nano"], "agent_servers": ["helpdesk", "other"], "metrics": ["cost"],
        }},
    }
    configs = tmp_path / "configs"
    configs.mkdir(exist_ok=True)
    for section, entries in registries.items():
        (configs / f"{section}.yaml").write_text(yaml.safe_dump({section: entries}))
    return configs


def _run(tmp_path, **kwargs):
    events = []
    result = LocalExecutor(_write(tmp_path, **kwargs), tmp_path / "state").run("e", on_event=events.append)
    return result, events


def _cells(result, metric="reward"):
    return {(r["dataset"], r["model"]): r for r in result["rows"] if r["metric"] == metric}


def test_each_model_answers_each_dataset_through_each_agent_server(servers, tmp_path):
    result, events = _run(tmp_path)

    cells = _cells(result)
    assert sorted(cells) == [(f"questions.{s}", m) for s in ("helpdesk", "other") for m in ("mini", "nano")]
    assert {(r["status"], r["value"]) for r in cells.values()} == {("COMPLETED", 1.0)}
    cell = cells["questions.helpdesk", "mini"]
    assert (cell["source_dataset"], cell["agent_server"], cell["answered_by"]) == ("questions", "helpdesk", ["gpt-5-mini"])
    assert result["meta"]["datasets"] == ["questions.helpdesk", "questions.other"]
    assert result["meta"]["agent_servers"]["questions.other"] == {"source_dataset": "questions", "agent_server": "other"}
    assert all(r["value"] > 0 for r in _cells(result, "cost").values())
    # Each server is asked each model on each row, once.
    assert sorted(servers.runs) == sorted(
        (f"{s}.example", f"openai/gpt-5-{m}", q) for s in ("helpdesk", "other") for m in ("mini", "nano") for q in ANSWERS
    )
    told = [e for e in events if e.get("dataset") == "questions.other"]
    assert told and all(e["source_dataset"] == "questions" and e["agent_server"] == "other" for e in told)


@pytest.mark.parametrize("cost", ["cost", {"class": "cost", "alias": "usd", "objective": True, "direction": "min"}])
def test_an_unknown_cost_is_no_cost_wherever_a_cell_is_read(servers, tmp_path, cost):
    servers.silent = {"openai/gpt-5-nano"}
    configs = _write(tmp_path, evaluation={
        "datasets": ["questions"], "language_models": ["mini", "nano"], "agent_servers": ["helpdesk"], "metrics": [cost],
    })
    events, name = [], "cost" if cost == "cost" else "usd"
    result = LocalExecutor(configs, tmp_path / "state", verbose=1).run("e", on_event=events.append)  # the progress bar shows it too

    costs = _cells(result, name)
    assert {r["status"] for r in result["rows"]} == {"COMPLETED"}
    assert costs["questions.helpdesk", "mini"]["value"] > 0 and costs["questions.helpdesk", "nano"]["value"] is None
    told = [e for e in events if e.get("model") == "nano" and e["event"] in ("batch", "cell_end")]
    assert told and not [e for e in told if name in {**e.get("usage", {}), **e.get("metrics", {})}]
    # As good as `mini` on the reward and free, it would share the frontier; without a cost it is not on it.
    assert result["meta"]["frontier_by_ds"]["questions.helpdesk"] == ([] if cost == "cost" else ["mini"])
    data = board([{"id": "r", "result": result}], eol=False)
    assert {e["model"]: name in e["scores"]["questions.helpdesk"]["metrics"] for e in data["entries"]} == {"mini": True, "nano": False}
    assert name not in rank(data)["shares"]
    assert LocalExecutor(configs, tmp_path / "state").run("e")["rows"] == result["rows"]  # from the cache


def test_the_progress_bar_forgets_a_cost_that_is_no_longer_known(servers, tmp_path, capsys):
    servers.silent = {ROWS[-1]["q"]}
    configs = _write(tmp_path, evaluation={
        "datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["helpdesk"], "metrics": ["cost"],
    })
    LocalExecutor(configs, tmp_path / "state", verbose=1).run("e")
    first, *_, last = re.findall(r" - cost: (\S+)", capsys.readouterr().out)
    assert float(first) > 0 and last == "nan"


def test_a_cell_another_model_answered_fails_naming_both(servers, tmp_path):
    servers.answering = "gpt-5-mini-2025-08-07"
    with pytest.warns(UserWarning, match="only gpt-5-mini-2025-08-07 answered"):
        result, events = _run(tmp_path)
    assert {(r["model"], r["status"]) for r in result["rows"]} == {("mini", "COMPLETED"), ("nano", "FAILED")}
    said = next(e["errors"]["nano"] for e in events if e["event"] == "dataset_end")
    assert "asked for openai/gpt-5-nano, and only gpt-5-mini-2025-08-07 answered" in said


def test_a_resume_asks_nothing_and_keeps_what_each_cell_recorded(servers, tmp_path):
    first, _ = _run(tmp_path)
    servers.asked.clear()

    again, _ = _run(tmp_path)

    assert servers.asked == []
    assert again["rows"] == first["rows"]
    assert not list((tmp_path / "state").rglob("answered_by.json"))


def test_a_changed_agent_entry_runs_only_its_own_cells_again(servers, tmp_path):
    _run(tmp_path)
    servers.runs.clear()

    with pytest.warns(UserWarning, match="its agent server changed"):
        _, events = _run(tmp_path, agent_servers={
            "helpdesk": {"url": "http://helpdesk.example", "assistant_id": "agent", "timeout_sec": 60},
            "other": {"url": "http://other.example", "assistant_id": "agent"},
        })

    assert {host for host, _, _ in servers.runs} == {"helpdesk.example"} and len(servers.runs) == 4
    assert {e["dataset"] for e in events if e["event"] == "cell_stale"} == {"questions.helpdesk"}


def test_a_changed_dataset_runs_each_of_its_variants_again(servers, tmp_path):
    _run(tmp_path)
    servers.runs.clear()

    with pytest.warns(UserWarning, match="its dataset changed"):
        _run(tmp_path, datasets={"questions": {**DATASET, "generator": {"instructions": "Be brief."}}})

    assert len(servers.runs) == 8


def test_a_dataset_with_no_output_schema_is_scored_on_the_answer_not_on_the_steps(servers, tmp_path):
    free = {**DATASET, "config": {**DATASET["config"], "output_template": '{"role": "assistant", "content": {{ a | tojson }}}'}}
    del free["config"]["output_schema"]
    plain = {**free, "metrics": ["exact_match"]}
    servers.plain = True
    result, _ = _run(tmp_path, datasets={"questions": plain}, evaluation={
        "datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["helpdesk"],
    })
    # The answer is the message's text; neither the reward nor the metric may read `messages`.
    assert {(r["metric"], r["status"], r["value"]) for r in result["rows"]} == {("reward", "COMPLETED", 1.0), ("exact_match", "COMPLETED", 1.0)}


def test_a_reward_of_the_whole_answer_leaves_the_inputs_and_steps_returned_beside_it(servers, tmp_path):
    echoed = {**DATASET, "generator": {"return_inputs": True}}
    result, _ = _run(tmp_path, datasets={"questions": echoed}, evaluation={
        "datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["helpdesk"],
    })
    assert _cells(result)["questions.helpdesk", "mini"]["value"] == 1.0


def test_an_output_field_named_messages_is_refused_before_any_row(servers, tmp_path):
    clash = {**DATASET, "config": {**DATASET["config"], "output_template": '{"messages": {{ a | tojson }}}', "output_schema":
             {"type": "object", "properties": {"messages": {"type": "string"}}, "required": ["messages"], "additionalProperties": False}}}
    with pytest.raises(ValueError, match="`messages` field"):
        _run(tmp_path, datasets={"questions": clash})
    assert servers.asked == []


def test_an_assistant_that_refuses_a_model_fails_that_cell_alone(servers, tmp_path, monkeypatch):
    real = Servers.__call__

    def enum_only_mini(self, request):
        if request.url.path.endswith("/schemas") and request.url.host == "other.example":
            return httpx.Response(200, json={"context_schema": {"properties": {"model": {"enum": ["openai/gpt-5-mini"]}}}})
        return real(self, request)

    monkeypatch.setattr(Servers, "__call__", enum_only_mini)
    result, events = _run(tmp_path)

    cells = _cells(result)
    assert cells["questions.other", "nano"]["status"] == "FAILED"
    assert {r["status"] for k, r in cells.items() if k != ("questions.other", "nano")} == {"COMPLETED"}
    said = next(e["errors"]["nano"] for e in events if e["event"] == "dataset_end" and e["dataset"] == "questions.other")
    assert said.startswith("Agent server http://other.example") and "does not accept openai/gpt-5-nano" in said
    assert not [r for r in servers.runs if r[:2] == ("other.example", "openai/gpt-5-nano")]


def test_a_cell_whose_rows_all_fail_is_failed_and_no_header_is_shown_anywhere(servers, tmp_path):
    servers.refuse["helpdesk.example"] = "bad key"
    entries = {"helpdesk": {"url": "http://helpdesk.example", "assistant_id": "agent", "headers": {"x-api-key": HEADER}}}
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        result, events = _run(tmp_path, agent_servers=entries, evaluation={
            "datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["helpdesk"],
        })

    assert {r["status"] for r in result["rows"]} == {"FAILED"}
    errors = next(e["errors"] for e in events if e["event"] == "dataset_end")
    assert "no row got an answer" in errors["mini"] and "bad key ***" in errors["mini"]
    seen = [json.dumps(result), json.dumps(events, default=str), *(str(w.message) for w in warned)]
    seen += [p.read_text() for p in (tmp_path / "state").rglob("*.json")]
    assert not [text for text in seen if HEADER in text]


def test_params_are_said_not_to_be_sent_once_for_each_model(servers, tmp_path):
    models = {"mini": {"model": "openai/gpt-5-mini", "params": {"temperature": 0}}, "nano": {"model": "openai/gpt-5-nano"}}
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        _run(tmp_path, models=models)
    assert [str(w.message).split(":")[0] for w in warned if "`params`" in str(w.message)] == ["mini"]


def test_mapping_one_more_model_leaves_the_cells_already_scored(servers, tmp_path):
    evaluation = {"datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["helpdesk"]}
    entry = {"url": "http://helpdesk.example", "assistant_id": "agent"}
    _run(tmp_path, agent_servers={"helpdesk": entry}, evaluation=evaluation)
    asked = len(servers.runs)
    mapped = {**entry, "models": {"nano": "openai:gpt-5-nano"}}
    result, events = _run(tmp_path, agent_servers={"helpdesk": mapped}, evaluation={**evaluation, "language_models": ["mini", "nano"]})
    assert [e for e in events if e["event"] == "cell_stale"] == []
    assert {model for _, model, _ in servers.runs[asked:]} == {"openai:gpt-5-nano"}


def test_a_changed_name_for_a_model_runs_its_cell_again(servers, tmp_path):
    evaluation = {"datasets": ["questions"], "language_models": ["mini", "nano"], "agent_servers": ["helpdesk"]}
    entry = {"url": "http://helpdesk.example", "assistant_id": "agent"}
    _run(tmp_path, agent_servers={"helpdesk": entry}, evaluation=evaluation)
    asked = len(servers.runs)
    mapped = {**entry, "models": {"nano": "openai:gpt-5-nano"}}
    _, events = _run(tmp_path, agent_servers={"helpdesk": mapped}, evaluation=evaluation)
    assert [(e["model"], e["changed"]) for e in events if e["event"] == "cell_stale"] == [("nano", ["agent server"])]
    assert {model for _, model, _ in servers.runs[asked:]} == {"openai:gpt-5-nano"}


def test_a_dataset_of_chat_messages_sends_them_as_they_are(servers, tmp_path):
    config = {k: v for k, v in DATASET["config"].items() if k != "input_schema"}
    chat = {**DATASET, "config": {**config, "input_template": '{"messages": [{"role": "user", "content": {{ q | tojson }}}]}'}}
    _run(tmp_path, datasets={"questions": chat})
    assert sorted({question for _, _, question in servers.runs}) == sorted(ANSWERS)
