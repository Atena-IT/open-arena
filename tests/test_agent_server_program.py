# License Apache 2.0: (c) 2026 Atena-Reply

"""The agent server program: a remote agent answers each row through the Agent Server API, the server faked.

The request it sends, what it reads off the stream (the answer, the steps, each model call's tokens once), when a row
counts as unanswered, the check of the assistant's context schema before the first row, and that no header is shown.
The event shapes are the ones `langgraph-api` 0.20.7 sends.
"""

import asyncio
import json
import warnings
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import synalinks
from synalinks.src.backend import JsonDataModel

import openarena.programs.agent_server_program as module
from openarena.evaluate import _NoAnswerGuard, keras_tuner
from openarena.programs.agent_server_program import AgentServerAgent, AgentServerUnavailable, build_agent_server, same_model
from openarena.rewards import get
from synalinks.src.backend.pydantic import media

A_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
Q_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False}
ROW = {"question": "What is 17*23?"}
ENTRY = {
    "url": "http://agent.example/",
    "assistant_id": "agent",
    "headers": {"x-api-key": "sk-header-value-123"},
    "models": {"mini": "openai:gpt-5-mini"},
    "timeout_sec": 5,
}
UUID = "fe096781-5601-53d2-b2f6-0d3403f7e9ca"


def _sse(*events) -> bytes:
    blocks = [f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events]
    return ": heartbeat\n\n".join(blocks).encode()


def _ai(id, text="", usage=(10, 5), name="gpt-5-mini-2025-08-07", tool_calls=(), type="ai"):
    message = {"type": type, "id": id, "content": text, "tool_calls": list(tool_calls), "response_metadata": {"model_name": name} if name else {}}
    if usage is not None:
        message["usage_metadata"] = {"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage)}
    return message


def _human(text):
    return {"type": "human", "id": "h1", "content": text, "response_metadata": {}}


def _values(*messages, namespace="", **state):
    return ("values" + namespace, {"messages": list(messages), **state})


def _chunk(message, namespace=""):
    return ("messages" + namespace, [message, {"graph_id": "agent"}])


def _end(status="success"):
    return ("end", {"run_id": "r1", "status": status})


class _Server:
    """An Agent Server: what a run streams, and the context schema of its assistant."""

    def __init__(self, *events, context_schema=None, stream=None, status=200, body=None, search_status=200):
        self.events, self.context_schema, self.stream = events, context_schema, stream
        self.status, self.body, self.search_status = status, body, search_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request):
        self.requests.append(request)
        if request.url.path == "/assistants/search":
            return httpx.Response(self.search_status, json=[{"assistant_id": UUID}] if self.search_status == 200 else self.body)
        if request.url.path.endswith("/schemas"):
            return httpx.Response(self.status, json=self.body if self.status != 200 else {"context_schema": self.context_schema})
        if self.status != 200:
            return httpx.Response(self.status, json=self.body)
        return httpx.Response(200, stream=self.stream) if self.stream else httpx.Response(200, content=_sse(*self.events))


@pytest.fixture(autouse=True)
def _prices(monkeypatch):
    """Token prices without a price table: only `openai/gpt-5-mini` has one."""
    monkeypatch.setattr(module, "token_cost", lambda model, i, o: i * 1e-6 + o * 2e-6 if model == "openai/gpt-5-mini" and (i or o) else None)


def _serve(monkeypatch, server):
    def client(connection, timeout=None):
        return httpx.AsyncClient(headers=dict(connection.get("headers") or {}), transport=httpx.MockTransport(server))

    monkeypatch.setattr(module, "http_client", client)
    return server


def _agent(schema=A_SCHEMA, **kwargs):
    settings = {"url": "http://agent.example", "assistant_id": "agent", "model": "openai:gpt-5-mini", "model_id": "openai/gpt-5-mini", "timeout_sec": 5}
    return AgentServerAgent(schema=schema, **{**settings, **kwargs})


def _answer(agent, row=ROW):
    return asyncio.run(agent.call(JsonDataModel(json=row, schema=Q_SCHEMA)))


def _spent(agent, what):
    return getattr(agent.language_model, f"inference_cumulated_{what}", 0)


ANSWERED = (_values(_human("q"), _ai("a1", '{"answer": "391"}')), _end())


def test_a_row_is_one_stream_run_with_the_model_in_the_context(monkeypatch):
    server = _serve(monkeypatch, _Server(*ANSWERED))
    row = {"question": 'Say "hi",\nthen ciao, Zoë', "tier": "gold"}
    agent = _agent(headers={"x-api-key": "sk-header-value-123"}, model_field="llm", instructions="Answer in one word.")
    assert _answer(agent, row).get_json()["answer"] == "391"
    [request] = server.requests
    assert str(request.url) == "http://agent.example/runs/stream" and request.headers["x-api-key"] == "sk-header-value-123"
    assert json.loads(request.content) == {
        "assistant_id": "agent",
        "input": {"messages": [{"role": "user", "content": 'Answer in one word.\n\n{"question": "Say \\"hi\\",\\nthen ciao, Zoë", "tier": "gold"}'}]},
        "context": {"llm": "openai:gpt-5-mini"},
        "stream_mode": ["values", "messages-tuple"],
        "stream_subgraphs": True,
        "on_disconnect": "cancel",
    }


def test_the_answer_comes_beside_the_steps_as_chat_messages(monkeypatch):
    called = _ai("a1", tool_calls=[{"name": "calculator", "args": {"expression": "17*23"}, "id": "c1", "type": "tool_call"}])
    result = {"type": "tool", "id": "t1", "content": "391", "tool_call_id": "c1", "name": "calculator"}
    final = _ai("a2", '```json\n{"answer": "391"}\n```')
    _serve(monkeypatch, _Server(_values(_human("q")), _values(_human("q"), called, result, final), _end()))
    out = _answer(_agent()).get_json()
    assert out["answer"] == "391"
    assert out["messages"] == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "17*23"}'}}]},
        {"role": "tool", "content": "391", "tool_call_id": "c1", "name": "calculator"},
        {"role": "assistant", "content": '```json\n{"answer": "391"}\n```'},
    ]
    synalinks.ChatMessages(messages=out["messages"])  # what the rewards on the path read


def test_the_answer_is_the_structured_response_else_the_last_ai_text(monkeypatch):
    structured = _values(_human("q"), _ai("a1", "ignored"), structured_response={"answer": "4"})
    _serve(monkeypatch, _Server(structured, _end()))
    assert _answer(_agent()).get_json()["answer"] == "4"
    blocks = _ai("a1", [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": '{"answer": '}, '"4"}'])
    _serve(monkeypatch, _Server(_values(_human("q"), blocks), _end()))
    out = _answer(_agent()).get_json()
    assert out["answer"] == "4" and out["messages"][1]["content"][2] == {"type": "text", "text": '"4"}'}
    # An inputs-only dataset takes the text; a line separator inside it is no line break of the stream's.
    text = "one\u2028two, Zoë \"quoted\""
    _serve(monkeypatch, _Server(_values(_human("q"), _ai("a1", text)), _end()))
    out = _answer(_agent(schema=None)).get_json()
    assert (out["role"], out["content"], len(out["messages"])) == ("assistant", text, 2)


def test_each_model_calls_tokens_are_counted_once(monkeypatch):
    sub = "|tools:20dc17bf"
    main, subagent = _ai("a1", usage=(100, 20)), _ai("s1", usage=(30, 7))
    events = (
        _chunk(_ai("a1", usage=(100, 0), type="AIMessageChunk")),
        _values(_human("q"), main),
        _chunk(subagent, sub),
        _values(subagent, namespace=sub),
        # A call made inside a tool: only its chunks say it, and they add up.
        _chunk(_ai("t1", usage=(40, 0), name=None, type="AIMessageChunk")),
        _chunk(_ai("t1", usage=(0, 9), name="gpt-5-minigpt-5-mini", type="AIMessageChunk")),
        # A whole message emitted twice is one call.
        _chunk(_ai("t2", usage=(5, 1))),
        _chunk(_ai("t2", usage=(5, 1)), sub),
        _values(_human("q"), main, _ai("a2", '{"answer": "4"}', usage=(200, 3))),
        _end(),
    )
    _serve(monkeypatch, _Server(*events))
    agent = _agent()
    assert _answer(agent) is not None
    assert (_spent(agent, "prompt_tokens"), _spent(agent, "completion_tokens"), _spent(agent, "calls")) == (375, 40, 5)
    assert _spent(agent, "cost") == pytest.approx(375e-6 + 80e-6) and _spent(agent, "elapsed_s") > 0
    assert agent.answered_by == {"gpt-5-mini-2025-08-07", "gpt-5-mini"}


class _Cut(httpx.AsyncByteStream):
    """A connection dropped half way through a run."""

    async def __aiter__(self):
        yield _sse(_values(_human("q"), _ai("a1", '{"answer": "half"}')))
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


PARTIAL = _values(_human("q"), _ai("a1", '{"answer": "half"}'))


@pytest.mark.parametrize(
    "server, why",
    [
        ({"events": (PARTIAL, ("error", {"error": "ValueError", "message": "unknown model 'x'"}), _end("error"))}, "ValueError: unknown model 'x'"),
        ({"events": (PARTIAL, _values(_human("q"), __interrupt__=[{"value": "approve?"}]), _end())}, "interrupt"),
        ({"events": (PARTIAL,)}, "the stream ended before the run did"),
        ({"events": (PARTIAL, _end("timeout"))}, "the run ended timeout"),
        ({"events": (_values(_human("q"), __error__={"error": "RuntimeError", "message": "boom"}), _end())}, "RuntimeError: boom"),
        ({"events": (_values(_human("q")), _end())}, "no answer"),
        ({"events": (_values(_human("q"), _ai("a1", "four")), _end())}, "did not answer JSON"),
        ({"status": 422, "body": {"detail": "Invalid assistant: 'agent'"}}, "HTTP 422"),
        ({"stream": _Cut()}, "peer closed connection"),
    ],
)
def test_a_row_the_agent_did_not_answer_predicts_nothing_and_says_why(monkeypatch, server, why):
    _serve(monkeypatch, _Server(*server.pop("events", ()), **server))
    agent = _agent()
    with pytest.warns(UserWarning, match="Agent server http://agent.example"):
        assert _answer(agent) is None
    assert why in agent.last_failure


def test_a_failed_rows_tokens_are_still_counted(monkeypatch):
    _serve(monkeypatch, _Server(PARTIAL, ("error", {"error": "ValueError", "message": "boom"}), _end("error")))
    agent = _agent()
    with pytest.warns(UserWarning):
        assert _answer(agent) is None
    assert (_spent(agent, "prompt_tokens"), _spent(agent, "completion_tokens")) == (10, 5)


def test_a_run_past_its_deadline_is_left(monkeypatch):
    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(500):  # heartbeats keep a per-read timeout from ever firing; 5s, so the test ends
                yield b": heartbeat\n\n"
                await asyncio.sleep(0.01)

    _serve(monkeypatch, _Server(stream=Endless()))
    agent = _agent(timeout_sec=0.1)
    with pytest.warns(UserWarning):
        assert _answer(agent) is None
    assert agent.last_failure == "no answer within 0.1s"


def test_no_header_value_is_shown(monkeypatch):
    headers = {"Authorization": "Bearer tok-abcdef-123456"}
    said = "rejected tok-abcdef-123456 (sent Bearer tok-abcdef-123456)"
    _serve(monkeypatch, _Server(("error", {"error": "PermissionError", "message": said}), _end("error")))
    agent = _agent(headers=headers)
    with pytest.warns(UserWarning) as caught:
        _answer(agent)
    assert "tok-abcdef" not in str(caught[0].message) + agent.last_failure and "***" in agent.last_failure
    _serve(monkeypatch, _Server(status=401, body={"detail": said}))
    with pytest.raises(AgentServerUnavailable) as refused:
        asyncio.run(_agent(headers=headers).check_schema())
    assert "401" in str(refused.value) and "tok-abcdef" not in str(refused.value)


def test_a_model_other_than_the_one_asked_is_warned_about_once(monkeypatch):
    _serve(monkeypatch, _Server(_values(_human("q"), _ai("a1", '{"answer": "4"}', name="gpt-4o")), _end()))
    agent = _agent()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _answer(agent) is not None and _answer(agent) is not None
    [warning] = caught
    assert "asked for openai:gpt-5-mini" in str(warning.message) and "gpt-4o" in str(warning.message)
    assert agent.answered_by == {"gpt-4o"}


@pytest.mark.parametrize(
    "sent, reported, same",
    [
        ("openai:gpt-5.1", "gpt-5.1-2025-11-13", True),
        ("openrouter:mistralai/mistral-5-nano", "mistralai/mistral-5-nano", True),
        ("openrouter/qwen/qwen3.7-flash", "qwen/qwen3.7-flash", True),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5", True),
        ("ollama:llama3.2:3b", "llama3.2:3b", True),
        ("openai:gpt-5", "gpt-5-mini", False),
        ("openai:gpt-5.1", "gpt-5", False),
        ("anthropic:claude-opus-4", "claude-opus-4-1", False),
    ],
)
def test_model_names_are_compared_past_the_provider_and_the_date(sent, reported, same):
    assert same_model(sent, reported) is same


def test_a_cost_nothing_can_price_is_said_once(monkeypatch):
    _serve(monkeypatch, _Server(*ANSWERED))
    agent = _agent(model_id="acme/unlisted")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _answer(agent)
        _answer(agent)
    [warning] = caught
    assert "no price for acme/unlisted" in str(warning.message) and _spent(agent, "cost") == 0 and _spent(agent, "prompt_tokens") == 20


DATASET = SimpleNamespace(input_schema=Q_SCHEMA, input_data_model=None, output_schema=A_SCHEMA, output_data_model=None)


def _build(dataset=DATASET, entry=ENTRY, **kwargs):
    return asyncio.run(build_agent_server("help/desk", dataset, entry, get("exact_match"), model_id="openai/gpt-5-mini", model_name="mini", **kwargs))


def _schema(**properties):
    return {"type": "object", "properties": properties}


ALLOWED = ["openai:gpt-5-mini", "openai:gpt-5"]


@pytest.mark.parametrize(
    "context_schema",
    [
        _schema(model={"type": "string"}),
        _schema(model={"type": "string", "enum": ALLOWED}),
        _schema(model={"anyOf": [{"enum": ALLOWED}, {"type": "null"}]}),
        {**_schema(model={"$ref": "#/$defs/Allowed"}), "$defs": {"Allowed": {"enum": ALLOWED}}},
        {**_schema(model={"allOf": [{"$ref": "#/$defs/Allowed"}]}), "$defs": {"Allowed": {"enum": ALLOWED}}},
    ],
)
def test_the_program_is_built_once_the_assistant_takes_the_model(monkeypatch, context_schema):
    server = _serve(monkeypatch, _Server(context_schema=context_schema))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        program = _build()
    assert [(r.method, r.url.path) for r in server.requests] == [("POST", "/assistants/search"), ("GET", f"/assistants/{UUID}/schemas")]
    assert json.loads(server.requests[0].content) == {"graph_id": "agent", "limit": 1}
    agent = program._arena_agent_server_module
    assert program.name == agent.name == "agent_server_help_desk" and program.compiled
    assert (agent.model, agent.model_id, agent.model_field, agent.timeout_sec) == ("openai:gpt-5-mini", "openai/gpt-5-mini", "model", 5.0)
    assert agent.language_model in program._flatten_modules()  # where the token and cost metrics look


@pytest.mark.parametrize(
    "context_schema, why",
    [
        (_schema(llm={"type": "string"}), "no field `model`"),
        (_schema(model={"enum": ["openai:gpt-5"]}), "does not accept openai:gpt-5-mini"),
        ({**_schema(model={"$ref": "#/$defs/Allowed"}), "$defs": {"Allowed": {"enum": ["a", "b"]}}}, "accepts: a, b"),
    ],
)
def test_a_cell_the_assistant_cannot_answer_is_not_built(monkeypatch, context_schema, why):
    _serve(monkeypatch, _Server(context_schema=context_schema))
    with pytest.raises(AgentServerUnavailable, match=why):
        _build()


def test_a_server_that_gives_no_schema_is_warned_about_and_one_out_of_reach_fails(monkeypatch):
    for server in (_Server(context_schema=None), _Server(search_status=404, body={"detail": "Not Found"})):
        _serve(monkeypatch, server)
        with pytest.warns(UserWarning, match="no context schema"):
            _build()
    _serve(monkeypatch, _Server(search_status=503, body={"detail": "down"}))
    with pytest.raises(AgentServerUnavailable, match="HTTP 503"):
        _build()

    def unreachable(request):
        raise httpx.ConnectError("All connection attempts failed")

    _serve(monkeypatch, unreachable)
    with pytest.raises(AgentServerUnavailable, match="cannot reach"):
        _build()
    server = _serve(monkeypatch, _Server(context_schema=_schema(model={})))
    _build(entry={**ENTRY, "assistant_id": UUID})
    assert [r.url.path for r in server.requests] == [f"/assistants/{UUID}/schemas"]


@pytest.mark.parametrize("found", [b"<html>not an agent server</html>", b"{}", b'[{"id": 1}]'])
def test_a_reply_that_is_no_agent_servers_fails_the_cell_not_the_run(monkeypatch, found):
    _serve(monkeypatch, lambda request: httpx.Response(200, content=found))
    if found == b"{}":  # nothing found: a server with no schema to give
        with pytest.warns(UserWarning, match="no context schema"):
            _build()
        return
    with pytest.raises(AgentServerUnavailable, match="not an Agent Server's"):
        _build()


def test_a_graph_the_server_does_not_have_is_said_in_its_words(monkeypatch):
    said = {"detail": "Graph 'agent' not found. Expected it to be one of ['boss']."}
    _serve(monkeypatch, lambda request: httpx.Response(404, json=said))
    with pytest.warns(UserWarning, match=r"no context schema.*HTTP 404.*Graph 'agent' not found"):
        _build()


def test_the_datasets_generator_block_shapes_the_program(monkeypatch):
    _serve(monkeypatch, _Server(*ANSWERED, context_schema=_schema(model={})))
    with pytest.warns(UserWarning, match="temperature"):
        program = _build(generator={"instructions": "Be brief.", "return_inputs": True, "temperature": 0})
    agent = program._arena_agent_server_module
    assert agent.instructions == "Be brief."
    out = asyncio.run(program(JsonDataModel(json=ROW, schema=Q_SCHEMA))).get_json()
    assert out["question"] == ROW["question"] and out["answer"] == "391" and out["messages"]
    other = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
    assert _build(generator={"schema": other})._arena_agent_server_module.schema == other
    clash = {"type": "object", "properties": {"messages": {"type": "string"}}}
    with pytest.raises(ValueError, match="`messages`"):
        _build(dataset=SimpleNamespace(**{**vars(DATASET), "output_schema": clash}))


def test_the_runs_usage_is_what_the_cells_cost_and_token_metrics_read(monkeypatch):
    _serve(monkeypatch, _Server(*ANSWERED, context_schema=_schema(model={"type": "string"})))
    metrics = [synalinks.metrics.InputTokens(), synalinks.metrics.OutputTokens(), synalinks.metrics.Cost()]
    program = asyncio.run(
        build_agent_server("helpdesk", DATASET, ENTRY, get("exact_match", out_mask=["messages"]), metrics, model_id="openai/gpt-5-mini", model_name="mini")
    )
    x = np.array([JsonDataModel(json=ROW, schema=Q_SCHEMA)] * 2, dtype=object)
    y = np.array([JsonDataModel(json={"answer": "391"}, schema=A_SCHEMA)] * 2, dtype=object)
    logs = asyncio.run(program.evaluate(x=x, y=y, batch_size=2, return_dict=True, verbose=0))
    assert (logs["reward"], logs["input_tokens"], logs["output_tokens"]) == (1.0, 20, 10)
    assert logs["cost"] == pytest.approx(20e-6 + 20e-6)


def test_no_header_value_is_left_half_shown_by_a_cut(monkeypatch):
    # The interrupt's payload is cut at 200 characters: here that falls inside the token.
    interrupt = [{"value": "x" * 184 + "tok-abcdef-123456"}]
    _serve(monkeypatch, _Server(_values(_human("q"), __interrupt__=interrupt), _end()))
    agent = _agent(headers={"Authorization": "Bearer tok-abcdef-123456"})
    with pytest.warns(UserWarning, match="interrupt") as caught:
        _answer(agent)
    assert "tok-" not in agent.last_failure and "tok-" not in str(caught[0].message)


def test_a_cell_whose_rows_all_fail_is_failed_by_the_sweeps_guard(monkeypatch):
    # The program holds a ledger model the sweep's guard did not meet with an A2A agent: its rows must still count.
    server = _Server(("error", {"error": "ValueError", "message": "unknown model"}), context_schema=_schema(model={"type": "string"}))
    _serve(monkeypatch, server)
    program = _build()
    x = np.array([JsonDataModel(json=ROW, schema=Q_SCHEMA)] * 2, dtype=object)
    y = np.array([JsonDataModel(json={"answer": "391"}, schema=A_SCHEMA)] * 2, dtype=object)
    with pytest.warns(UserWarning, match="unknown model"), pytest.raises(keras_tuner.errors.FailedTrialError, match="no row got an answer"):
        asyncio.run(program.evaluate(x=x, y=y, batch_size=2, verbose=0, callbacks=[_NoAnswerGuard(program)]))


def test_closing_the_program_closes_the_client(monkeypatch):
    _serve(monkeypatch, _Server(*ANSWERED, context_schema=_schema(model={})))
    program = _build()
    agent = program._arena_agent_server_module

    async def answered_then_closed():
        await agent.call(JsonDataModel(json=ROW, schema=Q_SCHEMA))
        client = agent._http
        await program.close()  # as the tuner does when the cell ends
        return client

    client = asyncio.run(answered_then_closed())
    assert client.is_closed and agent._http is None


def test_files_in_the_steps_are_kept_as_their_kind_and_size(monkeypatch):
    data = "iVBORw0KGgo" + "A" * 30
    shots = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
        {"type": "image", "base64": data, "mime_type": "image/png"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
    ]
    result = {"type": "tool", "id": "t1", "content": shots, "tool_call_id": "c1", "name": "screenshot"}
    _serve(monkeypatch, _Server(_values(_human("q"), result, _ai("a1", '{"answer": "391"}')), _end()))
    out = _answer(_agent()).get_json()
    assert data not in json.dumps(out) and json.dumps(out).count("<image/png, 30 bytes>") == 3


def test_an_error_that_quotes_a_file_or_a_key_of_the_environment_is_cleaned(monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "env-secret-abcdef")
    said = f"bad input data:image/png;base64,{'A' * 600} for key env-secret-abcdef"
    _serve(monkeypatch, _Server(("error", {"error": "ValueError", "message": said}), _end("error")))
    agent = _agent()
    with pytest.warns(UserWarning):
        _answer(agent)
    assert "AAAAAAAA" not in agent.last_failure and "env-secret" not in agent.last_failure
    assert "<image/png, 450 bytes>" in agent.last_failure


def test_an_agent_server_call_is_traced_as_an_agent_s():
    from openarena.hooks.otel import _describe

    assert _describe(_agent(name="helpdesk"))[0] == "invoke_agent"


def _sent_for_chat(monkeypatch, messages, **agent):
    """The run's `input.messages` for a row of chat messages."""
    server = _serve(monkeypatch, _Server(*ANSWERED))
    asyncio.run(_agent(**agent).call(JsonDataModel(json={"messages": messages}, schema=synalinks.ChatMessages.get_schema())))
    return json.loads(server.requests[0].content)["input"]["messages"]


def test_a_row_of_chat_messages_is_sent_as_those_messages(monkeypatch):
    sent = _sent_for_chat(monkeypatch, [{"role": "user", "content": "What is 17*23?", "tool_calls": None}], instructions="Answer with JSON.")
    assert sent == [{"role": "system", "content": "Answer with JSON."}, {"role": "user", "content": "What is 17*23?"}]


@pytest.mark.parametrize("role", ["system", "developer"])
def test_a_chat_row_with_its_own_system_prompt_is_sent_without_the_instructions(monkeypatch, role):
    row = [{"role": role, "content": "Be brief."}, {"role": "user", "content": "What is 17*23?"}]
    assert _sent_for_chat(monkeypatch, row, instructions="Answer with JSON.") == row


def test_a_tool_call_turn_of_a_chat_row_keeps_its_empty_content(monkeypatch):
    # LangChain refuses a message dict with no `content` key, null or not.
    call = {"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2}'}}
    row = [
        {"role": "user", "content": "Add 2."},
        {"role": "assistant", "content": None, "tool_calls": [call], "tool_call_id": None},
        {"role": "tool", "content": "2", "tool_call_id": "c1"},
        {"role": "user", "content": "And now?"},
    ]
    assert _sent_for_chat(monkeypatch, row)[1] == {"role": "assistant", "content": None, "tool_calls": [call]}


def test_media_given_as_a_url_is_inlined_as_for_a_model_alone(monkeypatch):
    async def read(source):
        return b"abc", "image/jpeg"

    monkeypatch.setattr(media, "_read_source_async", read)
    parts = [
        {"type": "image_url", "image_url": {"url": "https://files.example/a.jpg"}},
        {"type": "input_audio", "input_audio": {"url": "https://files.example/a.wav", "format": "wav"}},
    ]
    row = [{"role": "user", "content": parts}]
    before = json.dumps(row)
    assert _sent_for_chat(monkeypatch, row)[0]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YWJj"}},
        {"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}},
    ]
    assert json.dumps(row) == before  # the row itself is left as it was


def test_a_row_that_only_has_a_field_named_messages_is_still_sent_as_text(monkeypatch):
    server = _serve(monkeypatch, _Server(*ANSWERED))
    _answer(_agent(), {"messages": ["one", "two"]})
    assert json.loads(server.requests[0].content)["input"]["messages"] == [{"role": "user", "content": '{"messages": ["one", "two"]}'}]


def test_a_tagged_model_name_is_the_one_asked_for():
    assert same_model("qwen:7b", "qwen:7b") and same_model("ollama:qwen:7b", "qwen:7b") and not same_model("qwen:7b", "mistral:7b")


def test_an_ai_turn_of_the_rows_own_history_is_not_taken_for_the_answer(monkeypatch):
    history = _ai("h2", '{"answer": "old"}', usage=None, name=None)
    _serve(monkeypatch, _Server(_values(_human("q"), history, _human("and now?")), _end()))
    agent = _agent()
    with pytest.warns(UserWarning, match="the run gave no answer"):
        assert _answer(agent) is None
