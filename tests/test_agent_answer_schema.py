# License Apache 2.0: (c) 2026 Atena-Reply

"""An agent's reply and the dataset's `output_schema`, for an A2A agent and one behind an Agent Server, both faked. A number
where the schema asks for text matches the text of that number; what else breaks the schema is only said."""

import asyncio
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from synalinks.src.backend import JsonDataModel
from synalinks.src.metrics import MeanMetricWrapper

from openarena.programs import build_a2a, build_agent_server
from openarena.programs.a2a_program import A2aAgent
from openarena.programs.agent_server_program import AgentServerAgent
from openarena.rewards import get

TEXT = {"type": "string"}


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties)}


TEXTS = _object(answer={"type": "array", "items": TEXT})


@pytest.fixture(params=["a2a", "agent_server", "structured_response"])
def score(request, monkeypatch):
    """`score(rows, ...)`: the mean reward of `rows`, pairs of an expected answer and the agent's reply, and what was warned."""
    a2a, structured, replies = request.param == "a2a", request.param == "structured_response", []

    async def ask(self, row, chat=False):
        reply = replies[(json.loads(row) if a2a else row)["row"]]
        self._warn_once("cost", "the agent does not report its tokens")  # as an agent server's run does
        return reply if a2a else (json.loads(reply) if structured else reply, [])

    async def takes_the_model(self):
        pass

    monkeypatch.setattr(A2aAgent, "ask", ask)
    monkeypatch.setattr(AgentServerAgent, "ask", ask)
    monkeypatch.setattr(AgentServerAgent, "check_schema", takes_the_model)

    async def run(rows, schema=_object(answer=TEXT), reward="exact_match", metrics=()):
        replies[:] = [reply for _, reply in rows]
        dataset = SimpleNamespace(input_schema=_object(row={"type": "integer"}), input_data_model=None, output_schema=schema, output_data_model=None)
        scored = lambda name: get({"name": name, "answer_fields": list(rows[0][0])})  # noqa: E731 - as the sweep scopes a reward
        reward, metrics = scored(reward), [MeanMetricWrapper(scored(name), name=name) for name in metrics]
        if a2a:
            program = await build_a2a("bot", dataset, {"url": "http://bot.example"}, reward, metrics)
        else:
            entry, block = {"url": "http://desk.example", "assistant_id": "agent"}, {"return_inputs": structured}
            program = await build_agent_server("desk", dataset, entry, reward, metrics, model_id="openai/gpt-5-mini", generator=block)
        x = np.array([JsonDataModel(json={"row": i}, schema=dataset.input_schema) for i in range(len(rows))], dtype=object)
        y = np.array([JsonDataModel(json=expected, schema=schema) for expected, _ in rows], dtype=object)
        await program.test_on_batch(x, y)
        return sum(program._per_sample_rewards) / len(rows)

    def score(*args, **kwargs):
        with warnings.catch_warnings(record=True, action="always") as caught:
            return asyncio.run(run(*args, **kwargs)), [str(w.message) for w in caught if "`output_schema`" in str(w.message)]

    return score


def test_the_same_right_answers_score_the_same_with_and_without_quotes(score):
    right = ["391", "true", "1.50", "1e3", "1234567890123456789"]
    assert score([({"answer": text}, json.dumps({"answer": text})) for text in right]) == (1.0, [])
    assert score([({"answer": text}, f'{{"answer": {text}}}') for text in right]) == (1.0, [])


def test_a_number_matches_its_text_wherever_the_schema_asks_for_text(score):
    lines, more = {"type": "array", "items": _object(id=TEXT, price={"type": "number"})}, {"type": "object", "additionalProperties": TEXT}
    union = {"anyOf": [_object(kind={"const": "a"}, id=TEXT), _object(kind={"const": "b"}, id={"type": "integer"})]}
    schema = _object(lines=lines, more=more, note={"anyOf": [TEXT, {"type": "null"}]}, size={"enum": ["1", "2"]}, one=union, two=union)
    expected = {"lines": [{"id": "7", "price": 7}], "more": {"k": "True"}, "note": "2.0", "size": "2", "one": {"kind": "a", "id": "7"}, "two": {"kind": "b", "id": 7}}
    reply = {"lines": [{"id": 7, "price": 7}], "more": {"k": True}, "note": 2, "size": 2, "one": {"kind": "a", "id": 7}, "two": {"kind": "b", "id": 7}}
    assert score([(expected, json.dumps(reply))], schema) == (1.0, [])


CALLS = {"tool_calls": [{"name": "weather", "arguments": {"zip": 10001}}, {"name": "time", "arguments": {"zone": 5}}]}
CALL = _object(name=TEXT, arguments={"type": "object", "additionalProperties": TEXT})


@pytest.mark.parametrize(
    "expected, reply, schema, kwargs, reward",
    [
        ({"answer": 391}, '{"answer": 391.0}', _object(answer=TEXT), {}, 1.0),  # the dataset's own answer is a number, whatever its schema says
        (CALLS, json.dumps({"tool_calls": CALLS["tool_calls"][::-1]}), _object(tool_calls={"type": "array", "items": CALL}), {"reward": "tool_calls_accuracy"}, 1.0),
        ({"answer": "1.5", "label": "1.50"}, '{"answer": 1.50, "label": "x"}', _object(answer=TEXT, label=TEXT), {"reward": "answer_accuracy"}, 0.5),
        ({"answer": "a"}, '{"answer": "a", "why": 3}', _object(answer=TEXT), {}, 1.0),
        ({"answer": "a"}, '{"answer": "a"}', _object(answer={"$ref": "http://127.0.0.1:9/schema.json"}), {}, 1.0),
        ({"answer": "1.50"}, '{"answer": 1.5}', _object(answer=TEXT), {"metrics": ["answer_accuracy"]}, 1.0),
        # The list holds two texts of one number: the one that Python writes is the one that scored.
        ({"answer": ["1.10", "1.1"]}, '{"answer": ["1.10", 1.1]}', TEXTS, {"reward": "retrieval_recall"}, 1.0),
        ({"answer": ["1.10", "1.1"]}, '{"answer": ["1.10", 1.1]}', TEXTS, {"reward": "answer_accuracy"}, 1.0),
        ({"answer": ["1.50", "2.00", "x"]}, '{"answer": [1.50, 2.00, "x"]}', TEXTS, {}, 1.0),
        # Another number, or a text that is not the expected one, is as wrong as it was.
        ({"answer": "007"}, '{"answer": 7}', _object(answer=TEXT), {}, 0.0),
        ({"answer": ["+7", "1_000"]}, '{"answer": [7, 1000]}', TEXTS, {"reward": "retrieval_recall"}, 0.0),
        ({"answer": "3.1"}, '{"answer": "3.10"}', _object(answer=TEXT), {"reward": "answer_accuracy"}, 0.0),
        ({"answer": "391"}, '{"answer": 392}', _object(answer=TEXT), {}, 0.0),
        ({"answer": "0.123456789012345678"}, '{"answer": 0.123456789012345679}', _object(answer=TEXT), {}, 0.0),
    ],
)
def test_no_reply_loses_a_point_and_no_wrong_one_gains_it(score, expected, reply, schema, kwargs, reward):
    assert score([(expected, reply)], schema, **kwargs) == (reward, [])


@pytest.mark.parametrize("expected, reply, reward", [(["x 2", "2.0"], "[2]", 0.25), (["1.50", "1.500"], "[1.5]", 0.0)])
def test_a_number_that_may_stand_for_two_texts_is_left_as_it_is_and_said(score, expected, reply, reward):
    scored, said = score([({"answer": expected}, f'{{"answer": {reply}}}')], TEXTS, "answer_accuracy")
    assert scored == reward and len(said) == 1 and "`answer` is a number, where" in said[0]


def test_a_reply_that_breaks_the_schema_keeps_its_score_and_is_said_once_for_each_field(score):
    schema = _object(answer=TEXT, cost=TEXT)  # a name that an agent server has a warning of its own for
    rows = [({"answer": "a"}, reply) for reply in ('{"answer": "a", "cost": ["x"]}', '{"answer": "a", "cost": ["y"]}', '{"cost": "x"}', '{"cost": "y"}')]
    reward, said = score(rows, schema)
    assert reward == 0.5 and len(said) == 2
    assert "`cost` is a list, where the dataset's `output_schema` asks for `type: \"string\"`" in said[0]
    assert "`answer` is missing (found: cost), where" in said[1]


def test_a_field_that_yaml_reads_as_true_costs_no_reply_its_score(score):
    reward, said = score([({"answer": "a"}, '{"answer": "a", "on": "x"}')], {**_object(answer=TEXT), "required": ["answer", True]})
    assert reward == 1.0 and len(said) == 1 and "`True` is missing (found: answer, on)" in said[0]
