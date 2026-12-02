# License Apache 2.0: (c) 2026 Atena-Reply

"""A call that used tokens but came back at $0 or with no cost costs its tokens at litellm's list price (ABC-264)."""

import asyncio
import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import synalinks
from synalinks.src.modules.language_models.language_model import current_call_usage
from synalinks.src.testing.test_utils import AnswerWithRationale

import openarena.evaluate  # noqa: F401 (installs the engine's pricing, as a run does)
from openarena.list_price import list_priced, priced

MODEL = "openai/gpt-4o-mini"
USAGE = {"prompt_tokens": 138, "completion_tokens": 790, "total_tokens": 928}
LISTED = sum(
    litellm.cost_per_token(model=MODEL, prompt_tokens=138, completion_tokens=790)
)
QUESTION = synalinks.ChatMessages(
    messages=[synalinks.ChatMessage(role="user", content="?")]
)


def _reply(content, cost):
    response = litellm.ModelResponse(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "length",
            }
        ],
        usage=USAGE,
    )
    response._hidden_params = {} if cost is None else {"response_cost": cost}
    return response


def _transport(monkeypatch, response):
    async def acompletion(**kwargs):
        return response

    monkeypatch.setattr(litellm, "acompletion", priced(acompletion))


def test_the_engine_installs_its_pricing_once():
    assert litellm.acompletion.list_priced
    assert priced(litellm.acompletion) is litellm.acompletion


def test_a_truncated_reply_priced_at_zero_costs_its_tokens(monkeypatch):
    assert LISTED > 0
    _transport(monkeypatch, _reply('{"rationale": "r', 0.0))
    model = synalinks.LanguageModel(model=MODEL, retry=1)

    assert asyncio.run(model(QUESTION, schema=AnswerWithRationale.get_schema())) is None
    assert model.cumulated_cost == LISTED


def test_a_reply_with_no_cost_is_priced_in_its_trace_too(monkeypatch):
    _transport(monkeypatch, _reply("Hello", None))
    model = synalinks.LanguageModel(model=MODEL, retry=1)

    async def call():
        await model(QUESTION)
        return current_call_usage()

    assert asyncio.run(call())["cost"] == LISTED
    assert model.cumulated_cost == LISTED


def test_a_reported_cost_is_kept():
    assert (
        list_priced(_reply("Hello", 0.5), MODEL)._hidden_params["response_cost"] == 0.5
    )


def test_a_model_listed_as_free_stays_at_zero(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/arena-free-test",
        {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    assert (
        list_priced(_reply("Hello", 0.0), "openai/arena-free-test")._hidden_params[
            "response_cost"
        ]
        == 0.0
    )


def test_a_model_litellm_cannot_price_keeps_what_it_reported():
    assert (
        list_priced(
            _reply("Hello", 0.0), "openrouter/arena/unknown-test"
        )._hidden_params["response_cost"]
        == 0.0
    )


def test_a_stream_is_left_to_the_framework():
    reply = _reply("Hel", None)

    async def acompletion(**kwargs):
        return reply

    assert (
        asyncio.run(priced(acompletion)(model=MODEL, stream=True))._hidden_params == {}
    )


def test_a_stream_is_priced_once_by_the_framework(monkeypatch):
    class Stream:
        def __init__(self, chunks):
            self._chunks = iter(chunks)
            self._hidden_params = {}

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._chunks)

    _transport(
        monkeypatch,
        Stream(
            [
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [], "usage": USAGE},
            ]
        ),
    )
    model = synalinks.LanguageModel(model=MODEL)

    async def call():
        response = await model(QUESTION, streaming=True)
        await response.aconsume()

    asyncio.run(call())
    assert model.cumulated_cost == LISTED
