# License Apache 2.0: (c) 2026 Atena-Reply

"""A model call that used tokens but came back at $0 or with no cost, priced at litellm's list price (ABC-264).

litellm passes on the cost a provider reports, and OpenRouter reports $0 for some replies (truncated ones that then
fail to parse) although they used tokens. synalinks counts the cost it gets: pricing such a call is the application's
policy, by the framework owner's call. So the engine wraps `litellm.acompletion`, which synalinks calls once per
attempt, retries and parse failures included, and sets the cost before synalinks reads it: the cell's `cost`, the
call's trace and the run's spend all count it. A model litellm lists as free keeps its $0. A stream is left as it
comes: synalinks prices a stream that reports no cost itself, once it completes, and pricing it here too would count
it twice.

Installed on import; `evaluate` imports it, so a process prices this way from its first run on (a platform's
calls before that, a model check, keep litellm's cost).

The same wrap writes each call down while `CALLS_LOG` names a file, in the shape of `openarena.recorder`: a line before it
goes, another with what it used once it is answered. A Harbor trial names its own folder's while it runs, so an agent that
calls the model in the arena's process (Terminus 2) leaves what every call spent, those it does not count and those of a
trial the backend is killed under included (ABC-258). `openarena.harbor_recorder.with_calls` reads it.
A request that litellm or the OpenAI SDK sends again by itself is written too (`noted`): the provider may bill both.

shortcut: list price on prompt and completion tokens only (no cache discount), as synalinks prices a stream; pass
the usage to `litellm.completion_cost` if cached prompts matter here.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import itertools
import json
from pathlib import Path

import httpx
import litellm

from openarena.recorder import read_usage

# Where each call is written, two JSON lines a call; each asyncio task sees its own trial's.
CALLS_LOG: contextvars.ContextVar[Path | None] = contextvars.ContextVar("openarena_calls_log", default=None)
_IDS = itertools.count()
# The call being made: the `model` asked, and the last `answer` its provider gave (`httpx.Response`).
_CALL: contextvars.ContextVar[dict | None] = contextvars.ContextVar("openarena_call", default=None)


def list_priced(response, model: str | None):
    """`response` with its tokens at litellm's list price when it carries a cost of 0 or none, else as it came."""
    hidden = getattr(response, "_hidden_params", None)
    usage = response.get("usage") if hasattr(response, "get") else None
    if not isinstance(hidden, dict) or hidden.get("response_cost") or not usage:
        return response
    try:
        listed = sum(
            litellm.cost_per_token(
                model=model,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            )
        )
    except Exception:  # noqa: BLE001 (a model litellm has no price for keeps what it reported)
        return response
    if listed > 0:
        hidden["response_cost"] = listed
    return response


def _write(line: dict) -> None:
    """Append `line` to `CALLS_LOG`, when it names a file. One that cannot be written costs the figures, never the call."""
    if (path := CALLS_LOG.get()) is not None:
        with contextlib.suppress(OSError), path.open("a") as f:
            f.write(json.dumps(line) + "\n")


def _answered(response) -> dict:
    """What `response`, litellm's or the provider's own, used, as `openarena.recorder` writes it: `cost` is the provider's
    charge; without one, or at $0, `list` is the price `list_priced` left on it. Empty when it says no tokens."""
    try:
        body = response.content if isinstance(response, httpx.Response) else response.model_dump_json(warnings=False).encode()
        usage = read_usage(body)[1]
    except Exception:  # noqa: BLE001 - reading a reply never costs the agent its reply
        return {}
    if not (usage.get("input") or usage.get("output")):
        return {}
    if not usage.get("cost"):
        usage.pop("cost", None)
        usage["list"] = (getattr(response, "_hidden_params", None) or {}).get("response_cost")
    return usage


def noted(send):
    """`httpx.AsyncClient.send`, by which litellm and the OpenAI SDK send a model call, and send it again by themselves when
    the connection drops, time runs out or the server fails. A request that ends so may be billed: it is written as a call
    with no second line, whatever comes of the next one."""

    @functools.wraps(send)
    async def noted_send(*args, **kwargs):
        if (made := _CALL.get()) is None:
            return await send(*args, **kwargs)
        made["answer"] = None
        try:
            made["answer"] = await send(*args, **kwargs)
            return made["answer"]
        finally:
            if made["answer"] is None or made["answer"].status_code == 408 or made["answer"].status_code >= 500:
                _write({"id": str(next(_IDS)), "model": made["model"]})

    return noted_send


def priced(acompletion):
    """`acompletion` whose replies `list_priced` prices, and whose calls are written to `CALLS_LOG`; a stream is left to
    synalinks.

    shortcut: a stream's usage is not written down, so its trial is `partial`; no Harbor agent that runs in the arena's
    process streams today.
    """
    if getattr(acompletion, "list_priced", False):
        return acompletion

    @functools.wraps(acompletion)
    async def call(*args, **kwargs):
        call_id, made = str(next(_IDS)), {"model": kwargs.get("model"), "answer": None}
        _write({"id": call_id, "model": made["model"]})  # before it goes: with no second line it may still be billed
        making = _CALL.set(made)
        try:
            response = await acompletion(*args, **kwargs)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if usage := _answered(made["answer"]):  # an error that says what it used
                _write({"id": call_id, "status": 200, **usage})
            elif isinstance(status, int) and 400 <= status < 500 and not isinstance(e, litellm.Timeout):
                _write({"id": call_id, "status": status})  # the provider's refusal, which bills nothing
            raise
        finally:
            _CALL.reset(making)
        if kwargs.get("stream"):
            return response
        list_priced(response, kwargs.get("model"))
        if CALLS_LOG.get() is not None:
            _write({"id": call_id, "status": 200, **_answered(response)})
        return response

    call.list_priced = True
    return call


litellm.acompletion = priced(litellm.acompletion)
httpx.AsyncClient.send = noted(httpx.AsyncClient.send)
