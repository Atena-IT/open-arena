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

The same wrap writes each reply's tokens and cost down as it returns, while `CALLS_LOG` names a file: a Harbor trial
names its own folder's while it runs, so an agent that calls the model in the arena's process (Terminus 2) leaves what
each call spent behind it, even when the backend is killed under it (ABC-258).

shortcut: list price on prompt and completion tokens only (no cache discount), as synalinks prices a stream; pass
the usage to `litellm.completion_cost` if cached prompts matter here.
"""

from __future__ import annotations

import contextvars
import functools
import json
from pathlib import Path

import litellm

# Where each reply's usage is appended, one JSON line a call; each asyncio task sees its own trial's.
CALLS_LOG: contextvars.ContextVar[Path | None] = contextvars.ContextVar("openarena_calls_log", default=None)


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


def log_call(response) -> None:
    """Append `response`'s tokens and cost to `CALLS_LOG`, when it names a file."""
    if (path := CALLS_LOG.get()) is None:
        return
    usage = (response.get("usage") if hasattr(response, "get") else None) or {}
    hidden = getattr(response, "_hidden_params", None) or {}
    line = {
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or 0,
        "cost_usd": hidden.get("response_cost"),
    }
    try:
        with path.open("a") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:  # a lost line costs that call's spend on a killed trial, never the call
        pass


def priced(acompletion):
    """`acompletion` whose replies `list_priced` prices and `log_call` writes down; a stream's are left to synalinks.

    shortcut: a stream is not written down; no Harbor agent that runs in the arena's process streams today.
    """
    if getattr(acompletion, "list_priced", False):
        return acompletion

    @functools.wraps(acompletion)
    async def call(*args, **kwargs):
        response = await acompletion(*args, **kwargs)
        if kwargs.get("stream"):
            return response
        log_call(list_priced(response, kwargs.get("model")))
        return response

    call.list_priced = True
    return call


litellm.acompletion = priced(litellm.acompletion)
