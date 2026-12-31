# License Apache 2.0: (c) 2026 Atena-Reply

"""Agent server program: each row is answered by a remote agent behind the LangSmith Agent Server API.

The agent stays as it is and the sweep's axis names models. Each row is one stateless streamed run
(`POST /runs/stream`) with the model in `context`, which the agent has to read. A row is sent as JSON in one user
message; a row of chat messages, as those messages, the way a model alone gets them. The answer is the run's
`structured_response`, else the text of its last AI message after the last human one, read as JSON when the dataset has
an output schema, and the run's messages are kept beside it, as an `agent:` dataset keeps them. A row it does not answer (an HTTP or run error,
an interrupt, a stream that ends before the run does, the timeout, a reply past `MAX_EVENT` or `MAX_REPLY`), or that only
other models than the one asked for answered, is warned about and predicts nothing. The schema is used as for an A2A agent.

Tokens are counted per model call, by message id: the usage a `values` event holds, else the sum of the call's
`messages` chunks, which are all that a call made inside a tool leaves. They are priced at the model entry's price. A run
that does not say all its tokens, or a model with no price, has an unknown cost, and its cell none.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os.path
import re
import time
import uuid
import warnings
from typing import Any

import httpx
import synalinks
from synalinks.src.backend import JsonDataModel, SymbolicDataModel, concatenate_schema, is_strictly_chat_messages
from synalinks.src.backend.pydantic.media import resolve_content_media
from synalinks.src.modules.module import Module

from openarena import masking
from openarena.harbor_agents import _count
from openarena.redaction import clean_error
from openarena.traced_media import without_files
from openarena.programs.a2a_program import CHAT_MESSAGE_SCHEMA, A2aAgent, http_client, say_misfits, spell_numbers
from openarena.programs.harbor_program import _add, _costed
from openarena.programs.utils import answer_layout, safe_name

# LangChain's message types, as the framework's chat roles.
_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool", "function": "function"}
# The version at the end of a model name: `-2025-11-13`, `-20251001`, `-1106`, `@20251001`, `-001`. Its latest one, which
# names none: `-latest`, `:latest`, `-0`.
_VERSION = re.compile(r"[-@](\d{8}|\d{4}(?:-\d{2}-\d{2})?|00\d)$|[-@:]latest$|-0$")
# How much of a server's reply is read, in bytes, and how long the first check waits: far past what an agent sends, so
# that a reply with no end is left. A row's own time is the entry's `timeout_sec`.
MAX_EVENT = 64_000_000  # one event holds the run's whole state, its images too: twice what Anthropic takes in a request
MAX_REPLY = 10_000_000_000  # one run: its state again after each step. One that grows to `MAX_EVENT` by 1 MB a step sends 4 GB
MAX_CALLS = 10_000  # the model calls of one run, each remembered to its end
MAX_BODY = 10_000_000  # a reply that is no stream: an assistant's schemas, an error
CHECK_SEC = 60
MAX_MASKED = 20_000  # characters read of an error's text: masking megabytes takes seconds and gigabytes
MAX_SAID = 2000  # and shown of it
# Asked of every reply: a compressed one has no size that can be told before it is unpacked.
_PLAIN = {"accept-encoding": "identity"}
# HTTP errors a proxy may answer with after the run has begun: what it spent is not known.
_CUT_BY_PROXY = (408, 502, 504, 524)


class AgentServerUnavailable(RuntimeError):
    """The cell cannot run: the server is out of reach or refuses the key, or the assistant cannot take the model."""


def same_model(sent: str, reported: str) -> bool:
    """Whether the model a reply names is the one asked for, past the provider's prefix and a version or a tag only one of
    the two has. Two versions are two models."""

    def split(name: str) -> tuple[str, str]:
        """The name without its provider, and its version's digits, if it has one."""
        name = name.strip().lower().rsplit("/", 1)[-1]
        found = _VERSION.search(name)
        return (name[: found.start()], re.sub(r"\D", "", found[1] or "")) if found else (name, "")

    # The name sent may start with a provider (`openai:`) or end with a tag (`qwen:7b`), which read alike.
    names = (sent, re.sub(r"^[a-z_]+:", "", sent))
    asked = [split(n) for name in names for n in (name, re.sub(r":[^:/]+$", "", name))]
    model, version = split(reported)
    return any(model == m and (version == v or not (version and v)) for m, v in asked)


def _once(name: str) -> str:
    """A name its streamed chunks joined to itself (`gpt-5gpt-5`), written once."""
    return name[: (name + name).find(name, min(3, len(name)))]  # where the name meets itself again: its end, for most


def _allowed(field: dict, defs: dict) -> set | None:
    """The values a JSON Schema field lists (`enum`, `const`, through `$ref` and a nullable union); None for any value."""
    if ref := field.get("$ref"):
        return _allowed(defs.get(ref.rsplit("/", 1)[-1], {}), defs)
    if "enum" in field or "const" in field:
        return set(field.get("enum") or [field["const"]])
    branches = [b for key in ("anyOf", "oneOf", "allOf") for b in field.get(key, []) if b.get("type") != "null"]
    found = [_allowed(b, defs) for b in branches]
    return set().union(*found) if found and None not in found else None


def _text(content) -> str:
    """A message's text: its string, or its text blocks."""
    blocks = [content] if isinstance(content, str) else content or []
    return "".join(b if isinstance(b, str) else b.get("text", "") if b.get("type") == "text" else "" for b in blocks).strip()


def _chat(message: dict) -> dict:
    """A LangChain message as the framework's `ChatMessage`, what an `agent:` dataset's trajectory holds."""
    role = _ROLES.get(message.get("type"), "assistant")
    content = message.get("content")
    if isinstance(content, list):
        content = [{"type": "text", "text": b} if isinstance(b, str) else b for b in content]
    out = {"role": role, "content": content}
    if calls := message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": call.get("id") or "",
                "type": "function",
                "function": {"name": call.get("name") or "", "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False)},
            }
            for call in calls
        ]
    if role == "tool":
        out["tool_call_id"], out["name"] = message.get("tool_call_id"), message.get("name")
    return out


def _messages_in(node):
    """Every message a state holds, wherever it keeps them, that says what a model call spent or which model it was."""
    if isinstance(node, dict):
        if node.get("type") != "tool" and (node.get("usage_metadata") or "response_metadata" in node):
            yield node
        node = node.values()
    if not isinstance(node, str) and hasattr(node, "__iter__"):
        for value in node:
            yield from _messages_in(value)


async def _chunks(response: httpx.Response, limit: int):
    """A reply's bytes as they come; raises past `limit`."""
    packed = response.headers.get("content-encoding") or "identity"
    if packed.lower() != "identity":
        raise ValueError(f"the reply is compressed ({packed[:50]}), which was not asked for")
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > limit:
            raise ValueError(f"the reply (HTTP {response.status_code}) is over {limit / 1e6:g} MB")
        yield chunk


async def _body(response: httpx.Response) -> bytes:
    """A whole reply that is no stream of events."""
    return b"".join([chunk async for chunk in _chunks(response, MAX_BODY)])


async def _events(response: httpx.Response):
    """The stream's `(event, data)` pairs.

    Lines end at newlines only: `httpx`'s `aiter_lines` also splits at U+2028, which a JSON string may hold.
    """
    buffer, event, data, size = bytearray(), "", [], 0  # `size`: the event's bytes in the lines already read
    async for chunk in _chunks(response, MAX_REPLY):
        buffer += chunk
        lines = []
        if b"\n" in chunk:
            *lines, buffer = buffer.split(b"\n")
        for line in lines:
            size += len(line) + 1
            line = line.rstrip(b"\r")
            if not line:
                if event:
                    yield event, json.loads(b"\n".join(data) or b"null")
                event, data, size = "", [], 0
            elif line.startswith(b"event:"):
                event = line[6:].strip().decode()
            elif line.startswith(b"data:"):
                data.append(bytes(line[5:]))
        if size + len(buffer) > MAX_EVENT:
            raise ValueError(f"one event of the stream is over {MAX_EVENT / 1e6:g} MB")


def answer_schema(dataset, generator: dict) -> dict | None:
    """The JSON schema of the answer: the `generator:` block's `schema`, else the dataset's output; None for free text."""
    schema = generator.get("schema") or dataset.output_schema
    # `ChatMessage` is what the framework gives a dataset that declares no output shape: free text.
    if schema is None and dataset.output_data_model not in (None, synalinks.ChatMessage):
        schema = dataset.output_data_model.get_schema()
    return schema


class _Run:
    """What one streamed run said: the root graph's last state, each model call's tokens and name, how it ended."""

    def __init__(self):
        self.state: dict = {}
        self.error: dict | None = None
        self.interrupt = None
        self.refused = False  # the server ran nothing: out of reach, or an HTTP error
        self.ended, self.status = False, None
        # By the hash of the call's id, which may be of any length. A side of its tokens (input, output) is None when not said.
        self.snapshots: dict[int, tuple] = {}  # a call's tokens as a state holds them
        self.chunks: dict[int, tuple] = {}  # and as its streamed chunks add up
        self.names: dict[int, str] = {}
        self.calls: set[int] = set()

    def read(self, event: str, data) -> None:
        kind, _, namespace = event.partition("|")
        if kind == "values" and isinstance(data, dict):
            if not namespace:  # a sub-agent's state is namespaced: the answer is the root graph's
                self.state = data
            self.interrupt = self.interrupt or data.get("__interrupt__")
            for message in _messages_in(data):
                self._count(message, self.snapshots)
        elif kind == "messages":
            if data[0].get("type") != "tool":
                self._count(data[0], self.chunks)
        elif kind == "error":
            self.error = data
        elif kind == "end":
            self.ended, self.status = True, (data or {}).get("status")

    def _count(self, message: dict, tokens: dict[int, tuple]) -> None:
        meta = message.get("response_metadata") or {}
        name = meta.get("model_name") or meta.get("model")
        usage = message.get("usage_metadata")
        if not (name or usage):
            return
        key = hash(message.get("id") or json.dumps(message, sort_keys=True))
        self.calls.add(key)
        if len(self.calls) > MAX_CALLS:
            raise ValueError(f"the run made over {MAX_CALLS} model calls")
        if name:
            self.names[key] = _once(name)[:200]
        if usage:
            spent = (_count(usage.get("input_tokens")), _count(usage.get("output_tokens")))
            if message.get("type") == "AIMessageChunk" and tokens is self.chunks:  # a part, not the whole message
                before = tokens.get(key, (None, None))
                spent = tuple(b if a is None else a + (b or 0) for a, b in zip(before, spent))
            tokens[key] = spent

    def tokens(self) -> tuple[int, int]:
        merged = {**self.chunks, **self.snapshots}.values()
        return sum(t[0] or 0 for t in merged), sum(t[1] or 0 for t in merged)

    def untold(self) -> str | None:
        """Why the run may have spent more than its `tokens`; None when it said them all."""
        if not (self.ended or self.error) or self.status == "timeout":
            return "a run was cut before its end"
        # Counted, not matched by id: a call's name and its usage may come in chunks with ids of their own.
        told = sum(None not in spent and any(spent) for spent in {**self.chunks, **self.snapshots}.values())
        return "the agent does not report the tokens of every model call" if told < max(1, len(self.names)) else None

    def answer(self, mask) -> tuple[Any, list[dict]]:
        """The `structured_response`, else the last AI message's text, and the messages; raises for a run with no answer."""
        if failed := self.error or self.state.get("__error__"):
            raise ValueError(f"{failed.get('error')}: {failed.get('message')}")
        if self.interrupt:
            # Masked before the cut: a header value at it is not left half shown.
            raise ValueError(f"the agent stopped to ask a human (interrupt): {mask(json.dumps(self.interrupt))[:200]}")
        if not self.ended:
            raise ValueError("the stream ended before the run did")
        if self.status not in (None, "success"):
            raise ValueError(f"the run ended {self.status}")
        messages = self.state.get("messages") or []
        answer = self.state.get("structured_response")
        if answer is None:
            last = {}
            for message in reversed(messages):
                if message.get("type") == "human":  # an AI turn before it is the row's own history
                    break
                if message.get("type") == "ai":
                    last = message
                    break
            answer = _text(last.get("content"))
            if not answer:
                raise ValueError("the run gave no answer: no `structured_response` and no text in its last AI message")
        return answer, without_files([_chat(m) for m in messages])  # a file a tool returned is not kept whole


class AgentServerAgent(Module):
    """Answer each row with one run of an agent behind an Agent Server.

    Args:
        url (str): The server's base URL.
        assistant_id (str): The graph's name, or an assistant's id.
        model (str): The model's name as the agent takes it.
        model_id (str): The model entry's `model`: what the tokens are priced at.
        headers (dict): HTTP headers sent on every request.
        model_field (str): The field of `context` that takes the model.
        timeout_sec (float): How long one row may take.
        schema (dict | None): JSON schema of the answer; None takes free text as a chat message.
        instructions (str | None): Sent before the row, in the same user message.
    """

    # The same reading of a text answer as an A2A agent's: free text, else JSON, a fenced block unwrapped.
    _shape = A2aAgent._shape

    def __init__(
        self,
        url,
        assistant_id,
        model,
        model_id,
        headers=None,
        model_field="model",
        timeout_sec=300,
        schema=None,
        instructions=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.url = url.rstrip("/")
        self.assistant_id = assistant_id
        self.model = model
        self.model_id = model_id
        self.headers = dict(headers or {})
        self.model_field = model_field
        self.timeout_sec = float(timeout_sec)
        self.instructions = instructions
        self.free_text = schema is None
        self.schema = schema or CHAT_MESSAGE_SCHEMA
        if "messages" in self.schema.get("properties", {}):
            raise ValueError("agent server: the output schema has a `messages` field, which holds the agent's steps: rename it")
        self.output_schema = concatenate_schema(self.schema, synalinks.ChatMessages.get_schema())
        # Never called: each run's tokens and cost are added to its counters, which the cell's metrics sum.
        self.language_model = synalinks.LanguageModel(model=model_id)
        self._http = None
        # The models the replies named, for the whole cell.
        self.answered_by: set[str] = set()
        # What the last row the agent did not answer said: the sweep says it when no row got an answer.
        self.last_failure: str | None = None
        self._said: set[str] = set()
        self._refusal = ""  # what the server answered when it had no schema to give
        self.built = True

    @property
    def connection(self) -> dict[str, Any]:
        return {"url": self.url, "headers": self.headers, "timeout_sec": self.timeout_sec}

    async def compute_output_spec(self, inputs, training=False):
        return SymbolicDataModel(schema=self.output_schema, name=self.name)

    def _mask(self, text: str) -> str:
        """`text` without this entry's header values, with or without a scheme (`Bearer x`), and without what no error
        may show (`redaction.clean_error`: the environment's secrets, an inlined file)."""
        sent = [part for v in self.headers.values() for part in (str(v), *str(v).split()) if len(part) >= 8]
        return clean_error(masking.mask(text, sorted(set(sent), key=len, reverse=True)))

    def _shown(self, text: str) -> str:
        """The start of a server's text, masked. A secret the cut splits is not found by the mask: the text is cut at two
        lengths, one of them past it, and only what both masked alike is shown.

        shortcut: a secret longer than half of `MAX_MASKED` can be split by both; raise it if one ever is.
        """
        shown = self._mask(text[:MAX_MASKED])
        if len(text) > MAX_MASKED:
            shown = os.path.commonprefix([shown, self._mask(text[: MAX_MASKED // 2])])
        return shown[:MAX_SAID]

    def _warn(self, text: str) -> None:
        warnings.warn(self._mask(f"Agent server {self.url}: {text}"))

    def _warn_once(self, about: str, text: str) -> None:
        if about not in self._said:
            self._said.add(about)
            self._warn(text)

    async def check_schema(self) -> None:
        """Before the first row: the assistant's context has to take the model. Raises `AgentServerUnavailable` when it cannot."""
        allowed, limit = None, min(self.timeout_sec, CHECK_SEC)
        try:
            async with asyncio.timeout(limit), http_client(self.connection) as http:
                schema = await self._context_schema(http)
            fields = (schema or {}).get("properties")
            if fields and self.model_field in fields:
                allowed = _allowed(fields[self.model_field], schema.get("$defs") or {})
        except TimeoutError:
            raise AgentServerUnavailable(self._mask(f"Agent server {self.url}: no answer within {limit:g}s to the first check")) from None
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            why = self._mask(f"Agent server {self.url}: cannot reach it: {str(e) or type(e).__name__}")
            raise AgentServerUnavailable(why) from None
        except (ValueError, LookupError, TypeError, AttributeError, RecursionError) as e:  # a `url` that is something else's
            why = f"the reply is not an Agent Server's, check the entry's `url` ({type(e).__name__}: {e})"
            raise AgentServerUnavailable(self._mask(f"Agent server {self.url}: {why}")[:600]) from None
        if not fields:
            why = f"no context schema for assistant {self.assistant_id!r}, so whether it takes a model is not checked"
            self._warn(why + self._refusal)
            return
        where = self._mask(f"Agent server {self.url}: the assistant {self.assistant_id!r}")
        if self.model_field not in fields:
            raise AgentServerUnavailable(
                f"{where} has no field `{self.model_field}` in its context (it has: {', '.join(sorted(fields))[:MAX_SAID]}). "
                "Set the entry's `model_field` to the one that takes the model."
            )
        if allowed is not None and self.model not in allowed:
            raise AgentServerUnavailable(
                f"{where} does not accept {self.model}; it accepts: {', '.join(sorted(map(str, allowed)))[:MAX_SAID]}. "
                "Map the model to the agent's name for it under the entry's `models`."
            )

    async def _context_schema(self, http) -> dict | None:
        assistant = self.assistant_id
        try:
            uuid.UUID(assistant)
        except ValueError:  # a graph's name: the schemas are asked for by assistant id
            found = await self._reply(http, "POST", "/assistants/search", json={"graph_id": assistant, "limit": 1})
            if not found:
                return None
            assistant = found[0]["assistant_id"]
        return (await self._reply(http, "GET", f"/assistants/{assistant}/schemas") or {}).get("context_schema")

    async def _reply(self, http, method: str, path: str, **sent):
        """The JSON of a reply; None from a server without that endpoint, or without that assistant."""
        async with http.stream(method, self.url + path, headers=_PLAIN, **sent) as response:
            body = await _body(response)
        text = self._shown(body.decode(errors="replace")) if response.is_error else ""  # masked before a cut: a key at it is not left half shown
        if response.status_code in (404, 405, 422):
            self._refusal = f" (HTTP {response.status_code}: {text[:200]})"
            return None
        if response.is_error:
            raise AgentServerUnavailable(self._mask(f"Agent server {self.url}: HTTP {response.status_code}: {text[:500]}"))
        return json.loads(body)

    async def _sent(self, row: dict, chat: bool) -> list[dict]:
        """What the agent is sent for `row`: the row as JSON in one user message, or with `chat` its own messages, as a
        model alone gets them: the instructions first unless the row has its own system prompt, media inlined."""
        if not chat:
            text = json.dumps(row, ensure_ascii=False)
            return [{"role": "user", "content": f"{self.instructions}\n\n{text}" if self.instructions else text}]
        # LangChain wants a `content` key, null or not; the other unset fields are left out.
        messages = [{"content": None, **{k: v for k, v in m.items() if v is not None}} for m in row["messages"]]
        if self.instructions and not any(m.get("role") in ("system", "developer") for m in messages):
            messages.insert(0, {"role": "system", "content": self.instructions})
        # A URL is downloaded here and inlined, on a copy: the framework writes into the parts it reads.
        return await resolve_content_media(copy.deepcopy(messages))

    async def ask(self, row: dict, chat: bool = False) -> tuple[Any, list[dict]]:
        """One run over `row` (`chat`: a row of chat messages): the agent's answer and the run's messages.

        Raises for a row it did not answer, or that another model did. What the run spent is counted either way.
        """
        body = {
            "assistant_id": self.assistant_id,
            "input": {"messages": await self._sent(row, chat)},
            "context": {self.model_field: self.model},
            "stream_mode": ["values", "messages-tuple"],
            "stream_subgraphs": True,
            "on_disconnect": "cancel",
        }
        if self._http is None:  # opened on the sweep's own loop, kept until the program closes
            self._http = http_client(self.connection)
        run, started = _Run(), time.monotonic()
        try:
            # A deadline of its own: the server's heartbeats keep a per-read timeout from ever firing.
            async with asyncio.timeout(self.timeout_sec):
                async with self._http.stream("POST", f"{self.url}/runs/stream", json=body, headers=_PLAIN) as response:
                    if response.is_error:
                        run.refused = response.status_code not in _CUT_BY_PROXY
                        said = (await _body(response)).decode(errors="replace")
                        raise ValueError(f"HTTP {response.status_code}: {self._shown(said)[:500]}")
                    async for event, data in _events(response):
                        run.read(event, data)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            run.refused = True
            raise
        finally:
            self._book(run, time.monotonic() - started)
        answer = run.answer(self._shown)
        self._check_model(run)
        return answer

    def _book(self, run: _Run, elapsed: float) -> None:
        prompt, completion = run.tokens()
        untold = run.untold()
        cost = 0.0
        if not run.refused:
            cost = _costed({} if untold else {"input_tokens": prompt, "output_tokens": completion}, self.model_id)["cost_usd"]
        _add(
            self.language_model, prompt_tokens=prompt, completion_tokens=completion, cost=cost,
            calls=len(run.calls), elapsed_s=elapsed if run.calls else 0.0,
        )
        if cost is None:
            self._warn_once("cost", f"{untold or f'no price for {self.model_id}'}, so the cell has no cost")
        self.answered_by |= set(run.names.values())

    def _check_model(self, run: _Run) -> None:
        """Raises when the replies name models and none is the one asked for: by the name sent, or by the entry's `model`,
        which a name of the agent's own (`models`) stands for. A helper model beside it, or beside a call of the state that
        does not say its model, is only said."""
        names = set(run.names.values())
        others = sorted(n for n in names if not (same_model(self.model, n) or same_model(self.model_id, n)))
        listed = ", ".join(others)[:300]
        if others and len(others) == len(names) and run.snapshots.keys() <= run.names.keys():
            raise ValueError(
                f"asked for {self.model}, and only {listed} answered. If that is the same model, make the name in the "
                "replies the `model` of its `models.yaml` entry, and the agent's name for it the entry's `models`"
            )
        if others:
            self._warn_once("model", f"asked for {self.model}, and {listed} answered" + (" too" if len(others) < len(names) else ", beside a model it does not name"))

    async def call(self, inputs, training=False):
        if inputs is None:
            return None
        try:
            answer, messages = await self.ask(inputs.get_json(), is_strictly_chat_messages(inputs))
            if isinstance(answer, str):
                out = self._shape(answer)
            elif self.free_text:
                out = {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}
            elif isinstance(answer, dict):
                out = answer
            else:
                raise ValueError("the agent's `structured_response` is not an object")
            say_misfits(self, out)
            return JsonDataModel(json={**out, "messages": messages}, schema=self.output_schema, name=self.name)
        except Exception as e:  # noqa: BLE001 - said, then scored as no answer, as a model's failed call is
            why = f"no answer within {self.timeout_sec:g}s" if isinstance(e, TimeoutError) else str(e) or type(e).__name__
            self.last_failure = self._shown(why)
            self._warn(self.last_failure)
            return None

    async def close(self) -> None:
        """Close the client and its connections, once the program that holds them is done."""
        await super().close()
        http, self._http = self._http, None
        if http is not None:
            await http.aclose()

    def get_config(self):
        return {
            "url": self.url,
            "assistant_id": self.assistant_id,
            "model": self.model,
            "model_id": self.model_id,
            "headers": self.headers,
            "model_field": self.model_field,
            "timeout_sec": self.timeout_sec,
            "schema": None if self.free_text else self.schema,
            "instructions": self.instructions,
            "name": self.name,
        }


async def build_agent_server(
    agent: str, dataset, connection: dict, reward, metrics=None, *, model_id: str, model_name: str | None = None, generator: dict | None = None
):
    """Build (and compile) a program that answers each row with the agent server `agent`, sent one model.

    `connection` is the `agent_servers` entry as the run's config resolved it: `{url, assistant_id, headers,
    model_field, models, timeout_sec}`. `model_id` is the axis model entry's `model`: what the tokens are priced at,
    and the name sent unless the entry's `models` gives `model_name` (the axis entry) another. `generator` is the
    dataset's block: `instructions`, `schema` and `return_inputs` shape what is scored and are honoured; any other key
    shapes only a model call of the arena's, and is warned about.

    Raises `AgentServerUnavailable`, before any row, when the assistant cannot answer with that model.
    """
    block = dict(generator or {})
    instructions = block.pop("instructions", None)
    return_inputs = bool(block.pop("return_inputs", False))
    schema = answer_schema(dataset, {"schema": block.pop("schema", None)})
    if block:
        warnings.warn(f"agent server {agent}: the generator keys {sorted(block)} are not sent to the agent")
    inputs = synalinks.Input(
        schema=dataset.input_schema,
        data_model=dataset.input_data_model if dataset.input_schema is None else None,
    )
    name = f"agent_server_{safe_name(agent)}"
    module = AgentServerAgent(
        url=connection["url"],
        assistant_id=connection["assistant_id"],
        model=(connection.get("models") or {}).get(model_name) or model_id,
        model_id=model_id,
        headers=connection.get("headers"),
        model_field=connection.get("model_field") or "model",
        timeout_sec=connection.get("timeout_sec") or 300,
        schema=schema,
        instructions=instructions,
        name=name,
    )
    if return_inputs:  # refuses an input field named as one of the answer's
        answer_layout(dataset, "agent", {"schema": module.schema, "return_inputs": True})
    await module.check_schema()
    await asyncio.to_thread(_costed, {}, model_id)  # a price is read, and kept, before the first row and off the loop
    outputs = await module(inputs)
    if return_inputs:
        outputs = await synalinks.ops.concat(inputs, outputs, name="inputs_and_answer")
    program = synalinks.Program(inputs=inputs, outputs=outputs, name=name)
    program.compile(reward=reward, metrics=metrics or None)
    spell_numbers(program, module)
    program._arena_agent_server_module = module
    return program
