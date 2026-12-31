# License Apache 2.0: (c) 2026 Atena-Reply

"""A2A-agent program: each row is answered by a remote agent speaking the Agent2Agent protocol.

Used for a dataset that declares an `a2a: {}` block. An A2A agent has no
model to pick: the agent is what is compared, so the sweep's axis names
agents (keys of `a2a_agents:`) where other kinds name models, and each
program is built for one of them. The `A2aAgent` module reads the agent's
card (`<url>/.well-known/agent-card.json`) on first use, opens a client on
the interface the card prefers, then sends each row as one user message and
waits for the answer: a message, or a task it polls until it ends. The text
of the answer (the message's parts, else the task's artifacts) is the output.
A row it does not answer (an error, a task that did not complete, the
timeout, no JSON where JSON is expected) is warned about and predicts
nothing, so it scores 0 and the cell goes on.

A dataset with an output template expects the agent to answer JSON matching
that schema (a fenced block is unwrapped); an inputs-only dataset takes the
text as a chat message. The agent never sees that schema: a reply that breaks it
is scored as it is, and said (`misfits`), and a number where it asks for text is
scored as the text the dataset has for that number (`spell_numbers`).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import warnings
from contextlib import suppress
from decimal import Decimal
from functools import reduce
from itertools import groupby
from operator import getitem
from typing import Any

import synalinks
from jsonschema import Draft202012Validator, validators
from referencing import Registry
from synalinks.src.backend import JsonDataModel, SymbolicDataModel
from synalinks.src.modules.module import Module
from synalinks.src.utils.nlp_utils import normalize_and_tokenize

from openarena import masking
from openarena.programs.utils import safe_name

# What an inputs-only dataset gets back: the agent's text as one chat message.
CHAT_MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {"role": {"type": "string"}, "content": {"type": "string"}},
    "required": ["role", "content"],
    "additionalProperties": False,
}

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
# How often a task that is still running is asked for again.
POLL_INTERVAL_SEC = 1.0
# A dataset's `pattern`, which can take for ever, is not run on an agent's texts. Its `patternProperties` is, on the field names.
_Schema = validators.extend(Draft202012Validator, {"pattern": lambda *_: None})
# A number as JSON writes it: `007`, `+7` and `1_000` are not one, and `7` is none of them.
_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]{1,3})?")
_FOUND = {dict: "an object", list: "a list", str: "text", int: "a number", float: "a number", bool: "true or false", type(None): "null"}


def _number_for_text(error) -> bool:
    """Whether the misfit is a number, `true` or `false` where the schema takes text."""
    asked = error.validator_value
    text = "string" in asked if error.validator == "type" else any(isinstance(value, str) for value in (asked if error.validator == "enum" else [asked]))
    return text and isinstance(error.instance, (int, float))


def _kinds(errors):
    """The errors about a missing field or another kind of value; of a union, those of the branch that takes the value but for its numbers."""
    for error in errors:
        if error.context:
            branches = [list(_kinds(branch)) for _, branch in groupby(error.context, lambda e: e.schema_path[0])]
            yield from next((branch for branch in branches if all(map(_number_for_text, branch))), [error])
        elif error.validator in ("type", "required", "enum", "const"):
            yield error


def misfits(schema: dict, reply: dict) -> list:
    """Where `reply` breaks `schema`; nowhere when the schema cannot be read. A `$ref` to a URL is not fetched."""
    try:
        return list(_kinds(_Schema(schema, registry=Registry()).iter_errors(reply)))
    except Exception:  # noqa: BLE001 - a dataset's schema is anything its author wrote, and costs no reply its score
        return []


def _field(error) -> tuple:
    return tuple(key for key in error.absolute_path if isinstance(key, str))


def say_misfits(module, reply: dict) -> None:
    """Warn of each field of `reply` that breaks the schema of `module`, the agent; a number for a text, once it is scored."""
    for error in misfits(module.schema, reply):
        if not _number_for_text(error):
            _say(module, error)


def _say(module, error) -> None:
    """Warn of a misfit, once for its field in a cell."""
    with suppress(Exception):  # a warning costs no reply its score
        field, found = ".".join(_field(error)), _FOUND.get(type(error.instance))
        if error.validator == "required":  # `str`: YAML reads a bare `on` or `no` in the list as true or false
            field += "." * bool(field) + ", ".join(str(name) for name in error.validator_value if name not in error.instance)
            found = f"missing (found: {', '.join(sorted(error.instance)[:20]) or 'nothing'})"
        asked = f"{error.validator}: {json.dumps(error.validator_value, default=str)[:300]}"
        why = f"`{field}` is {found}, where the dataset's `output_schema` asks for `{asked}`. The row is scored as it is. "
        module._warn_once(f"field {field}", why + "The agent never sees the schema: tell it the format in what it is asked")


def _number(text: str):
    """The number, `true` or `false` that `text` is, the same for all its spellings; None for any other text."""
    if text.lower() in ("true", "false"):
        return text.lower()
    # shortcut: a decimal of over 17 digits is not what the agent wrote any more; keep its text if a dataset has them.
    return Decimal(text) if _NUMBER.fullmatch(text) else None


def _held(value, field: tuple) -> list:
    """What `value` holds in `field`, at any place of the lists on the way."""
    if isinstance(value, list):
        return [item for each in value for item in _held(each, field)]
    if not field:
        return [value]
    return _held(value[field[0]], field[1:]) if isinstance(value, dict) and field[0] in value else []


def _spell(module, reply: dict, expected: dict) -> None:
    """Make each number that `reply` has for a text the text of it in the same field of `expected`, where no reward can take
    a point for it: that text is the number as Python writes it, which is how those that compare words read it, or the
    only one of that number, in a field that has it as a word nowhere else. In doubt it is said, and stays a number."""
    fields: dict[tuple, list] = {}
    for error in filter(_number_for_text, misfits(module.schema, reply)):
        fields.setdefault(_field(error), []).append(error)
    for field, errors in fields.items():
        held, texts = [item for item in _held(expected, field) if not isinstance(item, dict)], {}
        for text in (item for item in held if isinstance(item, str)):
            texts.setdefault(_number(text), set()).add(text)
        texts.pop(None, None)
        numbers = {item for item in held if not isinstance(item, str)}
        words = {word for item in held for word in normalize_and_tokenize(str(item))}
        for error in errors:
            written = str(error.instance)
            same = texts.get(_number(written))
            if not same or error.instance in numbers:
                continue
            text = written if written in same else min(same)
            elsewhere = words.intersection(normalize_and_tokenize(written)).difference(normalize_and_tokenize(text))
            if text == written or len(same) == 1 and not elsewhere:
                *parents, last = error.absolute_path
                reduce(getitem, parents, reply)[last] = text
            else:
                _say(module, error)


def spell_numbers(program, module) -> None:
    """Have `program` score the numbers that `module`, the agent, gives for texts as the dataset's answer writes them (`_spell`)."""
    inner = program.compute_reward

    async def compute_reward(x=None, y=None, y_pred=None, training=True):
        for target, answer in zip(() if y is None else y, y_pred):
            if target is not None and answer is not None:
                _spell(module, answer.get_json(), target.get_json())
        return await inner(x=x, y=y, y_pred=y_pred, training=training)

    program.compute_reward = compute_reward


def http_client(connection: dict, timeout: float | None = None):
    """The `httpx.AsyncClient` every request to the agent goes through: its headers, its timeout."""
    import httpx

    return httpx.AsyncClient(headers=dict(connection.get("headers") or {}), timeout=timeout or connection.get("timeout_sec") or 300)


async def resolve_card(http, connection: dict):
    """The agent's card, from `card_path` under `url` (the well-known path by default)."""
    from a2a.client import A2ACardResolver

    return await A2ACardResolver(http, connection["url"]).get_agent_card(relative_card_path=connection.get("card_path"))


def describe_card(card) -> dict[str, Any]:
    """What the registry keeps of a card: who the agent is, what it offers, how it is reached."""
    interfaces = [
        {"url": i.url, "binding": i.protocol_binding, "version": i.protocol_version} for i in card.supported_interfaces
    ]
    return {
        "agent": " ".join(x for x in (card.name, card.version) if x) or None,
        "description": card.description or None,
        "streaming": bool(card.capabilities.streaming),
        "interfaces": interfaces,
        "skills": [{"id": s.id, "name": s.name, "description": s.description or None} for s in card.skills],
    }


def _terminal(state) -> bool:
    from a2a.types import TaskState

    return state in (
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
        TaskState.TASK_STATE_INPUT_REQUIRED,
        TaskState.TASK_STATE_AUTH_REQUIRED,
    )


def answer_text(response) -> str:
    """The text of the agent's answer: a message's parts, else a finished task's artifacts.

    A task that did not complete raises, with what the agent said about it.
    """
    from a2a.helpers.proto_helpers import get_artifact_text, get_message_text
    from a2a.types import TaskState

    if response.HasField("message"):
        return get_message_text(response.message).strip()
    task = response.task
    state = task.status.state
    if state != TaskState.TASK_STATE_COMPLETED:
        said = get_message_text(task.status.message).strip() if task.status.HasField("message") else ""
        name = TaskState.Name(state).removeprefix("TASK_STATE_").lower().replace("_", " ")
        raise ValueError(f"the agent's task ended {name}" + (f": {said}" if said else ""))
    texts = [get_artifact_text(a) for a in task.artifacts]
    text = "\n".join(t for t in texts if t).strip()
    if not text and task.status.HasField("message"):
        text = get_message_text(task.status.message).strip()
    return text


class A2aAgent(Module):
    """Answer each row with one message to an A2A agent.

    Args:
        url (str): The agent's base URL.
        headers (dict): HTTP headers sent on every request.
        card_path (str | None): Where the card is under `url`; None reads
            the well-known path.
        timeout_sec (float): How long one row may take.
        schema (dict | None): JSON schema of the output; None takes free text
            as a chat message.
    """

    def __init__(self, url, headers=None, card_path=None, timeout_sec=300, schema=None, **kwargs):
        super().__init__(**kwargs)
        self.url = url
        self.headers = dict(headers or {})
        self.card_path = card_path or None
        self.timeout_sec = float(timeout_sec)
        self.free_text = schema is None
        self.schema = schema or CHAT_MESSAGE_SCHEMA
        self._http = None
        self._client = None
        # What the last row the agent did not answer said: the sweep says it when no row got an answer.
        self.last_failure: str | None = None
        self._said: set[str] = set()
        self.built = True

    @property
    def connection(self) -> dict[str, Any]:
        return {"url": self.url, "headers": self.headers, "card_path": self.card_path, "timeout_sec": self.timeout_sec}

    async def compute_output_spec(self, inputs, training=False):
        return SymbolicDataModel(schema=self.schema, name=self.name)

    async def _connect(self):
        """The client, opened on first use (on the sweep's own loop) and kept for the module's life."""
        if self._client is None:
            from a2a.client import ClientConfig, ClientFactory

            self._http = http_client(self.connection)
            card = await resolve_card(self._http, self.connection)
            self._client = ClientFactory(ClientConfig(streaming=False, httpx_client=self._http)).create(card)
        return self._client

    async def ask(self, text: str) -> str:
        """Send `text` as one user message; the text of the agent's answer."""
        from a2a.helpers.proto_helpers import new_text_message
        from a2a.types import GetTaskRequest, Role, SendMessageRequest

        client = await self._connect()
        deadline = time.monotonic() + self.timeout_sec
        async with asyncio.timeout(self.timeout_sec):
            last = None
            async for response in client.send_message(SendMessageRequest(message=new_text_message(text, role=Role.ROLE_USER))):
                last = response
            if last is None:
                raise ValueError("the agent sent no answer")
            # A task the agent is still working on is asked for until it ends.
            while last.HasField("task") and not _terminal(last.task.status.state):
                await asyncio.sleep(min(POLL_INTERVAL_SEC, max(0.0, deadline - time.monotonic())))
                task = await client.get_task(GetTaskRequest(id=last.task.id))
                last.task.CopyFrom(task)
        return answer_text(last)

    async def call(self, inputs, training=False):
        if inputs is None:
            return None
        # A row the agent did not answer (no JSON, a task that did not complete, the timeout) predicts nothing and
        # scores 0, as a model's failed call does: one bad row must not cost the rows the agent did answer.
        try:
            reply = self._shape(await self.ask(json.dumps(inputs.get_json())))
            say_misfits(self, reply)
            return JsonDataModel(json=reply, schema=self.schema, name=self.name)
        except Exception as e:  # noqa: BLE001 - said, then scored as no answer
            self.last_failure = f"no answer within {self.timeout_sec:g}s" if isinstance(e, TimeoutError) else str(e) or type(e).__name__
            warnings.warn(masking.mask(f"A2A agent {self.url}: {self.last_failure}", masking.secrets_of()))  # a URL may carry a token
            return None

    def _warn_once(self, about: str, text: str) -> None:
        if about not in self._said:
            self._said.add(about)
            warnings.warn(masking.mask(f"A2A agent {self.url}: {text}", masking.secrets_of()))

    async def close(self) -> None:
        """Close the client and its connections, once the program that holds them is done.

        Closed with its program (`Program.close`), as the tuner does when the cell ends. The
        next call connects again.
        """
        await super().close()
        client, http, self._client, self._http = self._client, self._http, None, None
        if client is not None:
            await client.close()
        if http is not None:
            await http.aclose()

    def _shape(self, text: str) -> dict:
        """The agent's text as the output the dataset expects."""
        if self.free_text:
            return {"role": "assistant", "content": text}
        candidate = text
        fenced = _FENCE.match(text)
        if fenced:
            candidate = fenced.group(1)
        try:
            data = json.loads(candidate)
        except ValueError as e:
            raise ValueError(f"the agent did not answer JSON for the dataset's output schema: {text[:200]!r}") from e
        if not isinstance(data, dict):
            raise ValueError("the agent's JSON answer is not an object")
        return data

    def get_config(self):
        return {
            "url": self.url,
            "headers": self.headers,
            "card_path": self.card_path,
            "timeout_sec": self.timeout_sec,
            "schema": None if self.free_text else self.schema,
            "name": self.name,
        }


async def build_a2a(agent: str, dataset, connection: dict, reward, metrics=None):
    """Build (and compile) a program that answers each row with the A2A agent `agent`.

    `agent` is the axis entry (an `a2a_agents` key) and `connection` its
    entry as the run's config resolved it: `{url, headers, card_path,
    timeout_sec}`. The program keeps the agent's client; closing the
    program (`Program.close`) closes it.
    """
    inputs = synalinks.Input(
        schema=dataset.input_schema,
        data_model=dataset.input_data_model if dataset.input_schema is None else None,
    )
    schema = dataset.output_schema
    if schema is None and dataset.output_data_model is not None:
        schema = dataset.output_data_model.get_schema()
    module = A2aAgent(
        url=connection["url"],
        headers=connection.get("headers") or {},
        card_path=connection.get("card_path"),
        timeout_sec=connection.get("timeout_sec") or 300,
        schema=schema,
        name=f"a2a_{safe_name(agent)}",
    )
    outputs = await module(inputs)
    program = synalinks.Program(inputs=inputs, outputs=outputs, name=f"a2a_{safe_name(agent)}")
    program.compile(reward=reward, metrics=metrics or None)
    spell_numbers(program, module)
    program._arena_a2a_module = module
    return program
