# License Apache 2.0: (c) 2026 Atena-Reply

"""Golden results: the same inputs give the same scores after every code change (ABC-83).

`golden/workspace/` is a workspace: a plain dataset, a tool-calling one and a
judged one, three models and a judge, two leaderboards. `openarena evaluations
run` and `openarena leaderboards run` run on it as a user runs them, with only
the providers faked, at litellm's HTTP transport: what the framework builds,
what litellm sends, reads and prices, and what the engine scores and ranks is
the real code. No network, no key. The results are compared, exactly, with:

- `golden/scores.json`: every cell's reward, metrics and cost, and each dataset's frontier;
- `golden/ranking.json`: what `leaderboards run --json` wrote, one entry a leaderboard;
- `golden/prompts.json`: every request a fake model received.

To rewrite them on purpose (never in CI): `UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py`,
then read the diff. CONTRIBUTING.md says what the pull request must say.
"""

import difflib
import json
import os
import pathlib
import uuid

import httpx
import litellm
import pytest
import yaml
from click.testing import CliRunner

from openarena.cli.main import cli

GOLDEN = pathlib.Path(__file__).parent / "golden"
WORKSPACE = GOLDEN / "workspace"
DATASETS = ("facts", "weather", "advice")
MODELS = ("small", "medium", "large")
DIGITS = 10  # what a float keeps: past this, Linux's and Windows' maths may differ
UPDATE = "UPDATE_GOLDEN"


def _texts(node):
    """Every string in `node`: a message's content, plain or in parts."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, (dict, list)):
        for item in node.values() if isinstance(node, dict) else node:
            yield from _texts(item)


def _completion(model, tokens, content=None, calls=None) -> httpx.Response:
    """An answer as an OpenAI-compatible provider sends it."""
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call_{n}",
                "type": "function",
                "function": {
                    "name": c["name"],
                    "arguments": json.dumps(c["arguments"]),
                },
            }
            for n, c in enumerate(calls, 1)
        ]
    prompt, completion = tokens
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-golden",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


class Providers:
    """The fake models and the fake judge: each sends its canned reply (`replies.yaml`) for the row it is asked."""

    def __init__(self):
        self.canned = yaml.safe_load(
            (WORKSPACE / "replies.yaml").read_text(encoding="utf-8")
        )
        self.questions = {
            d: [
                json.loads(line)["question"]
                for line in (WORKSPACE / "rows" / f"{d}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            for d in DATASETS
        }
        self.requests = {}  # (dataset, who asked about which row) -> what was sent
        self.unknown = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body.pop("model")
        said = "\n".join(_texts(body["messages"]))
        asked = [
            (d, i)
            for d in DATASETS
            for i, question in enumerate(self.questions[d])
            if question in said
        ]
        replies = []
        if len(asked) == 1:
            [(dataset, row)] = asked
            if model == "golden-judge":
                # The judge is shown one model's answer: its grade is that answer's.
                replies = [
                    (f"{m}, row {row + 1}", r[row])
                    for m in MODELS
                    if (r := self.canned[dataset][f"golden-{m}"])[row]["answer"] in said
                ]
            else:
                replies = [(f"row {row + 1}", self.canned[dataset][model][row])]
        if len(replies) != 1:
            self.unknown.append(f"{model}: {said[:2000]}")
            return _completion(model, (0, 0), content="{}")
        [(key, reply)] = replies
        who = "judge" if model == "golden-judge" else model.removeprefix("golden-")
        sent = self.requests.setdefault(dataset, {}).setdefault(who, {})
        while key in sent:
            key += " again"  # asked twice: a new key in the golden file, not a lost request
        sent[key] = body
        if model == "golden-judge":
            # The fields the request asks for: a framework that renames one still gets it.
            fields = body["response_format"]["json_schema"]["schema"]["properties"]
            graded = dict.fromkeys(fields, "Graded.") | {"reward": reply["grade"]}
            return _completion(
                model, self.canned["judge_tokens"], content=json.dumps(graded)
            )
        if "calls" in reply:
            return _completion(model, reply["tokens"], calls=reply["calls"])
        return _completion(
            model, reply["tokens"], content=json.dumps({"answer": reply["answer"]})
        )


@pytest.fixture
def providers(monkeypatch):
    fake = Providers()
    monkeypatch.setattr(
        litellm,
        "aclient_session",
        httpx.AsyncClient(transport=httpx.MockTransport(fake)),
    )
    # A key of this run's own: litellm keeps a client per key, and would hand an earlier one back.
    monkeypatch.setenv("OPENAI_API_KEY", f"golden-{uuid.uuid4().hex}")
    for variable in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(variable, "http://golden.invalid/v1")
    monkeypatch.delenv("ARENA_TRACE_DESTINATIONS", raising=False)
    # The fixture's prices, not the ones of litellm's table, which change.
    for model, (per_input, per_output) in fake.canned["prices"].items():
        row = {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": per_input,
            "output_cost_per_token": per_output,
        }
        monkeypatch.setitem(litellm.model_cost, f"openai/{model}", row)
    monkeypatch.chdir(
        WORKSPACE
    )  # a dataset's `path` is read from here, as in a workspace
    return fake


def _openarena(providers, *args) -> None:
    done = CliRunner().invoke(cli, [str(a) for a in args])
    assert not providers.unknown, (
        "a fake model was asked something it has no reply for:\n"
        + "\n".join(providers.unknown)
    )
    assert done.exit_code == 0, (
        f"openarena {' '.join(map(str, args))}\n{done.output}\n{done.exception!r}"
    )


def _results(providers, state: pathlib.Path) -> dict:
    """What the three golden files hold, from one run of the workspace's evaluation and its two leaderboards."""
    _openarena(providers, "evaluations", "run", "golden", "--state-dir", state)
    result = json.loads((state / "golden" / "result.json").read_text(encoding="utf-8"))
    ranking = {}
    for name in ("overall", "within-budget"):
        written = state / f"{name}.json"
        _openarena(
            providers,
            "leaderboards",
            "run",
            name,
            "--state-dir",
            state,
            "--no-eol",
            "--json",
            written,
        )
        ranking[name] = json.loads(written.read_text(encoding="utf-8"))
    cells = {}
    for row in result["rows"]:
        cell = cells.setdefault(row["dataset"], {}).setdefault(
            row["model"], {"status": row["status"], "on_frontier": row["on_frontier"]}
        )
        cell[row["metric"]] = row["value"]
    meta = {
        k: v
        for k, v in result["meta"].items()
        if k not in ("config", "config_hash", "finished_at")
    }  # a temporary path, its file's hash and a date
    # In the fixture's order, not the one the requests came in: rows of a batch run at once.
    prompts = {
        d: {
            who: dict(sorted(providers.requests[d][who].items()))
            for who in (*MODELS, "judge")
            if who in providers.requests.get(d, {})
        }
        for d in DATASETS
        if d in providers.requests
    }
    return {
        "scores": {"meta": meta, "cells": cells},
        "ranking": ranking,
        "prompts": prompts,
    }


def _steady(value):
    """`value` as a golden file holds it: floats cut to `DIGITS`, a text of several lines as a list, so a diff shows the line."""
    if isinstance(value, float):
        return float(f"{value:.{DIGITS}g}")
    if isinstance(value, str) and "\n" in value:
        return value.split("\n")
    if isinstance(value, dict):
        return {key: _steady(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_steady(item) for item in value]
    return value


def _written(name: str, value) -> str:
    # A request keeps its own key order, which the model reads (a schema's fields); the results are sorted.
    return (
        json.dumps(value, indent=2, sort_keys=name != "prompts", ensure_ascii=False)
        + "\n"
    )


def _flat(value, path=()):
    """Each value of `value` under the names that lead to it: a dataset, a model, a metric."""
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _flat(item, (*path, key))
    elif isinstance(value, list) and value:
        for i, item in enumerate(value):
            name = isinstance(item, dict) and (item.get("model") or item.get("metric"))
            yield from _flat(item, (*path, name or i))
    else:
        yield " / ".join(map(str, path)), value


def _moved_values(golden, now) -> list[str]:
    old, new, gone = dict(_flat(golden)), dict(_flat(now)), "(absent)"
    return [
        f"{key}: was {old.get(key, gone)!r}, now {new.get(key, gone)!r}"
        for key in {**old, **new}
        if old.get(key, gone) != new.get(key, gone)
    ]


def _moved_prompts(golden, now) -> list[str]:
    """The requests that differ, by dataset, model and row, then the first one's lines."""
    old, new = (
        {
            f"{d} / {who} / {row}": json.dumps(sent, indent=2, ensure_ascii=False)
            for d, models in side.items()
            for who, rows in models.items()
            for row, sent in rows.items()
        }
        for side in (golden, now)
    )
    changed = [key for key in {**old, **new} if old.get(key) != new.get(key)]
    if not changed:
        return []
    lines = difflib.unified_diff(
        old.get(changed[0], "").splitlines(),
        new.get(changed[0], "").splitlines(),
        "golden",
        "this run",
        lineterm="",
        n=2,
    )
    return [
        f"{len(changed)} request(s) differ: {', '.join(changed[:12])}{', ...' if len(changed) > 12 else ''}",
        f"the first, {changed[0]}:",
        *list(lines)[:30],
    ]


def test_the_golden_results_do_not_move(providers, tmp_path):
    now = {
        name: _steady(value) for name, value in _results(providers, tmp_path).items()
    }
    if os.environ.get(UPDATE) == "1":
        assert not os.environ.get("CI"), (
            f"{UPDATE} is set in CI: the golden files are rewritten on your machine, never here"
        )
        unfinished = [
            f"{dataset} / {model}: {cell['status']}"
            for dataset, models in now["scores"]["cells"].items()
            for model, cell in models.items()
            if cell["status"] != "COMPLETED"
        ]
        assert not unfinished, f"nothing rewritten, cells failed: {unfinished}"
        for name, value in now.items():
            (GOLDEN / f"{name}.json").write_text(
                _written(name, value), encoding="utf-8", newline="\n"
            )
        pytest.skip("golden files rewritten: read the diff")
    failed = [
        f"golden/{p.name}: no run writes this file"
        for p in sorted(GOLDEN.glob("*.json"))
        if p.stem not in now
    ]
    for name, value in now.items():
        path = GOLDEN / f"{name}.json"
        if not path.is_file():
            failed.append(f"golden/{path.name}: missing")
        elif (text := path.read_text(encoding="utf-8")) != _written(name, value):
            moved = (_moved_prompts if name == "prompts" else _moved_values)(
                json.loads(text), value
            )
            shown = (
                moved
                if len(moved) <= 40
                else [*moved[:40], f"... and {len(moved) - 40} more"]
            )
            failed.append(
                "\n  ".join(
                    [
                        f"golden/{path.name}:",
                        *(shown or ["only the order or the layout differs"]),
                    ]
                )
            )
    if failed:
        how = f"If this is intended: {UPDATE}=1 uv run pytest tests/test_golden.py, read the diff, and say in the pull request why (CONTRIBUTING.md)."
        pytest.fail(
            "\n\n".join(["the golden results moved", *failed, how]), pytrace=False
        )
