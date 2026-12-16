# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena evaluations run NAME --remote` against a stand-in platform (a local HTTP server), nothing else on the network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from click.testing import CliRunner

from openarena import login, remote
from openarena.cli.main import cli

SECRET = "arena_abc123def456_notarealsecret"


def cell(model="m1", dataset="d1", status="succeeded", reward=None, error=None):
    return {
        "model": model,
        "dataset": dataset,
        "status": status,
        "reward": reward,
        "error": error,
    }


def run(status="queued", cells=(), **extra):
    failed = sum(c["status"] == "failed" for c in cells)
    progress = {
        "total": len(cells),
        "done": len(cells),
        "failed": failed,
        "cells": list(cells),
    }
    return {
        "id": "smoke/1",
        "evaluation": "smoke",
        "number": 1,
        "status": status,
        "progress": progress,
        **extra,
    }


def result(status="SUCCEEDED", model="m1"):
    return {
        "run_id": "smoke/1",
        "meta": {"models": [model], "datasets": ["d1"], "metrics": ["reward"]},
        "rows": [
            {
                "model": model,
                "dataset": "d1",
                "metric": "reward",
                "value": 0.5,
                "status": status,
                "direction": "max",
                "on_frontier": False,
            }
        ],
    }


PLAN = {
    "evaluation": "smoke",
    "source": "saved",
    "cells": 2,
    "models": [
        {
            "name": "m1",
            "model_id": "openai/gpt-x",
            "type": "llm",
            "input_price": 1.5,
            "output_price": 6.0,
        }
    ],
    "datasets": [{"name": "d1", "type": "hf", "rows": None, "reward": "exact"}],
    "harnesses": [],
    "estimate": {
        "usd": 0.12,
        "basis": "the last run of each cell",
        "unknown_cells": [["m1", "d2"]],
    },
}


class Platform:
    """What the stand-in answers, in order per route (the last answer repeats), and every request it got."""

    def __init__(self):
        self.submits = [(202, run())]
        self.states = [run("succeeded", [cell(reward=0.5)])]
        self.result = (200, result())
        self.plan = (200, PLAN)
        self.seen = []  # (method, path, headers, body)
        self.polled = 0

    def posts(self):
        return [s for s in self.seen if s[0] == "POST"]


@pytest.fixture
def platform(monkeypatch):
    state = Platform()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body=None, headers=None):
            if status == "drop":  # the connection dies before an answer
                self.connection.close()
                return
            raw = json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

        def _record(self, method):
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size) or b"{}") if size else {}
            state.seen.append((method, self.path, dict(self.headers), body))
            return body

        def do_POST(self):
            body = self._record("POST")
            if self.path != "/api/runs":
                return self._send(404, {"detail": "Not Found"})
            if body.get("dry_run"):
                return self._send(*state.plan)
            n = sum(1 for s in state.seen if s[0] == "POST" and not s[3].get("dry_run"))
            answer = state.submits[min(n, len(state.submits)) - 1]
            return self._send(*answer)

        def do_GET(self):
            self._record("GET")
            if self.path == "/api/runs/smoke/1":
                answer = state.states[min(state.polled, len(state.states) - 1)]
                state.polled += 1
                return self._send(
                    *(answer if isinstance(answer, tuple) else (200, answer))
                )
            if self.path == "/api/runs/smoke/1/result":
                return self._send(*state.result)
            self._send(404, {"detail": "Not Found"})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("OPENARENA_URL", state.url)
    monkeypatch.setenv("OPENARENA_API_KEY", SECRET)
    monkeypatch.setattr(remote, "POLL", 0)
    monkeypatch.setattr(remote, "PAUSE", 0)
    yield state
    server.shutdown()
    server.server_close()


def invoke(*args):
    return CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--remote", *args])


def test_a_run_prints_its_id_and_page_follows_it_and_prints_the_results(platform):
    platform.submits = [(202, run())]
    platform.states = [
        run("running", [cell(status="running")]),
        run("succeeded", [cell(reward=0.5)]),
    ]
    out = invoke()
    assert out.exit_code == 0, out.output
    assert f"Queued: smoke/1 at {platform.url}/evaluations/smoke/1" in out.output
    assert (
        "m1 × d1 running" in out.output and "m1 × d1 done reward 0.5000" in out.output
    )
    assert "0.5000" in out.output
    method, path, headers, body = platform.posts()[0]
    assert path == "/api/runs" and body == {"evaluation": "smoke"}
    assert headers["Authorization"] == f"Bearer {SECRET}"
    assert (
        1 <= len(headers["Idempotency-Key"]) <= 200
        and headers["Idempotency-Key"].isprintable()
    )


@pytest.mark.parametrize("first", ["drop", 503])
def test_a_try_sent_again_carries_the_same_key(platform, first):
    platform.submits = [(first, {"detail": "down"}), (202, run())]
    out = invoke()
    assert out.exit_code == 0, out.output
    keys = [p[2]["Idempotency-Key"] for p in platform.posts()]
    assert len(keys) == 2 and keys[0] == keys[1]
    # Another invocation is another run, so another key.
    platform.submits = [(202, run())]
    invoke()
    assert platform.posts()[-1][2]["Idempotency-Key"] != keys[0]


def test_a_request_the_platform_already_answered_is_said_so(platform):
    platform.submits = [
        (200, run("succeeded", [cell(reward=0.5)]), {"Idempotency-Replayed": "true"})
    ]
    out = invoke()
    assert out.exit_code == 0, out.output
    assert "Already queued by an earlier try" in out.output


def test_the_platform_unreachable_on_every_try_says_the_run_may_exist(platform):
    platform.submits = [("drop", None)]
    out = invoke()
    assert out.exit_code == 1
    assert len(platform.posts()) == remote.ATTEMPTS
    assert "may have reached the platform" in out.output


def test_a_cell_that_failed_in_a_run_that_succeeded_fails_the_command(platform, tmp_path):
    platform.states = [
        run(
            "succeeded",
            [
                cell(reward=0.5),
                cell(dataset="d2", status="failed", error="the key was refused"),
            ],
        )
    ]
    out = invoke("--json", str(tmp_path / "out.json"))
    assert out.exit_code == 1
    assert "d2 failed: the key was refused" in out.output.replace("\n", " ")
    assert "1 cell(s) failed: m1 × d2" in out.output


def test_a_failed_row_fails_the_command_too(platform):
    platform.result = (200, result(status="FAILED"))
    assert invoke().exit_code == 1


def test_a_run_that_failed_says_why_and_asks_for_no_result(platform):
    platform.states = [
        run("failed", [cell(status="failed", error="no key")], error="No cell scored.")
    ]
    out = invoke()
    assert out.exit_code == 1
    assert "The run failed: No cell scored." in out.output
    assert not [s for s in platform.seen if s[1].endswith("/result")]


def test_a_run_interrupted_by_a_restart_is_followed_until_it_resumes(platform):
    platform.states = [
        run("interrupted", resume_on_start=True),
        run("running"),
        run("succeeded", [cell(reward=0.5)]),
    ]
    assert invoke().exit_code == 0
    assert platform.polled == 3


def test_a_cancelled_run_is_reported(platform):
    platform.states = [run("cancelled")]
    out = invoke()
    assert out.exit_code == 1 and "was cancelled on the platform" in out.output


def test_losing_the_platform_while_following_names_the_run_page(platform, monkeypatch):
    monkeypatch.setattr(remote, "LOST", 2)
    platform.states = [(503, {"detail": "down"})]
    platform.submits = [(202, run())]
    out = invoke()
    assert out.exit_code == 1
    assert (
        f"The run goes on there: {platform.url}/evaluations/smoke/1"
        in out.output.replace("\n", "")
    )


def test_ctrl_c_stops_following_not_the_run(platform, monkeypatch):
    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(remote.time, "sleep", interrupt)
    out = invoke()
    assert out.exit_code == 130
    flat = out.output.replace("\n", "")
    assert (
        "The run is not stopped" in flat
        and f"{platform.url}/evaluations/smoke/1" in flat
    )
    assert (
        not [s for s in platform.seen if "cancel" in s[1]]
        and len(platform.posts()) == 1
    )


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        (
            (401, {"detail": "unknown token"}),
            ["does not accept OPENARENA_API_KEY", "`openarena login`"],
        ),
        (
            (403, {"detail": "You may not run evaluations."}),
            ["You may not run evaluations.", "openarena login --scope full"],
        ),
        ((404, {"detail": "Not Found"}), ["Remote runs are off on"]),
        (
            (
                404,
                {
                    "detail": "No evaluation named 'smoke'.",
                    "hint": "It may have been deleted.",
                },
            ),
            ["No evaluation named 'smoke'. It may have been deleted."],
        ),
        (
            (422, {"detail": "The model gpt-x is not in this workspace."}),
            ["would not run it: The model gpt-x is not in this workspace."],
        ),
        (
            (
                429,
                {"detail": "This workspace is running 5 evaluations."},
                {"Retry-After": "30"},
            ),
            [
                "This workspace is running 5 evaluations.",
                "try again in about 30 seconds",
            ],
        ),
    ],
)
@pytest.mark.parametrize("args", [[], ["--dry-run"]])
def test_what_the_platform_refuses_is_said_in_plain_words(platform, answer, says, args):
    platform.submits, platform.plan = [answer], answer
    out = invoke(*args)
    assert out.exit_code == 1
    flat = " ".join(out.output.split())
    for text in says:
        assert text in flat
    if answer[0] == 404 and "hint" in answer[1]:
        assert "Remote runs are off" not in flat
    assert "Traceback" not in out.output


def test_a_refusal_while_following_is_said_too(platform):
    platform.states = [(403, {"detail": "You may not look at runs."})]
    out = invoke()
    assert out.exit_code == 1 and "You may not look at runs." in " ".join(
        out.output.split()
    )


def test_nothing_the_platform_says_reaches_the_terminal_as_an_escape(platform):
    evil = "\x1b]0;owned\x07\x1b[31mred\x9b31m‮end"
    platform.submits = [(403, {"detail": f"no {evil}", "hint": evil})]
    refused = invoke()
    platform.submits = [(202, run())]
    platform.states = [
        run(
            "succeeded",
            [
                cell(model=f"m1{evil}", reward=0.5),
                cell(
                    model="m2",
                    dataset=f"d2{evil}",
                    status="failed",
                    error=f"boom {evil}",
                ),
            ],
        )
    ]
    platform.result = (200, result(model=f"m1{evil}"))
    followed = invoke()
    platform.plan = (
        200,
        {
            **PLAN,
            "models": [{"name": f"m{evil}", "model_id": evil}],
            "estimate": {"usd": None, "basis": evil},
        },
    )
    planned = invoke("--dry-run")
    for out in (refused, followed, planned):
        for bad in ("\x1b", "\x07", "\x9b", "‮"):
            assert bad not in out.output
    assert (
        "red" in refused.output
        and "m1]0;owned[31mred31mend" in followed.output
        and "boom" in followed.output
    )


def test_a_dry_run_prints_the_plan_and_queues_nothing(platform, tmp_path):
    out = invoke("--dry-run", "--json", str(tmp_path / "plan.json"))
    assert out.exit_code == 0, out.output
    assert (
        "openai/gpt-x" in out.output
        and "Estimated cost: $0.1200" in out.output.replace("\n", " ")
    )
    assert (
        "1 cell(s) have no earlier run" in out.output.replace("\n", " ")
        and "Nothing was queued" in out.output
    )
    ((_, _, headers, body),) = platform.seen
    assert (
        body == {"evaluation": "smoke", "dry_run": True}
        and "Idempotency-Key" not in headers
    )
    assert json.loads((tmp_path / "plan.json").read_text())["cells"] == 2


def test_not_signed_in_says_to_log_in(monkeypatch):
    monkeypatch.delenv("OPENARENA_API_KEY", raising=False)
    monkeypatch.delenv("OPENARENA_URL", raising=False)
    monkeypatch.setattr(login, "load", lambda: None)
    out = invoke()
    assert out.exit_code == 1 and "not signed in; run `openarena login`" in out.output


def test_a_dry_run_is_remote_only(platform):
    out = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--dry-run"])
    assert out.exit_code == 2 and "--dry-run goes with --remote" in out.output


@pytest.mark.parametrize("option", [["--no-cache"], ["--batch-size", "4"]])
def test_the_local_runs_options_are_refused_with_remote(platform, option):
    out = invoke(*option)
    assert out.exit_code == 2 and "for a local run" in out.output
    assert not platform.seen


def test_plain_strips_what_a_terminal_would_obey():
    assert login.plain("a\x1b[31mb\x9bc‮\td\ne") == "a[31mbc d e"
    assert len(login.plain("x" * 1000)) == 300
