# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena evaluations run NAME --remote` against a stand-in platform (a local HTTP server), nothing else on the network."""

import http.client
import json
import socket
import ssl
import threading
import urllib.error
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


WORKSPACES = {
    "current": "default",
    "workspaces": [
        {"name": "default", "path": "/srv/a", "datasets": 2, "models": 3, "evaluations": 1, "runs": 4},
        {"name": "research", "path": "/srv/b", "datasets": 0, "models": 1, "evaluations": 0, "runs": 0},
    ],
}


class Platform:
    """What the stand-in answers, in order per route (the last answer repeats), and every request it got."""

    def __init__(self):
        self.submits = [(202, run())]
        self.states = [run("succeeded", [cell(reward=0.5)])]
        self.result = (200, result())
        self.plan = (200, PLAN)
        self.workspaces = (200, WORKSPACES)
        self.seen = []  # (method, path, headers, body)
        self.polled = 0

    def posts(self):
        return [s for s in self.seen if s[0] == "POST"]


@pytest.fixture
def platform(monkeypatch, tmp_path):
    state = Platform()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body=None, headers=None):
            if status == "drop":  # the connection dies before an answer
                self.connection.close()
                return
            raw = body.encode() if isinstance(body, str) else json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "text/html" if isinstance(body, str) else "application/json")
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
            if self.path == "/api/workspaces":
                return self._send(*state.workspaces)
            if self.path == "/api/runs/smoke/1/result":
                return self._send(*state.result)
            self._send(404, {"detail": "Not Found"})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("OPENARENA_URL", state.url)
    monkeypatch.setenv("OPENARENA_API_KEY", SECRET)
    monkeypatch.delenv(login.ENV_WORKSPACE, raising=False)
    monkeypatch.setattr(remote, "POLL", 0)
    monkeypatch.setattr(remote, "PAUSE", 0)
    monkeypatch.setattr(remote, "BACKOFF", (0, 0, 0, 0))
    # What a run remembers goes in this test's folder, never the real config folder.
    monkeypatch.setattr(login, "credentials_path", lambda: tmp_path / "credentials.json")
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
    assert "may or may not have been queued" in " ".join(out.output.split())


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


def test_two_redeploys_in_a_row_still_end_with_the_result(platform):
    down = (503, "<html>offline</html>")
    platform.states = [
        run("running", [cell(status="running")]),
        down,
        down,
        run("interrupted", resume_on_start=True),
        run("queued"),
        down,
        run("running", [cell(status="running")]),
        run("succeeded", [cell(reward=0.5)]),
    ]
    out = invoke()
    said = flat(out)
    assert out.exit_code == 0, out.output
    assert said.count("Connection to the platform is back.") == 2
    assert "0.5000" in out.output and "d1 done" in said


def test_a_quiet_run_says_now_and_then_that_it_is_still_followed(platform, monkeypatch):
    monkeypatch.setattr(remote, "HEARTBEAT", 0)
    platform.states = [run("running", [cell(status="running")])] * 2 + [run("succeeded", [cell(reward=0.5)])]
    out = invoke()
    assert out.exit_code == 0
    assert "Still following: the run is running, 1/1 cells done." in flat(out)


def test_a_status_it_does_not_know_is_never_a_quiet_end(platform):
    platform.states = [run("running"), run("resuming\x1b[31m")]
    out = invoke()
    said = flat(out)
    assert out.exit_code == 1 and "\x1b" not in out.output
    assert "does not know how to follow" in said and "`openarena runs follow smoke/1`" in said


def test_a_cancelled_run_is_reported(platform):
    platform.states = [run("cancelled")]
    out = invoke()
    assert out.exit_code == 1 and "was cancelled on the platform" in out.output


def test_losing_the_platform_while_following_names_the_run_page(platform):
    platform.states = [(503, {"detail": "down"})]
    platform.submits = [(202, run())]
    out = invoke()
    assert out.exit_code == 1
    assert f"open {platform.url}/evaluations/smoke/1" in " ".join(out.output.split())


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
        and "`openarena runs follow smoke/1`" in flat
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
        ((405, {"detail": "Method Not Allowed"}), ["Remote runs are off on"]),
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


# -- when something goes wrong ---------------------------------------------------------------------------------------


def follow(*args):
    return CliRunner().invoke(cli, ["runs", "follow", *args])


def flat(out):
    return " ".join(out.output.split())


def test_a_run_can_be_followed_again_from_its_id(platform, tmp_path):
    platform.states = [
        run("running", [cell(status="running")]),
        run("succeeded", [cell(reward=0.5)]),
    ]
    out = follow("smoke/1", "--json", str(tmp_path / "r.json"))
    assert out.exit_code == 0, out.output
    assert f"Following smoke/1 at {platform.url}/evaluations/smoke/1" in flat(out)
    assert "m1 × d1 done reward 0.5000" in out.output and "0.5000" in out.output
    assert json.loads((tmp_path / "r.json").read_text())["run_id"] == "smoke/1"
    assert not platform.posts()


def test_following_a_run_that_failed_a_cell_exits_1(platform):
    platform.states = [run("succeeded", [cell(dataset="d2", status="failed", error="no key")])]
    out = follow("smoke/1")
    assert out.exit_code == 1 and "1 cell(s) failed: m1 × d2" in out.output


@pytest.mark.parametrize("bad", ["smoke", "smoke/x", "smoke/0", "/3"])
def test_a_run_id_is_name_slash_number(platform, bad):
    out = follow(bad)
    assert out.exit_code == 2 and "write it as NAME/N" in flat(out)
    assert not platform.seen


def test_following_a_run_the_platform_does_not_have_says_so(platform):
    out = follow("smoke/2")
    assert out.exit_code == 1
    assert "The platform has no run smoke/2: it was deleted, or the number is wrong." in flat(out)


def test_every_way_of_stopping_names_the_command_that_follows_again(platform):
    platform.states = [run("running"), (503, {"detail": "down"})]
    out = invoke()
    assert out.exit_code == 1
    assert (
        f"The run goes on there. Follow it again with `openarena runs follow smoke/1`, or open {platform.url}/evaluations/smoke/1."
        in flat(out)
    )


def test_a_submit_that_got_no_answer_is_asked_again_with_the_same_key_by_the_same_command(platform, monkeypatch):
    platform.submits = [("drop", None)]
    first = invoke()
    assert first.exit_code == 1
    assert "may or may not have been queued" in flat(first)
    assert "Run the same command again within 15 minutes" in flat(first)
    key = platform.posts()[0][2]["Idempotency-Key"]
    # The platform had made the run after all: the same command gets it, not a second one.
    platform.submits = [(200, run("succeeded", [cell(reward=0.5)]), {"Idempotency-Replayed": "true"})]
    second = invoke()
    assert second.exit_code == 0, second.output
    assert platform.posts()[-1][2]["Idempotency-Key"] == key
    assert "Asking again with the same key, so it makes at most one run" in flat(second)
    assert "Already queued by an earlier try of this command" in second.output
    # Answered, so forgotten: the next command is a new run with a new key.
    platform.submits = [(202, run())]
    invoke()
    assert platform.posts()[-1][2]["Idempotency-Key"] != key


def test_a_submit_that_got_a_500_keeps_its_key_too(platform):
    platform.submits = [(500, {"detail": "boom"})]
    out = invoke()
    assert out.exit_code == 1 and len(platform.posts()) == remote.ATTEMPTS
    assert "may or may not have been queued" in flat(out)
    platform.submits = [(202, run())]
    invoke()
    keys = [p[2]["Idempotency-Key"] for p in platform.posts()]
    assert len(set(keys[: remote.ATTEMPTS])) == 1 and keys[remote.ATTEMPTS] == keys[0]


def test_a_500_on_the_submit_is_tried_again_with_the_same_key(platform):
    platform.submits = [(500, {"detail": "boom"}), (202, run())]
    assert invoke().exit_code == 0
    keys = [p[2]["Idempotency-Key"] for p in platform.posts()]
    assert len(keys) == 2 and keys[0] == keys[1]


def test_a_remembered_key_is_dropped_after_fifteen_minutes(platform, monkeypatch):
    platform.submits = [("drop", None)]
    invoke()
    monkeypatch.setattr(remote, "REMEMBER", 0)
    platform.submits = [(202, run())]
    invoke()
    keys = [p[2]["Idempotency-Key"] for p in platform.posts()]
    assert keys[-1] != keys[0]


def test_a_refused_submit_does_not_leave_its_key_behind(platform):
    platform.submits = [(422, {"detail": "no such model"})]
    invoke()
    platform.submits = [(202, run())]
    invoke()
    keys = [p[2]["Idempotency-Key"] for p in platform.posts()]
    assert keys[0] != keys[1]


def test_a_redeploy_in_the_middle_of_following_is_waited_out_and_said(platform):
    platform.states = [
        run("running"),
        (503, {"detail": "down"}),
        (502, None),
        (503, "<html>offline</html>"),
        run("succeeded", [cell(reward=0.5)]),
    ]
    out = invoke()
    assert out.exit_code == 0, out.output
    said = flat(out)
    assert "Connection to the platform lost (the platform is down or being updated), trying again (1/4). The run goes on there." in said
    assert "Still no answer, trying again (2/4)." in said and "trying again (3/4)" in said
    assert "Connection to the platform is back." in said
    assert "0.5000" in out.output


def test_a_platform_that_stays_down_is_given_up_on_with_the_way_back(platform):
    platform.states = [run("running"), (503, "<html>offline</html>")]
    out = invoke()
    said = flat(out)
    assert out.exit_code == 1
    assert "answered with a web page, not the platform's API: the platform is down or being updated." in said
    assert "Gave up after about 1 minute." in said
    assert "Follow it again with `openarena runs follow smoke/1`" in said and f"open {platform.url}/evaluations/smoke/1" in said


def test_an_offline_page_on_the_submit_is_the_platform_being_down(platform):
    platform.submits = [(503, "<html>offline</html>")]
    out = invoke()
    assert out.exit_code == 1
    assert "web page, not the platform's API: the platform is down or being updated." in flat(out)
    assert "may or may not have been queued" in flat(out)


def test_a_platform_that_refuses_connections(platform, tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--remote"], env={"OPENARENA_URL": f"http://127.0.0.1:{port}"})
    assert out.exit_code == 1
    assert "127.0.0.1 refused the connection. The platform may be down or restarting, or the address or port is wrong" in flat(out)
    assert "Traceback" not in out.output


@pytest.mark.parametrize(
    ("error", "kind", "says"),
    [
        (socket.gaierror(-2, "Name or service not known"), "dns", "Could not find arena.example.com: the name does not resolve. Check the address"),
        (ConnectionRefusedError(111, "refused"), "refused", "arena.example.com refused the connection."),
        (TimeoutError("timed out"), "timeout", "arena.example.com did not answer in time."),
        (ssl.SSLCertVerificationError(1, "certificate verify failed"), "tls", "The security certificate of arena.example.com was not accepted. Behind a company proxy, point SSL_CERT_FILE"),
        (OSError("Tunnel connection failed: 403 Forbidden"), "proxy", "A proxy between you and the platform refused the connection. Check HTTPS_PROXY and HTTP_PROXY"),
        (ConnectionResetError(104, "reset"), "reset", "The connection to arena.example.com was cut off."),
        (http.client.RemoteDisconnected("closed"), "reset", "was cut off"),
        (OSError("something odd"), "other", "Could not reach https://arena.example.com: something odd"),
    ],
)
def test_network_failures_are_told_apart_and_said_in_plain_words(error, kind, says):
    wrapped = urllib.error.URLError(error) if kind in ("dns", "refused", "tls", "proxy", "other") else error
    assert login._kind(wrapped) == kind
    unreachable = login.Unreachable(f"Could not reach https://arena.example.com: {error}", kind)
    assert says in remote.unreachable(unreachable, "https://arena.example.com")


def test_a_slow_submit_says_the_platform_reads_datasets_first():
    slow = login.Unreachable("Could not reach x: timed out", "timeout")
    assert "reads the evaluation's datasets before it answers" in remote.unreachable(slow, "https://a.example", submit=True)
    assert "reads the evaluation" not in remote.unreachable(slow, "https://a.example")


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ((401, {"detail": "expired"}), ["The platform no longer accepts the API key: it expired or was revoked.", "Sign in again with `openarena login`", "then follow it again with `openarena runs follow smoke/1`", "The run goes on there."]),
        ((403, {"detail": "You may not look at runs."}), ["The API key may no longer look at this run (You may not look at runs.)", "`openarena whoami` shows its limit", "Follow it again with `openarena runs follow smoke/1`"]),
        ((404, {"detail": "No run named 'smoke/1'."}), ["The platform has no run smoke/1: it was deleted, or the number is wrong. There is nothing to follow."]),
        ((302, None, {"Location": "https://elsewhere.example/\x1b[31mx"}), ["redirected to https://elsewhere.example/[31mx; use that address instead.", "The run goes on there."]),
    ],
)
def test_what_the_platform_says_in_the_middle_of_following(platform, answer, says):
    platform.states = [run("running"), answer]
    out = invoke()
    assert out.exit_code == 1
    for text in says:
        assert text in flat(out)
    if answer[0] == 404:
        assert "The run goes on there" not in flat(out) and "Remote runs are off" not in flat(out)
    assert "Traceback" not in out.output and "\x1b" not in out.output


def test_a_redirect_on_the_submit_is_a_clean_message(platform):
    platform.submits = [(302, None, {"Location": "https://elsewhere.example/api/runs"})]
    out = invoke()
    assert out.exit_code == 1 and "redirected to https://elsewhere.example/api/runs; use that address instead." in flat(out)
    assert "Traceback" not in out.output


@pytest.mark.parametrize("answer", [(500, {"detail": "boom"}), (404, {"detail": "Not Found"}), (200, {"nothing": "useful"})])
def test_a_result_that_cannot_be_read_after_success_says_where_it_is(platform, answer):
    platform.result = answer
    out = invoke()
    said = flat(out)
    assert out.exit_code == 1
    assert "The run is done, but its result could not be read:" in said
    assert f"Read it at {platform.url}/evaluations/smoke/1, or try `openarena runs follow smoke/1` again later." in said


def test_a_key_that_expires_within_a_day_is_warned_about_before_the_run(platform, monkeypatch):
    from datetime import UTC, datetime, timedelta

    def current(expires):
        return lambda: login.Credentials(platform.url, SECRET, expires.isoformat())

    soon = datetime.now(UTC) + timedelta(hours=5)
    monkeypatch.setattr(login, "current", current(soon))
    warned = invoke()
    assert warned.exit_code == 0, warned.output
    assert "This API key expires" in flat(warned) and "a run that outlasts it cannot be followed" in flat(warned)
    assert "`openarena runs follow`" in flat(warned)
    monkeypatch.setattr(login, "current", current(datetime.now(UTC) + timedelta(days=30)))
    assert "outlasts it" not in flat(invoke())


def test_ctrl_c_while_the_submit_is_unanswered_says_how_not_to_make_a_second_run(platform, monkeypatch):
    def interrupt(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(remote.signin, "exchange", interrupt)
    out = invoke()
    assert out.exit_code == 130
    assert "may have been queued. Run the same command again within 15 minutes" in flat(out)


def test_a_pending_file_edited_by_hand_is_not_a_crash(platform, tmp_path):
    (tmp_path / "pending-runs.json").write_text(json.dumps({f"{platform.url}|smoke": {"key": "k", "at": "soon"}, "x": 3}))
    out = invoke()
    assert out.exit_code == 0, out.output
    (tmp_path / "pending-runs.json").write_text("not json")
    assert invoke().exit_code == 0


# -- what the platform sends is data (the security audit's low findings) ---------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "https://arena.example.com@evil.example",
        "https://arena.example.com\uff20evil.example",
        "https://user:pw@arena.example.com",
        "https://arena.example.com\\@evil.example",
    ],
)
def test_an_address_with_a_user_name_in_it_is_refused(platform, monkeypatch, address):
    with pytest.raises(login.LoginError, match="user name or password|is not an address"):
        login.clean_url(address)
    monkeypatch.setenv("OPENARENA_URL", address)
    out = invoke()
    assert out.exit_code == 1 and ("user name or password" in flat(out) or "is not an address" in flat(out))
    assert not platform.seen and SECRET not in out.output


def test_json_holds_what_the_platform_sent_and_the_terminal_does_not(platform, tmp_path):
    odd = "line one\nline two\x1b[31m " + "x" * 400
    platform.result = (200, {**result(), "note": odd})
    out = invoke("--json", str(tmp_path / "out.json"))
    assert out.exit_code == 0, out.output
    assert json.loads((tmp_path / "out.json").read_text())["note"] == odd
    assert "\x1b" not in out.output
    platform.plan = (200, {**PLAN, "note": odd})
    out = invoke("--dry-run", "--json", str(tmp_path / "plan.json"))
    assert out.exit_code == 0, out.output
    assert json.loads((tmp_path / "plan.json").read_text())["note"] == odd


def test_a_plan_value_is_never_read_as_markup(platform):
    link = "[link=https://evil.example]click[/link][bold]"
    platform.plan = (
        200,
        {
            **PLAN,
            "cells": link,
            "datasets": [{"name": "d1", "type": "hf", "rows": link, "reward": "exact"}],
        },
    )
    out = invoke("--dry-run")
    assert out.exit_code == 0, out.output
    assert out.output.count("[link=https://evil.example]click[/link]") == 2
    platform.result = (200, result(model=link))
    platform.submits = [(202, run())]
    platform.states = [run("succeeded", [cell(model=link, reward=0.5)])]
    followed = invoke()
    assert "[link=https://evil.example]click[/link]" in followed.output


def test_what_the_platform_says_in_a_login_answer_is_cleaned():
    assert login._detail({"detail": "no\x1b[31m\x9b way\n"}, 403) == "no[31m way"


def test_the_pending_file_is_private_and_a_stored_key_must_be_one_this_code_made(
    platform, tmp_path
):
    import os
    import stat

    pending = tmp_path / "pending-runs.json"
    platform.submits = [("drop", None), ("drop", None), ("drop", None)]
    assert invoke().exit_code == 1  # no answer: the key is kept for the next command
    assert json.loads(pending.read_text())
    if os.name == "posix":
        assert stat.S_IMODE(pending.stat().st_mode) == 0o600
    pending.write_text(
        json.dumps(
            {f"{platform.url}|smoke": {"key": "ab\r\nX-Evil: 1", "at": __import__("time").time()}}
        )
    )
    platform.submits = [(202, run())]
    out = invoke()
    assert out.exit_code == 0, out.output
    headers = platform.posts()[-1][2]
    assert len(headers["Idempotency-Key"]) == 32 and "X-Evil" not in headers


def test_a_result_value_that_is_not_a_number_is_shown_as_text(platform):
    odd = result()
    odd["rows"][0]["value"] = "[bold]high\x1b[31m"
    platform.result = (200, odd)
    out = invoke()
    assert out.exit_code == 0, out.output
    assert "[bold]high[31m" in out.output and "\x1b" not in out.output and "Traceback" not in out.output


# -- which workspace ---------------------------------------------------------------------------------------------------

NO_WORKSPACE = {"detail": "No workspace named 'nope'.", "hint": "It may have been deleted.", "raw": "nope"}


def workspaces_sent(platform):
    return {s[2].get("X-Arena-Workspace") for s in platform.seen}


def test_every_call_names_the_workspace_default_when_none_is_chosen(platform):
    assert invoke().exit_code == 0
    assert len(platform.seen) >= 3 and workspaces_sent(platform) == {"default"}


def test_the_workspace_flag_goes_on_every_call_and_beside_the_address(platform):
    out = invoke("--workspace", "research")
    assert out.exit_code == 0, out.output
    assert workspaces_sent(platform) == {"research"}
    flat_out = flat(out)
    assert f"at {platform.url}/evaluations/smoke/1 (workspace research: choose it in the web app's sidebar" in flat_out
    assert "`openarena runs follow smoke/1 --workspace research` follows it again" in flat_out


def test_the_default_workspace_adds_nothing_to_the_address(platform):
    out = invoke("--workspace", "default")
    assert "(workspace" not in out.output and "--workspace" not in flat(out).split("Following it.")[1]


def test_a_dry_run_and_runs_follow_take_the_workspace_too(platform):
    assert invoke("--dry-run", "--workspace", "research").exit_code == 0
    assert follow("smoke/1", "--workspace", "research").exit_code == 0
    assert workspaces_sent(platform) == {"research"}


def test_flag_beats_environment_beats_the_saved_choice_beats_default(monkeypatch):
    choose = login.choose_workspace
    assert choose(None, None) == ("default", "default")
    assert choose(None, "saved-one") == ("saved-one", "saved")
    monkeypatch.setenv(login.ENV_WORKSPACE, "from-env")
    assert choose(None, "saved-one") == ("from-env", "env")
    assert choose("from-flag", "saved-one") == ("from-flag", "flag")
    monkeypatch.setenv(login.ENV_WORKSPACE, "  ")  # blank is none
    assert choose("", "saved-one") == ("saved-one", "saved")


def test_the_environment_and_the_saved_choice_reach_the_platform(platform, monkeypatch):
    monkeypatch.setenv(login.ENV_WORKSPACE, "research")
    assert invoke().exit_code == 0
    assert workspaces_sent(platform) == {"research"}
    platform.seen.clear()
    monkeypatch.delenv(login.ENV_WORKSPACE)
    monkeypatch.setattr(login, "current", lambda: login.Credentials(platform.url, SECRET, workspace="kept"))
    invoke()
    assert workspaces_sent(platform) == {"kept"}
    platform.seen.clear()
    invoke("--workspace", "flagged")
    assert workspaces_sent(platform) == {"flagged"}


@pytest.mark.parametrize("name", ["a b", "../x", "-x", "x" * 65, "x\x1b[31m", "é", "a\nb"])
def test_a_name_the_platform_would_not_accept_is_refused_before_any_call(platform, monkeypatch, name):
    out = invoke("--workspace", name)
    assert out.exit_code == 1 and "is not a workspace name" in flat(out) and "(from --workspace)" in flat(out)
    assert "\x1b" not in out.output and not platform.seen
    monkeypatch.setenv(login.ENV_WORKSPACE, name)
    out = invoke()
    assert out.exit_code == 1 and f"(from {login.ENV_WORKSPACE})" in flat(out) and not platform.seen


def test_a_saved_name_edited_into_something_else_is_refused_too(platform, monkeypatch):
    monkeypatch.setattr(login, "current", lambda: login.Credentials(platform.url, SECRET, workspace="x y"))
    out = invoke()
    assert out.exit_code == 1 and "(from the saved sign-in)" in flat(out) and not platform.seen


def test_a_local_run_has_no_workspace(platform):
    out = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--workspace", "x"])
    assert out.exit_code == 2 and "--workspace goes with --remote" in out.output


def test_the_replay_key_is_per_workspace(platform, tmp_path):
    pending = tmp_path / "pending-runs.json"
    platform.submits = [("drop", None)]
    assert invoke("--workspace", "research").exit_code == 1
    kept = json.loads(pending.read_text())
    assert list(kept) == [f"{platform.url}|research|smoke"]
    key = kept[f"{platform.url}|research|smoke"]["key"]
    platform.submits = [(202, run())]
    out = invoke()  # default: another workspace, so another key and no replay
    assert out.exit_code == 0 and "Asking again" not in out.output
    assert platform.posts()[-1][2]["Idempotency-Key"] != key
    out = invoke("--workspace", "research")
    assert "Asking again with the same key" in out.output
    assert platform.posts()[-1][2]["Idempotency-Key"] == key


def test_a_workspace_the_platform_does_not_have_says_how_to_find_one(platform):
    platform.submits = [(404, NO_WORKSPACE)]
    out = invoke("--workspace", "nope")
    assert out.exit_code == 1
    said = flat(out)
    assert "There is no workspace 'nope' on" in said and "`openarena workspaces` lists the ones you can use" in said
    assert "Remote runs are off" not in said
    platform.plan = (404, NO_WORKSPACE)
    assert "There is no workspace 'nope'" in flat(invoke("--dry-run", "--workspace", "nope"))
    platform.states = [(404, NO_WORKSPACE)]
    platform.submits = [(202, run())]
    out = invoke("--workspace", "nope")
    assert out.exit_code == 1 and "There is no workspace 'nope'" in flat(out) and "no run smoke/1" not in flat(out)


def test_the_command_that_follows_a_run_again_carries_the_workspace(platform):
    platform.states = [run("running", [cell(status="running")]), (401, {"detail": "no"})]
    out = invoke("--workspace", "research")
    said = flat(out)
    assert out.exit_code == 1 and "then follow it again with `openarena runs follow smoke/1 --workspace research`" in said
    assert "(the run is in workspace `research`: choose it in the web app's sidebar first)" in said


def test_workspaces_lists_the_organisations_and_marks_the_one_in_use(platform):
    out = CliRunner().invoke(cli, ["workspaces", "--workspace", "research"])
    assert out.exit_code == 0, out.output
    rows = [line for line in out.output.splitlines() if "default" in line or "research" in line]
    assert any("default" in r and "→" not in r and "4" in r for r in rows)
    assert any("research" in r and "→" in r for r in rows)
    assert "/srv" not in out.output and "Commands use research" in flat(out)
    assert workspaces_sent(platform) == {"research"}


def test_workspaces_says_when_the_one_in_use_is_not_there(platform):
    out = CliRunner().invoke(cli, ["workspaces", "--workspace", "nope"])
    assert out.exit_code == 0 and "There is no workspace 'nope'" in flat(out)


def test_workspaces_is_cleaned_and_never_a_traceback(platform):
    platform.workspaces = (200, {"workspaces": [{"name": "r[link=https://evil.example]x[/link]\x1b[31m", "datasets": "many"}, 3, {"name": 4}]})
    out = CliRunner().invoke(cli, ["workspaces"])
    assert out.exit_code == 0, out.output
    assert "\x1b" not in out.output and "[link=https://evil.example]x[/link]" in out.output
    for answer, said in (((403, {"detail": "no"}), "does not allow this"), ((200, {"nope": 1}), "not a list of workspaces"), ((500, None), "not answering properly")):
        platform.workspaces = answer
        bad = CliRunner().invoke(cli, ["workspaces"])
        assert bad.exit_code == 1 and said in flat(bad) and "Traceback" not in bad.output
