# License Apache 2.0: (c) 2026 Atena-Reply

"""A Harbor task's MCP servers are probed from inside the sandbox before the agent starts: a dead one fails the cell, named."""

import asyncio
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from openarena import harbor_mcp
from openarena.harbor_mcp import McpServerUnreachable, check_servers, task_servers

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("curl") is None,
    reason="the probe is a POSIX shell command that runs curl",
)


class Sandbox:
    """A sandbox that is this machine: `exec` runs the probe in `sh`, as Harbor runs it in a container."""

    async def exec(self, command, timeout_sec=None):
        done = subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, timeout=timeout_sec
        )
        return SimpleNamespace(
            stdout=done.stdout, stderr=done.stderr, return_code=done.returncode
        )


@pytest.fixture
def mcp_http():
    """A server answering every request with the status the test sets (`.status`), on a port of its own."""
    seen = {"status": 200, "methods": []}

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            seen["methods"].append(self.command)
            self.send_response(seen["status"])
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen["url"] = f"http://127.0.0.1:{server.server_port}/mcp"
    yield seen
    server.shutdown()


def http(url, transport="streamable-http", headers=None, name="store"):
    return SimpleNamespace(
        name=name,
        transport=transport,
        url=url,
        command=None,
        args=[],
        headers=headers or {},
    )


def stdio(command, name="tools"):
    return SimpleNamespace(
        name=name, transport="stdio", url=None, command=command, args=[], headers={}
    )


def check(*servers):
    asyncio.run(check_servers(Sandbox(), list(servers)))


def test_a_server_that_answers_passes_and_is_asked_the_way_its_transport_asks(mcp_http):
    check(http(mcp_http["url"]), http(mcp_http["url"], transport="sse"), stdio("sh"))
    assert mcp_http["methods"] == ["POST", "GET"]


def test_a_url_nothing_listens_on_fails_the_cell_with_the_server_named_and_the_reason():
    # What a `localhost` URL is from a sandbox that is not the arena's machine: the port is closed there.
    with pytest.raises(
        McpServerUnreachable,
        match=r"'store' \(streamable-http http://127\.0\.0\.1:9/mcp\): .*(Failed to connect|refused)",
    ):
        check(http("http://127.0.0.1:9/mcp"))


def test_a_path_nothing_serves_and_a_server_that_wants_a_key_are_told_apart(mcp_http):
    mcp_http["status"] = 404
    with pytest.raises(
        McpServerUnreachable, match="HTTP 404: nothing serves MCP at that path"
    ):
        check(http(mcp_http["url"]))
    mcp_http["status"] = 401
    with pytest.raises(
        McpServerUnreachable,
        match="HTTP 401: it wants credentials the task does not give",
    ):
        check(http(mcp_http["url"]))
    # The headers are the agent's to send, not the probe's: a 401 to a probe that sent none is not a dead server.
    check(http(mcp_http["url"], headers={"Authorization": "Bearer ${TOKEN}"}))
    mcp_http["status"] = 502
    with pytest.raises(McpServerUnreachable, match="HTTP 502"):
        check(http(mcp_http["url"], headers={"Authorization": "Bearer ${TOKEN}"}))
    # A server judging the probe's request (its Host, its protocol version, its method) is there, and passes.
    for status in (400, 405, 406, 415, 421):
        mcp_http["status"] = status
        check(http(mcp_http["url"]))


def test_a_stdio_command_the_image_lacks_fails_the_cell():
    with pytest.raises(
        McpServerUnreachable,
        match=r"'tools' \(stdio no-such-server-binary\): its command `no-such-server-binary` is not in",
    ):
        check(stdio("no-such-server-binary"))


def test_the_failure_does_not_echo_a_users_key_in_the_url():
    with pytest.raises(McpServerUnreachable) as raised:
        check(http("http://user:secret@127.0.0.1:9/mcp?api_key=hunter2"))
    assert "hunter2" not in str(raised.value) and "secret" not in str(raised.value)
    assert "http://127.0.0.1:9/mcp" in str(raised.value)


def test_a_cell_whose_server_is_dead_fails_with_the_reason_and_scores_nothing(tmp_path):
    from openarena.programs.harbor_program import prediction

    failure = SimpleNamespace(exception_type="McpServerUnreachable", exception_message="MCP server 'store' (streamable-http http://a/mcp): refused. The agent would run without its tools")
    result = SimpleNamespace(exception_info=failure, agent_result=None)
    # The agent never ran, so there is no trajectory: the row raises, which `_trial` records as a failed trial, whose error is this.
    with pytest.raises(ValueError, match="left no trajectory: McpServerUnreachable: MCP server 'store'"):
        prediction(tmp_path, result)


def test_a_probe_that_never_finishes_names_the_server_instead_of_raising_its_own_error():
    class Hangs:
        async def exec(self, command, timeout_sec=None):
            raise TimeoutError

    with pytest.raises(McpServerUnreachable, match=r"'store' \(streamable-http http://a/mcp\): the sandbox's probe did not finish within 15 s \(TimeoutError\)"):
        asyncio.run(check_servers(Hangs(), [http("http://a/mcp")]))


def test_odd_urls_are_still_named():
    assert harbor_mcp._shown("http://[::1]:8000/mcp?k=1") == "http://[::1]:8000/mcp"
    assert harbor_mcp._shown("http://h:99999/mcp") == "(an address that does not parse)"
    assert harbor_mcp._shown("mcp") == "://"


def test_every_dead_server_is_named_in_one_failure(mcp_http):
    with pytest.raises(McpServerUnreachable) as raised:
        check(
            http("http://127.0.0.1:9/mcp", name="one"),
            http(mcp_http["url"], name="alive"),
            stdio("no-such-server-binary", name="two"),
        )
    message = str(raised.value)
    assert "'one'" in message and "'two'" in message and "'alive'" not in message
    assert "not `localhost`" in message


@pytest.mark.skipif(shutil.which("python3") is None, reason="needs python3 for the fallback probe")
def test_an_image_with_python_and_no_curl_is_probed_by_python(mcp_http):
    class NoCurl(Sandbox):
        async def exec(self, command, timeout_sec=None):
            return await super().exec(command.replace("command -v curl", "command -v no-such-curl"), timeout_sec)

    asyncio.run(check_servers(NoCurl(), [http(mcp_http["url"]), http(mcp_http["url"], transport="sse")]))
    assert mcp_http["methods"] == ["POST", "GET"]
    mcp_http["status"] = 404
    with pytest.raises(McpServerUnreachable, match="HTTP 404"):
        asyncio.run(check_servers(NoCurl(), [http(mcp_http["url"])]))
    with pytest.raises(McpServerUnreachable, match="refused"):
        asyncio.run(check_servers(NoCurl(), [http("http://127.0.0.1:9/mcp")]))


def test_a_provider_that_returns_both_streams_as_one_still_gives_the_reason():
    class Merged:
        async def exec(self, command, timeout_sec=None):
            return SimpleNamespace(stdout="<urlopen error [Errno 111] Connection refused>", stderr=None, return_code=1)

    with pytest.raises(McpServerUnreachable, match="Connection refused"):
        asyncio.run(check_servers(Merged(), [http("http://127.0.0.1:9/mcp")]))


def test_an_image_without_curl_cannot_say_so_the_server_passes():
    class NoCurl:
        async def exec(self, command, timeout_sec=None):
            return SimpleNamespace(
                stdout="", stderr="", return_code=harbor_mcp.NO_CLIENT
            )

    asyncio.run(check_servers(NoCurl(), [http("http://127.0.0.1:9/mcp")]))


def test_a_tasks_servers_are_read_from_its_task_toml(tmp_path):
    assert task_servers(tmp_path) == []
    (tmp_path / "task.toml").write_text(
        '[environment]\ndocker_image = "x"\n\n[[environment.mcp_servers]]\nname = "store"\ntransport = "streamable-http"\nurl = "http://a/mcp"\n'
    )
    assert [(s.name, s.transport, s.url) for s in task_servers(tmp_path)] == [
        ("store", "streamable-http", "http://a/mcp")
    ]


def test_run_trial_checks_the_servers_before_the_agent_starts(monkeypatch, tmp_path):
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial

    from openarena.programs import harbor_program

    (tmp_path / "task").mkdir()
    (tmp_path / "task" / "task.toml").write_text(
        '[environment]\ndocker_image = "x"\n\n[[environment.mcp_servers]]\nname = "store"\ntransport = "streamable-http"\nurl = "http://127.0.0.1:9/mcp"\n'
    )

    class Fake:
        hooks = {}
        agent_environment = Sandbox()

        def add_hook(self, event, hook):
            self.hooks[event] = hook

        async def run(self):
            # Harbor's order: the hook, then the agent. A hook that raises is the trial's recorded exception.
            await self.hooks[TrialEvent.AGENT_START](None)

    async def create(config):
        return Fake()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    with pytest.raises(McpServerUnreachable, match="'store'"):
        asyncio.run(
            harbor_program.run_trial(
                tmp_path / "task",
                tmp_path / "trials",
                "t1",
                "terminus-2",
                "openai/gpt-4o",
                provider="docker",
            )
        )
