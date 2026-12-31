# License Apache 2.0: (c) 2026 Atena-Reply

"""The model calls of a sandboxed agent, recorded on the way to its provider (ABC-421). A fake provider on this machine."""

import asyncio
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import NetworkMode
from harbor.trial.hooks import TrialEvent

from openarena import harbor_agents, harbor_recorder, recorder
from openarena.harbor_recorder import with_calls
from openarena.lookups import prices
from openarena.programs import harbor_program
from test_harbor_window import _row, _tasks, _trajectory

MODEL = "openrouter/acme/main"


def sse(*events):
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"


# What the fake provider answers on each path: (content type, body).
CHAT = {"model": "acme/main", "usage": {"prompt_tokens": 100, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 40}, "completion_tokens_details": {"reasoning_tokens": 20}, "cost": 0.5}}
ANSWERS = {
    "/v1/chat/completions": ("application/json", json.dumps(CHAT).encode()),
    "/stream/chat/completions": ("text/event-stream", sse({"choices": [{"delta": {}}]}, CHAT)),
    "/v1/responses": ("text/event-stream", sse({"type": "response.completed", "response": {"model": "gpt-x", "usage": {
        "input_tokens": 200, "output_tokens": 50, "input_tokens_details": {"cached_tokens": 60}, "output_tokens_details": {"reasoning_tokens": 10}}}})),
    "/v1/messages": ("text/event-stream", sse(
        {"type": "message_start", "message": {"model": "claude-x", "usage": {"input_tokens": 10, "cache_read_input_tokens": 70, "cache_creation_input_tokens": 5, "output_tokens": 1}}},
        {"type": "message_delta", "usage": {"output_tokens": 25}})),
    "/v1beta/models/gemini-x:generateContent": ("application/json", json.dumps({"modelVersion": "gemini-x", "usageMetadata": {
        "promptTokenCount": 80, "cachedContentTokenCount": 8, "candidatesTokenCount": 12, "thoughtsTokenCount": 4}}).encode()),
    "/v1/messages/count_tokens": ("application/json", b'{"input_tokens": 9}'),
    "/cut/chat/completions": ("application/json", b'{"model": "acme/main"'),
    "/held/chat/completions": ("text/event-stream", sse(CHAT)),  # its closing chunk waits for `.release`
}


@pytest.fixture
def provider():
    """A provider on this machine; `.seen` is what reached it: (path, headers, body)."""
    seen, headers, release = [], [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            headers.append(self.headers)
            seen.append((self.path, dict(self.headers), body, self.client_address))
            path = self.path.split("?")[0]
            if path.startswith("/drop/"):  # takes the request, then gone without a word
                self.close_connection = True
                return
            kind, answer = ANSWERS[path]
            self.send_response(200)
            self.send_header("Content-Type", kind)
            if path.startswith("/cut/"):  # a size declared and not sent, then gone
                self.send_header("Content-Length", str(len(answer) + 100))
                self.close_connection = True
            elif kind == "text/event-stream":
                self.send_header("Transfer-Encoding", "chunked")
                answer = b"%x\r\n%s\r\n" % (len(answer), answer)
                if path.startswith("/held/"):
                    self.end_headers()
                    self.wfile.write(answer)
                    release.wait(10)
                    self.wfile.write(b"0\r\n\r\n")
                    return
                answer += b"0\r\n\r\n"
            else:
                self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def do_GET(self):
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.release = release
    server.seen, server.headers, server.url = seen, headers, f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def recording(upstream: str, log: Path):
    server = recorder.Server(upstream, 0, str(log))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def answered(path: Path, count: int) -> list[dict]:
    """The log's lines once it holds `count` answers: a line is written after its answer is passed on."""
    end = time.time() + 5
    while (not path.is_file() or sum("status" in line for line in lines(path)) < count) and time.time() < end:
        time.sleep(0.01)
    return lines(path)


def test_the_recorder_passes_a_call_on_unchanged_and_writes_what_it_used(provider, tmp_path):
    log = tmp_path / "model-calls.jsonl"
    server = recording(provider.url, log)
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    body = b'{"model": "acme/main",  "temperature": 0.3, "max_tokens": 7}'
    got = []
    for path in ANSWERS:
        if path.startswith(("/cut/", "/held/")):
            continue
        asked = b"{}" if "gemini" in path else body
        connection.request("POST", path + "?key=secret-in-the-query", asked, {"Authorization": "Bearer secret-in-a-header", "Content-Type": "application/json"})
        answer = connection.getresponse()
        assert (answer.status, answer.getheader(recorder.MARK), answer.read()) == (200, "1", ANSWERS[path][1])
        sent = provider.seen[-1]
        assert (sent[0], sent[2], sent[1]["Authorization"], sent[1]["Host"]) == (
            path + "?key=secret-in-the-query", asked, "Bearer secret-in-a-header", provider.url.removeprefix("http://"))
        got.append(sent[3])
    assert len(set(got)) == 1  # the connection to the provider is kept between calls
    log_lines = answered(log, 5)
    sent = [c for c in log_lines if "status" not in c]
    assert {c["path"] for c in sent} <= set(recorder.CALLS)  # the endpoint alone: a path can carry a token
    calls = dict(zip([p for p in ANSWERS if not p.startswith(("/cut/", "/held/")) and "count" not in p], sent))
    said = {c["id"]: c for c in log_lines if "status" in c}
    usage = {path: {k: v for k, v in said[call["id"]].items() if k not in ("id", "status", "seconds", "served")} for path, call in calls.items()}
    assert usage == {
        "/v1/chat/completions": {"input": 100, "cached": 40, "output": 30, "reasoning": 20, "cost": 0.5},
        "/stream/chat/completions": {"input": 100, "cached": 40, "output": 30, "reasoning": 20, "cost": 0.5},
        "/v1/responses": {"input": 200, "cached": 60, "output": 50, "reasoning": 10},
        "/v1/messages": {"input": 85, "cached": 70, "written": 5, "output": 25},
        "/v1beta/models/gemini-x:generateContent": {"input": 80, "cached": 8, "output": 16, "reasoning": 4},
    }  # counting tokens is no call
    assert (calls["/v1/chat/completions"]["model"], calls["/v1beta/models/gemini-x:generateContent"]["model"]) == ("acme/main", "gemini-x")
    assert "secret" not in log.read_text() and "temperature" not in log.read_text()
    server.shutdown()


def test_a_cut_answer_is_marked_and_a_provider_out_of_reach_answers_502(provider, tmp_path):
    log = tmp_path / "model-calls.jsonl"
    server = recording(provider.url, log)
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    connection.request("POST", "/cut/chat/completions", b"{}")
    with pytest.raises(http.client.IncompleteRead):
        connection.getresponse().read()
    assert answered(log, 1)[-1]["cut"] is True
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    connection.request("POST", "/drop/chat/completions", b"{}")
    assert connection.getresponse().status == 502
    time.sleep(0.3)
    assert "status" not in lines(log)[-1]  # the provider had it: no answer, so the trial is partial
    server.shutdown()

    gone = recording("http://127.0.0.1:1", log)
    connection = http.client.HTTPConnection("127.0.0.1", gone.server_address[1], timeout=20)
    connection.request("POST", "/v1/chat/completions", b"{}")
    answer = connection.getresponse()
    assert (answer.status, answer.getheader(recorder.MARK)) == (502, None)
    assert answered(log, 2)[-1]["status"] == 502  # never left: refused, nothing billed
    gone.shutdown()


def test_a_client_gone_once_it_has_the_whole_stream_cuts_nothing(provider, tmp_path):
    log = tmp_path / "model-calls.jsonl"
    server = recording(provider.url, log)
    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=20) as client:
        client.sendall(b"POST /held/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
        got = b""
        while b"[DONE]" not in got:
            got += client.recv(65536)
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # a reset: the next write to it fails
    time.sleep(0.2)
    provider.release.set()
    line = answered(log, 1)[-1]
    assert (line["input"], "cut" in line) == (100, False)
    server.shutdown()


def test_a_log_that_cannot_be_written_costs_no_call_and_a_header_sent_twice_stays_two(provider, tmp_path):
    server = recording(provider.url, tmp_path / "no" / "such" / "folder")
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    connection.putrequest("POST", "/v1/chat/completions")
    for name, value in (("X-Beta", "one"), ("X-Beta", "two"), ("Content-Length", "2")):
        connection.putheader(name, value)
    connection.endheaders(b"{}")
    assert connection.getresponse().read() == ANSWERS["/v1/chat/completions"][1]
    assert provider.headers[-1].get_all("X-Beta") == ["one", "two"]
    server.shutdown()


def test_the_probe_says_reached_only_through_a_recorder_that_reaches_the_provider(provider, tmp_path):
    def probe(url):
        return subprocess.run([sys.executable, "-c", harbor_recorder.PROBE, url], capture_output=True, text=True, timeout=60).stdout.strip()

    server = recording(provider.url, tmp_path / "log")
    assert probe(f"http://127.0.0.1:{server.server_address[1]}/models") == "reached"  # 401 is the provider's answer
    assert probe(f"{provider.url}/models") == "not through the recorder"  # something else on the port
    server.shutdown()


@pytest.fixture(autouse=True)
def price(monkeypatch):
    table = {MODEL: prices.Price(1e-6, 2e-6, "litellm", 1e-7), "openrouter/acme/small": prices.Price(1e-7, 2e-7, "litellm", 1e-8)}
    monkeypatch.setattr(prices, "model_price", table.get)
    monkeypatch.setattr(harbor_agents, "_PRICES", {})


def call(n, model="acme/main", status=200, **usage):
    """The two lines of one recorded call; `status` None for one with no answer."""
    sent = {"id": str(n), "path": "/api/v1/chat/completions", "model": model}
    return [sent] if status is None else [sent, {"id": str(n), "status": status, **usage}]


def written(tmp_path, *calls, ours=True) -> Path:
    (tmp_path / "agent").mkdir(parents=True, exist_ok=True)
    if ours:
        (tmp_path / harbor_recorder.RECORDED).touch()
    (tmp_path / "agent" / harbor_recorder.LOG).write_text("".join(json.dumps(line) + "\n" for c in calls for line in c) + '{"torn')
    return tmp_path


AGENT = {"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.001}


def test_a_trials_line_is_the_sum_of_its_calls_by_model(tmp_path):
    folder = written(
        tmp_path,
        call(0, input=1000, cached=100, output=300, reasoning=200, cost=0.25),
        call(1, model="acme/small", input=50, output=10),
        call(2, status=429),
    )
    line = with_calls(AGENT, folder, MODEL)
    assert line == {
        "calls": 2, "input_tokens": 1050, "cached_tokens": 100, "output_tokens": 310, "reasoning_tokens": 200,
        "cost_usd": pytest.approx(0.25 + 50e-7 + 10 * 2e-7), "cost_source": "mixed", "usage_source": "calls",
        "models": {
            MODEL: {"calls": 1, "input_tokens": 1000, "cached_tokens": 100, "output_tokens": 300, "reasoning_tokens": 200, "cost_usd": 0.25},
            "openrouter/acme/small": {"calls": 1, "input_tokens": 50, "cached_tokens": 0, "output_tokens": 10, "reasoning_tokens": 0, "cost_usd": pytest.approx(70e-7)},
        },
        "agent_usage": AGENT,
    }


@pytest.mark.parametrize(
    ("calls", "said", "line"),
    [
        # A charge of 0 is a charge.
        ([call(0, input=1000, output=100, cost=0.0)], AGENT, {"cost_usd": 0.0, "cost_source": "charged", "usage_source": "calls"}),
        # A model with no price and no charge: unknown, never 0, and never the agent's.
        ([call(0, input=1000, output=100), call(1, model="acme/unpriced", input=1, output=1)], AGENT, {"cost_usd": None, "cost_source": None, "usage_source": "calls"}),
        # A call with no answer, one answered without usage, a cut one: partial, each figure the larger.
        ([call(0, input=10, output=1, cost=0.5), call(1, status=None)], AGENT, {"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.5, "usage_source": "partial"}),
        ([call(0, input=2000, output=200, cost=0.5), call(1)], AGENT, {"input_tokens": 2000, "output_tokens": 200, "calls": 2, "usage_source": "partial"}),
        ([call(0, input=2000, output=200, cost=0.0001, cut=True)], AGENT, {"cost_usd": 0.001, "cost_source": None, "usage_source": "partial"}),
        # The agent counted more than the recorder saw.
        ([call(0, input=999, output=100, cost=0.5)], AGENT, {"input_tokens": 1000, "usage_source": "partial"}),
        # Nothing of the calls' to show: the agent's figures.
        ([call(0, status=None)], AGENT, {**AGENT, "usage_source": "partial"}),
        ([call(0, status=401)], AGENT, {**AGENT, "usage_source": "agent"}),
        ([call(0, status=None)], {}, {"cost_usd": None, "usage_source": "partial"}),
        ([], AGENT, {**AGENT, "usage_source": "agent"}),
        ([], {}, {}),
    ],
)
def test_what_a_line_says_when_the_calls_do_not_tell_it_all(tmp_path, calls, said, line):
    got = with_calls(said, written(tmp_path, *calls), MODEL)
    if not line:
        assert got == {}
    assert {key: got.get(key) for key in line} == line


def test_a_log_the_recorder_was_not_started_for_is_not_read(tmp_path):
    folder = written(tmp_path, call(0, input=0, output=0, cost=0.0), ours=False)  # the sandbox's own writing
    assert with_calls(AGENT, folder, MODEL) == {**AGENT, "usage_source": "agent"}


def test_a_log_nothing_can_read_leaves_the_agents_figures(tmp_path):
    folder = written(tmp_path, [{"no": "id"}])
    assert with_calls(AGENT, folder, MODEL) == {**AGENT, "usage_source": "agent"}


def test_a_trial_whose_agent_never_ran_reads_no_log(tmp_path):
    """Nothing to read, and no time spent looking: rate-limited rows retry in the order their trials were booked."""
    folder = written(tmp_path, call(0, input=1000, output=100, cost=0.5))
    assert harbor_program.trial_usage(SimpleNamespace(agent_result=None), MODEL, folder) == {}


class Sandbox:
    """A trial's environment: records what runs; the probe answers `said`."""

    def __init__(self, said="reached"):
        self.said, self.ran, self.uploaded = said, [], []

    async def upload_file(self, source, target):
        self.uploaded.append((Path(source).name, target))

    async def exec(self, command, env=None, timeout_sec=None, **kwargs):
        self.ran.append(command)
        return SimpleNamespace(stdout=self.said if command.startswith("python3 -c") else "", stderr="")


class Trial:
    def __init__(self, sandbox, network=NetworkMode.PUBLIC, upstream="https://openrouter.ai/api/v1", configurable=True, steps=None, trial_dir=None):
        connection = SimpleNamespace(inference_base_url=upstream, can_configure_base_url=configurable)
        self.agent = SimpleNamespace(_base_url=None, model_connection=connection, extra_env={"A": "1"})
        self.task = SimpleNamespace(config=SimpleNamespace(steps=steps))
        self.agent_environment = sandbox
        self.paths = SimpleNamespace(trial_dir=trial_dir)
        self._network_plan = lambda step: SimpleNamespace(agent_phase=SimpleNamespace(network_mode=network))
        self.hooks = {}

    def add_hook(self, event, hook):
        self.hooks[event] = hook


def ran(trial):
    """The address the agent has while it runs, and after."""
    harbor_recorder.record(trial, "opencode", MODEL)
    asyncio.run(trial.hooks[TrialEvent.AGENT_START](None))
    during = trial.agent._base_url
    asyncio.run(trial.hooks[TrialEvent.AGENT_END](None))
    return during, trial.agent._base_url


def test_the_agent_is_pointed_at_the_recorder_while_it_runs(tmp_path):
    sandbox = Sandbox()
    assert ran(Trial(sandbox, trial_dir=tmp_path)) == (f"http://127.0.0.1:{harbor_recorder.PORT}/api/v1", None)
    assert (tmp_path / harbor_recorder.RECORDED).is_file()  # the engine's word that the log is the recorder's
    assert sandbox.uploaded == [("recorder.py", harbor_recorder.SCRIPT)]
    assert "https://openrouter.ai 18421 /logs/agent/model-calls.jsonl" in sandbox.ran[0]
    assert sandbox.ran[-1].startswith(f"touch {harbor_recorder.STOP}")


@pytest.mark.parametrize(
    "trial",
    [
        {"sandbox": Sandbox("not through the recorder")},
        {"sandbox": Sandbox("")},  # no python3
        {"sandbox": None},  # anything the sandbox raises
        {"sandbox": Sandbox(), "network": NetworkMode.ALLOWLIST},
        {"sandbox": Sandbox(), "configurable": False},
        {"sandbox": Sandbox(), "upstream": None},
        {"sandbox": Sandbox(), "steps": ["one"]},
    ],
)
def test_an_agent_the_recorder_cannot_serve_goes_to_its_provider_as_before(trial):
    assert ran(Trial(**trial)) == (None, None)


def test_only_the_covered_agents_and_providers_are_recorded():
    for agent, model in (("claude-code", MODEL), ("opencode", "anthropic/claude-x"), ("terminus-2", MODEL), ("opencode", None)):
        trial = Trial(Sandbox())
        harbor_recorder.record(trial, agent, model)
        assert not trial.hooks


@pytest.mark.parametrize("agent", harbor_recorder.AGENTS)
@pytest.mark.parametrize("provider_name", harbor_recorder.PROVIDERS)
def test_harbor_reads_the_address_set_as_the_agent_runs(tmp_path, monkeypatch, agent, provider_name):
    """Pins what `record` uses of Harbor 0.27: the private `_base_url`, read through `model_connection`, and `Trial._network_plan`."""
    import inspect

    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig
    from harbor.trial.trial import Trial as HarborTrial

    from openarena.harbor_versions import agent_path

    monkeypatch.setenv(f"{provider_name.upper()}_API_KEY", "not-a-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    built = AgentFactory.create_agent_from_config(AgentConfig(name=agent_path(agent), model_name=f"{provider_name}/acme/x"), logs_dir=tmp_path)
    assert built.model_connection.can_configure_base_url and built.model_connection.inference_base_url.startswith("https://")
    built._base_url = "http://127.0.0.1:18421/v1"
    assert built.model_connection.inference_base_url == "http://127.0.0.1:18421/v1"
    assert list(inspect.signature(HarborTrial._network_plan).parameters)[:2] == ["self", "step_cfg"]


def test_a_recorded_trial_books_its_calls_and_keeps_them_on_resume(monkeypatch, tmp_path):
    from harbor.trial.trial import Trial as HarborTrial

    async def create(config):
        class Ran:
            def add_hook(self, event, hook):
                pass

            async def run(self):
                folder = Path(config.trials_dir) / config.trial_name
                written(folder, call(0, input=900, output=90, cost=0.0), call(1, input=100, output=10, cost=0.0))
                (folder / "agent" / "trajectory.json").write_text(json.dumps(_trajectory()))
                agent = AgentContext(n_input_tokens=900, n_output_tokens=80, cost_usd=0.7)
                return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}), agent_result=agent)

        return Ran()

    monkeypatch.setattr(HarborTrial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "docker")
    _tasks(tmp_path, ["a"])

    def task():
        return harbor_program.HarborTask(model=MODEL, spec={"agent": "opencode", "dataset": "d", "tasks": True}, work_dir=str(tmp_path / "work"))

    first = task()
    asyncio.run(first.call(_row(tmp_path, "a")))
    line = lines(tmp_path / "work" / harbor_program.TRIALS_LOG)[-1]
    assert (line["usage_source"], line["calls"], line["input_tokens"], line["output_tokens"], line["cost_usd"]) == ("calls", 2, 1000, 100, 0.0)
    resumed = task()
    asyncio.run(resumed.call(_row(tmp_path, "a")))
    for booked in (first.language_model, resumed.language_model):
        assert (booked.inference_cumulated_calls, booked.inference_cumulated_completion_tokens, booked.inference_cumulated_cost) == (2, 100, 0.0)
        assert not getattr(booked, "unpriced", 0)
