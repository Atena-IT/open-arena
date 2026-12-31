# License Apache 2.0: (c) 2026 Atena-Reply

"""Runs inside a Harbor trial's sandbox, between the agent and its model's provider, and writes down what each model call used.

`python3 recorder.py <provider origin> <port> <log>`, copied into the sandbox on its own and started by
`openarena.harbor_recorder`, which reads the log back: standard library only. The request's body is passed on unchanged;
only `Host` and `Accept-Encoding` differ, the second so the answer can be read. The log holds numbers and model names: no
header, path, query string, prompt or key. Chat completions, responses, messages and Gemini usage become one shape.
"""

import contextlib
import http.client
import http.server
import itertools
import json
import os
import select
import sys
import threading
import time
import urllib.parse
import urllib.request

# A header only an answer passed on by this recorder carries: how the engine tells a request went through it to the provider.
MARK = "x-openarena-recorder"
# The requests a model answers, by the end of their path: any other POST (counting tokens) is passed on, not written down.
CALLS = ("/completions", "/responses", "/messages", "/embeddings", ":generateContent", ":streamGenerateContent")
HOP = {"connection", "keep-alive", "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade", "content-length", "host", "accept-encoding", "expect"}


def objects(data: bytes) -> list[dict]:
    """The JSON objects of an answer: the body, or each `data:` event of a stream."""
    try:
        body = json.loads(data)
        found = body if isinstance(body, list) else [body]
    except ValueError:
        found = []
        for line in data.split(b"\n"):
            if line.startswith(b"data:"):
                try:
                    found.append(json.loads(line[5:]))
                except ValueError:
                    pass  # `data: [DONE]`, or an event cut in two
    return [o for o in found if isinstance(o, dict)]


def read_usage(data: bytes) -> tuple[str | None, dict]:
    """(served model, usage) of an answer in any of the four APIs; a later event's figure replaces an earlier one's.

    The usage is `input` (cache included), `cached`, `written` (to the cache), `output` (reasoning included),
    `reasoning` and `cost` (the provider's charge), each only when the answer says it; empty when it says none.
    """
    raw, served = {}, None
    for o in objects(data):
        # The usage sits on the answer, on a messages stream's `message_start` or on a responses stream's last event.
        for part in (o, o.get("message"), o.get("response")):
            if isinstance(part, dict):
                served = part.get("model") or part.get("modelVersion") or served
                usage = part.get("usage") or part.get("usageMetadata") or {}
                raw.update({k: v for k, v in usage.items() if v is not None})
    if "promptTokenCount" in raw:  # Gemini
        thoughts = raw.get("thoughtsTokenCount") or 0
        usage = {
            "input": raw["promptTokenCount"], "cached": raw.get("cachedContentTokenCount"),
            "output": (raw.get("candidatesTokenCount") or 0) + thoughts, "reasoning": thoughts,
        }
    elif "prompt_tokens" in raw:  # chat completions
        prompt = raw.get("prompt_tokens_details") or {}
        answer = raw.get("completion_tokens_details") or {}
        usage = {
            "input": raw["prompt_tokens"], "cached": prompt.get("cached_tokens"), "written": prompt.get("cache_write_tokens"),
            "output": raw.get("completion_tokens"), "reasoning": answer.get("reasoning_tokens"),
        }
    elif "input_tokens" in raw or "output_tokens" in raw:
        prompt = raw.get("input_tokens_details") or {}
        answer = raw.get("output_tokens_details") or {}
        read, wrote = raw.get("cache_read_input_tokens"), raw.get("cache_creation_input_tokens")
        anthropic = read is not None or wrote is not None  # messages leave the cache out of the input; responses hold it
        usage = {
            "input": (raw.get("input_tokens") or 0) + (read or 0) + (wrote or 0),
            "cached": read if anthropic else prompt.get("cached_tokens"), "written": wrote,
            "output": raw.get("output_tokens"), "reasoning": answer.get("reasoning_tokens", answer.get("thinking_tokens")),
        }
    else:
        return served, {}
    cost = raw.get("cost")
    if isinstance(cost, dict):  # Perplexity's, by part
        cost = cost.get("total_cost")
    if cost is not None:  # OpenRouter's charge; with its own key (BYOK) `cost` is OpenRouter's fee alone
        own = (raw.get("cost_details") or {}).get("upstream_inference_cost") or 0
        usage["cost"] = cost + (own if raw.get("is_byok") else 0)
    return served, {k: v for k, v in usage.items() if v is not None}


class Recorder(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream = None  # this client connection's connection to the provider, kept for its next call

    def log_message(self, *args):
        pass

    def finish(self):
        if self.upstream:
            self.upstream.close()
        super().finish()

    def body(self) -> bytes:
        if "chunked" not in self.headers.get("transfer-encoding", ""):
            return self.rfile.read(int(self.headers.get("content-length") or 0))
        parts = []
        while size := int(self.rfile.readline().split(b";")[0], 16):
            parts.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(parts)

    def connect(self) -> http.client.HTTPConnection:
        """The connection to the provider: the one kept, else a new one, through the sandbox's proxy when it has one."""
        url = self.server.url
        if self.upstream is None:
            secure = url.scheme == "https"
            kind = http.client.HTTPSConnection if secure else http.client.HTTPConnection
            proxy = urllib.request.getproxies().get(url.scheme)
            if proxy and not urllib.request.proxy_bypass(url.hostname):
                through = urllib.parse.urlsplit(proxy)
                self.upstream = kind(through.hostname, through.port, timeout=3600)
                self.upstream.set_tunnel(url.hostname, url.port or (443 if secure else 80))
            else:
                self.upstream = kind(url.hostname, url.port, timeout=3600)
        elif self.upstream.sock and select.select([self.upstream.sock], [], [], 0)[0]:
            self.upstream.close()  # the provider closed it while it was idle; the request opens it again
        return self.upstream

    def forward(self):
        started = time.time()
        body = self.body()
        path = self.path.split("?")[0]  # Gemini takes its key as a query
        call = None
        ending = next((end for end in CALLS if path.endswith(end)), None)  # all the log keeps: a path can carry a token
        if self.command == "POST" and ending:
            try:
                asked = json.loads(body).get("model")
            except (ValueError, AttributeError):
                asked = None
            # Written before the call goes: one with no second line was cut, and the trial's figures are partial.
            call = f"{os.getpid()}-{next(self.server.ids)}"
            self.server.write({"id": call, "t": round(started, 3), "path": ending, "model": asked or path.partition("/models/")[2].split(":")[0] or None})
        seen, status, answered, cut, gone = bytearray(), 502, False, True, False
        try:
            connection = self.connect()
            # Header by header: one sent twice stays two.
            connection.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for key, value in self.headers.items():
                if key.lower() not in HOP:
                    connection.putheader(key, value)
            connection.putheader("Host", self.server.url.netloc)
            connection.putheader("Accept-Encoding", "identity")
            if body or self.command in ("POST", "PUT", "PATCH"):
                connection.putheader("Content-Length", str(len(body)))
            connection.endheaders(body or None)
            gone = True
            answer = connection.getresponse()
            status = answer.status
            self.send_response_only(status, answer.reason)
            for key, value in answer.getheaders():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header(MARK, "1")
            length = answer.getheader("content-length")
            empty = self.command == "HEAD" or status in (204, 304)
            chunked = length is None and not empty
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", length or "0")
            answered = True
            self.end_headers()
            while not empty and (chunk := answer.read1(65536)):  # passed on as it arrives
                seen += chunk
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunked else chunk)
                self.wfile.flush()
            cut = bool(answer.length) and not empty  # a body that ended before the size it declared
            if chunked:  # said above: a client gone once it had `[DONE]` fails this write, and nothing was cut
                self.wfile.write(b"0\r\n\r\n")
            answer.close()
            if cut:  # the agent was told that size: only closing tells it no more is coming
                self.close_connection = True
                self.upstream.close()
        except (OSError, http.client.HTTPException):
            self.close_connection = True
            if self.upstream:
                self.upstream.close()
            if not answered:
                with contextlib.suppress(OSError):  # the agent has gone
                    self.send_error(502)
        # Sent and never answered may still be billed: no second line says so. One that never left is a refused 502.
        if call is None or (gone and not answered):
            return
        try:  # reading the answer never costs the agent its answer: it already has it
            served, usage = read_usage(bytes(seen))
        except Exception:
            served, usage = None, {}
        self.server.write({"id": call, "status": status, "served": served, "seconds": round(time.time() - started, 3), **({"cut": True} if cut else {}), **usage})

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = forward


class Server(http.server.ThreadingHTTPServer):
    """A recorder for the provider at `upstream` (scheme and host), listening on this machine alone, writing to `log`."""

    daemon_threads = True

    def __init__(self, upstream: str, port: int, log: str):
        super().__init__(("127.0.0.1", port), Recorder)
        self.url = urllib.parse.urlsplit(upstream)
        self.log = log
        self.lock = threading.Lock()
        self.ids = itertools.count()

    def write(self, line: dict) -> None:
        # A log that cannot be written loses the figures, never the call.
        with contextlib.suppress(OSError), self.lock, open(self.log, "a") as out:
            out.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    server = Server(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    with open(__file__ + ".pid", "w") as pid:  # written once it listens
        pid.write(str(os.getpid()))
    server.serve_forever()
