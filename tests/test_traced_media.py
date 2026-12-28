# License Apache 2.0: (c) 2026 Atena-Reply

"""No file a call inlines is stored in a trace (ABC-359): its kind and size stand for its bytes.

Text and tool calls stay whole, and the model receives the file as before. A provider on localhost, no key.
"""

import base64
import copy
import json
import os
import subprocess
import sys
import time

import synalinks

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import openarena.programs  # noqa: E402, F401  what a run imports
from openarena.hooks.otel import _content_at_begin, _content_at_end  # noqa: E402
from openarena.traced_media import without_files  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"ABCDEFGH" * 400
WAV = b"RIFF" + b"ZYXWVUTS" * 400
IMAGE, CLIP = base64.b64encode(PNG).decode(), base64.b64encode(WAV).decode()
# What of each would be on disk if it were stored: its base64, or its bytes (an MLflow attachment).
WHOLE = (IMAGE[20:120].encode(), CLIP[20:120].encode(), PNG[8:72], WAV[4:68])


def _messages(image: str, clip: str) -> list:
    return [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}},
            {"type": "image_url", "image_url": {"url": "https://host/cat.png"}},
        ]},
        {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "look", "arguments": '{"at": "cat"}'}}]},
    ]


def _inputs(image: str, clip: str, uri: str) -> dict:
    """What the framework's monitor gives a span: the messages, the call's data, its arguments."""
    return {
        "messages": _messages(uri, clip),
        "data": [{
            "picture": {"data": image, "mime_type": "image/png"},  # the framework's `Image`, as its `get_json` gives it
            "speech": {"data": clip, "format": "wav"},  # and `Audio`
            "shot": {"type": "image", "data": image, "mimeType": "image/png"},  # an MCP tool's image
        }],
        "kwargs": {"note": f"see {uri} above"},
    }


# What only looks like a file: long, base64's letters alone, and nothing says it holds a file.
TEXT = [{"data": "ACGT" * 500}, {"data": "ACGT" * 500, "format": "fasta"}, {"data": "hello world", "mimeType": "text/plain"}]


def _stored(folder) -> bytes:
    return b"".join(path.read_bytes() for path in folder.rglob("*") if path.is_file())


def test_a_span_stores_each_inlined_file_as_its_kind_and_size(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment = mlflow.MlflowClient().create_experiment("media", artifact_location=(tmp_path / "artifacts").as_uri())
    inputs = _inputs(IMAGE, CLIP, f"data:image/png;base64,{IMAGE}")
    inputs["data"] += TEXT
    given = copy.deepcopy(inputs)
    span = mlflow.start_span_no_context("call", experiment_id=experiment)
    span.set_inputs(inputs)
    span.set_outputs({"data": [{"data": IMAGE, "mime_type": "image/png"}]})
    assert inputs == given  # what the model is sent keeps its bytes

    image, clip = f"<image/png, {len(PNG)} bytes>", f"<audio/wav, {len(WAV)} bytes>"
    expected = _inputs(image, clip, image)
    expected["data"] += TEXT
    assert span.inputs == expected
    assert span.outputs == {"data": [{"data": image, "mime_type": "image/png"}]}
    span.end()
    mlflow.flush_trace_async_logging()
    stored = _stored(tmp_path)
    assert b"what is this?" in stored and not [part for part in WHOLE if part in stored]


def test_a_file_is_found_whatever_its_format_its_parameters_or_its_line_breaks():
    wrapped = base64.encodebytes(PNG).decode()  # 76 characters a line, as `base64` writes a file
    said = json.dumps(without_files([
        {"type": "input_audio", "input_audio": {"data": CLIP, "format": "aiff"}},  # `as_audio`: the file's extension
        synalinks.Audio(data=CLIP, format="mp4").get_json(),  # the framework's own, which drops what is None
        synalinks.Image(data=IMAGE, mime_type="image/png").get_json(),
        {"type": "input_audio", "input_audio": {"data": base64.encodebytes(WAV).decode(), "format": "wav"}},
        {"data": wrapped, "mime_type": "image/png"},
        {"url": f"data:image/png;base64,{wrapped}"},
        {"url": f"data:image/png;name=my%20cat.png;base64,{IMAGE}"},
    ]))
    assert not [part for part in (IMAGE[20:60], CLIP[20:60], wrapped.split()[3], "ZYXWVUTS") if part in said]
    assert said.count(f"<image/png, {len(PNG)} bytes>") == 4
    assert all(f"<audio/{kind}, {len(WAV)} bytes>" in said for kind in ("aiff", "mp4", "wav"))


def test_text_that_only_looks_like_a_file_is_read_in_time():
    took = []
    for value in ("data:;" * 10000, {"data": "x" + "\n" * 50000 + " "}):
        start = time.perf_counter()
        assert without_files(value) == value
        took.append(time.perf_counter() - start)
    assert max(took) < 2, took


class _Leaf:
    def __init__(self, data):
        self.data = data

    def get_json(self):
        return self.data


def test_an_opentelemetry_span_holds_no_file_a_tool_answers_or_a_prompt_quotes():
    answer = {"type": "image", "data": IMAGE, "mimeType": "image/png"}
    said = _content_at_end("execute_tool", _Leaf(answer), None)["gen_ai.tool.call.result"]
    assert IMAGE not in said and f"<image/png, {len(PNG)} bytes>" in said
    messages = [
        {"role": "user", "content": f"see data:image/png;base64,{IMAGE}"},
        {"role": "tool", "tool_call_id": "1", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE}"}}]},
    ]
    said = _content_at_begin("chat", [_Leaf({"messages": messages})], {})["gen_ai.input.messages"]
    assert IMAGE not in said and "see <image/png" in said
    said = _content_at_begin("execute_tool", None, {"image": f"data:image/png;base64,{IMAGE}"})["gen_ai.tool.call.arguments"]
    assert IMAGE not in said and f"<image/png, {len(PNG)} bytes>" in said
    # A tool's own arguments stay whole, also where they read like a message's part.
    arguments = {"type": "user", "user": "bob"}
    said = _content_at_begin("execute_tool", None, arguments)["gen_ai.tool.call.arguments"]
    assert json.loads(said) == arguments


SWEEP = r'''
import asyncio, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

out = Path(sys.argv[1])


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        (out / "received.json").write_bytes(body)
        raw = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "qa-ok",
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"answer": "4"}'}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=server.serve_forever, daemon=True).start()
(out / "traced").mkdir()
os.environ.update(HOSTED_VLLM_API_BASE=f"http://127.0.0.1:{server.server_port}/v1", HOSTED_VLLM_API_KEY="sk-FAKE-0000000001",
                  MLFLOW_TRACKING_URI=f"sqlite:///{(out / 'traced' / 'mlflow.db').as_posix()}")
os.chdir(out / "traced")  # where the artifacts land

import mlflow, yaml
from openarena.evaluate import run_sweep
from openarena.programs.observability import enable_observability

schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
(out / "config.yaml").write_text(yaml.safe_dump({
    "models": {"ok": {"model": "hosted_vllm/qa-ok", "modalities": ["text", "image", "audio"]}},
    "rewards": {"exact": {"type": "exact_match"}},
    "datasets": {"media": {"type": "folder", "reward": "exact", "config": {
        "path": str(out / "media"), "pattern": "*.json",
        "input_template": '{"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {{ image | as_image | tojson }}, {{ audio | as_audio | tojson }}]}]}',
        "output_template": '{"answer": {{ answer | tojson }}}', "output_schema": schema}}},
    "evaluation": {"name": "e", "language_models": ["ok"], "datasets": ["media"]},
}))
assert enable_observability("media")
result = asyncio.run(run_sweep(str(out / "config.yaml"), state_dir=out / "state", mlflow_experiment="media",
                               mlflow_tracking_uri=os.environ["MLFLOW_TRACKING_URI"]))
mlflow.flush_trace_async_logging()
(out / "result.json").write_text(json.dumps(result, default=str))
sys.stdout.flush()
os._exit(0)  # the fake provider's and MLflow's threads are not waited for
'''


def test_a_folder_sweep_sends_the_model_its_files_and_stores_none(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    (media / "a.png").write_bytes(PNG)
    (media / "a.wav").write_bytes(WAV)
    (media / "row.json").write_text(json.dumps({"image": "a.png", "audio": "a.wav", "answer": "4"}))
    script = tmp_path / "sweep.py"
    script.write_text(SWEEP)
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True, text=True, timeout=600, env={**env, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    received = (tmp_path / "received.json").read_text()
    assert IMAGE in received and CLIP in received
    stored = _stored(tmp_path / "traced")
    assert b"what is this?" in stored
    assert f"<image/png, {len(PNG)} bytes>".encode() in stored and f"<audio/wav, {len(WAV)} bytes>".encode() in stored
    assert not [part for part in WHOLE if part in stored]
