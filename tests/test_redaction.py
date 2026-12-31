# License Apache 2.0: (c) 2026 Atena-Reply

"""No provider key leaves a run: not in an MLflow trace, a log line, a warning or a printed error (ABC-420, ABC-363).

A provider that refuses a key may repeat it in its error. The key is masked wherever that error goes, with the
secrets of the run it goes from: a platform hands each run its organisation's keys through a `ContextVar` over
`os.environ`, so two runs in one process each mask their own. Fake keys only, and a provider on localhost.
"""

import contextvars
import json
import logging
import os
import subprocess
import sys
import threading
import time
import warnings
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import openarena.programs  # noqa: E402, F401  what a run imports
from openarena.cli.main import cli  # noqa: E402
from openarena.executors import LocalExecutor  # noqa: E402
from openarena.redaction import clean_error  # noqa: E402
from openarena.results import MAX_ERROR, SweepResults  # noqa: E402

KEY = "sk-QA401-FAKE-KEY-DO-NOT-USE-7391"


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", KEY)
    return KEY


def _nested(key):
    """The key in an error, in its cause, and in the URL the cause names."""
    try:
        try:
            raise ValueError(f"401 from http://user:{key}@proxy.local/v1?api_key={key}")
        except ValueError as cause:
            raise RuntimeError(f"Invalid API key: {key}") from cause
    except RuntimeError as error:
        return error


def _printed(record):
    return logging.Formatter("%(levelname)s %(message)s").format(record)


# -- log lines and warnings ----------------------------------------------------------


def test_a_log_line_and_its_traceback_are_masked(key, caplog):
    with caplog.at_level(logging.WARNING):
        try:
            raise _nested(key)
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("run %s failed: %s", "r1", f"key {key}")
    [record] = caplog.records
    said = _printed(record)
    assert key not in said and record.exc_info is None  # no handler is left the exception to format itself
    assert "run r1 failed: key ***" in said and "RuntimeError: Invalid API key: ***" in said
    assert "ValueError: 401 from http://user:***@proxy.local/v1?api_key=***" in said


def test_a_log_line_keeps_the_arguments_a_formatter_unpacks(key, caplog):
    # uvicorn's access formatter unpacks `record.args`: masked one by one, not folded into the message.
    with caplog.at_level(logging.INFO):
        logging.getLogger("uvicorn.access").info("%s %s %d", "GET", f"/v1?key={key}", 200)
    [record] = caplog.records
    assert record.args == ("GET", "/v1?key=***", 200)


def test_a_warning_is_masked(key):
    said = warnings.formatwarning(f"All retries failed for <LanguageModel>: {key}", UserWarning, "language_model.py", 1)
    assert key not in said and "All retries failed for <LanguageModel>: ***" in said


def test_a_very_short_or_empty_secret_rewrites_nothing(monkeypatch, caplog):
    monkeypatch.setenv("SHORT_API_KEY", "ab")
    monkeypatch.setenv("EMPTY_API_KEY", "")
    text = "about a tabby cab at http://host/ab"
    with caplog.at_level(logging.WARNING):
        logging.getLogger("x").warning("%s", text)
    assert caplog.records[0].args == (text,)
    assert warnings.formatwarning(text, UserWarning, "f.py", 1, "") == f"f.py:1: UserWarning: {text}\n"


def test_a_file_a_provider_repeats_in_its_error_is_not_logged_whole(caplog):
    image, clip = "iVBORw0KGgo" + "A" * 4000, "UklGR" + "B" * 4000
    with caplog.at_level(logging.WARNING):
        logging.getLogger("x").warning(
            'bad request: {"url": "data:image/png;base64,%s", "input_audio": {"data": "%s"}}', image, clip
        )
    said = caplog.records[0].getMessage()
    assert image[:100] not in said and clip[:100] not in said
    assert "<image/png, 3008 bytes>" in said and "<base64, 3003 bytes>" in said and said.startswith("bad request: ")


def test_a_record_that_cannot_be_read_is_withheld_not_shown(key, caplog):
    class Unreadable:
        def __str__(self):
            raise RuntimeError(key)

    with caplog.at_level(logging.WARNING):
        logging.getLogger("x").warning(Unreadable())
    assert caplog.records[0].getMessage() == "(a log message that could not be masked was withheld)"


def test_two_runs_at_once_each_mask_their_own_key(monkeypatch, caplog):
    overlay = contextvars.ContextVar("overlay", default={})

    class Layered(dict):
        """`os.environ` with the current context's keys over it, as the platform lays them."""

        def items(self):
            return {**os_environ, **overlay.get()}.items()

    os_environ = dict(os.environ)
    monkeypatch.setattr(os, "environ", Layered(os_environ))
    both_in = threading.Barrier(2)

    def run(org, key):
        overlay.set({"OPENAI_API_KEY": key})
        both_in.wait(10)
        logging.getLogger(org).warning("%s refused %s", org, key)

    keys = {"org-a": "sk-org-a-FAKE-0000000001", "org-b": "sk-org-b-FAKE-0000000002"}
    with caplog.at_level(logging.WARNING):
        threads = [threading.Thread(target=contextvars.copy_context().run, args=(run, *item)) for item in keys.items()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
    assert sorted(r.getMessage() for r in caplog.records) == ["org-a refused ***", "org-b refused ***"]


def test_long_text_without_spaces_is_masked_at_once():
    # A pattern that retries at every dot or hyphen is quadratic: 100 KB of them held the process for half a minute.
    started = time.perf_counter()
    for text in ("a." * 50_000, "a-" * 50_000, ("A" * 500 + " ") * 4000):
        assert warnings.formatwarning(text, UserWarning, "f.py", 1, "") == f"f.py:1: UserWarning: {text}\n"
    assert time.perf_counter() - started < 5


def test_a_url_password_is_masked_whatever_runs_into_its_scheme():
    for url in ("postgres://u:pw@h", "1.postgres://u:pw@h", "-a.b+postgres://u:pw@h", "x_postgres://u:pw@h"):
        said = warnings.formatwarning(f"cannot reach {url}", UserWarning, "f.py", 1, "")
        assert said.endswith(url.replace(":pw@", ":***@") + "\n")


def test_a_secret_named_for_an_authorization_header_is_masked(monkeypatch, caplog):
    monkeypatch.setenv("TOOLS_AUTHORIZATION", "Bearer FAKE-0000000001")
    with caplog.at_level(logging.WARNING):
        logging.getLogger("x").warning("refused Bearer FAKE-0000000001")
    assert caplog.records[0].getMessage() == "refused ***"


# -- the cells read off the tuners ---------------------------------------------------


def _trial(model, message, status="INVALID"):
    return SimpleNamespace(
        hyperparameters=SimpleNamespace(values={"language_model": model}), status=status, message=message,
        metrics=SimpleNamespace(get_best_value=lambda name: None),
    )


def test_an_old_raw_error_is_masked_as_it_is_read_and_a_removed_model_is_not_read(key):
    """`trial.json` holds what an older engine stored, also for a model the evaluation no longer lists."""
    frame = 'Traceback (most recent call last):\n  File "x.py", line 1, in f\n    call()\n'
    cut = "x " * ((MAX_ERROR - 40) // 2) + f"{key} and more"  # the key across the cut: not left half shown
    results = SweepResults(["raw", "long"], ["d"])
    results.read(
        "d",
        SimpleNamespace(trials={
            "1": _trial("raw", f"{frame}RuntimeError: Invalid API key: {key}\n"),
            "2": _trial("long", f"{frame}RuntimeError: {cut}\n"),
            "3": _trial("removed", f"{frame}RuntimeError: {key}\n"),
        }),
        [], "max", [("reward", "max")],
    )
    assert results.errors["d"]["raw"] == "RuntimeError: Invalid API key: ***"
    assert "***" in results.errors["d"]["long"] and key[:10] not in results.errors["d"]["long"]
    assert set(results.errors["d"]) == {"raw", "long"} and set(results.statuses) == {("raw", "d"), ("long", "d")}


# -- the CLI -------------------------------------------------------------------------


def _cli_run(tmp_path):
    return CliRunner().invoke(
        cli, ["evaluations", "run", "e", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state")]
    )


def test_an_error_that_leaves_the_sweep_is_printed_masked(tmp_path, monkeypatch, key):
    def boom(self, name, **kwargs):
        raise _nested(key)

    monkeypatch.setattr(LocalExecutor, "run", boom)
    done = _cli_run(tmp_path)
    assert done.exit_code == 1 and key not in done.output
    assert "Traceback (most recent call last):" in done.output
    assert "RuntimeError: Invalid API key: ***" in done.output and "ValueError: 401 from http://user:***@" in done.output


def test_a_refused_config_shows_no_key_it_expanded(tmp_path, monkeypatch):
    # Pydantic quotes the value it refused, cut in the middle: a key half shown is not one `mask` can find.
    monkeypatch.setenv("MY_API_KEY", KEY)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text(yaml.safe_dump({"models": {"m": {"model": "openai/gpt-4o", "params": {"api_key": "${MY_API_KEY}"}}}}))
    (configs / "rewards.yaml").write_text(yaml.safe_dump({"rewards": {"x": {"type": "exact_match"}}}))
    (configs / "datasets.yaml").write_text(yaml.safe_dump({"datasets": {"d": {"type": "local", "reward": "x", "config": {"path": "r.jsonl"}}}}))
    (configs / "evaluations.yaml").write_text(
        yaml.safe_dump({"evaluations": {"e": {"language_models": ["m"], "datasets": ["d"]}}})
    )
    done = _cli_run(tmp_path)
    assert done.exit_code == 1 and "api_key" in done.output
    assert KEY not in done.output and "7391" not in done.output and "sk-QA401" not in done.output


# -- a whole sweep, traced to MLflow -------------------------------------------------

SWEEPS = r'''
import asyncio, contextvars, json, logging, os, sys, threading
from collections.abc import MutableMapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

out, keys = Path(sys.argv[1]), json.loads(sys.argv[2])
OVERLAY = contextvars.ContextVar("overlay", default={})


class Layered(MutableMapping):
    """`os.environ` with the current context's keys over it, as the platform lays them."""

    def __init__(self, base): self.base = base
    def __getitem__(self, k): return OVERLAY.get()[k] if k in OVERLAY.get() else self.base[k]
    def __setitem__(self, k, v): self.base[k] = v
    def __delitem__(self, k): del self.base[k]
    def __iter__(self): return iter({**dict.fromkeys(self.base), **dict.fromkeys(OVERLAY.get())})
    def __len__(self): return sum(1 for _ in self)
    def copy(self): return dict(self)


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = self.headers["Authorization"].removeprefix("Bearer ")
        busy = "busy" in body["model"]  # retried, unlike a refused key
        raw = json.dumps({"error": {"message": f"Invalid API key: {key}", "type": "rate_limit_error" if busy else "authentication_error"}}).encode()
        self.send_response(429 if busy else 401)
        self.send_header("Retry-After", "0.05")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ = Layered(os.environ)
os.environ["HOSTED_VLLM_API_BASE"] = f"http://127.0.0.1:{server.server_port}/v1"
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(out / 'mlflow.db').as_posix()}"
os.chdir(out)

import mlflow, yaml
from openarena.evaluate import run_sweep
from openarena.programs.observability import enable_observability

(out / "rows.jsonl").write_text(json.dumps({"question": "2 + 2?", "answer": "4"}) + "\n")
schema = lambda name: {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
(out / "config.yaml").write_text(yaml.safe_dump({
    "models": {"refused": {"model": "hosted_vllm/qa-echo"}, "busy": {"model": "hosted_vllm/qa-busy"}},
    "rewards": {"exact": {"type": "exact_match"}},
    "datasets": {"qa": {"type": "local", "reward": "exact", "config": {
        "path": str(out / "rows.jsonl"), "input_template": '{"question": {{ question | tojson }}}',
        "output_template": '{"answer": {{ answer | tojson }}}', "input_schema": schema("question"), "output_schema": schema("answer")}}},
    "evaluation": {"name": "e", "language_models": ["refused", "busy"], "datasets": ["qa"]},
}))
logging.getLogger("synalinks").setLevel(logging.WARNING)  # what `synalinks.enable_logging` does: the retry log
assert enable_observability("sweeps")
experiment = mlflow.set_experiment("sweeps").experiment_id
told = {}


def run(org):
    OVERLAY.set({"HOSTED_VLLM_API_KEY": keys[org]})
    events = []
    result = asyncio.run(run_sweep(str(out / "config.yaml"), state_dir=out / org, on_event=events.append,
                                   mlflow_experiment="sweeps", mlflow_tracking_uri=os.environ["MLFLOW_TRACKING_URI"]))
    told[org] = {"result": result, "events": events}


threads = [threading.Thread(target=contextvars.copy_context().run, args=(run, org)) for org in keys]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()

mlflow.flush_trace_async_logging()  # traces are written in the background: a late one would be missing below
client = mlflow.MlflowClient()
traced = []
for trace in client.search_traces(locations=[experiment], max_results=500):
    info = trace.info
    traced.append([info.request_preview, info.response_preview, dict(info.tags), dict(info.trace_metadata)])
    for span in trace.data.spans:
        traced.append([span.attributes, span.status.description, [[e.name, dict(e.attributes)] for e in span.events]])
runs = [[r.data.params, r.data.tags] for r in client.search_runs([experiment])]
(out / "report.json").write_text(json.dumps({"traced": traced, "runs": runs, "told": told}, default=str))
sys.stdout.flush()
os._exit(0)  # the fake provider's and MLflow's threads are not waited for
'''


def test_a_sweep_shows_no_key_in_its_traces_logs_warnings_or_errors(tmp_path):
    keys = {"a": "sk-org-a-FAKE-0000000001", "b": "sk-org-b-FAKE-0000000002"}
    script = tmp_path / "sweeps.py"
    script.write_text(SWEEPS)
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy") and k != "HOSTED_VLLM_API_KEY"}
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path), json.dumps(keys)],
        capture_output=True, text=True, timeout=600, env={**env, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    printed = done.stdout + done.stderr
    report = (tmp_path / "report.json").read_text()
    # What leaked is there to be masked: the warnings, the retry log, the traced errors.
    assert "All retries failed" in printed and "Error occured while trying to call" in printed and "Retrying " in printed
    for key in keys.values():
        assert key not in printed and key not in report
    # A trace still says what failed: the class, the status and the provider's own words.
    events = [e for span in json.loads(report)["traced"] if len(span) == 3 for e in span[2]]
    said = [attributes["exception.message"] for name, attributes in events if name == "exception"]
    assert said and all("Invalid API key: ***" in message for message in said)
    assert any("AuthenticationError" in message for message in said) and any("RateLimitError" in message for message in said)
    for told in json.loads(report)["told"].values():
        [end] = [e for e in told["events"] if e["event"] == "dataset_end"]
        assert "Invalid API key: ***" in end["errors"]["refused"] and "Invalid API key: ***" in end["errors"]["busy"]


# -- spans another caller writes -----------------------------------------------------


def test_whatever_a_span_holds_is_masked(tmp_path, monkeypatch, key):
    import mlflow
    from mlflow.entities import SpanEvent, SpanStatus, SpanStatusCode

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment = mlflow.MlflowClient().create_experiment("spans", artifact_location=(tmp_path / "artifacts").as_uri())
    error = _nested(key)
    span = mlflow.start_span_no_context("call", experiment_id=experiment)
    span.set_inputs({"messages": [{"role": "tool", "content": f"the tool said: {key}"}]})
    span.set_outputs({"data": [{"answer": "4", "feedback": f"{error!r}"}]})
    span.set_attributes({"synalinks.exception": str(error), "other": {"nested": [key]}})
    span.add_event(SpanEvent.from_exception(error))
    span.set_status(SpanStatus(SpanStatusCode.ERROR, f"RuntimeError: {key}"))
    held = json.dumps(
        [span.inputs, span.outputs, span.attributes, span.status.description, [dict(e.attributes) for e in span.events]]
    )
    span.record_exception(error)
    held += json.dumps([span.status.description, [dict(e.attributes) for e in span.events]])
    span.set_attribute(1, "a key that is no text")  # MLflow warns and goes on: so does this
    span.add_event(SpanEvent("bare", attributes=None))
    span.end()
    mlflow.flush_trace_async_logging()  # else MLflow exports it seconds later, starting its threads in whichever test runs then
    assert key not in held
    assert "the tool said: ***" in held and '"answer": "4"' in held
    [event, *_] = span.events
    assert event.attributes["exception.type"] == "RuntimeError" and "Invalid API key: ***" in event.attributes["exception.stacktrace"]

    with mlflow.start_run(experiment_id=experiment) as run:
        mlflow.log_params({"lm.m.api_base": f"http://user:{key}@host/v1", "lm.m.api_key": key, "seed": 1})
    params = mlflow.MlflowClient().get_run(run.info.run_id).data.params
    assert params == {"lm.m.api_base": "http://user:***@host/v1", "lm.m.api_key": "***", "seed": "1"}


def test_an_error_that_repeats_what_pydantic_quotes_is_read_in_time():
    text = ", input_value=" * 20000
    start = time.perf_counter()
    assert clean_error(text) == text
    assert time.perf_counter() - start < 2
