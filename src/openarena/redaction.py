# License Apache 2.0: (c) 2026 Atena-Reply

"""No provider key leaves a run in a trace, a log line, a warning or an MLflow run param.

A provider that refuses a key may repeat it, and the text travels: into the span of the call that failed, into the
framework's warnings and its retry log, into whatever logs the error that leaves `run_sweep`. `masking` says what a
secret is; `install` puts it on each of those ways out, once per process (`openarena.programs` calls it).

Nothing here holds a key: each text is masked as it leaves, with `masking.secrets_of()`, which reads `os.environ`. A
platform that lays each run's keys over `os.environ` through a `ContextVar` therefore has each run's own keys masked,
and no run installs, removes or changes anything for another.
"""

import functools
import json
import logging
import re
import traceback
import warnings

from openarena import masking

# Pydantic quotes the value it refused, cut in the middle when long: half a key is not one `masking.mask` can find.
_INPUT_VALUE = re.compile(r", input_value=.{0,500}?(?=, input_type=)")  # bounded: pydantic quotes about 50 characters
# A file inlined in an error's or a log's text: a `data:` URI, or a run of base64 longer than anything to be read.
_DATA_URI = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,([A-Za-z0-9+/]+={0,2})")
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{512,}={0,2}")  # from a run's start: not at each of its characters
_WITHHELD = "(a log message that could not be masked was withheld)"


def clean(text: str) -> str:
    """`text` without the secrets of the run it leaves from."""
    return masking.mask(text, masking.secrets_of())


def clean_error(text: str) -> str:
    """`clean`, for the text of an error or a log line, which also loses what pydantic quotes and any inlined file."""
    text = clean(_INPUT_VALUE.sub("", text))
    text = _DATA_URI.sub(lambda m: f"<{m[1]}, {_size(m[2])} bytes>", text)
    return _BASE64.sub(lambda m: f"<base64, {_size(m[0])} bytes>", text)


def _size(base64: str) -> int:
    return len(base64.rstrip("=")) * 3 // 4


@functools.cache
def install() -> None:
    """Puts the mask on each way out, once per process."""
    _mask_log_records()
    _mask_warnings()
    _mask_spans()
    _mask_run_params()


def _mask_record(record: logging.LogRecord) -> None:
    said = record.getMessage()
    shown = clean_error(said)
    if shown != said:
        # Argument by argument where that says the same: a formatter may unpack them (uvicorn's access log does).
        args = record.args if isinstance(record.args, tuple) else ()
        args = tuple(clean_error(a) if isinstance(a, str) else a for a in args)
        if args and str(record.msg) % args == shown:
            record.args = args
        else:
            record.msg, record.args = shown, ()
    if record.exc_info:
        said = "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
        if (shown := clean_error(said)) != said:
            record.exc_text, record.exc_info = shown, None  # no handler left the exception to format itself
    if record.stack_info:
        record.stack_info = clean_error(record.stack_info)


def _mask_log_records() -> None:
    # The record factory, not a filter: it sees every logger's records, whatever handlers are added later.
    factory = logging.getLogRecordFactory()

    def record(*args, **kwargs):
        made = factory(*args, **kwargs)
        try:
            _mask_record(made)
        except Exception:  # never let an unmasked one through, nor break the caller's log call
            made.msg, made.args, made.exc_info, made.exc_text, made.stack_info = _WITHHELD, (), None, None, None
        return made

    logging.setLogRecordFactory(record)


def _mask_warnings() -> None:
    # `formatwarning`, not `showwarning`: `catch_warnings` and `captureWarnings` replace the latter.
    format_warning = warnings.formatwarning

    def formatwarning(message, category, filename, lineno, line=None):
        return clean_error(format_warning(message, category, filename, lineno, line))

    warnings.formatwarning = formatwarning


def _mask_spans() -> None:
    from mlflow.entities import SpanEvent, SpanStatus
    from mlflow.entities.span import LiveSpan
    from mlflow.tracing.utils import dump_span_attribute_value

    set_attribute, add_event, set_status = LiveSpan.set_attribute, LiveSpan.add_event, LiveSpan.set_status

    def masked(value, clean_with):
        """`value` as it is, or as `clean_with` leaves its JSON."""
        said = dump_span_attribute_value(value)
        shown = clean_with(said)
        if shown == said:
            return value
        try:
            return json.loads(shown)
        except ValueError:
            return shown

    def masked_attribute(span, key, value):
        said_by_error = "exception" in str(key) or "error" in str(key)  # MLflow warns of a key that is no text
        set_attribute(span, key, masked(value, clean_error if said_by_error else clean))

    def masked_event(span, event):
        attributes = {key: masked(value, clean_error) for key, value in (event.attributes or {}).items()}
        add_event(span, SpanEvent(event.name, event.timestamp, attributes))

    def masked_status(span, status):
        if isinstance(status, SpanStatus) and status.description:
            status = SpanStatus(status.status_code, clean_error(status.description))
        set_status(span, status)

    LiveSpan.set_attribute, LiveSpan.add_event, LiveSpan.set_status = masked_attribute, masked_event, masked_status


def _mask_run_params() -> None:
    # The framework logs each model's `api_base` as a run param, outside any span.
    import mlflow

    log_params, log_param = mlflow.log_params, mlflow.MlflowClient.log_param

    def masked(value):
        said = str(value)
        return value if (shown := clean(said)) == said else shown

    def masked_log_params(params, *args, **kwargs):
        return log_params({key: masked(value) for key, value in params.items()}, *args, **kwargs)

    def masked_log_param(client, run_id, key, value, *args, **kwargs):
        return log_param(client, run_id, key, masked(value), *args, **kwargs)

    mlflow.log_params, mlflow.MlflowClient.log_param = masked_log_params, masked_log_param
