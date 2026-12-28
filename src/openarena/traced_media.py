# License Apache 2.0: (c) 2026 Atena-Reply

"""No file a call inlines is stored in a trace: its kind and size stand for its bytes.

The framework's monitor hands each call's inputs and outputs to MLflow's `LiveSpan.set_inputs` and `set_outputs`,
with each image or clip inlined as base64 (up to 20 MB a file, in `messages` and again in `data`). `install` swaps
each for `<image/png, 1234 bytes>` before MLflow reads them, on a copy: what the model receives keeps its bytes.
"""

import functools
import re

# A file in a `data:` URI, wherever the URI is: an `image_url` part, a field, the middle of a prompt.
_DATA_URI = re.compile(r"data:([\w.+-]+/[\w.+-]+)?(?:;[\w.+=-]+)*;base64,([A-Za-z0-9+/]+={0,2})")
_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")
# What an `input_audio` part or the framework's `Audio` names in `format`.
_AUDIO = (None, "wav", "mp3", "flac", "ogg", "opus", "aac", "m4a", "webm", "pcm16")


def without_files(value):
    """`value` with each inlined file as its kind and size, in a copy."""
    if isinstance(value, str):
        return _DATA_URI.sub(lambda m: _placeholder(m[1] or "file", m[2]), value)
    if isinstance(value, (list, tuple)):
        return [without_files(v) for v in value]
    if not isinstance(value, dict):
        return value
    shown = {k: without_files(v) for k, v in value.items()}
    data = value.get("data")
    if isinstance(data, str) and _BASE64.fullmatch(data) and (kind := _kind(value)):
        shown["data"] = _placeholder(kind, data)
    return shown


def _kind(part: dict) -> str | None:
    """What `part["data"]` holds where the part says it holds a file (`input_audio`, the framework's `Image` and
    `Audio`, an MCP image): the base64 alphabet alone says nothing, since a DNA sequence is written in it too."""
    for key in ("mime_type", "media_type", "mimeType"):
        if key in part:
            return part[key] or "file"
    if "format" in part and part["format"] in _AUDIO:
        return f"audio/{part['format'] or 'wav'}"
    return None


def _placeholder(kind: str, data: str) -> str:
    return f"<{kind}, {len(data.rstrip('=')) * 3 // 4} bytes>"


@functools.cache
def install() -> None:
    """Puts `without_files` in front of every MLflow span's inputs and outputs, once per process."""
    from mlflow.entities.span import LiveSpan

    set_inputs, set_outputs = LiveSpan.set_inputs, LiveSpan.set_outputs
    LiveSpan.set_inputs = lambda span, inputs: set_inputs(span, without_files(inputs))
    LiveSpan.set_outputs = lambda span, outputs: set_outputs(span, without_files(outputs))
