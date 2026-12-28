# License Apache 2.0: (c) 2026 Atena-Reply

"""No file a call inlines is stored in a trace: its kind and size stand for its bytes.

The framework's monitor hands each call's inputs and outputs to MLflow's `LiveSpan.set_inputs` and `set_outputs`,
with each image or clip inlined as base64 (up to 20 MB a file, in `messages` and again in `data`). `install` swaps
each for `<image/png, 1234 bytes>` before MLflow reads them, on a copy: what the model receives keeps its bytes.
"""

import functools
import re

# A file in a `data:` URI, wherever the URI is: an `image_url` part, a field, the middle of a prompt.
# A parameter stops at the next `data:`: one that runs past it makes each `data:` read the rest of the text.
_URI_HEAD = r"data:([\w.+-]+/[\w.+-]+)?(?:;(?:(?!data:)[^;,\s])*)*;base64,"
_DATA_URI = re.compile(_URI_HEAD + r"([A-Za-z0-9+/]+={0,2})")
# Base64 wrapped over lines, as `base64` writes a file: read so where all of a string is one file, not inside a prompt.
_BASE64 = re.compile(r"[A-Za-z0-9+/\r\n]+(?:={1,2}[\r\n]*)?")
_WHOLE_URI = re.compile(_URI_HEAD + f"({_BASE64.pattern})")
# The extensions of audio files, which the framework's `Audio` names in `format`.
_AUDIO = ("wav", "mp3", "flac", "ogg", "oga", "opus", "aac", "m4a", "mp4", "webm", "weba", "aiff", "aif", "aifc", "wma", "amr", "mpeg", "mpga", "au", "caf", "pcm16")


def without_files(value):
    """`value` with each inlined file as its kind and size, in a copy."""
    if isinstance(value, str):
        if whole := _WHOLE_URI.fullmatch(value):
            return _placeholder(whole[1] or "file", whole[2])
        return _DATA_URI.sub(lambda m: _placeholder(m[1] or "file", m[2]), value)
    if isinstance(value, (list, tuple)):
        return [without_files(v) for v in value]
    if not isinstance(value, dict):
        return value
    shown = {k: without_files(v) for k, v in value.items()}
    for key in ("data", "base64"):  # `base64` is LangChain's name for it, in the steps of an agent server
        data = value.get(key)
        if isinstance(data, str) and _BASE64.fullmatch(data) and (kind := _kind(value)):
            shown[key] = _placeholder(kind, data)
    # An `input_audio` part holds a file whatever its `format`, which `as_audio` takes from the file's extension.
    audio = value.get("input_audio")
    if isinstance(audio, dict) and isinstance(data := audio.get("data"), str):
        shown["input_audio"] = {**shown["input_audio"], "data": _placeholder(f"audio/{audio.get('format') or 'wav'}", data)}
    return shown


def _kind(part: dict) -> str | None:
    """What `part["data"]` holds where the part says it holds a file (the framework's `Image` and `Audio`, an MCP
    image): the base64 alphabet alone says nothing, since a DNA sequence is written in it too."""
    for key in ("mime_type", "media_type", "mimeType"):
        if key in part:
            return part[key] or "file"
    if str(part.get("format")).lower() in _AUDIO:  # the framework's `Audio`, whose `get_json` holds no more than this
        return f"audio/{part['format']}"
    return None


def _placeholder(kind: str, data: str) -> str:
    return f"<{kind}, {len(''.join(data.split()).rstrip('=')) * 3 // 4} bytes>"


@functools.cache
def install() -> None:
    """Puts `without_files` in front of every MLflow span's inputs and outputs, once per process."""
    from mlflow.entities.span import LiveSpan

    set_inputs, set_outputs = LiveSpan.set_inputs, LiveSpan.set_outputs
    LiveSpan.set_inputs = lambda span, inputs: set_inputs(span, without_files(inputs))
    LiveSpan.set_outputs = lambda span, outputs: set_outputs(span, without_files(outputs))
