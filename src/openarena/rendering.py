# License Apache 2.0: (c) 2026 Atena-Reply

"""A dataset's templates, rendered within limits.

A template is a program: one loop or filter can ask for more memory or time than the machine has. So a row is rendered
in a process apart, which a limit ends while the sweep goes on. The process is kept for the rows that follow: starting
one costs more than rendering a thousand of them.

That process imports this module, which therefore imports nothing of the framework (seconds to load).
"""

import ast
import base64
import contextlib
import functools
import json as _json
import mimetypes
import os
import pickle
import random
import re
import select
import signal
import stat
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import jinja2
import jinja2.compiler
import jinja2.sandbox

# What one row may use: memory, seconds of computing (waiting for a busy machine does not count), and the size of what it
# renders to (five images of `MAX_MEDIA_BYTES` as base64 pass). `MAX_BATCH_BYTES` is for the rows of a batch together,
# which the sweep holds at once.
MEMORY_BYTES = 1 << 30
SECONDS = 30
MAX_ROW_BYTES = 200 << 20
MAX_BATCH_BYTES = 512 << 20
# A system prompt goes with every call at once: far more than any model reads.
MAX_PROMPT_BYTES = 10 << 20
# How many renderer processes wait for the next row (20 MB each); one more is started when more threads render at once.
_KEPT = 4
# Linux holds the renderer to its memory. macOS accepts that limit and ignores it: there this process looks, and stops it.
_WATCHED = sys.platform != "linux"
# shortcut: native Windows has neither `resource` nor SIGPROF, and openarena supports it through WSL: rendered here, unbounded.
_IN_PROCESS = sys.platform == "win32"
# An error carries what it failed on, a whole text for a JSON one: past this, its first words.
_MAX_ERROR_BYTES = 1 << 20
# The code a renderer process ends with when a row alone is more than it may hold.
_NO_MEMORY = 75
# What a renderer process is given of this one's environment, beside the path of its imports: how text and dates are read.
_ENVIRONMENT = ("LANG", "LC_ALL", "LC_CTYPE", "TZ", "PYTHONHOME", "PYTHONUTF8", "PYTHONHASHSEED", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
# A date column brings pandas, whose numerical libraries set memory aside for each CPU unless told to use one.
_ONE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

# Where a relative image or audio path in a row is read from: the folder of a dataset that has one (`FolderDataset`).
MEDIA_DIR = "__media_dir__"
# Set in a render that only checks a row's media files, none of which is read (`Dataset.check_media`): the paths a walk
# of the dataset's folder has already listed as files inside it.
CHECK_MEDIA = "__check_media__"
# The first bytes of the image formats providers take, for an image that comes without a file name.
_IMAGE_MAGIC = ((b"\x89PNG", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF8", "image/gif"), (b"RIFF", "image/webp"))
_URL = re.compile(r"(https?|data):")
# The most a local image or audio file may weigh. It goes into the message as base64 (a third larger), for every row of
# a batch: 20 MB is what OpenAI takes for an image and Gemini for a whole inline request; Anthropic's image limit is lower,
# and its provider says so. A URL is not read here, and the framework downloads one whole, with no limit.
MAX_MEDIA_BYTES = 20 * 1024 * 1024


class MediaError(ValueError):
    """A row's image or audio that cannot be read into its message."""


def _media(context, value) -> tuple[bytes | None, str]:
    """An image or audio value as `(bytes, file name)` when it holds the file, Hugging Face's undecoded
    `{bytes, path}`, or a local file of the dataset's folder, read here; else `(None, the URL)`.
    A row can come from someone else's dataset: a local path, or a `file:` URL, is read only from inside that folder.
    It is read here, and not left to synalinks (`allow_media_root`): that allowance is process-wide, so one dataset's
    folder would stay readable to every other dataset's rows, through a whole `image_url` part that skips this check."""
    if isinstance(value, dict):
        if isinstance(value.get("bytes"), (bytes, bytearray)) and value["bytes"]:
            return bytes(value["bytes"]), value.get("path") or ""
        value = value.get("path") or value.get("src")
    if not isinstance(value, str) or not value:
        raise MediaError(f"no image or audio in {value!r}")
    if _URL.match(value):
        return None, value
    folder = context.get(MEDIA_DIR)
    if not folder:
        raise MediaError(f"{value!r} is a local file, and only a `folder` dataset has a folder to read one from; use a URL")
    if value.startswith("file:"):
        value = urllib.request.url2pathname(urllib.parse.urlparse(value).path)
    if "\0" in value:
        raise MediaError(f"{value!r} holds a NUL byte, so it names no file")
    path = os.path.abspath(os.path.join(folder, value))
    checking = context.get(CHECK_MEDIA)
    # Listed already, so a file and inside the folder: its size is all a check still asks, without resolving it again.
    if checking is not None and path in checking and os.stat(path).st_size <= MAX_MEDIA_BYTES:
        return b"", path
    # Resolved once: the path that is checked is the path that is read, so a link repointed in between changes nothing.
    real = os.path.realpath(path)
    if not Path(real).is_relative_to(os.path.realpath(folder)):
        raise MediaError(f"{value!r} is outside the dataset's folder {folder}; an image or audio file is read only from inside it")
    # shortcut: O_NOFOLLOW (refuse a link at the last part of the path) is not on Windows, where only the single resolution guards.
    # O_NONBLOCK: opening a named pipe waits for a writer otherwise, before it can be refused as no file.
    fd = os.open(real, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise MediaError(f"{value!r} ({path}) is not a file")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as file:
        size = info.st_size
        raw = file.read(MAX_MEDIA_BYTES + 1) if size <= MAX_MEDIA_BYTES and checking is None else b""
    if size > MAX_MEDIA_BYTES or len(raw) > MAX_MEDIA_BYTES:
        raise MediaError(f"{value!r} ({path}) is {max(size, len(raw)):,} bytes, over the {MAX_MEDIA_BYTES:,}-byte limit for an image or audio file read into a message; use a smaller file")
    return raw, path


@jinja2.pass_context
def as_image(context, value) -> dict:
    """An image column's value as a chat message's `image_url` part: the file's bytes inlined, a URL left for
    synalinks to read, one batch at a time."""
    raw, where = _media(context, value)
    if raw is not None:
        mime = mimetypes.guess_type(where)[0] or next((m for magic, m in _IMAGE_MAGIC if raw.startswith(magic)), "image/png")
        where = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": where}}


def _audio_format(raw: bytes) -> str:
    """The format of audio bytes from their header: `flac`, `mp3`, `ogg`, else `wav`."""
    if raw.startswith(b"fLaC"):
        return "flac"
    if raw.startswith(b"ID3") or raw[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    if raw.startswith(b"OggS"):
        return "ogg"
    return "wav"


@jinja2.pass_context
def as_audio(context, value) -> dict:
    """An audio column's value as an `input_audio` part in its file's `format` (`wav`, `mp3`, `flac`): the
    file's bytes inlined, a URL left for synalinks to read, one batch at a time."""
    raw, where = _media(context, value)
    format = os.path.splitext(where.split("?")[0])[1].lstrip(".").lower() or (_audio_format(raw) if raw else "wav")
    if raw is not None:
        return {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": format}}
    return {"type": "input_audio", "input_audio": {"url": where, "format": format}}


class _CodeGenerator(jinja2.compiler.CodeGenerator):
    """Leaves a template's constant parts (`{{ "ab" * 3 }}`) to be computed with the row, where Jinja computes them as it
    compiles: compiling then costs the same whatever a template holds."""

    def _output_child_to_const(self, node, frame, finalize):
        if isinstance(node, jinja2.nodes.TemplateData):  # the text around the expressions
            return super()._output_child_to_const(node, frame, finalize)
        raise jinja2.nodes.Impossible()

    def visit_EvalContextModifier(self, node, frame):  # `{% autoescape ... %}`
        if all(isinstance(option.value, jinja2.nodes.Const) for option in node.options):
            return super().visit_EvalContextModifier(node, frame)
        for option in node.options:
            self.writeline(f"context.eval_ctx.{option.key} = ")
            self.visit(option.value, frame)
        frame.eval_ctx.volatile = True


# The templates' Jinja environment: an unknown variable is an error, as in synalinks. `fromjson` reads a column
# that holds JSON as text, the way many tool-calling datasets ship their tools and calls; `fromliteral` one
# written as Python writes a list (`"['$6', '$7']"`); `as_image` and `as_audio` make a column a message's part.
# Sandboxed: a template reads, loops over and filters a row, and sees no underscored attribute.
JINJA = jinja2.sandbox.SandboxedEnvironment(undefined=jinja2.StrictUndefined, optimized=False)
JINJA.code_generator_class = _CodeGenerator
JINJA.filters["fromjson"] = _json.loads
JINJA.filters["fromliteral"] = ast.literal_eval
JINJA.filters["as_image"] = as_image
JINJA.filters["as_audio"] = as_audio
# A system prompt's, as synalinks makes it: an unknown variable is empty.
_PROMPTS = jinja2.sandbox.SandboxedEnvironment(optimized=False)
_PROMPTS.code_generator_class = _CodeGenerator


class RenderError(ValueError):
    """A template whose rendering was stopped: it passed a limit."""


class RowTemplate:
    """A template that also sees the whole row as `row`: `row["Question Text"]` reads a column no identifier can name.

    A column called `row` keeps its own value. `name` is what an error calls the template.
    """

    def __init__(self, source: str, name: str = "template"):
        self.source, self.name = source, name
        # Compiled here for what is wrong with it to be said at once; the renderer process compiles its own.
        self.template = JINJA.from_string(source)
        names = {node.name for node in JINJA.parse(source).find_all(jinja2.nodes.Name)}
        self._columns = None if "row" in names else names
        self._random = re.search("random|lipsum", source) is not None

    def render(self, **row) -> str:
        return self._render(row, checking=None)

    def check_media(self, row: dict, listed: frozenset = frozenset()) -> None:
        """Render `row` to check the files its media filters name, reading none of them; `listed` as `CHECK_MEDIA` says."""
        self._render(row, checking=listed)

    def _render(self, row: dict, checking: frozenset | None) -> str:
        folder = self.template.globals.get(MEDIA_DIR)
        # Only the columns the template names: the others need not be copied, nor be something that can.
        row = row if self._columns is None else {key: value for key, value in row.items() if key in self._columns}
        # The media folder is the dataset's, never a column's: a row must not be able to move or switch off the check.
        values = {"row": row, **row, MEDIA_DIR: folder and os.path.abspath(folder)}
        value, size = _rendered(self.name, self.source, values, checking=checking, seeded=self._random)
        held = getattr(_batch, "size", None)
        if held is not None:
            _batch.size = held + size
            if _batch.size > MAX_BATCH_BYTES:
                raise RenderError(
                    f"`{self.name}`: the rows of one batch render to more than {MAX_BATCH_BYTES >> 20} MB together: "
                    "set a lower `batch_size` (a `harbor:` dataset is one batch: a lower `limit`), or make the templates produce less"
                )
        return value


def render_prompt(source: str, values: dict) -> str:
    """A system prompt's template (`prompt_template`), within a row's limits and `MAX_PROMPT_BYTES`."""
    text, _ = _rendered("prompt_template", source, values, prompt=True, seeded="random" in source)
    if len(text) > MAX_PROMPT_BYTES:
        raise RenderError(f"`prompt_template` renders to more than {MAX_PROMPT_BYTES >> 20} MB: make it produce less")
    return text


def _rendered(name: str, source: str, values: dict, *, checking: frozenset | None = None, prompt: bool = False, seeded: bool = False) -> tuple[str, int]:
    """What a template renders to, and its weight; or the error it raised."""
    request = (source, values, random.getstate() if seeded else None, prompt)
    try:
        data = pickle.dumps(request)
    except Exception as error:  # noqa: BLE001 - whatever a value raises when it is copied
        raise _not_sent(name, values, error, _cannot_copy) from None
    kind, value, size, state = _ask(name, checking, data)
    if state is not None:
        random.setstate(state)  # the picks go on from where this process was, as if it had made them
    if kind == "unread":
        raise _not_sent(name, values, value, lambda one: _ask(name, None, pickle.dumps(("", {"value": one}, None, prompt)))[0] == "unread")
    if kind == "error":
        raise value
    return value, size


def _cannot_copy(value) -> bool:
    try:
        pickle.dumps(value)
    except Exception:  # noqa: BLE001
        return True
    return False


def _not_sent(name: str, values: dict, error, fails) -> RenderError:
    """The error for a value the renderer process cannot be sent, naming the first column that `fails`."""
    column, value = next(((key, value) for key, value in values.items() if key != "row" and fails(value)), ("row", None))
    return RenderError(f"`{name}` reads {column!r}, a {type(value).__name__} that cannot be sent to the process that renders it ({error}): leave it out, or make it text")


_batch = threading.local()  # what the batch this thread is rendering has come to


def next_batch(batches):
    """The next of `batches`, None after the last, with what its rows render to bounded together (`MAX_BATCH_BYTES`)."""
    _batch.size = 0
    try:
        return next(batches, None)
    finally:
        _batch.size = None


# -- the renderer process, from this side ----------------------------------------------------------------------------------


class _Renderer:
    """A process that renders one row at a time, for one thread at a time."""

    def __init__(self):
        self.process = subprocess.Popen(
            # -P: the current folder is not on its path, unless it is on this process's.
            [sys.executable, "-P", "-c", f"from openarena.rendering import serve; serve({None if _WATCHED else MEMORY_BYTES}, {SECONDS}, {MAX_ROW_BYTES})"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**{key: os.environ[key] for key in _ENVIRONMENT if key in os.environ}, **_ONE_THREAD, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
            start_new_session=True,  # a Ctrl-C in the terminal is the sweep's to handle
        )
        self.listed = None

    def ask(self, name: str, checking: frozenset | None, request: bytes) -> tuple:
        try:
            if checking is not None and checking is not self.listed:  # every file of a folder: sent once, not with each row
                pickle.dump(checking, self.process.stdin)
                self.listed = checking
            pickle.dump((checking is not None, request), self.process.stdin)
            self.process.stdin.flush()
            if _WATCHED:
                answered = select.poll()  # not `select.select`, which takes no descriptor past 1,024
                answered.register(self.process.stdout, select.POLLIN)
                while not answered.poll(50):
                    if _resident(self.process.pid) > MEMORY_BYTES:
                        raise _stopped(name, "memory")
            return _read(name, pickle.load(self.process.stdout))
        except (EOFError, ConnectionError):  # it ended before its answer
            raise _stopped(name, self.process.wait()) from None
        except pickle.UnpicklingError:  # halfway through it, or what came is no answer and it still runs
            self.process.kill()
            raise _stopped(name, self.process.wait()) from None

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()
        self.process.stdout.close()
        with contextlib.suppress(OSError):  # what it was not there to read
            self.process.stdin.close()


_idle: list[_Renderer] = []
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_idle.clear)  # a forked copy of this process must not write to its renderers


def _ask(name: str, checking: frozenset | None, request: bytes) -> tuple:
    """What a renderer process answers to `request`, an idle one if there is, which is kept unless something went wrong."""
    if _IN_PROCESS:
        return _read(name, pickle.loads(_answer(checking, MAX_ROW_BYTES, request)))
    try:
        renderer = _idle.pop()
    except IndexError:
        renderer = _Renderer()
    if renderer.process.poll() is not None:  # something ended it since
        renderer.stop()
        renderer = _Renderer()
    keep = False
    try:
        answer = renderer.ask(name, checking, request)
        keep = len(_idle) < _KEPT
    finally:
        if keep:
            _idle.append(renderer)
        else:
            renderer.stop()
    return answer


def _read(name: str, answer: tuple) -> tuple:
    if answer[0] == "stopped":
        raise _stopped(name, answer[1])
    return answer


def _stopped(name: str, why: str | int) -> RenderError:
    """The error for a rendering that was stopped: the limit it passed, or the code its process ended with."""
    less = "make it do less (a smaller repeat, loop or filter)"
    row = "" if name == "prompt_template" else " a row"
    if why in ("memory", _NO_MEMORY):
        return RenderError(f"`{name}` needs more than {MEMORY_BYTES / (1 << 30):g} GB of memory to render{row}: {less}")
    if why == "size":
        return RenderError(f"`{name}` renders{row} to more than {MAX_ROW_BYTES >> 20} MB: {less}")
    if why == -signal.SIGPROF:
        return RenderError(f"`{name}` takes more than {SECONDS} seconds of computing to render{row}: {less}")
    return RenderError(f"`{name}` could not be rendered: its process ended with code {why}")


def _resident(pid: int) -> int:
    """The memory a process holds, in bytes: 0 when it has ended."""
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout or 0) * 1024


# -- the renderer process itself ---------------------------------------------------------------------------------------------


def serve(memory: int | None, seconds: int, most: int) -> None:
    """Answer on the standard output each row asked for on the standard input, until it closes."""
    signal.signal(signal.SIGPROF, signal.SIG_DFL)  # ends the process, whatever it is computing
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})
    if memory is not None:
        import resource

        held = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        resource.setrlimit(resource.RLIMIT_AS, (held + memory if hard == resource.RLIM_INFINITY else min(held + memory, hard), hard))
    # What anything prints goes to the standard error, and only answers to where they are read.
    asked, answers = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    listed = frozenset()
    while True:
        try:
            request = pickle.load(asked)
        except EOFError:
            return
        except MemoryError:  # half read, so nothing that follows can be
            os._exit(_NO_MEMORY)
        if isinstance(request, frozenset):
            listed = request
            continue
        checking, data = request
        del request
        signal.setitimer(signal.ITIMER_PROF, seconds)
        answer = _answer(listed if checking else None, most, data)
        signal.setitimer(signal.ITIMER_PROF, 0)
        answers.write(answer)
        answers.flush()


@functools.lru_cache(maxsize=32)
def _compiled(source: str, prompt: bool) -> jinja2.Template:
    return (_PROMPTS if prompt else JINJA).from_string(source)


def _answer(checking: frozenset | None, most: int, request: bytes) -> bytes:
    """A row through a template: `(kind, what it rendered or raised, its size, the state of random)`."""
    try:
        source, values, state, prompt = pickle.loads(request)
    except MemoryError:
        return _packed("stopped", "memory")
    except Exception as error:  # noqa: BLE001 - a value of a type this process does not have
        return _packed("unread", str(error)[:1000])
    try:
        if state is not None:
            random.setstate(state)
        text = _compiled(source, prompt).render(values if prompt else {**values, CHECK_MEDIA: checking})
        size = _weight(text)
        answer = _packed("text", text, size, state and random.getstate()) if size <= most else b""
        return answer if 0 < len(answer) <= most else _packed("stopped", "size")
    except MemoryError:
        return _packed("stopped", "memory")
    except Exception as error:  # noqa: BLE001 - whatever a template raises is the row's error, raised where it was asked for
        try:
            answer = _packed("error", error, state=state and random.getstate())
            pickle.loads(answer)  # some errors are written and cannot be read back
            if len(answer) <= _MAX_ERROR_BYTES:
                return answer
        except Exception:  # noqa: BLE001
            pass
        return _packed("error", (ValueError if isinstance(error, ValueError) else RuntimeError)(f"{type(error).__name__}: {error}"[:_MAX_ERROR_BYTES]))


def _weight(text: str) -> int:
    """What a rendered row holds in memory once read as JSON: `[],[],[]` takes 20 times its length, and one emoji makes
    each character of its string take 4 bytes."""
    try:
        values = [_json.loads(text)]
    except (ValueError, RecursionError):  # no JSON: refused where it is read
        return len(text)
    total = 0
    while values:
        value = values.pop()
        total += sys.getsizeof(value)
        if isinstance(value, (list, dict)):
            values.extend(value)
            if isinstance(value, dict):
                values.extend(value.values())
    return total


def _packed(kind: str, value, size: int = 0, state=None) -> bytes:
    return pickle.dumps((kind, value, size, state))
