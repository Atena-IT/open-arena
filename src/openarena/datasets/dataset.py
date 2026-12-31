# License Apache 2.0: (c) 2026 Atena-Reply

import hashlib
import itertools
import json as _json
import os
import re
from pathlib import Path

import synalinks
from synalinks.src.datasets.dataset import TOOLS_FIELD  # noqa: F401 — the request's `tools` field, re-exported for the tools program

from openarena.folders import file_digest, walk_files  # noqa: F401 — `walk_files` re-exported for the providers
from openarena.rendering import JINJA, MEDIA_DIR, MediaError, RenderError, RowTemplate, next_batch  # noqa: F401 — `JINJA` for who parses a template


def content_hash(parts) -> str:
    """The hash a cell is stored with of `parts`, `[name, digest]` pairs in order."""
    return hashlib.sha256(_json.dumps(parts).encode()).hexdigest()[:16]


class ToolsTemplate(RowTemplate):
    """The row's tools template, what it renders handed on in the wire shape (`tool_declarations`)."""

    def render(self, **row) -> str:
        return _json.dumps(tool_declarations(_json.loads(super().render(**row))))


# A parameter's type as Python names it, the way some datasets write it (`str`, `List[int]`, `int, optional`), in
# JSON Schema's words.
JSON_TYPES = {
    "str": "string", "string": "string",
    "int": "integer", "integer": "integer",
    "float": "number", "number": "number",
    "bool": "boolean", "boolean": "boolean",
    "list": "array", "tuple": "array", "array": "array",
    "dict": "object", "object": "object",
    "none": "null", "null": "null",
}


def tool_declarations(tools) -> list:
    """`tools` as a Chat Completions request declares them, from the shapes datasets ship them in.

    One declaration or a list of them. A bare `{name, description, parameters}` is wrapped as
    `{"type": "function", "function": ...}`, and parameters written as a mapping of fields made an object
    schema, a field required unless it has a `default` or its type says optional. Each field's type is put in
    JSON Schema's words, or left out when it names none. Anything else is handed on as it is, for the check
    that follows to name.
    """
    declared = []
    for tool in tools if isinstance(tools, list) else [tools]:
        if isinstance(tool, dict) and isinstance(tool.get("name"), str):
            # A flat declaration (`{"type": "function", "name": ...}`, as the Responses API writes it) keeps no `type` inside.
            tool = {"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}}
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
            tool = {**tool, "function": {**function, "parameters": _parameters(function["parameters"])}}
        declared.append(tool)
    return declared


def _parameters(parameters: dict) -> dict:
    # A schema says its `type` in words; a mapping of fields may hold a field named `type`, itself a mapping.
    schema = isinstance(parameters.get("type"), (str, list)) or isinstance(parameters.get("properties"), dict)
    if not schema and parameters and all(isinstance(field, dict) for field in parameters.values()):
        optional = [name for name, field in parameters.items() if "default" in field or "optional" in str(field.get("type", "")).lower()]
        parameters = {"type": "object", "properties": parameters, "required": [name for name in parameters if name not in optional]}
    if isinstance(parameters.get("properties"), dict):
        parameters = {**parameters, "properties": {name: _typed(field) for name, field in parameters["properties"].items()}}
    return parameters


def _typed(field):
    """A field with its type in JSON Schema's words (one it cannot name left out), and an array its `items`, which providers require."""
    if not isinstance(field, dict) or not isinstance(field.get("type"), str):
        return field
    words = [JSON_TYPES[word] for word in re.findall(r"[a-z]+", field["type"].lower()) if word in JSON_TYPES]
    rest = {key: value for key, value in field.items() if key != "type"}
    if not words:
        return rest
    if words[0] == "array" and "items" not in rest:
        rest["items"] = {"type": words[1]} if len(words) > 1 else {}  # `List[int]`: integers; `list`: anything
    return {**rest, "type": words[0]}


class Dataset(synalinks.datasets.Dataset):
    """The engine's streaming `Dataset`, with every hand-written schema closed at the door.

    Everything is the base class': `_iter_rows()` to implement, the three
    Jinja2 templates over a row (`input_template`, `output_template` and
    `tools_template`, the row's own tool declarations as a Chat Completions
    request carries them, with `row_schema` the row's shape without them),
    `limit`, `repeat`, `batch_size`, the `(x, y)` batches. Two differences.
    `_close_objects`: an `input_schema` or `output_schema` written by hand
    is marked closed, object by object, before the base class reads it. And
    the templates are compiled in the engine's `JINJA`, as `RowTemplate`s:
    each sees the whole row as `row` beside its columns, and has `fromjson`,
    `fromliteral`, `as_image` and `as_audio`.
    """

    def __init__(
        self,
        input_data_model=None,
        input_schema=None,
        input_template=None,
        output_data_model=None,
        output_schema=None,
        output_template=None,
        tools_template=None,
        batch_size=None,
        limit: int = None,
        repeat: int = 1,
        **kwargs,
    ):
        # Compiled first, so a template that does not parse fails before the source is opened (a Hub dataset downloaded).
        compiled = (
            None if input_template is None else RowTemplate(input_template, "input_template"),
            None if output_template is None else RowTemplate(output_template, "output_template"),
            None if tools_template is None else ToolsTemplate(tools_template, "tools_template"),
        )
        # synalinks compiles the templates in a Jinja environment of its own, which has no `fromjson`: it is handed
        # stand-ins, present where the templates are, and the engine's own replace them.
        super().__init__(
            input_data_model=input_data_model,
            input_schema=_coerce_schema(input_schema),
            input_template=None if input_template is None else "{}",
            output_data_model=output_data_model,
            output_schema=_coerce_schema(output_schema),
            output_template=None if output_template is None else "{}",
            tools_template=None if tools_template is None else "[]",
            batch_size=batch_size,
            limit=limit,
            repeat=repeat,
            **kwargs,
        )
        self.input_template, self.output_template, self.tools_template = input_template, output_template, tools_template
        self._input_tmpl, self._output_tmpl, self._tools_tmpl = compiled

    def __iter__(self):
        batches = super().__iter__()
        while (batch := next_batch(batches)) is not None:
            yield batch

    def _read_files(self, skip) -> dict[str, Path] | None:
        """The local files this dataset reads, by their name inside its source; None for one that reads none."""
        return None

    def files_hash(self, digests: dict, skip=None) -> str | None:
        """A hash of the content of the local files this dataset reads, for the cells cached under it (ABC-361).

        Names and content alone: not where the source is, when a file was written, or the order they are listed in.
        `digests` keeps each file's by its path, so datasets sharing a file read it once; `skip` is the run's state.
        Raises OSError when a file or folder cannot be read: what the files hold is then unknown, not changed.
        """
        return self.files_parts(digests, skip).get("files")

    def files_parts(self, digests: dict, skip=None) -> dict:
        """What a cell is stored with of those files: `files` (`files_hash`), and what the dataset tells apart in them
        (`_told_apart`); nothing for a dataset that reads none."""
        files = self._read_files(skip)
        if files is None:
            return {}
        parts = []
        for name in sorted(files):
            path = os.path.abspath(files[name])  # no `realpath`: a round trip per part of the path on a network disk
            if path not in digests:
                try:
                    digests[path] = file_digest(path)
                except OSError:
                    self._listed = frozenset()  # listed is not readable: `check_media` opens each again, to say which is not
                    raise
            parts.append([name, digests[path]])
        return {"files": content_hash(parts), **self._told_apart(parts)}

    def _told_apart(self, parts: list) -> dict:
        """Hashes of some of the files alone, beside `files`, which covers them all; `parts` are their `[name, digest]`."""
        return {}

    _media_folder = None
    _listed: frozenset = frozenset()  # the files inside that folder, when `files_hash` has walked and read them

    def _media_dir(self, folder) -> None:
        """Read a relative image or audio path in a row (`images/1.png`) from `folder`, the dataset's own."""
        self._media_folder = str(folder)
        for template in (self._input_tmpl, self._output_tmpl, self._tools_tmpl):
            if template is not None:
                template.template.globals[MEDIA_DIR] = str(folder)

    def check_media(self) -> None:
        """Check, before a row is sent, every image and audio file the rows name: it is there, inside the dataset's
        folder, under the cap. `MediaError` names the first bad row and its file. No media file is read.

        A row is checked by rendering the templates that make media parts, so only a dataset with a folder and such a
        template is walked. What else is wrong with a row, or with the source, is left to the run to say.
        """
        compiled = ((self._input_tmpl, self.input_template), (self._output_tmpl, self.output_template), (self._tools_tmpl, self.tools_template))
        templates = [t for t, source in compiled if t is not None and re.search("as_(image|audio)", source)]
        if not self._media_folder or not templates:
            return
        try:
            for number, row in enumerate(itertools.islice(self._iter_rows(), self.limit), 1):
                for template in templates:
                    try:
                        template.check_media(row, self._listed)
                    except (MediaError, RenderError, OSError) as e:
                        why = f"{e.filename} cannot be read: {e.strerror}" if isinstance(e, OSError) else str(e)
                        name = row.get("_path")
                        raise MediaError(f"row {number}{f' ({name})' if name else ''}: {why}") from None
                    except Exception:  # noqa: BLE001 - a row no template can render fails in the run, which says why
                        pass
        except MediaError:
            raise
        except Exception:  # noqa: BLE001 - so does a source that cannot be read to its end
            return


def _coerce_schema(schema):
    """Accept a JSON Schema as either a dict or a JSON-encoded string, its objects closed."""
    if schema is None:
        return None
    if isinstance(schema, str):
        return _close_objects(_json.loads(schema))
    if isinstance(schema, dict):
        return _close_objects(schema)
    raise TypeError(
        f"`schema` must be a dict or JSON string; got {type(schema).__name__}."
    )


# Keywords whose value is itself a schema, or a list of them. Walked so a
# nested object is closed too — OpenAI checks every level, not just the root.
_SCHEMA_VALUES = ("items", "additionalItems", "contains", "not", "if", "then", "else")
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_MAPS = ("properties", "$defs", "definitions", "patternProperties")


def _close_objects(schema):
    """Mark every object in `schema` closed, as strict structured output requires.

    A schema written by hand rarely says `additionalProperties: false`, and
    most providers do not care. OpenAI (and Azure, and the OpenAI-compatible
    providers the framework sends `strict: true` to) reject the request outright:

        Invalid schema for response_format 'structured_output':
        In context=(), 'additionalProperties' is required to be supplied
        and to be false.

    the framework turns that rejection into a `None` output rather than an error,
    so the model answers nothing on every row and the cell scores zero with
    zero tokens — which reads like a terrible model instead of a broken
    request. Closing the objects here, once, at the door of every dataset,
    keeps the same schema working on every provider: nobody minds a closed
    object, and the datasets never intended to allow extra keys anyway.

    An explicit `additionalProperties` is left alone, whatever it says.
    """
    if isinstance(schema, list):
        return [_close_objects(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    for key in _SCHEMA_MAPS:
        if isinstance(out.get(key), dict):
            out[key] = {k: _close_objects(v) for k, v in out[key].items()}
    for key in _SCHEMA_LISTS:
        if isinstance(out.get(key), list):
            out[key] = [_close_objects(v) for v in out[key]]
    for key in _SCHEMA_VALUES:
        if key in out:
            out[key] = _close_objects(out[key])
    if out.get("type") == "object" or "properties" in out:
        out.setdefault("additionalProperties", False)
    return out
