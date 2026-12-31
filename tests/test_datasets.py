# License Apache 2.0: (c) 2026 Atena-Reply

"""The engine's `Dataset` and its file providers, as a run reads them.

What every provider inherits: a hand-written schema closed at the door, the
templates rendered over each row, `limit`, `repeat` and `batch_size` shaping
the batches, the length the trainer asks for. Then the registry that turns a
YAML entry into a provider, and the three providers that read files: `local`,
`folder`, `huggingface` (its loader faked, no download).
"""

import json
import os
import contextlib
import errno
import shutil

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import jinja2
import pytest
import synalinks

from openarena.datasets import get, load_dataset_from_config
from openarena.datasets.dataset import MEDIA_DIR, Dataset, MediaError, _close_objects, _coerce_schema
from openarena.datasets.folder_dataset import FolderDataset
from openarena.datasets.huggingface_dataset import HuggingFaceDataset
from openarena.datasets.local_dataset import LocalDataset
from openarena import rendering

ROWS = [{"q": "2+2", "a": "4"}, {"q": "3+3", "a": "6"}, {"q": "4+4", "a": "8"}]
TEMPLATES = {"input_template": '{"q": {{ q | tojson }}}', "output_template": '{"a": {{ a | tojson }}}'}
Q_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
A_SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


class Rows(Dataset):
    """A dataset over rows held in memory: the base class, and nothing else. Schemas unless told otherwise."""

    def __init__(self, rows=ROWS, **kwargs):
        super().__init__(**{**TEMPLATES, "input_schema": Q_SCHEMA, "output_schema": A_SCHEMA, **kwargs})
        self.rows = list(rows)

    def _iter_rows(self):
        yield from self.rows

    def __len__(self):
        return self._total_batches(len(self.rows) if self.limit is None else min(self.limit, len(self.rows)))


@pytest.fixture
def rendered_here(monkeypatch):
    """Rows rendered in this process, for a test that changes what the renderer process would not see: a limit, a function of `os`."""
    monkeypatch.setattr(rendering, "_IN_PROCESS", True)


def _json(batch):
    return [[item.get_json() for item in side] for side in batch]


# -- schemas closed at the door --------------------------------------------------


def test_every_object_of_a_hand_written_schema_is_closed_at_every_level():
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "object", "properties": {"city": {"type": "string"}}},
            "steps": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}}}},
            "either": {"anyOf": [{"type": "object", "properties": {}}, {"type": "string"}]},
        },
        "$defs": {"Call": {"properties": {"name": {"type": "string"}}}},
    }
    closed = _close_objects(schema)
    assert closed["additionalProperties"] is False
    assert closed["properties"]["answer"]["additionalProperties"] is False
    assert closed["properties"]["steps"]["items"]["additionalProperties"] is False
    assert closed["properties"]["either"]["anyOf"][0]["additionalProperties"] is False
    assert "additionalProperties" not in closed["properties"]["either"]["anyOf"][1]
    assert closed["$defs"]["Call"]["additionalProperties"] is False  # `properties` alone marks an object
    assert "additionalProperties" not in schema  # the schema given is left as it was
    assert "additionalProperties" not in closed["properties"]["steps"]  # an array is not an object


def test_an_explicit_additional_properties_is_kept_whatever_it_says():
    schema = {"type": "object", "properties": {"x": {"type": "object", "additionalProperties": True}}, "additionalProperties": {"type": "string"}}
    closed = _close_objects(schema)
    assert closed["additionalProperties"] == {"type": "string"}
    assert closed["properties"]["x"]["additionalProperties"] is True


def test_a_schema_may_be_a_json_string_and_nothing_else():
    assert _coerce_schema(None) is None
    assert _coerce_schema(json.dumps(Q_SCHEMA)) == {**Q_SCHEMA, "additionalProperties": False}
    for not_a_schema in (42, [Q_SCHEMA]):
        with pytest.raises(TypeError, match="dict or JSON string"):
            _coerce_schema(not_a_schema)


def test_the_dataset_reads_its_schemas_closed_and_the_rows_against_them():
    ds = Rows(input_schema=json.dumps(Q_SCHEMA), output_schema=A_SCHEMA, batch_size=3)
    assert ds.input_schema["additionalProperties"] is False and ds.output_schema["additionalProperties"] is False
    assert ds.input_data_model is None and ds.output_data_model is None
    [(x, y)] = list(ds)
    assert x[0].get_schema() == ds.input_schema and y[0].get_schema() == ds.output_schema
    assert _json((x, y)) == [[{"q": r["q"]} for r in ROWS], [{"a": r["a"]} for r in ROWS]]


def test_without_a_schema_the_rows_are_chat_messages():
    ds = Rows(
        input_template='{"messages": [{"role": "user", "content": {{ q | tojson }}}]}',
        output_template='{"role": "assistant", "content": {{ a | tojson }}}',
        input_schema=None,
        output_schema=None,
        batch_size=1,
    )
    assert ds.input_data_model is synalinks.ChatMessages and ds.output_data_model is synalinks.ChatMessage
    (x, y) = next(iter(ds))
    assert isinstance(x[0], synalinks.ChatMessages) and isinstance(y[0], synalinks.ChatMessage)
    assert y[0].get_json()["content"] == "4"


# -- rows into batches -------------------------------------------------------------


def test_batches_are_filled_to_batch_size_and_the_last_one_flushed():
    assert [len(x) for x, _ in Rows(batch_size=2)] == [2, 1]
    assert len(Rows(batch_size=2)) == 2
    [(x, _)] = list(Rows(batch_size=None))  # no size: everything in one batch
    assert len(x) == 3 and len(Rows(batch_size=None)) == 1
    assert Rows(batch_size=None, rows=[])._total_batches(0) == 0


def test_limit_caps_the_rows_read_and_repeat_copies_each_one_in_a_row():
    assert _json(next(iter(Rows(limit=2, batch_size=5))))[0] == [{"q": "2+2"}, {"q": "3+3"}]
    assert len(Rows(limit=2, batch_size=5)) == 1
    [(x, y)] = list(Rows(repeat=2, batch_size=None))
    assert [r["q"] for r in _json((x,))[0]] == ["2+2", "2+2", "3+3", "3+3", "4+4", "4+4"]
    assert [r["a"] for r in _json((y,))[0]] == ["4", "4", "6", "6", "8", "8"]  # the target repeated with its row
    assert len(Rows(repeat=2, batch_size=4)) == 2  # 3 rows x 2 = 6, in batches of 4
    with pytest.raises(ValueError, match="`repeat` must be a positive int"):
        Rows(repeat=0)


def test_an_inputs_only_dataset_yields_batches_without_targets():
    ds = Rows(output_template=None, output_schema=None, batch_size=None)
    [batch] = list(ds)
    assert len(batch) == 1 and ds.output_data_model is None
    (x,) = ds.materialize()
    assert len(x) == 3


def test_a_template_needs_every_variable_it_names_and_the_input_template_is_required():
    with pytest.raises(jinja2.UndefinedError):
        list(Rows(input_template='{"q": "{{ question }}"}'))
    with pytest.raises(TypeError, match="StrictUndefined is not JSON serializable"):  # the same miss, through `tojson`
        list(Rows(input_template='{"q": {{ question | tojson }}}'))
    with pytest.raises(ValueError, match="`input_template` is required"):
        Rows(input_template=None)
    with pytest.raises(ValueError, match="not both"):
        Rows(input_data_model=synalinks.ChatMessages)  # beside the schema
    with pytest.raises(ValueError, match="require `output_template`"):
        Rows(output_template=None, output_schema=A_SCHEMA)


# -- what a template sees ----------------------------------------------------------


def test_the_whole_row_is_row_for_a_column_no_name_can_reach():
    ds = Rows(rows=[{"Question Text": "2+2", "a": "4"}], input_template='{"q": {{ row["Question Text"] | tojson }}}')
    assert _json(next(iter(ds)))[0] == [{"q": "2+2"}]


def test_a_column_named_row_keeps_its_own_value():
    ds = Rows(rows=[{"row": "2+2", "a": "4"}], input_template='{"q": {{ row | tojson }}}')
    assert _json(next(iter(ds)))[0] == [{"q": "2+2"}]


def test_fromjson_reads_a_column_that_holds_json_text():
    calls = json.dumps([{"name": "get_weather", "arguments": {"city": "Rome"}}])
    ds = Rows(rows=[{"q": "Weather?", "a": calls}], output_template='{"a": {{ (a | fromjson)[0].name | tojson }}}')
    assert _json(next(iter(ds)))[1] == [{"a": "get_weather"}]


def test_fromliteral_reads_a_list_written_as_python_writes_it():
    ds = Rows(rows=[{"q": "Cost?", "a": "['$6', '$7']"}], output_template='{"a": {{ (a | fromliteral)[1] | tojson }}}')
    assert _json(next(iter(ds)))[1] == [{"a": "$7"}]


# -- images and audio, as parts of the message ------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + bytes(8)
WITH_MEDIA = '{"messages": [{"role": "user", "content": [{"type": "text", "text": {{ q | tojson }}}, {{ m | %s | tojson }}]}]}'


def _part(media, filter="as_image"):
    """The media part the model is sent for one row whose column `m` holds `media`."""
    ds = Rows(rows=[{"q": "What is shown?", "m": media, "a": "4"}], input_template=WITH_MEDIA % filter, input_schema=None)
    [[x], _] = _json(next(iter(ds)))
    text, part = x["messages"][0]["content"]
    assert text == {"type": "text", "text": "What is shown?"}
    return part


def test_an_image_held_as_bytes_is_inlined_and_one_elsewhere_is_left_to_be_read_with_its_batch():
    import base64

    inline = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    assert _part({"bytes": PNG, "path": None}) == {"type": "image_url", "image_url": {"url": inline}}  # the type read off its first bytes
    assert _part({"bytes": PNG, "path": "chart.jpg"})["image_url"]["url"].startswith("data:image/jpeg;base64,")  # else its name's
    assert _part("https://example.com/cat.png") == {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}


def test_an_audio_part_keeps_its_files_format():
    import base64

    assert _part({"bytes": b"fLaC", "path": "clip.flac"}, "as_audio") == {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(b"fLaC").decode(), "format": "flac"},
    }
    assert _part("https://example.com/a.mp3?sig=1", "as_audio") == {
        "type": "input_audio",
        "input_audio": {"url": "https://example.com/a.mp3?sig=1", "format": "mp3"},
    }
    with pytest.raises(ValueError, match="no image or audio"):
        _part(None, "as_audio")


def test_a_folder_datasets_relative_image_is_read_from_the_folder(tmp_path):
    import base64

    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "1.png").write_bytes(PNG)
    (tmp_path / "1.json").write_text(json.dumps({"q": "What is shown?", "image": "images/1.png"}))
    ds = FolderDataset(tmp_path, input_template=WITH_MEDIA.replace("m |", "image |") % "as_image")
    [x] = _json(next(iter(ds)))[0]  # inputs only: no expected answer
    assert x["messages"][0]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(PNG).decode()}"


def _folder_part(tmp_path, media, filter="as_image"):
    """The media part for a row of a folder dataset (`tmp_path / "ds"`) whose column `m` holds `media`."""
    (tmp_path / "ds").mkdir(exist_ok=True)
    (tmp_path / "ds" / "1.json").write_text(json.dumps({"q": "What is shown?", "m": media}))
    [x] = _json(next(iter(FolderDataset(tmp_path / "ds", input_template=WITH_MEDIA % filter))))[0]
    return x["messages"][0]["content"][1]


@pytest.mark.parametrize("filter", ["as_image", "as_audio"])
@pytest.mark.parametrize("where", ["absolute", "file_url", "parent", "climbs_out"])
def test_a_row_cannot_make_media_read_a_file_outside_the_datasets_folder(tmp_path, filter, where):
    secret = tmp_path / "secret.png"
    media = {"absolute": str(secret), "file_url": secret.as_uri(), "parent": "../secret.png", "climbs_out": "images/../../secret.png"}[where]
    with pytest.raises(ValueError, match="outside the dataset's folder"):
        _folder_part(tmp_path, media, filter)


@pytest.mark.parametrize("filter", ["as_image", "as_audio"])
def test_a_row_cannot_set_the_media_folder_itself(tmp_path, filter):
    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "1.json").write_text(json.dumps({"q": "?", "m": "/etc/hostname", MEDIA_DIR: "/"}))
    with pytest.raises(ValueError, match="outside the dataset's folder"):
        _json(next(iter(FolderDataset(tmp_path / "ds", input_template=WITH_MEDIA % filter))))
    ds = Rows(rows=[{"q": "?", "m": "/etc/hostname", MEDIA_DIR: "/"}], input_template=WITH_MEDIA % filter, input_schema=None)
    with pytest.raises(ValueError, match="`folder` dataset"):
        _json(next(iter(ds)))


def test_a_symlink_in_the_datasets_folder_cannot_lead_out_of_it(tmp_path):
    (tmp_path / "secret.png").write_bytes(PNG)
    (tmp_path / "ds").mkdir()
    try:
        (tmp_path / "ds" / "link.png").symlink_to(tmp_path / "secret.png")
    except OSError:
        pytest.skip("symlinks are not allowed here")
    with pytest.raises(ValueError, match="outside the dataset's folder"):
        _folder_part(tmp_path, "link.png")


def _swap_after_resolving(monkeypatch, name, swap):
    """Run `swap()` right after the engine resolves the path of a file called `name`: a link repointed between the
    check and the read, as another process could do it."""
    resolve = os.path.realpath

    def realpath(path, *args, **kwargs):
        out = resolve(path, *args, **kwargs)
        if os.path.basename(str(path)) == name:
            swap()
        return out

    monkeypatch.setattr(os.path, "realpath", realpath)


def _folder_with_link(tmp_path):
    """`ds/media/link.png`, a link to the folder's own `ok.png`; `secret.png` outside it holds other bytes."""
    media = tmp_path / "ds" / "media"
    media.mkdir(parents=True)
    (media / "ok.png").write_bytes(PNG)
    (tmp_path / "secret.png").write_bytes(PNG + b"secret")
    try:
        (media / "link.png").symlink_to(media / "ok.png")
    except OSError:
        pytest.skip("symlinks are not allowed here")
    return media


def test_a_link_repointed_after_the_check_does_not_read_what_was_not_checked(tmp_path, monkeypatch, rendered_here):
    import base64

    media = _folder_with_link(tmp_path)

    def repoint():
        (media / "link.png").unlink()
        (media / "link.png").symlink_to(tmp_path / "secret.png")

    _swap_after_resolving(monkeypatch, "link.png", repoint)
    url = _folder_part(tmp_path, "media/link.png")["image_url"]["url"]
    assert url == f"data:image/png;base64,{base64.b64encode(PNG).decode()}"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="Windows has no O_NOFOLLOW: a file swapped for a link after the check is read")
def test_a_file_swapped_for_a_link_after_the_check_is_not_followed(tmp_path, monkeypatch, rendered_here):
    media = _folder_with_link(tmp_path)

    def swap():
        (media / "ok.png").unlink()
        (media / "ok.png").symlink_to(tmp_path / "secret.png")

    _swap_after_resolving(monkeypatch, "ok.png", swap)
    with pytest.raises(OSError):
        _folder_part(tmp_path, "media/ok.png")


def test_a_directory_named_as_media_is_refused_by_name_and_its_descriptor_is_closed(tmp_path, monkeypatch, rendered_here):
    (tmp_path / "ds" / "media" / "dir.png").mkdir(parents=True)
    opened = []
    open_ = os.open
    monkeypatch.setattr(os, "open", lambda *a, **k: opened.append(open_(*a, **k)) or opened[-1])
    with pytest.raises(ValueError, match=r"dir\.png.* is not a file"):
        _folder_part(tmp_path, "media/dir.png")
    [fd] = opened
    with pytest.raises(OSError):
        os.fstat(fd)  # closed


def test_a_media_file_over_the_size_limit_is_refused_before_it_is_read(tmp_path):
    from openarena.rendering import MAX_MEDIA_BYTES

    (tmp_path / "ds" / "media").mkdir(parents=True)
    with open(tmp_path / "ds" / "media" / "big.png", "wb") as big:
        big.truncate(MAX_MEDIA_BYTES + 1)  # sparse: no 20 MB on disk, and the check never reads it
    with pytest.raises(ValueError, match=rf"big\.png.*{MAX_MEDIA_BYTES + 1:,} bytes, over the {MAX_MEDIA_BYTES:,}-byte limit"):
        _folder_part(tmp_path, "media/big.png")


def test_a_media_file_exactly_at_the_size_limit_is_read(tmp_path, monkeypatch, rendered_here):
    monkeypatch.setattr("openarena.rendering.MAX_MEDIA_BYTES", len(PNG))
    (tmp_path / "ds" / "media").mkdir(parents=True)
    (tmp_path / "ds" / "media" / "1.png").write_bytes(PNG)
    assert _folder_part(tmp_path, "media/1.png")["image_url"]["url"].startswith("data:image/png;base64,")
    (tmp_path / "ds" / "media" / "2.png").write_bytes(PNG + b"x")
    with pytest.raises(ValueError, match="over the"):
        _folder_part(tmp_path, "media/2.png")


def test_media_inside_the_datasets_folder_is_read_by_path_or_file_url(tmp_path):
    import base64

    inside = tmp_path / "ds" / "images" / "1.png"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(PNG)
    for media in ("images/1.png", "images/../images/1.png", str(inside), inside.as_uri()):
        assert _folder_part(tmp_path, media)["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(PNG).decode()}"


def _sent(part):
    """`part` as the language model sends it: through synalinks' per-batch resolver, which reads a local file only
    under a root given to `synalinks.allow_media_root`. The engine gives none, so only an inlined file passes."""
    import asyncio

    from synalinks.src.backend.pydantic.media import resolve_content_media

    messages = [{"role": "user", "content": [part]}]
    asyncio.run(resolve_content_media(messages))
    return messages[0]["content"][0]


def test_a_folder_datasets_image_and_audio_reach_the_provider_as_inline_data(tmp_path):
    (tmp_path / "ds" / "media").mkdir(parents=True)
    (tmp_path / "ds" / "media" / "1.png").write_bytes(PNG)
    (tmp_path / "ds" / "media" / "1.flac").write_bytes(b"fLaC")
    assert _sent(_folder_part(tmp_path, "media/1.png"))["image_url"]["url"].startswith("data:image/png;base64,")
    audio = _sent(_folder_part(tmp_path, "media/1.flac", "as_audio"))["input_audio"]
    assert audio == {"data": "ZkxhQw==", "format": "flac"}  # b"fLaC"


def test_a_whole_media_part_in_a_row_cannot_read_a_file_even_from_a_datasets_own_folder(tmp_path):
    # A row that holds the whole part never passes through `as_image`, so nothing but synalinks stands between it and
    # the file. The engine allows no folder to synalinks (the allowance is process-wide, and would let one dataset's
    # rows read another's folder), so the part is refused whatever the folders loaded before it.
    (tmp_path / "ds" / "media").mkdir(parents=True)
    (tmp_path / "ds" / "media" / "1.png").write_bytes(PNG)
    assert _folder_part(tmp_path, "media/1.png")["image_url"]["url"].startswith("data:")  # the folder dataset has been read
    (tmp_path / "secret.png").write_bytes(PNG)
    for target in (tmp_path / "ds" / "media" / "1.png", tmp_path / "secret.png"):
        part = {"type": "image_url", "image_url": {"url": target.as_uri()}}
        with pytest.raises(PermissionError, match="outside the allowed media roots"):
            _sent(part)


def test_a_local_file_is_refused_where_the_dataset_has_no_folder():
    with pytest.raises(ValueError, match="`folder` dataset"):
        _part("/etc/hostname")
    with pytest.raises(ValueError, match="`folder` dataset"):
        _part("file:///etc/hostname", "as_audio")


def test_hugging_face_images_and_audio_are_read_undecoded():
    import datasets

    from openarena.datasets.huggingface_dataset import undecoded

    # Stored as the Hub stores them, `{bytes, path}`, then typed: decoding either would need Pillow or torchcodec.
    rows = datasets.Dataset.from_dict(
        {"q": ["What?"], "image": [{"bytes": PNG, "path": "a.png"}], "audio": [{"bytes": b"RIFF", "path": "a.wav"}]}
    ).cast_column("image", datasets.Image()).cast_column("audio", datasets.Audio())
    row = undecoded(datasets.DatasetDict({"test": rows}))["test"][0]
    assert row["image"] == {"bytes": PNG, "path": "a.png"} and row["audio"] == {"bytes": b"RIFF", "path": "a.wav"}


# -- the registry ----------------------------------------------------------------


def test_the_registry_names_every_provider_and_lists_them_on_a_miss():
    assert get("local") is LocalDataset and get("folder") is FolderDataset and get("huggingface") is HuggingFaceDataset
    with pytest.raises(KeyError, match="Unknown dataset provider 'hugingface'. Known: braintrust, datadog, folder, harbor_tasks, huggingface, langfuse, langsmith, local, mlflow, opik, phoenix, unity_catalog"):
        get("hugingface")


def _write_rows(tmp_path, name="rows.jsonl", rows=ROWS):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def test_an_entry_is_built_by_its_type_with_the_engines_keys_stripped(tmp_path):
    entry = {
        "type": "local",
        "path": _write_rows(tmp_path),
        **TEMPLATES,
        "input_schema": Q_SCHEMA,
        "output_schema": json.dumps(A_SCHEMA),
        "batch_size": 2,
        # What the sweep reads, not the provider: stripped before the constructor sees them.
        "generator": {"instructions": "Answer."},
        "reward": "exact",
        "metrics": ["answer_accuracy"],
    }
    ds = load_dataset_from_config({"datasets": {"qa": entry}, "default": "qa"})  # `default` picks the entry
    assert isinstance(ds, LocalDataset) and ds.batch_size == 2
    assert ds.output_schema == _close_objects(A_SCHEMA)  # a JSON string in YAML, read as the schema
    assert [len(x) for x, _ in ds] == [2, 1]


def test_what_an_entry_must_say_and_how_a_miss_is_named(tmp_path):
    entry = {"type": "local", "path": _write_rows(tmp_path), **TEMPLATES}
    with pytest.raises(ValueError, match="<config>: missing or empty `datasets:` section"):
        load_dataset_from_config({"datasets": {}})
    with pytest.raises(ValueError, match="no `name` provided and no `default` key"):
        load_dataset_from_config({"datasets": {"qa": entry}})
    with pytest.raises(KeyError, match="datasets.yaml: dataset 'qb' not found. Available: qa"):
        load_dataset_from_config({"datasets": {"qa": entry}}, "qb", yaml_path="datasets.yaml")
    with pytest.raises(ValueError, match="dataset 'qa' is missing a `type` field"):
        load_dataset_from_config({"datasets": {"qa": {k: v for k, v in entry.items() if k != "type"}}}, "qa")
    with pytest.raises(ValueError, match="dataset 'qa': \"Unknown dataset provider 'locl'"):
        load_dataset_from_config({"datasets": {"qa": {**entry, "type": "locl"}}}, "qa")


def test_an_embedding_entry_gets_the_programs_shapes_unless_it_brings_its_own(tmp_path):
    from openarena.programs.embedding_program import INPUT_SCHEMA, OUTPUT_SCHEMA

    rows = _write_rows(tmp_path, rows=[{"query": "q", "passages": ["a", "b"], "gold": ["a"]}])
    entry = {
        "type": "local",
        "path": rows,
        "input_template": '{"query": {{ query | tojson }}, "chunks": {{ passages | tojson }}}',
        "output_template": '{"chunks": {{ gold | tojson }}}',
        "embedding": {"k": 1},
    }
    ds = load_dataset_from_config({"datasets": {"p": entry}}, "p")
    assert ds.input_schema == _close_objects(INPUT_SCHEMA) and ds.output_schema == _close_objects(OUTPUT_SCHEMA)
    assert [len(x) for x, _ in ds] == [1]
    # Inputs only: no output schema is forced on a dataset without targets.
    alone = load_dataset_from_config({"datasets": {"p": {k: v for k, v in entry.items() if k != "output_template"}}}, "p")
    assert alone.output_schema is None
    own = {"type": "object", "properties": {"query": {"type": "string"}, "chunks": {"type": "array"}}}
    assert load_dataset_from_config({"datasets": {"p": {**entry, "input_schema": own}}}, "p").input_schema == _close_objects(own)


# -- local files -----------------------------------------------------------------


def test_a_csv_or_tsv_file_reads_by_its_delimiter_with_every_value_a_string(tmp_path):
    (tmp_path / "rows.csv").write_text("q,a\n2+2,4\n3+3,6\n")
    (tmp_path / "rows.tsv").write_text("q\ta\n2+2\t4\n3+3\t6\n")
    expected = [{"q": "2+2", "a": "4"}, {"q": "3+3", "a": "6"}]
    assert list(LocalDataset(tmp_path / "rows.csv", **TEMPLATES)._iter_rows()) == expected
    assert list(LocalDataset(tmp_path / "rows.tsv", **TEMPLATES)._iter_rows()) == expected
    assert LocalDataset(tmp_path / "rows.tsv", **TEMPLATES).format == "csv"


def test_a_parquet_file_streams_its_rows_and_knows_its_length_from_its_metadata(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(ROWS), tmp_path / "rows.parquet", row_group_size=2)
    ds = LocalDataset(tmp_path / "rows.parquet", batch_size=2, **TEMPLATES)
    assert list(ds._iter_rows()) == ROWS
    assert len(ds) == 2 and ds.check() == 3
    assert len(LocalDataset(tmp_path / "rows.parquet", batch_size=2, limit=1, **TEMPLATES)) == 1
    over = LocalDataset(tmp_path / "rows.parquet", batch_size=2, limit=9, **TEMPLATES)
    over._iter_rows = None  # a limit over the rows is capped from the footer: no row is decoded to count them
    assert len(over) == 2


def test_the_format_is_read_off_the_extension_unless_given(tmp_path):
    rows = tmp_path / "rows.txt"
    rows.write_text("\n".join(json.dumps(r) for r in ROWS))
    with pytest.raises(ValueError, match="Unsupported format for 'rows.txt'"):
        LocalDataset(rows, **TEMPLATES)
    assert list(LocalDataset(rows, format="jsonl", **TEMPLATES)._iter_rows()) == ROWS
    with pytest.raises(FileNotFoundError):
        LocalDataset(tmp_path / "missing.jsonl", **TEMPLATES)


def test_a_jsonl_row_count_follows_the_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(ROWS[0]) + "\n")
    ds = LocalDataset(path, **TEMPLATES)
    assert len(ds) == 1
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    assert len(ds) == 3  # recounted: the file changed
    assert len(LocalDataset(path, limit=2, **TEMPLATES)) == 2
    assert len(LocalDataset(path, limit=5, **TEMPLATES)) == 3  # a limit over the rows counts the rows
    limited = LocalDataset(path, limit=5, **TEMPLATES)
    reads, rows = [], limited._iter_rows

    def counted_rows():
        reads.append(1)
        yield from rows()

    limited._iter_rows = counted_rows
    assert len(limited) == len(limited) == 3 and len(reads) == 1  # counted once per version of the file
    path.write_text("")
    assert len(limited) == 0 and len(reads) == 2  # an empty file is no batch, whatever its limit (ABC-375)


# -- folders ---------------------------------------------------------------------


def _folder(tmp_path):
    root = tmp_path / "cases"
    (root / "nested").mkdir(parents=True)
    (root / "b.json").write_text(json.dumps({"question": "B?", "answer": "b"}))
    (root / "a.yaml").write_text("question: A?\nanswer: a\n")
    (root / "c.txt").write_text("plain text")
    (root / "d.json").write_text(json.dumps([1, 2]))
    (root / "nested" / "e.md").write_text("# nested")
    return root


def test_each_file_is_a_row_in_name_order_with_its_fields_or_its_text(tmp_path):
    root = _folder(tmp_path)
    ds = FolderDataset(root, input_template='{"f": {{ _filename | tojson }}}')
    rows = list(ds._iter_rows())
    assert [r["_filename"] for r in rows] == ["a.yaml", "b.json", "c.txt", "d.json"]  # sorted, top level only
    assert rows[0] == {"_filename": "a.yaml", "_stem": "a", "_path": "a.yaml", "question": "A?", "answer": "a"}
    assert rows[1]["question"] == "B?" and rows[2]["text"] == "plain text"
    assert rows[3]["record"] == [1, 2]  # parsed, not a mapping: exposed whole
    assert len(ds) == 4 and len(FolderDataset(root, limit=2, input_template="{}")) == 2
    assert len(FolderDataset(root, limit=9, input_template="{}")) == 4  # a limit over the files counts the files


def test_a_pattern_and_recursion_pick_the_files_and_the_path_is_relative_posix(tmp_path):
    root = _folder(tmp_path)
    assert [r["_filename"] for r in FolderDataset(root, pattern="*.json", input_template="{}")._iter_rows()] == ["b.json", "d.json"]
    deep = list(FolderDataset(root, pattern="*.md", recursive=True, input_template="{}")._iter_rows())
    assert deep == [{"_filename": "e.md", "_stem": "e", "_path": "nested/e.md", "text": "# nested"}]


def test_a_format_given_applies_to_every_file_and_an_unknown_one_is_refused(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    (root / "x.cfg").write_text("key=value")
    with pytest.raises(ValueError, match="Cannot infer format for 'x.cfg'"):
        list(FolderDataset(root, input_template="{}")._iter_rows())
    [row] = FolderDataset(root, format="text", input_template="{}")._iter_rows()
    assert row["text"] == "key=value"
    with pytest.raises(ValueError, match="Unsupported `format`='xml'"):
        FolderDataset(root, format="xml", input_template="{}")
    with pytest.raises(NotADirectoryError):
        FolderDataset(root / "x.cfg", input_template="{}")
    with pytest.raises(FileNotFoundError):
        FolderDataset(root / "nope", input_template="{}")


# -- HuggingFace -----------------------------------------------------------------


class _Splits(dict):
    """What `load_dataset` returns without a split: a mapping of split name to rows."""


def _hf(monkeypatch, splits, seen):
    from synalinks.src.datasets import huggingface_dataset as module

    def load_dataset(path, **kwargs):
        seen.append((path, kwargs))
        if kwargs.get("split"):
            return list(splits[kwargs["split"]])
        return _Splits(splits)

    monkeypatch.setattr(module, "load_dataset", load_dataset)


def test_without_a_split_every_split_is_read_in_order_and_the_loader_gets_its_kwargs(monkeypatch):
    seen = []
    _hf(monkeypatch, {"train": ROWS[:2], "test": ROWS[2:]}, seen)
    ds = HuggingFaceDataset("org/bench", name="main", revision="v1", streaming=False, data_files="x.jsonl", token="t", **TEMPLATES)
    assert seen == [("org/bench", {"name": "main", "split": None, "revision": "v1", "streaming": False, "data_files": "x.jsonl", "token": "t"})]
    assert ds.load_kwargs == {"data_files": "x.jsonl", "token": "t"}
    assert list(ds._iter_rows()) == ROWS
    assert len(ds) == 3  # the splits' lengths, summed
    only = HuggingFaceDataset("org/bench", split="test", streaming=False, **TEMPLATES)
    assert list(only._iter_rows()) == ROWS[2:] and len(only) == 1


def test_a_template_that_does_not_parse_fails_before_the_source_is_opened(monkeypatch):
    seen = []
    _hf(monkeypatch, {"train": ROWS}, seen)
    with pytest.raises(jinja2.TemplateSyntaxError):
        HuggingFaceDataset("org/bench", split="train", **{**TEMPLATES, "output_template": '{"a": {{ a | tojson }'})
    assert seen == []  # nothing downloaded for a dataset that cannot render


def test_a_streaming_source_has_a_length_only_under_a_limit(monkeypatch):
    _hf(monkeypatch, {"train": ROWS}, [])
    with pytest.raises(NotImplementedError, match="unknown length"):
        len(HuggingFaceDataset("org/bench", split="train", **TEMPLATES))
    assert len(HuggingFaceDataset("org/bench", split="train", limit=2, batch_size=1, **TEMPLATES)) == 2


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "downloaded"])
@pytest.mark.parametrize("split", ["test", None, "train+test"], ids=["one split", "every split", "two splits"])
def test_a_hub_dataset_says_the_commit_its_rows_were_read_at(hub, split, streaming):
    """Read off what the real `datasets` library loads: a release of it that keeps the commit elsewhere fails here."""
    for name in ("train", "test"):
        (hub.folder / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    ds = HuggingFaceDataset("org/bench", split=split, revision="v1", streaming=streaming, **TEMPLATES)
    assert ds.commit == "a" * 40 and hub.asked == [("org/bench", "v1")]  # the loader's own question, and no other
    assert len(list(ds._iter_rows())) == (3 if split == "test" else 6)
    # What is not a commit is not said: another loader's hash, or none.
    for other in ("0123456789abcdef", "f" * 64, None):
        hub.commit = other
        assert HuggingFaceDataset("org/bench", split=split, streaming=streaming, **TEMPLATES).commit is None


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "downloaded"])
def test_a_hub_dataset_says_no_commit_for_data_files_outside_its_repository(hub, tmp_path, streaming):
    """`load_dataset` reads an absolute path or a URL where it is, though its builder still has the repository's commit."""
    (hub.folder / "mine.jsonl").write_text(json.dumps(ROWS[0]) + "\n")
    (tmp_path / "theirs.jsonl").write_text(json.dumps(ROWS[1]) + "\n")
    inside, outside = "mine.jsonl", str(tmp_path / "theirs.jsonl")

    def read(data_files):
        ds = HuggingFaceDataset("org/bench", streaming=streaming, data_files=data_files, **TEMPLATES)
        return ds.commit, list(ds._iter_rows())

    for files in (inside, [inside], {"test": inside}, {"test": [inside]}, [{"split": "test", "path": inside}]):
        assert read(files) == ("a" * 40, ROWS[:1])
    for files in (outside, f"file://{outside}", [outside], {"test": outside}, {"test": [outside]}, [{"split": "test", "path": [outside]}]):
        assert read(files) == (None, ROWS[1:2])
    assert read([inside, outside]) == (None, ROWS[:2])  # one of them is enough


# -- Harbor task folders ---------------------------------------------------------


def _tasks(tmp_path):
    root = tmp_path / "tasks"
    for name, instruction in (("b-task", "Do B."), ("a-task", None), ("c-task", "Do C.")):
        (root / name).mkdir(parents=True)
        (root / name / "task.toml").write_text("")
        if instruction:
            (root / name / "instruction.md").write_text(f"  {instruction}\n")
    (root / "a-task" / "steps" / "02-second").mkdir(parents=True)
    (root / "a-task" / "steps" / "01-first").mkdir()
    (root / "a-task" / "steps" / "01-first" / "instruction.md").write_text("First step.")
    (root / "a-task" / "steps" / "02-second" / "instruction.md").write_text("Second step.")
    (root / "not-a-task").mkdir()
    (root / "stray.txt").write_text("")
    return root


def test_each_task_folder_is_a_row_named_by_its_folder_with_its_instruction(tmp_path):
    from openarena.datasets.harbor_tasks_dataset import (
        HarborTasksDataset,
        instruction_of,
        task_folders,
    )

    root = _tasks(tmp_path)
    assert [p.name for p in task_folders(root)] == ["a-task", "b-task", "c-task"]  # a folder with a task.toml, by name
    assert [p.name for p in task_folders(root, ["c-task", "a-task"])] == ["c-task", "a-task"]  # the named ones, in that order
    assert task_folders(tmp_path / "nowhere") == []
    with pytest.raises(FileNotFoundError, match="no Harbor task 'z-task' under .* \\(a task is a folder with a task.toml\\)"):
        task_folders(root, ["a-task", "z-task"])
    assert instruction_of(root / "b-task") == "Do B." and instruction_of(root / "a-task") == "First step."  # a multi-step task: its first step's
    assert instruction_of(root / "not-a-task") == ""
    ds = HarborTasksDataset(root, tasks=["b-task", "a-task"], batch_size=1, input_template="ignored", reward="ignored too")
    rows = list(ds._iter_rows())
    assert [(r["task"], r["question"]) for r in rows] == [("b-task", "Do B."), ("a-task", "First step.")]
    assert rows[0]["path"] == str((root / "b-task").resolve())
    assert len(ds) == 2 and len(HarborTasksDataset(root, limit=1)) == 1 and len(HarborTasksDataset(root, repeat=2)) == 6
    (x, y) = next(iter(ds))
    assert x[0].get_json() == rows[0] and y[0].get_json() == {"task": "b-task"}
    with pytest.raises(FileNotFoundError, match="no Harbor tasks folder"):
        HarborTasksDataset(tmp_path / "nowhere")


def test_a_task_with_a_wrong_clock_stops_the_dataset(tmp_path):
    from openarena.config.errors import Invalid
    from openarena.datasets.harbor_tasks_dataset import HarborTasksDataset

    tasks = {"good": "[agent]\ntimeout_sec = 60\n", "bad": '[metadata.arena.clock]\nstart = "2026-03-02T08:00:00"\n'}
    for name, toml_text in tasks.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "task.toml").write_text(toml_text)
        (tmp_path / name / "instruction.md").write_text("Do it.\n")
    with pytest.raises(Invalid, match="task 'bad'"):
        HarborTasksDataset(tmp_path)
    assert len(HarborTasksDataset(tmp_path, tasks=["good"])) == 1  # only the named tasks are read


def test_a_template_cannot_reach_python():
    from openarena.datasets.dataset import RowTemplate

    # The classic escape: from a global the environment offers to `os`, and a command run.
    for escape in (
        "{{ cycler.__init__.__globals__.os.popen('id').read() }}",
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{{ row.__class__ }}",
    ):
        with pytest.raises(jinja2.exceptions.SecurityError):
            RowTemplate(escape).render(q="x")


def test_a_sandboxed_template_still_reads_and_shapes_a_row():
    from openarena.datasets.dataset import RowTemplate

    rendered = RowTemplate('{"q": {{ q | tojson }}, "n": {{ row["Num Col"] | int + 1 }}, "t": {{ tools | fromjson | length }}}').render(
        q="what?", **{"Num Col": "2"}, tools='[{"name": "a"}]'
    )
    assert json.loads(rendered) == {"q": "what?", "n": 3, "t": 1}


def test_a_harbor_dataset_over_rows_reads_a_question_and_an_answer_when_it_names_no_schema(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"q": "2+2", "a": "4"}) + "\n")
    entry = {
        "type": "local", "path": str(rows), "batch_size": 1, "harbor": {"environment": "py"},
        "input_template": '{"question": {{ q | tojson }}}', "output_template": '{"answer": {{ a | tojson }}}',
    }
    ds = load_dataset_from_config({"datasets": {"d": entry}}, "d")
    ((x,), (y,)) = next(iter(ds))
    assert x.get_json() == {"question": "2+2"} and y.get_json() == {"answer": "4"}
    # A schema of its own is kept, and task folders (which bring their own) and other kinds are left alone.
    own = {"type": "object", "properties": {"question": {"type": "string"}, "hint": {"type": "string"}}, "required": ["question"]}
    kept = load_dataset_from_config({"datasets": {"d": {**entry, "input_schema": own, "input_template": '{"question": {{ q | tojson }}, "hint": "x"}'}}}, "d")
    assert next(iter(kept))[0][0].get_json() == {"question": "2+2", "hint": "x"}
    chat = {k: v for k, v in entry.items() if k != "harbor"}
    assert load_dataset_from_config({"datasets": {"d": chat}}, "d").input_data_model is synalinks.ChatMessages


# -- ABC-361: what a dataset reads from files is hashed, for the cells cached under it ----


def test_a_dataset_that_reads_no_local_file_has_no_files_hash():
    assert Rows().files_hash({}) is None


def test_a_files_hash_changes_with_the_content_and_not_with_line_endings_time_or_place(tmp_path):
    def of(folder, content):
        folder.mkdir(exist_ok=True)
        (folder / "rows.jsonl").write_bytes(content)
        os.utime(folder / "rows.jsonl", (len(content), len(content)))
        return LocalDataset(folder / "rows.jsonl", **TEMPLATES).files_hash({})

    lines = b'{"q": "2+2", "a": "4"}\n{"q": "3+3", "a": "6"}\n'
    first = of(tmp_path / "a", lines)
    assert of(tmp_path / "b", lines.replace(b"\n", b"\r\n")) == first
    assert of(tmp_path / "a", lines.replace(b'"4"', b'"5"')) != first


def test_a_line_ending_cut_by_the_read_size_is_one_line_ending_and_a_binary_files_bytes_are_all_its_own(tmp_path):
    from openarena.datasets.dataset import file_digest

    def digest(content):
        (tmp_path / "f").write_bytes(content)
        return file_digest(tmp_path / "f")

    head = b"a" * ((1 << 20) - 1)  # the carriage return is the last byte of the first read, the line feed the next one's first
    assert digest(head + b"\r\nb\r") == digest(head + b"\nb\r")
    assert digest(head + b"\r\nb") != digest(head + b"\rb")  # one alone stays
    assert digest(b"\0\r\n") != digest(b"\0\n")


def test_a_folder_datasets_files_hash_covers_its_records_and_the_media_its_rows_may_name(tmp_path):
    folder, state = tmp_path / "ds", tmp_path / "ds" / "state"
    (folder / "img").mkdir(parents=True)
    (folder / "1.json").write_text('{"q": "2+2", "m": "img/p.png"}')
    (folder / "img" / "p.png").write_bytes(b"\x89PNG\0one")

    def of(template):
        return FolderDataset(folder, pattern="*.json", input_template=template).files_hash({}, skip=state)

    plain, media = '{"q": {{ q | tojson }}}', WITH_MEDIA % "as_image"
    before = of(plain), of(media)
    # What browsing the folder, copying it, or running into it leaves there is not the dataset's.
    for junk in (".DS_Store", "Thumbs.db", "desktop.ini", "img/._p.png", "__pycache__/x.pyc", "state/qa/trial.json"):
        (folder / junk).parent.mkdir(parents=True, exist_ok=True)
        (folder / junk).write_bytes(b"junk")
    assert (of(plain), of(media)) == before
    (folder / "img" / "p.png").write_bytes(b"\x89PNG\0two")
    assert of(plain) == before[0] and of(media) != before[1]
    (folder / "1.json").write_text('{"q": "2+3", "m": "img/p.png"}')
    assert of(plain) != before[0]


def test_a_harbor_datasets_files_hash_covers_every_file_of_the_tasks_it_runs(tmp_path):
    from openarena.datasets.harbor_tasks_dataset import HarborTasksDataset

    root = _tasks(tmp_path)
    (root / "b-task" / "tests").mkdir()
    (root / "b-task" / "tests" / "test.sh").write_text("exit 0\n")

    def of(folder=root, **kwargs):
        return HarborTasksDataset(folder, **kwargs).files_hash({})

    before = of(), of(tasks=["a-task"]), of(limit=1)
    assert of(shutil.copytree(root, tmp_path / "copy")) == before[0]
    (root / "b-task" / "__pycache__").mkdir()
    (root / "b-task" / "__pycache__" / "x.pyc").write_bytes(b"junk")
    (root / "b-task" / "._task.toml").write_bytes(b"junk")  # what a Mac writes beside a file on a network disk
    assert of() == before[0]
    (root / "b-task" / "tests" / "test.sh").write_text("exit 1\n")
    assert of() != before[0] and (of(tasks=["a-task"]), of(limit=1)) == before[1:]


def test_a_harbor_tasks_linked_folder_is_hashed_as_the_trial_copies_it(tmp_path):
    from openarena.datasets.harbor_tasks_dataset import HarborTasksDataset

    root, shared = _tasks(tmp_path), tmp_path / "shared"
    shared.mkdir()
    (shared / "data.txt").write_text("one")
    try:
        (root / "a-task" / "environment").symlink_to(shared, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not allowed here")
    before = HarborTasksDataset(root).files_hash({})
    (shared / "data.txt").write_text("two")
    assert HarborTasksDataset(root).files_hash({}) != before


def test_a_link_that_leads_nowhere_it_can_be_followed_fails_no_hash(tmp_path):
    from openarena.datasets.harbor_tasks_dataset import HarborTasksDataset

    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "1.json").write_text('{"m": "p.png"}')
    folder = FolderDataset(tmp_path / "ds", pattern="*.json", input_template="{{ m | as_image }}")
    tasks = _tasks(tmp_path)
    before = folder.files_hash({}), HarborTasksDataset(tasks).files_hash({})
    try:
        (tmp_path / "ds" / "loop").symlink_to("loop")
        (tasks / "a-task" / "loop").symlink_to("loop")
    except OSError:
        pytest.skip("symlinks are not allowed here")
    assert (folder.files_hash({}), HarborTasksDataset(tasks).files_hash({})) == before


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_a_junction_in_the_datasets_folder_is_not_hashed_through(tmp_path):
    import _winapi

    from openarena.datasets.dataset import walk_files

    (tmp_path / "ds").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "out.txt").write_text("out")
    _winapi.CreateJunction(str(tmp_path / "outside"), str(tmp_path / "ds" / "junction"))
    assert list(walk_files(tmp_path / "ds")) == []


def test_a_file_or_folder_that_cannot_be_read_gives_an_error_and_not_another_hash(tmp_path, monkeypatch):
    from openarena.datasets import dataset

    (tmp_path / "1.json").write_text('{"q": "2+2", "m": "media/p.png"}')
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "p.png").write_bytes(b"x")
    folder = FolderDataset(tmp_path, pattern="*.json", input_template=WITH_MEDIA % "as_image")
    listed = os.scandir

    def lost(path, *args):
        raise OSError(errno.EIO, "Input/output error", str(path))

    class Entry:  # a listing that does not say the type, and a disk that fails the `stat` for it
        name, path = "q.png", str(tmp_path / "q.png")

        def is_dir(self, follow_symlinks=True):
            lost(self.path)

    for target, name, broken in (
        (os, "scandir", lambda path: lost(path) if str(path).endswith("media") else listed(path)),
        (os, "scandir", lambda path: contextlib.nullcontext([Entry()])),
        (dataset, "file_digest", lost),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, broken)
            with pytest.raises(OSError, match="Input/output error"):
                folder.files_hash({})


def test_a_link_that_leaves_the_folder_is_not_read_for_the_hash(tmp_path):
    folder, outside = tmp_path / "ds", tmp_path / "secret.bin"
    folder.mkdir()
    outside.write_bytes(b"one")
    (folder / "1.json").write_text('{"q": "2+2", "m": "link.bin"}')
    try:
        (folder / "link.bin").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not allowed here")

    def of():
        return FolderDataset(folder, pattern="*.json", input_template=WITH_MEDIA % "as_image").files_hash({})

    before = of()
    outside.write_bytes(b"two")
    assert of() == before


# -- a folder's media, checked before the first call -----------------------------


def _photos(tmp_path, *images, **kwargs):
    """A folder dataset with one row per name in `images` (`images/1.png` is there, `images/big.png` is over a lowered cap)."""
    (tmp_path / "ds" / "images").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ds" / "images" / "1.png").write_bytes(PNG)
    (tmp_path / "ds" / "images" / "big.png").write_bytes(PNG + b"x" * 100)
    (tmp_path / "secret.png").write_bytes(PNG)
    for number, image in enumerate(images, 1):
        (tmp_path / "ds" / f"{number}.json").write_text(json.dumps({"q": "What is shown?", "m": image}))
    return FolderDataset(tmp_path / "ds", pattern="*.json", **{"input_template": WITH_MEDIA % "as_image", **kwargs})


@pytest.mark.parametrize(
    "image, says",
    [
        ("images/gone.png", "cannot be read"),
        ("../secret.png", "outside the dataset's folder"),
        ("images/big.png", "over the"),
        ("images", "is not a file"),
        (None, "no image or audio"),
    ],
)
@pytest.mark.parametrize("hashed", [False, True])
def test_a_folders_media_is_checked_before_a_row_is_sent_naming_the_row_and_the_file(tmp_path, monkeypatch, rendered_here, image, says, hashed):
    monkeypatch.setattr("openarena.rendering.MAX_MEDIA_BYTES", len(PNG))
    ds = _photos(tmp_path, "images/1.png", image)
    if hashed:  # as a run does: the walk that hashed the folder listed its files
        ds.files_hash({})
    with pytest.raises(MediaError) as raised:
        ds.check_media()
    message = str(raised.value)
    assert message.startswith("row 2 (2.json): ") and says in message, message
    assert image is None or image.rsplit("/", 1)[-1] in message, message


def test_the_media_check_refuses_a_link_that_leads_out_of_the_folder(tmp_path):
    ds = _photos(tmp_path, "link.png")
    try:
        (tmp_path / "ds" / "link.png").symlink_to(tmp_path / "secret.png")
    except OSError:
        pytest.skip("symlinks are not allowed here")
    with pytest.raises(MediaError, match=r"row 1 \(1.json\): 'link.png' is outside the dataset's folder"):
        ds.check_media()


def test_the_media_check_does_not_resolve_or_open_again_what_the_hashs_walk_listed(tmp_path, monkeypatch, rendered_here):
    """One pass over the folder: on a network disk, resolving each file again cost more than hashing all of them."""
    ds = _photos(tmp_path, "images/1.png", "images/1.png")
    ds.files_hash({})
    opened, real = [], os.open
    monkeypatch.setattr(os, "open", lambda path, *args, **kwargs: opened.append(path) or real(path, *args, **kwargs))
    ds.check_media()
    assert opened == []
    (tmp_path / "ds" / "images" / "1.png").unlink()  # gone since the walk: still refused, by its row
    with pytest.raises(MediaError, match=r"row 1 \(1.json\): .*1.png cannot be read"):
        ds.check_media()


def test_a_listed_file_the_hash_could_not_read_is_still_refused_by_the_media_check(tmp_path):
    ds = _photos(tmp_path, "images/1.png")
    image = tmp_path / "ds" / "images" / "1.png"
    image.chmod(0)
    if os.access(image, os.R_OK):
        pytest.skip("a file cannot be made unreadable here")
    with pytest.raises(PermissionError):
        ds.files_hash({})
    with pytest.raises(MediaError, match=r"row 1 \(1.json\): .*1.png cannot be read"):
        ds.check_media()


def test_the_media_check_reads_no_bytes_and_stops_at_the_limit(tmp_path, monkeypatch, rendered_here):
    opened = os.fdopen

    def unread(fd, *args, **kwargs):
        file = opened(fd, *args, **kwargs)
        monkeypatch.setattr(file, "read", lambda *a: pytest.fail("the check read a media file"), raising=False)
        return file

    ds = _photos(tmp_path, "images/1.png", "images/1.png", "images/gone.png", limit=2, output_template='{"a": {{ q | tojson }}}')
    monkeypatch.setattr(os, "fdopen", unread)
    ds.check_media()


def test_a_template_error_or_a_record_that_does_not_parse_is_left_to_the_run(tmp_path):
    ds = _photos(tmp_path, "images/1.png", output_template='{"a": {{ missing_column | tojson }}}')
    ds.check_media()
    (tmp_path / "ds" / "2.json").write_text("{not json")
    ds.check_media()


def test_a_dataset_that_sends_no_media_is_not_walked_for_it(tmp_path, monkeypatch):
    ds = _photos(tmp_path, "images/gone.png", input_template='{"q": {{ q | tojson }}}')
    monkeypatch.setattr(ds, "_iter_rows", lambda: pytest.fail("rows were read"))
    ds.check_media()


def test_the_media_check_refuses_a_path_holding_a_nul_byte(tmp_path):
    with pytest.raises(MediaError, match=r"row 1 \(1.json\): .*NUL byte"):
        _photos(tmp_path, "images/\x00.png").check_media()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_the_media_check_refuses_a_named_pipe_and_does_not_wait_on_it(tmp_path):
    ds = _photos(tmp_path, "pipe.png")
    os.mkfifo(tmp_path / "ds" / "pipe.png")
    with pytest.raises(MediaError, match=r"'pipe.png' .* is not a file"):
        ds.check_media()


def test_the_media_check_names_a_record_in_a_subfolder_by_its_path(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "1.json").write_text('{"q": "What is shown?", "m": "gone.png"}')
    ds = FolderDataset(tmp_path, pattern="*.json", recursive=True, input_template=WITH_MEDIA % "as_image")
    with pytest.raises(MediaError, match=r"row 1 \(sub/1.json\): "):
        ds.check_media()
