# License Apache 2.0: (c) 2026 Atena-Reply

"""The vote samples: each row recorded once, numbered by its place in the dataset."""

import asyncio
from types import SimpleNamespace

import numpy as np
import synalinks
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend import SymbolicDataModel

from openarena.evaluate import _tee_samples

SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _batch(*qs):
    return [JsonDataModel(schema=SCHEMA, json={"q": q}) for q in qs]


def test_the_build_time_call_on_the_first_batch_is_not_recorded():
    """The framework builds the program on the first batch, metrics included, then
    evaluates that batch again: only the evaluation is recorded, so row 0 is
    the first row once and every later index is where the row really is."""
    rows = []
    compiled = SimpleNamespace(built=False)

    async def inner(x, y, y_pred):
        compiled.built = True  # what building the metrics does
        return {}

    program = SimpleNamespace(compute_metrics=inner, _compile_metrics=compiled)
    _tee_samples(program, rows.append, limit=10)

    async def evaluate():
        first = _batch("a", "b")
        await program.compute_metrics(first, first, first)  # the build
        await program.compute_metrics(first, first, first)
        second = _batch("c", "d")
        await program.compute_metrics(second, second, second)

    asyncio.run(evaluate())
    assert [(r["index"], r["input"]["q"]) for r in rows] == [(0, "a"), (1, "b"), (2, "c"), (3, "d")]


def test_each_row_carries_its_score_and_a_failed_row_is_kept():
    """The batch's per-row rewards are on the program when metrics are computed:
    each row records its own, and a row the program answered nothing for is
    kept with no output, so a run's answers show its failures too."""
    rows = []

    async def inner(x, y, y_pred):
        return {}

    program = SimpleNamespace(compute_metrics=inner, _compile_metrics=SimpleNamespace(built=True))
    _tee_samples(program, rows.append, limit=10)

    async def evaluate():
        batch = _batch("a", "b")
        program._per_sample_rewards = [1.0, 0.0]
        await program.compute_metrics(batch, batch, [batch[0], None])

    asyncio.run(evaluate())
    assert [(r["index"], r["output"], r["reward"]) for r in rows] == [(0, {"q": "a"}, 1.0), (1, None, 0.0)]


def test_each_answer_shows_its_own_score_through_a_real_evaluate():
    """The score is read inside `compute_metrics`: the framework must have the rewards of the batch being scored
    there, not those of the one before. The test above sets them by hand, so only a real `evaluate` sees it."""

    class Row(synalinks.DataModel):
        q: str

    class Echo(synalinks.Module):
        async def call(self, inputs, training=False):
            if inputs is None:
                return None
            return JsonDataModel(json={"q": inputs.get("q")}, schema=Row.get_schema())

        async def compute_output_spec(self, inputs, training=False):
            return SymbolicDataModel(schema=Row.get_schema())

    async def same(y_true, y_pred):
        return float(y_true.get("q") == y_pred.get("q"))

    rows = []

    async def evaluate():
        inputs = synalinks.Input(data_model=Row)
        program = synalinks.Program(inputs=inputs, outputs=await Echo()(inputs))
        program.compile(reward=same)
        _tee_samples(program, rows.append, limit=10)
        x = np.array([Row(q=q) for q in "abcd"], dtype="object")
        y = np.array([Row(q=q) for q in "axyd"], dtype="object")
        await program.evaluate(x=x, y=y, batch_size=1, verbose=0)

    asyncio.run(evaluate())
    assert [r["reward"] for r in rows] == [1.0, 0.0, 0.0, 1.0]


def test_a_program_built_from_the_start_has_its_first_batch_recorded():
    """A2A, embedding and Harbor modules are built from the start: `evaluate`
    makes no build-time call, the metrics build on the first real batch, and
    that batch is recorded, not mistaken for the build."""
    rows = []
    compiled = SimpleNamespace(built=False)

    async def inner(x, y, y_pred):
        compiled.built = True
        return {}

    program = SimpleNamespace(compute_metrics=inner, _compile_metrics=compiled, _flatten_modules=lambda: [SimpleNamespace(built=True)])
    _tee_samples(program, rows.append, limit=10)
    batch = _batch("a", "b")
    asyncio.run(program.compute_metrics(batch, batch, batch))
    assert [r["index"] for r in rows] == [0, 1]


def test_a_sample_keeps_the_kind_and_size_of_an_inlined_file_not_its_bytes(tmp_path):
    """A folder dataset's files go into the message as base64; the sample is a copy kept and shown, so it carries a
    placeholder. The message the model gets keeps its bytes, and a remote URL stays as it is."""
    import base64
    import json

    from openarena.datasets.folder_dataset import FolderDataset

    png, flac = b"\x89PNG\r\n\x1a\n" + b"x" * 101, b"fLaC" + b"y" * 20
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "1.png").write_bytes(png)
    (tmp_path / "media" / "1.flac").write_bytes(flac)
    (tmp_path / "1.json").write_text(json.dumps({"q": "?", "i": "media/1.png", "s": "media/1.flac", "u": "https://example.com/a.png"}))
    template = (
        '{"messages": [{"role": "user", "content": [{"type": "text", "text": {{ q | tojson }}},'
        " {{ i | as_image | tojson }}, {{ s | as_audio | tojson }}, {{ u | as_image | tojson }}]}]}"
    )
    [x] = next(iter(FolderDataset(tmp_path, input_template=template)))  # inputs only: no expected answer
    rows = []

    async def inner(x, y, y_pred):
        return {}

    program = SimpleNamespace(compute_metrics=inner, _compile_metrics=SimpleNamespace(built=True))
    _tee_samples(program, rows.append, limit=10)
    asyncio.run(program.compute_metrics(x, None, x))  # a program that returns its inputs: the output echoes them

    [row] = rows
    assert row["input"]["messages"][0]["content"] == [
        {"type": "text", "text": "?"},
        {"type": "image_url", "image_url": {"url": f"<image/png, {len(png)} bytes>"}},
        {"type": "input_audio", "input_audio": {"data": f"<audio/flac, {len(flac)} bytes>", "format": "flac"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
    assert row["output"] == row["input"]
    assert base64.b64encode(png).decode() not in json.dumps(row)
    assert base64.b64encode(png).decode() in json.dumps(x[0].get_json())
