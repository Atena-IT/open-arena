# License Apache 2.0: (c) 2026 Atena-Reply

"""A dataset's templates, rendered within limits.

What a row may ask for is bounded: memory, time, and what it renders to, for the row and for its batch. Past a limit the
dataset fails, saying which template and which limit, and the sweep goes on. Within them nothing shows: the same text,
the same errors, the same picks of `random`.
"""

import asyncio
import datetime
import json
import os
import pathlib
import random
import signal
import subprocess
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest
import synalinks
import yaml
from synalinks.src.backend import JsonDataModel

from openarena import rendering
from openarena.datasets.dataset import Dataset
from openarena.evaluate import run_sweep
from openarena.rendering import RenderError, RowTemplate


@pytest.fixture(autouse=True)
def _this_process_is_bounded_too():
    """Were a limit gone, its test would fail and not take the machine's memory, nor run for hours."""

    def late(*_):
        raise TimeoutError("nothing stopped the template")

    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(60)
    if sys.platform == "linux":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        held = int(pathlib.Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (held + (2 << 30), hard))
    yield
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


def _schema(field):
    return {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}


def _sweep(tmp_path, monkeypatch, block=None, **templates):
    """A sweep of one model on two datasets, `bad` with these templates and `good` with ordinary ones: the reward of each, and the errors."""

    async def answer(self, messages, schema=None, **kwargs):
        return JsonDataModel(json={"answer": "4"}, schema=schema)

    monkeypatch.setattr(synalinks.LanguageModel, "__call__", answer)
    (tmp_path / "rows.jsonl").write_text(json.dumps({"q": "2 + 2?", "a": "4"}) + "\n")
    ordinary = {"input_template": '{"question": {{ q | tojson }}}', "output_template": '{"answer": {{ a | tojson }}}'}
    source = {"path": str(tmp_path / "rows.jsonl"), "input_schema": _schema("question"), "output_schema": _schema("answer")}
    config = {
        "models": {"m": {"model": "openai/gpt-4o-mini"}},
        "rewards": {"exact": {"type": "exact_match"}},
        "datasets": {
            name: {"type": "local", "config": {**source, **ordinary, **own}, "reward": "exact", **extra}
            for name, own, extra in (("bad", templates, block or {}), ("good", {}, {}))
        },
        "evaluation": {"name": "e", "language_models": ["m"], "datasets": ["bad", "good"]},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    events = []
    asyncio.run(run_sweep(str(tmp_path / "config.yaml"), state_dir=tmp_path / "state", on_event=events.append))
    ends = {e["dataset"]: e for e in events if e["event"] == "dataset_end"}
    return {name: end["rewards"]["m"] for name, end in ends.items()}, {name: end["errors"] for name, end in ends.items()}


def test_a_template_that_asks_for_too_much_memory_fails_its_dataset_and_the_sweep_goes_on(tmp_path, monkeypatch):
    rewards, errors = _sweep(tmp_path, monkeypatch, output_template='{"answer": "{{ "a" * 10**10 }}"}')
    assert rewards == {"bad": None, "good": 1.0} and errors["good"] == {}
    assert "`output_template` needs more than 1 GB of memory to render a row" in errors["bad"]["m"], errors


@pytest.fixture
def limits(monkeypatch):
    """Sets limits, for renderer processes started with them: none is taken from before, nor left for after."""

    def stop():
        while rendering._idle:
            rendering._idle.pop().stop()

    stop()
    yield lambda **values: [monkeypatch.setattr(rendering, name, value) for name, value in values.items()]
    stop()


def test_a_template_that_takes_too_long_is_stopped_and_the_next_row_renders(limits):
    limits(SECONDS=1)
    loops = "{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}"
    with pytest.raises(RenderError, match="`input_template` takes more than 1 seconds of computing to render a row"):
        RowTemplate(loops, "input_template").render()
    assert RowTemplate("{{ q }}").render(q="next") == "next"


def test_the_memory_limit_holds_where_the_system_does_not_enforce_it(limits):
    limits(_WATCHED=True, MEMORY_BYTES=200 << 20)  # as on macOS
    grows = "{% set l = [] %}{% for a in range(99999) %}{% for b in range(99999) %}{% if l.append('x' * 9999 ~ b) %}{% endif %}{% endfor %}{% endfor %}"
    with pytest.raises(RenderError, match="needs more than 0.195312 GB of memory"):
        RowTemplate(grows).render()


def test_a_row_and_a_batch_may_only_render_to_so_much(limits):
    class Rows(Dataset):
        def _iter_rows(self):
            yield from ({"n": 60_000} for _ in range(4))

    limits(MAX_ROW_BYTES=100_000, MAX_BATCH_BYTES=150_000)
    rows = {"limit": 4, "input_schema": _schema("question"), "input_template": '{"question": "{{ "a" * n }}"}'}
    assert [len(batch[0]) for batch in Rows(batch_size=2, **rows)] == [2, 2]  # each batch counts for itself
    with pytest.raises(RenderError, match="the rows of one batch render to more than .* set a lower `batch_size`"):
        list(Rows(batch_size=3, **rows))
    with pytest.raises(RenderError, match="renders a row to more than"):
        RowTemplate('"{{ "a" * 200000 }}"').render()
    # Few characters, but each `[]` is a list once read.
    with pytest.raises(RenderError, match="renders a row to more than"):
        RowTemplate('[{{ "[]," * 5000 }}[]]').render()


def test_compiling_a_template_computes_none_of_it():
    for source in ('{{ "a" * 10**10 }}', '{{ "a" | center(10**10) }}', '{% autoescape "a" * 10**10 %}{% endautoescape %}'):
        RowTemplate(source)  # the test's own memory limit would fail it


def test_random_picks_are_the_ones_a_seed_gave_before():
    row, template = {"options": list(range(1000))}, RowTemplate("{{ options | random }} {{ options | random }}")
    random.seed(7)
    expected = [random.choice(row["options"]) for _ in range(4)] + [random.random()]
    random.seed(7)
    picks = " ".join(template.render(**row) for _ in range(2))
    assert [*map(int, picks.split()), random.random()] == expected


def test_a_renderer_process_that_was_ended_is_replaced():
    template = RowTemplate("{{ q }}")
    template.render(q=1)
    for renderer in rendering._idle:
        renderer.process.kill()
        renderer.process.wait()
    assert template.render(q=2) == "2"


def test_a_column_no_template_names_need_not_be_one_that_can_be_copied():
    assert RowTemplate("{{ q }}").render(q="4", handle=lambda: None) == "4"


def test_a_batch_weighs_what_it_holds_once_read(limits):
    table = {"rows": [[f"caffè {i}", i, i / 7] for i in range(20_000)]}  # about 450 KB, all commas and escapes

    class Rows(Dataset):
        def _iter_rows(self):
            yield from (table for _ in range(6))

    limits(MAX_BATCH_BYTES=30 << 20)  # weighed by its commas and escapes, one row alone would be 10 MB
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {}}}}
    [batch] = Rows(batch_size=6, limit=6, input_schema=schema, input_template='{"rows": {{ rows | tojson }}}')
    assert len(batch[0]) == 6


def test_what_is_printed_in_the_renderer_does_not_mix_with_its_answers(monkeypatch, limits):
    monkeypatch.setitem(rendering._ONE_THREAD, "PYTHONUNBUFFERED", "1")

    code = "import os, sys; from openarena import rendering; real = rendering._compiled\n"
    code += "def noisy(*a): print('noise'); os.write(1, b'noise'); return real(*a)\n"
    code += "rendering._compiled = noisy; rendering.serve(None, 30, 1 << 20)"
    start = subprocess.Popen
    monkeypatch.setattr(rendering.subprocess, "Popen", lambda command, **kwargs: start([*command[:-1], code], **kwargs))
    assert RowTemplate("{{ q }}").render(q="4") == "4"


def test_a_renderer_that_answers_nonsense_is_ended_not_waited_for(monkeypatch, limits):
    start = subprocess.Popen
    nonsense = "import os, time; os.write(1, b'\\xff nonsense'); time.sleep(600)"
    monkeypatch.setattr(rendering.subprocess, "Popen", lambda command, **kwargs: start([*command[:-1], nonsense], **kwargs))
    with pytest.raises(RenderError, match="its process ended with code -9"):
        RowTemplate("{{ q }}", "input_template").render(q="4")


def test_the_renderer_gets_one_thread_and_not_the_environment(monkeypatch, limits):
    monkeypatch.setenv("SOME_SETTING", "value")
    RowTemplate("{{ q }}").render(q="4")
    [renderer] = rendering._idle
    if sys.platform == "linux":
        environment = pathlib.Path(f"/proc/{renderer.process.pid}/environ").read_text()
        assert "OPENBLAS_NUM_THREADS=1" in environment and "SOME_SETTING" not in environment


def test_the_watched_renderer_answers_past_1024_descriptors(limits):
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 1200:
        pytest.skip("so many files cannot be opened here")
    limits(_WATCHED=True)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1200), hard))
    opened = [os.open(os.devnull, os.O_RDONLY) for _ in range(1050)]
    try:
        assert RowTemplate("{{ q }}").render(q="4") == "4"
    finally:
        for file in opened:
            os.close(file)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


class OnlyHere:
    """A value the renderer process cannot make again: it does not have this class."""


@pytest.mark.parametrize("value, type_name", [(lambda: None, "function"), (OnlyHere(), "OnlyHere")])
def test_a_value_that_cannot_be_sent_is_named_by_its_column(monkeypatch, limits, value, type_name):
    monkeypatch.setattr(OnlyHere, "__module__", "__main__")  # as in a script: importable by no other process
    monkeypatch.setattr(sys.modules["__main__"], "OnlyHere", OnlyHere, raising=False)
    with pytest.raises(RenderError, match=f"`input_template` reads 'handle', a {type_name} that cannot be sent"):
        RowTemplate("{{ q }}{{ handle }}", "input_template").render(q="4", handle=value)
    assert RowTemplate("{{ when.year }}").render(when=datetime.date(2026, 1, 2)) == "2026"


def test_a_media_check_says_the_row_a_limit_stopped_it_at(tmp_path, limits):
    from openarena.datasets.dataset import MediaError
    from openarena.datasets.folder_dataset import FolderDataset

    for number, n in enumerate((1, 10**10, 1), 1):
        (tmp_path / f"{number}.json").write_text(json.dumps({"n": n, "image": "gone.png" if number == 3 else "https://example.com/a.png"}))
    ds = FolderDataset(tmp_path, input_template='{"messages": [{"role": "user", "content": [{{ image | as_image | tojson }}, "{{ "a" * n }}"]}]}')
    with pytest.raises(MediaError, match=r"row 2 \(2\.json\): `input_template` needs more than 1 GB of memory"):
        ds.check_media()


@pytest.mark.parametrize("template, says", [
    ('{{ "a" * 10**10 }}', "`prompt_template` needs more than 1 GB of memory to render: "),
    ('{{ "a" * (11 * 2**20) }}', "`prompt_template` renders to more than 10 MB"),
])
def test_a_prompt_template_past_a_limit_fails_its_dataset_before_a_call(tmp_path, monkeypatch, template, says):
    rewards, errors = _sweep(tmp_path, monkeypatch, block={"generator": {"prompt_template": template}})
    assert rewards == {"bad": None, "good": 1.0} and errors["good"] == {}
    assert says in errors["bad"]["m"], errors
