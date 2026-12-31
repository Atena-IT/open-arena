# License Apache 2.0: (c) 2026 Atena-Reply

"""ABC-266: a Harbor run keeps its trial slots busy, a sliding window, and runs its cells together.

What is held: `Slots` hands its slots out first come first served, never more
than its limit, halves once per burst of 429s and, once stopped, starts
nothing more and raises when the last holder is done; each sandbox provider
has a process-wide cap; a `HarborTask` takes a run slot per trial (a new trial
starts as soon as one ends, not when the slowest of a batch does), retries a
rate-limited row once at the back of the queue, and reports each row; a sweep
runs its Harbor cells on threads of their own, at once, sharing the run's slots,
their builds one after another, and a drain lets the trials in flight finish.
"""

import asyncio
import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest
import yaml

from openarena import harbor
from openarena.harbor import Slots

RATE_LIMITED = SimpleNamespace(
    exception_type="RateLimitError",
    exception_message="litellm.RateLimitError: 429 Too Many Requests",
)


def _trajectory():
    from harbor.models.trajectories import Agent, Step, Trajectory

    return Trajectory(
        session_id="s",
        agent=Agent(name="terminus-2", version="1"),
        steps=[
            Step(step_id=1, source="user", message="Say hi."),
            Step(step_id=2, source="agent", message="hello"),
        ],
    ).model_dump(mode="json")


def _fake_trials(
    monkeypatch,
    timeline: list,
    delays: dict | None = None,
    failures: dict | None = None,
    scores: dict | None = None,
):
    """Harbor's trial faked: each records its start and end in `timeline` as `(event, task, thread)`, waits its task's
    delay, then answers `hello` with reward 1, or what `scores` says its task's verifier wrote, or fails as `failures`
    says for its first N attempts."""
    from harbor.trial.trial import Trial

    from openarena.programs import harbor_program

    tried: dict[str, int] = {}

    async def create(config):
        class Ran:
            async def run(self):
                task = config.trial_name.split("__")[0]
                tried[task] = tried.get(task, 0) + 1
                timeline.append(("start", task, threading.get_ident()))
                await asyncio.sleep((delays or {}).get(task, 0.02))
                timeline.append(("end", task, threading.get_ident()))
                if tried[task] <= (failures or {}).get(task, 0):
                    return SimpleNamespace(
                        exception_info=RATE_LIMITED,
                        verifier_result=None,
                        agent_result=None,
                    )
                logs = Path(config.trials_dir) / config.trial_name / "agent"
                logs.mkdir(parents=True)
                (logs / "trajectory.json").write_text(json.dumps(_trajectory()))
                return SimpleNamespace(
                    exception_info=None,
                    verifier_result=SimpleNamespace(rewards=(scores or {}).get(task, {"reward": 1.0})),
                    agent_result=SimpleNamespace(
                        n_input_tokens=10, n_output_tokens=5, cost_usd=0.01
                    ),
                )

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    monkeypatch.setattr(harbor_program, "ready", lambda name: True)
    monkeypatch.setenv("ARENA_HARBOR_SANDBOX", "e2b")
    monkeypatch.setattr(harbor, "START_SPACING", 0.0)
    monkeypatch.setattr(harbor, "POLL", 0.005)


def _tasks(tmp_path, names) -> Path:
    for name in names:
        source = tmp_path / "source" / name
        (source / "environment").mkdir(parents=True)
        (source / "task.toml").write_text(
            '[environment]\ndocker_image = "python:3.12-slim"\n'
        )
        (source / "instruction.md").write_text("Say hi.\n")
    return tmp_path / "source"


def _row(tmp_path, name):
    from synalinks.src.backend import JsonDataModel

    return JsonDataModel(
        json={"task": name, "path": str(tmp_path / "source" / name)},
        schema={"type": "object", "properties": {}},
    )


def _task(tmp_path, slots=None):
    from openarena.programs.harbor_program import HarborTask

    task = HarborTask(
        model="openai/gpt-4o",
        spec={"agent": "terminus-2", "dataset": "d", "tasks": True},
        work_dir=str(tmp_path / "work"),
    )
    task.slots = slots
    task.reported = []
    task.on_trial = task.reported.append
    return task


def _in_flight(timeline) -> int:
    """The most trials the timeline had running at once."""
    running = most = 0
    for event, *_ in timeline:
        running += 1 if event == "start" else -1
        most = max(most, running)
    return most


# -- Slots -------------------------------------------------------------------------


def test_slots_go_first_come_first_served_never_more_than_the_limit(monkeypatch):
    monkeypatch.setattr(harbor, "POLL", 0.005)
    slots, order, timeline = Slots(2), [], []

    async def holder(n):
        async with slots.hold():
            order.append(n)
            timeline.append(("start", n))
            await asyncio.sleep(0.02 if n else 0.5)
            timeline.append(("end", n))

    async def main():
        await asyncio.gather(*(holder(n) for n in range(5)))

    asyncio.run(main())
    assert order == [0, 1, 2, 3, 4] and _in_flight(timeline) == 2
    # A sliding window: the slow holder 0 is still running while every other one comes and goes in the second slot.
    assert timeline.index(("end", 0)) > timeline.index(("end", 4))
    assert slots.held == 0


def test_a_burst_of_429s_halves_the_slots_once_and_never_below_one():
    slots = Slots(8)
    began = time.monotonic()
    assert slots.halve(began) == 4
    # The other trials of the burst began before the halving: they do not halve again.
    assert slots.halve(began) is None and slots.limit == 4
    assert slots.halve(time.monotonic()) == 2 and slots.halve(time.monotonic()) == 1
    assert slots.halve(time.monotonic()) is None and slots.limit == 1


def test_stopped_slots_start_nothing_and_raise_once_the_last_holder_is_done(
    monkeypatch,
):
    monkeypatch.setattr(harbor, "POLL", 0.005)
    slots, seen = Slots(1), []

    async def first():
        async with slots.hold():
            slots.stop(RuntimeError("stops with the backend"))
            await asyncio.sleep(0.05)
            seen.append("first finished")

    async def second():
        await asyncio.sleep(0.01)
        async with slots.hold():
            seen.append("second started")

    async def main():
        return await asyncio.gather(first(), second(), return_exceptions=True)

    done, refused = asyncio.run(main())
    assert (
        done is None
        and isinstance(refused, RuntimeError)
        and str(refused) == "stops with the backend"
    )
    assert seen == ["first finished"] and slots.held == 0


def test_a_cancelled_wait_gives_up_its_turn(monkeypatch):
    monkeypatch.setattr(harbor, "POLL", 0.005)
    slots, seen = Slots(1), []

    async def main():
        async def hold(name, seconds):
            async with slots.hold():
                seen.append(name)
                await asyncio.sleep(seconds)

        first = asyncio.ensure_future(hold("first", 0.05))
        await asyncio.sleep(0.01)
        waiting = asyncio.ensure_future(hold("cancelled", 0))
        third = asyncio.ensure_future(hold("third", 0))
        await asyncio.sleep(0.01)
        waiting.cancel()
        await asyncio.gather(first, third)

    asyncio.run(main())
    assert seen == ["first", "third"]


def test_each_sandbox_provider_has_its_cap_for_the_whole_process(monkeypatch):
    monkeypatch.delenv("ARENA_HARBOR_E2B_TRIALS", raising=False)
    monkeypatch.delenv("ARENA_HARBOR_LOCAL_TRIALS", raising=False)
    assert harbor.provider_slots("e2b").limit == harbor.CLOUD_TRIALS == 8
    assert (
        harbor.provider_slots("docker").limit == 1
        and harbor.provider_slots("docker").spacing == 0
    )
    assert harbor.provider_slots("e2b").spacing == harbor.START_SPACING == 1.0
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "3")
    monkeypatch.setenv("ARENA_HARBOR_LOCAL_TRIALS", "2")
    # The same slots, their limit read again: a setting changed between runs applies, and holders are kept.
    assert (
        harbor.provider_slots("e2b") is harbor.provider_slots("e2b")
        and harbor.provider_slots("e2b").limit == 3
    )
    assert harbor.provider_slots("docker").limit == 2


def test_a_named_pool_has_slots_of_its_own(monkeypatch):
    """A process that runs for several accounts gives each its pool: its limit is not the others', nor its holders."""
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "8")
    shared = harbor.provider_slots("e2b")
    monkeypatch.setenv(harbor.SANDBOX_POOL, "one")
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "2")
    one = harbor.provider_slots("e2b")
    monkeypatch.setenv(harbor.SANDBOX_POOL, "two")
    two = harbor.provider_slots("e2b")
    assert len({id(s) for s in (shared, one, two)}) == 3
    assert (shared.limit, one.limit, two.limit) == (8, 2, 2)

    async def main():
        async with harbor.sandbox_slot("e2b"):
            assert (shared.held, one.held, two.held) == (0, 0, 1)

    asyncio.run(main())
    # Blank is no pool: everyone's.
    monkeypatch.setenv(harbor.SANDBOX_POOL, "")
    assert harbor.provider_slots("e2b") is shared


def test_the_pools_of_a_provider_start_their_sandboxes_apart(monkeypatch):
    """The provider counts the starts a second of a key, which pools may share: the next pool waits its turn too."""
    monkeypatch.setattr(harbor, "START_SPACING", 0.2)
    monkeypatch.setattr(harbor, "POLL", 0.01)
    started: list[float] = []

    async def start(pool: str):
        monkeypatch.setenv(harbor.SANDBOX_POOL, pool)
        slot = harbor.sandbox_slot("e2b")
        await slot.__aenter__()
        started.append(time.monotonic())
        await slot.__aexit__(None, None, None)

    async def main():
        for pool in ("first", "second", ""):
            await start(pool)

    asyncio.run(main())
    assert all(later - earlier >= 0.2 for earlier, later in zip(started, started[1:]))


def test_the_local_docker_has_no_pools(monkeypatch):
    """It is one machine, whoever runs on it."""
    monkeypatch.delenv(harbor.SANDBOX_POOL, raising=False)
    shared = harbor.provider_slots("docker")
    monkeypatch.setenv(harbor.SANDBOX_POOL, "one")
    assert harbor.provider_slots("docker") is shared


# -- a Harbor cell ---------------------------------------------------------------------


def test_a_harbor_cell_keeps_its_slots_busy_until_its_last_rows(monkeypatch, tmp_path):
    """Two slots, one slow task: the four quick ones go through the other slot while it runs, in row order."""
    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={"slow": 1.5})
    names = ["slow", "q1", "q2", "q3", "q4"]
    _tasks(tmp_path, names)
    slots = Slots(2)
    task = _task(tmp_path, slots)

    async def cell():
        return await asyncio.gather(*(task.call(_row(tmp_path, n)) for n in names))

    answers = asyncio.run(cell())
    assert [a.get_json()["answer"] for a in answers] == ["hello"] * 5
    assert _in_flight(timeline) == 2
    assert [t for e, t, _ in timeline if e == "start"] == names
    assert timeline.index(("end", "slow", timeline[0][2])) == len(timeline) - 1
    assert (task.rows_answered, task.rows_unanswered, slots.held) == (5, 0, 0)
    # Each row reported once, as it ended.
    assert [r["answer"] for r in task.reported] == ["hello"] * 5


def test_a_rate_limited_row_halves_the_run_and_runs_once_more_at_the_back(
    monkeypatch, tmp_path
):
    from openarena.programs import harbor_program

    timeline: list = []
    # b ends well after a: each queues again from a thread of its own, and the first to queue goes first.
    _fake_trials(monkeypatch, timeline, delays={"b": 0.5}, failures={"a": 1, "b": 2})
    _tasks(tmp_path, ["a", "b", "c"])
    slots = Slots(4)
    task = _task(tmp_path, slots)

    async def cell():
        return await asyncio.gather(*(task.call(_row(tmp_path, n)) for n in "abc"))

    a, b, c = asyncio.run(cell())
    # a answered on its second go; b was rate-limited twice and fails; c was never limited.
    assert (
        a.get_json()["answer"] == "hello"
        and b is None
        and c.get_json()["answer"] == "hello"
    )
    # One burst (a and b began together): the run's slots halved once.
    assert slots.limit == 2
    assert [t for e, t, _ in timeline if e == "start"] == ["a", "b", "c", "a", "b"]
    assert (task.rows_answered, task.rows_unanswered) == (2, 1)
    assert "429" in task.first_failure
    lines = [
        json.loads(x)
        for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    assert [(x["task"], x["status"]) for x in lines if x["status"] != "started"].count(
        ("a", "failed")
    ) == 1
    # Each row is reported once, with its last outcome.
    assert len(task.reported) == 3 and task.reported.count(None) == 1


def test_a_row_that_failed_otherwise_is_not_retried(monkeypatch, tmp_path):
    timeline: list = []
    _fake_trials(monkeypatch, timeline, failures={"a": 1})
    monkeypatch.setattr(harbor_program_module(), "rate_limited", lambda error: False)
    _tasks(tmp_path, ["a"])
    slots = Slots(4)
    task = _task(tmp_path, slots)
    assert asyncio.run(task.call(_row(tmp_path, "a"))) is None
    assert [t for e, t, _ in timeline if e == "start"] == ["a"] and slots.limit == 4
    assert task.reported == [None]


def harbor_program_module():
    from openarena.programs import harbor_program

    return harbor_program


def test_what_a_rate_limit_says():
    from openarena.programs.harbor_program import rate_limited

    assert rate_limited(
        "the Harbor trial left no trajectory: RateLimitError: litellm.RateLimitError: 429 Too Many Requests"
    )
    assert rate_limited(
        "exit 1: stderr: Rate limit reached for gpt-4o"
    ) and rate_limited("too many requests")
    assert not rate_limited(None) and not rate_limited("exit 1: stderr: no such file")
    assert not rate_limited("error 4290: unrelated")
    # Forms a provider's limit takes, and a file an installer could not write that only names one.
    assert rate_limited("openai.RateLimitError: rate_limit_exceeded") and rate_limited(
        "the model was rate-limited"
    )
    assert not rate_limited(
        "exit 1: error: unable to write file tests/test_rate_limit.py\n  web UI build failed: exited 137"
    )


def test_rows_an_earlier_attempt_answered_are_reported_and_take_no_slot(
    monkeypatch, tmp_path
):
    timeline: list = []
    _fake_trials(monkeypatch, timeline)
    _tasks(tmp_path, ["a"])
    asyncio.run(_task(tmp_path, Slots(1)).call(_row(tmp_path, "a")))
    slots = Slots(1)
    again = _task(tmp_path, slots)

    async def held():
        async with slots.hold():  # every slot busy: a kept row needs none
            return await again.call(_row(tmp_path, "a"))

    assert asyncio.run(held()).get_json()["answer"] == "hello"
    assert len(timeline) == 2 and [r["answer"] for r in again.reported] == ["hello"]


# -- a sweep ------------------------------------------------------------------------------


def _harbor_config(tmp_path, tasks, models=("gpt-4o-mini", "gpt-4o"), batch_size=3):
    """A workspace's `harbor_tasks` dataset over `tasks`, scored by their tests, for each of `models`."""
    from openarena.cli.main import init
    from openarena.config.files import evaluation_config

    init(tmp_path / "ws")
    raw = evaluation_config(tmp_path / "ws" / "configs", "harbor")
    raw["models"] = {m: {"model": f"openai/{m}"} for m in models}
    raw["datasets"] = {
        "hello-tasks": {
            **raw["datasets"]["hello-tasks"],
            "config": {"path": str(tasks)},
        }
    }
    raw["evaluation"] = {
        **raw["evaluation"],
        "language_models": list(models),
        "datasets": ["hello-tasks"],
    }
    if batch_size:
        raw["evaluation"]["batch_size"] = batch_size
    for name in tasks.iterdir():
        shutil.copy(
            tmp_path / "ws" / "tasks" / "hello-world" / "task.toml", name / "task.toml"
        )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_a_sweep_runs_its_harbor_cells_together_on_threads_sharing_the_run_slots(
    monkeypatch, tmp_path
):
    from openarena.evaluate import run_sweep

    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={"t0": 0.2})
    tasks = _tasks(tmp_path, ["t0", "t1", "t2", "t3"])
    events: list = []
    result = asyncio.run(
        run_sweep(
            str(_harbor_config(tmp_path, tasks)),
            state_dir=tmp_path / "state",
            on_event=events.append,
        )
    )
    assert {
        (r["model"], r["status"]) for r in result["rows"] if r["metric"] == "reward"
    } == {("gpt-4o-mini", "COMPLETED"), ("gpt-4o", "COMPLETED")}
    # Never more than the run's 3 slots, the two cells' trials in flight together, each cell on a thread of its own.
    assert _in_flight(timeline) == 3
    assert len(
        {thread for _, _, thread in timeline}
    ) == 2 and threading.get_ident() not in {t for _, _, t in timeline}
    # Builds one after another: each cell's `cell_build` is followed by its own `cell_start`.
    builds = [
        (e["event"], e["model"])
        for e in events
        if e["event"] in ("cell_build", "cell_start")
    ]
    assert builds == [
        ("cell_build", "gpt-4o-mini"),
        ("cell_start", "gpt-4o-mini"),
        ("cell_build", "gpt-4o"),
        ("cell_start", "gpt-4o"),
    ]
    # Each cell counts its rows as it goes: a trial event per row, and no batch event.
    starts = {
        e["model"]: e["batches_total"] for e in events if e["event"] == "cell_start"
    }
    assert starts == {"gpt-4o-mini": 4, "gpt-4o": 4}
    for model in starts:
        trials = [e for e in events if e["event"] == "trial" and e["model"] == model]
        assert [e["batch"] for e in trials] == [1, 2, 3, 4] and all(
            e["batches_total"] == 4 for e in trials
        )
        assert trials[-1]["reward"] == 1.0 and trials[-1]["usage"][
            "cost"
        ] == pytest.approx(0.04)
        assert (
            trials[-1]["usage"]["input_tokens"] == 40
            and trials[-1]["usage"]["output_tokens"] == 20
        )
    assert not [e for e in events if e["event"] == "batch"]


def test_a_harbor_run_with_no_batch_size_runs_eight_trials_at_once(
    monkeypatch, tmp_path
):
    from openarena.evaluate import HARBOR_TRIALS, run_sweep

    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={f"t{n}": 0.1 for n in range(10)})
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "50")
    tasks = _tasks(tmp_path, [f"t{n}" for n in range(10)])
    asyncio.run(
        run_sweep(
            str(
                _harbor_config(
                    tmp_path, tasks, models=("gpt-4o-mini",), batch_size=None
                )
            ),
            state_dir=tmp_path / "state",
        )
    )
    assert HARBOR_TRIALS == 8 and _in_flight(timeline) == 8


def test_the_sandbox_cap_holds_across_a_run_with_more_slots(monkeypatch, tmp_path):
    from openarena.evaluate import run_sweep

    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={f"t{n}": 0.05 for n in range(4)})
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "2")
    tasks = _tasks(tmp_path, [f"t{n}" for n in range(4)])
    asyncio.run(
        run_sweep(
            str(_harbor_config(tmp_path, tasks, batch_size=8)),
            state_dir=tmp_path / "state",
        )
    )
    assert _in_flight(timeline) == 2


def test_a_drain_lets_the_trials_in_flight_finish_and_starts_no_other(
    monkeypatch, tmp_path
):
    from openarena.evaluate import SweepCancelled, run_sweep
    from openarena.programs import harbor_program

    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={"t0": 0.02, "t1": 0.2})
    tasks = _tasks(tmp_path, ["t0", "t1", "t2", "t3"])

    def on_event(event):
        # The backend stops as the first trial ends: no further trial or cell starts.
        if event["event"] == "trial" or (
            event["event"] in ("cell_build", "cell_start") and timeline
        ):
            raise SweepCancelled("stops with the backend")

    with pytest.raises(SweepCancelled, match="stops with the backend"):
        asyncio.run(
            run_sweep(
                str(
                    _harbor_config(
                        tmp_path, tasks, models=("gpt-4o-mini",), batch_size=2
                    )
                ),
                state_dir=tmp_path / "state",
                on_event=on_event,
            )
        )
    # t0 ended and stopped the run; t1, in flight, finished; nothing else started.
    assert [(e, t) for e, t, _ in timeline] == [
        ("start", "t0"),
        ("start", "t1"),
        ("end", "t0"),
        ("end", "t1"),
    ]
    lines = [
        json.loads(x)
        for x in (tmp_path / "state" / "harbor" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    assert sorted(
        (x["task"], x["status"]) for x in lines if x["status"] != "started"
    ) == [("t0", "answered"), ("t1", "answered")]


def test_a_stop_on_a_runs_last_row_still_stops_the_sweep(monkeypatch, tmp_path):
    """No row is left waiting for a slot to raise it: the sweep says it stopped all the same."""
    from openarena.evaluate import SweepCancelled, run_sweep

    timeline: list = []
    _fake_trials(monkeypatch, timeline)
    tasks = _tasks(tmp_path, ["t0"])

    def on_event(event):
        if event["event"] == "trial":
            raise SweepCancelled("stops with the backend")

    with pytest.raises(SweepCancelled, match="stops with the backend"):
        asyncio.run(
            run_sweep(
                str(
                    _harbor_config(
                        tmp_path, tasks, models=("gpt-4o-mini",), batch_size=2
                    )
                ),
                state_dir=tmp_path / "state",
                on_event=on_event,
            )
        )
    assert [(e, t) for e, t, _ in timeline] == [("start", "t0"), ("end", "t0")]


def test_rows_waiting_for_the_sandbox_cap_see_the_runs_stop(monkeypatch, tmp_path):
    """Eight run slots, a provider that runs one trial at a time: a stop while the first trial runs starts no other,
    and the provider's slots, shared with other runs, are left as they were."""
    from openarena.programs import harbor_program

    timeline: list = []
    _fake_trials(monkeypatch, timeline, delays={"t0": 0.3})
    monkeypatch.setenv("ARENA_HARBOR_E2B_TRIALS", "1")
    names = ["t0", "t1", "t2", "t3"]
    _tasks(tmp_path, names)
    slots = Slots(8)
    task = _task(tmp_path, slots)

    async def stop_once_t0_runs():
        while not timeline:
            await asyncio.sleep(0.005)
        slots.stop(RuntimeError("stops with the backend"))

    async def cell():
        rows = asyncio.gather(
            *(task.call(_row(tmp_path, n)) for n in names), return_exceptions=True
        )
        await stop_once_t0_runs()
        return await rows

    first, *others = asyncio.run(cell())
    assert first.get_json()["answer"] == "hello"
    assert all(
        isinstance(o, RuntimeError) and str(o) == "stops with the backend"
        for o in others
    )
    assert [(e, t) for e, t, _ in timeline] == [("start", "t0"), ("end", "t0")]
    provider = harbor.provider_slots("e2b")
    assert provider._stop is None and provider.held == 0 and slots.held == 0
    lines = [
        json.loads(x)
        for x in (tmp_path / "work" / harbor_program.TRIALS_LOG)
        .read_text()
        .splitlines()
    ]
    # The rows that never started are cut, so a resume runs them.
    assert sorted(
        (x["task"], x["status"], x.get("cut", False))
        for x in lines
        if x["status"] != "started"
    ) == [
        ("t0", "answered", False),
        ("t1", "failed", True),
        ("t2", "failed", True),
        ("t3", "failed", True),
    ]


def test_a_cancelled_sweep_returns_once_every_harbor_cell_thread_has_ended(
    monkeypatch, tmp_path
):
    """A Stop, and one cell takes longer than the other to close its sandbox: the first to end cancelled must not cut
    the wait for the other short, or the sweep returns before it and it ends on a closed loop."""
    from harbor.trial.trial import Trial

    from openarena.evaluate import run_sweep

    _fake_trials(monkeypatch, [])
    cells: list[threading.Thread] = []
    closed: list[str] = []

    async def create(config):
        class Ran:
            async def run(self):
                cells.append(threading.current_thread())
                try:
                    await asyncio.sleep(60)
                finally:  # the sandbox closing, slower for one model
                    name = threading.current_thread().name
                    await asyncio.sleep(0.3 if name.endswith(" gpt-4o") else 0)
                    closed.append(name)

        return Ran()

    monkeypatch.setattr(Trial, "create", staticmethod(create))
    raised: list = []
    monkeypatch.setattr(threading, "excepthook", raised.append)
    tasks = _tasks(tmp_path, ["t0"])

    async def main():
        sweep = asyncio.ensure_future(
            run_sweep(
                str(_harbor_config(tmp_path, tasks)), state_dir=tmp_path / "state"
            )
        )
        while len(cells) < 2 and not sweep.done():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # past the sweep's poll for the last cell's build
        sweep.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sweep
        return len(closed)

    closed_on_return = asyncio.run(main())
    # Joined once the sweep's loop is closed: a thread still ending then has nowhere to report to.
    for thread in cells:
        thread.join(5)
        assert not thread.is_alive()
    errors = [f"{e.thread.name}: {e.exc_value}" for e in raised]
    assert (closed_on_return, errors) == (2, [])
