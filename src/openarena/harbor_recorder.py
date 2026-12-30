# License Apache 2.0: (c) 2026 Atena-Reply

"""What a sandboxed agent's trial used, read from its model calls (ABC-421).

An agent installed in a sandbox calls its provider itself, and what it reports leaves out reasoning tokens, calls to a
second model and what was charged. `record` starts `openarena.recorder` in the trial's sandbox as the agent is about to
run and hands the agent its address; `with_calls` reads its log back into the trial's line. Where it cannot run, the
agent goes to its provider as before and the line keeps the agent's own figures.
"""

from __future__ import annotations

import json
import logging
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from openarena import recorder

log = logging.getLogger("uvicorn.error")

# A harness, and a provider, is added once it passes a trial against a fake provider.
AGENTS = ("opencode", "mini-swe-agent")
PROVIDERS = ("openrouter", "openai")
# The recorder's log, in the agent's logs, which Harbor brings back.
LOG = "model-calls.jsonl"
SANDBOX_LOG = f"/logs/agent/{LOG}"
# Left in the trial's folder, which no sandbox mounts, once its agent is pointed at the recorder. Without it the log is
# whatever the sandbox wrote, and is not read.
RECORDED = "model-calls.recorded"
SCRIPT = "/tmp/openarena-recorder.py"
STOP = "/tmp/openarena-recorder.stop"
PORT = 18421
# Run in the sandbox with the agent's environment: says `reached` once the provider answered through the recorder, with any
# status (401 with no key is the usual one), and not when the recorder is not up, cannot reach it, or a proxy stands between.
PROBE = f"""
import sys, time, urllib.error, urllib.request
end = time.time() + 20
while time.time() < end:
    try:
        answer = urllib.request.urlopen(sys.argv[1], timeout=20)
    except urllib.error.HTTPError as e:
        answer = e
    except OSError:
        time.sleep(0.25)
        continue
    print("reached" if answer.headers.get("{recorder.MARK}") else "not through the recorder")
    break
"""


def record(trial, agent: str, model: str | None) -> None:
    """Record the model calls of `trial`'s agent, when it is one of `AGENTS` on one of `PROVIDERS`."""
    if agent not in AGENTS or (model or "").split("/", 1)[0] not in PROVIDERS:
        return
    from harbor.trial.hooks import TrialEvent

    pointed = []

    async def start(event):
        try:
            if url := await _start(trial):
                (trial.paths.trial_dir / RECORDED).touch()
                trial.agent._base_url = url  # private in Harbor 0.27, read as the agent runs: a test pins it
                pointed.append(url)
        except Exception as e:  # noqa: BLE001 - a recorder that fails never costs the run
            _unrecorded(type(e).__name__)  # not its text: a sandbox's error can quote the command, keys included

    async def stop(event):
        if not pointed:
            return
        trial.agent._base_url = None
        try:
            await _stop(trial.agent_environment)
        except Exception as e:  # noqa: BLE001 - the sandbox goes with the trial either way
            log.warning("Harbor: the recorder of this trial did not stop (%s).", type(e).__name__)

    trial.add_hook(TrialEvent.AGENT_START, start)
    trial.add_hook(TrialEvent.AGENT_END, stop)


def _unrecorded(why: str) -> None:
    log.warning("Harbor: this trial's model calls are not recorded (%s); its line keeps the agent's figures.", why)


async def _start(trial) -> str | None:
    """The address to hand the agent: the recorder's, once a request went through it to the provider; else None."""
    from harbor.models.task.config import NetworkMode

    if trial.task.config.steps:  # shortcut: a task of several steps runs its agent once a step; record those when one is run
        return None
    # Harbor opens a restricted network to the agent's provider by the address the agent has: a local one would shut the
    # provider out. shortcut: public networks only; add the provider to the allowlist when a restricted task needs figures.
    if trial._network_plan(None).agent_phase.network_mode != NetworkMode.PUBLIC:
        return None
    connection = trial.agent.model_connection
    upstream = urlsplit(connection.inference_base_url or "")
    if not connection.can_configure_base_url or upstream.scheme not in ("http", "https") or not upstream.hostname:
        return None
    if upstream.username or upstream.query:
        return None
    environment = trial.agent_environment
    await environment.upload_file(recorder.__file__, SCRIPT)
    run = f"python3 {SCRIPT} {shlex.quote(f'{upstream.scheme}://{upstream.netloc}')} {PORT} {SANDBOX_LOG}"
    loop = f"while [ ! -e {STOP} ]; do {run}; [ -e {STOP} ] || sleep 1; done"  # a recorder that dies starts again
    await environment.exec(f"rm -f {STOP}; nohup sh -c {shlex.quote(loop)} >/dev/null 2>&1 &", timeout_sec=30)
    url = f"http://127.0.0.1:{PORT}{upstream.path.rstrip('/')}"
    probe = await environment.exec(
        f"python3 -c {shlex.quote(PROBE)} {shlex.quote(url + '/models')}", env=dict(trial.agent.extra_env), timeout_sec=60
    )
    if (probe.stdout or "").strip() != "reached":
        await _stop(environment)
        said = ((probe.stdout or "") + (probe.stderr or "")).strip()[-300:] or "no answer"
        return _unrecorded(f"no request reached the provider through it: {said}")
    return url


async def _stop(environment) -> None:
    await environment.exec(f"touch {STOP}; kill $(cat {SCRIPT}.pid) 2>/dev/null; true", timeout_sec=30)


def with_calls(usage: dict[str, Any], trial_dir: Path, model: str) -> dict[str, Any]:
    """A trial's `usage` as its line says it: what the calls in the recorder's log used, else `usage`, the agent's own.

    `usage_source` says which: `calls`; `agent` when no call was recorded; `partial` when a call's usage is missing (cut,
    or answered without it) or the agent counted more, and each figure is then the larger of the two. A call costs what
    the provider charged, else its tokens at the arena's price for the model asked (`cost_source`: `charged`, `list`,
    `mixed`); one with neither leaves the trial's cost unknown.
    """
    try:
        return _with_calls(usage, trial_dir, model)
    except Exception as e:  # noqa: BLE001 - the log was written in the sandbox: nothing in it costs the row
        log.warning("Harbor: the recorded model calls of %s could not be read (%s).", trial_dir.name, e)
        return {**usage, "usage_source": "agent"} if usage else usage


def _with_calls(usage: dict[str, Any], trial_dir: Path, model: str) -> dict[str, Any]:
    from openarena.harbor_agents import token_cost

    sent, answers = {}, {}
    path = trial_dir / "agent" / LOG
    ours = (trial_dir / RECORDED).is_file() and path.is_file()
    for raw in path.read_text(errors="replace").splitlines() if ours else []:
        try:
            line = json.loads(raw)
        except ValueError:
            continue  # the last line, torn by a kill
        (answers if "status" in line else sent)[line["id"]] = line
    if not sent:
        return {**usage, "usage_source": "agent"} if usage else usage
    tokens = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")
    models: dict[str, dict[str, Any]] = {}
    sources, partial = set(), False
    for key, call in sent.items():
        answer = answers.get(key)
        if answer is None:
            partial = True
            continue
        if answer["status"] >= 300:
            continue  # refused: nothing billed
        name = f"{model.split('/', 1)[0]}/{call['model']}" if call.get("model") else model
        counted = models.setdefault(name, {"calls": 0, **dict.fromkeys(tokens, 0), "cost_usd": 0.0})
        counted["calls"] += 1
        said = "input" in answer or "output" in answer
        partial = partial or not said or bool(answer.get("cut"))
        if not said:
            continue
        got = {key: answer.get(key.removesuffix("_tokens")) or 0 for key in tokens}
        for field, value in got.items():
            counted[field] += value
        cost, source = answer.get("cost"), "charged"
        if cost is None:
            cost, source = token_cost(name, got["input_tokens"], got["output_tokens"], got["cached_tokens"]), "list"
            if cost is None and token_cost(name, 1, 1) == 0:
                cost = 0.0
        sources.add(source)
        counted["cost_usd"] = None if cost is None or counted["cost_usd"] is None else counted["cost_usd"] + cost
    if not sources:  # every call cut, refused or silent: there is nothing of the calls' to show
        return {"cost_usd": None, **usage, "usage_source": "partial" if partial else "agent"}
    costs = [m["cost_usd"] for m in models.values()]
    recorded: dict[str, Any] = {key: sum(m[key] for m in models.values()) for key in ("calls", *tokens)}
    recorded["cost_usd"] = None if None in costs else sum(costs)
    partial = partial or any((usage.get(key) or 0) > recorded[key] for key in ("input_tokens", "output_tokens"))
    if partial:
        for key in ("input_tokens", "cached_tokens", "output_tokens"):
            recorded[key] = max(recorded[key], usage.get(key) or 0)
        if recorded["cost_usd"] is not None and (usage.get("cost_usd") or 0) > recorded["cost_usd"]:
            recorded["cost_usd"], sources = usage["cost_usd"], set()  # the agent's figure: no source of the calls' to name
    if recorded["cost_usd"] is not None and sources:
        recorded["cost_source"] = sources.pop() if len(sources) == 1 else "mixed"
    return {**recorded, "usage_source": "partial" if partial else "calls", "models": models}
