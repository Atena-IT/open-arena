# License Apache 2.0: (c) 2026 Atena-Reply

"""An Open Arena platform from the terminal: `openarena evaluations run NAME --remote`, `openarena runs follow NAME/N`,
and what the platform holds, read with `list_registry`, `runs`, `get_run`, `get_result`, `cancel` and `ranking`.

`RemoteExecutor` is an `Executor` (`executors.py`) whose sweep is the platform's: it asks `POST /runs` to run the
evaluation saved under NAME in the workspace chosen with `--workspace`, `OPENARENA_WORKSPACE` or `openarena login
--workspace`, `default` when none is (the platform's models, datasets and keys, none of this machine's), follows the run until it ends, and gives back the result the engine would have, `meta` and `rows`.

What can go wrong on the way is said in plain sentences, each with what to do (`unreachable`, `refusal`):

- One `Idempotency-Key` is made per run and sent with every try of the request, so a try lost on the way and sent
  again makes one run, never two. When the request's outcome stays unknown (no answer, a 5xx), the key is kept in the
  user's config folder for `REMEMBER` seconds, per platform, workspace and evaluation: the same command run again asks with the
  same key, and gets the run the first try made if there was one.
- Following a run backs off when the platform stops answering (a redeploy takes a minute or more) and says so, once
  per try, and when it is back. Stopping (Ctrl-C, or the platform gone for `BACKOFF`'s whole length) never stops the
  run: the message names `openarena runs follow NAME/N`, which follows it again from any terminal.
- The workspace is sent as `X-Arena-Workspace` on every call, and named wherever a link or a command is printed for a
  workspace that is not `default`.
- Everything the platform says goes through `login.plain` before it reaches the terminal.
- The reads (`_call`) answer in the same plain sentences: what the platform sends back is returned as received, and
  anything else, a refusal, an answer that is not what was asked for, an older platform without the endpoint, is a
  `Refused` with what to do.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import uuid
from pathlib import Path

from openarena import login as signin
from openarena.executors import Event, Refused

# Seconds between two looks at a run.
POLL = 3.0
# Seconds of silence (no cell changed, no connection event) after which following says it is still there, so a quiet
# run is never taken for a command that has stopped.
HEARTBEAT = 60.0
# Seconds waited after each failed look at a run before the next, then it is given up: about five minutes in all,
# for a platform that is being redeployed.
BACKOFF = (3, 3, 5, 5, 10, 10, 15, 15) + (30,) * 8
# Tries of a request the platform may have answered badly or not at all, and the seconds waited between them.
ATTEMPTS = 3
PAUSE = 2.0
# `POST /runs` reads the datasets before it answers.
SUBMIT_TIMEOUT = 60
# A folder goes up in one request, and the platform reads every file of the ones it is asked to compare.
FOLDER_TIMEOUT = 300
# Answers that say "try again": the platform failing, not the request.
TRANSIENT = (500, 502, 503, 504)
ACTIVE = ("queued", "running")
# Where the platform lists each registry of a workspace.
REGISTRY_PATHS = {
    "models": "/models",
    "rewards": "/rewards",
    "datasets": "/datasets",
    "mcp_servers": "/mcp-servers",
    "a2a_agents": "/a2a-agents",
    "environments": "/environments",
    "evaluations": "/evaluations",
    "leaderboards": "/leaderboards",
}
# The cost metrics a cell's `usage` records, in USD: what a run spent is their sum.
COST_METRICS = ("cost", "reward_cost", "embedding_cost", "reward_embedding_cost", "sandbox_cost")
# Seconds a submit that got no answer is remembered, so the same command again asks with the same key.
REMEMBER = 900

# What `uuid4().hex` makes: a stored key that is anything else was not written by this code.
KEY = re.compile(r"[0-9a-f]{32}")

class Denied(Refused):
    """The platform will not let this key do it (a 401 or 403): the same request fails again, so a push stops asking."""


class Lost(Refused):
    """The platform could not be reached, or is failing: a push stops, and says what is left."""


# Said when a change got no answer: it may have been made.
CHANGE_LOST = "The change may or may not have been made: `openarena push` again lists what is left to do."

UNKNOWN = (
    "The platform did not confirm the run, which may or may not have been queued. Run the same command again within "
    "15 minutes: it asks again with the same key, so you get that run, never a second one."
)


def _clean(value):
    """Every string in what the platform sent (keys too), made printable by `login.plain`."""
    if isinstance(value, str):
        return signin.plain(value)
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    return value


def _reason(answer) -> str:
    """The platform's own sentence: its `detail`, and its `hint` where it has one."""
    if not isinstance(answer, dict):
        return ""
    detail = answer.get("detail")
    if isinstance(
        detail, list
    ):  # FastAPI's own validation error, when the app's handler is not in front
        detail = "; ".join(
            str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail
        )
    return " ".join(
        signin.plain(t)
        for t in (detail, answer.get("hint"))
        if isinstance(t, str) and t
    )


def _seconds(value) -> int | None:
    """A `Retry-After` in seconds, clamped; the header itself is never printed."""
    try:
        return min(max(int(value), 1), 3600)
    except (TypeError, ValueError):
        return None


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).hostname or url


def unreachable(error: Exception, url: str, *, submit: bool = False) -> str:
    """What to tell the person when the platform could not be reached at all, by what kind of failure it was."""
    host = _host(url)
    kind = getattr(error, "kind", "other")
    if kind == "dns":
        return (
            f"Could not find {host}: the name does not resolve. Check the address ({url}: `OPENARENA_URL`, or "
            "`openarena login --url`) and your network."
        )
    if kind == "refused":
        return f"{host} refused the connection. The platform may be down or restarting, or the address or port is wrong: check {url}."
    if kind == "timeout":
        slow = (
            " The platform reads the evaluation's datasets before it answers, so a large one can be slow."
            if submit
            else ""
        )
        return f"{host} did not answer in time.{slow} Try again; if it keeps happening, the platform or your network is slow or down."
    if kind == "tls":
        return (
            f"The security certificate of {host} was not accepted. Behind a company proxy, point SSL_CERT_FILE at your "
            "company's CA bundle; otherwise check the address."
        )
    if kind == "proxy":
        return f"A proxy between you and the platform refused the connection. Check HTTPS_PROXY and HTTP_PROXY, or ask your network admin to allow {host}."
    if kind == "reset":
        return f"The connection to {host} was cut off. The platform may be restarting: try again in a moment."
    return signin.plain(error)


# What each kind of failure is called in the one line printed while following retries.
SHORT = {
    "dns": "the name does not resolve",
    "refused": "connection refused",
    "timeout": "no answer in time",
    "tls": "certificate not accepted",
    "proxy": "a proxy refused",
    "reset": "connection cut off",
}


def _html(got) -> bool:
    """Whether the answer was a web page, which the platform's API never sends: its offline page, or another site."""
    return "html" in str(got.get("Content-Type") or "").lower() if got else False


def no_workspace(workspace: str, url: str) -> str:
    return (
        f"There is no workspace {workspace!r} on {url}. `openarena workspaces` lists the ones you can use; choose one with "
        f"--workspace, {signin.ENV_WORKSPACE}, or `openarena login --workspace`."
    )


def _unknown_workspace(status: int, answer) -> bool:
    """Whether the platform said the workspace named in the request does not exist (a 404 with that reason)."""
    return status == 404 and _reason(answer).startswith("No workspace named")


def refusal(
    status: int,
    answer,
    url: str,
    retry_after=None,
    workspace: str = signin.DEFAULT_WORKSPACE,
    off: str | None = None,
) -> str:
    """What to tell the person when the platform said no: one plain sentence, with the platform's own reason.

    `off` is what a bare 404 or 405 means for the request (default: remote runs are off)."""
    reason = _reason(answer)
    if _unknown_workspace(status, answer):
        return no_workspace(workspace, url)
    if status == 401:
        if os.environ.get(signin.ENV_API_KEY):
            return f"{url} does not accept {signin.ENV_API_KEY}, which wins over a saved sign-in: replace it, or unset it and run `openarena login`."
        return (
            f"{url} does not accept this API key. Sign in again with `openarena login`."
        )
    if status == 403:
        return (
            f"The platform does not allow this: {reason or 'forbidden'} "
            "The API key may be limited (`openarena whoami` says to what): `openarena login --scope full` makes a key with every permission you have, "
            "or ask an admin for the permission."
        )
    if status in (404, 405) and reason in ("", "Not Found", "Method Not Allowed"):
        return off or f"Remote runs are off on {url}: ask whoever runs it to turn them on, or check the address."
    if status == 422:
        return f"The platform would not run it: {reason or 'the request was refused'}"
    if status == 429:
        wait = _seconds(retry_after)
        return (
            f"{reason or 'The platform is running as many evaluations as it allows.'} "
            f"Wait for one to finish and try again{f' in about {wait} seconds' if wait else ' a little later'}."
        )
    return f"{url} answered {status}" + (f": {reason}" if reason else "") + "."


def _down(status: int, got, url: str) -> str:
    """A sentence for the platform failing (a 5xx), or answering with a page instead of its API."""
    if _html(got):
        return f"{url} answered with a web page, not the platform's API: the platform is down or being updated."
    return f"The platform is not answering properly ({url} answered {status}): it may be restarting."


# -- a submit whose outcome is unknown, remembered so the same command again cannot make a second run -------------------


def _store() -> Path:
    return signin.credentials_path().with_name("pending-runs.json")


def _load() -> dict:
    try:
        data = json.loads(_store().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    path = _store()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        # 0600 from the first byte, like `credentials.json`: the file names the platform and the evaluation.
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.chmod(temporary, 0o600)
        with os.fdopen(descriptor, "w") as file:
            json.dump(data, file)
        os.replace(temporary, path)
    except OSError:  # best effort: without it a retried command makes a second run only if the first did not answer
        pass


def _slot(url: str, workspace: str, name: str) -> str:
    return f"{url}|{workspace}|{name}"


def _fresh(entry, now: float) -> bool:
    """Whether an entry of the file is one this code wrote and is not past `REMEMBER`: a file edited by hand is none."""
    try:
        return (
            isinstance(entry, dict)
            and isinstance(entry.get("key"), str)
            and KEY.fullmatch(entry["key"]) is not None
            and now - float(entry["at"]) < REMEMBER
        )
    except (KeyError, TypeError, ValueError):
        return False


def _recall(url: str, workspace: str, name: str) -> str | None:
    """The key of the last submit of NAME to this workspace of the platform that got no answer, while it is fresh."""
    entry = _load().get(_slot(url, workspace, name))
    return entry["key"] if _fresh(entry, time.time()) else None


def _remember(url: str, workspace: str, name: str, key: str) -> None:
    now = time.time()
    data = {k: v for k, v in _load().items() if _fresh(v, now)}
    data[_slot(url, workspace, name)] = {"key": key, "at": now}
    _write(data)


def _forget(url: str, workspace: str, name: str) -> None:
    data = _load()
    if data.pop(_slot(url, workspace, name), None) is not None:
        _write(data)


class RemoteExecutor:
    """Runs the evaluation saved as NAME in a workspace of the platform `credentials` belong to, or follows a run there."""

    def __init__(self, credentials: signin.Credentials, workspace: str = signin.DEFAULT_WORKSPACE) -> None:
        self.credentials = credentials
        self.workspace = workspace
        # The run, once it is queued or attached to: what the CLI shows if the person stops following.
        self.run_id: str | None = None
        self.link: str | None = None
        # Whether a submit was sent and its outcome is not known: a run may exist that this command has not seen.
        self.unconfirmed = False
        # `(model, dataset)` of each cell that failed or was cancelled, once the run has ended.
        self.unfinished: list[tuple[str, str]] = []

    @property
    def command(self) -> str:
        """The command that follows the run again, in the workspace it is in."""
        return f"openarena runs follow {self.run_id}" + self._flag

    @property
    def again(self) -> str:
        return f"`{self.command}`"

    @property
    def _flag(self) -> str:
        return "" if self.workspace == signin.DEFAULT_WORKSPACE else f" --workspace {self.workspace}"

    @property
    def page(self) -> str:
        """The run's page, and for a workspace that is not `default` how to see it there: the web app shows the one
        its switcher chose, whatever the address says."""
        if self.workspace == signin.DEFAULT_WORKSPACE:
            return str(self.link)
        return f"{self.link} (the run is in workspace `{self.workspace}`: choose it in the web app's sidebar first)"

    def _send(
        self,
        method: str,
        path: str,
        body=None,
        *,
        headers=None,
        attempts: int = 1,
        timeout: int = signin.TIMEOUT,
        upload: bytes | None = None,
    ):
        """`(status, answer, headers)` of one request, sent again (the same request, so the same key) when the platform
        is unreachable or answers a 5xx; the last try's answer is the answer."""
        for attempt in range(1, attempts + 1):
            try:
                status, answer, got = signin.exchange(
                    self.credentials.url,
                    path,
                    method=method,
                    body=body,
                    token=self.credentials.token,
                    headers={signin.WORKSPACE_HEADER: self.workspace, **(headers or {})},
                    timeout=timeout,
                    upload=upload,
                )
            except signin.Unreachable as e:
                # A certificate the machine does not trust stays untrusted a second later.
                if attempt == attempts or e.kind == "tls":
                    raise
            else:
                if status not in TRANSIENT or attempt == attempts:
                    return status, answer, got
            time.sleep(PAUSE * attempt)
        raise AssertionError("unreachable")  # pragma: no cover

    def _refused(self, status, answer, got, off: str | None = None) -> Refused:
        return Refused(
            refusal(
                status,
                answer,
                self.credentials.url,
                got.get("Retry-After") if got else None,
                self.workspace,
                off,
            )
        )

    def _call(
        self,
        method: str,
        path: str,
        what: str,
        *,
        body=None,
        missing: str | None = None,
        conflict: str | None = None,
        ok: tuple[int, ...] = (200,),
        attempts: int = ATTEMPTS,
        lost: str = "",
        **sent,
    ):
        """The JSON the platform answers `method path` with, as received; anything else is a `Refused` in plain words.

        `what` is the thing asked for with its article ("a list of models"), `missing` the sentence for a 404 that names
        no workspace (the thing is not there), `conflict` the one for a 409, `ok` the statuses that are success (a 204 has no answer), `lost` what to
        add when a change may have been made though no answer came, `sent` the rest of what `_send` takes."""
        url = self.credentials.url
        try:
            status, answer, got = self._send(method, path, body, attempts=attempts, **sent)
        except signin.Unreachable as e:
            raise Lost(f"{unreachable(e, url)} {lost}".strip()) from None
        except signin.LoginError as e:  # a redirect
            raise Refused(signin.plain(e)) from None
        if status in TRANSIENT:
            raise Lost(f"{_down(status, got, url)} {lost}".strip())
        if status in ok:
            if answer is None and status != 204:
                raise Refused(
                    f"{url} sent something that is not {what}: is it an Open Arena platform's web app?"
                    + (" It sent a web page." if _html(got) else "")
                )
            return answer
        if status == 404 and missing and not _unknown_workspace(status, answer):
            raise Refused(missing)
        if status == 409 and conflict:
            raise Refused(conflict)
        if status == 422 and _reason(answer):
            raise Refused(_reason(answer))
        off = f"{url} does not serve {what}: it may be an older platform than this openarena, or the address is wrong."
        refused = self._refused(status, answer, got, off)
        raise (Denied if status in (401, 403) else Refused)(str(refused))

    @staticmethod
    def _run_path(name: str, number: int) -> str:
        return f"/runs/{urllib.parse.quote(name, safe='')}/{number}"

    def _where(self) -> str:
        return "" if self.workspace == signin.DEFAULT_WORKSPACE else f" in workspace {self.workspace!r}"

    def list_registry(self, section: str) -> list:
        """What the workspace holds in one registry (`REGISTRY_PATHS`), as the platform lists it."""
        what = f"a list of {section.replace('_', ' ')}"
        answer = self._call("GET", REGISTRY_PATHS[section], what)
        if not isinstance(answer, list):
            raise Refused(f"{self.credentials.url} sent something that is not {what}: is it an Open Arena platform's web app?")
        return answer

    def runs(self, evaluation: str | None = None) -> list:
        """The workspace's runs, newest first; those of one evaluation when it is named."""
        path = "/runs" if evaluation is None else f"/evaluations/{urllib.parse.quote(evaluation, safe='')}/runs"
        answer = self._call("GET", path, "a list of runs")
        runs = answer.get("runs") if isinstance(answer, dict) else None
        if not isinstance(runs, list):
            raise Refused(f"{self.credentials.url} sent something that is not a list of runs: is it an Open Arena platform's web app?")
        return runs

    def _no_run(self, name: str, number: int) -> str:
        return (
            f"The platform has no run {name}/{number}{self._where()}: it was deleted, or the name or number is wrong. "
            "`openarena runs list` lists the runs there."
        )

    def get_run(self, name: str, number: int) -> dict:
        """One run as the platform has it now."""
        answer = self._call("GET", self._run_path(name, number), "a run", missing=self._no_run(name, number))
        if not isinstance(answer, dict):
            raise Refused(f"{self.credentials.url} sent something that is not a run: is it an Open Arena platform's web app?")
        return answer

    def get_result(self, name: str, number: int) -> dict:
        """The result matrix of a run that has succeeded, as the platform sent it."""
        answer = self._call("GET", self._run_path(name, number) + "/result", "a result", missing=self._no_run(name, number))
        if not isinstance(answer, dict) or "meta" not in answer or "rows" not in answer:
            raise Refused(f"{self.credentials.url} sent something that is not a result: is it an Open Arena platform's web app?")
        return answer

    def cancel(self, name: str, number: int) -> dict:
        """Cancel a queued or running run (the platform leaves a finished one as it is); the run as it is after."""
        answer = self._call("POST", self._run_path(name, number) + "/cancel", "a run", missing=self._no_run(name, number))
        if not isinstance(answer, dict):
            raise Refused(f"{self.credentials.url} sent something that is not a run: is it an Open Arena platform's web app?")
        return answer

    def _entry_path(self, section: str, name: str) -> str:
        return f"{REGISTRY_PATHS[section]}/{urllib.parse.quote(name, safe='')}"

    def create(self, section: str, name: str, entry: dict) -> dict:
        """Add `entry` under `name` to a registry of the workspace (`POST`: the platform refuses a name already taken)."""
        return self._call(
            "POST", REGISTRY_PATHS[section], "an entry", body={"name": name, **entry}, ok=(200, 201, 202), attempts=1, lost=CHANGE_LOST
        )

    def update(self, section: str, name: str, changes: dict) -> dict:
        """Change the fields `changes` names of an entry (`PATCH`: a field not named stays as it is)."""
        missing = f"The platform has no {section.replace('_', ' ').rstrip('s')} {name!r}{self._where()}: it was deleted meanwhile."
        return self._call("PATCH", self._entry_path(section, name), "an entry", body=changes, missing=missing, attempts=1, lost=CHANGE_LOST)

    def delete(self, section: str, name: str) -> None:
        """Delete an entry from a registry of the workspace."""
        missing = f"The platform has no {section.replace('_', ' ').rstrip('s')} {name!r}{self._where()}: it is gone already."
        self._call("DELETE", self._entry_path(section, name), "an entry", missing=missing, ok=(200, 204), attempts=1, lost=CHANGE_LOST)

    # -- folders: a task's (`tasks`), and an environment's build files (`environments`) --

    def digests(self, section: str, names: list[str]) -> dict[str, str] | None:
        """The `folder_digest` of each of `names` the workspace holds; None from a platform that does not take whole folders."""
        what = "digests of folders"
        try:
            status, answer, _ = self._send("POST", f"/{section}/digests", {"names": names}, attempts=ATTEMPTS, timeout=FOLDER_TIMEOUT)
        except signin.Unreachable as e:
            raise Lost(unreachable(e, self.credentials.url)) from None
        if status in (404, 405) and not _unknown_workspace(status, answer):
            return None
        if status != 200:
            raise (Denied if status == 403 else Refused)(str(self._refused(status, answer, None)))
        found = answer.get("digests") if isinstance(answer, dict) else None
        if not isinstance(found, dict) or not all(isinstance(d, str) for d in found.values()):
            raise Refused(f"{self.credentials.url} sent something that is not {what}: is it an Open Arena platform's web app?")
        return found

    def _folder_path(self, section: str, name: str) -> str:
        return f"/{section}/{urllib.parse.quote(name, safe='')}"

    def folder_files(self, section: str, name: str) -> list[str]:
        """The path of each file of a folder there, less those the platform writes itself."""
        listed = self._call("GET", f"{self._folder_path(section, name)}/files", "a list of files")
        if not isinstance(listed, list) or not all(isinstance(f, dict) and isinstance(f.get("path"), str) for f in listed):
            raise Refused(f"{self.credentials.url} sent something that is not a list of files: is it an Open Arena platform's web app?")
        return [f["path"] for f in listed if f.get("kind", "file") == "file"]

    def task_names(self) -> list[str]:
        """The name of each task of the workspace."""
        listed = self._call("GET", "/tasks", "a list of tasks")
        if not isinstance(listed, list) or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in listed):
            raise Refused(f"{self.credentials.url} sent something that is not a list of tasks: is it an Open Arena platform's web app?")
        return [t["name"] for t in listed]

    def create_task(self, folder: bytes) -> None:
        """Add the task whose folder is in the zip `folder`, under its name there (the platform refuses a name already taken)."""
        self._call("POST", "/tasks/import", "a task", ok=(200, 201), attempts=1, lost=CHANGE_LOST, upload=folder, timeout=FOLDER_TIMEOUT)

    def replace_folder(self, section: str, name: str, expected: str, folder: bytes) -> None:
        """Put the zip `folder` in the place of a folder there, all of it or nothing, while its digest is still `expected`."""
        path = self._folder_path(section, name) + ("/files" if section == "environments" else "")
        self._call(
            "PUT", f"{path}?expected={expected}", "a folder", ok=(200, 204), attempts=1, lost=CHANGE_LOST, upload=folder, timeout=FOLDER_TIMEOUT,
            missing=f"The platform has no {section.rstrip('s')} {name!r}{self._where()}: it was deleted meanwhile.",
            conflict="It changed on the platform after the plan was made, so it was left as it is: run the same command again to see what differs now.",
        )

    def ranking(self, name: str) -> dict:
        """A saved leaderboard ranked by the platform, as its page ranks it."""
        missing = (
            f"The platform has no leaderboard {name!r}{self._where()}. `openarena leaderboards list --remote` lists them."
        )
        answer = self._call("GET", f"/leaderboards/{urllib.parse.quote(name, safe='')}/ranking", "a ranking", missing=missing)
        if not isinstance(answer, dict) or not isinstance(answer.get("rows"), list):
            raise Refused(f"{self.credentials.url} sent something that is not a ranking: is it an Open Arena platform's web app?")
        return answer

    def plan(self, name: str) -> dict:
        """What running NAME would run and cost, as the platform sizes it; nothing is queued."""
        url = self.credentials.url
        try:
            status, answer, got = self._send(
                "POST",
                "/runs",
                {"evaluation": name, "dry_run": True},
                attempts=ATTEMPTS,
                timeout=SUBMIT_TIMEOUT,
            )
        except signin.Unreachable as e:
            raise Refused(unreachable(e, url, submit=True)) from None
        if status in TRANSIENT:
            raise Refused(_down(status, got, url))
        if status != 200 or not isinstance(answer, dict):
            raise self._refused(status, answer, got)
        return answer

    def run(
        self, name: str, *, batch_size: int | None = None, on_event: Event | None = None
    ) -> dict:
        say = on_event or (lambda _event: None)
        if batch_size is not None:
            raise Refused(
                "--batch-size is for a local run: the platform runs the evaluation as it is saved."
            )
        url = self.credentials.url
        key = _recall(url, self.workspace, name)
        if key:
            say({"event": "key_reused"})
        key = key or uuid.uuid4().hex
        # Before the request, whatever becomes of it: the same command run again asks with this key.
        _remember(url, self.workspace, name, key)
        self.unconfirmed = True
        try:
            status, answer, got = self._send(
                "POST",
                "/runs",
                {"evaluation": name},
                headers={"Idempotency-Key": key},
                attempts=ATTEMPTS,
                timeout=SUBMIT_TIMEOUT,
            )
        except signin.Unreachable as e:
            raise Refused(f"{unreachable(e, url, submit=True)} {UNKNOWN}") from None
        except signin.LoginError as e:  # a redirect: an answer, so no run
            self._settled(name)
            raise Refused(signin.plain(e)) from None
        if status in TRANSIENT:
            raise Refused(f"{_down(status, got, url)} {UNKNOWN}")
        self._settled(name)
        number = answer.get("number") if isinstance(answer, dict) else None
        if status not in (200, 202):
            raise self._refused(status, answer, got)
        if not isinstance(number, int) or number < 1:
            raise Refused(
                f"{url} answered with something that is not a run: is it an Open Arena platform's web app?"
                + (" It sent a web page." if _html(got) else "")
            )
        self._attach(name, number)
        say(
            {
                "event": "run_queued",
                "id": self.run_id,
                "link": self.link,
                "workspace": self.workspace,
                "again": self.command,
                "replayed": got.get("Idempotency-Replayed") == "true",
            }
        )
        return self._follow(answer, say)

    def follow(self, name: str, number: int, *, on_event: Event | None = None) -> dict:
        """Follow the run `name/number` that is already on the platform, as `run` follows the one it queued."""
        say = on_event or (lambda _event: None)
        self._attach(name, number)
        say({"event": "run_following", "id": self.run_id, "link": self.link, "workspace": self.workspace})
        return self._follow(None, say)

    def _settled(self, name: str) -> None:
        """The submit was answered, whatever the answer: its key is no use to a next command."""
        self.unconfirmed = False
        _forget(self.credentials.url, self.workspace, name)

    def _attach(self, name: str, number: int) -> None:
        quoted = urllib.parse.quote(name, safe="")
        self.run_id = f"{name}/{number}"
        self._path = f"/runs/{quoted}/{number}"
        self.link = f"{self.credentials.url}/evaluations/{quoted}/{number}"

    def _stopped(self, text: str, *, sign_in: bool = False) -> Refused:
        """Following stopped, the run did not: say so, and how to follow it again."""
        first = (
            "Sign in again with `openarena login` (or set a valid OPENARENA_API_KEY), then follow"
            if sign_in
            else "Follow"
        )
        return Refused(
            f"{text} The run goes on there. {first} it again with {self.again}, or open {self.page}."
        )

    def _follow(self, state: dict | None, say) -> dict:
        seen: dict[tuple[str, str], str] = {}
        last = time.monotonic()

        def spoken(event: dict) -> None:
            nonlocal last
            last = time.monotonic()
            say(event)

        while True:
            if state is not None:
                self._announce(state, seen, spoken)
                status = state.get("status")
                if status not in ACTIVE and not (
                    status == "interrupted" and state.get("resume_on_start")
                ):
                    break
                if time.monotonic() - last >= HEARTBEAT:
                    progress = state.get("progress") if isinstance(state.get("progress"), dict) else {}
                    spoken(
                        {
                            "event": "still_following",
                            "status": _clean(status),
                            "done": progress.get("done"),
                            "total": progress.get("total"),
                        }
                    )
                time.sleep(POLL)
            state = self._look(spoken)

        self.unfinished = [
            (c.get("model"), c.get("dataset"))
            for c in _clean((state.get("progress") or {}).get("cells") or [])
            if c.get("status") in ("failed", "cancelled")
        ]
        if status == "succeeded":
            return self._result()
        error = _reason({"detail": state.get("error")})
        if status == "failed":
            raise Refused(
                f"The run failed{f': {error}' if error else ''}. The log is at {self.page}"
            )
        if status == "cancelled":
            raise Refused(f"The run was cancelled on the platform: {self.page}")
        if status == "interrupted":
            raise Refused(
                f"The platform restarted under the run and has not resumed it; resume it from {self.page}"
            )
        # Never a quiet end: a status this openarena does not know is said, with how to follow the run again.
        raise self._stopped(
            f"The platform reports the run as {signin.plain(str(status))!r}, which this openarena does not know how to follow."
        )

    def _look(self, say) -> dict:
        """The run as the platform says it now. A platform that does not answer is waited for, `BACKOFF` long, with a
        line for each failed look and one when it is back; a refusal ends the following at once."""
        url = self.credentials.url
        for down in range(len(BACKOFF) + 1):
            try:
                code, found, got = self._send("GET", self._path)
            except signin.Unreachable as e:
                why, full = SHORT.get(e.kind, "could not connect"), unreachable(e, url)
            except signin.LoginError as e:  # a redirect
                raise self._stopped(signin.plain(e)) from None
            else:
                if code == 200 and isinstance(found, dict):
                    if down:
                        say({"event": "connection_back"})
                    return found
                if code < 500 and code != 200:
                    raise self._midway(code, found, got)
                full = (
                    _down(code, got, url)
                    if code != 200
                    else f"{url} answered with something that is not a run."
                )
                why = (
                    "the platform is down or being updated"
                    if _html(got) or code != 200
                    else "not a run"
                )
            if down == len(BACKOFF):
                break
            say(
                {
                    "event": "connection_lost",
                    "attempt": down + 1,
                    "of": len(BACKOFF),
                    "why": why,
                }
            )
            time.sleep(BACKOFF[down])
        minutes = max(1, round(sum(BACKOFF) / 60))
        raise self._stopped(
            f"{full.rstrip('.')}. Gave up after about {minutes} minute{'s' if minutes != 1 else ''}."
        )

    def _midway(self, code, answer, got) -> Refused:
        """A refusal while following: what it means for the run, which is not stopped by it."""
        reason = _reason(answer)
        if _unknown_workspace(code, answer):
            return Refused(no_workspace(self.workspace, self.credentials.url))
        if code == 401:
            return self._stopped(
                "The platform no longer accepts the API key: it expired or was revoked.",
                sign_in=True,
            )
        if code == 403:
            return self._stopped(
                f"The API key may no longer look at this run ({reason or 'forbidden'}): `openarena whoami` shows its limit."
            )
        if code == 404:
            return Refused(
                f"The platform has no run {self.run_id}: it was deleted, or the number is wrong. There is nothing to follow."
            )
        return self._stopped(
            refusal(
                code,
                answer,
                self.credentials.url,
                got.get("Retry-After") if got else None,
                self.workspace,
            )
        )

    def workspaces(self) -> list[dict]:
        """The workspaces of the organisation of this API key, `default` first, each with what it holds."""
        url = self.credentials.url
        try:
            status, answer, got = self._send("GET", "/workspaces", attempts=ATTEMPTS)
        except signin.Unreachable as e:
            raise Refused(unreachable(e, url)) from None
        if status in TRANSIENT:
            raise Refused(_down(status, got, url))
        listed = answer.get("workspaces") if isinstance(answer, dict) else None
        if status != 200 or not isinstance(listed, list):
            if status == 200:
                raise Refused(f"{url} answered with something that is not a list of workspaces: is it an Open Arena platform's web app?")
            raise self._refused(status, answer, got)
        return [w for w in _clean(listed) if isinstance(w, dict) and isinstance(w.get("name"), str)]

    def _result(self) -> dict:
        url = self.credentials.url
        read = f"Read it at {self.page}, or try {self.again} again later."
        try:
            status, answer, got = self._send(
                "GET", f"{self._path}/result", attempts=ATTEMPTS
            )
        except signin.Unreachable as e:
            raise Refused(
                f"The run is done, but its result could not be read: {unreachable(e, url)} {read}"
            ) from None
        except signin.LoginError as e:
            raise Refused(
                f"The run is done, but its result could not be read: {signin.plain(e)} {read}"
            ) from None
        if status in TRANSIENT:
            raise Refused(
                f"The run is done, but its result could not be read: {_down(status, got, url)} {read}"
            )
        if (
            status != 200
            or not isinstance(answer, dict)
            or "meta" not in answer
            or "rows" not in answer
        ):
            said = (
                str(self._refused(status, answer, got))
                if status != 200
                else f"{url} sent something that is not a result."
            )
            raise Refused(
                f"The run is done, but its result could not be read: {said} {read}"
            )
        # As received: `--json` writes what the platform sent; the CLI cleans a value where it prints it.
        return answer

    @staticmethod
    def _announce(state: dict, seen: dict, say) -> None:
        """One event for each cell whose status changed since the last look."""
        for cell in _clean((state.get("progress") or {}).get("cells") or []):
            key, now = (cell.get("model"), cell.get("dataset")), cell.get("status")
            if seen.get(key) == now:
                continue
            seen[key] = now
            where = {"model": key[0], "dataset": key[1]}
            if now == "running":
                say({"event": "cell_start", **where})
            elif now == "succeeded":
                reward = cell.get("reward")
                say(
                    {
                        "event": "cell_end",
                        **where,
                        "metrics": {"reward": reward}
                        if isinstance(reward, (int, float))
                        else {},
                    }
                )
            elif now == "failed":
                say(
                    {
                        "event": "cell_failed",
                        **where,
                        "error": cell.get("error") or "no reason given",
                    }
                )
