# License Apache 2.0: (c) 2026 Atena-Reply

"""A run on an Open Arena platform: `openarena evaluations run NAME --remote`.

`RemoteExecutor` is an `Executor` (`executors.py`) whose sweep is the platform's: it asks `POST /runs` to run the
evaluation saved under NAME in the signed-in workspace (the platform's models, datasets and keys, none of this
machine's), follows the run until it ends, and gives back the result the engine would have, `meta` and `rows`.

One `Idempotency-Key` is made per run and sent with every try of the request, so a try that was lost on the way and
sent again makes one run, never two. Stopping the CLI (Ctrl-C) stops following, never the run. Everything the platform
says goes through `login.plain` before it reaches the terminal.
"""

from __future__ import annotations

import os
import time
import urllib.parse
import uuid

from openarena import login as signin
from openarena.executors import Event, Refused

# Seconds between two looks at a run; how many looks in a row may fail before the CLI stops following.
POLL = 3.0
LOST = 6
# Tries of a request the platform may have answered badly or not at all, and the seconds waited between them.
ATTEMPTS = 3
PAUSE = 2.0
# `POST /runs` reads the datasets before it answers.
SUBMIT_TIMEOUT = 60
TRANSIENT = (502, 503, 504)
ACTIVE = ("queued", "running")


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


def refusal(status: int, answer, url: str, retry_after=None) -> str:
    """What to tell the person when the platform said no: one plain sentence, with the platform's own reason."""
    reason = _reason(answer)
    if status == 401:
        if os.environ.get(signin.ENV_API_KEY):
            return f"{url} does not accept {signin.ENV_API_KEY}, which wins over a saved sign-in: replace it, or unset it and run `openarena login`."
        return f"{url} does not accept this API key. Sign in again with `openarena login`."
    if status == 403:
        return (
            f"The platform does not allow this: {reason or 'forbidden'} "
            "The API key may be limited (`openarena whoami` says to what): `openarena login --scope full` makes a key with every permission you have, "
            "or ask an admin for the permission."
        )
    if status in (404, 405) and reason in ("", "Not Found", "Method Not Allowed"):
        return f"Remote runs are off on {url}: ask whoever runs it to turn them on, or check the address."
    if status == 422:
        return f"The platform would not run it: {reason or 'the request was refused'}"
    if status == 429:
        wait = _seconds(retry_after)
        return (
            f"{reason or 'The platform is running as many evaluations as it allows.'} "
            f"Wait for one to finish and try again{f' in about {wait} seconds' if wait else ' a little later'}."
        )
    return f"{url} answered {status}" + (f": {reason}" if reason else "") + "."


class RemoteExecutor:
    """Runs the evaluation saved as NAME on the platform `credentials` belong to (see the module docstring)."""

    def __init__(self, credentials: signin.Credentials) -> None:
        self.credentials = credentials
        # Where the run is on the platform, once it is queued; what the CLI shows if the person stops following.
        self.link: str | None = None
        # `(model, dataset)` of each cell that failed or was cancelled, once the run has ended.
        self.unfinished: list[tuple[str, str]] = []

    def _send(
        self,
        method: str,
        path: str,
        body=None,
        *,
        headers=None,
        attempts: int = 1,
        timeout: int = signin.TIMEOUT,
    ):
        """`(status, answer, headers)` of one request, sent again (the same request, so the same key) when the platform
        is unreachable or answers 502 to 504; the last try's answer is the answer."""
        for attempt in range(1, attempts + 1):
            try:
                status, answer, got = signin.exchange(
                    self.credentials.url,
                    path,
                    method=method,
                    body=body,
                    token=self.credentials.token,
                    headers=headers,
                    timeout=timeout,
                )
            except signin.Unreachable:
                if attempt == attempts:
                    raise
            else:
                if status not in TRANSIENT or attempt == attempts:
                    return status, answer, got
            time.sleep(PAUSE * attempt)
        raise AssertionError("unreachable")  # pragma: no cover

    def _refused(self, status, answer, got) -> Refused:
        return Refused(
            refusal(
                status,
                answer,
                self.credentials.url,
                got.get("Retry-After") if got else None,
            )
        )

    def plan(self, name: str) -> dict:
        """What running NAME would run and cost, as the platform sizes it; nothing is queued."""
        try:
            status, answer, got = self._send(
                "POST",
                "/runs",
                {"evaluation": name, "dry_run": True},
                attempts=ATTEMPTS,
                timeout=SUBMIT_TIMEOUT,
            )
        except signin.Unreachable as e:
            raise Refused(signin.plain(e)) from None
        if status != 200 or not isinstance(answer, dict):
            raise self._refused(status, answer, got)
        return _clean(answer)

    def run(
        self, name: str, *, batch_size: int | None = None, on_event: Event | None = None
    ) -> dict:
        say = on_event or (lambda _event: None)
        if batch_size is not None:
            raise Refused(
                "--batch-size is for a local run: the platform runs the evaluation as it is saved."
            )
        url = self.credentials.url
        try:
            status, answer, got = self._send(
                "POST",
                "/runs",
                {"evaluation": name},
                headers={"Idempotency-Key": uuid.uuid4().hex},
                attempts=ATTEMPTS,
                timeout=SUBMIT_TIMEOUT,
            )
        except signin.Unreachable as e:
            raise Refused(
                f"{signin.plain(e)} The request may have reached the platform: look at {url}/evaluations before running it again."
            ) from None
        number = answer.get("number") if isinstance(answer, dict) else None
        if status not in (200, 202):
            raise self._refused(status, answer, got)
        if not isinstance(number, int) or number < 1:
            raise Refused(
                f"{url} answered with something that is not a run: is it an Open Arena platform?"
            )
        path = f"/runs/{urllib.parse.quote(name, safe='')}/{number}"
        self.link = f"{url}/evaluations/{urllib.parse.quote(name, safe='')}/{number}"
        say(
            {
                "event": "run_queued",
                "id": f"{name}/{number}",
                "link": self.link,
                "replayed": got.get("Idempotency-Replayed") == "true",
            }
        )

        seen: dict[tuple[str, str], str] = {}
        state, lost = answer, 0
        while True:
            self._announce(state, seen, say)
            status = state.get("status")
            if status not in ACTIVE and not (
                status == "interrupted" and state.get("resume_on_start")
            ):
                break
            time.sleep(POLL)
            try:
                code, found, got = self._send("GET", path)
            except signin.Unreachable:
                code, found = 0, None
            if code == 200 and isinstance(found, dict):
                state, lost = found, 0
            elif code == 0 or code >= 500:
                lost += 1
                if lost >= LOST:
                    raise Refused(
                        f"Lost touch with the platform. The run goes on there: {self.link}"
                    ) from None
            else:
                raise self._refused(code, found, got)

        self.unfinished = [
            (c["model"], c["dataset"])
            for c in _clean((state.get("progress") or {}).get("cells") or [])
            if c.get("status") in ("failed", "cancelled")
        ]
        if status == "succeeded":
            return self._result(path)
        error = _reason({"detail": state.get("error")})
        if status == "failed":
            raise Refused(
                f"The run failed{f': {error}' if error else ''}. The log is at {self.link}"
            )
        if status == "cancelled":
            raise Refused(f"The run was cancelled on the platform: {self.link}")
        raise Refused(
            f"The platform restarted under the run and has not resumed it; resume it from {self.link}"
        )

    def _result(self, path: str) -> dict:
        try:
            status, answer, got = self._send("GET", f"{path}/result", attempts=ATTEMPTS)
        except signin.Unreachable as e:
            raise Refused(
                f"{signin.plain(e)} The run is done; its result is at {self.link}"
            ) from None
        if (
            status != 200
            or not isinstance(answer, dict)
            or "meta" not in answer
            or "rows" not in answer
        ):
            raise self._refused(status, answer, got)
        return _clean(answer)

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
