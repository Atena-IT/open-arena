# License Apache 2.0: (c) 2026 Atena-Reply

"""Signing in to an Open Arena platform from a terminal: `openarena login`, `whoami` and `logout`.

The platform hands a terminal an access token the way `gh auth login` does (device sign-in, RFC 8628): the CLI
asks the platform for a short code, the person approves that code in the platform's web app, signed in, and the
CLI, polling meanwhile, is given the token once. Nothing is copied by hand. The token acts as that person in
the organisation they approved it in, with the permissions they hold there, for 90 days unless they said
otherwise; it never carries an admin role.

The token is kept in `credentials.json` under the user's config folder (`click.get_app_dir`, mode 0600).
`ARENA_URL` and `ARENA_TOKEN` in the environment win over it, for CI. Signing in sends nothing about a run:
this module only knows how to prove who you are; it is the base for whatever talks to the platform next.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import click

ENV_URL = "ARENA_URL"
ENV_TOKEN = "ARENA_TOKEN"
TOKEN_PREFIX = "arena_"
# Seconds a request waits for the platform; a poll that hangs is one that is retried.
TIMEOUT = 20


class LoginError(Exception):
    """Something the person can act on, in one sentence."""


@dataclass
class Credentials:
    url: str
    token: str
    expires_at: str | None = None
    user: str | None = None
    organisation: str | None = None


def credentials_path() -> Path:
    return Path(click.get_app_dir("openarena")) / "credentials.json"


def load() -> Credentials | None:
    """The saved sign-in, or None when there is none or the file is not one."""
    try:
        return Credentials(**json.loads(credentials_path().read_text()))
    except (OSError, ValueError, TypeError):
        return None


def save(credentials: Credentials) -> Path:
    """Write the sign-in where only this user reads it."""
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Created 0600 from the start, so the token is never readable by others, not even for a moment.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump(asdict(credentials), file, indent=2)
    path.chmod(0o600)
    return path


def current() -> Credentials | None:
    """The sign-in in force: `ARENA_URL` and `ARENA_TOKEN` when both are set, else the saved one."""
    url, token = os.environ.get(ENV_URL), os.environ.get(ENV_TOKEN)
    if url and token:
        return Credentials(url=url.rstrip("/"), token=token)
    return load()


def _call(
    url: str,
    path: str,
    *,
    method: str = "POST",
    body: dict | None = None,
    token: str | None = None,
):
    """`(status, answer)` of one call to `<url>/api<path>`; the platform's refusals are answers, an unreachable one is an error."""
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = (
        json.dumps(body if body is not None else {}).encode()
        if method == "POST"
        else None
    )
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310  (the platform the person named)
            raw, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        raw, status = error.read(), error.code
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise LoginError(
            f"Could not reach {url}: {getattr(error, 'reason', error)}"
        ) from None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def _detail(answer) -> str:
    detail = answer.get("detail") if isinstance(answer, dict) else None
    return detail if isinstance(detail, str) else "no reason given"


def start(url: str, name: str) -> dict:
    """Ask the platform for a sign-in: `device_code`, `user_code`, `expires_in` and `interval`."""
    status, answer = _call(url, "/auth/device/code", body={"name": name})
    if status != 201:
        hint = " Is this the address of the web app?" if status == 404 else ""
        raise LoginError(
            f"{url} would not start a sign-in ({status}: {_detail(answer)}).{hint}"
        )
    return answer


def wait(url: str, started: dict) -> dict:
    """Poll until the person approves; the token as the platform made it (`secret`, `expires_at`, `tenant`...)."""
    interval = max(1, int(started["interval"]))
    deadline = time.monotonic() + started["expires_in"]
    while time.monotonic() < deadline:
        time.sleep(interval)
        status, answer = _call(
            url, "/auth/device/token", body={"device_code": started["device_code"]}
        )
        if status == 200:
            return answer
        if status == 429:
            interval += 5
        elif status != 428:
            raise LoginError(_detail(answer))
    raise LoginError(
        "The code expired before it was approved. Run `openarena login` again."
    )


def who(credentials: Credentials) -> dict:
    """The platform's account of the token's owner (`/auth/me`), or a `LoginError` saying to sign in again."""
    status, answer = _call(
        credentials.url, "/auth/me", method="GET", token=credentials.token
    )
    if status == 401:
        raise LoginError(
            f"{credentials.url} no longer accepts this token ({_detail(answer)}). Run `openarena login`."
        )
    if status != 200:
        raise LoginError(f"{credentials.url} answered {status}: {_detail(answer)}")
    return answer


def revoke(credentials: Credentials) -> None:
    """Revoke the token on the platform, so a copy of the file is worth nothing; a `LoginError` when it did not go through."""
    if not credentials.token.startswith(TOKEN_PREFIX):
        raise LoginError(
            "This is not an access token (arena_...), so there is nothing to revoke."
        )
    token_id = credentials.token.removeprefix(TOKEN_PREFIX).split("_", 1)[0]
    status, answer = _call(
        credentials.url,
        f"/auth/tokens/{token_id}",
        method="DELETE",
        token=credentials.token,
    )
    # Already gone (expired, or revoked from the Profile) is what logging out wanted.
    if status not in (204, 401, 404):
        raise LoginError(
            f"{credentials.url} did not revoke the token ({status}: {_detail(answer)})."
        )


def delete_saved() -> bool:
    try:
        credentials_path().unlink()
    except FileNotFoundError:
        return False
    return True
