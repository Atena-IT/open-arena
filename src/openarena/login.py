# License Apache 2.0: (c) 2026 Atena-Reply

"""Signing in to an Open Arena platform from a terminal: `openarena login`, `whoami` and `logout`.

The platform hands a terminal an access token the way `gh auth login` does (device sign-in, RFC 8628): the CLI
asks the platform for a short code, the person types that code in the platform's web app, signed in, and the
CLI, polling meanwhile, is given the token once. Nothing is copied by hand. The token acts as that person in
the organisation they approved it in, with the permissions they hold there, for 90 days unless they said
otherwise; it never carries an admin role.

The token is kept in `credentials.json` under the user's config folder (`click.get_app_dir`, mode 0600).
`ARENA_URL` and `ARENA_TOKEN` in the environment win over it, for CI. The token is sent only to the address
the person named, over https (http only to this machine), and never follows a redirect. Signing in sends
nothing about a run: this module only proves who you are, for whatever talks to the platform next.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import click

ENV_URL = "ARENA_URL"
ENV_TOKEN = "ARENA_TOKEN"
TOKEN_PREFIX = "arena_"
# Seconds a request waits for the platform.
TIMEOUT = 20
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class LoginError(Exception):
    """Something the person can act on, in one sentence."""


class Unreachable(LoginError):
    """The platform did not answer; worth waiting out while a login polls."""


@dataclass
class Credentials:
    url: str
    token: str
    expires_at: str | None = None
    user: str | None = None
    organisation: str | None = None


def clean_url(url: str) -> str:
    """The web app's address as the token may be sent to it: https, or http for this machine only."""
    url = url.strip().rstrip("/")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise LoginError(
            f"{url!r} is not an address; write it as https://arena.example.com"
        )
    if parts.scheme == "http" and parts.hostname not in LOOPBACK:
        raise LoginError(f"{url} would send your token in the clear; use https://")
    return url


def credentials_path() -> Path:
    return Path(click.get_app_dir("openarena")) / "credentials.json"


def load() -> Credentials | None:
    """The saved sign-in, or None when there is none or the file is not one."""
    try:
        return Credentials(**json.loads(credentials_path().read_text()))
    except (OSError, ValueError, TypeError):
        return None


def save(credentials: Credentials) -> Path:
    """Write the sign-in where only this user reads it, replacing the old file whole or not at all."""
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # 0600 before the first byte, whatever an older file's mode was.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(temporary, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump(asdict(credentials), file, indent=2)
    os.replace(temporary, path)
    return path


def current() -> Credentials | None:
    """The sign-in in force: `ARENA_URL` and `ARENA_TOKEN` when both are set, else the saved one."""
    url, token = os.environ.get(ENV_URL), os.environ.get(ENV_TOKEN)
    if url and token:
        return Credentials(url=clean_url(url), token=token)
    return load()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the token to wherever it points: it is an answer to read, not a road to follow."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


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
        f"{clean_url(url)}/api{path}", data=data, headers=headers, method=method
    )
    try:
        with _OPENER.open(request, timeout=TIMEOUT) as response:
            raw, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        raw, status = error.read(), error.code
        if 300 <= status < 400:
            raise LoginError(
                f"{url} redirected to {error.headers.get('Location')}; use that address instead."
            ) from None
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as error:
        raise Unreachable(
            f"Could not reach {url}: {getattr(error, 'reason', error)}"
        ) from None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def _detail(answer, status: int) -> str:
    detail = answer.get("detail") if isinstance(answer, dict) else None
    return detail if isinstance(detail, str) else f"HTTP {status}"


def start(url: str, name: str) -> dict:
    """Ask the platform for a sign-in: `device_code`, `user_code`, `expires_in` and `interval`."""
    status, answer = _call(url, "/auth/device/code", body={"name": name})
    if status != 200 or not isinstance(answer, dict) or "user_code" not in answer:
        hint = " Is this the address of the web app?" if status == 404 else ""
        raise LoginError(
            f"{url} would not start a sign-in ({_detail(answer, status)}).{hint}"
        )
    return answer


def wait(url: str, started: dict) -> dict:
    """Poll until the person approves; the token as the platform made it (`secret`, `expires_at`, `tenant`...).

    RFC 8628's answers: 200 the token; 400 `authorization_pending` keep waiting, `slow_down` wait longer, anything
    else (`access_denied`, `expired_token`) stop. A platform that is briefly down (5xx, unreachable) is waited out."""
    interval = max(1, int(started["interval"]))
    deadline = time.monotonic() + started["expires_in"]
    while time.monotonic() < deadline:
        time.sleep(interval)
        try:
            status, answer = _call(
                url, "/auth/device/token", body={"device_code": started["device_code"]}
            )
        except Unreachable:
            continue
        if status == 200:
            return answer
        error = answer.get("error") if isinstance(answer, dict) else None
        if status >= 500 or error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += 5
            continue
        raise LoginError(_detail(answer, status))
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
            f"{credentials.url} no longer accepts this token ({_detail(answer, status)}). Run `openarena login`."
        )
    if status != 200 or not isinstance(answer, dict) or "tenant" not in answer:
        raise LoginError(
            f"{credentials.url} answered {status}: {_detail(answer, status)}"
        )
    return answer


def token_id(credentials: Credentials) -> str:
    """The non-secret part of the token, which names it in the platform's list."""
    return credentials.token.removeprefix(TOKEN_PREFIX).split("_", 1)[0]


def revoke(credentials: Credentials) -> None:
    """Revoke the token on the platform, so a copy of the file is worth nothing; a `LoginError` when it did not go through."""
    if not credentials.token.startswith(TOKEN_PREFIX):
        raise LoginError(
            "This is not an access token (arena_...), so there is nothing to revoke."
        )
    # A token ends its own sign-in through `/self`, which needs no permission: a device token has no role, so
    # an admin's holds `tokens.make` only if the matrix gave it. A platform without `/self` answers it as a token id.
    status, answer = _call(
        credentials.url, "/auth/tokens/self", method="DELETE", token=credentials.token
    )
    if status in (204, 401):
        return
    status, answer = _call(
        credentials.url,
        f"/auth/tokens/{token_id(credentials)}",
        method="DELETE",
        token=credentials.token,
    )
    # Already gone (expired, or revoked from the Profile) is what revoking wanted.
    if status not in (204, 401, 404):
        raise LoginError(
            f"{credentials.url} did not revoke the token {token_id(credentials)} ({_detail(answer, status)})."
        )


def delete_saved() -> None:
    credentials_path().unlink(missing_ok=True)
