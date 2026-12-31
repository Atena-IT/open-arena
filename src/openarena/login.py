# License Apache 2.0: (c) 2026 Atena-Reply

"""Signing in to an Open Arena platform from a terminal: `openarena login`, `whoami` and `logout`.

The platform hands a terminal an API key the way `gh auth login` does (device sign-in, RFC 8628): the CLI
asks the platform for a short code, the person types that code in the platform's web app, signed in, and the
CLI, polling meanwhile, is given the key once. Nothing is copied by hand. The key acts as that person in
the organisation they approved it in, with the permissions they hold there, for 30 days unless they said
otherwise; it never carries an admin role.

The API key is kept in the operating system's keyring (macOS Keychain, Windows Credential Manager, Secret
Service) when there is one; the rest of the sign-in (address, expiry, who) is `credentials.json` under the
user's config folder (`click.get_app_dir`, mode 0600). Without a keyring the key goes in that file too, with
one warning, and a file written by an older version, key and all, keeps working. `OPENARENA_API_KEY` in the
environment (with `OPENARENA_URL`, or the saved address) wins over all of it, for CI. A key past its expiry is
refused before any call, and one within a week of it is warned about. The key is sent only to the address
the person named, over https (http only to this machine), and never follows a redirect. Signing in sends
nothing about a run: this module only proves who you are, for whatever talks to the platform next.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import unicodedata
import urllib.request
import uuid
import zlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click

ENV_URL = "OPENARENA_URL"
ENV_API_KEY = "OPENARENA_API_KEY"
# The platform `login` goes to when it is told no other: the hosted one. `--url` or `OPENARENA_URL` names another.
DEFAULT_URL = "https://atena-open-arena.com"
ENV_WORKSPACE = "OPENARENA_WORKSPACE"
# The workspace a call is for, within the organisation of the API key: the platform reads it from this header, and a
# call without it is for `default`.
WORKSPACE_HEADER = "X-Arena-Workspace"
DEFAULT_WORKSPACE = "default"
# The platform's rule for a workspace's name (`NAME_RE` of its `services/workspaces/manager.py`).
WORKSPACE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
TOKEN_PREFIX = "arena_"
BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# An API key made with a checksum: `arena_<12 hex>_<43 base62><6 base62 CRC32 of what precedes>`. One made before it is
# 62 characters and has none; the platform's `auth/tokens.py` is where the format is defined.
CHECKSUM_CHARS = 6
KEY_LENGTH = 68
# Seconds a request waits for the platform.
TIMEOUT = 20
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
# The keyring's service name; the account is the platform's address, so a token is only ever read back for the
# address it was made for, whatever the file says.
KEYRING_SERVICE = "openarena"
# A token this close to its expiry is worth a warning.
EXPIRY_WARNING = timedelta(days=7)


class LoginError(Exception):
    """Something the person can act on, in one sentence."""


class Unreachable(LoginError):
    """The platform did not answer; worth waiting out while a login polls.

    `kind` says what failed: `dns`, `refused`, `timeout`, `tls`, `proxy`, `reset`, or `other`."""

    def __init__(self, message: str, kind: str = "other") -> None:
        super().__init__(message)
        self.kind = kind


def _kind(error: BaseException) -> str:
    """What kind of failure `error` (or the reason inside a `URLError`) is, for a sentence that says what to do."""
    reason = getattr(error, "reason", error)
    said = str(reason).lower()
    if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in said:
        return "timeout"
    if isinstance(reason, ssl.SSLError):
        return "tls"
    if isinstance(reason, socket.gaierror):
        return "dns"
    if isinstance(reason, ConnectionRefusedError):
        return "refused"
    if "tunnel connection failed" in said or "proxy" in said:
        return "proxy"
    if isinstance(reason, (ConnectionError, http.client.HTTPException)):
        return "reset"
    return "other"


@dataclass
class Credentials:
    url: str
    token: str
    expires_at: str | None = None
    user: str | None = None
    organisation: str | None = None
    # The workspace `openarena login --workspace` chose, for the commands that name none; None is `default`.
    workspace: str | None = None


def clean_url(url: str) -> str:
    """The web app's address as the token may be sent to it: https, or http for this machine only."""
    url = url.strip().rstrip("/")
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:  # e.g. a netloc that holds an `@` only once normalised (the fullwidth one)
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
        raise LoginError(
            f"{url!r} is not an address; write it as https://arena.example.com"
        )
    # A user name or password in front of the host is how `https://arena.example.com@evil.example` goes to evil.example.
    if "@" in unicodedata.normalize("NFKC", parts.netloc):
        raise LoginError(
            f"{plain(url)} has a user name or password in it, and the API key would go to whatever follows the `@`; write the address alone, like https://arena.example.com"
        )
    if parts.scheme == "http" and parts.hostname not in LOOPBACK:
        raise LoginError(f"{url} would send your API key in the clear; use https://")
    return url


def clean_workspace(name: str, source: str) -> str:
    """A workspace name as the platform accepts it, or a `LoginError` saying where the bad one came from."""
    name = name.strip() if isinstance(name, str) else name
    if not isinstance(name, str) or not WORKSPACE_NAME.fullmatch(name):
        raise LoginError(
            f"{plain(name)!r} (from {source}) is not a workspace name: it is letters, digits, `-` and `_`, "
            "starts with a letter or a digit and is at most 64 characters. `openarena workspaces` lists the platform's."
        )
    return name


def choose_workspace(flag: str | None, saved: str | None = None) -> tuple[str, str]:
    """`(name, where it came from)` of the workspace a command is for: `--workspace`, else `OPENARENA_WORKSPACE`,
    else the one `login --workspace` saved, else `default`. `where` is `flag`, `env`, `saved` or `default`."""
    for where, value, source in (
        ("flag", flag, "--workspace"),
        ("env", os.environ.get(ENV_WORKSPACE), ENV_WORKSPACE),
        ("saved", saved, "the saved sign-in"),
    ):
        if isinstance(value, str) and not value.strip():
            continue
        if value is not None:
            return clean_workspace(value, source), where
    return DEFAULT_WORKSPACE, "default"


def credentials_path() -> Path:
    return Path(click.get_app_dir("openarena")) / "credentials.json"


def _read_file() -> dict:
    """The saved sign-in's file as a dict, `{}` when there is none or it is not one."""
    try:
        data = json.loads(credentials_path().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _keyring_get(url: str) -> str | None:
    import keyring

    try:
        return keyring.get_password(KEYRING_SERVICE, url)
    except Exception:  # a locked or missing keyring is "no token here", whatever the backend raises
        return None


def _keyring_set(url: str, token: str) -> bool:
    """Put the token in the keyring and read it back; False when there is no keyring or it kept nothing."""
    import keyring

    try:
        keyring.set_password(KEYRING_SERVICE, url, token)
        return keyring.get_password(KEYRING_SERVICE, url) == token
    except Exception:  # the file takes over, whatever the backend raises
        return False


def _keyring_delete(url: str | None) -> None:
    import keyring

    if url:
        try:
            keyring.delete_password(KEYRING_SERVICE, url)
        except Exception:  # nothing there, or no keyring: nothing to forget
            pass


def load() -> Credentials | None:
    """The saved sign-in, or None when there is none, the file is not one, or its token is nowhere to be found.

    The token is in the file when the keyring was not available (or an older version wrote it), else in the keyring."""
    data = _read_file()
    url = data.get("url")
    token = data.pop("token", None) or (_keyring_get(url) if isinstance(url, str) else None)
    if not token:
        return None
    try:
        return Credentials(**data, token=token)
    except TypeError:
        return None


def save(credentials: Credentials) -> str:
    """Keep the sign-in where only this user reads it; says where the token went.

    The token goes in the keyring, the rest in the file; with no keyring the token goes in the file too, with one
    warning. The file is replaced whole or not at all."""
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = _read_file().get("url")
    data = asdict(credentials)
    if _keyring_set(credentials.url, credentials.token):
        del data["token"]
        where = "the system keyring"
    else:
        click.echo(
            f"No system keyring is available, so the API key is saved in {path}"
            + (" (readable by you only)." if os.name == "posix" else "."),
            err=True,
        )
        where = str(path)
    if isinstance(previous, str) and previous != credentials.url:
        _keyring_delete(previous)
    temporary = path.with_name(path.name + ".tmp")
    # 0600 before the first byte, whatever an older file's mode was.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(temporary, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump(data, file, indent=2)
    os.replace(temporary, path)
    return where


def _expiry(credentials: Credentials) -> datetime | None:
    try:
        when = datetime.fromisoformat(credentials.expires_at or "")
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


_warned_of_expiry = False


def expires_within(credentials: Credentials, span: timedelta) -> datetime | None:
    """When the saved API key expires, if that is within `span` from now (or past); else None."""
    expires = _expiry(credentials)
    return expires if expires is not None and expires - datetime.now(UTC) <= span else None


def _check_expiry(credentials: Credentials) -> None:
    """An expired token is refused, in a sentence; one that expires within a week is warned about, once."""
    global _warned_of_expiry
    expires = _expiry(credentials)
    if expires is None:
        return
    left = expires - datetime.now(UTC)
    if left <= timedelta(0):
        raise LoginError(
            f"The saved API key for {credentials.url} expired on {expires:%Y-%m-%d}. Run `openarena login` again."
        )
    if left <= EXPIRY_WARNING and not _warned_of_expiry:
        _warned_of_expiry = True
        click.echo(
            f"The saved API key for {credentials.url} expires on {expires:%Y-%m-%d}; run `openarena login` again soon.",
            err=True,
        )


def known_url() -> str | None:
    """The address of the platform this machine is signed in to (`OPENARENA_API_KEY` or a saved sign-in), as written.

    Nothing is checked and the keyring stays closed: a hint may use it, a command may not."""
    url = (os.environ.get(ENV_URL) if os.environ.get(ENV_API_KEY) else None) or _read_file().get("url")
    return url if isinstance(url, str) and url else None


def current() -> Credentials | None:
    """The sign-in in force: `OPENARENA_API_KEY` when set (with `OPENARENA_URL`, else the saved address), else the saved one.

    A saved token past its expiry is a `LoginError`; one near it is warned about."""
    token = os.environ.get(ENV_API_KEY)
    if token:
        if mistyped(token):
            raise LoginError(
                f"{ENV_API_KEY} is not an API key: its last six characters do not match the rest. Check for a typo or a cut-off paste."
            )
        url = os.environ.get(ENV_URL) or _read_file().get("url")
        if not isinstance(url, str) or not url:
            raise LoginError(
                f"{ENV_API_KEY} is set but there is no platform address: set {ENV_URL}, or run `openarena login`."
            )
        return Credentials(url=clean_url(url), token=token)
    saved = load()
    if saved:
        _check_expiry(saved)
    return saved


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the token to wherever it points: it is an answer to read, not a road to follow."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def plain(text) -> str:
    """Text the platform sent, as one printable line of at most 300 characters.

    Control, format and unassigned characters (terminal escapes, bidi overrides) are dropped and each run of
    whitespace is one space: what the platform says is shown, never obeyed by the terminal."""
    kept = "".join(
        c for c in str(text) if c.isspace() or unicodedata.category(c)[0] != "C"
    )
    kept = " ".join(kept.split())
    return kept if len(kept) <= 300 else kept[:299] + "\u2026"


def _call(
    url: str,
    path: str,
    *,
    method: str = "POST",
    body: dict | None = None,
    token: str | None = None,
):
    """`(status, answer)` of one call to `<url>/api<path>`; the platform's refusals are answers, an unreachable one is an error."""
    status, answer, _ = exchange(url, path, method=method, body=body, token=token)
    return status, answer


def exchange(
    url: str,
    path: str,
    *,
    method: str = "POST",
    body: dict | None = None,
    token: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = TIMEOUT,
    upload: bytes | None = None,
):
    """`(status, answer, headers)` of one call to `<url>/api<path>`, `headers` added to the request.

    `upload` is a zip sent in place of `body`, as the field `file` of a form.

    The platform's refusals are answers, an unreachable one is an `Unreachable`."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        **(headers or {}),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = (
        json.dumps(body if body is not None else {}).encode()
        if method in ("POST", "PATCH", "PUT")
        else None
    )
    if upload is not None:
        boundary = uuid.uuid4().hex
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        head = 'Content-Disposition: form-data; name="file"; filename="folder.zip"\r\nContent-Type: application/zip'
        data = b"".join((f"--{boundary}\r\n{head}\r\n\r\n".encode(), upload, f"\r\n--{boundary}--\r\n".encode()))
    request = urllib.request.Request(
        f"{clean_url(url)}/api{path}", data=data, headers=headers, method=method
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            raw, status, got = response.read(), response.status, response.headers
    except urllib.error.HTTPError as error:
        raw, status, got = error.read(), error.code, error.headers
        if 300 <= status < 400:
            raise LoginError(
                f"{url} redirected to {plain(error.headers.get('Location'))}; use that address instead."
            ) from None
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as error:
        raise Unreachable(
            f"Could not reach {url}: {getattr(error, 'reason', error)}",
            _kind(error),
        ) from None
    try:
        return status, json.loads(raw) if raw else None, got
    except ValueError:
        return status, None, got


def _detail(answer, status: int) -> str:
    detail = answer.get("detail") if isinstance(answer, dict) else None
    return plain(detail) if isinstance(detail, str) else f"HTTP {status}"


SCOPES = ("read", "run", "manage", "full")
DEFAULT_SCOPE = "full"  # the usual default of a SaaS tool; the person approving may narrow it


def start(url: str, name: str, scope: str | None = None) -> dict:
    """Ask the platform for a sign-in: `device_code`, `user_code`, `expires_in` and `interval`.

    `scope` is only a hint of what the API key should be limited to: the person decides in the browser, and a
    platform before scopes ignores it."""
    body = {"name": name} if scope is None else {"name": name, "scope": scope}
    status, answer = _call(url, "/auth/device/code", body=body)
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


def presets(credentials: Credentials) -> dict[str, list[str] | None]:
    """The scopes the platform names (`read`, `run`...) with their permissions; empty when it will not say."""
    try:
        status, answer = _call(credentials.url, "/auth/scopes", method="GET", token=credentials.token)
    except LoginError:
        return {}
    found = answer.get("presets") if status == 200 and isinstance(answer, dict) else None
    return found if isinstance(found, dict) else {}


def scope_name(scopes: list[str] | None, named: dict[str, list[str] | None]) -> str:
    """What an API key is limited to, in words: `full` (no limit), the preset in `named` that holds exactly these
    permissions, else their number. Only a name this CLI knows is printed: what the platform sends is not trusted
    to be free of terminal escapes."""
    if scopes is None:
        return "full"
    for name, keys in named.items():
        if name in SCOPES and keys is not None and set(keys) == set(scopes):
            return name
    return f"{len(scopes)} permissions"


def who(credentials: Credentials) -> dict:
    """The platform's account of the token's owner (`/auth/me`), or a `LoginError` saying to sign in again."""
    status, answer = _call(
        credentials.url, "/auth/me", method="GET", token=credentials.token
    )
    if status == 401:
        raise LoginError(
            f"{credentials.url} no longer accepts this API key ({_detail(answer, status)}). Run `openarena login`."
        )
    if status != 200 or not isinstance(answer, dict) or "tenant" not in answer:
        raise LoginError(
            f"{credentials.url} answered {status}: {_detail(answer, status)}"
        )
    return answer


def _checksum(payload: str) -> str:
    number, digits = zlib.crc32(payload.encode()), []
    for _ in range(CHECKSUM_CHARS):
        number, digit = divmod(number, 62)
        digits.append(BASE62[digit])
    return "".join(reversed(digits))


def mistyped(token: str) -> bool:
    """Whether `token` has the length of a key with a checksum and the checksum does not match: a typo or a cut-off
    paste, said here instead of by the platform. Any other length is not judged: a key made before the checksum has
    none, and the platform refuses the rest."""
    if len(token) != KEY_LENGTH:
        return False
    return _checksum(token[:-CHECKSUM_CHARS]) != token[-CHECKSUM_CHARS:]


def token_id(credentials: Credentials) -> str:
    """The non-secret part of the token, which names it in the platform's list."""
    return credentials.token.removeprefix(TOKEN_PREFIX).split("_", 1)[0]


def revoke(credentials: Credentials) -> None:
    """Revoke the token on the platform, so a copy of the file is worth nothing; a `LoginError` when it did not go through."""
    if not credentials.token.startswith(TOKEN_PREFIX):
        raise LoginError(
            "This is not an API key (arena_...), so there is nothing to revoke."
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
            f"{credentials.url} did not revoke the API key {token_id(credentials)} ({_detail(answer, status)})."
        )


def list_keys(credentials: Credentials) -> list[dict]:
    """The API keys the platform holds for whoever `credentials` belongs to (`/auth/tokens`), never their secrets."""
    status, answer = _call(credentials.url, "/auth/tokens", method="GET", token=credentials.token)
    if status == 401:
        raise LoginError(
            f"{credentials.url} no longer accepts this API key ({_detail(answer, status)}). Run `openarena login`."
        )
    if status != 200 or not isinstance(answer, list):
        raise LoginError(f"{credentials.url} answered {status}: {_detail(answer, status)}")
    return answer


def revoke_key(credentials: Credentials, key_id: str) -> None:
    """Revoke one of the caller's API keys by its id; a `LoginError` with the platform's sentence when it would not."""
    status, answer = _call(
        credentials.url,
        f"/auth/tokens/{urllib.parse.quote(key_id, safe='')}",
        method="DELETE",
        token=credentials.token,
    )
    if status != 204:
        raise LoginError(_detail(answer, status))


def delete_saved() -> None:
    """Forget the sign-in here: the token in the keyring and the file."""
    _keyring_delete(_read_file().get("url"))
    credentials_path().unlink(missing_ok=True)
