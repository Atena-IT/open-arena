# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena login`, `whoami` and `logout` against a stand-in platform (a local HTTP server), nothing else on the network."""

import json
import os
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import keyring
import pytest
from click.testing import CliRunner
from keyring.backend import KeyringBackend
from keyring.backends.fail import Keyring as NoKeyring
from keyring.errors import PasswordDeleteError

from openarena import login
from openarena.cli.main import cli

SECRET = "arena_abc123def456_notarealsecret"


class MemoryKeyring(KeyringBackend):
    """The OS keyring, in memory: no test touches the real one."""

    priority = 1

    def __init__(self):
        self.items: dict[tuple[str, str], str] = {}
        self.reads = 0

    def get_password(self, service, username):
        self.reads += 1
        return self.items.get((service, username))

    def set_password(self, service, username, password):
        self.items[(service, username)] = password

    def delete_password(self, service, username):
        if (service, username) not in self.items:
            raise PasswordDeleteError("not there")
        del self.items[(service, username)]


class ForgetfulKeyring(MemoryKeyring):
    """A backend that accepts a password and keeps nothing (keyring's own null backend does)."""

    def set_password(self, service, username, password):
        pass


class Platform(BaseHTTPRequestHandler):
    """The device sign-in's two calls, `/auth/me` and the revoke, as the platform answers them."""

    # What each poll answers, in order; the last one repeats.
    polls: list[tuple[int, dict]] = []
    answered = 0
    revoke_status = 204  # by id, which a platform without `/self` answers
    self_status = 204  # `/auth/tokens/self`
    other_origin = ""
    # What `/auth/me` adds to its answer (`{"scopes": ...}`), and the status of `/auth/scopes`.
    me_extra: dict = {}
    scopes_status = 200
    seen: list[tuple[str, str, str | None, dict]] = []

    def log_message(self, *args):
        pass

    def _send(self, status, body=None, headers=None):
        raw = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(raw)

    def _record(self, method):
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size) or b"{}") if size else {}
        type(self).seen.append(
            (method, self.path, self.headers.get("Authorization"), body)
        )
        return body

    def do_POST(self):
        self._record("POST")
        if self.path == "/api/auth/device/code":
            return self._send(
                200,
                {
                    "device_code": "dev",
                    "user_code": "BCDF-GHJK",
                    "expires_in": 600,
                    "interval": 5,
                },
            )
        if self.path == "/api/auth/device/token":
            index = min(type(self).answered, len(self.polls) - 1)
            type(self).answered += 1
            return self._send(*self.polls[index])
        self._send(404, {"detail": "Not Found"})

    def do_GET(self):
        self._record("GET")
        if (
            self.path == "/api/auth/me"
            and self.headers.get("Authorization") == f"Bearer {SECRET}"
        ):
            return self._send(
                200,
                {
                    "name": "Ada",
                    "email": "ada@x.it",
                    "actor": {"id": "user_ada", "label": "Ada"},
                    "tenant": {"slug": "org-one"},
                    **self.me_extra,
                },
            )
        if self.path == "/api/auth/scopes" and self.headers.get("Authorization") == f"Bearer {SECRET}":
            if self.scopes_status != 200:
                return self._send(self.scopes_status, {"detail": "Not Found"})
            return self._send(200, {"enabled": True, "presets": PRESETS})
        if self.path == "/api/auth/tokens" and self.headers.get(
            "Authorization"
        ) == f"Bearer {SECRET}":
            return self._send(200, KEYS)
        if self.path == "/api/auth/me" and self.other_origin:
            return self._send(
                302, None, {"Location": f"{self.other_origin}/api/auth/me"}
            )
        self._send(401, {"detail": "This access token is unknown, revoked or expired."})

    def do_DELETE(self):
        self._record("DELETE")
        status = self.self_status if self.path.endswith("/self") else self.revoke_status
        self._send(status, None if status == 204 else {"detail": "refused"})


PRESETS = {
    "read": ["evaluations.view"],
    "run": ["evaluations.view", "evaluations.run"],
    "full": None,
}
KEYS = [
    {
        "id": "abc123def456",
        "name": "openarena on lap",
        "created_at": "2026-12-01T09:00:00Z",
        "expires_at": "2027-03-01T09:00:00Z",
        "last_used_at": "2026-12-15T08:00:00Z",
        "scopes": None,
    },
    {
        "id": "0123456789ab",
        "name": "ci",
        "created_at": "2026-11-20T09:00:00Z",
        "expires_at": "2027-02-18T09:00:00Z",
        "last_used_at": None,
        "scopes": ["evaluations.view", "evaluations.run"],
    },
]
PENDING = (400, {"error": "authorization_pending", "detail": "waiting"})
APPROVED = (
    200,
    {
        "secret": SECRET,
        "expires_at": "2027-03-11T10:00:00Z",
        "email": "ada@x.it",
        "tenant": {"slug": "org-one"},
    },
)


def serve():
    server = HTTPServer(("127.0.0.1", 0), Platform)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def vault(monkeypatch):
    backend = MemoryKeyring()
    monkeypatch.setattr(keyring.core, "_keyring_backend", backend)
    monkeypatch.setattr(login, "_warned_of_expiry", False)
    return backend


@pytest.fixture
def platform(tmp_path, monkeypatch, vault):
    (
        Platform.polls,
        Platform.answered,
        Platform.revoke_status,
        Platform.self_status,
        Platform.other_origin,
        Platform.seen,
    ) = [PENDING, PENDING, APPROVED], 0, 204, 204, "", []
    Platform.me_extra, Platform.scopes_status = {}, 200
    server = serve()
    monkeypatch.setattr(
        login, "credentials_path", lambda: tmp_path / "cfg" / "credentials.json"
    )
    slept = []
    monkeypatch.setattr(login.time, "sleep", slept.append)
    monkeypatch.setattr("openarena.cli.main.webbrowser.open", lambda _: True)
    for variable in (login.ENV_URL, login.ENV_API_KEY):
        monkeypatch.delenv(variable, raising=False)
    # A stand-in on this machine is reached directly, whatever proxy the environment names.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield f"http://127.0.0.1:{server.server_port}", slept
    server.shutdown()
    server.server_close()


def run(*args):
    return CliRunner().invoke(cli, list(args))


def test_login_waits_for_the_approval_names_the_token_and_keeps_it_private(platform):
    url, _ = platform
    result = run("login", "--url", url, "--name", "my laptop", "--no-browser")
    assert result.exit_code == 0, result.output
    assert (
        f"{url}/device?code=BCDF-GHJK" in result.output and "BCDF-GHJK" in result.output
    )
    assert SECRET not in result.output
    # The code alone on its line first, then the sentence; the link is printed because no browser was opened.
    lines = [line.strip() for line in result.output.splitlines()]
    at = lines.index("BCDF-GHJK")
    assert lines[at - 1] == "" and lines[at + 1] == ""
    assert lines.index(f"Open {url}/device?code=BCDF-GHJK") > at
    assert lines.index("Check that your browser shows the same code, then approve.") > at
    # The code call carries the name and no credentials; two pending answers come before the token.
    assert Platform.seen[0] == (
        "POST",
        "/api/auth/device/code",
        None,
        {"name": "my laptop", "scope": "full"},
    )
    assert sum(path == "/api/auth/device/token" for _, path, _, _ in Platform.seen) == 3
    saved = login.load()
    assert (saved.url, saved.token, saved.user, saved.organisation) == (
        url,
        SECRET,
        "ada@x.it",
        "org-one",
    )
    if os.name == "posix":
        assert login.credentials_path().stat().st_mode & 0o777 == 0o600


def test_login_with_a_browser_opens_it_after_the_code_is_shown(platform, monkeypatch):
    url, _ = platform
    shown = []
    monkeypatch.setattr(
        "openarena.cli.main.webbrowser.open", lambda link: shown.append(link) or True
    )
    result = run("login", "--url", url)
    assert result.exit_code == 0, result.output
    assert shown == [f"{url}/device?code=BCDF-GHJK"]
    assert "Check that your browser shows the same code, then approve." in result.output
    assert "Open http" not in result.output  # the browser opened: no link to type


def test_a_browser_that_cannot_open_gets_the_link_printed(platform, monkeypatch):
    url, _ = platform
    monkeypatch.setattr("openarena.cli.main.webbrowser.open", lambda _: False)
    result = run("login", "--url", url)
    assert f"Open {url}/device?code=BCDF-GHJK" in " ".join(result.output.split())


def test_the_sentence_is_printed_before_the_browser_opens(platform, monkeypatch):
    from openarena.cli import main

    url, _ = platform
    seen = []

    def opened(link):
        seen.append("Check that your browser shows the same code" in "".join(printed))
        return True

    printed = []
    real = main.console.print
    monkeypatch.setattr(main.console, "print", lambda *a, **k: (printed.append(str(a[0]) if a else ""), real(*a, **k))[1])
    monkeypatch.setattr("openarena.cli.main.webbrowser.open", opened)
    assert run("login", "--url", url).exit_code == 0
    assert seen == [True]


@pytest.mark.parametrize(
    ("args", "env", "expected"),
    [
        ([], None, login.DEFAULT_URL),
        ([], "https://env.example.com", "https://env.example.com"),
        (["--url", "https://flag.example.com"], "https://env.example.com", "https://flag.example.com"),
    ],
)
def test_login_goes_to_the_hosted_platform_unless_told_another(monkeypatch, args, env, expected):
    # The last sign-in was to staging: it is not what `login` reuses, and nothing is asked.
    last = login.Credentials(url="https://staging.atena-openarena.com", token="not-a-real-token")
    monkeypatch.setattr(login, "load", lambda: last)
    if env:
        monkeypatch.setenv(login.ENV_URL, env)
    asked = []

    def stop(url, *_):
        asked.append(url)
        raise login.LoginError("stop here")

    monkeypatch.setattr(login, "start", stop)
    result = CliRunner().invoke(cli, ["login", *args], input="")
    assert asked == [expected] and "stop here" in result.output
    assert "address" not in result.output  # no prompt for one


def test_a_login_over_a_looser_file_ends_up_private(platform):
    url, _ = platform
    path = login.credentials_path()
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    path.chmod(0o644)
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_polling_slows_down_when_told_to_and_waits_out_a_platform_that_blinks(platform):
    url, slept = platform
    Platform.polls = [
        (400, {"error": "slow_down"}),
        (502, {"detail": "bad gateway"}),
        PENDING,
        APPROVED,
    ]
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    assert slept == [5, 10, 10, 10]


def test_a_denied_or_expired_code_ends_the_login(platform):
    url, _ = platform
    for error in ("access_denied", "expired_token"):
        Platform.polls, Platform.answered = (
            [(400, {"error": error, "detail": f"{error} sentence"})],
            0,
        )
        result = run("login", "--url", url, "--no-browser")
        assert (
            result.exit_code == 1
            and f"{error} sentence" in result.output
            and login.load() is None
        )


def test_whoami_names_the_member_and_the_organisation(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET, "2099-03-11T10:00:00Z"))
    result = run("whoami")
    assert result.exit_code == 0, result.output
    assert (
        "Ada" in result.output
        and "org-one" in result.output
        and "2099-03-11" in result.output
    )
    assert Platform.seen[-1][2] == f"Bearer {SECRET}"


def test_a_refused_token_says_the_platform_no_longer_accepts_it(platform):
    url, _ = platform
    login.save(login.Credentials(url, "arena_000000000000_wrong"))
    result = run("whoami")
    assert (
        result.exit_code == 1
        and "no longer accepts" in result.output
        and "openarena login" in result.output
    )


def test_whoami_without_a_sign_in_says_how(platform):
    result = run("whoami")
    assert result.exit_code == 1 and "not signed in" in result.output


def test_the_environment_wins_over_the_saved_sign_in(platform, monkeypatch):
    url, _ = platform
    login.save(login.Credentials("http://127.0.0.1:1", "arena_old"))
    monkeypatch.setenv(login.ENV_URL, url + "/")
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    assert (login.current().url, login.current().token) == (url, SECRET)
    assert run("whoami").exit_code == 0


def test_the_token_never_follows_a_redirect_to_another_host(platform):
    url, _ = platform
    elsewhere = serve()
    try:
        Platform.other_origin = f"http://127.0.0.1:{elsewhere.server_port}"
        login.save(login.Credentials(url, "arena_000000000000_other"))
        result = run("whoami")
        assert result.exit_code == 1 and "redirected" in result.output
        assert [
            call
            for call in Platform.seen
            if call[2] == "Bearer arena_000000000000_other"
        ] == Platform.seen[-1:]
    finally:
        elsewhere.shutdown()
        elsewhere.server_close()


@pytest.mark.parametrize(
    ("address", "complaint"),
    [
        ("arena.example.com", "not an address"),
        ("http://arena.example.com", "in the clear"),
        ("ftp://arena.example.com", "not an address"),
    ],
)
def test_an_address_that_is_not_https_is_refused_before_anything_is_sent(
    platform, address, complaint
):
    result = run("login", "--url", address, "--no-browser")
    assert result.exit_code == 1 and complaint in result.output and Platform.seen == []


def test_logout_revokes_the_token_by_its_id_and_forgets_it(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    result = run("logout")
    assert result.exit_code == 0 and "Signed out" in result.output
    assert Platform.seen == [
        ("DELETE", "/api/auth/tokens/self", f"Bearer {SECRET}", {})
    ]
    assert login.load() is None
    assert "Not signed in" in run("logout").output


def test_logout_that_could_not_revoke_keeps_the_sign_in_and_fails(platform):
    url, _ = platform
    Platform.revoke_status = Platform.self_status = 403
    login.save(login.Credentials(url, SECRET))
    result = run("logout")
    assert (
        result.exit_code == 1
        and "abc123def456" in result.output
        and login.load() is not None
    )


def test_signing_in_again_revokes_the_token_it_replaces(platform):
    url, _ = platform
    login.save(login.Credentials(url, "arena_111111111111_old"))
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    assert (
        "DELETE",
        "/api/auth/tokens/self",
        "Bearer arena_111111111111_old",
        {},
    ) in Platform.seen
    assert login.load().token == SECRET


def test_a_platform_that_is_not_there_is_an_error_not_a_traceback(platform):
    result = run("login", "--url", "http://127.0.0.1:1", "--no-browser")
    assert result.exit_code == 1 and "Could not reach" in result.output


def test_logout_falls_back_to_the_token_id_on_a_platform_without_self(platform):
    url, _ = platform
    Platform.self_status = 404
    login.save(login.Credentials(url, SECRET))
    assert run("logout").exit_code == 0
    assert [(m, path) for m, path, _, _ in Platform.seen] == [
        ("DELETE", "/api/auth/tokens/self"),
        ("DELETE", "/api/auth/tokens/abc123def456"),
    ]
    assert login.load() is None


def test_logout_force_forgets_the_sign_in_the_platform_would_not_revoke(platform):
    url, _ = platform
    Platform.revoke_status = Platform.self_status = 403
    login.save(login.Credentials(url, SECRET))
    result = run("logout", "--force")
    assert result.exit_code == 0 and "Forgotten here anyway" in result.output and "Profile" in result.output
    assert login.load() is None


def test_logout_of_a_token_already_gone_asks_once_and_forgets_it(platform):
    url, _ = platform
    Platform.self_status = 401  # expired, or revoked from the Profile
    login.save(login.Credentials(url, SECRET))
    result = run("logout")
    assert result.exit_code == 0
    assert [(m, path) for m, path, _, _ in Platform.seen] == [
        ("DELETE", "/api/auth/tokens/self")
    ]
    assert login.load() is None


# The token's place: the keyring first, the file when there is none, an older file as it was.


def stored():
    return json.loads(login.credentials_path().read_text())


def test_the_token_goes_in_the_keyring_and_the_file_keeps_the_rest(platform, vault):
    url, _ = platform
    result = run("login", "--url", url, "--no-browser")
    assert result.exit_code == 0, result.output
    assert "system keyring" in result.output and SECRET not in result.output
    assert vault.items == {("openarena", url): SECRET}
    assert "token" not in stored() and stored()["url"] == url
    assert SECRET not in login.credentials_path().read_text()
    assert login.load().token == SECRET
    assert run("whoami").exit_code == 0


@pytest.mark.parametrize("backend", [NoKeyring, ForgetfulKeyring])
def test_without_a_keyring_the_token_is_in_the_file_with_one_warning(
    platform, monkeypatch, backend
):
    url, _ = platform
    monkeypatch.setattr(keyring.core, "_keyring_backend", backend())
    result = run("login", "--url", url, "--no-browser")
    assert result.exit_code == 0, result.output
    assert result.output.count("No system keyring") == 1
    assert SECRET not in result.output and stored()["token"] == SECRET
    assert login.load().token == SECRET and run("whoami").exit_code == 0
    if os.name == "posix":
        assert login.credentials_path().stat().st_mode & 0o777 == 0o600


def test_a_file_from_an_older_version_keeps_working_and_loses_its_token_on_the_next_login(
    platform, vault
):
    url, _ = platform
    path = login.credentials_path()
    path.parent.mkdir(parents=True)
    old = "arena_111111111111_old"
    path.write_text(json.dumps({"url": url, "token": old, "organisation": "org-one"}))
    assert login.load().token == old and vault.items == {}
    assert login.current().token == old
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    assert "token" not in stored() and vault.items == {("openarena", url): SECRET}


def test_the_token_is_read_back_only_for_the_address_it_was_made_for(platform, vault):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    data = stored() | {"url": "https://elsewhere.example.com"}
    login.credentials_path().write_text(json.dumps(data))
    assert login.load() is None


def test_a_login_to_another_platform_forgets_the_token_kept_for_the_old_one(
    platform, vault
):
    url, _ = platform
    login.save(login.Credentials("https://old.example.com", "arena_222222222222_old"))
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    assert vault.items == {("openarena", url): SECRET}


def test_logout_removes_the_token_from_the_keyring_and_the_file(platform, vault):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    assert vault.items and login.credentials_path().exists()
    result = run("logout")
    assert result.exit_code == 0 and "Signed out" in result.output
    assert Platform.seen == [("DELETE", "/api/auth/tokens/self", f"Bearer {SECRET}", {})]
    assert vault.items == {} and not login.credentials_path().exists()


def test_logout_force_removes_it_too_when_the_platform_would_not_revoke(platform, vault):
    url, _ = platform
    Platform.revoke_status = Platform.self_status = 403
    login.save(login.Credentials(url, SECRET))
    assert run("logout").exit_code == 1 and vault.items
    assert run("logout", "--force").exit_code == 0
    assert vault.items == {} and not login.credentials_path().exists()


def test_the_environment_token_wins_without_the_keyring_being_asked(platform, vault, monkeypatch):
    url, _ = platform
    login.save(login.Credentials("http://127.0.0.1:1", "arena_333333333333_saved"))
    reads = vault.reads
    monkeypatch.setenv(login.ENV_URL, url)
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    assert login.current().token == SECRET and vault.reads == reads


def test_the_environment_token_alone_goes_to_the_saved_address(platform, monkeypatch):
    url, _ = platform
    login.save(login.Credentials(url, "arena_333333333333_saved"))
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    assert (login.current().url, login.current().token) == (url, SECRET)
    assert run("whoami").exit_code == 0 and Platform.seen[-1][2] == f"Bearer {SECRET}"


def test_the_environment_token_with_no_address_says_so_and_never_falls_back_to_the_saved_one(
    platform, monkeypatch
):
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    result = run("whoami")
    assert result.exit_code == 1 and login.ENV_URL in result.output and Platform.seen == []


def in_days(days):
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


def test_an_expired_token_says_to_log_in_again_and_asks_the_platform_nothing(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET, "2020-01-01T00:00:00Z"))
    result = run("whoami")
    assert result.exit_code == 1 and Platform.seen == []
    assert "expired on 2020-01-01" in result.output and "openarena login" in result.output
    assert SECRET not in result.output


def test_a_token_that_expires_within_a_week_is_warned_about_once(platform, capsys, monkeypatch):
    url, _ = platform
    login.save(login.Credentials(url, SECRET, in_days(3)))
    result = run("whoami")
    assert result.exit_code == 0 and result.output.count("run `openarena login` again soon") == 1
    monkeypatch.setattr(login, "_warned_of_expiry", False)
    capsys.readouterr()
    assert login.current() and login.current()
    assert capsys.readouterr().err.count("again soon") == 1


def test_a_token_with_time_left_or_no_expiry_is_not_warned_about(platform):
    url, _ = platform
    for expires in (in_days(30), None, "not a date"):
        login.save(login.Credentials(url, SECRET, expires))
        result = run("whoami")
        assert result.exit_code == 0 and "login again" not in result.output


def test_login_keeps_a_workspace_and_signing_in_again_keeps_it(platform):
    url, _ = platform
    assert run("login", "--url", url, "--no-browser", "--workspace", "research").exit_code == 0
    assert login.load().workspace == "research"
    Platform.polls, Platform.answered = [APPROVED], 0
    assert run("login", "--url", url, "--no-browser").exit_code == 0
    assert login.load().workspace == "research"
    Platform.polls, Platform.answered = [APPROVED], 0
    assert run("login", "--url", url, "--no-browser", "--workspace", "default").exit_code == 0
    assert login.load().workspace is None


def test_login_refuses_a_workspace_name_before_asking_the_platform(platform):
    url, _ = platform
    result = run("login", "--url", url, "--no-browser", "--workspace", "no good")
    assert result.exit_code == 1 and "is not a workspace name" in result.output
    assert not Platform.seen and login.load() is None


def test_whoami_says_which_workspace_commands_use_and_why(platform, monkeypatch):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    assert "Commands use workspace default (none chosen)" in " ".join(run("whoami").output.split())
    login.save(login.Credentials(url, SECRET, workspace="research"))
    assert "workspace research (kept by `openarena login --workspace`)" in " ".join(run("whoami").output.split())
    monkeypatch.setenv(login.ENV_WORKSPACE, "ci")
    assert "workspace ci (from OPENARENA_WORKSPACE)" in " ".join(run("whoami").output.split())
    monkeypatch.setenv(login.ENV_WORKSPACE, "no good")
    bad = run("whoami")
    assert bad.exit_code == 1 and "is not a workspace name" in bad.output
