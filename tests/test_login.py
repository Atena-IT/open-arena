# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena login`, `whoami` and `logout` against a stand-in platform (a local HTTP server), nothing else on the network."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from click.testing import CliRunner

from openarena import login
from openarena.cli.main import cli

SECRET = "arena_abc123def456_notarealsecret"


class Platform(BaseHTTPRequestHandler):
    """The device sign-in's two calls, `/auth/me` and the revoke, as the platform answers them."""

    # What each poll answers, in order; the last one repeats.
    polls: list[tuple[int, dict]] = []
    answered = 0
    revoke_status = 204  # by id, which a platform without `/self` answers
    self_status = 204  # `/auth/tokens/self`
    other_origin = ""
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
                },
            )
        if self.path == "/api/auth/me" and self.other_origin:
            return self._send(
                302, None, {"Location": f"{self.other_origin}/api/auth/me"}
            )
        self._send(401, {"detail": "This access token is unknown, revoked or expired."})

    def do_DELETE(self):
        self._record("DELETE")
        status = self.self_status if self.path.endswith("/self") else self.revoke_status
        self._send(status, None if status == 204 else {"detail": "refused"})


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
def platform(tmp_path, monkeypatch):
    (
        Platform.polls,
        Platform.answered,
        Platform.revoke_status,
        Platform.self_status,
        Platform.other_origin,
        Platform.seen,
    ) = [PENDING, PENDING, APPROVED], 0, 204, 204, "", []
    server = serve()
    monkeypatch.setattr(
        login, "credentials_path", lambda: tmp_path / "cfg" / "credentials.json"
    )
    slept = []
    monkeypatch.setattr(login.time, "sleep", slept.append)
    monkeypatch.setattr("openarena.cli.main.webbrowser.open", lambda _: True)
    for variable in (login.ENV_URL, login.ENV_TOKEN):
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
    # The code call carries the name and no credentials; two pending answers come before the token.
    assert Platform.seen[0] == (
        "POST",
        "/api/auth/device/code",
        None,
        {"name": "my laptop"},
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
    login.save(login.Credentials(url, SECRET, "2027-03-11T10:00:00Z"))
    result = run("whoami")
    assert result.exit_code == 0, result.output
    assert (
        "Ada" in result.output
        and "org-one" in result.output
        and "2027-03-11" in result.output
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
    monkeypatch.setenv(login.ENV_TOKEN, SECRET)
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
