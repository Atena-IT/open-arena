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
    """The device sign-in's three calls, `/auth/me` and the revoke, as the platform answers them."""

    approved_after = 2  # polls that answer 428 before the person approves
    polls = 0
    revoked: list[str] = []
    seen: list[tuple[str, str, str | None]] = []

    def log_message(self, *args):
        pass

    def _send(self, status, body=None):
        raw = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        size = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(size) or b"{}")

    def do_POST(self):
        body = self._body()
        type(self).seen.append(("POST", self.path, self.headers.get("Authorization")))
        if self.path == "/api/auth/device/code":
            return self._send(
                201,
                {
                    "device_code": "dev",
                    "user_code": "BCDF-GHJK",
                    "expires_in": 600,
                    "interval": 5,
                    "echo": body,
                },
            )
        if self.path == "/api/auth/device/token":
            type(self).polls += 1
            if self.polls <= self.approved_after:
                return self._send(428, {"detail": "authorization_pending"})
            return self._send(
                200,
                {
                    "secret": SECRET,
                    "expires_at": "2027-03-11T10:00:00Z",
                    "email": "ada@x.it",
                    "tenant": {"slug": "org-one"},
                },
            )
        self._send(404, {"detail": "Not Found"})

    def do_GET(self):
        type(self).seen.append(("GET", self.path, self.headers.get("Authorization")))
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
        self._send(401, {"detail": "This access token is unknown, revoked or expired."})

    def do_DELETE(self):
        type(self).seen.append(("DELETE", self.path, self.headers.get("Authorization")))
        type(self).revoked.append(self.path)
        self._send(204)


@pytest.fixture
def platform(tmp_path, monkeypatch):
    Platform.polls, Platform.approved_after, Platform.revoked, Platform.seen = (
        0,
        2,
        [],
        [],
    )
    server = HTTPServer(("127.0.0.1", 0), Platform)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        login, "credentials_path", lambda: tmp_path / "cfg" / "credentials.json"
    )
    monkeypatch.setattr(login.time, "sleep", lambda _: None)
    monkeypatch.setattr("openarena.cli.main.webbrowser.open", lambda _: True)
    for variable in (login.ENV_URL, login.ENV_TOKEN):
        monkeypatch.delenv(variable, raising=False)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_login_waits_for_the_approval_and_keeps_the_token_private(platform, tmp_path):
    result = CliRunner().invoke(
        cli, ["login", "--url", platform, "--name", "my laptop", "--no-browser"]
    )
    assert result.exit_code == 0, result.output
    assert (
        "BCDF-GHJK" in result.output
        and f"{platform}/device?code=BCDF-GHJK" in result.output
    )
    assert Platform.polls == 3  # two pending answers, then the token
    saved = login.load()
    assert (saved.url, saved.token, saved.user, saved.organisation) == (
        platform,
        SECRET,
        "ada@x.it",
        "org-one",
    )
    assert SECRET not in result.output
    if os.name == "posix":
        assert login.credentials_path().stat().st_mode & 0o777 == 0o600


def test_the_code_request_carries_the_name_and_no_credentials(platform):
    login.start(platform, "my laptop")
    assert Platform.seen == [("POST", "/api/auth/device/code", None)]


def test_whoami_names_the_member_and_the_organisation(platform):
    login.save(login.Credentials(platform, SECRET, "2027-03-11T10:00:00Z"))
    result = CliRunner().invoke(cli, ["whoami"])
    assert result.exit_code == 0, result.output
    assert (
        "Ada" in result.output
        and "org-one" in result.output
        and "2027-03-11" in result.output
    )


def test_a_refused_token_says_to_sign_in_again(platform):
    login.save(login.Credentials(platform, "arena_000000000000_wrong"))
    result = CliRunner().invoke(cli, ["whoami"])
    assert result.exit_code == 1 and "openarena login" in result.output


def test_the_environment_wins_over_the_saved_sign_in(platform, monkeypatch):
    login.save(login.Credentials("http://127.0.0.1:1", "arena_old"))
    monkeypatch.setenv(login.ENV_URL, platform + "/")
    monkeypatch.setenv(login.ENV_TOKEN, SECRET)
    assert (login.current().url, login.current().token) == (platform, SECRET)
    assert CliRunner().invoke(cli, ["whoami"]).exit_code == 0


def test_logout_revokes_the_token_by_its_id_and_forgets_it(platform):
    login.save(login.Credentials(platform, SECRET))
    result = CliRunner().invoke(cli, ["logout"])
    assert result.exit_code == 0 and "Signed out" in result.output
    assert Platform.revoked == ["/api/auth/tokens/abc123def456"]
    assert login.load() is None
    assert "Not signed in" in CliRunner().invoke(cli, ["logout"]).output


def test_whoami_without_a_sign_in_says_how(platform):
    result = CliRunner().invoke(cli, ["whoami"])
    assert result.exit_code == 1 and "openarena login" in result.output


def test_a_platform_that_is_not_there_is_an_error_not_a_traceback(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        login, "credentials_path", lambda: tmp_path / "credentials.json"
    )
    result = CliRunner().invoke(
        cli, ["login", "--url", "http://127.0.0.1:1", "--no-browser"]
    )
    assert result.exit_code == 1 and "Could not reach" in result.output


def test_a_denied_code_ends_the_login(platform, monkeypatch):
    monkeypatch.setattr(
        login,
        "_call",
        lambda *a, **k: (
            (400, {"detail": "The sign-in was denied."})
            if a[1].endswith("token")
            else (
                201,
                {
                    "device_code": "d",
                    "user_code": "BCDF-GHJK",
                    "expires_in": 600,
                    "interval": 5,
                },
            )
        ),
    )
    result = CliRunner().invoke(cli, ["login", "--url", platform, "--no-browser"])
    assert result.exit_code == 1 and "denied" in result.output and login.load() is None
