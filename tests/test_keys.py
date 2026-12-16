# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena keys list` and `revoke` against the stand-in platform of `test_login.py`."""

import json

import pytest
import test_login
from test_login import KEYS, SECRET, Platform, run

from openarena import login
from openarena.cli import keys as keys_cli

# The stand-in platform and the in-memory keyring are `test_login.py`'s fixtures, reused as they are.
platform, vault = test_login.platform, test_login.vault


@pytest.fixture(autouse=True)
def wide(monkeypatch):
    monkeypatch.setattr(keys_cli.console, "width", 200)


def _row(output, key_id):
    return next(line for line in output.splitlines() if key_id in line)


def test_keys_list_shows_the_keys_and_marks_the_one_in_use(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    result = run("keys", "list")
    assert result.exit_code == 0, result.output
    # One call for the keys, one for the platform's names of the scopes (a limited key is in the list).
    assert Platform.seen == [
        ("GET", "/api/auth/tokens", f"Bearer {SECRET}", {}),
        ("GET", "/api/auth/scopes", f"Bearer {SECRET}", {}),
    ]
    mine, other = (
        _row(result.output, "abc123def456"),
        _row(result.output, "0123456789ab"),
    )
    assert mine.lstrip().startswith("*") and "full" in mine and "2026-12-15" in mine
    assert (
        not other.lstrip().startswith("*")
        and " run " in other
        and "never" in other
    )
    assert SECRET not in result.output


def test_keys_list_as_json_is_the_platforms_list(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    result = run("keys", "list", "--json")
    assert result.exit_code == 0 and json.loads(result.output) == KEYS


def test_keys_list_without_a_sign_in_says_how(platform):
    result = run("keys", "list")
    assert result.exit_code == 1 and "openarena login" in result.output


def test_keys_list_with_a_key_the_platform_refuses_says_to_sign_in_again(platform):
    url, _ = platform
    login.save(login.Credentials(url, "arena_ffffffffffff_nottheonethatwasmade"))
    result = run("keys", "list")
    assert result.exit_code == 1 and "no longer accepts" in result.output


def test_keys_revoke_calls_the_platform_by_id(platform, monkeypatch):
    url, _ = platform
    monkeypatch.setenv(login.ENV_URL, url)
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    result = run("keys", "revoke", "0123456789ab")
    assert result.exit_code == 0 and "Revoked the API key 0123456789ab" in result.output
    assert Platform.seen == [
        ("DELETE", "/api/auth/tokens/0123456789ab", f"Bearer {SECRET}", {})
    ]


def test_keys_revoke_refuses_the_saved_key_and_points_to_logout(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    result = run("keys", "revoke", "abc123def456")
    assert result.exit_code == 1 and "openarena logout" in result.output
    assert Platform.seen == [] and login.load() is not None


def test_keys_revoke_says_what_the_platform_refused(platform, monkeypatch):
    url, _ = platform
    Platform.revoke_status = 403
    monkeypatch.setenv(login.ENV_URL, url)
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    result = run("keys", "revoke", "0123456789ab")
    assert result.exit_code == 1 and "refused" in result.output


def test_keys_revoke_of_the_environment_key_is_allowed_and_says_the_variable_is_still_set(
    platform, monkeypatch
):
    url, _ = platform
    monkeypatch.setenv(login.ENV_URL, url)
    monkeypatch.setenv(login.ENV_API_KEY, SECRET)
    result = run("keys", "revoke", "abc123def456")
    assert result.exit_code == 0 and "still set" in result.output
