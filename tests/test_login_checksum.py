# License Apache 2.0: (c) 2026 Atena-Reply

"""A mistyped API key is caught before any call: the platform's keys end in a CRC32 of what precedes it."""

import pytest

from openarena import login

# The same key as in the platform's `backend/tests/test_api_key_format.py`: both sides must agree on the checksum.
KEY = "arena_0123456789ab_07ELSZgnu18FMTahov29GNUbipw3AHOVcjqx4BIPWdk3tN3GI"
LEGACY = "arena_0123456789ab_" + "A" * 42 + "-"


def test_a_key_with_its_checksum_is_not_mistyped():
    assert len(KEY) == login.KEY_LENGTH == 68
    assert not login.mistyped(KEY)


@pytest.mark.parametrize("key", [KEY[:-1] + "a", KEY[:-1] + "b", KEY[:30] + "0" + KEY[31:], "arena_" + "0" * 12 + "_" + "x" * 49])
def test_a_key_that_does_not_match_its_checksum_is_mistyped(key):
    assert key != KEY and login.mistyped(key)


def test_a_key_of_another_length_is_left_to_the_platform():
    # A legacy key (62 characters) has no checksum; a cut-off one is refused by the platform as unknown.
    assert len(LEGACY) == 62 and not login.mistyped(LEGACY)
    assert not login.mistyped(KEY[:-1])


def test_an_environment_key_with_a_bad_checksum_is_refused_before_any_call(monkeypatch):
    monkeypatch.setenv(login.ENV_URL, "https://arena.example.com")
    monkeypatch.setenv(login.ENV_API_KEY, KEY[:-1] + "a")
    with pytest.raises(login.LoginError, match="not an API key"):
        login.current()
    monkeypatch.setenv(login.ENV_API_KEY, KEY)
    assert login.current().token == KEY
    monkeypatch.setenv(login.ENV_API_KEY, LEGACY)
    assert login.current().token == LEGACY
