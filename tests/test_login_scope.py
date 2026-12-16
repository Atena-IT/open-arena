# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena login --scope` asks for a scope and says what came back; `whoami` and `keys list` name it (ABC-128)."""

import pytest
import test_login
from test_login import APPROVED, PENDING, SECRET, Platform, run

from openarena import login

platform, vault = test_login.platform, test_login.vault


def _approved(**extra):
    return (200, {**APPROVED[1], **extra})


def _sent_scope():
    return Platform.seen[0][3].get("scope", "absent")


def test_login_asks_for_full_unless_told_otherwise_and_names_the_choice_that_came_back(platform):
    url, _ = platform
    Platform.polls = [PENDING, _approved(scopes=["evaluations.view", "evaluations.run"])]
    result = run("login", "--url", url, "--no-browser")
    assert result.exit_code == 0, result.output
    assert _sent_scope() == "full"
    assert "limited to run" in result.output  # the person approving narrowed it


@pytest.mark.parametrize("scope", ["read", "run", "manage", "full"])
def test_each_scope_is_sent_as_the_hint(platform, scope):
    url, _ = platform
    Platform.polls = [_approved(scopes=None)]
    assert run("login", "--url", url, "--scope", scope, "--no-browser").exit_code == 0
    assert _sent_scope() == scope


def test_a_scope_that_is_not_one_is_refused_before_anything_is_sent(platform):
    url, _ = platform
    result = run("login", "--url", url, "--scope", "root", "--no-browser")
    assert result.exit_code == 2 and Platform.seen == []


def test_the_approver_may_raise_or_lower_it_and_the_cli_says_what_it_got(platform):
    url, _ = platform
    Platform.polls = [_approved(scopes=None)]
    result = run("login", "--url", url, "--scope", "read", "--no-browser")
    assert "no limit of its own" in result.output  # asked read, the person approved full
    assert "limited to" not in result.output


def test_a_platform_before_scopes_says_nothing_about_it(platform):
    url, _ = platform
    result = run("login", "--url", url, "--no-browser")  # the token carries no `scopes` field
    assert result.exit_code == 0 and "limit" not in result.output


def test_whoami_names_the_scope_of_the_key(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    Platform.me_extra = {"scopes": ["evaluations.view"]}
    assert "limited to read" in run("whoami").output
    Platform.me_extra = {"scopes": None}
    assert "no limit of its own" in run("whoami").output
    Platform.me_extra = {}
    assert "limit" not in run("whoami").output


def test_a_scope_name_the_cli_does_not_know_is_never_printed(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    hostile = "\x1b[2Jevil"
    assert login.scope_name(["evaluations.view"], {hostile: ["evaluations.view"]}) == "1 permissions"


def test_a_platform_that_will_not_name_its_scopes_gets_the_number(platform):
    url, _ = platform
    login.save(login.Credentials(url, SECRET))
    Platform.me_extra, Platform.scopes_status = {"scopes": ["evaluations.view"]}, 404
    assert "limited to 1 permissions" in run("whoami").output
