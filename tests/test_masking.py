# License Apache 2.0: (c) 2026 Atena-Reply

"""The one secret-masking rule (`openarena.masking`): what it masks, and what it leaves alone."""

import json

from openarena import masking

SECRET = "sk-or-v1-0123456789abcdef"


def test_secrets_of_reads_secret_names_in_the_agent_env_the_environment_and_the_deployment(
    monkeypatch,
):
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    monkeypatch.setenv("SHORT_TOKEN", "abc")  # too short to mask safely
    found = masking.secrets_of(
        {"GITHUB_TOKEN": "ghp_aaaaaaaaaaaa", "ANSWER_FILE": "/app/answer.txt"},
        {"DB_PASSWORD": "hunter2hunter2"},
    )
    assert {SECRET, "ghp_aaaaaaaaaaaa", "hunter2hunter2"} <= set(found)
    assert (
        "abc" not in found and "/app/answer.txt" not in found
    )  # a path under an ordinary name stays readable


def test_secrets_of_reads_a_urls_password_and_connection_strings():
    found = masking.secrets_of(
        {
            "DATABASE_URL": "postgres://arena:s3cr3t-pa55word@db:5432/arena",
            "SENTRY_DSN": "https://abcdef0123456789@o1.ingest.sentry.io/1",
        },
        {"OPENAI_BASE_URL": "https://api.example.com/v1"},
    )
    assert (
        "s3cr3t-pa55word" in found
        and "https://abcdef0123456789@o1.ingest.sentry.io/1" in found
    )
    assert (
        "https://api.example.com/v1" not in found
    )  # a URL with no userinfo, under an ordinary name, stays readable


def test_trial_secrets_are_what_a_harbor_spec_hands_its_trials():
    spec = {
        "agent_env": {"GITHUB_TOKEN": "ghp_aaaaaaaaaaaa"},
        "environment_entry": {"env": {"DB_PASSWORD": "hunter2hunter2"}},
    }
    assert {"ghp_aaaaaaaaaaaa", "hunter2hunter2"} <= set(masking.trial_secrets(spec))


def test_a_connection_string_is_masked_by_its_password_under_any_name_or_none():
    printed = (
        "DATABASE_URL=postgres://arena:pa55@db:5432/arena\n"
        "REDIS_URL=redis://:r3dis-pw@cache:6379/0\n"
        "MONGODB_URI=mongodb+srv://app:m0ngo%40pw@cluster0.example.net/db\n"
        "connecting to postgres://user:pass@host ..."
    )
    assert masking.mask(printed) == (
        "DATABASE_URL=postgres://arena:***@db:5432/arena\n"
        "REDIS_URL=redis://:***@cache:6379/0\n"
        "MONGODB_URI=mongodb+srv://app:***@cluster0.example.net/db\n"
        "connecting to postgres://user:***@host ..."
    )


def test_a_url_password_with_any_characters_is_found_through_its_variable():
    # `#`, `?`, `^`, `{}`, `|`, `/`: outside RFC 3986's userinfo, so the free-text pattern stops at them.
    urls = {
        "DATABASE_URL": "postgres://arena:p#ss^w0rd@db/arena",
        "REPLICA_URL": "postgres://u:Ab?cd{12}@h/db",
        "LEGACY_URL": "mysql://u:x/y|z@h",
    }
    secrets = masking.secrets_of(urls)
    assert {"p#ss^w0rd", "Ab?cd{12}"} <= set(secrets)
    printed = [*urls.values(), "x/y|z alone is not a URL's password"]
    assert [masking.mask(line, secrets) for line in printed] == [
        "postgres://arena:***@db/arena",
        "postgres://u:***@h/db",
        "mysql://u:***@h",
        "x/y|z alone is not a URL's password",
    ]


def test_a_secret_name_is_a_whole_segment():
    secret = {
        "OPENAI_API_KEY",
        "OPENAI_APIKEY",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "SECRET_KEY_BASE",
        "DB_PASSWORD",
        "PGPASSWORD",
        "MYSQL_PWD",
        "SENTRY_DSN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "NPM_AUTH",
        "SMTP_PASS",
        "GPG_PASSPHRASE",
        "SSH_KEY_PASSPHRASE",
        "ENCRYPTION_KEY_B64",
        "PRIVATE_KEY_PEM",
    }
    ordinary = {
        "AUTHOR",
        "OIDC_AUTHORITY",
        "KEYCLOAK_URL",
        "PASSTHROUGH",
        "ARENA_AUTH_MODE",
        "AUTH_MODE",
        "KEY_FILE",
        "MAX_TOKENS",
        "TOKENIZER_NAME",
        "PWD",
        "OLDPWD",
        "MONKEY_PATCH",
    }
    found = set(
        masking.secrets_of({name: f"value-of-{name}" for name in secret | ordinary})
    )
    assert found >= {f"value-of-{name}" for name in secret}
    assert not found & {f"value-of-{name}" for name in ordinary}


def test_a_named_secret_is_masked_wherever_it_appears_and_as_json_spells_it():
    secret = 'pa"ss\\word-0123'
    text = f"export DB_PASSWORD={secret}\n" + json.dumps(
        {"stdout": f"password is {secret}"}
    )
    masked = masking.mask(text, masking.secrets_of({"DB_PASSWORD": secret}))
    assert secret not in masked and json.dumps(secret)[1:-1] not in masked
    assert masked.count(masking.MASK) == 2 and json.loads(masked.split("\n")[1]) == {
        "stdout": "password is ***"
    }


def test_ordinary_text_paths_ids_and_names_are_left_alone(monkeypatch, tmp_path):
    # A credentials file's path under a secret name is a path, not the secret.
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path))
    text = (
        "Read https://example.com:8080/docs?email=me@example.com and mail ops@example.com.\n"
        "Cloned git@github.com:Atena-IT/open-arena.git over https://deploy@github.com/x.\n"
        f"Trial dir /state/org_2abcDEF345/runs/r1/trials/t-1, credentials in {tmp_path}.\n"
        '{"url":"x://u:p","to":"c@d"} The token budget is 16384; the password field is required.'
    )
    secrets = masking.secrets_of(
        {"ANSWER_FILE": "/app/answer.txt", "MODEL": "openrouter/qwen/qwen3.8-27b"}
    )
    assert str(tmp_path) not in secrets
    assert masking.mask(text, secrets) == text


def test_a_secret_that_starts_with_a_quote_or_ends_with_a_backslash_leaves_valid_json():
    for secret in ('"quoted-secret-0123', "trailing-secret-0123\\"):
        text = json.dumps({"stdout": f"key {secret} end"})
        masked = masking.mask(text, [secret])
        assert json.loads(masked) == {"stdout": "key *** end"}


def test_a_secret_nested_in_json_inside_json_is_masked_at_every_level():
    secret = 'pa"ss\\word-0123'
    twice = json.dumps({"content": json.dumps({"stdout": f"key {secret}"})})
    masked = masking.mask(twice, [secret])
    assert json.loads(json.loads(masked)["content"]) == {"stdout": "key ***"}


def test_an_apostrophe_inside_userinfo_is_part_of_it():
    url = "postgres://o'brien:longpassword123@db/arena"
    # Through the variable that holds it, and in free text where nobody named it.
    assert "longpassword123" in masking.secrets_of({"DATABASE_URL": url})
    assert masking.mask(f"connecting to {url}") == "connecting to postgres://o'brien:***@db/arena"
    assert masking.mask("postgres://u:it's-a-secret@h/db") == "postgres://u:***@h/db"
    # A quote that closes a code string still ends the userinfo.
    code = "{'url': 'x://u:p', 'to': 'c@d'}"
    assert masking.mask(code) == code
