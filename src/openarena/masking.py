# License Apache 2.0: (c) 2026 Atena-Reply

"""Secret masking: the one rule for everything that exports or shows a run's content.

The trajectory converter and a trial's span summary (`hooks.atif`), every call
the OtelHook traces (`hooks.otel`) and the arena's trial viewer all mask through
`mask`, so the same text reads the same wherever it is shown.

Two kinds of secret are masked, and nothing on length or entropy alone:

- a value whose variable name says secret (`_SECRET_NAME`), from the variables
  the run handed the sandbox and from the deployment's environment
  (`secrets_of`), replaced wherever it appears;
- the password of any URL's userinfo (`postgres://user:password@host/db`), in
  place, under whatever name the URL was given or none: `DATABASE_URL`,
  `REDIS_URL`, a connection string the agent printed.

Only those values and that part of a URL change: a path, an id or a name around
them is left as it is.
"""

import base64
import json
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

MASK = "***"
# Environment variables whose values are secrets, by name, matched on whole `_` segments (not AUTHOR, KEYCLOAK_URL,
# PASSTHROUGH). The weaker words only as the last segment, so AUTH_MODE or KEY_FILE stay readable; PGPASSWORD glued on.
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIALS?|(?:API|PRIVATE|ENCRYPTION)_?KEY|DSN)(?:_|$)"
    r"|(?:^|_)(?:KEY|AUTH|AUTHORIZATION|PASS)$|_PWD$|PASSW(?:OR)?D$",
    re.I,
)
# A URL's userinfo password (group 2) in free text, in RFC 3986's characters; an apostrophe only between word
# characters (`o'brien`), so a quote that closes a JSON or code string ends it. A password with `#`, `?` or `/`
# in it is found through the variable that holds it (`_VALUE_URL_PASSWORD`). The scheme is tried only where a run of
# its characters starts (with what may come before its first letter): tried at every `.` or `-`, long text takes minutes.
_APOSTROPHE = r"(?<=\w)'(?=\w)"
_URL_PASSWORD = re.compile(
    rf"((?<![a-z0-9+.-])[0-9+.-]*[a-z][a-z0-9+.-]*://(?:[\w.~%!$&()*+,;=-]|{_APOSTROPHE})*:)"
    rf"((?:[\w.~%!$&()*+,;=:@-]|{_APOSTROPHE})+)(?=@)",
    re.I,
)
# A variable's whole value that is a URL with a password: all between the user's colon and the last `@`, whatever it holds.
_VALUE_URL_PASSWORD = re.compile(r"\s*[a-z][a-z0-9+.-]*://[^/:@\s]*:(\S+)@[^@\s]*", re.I)
# How deep in JSON a secret is looked for: its own spelling and up to three levels of escaping.
_JSON_DEPTH = 4
# A named secret shorter than this is left alone: replaced wherever it appears, it would mask ordinary words.
_SECRET_MIN = 8


def secrets_of(*variables: Mapping[str, Any] | None) -> list[str]:
    """The values to mask, longest first, from `variables` (the agent's `agent_env`, the environment's `env`) and the
    deployment's environment: a value whose name says secret, and the password of any URL's userinfo.

    Left out: a named value shorter than `_SECRET_MIN`, and one naming a file or folder that exists (a credentials
    file's path is not its content). A shorter URL password comes as `:password@`, masked where a URL holds it.
    """
    named = [os.environ, *(v or {} for v in variables)]
    pairs = [(k, v) for env in named for k, v in env.items() if isinstance(v, str)]
    values = {v for k, v in pairs if _SECRET_NAME.search(k) and len(v) >= _SECRET_MIN}
    passwords = {m.group(2) for _, v in pairs for m in _URL_PASSWORD.finditer(v)}
    passwords |= {m.group(1) for _, v in pairs if (m := _VALUE_URL_PASSWORD.fullmatch(v))}
    values |= {p if len(p) >= _SECRET_MIN else f":{p}@" for p in passwords}
    return sorted((v for v in values if not os.path.exists(v)), key=len, reverse=True)


def trial_secrets(spec: Mapping[str, Any]) -> list[str]:
    """`secrets_of` a Harbor dataset's `spec`: what its trials were handed, the agent's `agent_env` and the environment's `env`."""
    return secrets_of(spec.get("agent_env"), (spec.get("environment_entry") or {}).get("env"))


def _spellings(secret: str) -> list[str]:
    """`secret`, and as JSON spells it, once or nested (a message's JSON content inside a span's JSON attribute), when it has
    a quote, a backslash or a control character in it; the most escaped first, which contains the others."""
    spellings = [secret]
    while len(spellings) < _JSON_DEPTH and (escaped := json.dumps(spellings[-1])[1:-1]) != spellings[-1]:
        spellings.append(escaped)
    return spellings[::-1]


def mask(text: str, secrets: Iterable[str] = ()) -> str:
    """`text` with each of `secrets` (`secrets_of`) and every URL's userinfo password replaced by `MASK`."""
    for secret in secrets:
        # A short URL password (`:password@`) keeps the URL's colon and `@` around its mask.
        shown = f":{MASK}@" if len(secret) < _SECRET_MIN + 2 and secret[:1] == ":" and secret[-1:] == "@" else MASK
        for spelling in _spellings(secret):
            text = text.replace(spelling, shown)
    return _URL_PASSWORD.sub(lambda m: m.group(1) + MASK, text)


# What an issued key looks like, whatever variable holds it: only shapes nothing else has. It may follow an escaped line feed.
_KEY_SHAPE = re.compile(
    rb"(?:(?<![\w-])|(?<=\\[nrt]))(?:sk-(?=[\w-]*\d)[\w-]{20,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{22,}"
    rb"|AKIA[0-9A-Z]{16}|AIza[\w-]{35}|xox[a-z]-[\w-]{10,}|e2b_[0-9a-f]{20,}|arena_[0-9a-f]{12}_[\w-]{20,})"
)
# A private key: its header and the start of what follows, not a header alone, which a script may look for.
_PRIVATE_KEY = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----(?:\\[nr]|\s)+(?!-----END)[\w+/:=. -]{10}")
# "-----BEGIN " in base64 and what follows: a certificate, or a key as a kubeconfig holds it.
_BASE64_PEM = re.compile(rb"LS0tLS1CRUdJTi[A-Za-z0-9+/]{40,}")


def leaked(data: bytes, secrets: Mapping[str, str]) -> str | None:
    """What secret the content of a file holds, in words that never show it; None for none. For a file that leaves as it is,
    where masking would change it: one of `secrets` (`{value: the variable that holds it}`), or the shape of an issued key."""
    # UTF-16, which Windows tools write, is plain text with a NUL in each character.
    # shortcut: a secret with a character outside ASCII is not found in it, decode it when one matters.
    for text in (data, data.replace(b"\0", b"")) if b"\0" in data else (data,):
        for secret, name in secrets.items():
            if any(spelling.encode("utf-8", "surrogateescape") in text for spelling in _spellings(secret)):
                return f"the value of {name}"
        encoded = (m[0][: len(m[0]) // 4 * 4] for m in _BASE64_PEM.finditer(text))
        if _PRIVATE_KEY.search(text) or any(b"PRIVATE KEY" in base64.b64decode(e) for e in encoded):
            return "a private key"
        if _KEY_SHAPE.search(text):
            return "what looks like an API key"
    return None
