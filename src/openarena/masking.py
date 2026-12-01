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

import json
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

MASK = "***"
# Environment variables whose values are secrets, by name.
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|CREDENTIAL|AUTH|DSN", re.I)
# A URL's userinfo password (group 2), in RFC 3986's characters bar the quote, so a JSON or code string ends it.
_URL_PASSWORD = re.compile(
    r"(\b[a-z][a-z0-9+.-]*://[\w.~%!$&()*+,;=-]*:)([\w.~%!$&()*+,;=:@-]+)(?=@)", re.I
)
# A named secret shorter than this is left alone: replaced wherever it appears, it would mask ordinary words.
_SECRET_MIN = 8


def secrets_of(*variables: Mapping[str, Any] | None) -> list[str]:
    """The values to mask, longest first, from `variables` (the agent's `agent_env`, the environment's `env`) and the
    deployment's environment: a value whose name says secret, and the password of any URL's userinfo.

    Left out: a value shorter than `_SECRET_MIN`, and one naming a file or folder that exists (a credentials
    file's path is not its content). A URL's password in the text is masked by `mask` whatever its length.
    """
    named = [os.environ, *(v or {} for v in variables)]
    pairs = [(k, v) for env in named for k, v in env.items() if isinstance(v, str)]
    values = {v for k, v in pairs if _SECRET_NAME.search(k)}
    values |= {m.group(2) for _, v in pairs for m in _URL_PASSWORD.finditer(v)}
    return sorted(
        (v for v in values if len(v) >= _SECRET_MIN and not os.path.exists(v)),
        key=len,
        reverse=True,
    )


def trial_secrets(spec: Mapping[str, Any]) -> list[str]:
    """`secrets_of` a Harbor dataset's `spec`: what its trials were handed, the agent's `agent_env` and the environment's `env`."""
    return secrets_of(
        spec.get("agent_env"), (spec.get("environment_entry") or {}).get("env")
    )


def mask(text: str, secrets: Iterable[str] = ()) -> str:
    """`text` with each of `secrets` (`secrets_of`) and every URL's userinfo password replaced by `MASK`."""
    for secret in secrets:
        text = text.replace(secret, MASK)
        # As a JSON string spells it too, for a secret with a quote, a backslash or a control character in it.
        if (escaped := json.dumps(secret)[1:-1]) != secret:
            text = text.replace(escaped, MASK)
    return _URL_PASSWORD.sub(lambda m: m.group(1) + MASK, text)
