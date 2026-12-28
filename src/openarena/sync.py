# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena pull` and `openarena push`: a platform workspace's registries and a configs folder, made the same.

A platform serves each entry as the engine's own entry (`config.entries`, the YAML of `configs/<registry>.yaml`) under its
`name`, plus what the platform adds on read: prices, checks, a position, counts. `canonical` is the entry as the engine
reads it: the fields of its model, no `None`, no value that is the field's default. Pulled and pushed entries are compared
in that form, so an entry that was pulled and not edited is unchanged however the platform words its defaults.

What is the platform's alone does not travel: an evaluation's `harbor` harnesses, a leaderboard's `hidden_series`
and an entry's `position`, prices and checks are not in the YAML, and a change sent never names them, so they stay as
they are on the platform.

Secrets never travel either. A value under an entry's `headers` or `env` (the platform's own rule), or under any key
whose name says secret (`openarena.masking`), is a secret unless it is a `${NAME}` reference; `scrub` writes each as
a reference named after it (`Authorization` of the MCP server `apogee` becomes `Bearer ${APOGEE_AUTHORIZATION}`), which is
also what the engine expands from `.env`. `pull` writes the references, and `push` refuses an entry that holds a secret
written out, since it would carry it. A reference the file kept as pulled means "leave the platform's value": a field
that changes is sent with those values put back from what the platform sent, to the same platform and nowhere else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic_core import PydanticUndefined

from openarena.config.entries import ENTRIES

# Dependency order: an entry is made after what it names, and removed before it.
ORDER = (
    "models",
    "rewards",
    "mcp_servers",
    "a2a_agents",
    "environments",
    "datasets",
    "evaluations",
    "leaderboards",
)
# The platform's own rule (`services.registries.masking`): every value under these is a key.
SECRET_MAPS = ("headers", "env")
# A key whose name says what its value is, narrower than the engine's `_SECRET_NAME` (a dataset's `key` column is not one).
SECRET_KEY = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIALS?|(?:API|PRIVATE)_?KEY)(?:_|$)", re.I)
# A value that only names a setting, `${NAME}` or `Bearer ${NAME}`: it holds no key, so it travels as written.
REFERENCE = re.compile(r"(?:[A-Za-z]+ )?\$\{[A-Za-z_][A-Za-z0-9_]*\}")
SCHEME = re.compile(r"(Bearer|Basic|Token) .+", re.I | re.S)


def _defaults(section: str) -> dict[str, Any]:
    """The value each field of the registry's entry has when it is left out."""
    out = {}
    for key, info in ENTRIES[section].model_fields.items():
        if info.default is not PydanticUndefined:
            out[key] = info.default
        elif info.default_factory is not None:
            try:
                out[key] = info.default_factory()
            except (
                TypeError
            ):  # a factory that wants the other fields: no default to compare with
                pass
    return out


def canonical(section: str, entry: dict) -> dict:
    """`entry` as the engine reads it: its model's fields only, none that is `None` or the field's default."""
    fields, defaults = ENTRIES[section].model_fields, _defaults(section)
    return {
        k: v
        for k, v in entry.items()
        if k in fields and v is not None and not (k in defaults and v == defaults[k])
    }


def _variable(*parts: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", "_".join(parts)).strip("_").upper() or "SECRET"
    return f"_{name}" if name[0].isdigit() else name


def scrub(
    name: str, value: Any, trail: tuple[str, ...] = (), inside: bool = False
) -> tuple[Any, list[tuple[str, ...]]]:
    """`value` (an entry, or one field of it) with each secret written as a reference, and where the secrets were.

    `name` is the entry's, which names the variable of a header or a key. A secret is a text under `headers` or `env`,
    or under a key whose name says secret, that is not a reference already."""
    if isinstance(value, dict):
        out: dict = {}
        found: list = []
        for key, item in value.items():
            keeps = inside or str(key) in SECRET_MAPS or bool(SECRET_KEY.search(str(key)))
            out[key], more = scrub(name, item, (*trail, str(key)), keeps)
            found += more
        return out, found
    if isinstance(value, list):
        pairs = [scrub(name, item, trail, inside) for item in value]
        return [p[0] for p in pairs], [f for p in pairs for f in p[1]]
    if (
        isinstance(value, str)
        and value
        and trail
        and (inside or SECRET_KEY.search(trail[-1]))
        and not REFERENCE.fullmatch(value)
    ):
        # The variable an `env` entry sets is its own name, so the reference is the one a shell would use.
        variable = (
            _variable(trail[-1])
            if len(trail) > 1 and trail[-2] == "env"
            else _variable(name, trail[-1])
        )
        scheme = SCHEME.fullmatch(value)
        return (
            f"{scheme.group(1)} ${{{variable}}}" if scheme else f"${{{variable}}}"
        ), [trail]
    return value, []


def portable(section: str, name: str, entry: dict) -> dict:
    """A platform's entry as the YAML holds it: canonical, its secrets references."""
    return scrub(name, canonical(section, entry))[0]


def variables(entries: dict[str, dict]) -> list[str]:
    """The environment variables the `${NAME}` references in portable `entries` name, in the order met."""
    names: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            names.extend(
                n
                for n in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value)
                if n not in names
            )
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(entries)
    return names


class _Dumper(yaml.SafeDumper):
    """YAML as the registries are written by hand: multi-line text as a `|` block, mappings in the order given."""


_Dumper.add_representer(
    str,
    lambda dumper, text: dumper.represent_scalar(
        "tag:yaml.org,2002:str", text, style="|" if "\n" in text else None
    ),
)


def dump(section: str, entries: dict[str, dict]) -> str:
    """The text of `configs/<section>.yaml` holding `entries`."""
    return yaml.dump(
        {section: entries},
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )


@dataclass
class Difference:
    """How two sets of entries of one registry differ, by name."""

    added: list[str] = field(default_factory=list)  # only in the second
    changed: dict[str, list[str]] = field(
        default_factory=dict
    )  # name -> the fields that differ
    removed: list[str] = field(default_factory=list)  # only in the first
    same: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.added or self.changed or self.removed)


def _fields_differing(mine: dict, theirs: dict) -> list[str]:
    return sorted(k for k in {*mine, *theirs} if mine.get(k) != theirs.get(k))


def compare(first: dict[str, dict], second: dict[str, dict]) -> Difference:
    """What turns the canonical entries `first` into `second`."""
    diff = Difference()
    for name, entry in second.items():
        if name not in first:
            diff.added.append(name)
        elif first[name] == entry:
            diff.same.append(name)
        else:
            diff.changed[name] = _fields_differing(first[name], entry)
    diff.removed = [name for name in first if name not in second]
    return diff


@dataclass
class Plan:
    """What `push` would do to one registry of the platform."""

    section: str
    add: dict[str, dict] = field(default_factory=dict)  # name -> the entry to create
    change: dict[str, dict] = field(default_factory=dict)  # name -> the fields to send
    same: list[str] = field(default_factory=list)
    only_there: list[str] = field(
        default_factory=list
    )  # on the platform, not in the file
    delete: list[str] = field(default_factory=list)  # `only_there`, with `--prune`
    refused: dict[str, str] = field(
        default_factory=dict
    )  # name -> why it cannot be sent

    @property
    def work(self) -> int:
        return len(self.add) + len(self.change) + len(self.delete)


def _restored(mine: Any, theirs: Any, raw: Any) -> Any:
    """`mine` (a field of the file) with each reference it kept from `theirs` (the platform's field, secrets as references)
    put back to the value `raw` (the platform's field as sent) has there."""
    if isinstance(mine, dict) and isinstance(theirs, dict) and isinstance(raw, dict):
        return {k: _restored(v, theirs.get(k), raw.get(k)) for k, v in mine.items()}
    if (
        isinstance(mine, list)
        and isinstance(theirs, list)
        and isinstance(raw, list)
        and len(mine) == len(theirs) == len(raw)
    ):
        return [_restored(m, t, r) for m, t, r in zip(mine, theirs, raw)]
    return raw if mine == theirs and theirs != raw else mine


def plan(
    section: str, local: dict[str, dict], there: dict[str, dict], *, prune: bool = False
) -> Plan:
    """What turns the platform's entries `there` (as it sent them) into the file's `local`, entry by entry."""
    out = Plan(section)
    defaults = _defaults(section)
    for name, body in local.items():
        mine = canonical(section, body if isinstance(body, dict) else {})
        if scrub(name, mine)[1]:
            out.refused[name] = (
                "it holds a secret written out; write ${NAME} instead, and set the key on the entry's page in the web app"
            )
            continue
        if section == "evaluations" and mine.get("agent_servers"):
            # Sent without them, it would run the models alone there, and say nothing.
            out.refused[name] = "it names `agent_servers`, which the platform does not run yet: it stays in the configs folder"
            continue
        if name not in there:
            out.add[name] = mine
            continue
        raw = canonical(section, there[name])
        theirs = scrub(name, raw)[0]
        if mine == theirs:
            out.same.append(name)
            continue
        # A field the file no longer has goes back to its default: the platform's own value when none is named.
        out.change[name] = {
            k: _restored(mine[k], theirs.get(k), raw.get(k))
            if k in mine
            else defaults.get(k)
            for k in _fields_differing(mine, theirs)
        }
    out.only_there = [name for name in there if name not in local]
    if prune:
        out.delete = list(out.only_there)
    return out
