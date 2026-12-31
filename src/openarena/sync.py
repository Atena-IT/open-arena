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

`push` sends folders too: the tasks of `harbor_tasks` datasets (`plan_tasks`) and environments' build files
(`plan_environments`). A folder is compared by its `folder_digest` and sent whole, as one zip.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic_core import PydanticUndefined

from openarena.config.entries import ENTRIES, NAME_PATTERN
from openarena.config.files import expand, references
from openarena.folders import (
    EMPTY_DIGEST,
    ENVIRONMENT_LIMITS,
    TASK_LIMITS,
    bad_links,
    folder_digest,
    folder_files,
    refusals,
    zipped,
)
from openarena.masking import secrets_of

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


# The platform's rule for the name of a task (`NAME_RE` of its task store).
TASK_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# Of an environment's folder, what the platform writes itself: the entry holds the Dockerfile.
ENTRYS_OWN = ("Dockerfile",)


@dataclass
class Folder:
    """A folder `push` sends whole: a task, or an environment's build context."""

    source: Path
    under: str  # where its files are in the zip
    files: dict[str, Path]
    size: int
    digest: str
    expected: str | None = None  # the digest it replaces on the platform; None for one that is not there
    without: tuple[str, ...] = ()
    removes: list[str] = field(default_factory=list)  # the platform's files that go with the update

    def zip(self) -> bytes:
        """The folder as the plan read it, or a `ValueError`: what was checked is what is sent."""
        if folder_digest(self.source, without=self.without) != self.digest:
            raise ValueError(f"{self.source} changed after the plan was made: run the same command again")
        return zipped(self.files, self.under)


def secrets_for(local: dict[str, dict[str, dict]], dotenv: dict[str, str | None]) -> dict[str, str]:
    """`{value: the variable that holds it}`, the values no folder may carry: those of this environment and of the workspace's
    `.env` whose name says secret, and every variable the entries `local` refer to, whatever its name."""
    names = {name for _, name in references(local)}
    pairs = [(k, v) for env in (dotenv, os.environ) for k, v in env.items() if v]  # both: a shell's value hides the `.env`'s
    # Under a name that says secret, so `secrets_of` takes it by its own rules (its length, not a path that exists).
    named = [{f"SECRET_{k}": v} for k, v in pairs if k in names]
    return {
        secret: next((k for k, v in pairs if v == secret), "a URL's password")
        for secret in secrets_of(dotenv, *named)
    }


def _folder(source: Path, under: str, without: tuple[str, ...] = ()) -> Folder:
    files = folder_files(source, without=without)
    return Folder(source, under, files, sum(f.stat().st_size for f in files.values()), folder_digest(source, without=without), without=without)


def plan_tasks(
    datasets: dict[str, dict], there: dict[str, dict], base: Path, remote, secrets: dict[str, str]
) -> tuple[Plan, dict[str, dict]] | None:
    """What sends the task folders of the `harbor_tasks` entries of `datasets` (their paths from `base`), and `datasets` with
    those entries as the platform runs them: `path: tasks`, and its own name for each task. None on a platform that takes none.

    A task keeps its folder's name when that is free on the platform, holds the same content, or is used by this dataset
    there (`there`, the platform's entries); otherwise it is `<folder>-<task>`, by the same rules."""
    out, sent = Plan("tasks"), dict(datasets)
    read: list[tuple[str, Path, list[str]]] = []
    for name, entry in datasets.items():
        config = entry.get("config") if isinstance(entry, dict) and entry.get("type") == "harbor_tasks" else None
        config = expand(config, keep_unset=True) if isinstance(config, dict) else {}
        path, tasks = config.get("path"), config.get("tasks") or []
        if not isinstance(path, str) or not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            continue  # none, or one `check` refuses
        root = (base / path).resolve()
        if not tasks and root.is_dir():
            tasks = sorted(p.name for p in root.iterdir() if (p / "task.toml").is_file())
        if tasks:
            read.append((name, root, tasks))
    names = {n for _, root, tasks in read for t in tasks for n in (t, f"{root.name}-{t}") if TASK_NAME.fullmatch(n)}
    digests = remote.digests("tasks", sorted(names)) if names else {}
    if digests is None:
        return None
    uses: dict[Path, set[str]] = {}  # the names the datasets over one folder have on the platform
    for name, root, _ in read:
        listed = (there.get(name) or {}).get("config")
        uses.setdefault(root, set()).update((listed.get("tasks") if isinstance(listed, dict) else None) or [])
    folders: dict[Path, Folder] = {}
    taken: dict[str, str] = {}  # a name this push uses -> the digest it will have

    def refuse(task: str, *why: str) -> None:
        said = [out.refused[task]] if task in out.refused else []  # one name may be refused in two folders
        out.refused[task] = "; ".join(said + [w for w in why if w not in "".join(said)])

    for name, root, tasks in read:
        mine = []
        for task in tasks:
            source = root / task
            if not TASK_NAME.fullmatch(task):
                refuse(task, f"{source} cannot be a task's name on the platform: it is at most 64 letters, digits, `-`, `_` and `.`, and starts with a letter or a digit")
                continue
            if not (source / "task.toml").is_file():
                if task in digests:  # only there, as after a `pull`
                    taken.setdefault(task, digests[task])
                    mine.append(task)
                else:
                    refuse(task, f"datasets.{name} lists it, and it is neither a task folder at {source} nor a task of the platform")
                continue
            if bad := bad_links(source):
                refuse(task, *bad)
                continue
            folder = folders.get(source) or folders.setdefault(source, _folder(source, task))
            for to in (task, f"{root.name}-{task}"):
                if to in taken:
                    if taken[to] == folder.digest:
                        break
                elif TASK_NAME.fullmatch(to) and (to not in digests or digests[to] == folder.digest or to in uses[root]):
                    break
            else:
                refuse(
                    task,
                    f"the platform has another task of this name and `{root.name}-{task}` cannot be used either (taken by other content, "
                    f"or not a name of at most 64 letters, digits, `-`, `_` and `.`): rename the folder {source}",
                )
                continue
            mine.append(to)
            if to in taken:
                continue
            taken[to] = folder.digest
            if digests.get(to) == folder.digest:
                out.same.append(to)
            elif why := refusals(folder.files, TASK_LIMITS, secrets):
                refuse(to, *why)
            elif to in digests:
                out.change[to] = _replacing(replace(folder, under=to, expected=digests[to]), remote.folder_files("tasks", to))
            else:
                out.add[to] = replace(folder, under=to)
        sent[name] = {**datasets[name], "config": {**datasets[name]["config"], "path": "tasks", "tasks": mine}}
    return out, sent


def plan_environments(entries: dict[str, dict], base: Path, remote, secrets: dict[str, str]) -> Plan | None:
    """What sends `environments/<name>/environment/` (from `base`) of each of `entries`, less what the platform writes itself.
    None on a platform that takes none. An environment with no file here is left as it is there: a `pull` brings none."""
    out = Plan("environment_files")
    found = {n: base / "environments" / n / "environment" for n in entries if re.fullmatch(NAME_PATTERN, n)}
    found = {n: source for n, source in found.items() if source.is_dir()}
    for name, source in list(found.items()):
        if bad := bad_links(source):
            out.refused[name] = "; ".join(bad)
            del found[name]
    folders = {n: _folder(source, f"{n}/environment", ENTRYS_OWN) for n, source in found.items()}
    folders = {n: folder for n, folder in folders.items() if folder.files}
    digests = remote.digests("environments", sorted(folders)) if folders else {}
    if digests is None:
        return None
    for name, folder in folders.items():
        folder.expected = digests.get(name, EMPTY_DIGEST)
        if folder.expected == folder.digest:
            out.same.append(name)
        elif why := refusals(folder.files, ENVIRONMENT_LIMITS, secrets):
            out.refused[name] = "; ".join(why)
        elif folder.expected == EMPTY_DIGEST:
            out.add[name] = folder
        else:
            out.change[name] = _replacing(folder, remote.folder_files("environments", name))
    return out


def _replacing(folder: Folder, there: list[str]) -> Folder:
    """`folder` with the files of `there` (the platform's, by path) that its update removes."""
    prefix = "environment/" if folder.under.endswith("/environment") else ""
    kept = {prefix + path for path in folder.files}
    folder.removes = sorted(path for path in there if path not in kept)
    return folder
