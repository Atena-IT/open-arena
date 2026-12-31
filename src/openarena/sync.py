# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena pull` and `openarena push`: a platform workspace's registries and a configs folder, made the same.

A platform serves each entry as the engine's own entry (`config.entries`, the YAML of `configs/<registry>.yaml`) under its
`name`, plus what the platform adds on read: prices, checks, a position, counts. `canonical` is the entry as the engine
reads it: the fields of its model, no `None`, no value that is the field's default, in the entry and in each block of it
(but the `agent` of a `harbor:` block, always named).
Pulled and pushed entries are compared in that form, so an entry that was not edited since a pull or a push is unchanged
however the platform words its defaults.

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
from typing import Any, get_args

import yaml
from pydantic import BaseModel
from pydantic_core import PydanticUndefined, to_jsonable_python

from openarena.config.entries import ENTRIES, NAME_PATTERN, HarborBlock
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


def _defaults(model: type[BaseModel]) -> dict[str, Any]:
    """The value each field of `model` (a registry's entry, or a block of one) has when it is left out."""
    out = {}
    for key, info in model.model_fields.items():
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


def _settings(model: type[BaseModel], entry: dict) -> dict:
    """What `entry` sets of `model`: no field that is `None` or its default, and the same in each block it holds.

    A key `model` does not know stays, so a misspelled one is seen; as `None` it is a field a newer platform leaves unset."""
    defaults, out = _defaults(model), {}
    for key, value in entry.items():
        info = model.model_fields.get(key)
        if info is None:
            if value is not None or model.model_config.get("extra") == "allow":
                out[key] = value
            continue
        types = (info.annotation, *get_args(info.annotation))
        block = next((t for t in types if isinstance(t, type) and issubclass(t, BaseModel)), None)
        if block and isinstance(value, dict):
            value = _settings(block, value)
        if value is not None and not (key in defaults and value == defaults[key]):
            out[key] = value
    return out


def canonical(section: str, entry: dict) -> dict:
    """`entry` as the engine reads it: what it sets of its model's fields (`_settings`), each value as the model keeps it (a tag
    in lower case, a Dockerfile without the blanks around it), which is how the platform answers it. A `harbor:` block always
    names its agent: it is what is measured, and a file must still say which when a later version has another default."""
    model = ENTRIES[section]
    said = _settings(model, {k: v for k, v in entry.items() if k in model.model_fields})
    try:
        read = model.model_validate(said).model_dump(exclude_defaults=True, exclude_computed_fields=True)
        said = to_jsonable_python(read)  # not `mode="json"`, which makes an infinite number in a `config` None
    except ValueError:  # what `check` refuses, or only the platform takes: as written
        pass
    if isinstance(said.get("harbor"), dict):
        said["harbor"] = {"agent": HarborBlock.model_fields["agent"].default, **said["harbor"]}
    if section == "models" and isinstance(said.get("tags", []), list):
        # The platform keeps this tag itself, last: on a model whose entry says `supports_reasoning`, and on no other.
        reasons = isinstance(said.get("params"), dict) and said["params"].get("supports_reasoning")
        tags = [t for t in said.pop("tags", []) if t != "reasoning"] + ["reasoning"] * bool(reasons)
        said |= {"tags": tags} if tags else {}
    return said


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
    stays: dict[str, str] = field(default_factory=dict)  # name -> why it is left in the file, and the rest still goes
    notes: dict[str, str] = field(default_factory=dict)  # name -> what a change does beyond its fields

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
    defaults = _defaults(ENTRIES[section])
    for name, body in local.items():
        mine = canonical(section, body if isinstance(body, dict) else {})
        if scrub(name, mine)[1]:
            out.refused[name] = (
                "it holds a secret written out; write ${NAME} instead, and set the key on the entry's page in the web app"
            )
            continue
        if section == "evaluations" and mine.get("agent_servers"):
            # Sent without them, it would run the models alone there, and say nothing.
            out.stays[name] = "it names `agent_servers`, which the platform does not run yet: it stays in the configs folder"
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


# A name the platform takes for a task.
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
    run_by: list[str] = field(default_factory=list)  # the platform's datasets that run the task it replaces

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


def _runs(entry: Any) -> list[str] | None:
    """The tasks a platform's dataset lists; `[]` when it lists none, which there means every task, and None when it runs no tasks."""
    if not isinstance(entry, dict) or entry.get("type") != "harbor_tasks":
        return None
    config = entry.get("config")
    return list((config.get("tasks") if isinstance(config, dict) else None) or [])


def keep_tasks(datasets: dict[str, dict], there: dict[str, dict], *, older: bool) -> tuple[dict[str, dict], list[str]]:
    """`datasets` for a platform that gets no folder, and those whose tasks in the file are not sent: a `harbor_tasks` entry it
    already has keeps its `path` and `tasks` there. The file's name folders of this computer, and no list is every task of the
    workspace. On an `older` platform, where no push renamed a task, a list over the same `path` is sent as written."""
    out, kept = dict(datasets), []
    for name, entry in datasets.items():
        if not isinstance(entry, dict) or _runs(entry) is None or _runs(there.get(name)) is None or not isinstance(entry.get("config"), dict):
            continue
        mine, theirs = entry["config"], portable("datasets", name, there[name]).get("config") or {}
        if older and mine.get("tasks") and mine.get("path") == theirs.get("path"):
            continue
        ours = {k: theirs[k] for k in ("path", "tasks") if k in theirs}
        out[name] = {**entry, "config": {**{k: v for k, v in mine.items() if k not in ("path", "tasks")}, **ours}}
        if any((mine.get(k) or None) != (theirs.get(k) or None) for k in ("path", "tasks")):
            kept.append(name)
    return out, kept


def plan_tasks(
    datasets: dict[str, dict], there: dict[str, dict], base: Path, remote, secrets: dict[str, str], environ: dict[str, str]
) -> tuple[Plan, dict[str, dict], dict[str, str]] | None:
    """What sends the task folders of the `harbor_tasks` entries of `datasets` (their paths from `base`, `${NAME}`s read from
    `environ`), `datasets` with those entries as the platform runs them (`path: tasks`, and its own name for each task), and
    for each it already has the tasks it gains and loses. None on a platform that takes no folder.

    A task is `<its folder>` there, or `<folder of the dataset>-<its folder>`: first the one its dataset already lists there
    (`there`, the platform's entries), then the first that is free or holds the same content. A task there is updated only
    when its dataset lists it and no other dataset that lists it wants another content."""
    out, sent, moves = Plan("tasks"), dict(datasets), {}

    def refuse(task: str, *why: str) -> None:
        said = [out.refused[task]] if task in out.refused else []  # one name may be refused in two folders
        out.refused[task] = "; ".join(said + [w for w in why if w not in "".join(said)])

    read: dict[str, tuple[Path, list[str]]] = {}
    for name, entry in datasets.items():
        config = entry.get("config") if isinstance(entry, dict) and entry.get("type") == "harbor_tasks" else None
        config = expand(config, environ, keep_unset=True) if isinstance(config, dict) else {}
        path, tasks = config.get("path"), config.get("tasks") or []
        if not isinstance(path, str) or not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            continue  # none, or one `check` refuses
        root = (base / path).resolve()
        here = sorted(p.name for p in root.iterdir() if (p / "task.toml").is_file()) if root.is_dir() else []
        if not {*here}.intersection(tasks or here) and name in there:
            if canonical("datasets", entry).get("config") == portable("datasets", name, there[name]).get("config"):
                continue  # as pulled, its folders not here: nothing of it is to send
        if not tasks and not here:
            refuse(name, f"`path: {path}` of datasets.{name} finds no task folder (one with a task.toml) at {root}")
            continue
        read[name] = root, list(dict.fromkeys(tasks or here))

    tasks_of: dict[Path, set[str]] = {}
    for root, tasks in read.values():
        tasks_of.setdefault(root, set()).update(tasks)

    def names_of(root: Path, task: str) -> list[str]:
        """The names `task` may have there; the second is not for it when it is another task of the same folder, here or only there."""
        second = f"{root.name}-{task}"
        return [n for n in (task, second) if TASK_NAME.fullmatch(n) and (n == task or not (n in tasks_of[root] or (root / n / "task.toml").is_file()))]

    names = {n for root, tasks in read.values() for t in tasks for n in names_of(root, t)}
    # Asked with no name too: a platform that takes no folder is no reason to refuse one.
    digests = remote.digests("tasks", sorted(names)) if read or out.refused else {}
    if digests is None:
        return None
    listed = {name: runs for name, entry in there.items() if (runs := _runs(entry)) is not None}
    uses: dict[Path, set[str]] = {}  # the names the datasets over one folder list on the platform
    wants: dict[str, dict[str, Path]] = {}  # dataset -> name there -> the folder here it would come from
    for name, (root, tasks) in read.items():
        uses.setdefault(root, set()).update(listed.get(name, []))
        wants[name] = {n: root / t for t in tasks for n in names_of(root, t)}

    def others(to: str, source: Path) -> bool:
        """Whether a dataset that lists `to` there would not have it from `source`: one outside this push, or over another folder."""
        return any(to in runs and (n not in wants or wants[n].get(to, source) != source) for n, runs in listed.items())

    folders: dict[Path, Folder] = {}
    taken: dict[str, str] = {}  # a name this push uses -> the digest it will have
    chosen: dict[tuple[str, str], str] = {}  # (dataset, task) -> its name there
    todo = [(name, root, task) for name, (root, tasks) in read.items() for task in tasks]
    # Those with a name there first, then by dataset: the order of the file decides nothing.
    todo.sort(key=lambda t: (uses[t[1]].isdisjoint(names_of(t[1], t[2])), t[0]))
    for name, root, task in todo:
        source = root / task
        if not TASK_NAME.fullmatch(task):
            refuse(task, f"{source} cannot be a task's name on the platform: it is at most 64 letters, digits, `-`, `_` and `.`, and starts with a letter or a digit")
            continue
        if not (source / "task.toml").is_file():
            continue  # below, once every folder here has its name
        if bad := bad_links(source):
            refuse(task, *bad)
            continue
        folder = folders.get(source) or folders.setdefault(source, _folder(source, task))
        for to in sorted(names_of(root, task), key=lambda n: n not in uses[root]):
            if to in taken:
                if taken[to] == folder.digest:
                    break
            elif to not in digests or digests[to] == folder.digest or (to in uses[root] and not others(to, source)):
                break
        else:
            refuse(
                task,
                f"the platform has another task named `{task}`, and `{root.name}-{task}` cannot be used either: it is taken by other content "
                "or run by another dataset, or is another task of the same folder, or no name of at most 64 letters, digits, `-`, `_` and `.`. "
                f"Rename the folder {source}, or, if one of the two is left from an earlier push, delete it on the platform",
            )
            continue
        chosen[name, task] = to
        if to in taken:
            continue
        taken[to] = folder.digest
        if digests.get(to) == folder.digest:
            out.same.append(to)
        elif why := refusals(folder.files, TASK_LIMITS, secrets):
            refuse(to, *why)
        elif to in digests:
            out.change[to] = _replacing(replace(folder, under=to, expected=digests[to]), remote.folder_files("tasks", to))
            out.change[to].run_by = sorted(n for n, runs in listed.items() if to in runs or not runs)
        else:
            out.add[to] = replace(folder, under=to)
    for name, root, task in todo:
        if not TASK_NAME.fullmatch(task) or (root / task / "task.toml").is_file():
            continue
        # Only there, as after a `pull`: under the name its dataset lists, else its own.
        to = next((n for n in names_of(root, task) if n in uses[root]), task)
        if to in digests or to in taken:
            chosen[name, task] = to
        else:
            refuse(task, f"datasets.{name} lists it, and it is neither a task folder at {root / task} nor a task of the platform")
    every = remote.task_names() if any(listed.get(name) == [] for name in read) else []
    for name, (_, tasks) in read.items():
        mine = [chosen[name, task] for task in tasks if (name, task) in chosen]
        sent[name] = {**datasets[name], "config": {**datasets[name]["config"], "path": "tasks", "tasks": mine}}
        if name in listed:
            had = listed[name] or every
            gains, loses = [t for t in mine if t not in had], [t for t in had if t not in mine]
            said = [f"{verb} {', '.join(which)}" for verb, which in (("gains", gains), ("no longer runs", loses)) if which]
            if not listed[name]:
                said.insert(0, "ran every task of the workspace, now only those it lists")
            if said:
                moves[name] = "; ".join(said)
    return out, sent, moves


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
