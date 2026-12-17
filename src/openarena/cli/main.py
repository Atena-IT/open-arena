# License Apache 2.0: (c) 2026 Atena-Reply

"""The `openarena` command line, on click, printed with rich.

    openarena init [DIR] [--template NAME] [--force]
    openarena check [PATH] [--configs DIR]
    openarena evaluations list [--configs DIR]
    openarena evaluations run NAME [--configs DIR] [--state-dir DIR] [--no-cache] [--batch-size N] [--json FILE]
    openarena evaluations run NAME --remote [--dry-run] [--json FILE]
    openarena runs follow NAME/N [--json FILE]
    openarena leaderboards list [--configs DIR]
    openarena leaderboards run NAME [--configs DIR] [--state-dir DIR] [--no-eol] [--json FILE]
    openarena login [--url URL] [--name NAME] [--scope read|run|manage|full] [--no-browser]
    openarena whoami
    openarena logout [--force]

`init` writes a ready-to-use workspace into DIR (the current folder by
default), laid out as the app keeps one: `configs/`, one registry per file
(models, rewards, datasets, MCP servers, A2A agents, environments,
evaluations, leaderboards), each field explained in comments and what is
optional given as commented examples; `tasks/<name>/`, Harbor task folders
(`task.toml`, `instruction.md`, `environment/`, `tests/test.sh`,
`solution/solve.sh`) that a `harbor_tasks` dataset runs; and
`environments/<name>/environment/`, an environment's build context; and,
for a coding agent, `AGENTS.md` (the guide it reads first, `CLAUDE.md`
importing it), the engine's Agent Skills in
`.agents/skills/`, a `README.md`, `.env.template` and `.gitignore`. Every
file of `templates/<NAME>/` is copied, then every `skills/openarena-*`. It refuses to overwrite a file
already there unless `--force` is given, and writes nothing in that case.

`check` validates a configs folder, or one registry file, with the engine's
strict schema and prints each problem with its line and how to fix it
(`config/check.py`).

`evaluations run` launches the evaluation saved as NAME in the `configs/`
folder (`./configs` by default): the evaluation and the entries it names
are gathered into one config (the workspace's `.env` read first, never over
a variable already set), written to `<state-dir>/<NAME>/config.yaml`,
and swept; the result lands beside it in `result.json`. A Harbor
environment's task folder (`environments/<name>/` beside `configs/`, as in
a workspace) is copied beside the config, the build context its tasks get,
and so is a `harbor_tasks` dataset's folder of tasks (`tasks/`).
Trial state stays in
that folder, so running NAME again resumes where it stopped, unless
`--no-cache` is given.

`evaluations run NAME --remote` runs the evaluation saved under NAME on the platform `login` signed in to,
with the platform's own models, datasets and keys (`remote.py`): it prints the run's id and its page there,
follows the run until it ends and prints the same results. `--dry-run` prints the plan and queues nothing.
Ctrl-C stops following, never the run, and `runs follow NAME/N` follows it again.

`leaderboards run` reads the leaderboard saved as NAME (`leaderboards.yaml`:
a scope of datasets and models, and each metric's share of the score) over
every `result.json` under the state dir, newest first per cell, and prints
the ranking the leaderboard page shows (`src/leaderboard.py`).

`login` signs this terminal in to an Open Arena platform: it prints a code, the person types it in the
platform's web app, and the terminal is handed an API key (`login.py`). `whoami` says who that is;
`logout` revokes the key and forgets it.

Run it as a tool (`uv tool install open-arena`), or with `uv run` in this project:

    uv run openarena init my-arena
    uv run openarena check my-arena/configs
    uv run openarena evaluations run smoke --configs my-arena/configs
    uv run openarena leaderboards run overall --configs my-arena/configs
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
import shutil
import socket
import webbrowser
from pathlib import Path
from urllib.parse import quote

import click
import yaml
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from openarena import login as signin
from openarena.cli.keys import keys
from openarena.config.files import load_yaml, registries
from openarena.config.tags import TagFilter, describe_tag_filter, lenient_tags

TEMPLATES = Path(__file__).parent / "templates"
# The engine's Agent Skills, one per action; `init` copies them into the workspace's `.agents/skills/`.
SKILLS = Path(__file__).parent.parent / "skills"
AGENT_SKILLS = Path(".agents") / "skills"
STATE_DIR = Path(".open-arena")

console = Console()


def templates() -> list[str]:
    """The template names, one folder each."""
    return sorted(p.name for p in TEMPLATES.iterdir() if p.is_dir())


def init(dest: Path, *, template: str = "default", force: bool = False) -> list[Path]:
    """Copy the workspace `templates/<template>/` into `dest`; the files written, in order.

    Raises `ValueError` for an unknown template, `FileExistsError` naming
    every file in the way when `force` is off.
    """
    source = TEMPLATES / template
    if not source.is_dir():
        raise ValueError(f"no template {template!r}; choose one of: {', '.join(templates())}")
    files = sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    targets = [dest / f.relative_to(source) for f in files]
    # Every openarena skill, as the workspace's own: what a coding agent working in it reads.
    skills = sorted(p for p in SKILLS.glob("openarena-*/**/*") if p.is_file() and "__pycache__" not in p.parts)
    files += skills
    targets += [dest / AGENT_SKILLS / f.relative_to(SKILLS) for f in skills]
    # A link counts as in the way even when it leads nowhere: `exists()` alone would miss it.
    taken = [t for t in targets if t.exists() or t.is_symlink()]
    if taken and not force:
        raise FileExistsError(
            f"already in {dest}: " + ", ".join(str(t.relative_to(dest)) for t in taken) + " (use --force to overwrite)"
        )
    for f, t in zip(files, targets):
        t.parent.mkdir(parents=True, exist_ok=True)
        # Replace a link, never write through it: an older init made CLAUDE.md a link to AGENTS.md.
        if t.is_symlink():
            t.unlink()
        shutil.copyfile(f, t)
        # Harbor runs a task's scripts as they are: an installed package may not have kept the bit.
        if t.suffix == ".sh":
            t.chmod(0o755)
    return targets


def load_env(workspace: Path) -> bool:
    """The workspace's `.env` (beside `configs/`) into the environment, never over a variable already set; whether there was one."""
    from dotenv import load_dotenv

    path = workspace / ".env"
    return path.is_file() and load_dotenv(path, override=False)


def _entries(path: Path) -> list[str]:
    """The entry names of a registry file, `{section: {name: ...}}`."""
    raw = load_yaml(path) or {}
    return [name for body in raw.values() if isinstance(body, dict) for name in body]


def _section(configs: Path, section: str) -> dict[str, dict]:
    """The `{name: entry}` of one registry of `configs`."""
    return {name: body or {} for name, body in registries(configs).get(section, {}).items()}


def _saved(configs: Path, section: str, name: str) -> dict:
    """One entry of a registry; `KeyError` naming the choices when it is not there."""
    entries = _section(configs, section)
    if name not in entries:
        noun = section.rstrip("s")
        raise KeyError(f"no {noun} {name!r} in {configs}; choose one of: {', '.join(sorted(entries)) or '(none)'}")
    return entries[name]


def _tagged(configs: Path, scope: TagFilter) -> list[str]:
    """The datasets of `configs` passing a leaderboard's tag scope, read from their tags now."""
    try:
        datasets = _section(configs, "datasets")
    except FileNotFoundError:
        return []
    return [name for name, entry in datasets.items() if scope.matches(_tags_of(entry))]


def _tags_of(entry: dict) -> list[str]:
    """An entry's tags as the schema reads them; a `tags:` that is not a list (refused by `check`) is none."""
    tags = entry.get("tags")
    return lenient_tags(tags) if isinstance(tags, list) else []


def _scope_line(scope: dict) -> str:
    tags = TagFilter.model_validate(scope)
    return describe_tag_filter(tags.include, tags.exclude)


def finished_runs(state_dir: Path) -> list[dict]:
    """Every run under `state_dir` with a `result.json`, newest first, as `leaderboard.board` reads them."""
    runs = []
    for result_path in state_dir.glob("*/result.json"):
        config_path = result_path.with_name("config.yaml")
        config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
        models = (config or {}).get("models") or {}
        runs.append(
            {
                "id": result_path.parent.name,
                "mtime": result_path.stat().st_mtime,
                "result": json.loads(result_path.read_text()),
                "model_ids": {n: m["model"] for n, m in models.items() if isinstance(m, dict) and "model" in m},
            }
        )
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def _progress(event: dict) -> None:
    kind = event.get("event")
    if kind == "run_start":
        console.print(f"Running [bold]{event.get('name', '')}[/] ({event.get('config', '')})")
    elif kind == "dataset_start":
        console.print(f"[bold]{event.get('dataset', '')}[/]")
    elif kind == "cell_start":
        console.print(f"  [cyan]{event.get('model', '')}[/] running…")
    elif kind == "cell_end":
        metrics = event.get("metrics") or {}
        shown = ", ".join(f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float)))
        console.print(f"  [cyan]{event.get('model', '')}[/] done {shown}")
    elif kind == "dataset_end":
        # Why a cell failed, said where it happened: a key, a model server, a template.
        for model, error in (event.get("errors") or {}).items():
            console.print(f"  [cyan]{model}[/] [red]failed[/]: {escape(str(error))}", soft_wrap=True)


def _safe(value) -> str:
    """Something a platform sent, as it may be printed: one plain line (`login.plain`), no Rich markup."""
    return escape(signin.plain(value))


def _value(value) -> str:
    """A metric value as the table shows it: four decimals for a number, a dash for none, the platform's text otherwise."""
    if value is None:
        return "—"
    return f"{value:.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else _safe(value)


def _results(result: dict) -> None:
    """One table per dataset: a row per model, a column per metric."""
    metrics = result["meta"]["metrics"]
    for dataset in result["meta"]["datasets"]:
        table = Table(title=_safe(dataset))
        table.add_column("model", style="cyan")
        for metric in metrics:
            table.add_column(_safe(metric), justify="right")
        for model in result["meta"]["models"]:
            cells = {r["metric"]: r for r in result["rows"] if r["dataset"] == dataset and r["model"] == model}
            values = [cells.get(m, {}).get("value") for m in metrics]
            table.add_row(_safe(model), *(_value(v) for v in values))
        console.print(table)


def _finish(result: dict, json_out: Path | None, unfinished: list[tuple[str, str]] = ()) -> None:
    """Print the results, write `--json`, and exit 1 when a cell gave no score (`unfinished`: the cells a platform run left)."""
    _results(result)
    if json_out is not None:
        _write_json(json_out, result)
    # The scores are written either way; a cell that gave none makes the run fail, so a script or CI sees it.
    failed = sorted({(r["model"], r["dataset"]) for r in result["rows"] if str(r.get("status")) in ("FAILED", "INVALID")} | set(unfinished))
    if failed:
        console.print(f"[red]{len(failed)} cell(s) failed[/]: " + ", ".join(_safe(f"{m} × {d}") for m, d in failed))
        raise SystemExit(1)


def _fmt(value: float) -> str:
    """Four decimals, as the results table has; a whole count (days, tokens) as one, never a reward's 0 or 1."""
    if value == int(value) and abs(value) >= 2:
        return f"{int(value):,}"
    return f"{value:.4f}"


def _ranking(name: str, leaderboard: dict, ranking: dict) -> None:
    """The ranked table, then the models in scope that could not be ranked and why."""
    from openarena.leaderboard import whole_shares

    title = leaderboard.get("title") or name
    console.print(f"[bold]{title}[/]" + (f" — {leaderboard['description']}" if leaderboard.get("description") else ""))
    console.print(f"Datasets: {', '.join(ranking['datasets']) or '(none)'}")
    console.print("Shares: " + ", ".join(f"{m} {share}%" for m, share in whole_shares(ranking["shares"]).items()))
    table = Table()
    table.add_column("#", justify="right")
    table.add_column("model", style="cyan")
    table.add_column("score", justify="right", style="bold")
    for axis in ranking["axes"]:
        arrow = "↑" if axis["direction"] == "max" else "↓"
        table.add_column(f"{axis['name']} {arrow}", justify="right")
    table.add_column("frontier", justify="center")
    for row in ranking["rows"]:
        table.add_row(
            str(row["rank"]),
            row["model"],
            f"{row['score']:.4f}",
            *(_fmt(row["values"][a["name"]]) for a in ranking["axes"]),
            "★" if row["on_frontier"] else "",
        )
    console.print(table)
    for model in ranking["skipped"]:
        reasons = [
            f"not scored on {g['dataset']}" if g["missing"] is None else f"{g['dataset']} lacks {', '.join(g['missing'])}"
            for g in ranking["gaps"].get(model, [])
        ]
        console.print(f"[yellow]Not ranked[/] {model}: {'; '.join(reasons) or 'not scored in scope'}")
    for out in ranking.get("excluded") or []:
        broken = "; ".join(f"{b['metric']} {'at most' if b['op'] == 'lte' else 'at least'} {b['value']:g}" for b in out["failed"])
        console.print(f"[yellow]Over budget[/] {out['model']}: {broken}")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    console.print(f"Wrote [bold]{path}[/]")


configs_option = click.option(
    "--configs",
    default="configs",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="The configs folder the entries are saved in.",
)
state_dir_option = click.option(
    "--state-dir",
    default=str(STATE_DIR),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Where runs keep their config, trial state and result, one folder per evaluation.",
)
workspace_option = click.option(
    "--workspace",
    metavar="NAME",
    help=f"With --remote or on the platform: the workspace to use [default: ${signin.ENV_WORKSPACE}, else the one `openarena login --workspace` kept, else `default`].",
)


def _listing(configs: Path, section: str, columns: list[str], *, scopes: tuple[str, ...] = ()) -> None:
    """One row per entry of `section`; an empty list in a `scopes` column reads as `all`, as a saved scope means."""
    try:
        entries = _section(configs, section)
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from None
    table = Table()
    table.add_column("name", style="cyan")
    for column in columns:
        table.add_column(column)
    for name, entry in entries.items():
        cells = []
        for column in columns:
            value = entry.get(column)
            if column == "datasets" and isinstance(entry.get("dataset_tags"), dict):
                try:
                    cells.append(f"tagged {_scope_line(entry['dataset_tags'])}")
                except ValueError:
                    cells.append(f"tagged {entry['dataset_tags']} [red](does not read)[/]")
            elif column in scopes and not value:
                cells.append("[dim]all[/]")
            elif isinstance(value, list):
                cells.append(", ".join(map(str, value)))
            else:
                cells.append(str(value or ""))
        table.add_row(name, *cells)
    console.print(table)


@click.group()
def cli() -> None:
    """Open arena: evaluate models on datasets, and rank them on leaderboards."""


def _report(report) -> None:
    """One file's check: a line when it is clean, else each problem with where it is, what is wrong and how to fix it."""

    noun = report.section.rstrip("s").replace("_", " ")
    count = f"{len(report.names)} {noun}{'' if len(report.names) == 1 else 's'}"
    if not report.problems:
        console.print(f"[green]✓[/] {escape(str(report.path))}: {count}, no problems")
        return
    errors, warnings = len(report.errors), len(report.warnings)
    tally = [f"{n} {word}{'' if n == 1 else 's'}" for n, word in ((errors, "error"), (warnings, "warning")) if n]
    mark = "[red]✗[/]" if errors else "[yellow]![/]"
    # A file named after no registry holds none: only its problems are counted.
    said = ", ".join(tally) if report.section == "registry" else f"{count}, {', '.join(tally)}"
    console.print(f"{mark} {escape(str(report.path))}: {said}")
    pad = " " * 11
    for problem in report.problems:
        level = "[red]error  [/]" if problem.level == "error" else "[yellow]warning[/]"
        line = f"line {problem.line}  " if problem.line else ""
        console.print()
        console.print(f"  {level}  [dim]{line}[/][cyan]{escape(problem.where)}[/]", soft_wrap=True)
        console.print(f"{pad}{escape(problem.message)}", soft_wrap=True)
        if problem.fix:
            first, *rest = problem.fix.split("\n")
            console.print(f"     [green]fix[/]   {escape(first)}", soft_wrap=True)
            for more in rest:
                console.print(f"{pad}  {escape(more)}", soft_wrap=True, highlight=False)
    console.print()


# Every registry a `configs/` folder holds: its command name, what it is, the columns `list` shows.
REGISTRIES = {
    "models": ("models", "Models: the litellm id each name calls, and its params.", ["model", "type", "description"], ()),
    "rewards": ("rewards", "Rewards: a catalog reward, its kwargs, which way is better.", ["type", "direction", "description"], ()),
    "datasets": ("datasets", "Datasets: a provider, the Jinja templates over its rows, the reward that scores it.", ["type", "reward", "description"], ()),
    "mcp_servers": ("mcp-servers", "MCP servers: the tool servers agent datasets call.", ["transport", "command", "url"], ()),
    "a2a_agents": ("a2a-agents", "A2A agents: the remote agents an a2a sweep compares.", ["url", "description"], ()),
    "environments": ("environments", "Environments: the Harbor sandboxes a task's agent works in.", ["docker_image", "cpus", "memory_mb", "network_mode"], ()),
    "evaluations": ("evaluations", "Saved sweeps: every listed model on every listed dataset.", ["language_models", "datasets", "description"], ()),
    "leaderboards": (
        "leaderboards",
        "Saved ways of ranking the scores of finished runs.",
        ["title", "datasets", "models", "description"],
        ("datasets", "models"),
    ),
}


def _registry_group(section: str) -> click.Group:
    """`openarena <registry>` with its `list`; a registry's own commands are added to what this returns."""
    command, about, columns, scopes = REGISTRIES[section]
    group = click.Group(command, help=about)

    @group.command("list")
    @configs_option
    def list_command(configs: Path) -> None:
        _listing(configs, section, columns, scopes=scopes)

    list_command.help = f"List the {command.replace('-', ' ')} saved in the configs folder."

    cli.add_command(group)
    return group


@cli.command("init")
@click.argument("dest", default=".", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--template",
    default="default",
    show_default=True,
    type=click.Choice(templates()),
    help="The template to start from.",
)
@click.option("--force", is_flag=True, help="Overwrite files already there.")
def init_command(dest: Path, template: str, force: bool) -> None:
    """Write a ready-to-use workspace into DEST (default: here): configs/, tasks/ and environments/."""
    try:
        written = init(dest, template=template, force=force)
    except FileExistsError as e:
        raise click.ClickException(str(e)) from None

    console.print(f"Wrote [bold]{dest}[/] from the [cyan]{template}[/] template:")
    table = Table()
    table.add_column("file", style="green")
    table.add_column("entries")
    skills = sorted({p.relative_to(dest / AGENT_SKILLS).parts[0] for p in written if p.is_relative_to(dest / AGENT_SKILLS)})
    for path in written:
        if path.is_relative_to(dest / AGENT_SKILLS):
            continue
        entries = _entries(path) if path.parent.name == "configs" and path.suffix == ".yaml" else []
        table.add_row(str(path.relative_to(dest)), ", ".join(entries))
    if skills:
        table.add_row(f"{AGENT_SKILLS}/", f"{len(skills)} skills: " + ", ".join(s.removeprefix("openarena-") for s in skills))
    console.print(table)

    steps = Text()
    commands = ([f"cd {dest}"] if dest.resolve() != Path.cwd() else []) + [
        "cp .env.template .env      # the keys your models need",
        "openarena check configs",
        "openarena evaluations run smoke",
    ]
    for i, command in enumerate(commands):
        steps.append(("\n" if i else "") + "$ ", style="bold cyan")
        steps.append(command, style="bold")
    console.print(Panel(steps, title="Next steps", title_align="left", border_style="cyan", padding=(1, 2), expand=False))
    console.print("Then start your coding agent (Claude Code, Codex, Cursor, ...) in the folder: AGENTS.md and .agents/skills/ guide it.")


for _section_name in REGISTRIES:
    _registry_group(_section_name)
evaluations = cli.commands["evaluations"]
leaderboards = cli.commands["leaderboards"]


@cli.command("check")
@click.argument("path", default="configs", type=click.Path(path_type=Path))
@click.option(
    "--configs",
    type=click.Path(file_okay=False, path_type=Path),
    help="For a file: the folder whose registries its references are checked against (default: the file's own).",
)
def check_command(path: Path, configs: Path | None) -> None:
    """Check PATH: a configs folder, every registry file in it (default: ./configs), or one registry file.

    Each problem is printed with its line, what is wrong and how to fix the
    YAML. A file's registry is read off its name only (`datasets.yaml`); a
    file with any other name is an error. Exits 1 on an error.
    """
    from openarena.config.check import check_file, check_folder

    if path.is_dir():
        reports = check_folder(path)
        if not reports:
            raise click.ClickException(f"no registry files in {path}; write some with `openarena init`")
    elif path.is_file():
        reports = [check_file(path, beside=configs)]
    else:
        raise click.ClickException(f"nothing at {path}; pass a configs folder or a registry file")
    for report in reports:
        _report(report)
    if any(r.errors for r in reports):
        raise SystemExit(1)


@evaluations.command("run")
@click.argument("name")
@configs_option
@state_dir_option
@click.option("--no-cache", is_flag=True, help="Start over instead of resuming a previous run.")
@click.option("--batch-size", type=click.IntRange(min=1), help="Override the evaluation's batch size.")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), help="Also write the result as JSON.")
@click.option("-v", "--verbose", count=True, help="Show progress (-v bar, -vv per batch).")
@click.option("--remote", is_flag=True, help="Run it on the platform you signed in to (`openarena login`), as it is saved there.")
@click.option("--dry-run", is_flag=True, help="With --remote: print what would run and its estimated cost, and queue nothing.")
@workspace_option
def evaluations_run(
    name: str,
    configs: Path,
    state_dir: Path,
    no_cache: bool,
    batch_size: int | None,
    json_out: Path | None,
    verbose: int,
    remote: bool,
    dry_run: bool,
    workspace: str | None,
) -> None:
    """Run the evaluation saved as NAME."""
    from openarena.executors import LocalExecutor, Refused

    if dry_run and not remote:
        raise click.UsageError("--dry-run goes with --remote: a local run has no plan to print.")
    if workspace is not None and not remote:
        raise click.UsageError("--workspace goes with --remote: a local run uses the folder given by --configs.")
    if remote:
        if no_cache or batch_size is not None:
            raise click.UsageError("--no-cache and --batch-size are for a local run: the platform runs the evaluation as it is saved.")
        return _run_remote(name, dry_run=dry_run, json_out=json_out, workspace=workspace)
    # The workspace's keys and endpoints, before anything reads them (a provider client, tracing).
    if load_env(configs.parent):
        console.print(f"Read [bold]{configs.parent / '.env'}[/]")
    try:
        result = LocalExecutor(configs, state_dir, no_cache=no_cache, verbose=verbose).run(
            name, batch_size=batch_size, on_event=_progress
        )
    except Refused as e:
        raise click.ClickException(str(e)) from None
    _finish(result, json_out)


def _in_workspace(event: dict) -> str:
    """What follows a run's address when the run is in a workspace the web app may not be showing; the name is one the
    platform's rule allows (`login.clean_workspace`)."""
    workspace = event.get("workspace")
    if not workspace or workspace == signin.DEFAULT_WORKSPACE:
        return ""
    return f" (workspace [bold]{escape(workspace)}[/]: choose it in the web app's sidebar to see the page)"


def _remote_progress(event: dict) -> None:
    """What a run on the platform reports as it goes: `RemoteExecutor`'s events, already stripped of control characters."""
    kind = event.get("event")
    cell = f"[cyan]{escape(event.get('model', ''))}[/] × [bold]{escape(event.get('dataset', ''))}[/]"
    if kind == "run_queued":
        said = "Already queued by an earlier try of this command" if event["replayed"] else "Queued"
        console.print(f"{said}: [bold]{escape(event['id'])}[/] at {escape(event['link'])}{_in_workspace(event)}", soft_wrap=True)
        console.print(f"Following it. Ctrl-C stops following, not the run: `{escape(event['again'])}` follows it again.", soft_wrap=True)
    elif kind == "run_following":
        console.print(f"Following [bold]{escape(event['id'])}[/] at {escape(event['link'])}{_in_workspace(event)}. Ctrl-C stops following, not the run.", soft_wrap=True)
    elif kind == "key_reused":
        console.print("[yellow]The last try of this command got no answer from the platform. Asking again with the same key, so it makes at most one run.[/]", soft_wrap=True)
    elif kind == "connection_lost":
        again = f"trying again ({event['attempt']}/{event['of']})"
        if event["attempt"] == 1:
            console.print(f"[yellow]Connection to the platform lost ({escape(event['why'])}), {again}. The run goes on there.[/]", soft_wrap=True)
        else:
            console.print(f"[yellow]Still no answer, {again}.[/]")
    elif kind == "connection_back":
        console.print("[green]Connection to the platform is back.[/]")
    elif kind == "cell_start":
        console.print(f"  {cell} running…")
    elif kind == "cell_end":
        shown = ", ".join(f"{k} {v:.4f}" for k, v in (event.get("metrics") or {}).items())
        console.print(f"  {cell} done {shown}")
    elif kind == "cell_failed":
        console.print(f"  {cell} [red]failed[/]: {escape(event['error'])}", soft_wrap=True)


def _price(value) -> str:
    return f"${value:g}" if isinstance(value, (int, float)) else "—"


def _plan(plan: dict) -> None:
    """The platform's dry run: what would be run, what each name calls, and what it would cost."""
    where = "the evaluation saved there" if plan.get("source") == "saved" else "the request"
    console.print(f"Would run [bold]{_safe(plan.get('evaluation', ''))}[/] ({where}): {_safe(plan.get('cells', '?'))} cell(s). Nothing was queued.")
    models = Table(title="models")
    for column in ("name", "model id", "type", "input $/M tokens", "output $/M tokens"):
        models.add_column(column)
    for m in plan.get("models") or []:
        models.add_row(
            _safe(m.get("name", "")),
            _safe(m.get("model_id") or "—"),
            _safe(m.get("type") or "—"),
            _price(m.get("input_price")),
            _price(m.get("output_price")),
        )
    console.print(models)
    datasets = Table(title="datasets")
    for column in ("name", "type", "rows", "reward"):
        datasets.add_column(column)
    for d in plan.get("datasets") or []:
        datasets.add_row(_safe(d.get("name", "")), _safe(d.get("type", "")), _safe(d.get("rows") if d.get("rows") is not None else "—"), _safe(d.get("reward") or "—"))
    console.print(datasets)
    if plan.get("harnesses"):
        console.print("Harnesses: " + _safe(", ".join(map(str, plan["harnesses"]))))
    estimate = plan.get("estimate") or {}
    usd, unknown = estimate.get("usd"), len(estimate.get("unknown_cells") or [])
    line = f"Estimated cost: ${usd:.4f}" if isinstance(usd, (int, float)) else "Estimated cost: unknown"
    if estimate.get("basis"):
        line += f" ({_safe(estimate['basis'])})"
    if unknown:
        line += f"; {unknown} cell(s) have no earlier run to size from"
    console.print(line, soft_wrap=True)


def _warn_expiry(credentials: signin.Credentials) -> None:
    """A saved API key that expires within a day is warned about before a run starts: it may not outlast the run."""
    when = signin.expires_within(credentials, timedelta(hours=24))
    if when:
        console.print(
            f"[yellow]This API key expires {when:%Y-%m-%d %H:%M} UTC: a run that outlasts it cannot be followed. "
            "Sign in again with `openarena login` first, or follow the run later with `openarena runs follow`.[/]",
            soft_wrap=True,
        )


def _on_platform(action, workspace: str | None = None):
    """`(remote, what action(remote) returns)`, for the signed-in platform and the workspace `workspace` (the flag) or the
    environment or the sign-in chooses: its refusals and failures as one `Error:` line
    (exit 1), Ctrl-C as what is left to do about the run (exit 130)."""
    from openarena.executors import Refused
    from openarena.remote import RemoteExecutor

    remote = None
    try:
        credentials = signin.current()
        if credentials is None:
            raise click.ClickException("not signed in; run `openarena login`")
        _warn_expiry(credentials)
        remote = RemoteExecutor(credentials, signin.choose_workspace(workspace, credentials.workspace)[0])
        return remote, action(remote)
    except (Refused, signin.LoginError) as e:
        raise click.ClickException(str(e)) from None
    except KeyboardInterrupt:
        console.print()
        if remote is not None and remote.link:
            console.print(
                f"Stopped following. The run is not stopped: it goes on at {escape(remote.link)}. Follow it again with "
                f"{escape(remote.again)}, or open that page; running `evaluations run` again would start another run.",
                soft_wrap=True,
            )
        elif remote is not None and remote.unconfirmed:
            console.print(
                "Stopped before the platform answered, so a run may have been queued. Run the same command again within "
                "15 minutes: it asks again with the same key, so you get that run, never a second one.",
                soft_wrap=True,
            )
        raise SystemExit(130) from None


def _run_remote(name: str, *, dry_run: bool, json_out: Path | None, workspace: str | None) -> None:
    """`evaluations run --remote`: the credentials `whoami` uses, the run on the platform, the results as a local run prints them."""
    if dry_run:
        _, plan = _on_platform(lambda remote: remote.plan(name), workspace)
        _plan(plan)
        if json_out is not None:
            _write_json(json_out, plan)
        return
    remote, result = _on_platform(lambda remote: remote.run(name, on_event=_remote_progress), workspace)
    _finish(result, json_out, remote.unfinished)


@cli.group("runs")
def runs() -> None:
    """Runs on the platform you signed in to."""


@runs.command("follow")
@click.argument("run", metavar="NAME/N")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), help="Also write the result as JSON.")
@workspace_option
def runs_follow(run: str, json_out: Path | None, workspace: str | None) -> None:
    """Follow the run NAME/N on the platform until it ends, as `evaluations run --remote` does (a finished one prints its results)."""
    name, _, number = run.rpartition("/")
    if not name or not number.isdecimal() or int(number) < 1:
        raise click.UsageError(f"{run!r} is not a run: write it as NAME/N, like smoke/3 (the platform prints it when it queues one).")
    remote, result = _on_platform(lambda remote: remote.follow(name, int(number), on_event=_remote_progress), workspace)
    _finish(result, json_out, remote.unfinished)


@cli.command("workspaces")
@workspace_option
def workspaces_command(workspace: str | None) -> None:
    """List the workspaces of your organisation on the platform you signed in to, and mark the one commands use."""
    from openarena.remote import no_workspace

    remote, listed = _on_platform(lambda remote: remote.workspaces(), workspace)
    table = Table(title="workspaces")
    for column in ("", "name", "datasets", "models", "evaluations", "runs"):
        table.add_column(column, justify="left" if column in ("", "name") else "right")
    names = []
    for w in listed:
        names.append(w["name"])
        counts = (str(w[k]) if isinstance(w.get(k), int) else "—" for k in ("datasets", "models", "evaluations", "runs"))
        table.add_row("→" if w["name"] == remote.workspace else "", _safe(w["name"]), *counts)
    console.print(table)
    if remote.workspace in names:
        console.print(f"Commands use [bold]{escape(remote.workspace)}[/] (→). Choose another with --workspace, {signin.ENV_WORKSPACE}, or `openarena login --workspace`.", soft_wrap=True)
    else:
        console.print(f"[yellow]{escape(no_workspace(remote.workspace, remote.credentials.url))}[/]", soft_wrap=True)


@leaderboards.command("run")
@click.argument("name")
@configs_option
@state_dir_option
@click.option("--no-eol", is_flag=True, help="Leave out time to end of life, which looks dates up online.")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), help="Also write the ranking as JSON.")
def leaderboards_run(name: str, configs: Path, state_dir: Path, no_eol: bool, json_out: Path | None) -> None:
    """Rank the models on the leaderboard saved as NAME, from the finished runs."""
    from openarena import leaderboard as lb

    try:
        saved = _saved(configs, "leaderboards", name)
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from None
    except KeyError as e:
        raise click.ClickException(e.args[0]) from None
    # Validated as `openarena check` validates it: a budget or a share the schema refuses is never ranked by.
    from openarena.config.check import check_registry

    errors = check_registry("leaderboards", {name: saved}).errors
    if errors:
        said = "\n".join(f"  {p.where}: {p.message}" + ("\n    fix: " + p.fix.replace("\n", "\n         ") if p.fix else "") for p in errors)
        raise click.ClickException(
            f"the leaderboard {name!r} does not validate:\n{said}\nsee each problem with its line: `openarena check {configs / 'leaderboards.yaml'}`"
        )
    datasets = saved.get("datasets") or None
    if saved.get("dataset_tags"):
        datasets = _tagged(configs, TagFilter.model_validate(saved["dataset_tags"]))
        if not datasets:
            raise click.ClickException(
                f"no dataset of {configs / 'datasets.yaml'} passes the leaderboard's tag scope ({_scope_line(saved['dataset_tags'])}); "
                "tag the datasets, or change `dataset_tags`"
            )
    runs = finished_runs(state_dir)
    if not runs:
        raise click.ClickException(f"no finished runs under {state_dir}; run one with `openarena evaluations run`")
    data = lb.board(runs, eol=not no_eol)
    ranking = lb.rank(
        data,
        datasets=datasets,
        models=saved.get("models") or None,
        shares=saved.get("shares") or None,
        budgets=saved.get("budgets") or None,
        group_shares=saved.get("group_shares") or None,
        dataset_shares=saved.get("dataset_shares") or None,
    )
    _ranking(name, saved, ranking)
    if json_out is not None:
        _write_json(json_out, {"leaderboard": {"name": name, **saved}, **ranking})


def _print_scope(credentials: signin.Credentials, scopes: list[str] | None) -> None:
    name = signin.scope_name(scopes, {} if scopes is None else signin.presets(credentials))
    if name == "full":
        console.print("The API key has no limit of its own: it may do whatever you may.")
    else:
        console.print(f"The API key is limited to [bold]{escape(name)}[/].")


@cli.command("login")
@click.option("--url", envvar="OPENARENA_URL", help="The platform's web app, e.g. https://arena.example.com [default: the last one signed in to].")
@click.option("--name", help="What the API key is called on the platform [default: openarena on <this host>].")
@click.option(
    "--scope",
    type=click.Choice(signin.SCOPES),
    default=signin.DEFAULT_SCOPE,
    show_default=True,
    help="What to ask the API key be limited to: the person approving decides.",
)
@click.option("--no-browser", is_flag=True, help="Print the address to open instead of opening it.")
@click.option("--workspace", metavar="NAME", help="The workspace commands use when they name none, kept with the sign-in (`default` clears it) [default: the one kept now, if you sign in to the same platform].")
def login_command(url: str | None, name: str | None, scope: str, no_browser: bool, workspace: str | None) -> None:
    """Sign in to an Open Arena platform: type a code in its web app, and this terminal is handed an API key."""
    saved = signin.load()
    try:
        # Checked before the sign-in, so a typo is not found after a code was typed.
        kept = signin.clean_workspace(workspace, "--workspace") if workspace else None
        url = signin.clean_url(url or (saved.url if saved else None) or click.prompt("The platform's web app address"))
        if kept is None and saved and saved.url == url:
            kept = saved.workspace  # signing in again keeps the choice made before
        if kept == signin.DEFAULT_WORKSPACE:
            kept = None
        started = signin.start(url, name or f"openarena on {socket.gethostname()}", scope)
        code = started["user_code"]
        link = f"{url}/device?code={quote(code)}"
        console.print(f"Open [bold]{escape(link)}[/] and type the code [bold cyan]{escape(code)}[/].")
        if not no_browser:
            webbrowser.open(link)
        console.print("Waiting for your approval (Ctrl-C to stop)...")
        token = signin.wait(url, started)
    except signin.LoginError as e:
        raise click.ClickException(str(e)) from None
    who = token.get("email") or token.get("user_name")
    organisation = (token.get("tenant") or {}).get("slug")
    where = signin.save(signin.Credentials(url, token["secret"], token.get("expires_at"), who, organisation, kept))
    console.print(f"Signed in to [bold]{escape(url)}[/] as {escape(who or 'you')} in {escape(organisation or 'the arena')}.")
    console.print(f"The API key is in {escape(str(where))}; `openarena logout` revokes it.")
    if kept:
        console.print(f"Commands use workspace [bold]{escape(kept)}[/] unless they name another (--workspace, {signin.ENV_WORKSPACE}).")
    if "scopes" in token:  # a platform before scopes does not say
        _print_scope(signin.Credentials(url, token["secret"]), token["scopes"])
    # Signing in again replaces the token on this machine: the one it replaces is no use to anyone.
    if saved and saved.url == url and saved.token != token["secret"]:
        try:
            signin.revoke(saved)
        except signin.LoginError as e:
            console.print(f"[yellow]{escape(str(e))} Revoke the old one from your Profile on the platform.[/]")


@cli.command("whoami")
def whoami_command() -> None:
    """Say who this terminal is signed in as, and to which platform."""
    try:
        credentials = signin.current()
        if credentials is None:
            raise click.ClickException("not signed in; run `openarena login`")
        signin.choose_workspace(None, credentials.workspace)  # a bad name is said before anything is asked of the platform
        me = signin.who(credentials)
    except signin.LoginError as e:
        raise click.ClickException(str(e)) from None
    name = me.get("name") or me["actor"]["label"]
    console.print(f"[bold]{escape(name)}[/] ({escape(me.get('email') or 'no email')}) in [bold]{escape(me['tenant']['slug'])}[/] on {escape(credentials.url)}")
    if "scopes" in me:  # a platform before scopes does not say
        _print_scope(credentials, me["scopes"])
    chosen, where = signin.choose_workspace(None, credentials.workspace)
    console.print(
        f"Commands use workspace [bold]{escape(chosen)}[/]"
        + {"env": f" (from {signin.ENV_WORKSPACE})", "saved": " (kept by `openarena login --workspace`)", "default": " (none chosen)"}.get(where, "")
        + ". `openarena workspaces` lists them."
    )
    if credentials.expires_at:
        console.print(f"The API key expires {escape(credentials.expires_at)}.")


@cli.command("logout")
@click.option("--force", is_flag=True, help="Forget the sign-in here even when the platform could not revoke the API key.")
def logout_command(force: bool) -> None:
    """Revoke the saved API key on the platform and forget it."""
    saved = signin.load()
    if saved is None:
        console.print("Not signed in.")
        return
    try:
        signin.revoke(saved)
    except signin.LoginError as e:
        if not force:
            # Kept, so the revoke can be tried again: a forgotten token is one nobody can name.
            raise click.ClickException(
                f"{e} The sign-in is still saved; try again, or `openarena logout --force` to forget it here and revoke it from your Profile on the platform."
            ) from None
        console.print(f"[yellow]{escape(str(e))} Forgotten here anyway; revoke the API key from your Profile on the platform.[/]")
    signin.delete_saved()
    console.print("Signed out.")
    if os.environ.get(signin.ENV_API_KEY):
        console.print(f"[yellow]{signin.ENV_API_KEY} is still set in this shell.[/]")


cli.add_command(keys)


if __name__ == "__main__":
    cli()
