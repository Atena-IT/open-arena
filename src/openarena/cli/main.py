# License Apache 2.0: (c) 2026 Atena-Reply

"""The `openarena` command line, on click, printed with rich.

    openarena init [DIR] [--template NAME] [--force]
    openarena check [PATH] [--configs DIR]
    openarena models|rewards|datasets|mcp-servers|a2a-agents|environments|evaluations|leaderboards list [--configs DIR | --remote [--workspace NAME]] [--json FILE]
    openarena evaluations run NAME [--configs DIR] [--state-dir DIR] [--no-cache] [--batch-size N] [--json FILE]
    openarena evaluations run NAME --remote [--dry-run] [--json FILE]
    openarena runs follow NAME/N [--json FILE]
    openarena runs list [EVALUATION] [--limit N] [--json FILE] [--workspace NAME]
    openarena runs show NAME/N [--json FILE] [--workspace NAME]
    openarena runs cancel NAME/N [--yes] [--workspace NAME]
    openarena leaderboards show NAME [--json FILE] [--verbose] [--workspace NAME]
    openarena pull [DEST] [--force] [--workspace NAME]
    openarena push [PATH] [--prune] [--dry-run] [--yes] [--workspace NAME]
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

`<registry> list --remote`, `runs list|show|cancel` and `leaderboards show` read what the platform `login` signed in to holds
(`remote.py`, in the workspace `--workspace` chooses): a table for people, `--json FILE` for the platform's own answer.

`pull` writes the platform's registries as the YAML of a configs folder, and `push` sends the changes of a configs folder
back, entry by entry, through the platform's own registry endpoints so a member's permissions decide what goes (`sync.py`).
Secrets are written, and sent, as `${NAME}` references only. `push` also sends the task folders of `harbor_tasks` datasets
and the build files of environments, each as one zip.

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

import contextlib
import json
import os
from collections import Counter
from datetime import timedelta
import shutil
import socket
import sys
import traceback
import webbrowser
from pathlib import Path
from urllib.parse import quote

import click
import yaml
from rich.console import Console
from rich.filesize import decimal
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from openarena import login as signin
from openarena.cli.keys import keys
from openarena.config.files import load_yaml, registries
from openarena.config.tags import TagFilter, describe_tag_filter, lenient_tags
from openarena.redaction import clean_error

TEMPLATES = Path(__file__).parent / "templates"
# The engine's Agent Skills, one per action; `init` copies them into the workspace's `.agents/skills/`.
SKILLS = Path(__file__).parent.parent / "skills"
AGENT_SKILLS = Path(".agents") / "skills"
STATE_DIR = Path(".open-arena")

console = Console()
# mlflow prints a hint for coding agents on import, and the engine imports it: keep it off the command line.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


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
        config = {}
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as stream:  # from the open file, so an error names it
                config = yaml.safe_load(stream)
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


def _kind(name) -> str:
    """What a metric measures, from its name: the one place that decides how its values are written."""
    n = str(name).lower()
    if n.endswith("_ms"):
        return "ms"
    if "per_second" in n or "throughput" in n:
        return "rate"
    if n.endswith("cost"):
        return "money"
    if "time_to_" in n:  # before "token": `time_to_first_token` is a time, and a short one
        return "short seconds"
    if "token" in n:
        return "count"
    if "latency" in n:
        return "seconds"
    return "score"


def _label(name) -> str:
    """A metric's column heading: its name with spaces, which a narrow table can wrap."""
    return _safe(str(name).replace("_", " "))


def _column(name, values: list, *, ints: bool = False) -> list[str]:
    """One metric's values written alike: tokens and rates as whole numbers with separators, cost as `$0.1806`,
    latency with its unit, anything else four decimals (a column of whole numbers, as a count of days, whole)."""
    kind = _kind(name)
    numbers = [v for v in values if _number(v)]
    whole = kind == "score" and bool(numbers) and all(v == int(v) and abs(v) >= 2 for v in numbers)
    # `ints`: rows of a shape no table knows, where a whole number a platform sent as one (a rank) stays one.
    whole = whole or (ints and kind == "score" and bool(numbers) and all(isinstance(v, int) for v in numbers))

    def one(v) -> str:
        if v is None:
            return "—"
        if not _number(v):
            return _safe(v)
        if kind == "money":
            return _money(v)
        if kind == "ms":
            return f"{v:,.0f} ms"
        if kind == "short seconds":
            return f"{v:,.2f} s"
        if kind == "seconds":
            return f"{v:,.1f} s"
        if kind in ("count", "rate") or whole:
            return f"{v:,.0f}"
        return f"{v:.4f}"

    return [one(v) for v in values]


def _results(result: dict, total: float | None = None) -> None:
    """One table per dataset: a row per model, a column per metric, then what the run cost in all (`total`, else what
    the cost metrics of the rows add up to)."""
    from openarena.leaderboard import measured_value
    from openarena.remote import COST_METRICS

    metrics = result["meta"]["metrics"]
    models = result["meta"]["models"]
    for dataset in result["meta"]["datasets"]:
        table = Table(title=_safe(dataset))
        table.add_column("model", style="cyan", no_wrap=True)
        for metric in metrics:
            table.add_column(_label(metric), justify="right")
        found = {(r["model"], r["metric"]): measured_value(r["metric"], r.get("value")) for r in result["rows"] if r["dataset"] == dataset}
        columns = [_column(m, [found.get((model, m)) for model in models]) for m in metrics]
        for i, model in enumerate(models):
            table.add_row(_safe(model), *(column[i] for column in columns))
        console.print(table)
    if total is None:
        costs = [r["value"] for r in result["rows"] if r["metric"] in COST_METRICS and _number(r.get("value"))]
        total = sum(costs) if costs else None
    if total is not None:
        console.print(f"Total cost: [bold]{_money(total)}[/]")


def _partial_costs(result: dict, trials: Path) -> None:
    """Say which cells cost at least what their row shows: a Harbor trial of theirs, in the run's `trials`, is `partial`."""
    last = {}
    for text in trials.read_text().splitlines() if trials.is_file() else []:
        with contextlib.suppress(ValueError):  # a line a crash cut short
            line = json.loads(text)
            last[line["trial"]] = line
    partial = Counter((x["model"], x["dataset"]) for x in last.values() if x.get("usage_source") == "partial")
    for model, dataset in sorted(partial.keys() & {(r["model"], r["dataset"]) for r in result["rows"]}):
        said = f"{model} × {dataset} cost: at least the one shown, {partial[model, dataset]} trial(s) with a model call that may be missing"
        console.print(_safe(said), soft_wrap=True)


def _finish(result: dict, json_out: Path | None, unfinished: list[tuple[str, str]] = (), trials: Path | None = None) -> None:
    """Print the results, write `--json`, and exit 1 when a cell gave no score (`unfinished`: the cells a platform run left;
    `trials`: the `trials.jsonl` of a run made here)."""
    _results(result)
    if trials is not None:
        _partial_costs(result, trials)
    if json_out is not None:
        _write_json(json_out, result)
    # The scores are written either way; a cell that gave none makes the run fail, so a script or CI sees it.
    failed = sorted({(r["model"], r["dataset"]) for r in result["rows"] if str(r.get("status")) in ("FAILED", "INVALID")} | set(unfinished))
    if failed:
        console.print(f"[red]{len(failed)} cell(s) failed[/]: " + ", ".join(_safe(f"{m} × {d}") for m, d in failed))
        raise SystemExit(1)


# More than this many models left out of a ranking are one line, unless asked for.
LEFT_OUT = 3


def _failed_cells(runs: list[dict], data: dict, datasets: list[str]) -> dict[str, list[str]]:
    """Per model, the datasets (of `datasets`, those the board counts) on which a cell gave no score and no run has one: `FAILED` or `INVALID`,
    as `_finish` counts them. `board` keeps only scored cells, so a model with only these is in none of its entries."""
    scored = {(e["model"], d) for e in data["entries"] for d in e["scores"]}
    failed: dict[str, list[str]] = {}
    for run in runs:
        for row in run["result"].get("rows", []):
            model, dataset = row["model"], row["dataset"]
            if row.get("value") is None and str(row.get("status")) in ("FAILED", "INVALID") and (model, dataset) not in scored and dataset in datasets:
                if dataset not in failed.setdefault(model, []):
                    failed[model].append(dataset)
    return failed


def _name_failed(ranking: dict, failed: dict[str, list[str]], models: list[str] | None) -> None:
    """Name in `ranking`, in `skipped` and `gaps` as they are, each model of the board a failed cell left out."""
    ranked = {r["model"] for r in ranking["rows"]} | {o["model"] for o in ranking["excluded"]}
    for model, datasets in failed.items():
        if model in ranked or (models and model not in models):
            continue
        if model not in ranking["skipped"]:
            ranking["skipped"].append(model)
        gaps = ranking["gaps"].setdefault(model, [])
        gaps += [{"dataset": d, "missing": None} for d in datasets if d not in {g["dataset"] for g in gaps}]


def _ranking(name: str, leaderboard: dict, ranking: dict, verbose: bool = True, failed: dict[str, list[str]] | None = None) -> None:
    """The ranked table, then the models in scope that could not be ranked and why (a line each, or with more than
    `LEFT_OUT` of them one line for all, unless `verbose`). `failed` is the datasets each model has a failed cell on."""
    from openarena.leaderboard import whole_shares

    title = leaderboard.get("title") or name
    console.print(f"[bold]{_safe(title)}[/]" + (f" — {_safe(leaderboard['description'])}" if leaderboard.get("description") else ""))
    console.print("Datasets: " + (", ".join(_safe(d) for d in ranking["datasets"]) or "(none)"), soft_wrap=True)
    console.print("Shares: " + ", ".join(f"{_safe(m)} {share}%" for m, share in whole_shares(ranking["shares"]).items()))
    table = Table()
    table.add_column("#", justify="right")
    table.add_column("model", style="cyan", no_wrap=True)
    table.add_column("score", justify="right", style="bold")
    for axis in ranking["axes"]:
        arrow = "↑" if axis["direction"] == "max" else "↓"
        table.add_column(f"{_label(axis['name'])} {arrow}", justify="right")
    table.add_column("frontier", justify="center")
    rows = ranking["rows"]
    axes = [_column(a["name"], [row["values"][a["name"]] for row in rows]) for a in ranking["axes"]]
    for i, row in enumerate(rows):
        table.add_row(
            _safe(row["rank"]),
            _safe(row["model"]),
            f"{row['score']:.4f}",
            *(axis[i] for axis in axes),
            "★" if row["on_frontier"] else "",
        )
    console.print(table)
    skipped = ranking["skipped"]
    if not verbose and len(skipped) > LEFT_OUT:
        console.print(
            f"[yellow]{len(skipped)} models not ranked[/]: each lacks a score the board needs on a dataset or a metric. `--verbose` lists them, with why.",
            soft_wrap=True,
        )
        skipped = []
    for model in skipped:
        reasons = [
            (f"failed on {_safe(g['dataset'])}" if g["dataset"] in (failed or {}).get(model, ()) else f"not scored on {_safe(g['dataset'])}")
            if g["missing"] is None
            else f"{_safe(g['dataset'])} lacks {_safe(', '.join(g['missing']))}"
            for g in ranking["gaps"].get(model, [])
        ]
        console.print(f"[yellow]Not ranked[/] {_safe(model)}: {'; '.join(reasons) or 'not scored in scope'}", soft_wrap=True)
    excluded = ranking.get("excluded") or []
    if not verbose and len(excluded) > LEFT_OUT:
        console.print(f"[yellow]{len(excluded)} models over budget[/]: `--verbose` lists them, with the limit each broke.", soft_wrap=True)
        excluded = []
    for out in excluded:
        broken = "; ".join(f"{b['metric']} {'at most' if b['op'] == 'lte' else 'at least'} {b['value']:g}" for b in out["failed"])
        console.print(f"[yellow]Over budget[/] {_safe(out['model'])}: {_safe(broken)}")


def _write_json(path: Path, data) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
    except OSError as e:
        raise click.ClickException(f"could not write {path}: {e.strerror or e}") from None
    console.print(f"Wrote [bold]{escape(str(path))}[/]")


def _show(data, render, what: str, json_out: Path | None) -> None:
    """Print what a platform sent with `render`; `--json` writes it as received whether or not it could be printed.

    A shape `render` cannot read (a platform newer than this openarena) is one sentence, never a traceback."""
    try:
        try:
            render()
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            raise click.ClickException(
                f"The platform's {what} is not in a shape this openarena can print: the platform may be newer than it "
                "(`uv tool upgrade open-arena`). `--json FILE` writes what it sent."
            ) from None
    finally:
        if json_out is not None:
            _write_json(json_out, data)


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
def json_option(what: str):
    """`--json FILE`: also write `what` as JSON, the way the platform sent it where it is the platform's."""
    return click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), help=f"Also write {what} as JSON.")


workspace_option = click.option(
    "--workspace",
    metavar="NAME",
    help=f"With --remote or on the platform: the workspace to use [default: ${signin.ENV_WORKSPACE}, else the one `openarena login --workspace` kept, else `default`].",
)


# A column that is not its key's own name, or not text: what the platform's lists add to the registries' own.
HEADS = {"input_price": "input $/M tokens", "output_price": "output $/M tokens"}
# The columns that help pick, where the platform's list has more to say than the configs folder's.
REMOTE_COLUMNS = {
    "models": ["model", "type", "input_price", "output_price"],
    "datasets": ["type", "rows", "reward", "description"],
}


def _brief(value, limit: int = 80) -> str:
    """A cell of a long list, cut where it would make a row of several lines: a description at `limit` characters."""
    value = str(value)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _table(entries: dict[str, dict], columns: list[str], scopes: tuple[str, ...], text=str, *, brief: bool = False) -> Table:
    """One row per entry; an empty list in a `scopes` column reads as `all`, as a saved scope means. `text` makes a value
    printable (`_safe` for what a platform sent); `brief` keeps a row to one line, as a long list of them needs."""
    table = Table()
    table.add_column("name", style="cyan", no_wrap=brief)
    for column in columns:
        table.add_column(HEADS.get(column, column), justify="right" if column in ("rows", *HEADS) else "left", no_wrap=brief and column not in ("rows", *HEADS))
    # A cell is `(value, cuttable)`: a value to make printable with `text` (a name, a list, a description), or markup
    # that is already printable and stays as it is.
    rows: list[list[tuple[str, bool]]] = []
    for name, entry in entries.items():
        cells: list[tuple[str, bool]] = [(str(name), True)]
        for column in columns:
            value = entry.get(column)
            if column == "datasets" and isinstance(entry.get("dataset_tags"), dict):
                try:
                    cells.append((f"tagged {text(_scope_line(entry['dataset_tags']))}", False))
                except ValueError:
                    cells.append((f"tagged {text(entry['dataset_tags'])} [red](does not read)[/]", False))
            elif column in HEADS:
                cells.append((_price(value), False))
            elif column == "rows":
                cells.append((f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else "—", False))
            elif column in scopes and not value:
                cells.append(("[dim]all[/]", False))
            elif isinstance(value, list):
                shown = value[:3] if brief and len(value) > 3 else value
                cells.append((", ".join(map(str, shown)) + (f" +{len(value) - 3} more" if shown is not value else ""), True))
            else:
                cells.append((str(value or ""), True))
        rows.append(cells)
    if brief:
        _fit(table, rows, columns.index("description") + 1 if "description" in columns else None)
    for cells in rows:
        table.add_row(*(text(value) if cuttable else value for value, cuttable in cells))
    return table


def _fit(table: Table, rows: list[list[tuple[str, bool]]], description: int | None) -> None:
    """Cut the text of `rows` so that each is one line on this terminal: the description gives way first, then the widest column, down to a
    floor (20 characters for the description, 14 for a name or a list), and a short column (a price, a count) keeps
    its width. A cut cell ends in `…`; `--json` has the whole."""
    count = len(table.columns)
    floors, widths = [], []
    for col in range(count):
        cut = any(cells[col][1] for cells in rows)
        words = max([len(w) for w in str(table.columns[col].header).split()] or [0])
        natural = max([Text.from_markup(cells[col][0]).cell_len if not cells[col][1] else min(len(cells[col][0]), 80 if col == description else 40) for cells in rows] + [words])
        widths.append(natural)
        floors.append(min(natural, 20 if col == description else 14) if cut else natural)
    room = console.width - 3 * count - 1
    while sum(widths) > room:
        # The description gives way first: a name or a model id says which one it is, a description only what it is.
        col = max(range(count), key=lambda c: (c == description and widths[c] > floors[c], widths[c] - floors[c]))
        if widths[col] <= floors[col]:
            break
        widths[col] -= 1
    for cells in rows:
        for col, (value, cuttable) in enumerate(cells):
            if cuttable:
                cells[col] = (_brief(value, widths[col]), True)


def _listing(configs: Path, section: str, columns: list[str], *, scopes: tuple[str, ...] = (), json_out: Path | None = None) -> None:
    """One row per entry of `section` in the configs folder."""
    try:
        entries = _section(configs, section)
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from None
    console.print(_table(entries, columns, scopes))
    if json_out is not None:
        _write_json(json_out, [{"name": name, **entry} for name, entry in entries.items()])


def _list_remote(section: str, columns: list[str], scopes: tuple[str, ...], *, json_out: Path | None, workspace: str | None) -> None:
    """`<registry> list --remote`: what the workspace holds on the platform, the same columns beside its prices and rows."""
    remote, listed = _on_platform(lambda remote: remote.list_registry(section), workspace)
    noun = section.replace("_", " ")

    def render() -> None:
        entries = {e["name"]: e for e in listed if isinstance(e, dict) and isinstance(e.get("name"), str)}
        console.print(_table(entries, REMOTE_COLUMNS.get(section, columns), scopes, _safe, brief=True))
        where = f"workspace [bold]{escape(remote.workspace)}[/] of {escape(remote.credentials.url)}"
        console.print(f"{len(entries)} {noun} in {where}." if entries else f"No {noun} in {where}.", soft_wrap=True)

    _show(listed, render, f"list of {noun}", json_out)


def _platform_hint(noun: str) -> None:
    """A person signed in who lists a configs folder is told once that the platform's list is one flag away."""
    url = signin.known_url()
    if url:
        console.print(f"[dim]Signed in to {_safe(url)}: add --remote to list the platform's {noun} instead.[/]", soft_wrap=True)


def _printable_streams() -> None:
    """A stream whose encoding cannot write a character of ours (→ ★ …, on a Windows console set to cp1252 or output
    redirected there) prints `?` for it instead of failing with a traceback."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


class _Arena(click.Group):
    """The command group; a command that needs the engine on a system that cannot load it, or reads a YAML file that does not
    read, says so, not with a traceback."""

    def invoke(self, ctx: click.Context):
        try:
            return super().invoke(ctx)
        except yaml.YAMLError as e:
            from openarena.config.check import describe_yaml_error

            # Only a file that is named: YAML read from a string, or written, has no file to point at.
            name = getattr(getattr(e, "problem_mark", None), "name", None) or getattr(e, "name", None)
            if not name or str(name).startswith("<"):
                raise
            raise click.ClickException(describe_yaml_error(e)) from None
        except ModuleNotFoundError as e:
            from openarena.config.check import UNIX_ONLY_MODULES

            if e.name not in UNIX_ONLY_MODULES:
                raise
            raise click.ClickException(
                f"this command needs the engine's framework, which uses the Unix-only module `{e.name}` and cannot load on this system. "
                "On Windows run it in WSL2; the commands that talk to a platform (`pull`, `push`, `runs`, `evaluations run --remote`, ...) run here."
            ) from None


def _engine_note() -> None:
    """One line when the engine's catalogs could not load, so a check that skipped the reward and provider checks says so."""
    from openarena.config.check import engine_catalogs

    if engine_catalogs() is None:
        console.print("[dim]Reward types and dataset providers were not checked: the engine cannot load on this system (on Windows it needs WSL2).[/]", soft_wrap=True)


@click.group(cls=_Arena)
@click.version_option(package_name="open-arena", prog_name="openarena")
def cli() -> None:
    """Open arena: evaluate models on datasets, and rank them on leaderboards."""
    _printable_streams()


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
    "agent_servers": ("agent-servers", "Agent servers: the agents an evaluation's `agent_servers` names.", ["url", "assistant_id", "description"], ()),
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
    @click.option("--remote", is_flag=True, help="List what the platform you signed in to holds (`openarena login`), not the configs folder.")
    @json_option("the list")
    @workspace_option
    def list_command(configs: Path, remote: bool, json_out: Path | None, workspace: str | None) -> None:
        from openarena import sync

        if remote:
            if section not in sync.ORDER:
                raise click.UsageError(f"the platform holds no {command.replace('-', ' ')} yet: list those of the configs folder")
            return _list_remote(section, columns, scopes, json_out=json_out, workspace=workspace)
        if workspace is not None:
            raise click.UsageError("--workspace goes with --remote: a configs folder is the one given by --configs.")
        _listing(configs, section, columns, scopes=scopes, json_out=json_out)
        if section in sync.ORDER:
            _platform_hint(command.replace("-", " "))

    list_command.help = f"List the {command.replace('-', ' ')} saved in the configs folder, or with --remote those on the platform."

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
    _engine_note()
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
    started = False

    def on_event(event: dict) -> None:
        nonlocal started
        started = started or event.get("event") == "cell_build"
        _progress(event)

    try:
        result = LocalExecutor(configs, state_dir, no_cache=no_cache, verbose=verbose).run(
            name, batch_size=batch_size, on_event=on_event
        )
    except Refused as e:
        raise click.ClickException(clean_error(str(e))) from None
    except KeyboardInterrupt:
        # Each finished cell is already saved in the state dir, so the same command resumes; `--no-cache` would wipe it.
        # `--no-cache` has wiped every dataset's cells before the first cell is built: earlier than that, none is kept.
        if no_cache and not started:
            said = "Stopped before any cell ran; run the same command to start over."
        else:
            again = "run it again without --no-cache" if no_cache else "run the same command"
            said = f"Stopped. Finished cells are kept; {again} to resume."
        console.print()
        console.print(said, soft_wrap=True)
        raise SystemExit(130) from None
    except (yaml.YAMLError, ModuleNotFoundError):
        raise  # `_Arena` says these in a sentence
    except Exception:
        # Printed here, not by Python's own hook, which would show a provider's error with the key it repeats.
        click.echo(clean_error(traceback.format_exc()), err=True, nl=False)
        raise SystemExit(1) from None
    _finish(result, json_out, trials=state_dir / name / "harbor" / "trials.jsonl")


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
    elif kind == "still_following":
        counts = f", {event['done']}/{event['total']} cells done" if isinstance(event.get("done"), int) and isinstance(event.get("total"), int) else ""
        console.print(f"[dim]Still following: the run is {escape(str(event.get('status')))}{counts}.[/]")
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


def _run_ref(run: str) -> tuple[str, int]:
    """`(NAME, N)` of a run written NAME/N."""
    name, _, number = run.rpartition("/")
    if not name or not number.isdecimal() or int(number) < 1:
        raise click.UsageError(f"{run!r} is not a run: write it as NAME/N, like smoke/3 (the platform prints it when it queues one; `openarena runs list` lists them).")
    return name, int(number)


@runs.command("follow")
@click.argument("run", metavar="NAME/N")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), help="Also write the result as JSON.")
@workspace_option
def runs_follow(run: str, json_out: Path | None, workspace: str | None) -> None:
    """Follow the run NAME/N on the platform until it ends, as `evaluations run --remote` does (a finished one prints its results)."""
    name, number = _run_ref(run)
    remote, result = _on_platform(lambda remote: remote.follow(name, number, on_event=_remote_progress), workspace)
    _finish(result, json_out, remote.unfinished)


def _said(call):
    """`call()`; a refusal of the platform, or a failure to reach it, as one `Error:` line (exit 1)."""
    from openarena.executors import Refused

    try:
        return call()
    except (Refused, signin.LoginError) as e:
        raise click.ClickException(str(e)) from None


def _cells(run: dict) -> list[dict]:
    """The cells a run reports, as dicts."""
    cells = (run.get("progress") or {}).get("cells") or []
    return [c for c in cells if isinstance(c, dict)]


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _spent(cells: list[dict]) -> float | None:
    """What cells spent, USD: their cost metrics added up; None when none recorded any."""
    from openarena.remote import COST_METRICS

    amounts = [u[m] for c in cells if isinstance(u := c.get("usage"), dict) for m in COST_METRICS if _number(u.get(m))]
    return sum(amounts) if amounts else None


def _score(run: dict) -> float | None:
    """The mean final reward of the cells that succeeded (what a running or failed cell has is no score); None with none."""
    rewards = [c["reward"] for c in _cells(run) if c.get("status") == "succeeded" and _number(c.get("reward"))]
    return sum(rewards) / len(rewards) if rewards else None


def _when(value) -> str:
    """An instant of the platform as `2026-12-17 10:03`; what is not one, as text."""
    from datetime import datetime

    try:
        return f"{datetime.fromisoformat(str(value).replace('Z', '+00:00')):%Y-%m-%d %H:%M}"
    except ValueError:
        return _safe(value) if value else "—"


def _duration(run: dict) -> str | None:
    """How long the run worked: its earlier attempts, and the last one when it has ended; None while it has not."""
    from datetime import datetime

    try:
        began, ended = (datetime.fromisoformat(str(run[k]).replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
    except (KeyError, ValueError):
        return None
    seconds = int((ended - began).total_seconds() + (run["elapsed_s"] if _number(run.get("elapsed_s")) else 0))
    minutes, seconds = divmod(max(seconds, 0), 60)
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


def _money(value) -> str:
    return f"${value:.4f}" if _number(value) else "—"


def _progress_of(run: dict) -> str:
    """`done/total` cells."""
    progress = run.get("progress") or {}
    return f"{progress['done']}/{progress['total']}" if _number(progress.get("done")) and _number(progress.get("total")) else "—"


STATUS_STYLE = {"succeeded": "green", "failed": "red", "cancelled": "yellow", "interrupted": "yellow", "running": "cyan", "queued": "cyan"}


def _status(run: dict) -> str:
    status = _safe(run.get("status"))
    known = isinstance(run.get("status"), str) and run["status"] in STATUS_STYLE
    return f"[{STATUS_STYLE[run['status']]}]{status}[/]" if known else status


@runs.command("list")
@click.argument("evaluation", required=False)
@click.option("--limit", type=click.IntRange(min=1), default=20, show_default=True, help="How many runs to show, newest first.")
@json_option("every run listed, not only the ones shown,")
@workspace_option
def runs_list(evaluation: str | None, limit: int, json_out: Path | None, workspace: str | None) -> None:
    """List the runs on the platform, newest first: the runs of EVALUATION when it is named, else all."""
    remote, listed = _on_platform(lambda remote: remote.runs(evaluation), workspace)

    def render() -> None:
        runs = [r for r in listed if isinstance(r, dict)]
        table = Table()
        for column, right in (("run", False), ("status", False), ("cells", True), ("score", True), ("cost", True), ("started", False)):
            table.add_column(column, justify="right" if right else "left", style="cyan" if column == "run" else None)
        for r in runs[:limit]:
            table.add_row(
                _safe(r.get("id")),
                _status(r),
                _progress_of(r),
                f"{score:.4f}" if (score := _score(r)) is not None else "—",
                _money(_spent(_cells(r))),
                _when(r.get("started_at") or r.get("created_at")),
            )
        console.print(table)
        where = f"workspace [bold]{escape(remote.workspace)}[/]"
        of = f" of {_safe(evaluation)}" if evaluation else ""
        if not runs:
            console.print(f"No runs{of} in {where}.")
        else:
            more = " (--limit shows more)" if len(runs) > limit else ""
            console.print(f"{min(limit, len(runs))} of {len(runs)} runs{of} in {where}{more}. `openarena runs show NAME/N` prints one.", soft_wrap=True)

    _show(listed, render, "list of runs", json_out)


COST_LABELS = {
    "cost": "models",
    "reward_cost": "judges",
    "embedding_cost": "embeddings",
    "reward_embedding_cost": "reward embeddings",
    "sandbox_cost": "sandboxes",
}


def _costs(run: dict) -> None:
    """What the run spent, USD: a row per model, a column per kind of spend that was any."""
    spent: dict[str, dict[str, float]] = {}
    for c in _cells(run):
        usage = c.get("usage")
        for metric in COST_LABELS:
            if isinstance(usage, dict) and _number(usage.get(metric)):
                row = spent.setdefault(str(c.get("model")), {})
                row[metric] = row.get(metric, 0) + usage[metric]
    kinds = [m for m in COST_LABELS if any(m in row for row in spent.values())]
    if len(kinds) < 2:  # one kind of spend is the results table's own cost column
        return
    table = Table(title="cost (USD)")
    table.add_column("model", style="cyan")
    for metric in kinds:
        table.add_column(COST_LABELS[metric], justify="right")
    table.add_column("total", justify="right", style="bold")
    for model, row in spent.items():
        table.add_row(_safe(model), *(_money(row.get(m)) for m in kinds), _money(sum(row.values())))
    console.print(table)


def _run_header(run: dict) -> None:
    parts = [f"[bold]{_safe(run.get('id'))}[/] {_status(run)}", f"{_progress_of(run)} cells"]
    if (score := _score(run)) is not None:
        parts.append(f"score {score:.4f}")
    if (spent := _spent(_cells(run))) is not None:
        parts.append(f"cost {_money(spent)}")
    parts.append(_when(run.get("started_at") or run.get("created_at")))
    if took := _duration(run):
        parts.append(took)
    console.print(" · ".join(parts), soft_wrap=True)
    if run.get("error"):
        console.print(f"[red]error[/]: {_safe(run['error'])}", soft_wrap=True)
    for c in _cells(run):
        # The run's own error says it already when it is the cell's.
        if c.get("status") == "failed" and (c.get("error") != run.get("error") or not c.get("error")):
            console.print(f"  {_safe(c.get('model'))} × {_safe(c.get('dataset'))} [red]failed[/]: {_safe(c.get('error') or 'no reason given')}", soft_wrap=True)


def _cell_table(run: dict) -> None:
    """A run with no result yet: where each cell is."""
    table = Table()
    for column in ("model", "dataset", "status", "score", "cost"):
        table.add_column(column, justify="right" if column in ("score", "cost") else "left")
    for c in _cells(run):
        table.add_row(
            _safe(c.get("model")),
            _safe(c.get("dataset")),
            _status(c),
            _column("reward", [c["reward"]])[0] if c.get("status") == "succeeded" and "reward" in c else "—",
            _money(_spent([c])),
        )
    console.print(table)


@runs.command("show")
@click.argument("run", metavar="NAME/N")
@json_option("the result, as the platform sent it,")
@workspace_option
def runs_show(run: str, json_out: Path | None, workspace: str | None) -> None:
    """Print the run NAME/N: how it went, its result table per dataset and what it cost."""
    name, number = _run_ref(run)
    remote, state = _on_platform(lambda remote: remote.get_run(name, number), workspace)
    result = _said(lambda: remote.get_result(name, number)) if state.get("status") == "succeeded" else None

    def render() -> None:
        _run_header(state)
        if result is not None:
            _results(result, _spent(_cells(state)))
            _costs(state)
        else:
            _cell_table(state)

    # A run with no result has none to write: said after the table, and the exit status says so.
    _show(result, render, "run", json_out if result is not None else None)
    if json_out is not None and result is None:
        raise click.ClickException(f"nothing was written to {json_out}: {name}/{number} is {_safe(state.get('status'))}, so it has no result yet.")


@runs.command("cancel")
@click.argument("run", metavar="NAME/N")
@click.option("--yes", "-y", is_flag=True, help="Cancel without asking first.")
@workspace_option
def runs_cancel(run: str, yes: bool, workspace: str | None) -> None:
    """Cancel the run NAME/N on the platform: a queued run is dropped, a running one is stopped and its result discarded. Needs the permission to manage evaluations."""
    from openarena.remote import ACTIVE

    name, number = _run_ref(run)
    remote, state = _on_platform(lambda remote: remote.get_run(name, number), workspace)
    here = f" in workspace {signin.plain(remote.workspace)}" if remote.workspace != signin.DEFAULT_WORKSPACE else ""
    if state.get("status") not in ACTIVE:
        console.print(f"{_safe(state.get('id') or run)} is already {_status(state)}: nothing to cancel.")
        return
    if not yes and not click.confirm(
        f"Cancel {signin.plain(state.get('id') or run)}{here} ({signin.plain(state.get('status'))}, {_progress_of(state)} cells done)? What a running run scored so far is lost",
        default=False,
    ):
        console.print("Not cancelled.")
        return
    after = _said(lambda: remote.cancel(name, number))
    console.print(f"Cancelled [bold]{_safe(after.get('id') or run)}[/]: the platform says it is now {_status(after)}.", soft_wrap=True)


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
    # A cell that failed is in no entry of `data`: the models it left out are named here, as `rank` names the others.
    scope = ranking["datasets"]
    if datasets:  # the board's own datasets that count: one nobody scored is not in `ranking`, one weighed 0 is not in its score
        weight = lb.dataset_weights(datasets, data.get("groups"), saved.get("group_shares") or None, saved.get("dataset_shares") or None)
        scope = [d for d in datasets if weight[d] > 0]
    failed = _failed_cells(runs, data, scope)
    _name_failed(ranking, failed, saved.get("models"))
    _ranking(name, saved, ranking, failed=failed)
    if json_out is not None:
        _write_json(json_out, {"leaderboard": {"name": name, **saved}, **ranking})


def _plain_rows(rows: list) -> None:
    """Rows of a shape this openarena does not know (a Harbor board ranks by pass rate): their plain columns, as sent."""
    rows = [r for r in rows if isinstance(r, dict)]
    keys = [k for k in (rows[0] if rows else {}) if not any(isinstance(r.get(k), (dict, list)) for r in rows)]
    table = Table()
    for key in keys:
        table.add_column(_label(key), no_wrap=key == "model")
    columns = [_column(k, [r.get(k) for r in rows], ints=True) for k in keys]
    for i in range(len(rows)):
        table.add_row(*(column[i] for column in columns))
    console.print(table)


@leaderboards.command("show")
@click.argument("name")
@json_option("the ranking, as the platform sent it,")
@click.option("--verbose", "-v", is_flag=True, help="List every model left out of the ranking, with why, not one line for them all.")
@workspace_option
def leaderboards_show(name: str, json_out: Path | None, verbose: bool, workspace: str | None) -> None:
    """Print the ranking of the leaderboard saved as NAME on the platform, as its page ranks it (`leaderboards run` ranks finished runs in a state dir)."""
    _, view = _on_platform(lambda remote: remote.ranking(name), workspace)

    def render() -> None:
        if "axes" in view and "shares" in view:
            _ranking(name, {"title": view.get("title")}, view, verbose)
        else:
            console.print(f"[bold]{_safe(view.get('title') or name)}[/]")
            _plain_rows(view["rows"])
            console.print("[dim]This board ranks in a way `show` only tabulates: the platform's page has the full view.[/]")

    _show(view, render, "ranking", json_out)


def _names(names, limit: int = 6) -> str:
    """Entry names for one line: the first few, then how many more."""
    shown = ", ".join(_safe(n) for n in list(names)[:limit])
    return shown + (f" +{len(names) - limit} more" if len(names) > limit else "")


def _remote_registries(remote, sections) -> dict[str, dict[str, dict]]:
    """What the platform holds in `sections`, `{section: {name: entry as sent}}`."""
    return {s: {e["name"]: e for e in remote.list_registry(s) if isinstance(e, dict) and isinstance(e.get("name"), str)} for s in sections}


def _local_registry(path: Path, section: str) -> dict[str, dict]:
    """`{name: entry}` of a registry file; a file that does not parse is one sentence."""
    import yaml

    try:
        body = (load_yaml(path) or {}).get(section) or {}
    except (yaml.YAMLError, OSError, AttributeError) as e:
        raise click.ClickException(f"cannot read {path}: {signin.plain(e)}") from None
    return {str(n): v for n, v in body.items()} if isinstance(body, dict) else {}


@cli.command("pull")
@click.argument("dest", default="configs", type=click.Path(file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite the files that differ from the platform's (what would change is listed first).")
@workspace_option
def pull_command(dest: Path, force: bool, workspace: str | None) -> None:
    """Write the platform's registries as YAML into DEST (default: ./configs), the way `openarena init` lays them out.

    A secret is written as a `${NAME}` reference, never as its value. A file that differs from the platform's is left
    alone, and listed, unless --force.
    """
    from openarena import sync

    remote, fetched = _on_platform(lambda remote: _remote_registries(remote, sync.ORDER), workspace)

    def render() -> None:
        proposed = {s: {n: sync.portable(s, n, e) for n, e in fetched[s].items()} for s in sync.ORDER}
        writes, differing = [], []
        for section in sync.ORDER:
            path = dest / f"{section}.yaml"
            if not path.is_file():
                if proposed[section]:
                    writes.append((section, path))
                continue
            local = {n: sync.canonical(section, e if isinstance(e, dict) else {}) for n, e in _local_registry(path, section).items()}
            diff = sync.compare(local, proposed[section])
            if diff:
                writes.append((section, path))
                differing.append((section, path, diff))
        if differing and not force:
            table = Table(title="files that differ from the platform's")
            for column in ("file", "only on the platform", "different", "only here"):
                table.add_column(column)
            for section, path, diff in differing:
                table.add_row(_safe(path.name), _names(diff.added), _names([f"{n} ({', '.join(f)})" for n, f in diff.changed.items()]), _names(diff.removed))
            console.print(table)
            raise click.ClickException(
                f"{len(differing)} file(s) in {dest} differ from the platform's, so nothing was written. Pulling replaces a file whole (its "
                "comments and entries only it has are lost): commit or copy yours first, then `openarena pull --force`."
            )
        for section, path in writes:
            path.parent.mkdir(parents=True, exist_ok=True)
            head = f"# From {signin.plain(remote.credentials.url)}, workspace {signin.plain(remote.workspace)}. Secrets are ${{NAME}} references: set each in .env.\n"
            path.write_text(head + sync.dump(section, proposed[section]), encoding="utf-8")
            console.print(f"Wrote [bold]{escape(str(path))}[/]: {len(proposed[section])} {section.replace('_', ' ')}", soft_wrap=True)
        if not writes:
            console.print(f"Up to date: {escape(str(dest))} already holds what workspace [bold]{escape(remote.workspace)}[/] holds.", soft_wrap=True)
        names = sync.variables(proposed)
        if names:
            console.print(
                "Secrets are not written: those entries refer to them as references. To run them here, set in `.env` beside "
                f"{escape(str(dest))}/ or in the shell: {_safe(', '.join(names))}.",
                soft_wrap=True,
            )
        uploads = [n for n, e in proposed["datasets"].items() if e.get("type") == "local"]
        if uploads:
            console.print(f"[dim]{len(uploads)} dataset(s) read files uploaded to the platform ({_names(uploads, 3)}): the files are not pulled.[/]", soft_wrap=True)
        console.print("[dim]Only the registries are pulled: environments' build folders, Harbor tasks and uploads stay on the platform.[/]", soft_wrap=True)

    _show(fetched, render, "registries", None)


def _printable(text: str) -> str:
    """`text` with no character a terminal would obey: `login.plain` for a line that must stay whole, however long."""
    return "".join(c if c.isprintable() else "?" for c in text)


def _folder_line(folder) -> str:
    """What a folder of the push plan is, and each file its update removes."""
    count = len(folder.files)
    line = f"({count} file{'' if count == 1 else 's'}, {decimal(folder.size)}) from {folder.source}"
    if folder.run_by:
        line += f"; replaces the task there, run by {', '.join(folder.run_by)}"
    return line + (f"; removes {', '.join(folder.removes)}" if folder.removes else "")


def _plan_table(plans: list, prune: bool) -> None:
    from openarena.sync import Folder

    table = Table(title="push plan")
    for column in ("registry", "add", "change", "unchanged", "only on the platform"):
        table.add_column(column, justify="left" if column == "registry" else "right")
    for p in plans:
        folders = p.section in ("tasks", "environment_files")  # nothing lists the ones only the platform has
        only = "" if folders else f"{len(p.only_there)}" + (" (delete)" if p.delete else " (kept)" if p.only_there else "")
        table.add_row(p.section.replace("_", " "), str(len(p.add)), str(len(p.change)), str(len(p.same)), only)
    console.print(table)
    for p in plans:
        for name, body in p.add.items():
            about = f" {escape(_printable(_folder_line(body)))}" if isinstance(body, Folder) else ""
            console.print(f"  [green]+[/] {p.section}.{_safe(name)}{about}", soft_wrap=bool(about))
        for name, body in p.change.items():
            about = f" {escape(_printable(_folder_line(body)))}" if isinstance(body, Folder) else f": {_safe(', '.join(body))}"
            console.print(f"  [yellow]~[/] {p.section}.{_safe(name)}{about}", soft_wrap=isinstance(body, Folder))
            if name in p.notes:
                console.print(f"      {escape(_printable(p.notes[name]))}", soft_wrap=True)
        for name in p.delete:
            console.print(f"  [red]-[/] {p.section}.{_safe(name)} [dim](deleted: --prune)[/]")
        for name, why in p.refused.items():
            console.print(f"  [red]![/] {p.section}.{_safe(name)}: {escape(_printable(why))}", soft_wrap=True)
        for name, why in p.stays.items():
            console.print(f"  [yellow]·[/] {p.section}.{_safe(name)}: {escape(_printable(why))}", soft_wrap=True)
    kept = sum(len(p.only_there) for p in plans if not p.delete)
    if kept:
        console.print(f"[dim]{kept} entr{'y is only on the platform and stays' if kept == 1 else 'ies are only on the platform and stay'} there; `--prune` lists them as deletions.[/]", soft_wrap=True)


@cli.command("push")
@click.argument("path", default="configs", type=click.Path(path_type=Path))
@click.option("--prune", is_flag=True, help="Also delete the entries that are on the platform and not in the files (they are listed in the plan).")
@click.option("--dry-run", is_flag=True, help="Print the plan and change nothing.")
@click.option("--yes", "-y", is_flag=True, help="Apply the plan without asking first.")
@workspace_option
def push_command(path: Path, prune: bool, dry_run: bool, yes: bool, workspace: str | None) -> None:
    """Send the registries of PATH (a configs folder, default ./configs, or one registry file) to the platform.

    Prints a plan first: what would be added, changed, left alone (and with --prune, deleted), nothing more is touched.
    It applies the plan on a yes, or --yes. Each entry goes through the registry's own endpoint, so what a member may
    push is what the platform lets them write; a secret written out in a file is refused, never sent.

    The task folders of the `harbor_tasks` datasets it sends go with them, and the build files of the environments. A
    folder is compared with the platform's and sent whole when it differs; the plan names every file that an update removes.
    """
    from dotenv import dotenv_values

    from openarena import sync
    from openarena.config.check import check_file, section_of, without_engine
    from openarena.executors import Refused
    from openarena.remote import Denied, Lost

    if path.is_dir():
        files = {s: path / f"{s}.yaml" for s in sync.ORDER if (path / f"{s}.yaml").is_file()}
        if not files:
            raise click.ClickException(f"no registry files in {path}; write some with `openarena init`, or `openarena pull`")
    elif path.is_file():
        section = section_of(path)
        if section is None:
            raise click.ClickException(f"{path} is not a registry file: name it after its registry, like models.yaml")
        files = {section: path}
    else:
        raise click.ClickException(f"nothing at {path}; pass a configs folder or a registry file")
    local = {s: _local_registry(p, s) for s, p in files.items()}
    base = (path if path.is_dir() else path.parent).absolute().parent

    too_old = "this platform does not take whole folders yet (it is older than this openarena)."
    stays: dict[str, list[str]] = {}  # why folders stay on this computer -> which

    def folders(what, plan, *args):
        try:
            found = plan(*args)
        except Denied as e:  # a member who may not see them still pushes the registries
            found, why = None, str(e)
        else:
            why = too_old
        if found is None:
            stays.setdefault(why, []).append(what)
        return found

    def read(remote):
        there = _remote_registries(remote, files)
        dotenv = {k: v for k, v in (dotenv_values(base / ".env") if (base / ".env").is_file() else {}).items() if v is not None}
        secrets = sync.secrets_for(local, dotenv)
        tasks = folders("Harbor task folders", sync.plan_tasks, local.get("datasets", {}), there.get("datasets", {}), base, remote, secrets, {**dotenv, **os.environ})
        return there, tasks, folders("environments' files", sync.plan_environments, local.get("environments", {}), base, remote, secrets)

    try:
        remote, (there, tasks, environments) = _on_platform(read, workspace)
    except OSError as e:
        raise click.ClickException(f"nothing was pushed: cannot read a folder to send: {signin.plain(e)}") from None
    task_plan, moves, kept_there = None, {}, []
    if "datasets" in local:
        if tasks is None:
            older = "Harbor task folders" in stays.get(too_old, [])
            local["datasets"], kept_there = sync.keep_tasks(local["datasets"], there["datasets"], older=older)
        else:
            task_plan, local["datasets"], moves = tasks
    plans = [sync.plan(s, local[s], there[s], prune=prune) for s in sync.ORDER if s in files]
    for p in plans:
        if p.section == "datasets":
            p.notes = moves
    # The engine's check is a pre-flight for what is sent: an entry the platform already holds as it is is not sent.
    sent = {(p.section, n) for p in plans for n in (*p.add, *p.change)}
    with without_engine():  # its catalogs load the whole framework, minutes on a cold start, and the platform checks them
        reports = [check_file(p) for p in files.values()]
    console.print("[dim]Reward types and dataset providers are checked by the platform, not here.[/]", soft_wrap=True)
    blocking = [
        (report, problem)
        for report in reports
        for problem in report.errors
        if any(problem.where == f"{s}.{n}" or problem.where.startswith(f"{s}.{n}.") for s, n in sent)
    ]
    if blocking:
        for report in reports:
            report.problems = [p for r, p in blocking if r is report]
            if report.problems:
                _report(report)
        raise click.ClickException("nothing was pushed: `openarena check` finds errors in entries this push would send, and the platform would refuse them")
    console.print(f"Pushing {len(files)} registr{'y' if len(files) == 1 else 'ies'} of {escape(str(path))} to workspace [bold]{escape(remote.workspace)}[/] of {_safe(remote.credentials.url)}.", soft_wrap=True)
    folder_plans = [p for p in (task_plan, environments) if p is not None and (p.work or p.same or p.refused)]
    _plan_table([*plans, *folder_plans], prune)
    for why, kept in stays.items():
        console.print(f"[yellow]The {' and '.join(kept)} stay here: {escape(_printable(why))}[/]", soft_wrap=True)
    if kept_there:
        console.print(f"[yellow]Not sent, the `path` and `tasks` of {_safe(', '.join(f'datasets.{n}' for n in kept_there))}: the tasks run there stay as they are.[/]", soft_wrap=True)
    if any(p.refused for p in folder_plans):
        raise click.ClickException("nothing was pushed: a folder cannot be sent as it is (see the entries marked !)")
    if any(p.refused for p in plans):
        raise click.ClickException("nothing was pushed: a secret does not travel through the CLI (see the entries marked !)")
    work = sum(p.work for p in (*plans, *folder_plans))
    if not work:
        console.print("Nothing else to push: what stays here is said above." if stays or any(p.stays for p in plans) else "Nothing to push: the platform already has what the files have.")
        return
    if dry_run:
        console.print(f"Dry run: {work} change(s) would be made, and none was.")
        return
    if not yes:
        try:
            if not click.confirm(f"Apply {work} change(s) to workspace {signin.plain(remote.workspace)} of {signin.plain(remote.credentials.url)}?", default=False):
                console.print("Not pushed.")
                return
        except click.Abort:
            raise click.ClickException("nothing asked, nothing pushed: no terminal to answer on. Add --yes to apply the plan, or --dry-run to only print it.") from None
    # The tasks before the dataset that lists them, an environment's files after its entry.
    folder_steps = {p.section: [(v, p.section, n, f) for v, some in (("add", p.add), ("change", p.change)) for n, f in some.items()] for p in folder_plans}
    steps = folder_steps.get("tasks", [])
    steps += [("add", p.section, n, e) for p in plans for n, e in p.add.items()]
    steps += [("change", p.section, n, c) for p in plans for n, c in p.change.items()]
    steps += folder_steps.get("environment_files", [])
    steps += [("delete", p.section, n, None) for p in reversed(plans) for n in p.delete]
    done, failed, stopped = {"add": 0, "change": 0, "delete": 0}, [], set()
    unsent = set()  # what a later step may need, and the platform does not have
    for index, (verb, section, name, body) in enumerate(steps):
        what = f"{section}.{_safe(name)}"
        if section in stopped:
            failed.append(f"{what}: skipped, the platform refused this registry above")
            unsent.add((section, name))
            continue
        needs = [("environments", name)] if section == "environment_files" else []
        if section == "datasets" and body and isinstance(body.get("config"), dict):
            needs = [("tasks", t) for t in body["config"].get("tasks") or [] if isinstance(t, str)]
        if lacking := [f"{s}.{_safe(n)}" for s, n in needs if (s, n) in unsent]:
            failed.append(f"{what}: not sent, it needs {', '.join(lacking)}")
            unsent.add((section, name))
            continue
        try:
            if section == "tasks" and verb == "add":
                remote.create_task(body.zip())
            elif section in ("tasks", "environment_files"):
                remote.replace_folder("tasks" if section == "tasks" else "environments", name, body.expected, body.zip())
            elif verb == "add":
                remote.create(section, name, body)
            elif verb == "change":
                remote.update(section, name, body)
            else:
                remote.delete(section, name)
        except Lost as e:
            failed.append(f"{what}: {signin.plain(e)}")
            failed += [f"{s}.{_safe(n)}: not tried" for _, s, n, _ in steps[index + 1 :]]
            break
        except (Refused, OSError, ValueError) as e:  # the last two: a folder that changed, or is gone, since the plan
            if isinstance(e, Denied):
                stopped.add(section)
            unsent.add((section, name))
            failed.append(f"{what}: {signin.plain(e)}")
        else:
            done[verb] += 1
            console.print(f"  [green]✓[/] {verb} {what}")
    console.print(f"Pushed to workspace [bold]{escape(remote.workspace)}[/]: {done['add']} added, {done['change']} changed, {done['delete']} deleted.")
    if failed:
        for line in failed:
            console.print(f"  [red]✗[/] {escape(line)}", soft_wrap=True)
        console.print(f"[red]{len(failed)} change(s) were not made.[/] Fix what each says and run the same command again: it lists what is left.", soft_wrap=True)
        raise SystemExit(1)


def _print_scope(credentials: signin.Credentials, scopes: list[str] | None) -> None:
    name = signin.scope_name(scopes, {} if scopes is None else signin.presets(credentials))
    if name == "full":
        console.print("The API key has no limit of its own: it may do whatever you may.")
    else:
        console.print(f"The API key is limited to [bold]{escape(name)}[/].")


@cli.command("login")
@click.option("--url", envvar="OPENARENA_URL", help="The platform's web app, e.g. https://staging.atena-openarena.com [default: https://atena-open-arena.com].")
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
        url = signin.clean_url(url or signin.DEFAULT_URL)  # --url, else OPENARENA_URL (click reads it), else the hosted platform
        if kept is None and saved and saved.url == url:
            kept = saved.workspace  # signing in again keeps the choice made before
        if kept == signin.DEFAULT_WORKSPACE:
            kept = None
        started = signin.start(url, name or f"openarena on {socket.gethostname()}", scope)
        code = started["user_code"]
        link = f"{url}/device?code={quote(code)}"
        # The code first, alone on its line, so it is read before the browser covers the terminal.
        console.print()
        console.print(f"    [bold cyan reverse] {escape(code)} [/]")
        console.print()
        if no_browser:
            console.print(f"Open [bold]{escape(link)}[/]", soft_wrap=True)
        console.print("Check that your browser shows the same code, then approve.")
        # Opened last: the browser may cover the terminal, and everything above is already printed.
        if not no_browser and not webbrowser.open(link):  # none to open: the link is the way in
            console.print(f"No browser could be opened. Open [bold]{escape(link)}[/]", soft_wrap=True)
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
