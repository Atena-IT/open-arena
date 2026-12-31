# CLI reference

Everything `openarena` does from a terminal: start a workspace, check it, list
what it holds, run an evaluation, rank the results. This page lists every
command, every option and every exit code. The guides explain what goes in the
YAML; this page explains how to drive it. To sign in to a platform and run there step by step, with screenshots,
follow the [platform tutorial](platform-tutorial.md).

```shell
openarena --help                      # the command groups
openarena evaluations run --help      # one command's options
```

The command is installed with the package (`openarena` is its entry point).
From a checkout of the library, prefix it with `uv run`:
`uv run openarena check configs`.

## At a glance

| command | what it does | reads | writes |
|---|---|---|---|
| [`openarena init`](#openarena-init) | writes a new workspace | the packaged template | `DEST/` |
| [`openarena check`](#openarena-check) | validates registry files | `configs/` | nothing |
| [`openarena <registry> list`](#registry-listings) | prints one registry as a table | `configs/` | nothing |
| [`openarena evaluations run`](#openarena-evaluations-run) | runs a saved evaluation | `configs/`, `.env`, `tasks/`, `environments/` | `.open-arena/<name>/` |
| [`openarena leaderboards run`](#openarena-leaderboards-run) | ranks models from finished runs | `configs/`, `.open-arena/*/result.json` | nothing, unless `--json` |
| [`openarena login`](#signing-in-to-a-platform) | signs this terminal in to an Open Arena platform | the platform | the system keyring, the user's config folder |
| [`openarena whoami`](#signing-in-to-a-platform) | says who the terminal is signed in as | the platform | nothing |
| [`openarena logout`](#signing-in-to-a-platform) | revokes the API key and forgets it | the system keyring, the user's config folder | the platform, the system keyring, the user's config folder |
| [`openarena workspaces`](#workspaces) | lists the workspaces of your organisation on the platform, and marks the one commands use | the platform | nothing |
| [`openarena runs follow`](#following-a-run-again) | follows a run on the platform again, from its `NAME/N` | the platform | nothing, unless `--json` |
| [`openarena <registry> list --remote`](#what-the-platform-holds) | prints what the platform's workspace holds in a registry | the platform | nothing, unless `--json` |
| [`openarena runs list`](#runs-on-the-platform) | lists the runs there, newest first | the platform | nothing, unless `--json` |
| [`openarena runs show`](#runs-on-the-platform) | prints a run: how it went, its result and its cost | the platform | nothing, unless `--json` |
| [`openarena runs cancel`](#runs-on-the-platform) | cancels a queued or running run | the platform | the platform |
| [`openarena leaderboards show`](#leaderboards-on-the-platform) | prints a saved leaderboard's ranking, as its page ranks it | the platform | nothing, unless `--json` |
| [`openarena pull`](#pulling-and-pushing-registries) | writes the platform workspace's registries as a configs folder | the platform | the configs folder |
| [`openarena push`](#pulling-and-pushing-registries) | sends a configs folder's changes to the workspace, after showing the plan | a configs folder, the platform | the platform |
| [`openarena keys list`](#your-api-keys) | lists your API keys on the platform | the platform | nothing |
| [`openarena keys revoke`](#your-api-keys) | revokes one of them | the platform | the platform |

A typical session:

```shell
openarena init my-arena && cd my-arena
cp .env.template .env                 # the keys your models need
openarena check configs               # fix what it reports
openarena evaluations run smoke -v    # a first, small run
openarena leaderboards run overall    # rank what ran
```

## Paths, global options and exit codes

**Numbers read the same everywhere** a result, a run or a ranking prints them (`evaluations run`, `runs follow`,
`runs show`, `leaderboards show`), by the kind of metric its name says: tokens and rates as whole numbers with
separators (`150,732`), cost in dollars (`$0.1806`), latency with its unit (`12.1 s`, `1,509 ms`), anything else
(rewards, scores, rates) four decimals. A column headed with several words wraps rather than cuts, and the model
column is never folded.

### Run it from the workspace folder

Every command resolves its paths against the folder you run it from. Two
defaults matter:

| option | default | used by | what it points at |
|---|---|---|---|
| `--configs DIR` | `configs` | every `list`, `evaluations run`, `leaderboards run` | the folder holding `models.yaml`, `datasets.yaml`, ... ([The workspace](workspace.md)) |
| `--state-dir DIR` | `.open-arena` | `evaluations run`, `leaderboards run` | where runs are kept, one folder per evaluation |

From the workspace folder neither is needed. From anywhere else, pass both,
and pass the same `--state-dir` to every command that should see the same runs.

!!! warning "The two paths resolve differently"
    `--state-dir` is relative to the folder you run from. The files around the
    configs are not: `evaluations run` reads `.env`, `tasks/` and
    `environments/` from the **parent of `--configs`**. Run
    `openarena evaluations run smoke --configs my-arena/configs` from outside
    `my-arena`, and the keys and Harbor tasks come from `my-arena/`, but the run
    lands in `./.open-arena/smoke/`, not in `my-arena/.open-arena/`. A later
    `openarena leaderboards run` from inside `my-arena` will not find it.

### On Windows

What runs a configs folder here (`evaluations run` without `--remote`, `leaderboards run`) needs
the engine's framework, which imports a Unix-only Python module: on Windows run it in WSL2 ([the quickstart](index.md)
has the steps), and run natively it says so and exits 1. `check` runs
natively too but skips what needs that framework, the reward types and the dataset providers' settings, and prints one
line saying so. `push` never loads it, on any system: the platform checks those when `push` sends them. The commands that only
talk to a platform you signed in to run natively in PowerShell, after `uv tool install open-arena`: `login`, `whoami`,
`logout`, `workspaces`, `keys`, `<registry> list --remote`, `runs list`, `show`, `cancel` and `follow`, `leaderboards
show`, `evaluations run NAME --remote`, `pull` and `push`. Natively the API key is kept in the Windows Credential Manager
(`login` says `The API key is in the system keyring`), and the rest of the sign-in (the address, the expiry, who you
are) in `%APPDATA%\openarena\credentials.json`, found through the `APPDATA` variable: `HOME` and `USERPROFILE` do not
move it. That file holds the API key too only when no keyring can be used, and `login` says so (the permission bits it
has on Linux do not exist there: the folder is your profile's, which only you can read by default). A sign-in is the platform's,
not the shell's: signing in from WSL does not sign in PowerShell, nor the other way round. Output redirected to a file
under a legacy code page prints `?` for a character it cannot write (`→`, `★`), not a traceback.

### Global options

The top-level command takes only `--help` and `--version` (the installed
version, as `openarena, version 1.5.0`). There is no global `--configs` and
no config file of its own: each option belongs to the command
that uses it, and goes after the command (`openarena evaluations run smoke
--configs DIR`, not `openarena --configs DIR evaluations run smoke`).

### Exit codes

| code | when |
|---|---|
| `0` | the command did what it was asked. For `check`: no error (warnings are allowed). For `evaluations run`: the sweep finished and every cell gave a score (a 0 included) |
| `1` | an error the command reports as `Error: ...`: no configs folder, an unknown evaluation or leaderboard name, files in the way of `init`, no finished runs to rank, an invalid evaluation config, a `${NAME}` whose variable is not set, a leaderboard entry that does not validate. Also `evaluations run` when a cell ended `FAILED` or `INVALID` (and `--remote` or `runs follow` when the run failed, was cancelled, or could not be reached or read: [When something goes wrong](#when-something-goes-wrong)), `check` finding at least one error, a crash inside a run (a traceback), and an interrupt of a command that is not waiting on the platform (Ctrl-C prints `Aborted!`) |
| `2` | a usage error, found before anything runs: an unknown command or option, a missing `NAME`, `--batch-size 0`, an unknown `--template`, `--dry-run` without `--remote` |
| `130` | `evaluations run` after Ctrl-C: the cells that finished are kept, and the same command, without `--no-cache`, resumes (with `--no-cache`, pressed before any cell ran, nothing is kept: the same command starts over). With `--remote`, and `runs follow`: it stopped following, the run on the platform goes on. Ctrl-C while any other command waits on the platform (`runs list`, `runs show`, `runs cancel`, `workspaces`, `leaderboards show`, `pull`, `push`, `<registry> list --remote`) also exits 130, without `Aborted!` |

!!! warning "A run that exits 1 still wrote its results"
    `openarena evaluations run` runs every cell, whatever fails. A cell that
    gave no score (a hard error, an agent whose MCP servers gave no tools,
    no row answered because of a missing key or an unreachable model) is
    printed as `<model> failed: <why>` and recorded in `result.json` with
    `value: null` and a status other than `COMPLETED`. After writing
    `result.json` and printing the table, the command prints
    `N cell(s) failed: <model> × <dataset>, ...` and exits 1. A cell where
    only some rows failed completes, with those rows at 0, and does not
    change the exit code: read the warnings for those
    ([Reading results](guides/results.md)).

### Environment variables

Besides the run's own settings below, `whoami` reads `OPENARENA_URL` and `OPENARENA_API_KEY` in place of a saved
`openarena login`, and `login` reads `OPENARENA_URL` ([Signing in to a platform](#signing-in-to-a-platform)).
`openarena evaluations run`
loads the workspace's `.env` (beside `configs/`) before anything else, and
never overrides a variable your shell already set; when it finds one it prints
`Read <path>/.env`. No other command loads `.env`; `openarena check` only
reads it to look up the `${NAME}` references a config holds.

Any string in a registry may name a variable as `${NAME}` (an agent's
`headers`, a server's `env`). The run replaces each one after loading `.env`,
and refuses to start, naming each variable and where it is used, when one is
not set. The snapshot `config.yaml` keeps the references. See
[Secrets in configs](workspace.md#secrets-in-configs).

What a run reads from the environment, through that file or your shell:

| variable | for |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, ... | the hosted models your `models.yaml` ids call ([Models](guides/models.md)) |
| `OLLAMA_API_BASE`, `HOSTED_VLLM_API_BASE`, `SGLANG_API_BASE` | local model servers not on their default address |
| `E2B_API_KEY`, `ARENA_HARBOR_SANDBOX`, `ARENA_HARBOR_WORKDIR` | Harbor trials: the default sandbox provider (an environment's `sandbox:` overrides it), and where task folders and trials go ([Environments](guides/environments.md)) |
| `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `ARENA_MLFLOW_TRACING` | MLflow tracing, for the arena app and `run_sweep` called from Python; `openarena evaluations run` does not switch tracing on |
| `ARENA_TRACE_DESTINATIONS`, `LANGSMITH_API_KEY`, `DD_API_KEY`, `DD_SITE`, `ARENA_TRACE_SERVICE`, `ARENA_TRACE_CONTENT` | the run's spans to LangSmith and Datadog too, beside MLflow, filed under the run's name ([Results](guides/results.md)) |
| `ARENA_TELEMETRY`, `DO_NOT_TRACK` | the anonymous usage event a run sends: `ARENA_TELEMETRY=0` or `DO_NOT_TRACK=1` turns it off, `ARENA_TELEMETRY=print` shows it instead ([Telemetry](https://github.com/Atena-IT/open-arena#telemetry)) |

The full list, with what each one does, is in
[The workspace](workspace.md#env-keys-and-endpoints).

!!! tip "In CI, prefer the shell"
    Set the keys as CI secrets in the environment. They win over `.env`, so a
    `.env` left in the folder cannot override them.

## Workspace commands

### `openarena init`

Writes a ready-to-use workspace: every registry file with each field explained
in comments, an example Harbor task, an environment's build context, and what a
coding agent needs to work in the folder.

```shell
openarena init [DEST] [--template NAME] [--force]
```

| argument / option | type | default | effect |
|---|---|---|---|
| `DEST` | folder | `.` (here) | where to write; created if missing |
| `--template NAME` | choice | `default` | the template to copy. `default` is the only one shipped today |
| `--force` | flag | off | overwrite files already there |

It writes:

```
DEST/
  configs/          one registry per file: models, rewards, datasets, mcp_servers,
                    a2a_agents, agent_servers, environments, evaluations, leaderboards
  tasks/            Harbor task folders (task.toml, instruction.md, environment/,
                    tests/test.sh, solution/solve.sh)
  environments/     an environment's build context
  .agents/skills/   the openarena Agent Skills, one per action
  AGENTS.md         the guide a coding agent reads first; CLAUDE.md imports it
  README.md  .env.template  .gitignore
```

Then it prints a table of the files and the entries each registry holds, and
the next steps. `.sh` files are made executable, since Harbor runs them as
they are. `CLAUDE.md` is the one line `@AGENTS.md`, which makes Claude Code
read `AGENTS.md`.

**Without `--force`, `init` is all or nothing.** If any file it would write
already exists, it writes nothing, names every file in the way, and exits 1.

**When to use it.** Once per workspace, into a fresh folder. Use `--force` on
an existing workspace only to reset it to the template: it overwrites your
`configs/*.yaml`, `AGENTS.md` and the example tasks with the template's, and
leaves files the template does not have alone. To pick up newer Agent Skills
after an upgrade without touching your configs, run `init` into an empty
folder and copy its `.agents/skills/` over.

```shell
openarena init my-arena               # a new folder
openarena init                        # the current folder
openarena init my-arena --force       # back to the template; your configs are overwritten
```

See [The workspace](workspace.md) for what each file holds.

### `openarena check`

Validates registry files against the same schema a run loads, and every
reference between them (a dataset's `reward`, an evaluation's models). Each
problem is printed with its line, the dotted path to the field, what is wrong
and the edit that fixes it.

```shell
openarena check [PATH] [--configs DIR]
```

| argument / option | type | default | effect |
|---|---|---|---|
| `PATH` | folder or file | `configs` | a configs folder (every `<registry>.yaml` in it), or one registry file |
| `--configs DIR` | folder | the file's own folder | only for a single file: the folder whose registries its references are checked against. Ignored when `PATH` is a folder |

A file's registry is read off its name only (`datasets.yaml` holds `datasets`);
a file with any other name is an error, whatever its top-level key. In a
folder, any other `.yaml` or `.yml` file is reported too, since nothing reads it.

| exit | when |
|---|---|
| `0` | no error; warnings are printed but allowed |
| `1` | at least one error; or `PATH` does not exist; or the folder has no registry files |

**When to use it.** After every edit, and as the first step of any CI job: a
run refuses a config `check` rejects, and `check` is fast, offline and free.
It reads files only. It does not call a model, download a dataset or start a
sandbox, so a wrong dataset path or a missing key still shows up at run time.
Of your data it reads a `folder` dataset's records, to check the images and
audio they name.
It does look each `${NAME}` up in your shell and the workspace's `.env`, and
warns (without failing) about one set in neither.

```shell
openarena check                                  # ./configs
openarena check configs/datasets.yaml            # one file, references against configs/
openarena check draft/datasets.yaml --configs configs   # a draft, against the real registries
```

Use the last form to validate a file before you move it into `configs/`.
See [Checking configs](guides/check.md) for how to read the output.

## Registry listings

```shell
openarena models list         [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena rewards list        [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena datasets list       [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena mcp-servers list    [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena a2a-agents list     [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena agent-servers list  [--configs DIR] [--json FILE]
openarena environments list   [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena evaluations list    [--configs DIR | --remote [--workspace NAME]] [--json FILE]
openarena leaderboards list   [--configs DIR | --remote [--workspace NAME]] [--json FILE]
```

Each prints one registry of the configs folder as a table, a row per entry.
They read the YAML as it is, without validating it: run `openarena check` for
that. A registry with no file prints an empty table. With `--remote` they list the platform's workspace instead
([What the platform holds](#what-the-platform-holds)); the platform holds no agent servers, so
`agent-servers list --remote` is a usage error.

| option | type | default | effect |
|---|---|---|---|
| `--configs DIR` | folder | `configs` | the configs folder to read; exits 1 if it does not exist |
| `--remote` | flag | off | list what the platform you signed in to holds, not the configs folder |
| `--workspace NAME` | name | [see below](#which-workspace) | with `--remote`: the platform's workspace to list; without it, a usage error |
| `--json FILE` | file | none | also write the list as JSON: the platform's own list with `--remote`, else `[{"name": ..., ...}]` from the YAML |

| command | columns | guide |
|---|---|---|
| `openarena models list` | `model` (the litellm id), `type`, `description` | [Models](guides/models.md) |
| `openarena rewards list` | `type`, `direction`, `description` | [Rewards](guides/rewards.md) |
| `openarena datasets list` | `type`, `reward`, `description` | [Datasets](guides/datasets.md) |
| `openarena mcp-servers list` | `transport`, `command`, `url` | [MCP tools](guides/mcp-tools.md) |
| `openarena a2a-agents list` | `url`, `description` | [A2A agents](guides/a2a-agents.md) |
| `openarena agent-servers list` | `url`, `assistant_id`, `description` | [Agent servers](guides/agent-servers.md) |
| `openarena environments list` | `docker_image`, `cpus`, `memory_mb`, `network_mode` | [Environments](guides/environments.md) |
| `openarena evaluations list` | `language_models`, `datasets`, `description` | [Running evaluations](guides/evaluations.md) |
| `openarena leaderboards list` | `title`, `datasets`, `models`, `description`; an empty scope shows as `all`, a tag scope as `tagged ...` | [Leaderboards](guides/leaderboards.md) |

**When to use them.** To find the exact name to pass to
`openarena evaluations run` or `openarena leaderboards run`, or to see which
model id a name calls before you spend money on it.

```shell
openarena evaluations list
openarena models list --configs ../other-arena/configs
```

## Running and ranking

### `openarena evaluations run`

Runs the evaluation saved as `NAME`: every model of its `language_models` on
every dataset of its `datasets`, one cell per pair.

```shell
openarena evaluations run NAME [--configs DIR] [--state-dir DIR] [--no-cache]
                               [--batch-size N] [--json FILE] [-v | -vv]
openarena evaluations run NAME --remote [--dry-run] [--workspace NAME] [--json FILE]
```

| argument / option | type | default | effect |
|---|---|---|---|
| `NAME` | text | required | a key of `evaluations.yaml`; an unknown name exits 1 and lists the ones there |
| `--configs DIR` | folder | `configs` | the configs folder. Its parent is where `.env`, `tasks/` and `environments/` are read |
| `--state-dir DIR` | folder | `.open-arena` | where the run is kept, in `<state-dir>/NAME/`; relative to the current folder |
| `--no-cache` | flag | off | drop the run's saved state and start every cell over |
| `--batch-size N` | integer, at least 1 | the evaluation's `batch_size`, else each dataset's own, else 1 | rows sent at once, for every dataset of this run |
| `--json FILE` | file | none | also write the result to `FILE`; parent folders are created |
| `-v`, `--verbose` | count | silent | `-v` a progress bar per cell, `-vv` a line per batch |
| `--remote` | flag | off | run it on the platform you signed in to instead of here ([On the platform](#on-the-platform)); not with `--no-cache` or `--batch-size` |
| `--dry-run` | flag | off | with `--remote`: print what would run and its estimated cost, and queue nothing |
| `--workspace NAME` | text | `OPENARENA_WORKSPACE`, else the one `login --workspace` kept, else `default` | with `--remote`: the platform's workspace to run in ([Which workspace](#which-workspace)) |

What it does, in order:

1. Loads `.env` from the parent of `--configs`, without overriding your shell.
2. Gathers the evaluation and every entry it names (its datasets, their
   rewards and MCP servers, Harbor environments, A2A agents; all models) into
   one config, replaces each `${NAME}` with its variable, and validates it.
   An invalid config, or a variable that is not set, exits 1 before any call.
3. Writes that config to `<state-dir>/NAME/config.yaml`: the exact record of
   what ran, with the `${NAME}` references rather than their values.
4. Copies the Harbor folders the run uses beside it, fresh each time:
   `environments/<name>/` for each Harbor environment, and the folder of each
   `harbor_tasks` dataset (`tasks/`). A file deleted from the source is gone
   from the copy too.
5. Runs the sweep, every cell whatever fails. It prints each dataset, then
   each model as it starts and finishes with its metrics, then
   `<model> failed: <why>` for any cell that failed.
6. Writes `<state-dir>/NAME/result.json`, prints a table per dataset (a row
   per model, a column per metric, `—` where a cell has no value), and writes
   `--json FILE` if asked. Under the tables, a line names each Harbor cell whose
   cost is [at least the one shown](guides/harbor-tasks.md#recorded-model-calls).
7. If any cell ended `FAILED` or `INVALID`, prints
   `N cell(s) failed: <model> × <dataset>, ...` and exits 1.

```
.open-arena/NAME/
  config.yaml            what ran
  result.json            the scores
  tasks/ environments/   copies of the Harbor folders, for Harbor datasets
  harbor/                Harbor trials, for Harbor datasets
```

!!! tip "Check first"
    The run validates only the entries the evaluation names. Run
    `openarena check` before it to catch every problem at once, with the fix.

#### On the platform

`--remote` runs the evaluation that is saved as `NAME` **on the platform** you signed in to
([Signing in to a platform](#signing-in-to-a-platform)), with that workspace's own models, datasets, rewards and
keys: nothing is read from `--configs` or `.env`, and nothing runs on this machine. The credentials and the address are
the ones `whoami` uses (the keyring, or `OPENARENA_API_KEY` and `OPENARENA_URL`); with none it exits 1, saying to run
`openarena login`. The platform must have remote runs turned on, and the API key must be allowed to run evaluations
(a key made with `login --scope run` or `full` is).

```shell
openarena evaluations run smoke --remote --dry-run   # the plan and its cost; nothing is queued
openarena evaluations run smoke --remote             # run it, and follow it
```

`--dry-run` prints the cells, what each model and dataset name resolves to, and the cost of each cell the last time it
ran (none for a cell that never ran). A real run prints `Queued: <name>/<number>` with the address of its page on the
platform, then each cell as it starts, finishes (with its reward) or fails (with why), then the same tables as a local
run, and writes `--json FILE` if asked. It exits 1 when a cell failed, or the run failed or was cancelled, as a local
run does.

##### Which workspace

A platform keeps one set of models, datasets and evaluations per workspace, and an organisation has several. The
command sends the workspace it is for as `X-Arena-Workspace` on every call, and the platform has no other way to
know: without one, it is `default`. It is chosen, strongest first, by `--workspace NAME`, by `OPENARENA_WORKSPACE`, by
the workspace `openarena login --workspace NAME` kept with the sign-in, and else it is `default`. A name is letters,
digits, `-` and `_`, starts with a letter or a digit and is at most 64 characters, as on the platform; anything else
exits 1 before a call, saying where it came from. A key from `OPENARENA_API_KEY` has no kept choice: the saved one
belongs to the saved sign-in. `openarena workspaces` lists the ones you can use and
`openarena whoami` says which one commands will use. The run's `--json` and the replay key below are per workspace.

For a workspace that is not `default`, the command names it next to the run's address, and the command it prints to
follow the run again carries it (`openarena runs follow smoke/3 --workspace research`). The web app shows the
workspace its sidebar switcher chose whatever the address says, so choose that one there to see the page.

**Ctrl-C stops following, never the run**: it goes on at the address printed, and the command exits 130 saying
so, and how to follow it again ([below](#following-a-run-again)). Running `evaluations run` again would start another
run. A key that expires within a day is warned about before the run starts, since a run that outlasts it cannot be
followed (the run itself does not stop).

**It never makes two runs for one command.** A request the network lost on the way is sent again with the same
`Idempotency-Key` (three tries, a 500 included). When the platform still has not confirmed the run, the key is kept
in your user config folder (`pending-runs.json`, readable by you only) for 15 minutes, per platform, workspace and evaluation: the same command run
again asks with that key, so it gets the run the first try made, if there was one, and says so. An answer, of any kind,
forgets the key.

**Following survives a redeploy.** When the platform stops answering while a run is followed, the command says so once
(`Connection to the platform lost (...), trying again (1/16)`), once per try after that, and `Connection to the platform
is back.` when it answers again. It waits about five minutes in all (3 s growing to 30 s between tries) before it gives
up, saying the run goes on and how to follow it again.

| the platform says | what the command prints |
|---|---|
| 401 | that it no longer accepts the API key: `openarena login` again (or replace `OPENARENA_API_KEY` when that is set, since it wins over a saved sign-in) |
| 403 | its reason, and that the API key may be limited: `openarena whoami` says to what, `openarena login --scope full` makes a key with every permission you have |
| 404 with no reason of its own | that remote runs are off on that platform |
| 404 with a reason, 422 | its reason (an unknown evaluation, a model the workspace lacks, a dataset that does not read) |
| 429 | that the workspace is already running as many evaluations as it allows, and how long to wait (its `Retry-After`) |

Whatever the platform sends is printed without control characters, as one plain line (`--json FILE` holds the
platform's result as it was sent). An address with a user name or password in it
(`https://arena.example.com@other.example`) is refused, since the API key is sent to whatever follows the `@`.

##### Following a run again

```shell
openarena runs follow NAME/N [--workspace NAME] [--json FILE]
```

Follows the run `NAME/N` on the platform you are signed in to, from any terminal: it prints the cells as they finish
(those already done at once), then the same tables as a run that was followed from the start, and exits 1 when a cell
failed, the run failed or it was cancelled. `NAME/N` is what the platform prints when it queues a run
(`Queued: smoke/3 at ...`), and what every message that stops following names. A finished run prints its results.
`--json FILE` also writes the result. The run is looked for in the workspace `--workspace`, `OPENARENA_WORKSPACE` or
the saved choice gives ([Which workspace](#which-workspace)): a run of another workspace is not found.

##### When something goes wrong

Every row exits 1 (an `Error:` line) unless another code is given; Ctrl-C exits 130.

| situation | what the command says | what to do |
|---|---|---|
| not signed in | `` not signed in; run `openarena login` `` | sign in, or set `OPENARENA_API_KEY` and `OPENARENA_URL` |
| the address does not resolve | `Could not find <host>: the name does not resolve. Check the address (...)` | fix `OPENARENA_URL` or `login --url`, check the network |
| the connection is refused | `<host> refused the connection. The platform may be down or restarting, or the address or port is wrong` | check the address; try again later |
| no answer in time | `<host> did not answer in time.` and, for the request that starts a run, that the platform reads the datasets first | try again; the platform or the network is slow |
| a certificate is not accepted | `The security certificate of <host> was not accepted. Behind a company proxy, point SSL_CERT_FILE at your company's CA bundle` | set `SSL_CERT_FILE`, or fix the address |
| a proxy refuses | `A proxy between you and the platform refused the connection. Check HTTPS_PROXY and HTTP_PROXY` | fix the proxy settings, or ask for the host to be allowed |
| the connection is cut off | `The connection to <host> was cut off. The platform may be restarting` | try again in a moment |
| a web page instead of the API (the platform's offline page, or another site) | `<url> answered with a web page, not the platform's API: the platform is down or being updated.` | wait, or check the address is the web app's |
| the platform fails (5xx) | `The platform is not answering properly (<url> answered 503): it may be restarting.` | try again later |
| the request that starts a run gets no answer | `The platform did not confirm the run, which may or may not have been queued. Run the same command again within 15 minutes: it asks again with the same key, so you get that run, never a second one.` | run the same command again |
| the same command again, after that | `The last try of this command got no answer from the platform. Asking again with the same key, so it makes at most one run.` | nothing: it is following the run |
| the platform is lost while following | `Connection to the platform lost (...), trying again (1/16). The run goes on there.`, then `Connection to the platform is back.` | nothing; it waits about five minutes |
| the platform stays lost | `` ... Gave up after about 5 minutes. The run goes on there. Follow it again with `openarena runs follow NAME/N`, or open <page>. `` | `openarena runs follow NAME/N` once it is back |
| Ctrl-C while following (exit 130) | `` Stopped following. The run is not stopped: it goes on at <page>. Follow it again with `openarena runs follow NAME/N` `` | the same command |
| Ctrl-C before the platform answered (exit 130) | `Stopped before the platform answered, so a run may have been queued. Run the same command again within 15 minutes` | run the same command again |
| 401 while following | `` The platform no longer accepts the API key: it expired or was revoked. The run goes on there. Sign in again with `openarena login` ..., then follow it again with `openarena runs follow NAME/N` `` | sign in, then follow |
| 403 while following | `` The API key may no longer look at this run (...): `openarena whoami` shows its limit. The run goes on there. `` | ask for the permission, or `login --scope full`, then follow |
| the workspace does not exist (404 `No workspace named ...`) | `` There is no workspace 'x' on <url>. `openarena workspaces` lists the ones you can use; choose one with --workspace, OPENARENA_WORKSPACE, or `openarena login --workspace`. `` | pick one from the list |
| 404 while following | `The platform has no run NAME/N: it was deleted, or the number is wrong. There is nothing to follow.` | check the number on the platform's Evaluations page |
| a redirect | `<url> redirected to <address>; use that address instead.` | use the address it names |
| the run failed, or was cancelled | `The run failed: <why>. The log is at <page>` or `The run was cancelled on the platform: <page>` | read the log on the page |
| the platform restarted under the run and did not resume it | `The platform restarted under the run and has not resumed it; resume it from <page>` | resume it from the page |
| a cell failed in a run that succeeded | `N cell(s) failed: <model> × <dataset>`, after the tables | read each cell's reason above them |
| the run is done but its result cannot be read | `` The run is done, but its result could not be read: ... Read it at <page>, or try `openarena runs follow NAME/N` again later. `` | read it on the page, or follow again later |
| an API key that expires within a day (a warning, not an error) | `This API key expires <date>: a run that outlasts it cannot be followed.` | sign in again first, or follow the run later |

#### Resuming, and when to use `--no-cache`

The run keeps each cell's state in `<state-dir>/NAME/`. Running the same
`NAME` again with the same `--state-dir` skips every cell that completed,
reading its scores back, and re-runs the cells that failed, were interrupted
or were never reached. So:

- **Interrupted** (Ctrl-C, a closed laptop, a crash): run the same command
  again.
- **A cell failed** (`<model> failed: <why>`): fix the cause, run the same
  command again. Only the failed cells run. A missing key, a model server
  that was down or an unknown model id fails the cell
  (`no row got an answer: ...`), so this covers them too: no `--no-cache`.
- **Some rows scored 0** in a finished cell (a rate limit, a flaky call):
  the cell is kept as it is. To score those rows again, run with
  `--no-cache`. A Harbor trial that a task's changed tests gave no score
  (`unscored`) is the exception: the same command tries it again.
- **You changed what a finished cell depends on** (a dataset's config, the
  local files it reads, a reward, a model's `model` or params): run the same
  command again. Each finished cell is saved with a hash of those, so the cells
  it changed run again, one line each says why, and the others are kept.
  A Harbor cell whose reward or `metrics` alone changed is scored again from
  its trials: no agent runs. So is one whose tasks' `tests/` alone changed, when
  they [run in a sandbox of their own](guides/harbor-tasks.md#tests-that-score-finished-trials-again).
  Editing only a `description`, `tags`, a metric's `unit` or `range` (on one
  listed by its bare name too), or a dataset's `batch_size` changes nothing
  (with a pass@k metric, `batch_size` does change the score: add
  `--no-cache`). The hash does not see the value behind a `${NAME}`, the files
  of an environment's build folder, or rows that change behind a platform's or
  the Hub's name: after one of those, add `--no-cache`.

!!! warning "`--no-cache` throws away finished work"
    It deletes the saved state before starting, so every cell is paid for
    again. Never add it to resume a run, and do not leave it in a script you
    rerun after a failure.

#### Choosing `--batch-size`

A batch is the rows sent at once, so it is the concurrency knob. Higher is
faster, until you hit a provider's rate limit, a local server's memory, or
the number of sandboxes you can start for Harbor rows. The order of precedence
is `--batch-size`, then the evaluation's `batch_size`, then each dataset's own,
then 1.

| situation | batch size |
|---|---|
| a local model on one GPU (Ollama, vLLM) | low, 1 to 4; raise it while the server keeps up |
| a hosted API with a generous rate limit | 8 to 32 |
| rate-limit errors in the failed cells | lower it, then rerun: only the failed cells run |
| Harbor tasks, where each row is a sandbox | as many sandboxes as your provider or Docker host can hold |
| debugging one row's answer | 1, so errors are easy to follow |

Use the flag for a one-off change; put a value you want every time in
`evaluations.yaml`.

#### `--verbose` and `--json`

Without `-v`, a run prints one line when each cell starts and ends: enough for
CI logs. `-v` adds a progress bar per cell, useful in a terminal on a long
dataset. `-vv` prints a line per batch, useful to see where a run stalls.

`result.json` is always written in the run folder. `--json FILE` writes the
same content to a path you choose: an artifact path for CI, or a dated file to
keep a history. Its format is in
[Reading results](guides/results.md#resultjson).

#### When to use which setup

| goal | command |
|---|---|
| a first smoke run, on a few rows (`limit: 5` on the datasets) | `openarena evaluations run smoke -v` |
| resume after an interruption or a fixed failure | `openarena evaluations run smoke` (the same command, no `--no-cache`) |
| rerun after editing a dataset's config or its local files, a reward or a model | `openarena evaluations run smoke` (the cells it changed run again) |
| a fast run on a hosted API | `openarena evaluations run compare --batch-size 16` |
| CI: a clean run with a result to archive | `openarena evaluations run nightly --no-cache --json out/nightly.json` |
| keep two variants' runs apart | `openarena evaluations run smoke --state-dir .open-arena-b` |

??? details "A CI job, step by step"

    ```shell
    set -e
    cd my-arena
    openarena check configs                       # exit 1 on any config error
    openarena evaluations run nightly --no-cache --json out/nightly.json
    # exit 1 when a cell failed, after writing out/nightly.json
    openarena leaderboards run overall --no-eol --json out/ranking.json
    ```

    The run exits 1 when any cell failed, so `set -e` stops the job there,
    with `out/nightly.json` already written for the artifacts. `--no-cache`
    makes each nightly run independent of the last one; drop it if you would
    rather a retried job resume. `--no-eol` keeps the ranking
    from depending on the network. Keys come from CI secrets, which win over
    any `.env`.

See [Running evaluations](guides/evaluations.md) for the `evaluations.yaml`
fields, and [Harbor tasks](guides/harbor-tasks.md) for sandboxed runs.

### `openarena leaderboards run`

Ranks the models on the leaderboard saved as `NAME`, from the runs already
finished. It runs no model.

```shell
openarena leaderboards run NAME [--configs DIR] [--state-dir DIR] [--no-eol] [--json FILE]
```

| argument / option | type | default | effect |
|---|---|---|---|
| `NAME` | text | required | a key of `leaderboards.yaml`; an unknown name exits 1 and lists the ones there |
| `--configs DIR` | folder | `configs` | the configs folder holding `leaderboards.yaml` |
| `--state-dir DIR` | folder | `.open-arena` | where the runs are; every `*/result.json` under it is read |
| `--no-eol` | flag | off | leave out `eol_days`, the days before each model's announced end of life, which is looked up online |
| `--json FILE` | file | none | also write the ranking to `FILE`; parent folders are created |

It first validates the saved entry as `openarena check` does; one that does
not validate (a share or a budget the schema refuses) exits 1 with
`the leaderboard 'NAME' does not validate:`, each problem and its fix, and a
pointer to `openarena check configs/leaderboards.yaml`. Then it reads every
`result.json` under `--state-dir`, newest first, keeps the
newest score of each cell, applies the leaderboard's scope, weights and
budgets, and prints the datasets in scope, the share of each metric, and a
table: rank, model, score, each metric with ↑ or ↓ for which way is better,
and ★ on the Pareto frontier. Then a line for each model it left out:
`Not ranked <model>: <why>` (not scored on a dataset in scope, failed on it, or
a metric missing) or `Over budget <model>: <limit>`.

| exit | when |
|---|---|
| `0` | a ranking was printed, even if some models were not ranked |
| `1` | no configs folder; no leaderboard `NAME`; the entry does not validate; no `result.json` under `--state-dir` |

**About `--no-eol`.** End-of-life dates come from litellm's pricing table,
Azure's published retirement schedule, and OpenRouter for `openrouter/...` ids.
The online sources are cached for a day, and a shipped snapshot answers when
the network does not. Add `--no-eol` when you want the ranking to depend only
on your runs: offline, in CI, or when a model's lifetime is not something you
rank on. It removes the `eol_days` metric entirely, so a share you gave to
`eol_days` in `leaderboards.yaml` has nothing to weigh.

**The JSON.** `--json FILE` writes `leaderboard` (the saved entry, with its
`name`) and the ranking: `datasets`, `models`, `shares`, `axes`, `rows` (each
with `rank`, `model`, `score`, `values`, `on_frontier`), `skipped`, `gaps` and
`excluded`. Use it to feed a dashboard or to diff two rankings.

```shell
openarena leaderboards list
openarena leaderboards run overall
openarena leaderboards run math --no-eol --json out/math.json
openarena leaderboards run overall --state-dir ../shared-runs   # rank runs kept elsewhere
```

!!! tip "One state folder, many evaluations"
    A leaderboard ranks across every evaluation under the state folder. Run
    your evaluations into the same `--state-dir`, and one leaderboard can
    compare models that never ran in the same evaluation, as long as each is
    scored on every dataset in scope.

See [Leaderboards](guides/leaderboards.md) for scope, shares, budgets and how
the score is computed.

## What the platform holds

These read the platform you signed in to ([Signing in](#signing-in-to-a-platform)), in the workspace `--workspace`,
`OPENARENA_WORKSPACE` or `login --workspace` chooses ([Which workspace](#which-workspace); `default` when none is).
They ask for nothing a person with your permissions could not see in the web app, and an API key limited to `read`
(`openarena whoami` says) is enough for every one of them but `runs cancel`. Each prints a table, and `--json FILE`
also writes the platform's own answer, as received, for a script. What the platform sends is printed as text: control
characters and markup in a name are shown or dropped, never obeyed by the terminal. When it fails, the platform
cannot be reached, it refuses, or it is older than this `openarena` and lacks the endpoint, the command prints one
`Error:` sentence with what to do and exits 1, as `evaluations run --remote` does ([When something goes
wrong](#when-something-goes-wrong)).

### Registries on the platform

```shell
openarena models list --remote                          # what the default workspace holds
openarena datasets list --remote --workspace research
openarena evaluations list --remote --json evals.json
```

The same eight `list` commands as for a configs folder ([Registry listings](#registry-listings)), with `--remote`. The
columns are the ones that help pick; `models` and `datasets` add what only the platform knows:

| command | columns |
|---|---|
| `models list --remote` | `model` (the litellm id), `type`, input and output price in USD per million tokens (`—` when no table has one) |
| `datasets list --remote` | `type`, `rows` (known for an upload), `reward`, `description` |
| the others | as for a configs folder |

A row is one line: a description is cut to what the terminal leaves it (`…`), a long name or model id too, and a
short column (a price, a count) keeps its width; `--json` has every word. Below the table it says how many entries
there are and in which workspace. Without `--remote`, a person who is signed
in is told once, in a dim line under the table, that `--remote` lists the platform's; the local list is unchanged.

### Runs on the platform

```shell
openarena runs list [EVALUATION] [--limit N] [--json FILE]
openarena runs show NAME/N [--json FILE]
openarena runs cancel NAME/N [--yes]
```

**`runs list`** prints the workspace's runs, newest first (those of `EVALUATION` when it is named): the run, its status,
cells done of total, its score, its cost and when it started. The score is the mean final reward of the cells that
succeeded, a cell that failed or is still running adding none; the cost is what its cells' `usage` records (models
under test, judges, embeddings, sandboxes) added up in USD, `—` when none was recorded. `--limit N` (default 20) shows
that many; the line below says how many there are. `--json` writes every run, not only those shown.

**`runs show NAME/N`** prints the run: a header line (status, cells, score, cost, start, how long it worked), why a cell
or the run failed, then for a run that succeeded the result table per dataset, as `evaluations run` prints it, and
under it `Total cost`. A table of the cost per model and kind of spend (models, judges, embeddings, sandboxes) follows
only when more than one kind was spent, since one kind is the table's own `cost` column. A run with no result yet (queued, running, failed, cancelled) prints where
each cell is instead. It reads, so it exits 0 whatever the run's status (`runs follow` is the one that exits 1 on a failed
cell). `--json FILE` writes the platform's result as received; for a run that has none it writes nothing and exits 1,
after printing the run.

**`runs cancel NAME/N`** drops a queued run, or stops a running one and discards its result (what the platform's
Cancel button does). It needs the permission to manage evaluations: a key made with `--scope read` or `run` is
refused, and the sentence says so and how to get a key that may (`openarena login --scope manage`, or `full`) or whom to ask. It asks first, saying what
the run is and how far it got; `--yes` skips the question, as a script must. Answering no prints `Not cancelled.` and
exits 0, and with no terminal and no `--yes` it exits 1 without cancelling. A run that already ended is left as it is:
the command says so and sends nothing.

### Leaderboards on the platform

```shell
openarena leaderboards show NAME [--json FILE] [--verbose] [--workspace NAME]
```

Prints the saved leaderboard NAME ranked by the platform, over its scope and shares, as its page ranks it: a table
with a row per model (score, each weighted metric, ★ for the frontier), then the models left out and why: a line each up to three of them, otherwise one line that counts them
(`21 models not ranked`), and `--verbose` lists each with why. It is the
platform's own ranking, so it needs no `.open-arena` folder and no finished run of yours; `leaderboards run` ranks the
finished runs under a state dir instead. A leaderboard of Harbor tasks ranks by pass rate: `show` prints the plain
columns of its rows and says so, and the platform's page has the full view. A leaderboard with no scores yet is a
sentence from the platform ("No run has succeeded yet"), exit 1.

## Pulling and pushing registries

```shell
openarena pull [DEST] [--force] [--workspace NAME]
openarena push [PATH] [--prune] [--dry-run] [--yes] [--workspace NAME]
```

`pull` and `push` keep a configs folder and a platform workspace the same, in both directions, the way `git pull` and
`git push` keep two copies of a repository. Both use the workspace `--workspace`, `OPENARENA_WORKSPACE` or `login
--workspace` chooses ([Which workspace](#which-workspace)), and what the platform lets *you* do: `push` goes through
the registries' own endpoints (the ones the web app saves with), so a member who may write models and nothing else
pushes models and is refused the rest, as in the app. It never needs the admin-only workspace import, which makes a new
workspace instead of changing one.

**`openarena pull [DEST]`** writes the eight registries of the workspace as `DEST/<registry>.yaml` (`DEST` is
`./configs` by default), the files `openarena init` lays out and `check` reads. A registry the workspace holds empty
is not written. It reads, and changes nothing on the platform. A file that already exists and differs from the
platform's is left alone: `pull` lists, per file, the entries that are only on the platform, those that differ (with the
fields), and those only in the file, writes nothing, and exits 1. `--force` replaces those files whole (comments and
entries only the file had are lost, so commit yours first). A file that holds what the platform holds is not touched.
What is pulled is registries only: an environment's build folder, Harbor task folders and uploaded dataset files stay
on the platform (`push` sends the first two), and a dataset that reads an upload says so.

**`openarena push [PATH]`** sends `PATH` (a configs folder, `./configs` by default, or one registry file such as
`models.yaml`) to the workspace. It reads the platform, compares entry by entry, and prints the plan before anything
changes: per registry, how many entries it would add, change, and leave alone, the ones only the platform has, and a
line per addition (`+`), change (`~`, with the fields it sends) and deletion (`-`). It also sends the folders those
entries run on: [the Harbor tasks and the environments' build files](#task-folders-and-environment-files).

- **An evaluation that names `agent_servers` stays in the folder**, on a line of its own (`·`), since the platform does
  not run them yet; the rest is sent.
- **Nothing is deleted** unless `--prune`, which adds the entries the platform has and the files do not to the plan as
  deletions, listed. Without it they stay, and the plan says how many.
- **`--dry-run`** prints the plan and stops. **`--yes`** applies it without asking; without it, it asks, a no (or no
  terminal) changes nothing.
- A change sends only the **fields that differ** (a `PATCH`), a block such as `harbor:` being one field, sent whole. A
  field taken out of the file, or out of a block, goes back to its default. A new entry is sent whole (a `POST`). It
  applies in the order the registries refer to each other (models, rewards, MCP servers, A2A agents, environments,
  datasets, evaluations, leaderboards); deletions go the other way round.
- The engine's `check` is a pre-flight **only for the entries the push would send**: an error in one is printed and
  nothing is pushed, while an entry the platform already holds as it is, even one `check` dislikes, does not block the
  rest. The pre-flight does not load the engine's framework (it would take a minute, and it cannot load on Windows), so
  it leaves the reward types and the dataset providers' settings to the platform, which checks them and has the last word.
- A refusal is said per entry, with the platform's own reason. A refusal for a missing permission names it (`You need
  models.write in default`) and the rest of that registry is skipped, the other registries still go; other refusals
  (a name taken meanwhile, a value the platform rejects) skip only that entry. If the platform cannot be reached
  mid-push it stops, says the change in flight may or may not have been made, and lists what was not tried. It
  exits 1 whenever a change was not made; running the same command again plans only what is left.

What the platform sends is printed as text, as everywhere in this chapter.

### Task folders and environment files

A dataset of `type: harbor_tasks` is only a list without its tasks, and an environment's Dockerfile copies files from
its build folder. `push` sends both, read from the same places a run reads them:

| what | from | how it is sent |
|---|---|---|
| the tasks of each `harbor_tasks` dataset in `datasets.yaml` | the folders `config.tasks` names, or every task under `config.path` | before the registries |
| the build files of each environment in `environments.yaml` | `environments/<name>/environment/`, beside `configs/` | after the registries |

Each folder is compared by its content and sent whole, in one request, only when it differs. A change of line endings
alone (CRLF for LF), or of a file's mode (`chmod +x`), is not seen. Scripts (`.sh`, or a first line that starts with `#!`)
and Dockerfiles go with Unix line endings, any other file as it is. The plan shows each folder with its number of files
and its size, and **names every file an update removes** from the platform and the datasets that run the task it
replaces. A folder somebody changed on the platform after the plan was made is left as it is, and `push` says so. No
task is ever deleted, `--prune` or not.

**Names.** On the platform the tasks of a workspace are in one folder, so the dataset is sent with `path: tasks` and an
explicit `tasks:` list; your files do not change. A task has its folder's name there, or `<folder>-<task>`, `<folder>`
being the last part of `config.path`: the task `sum` of `tasks/math` is `sum` or `math-sum`. `push` takes the one your
dataset already lists there, else the first that is free or already holds the same content.

A task there is **updated** only when your dataset lists it. If another dataset lists it too and is not sent from the
same folder, a colleague's for one, theirs stays as it is and yours is sent under the other name. When neither name can
be used, `push` stops and asks you to rename the folder. Two people who push a dataset of the same name push the same
dataset: read the plan, which says whose task an update replaces and, for each dataset, the tasks it gains and the ones
it no longer runs. A dataset there with no list runs every task of the workspace, until a push gives it one.

A task that is in `config.tasks`, not on this computer but on the platform, stays in the list. A `path` where no task is
found stops the push, unless the platform's dataset has the same `config`.

**What does not travel.** Nothing at all is pushed, and the file is named, when a folder to send holds:

- a file that keys are kept in: `.env`, `.env.*`, `*.env`, `.envrc`, `.netrc`, `.npmrc`, `.pypirc` (`.env.example`,
  `.env.template`, `.env.sample` and `.env.dist` are fine), or a private key;
- the value of a secret of yours: a variable of this shell or of the workspace's `.env` whose name says secret, or any
  variable the registries refer to as `${NAME}`; or text shaped like an issued key (`sk-…`, `hf_…`, `ghp_…`, `AKIA…`);
- a link to a folder, to nothing, or to a file outside (a link to a file inside is sent as that file);
- more than the platform takes: for a task 20 MB a file, 200 MB in all, 12 levels and a name of 64 characters; for an
  environment 5 MB, 50 MB and 8 levels, `environment/` included; for both, 127 MB once zipped.

What tools leave behind (`.git`, `__pycache__`, `.DS_Store` and the like) and empty folders are not sent. Nor are an
environment's `task.toml` and `environment/Dockerfile`: the platform writes them from the entry. An environment with no
file here is left as it is there, since `pull` does not bring its files.

A platform older than these requests, or an API key that may not see tasks, still gets the registries, with a line
saying why the folders stayed here. A `harbor_tasks` dataset it already has keeps its `path` and `tasks`, and `push` names
it; its other settings are sent. On an older platform, a `tasks:` list over the same `path` is sent too.

### Secrets never travel

A key is not part of a registry file. In what the platform serves, the values under an entry's `headers` and `env`
(an MCP server's, an A2A agent's, an environment's) and under a key named like a secret (`api_key`, `token`,
`password`, `secret`, `credentials`) are keys. `pull` writes each as a reference to a variable, which the engine
reads from the environment (`.env`) when it runs the entry ([Environment variables](#environment-variables)):

| the platform has | the file gets |
|---|---|
| `headers: {Authorization: "Bearer sk-live-…"}` on the MCP server `tools` | `Authorization: Bearer ${TOOLS_AUTHORIZATION}` |
| `env: {GITHUB_TOKEN: "ghp_…"}` | `GITHUB_TOKEN: ${GITHUB_TOKEN}` |
| a masked value (`••••6789`, what a member without write sees) | `${TOOLS_AUTHORIZATION}`: a mask is never written either |
| a value that already is `${NAME}` or `Bearer ${NAME}` | the same, as written |

and lists the variables to set. `push` refuses an entry that holds a key written out (nothing at all is pushed, and the
message names the entry, never the value): write `${NAME}` instead. A reference you write in a **new** entry is sent as
written: the platform stores the reference, and where it is read from is the platform's rule. For an entry the
platform **already holds**, a field you did not touch is not sent at all; a field you did change that contains a
reference you left as pulled (adding one header beside `Authorization`, say) is sent with that reference put back to the
value the platform itself had sent for it, so the change does not erase the key. That value only goes back to the
platform it came from, never to a file or the screen. To set or rotate a key, use the entry's page in the web app.

### How the platform's entries map to the YAML

An entry the platform serves is the engine's entry under its `name`, plus what the platform computes. `pull` keeps the
engine's fields and drops the rest, and `push` compares in the same form, so an entry you did not edit since a `pull` or a
`push` is *unchanged* however the platform words its defaults: an empty `tags`, a `None`, a field at its default are left
out of both, inside a block such as `harbor:` or `healthcheck:` too. Only the `agent` of a `harbor:` block is always named,
default or not, so the file says what is measured. Values are compared as the engine reads them, a tag in lower case and a
Dockerfile without the blank lines around it, and what is under `config:` as it is written. The platform keeps the tag
`reasoning` itself, on the models that set `supports_reasoning: true` and on no other, so with or without it in the file
nothing has changed.

| registry (file) | endpoint | write permission | left out of the file (the platform's own) |
|---|---|---|---|
| `models` | `/models` | `models.write` | provider, vendor, end-of-life, prices and their source, availability, last run price, tools, last check, position |
| `rewards` | `/rewards` | `rewards.write` | position, the `block` form of the reward |
| `datasets` | `/datasets` | `datasets.write` | vendor, kind, rows, position |
| `mcp_servers` | `/mcp-servers` | `mcp.write` | last check, position |
| `a2a_agents` | `/a2a-agents` | `a2a.write` | last check, position |
| `environments` | `/environments` | `environments.write` | which datasets use it, last check, position |
| `evaluations` | `/evaluations` | `evaluations.run` (add or change), `evaluations.manage` (delete) | the Harbor harnesses set in the web app (`harbor`) |
| `leaderboards` | `/leaderboards` | `leaderboards.write` | `hidden_series` |

What is on that right-hand side is never sent, so a `push` leaves it as it is on the platform. The platform may refuse
a change a registry file can express: a model's `type` cannot change once saved, for instance; the refusal names the
entry and the field. What the platform's `PATCH` does not take cannot be pushed as a change: delete and add the entry
(`--prune`), after looking at what depends on it.

## Signing in to a platform

An Open Arena platform is the arena app a team runs: the same engine behind a
web app, with its members, permissions and leaderboards. `openarena login`
gives this terminal an identity there, the way `gh auth login` does, without
anyone copying an API key by hand.

```shell
openarena login                                   # the hosted platform: prints a code, opens the browser
openarena login --url https://staging.atena-openarena.com   # another platform
openarena whoami                                  # Ada (ada@example.com) in org-one on https://arena.example.com
openarena logout                                  # revokes the API key, forgets it
openarena workspaces                              # the organisation's workspaces; → marks the one commands use
```

| variable | for |
|---|---|
| `OPENARENA_URL` | the web app's address, instead of `--url` |
| `OPENARENA_WORKSPACE` | the workspace commands on the platform use, instead of the one `login --workspace` kept (`--workspace` wins over both) |
| `OPENARENA_API_KEY` | the API key `whoami` uses instead of the saved sign-in, for CI, with `OPENARENA_URL` or else the saved address |

**`openarena login`** asks the platform for a code and prints it alone on its own line, then `Check that your
browser shows the same code, then approve.`, and opens `<url>/device?code=BCDF-GHJK` in your browser (with
`--no-browser`, or when no browser can be opened, it prints that address instead). You
sign in there, if you are not, read which organisation the terminal would act
in, check the code is the one your terminal shows, and approve. The terminal, waiting meanwhile, is handed an API key and
keeps it in your system keyring (macOS Keychain, Windows Credential Manager, the Secret Service on Linux); the
address, the expiry and who you are go in `credentials.json` under your user config folder, readable by you
only. With no keyring (a server with no desktop session, say) the API key goes in that file too, readable by you
only, and `login` says so once. A `credentials.json` an older version wrote, API key and all, keeps working, and
loses its API key the next time you sign in. Press Ctrl-C to stop waiting; the code lives ten minutes.

| option | default | what it does |
|---|---|---|
| `--url URL` | `OPENARENA_URL`, else `https://atena-open-arena.com` (the hosted platform; never the last one signed in to, and it does not ask) | the platform's web app, not its API; `https://` (plain `http://` only for this machine), and the API key never follows a redirect |
| `--name NAME` | `openarena on <this host>` | what the API key is called in the platform's list of API keys |
| `--scope read\|run\|manage\|full` | `full` | what to ask the API key be limited to: `read` looks, `run` also submits runs, `manage` also cancels and deletes them, `full` has no limit of its own. It is only a request: the person approving it in the browser decides, and a platform before scopes ignores it |
| `--no-browser` | off | print the address instead of opening it, for a remote shell |
| `--workspace NAME` | the one kept now, when you sign in to the same platform again | the workspace commands use when they name none (`default` clears it); kept in `credentials.json` with the sign-in, and checked against the platform's rule for a name, not against its list |

The API key acts as you in the organisation you approved it in, with the
permissions you hold there, and never as an admin; it lasts 30 days unless you
chose another length (up to 365) in the approval (a key made on the Profile page lasts 90). Signing in again revokes the
API key it replaces. Making one needs the platform's `tokens.make`
permission, which an admin grants: without it the page says so. You may revoke
an API key from the Profile page any time, or here with `openarena logout`, which
revokes it, then deletes it from the keyring and the file; if the platform cannot be reached it exits 1,
keeps both and names the API key, so you can try again; `--force` forgets it here anyway, and then the
API key is yours to revoke from the Profile page.

**`openarena whoami`** asks the platform who the saved API key belongs to and prints
the name, email, organisation, what the API key is limited to (`read`, `run`, `manage`, `full` for no limit, or the number of permissions when it is none of those) and its expiry, then the workspace commands will use and where that came from (`OPENARENA_WORKSPACE`, `login --workspace`, or none chosen, which is `default`). It exits 1, saying to sign
in again, when the API key has expired (it does not ask the platform) or the platform no longer accepts it; an
API key that expires within seven days is warned about.

**In CI**, make an API key on the Profile page and set `OPENARENA_URL` and `OPENARENA_API_KEY`:
they win over the saved sign-in for `whoami`, and nothing is written to disk. `OPENARENA_API_KEY` alone is
sent to the address you last signed in to, and with no saved address it is an error, never the saved API key.
`logout` only ever touches a saved sign-in. An `OPENARENA_API_KEY` that is the length of a current
API key but whose last six characters (its checksum) do not match the rest is refused at once as a typo or a cut-off
paste, before any call.

### Workspaces

```shell
openarena workspaces [--workspace NAME]
```

Lists the workspaces of the organisation your API key acts in (`GET /workspaces`): a table of name, datasets, models,
evaluations and runs, `→` marking the one commands use now (`--workspace`, `OPENARENA_WORKSPACE`, what `login --workspace`
kept, else `default`). When the one in use is not among them it says so, with the same sentence a run gives, and exits 0
because the list itself was read. Other organisations' workspaces are never listed.

### Your API keys

```shell
openarena keys list                # ID, name, scope, dates; * marks the one this terminal uses
openarena keys list --json         # the platform's list, for a script
openarena keys revoke 3f9a1c0b2d4e # refused from the next request on
```

`keys list` shows the API keys you made on the platform, from the Profile page or by signing in, never their
secrets; `SCOPE` is `full` for a key that has no limit. It works with any of your API keys, whatever it may do.
`keys revoke ID` revokes one of yours by its `ID`: it needs the platform's `tokens.make` permission when you run it
with an API key rather than from the Profile page, and it refuses the API key this terminal is signed in with:
`openarena logout` revokes that one and forgets it.

Signing in sends the platform nothing about your runs: it only proves who you are. A run goes there only with
`openarena evaluations run NAME --remote` ([On the platform](#on-the-platform)); every other run stays in `.open-arena/`.
