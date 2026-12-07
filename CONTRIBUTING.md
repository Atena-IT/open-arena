# Contributing to openarena

Thanks for helping. Bug reports, new dataset providers, rewards, agents,
fixes to the docs: all of it is welcome.

- **A bug or an idea**: open an [issue](https://github.com/Atena-IT/open-arena/issues/new/choose), with the bug report or the feature request form.
- **A vulnerability**: never in a public issue. See [SECURITY.md](SECURITY.md).
- **A change of your own**: for anything larger than a fix, open an issue first
  and say what you plan, so no one spends a week on a change that will not be
  merged.

## Set up

openarena is a [uv](https://docs.astral.sh/uv/) project on Python 3.12 to 3.14.
It runs on macOS and Linux; on Windows, work inside WSL2.

```shell
git clone https://github.com/Atena-IT/open-arena && cd open-arena
uv sync
export ARENA_TELEMETRY=0     # your own runs are not usage (see Telemetry in the README)
uv run openarena --help
```

The [README's Development section](README.md#development) maps the source
tree: where the schema, the sweep, the programs, the providers and the CLI live.

## Before you open a pull request

Run what CI runs, and the docs build:

```shell
uv run pytest                                          # no network and no keys needed
uvx ruff@0.15.18 check .                               # the Ruff CI runs
uv run --group docs zensical build --clean --strict    # the docs site, into site/
```

CI (`.github/workflows/tests.yml`) runs Ruff and pytest on every pull request,
and the docs workflow builds the site with `--strict`. A warning fails it.

What the reviews hold every change to:

- **Docs, skills and templates follow the code.** A change to a field, a
  reward, a provider or a command changes the guide and the skill that teach
  it. `tests/test_docs.py` and `tests/test_skills.py` check every YAML example
  they show against the engine, and that the CLI reference names every command
  and option.
- **The `init` template runs as written**: `openarena check` is clean on what
  `openarena init` writes, and `tests/test_cli.py` checks it.
- **No invented field or name**: the lists in the docs (reward types,
  providers, model params, Harbor agents) are read from the engine.
- **Tests run without network or keys**: fake the sweep, the model or the
  provider's SDK.

## Pull request titles

A pull request's title, and each of its commits, follows
[Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): what is true after the change`.

| type | for |
| --- | --- |
| `feat` | something users can do that they could not before |
| `fix` | something that was wrong and now is not |
| `docs` | the docs site, the README, the skills |
| `test` | tests only |
| `refactor` | the same behaviour, different code |
| `chore` | dependencies (`chore(deps)`), releases (`chore(release)`) |
| `build` | how the package is built and pinned (`build(deps)`) |
| `ci` | the workflows in `.github/` |

The scope is the part of the engine it touches: `datasets`, `models`,
`rewards`, `evaluate`, `programs`, `harbor`, `leaderboard`, `cli`, `tracing`,
`observability`, `telemetry`, `skills`. The summary says what the change does, in plain words.
For example:

```text
fix(evaluate): a metric that returns a list no longer fails the whole cell
feat(leaderboard): dataset_tags, a saved leaderboard's datasets chosen by tag
chore(deps): harbor 0.27, without the workarounds it made useless
```

The description says why, what changed, and how you checked it. Link the issue
it closes.

## Releases

Maintainers publish releases from GitHub; [Releasing](docs/releasing.md) is the
procedure.

## License

openarena is under the [Apache License 2.0](LICENSE). A contribution you send
is under the same license.
