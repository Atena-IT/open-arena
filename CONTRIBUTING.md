# Contributing to openarena

Thanks for helping. Bug reports, new dataset providers, rewards, agents,
fixes to the docs: all of it is welcome.

This page is everything a first contribution needs: how to set up, where
things live, how to test, what CI runs, how to write the pull request, and what
a review looks for.

## Ways to contribute

- **A bug or an idea**: open an [issue](https://github.com/Atena-IT/open-arena/issues/new/choose), with the bug report or the feature request form.
- **A vulnerability**: never in a public issue. See [SECURITY.md](SECURITY.md).
- **A change of your own**: for anything larger than a fix, open an issue first
  and say what you plan, so no one spends a week on a change that will not be
  merged.

## Set up

openarena is a [uv](https://docs.astral.sh/uv/) project on Python 3.12 to 3.14.
`uv sync` gets the Python it needs (`.python-version` says 3.12) and installs
the dependencies, so you need no Python of your own first.
It runs on macOS and Linux; on Windows, work inside WSL2.

```shell
git clone https://github.com/Atena-IT/open-arena && cd open-arena
uv sync
export ARENA_TELEMETRY=0     # your own runs are not usage (see Telemetry in the README)
uv run openarena --help
```

A change to the dependencies in `pyproject.toml` commits `uv.lock` too (`uv add` writes it): CI installs with
`uv sync --frozen`, which takes the lock as committed.

## Where things live

| path | |
| --- | --- |
| `src/openarena/config/` | the schema: one model per registry entry, a run's config, `check` |
| `src/openarena/evaluate.py` | `run_sweep`, every model × dataset cell |
| `src/openarena/results.py` | the cells read off the tuners, as the rows a run reports |
| `src/openarena/programs/` | the program each dataset kind is answered by |
| `src/openarena/datasets/` | dataset providers; `platform.py` is what the ones reading a platform share |
| `src/openarena/rendering.py` | a dataset's templates, rendered within limits in a process of its own |
| `src/openarena/rewards/` | the reward catalog and openarena's own rewards |
| `src/openarena/leaderboard.py` | `board` gathers results, `rank` scores them |
| `src/openarena/harbor.py` | Harbor tasks, agents and sandboxes |
| `src/openarena/executors.py` | where an evaluation runs: `LocalExecutor` is the sweep in this process |
| `src/openarena/remote.py` | `RemoteExecutor`: runs a saved evaluation on a platform and follows it |
| `src/openarena/login.py` | `login`, `whoami` and `logout`: the sign-in to a platform |
| `src/openarena/telemetry.py` | the anonymous usage event (the README's Telemetry section is its notice) |
| `src/openarena/cli/` | the `openarena` command, and the `init` template in `cli/templates/default/` |
| `src/openarena/skills/` | the Agent Skills `init` copies into a workspace |
| `tests/` | the tests, one file per area |
| `docs/`, `mkdocs.yml` | the documentation site, built by [Zensical](https://zensical.org) |

The schema is strict: each registry entry refuses a field it does not know.

## Tests

```shell
uv run pytest                                  # all of them
uv run pytest tests/test_cli.py                # one file
uv run pytest tests/test_cli.py -k name        # the tests whose name has `name`
uv run pytest tests/test_cli.py::test_refuses_to_overwrite_without_force   # one test
```

The tests need no network and no keys, and a test must not add either:

- `tests/conftest.py` turns telemetry off, points the usage event at a closed
  port, and keeps every test from reading your own sign-in to a platform.
- A test fakes the model; it never calls one. `_fake_model` in
  [`tests/test_sweep.py`](tests/test_sweep.py) replaces the model call and runs
  `run_sweep` end to end: copy it for a test of a sweep, a program or a reward.
- A test fakes a provider's SDK or a platform too. The `platform` fixture in
  [`tests/test_platform_read.py`](tests/test_platform_read.py) is a platform on
  a local port.

A new feature or a fix brings a test that fails without it.

Some tests guard what users read and run, not the code:

- `tests/test_docs.py` and `tests/test_skills.py` check every YAML example in
  the docs and the skills against the engine, and that the CLI reference names
  every command and option.
- `tests/test_examples_load.py` reads the rows of every dataset example.
- `tests/test_cli.py` checks that `openarena init` writes a workspace on which
  `openarena check` is clean.
- `tests/test_telemetry.py` checks that the README's Telemetry section lists
  what the event holds. Change the event and that section together.

### Golden results

The same inputs give the same scores after every change. `tests/test_golden.py`
runs a small workspace (`tests/golden/workspace/`: a plain dataset, a
tool-calling one and a judged one, three models and a judge, two leaderboards)
through `openarena evaluations run` and `openarena leaderboards run`, with only
the providers faked, and compares three files exactly:

| file | holds |
| --- | --- |
| `tests/golden/scores.json` | every cell's reward, metrics and cost, and each dataset's Pareto frontier |
| `tests/golden/ranking.json` | what `leaderboards run --json` writes: the ranking, each metric's part in it, who a budget left out |
| `tests/golden/prompts.json` | every request a model received: instructions, row, schema, tools, settings |

A change that moves a score, a cost, a ranking or a request fails it, and the
failure names what moved. A new version of synalinks or litellm can do that with
no change of ours.

A move you did not intend is a bug: fix it. One you did intend is recorded on
purpose, on your machine:

```shell
UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py
```

Read the diff, and commit the files with the change that moved them. **The pull
request's description says why the numbers or the requests moved.** CI never
rewrites them: a missing or different file fails there.

The models' prices and canned replies are in
`tests/golden/workspace/replies.yaml`. A change to that workspace moves the files
too, and is explained the same way.

## Code style

Lint with the Ruff version CI pins, with no configuration beyond its defaults:

```shell
uvx ruff@0.15.18 check .
```

The pin is written in `.github/workflows/tests.yml`, in `AGENTS.md` and here: raise it in all three.

The conventions the reviews hold a change to:

- **Docs, skills and templates follow the code.** A change to a field, a
  reward, a provider or a command changes the guide and the skill that teach
  it.
- **The `init` template runs as written.**
- **No invented field or name**: the lists in the docs (reward types,
  providers, model params, Harbor agents) are read from the engine.
- **Tests run without network or keys.**

## Docs

The site is `docs/` and `mkdocs.yml`. Build it the way CI does, and preview it
while you edit:

```shell
uv run --group docs zensical build --clean --strict    # the site, into site/
uv run --group docs zensical serve -a localhost:8100   # preview at http://localhost:8100
```

`--strict` makes a warning fail the build, a broken link for one. A change to a field, a reward, a provider or a command changes its guide
(`docs/guides/`, `docs/cli.md`) and its skill (`src/openarena/skills/`) in the
same pull request.

## Continuous integration

Two checks run on every pull request, and both must be green to merge:

| check | workflow | what it runs |
| --- | --- | --- |
| **Ruff and pytest** | `.github/workflows/tests.yml` | `uv sync --frozen`, `uvx ruff@0.15.18 check .`, then, even when Ruff fails, `pytest -q` in parallel (pytest-xdist, one process per core, each file whole in one process), on Ubuntu |
| **Docs, build** | `.github/workflows/docs.yml` | `uv sync --frozen --group docs`, `zensical build --clean --strict`, and a check that every page of the site was written |

On `main` the docs workflow also publishes the site to GitHub Pages. A release
tests the built package too, on Linux and macOS with Python 3.12, 3.13 and
3.14: see [Releasing](docs/releasing.md).

## Pull requests

Before you push, run the tests, Ruff and the docs build above: they are what CI runs.
Open the pull request against `main`. One pull request is one change, small
enough to review. A pull request's title, and each of its commits, follows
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

The description says:

- what was wrong or missing, with a concrete case;
- what changed;
- how you checked it;
- why a file under `tests/golden/` changed, if one did ([Golden results](#golden-results));
- the issue it closes.

### The changelog

Do not edit `CHANGELOG.md`. Add a `## Changelog` heading to the description,
with one line for each change a user will notice, written for a user:

```markdown
## Changelog
- **Fixed**: a metric that returns a list no longer fails the whole cell.
```

Use `**Added**`, `**Changed**`, `**Removed**`, `**Fixed**` or `**Security**`.
The release pull request collects these lines into `CHANGELOG.md`. A
pull request that changes only the docs, the tests or the workflows needs none.

## Review and merge

Every pull request gets a review, and a maintainer merges it. A review holds
the change to the conventions under [Code style](#code-style), and looks for:

- a test that fails without the change;
- the docs, the skills and the `init` template changed with the code;
- for a changed [golden file](#golden-results), a reason in the description that
  accounts for the new values: the reviewer accepts them, not only the code;
- the two CI checks green;
- one change in the pull request, and a description that says what, why and how
  you checked it.

## Releases

Maintainers publish releases from GitHub; [Releasing](docs/releasing.md) is the
procedure.

## License

openarena is under the [Apache License 2.0](LICENSE). A contribution you send
is under the same license.
