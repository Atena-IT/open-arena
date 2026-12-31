# Agent guide: open-arena

The repository of **openarena**, an evaluation engine and its `openarena`
command: YAML registries (models, rewards, datasets, MCP servers, A2A agents,
environments, evaluations, leaderboards) in, a sweep of every model on every
dataset out, ranked on leaderboards. A uv project, Python 3.12+.

`CLAUDE.md` imports this file (`@AGENTS.md`): edit `AGENTS.md`.

## Layout

- `src/openarena/config/` is the one strict schema. `entries.py` holds a model
  per registry entry, each refusing a field it does not know; `__init__.py`
  (`Config`) reads a run's `config.yaml` and resolves references by name;
  `check.py` lists a registry's problems, each with its line and fix.
- `src/openarena/evaluate.py` (`run_sweep`) runs the cells, model by model, one
  `GridSearch` tuner per dataset; a finished cell is cached in the run's state.
  `results.py` (`SweepResults`) reads the cells off the tuners into the rows a
  run reports.
- `src/openarena/programs/` builds the program a dataset kind is answered by:
  `generator`, `agent` (MCP tools), `a2a`, `embedding`, `tools`, `harbor`.
- `src/openarena/datasets/` are the dataset providers (`platform.py` is what
  the ones reading a platform share), `rewards/` the reward catalog and the
  engine's own rewards, `leaderboard.py` gathers and ranks.
- `src/openarena/rendering.py` renders a dataset's templates within limits, in a process of its own: it
  imports nothing of the framework, which that process would take seconds to load. `prompts.py` has a program's
  `prompt_template` rendered there too.
- `src/openarena/executors.py` is where an evaluation runs: an `Executor` takes a name and gives the
  result, `LocalExecutor` is the sweep in this process, which `openarena evaluations run` calls.
- `src/openarena/remote.py` is `RemoteExecutor`, the `Executor` behind `openarena evaluations run --remote`: it asks
  a platform to run the saved evaluation (`POST /runs`, one `Idempotency-Key` per run, remembered when unanswered) and
  follows it, or follows a run already there (`openarena runs follow`).
- `src/openarena/login.py` is `login`, `whoami` and `logout`: a device sign-in to an Open Arena
  platform, the API key kept in the system keyring, or in the user's config folder when there is none.
- `src/openarena/cli/` is the `openarena` command; `templates/default/` is what
  `openarena init` writes, and `src/openarena/skills/` the Agent Skills it
  copies into a workspace.
- `docs/` + `mkdocs.yml` is the documentation site, built by Zensical,
  published to GitHub Pages from `main` (`.github/workflows/docs.yml`).

## Rules

- **Docs, skills and templates follow the code.** A change to a field, a
  reward, a provider or a command changes the guide and the skill that teach
  it. `tests/test_docs.py` and `tests/test_skills.py` check every YAML example
  they show against the engine, and that the CLI reference names every command
  and option.
- **The init template runs as written**: `openarena check` is clean on it, and
  `tests/test_cli.py` checks what it writes.
- **No invented field or name**: lists in the docs (reward types, providers,
  model params, Harbor agents) are read from the engine.
- **Tests run without network or keys**; fake the sweep or the provider.

## Commands

```bash
uv sync
uv run pytest
uvx ruff@0.15.18 check .
uv run --group docs zensical build --clean --strict
uv run --group docs zensical serve -a localhost:8100
```
