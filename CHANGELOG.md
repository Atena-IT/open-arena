# Changelog

What changed in each version of `open-arena`, the package of the `openarena`
command, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0.0, a minor version may
change the configuration or the API.

## [Unreleased]

### Added

- `openarena pull [DEST]` and `openarena push [PATH]` keep a configs folder and the signed-in platform's workspace the
  same. `pull` writes the workspace's registries as the engine's YAML and leaves a file that differs from the
  platform's alone unless `--force`; `push` shows a plan (added, changed, unchanged per registry, deletions only with
  `--prune`), applies it on a yes or `--yes` (`--dry-run` stops at the plan), sends only the fields that changed, and
  goes through each registry's own endpoint, so a member pushes what they may write and a refusal names the missing
  permission. Keys never travel: a secret is written as a `${NAME}` reference and a key written out is refused.
- `openarena <registry> list --remote`, `runs list`, `runs show NAME/N`, `runs cancel NAME/N` and `leaderboards show NAME`
  read what the platform you signed in to holds, in the workspace `--workspace` chooses: the registries with the prices
  and row counts that help pick, the runs newest first with status, score and cost, a run's result and cost, and a
  saved leaderboard's ranking as its page ranks it. `--json FILE` writes the platform's own answer, `runs cancel` asks
  first (`--yes` for a script), and a platform that is unreachable, refuses, is older than the CLI or sends a shape the
  CLI cannot print is said in one sentence, never a traceback. A signed-in `<registry> list` without `--remote` stays
  local and says once that `--remote` lists the platform's; `list --json` also works on a configs folder.
- `openarena login`, `whoami` and `logout`: sign this terminal in to an Open Arena platform by approving
  a code in its web app, with no API key copied by hand. The API key is kept in the system keyring (a file in the
  user's config folder, mode 0600, when there is none, with one warning), an API key past its expiry is refused
  before any call and one near it is warned about, and `OPENARENA_API_KEY` (with `OPENARENA_URL`, or the saved address)
  stands in for it in CI.
- `openarena evaluations run NAME --remote` runs the evaluation saved under NAME on the platform you signed in to, with
  the platform's own models, datasets and keys, and follows it to the end: it prints the run's id and page, each cell
  as it finishes, and the same tables as a local run, and exits 1 when a cell failed. `--dry-run` prints the plan and
  its estimated cost and queues nothing. A request lost on the way is sent again with the same `Idempotency-Key`, so
  it never makes two runs, and Ctrl-C stops following, not the run.
- `openarena runs follow NAME/N` follows a run on the platform again, from any terminal, and every message that
  stops following names it. A `--remote` command whose request got no answer is remembered for 15 minutes, so the same
  command run again gets the run the first try made (if any) instead of a second one; a platform that goes away while
  a run is followed (a redeploy) is waited for about five minutes, with a line when the connection drops and when it
  is back; and a network failure, an offline page, a 401, 403, 404 or redirect on the way is said in a plain sentence
  with what to do (`docs/cli.md`, When something goes wrong). An address with a user name or password in it is
  refused, `--json` writes the platform's result as it was sent (what is printed is cleaned of control characters),
  and `pending-runs.json` is readable by its owner only, as `credentials.json` is.
- `--workspace NAME` (or `OPENARENA_WORKSPACE`, or the choice `openarena login --workspace NAME` keeps with the
  sign-in) picks the platform workspace of `evaluations run --remote`, `--dry-run`, `runs follow` and `workspaces`,
  sent as `X-Arena-Workspace` on every call; before, every remote call landed in `default`. `openarena workspaces`
  lists the organisation's, marking the one in use, and `whoami` says which one commands will use. A run in another
  workspace says so beside its address and in the command that follows it again, the remembered request key is per
  workspace, and a workspace the platform does not have is said in one sentence naming `openarena workspaces`.

### Fixed

- `openarena push` no longer ends in `ModuleNotFoundError: No module named 'resource'` on Windows. `push` no longer
  loads the engine's framework (and mlflow, with its hint line) for its pre-flight check, about a minute: it leaves
  the reward types and the dataset providers' settings to the platform and says so in one line. `openarena check`
  loads the engine's catalogs only when it can load: where it cannot, it skips those checks and says so. A command that really
  needs the engine (`evaluations run` without `--remote`) says it needs WSL2 and exits 1, never a traceback.
- Following a run on the platform now says so every minute while nothing changes (`Still following: the run is
  running, 2/5 cells done.`), so a quiet run, after a redeploy say, cannot be taken for a command that stopped, and a
  status this version does not know ends the command with that status and `runs follow NAME/N`, exit 1, never silently.
- Results, `runs show` and `leaderboards show` write numbers by the kind of metric (tokens as `150,732`, cost as
  `$0.1806`, latency as `12.1 s`), keep the model column whole, wrap long headings, and print the run's total cost under
  the table; the per-model cost table is shown only when it splits the cost. `leaderboards show` counts the models it left
  out in one line unless `--verbose`, and registry lists keep a row to one line.
- On Windows, a character a legacy console code page cannot write (`→`, `★`) prints `?` instead of a traceback.
- `openarena init` writes `CLAUDE.md` as the one line `@AGENTS.md` on every system. The template held it
  as a git link, which a wheel built from a Windows checkout shipped as a broken file reading `AGENTS.md`.
- A Harbor trial's trace sums to what the trial cost when its agent's steps leave usage out
  (mini-swe-agent's failed tool call): the rest is on the trial span.
- A Harbor row stopped by a validation error says which field it refused (`EnvironmentSpec refused: colour: Extra inputs
  are not permitted`), never the value it was given; and a failed cell's error keeps the whole message of its
  exception on one line (up to 1000 characters, without the value pydantic quotes), not only the last line of pydantic's.
- A `harbor` dataset over rows that names no `input_schema` reads each row as `{question}`, and no `output_schema` its
  target as `{answer}`, as the embedding datasets read theirs. It was read as chat messages, which refused every row
  (`question: Extra inputs are not permitted`) and failed every trial before any sandbox started.

### Changed

- `openarena login` signs in to the hosted platform, `https://atena-open-arena.com`, when it is given neither `--url`
  nor `OPENARENA_URL`: it no longer reuses the address of the last sign-in or asks for one. Another platform is
  `openarena login --url https://staging.atena-openarena.com`. The other commands still use the saved sign-in. Signing in to a different platform replaces the saved sign-in
  without revoking the key of the old one: run `openarena logout` first.
- `openarena login` prints the code first, alone on its own line, then `Check that your browser shows the same code,
  then approve.`, and only then opens the browser, so the code is seen before the browser covers the terminal. The
  address is printed only when no browser is opened (`--no-browser`, or none available).
- The README, the docs site and a missing SDK's message install the package
  from PyPI (`uv tool install open-arena`), not from the repository
  ([#209](https://github.com/Atena-IT/open-arena/pull/209)).

## [1.0.0] - 2026-12-10

Everything merged after 0.2.0 ([#97](https://github.com/Atena-IT/open-arena/pull/97)). The first version on
[PyPI](https://pypi.org/project/open-arena/1.0.0/).

### Added

- **Models**
  - Embedding models are evaluated, and `thinking` takes `minimal`, `xhigh`
    and `max` ([#98](https://github.com/Atena-IT/open-arena/pull/98)).
  - `sglang/` is a local server prefix, for chat models and decision
    checkpoints ([#99](https://github.com/Atena-IT/open-arena/pull/99)).
  - An OpenRouter model's price range and per-kind availability, and what
    each model paid in a run ([#143](https://github.com/Atena-IT/open-arena/pull/143)).
  - A model whose calls no one pair of prices explains gets its blended price
    ([#149](https://github.com/Atena-IT/open-arena/pull/149)). A model with billed calls always gets an input and an output
    price, marked when approximate ([#155](https://github.com/Atena-IT/open-arena/pull/155)).
- **Datasets**
  - Templates read the whole row and JSON text, and a row's tools in the
    shapes datasets ship ([#100](https://github.com/Atena-IT/open-arena/pull/100)).
  - Images and audio reach the model, and lists written as Python are read
    ([#101](https://github.com/Atena-IT/open-arena/pull/101)).
  - A `datadog` provider reads an Agent Observability dataset by name ([#108](https://github.com/Atena-IT/open-arena/pull/108)).
  - Platform providers list the datasets their keys reach ([#110](https://github.com/Atena-IT/open-arena/pull/110)).
- **Harbor**
  - `ARENA_HARBOR_SANDBOX_OPTIONS` hands the sandbox provider its own
    settings ([#95](https://github.com/Atena-IT/open-arena/pull/95)), and each environment can have its own sandbox provider
    ([#119](https://github.com/Atena-IT/open-arena/pull/119)).
  - Environments and task folders declare a virtual clock and when each step
    begins ([#103](https://github.com/Atena-IT/open-arena/pull/103), [#104](https://github.com/Atena-IT/open-arena/pull/104)).
  - The `hermes` and `pi` agents ([#141](https://github.com/Atena-IT/open-arena/pull/141), [#142](https://github.com/Atena-IT/open-arena/pull/142)), and ACP registry agents and
    agent classes in `harbor.agent`, with a version and an environment
    ([#144](https://github.com/Atena-IT/open-arena/pull/144)).
  - Every installed agent runs the arena's pinned version unless its dataset
    asks for another ([#160](https://github.com/Atena-IT/open-arena/pull/160)), and each trial says which version was asked for
    and which ran ([#161](https://github.com/Atena-IT/open-arena/pull/161)).
  - A trial records what its sandbox cost, summed per cell as `sandbox_cost`,
    on any provider with public rates; a sandbox without a price is said to
    be unpriced ([#191](https://github.com/Atena-IT/open-arena/pull/191), [#193](https://github.com/Atena-IT/open-arena/pull/193)).
  - A Harbor run keeps its sandboxes busy, every cell at once ([#200](https://github.com/Atena-IT/open-arena/pull/200)).
- **Tracing**
  - Trace destinations over OpenTelemetry, LangSmith and Datadog, beside
    MLflow ([#105](https://github.com/Atena-IT/open-arena/pull/105), [#107](https://github.com/Atena-IT/open-arena/pull/107), [#109](https://github.com/Atena-IT/open-arena/pull/109), [#111](https://github.com/Atena-IT/open-arena/pull/111), [#112](https://github.com/Atena-IT/open-arena/pull/112), [#113](https://github.com/Atena-IT/open-arena/pull/113)).
  - A Harbor trial's trajectory is traced as GenAI spans ([#176](https://github.com/Atena-IT/open-arena/pull/176)).
- **Leaderboards**: `dataset_tags` chooses a saved leaderboard's datasets by
  tag ([#138](https://github.com/Atena-IT/open-arena/pull/138)).
- **Telemetry**: a run sends one anonymous usage event. `ARENA_TELEMETRY=0`
  turns it off, and the README says what is sent ([#137](https://github.com/Atena-IT/open-arena/pull/137), [#139](https://github.com/Atena-IT/open-arena/pull/139)).
- **Releases**: a workflow publishes to TestPyPI and PyPI with Trusted
  Publishing ([#106](https://github.com/Atena-IT/open-arena/pull/106)).

### Changed

- Whether a model reasons is declared by the framework, not guessed from
  litellm; a model's `reasoning_effort` reaches its generator, and disabling
  it turns OpenRouter's reasoning off ([#123](https://github.com/Atena-IT/open-arena/pull/123), [#124](https://github.com/Atena-IT/open-arena/pull/124), [#125](https://github.com/Atena-IT/open-arena/pull/125), [#127](https://github.com/Atena-IT/open-arena/pull/127), [#130](https://github.com/Atena-IT/open-arena/pull/130)).
- Each cell announces its build with a `cell_build` event ([#180](https://github.com/Atena-IT/open-arena/pull/180)).
- Row templates render in Jinja's sandbox ([#117](https://github.com/Atena-IT/open-arena/pull/117)).
- Traces mask secrets in one place, for every trace and viewer: a Harbor
  call's span shows a masked summary instead of the whole trajectory, and
  secrets in URLs, DSNs, environment variables and nested JSON are masked
  ([#176](https://github.com/Atena-IT/open-arena/pull/176), [#178](https://github.com/Atena-IT/open-arena/pull/178), [#181](https://github.com/Atena-IT/open-arena/pull/181), [#184](https://github.com/Atena-IT/open-arena/pull/184)).
- The `smoke` evaluation `openarena init` writes runs anywhere in about a
  minute, on Windows through WSL2 ([#190](https://github.com/Atena-IT/open-arena/pull/190)).
- The Agent Skills say what the engine does, for a CLI and an app alike, and
  the agent loop ends on the turn that answers ([#118](https://github.com/Atena-IT/open-arena/pull/118), [#154](https://github.com/Atena-IT/open-arena/pull/154)). Every reward and
  metric says when to use it ([#187](https://github.com/Atena-IT/open-arena/pull/187)).
- The README and the docs site in the public landing's look ([#204](https://github.com/Atena-IT/open-arena/pull/204), [#205](https://github.com/Atena-IT/open-arena/pull/205)).
- Python 3.12 to 3.14 ([#190](https://github.com/Atena-IT/open-arena/pull/190)).
- The package is published as `open-arena`; the command and the import stay
  `openarena` ([#208](https://github.com/Atena-IT/open-arena/pull/208)).
- Atena-IT's synalinks from PyPI, as `atena-synalinks` 0.11.7.post1, pinned;
  it was synalinks 0.10.14 ([#102](https://github.com/Atena-IT/open-arena/pull/102), [#115](https://github.com/Atena-IT/open-arena/pull/115), [#116](https://github.com/Atena-IT/open-arena/pull/116), [#126](https://github.com/Atena-IT/open-arena/pull/126), [#130](https://github.com/Atena-IT/open-arena/pull/130), [#136](https://github.com/Atena-IT/open-arena/pull/136), [#140](https://github.com/Atena-IT/open-arena/pull/140), [#153](https://github.com/Atena-IT/open-arena/pull/153), [#170](https://github.com/Atena-IT/open-arena/pull/170), [#187](https://github.com/Atena-IT/open-arena/pull/187), [#188](https://github.com/Atena-IT/open-arena/pull/188),
  [#195](https://github.com/Atena-IT/open-arena/pull/195), [#198](https://github.com/Atena-IT/open-arena/pull/198), [#203](https://github.com/Atena-IT/open-arena/pull/203), [#207](https://github.com/Atena-IT/open-arena/pull/207)). Harbor 0.27, from 0.24 ([#172](https://github.com/Atena-IT/open-arena/pull/172)).
- Harbor's provider tables and aliases have one source, and Harbor's private
  names stay in one adapter ([#192](https://github.com/Atena-IT/open-arena/pull/192), [#194](https://github.com/Atena-IT/open-arena/pull/194)).

### Fixed

- A metric that returns a list no longer fails the whole cell ([#121](https://github.com/Atena-IT/open-arena/pull/121)), and
  plain metrics are scoped to the answer at the top level only ([#122](https://github.com/Atena-IT/open-arena/pull/122)).
- A judge's default masks name the record's prefixed fields ([#188](https://github.com/Atena-IT/open-arena/pull/188)).
- A sweep holds one cell's program at a time and closes what it opened ([#131](https://github.com/Atena-IT/open-arena/pull/131),
  [#132](https://github.com/Atena-IT/open-arena/pull/132)).
- A similarity reward's embedding spend is counted ([#168](https://github.com/Atena-IT/open-arena/pull/168)). A call that used
  tokens but came back at $0 costs them at list price ([#201](https://github.com/Atena-IT/open-arena/pull/201)).
- Trace and span ids come from private generators, never from the seeded
  global random ([#175](https://github.com/Atena-IT/open-arena/pull/175)). Every trajectory step counts in MLflow's trace cost,
  and the root span shows the summary ([#185](https://github.com/Atena-IT/open-arena/pull/185)). An observation that names no
  call is the output of the step's last call ([#196](https://github.com/Atena-IT/open-arena/pull/196)).
- A model litellm dropped carries no end-of-life date, and OpenRouter dates the
  models it lists ([#133](https://github.com/Atena-IT/open-arena/pull/133)). OpenRouter routing goes in the top-level provider, so
  excluded hosts stay excluded ([#135](https://github.com/Atena-IT/open-arena/pull/135)).
- The shares the CLI prints add up to 100 ([#152](https://github.com/Atena-IT/open-arena/pull/152)).
- Harbor:
  - a sandbox provider is installed only when its SDK imports ([#128](https://github.com/Atena-IT/open-arena/pull/128));
  - a trial whose model never answered fails ([#150](https://github.com/Atena-IT/open-arena/pull/150));
  - a trial asks its MCP servers from inside the sandbox before the agent starts, and a dead one fails the cell, naming it
    and why ([#213](https://github.com/Atena-IT/open-arena/pull/213));
  - an environment with MCP servers is refused for the agents that have no MCP client (`terminus-2`, `mini-swe-agent`,
    `swe-agent`), at `check` and at build ([#213](https://github.com/Atena-IT/open-arena/pull/213)).
  - a timed-out Terminus 2 trial that spent tokens is scored ([#151](https://github.com/Atena-IT/open-arena/pull/151));
  - a resumed cell keeps its answered trials and records the cut ones ([#199](https://github.com/Atena-IT/open-arena/pull/199));
  - a trial the backend is killed under keeps the spend of the calls it made
    ([#202](https://github.com/Atena-IT/open-arena/pull/202)).
- Harbor agents install, run and report their usage and cost: Hermes ([#145](https://github.com/Atena-IT/open-arena/pull/145),
  [#147](https://github.com/Atena-IT/open-arena/pull/147), [#156](https://github.com/Atena-IT/open-arena/pull/156), [#157](https://github.com/Atena-IT/open-arena/pull/157), [#159](https://github.com/Atena-IT/open-arena/pull/159), [#162](https://github.com/Atena-IT/open-arena/pull/162), [#164](https://github.com/Atena-IT/open-arena/pull/164), [#167](https://github.com/Atena-IT/open-arena/pull/167), [#169](https://github.com/Atena-IT/open-arena/pull/169), [#171](https://github.com/Atena-IT/open-arena/pull/171), [#177](https://github.com/Atena-IT/open-arena/pull/177)), SWE-agent
  ([#163](https://github.com/Atena-IT/open-arena/pull/163), [#165](https://github.com/Atena-IT/open-arena/pull/165), [#166](https://github.com/Atena-IT/open-arena/pull/166), [#173](https://github.com/Atena-IT/open-arena/pull/173), [#186](https://github.com/Atena-IT/open-arena/pull/186)), Goose ([#158](https://github.com/Atena-IT/open-arena/pull/158), [#174](https://github.com/Atena-IT/open-arena/pull/174)), Cline ([#158](https://github.com/Atena-IT/open-arena/pull/158)), Terminus 2
  ([#146](https://github.com/Atena-IT/open-arena/pull/146), [#148](https://github.com/Atena-IT/open-arena/pull/148)), OpenCode ([#179](https://github.com/Atena-IT/open-arena/pull/179)), ACP agents ([#182](https://github.com/Atena-IT/open-arena/pull/182)) and OpenHands, which gets
  at least 2 GiB of memory ([#183](https://github.com/Atena-IT/open-arena/pull/183)).
- A failed cell is a FAILED MLflow run, the last one of a sweep too, and the run logs the batch size the
  cell used, not the framework's 32 (a Harbor cell, one batch, logs none) ([#212](https://github.com/Atena-IT/open-arena/pull/212)).

## [0.2.0] - 2026-10-27

The engine of the arena, on synalinks 0.10.14, with its own dataset, results
and accuracy code and tests over all of it. Its GitHub release stayed a draft,
and it was never published on PyPI.

### Added

- Each row of a `tools:` dataset may bring its own tool declarations with
  `tools_template`, as a Chat Completions request carries them beside its
  `messages` ([#94](https://github.com/Atena-IT/open-arena/pull/94)).
- A `decision` model type: a `type: decision` entry names a decision model
  (`typesafe/jev-latest`, `ollama/laya`), which grades typed questions with
  calibrated probabilities. `rubrics_as_judge` and the ready-made rubric judges
  take it as `decision_model` ([#97](https://github.com/Atena-IT/open-arena/pull/97)).
- Tests for the providers (each SDK faked), the sweep end to end on a faked
  model, the config, the reward catalog, the program builders, the readers and
  the A2A program. Coverage went from 76% to 87% ([#96](https://github.com/Atena-IT/open-arena/pull/96)).

### Changed

- The six platform providers (Langfuse, LangSmith, Braintrust, Opik, Phoenix,
  Unity Catalog) share one base; every setting and the rows handed to the
  templates are as before ([#96](https://github.com/Atena-IT/open-arena/pull/96)).
- `local` reads each format through its own reader, `folder` parses each file
  by its format, and `huggingface` and `mlflow` are the library's loaders
  behind the engine's schema ([#96](https://github.com/Atena-IT/open-arena/pull/96)).
- `results.py` turns the tuners' trials into the rows and meta a run reports,
  and the Pareto frontier is the leaderboard's own ([#96](https://github.com/Atena-IT/open-arena/pull/96)).

### Removed

- The TSV and frontier writers nothing called, from `evaluate.py` ([#96](https://github.com/Atena-IT/open-arena/pull/96)).

### Fixed

- `openarena check` reports a `tool_schemas` that is not a list instead of
  crashing ([#96](https://github.com/Atena-IT/open-arena/pull/96)).
- `answer_accuracy` applies its own masks: an `in_mask` on a nested answer no
  longer scores 0 when the answer is right ([#96](https://github.com/Atena-IT/open-arena/pull/96)).

## [0.1.0] - 2026-05-25

The first tagged version.

### Added

- Evaluation, pipelines and ranking ([#1](https://github.com/Atena-IT/open-arena/pull/1), [#4](https://github.com/Atena-IT/open-arena/pull/4)), and dataset adapters ([#9](https://github.com/Atena-IT/open-arena/pull/9)).
- A rewards module, schema-aware programs and sweep analytics ([#17](https://github.com/Atena-IT/open-arena/pull/17)).
- One `src/` package, a pydantic-validated config, and an agent program with
  MCP tools ([#18](https://github.com/Atena-IT/open-arena/pull/18)).
- A leaderboard-scoped OpenAPI artifact and a leaderboard persistence schema
  ([#19](https://github.com/Atena-IT/open-arena/pull/19)).
- The `forge_gpt54` verifier reproduction benchmark ([#14](https://github.com/Atena-IT/open-arena/pull/14)).

[Unreleased]: https://github.com/Atena-IT/open-arena/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Atena-IT/open-arena/compare/8e40fea...v1.0.0
[0.2.0]: https://github.com/Atena-IT/open-arena/compare/v0.1.0...8e40fea
[0.1.0]: https://github.com/Atena-IT/open-arena/releases/tag/v0.1.0
