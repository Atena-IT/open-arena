# Changelog

What changed in each version of `open-arena`, the package of the `openarena`
command, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0.0, a minor version may
change the configuration or the API.

## [1.5.1] - 2026-12-31

The cost of a Harbor cell answered by Terminus 2 counts the replies that were cut, which are paid, and an agent's right
answer written as a number no longer scores 0.

**Costs and scores can go up on this version.** The upgrade runs no finished cell again: those cells, and the finished
trials of a Harbor cell stopped halfway, keep their figures. Before you compare them with new ones, or add a model to
them, run the evaluation again with `--no-cache`, which pays for every cell again. That matters for Harbor cells
answered by Terminus 2, the default agent, or by an agent class of your own that calls `litellm.acompletion` (`cost`,
tokens, latency), and for A2A agents and agent servers on a dataset whose `output_schema` asks for text (scores).

### Added

- A run on this computer says which Harbor cells cost at least what it shows, because a paid model call may be missing.
  The trial's line in `harbor/trials.jsonl` has `usage_source: partial`.
  ([#309](https://github.com/Atena-IT/open-arena/pull/309))
- `agent_usage` on a Harbor trial's line: the agent's own count, when its recorded calls say another.
  ([#309](https://github.com/Atena-IT/open-arena/pull/309))
- A warning when the reply of an A2A agent or an agent server lacks a field the dataset's `output_schema` requires, or
  holds another kind of value there. It names the field and what was found, once per field in a cell, and the row is
  scored as before. A number given for a text is only warned about when it is in doubt which text it stands for.
  ([#310](https://github.com/Atena-IT/open-arena/pull/310))

### Changed

- The `cost` and tokens of a Harbor cell answered by Terminus 2 come from the recorded model calls, no longer from the
  agent's own count: at what the provider says it charged, else at the list price. They can go up, and the latency per
  call can go down. ([#309](https://github.com/Atena-IT/open-arena/pull/309))

### Fixed

- A reply cut by `max_tokens`, which is paid, is no longer left out of a Terminus 2 trial's tokens and cost.
  ([#309](https://github.com/Atena-IT/open-arena/pull/309))
- A task of several steps shows what its Terminus 2 model calls cost.
  ([#309](https://github.com/Atena-IT/open-arena/pull/309))
- On resume, a stopped `opencode` or `mini-swe-agent` trial no longer lowers the latency of its cell.
  ([#309](https://github.com/Atena-IT/open-arena/pull/309))
- A number, `true` or `false` that an agent gives where the dataset's `output_schema` asks for text matches the same
  number in the expected answer, so a right answer without quotes no longer scores 0. This holds for A2A agents and for
  agents behind an agent server. ([#310](https://github.com/Atena-IT/open-arena/pull/310))

## [1.5.0] - 2026-12-31

A Harbor task's changed tests score its finished trials again without running the agent, a metric can say what its number
is, `openarena push` sends the folders its entries run on, and an agent server's reply has limits.

**After upgrading, run each evaluation once with nothing changed, before you edit units or tests.** The upgrade itself
runs no finished cell again, and that first run saves what later edits are compared with. Without it, some edits that
need no new answer run the whole cell again: a unit added at once to a metric listed by its bare name and to one written
as a mapping, a task's changed tests. **A cell an agent server answered keeps the `cost` it has, a wrong 0 included, and
a score that another model earned**, until you run it again with `--no-cache`: do that before you compare. **Some things
are stricter**: a row that only another model answered fails, a compressed reply of an agent server is refused, an agent
server's `timeout_sec` is at most 14400, and a template has limits. See the lines marked **Stricter** under *Changed*.

### Added

- A finished Harbor cell whose tasks' `tests/` alone changed is scored again from its trials: no agent runs, and the
  model under test is not called. The new tests still run in a sandbox, whose time is not added to `sandbox_cost`, and a
  judge is called again. The task has to run its tests in a sandbox of their own (`environment_mode = "separate"` under
  `[verifier]`) and list the files they read in `artifacts`; adding that to a task that already ran runs its agents
  again, once. For any other task, or a trial whose collected files are gone, the agent runs again, and the run says
  why. A trial that the new tests give no score (a sandbox that would not start) counts 0, and the next run tries it
  again ([how](https://atena-it.github.io/open-arena/guides/harbor-tasks/#tests-that-score-finished-trials-again)).
  ([#295](https://github.com/Atena-IT/open-arena/pull/295))
- Each result row of a dataset of Harbor task folders says which tests scored it, in `verifier_version`. A cell saved by
  1.2 or earlier does not. ([#295](https://github.com/Atena-IT/open-arena/pull/295))
- A metric can say what its value is, with `unit: turns` (one line, 24 characters at most) or `range: [0, 100]`. Its rows
  in `result.json` carry both, and no value is converted or cut. Adding them to a finished evaluation runs nothing again,
  on a metric listed by its bare name too
  ([Metrics](https://atena-it.github.io/open-arena/guides/evaluations/#metrics-the-columns-beside-reward)).
  ([#297](https://github.com/Atena-IT/open-arena/pull/297), [#300](https://github.com/Atena-IT/open-arena/pull/300))
- `openarena push` sends the task folders of `harbor_tasks` datasets and the build files of environments, on a platform
  that takes them. The plan names each task it replaces and each file it removes. Nothing at all is sent when a folder
  to send holds a `.env`, a private key, the value of a secret or a link that leaves it, or is larger than the platform
  takes ([how](https://atena-it.github.io/open-arena/cli/#task-folders-and-environment-files)).
  ([#296](https://github.com/Atena-IT/open-arena/pull/296))
- `result.json` says when it was written, in `meta.finished_at` (UTC), and which `config.yaml` it came from, in
  `meta.config_hash`, the SHA-256 of that file. ([#303](https://github.com/Atena-IT/open-arena/pull/303))
- Each result row of a `huggingface` dataset says which commit its rows were read at, in `dataset_revision`, also when
  `revision` is a branch, a tag or not set. A finished cell keeps its own, and a new commit on the Hub runs nothing
  again. A cell saved by 1.4.0 or earlier has none until it runs again, nor has a dataset whose `data_files` name a URL
  or an absolute path. ([#303](https://github.com/Atena-IT/open-arena/pull/303))

### Changed

- **Stricter:** a row that only another model than the one asked for answered, through an agent server, fails and names
  both. It was a warning. When a gateway gives the model a name of its own, see
  [The model that answered](https://atena-it.github.io/open-arena/guides/agent-servers/#the-model-that-answered).
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- **Stricter:** a compressed reply of an agent server is refused, with an error that says so. Turn compression off on that
  server, or on the proxy in front of it. ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- **Stricter:** `timeout_sec` of an agent server is at most 14400 (4 hours), and a larger one stops the run before it
  starts. Lowering it runs that server's finished cells again. ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- **Stricter:** a dataset template has limits: 1 GB of memory, 30 seconds of computing and 200 MB of output for a row,
  512 MB for the rows of a batch together. Past one, the dataset's cell fails, naming the template and the limit, and
  the sweep goes on. A `prompt_template` has a row's limits and 10 MB of output, and is rendered once, then only when
  its values change. On native Windows only the limits on output apply.
  ([#298](https://github.com/Atena-IT/open-arena/pull/298))
- **Stricter:** a column that a template reads must be one that can be copied to another process. Otherwise the cell
  fails, naming the template and the column. ([#298](https://github.com/Atena-IT/open-arena/pull/298))
- Each template gets its own copy of the row, so a change one makes to it (`{% set _ = options.append("none") %}` in
  `input_template`) no longer reaches the next. What a template renders is otherwise the same.
  ([#298](https://github.com/Atena-IT/open-arena/pull/298))
- On a platform that takes task folders, `openarena push` stores a `harbor_tasks` dataset as `path: tasks` with a list of
  its tasks, so `openarena pull` then says that `datasets.yaml` differs. The push stops when the dataset's `path` has no
  task, unless the platform's dataset has the same `config`. ([#296](https://github.com/Atena-IT/open-arena/pull/296))
- On an older platform, or with an API key that may not see tasks, `openarena push` leaves the `path` and `tasks` of a
  `harbor_tasks` dataset already there as they are, and says so. An older platform still gets a list over the same
  `path`. ([#296](https://github.com/Atena-IT/open-arena/pull/296))
- `openarena pull` leaves a block's default values out of the file, as it already did for the rest of an entry. The
  `agent` of a `harbor:` block is always written. ([#301](https://github.com/Atena-IT/open-arena/pull/301))
- An error in a `metrics:` list says which metric it is in, `metrics[2].direction`, and its line.
  ([#300](https://github.com/Atena-IT/open-arena/pull/300))

### Fixed

- A cell answered by an agent server has no `cost`, instead of 0 or a part of it, when the agent does not report all its
  tokens, a run is cut or the model has no known price. Cells finished before this version keep what they have.
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- A reply of an agent server that has no end no longer fills the memory: one event is read up to 64 MB, a run up to 10
  GB and 10,000 model calls, and the first check waits 60 seconds at most.
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- With `objective: true`, a Harbor cell with a trial of unknown cost has no `cost`. It had the sum of the other trials.
  A model whose `cost` is not known is left out of the Pareto frontier.
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- `openarena evaluations run -v` no longer fails a cell whose cost is not known.
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- `program_cost` is no longer 0 for a cell that an agent server or a Harbor agent answered.
  ([#299](https://github.com/Atena-IT/open-arena/pull/299))
- `openarena push` no longer sends the same changes again when nothing was edited, a model with
  `supports_reasoning: true` included. ([#301](https://github.com/Atena-IT/open-arena/pull/301),
  [#305](https://github.com/Atena-IT/open-arena/pull/305))
- `openarena push` sends the rest when an evaluation names `agent_servers`, which stays in the configs folder. It used to
  stop with an error about a secret. ([#304](https://github.com/Atena-IT/open-arena/pull/304))

## [1.4.0] - 2026-12-30

What an agent in a sandbox really used and cost, read from its model calls, and a Harbor sweep of several models that no
longer hangs. **An OpenCode or mini-swe-agent cell can cost and count differently on this version**: see the line marked
**Scores change** under *Changed*.

### Added

- For `opencode` and `mini-swe-agent` on an `openrouter/` or `openai/` model, a Harbor trial's tokens and cost are read
  from the agent's model calls, by a small recorder that openarena starts in the sandbox. Reasoning tokens, calls to a
  second model and what the provider charged are counted. It writes the model and the usage of each call, never a prompt,
  a header or a key. It is always on; where it cannot run (an image without `python3`, a restricted network, a task with
  several steps) the agent's own count stays
  ([Recorded model calls](https://atena-it.github.io/open-arena/guides/harbor-tasks/#recorded-model-calls)).
  ([#290](https://github.com/Atena-IT/open-arena/pull/290))
- `usage_source`, `reasoning_tokens`, `cost_source` and `models` on a Harbor trial's line: where its figures come from,
  and the same figures for each model called. ([#290](https://github.com/Atena-IT/open-arena/pull/290))

### Changed

- **Scores change:** for those trials, `cost` is what the provider says it charged, else the arena's price for the
  tokens, no longer the agent's own figure. Tokens include the reasoning and the second model, and latency is divided
  by every recorded call. Finished cells keep their figures: run again with `--no-cache` before adding models, or one
  column mixes the two. ([#290](https://github.com/Atena-IT/open-arena/pull/290))

### Fixed

- A sweep with several models on a Harbor dataset no longer stops for ever, with no error, when two cells end together
  or when one ends with no number for its objective. ([#293](https://github.com/Atena-IT/open-arena/pull/293))
- An ACP agent (`acp:<id>`) runs wherever the process stands. It failed with `PermissionError: '/.cache'` in a program
  that had used a sandbox of its own, and left a `.cache` folder in the working directory elsewhere.
  ([#292](https://github.com/Atena-IT/open-arena/pull/292))

## [1.3.0] - 2026-12-30

Models compared inside an agent that somebody else runs, a Harbor cell scored again without its agent, and costs and
latencies that say when they are not known. **An evaluation can score or cost differently on this version**: see the
lines marked **Scores change**, **Runs again** and **Stricter** under *Changed*. After upgrading, run each evaluation
once with nothing changed: from then on an edited dataset file is noticed, and a Harbor cell can be scored again without
its agent.

### Added

- `agent_servers`, a new registry and a list on an evaluation: agents behind the
  [LangSmith Agent Server API](https://docs.langchain.com/langsmith/server-api-ref) that stay as they are, while each run
  names one of the evaluation's models to them. A dataset is written once and scored once per agent, as
  `<dataset>.<agent server>`, with the answer, the steps, the tokens and the model that answered. The agent has to read
  the model from the run's context. `openarena agent-servers list` shows them, `openarena check` checks them, and each
  row they answer says so in `source_dataset`, `agent_server` and `answered_by`. The hosted platform does not run them
  yet: `openarena push` leaves such an evaluation out and says so
  ([Agent servers](https://atena-it.github.io/open-arena/guides/agent-servers/)).
  ([#283](https://github.com/Atena-IT/open-arena/pull/283))
- Each result row says which reward scored it, in `reward_version`.
  ([#286](https://github.com/Atena-IT/open-arena/pull/286))
- A Harbor trial's line and its cell count the cached tokens.
  ([#287](https://github.com/Atena-IT/open-arena/pull/287))

### Changed

- **Scores change:** a `harbor_verifier` under `metrics:` keeps the number the task's tests wrote, on its own scale (64
  out of 100, 37 turns). It was cut to between 0 and 1, so both read 1. A trial that wrote none is left out of the
  column (with `objective: true` it counts 0). The `reward` is still held to 0 to 1. Finished cells keep the cut value:
  if such a metric holds a count or a score above 1, run again with `--no-cache` before adding models, or one column
  mixes the two. ([#285](https://github.com/Atena-IT/open-arena/pull/285))
- **Scores change:** a saved leaderboard that weighed a latency stored as 0 no longer counts that metric (see *Fixed*).
  ([#288](https://github.com/Atena-IT/open-arena/pull/288))
- An evaluation that lists a time to first or last token now streams its calls (see *Fixed*).
  ([#288](https://github.com/Atena-IT/open-arena/pull/288))
- A Harbor cell whose `reward` or `metrics:` alone changed is scored again from the trials it kept: no agent runs, and
  its tokens, cost and latency stay. A judge is called again. A changed verifier (a task's `tests/`) still runs the
  agent. ([#286](https://github.com/Atena-IT/open-arena/pull/286))
- **Stricter:** `openarena check` refuses a `k` of `pass_at_k`, `pass_hat_k` or `gap_k` that is not a whole number of 1
  or more, and reports a `folder` dataset's media file that is missing, above 20 MB or outside the folder.
  ([#278](https://github.com/Atena-IT/open-arena/pull/278), [#282](https://github.com/Atena-IT/open-arena/pull/282))
- A trace holds an inlined image or audio clip as its kind and size (`<image/png, 20480 bytes>`), not its content, so
  MLflow no longer shows a preview of it. ([#281](https://github.com/Atena-IT/open-arena/pull/281))
- **Runs again:** the cells of a `local`, `folder` or Harbor task dataset whose files changed since they last ran (see
  *Fixed*). No finished cell runs again because of the upgrade itself: its files are taken as they are the first time
  this version runs the evaluation, so an edit made just before that run is not noticed.
  ([#279](https://github.com/Atena-IT/open-arena/pull/279))
- A Harbor cell finished on an earlier version can be scored again from its trials only once this version has run its
  evaluation with nothing changed; change its reward before that, and the agent runs again. Scored again or resumed, it
  can lose its `cost` or `reward_cost`: its trials did not say when a cost was unknown, so a 0 is no longer trusted.
  `--no-cache` measures them. ([#286](https://github.com/Atena-IT/open-arena/pull/286),
  [#287](https://github.com/Atena-IT/open-arena/pull/287), [#289](https://github.com/Atena-IT/open-arena/pull/289))
- Atena-IT's synalinks is `atena-synalinks` 0.11.7.post3.
  ([#288](https://github.com/Atena-IT/open-arena/pull/288))

### Fixed

- Editing a dataset's files in place (the rows of a `local` file, a file of a `folder`, a Harbor task folder) runs its
  cells again. The old score was shown as the new one. ([#279](https://github.com/Atena-IT/open-arena/pull/279))
- A Harbor run no longer counts a cost it does not know as 0. It prices the tokens, cached input at the cache rate, and
  when it cannot, the cell has no `cost` and no `avg_cost_per_call`. Finished cells keep their figures; `--no-cache` runs
  them again. ([#287](https://github.com/Atena-IT/open-arena/pull/287))
- What a Harbor task's own judge or similarity reward spends (`tests/rewards.yaml`) is counted, in `reward_cost` and
  `reward_embedding_cost`; both read 0. A paid sandbox that did not start is unpriced, not billed for the failed start.
  ([#289](https://github.com/Atena-IT/open-arena/pull/289))
- An ACP agent's input tokens include the cached ones, and its trials say which version ran.
  ([#287](https://github.com/Atena-IT/open-arena/pull/287))
- A time to first or last token is measured when an evaluation lists it. No call streamed, so it read 0, the best value
  there is. A latency that was not timed is now shown as not measured, never as 0, and the results table writes these
  times in seconds. ([#288](https://github.com/Atena-IT/open-arena/pull/288))
- MLflow receives the reward of a run scored by a judge and of runs that overlap, and a reward cut off by a dropped
  connection is sent again. ([#288](https://github.com/Atena-IT/open-arena/pull/288))
- Sandboxes start again on a fresh install. ([#288](https://github.com/Atena-IT/open-arena/pull/288))
- `pass_at_k`, `pass_hat_k` and `gap_k` accept `k`; it stopped the run with `KeyError: 'reward'`. A plain metric with an
  `alias` shows its value. ([#278](https://github.com/Atena-IT/open-arena/pull/278))
- A media file of a `folder` dataset that is missing, above 20 MB or outside the folder stops its cells before the first
  model call, not at its row. ([#282](https://github.com/Atena-IT/open-arena/pull/282))
- Stopping a run with several Harbor models returns once every model has ended. It could print `Event loop is closed` and
  leave a sandbox open. ([#276](https://github.com/Atena-IT/open-arena/pull/276))
- The results of an evaluation no longer show the errors of a model removed from it.
  ([#280](https://github.com/Atena-IT/open-arena/pull/280))

### Security

- A provider key that a provider repeats in its error no longer reaches traces, logs, warnings or a printed error.
  ([#280](https://github.com/Atena-IT/open-arena/pull/280))

## [1.2.0] - 2026-12-23

One new setting, for a program that runs evaluations for several accounts at once. Without it nothing changes: scores,
finished cells and limits stay as they were.

### Added

- `ARENA_HARBOR_SANDBOX_POOL` names the pool a run's sandboxes are counted in on a cloud provider (E2B, Modal and the
  others). Each pool has its own `ARENA_HARBOR_<PROVIDER>_TRIALS`, so one account's run no longer takes the places of
  another's, nor sets its limit. The sandboxes of all the pools of a provider still start a second apart, since they may
  share a key, and the local Docker has no pools: it is one machine. Unset, every run of the process shares one pool, as
  before. ([#274](https://github.com/Atena-IT/open-arena/pull/274))

## [1.1.2] - 2026-12-23

One change of scores, `accuracy` and `categorical_accuracy` under `metrics:`, whose **cells run again** the next time an
evaluation runs, and a limit on the size of a media URL: see the lines marked **Scores change**, **Runs again** and
**Stricter** under *Changed*.

### Changed

- **Scores change:** `accuracy` and `categorical_accuracy` under `metrics:` are the mean of the rows' scores. They pooled
  the words, or the labels, of every row and divided once, so a run with 7 right answers out of 10 read 0.538, not 0.7,
  when the wrong ones shared nothing with the expected answer. Partial credit within a row stays. A row with no label on
  either side, which counted for nothing, is now a right one in `categorical_accuracy`. Unchanged:
  `answer_accuracy`, which grades each row alone, and `f1_score`, `precision` and `recall`, which are still one
  count over all the rows. **Runs again:** the cells of a dataset with one of the two under its `metrics:` or the
  evaluation's, which a finished run kept with the older number, run again once the next time the evaluation runs; no
  other cells do.
  ([#273](https://github.com/Atena-IT/open-arena/pull/273))
- **Stricter:** an image or audio URL in a row is downloaded up to 50 MiB and for up to 60 seconds; past either, the
  call that needs it fails. It had no limit.
  ([#273](https://github.com/Atena-IT/open-arena/pull/273))
- Atena-IT's synalinks is `atena-synalinks` 0.11.7.post2, which brings the two changes above.

## [1.1.1] - 2026-12-22

What a run says when it cannot start a cell (no rows, no Ollama), where `OLLAMA_API_BASE` is used, `openarena --version`
and Ctrl-C, and one change of scores. **A run that worked on 1.1.0 can fail, or score differently and run again, on this
version**: see the lines marked **Stricter** (a wrong `OLLAMA_API_BASE` left in `.env`: Ollama cells fail, an Ollama
judge scores 0), **Scores change** and **Runs again** (an `lm_as_judge` or `multi_judge_panel` with `instructions` of
its own, as a `reward` or under `metrics:`) under *Changed*.

### Changed

- **Stricter:** a run that worked on 1.1.0 with Ollama on `localhost:11434` and a wrong `OLLAMA_API_BASE` left in `.env`
  now calls Ollama at that wrong address (see *Fixed*): its `ollama/` and `ollama_chat/` cells fail, and an Ollama
  judge, metric or default model scores every row 0.0 after its retries, and its cells are kept with those scores. Unset
  or correct the variable before running; cells already scored that way run again only with `--no-cache`.
  ([#272](https://github.com/Atena-IT/open-arena/pull/272))
- **Scores change:** `lm_as_judge` and `multi_judge_panel` with `instructions` of their own, as a `reward` or under
  `metrics:`, end them with the scale they answer on: a float from 0.0 to 1.0, another scale named above converted
  linearly onto it. The framework says the scale only in the instructions it defaults to, so "grade from 1 to 5" was the
  one scale the judge read while its answer took 0.0 to 1.0, and its scores fitted neither. **Runs again:** the cells of
  a dataset whose `reward`, or one of whose `metrics:` (its own or the evaluation's), is such a judge, which a finished
  run kept with those scores, run again once the next time the evaluation runs; a judge under the evaluation's
  `metrics:` runs again the cells of every dataset of the evaluation; no other cells do.
  ([#263](https://github.com/Atena-IT/open-arena/pull/263), [#271](https://github.com/Atena-IT/open-arena/pull/271))

### Fixed

- A dataset with no rows (an empty JSONL or CSV file, a header-only CSV, a `[]` JSON file, a Parquet file with no rows,
  an empty `folder`; with or without a `limit`) fails each of its cells with `dataset 'NAME' has no rows: check its path
  'PATH'`, before anything is built, so no MCP server, A2A client or agent-judge sandbox is started for it. On 1.1.0 the
  reason named the framework and an object at a memory address (`Received an empty source:
  <openarena.datasets.local_dataset.LocalDataset object at 0x...>` for a file, `...folder_dataset.FolderDataset...` for
  a folder), and a `limit: 0` gave the same text; it now says `dataset 'NAME' has no rows within its limit 0: raise its
  limit`. ([#259](https://github.com/Atena-IT/open-arena/pull/259),
  [#265](https://github.com/Atena-IT/open-arena/pull/265))
- A `limit` above a `local` file's rows or a `folder`'s files is no longer reported as the number of batches (a 10-row
  file with `limit: 100`, one row a batch, said 100): `batches_total` of the `dataset_ready`, `cell_start` and `batch`
  events is the real number. To count, a limited JSONL or CSV file is read up to its limit, a Parquet file from its
  footer and a JSON file whole, once per version of the file. ([#259](https://github.com/Atena-IT/open-arena/pull/259),
  [#265](https://github.com/Atena-IT/open-arena/pull/265))
- A `local` file that does not parse (an unreadable JSONL row, a CSV error, a 0-byte `.json` or `.parquet`, a `.json`
  that is not a list of records) fails only the cells of its dataset, with the parser's message, not `has no rows`. With
  no `limit` it ended the whole run with that message. ([#259](https://github.com/Atena-IT/open-arena/pull/259),
  [#265](https://github.com/Atena-IT/open-arena/pull/265))
- `OLLAMA_API_BASE` is now where an `ollama/` or `ollama_chat/` model is called: a cell's model, a judge, a decision
  model, an embedding model, and the default model of an evaluation. On 1.1.0 it was ignored and the call always went to
  `http://localhost:11434`. A value with no scheme (`127.0.0.1:11434`) is read as `http://` (Harbor agents read the
  variable themselves, as written: give a full URL). Leave credentials out of it: a failed call's warning prints the
  model with its address to stderr. ([#272](https://github.com/Atena-IT/open-arena/pull/272))
- A cell's `ollama/` or `ollama_chat/` model with no Ollama answering at `OLLAMA_API_BASE` (else
  `http://localhost:11434`) fails its cell at once with `cannot reach Ollama at ADDRESS. Start it (ollama serve), pull
  the model (ollama pull NAME), or set OLLAMA_API_BASE.`, instead of after every row's retries with LiteLLM's `All
  connection attempts failed`. The check tries the next address of the name after 0.25 s and gives up after 3 s, and an
  `OLLAMA_API_BASE` that cannot be parsed (a port that is not a number or is above 65535, an unclosed `[`) fails the
  cell saying so. It is made only for the cell's own model, not for a judge's, a metric's or a default model, and not
  for an Ollama at another machine's address when a proxy is set for it, a Harbor or A2A cell, or an event loop that
  cannot try the next address (uvloop): those get no check first.
  ([#258](https://github.com/Atena-IT/open-arena/pull/258), [#265](https://github.com/Atena-IT/open-arena/pull/265),
  [#272](https://github.com/Atena-IT/open-arena/pull/272))
- A cell that fails on purpose (no Ollama, no rows, no row answered) reads `<model> failed: <why>` in the run's report,
  without the `keras_tuner.src.errors.FailedTrialError:` path in front.
  ([#258](https://github.com/Atena-IT/open-arena/pull/258))
- `openarena --version` prints the installed version (`openarena, version 1.1.1`) instead of `Error: No such option
  '--version'.` ([#255](https://github.com/Atena-IT/open-arena/pull/255),
  [#262](https://github.com/Atena-IT/open-arena/pull/262))
- Ctrl-C during a local `openarena evaluations run` (without `--remote`, which already exited 130) prints `Stopped.
  Finished cells are kept; run the same command to resume.` and exits 130, instead of only `Aborted!` and exit 1. With
  `--no-cache`, which drops the saved cells as the run starts, it says `run it again without --no-cache to resume`, and
  before the first cell is built, `Stopped before any cell ran; run the same command to start over.`
  ([#255](https://github.com/Atena-IT/open-arena/pull/255), [#262](https://github.com/Atena-IT/open-arena/pull/262))
- The rewards guide and the `openarena-add-reward` skill (which `openarena init` copies into a workspace) say that
  `exact_match` takes one expected value per row: a list of acceptable answers (`["USA", "United States"]`) is compared
  whole and scores 0, as it always did. They say what to do instead: render one form in the `output_template` and ask
  for it in the instructions, or use a judge, which reads the list in its `gold_` fields.
  ([#257](https://github.com/Atena-IT/open-arena/pull/257))
- Validating an evaluation whose `language_models:` or `datasets:` lists thousands of names no longer takes time that
  grows with the square of the list, whether a name is repeated or not: tens of thousands of names took seconds on 1.1.0
  and take milliseconds now. Which sweeps are refused, and the message, are unchanged.
  ([#268](https://github.com/Atena-IT/open-arena/pull/268))

## [1.1.0] - 2026-12-18

The platform commands of the CLI (sign in, `pull` and `push`, `runs`, `--remote`), `CliAdapter`, and an audit of the
engine. **`uv tool install open-arena` of 1.0.0 cannot run an evaluation** (`No module named 'six'`); this version can.
**A configuration that ran on 1.0.0 can be refused by this version, have its cells run again, or score differently**: see
the lines marked **Stricter**, **Runs again** and **Scores change** under *Changed*, and run `openarena check` before the
first run.

### Added

- `openarena pull [DEST]` and `openarena push [PATH]` keep a configs folder and the signed-in platform's workspace the
  same. `pull` writes the workspace's registries as the engine's YAML and leaves a file that differs from the platform's
  alone unless `--force`; `push` shows a plan (added, changed, unchanged per registry, deletions only with `--prune`),
  applies it on a yes or `--yes` (`--dry-run` stops at the plan), sends only the fields that changed, and goes through
  each registry's own endpoint, so a member pushes what they may write and a refusal names the missing permission. Keys
  never travel: a secret is written as a `${NAME}` reference and a key written out is refused. `push` runs on native
  Windows (it ended in `ModuleNotFoundError: No module named 'resource'`), and it loads no engine framework (and mlflow,
  with its hint line) for its pre-flight check, which took about a minute: it leaves the reward types and the dataset
  providers' settings to the platform and says so in one line ([#242](https://github.com/Atena-IT/open-arena/pull/242)).
- `openarena <registry> list --remote`, `runs list`, `runs show NAME/N`, `runs cancel NAME/N` and `leaderboards show NAME`
  read what the platform you signed in to holds, in the workspace `--workspace` chooses: the registries with the prices
  and row counts that help pick, the runs newest first with status, score and cost, a run's result and cost, and a
  saved leaderboard's ranking as its page ranks it. `--json FILE` writes the platform's own answer, `runs cancel` asks
  first (`--yes` for a script), and a platform that is unreachable, refuses, is older than the CLI or sends a shape the
  CLI cannot print is said in one sentence, never a traceback. A signed-in `<registry> list` without `--remote` stays
  local and says once that `--remote` lists the platform's; `list --json` also works on a configs folder.
- `openarena login`, `whoami` and `logout`: sign this terminal in to an Open Arena platform by approving a code in its
  web app, with no API key copied by hand. The API key is kept in the system keyring (a file in the user's config
  folder, mode 0600, when there is none, with one warning), an API key past its expiry is refused before any call and
  one near it is warned about, and `OPENARENA_API_KEY` (with `OPENARENA_URL`, or the saved address) stands in for it in
  CI. `openarena login` signs in to the hosted platform, `https://atena-open-arena.com`, when it is given neither
  `--url` nor `OPENARENA_URL`: it never reuses the address of the last sign-in or asks for one (another platform is
  `openarena login --url https://staging.atena-openarena.com`; the other commands use the saved sign-in)
  ([#232](https://github.com/Atena-IT/open-arena/pull/232)). It prints the code first, alone on its own line, then
  `Check that your browser shows the same code, then approve.`, and only then opens the browser, so the code is seen
  before the browser covers the terminal; the address is printed only when no browser is opened (`--no-browser`, or none
  available). Signing in to a different platform replaces the saved sign-in without revoking the key of the old one: run
  `openarena logout` first. `openarena logout` can sign out an admin: it ends the key through the platform's `DELETE
  /auth/tokens/self`, which asks for no permission, and `--force` forgets the saved sign-in even when the platform
  refused to revoke it ([#214](https://github.com/Atena-IT/open-arena/pull/214)).
- `openarena evaluations run NAME --remote` runs the evaluation saved under NAME on the platform you signed in to, with
  the platform's own models, datasets and keys, and follows it to the end: it prints the run's id and page, each cell
  as it finishes, and the same tables as a local run, and exits 1 when a cell failed. `--dry-run` prints the plan and
  its estimated cost and queues nothing. A request lost on the way is sent again with the same `Idempotency-Key`, so
  it never makes two runs, and Ctrl-C stops following, not the run.
- `openarena runs follow NAME/N` follows a run on the platform again, from any terminal, and every message that stops
  following names it. A `--remote` command whose request got no answer is remembered for 15 minutes, so the same command
  run again gets the run the first try made (if any) instead of a second one; a platform that goes away while a run is
  followed (a redeploy) is waited for about five minutes, with a line when the connection drops and when it is back; and
  a network failure, an offline page, a 401, 403, 404 or redirect on the way is said in a plain sentence with what to do
  (`docs/cli.md`, When something goes wrong). An address with a user name or password in it is refused, `--json` writes
  the platform's result as it was sent (what is printed is cleaned of control characters), and `pending-runs.json` is
  readable by its owner only, as `credentials.json` is. Following says so every minute while nothing changes (`Still
  following: the run is running, 2/5 cells done.`), so a quiet run, after a redeploy say, cannot be taken for a command
  that stopped, and a status this version does not know ends the command with that status and `runs follow NAME/N`, exit
  1, never silently.
- `--workspace NAME` (or `OPENARENA_WORKSPACE`, or the choice `openarena login --workspace NAME` keeps with the
  sign-in) picks the platform workspace of `evaluations run --remote`, `--dry-run`, `runs follow` and `workspaces`,
  sent as `X-Arena-Workspace` on every call; before, every remote call landed in `default`. `openarena workspaces`
  lists the organisation's, marking the one in use, and `whoami` says which one commands will use. A run in another
  workspace says so beside its address and in the command that follows it again, the remembered request key is per
  workspace, and a workspace the platform does not have is said in one sentence naming `openarena workspaces`.
- `openarena keys list` shows the API keys you made on the platform (id, name, scope, dates; `*` marks the one this
  terminal uses, `--json` prints the platform's list) and `openarena keys revoke ID` revokes one, never the saved key,
  which `openarena logout` revokes and forgets. No secret is printed ([#221](https://github.com/Atena-IT/open-arena/pull/221)).
- `openarena login --scope read|run|manage|full` asks what the API key may do (default `full`, no limit of its own); the
  person who approves in the browser decides, and `whoami` and `keys list` say what a key is limited to. A platform
  before scopes ignores the request and the CLI says nothing about a limit ([#223](https://github.com/Atena-IT/open-arena/pull/223), [#225](https://github.com/Atena-IT/open-arena/pull/225)).
- A mistyped `OPENARENA_API_KEY` is caught before any call: a 68-character key whose last six characters (the checksum of
  the platform's key format) do not match is refused as a typo or a cut-off paste. A key made before the checksum is
  left to the platform ([#220](https://github.com/Atena-IT/open-arena/pull/220)).
- `openarena.harbor_cli_adapter.CliAdapter` runs a command-line harness that Harbor does not ship as a Harbor agent, from a
  short spec and a parser, through `harbor.agent: module:Class` ([#218](https://github.com/Atena-IT/open-arena/pull/218)). `openarena.rewards.REWARD_TYPES` is the public
  name of the reward registry (`_REWARD_TYPES` stays as an alias), and a test fails if a name the Open Arena platform imports
  from the engine goes missing ([#239](https://github.com/Atena-IT/open-arena/pull/239)).
- A **Platform tutorial** page in the docs, from a fresh terminal to a run on a platform and back, with a tab per
  operating system ([#245](https://github.com/Atena-IT/open-arena/pull/245)).

### Changed

- **Scores change:** `answer_accuracy` keeps the point between two digits in a text it grades: `4.2` vs `42` and `3.14`
  vs `314` score 0.0 where they scored 1.0. Separators now matter: a comma between digits is still dropped (`4,2` =
  `42`, `1,000` = `1000`), but a number, date or time written with points must use the same separator on both sides.
  `4,2` vs `4.2`, `1.000` vs `1000` or `1,000`, `1.000,5` vs `1000.5`, `12.05.2026` vs `12/05/2026`, and `10.30` vs
  `10:30` now score 0.0 (they scored 1.0), and `alle 10.30` vs `alle 10:30` 0.3333. A JSON float inside a list or an
  object graded as text is read as text and changes too (`[4.2, 1.5]` vs `[42, 15]` 1.0 to 0.0); only a top-level number
  field, compared exactly, is untouched. A few scores rise (`4.2 42 x` vs `4.2 42 y`, 0.3333 to 0.5). Type a number as a
  number in the `output_schema`. To rescore finished cells after upgrading, run with `--no-cache`, which drops the
  evaluation's state and runs, and pays for, every cell again: the engine's version is not in a cell's hash, so a cached
  cell keeps its old score, and adding a model to an existing state directory ranks a cell scored the new way against
  cached cells scored the old way ([#251](https://github.com/Atena-IT/open-arena/pull/251)).
- **Stricter:** `openarena check` and the run refuse an evaluation that lists the same model or the same dataset twice
  (a repeat is a cell run, and paid for, twice), and `openarena check` refuses a name longer than 128 characters. Remove
  the repeat or shorten the name ([#237](https://github.com/Atena-IT/open-arena/pull/237)).
- **Stricter:** a Harbor tasks `path:` that leaves the run folder (`..`, `../tasks`) or names the run's own state
  (`harbor`, `environments`, a dataset's name) is refused with a message, where it deleted folders there; and an
  evaluation key that is not a valid name (`..`, `../x`) is refused, where it wrote and deleted folders outside the state
  folder ([#230](https://github.com/Atena-IT/open-arena/pull/230), [#236](https://github.com/Atena-IT/open-arena/pull/236)).
- **Stricter:** a Harbor environment with MCP servers is refused, at `check` and at build, for the agents that have no MCP
  client (`terminus-2`, `mini-swe-agent`, `swe-agent`), which could not use them ([#213](https://github.com/Atena-IT/open-arena/pull/213)).
- **Runs again:** a finished cell is no longer served from the cache after its model, dataset or reward config changed: it
  runs again (and costs again), and the run says why. State from before this version is reused as it was ([#246](https://github.com/Atena-IT/open-arena/pull/246)).
- The README, the docs site and a missing SDK's message install the package
  from PyPI (`uv tool install open-arena`), not from the repository
  ([#209](https://github.com/Atena-IT/open-arena/pull/209)).

### Fixed

- A clean install with uv (`uv tool install open-arena`, or any uv install) can run `openarena evaluations run`: it no
  longer stops with `No module named 'six'`, which 1.0.0 does (`six` is a declared dependency now; pip got it by luck).
  The wheel and the sdist carry the `LICENSE` file, and the package metadata names it ([#252](https://github.com/Atena-IT/open-arena/pull/252)).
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
- A failed cell is a FAILED MLflow run, the last one of a sweep too, and the run logs the batch size the cell used, not the
  framework's 32 (a Harbor cell, one batch, logs none) ([#212](https://github.com/Atena-IT/open-arena/pull/212)).
- A Harbor trial asks its MCP servers from inside the sandbox before the agent starts, and a dead one fails the cell,
  naming it and why ([#213](https://github.com/Atena-IT/open-arena/pull/213)).
- `openarena check` loads the engine's catalogs only when it can load: where it cannot, it skips those checks and says so.
  A command that really needs the engine (`evaluations run` without `--remote`) says it needs WSL2 and exits 1, never a
  traceback ([#242](https://github.com/Atena-IT/open-arena/pull/242)).
- A `folder` dataset's local image and audio files are read into the message by `as_image` and `as_audio`, from the path
  that was checked, only from inside the dataset's folder (an absolute path, a `file:` URL or `../` that leaves it is
  refused), and at most 20 MB each (a larger local file is refused, saying so; a URL or inline bytes are not capped); a
  sample shows such a file as its kind and size. On 1.0.0 they were refused at send time by synalinks' media-root rule.
  No folder is allowed process-wide, so one dataset's rows cannot read another's
  ([#233](https://github.com/Atena-IT/open-arena/pull/233), [#244](https://github.com/Atena-IT/open-arena/pull/244)).
- A finished sweep no longer crashes before it writes `result.json` when a cached cell has no `language_model` value
  ([#231](https://github.com/Atena-IT/open-arena/pull/231)). A saved state that holds a trial of another search space no longer fails with `KeyError: 'language_model'`
  nor leaves a model without a cell, and adding a model to an evaluation that already ran no longer fails the next runs with
  `'<model>' is not in list` ([#240](https://github.com/Atena-IT/open-arena/pull/240)).
- Removing a model from an evaluation whose cell had failed no longer fails every later run with `'<model>' is not in list`;
  a model added in place of a removed one is no longer left without a value or a status, and a model removed and listed
  again keeps its score ([#248](https://github.com/Atena-IT/open-arena/pull/248)).
- Resuming a Harbor cell whose dataset has `repeat` above 1 no longer runs again the rows that already answered ([#234](https://github.com/Atena-IT/open-arena/pull/234)).
- Secrets are masked in every error text: a trace span's status message, the errors a Harbor trial records, logs and
  reports ([#235](https://github.com/Atena-IT/open-arena/pull/235)), and a model's, an A2A agent's or an MCP server's error in a cell's failure, the `dataset_end` event,
  the result, `trial.json` or an A2A warning ([#247](https://github.com/Atena-IT/open-arena/pull/247)).
- A sweep puts the framework's default language model, default embedding model and seed back when it ends, and
  `tempfile.tempdir` is set once per process by Harbor, not on every run ([#241](https://github.com/Atena-IT/open-arena/pull/241)).
- A CSV, JSON or JSONL file saved with a UTF-8 byte order mark (as Excel does) is read correctly by the `local` provider,
  and Unity Catalog tables stored as CSV, JSON or ORC are read in their own format instead of as Parquet; an Avro table
  is refused with a message naming the table and the format ([#238](https://github.com/Atena-IT/open-arena/pull/238)).
- Azure's OpenAI retirement dates are read by the table's column header, so a changed layout gives no date instead of a
  wrong one; the schedule is downloaded from Microsoft's docs page (the GitHub file it read no longer exists), and
  `scripts/refresh_azure_schedule.py` regenerates the copy the package ships, refreshed to December 2026 ([#243](https://github.com/Atena-IT/open-arena/pull/243)).
- `openarena check` keeps the "how to fix" hint of the errors it finds when it validates an evaluation whole, and a key that
  is not text (`1:`, a date) gets a quoted rename suggestion (`"1":`), which YAML reads as text ([#237](https://github.com/Atena-IT/open-arena/pull/237)).
- A YAML merge key (`<<: *base`) in a registry file is read like standard YAML, and a key written twice in one mapping is
  still refused. A registry file that does not read (a key written twice, a syntax error) is one message with its file,
  line and fix on every command, no longer a Python traceback on a run ([#253](https://github.com/Atena-IT/open-arena/pull/253)).
- `openarena leaderboards run` names a model left out because its cell failed (`Not ranked <model>: failed on
  <dataset>`, also in the `--json` file) ([#253](https://github.com/Atena-IT/open-arena/pull/253)).
- The rewards guide says what `answer_accuracy` compares in a text (case, ASCII punctuation, word order, repeated words and
  `a`, `an`, `the`, `of`, `is` do not count; typographic quotes, dashes and the ellipsis character do), and no longer says a
  one-word text scores like `exact_match`. The guides say that `accuracy`, `f1_score`, `precision` and `recall` count
  over all rows together, so they can differ from the mean of per-row scores, and that `f1_score`, `precision` and
  `recall` count repeated words ([#251](https://github.com/Atena-IT/open-arena/pull/251)).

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
  - a timed-out Terminus 2 trial that spent tokens is scored ([#151](https://github.com/Atena-IT/open-arena/pull/151));
  - a resumed cell keeps its answered trials and records the cut ones ([#199](https://github.com/Atena-IT/open-arena/pull/199));
  - a trial the backend is killed under keeps the spend of the calls it made
    ([#202](https://github.com/Atena-IT/open-arena/pull/202)).
- Harbor agents install, run and report their usage and cost: Hermes ([#145](https://github.com/Atena-IT/open-arena/pull/145),
  [#147](https://github.com/Atena-IT/open-arena/pull/147), [#156](https://github.com/Atena-IT/open-arena/pull/156), [#157](https://github.com/Atena-IT/open-arena/pull/157), [#159](https://github.com/Atena-IT/open-arena/pull/159), [#162](https://github.com/Atena-IT/open-arena/pull/162), [#164](https://github.com/Atena-IT/open-arena/pull/164), [#167](https://github.com/Atena-IT/open-arena/pull/167), [#169](https://github.com/Atena-IT/open-arena/pull/169), [#171](https://github.com/Atena-IT/open-arena/pull/171), [#177](https://github.com/Atena-IT/open-arena/pull/177)), SWE-agent
  ([#163](https://github.com/Atena-IT/open-arena/pull/163), [#165](https://github.com/Atena-IT/open-arena/pull/165), [#166](https://github.com/Atena-IT/open-arena/pull/166), [#173](https://github.com/Atena-IT/open-arena/pull/173), [#186](https://github.com/Atena-IT/open-arena/pull/186)), Goose ([#158](https://github.com/Atena-IT/open-arena/pull/158), [#174](https://github.com/Atena-IT/open-arena/pull/174)), Cline ([#158](https://github.com/Atena-IT/open-arena/pull/158)), Terminus 2
  ([#146](https://github.com/Atena-IT/open-arena/pull/146), [#148](https://github.com/Atena-IT/open-arena/pull/148)), OpenCode ([#179](https://github.com/Atena-IT/open-arena/pull/179)), ACP agents ([#182](https://github.com/Atena-IT/open-arena/pull/182)) and OpenHands, which gets
  at least 2 GiB of memory ([#183](https://github.com/Atena-IT/open-arena/pull/183)).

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

[1.5.1]: https://github.com/Atena-IT/open-arena/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/Atena-IT/open-arena/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/Atena-IT/open-arena/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Atena-IT/open-arena/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Atena-IT/open-arena/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/Atena-IT/open-arena/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/Atena-IT/open-arena/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Atena-IT/open-arena/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Atena-IT/open-arena/compare/8e40fea...v1.0.0
[0.2.0]: https://github.com/Atena-IT/open-arena/compare/v0.1.0...8e40fea
[0.1.0]: https://github.com/Atena-IT/open-arena/releases/tag/v0.1.0
