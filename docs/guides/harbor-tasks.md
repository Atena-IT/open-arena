# Harbor tasks

A [Harbor](https://harborframework.com/docs/tasks) task is a folder. It holds
what the agent is told, the sandbox it works in, the tests that score it, and
a reference solution. openarena runs task folders as Harbor defines them: one
trial per task, the model under test driving a Harbor agent, and the task's
own tests giving the score.

## When to use Harbor tasks

A question-and-answer dataset scores what a model **says**. A Harbor task
scores what an agent **does**: the files it leaves, the code it fixes, the
service it gets running. Pick the tool by what you need to check.

| you want to measure | use |
|---|---|
| a short answer, a label, a number | an ordinary dataset ([Datasets](datasets.md)) |
| tool calls against live servers | an `agent:` dataset ([MCP tools](mcp-tools.md)) |
| ordinary questions, worked with a terminal, scored on the answer | a dataset over an [environment](environments.md) |
| work in a sandbox, checked by a script: coding, fixing, configuring | **Harbor tasks** (this page) |

Harbor tasks are the right tool when:

- **The result is a state, not a sentence.** A test suite passes, a file has
  the right content, a server answers on a port.
- **Each task needs its own setup.** Its own repository, data files, packages
  or image.
- **The check is code.** A script can decide, without a model judging free
  text.

They cost more. Every row builds or pulls an image, starts a sandbox, and runs
a whole agent session of many model calls. A Q&A row is one call. Use Harbor
tasks for what a Q&A dataset cannot measure, not as a slower way to ask
questions.

!!! tip "Environment or task folders?"
    When many questions share one sandbox and a reward can score the final
    answer, use a dataset over an [environment](environments.md). When each
    task brings its own files and its own tests, write task folders.

## How a trial runs

```mermaid
sequenceDiagram
    participant O as openarena
    participant S as Sandbox
    participant G as Agent
    participant M as Model under test
    O->>O: copy the task folder for this trial
    O->>S: build environment/ or pull docker_image, start it
    O->>G: instruction.md
    loop until the agent stops or its time runs out
        G->>M: what next?
        M-->>G: a step
        G->>S: run a command
    end
    O->>S: bring in tests/, run tests/test.sh
    S-->>O: /logs/verifier/reward.txt or reward.json
    O->>O: read trajectory.json and the rewards, score the row
```

For each row (one task), openarena:

1. Copies the task folder, so a trial never writes into your source folder.
   The copy is deleted when the trial is done.
2. Starts one Harbor trial with the dataset's agent and the model on the
   evaluation's axis.
3. Lets Harbor build the sandbox, run the agent, then run the verifier
   (`tests/test.sh`) in the same sandbox, or in
   [one of its own](#tests-that-score-finished-trials-again).
4. Reads back the agent's trajectory and what the verifier wrote. The
   `harbor_verifier` reward turns that into the row's score.

## The task folder

```
tasks/<name>/
  task.toml                    the task's settings: timeouts, resources, network
  instruction.md               what the agent is told
  environment/Dockerfile       the sandbox, built from environment/
  tests/test.sh                runs after the agent, writes the score
  solution/solve.sh            what a correct agent does
```

`tasks/` sits beside `configs/` in the [workspace](../workspace.md).
`openarena init` writes a working one, `tasks/hello-world/`. Copy it to start
a new task.

A folder is a task when it holds a `task.toml`. Other folders under `tasks/`
are ignored.

### task.toml

The task's settings, in Harbor's format.

```toml
[metadata]
difficulty = "easy"
category = "general"

[agent]
timeout_sec = 300.0            # how long the agent may work

[verifier]
timeout_sec = 60.0             # how long tests/test.sh may take

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = 1024
# network_mode = "no-network"
# docker_image = "python:3.12-slim"  # a prebuilt image instead of environment/Dockerfile
```

| section | key | what it does | why you set it |
|---|---|---|---|
| `[metadata]` | free labels | describes the task | to sort and read tasks; not used for scoring |
| `[agent]` | `timeout_sec` | how long the agent may work | a hard task needs more; a cap stops a looping agent burning tokens |
| `[verifier]` | `timeout_sec` | how long `tests/test.sh` may take | a test suite that compiles or starts a server needs more |
| `[environment]` | `build_timeout_sec` | how long building the image may take | a heavy image (compilers, ML packages) needs more |
| `[environment]` | `cpus`, `memory_mb`, `storage_mb` | the sandbox's resources | a build or test suite that would be slow or killed otherwise |
| `[environment]` | `gpus`, `gpu_types` | GPUs | only for tasks that need them; not every sandbox provider has any |
| `[environment]` | `network_mode`, `allowed_hosts` | `public`, `no-network`, or `allowlist` | to stop the agent fetching the answer, or limit it to a package index |
| `[environment]` | `docker_image` | a prebuilt image instead of `environment/Dockerfile` | a faster start when nothing task-specific is installed |
| `[environment]` | `workdir`, `env` | where commands start; variables in the container | to match what the instruction says |

The `[environment]` keys are the ones openarena writes for an
[environment](environments.md) entry. That page explains each in more depth.

!!! warning "A task folder is run as written"
    openarena adds nothing to a task's `task.toml`. On the local Docker, a
    dataset over an environment gets default limits (2 CPUs, 2048 MB) when it
    sets none. A task folder does not, and Docker would give the container
    the whole machine. Set `cpus` and `memory_mb` in every task.

!!! warning "In-sandbox agents need the network"
    Most agents run inside the sandbox and call the model from there (see
    [Agents and models](#agents-and-models)). A task with
    `network_mode = "no-network"` cuts them off. `check` catches this for an
    environment entry, but does not read a task folder's `task.toml`. Use
    `terminus-2` for a no-network task.

### instruction.md

Plain text for the agent: what to do, where the inputs are, where the result
must go. It is the only thing the agent is told.

- **Name exact paths and formats.** "Write the total to `/app/total.txt`, as a
  single integer." The tests check those, so the agent must know them.
- **State what the tests check.** If they run the project's test suite, say
  it must pass. Do not hide a requirement the agent cannot guess.
- **Say what must be true at the end, not how to get there.** The tests
  check the outcome, not the commands.

The instruction is also the row's `question` in the trials log and the
answers view.

### environment/

The sandbox's build context. Harbor builds `environment/Dockerfile` from it,
unless `task.toml` names a `docker_image`.

```dockerfile
FROM python:3.12-slim
# terminus-2 works its terminal through tmux.
RUN apt-get update && apt-get install -y --no-install-recommends tmux && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY data/ /app/data/
```

- `COPY` paths are relative to `environment/`. Put the task's input files
  there (`environment/data/`).
- Install what the agent and the tests need. A test that runs `python3` or
  `pytest` needs them in the image: the tests run in the same sandbox.
- Do not put the tests or the solution in the image. Harbor brings the tests
  in after the agent is done, so the agent cannot read them.
- Pin versions (`FROM python:3.12-slim`, `pip install pandas==2.2.2`). An
  image that changes between runs moves scores for reasons that are not the
  model.

!!! warning "tmux"
    `terminus-2`, the default agent, works through `tmux`. Without it in the
    image, it installs tmux at the start of every trial, which needs a
    package manager and the network, and fails without them. Install it in
    the Dockerfile. The arena turns off its terminal recording, so
    `asciinema` is not needed unless the agent is told to record
    (`record_terminal_session: true`).

### tests/: the verifier

Harbor runs `tests/test.sh` in the sandbox after the agent stops. It writes
the score to one of two files:

=== "reward.txt"

    One number from 0 to 1. `1` is solved, `0` is not, fractions are allowed.
    It is read as the key `reward`.

    ```bash
    #!/bin/bash
    mkdir -p /logs/verifier
    if [ "$(cat /app/hello.txt 2>/dev/null)" = "Hello, world!" ]; then
      echo 1 > /logs/verifier/reward.txt
    else
      echo 0 > /logs/verifier/reward.txt
    fi
    ```

=== "reward.json"

    Several named numbers. The `harbor_verifier` reward reads `reward` unless
    you point it at another key.

    ```json
    {"reward": 0.75, "builds": 1, "tests_pass": 0.5}
    ```

    Every value must be a number: a text value fails the row. Always write a
    `reward` key, or point the reward at a key you do write.

How the reward is held to range:

| the verifier wrote | the row scores |
|---|---|
| a number in 0–1 | that number |
| a number outside 0–1 | clamped to 0 or 1, with a warning in the run's log |
| `nan` or `inf` | 0, with a warning |
| no `reward` key, or no file | 0 |

#### Writing a verifier you can trust

The verifier is the whole measurement. A wrong one ranks models on noise.

- **Test the outcome, not the method.** Check the file, the output, the exit
  code. Do not look for the command you expected the agent to run.
- **Never fail on what the instruction did not ask for.** If it says "a
  CSV", do not require a header it never mentioned.
- **Write a score on every path.** Write `0` first, then overwrite it. A
  crash halfway still leaves a score.
- **Make it deterministic.** No network calls, no clock, no random data; fix
  seeds. Give slow checks a generous `[verifier] timeout_sec`, so a busy
  machine does not fail a solved task.
- **Give partial credit when the task has parts.** 0.6 for "builds and passes
  3 of 5 tests" separates models that a 0 for both would not.
- **Keep the sub-scores.** Write them to `reward.json` beside `reward`, and
  report them as extra metrics, each on its own scale (see
  [A dataset of tasks](#a-dataset-of-tasks)).

A verifier with partial credit:

=== "tests/test.sh"

    ```bash
    #!/bin/bash
    mkdir -p /logs/verifier
    # Written first: if the check crashes, the task still scores 0.
    echo '{"reward": 0}' > /logs/verifier/reward.json
    python3 "$(dirname "$0")/check.py"
    ```

=== "tests/check.py"

    ```python
    import json
    from pathlib import Path

    try:
        report = json.loads(Path("/app/report.json").read_text())
    except (OSError, ValueError):
        report = None
    ok = isinstance(report, dict)
    checks = {
        "exists": ok,
        "total": ok and report.get("total") == 42,
        "regions": ok and sorted(report.get("regions") or []) == ["eu", "us"],
    }
    scores = {name: float(passed) for name, passed in checks.items()}
    scores["reward"] = sum(scores.values()) / len(checks)
    Path("/logs/verifier/reward.json").write_text(json.dumps(scores))
    ```

A `pytest` file works the same way: `test.sh` runs it, then writes the score
from its result.

#### Tests that score finished trials again

By default the tests run in the agent's sandbox, which is gone when the trial
ends. So when you change them, the agent has to run again. If the tests only
need some files the agent leaves, give them a sandbox of their own:

```toml
# task.toml, above the first [section]
artifacts = ["/app/report.json"]     # what the tests read, copied out when the agent stops

[verifier]
environment_mode = "separate"
```

The tests' sandbox starts from the same image as the agent's, and holds only the
`artifacts`, at the same paths. After a change under `tests/`, the next run
scores the finished trials with the new tests: no agent runs, and the model
under test is not called.

- Only the tasks whose `tests/` changed are scored again.
- Tokens, cost, latency and `sandbox_cost` stay those of the first run. The
  time of the new tests' sandbox is not added.
- A trial the new tests give no score counts 0 (broken tests, a sandbox that
  would not start), and its line in `harbor/trials.jsonl` stays `unscored` and
  says why. When no row of the cell gets a score, the cell fails. Either way the
  next run tries those trials again. In a finished cell it runs no agent, not
  even for a row whose agent gave no answer.
- A file of `artifacts` that the agent never wrote is missing for the new tests
  too: write them to score its absence. A trial that Harbor ran no tests on, for
  how its agent failed, still gets no score.
- A change to any other file of a task runs the agents again, `task.toml`
  included. So does adding the lines above to a task that already ran, once,
  and any change to a multi-step task (`steps/<name>/tests/`).
- When one of the changed tests runs in the agent's sandbox, or the state was
  saved by openarena 1.4.0 or earlier and not run since, the whole cell runs
  again, and the run says which. A trial whose collected files are gone runs
  its agent again too, and counts what both runs spent.

### solution/

`solution/solve.sh` is what a correct agent would do. Harbor's `oracle` agent
runs it, and the tests must then give 1. That proves the task can be solved
and the tests are right. An evaluation does not run the oracle: it is for
checking the task while you write it.

Both scripts must be executable:

```sh
chmod +x tests/test.sh solution/solve.sh
```

??? details "Multi-step tasks"
    A Harbor task may hold a `steps/` folder, one sub-folder per step, instead
    of a top-level `instruction.md`. openarena runs the folder as Harbor
    defines it. The row's `question`, shown in the trials log, is the first
    step's `instruction.md`.

### A clock across steps

A task can run on the same virtual clock as an environment (see
[Environments](environments.md), its Virtual clock section) and say when each
of its steps begins. It declares the clock in `task.toml`'s `[metadata]`,
which Harbor does not read:

```toml
[metadata.arena.clock]
start = "2026-03-02T08:00:00Z"   # the virtual time when the sandbox is ready
rate = 0                         # frozen: required with step times

[metadata.arena.clock.steps]     # optional: when each step begins
day2 = "2026-03-03T08:00:00Z"
day3 = "2026-03-04T08:00:00Z"
```

openarena arms the clock in the copy of the task it makes for each trial; the
source folder is never changed.

- **The healthcheck** writes the clock before your own healthcheck runs.
- **Each step with a time** jumps the clock there at the top of its
  `workdir/setup.sh`, before your commands; a `setup.sh` is created when the
  step has none.
- **A step not listed** keeps the clock where the previous step left it.

Anything that copies a task through `openarena.programs.harbor_program.copy_task`
arms it the same way.

These rules are checked before any trial runs, and each refusal names the task:

- `start` and `rate` follow the environment clock's rules, and every time
  carries an offset (`Z` for UTC) and is to the second.
- The task runs on Linux: the clock is armed by POSIX shell commands, so
  `[environment] os = "windows"` is refused.
- Step names are the task's `[[steps]]`. Their times increase in the order the
  steps run, and none comes before `start`.
- Step times need `rate = 0` and an agent that runs as root: each step's
  `setup.sh`, which moves the clock, runs as that step's agent.

A jump never moves the clock back: a step that finds it already past its time
fails, and says so. A plain `harbor run` of the source folder runs on real time,
because Harbor ignores `[metadata]`. Run the task through openarena, or run a copy
that `copy_task` armed.

## A dataset of tasks

A `harbor_tasks` dataset reads a folder of tasks, one row per task.

```yaml
datasets:
  my-tasks:
    type: harbor_tasks
    config:
      path: tasks                  # relative to the workspace; the run copies it
      tasks: [hello-world]         # only these folders; none runs every task under path
    harbor:
      agent: terminus-2
      timeout_sec: 600             # per task, over task.toml's [agent] timeout_sec
    reward: harbor-tests
    metrics:
      - {class: harbor_verifier, alias: tests_pass, key: tests_pass}
rewards:
  harbor-tests:
    type: harbor_verifier          # reads what tests/test.sh wrote
```

| field | what it does | when to set it |
|---|---|---|
| `config.path` | the folder holding the tasks | always. Relative to the workspace (the parent of `configs/`), and copied beside the run's config at every run, so a relative path that leaves the run's folder (`..`), or names what the run keeps there (`harbor`, `environments`, a dataset's name), is refused. An absolute path is read in place |
| `config.tasks` | only these task folders, by name | to run a subset. A name without a `task.toml` stops the run. Left out, every task under `path` runs, sorted by name |
| `config.limit` | at most this many tasks | a first run on a few tasks |
| `config.repeat` | each task this many times | to measure how often a model succeeds, not whether it did once |
| `config.batch_size` | tasks run at once (default 1) | on a cloud sandbox, to run trials in parallel |
| `harbor.agent` | the Harbor agent the model drives (default `terminus-2`) | see [Agents and models](#agents-and-models) |
| `harbor.timeout_sec` | how long the agent may work on each task | one budget for every task, whatever its `task.toml` says |
| `reward` | a `harbor_verifier` reward | always |
| `metrics` | more `harbor_verifier` columns, each with its `key` | to report `reward.json`'s sub-scores beside `reward` |

No `input_template` is needed: each row is the task's name, its folder and its
instruction.

The `harbor_verifier` reward takes one setting, `key`: the key of
`reward.json` it reads, `reward` by default.

Under `metrics:` it is not held to 0 to 1: the column keeps what the verifier
wrote, so a score out of 100 stays 64 and a count of turns stays 37. The cell
is the mean over the trials that wrote a number for the key. A trial that wrote
none is left out, and a cell where no trial wrote one has no value (with
`objective: true`, such a trial counts as 0). A count where less is better
needs `direction: min`. Say what the number is with `unit` or `range`, so that
nobody reads 64 out of 100 as 64 turns:

```yaml
datasets:
  my-tasks:
    # ...
    metrics:
      - {class: harbor_verifier, alias: game_score, key: score, range: [0, 100]}
      - {class: harbor_verifier, alias: turns_to_win, key: turns_to_win, direction: min, unit: turns}
```

!!! tip "On a platform"
    `openarena push` sends the task folders with the dataset, and gives a task
    another name when the platform has a different one under the same name.
    Scripts and Dockerfiles go with Unix line endings, any other file as it
    is; a change of a file's mode alone (`chmod +x`) is not seen
    ([how](../cli.md#task-folders-and-environment-files)).

!!! warning "Not for task folders"
    `harbor.environment` is refused: each task brings its own sandbox.
    `harbor.instructions` and `harbor.answer_file` belong to a dataset over an
    [environment](environments.md), and `openarena check` refuses them here.
    A task folder runs as written, so neither would reach its instruction:
    `check` says `` a `harbor_tasks` dataset runs each task as written:
    `instructions` is never said to the agent `` (write it in the task's
    `instruction.md`) and `` a `harbor_tasks` dataset is scored by each task's
    own tests: `answer_file` is never written, and leaves the answer empty ``
    (the task's `tests/` read what the agent left in the sandbox).

A Harbor dataset cannot share an evaluation with other kinds of dataset. Give
it its own evaluation ([Running evaluations](evaluations.md)).

After editing a task, run again: the dataset's finished cells notice that a
file of a task they run changed, and run again. Changing only the dataset's
`reward` or `metrics`, or the reward's entry in the workspace, runs no agent:
the cells are scored again from their trials
([Resuming](evaluations.md#resuming-and-starting-over)). Nor does changing only
a task's `tests/`, when they
[run in a sandbox of their own](#tests-that-score-finished-trials-again).

## Agents and models

The agent is the program that works in the sandbox. The model on the
evaluation's axis is what the agent calls to decide each step.

| agent | runs | calls |
|---|---|---|
| `terminus-2` (the default) | on your machine | any provider |
| `claude-code` | in the sandbox | Anthropic models only |
| `codex` | in the sandbox | OpenAI models only |
| `gemini-cli` | in the sandbox | Google models only |
| `opencode`, `openhands`, `mini-swe-agent`, `swe-agent`, `cursor-cli` | in the sandbox | any provider |
| `goose` | in the sandbox | Anthropic, Databricks, Google, OpenAI, OpenRouter and Tetrate models |
| `cline-cli` | in the sandbox | Anthropic, Gemini, OpenAI, OpenRouter, xAI and Cline models, the ones whose key Harbor hands it |
| `pi` | in the sandbox | the providers pi knows, by Harbor's name: `openai`, `anthropic`, `openrouter`, `groq`, `mistral`, `deepseek`, `xai`, `together` and more; not `gemini/` (Harbor 0.27 names it `gemini`, pi says `google`), nor `nebius/`, nor `fireworks_ai/` (pi says `fireworks`), nor a custom endpoint (`OPENAI_BASE_URL`) |
| `hermes` | in the sandbox | Anthropic, OpenAI, Z.ai, Kimi and MiniMax models with their provider's key; `openrouter/` ids with `OPENROUTER_API_KEY`; DeepSeek, Groq, Mistral, xAI, Together, NVIDIA, Meta, Moonshot and Vercel models through their OpenAI-compatible endpoint; not `gemini/` nor any other provider |

How to choose:

- **Comparing models:** keep one agent for all of them. `terminus-2` takes
  any provider, so it is the usual choice.
- **Comparing agents:** one dataset per agent over the same tasks, with the
  same models where the agents allow it.
- **A local model** (`ollama/...`, `vllm/...`): only `terminus-2`. An agent
  in the sandbox cannot reach your machine's `localhost`.
- **A task with no network:** only `terminus-2`. The others call their model
  from inside the sandbox.

`check` and the run refuse a pairing that cannot work, and say why.
`gemini-cli`, `goose`, `opencode`, `mini-swe-agent`, `cursor-cli`, `hermes`,
`pi` and `cline-cli` need a `provider/model` id. `swe-agent` runs as Harbor's
SWE-agent on the task's folder, made a git repository with its files
committed when it is not one. `opencode` runs as Harbor's OpenCode, except
that its exit code 1 after a run that finished is not an error. An agent in
the sandbox installs itself
there before its first step, in each sandbox (Hermes takes several
minutes); Hermes reads its key from the arena's own environment, and
runs as Harbor's Hermes with one fix: it installs a pinned release
(v0.23.4) where the trial runs it, checks it with a command Hermes still
has (harbor-framework/harbor#3091), and gets 30 minutes to set up. A run
that ends on a model error and leaves no answer fails its row, with the
error, even when the agent exits as if it had worked (pi does); a task
folder keeps what its own tests scored, and its trial notes the error.

Beside Harbor's own agents, `agent:` takes two more kinds, checked by
their shape (a class of your own is also read once the operator allows its
module, below), nothing installed until the trial:

- **An agent of the public ACP registry**
  ([agentclientprotocol.com](https://agentclientprotocol.com)), as
  `acp:<id>`, pinned with `acp:<id>@<version>`: Harbor installs it in the
  sandbox and drives it over the Agent Client Protocol. It needs a
  `provider/model` id and the network, like the agents above.
- **A Harbor agent class of your own**, as `package.module:ClassName` (a
  `BaseInstalledAgent` or `BaseAgent` subclass), off unless whoever runs the
  arena lists the module prefixes classes may come from in
  `OPENARENA_HARBOR_AGENT_MODULES` (comma-separated): a module not listed is
  refused by name, before anything is imported. The package must be installed
  beside the arena; a class whose module is allowed is imported when `check`
  reads it and when the run builds, and one that is not a Harbor agent is
  refused. `check` reads it as it reads Harbor's own: it runs in the sandbox,
  calls the providers it names (`MODEL_PROVIDERS`), and takes the model's
  `params` its `options_model` declares (the rest are left out, with a
  warning). A module that is not allowed is never imported, so nothing is
  known of it and it gets none of the model's `params`.

  A command-line harness Harbor does not ship needs no agent written from
  scratch: subclass `openarena.harbor_cli_adapter.CliAdapter`, fill in what
  installs it (`CHECK`, `INSTALL`), how it runs (`COMMAND`, `ENV`, `model_env`)
  and the providers it calls (`MODEL_PROVIDERS`), and write `parse`, which
  turns the events the command wrote into an ATIF trajectory. The instruction
  reaches the command in `$OPENARENA_INSTRUCTION`, the model's key in the
  environment, and the trajectory's tokens and cost fill the trial's (a cost it
  leaves out is its tokens at the arena's price, as SweAgent's). The
  harness is used as published, never patched. The module's docstring lists
  what the base class takes care of. Such a class installs its own pinned
  `VERSION` when the dataset sets `agent_version: latest`.

`agent_version` pins the version of an agent Harbor installs (an ACP agent
is pinned in its name instead): letters, digits, `.`, `_`, `+`, `-`. Left
blank, the agent installs the arena's pin, the last version the arena checked
(`AGENT_VERSIONS` in `openarena.config.entries`, bumped on purpose); `latest`
installs the newest, so two runs may not run the same agent. An agent that
runs in the arena installs nothing and ignores it.

`agent_env` is the environment of the agent's own process, for its flags.
It is **not for secrets**: a dataset keeps it in plain text. So it refuses a
`${NAME}` (which would read the arena's own environment), and any name that
holds a key or would redirect the model's key or traffic, or change what the
process loads: `*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_BASE_URL`,
`*_API_BASE`, `*_ENDPOINT`, `*_PROXY`, the providers' own prefixes
(`OPENAI_`, `ANTHROPIC_`, `AWS_`...), `LD_*`, `PATH`, `NODE_OPTIONS`,
`PYTHONPATH` and the like. The model's key comes from the run, as for every
agent.

```yaml
harbor:
  agent: acp:claude-acp@0.13.0
  agent_env:
    DISABLE_AUTOUPDATER: "1"
```

The model entry's `params` reach the agent where it takes them:
`temperature`, `reasoning_effort` and, for agents that pass call settings
through, `max_tokens`. A param the agent does not take is dropped, with a
warning in the run's log. See [Models](models.md).

## Where it runs

`ARENA_HARBOR_SANDBOX` names the sandbox provider (`e2b`, `docker`,
`daytona`, `modal`, ...), `e2b` by default. Without the provider's key
(`E2B_API_KEY`) or its SDK, trials fall back to the local Docker. With neither, the run refuses to start. A
provider name Harbor does not know fails the run with the list of known ones.
Task folders bring their own environment, so they always run on this
provider; an environments.yaml entry's `sandbox:` applies to datasets over
rows only ([Environments](environments.md#one-environment-on-its-own-provider-sandbox)).

| variable | default | what it does |
|---|---|---|
| `ARENA_HARBOR_SANDBOX` | `e2b` | the sandbox provider |
| `ARENA_HARBOR_SANDBOX_OPTIONS` | none | the provider's own settings, a JSON object Harbor hands its environment |
| `ARENA_HARBOR_LOCAL_TRIALS` | `1` | trials at once on the local Docker |
| `ARENA_HARBOR_<PROVIDER>_TRIALS` | `8` | trials at once on a cloud provider (`ARENA_HARBOR_E2B_TRIALS` on E2B), every run of the process together, started a second apart; keep it under the provider's plan |
| `ARENA_HARBOR_LOCAL_CPUS`, `ARENA_HARBOR_LOCAL_MEMORY_MB` | `2`, `2048` | default limits for a dataset over an environment, on the local Docker |
| `ARENA_HARBOR_WORKDIR` | the run's state folder | where task copies and trials are written |

A run keeps `batch_size` trials going at once (8 when neither the run
nor its evaluation sets one), every model and harness together: each Harbor
cell runs on a thread of its own, its rows share the run's slots, and a new
trial starts as soon as one ends. A trial the model's provider rate-limited
(a 429) halves them for the rest of the run and runs once more, at the back of
the queue. Each provider also caps the trials of every run together: on the
local Docker one at a time unless `ARENA_HARBOR_LOCAL_TRIALS` says otherwise,
whatever the `batch_size`. A few containers at once, with a local model
loading, can freeze the machine.

??? details "Docker installed as a snap"
    A snap Docker reads neither hidden folders (the run's state is under
    `.open-arena/` by default) nor `/tmp`. When openarena detects one, task
    copies, trials and temporary files go under `~/arena-harbor/` instead.
    Set `ARENA_HARBOR_WORKDIR` to choose the folder yourself.

## What a trial produces

The row's prediction is the agent's **trajectory**, in Harbor's ATIF format,
plus two fields openarena adds:

| field | what it holds |
|---|---|
| `steps` | each step: its `source` (`system`, `user` or `agent`), its `message`, its `tool_calls` and the `observation` that came back |
| `agent`, `final_metrics`, ... | the rest of Harbor's trajectory, as the agent wrote it |
| `answer` | the agent's last message with text |
| `rewards` | what the verifier wrote: `reward.txt` as `reward`, or the keys of `reward.json` |

The trajectory is read from the trial's `agent/trajectory.json`. Only agents
that write one are offered.

Each trial's logs land under the run's `harbor/trials/<trial>/`, named after
the task, the model and a short id. One line per trial goes to
`harbor/trials.jsonl`:

| key | |
|---|---|
| `trial`, `dir` | the trial's name and its logs folder |
| `dataset`, `task`, `model`, `agent` | what ran |
| `question` | the instruction |
| `status` | `started` as the trial begins, then `answered` or `failed`: read each trial's last line. `unscored` is an answered trial whose task's `tests/` changed: [the new tests score it](#tests-that-score-finished-trials-again) before the cell uses it, and one that stays so says why in `error` |
| `cut` | `true` on a trial stopped before its end (the sweep cancelled, or the backend killed under it): its spend is recorded, and a resume runs its row again while keeping every answered trial. A new scoring stopped after its judge was called leaves such a line too, with that `reward_usage` alone: no agent runs for it. Its usage comes from its [recorded model calls](#recorded-model-calls), else from Harbor's count when Harbor stopped it, else from its trajectory so far. The calls of a trial that Harbor did not end (the backend was killed) have no time, so the cell's latency and its figures per call leave them out, while its cost and tokens count. An agent in a cloud sandbox leaves no usage then, its logs never downloaded: its cost is unknown, and its `sandbox` runs only to the last write in its folder |
| `answer`, `steps`, `rewards` | for an answered trial |
| `error` | why it failed, or why an answered trial stopped early |
| `seconds`, `input_tokens`, `cached_tokens`, `output_tokens` | time and tokens; `input_tokens` includes the cached ones |
| `usage_source` | where tokens and cost come from: `calls` (the agent's [recorded model calls](#recorded-model-calls), with none known to be missing), `agent` (its own count), or `partial` (the record [may not be whole](#recorded-model-calls): each figure is the larger of the two) |
| `agent_usage` | with recorded calls: the agent's own count, when it is not the same |
| `reasoning_tokens`, `cost_source`, `models` | with recorded calls: the reasoning tokens, part of `output_tokens`; `charged` (what the provider said it charged), `list` (the list price) or `mixed`; and the same figures for each model called |
| `cost_usd` | what the trial's model calls cost ([Cost and time](#cost-and-time)); `null` when unknown, absent when the agent never ran |
| `reward_usage` | for a task [scored by the arena's rewards](#scoring-with-the-arenas-rewards): what their model calls counted, under `llm` and `embedding` (`calls`, `prompt_tokens`, ..., `cost`, which is `null` when unknown). No part of `cost_usd` |
| `sandbox` | what the trial's sandbox cost: `provider`, `seconds` (from the environment's setup to the trial's end), `cpus`, `memory_gib`, and `disk_gib` and `gpus`/`gpu_type` where the provider prices them (the run's override, else the task's, else the provider's default), `rates` (the provider and the day its rates were read, `openarena/lookups/sandbox_prices.py`) and `usd`; `usd` null with `unpriced` and `why` when the rates cannot price it (a provider with no row, a GPU type with no rate, an unknown size) or when a paid sandbox did not start |
| `agent_version` | for an agent Harbor installs: `requested` (the pin, or `latest`), `detected` (what its version command printed after the install), `origin` (`arena` for the arena's pin, `harness` for the dataset's `agent_version`, `latest`) and a `warning` when the pin and what ran differ; for an ACP agent, `detected` alone, the version it gives of itself |

See [Reading results](results.md) for how to read a run.

How failures score:

- **The agent ran out of time:** the trial still answered. The verifier
  scores what the agent left, and `error` says why it stopped.
- **No trajectory** (the sandbox would not start, the agent crashed before
  its first step): the row scores 0, with Harbor's error in `error`. One flaky
  sandbox does not sink the cell.
- **No row of a cell answered:** the cell fails. That is the sandbox, the
  image or a key, not the model, and a 0 would rank it as if it were.

!!! tip "A task that scores 0 for every model"
    Check the task before blaming the models. Its `solution/solve.sh` should
    make its tests give 1, and the trial's logs show what the verifier saw.

## Scoring with the arena's rewards

Some tasks have no answer a script can check: a written summary, an
explanation. A task folder can then have the arena's rewards score it, a
judge model for example.

- `tests/rewards.yaml` lists the rewards, written like the workspace's
  `rewards.yaml`. Models are named by their `models.yaml` key.
- `tests/expected.txt`, when present, is the expected answer the rewards
  compare with.
- `tests/test.sh` copies the agent's answer to `/logs/verifier/answer.txt`.
  Without that file, the answer is the agent's last message.

=== "tests/rewards.yaml"

    ```yaml
    rewards:
      judge:
        type: lm_as_judge
        config:
          language_model: gpt-4o-mini
          instructions: Score 1 when the summary names the root cause and the fix, else 0.
    ```

=== "tests/test.sh"

    ```bash
    #!/bin/bash
    mkdir -p /logs/verifier
    cp /app/summary.md /logs/verifier/answer.txt 2>/dev/null
    echo '{"answer_collected": 1}' > /logs/verifier/reward.json
    ```

Each reward is one named score, merged into `rewards`. The first is also
`reward`, unless one of them is named `reward`, and it replaces any `reward`
the verifier wrote. The dataset's own reward stays `harbor_verifier`.

A `rewards.yaml` that is not valid, names an unknown reward type or a model
missing from `models.yaml` stops the run, saying what to fix. One that fails
while scoring sets `reward` to 0 and says why in the trial's `error`.

A judge costs a model call per trial, on top of the agent's. That spend is the
cell's `reward_cost` (`reward_embedding_cost` for `cosine_similarity`), not its
`cost`: list the metric to see it. A call billed nothing is priced at the
arena's price; with no price, the metric has no value. A resumed or rescored
cell books what its trial lines say and calls no judge again, unless the task's
`tests/` changed: a trial they score again calls the judge, and that new call
counts in place of the old one. A judge call that a stopped run cut short counts
too, in every later scoring. An older engine's lines do not say what their judge
spent, so there too the metric has no value.

## Timeouts and attempts

| knob | where | what it limits |
|---|---|---|
| `[environment] build_timeout_sec` | `task.toml` | building the image |
| `[agent] timeout_sec` | `task.toml` | the agent's work on this task |
| `harbor.timeout_sec` | the dataset | the agent's work on every task; overrides `task.toml` |
| `[verifier] timeout_sec` | `task.toml` | `tests/test.sh` |
| `repeat` | the dataset's `config` | trials per task (default 1) |

How to set them:

- **Agent timeout.** Time the solution yourself, then give the agent several
  times that. Too short and good models fail on the clock; too long and a
  looping agent spends tokens for nothing. Use `harbor.timeout_sec` for one
  budget across tasks, `task.toml` when tasks differ.
- **Verifier timeout.** Be generous. A verifier that times out scores a
  solved task 0.
- **Build timeout.** Raise it for heavy images, or build the image once and
  use `docker_image`.
- **Attempts.** A failed trial is not retried. `repeat: 3` runs each task
  three times and the cell's score is the mean: the success rate. Agents are
  not deterministic, so one trial per task says little on a small set.

## Importing existing task sets

openarena has no importer. A task set already in Harbor's folder format runs
as it is: copy its task folders under `tasks/`, or point `config.path` at
them, and list them in a `harbor_tasks` dataset. A set in another format must
be converted to this layout first.

Before you run an imported set:

- **Check the agent fits.** For `terminus-2`, the images need `tmux`, or a
  package manager and the network to install it.
- **Check the network.** A task with `network_mode = "no-network"` works only
  with `terminus-2`.
- **Check the resources.** A task that leaves `cpus` and `memory_mb` blank
  gets the whole machine on the local Docker.
- **Run a few first.** `limit: 3` with one model. Read the trials before you
  run the whole set.

## Cost and time

A Harbor evaluation runs `tasks × repeat × models` trials. Each trial is an
image build or pull, a sandbox start, an agent session of many model calls,
and the verifier.

- **Time.** On the local Docker, trials run one at a time by default: 50 tasks
  of 5 minutes each is about 4 hours per model. A cloud provider with a
  larger `batch_size` runs them in parallel.
- **Tokens.** An agent session makes many model calls, each over a growing
  history. One task can cost as much as many Q&A rows. The agent's timeout is
  your cost cap.
- **What is reported.** Where the [model calls are recorded](#recorded-model-calls),
  tokens and cost come from them: a call costs what the provider says it charged,
  else its tokens at the list price of the model asked. Elsewhere tokens are
  the agent's own count. So is cost, when the agent reports one above 0; else it
  is the tokens at the arena's price for the model, cached input at the price
  source's cache rate. A local model costs 0.
  SWE-agent, Hermes and the CLI adapters price a missing cost themselves:
  SWE-agent and the adapters bill cached input at the full input rate, and
  Hermes leaves it out. Latency is the agent's seconds per model call, the
  commands it ran in between included. The cost of a cell counts the figures of a
  trial that is `partial`, so the cell cost at least that much.
- **Unknown cost.** With no cost reported and none to work out (no price for the
  model, cached tokens and no cache rate, or no tokens counted; a recorded call
  with neither a charge nor a price), the trial's
  `cost_usd` is `null` and the cell has no `cost` or `avg_cost_per_call`, never
  the sum of the other trials. With `objective: true`, the model is left out of the
  Pareto frontier. In a ranking, a cell with no `cost` cannot break a
  cost budget, and `cost` carries no weight while one cell lacks it. A finished
  cell keeps the figures it was run with
  (`--no-cache` runs it again). A resumed or rescored cell does not price an
  older engine's trial line: one with usage and no cost is unknown.
- **Plan in steps.** One task with one model, then a few tasks, then the set.
  Finished cells are kept, so a stopped run resumes where it stopped.

See [Running evaluations](evaluations.md) for running and resuming.

### Recorded model calls

An agent's own report can leave out a reply cut by `max_tokens`, which is paid
(`terminus-2`), reasoning tokens (OpenCode's), calls to a second model (the one
that writes a session's title) and what the provider charged.

`terminus-2` calls its model from your machine, so openarena writes each call
down itself, on any provider and in any sandbox, in `calls.jsonl` in the trial's
folder: a line as the call leaves, another with what it used. An agent class of
your own that calls `litellm.acompletion` has the same.

For `opencode` and `mini-swe-agent` on an `openrouter/` or `openai/`
model, openarena reads them from the calls themselves: as the agent is about to
run, it starts a small recorder in the sandbox and points the agent at it, on
`127.0.0.1`. The recorder passes each request's body on unchanged and writes the
model asked and the usage, never a prompt, a header or a key, to
`agent/model-calls.jsonl` in the trial's folder.

The agent goes to its provider as before, and the line says `usage_source:
agent`, where the recorder cannot serve it: the image has no `python3` (none is
installed for it), the task restricts the network or has several steps, the
agent takes its endpoint from its own configuration, or no request reaches the
provider through the recorder. It runs beside the agent, so a task or an agent
in the sandbox can make its figures wrong.

The line says `usage_source: calls` when each request that left has an answer: its
usage, or the provider's refusal (a 4xx status), which costs nothing. It says
`partial` when a paid call may be missing:

- a request got no answer, or a server's error (5xx) that does not say what it
  used: the agent's time ran out while it waited, a timeout, a connection that
  dropped. The client library then sends some requests again by itself, and the
  provider may bill both;
- a reply was streamed, or came with no usage;
- the agent counted more tokens than its calls did, or none at all when its calls
  were recorded on your machine: it may have made others in the sandbox.

The recorder in the sandbox differs in one thing: a server's error costs nothing
there. Neither record is the provider's bill, so compare with your account when
the exact figure matters.

## Checklist for a new task

1. Copy `tasks/hello-world/` to `tasks/<name>/` and write the five files.
2. `chmod +x tests/test.sh solution/solve.sh`.
3. Set `cpus`, `memory_mb` and the timeouts in `task.toml`.
4. Make sure the solution makes the tests give 1, and that doing nothing
   gives 0.
5. Add the task to a `harbor_tasks` dataset, then run `openarena check configs`
   ([Checking configs](check.md)).
6. Run it with one model and read the trial before you scale up.
