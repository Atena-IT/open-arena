---
name: openarena-read-results
description: Use when an openarena run has finished or failed and its outcome has to be understood — reading result.json (cells, metrics, status, the Pareto frontier), finding why a cell failed or scored 0 (missing API key, unreachable model, bad template, sandbox trouble) from trial.json, and reading a Harbor run's trials.jsonl and per-trial logs.
---

# openarena-read-results

Everything a run produced is under `<state-dir>/<evaluation>/` (default
`.open-arena/<evaluation>/`, see `openarena evaluations run --help`):

```
config.yaml                    what ran: the evaluation and every entry, gathered; rewritten each launch
result.json                    the scores; written only when the sweep finishes, replaced on each run
<dataset>/trial_N/trial.json   one per model: status, metrics, and `message` (the full traceback)
harbor/trials.jsonl            Harbor datasets only: one line per row
harbor/trials/<trial>/         that row's logs
```

Read `config.yaml` in the run folder, not `configs/`, to know what produced a
number. Outside Harbor's `trials.jsonl` the CLI keeps no per-row answers; it
traces only to the destinations `ARENA_TRACE_DESTINATIONS` names (langsmith,
datadog), never to MLflow.
Full reference: [Reading results](https://atena-it.github.io/open-arena/guides/results/).

## Did it work?

`openarena evaluations run` exits 1 when any cell failed, after printing
`N cell(s) failed: <model> × <dataset>, ...`; `result.json` is written
either way. A failed cell also prints `<model> failed: <last line of the
error>` after its dataset. Exit 0 means every cell scored, not that the
scores are good: still read the statuses and values.

## result.json

```json
{
  "meta": {
    "config": ".open-arena/smoke/config.yaml",
    "models": ["qwen38", "gpt-4o-mini"],
    "datasets": ["gsm8k-20"],
    "metrics": ["reward"],
    "directions": {"gsm8k-20": "max"},
    "metric_directions": {},
    "objectives_by_ds": {"gsm8k-20": [["reward", "max"]]},
    "frontier_by_ds": {"gsm8k-20": []},
    "config_hash": "9b2f6c1e5a7d4038b1c96ef20d85a34c7e19f0b26d4583ac71e0952bf6a8d3c4",
    "finished_at": "2026-10-15T09:42:07Z"
  },
  "rows": [
    {"model": "gpt-4o-mini", "dataset": "gsm8k-20", "metric": "reward",
     "value": 0.85, "status": "COMPLETED", "direction": "max", "on_frontier": false,
     "reward_version": "5f0c2a91d4b7e310",
     "dataset_revision": "740312add88f781978c0658806c59bc2815b9866"}
  ]
}
```

- `last_run_prices` (beside `meta` and `rows`): per model, what it paid
  per input and per output token in USD in this run, the kinds of call
  covered, and `approx` (true when no fit on its billed calls could be
  trusted, so the two prices are an estimate); a model with no billed call
  is absent.
- One row per model × dataset × metric. `reward` is the mean of the dataset's
  reward over its rows, usually 0 to 1. Its `direction` is the reward's own.
  A `harbor_verifier` metric is on the task's own scale, so it can be above 1.
- A metric's rows also have `unit` (`"turns"`) and `range` (`[0, 100]`, lowest
  then highest) when its `metrics:` entry says them: report the value with
  them. The value is as measured, neither converted nor cut.
- `metrics` is `reward` plus only the aliases listed under a dataset's or
  the evaluation's `metrics:`. Cost, tokens and latency appear only when they
  are listed there; written bare they are better lower (`direction: min`),
  any other metric higher, unless the entry sets `direction:`:

  ```yaml
  evaluations:
    smoke:
      # ...
      metrics:
        - cost
        - output_tokens
  ```

- `frontier_by_ds` is empty and every `on_frontier` is `false` unless a metric is
  marked `objective: true`, which gives the frontier a second axis.
- `reward_version` is a hash of the dataset's reward entry: rows with different
  ones were not scored by the same reward. `verifier_version`, on a dataset of
  Harbor task folders, is the same for the tasks' `tests/`. `dataset_revision`,
  on a `huggingface` dataset, is the commit its rows were read at: cells with
  different ones may not have been asked the same rows, so say so before you
  compare them. A finished cell keeps its own when the dataset changes on the Hub.
- `finished_at` is when the results were written, in UTC; a cell from the cache
  was scored earlier. `config_hash` is the SHA-256 of the `config.yaml` they came
  from: when `sha256sum config.yaml` gives another, that file is a later launch's
  that wrote no results, so do not read it to explain these scores.
- Results from openarena 1.4 or earlier have none of these three, and a cell it
  finished says no `dataset_revision` later either, until it runs again.
- `status` is the cell's outcome, and it is the same on all of the cell's rows:

| status | meaning |
|---|---|
| `COMPLETED` | every row was asked and scored, at least one got an answer. The value can still be 0 |
| `FAILED` | no row got an answer (a key, a model server or an A2A agent unreachable), or an agent's MCP servers gave no tools |
| `INVALID` | any other error: template, reward, ... |
| `null` | no trial: the run never reached the cell |

A failed cell has `value: null`. Read the file with a script, not by eye:

```bash
python3 -c "
import json; r = json.load(open('.open-arena/smoke/result.json'))
for row in r['rows']:
    if row['metric'] == 'reward': print(row['dataset'], row['model'], row['value'], row['status'])"
```

## When a cell failed or scored 0

The full error is in the cell's `trial.json`:

```bash
grep -lE '"status": "(FAILED|INVALID)"' .open-arena/smoke/*/trial_*/trial.json
python3 -c "import json,sys; t=json.load(open(sys.argv[1])); print(t['hyperparameters']['values'], t['status']); print(t['message'])" \
  .open-arena/smoke/gsm8k-5/trial_0/trial.json
```

A provider error on one row does not fail the cell: that row gets no answer
and scores 0, with a warning. When **no** row got an answer, the cell is
`FAILED` with `no row got an answer: all N row(s) failed; the first error: <the
error>`: a missing key or an unreachable server shows there, not as a 0. A
plain rerun runs the failed cells again, so after fixing the cause no
`--no-cache` is needed. A `COMPLETED` cell is reused as it is, its 0s too:
rerun without the cache (`--no-cache`, a fresh run) to redo one where only
some rows failed. A Harbor cell whose reward or `metrics` alone changed is
scored again from its trials on a plain rerun, with no agent run. So is one whose
tasks' `tests/` alone changed, when their `task.toml` has
`[verifier] environment_mode = "separate"`; a trial those tests gave no score
(`unscored`) counts 0 and is tried again by the next plain rerun.

| symptom | likely cause | fix |
|---|---|---|
| one model `FAILED`, `cannot reach Ollama at <address>` | no Ollama answers there (not started, or on another address) | ask the user to start it (`ollama serve`; do not start it yourself) or to set `OLLAMA_API_BASE`; rerun |
| one model `FAILED`, `no row got an answer`, others fine | its `*_API_KEY` unset, or an `ollama/...` model not pulled, or `vllm/...` without `HOSTED_VLLM_API_BASE`, or `sglang/...` with no SGLang server, or an Ollama behind a proxy, which the run does not check first, not running | its key is unset where the run reads its environment (the CLI: the shell or the workspace's `.env`; an app: its settings): say which variable the user must set, never write a key yourself; ask the user to start the server (do not start it yourself); rerun |
| `FAILED`, `could not load the MCP tools of [...]` | an MCP server down, its command not on the PATH, or it exposes no tools | openarena-add-mcp-tools; rerun |
| model not found | a wrong id in `models.yaml` | fix `model:` |
| `INVALID` at the dataset | wrong `path` / `name` / `split`, or a template naming a missing column | look at a real row; fix `config` (openarena-add-dataset) |
| every model at 0, answers look right | the answer's form differs from the reference (`"42"` vs `"42.0"`, `"B"` vs `"B) ..."`), or a judge's server is not running (`All retries failed for ...` warnings) | tighten `output_schema` or the template, or use `answer_accuracy` / a judge |
| a judge reward fails | the judge's `language_model` has no key, or its server (an Ollama, say) is not running: `All retries failed for ...` warnings, each row scores 0 | say which provider key the user must set, or ask the user to start the server |
| the run refuses to start: `not set in the environment: NAME (at ...)` | a `${NAME}` in the config is unset where the run reads its environment (the CLI: the shell or the workspace's `.env`; an app: its settings) | tell the user to set `NAME`; never write its value into a file yourself |
| `none of the N Harbor task(s) got an answer; the first: <error>` (`FAILED`) | the sandbox (no Docker / E2B key, image build failed, `tmux` missing), or the model never answered (wrong id, key unset, provider down) | the error after `the first:`, then `harbor/trials.jsonl`, below |
| a Harbor row answered with a provider's error as its answer (`API Error: 400 ...`) | the agent wrote the error as its answer: a failed call is told apart on Terminus 2 and pi only | the model's id and key, not the model |

However many cells fail, the run goes on to the end and writes
`result.json`. Only an interruption (Ctrl-C, a crash) leaves no new
`result.json`; the previous one stays in place, and the trial state is kept,
so the next run resumes.

To see why a 0 happened row by row, read the rows the run recorded where they
are kept; the CLI records none outside Harbor, so there, from a shell with the
engine installed, run the sweep from Python with
`run_sweep(..., on_sample=..., samples_per_cell=N)` and a fresh `state_dir`.
See "From a number to the rows" in the docs page.

## Harbor runs

Each row's trial appends one line to `harbor/trials.jsonl`:
`trial`, `dir`, `dataset`, `model`, `agent`, `task` (task datasets),
`question`, `status` (`started` as it begins, then `answered` or `failed`;
read each trial's last line; `unscored` is an answered trial that the task's
changed tests have not given a score, `error` saying why when they tried), `cut`
(stopped before its end, its row run again on resume; or, with only a
`reward_usage`, a stopped scoring by changed tests: no agent runs), `answer`, `steps`, `rewards`,
`error`, `seconds`, `input_tokens` (cached ones included), `cached_tokens`,
`output_tokens`, `cost_usd`, `reward_usage` (what a task's own judge or
embedding calls counted: the cell's `reward_cost` and `reward_embedding_cost`,
no part of `cost`), `sandbox` (the sandbox's provider, seconds, CPUs,
memory, rate version and `usd`). `usage_source` says where tokens and cost come
from. `calls`: the agent's recorded model calls, none known to be missing
(`terminus-2` on any model, in the trial's `calls.jsonl`; `opencode` and
`mini-swe-agent` on `openrouter/` or `openai/` models, in its
`agent/model-calls.jsonl`), with
`reasoning_tokens` (part of `output_tokens`), a `models` split and
`cost_source` (`charged` by the provider, `list` price, or `mixed`).
`agent_usage` is then the agent's own count, when it is not the same: Terminus 2
leaves out a reply cut by `max_tokens`, which is paid. `partial`: a paid
call may be missing (a request with no answer, a server's error, a reply with no
usage, or an agent that counted more tokens). Each figure is then the larger of
the two, and the trial and its cell cost at least that much: the run says so under
its table, `result.json` does not. `agent`:
the agent's own count; `cost_usd` is then its figure, else its tokens at the
arena's price (SWE-agent, Hermes and the CLI adapters work it out themselves,
without the cache rate). `cost_usd` `null` is unknown, not 0: a cell with one
such trial has no `cost` and no `avg_cost_per_call`. The same goes for a cell an
agent server answered (`<dataset>.<agent server>`) when the agent did not report
all its tokens, a run was cut or the model has no price.

```bash
jq -c 'select(.status != "started") | {model, task, status, rewards, error}' .open-arena/<evaluation>/harbor/trials.jsonl
```

`dir` is that trial's folder: `agent/` (the session), `verifier/` (the tests'
output) and `trial.log`. It may sit under `ARENA_HARBOR_WORKDIR` or
`~/arena-harbor/` instead of the run folder, and `dir` always gives the real
location. A `failed` line means the sandbox never ran that row, or no model call
went through, and it scores 0. If no row of a cell got an answer, the cell is
`FAILED`. Look at the sandbox, the image, a key or the model's id, not the
model. If a task folder scores 0 for every model, run its solution first,
because its `tests/test.sh` may be wrong (openarena-create-harbor-task).

## Reporting

Report to the user from the files:
- the reward per model and dataset, with its status
- what failed and why, quoting `trial.json` → `message`
- what you changed

To compare models, use a leaderboard (`openarena leaderboards run`; see
openarena-rank-leaderboard). Do not
average the rows yourself.
