<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Atena-IT/open-arena/main/img/banner-dark.svg">
  <img width="100%" alt="Open Arena by Atena Reply: choose your model on evidence, not on guesswork." src="https://raw.githubusercontent.com/Atena-IT/open-arena/main/img/banner-light.svg">
</picture>
</div>

<div align="center">

<b>Open Arena runs every model on every dataset you name, scores each answer, and ranks the models on leaderboards.</b>

<p align="center">
  <a href="https://atena-it.github.io/open-arena/"><strong>Documentation</strong></a> ·
  <a href="https://atena-it.github.io/open-arena/introduction/"><strong>Introduction</strong></a> ·
  <a href="https://atena-it.github.io/open-arena/cli/"><strong>CLI reference</strong></a> ·
  <a href="https://atena-it.github.io/open-arena/coding-agents/"><strong>With a coding agent</strong></a>
</p>

[![Tests](https://github.com/Atena-IT/open-arena/actions/workflows/tests.yml/badge.svg)](https://github.com/Atena-IT/open-arena/actions/workflows/tests.yml)
[![Docs](https://github.com/Atena-IT/open-arena/actions/workflows/docs.yml/badge.svg)](https://atena-it.github.io/open-arena/)
[![PyPI](https://img.shields.io/pypi/v/open-arena.svg)](https://pypi.org/project/open-arena/)
![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20to%203.14-blue.svg)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://github.com/Atena-IT/open-arena/blob/main/LICENSE)

</div>

## What is Open Arena?

Open Arena compares language models, and agents, on datasets. You describe the
candidates and the job in YAML files. The `openarena` command runs every
candidate on every dataset, scores each answer, and ranks the candidates. It
runs on your own machine: files in, files out.

**Key features**

- **Models**: any model litellm routes to (OpenAI, Anthropic, Gemini, Mistral, Ollama, vLLM, ...).
- **Datasets**: Hugging Face, local files, MLflow, Langfuse, LangSmith, Opik, Phoenix, Braintrust, Datadog, Unity Catalog.
- **Rewards and judges**: exact match, judge models, rubrics, multi-judge panels, agent judges, tool-call accuracy, retrieval recall.
- **Agents**: models calling MCP tools, and remote agents reached over A2A.
- **Harbor tasks**: coding agents working [Harbor](https://harborframework.com) tasks in a sandbox, checked by each task's own tests.
- **Leaderboards**: ranked by reward, cost, tokens and latency, with budgets and the Pareto frontier.
- **Platform commands**: sign in to an Open Arena platform, pull and push registries, run a saved evaluation there.

## Requirements

- Python 3.12 to 3.14.
- macOS or Linux. On Windows, use WSL2. `check` and the commands that talk to a platform you signed in to also run
  natively in PowerShell ([On Windows](https://atena-it.github.io/open-arena/cli/#on-windows)).

## Installation

The package is `open-arena`. The command and the import are `openarena`.

**pip**, in a virtual environment. It needs Python 3.12 to 3.14: an older `python3` (macOS ships 3.9) finds no
release, and uv fetches a Python by itself. On Debian and Ubuntu, install `python3-venv` first.

```shell
python3 --version                    # 3.12 to 3.14
python3 -m venv .venv && source .venv/bin/activate
pip install open-arena
```

**uv**, as a tool: the command on your `PATH`, in its own environment.

```shell
uv tool install open-arena
```

**uv**, in a uv project (run it with `uv run openarena`):

```shell
uv add open-arena
```

**pipx**, as a tool in its own environment:

```shell
pipx install open-arena
pipx install --python python3.12 open-arena   # if pipx's own Python is outside 3.12 to 3.14
```

**Optional providers**: one extra per dataset provider (`langfuse`, `langsmith`, `opik`, `phoenix`, `braintrust`,
`unity-catalog`), or `all`.

```shell
pip install "open-arena[langfuse]"
pip install "open-arena[all]"
uv tool install "open-arena[langfuse]"   # for a uv tool
```

The same extras work with `uv add` and `pipx install`. Install them where the `openarena` command runs.

**From source**: to change Open Arena, see [CONTRIBUTING.md](https://github.com/Atena-IT/open-arena/blob/main/CONTRIBUTING.md).

```shell
git clone https://github.com/Atena-IT/open-arena && cd open-arena
uv sync
uv run openarena --help
```

## Quick start

```shell
openarena init my-arena && cd my-arena
cp .env.template .env                # the keys your models need
openarena check configs              # every registry: problems, lines, fixes
openarena evaluations run smoke      # 5 GSM8K questions, results in .open-arena/smoke/
openarena leaderboards run overall   # rank every finished run
```

`smoke` runs a small model on a local [Ollama](https://ollama.com): run `ollama pull qwen2.5:3b` first (1.9 GB). To use a hosted model instead, put `OPENAI_API_KEY` in `.env` and set
`language_models: [gpt-4o-mini]` for `smoke` in `configs/evaluations.yaml`.

## Documentation

| | |
| --- | --- |
| [Quickstart](https://atena-it.github.io/open-arena/) | install for each system, then a first ranking |
| [Introduction](https://atena-it.github.io/open-arena/introduction/) | the pieces, and which setup fits which goal |
| Guides | [models](https://atena-it.github.io/open-arena/guides/models/) · [datasets](https://atena-it.github.io/open-arena/guides/datasets/) · [rewards](https://atena-it.github.io/open-arena/guides/rewards/) · [evaluations](https://atena-it.github.io/open-arena/guides/evaluations/) · [leaderboards](https://atena-it.github.io/open-arena/guides/leaderboards/) · [MCP tools](https://atena-it.github.io/open-arena/guides/mcp-tools/) · [A2A agents](https://atena-it.github.io/open-arena/guides/a2a-agents/) · [agent servers](https://atena-it.github.io/open-arena/guides/agent-servers/) · [Harbor tasks](https://atena-it.github.io/open-arena/guides/harbor-tasks/) |
| [CLI reference](https://atena-it.github.io/open-arena/cli/) | every command and option |
| [The workspace](https://atena-it.github.io/open-arena/workspace/) | the folder `openarena init` writes |
| [With a coding agent](https://atena-it.github.io/open-arena/coding-agents/) | the `AGENTS.md` and Agent Skills in a workspace |
| [Platform tutorial](https://atena-it.github.io/open-arena/platform-tutorial/) | sign in, pull, push, run remotely |
| [Python API](https://atena-it.github.io/open-arena/api/) | the library behind the command |
| [Changelog](https://github.com/Atena-IT/open-arena/blob/main/CHANGELOG.md) | what changed in each version |

## Telemetry

openarena sends one anonymous event each time an evaluation run starts, so we can see which providers, datasets and
rewards people use, and what to work on next. Downloads alone do not say that.

**Turn it off** with either of these, set in the environment the run starts in:

```shell
export ARENA_TELEMETRY=0     # unset or empty is on; any value but 1, true, yes, on or print is off
export DO_NOT_TRACK=1        # the cross-tool convention, honoured too
```

Nothing is sent from a CI runner (`CI`, `TF_BUILD`, `JENKINS_URL`, `CODEBUILD_BUILD_ID` or `TEAMCITY_VERSION` set)
unless `ARENA_TELEMETRY=1`. A run that sends prints one line on stderr saying so, once per process.

**See exactly what would be sent** with `ARENA_TELEMETRY=print`: the request body is printed on stderr and nothing
leaves your machine.

The event, `evaluation_run`, holds these properties and nothing else:

| property | example | why |
| --- | --- | --- |
| `source` | `sdk` | tells these events from the Open Arena platform's, which share the project |
| `$lib`, `$lib_version` | `openarena`, `1.5.0` | which releases are in use |
| `$process_person_profile`, `$geoip_disable` | `false`, `true` | tell PostHog to keep no profile and to look up no location from the request's address |
| `python_version` | `3.12` | which Pythons to keep supporting |
| `os`, `arch` | `linux`, `x86_64` | which platforms to test on |
| `models_count`, `datasets_count` | `3`, `2` | how big a sweep is (an A2A run counts its agents, and names none) |
| `model_providers` | `["anthropic", "ollama"]` | which providers litellm routes to; `other` for one it does not list |
| `models` | `["openai/gpt-4o-mini", "other"]` | only models in litellm's public price table; a fine-tune, a deployment or a local model is `other` |
| `dataset_kinds` | `["agent", "model"]` | what answers the rows: a model, an MCP agent, an A2A agent, Harbor, ... |
| `dataset_providers` | `["huggingface", "local"]` | where the rows come from |
| `reward_types` | `["exact_match", "lm_as_judge"]` | how answers are scored |

It never holds a prompt, a row, an answer, a score, a key, an endpoint, a path, a host or user name, or a name you
chose (a model's, a dataset's, an evaluation's, an agent's). The event's `distinct_id` is a random id made for each
process and forgotten when it ends: nothing is written on your machine. Runs started from the same process (a
notebook, a service calling `run_sweep` more than once) share it; runs from separate processes, a forked one
included, cannot be tied together. It goes to PostHog's EU Cloud (`eu.i.posthog.com`), which sees your IP address as
any server you reach does; the event asks it to look up no location from it. It is sent in the background, with a
2-second timeout: it never fails, slows or stops a run, and nothing is sent when openarena is imported.

## Contributing

Report a bug or ask for a feature with the [issue forms](https://github.com/Atena-IT/open-arena/issues/new/choose).
To send a change, read [CONTRIBUTING.md](https://github.com/Atena-IT/open-arena/blob/main/CONTRIBUTING.md).
Report a vulnerability privately, as [SECURITY.md](https://github.com/Atena-IT/open-arena/blob/main/SECURITY.md) says.

## License

[Apache 2.0](https://github.com/Atena-IT/open-arena/blob/main/LICENSE).
