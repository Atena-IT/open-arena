# Agent trajectories as standard traces

Status: design approved by Gabriele on 2026-11-30, with the decisions recorded at the end. Nothing is
built yet: the implementation starts after open-arena#172 (Harbor 0.27) is merged. Linear: ABC-48
(trace destinations).

## The problem

A Harbor trial runs a coding agent in a sandbox. What the agent did comes back as an ATIF
trajectory (`agent/trajectory.json`), which the engine already loads with Harbor's own model
(`HarborTrajectory` in `programs/harbor_program.py`) for the trial viewer and the usage ledger.
No trace shows it: in MLflow a trial is the engine's wrapper (the program's `Functional` span and
the `HarborTask` call), and nothing of the agent's steps, model calls, tool calls or cost. LangSmith
and Datadog, fed by the engine's OpenTelemetry layer (`hooks/otel.py`), see the same wrapper.

Goal: after each trial, write its trajectory once as OpenTelemetry GenAI spans under the trial's
span, so MLflow and every OTLP destination show the agent's run with real times, tokens and cost.

## 1. The standard and how each destination reads it

### OpenTelemetry GenAI semantic conventions

- The GenAI conventions left `open-telemetry/semantic-conventions` (v1.45.0, 2026-11-02, whose
  `docs/gen-ai/` pages now only point away) for
  [open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai),
  first release **v0.1.0 (2026-11-21)**. Every page is `Status: Development`: names can still move.
  v0.1.0 renamed `gen_ai.usage.cache_creation.input_tokens` to `gen_ai.usage.cache_write.input_tokens`,
  folded `invoke_workflow` into `invoke_agent`, and made content capture default to none.
- Spans this design uses
  ([client-inference.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md),
  [gen-ai-agent-spans.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md),
  [client-invoke-agent.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-invoke-agent.md),
  [execute-tool.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md)):

  | Operation | Span name | Kind | Key attributes |
  |---|---|---|---|
  | `invoke_agent` | `invoke_agent {gen_ai.agent.name}` | CLIENT for a remote agent | `gen_ai.agent.name/id/version`, `gen_ai.conversation.id` (a real id, never a made-up one), `gen_ai.request.model`, `gen_ai.provider.name`, usage |
  | `chat` | `chat {gen_ai.request.model}` | CLIENT | `gen_ai.provider.name` (required), `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens`, `reasoning.output_tokens` |
  | `execute_tool` | `execute_tool {gen_ai.tool.name}` | INTERNAL | `gen_ai.tool.name` (required), `gen_ai.tool.call.id`, opt-in `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |

- Content is span attributes now, not events: `gen_ai.input.messages`, `gen_ai.output.messages`,
  `gen_ai.system_instructions`, JSON of `{role, parts[]}` with part types `text`, `reasoning`,
  `tool_call`, `tool_call_response`, `blob`, `file`, `uri`, `compaction`. All three are opt-in.
  ATIF's `reasoning_content` is a `reasoning` part of the output message.
- **There is no cost attribute** in the
  [registry](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md).
  Each destination has its own (below).
- The engine's hook already writes these names (`hooks/otel.py`: `chat` spans with usage, both cache
  spellings, `gen_ai.system` beside `gen_ai.provider.name` for LangSmith, `gen_ai.usage.cost.amount`).

### MLflow 3.17 (staging)

- OTLP ingest: `POST /v1/traces` on the tracking server since 3.6.0, OTLP/HTTP only, protobuf or JSON,
  header `x-mlflow-experiment-id` required, SQL store required
  ([docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/),
  [handler at v3.17.0](https://github.com/mlflow/mlflow/blob/v3.17.0/mlflow/server/otel_api.py)).
- GenAI mapping (`mlflow/tracing/otel/translation/genai_semconv.py`, read in the installed 3.17.0):
  `gen_ai.operation.name` gives the span type (`chat` CHAT_MODEL, `invoke_agent`/`create_agent`
  AGENT, `execute_tool` TOOL, `embeddings` EMBEDDING); inputs from `gen_ai.input.messages` or
  `gen_ai.tool.call.arguments`, outputs from `gen_ai.output.messages` or `gen_ai.tool.call.result`;
  model from `gen_ai.response.model` then `gen_ai.request.model`; provider from `gen_ai.provider.name`;
  tokens from `gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens` and the **old**
  `cache_creation.input_tokens` (3.17 does not read v0.1.0's `cache_write`). OpenInference is tried
  first, then the GenAI translator.
- Cost: computed when a span is stored, from model and token usage through litellm's price table
  (`calculate_span_cost`, `mlflow/tracing/utils/__init__.py`; cost tracking since 3.10,
  [docs](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/)), unless the span already
  carries `mlflow.llm.cost`. A model litellm does not price shows 0.

### LangSmith

- `https://api.smith.langchain.com/otel/v1/traces` (EU and self-hosted variants), `x-api-key`, and
  either a project or the agent headers, never both
  ([Trace with OpenTelemetry](https://docs.langchain.com/langsmith/trace-with-opentelemetry)).
- `gen_ai.operation.name` `chat` is an `llm` run; a span with `gen_ai.tool.name` is a `tool` run;
  `invoke_agent` and `execute_tool` are not named on the page, so `langsmith.span.kind` sets the run
  type explicitly. Messages, model and usage (cache read and write, reasoning) are mapped; the provider
  is read from `gen_ai.system`. No cost attribute is documented: LangSmith prices tokens itself (the
  engine already adds `langsmith.metadata.arena_cost_usd`). A span whose parent never arrives is
  dropped, so the trial's parent span must reach LangSmith too (it does: the hook sends it).

### Datadog LLM Observability

- `https://otlp.<site>/v1/traces`, `dd-api-key`, `dd-otlp-source: llmobs`; reads GenAI semconv 1.37+
  and part of OpenInference
  ([OpenTelemetry instrumentation](https://docs.datadoghq.com/llm_observability/instrumentation/otel_instrumentation/)).
- Kinds from `gen_ai.operation.name`: `chat` llm, `execute_tool` tool, `invoke_agent` agent, anything
  else workflow. A span with no GenAI marker at all is not converted. `gen_ai.conversation.id` becomes
  the session. Cost: Datadog estimates from tokens, and keeps a supplied
  `gen_ai.usage.cost.amount` + `gen_ai.usage.cost.currency=USD` (a Datadog convention, not the registry's).
  Tags cap at 256 characters, a request at 15 MiB.

### OpenInference (Arize Phoenix)

- [OpenInference](https://github.com/Arize-ai/openinference) has its own names
  (`openinference.span.kind`, `llm.model_name`, `llm.token_count.*`, `llm.cost.*`, `input.value`,
  `output.value`, `session.id`) and, unlike GenAI semconv, a cost. Phoenix converts incoming
  `gen_ai.*` to OpenInference since arize-phoenix 15.10.0
  ([release note](https://arize.com/docs/phoenix/release-notes/05-2026/05-15-2026-otel-semconv-conversion)),
  messages, tokens and model, not span kind or cost.
- Matters only if Phoenix becomes a destination. Cost of adding it: about ten attributes per span.
  **Proposal: leave it out now**, add it with a Phoenix destination (one entry in `hooks/otel.py`).
  Note that MLflow tries the OpenInference translator first: mixing both on one span would change what
  MLflow shows, one more reason to keep them apart.

### What Harbor and others already do

- **Harbor** ([ATIF docs](https://docs.harborframework.com/agents/atif), RFC
  `rfcs/0001-trajectory-format.md` in [harbor-framework/harbor](https://github.com/harbor-framework/harbor),
  formerly laude-institute/harbor). ATIF is at **v1.8** (audio content parts) since Harbor 0.23.0;
  v1.7 added `trajectory_id`, embedded `subagent_trajectories` and `llm_call_count`. The models are
  `harbor.models.trajectories` (`extra="forbid"` everywhere; `source_call_id` must name a call of the
  same step; `metrics` only on agent steps; `llm_call_count: 0` means no model call and no metrics),
  the validator `harbor.utils.trajectory_validator.TrajectoryValidator().validate(dict | str | Path)`.
  The engine's pin, Harbor 0.24.0, already has the 1.8 models. The docs say nothing of OpenTelemetry.
- **Harbor's own OTel converter exists, undocumented on that page**: `harbor-atif2otel`
  (`packages/harbor-atif2otel/` in the Harbor repo, PR #2000, 2026-07-14; PyPI 0.1.1, 2026-08-22),
  behind `harbor traces export --format otel` (since Harbor 0.20.0) and a job plugin `atif2otel`
  (`docs-mintlify/plugins/existing-plugins.mdx`, "official plugin"). Read in the 0.1.1 wheel: it
  writes OTLP protobuf directly with **OpenInference attributes only** (no `gen_ai.*` on main either),
  ATIF 1.0 to 1.7 in 0.1.1 (1.8 on main, unreleased), ids **derived by sha256 from `session_id`**, a
  trace of its own (not a child of anything), and one uploader, MLflow's `/v1/traces`. Not usable
  as is here: no GenAI names (Datadog, LangSmith read little of it), no parent to hang it under the
  trial, and derived ids repeat for a re-run of the same session, the very failure of
  Atena-IT/synalinks#13. Its structure is a useful reference.
- **Phoenix** ([Importing ATIF trajectories](https://arize.com/docs/phoenix/tracing/how-to-tracing/importing-and-exporting-traces/importing-atif-trajectories),
  `phoenix.client.helpers.atif.upload_atif_trajectories_as_spans`, ATIF 1.0 to 1.7, 1.8 audio not
  supported): one AGENT root per trajectory; a CHAIN `iteration N` per agent step with LLM and TOOL
  children; `turn N` AGENT spans only for multi-turn; `compaction N` and `system event N` spans; copied
  context and plain prompts make no spans; a subagent nests under the TOOL span whose
  `source_call_id` its ref answers (else the step, else the root); a step's CHAIN runs from the
  previous event to its timestamp, LLM and TOOL spans are zero-length unless measured (Harbor's plugin
  adds measured LLM times from `api_request_times_msec`); totals only on the root, so tokens are not
  counted twice; deterministic ids.
- **Opik** ([Harbor integration](https://www.comet.com/docs/opik/integrations/harbor)): `opik harbor run`
  wraps the CLI; one trace per trial, a span per step with tokens and cost from the ATIF metrics,
  verifier rewards as feedback scores. Subagents, compaction and how it hooks in are not documented.

So everyone converts ATIF after (or as) the trial ends; nobody emits GenAI semconv from it yet.

## 2. The mapping, ATIF to spans

The tree follows Phoenix's converter where it was tested (subagents under the tool that called them,
turns, system events, timing), with GenAI names, and without its per-step `CHAIN "iteration N"`
layer: that span has no GenAI operation, so Datadog would not convert it and LangSmith and MLflow
would show an untyped level. Each span carries `arena.atif.step_id` instead, enough to group by step.

```text
HarborTask call (exists: MLflow Monitor span / OtelHook span)
└── invoke_agent terminus-2                 trial: agent, version, model, task, rewards, totals
    ├── chat openrouter/qwen/qwen3.8-27b     step 2: tokens, cost, reasoning, tool calls asked
    ├── execute_tool bash_command            step 2, call c1: arguments, observation
    ├── chat ...                             step 3
    ├── execute_tool delegate                step 3, call c7
    │   └── invoke_agent explorer            subagent trajectory (ATIF 1.7 embedded or by path)
    │       └── chat / execute_tool ...
    └── ...
```

| ATIF | Span | Attributes |
|---|---|---|
| the trajectory (trial) | `invoke_agent {agent.name}`, CLIENT (the agent runs out of process, in the sandbox) | `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name` (= `agent.name`, low cardinality), `gen_ai.agent.version` (= `agent.version`), `gen_ai.agent.id` (= `trajectory_id` when set), `gen_ai.conversation.id` (= `session_id`), `gen_ai.request.model` (= `agent.model_name`), `gen_ai.provider.name`; usage and cost only when no step has metrics (see "Missing metrics"), else the totals as `arena.trial.*` only; arena: `arena.harbor.trial`, `arena.harbor.task`, `arena.harbor.environment`, `arena.reward.<name>` per verifier score, `arena.atif.schema_version` |
| `source: agent` step with `llm_call_count` != 0 | `chat {model_name}` | model and provider from `step.model_name` (else `agent.model_name`); `gen_ai.usage.input_tokens` = `prompt_tokens`, `output_tokens` = `completion_tokens`, `cache_read.input_tokens` = `cached_tokens`; cost from `cost_usd`; content: output message = `message` + a `reasoning` part (`reasoning_content`) + a `tool_call` part per call; input = what is new since the previous agent step (the user and system steps between, and the previous step's observations), never the whole history again; `arena.atif.llm_call_count` when > 1 (one span stands for several calls) |
| `source: agent` step with `llm_call_count == 0` | no `chat` span | its tool calls only (ATIF 1.7: deterministic dispatch) |
| `tool_calls[i]` | `execute_tool {function_name}` | `gen_ai.tool.name`, `gen_ai.tool.call.id` (= `tool_call_id`), `gen_ai.tool.type=function`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` = the observation result whose `source_call_id` is that id |
| observation result with `subagent_trajectory_ref` | child `invoke_agent {subagent.agent.name}` under that `execute_tool`, recursively | resolved from `subagent_trajectories` by `trajectory_id` (ATIF 1.7), else from `trajectory_path` in the trial folder; same mapping inside |
| several `source: user` steps (multi-turn) | an `invoke_agent` per turn under the trial | only when there is more than one user turn (a Harbor task has one) |
| `source: system` step | `gen_ai.system_instructions` of the next `chat` | |
| `is_copied_context: true` steps (ATIF 1.5) | none | context replayed from an earlier trajectory, not work done here |
| ATIF 1.8 audio / image content parts | the part's kind only | as `_parts` / `_without_media` do today: no inline media |

Times. ATIF stamps a step once, when it was recorded, and agents differ on when that is (Terminus 2
records a step after its commands ran). So, as Phoenix does: a `chat` span runs from the previous
step's timestamp to its own; an `execute_tool` span is zero-length at its step's timestamp (ATIF has
no tool duration); the trial span runs from Harbor's `agent_execution.started_at` to `finished_at`.
Spans get `arena.atif.timing=approximate`. A step with no timestamp takes the previous one's. Where
an agent records measured request times (Harbor's plugin reads `api_request_times_msec`; which agents
write it and where is to check), the `chat` span takes them instead.

Missing metrics, and no cost counted twice. Nothing is made up: a step with no `metrics` gets no
usage attributes and no cost. MLflow sums the cost of every span of a trace and Datadog sums its llm
spans, so a cost may sit on one level only:

- **Steps have metrics**: usage and cost on the `chat` spans only. The trial's totals (Harbor's
  `agent_result.n_input_tokens`, `n_output_tokens`, `cost_usd`, and `final_metrics`) go on the trial
  span as informational `arena.trial.input_tokens`, `arena.trial.output_tokens`,
  `arena.trial.cost_usd`, never as `gen_ai.usage.*`, `mlflow.llm.cost` or `gen_ai.usage.cost.amount`.
- **No step has metrics** (Hermes today; the hermes-usage session is on it): the trial span carries
  Harbor's totals as usage and cost, the attributes each destination sums.

Either way the sum of a trace's costs equals the trial's cost; a test checks both cases. Cost per
destination, all from the same ATIF `cost_usd` (or Harbor's total in the second case), only when
present:

| Destination | Attribute | Without it |
|---|---|---|
| MLflow | `mlflow.llm.cost` (input, output, total) | MLflow prices model and tokens with litellm; a model it does not price shows 0 |
| Datadog | `gen_ai.usage.cost.amount`, `gen_ai.usage.cost.currency=USD` | Datadog's own estimate |
| LangSmith | `langsmith.metadata.arena_cost_usd` | LangSmith's own price |

Content size and secrets.
- `ARENA_TRACE_CONTENT=0` (already the switch for the engine's spans) drops messages, reasoning, tool
  arguments and results; names, ids, tokens, cost, times and rewards stay.
- Every content attribute is cut to a budget (proposed 16 KiB, with a `...[cut N bytes]` tail): a
  `cat` of a large file is otherwise megabytes per span, against Datadog's 15 MiB per request and
  MLflow's database. The trial folder keeps the whole trajectory.
- Secrets (mandatory, with no switch to turn it off): a trajectory holds whatever the agent printed,
  `env` included. Before export, every value
  the run handed the sandbox as a secret (the provider key, `agent_env`, the environment's secret
  variables) is replaced by `***` wherever it appears, an exact-string replacement on the strings
  being exported, not a pattern over whole lines (lesson of atena-arena #446, where a redaction
  rewrote a trial path). Today nothing redacts trajectories; the trial viewer shows them as written.

## 3. Where it runs

Once per trial, in the engine, right after `prediction()` has loaded the trajectory with Harbor's
`Trajectory` model (the validation Harbor documents; `harbor.utils.trajectory_validator` adds the
image path checks, run on the trial folder). One converter, two writers:

```text
HarborTask.call
  run_trial -> prediction() -> HarborTrajectory        (exists)
  trajectory_spans(trajectory, result) -> [SpanSpec]   new, pure: names, kinds, times, attributes, parent index
     ├── OTel writer: the active `use_tracing` tracer, parent = the HarborTask span the OtelHook opened,
     │     explicit start and end times -> LangSmith, Datadog, any future OTLP destination
     └── MLflow writer: mlflow.start_span_no_context(parent_span=<Monitor's HarborTask span>,
           start_time_ns=...), span.end(end_time_ns=...), span types AGENT / CHAT_MODEL / TOOL,
           mlflow.chat.tokenUsage, mlflow.llm.model, mlflow.llm.cost
```

- **Into MLflow through its client, not through `/v1/traces`.** The trial's MLflow trace is still open
  in the process when the trial ends; MLflow exports it when the program's root span ends. Spans
  posted over OTLP with that trace id would reach the server first, create the trace there, and the
  client's own export would then hit `409 Conflict`, the failure seen on staging (and a second header,
  the run's experiment id, per run). Written through the client they join the live trace, land in the
  run's experiment, and are exported with it. MLflow as an OTLP destination stays possible later
  (spec 2026-11-02, option D) if the Monitor is ever retired.
- **Attaching to the wrapper.** Both parents exist only during the `HarborTask` call, and both are
  found by the call's own id, which synalinks keeps in a context variable for the running call
  (`_CURRENT_CALL_ID`): the Monitor's span in `_GLOBAL_SPANS_REGISTRY`, the OtelHook's in
  `hooks.otel._SPANS`. So the writers run inside `HarborTask.call` itself, after the trial (and after
  its scoring), where the trial's result, folder and secrets are at hand; no extra hook, so no hook
  order to get right. (Built that way, 2026-11-30: a hook's `on_call_end` would have run after the
  Monitor had already ended and dropped its span.) A test runs a row through a real call with both
  tracers on and checks the parents in both trees.
- **One trace per row stays one trace.** The spans take the trial span's trace id and fresh span ids
  from the provider's generator (after Atena-IT/synalinks#13 truly random). No id derived from the
  trajectory (Harbor's converter hashes `session_id`, so a re-run of the same trial would reuse every
  id: the bug fixed in part A).
- **Failed trials**: when `prediction()` raises but a trajectory file exists, the spans are still
  written, the trial span with an error status; a trial with no trajectory gets nothing new.
- **Harbor 0.27 bump.** Harbor 0.24 (the engine's pin) already ships the ATIF 1.0 to 1.8 models, so
  the converter does not depend on the bump. The bump session touches `pyproject.toml` and the Harbor
  modules; this work adds one module (`openarena/tracing/atif.py` or beside `hooks/otel.py`) and
  one call site, in `hooks/otel.py` and `programs/harbor_program.py`. Proposal: build it after
  harbor-bump is merged, to share no open file with it.

## 4. Harbor's dataset export (optional)

`harbor traces export` (default `--format hf`, `harbor/cli/traces.py`, `harbor/utils/traces_utils.py`)
turns a folder of trials into a Hugging Face `datasets` dataset of conversation rows (`--episodes
all|last`, `--sharegpt`, `--filter success|failure`, `--subagents`, `--instruction-metadata`,
`--verifier-metadata`, `--push --repo org/name` with an HF token). That is training data (SFT, RL on
successful runs), not observability.

Worth it later as a separate, small feature: "export a run's trajectories as a dataset", a button on
the run page that calls Harbor's `traces_utils` on the run's trials folder and offers the dataset as
a download, or pushes it with the organisation's HF token. Harbor does the work; the arena adds the
folder, the filter (passed or failed rows), and the same secret redaction as section 2. Not part of
this design; one Linear point under the Harbor topic.

## Decisions (Gabriele, 2026-11-30)

1. Flat tree as above, no `iteration N` span; `arena.atif.step_id` on every span.
2. No OpenInference attributes now; they come with a Phoenix destination.
3. 16 KiB per content attribute. Secret masking by exact value is mandatory and cannot be turned off.
   `ARENA_TRACE_CONTENT` stays as it is today.
4. The converter stays in the engine. A contribution to Harbor's `harbor-atif2otel` is for later, his call.
5. No cost counted twice: trial totals as usage and cost only when no step has metrics, else as
   `arena.trial.*` (see "Missing metrics").

## Implementation (after open-arena#172)

One engine PR from a fresh `main`: the pure converter and the two writers (`hooks/atif.py`), called from `HarborTask.call`.
Tests: span trees and their parents in both writers; trace cost equal to the trial's cost with and
without step metrics; secrets masked; content cut at the budget; a failed trial that left a
trajectory still traced, with an error status.
