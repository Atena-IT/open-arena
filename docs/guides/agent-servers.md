# Agent servers

Some agents are built by somebody else, run behind a
[LangSmith Agent Server API](https://docs.langchain.com/langsmith/server-api-ref),
and let each run choose its model. openarena can compare **models inside such
an agent**, without changing it: it asks the agent every row once per model,
naming the model in the run's context, and scores what comes back.

The dataset holds the questions, the expected answers and the reward, written
once. The evaluation says who answers: which models, through which agents.

```mermaid
flowchart LR
  R[row] -->|input_template| Q[the agent's input]
  M[model name] -->|run context| A[agent server]
  Q --> A
  A -->|answer and steps| S[reward]
  S --> C["cell: model x dataset.agent"]
```

## Agent server, A2A agent or MCP tools?

| | agent server | [A2A agent](a2a-agents.md) | [model + MCP tools](mcp-tools.md) |
|---|---|---|---|
| what is compared | models, inside an agent as it is | agents | models, inside a loop openarena runs |
| the evaluation lists | `agent_servers` and `models` keys | `a2a_agents` keys | `models` keys |
| what openarena sees | the answer and the steps | the answer | the answer and the steps |
| cost and tokens | measured per cell | not measured | measured per cell |
| the provider's API key | on the agent's side | on the agent's side | on yours |

## What the agent has to do

openarena sends the model's name in the run's `context`, in a field named
`model` (or the entry's `model_field`). The graph has to declare that field in
its context schema and call whatever model it names. An agent with its model
written in the code cannot be compared this way: openarena fails such a cell
before the first row when the schema shows it, and fails every row that only
another model answered ([The model that answered](#the-model-that-answered)).

## Registering an agent server

```yaml
agent_servers:
  helpdesk:
    url: http://localhost:2024           # required: the Agent Server's base URL
    assistant_id: agent                  # required: an assistant id, or the graph's name
    headers:                             # sent on every request
      x-api-key: ${HELPDESK_API_KEY}     # read from the environment or .env
    models:                              # the agent's name for a model, where it differs
      gpt-4o-mini: openai:gpt-4o-mini
    timeout_sec: 120                     # one row (default 300)
    description: The helpdesk assistant.
```

| field | required | default | what it does |
|---|---|---|---|
| `url` | yes | | the server's base URL; must start with `http://` or `https://` |
| `assistant_id` | yes | | the assistant every row is run on: its id, or the name of its graph |
| `headers` | no | `{}` | HTTP headers sent on every request; their values are masked in errors |
| `model_field` | no | `model` | the field of the run's context that takes the model |
| `models` | no | `{}` | per `models.yaml` key, the name the agent knows it by; a key left out is sent as the entry's `model` |
| `timeout_sec` | no | `300` | how long one row may take, in seconds; above 0, and `14400` (4 hours) at most |
| `description` | no | | for you and `openarena agent-servers list` |
| `tags` | no | `[]` | labels for browsing |

### A server on your computer

To serve an agent you have the code of, in the folder of its `langgraph.json`:

```bash
pip install -U "langgraph-cli[inmem]"
langgraph dev --no-browser             # until you stop it, on http://localhost:2024
```

That address is the `url`, and a name under `graphs` in `langgraph.json` the
`assistant_id`. The models' provider keys go in that server's environment.

## The evaluation

List the agent servers beside the models:

```yaml
evaluations:
  helpdesk-models:
    datasets: [support-questions]
    agent_servers: [helpdesk]
    language_models: [gpt-4o-mini, claude-haiku]
```

Every dataset, agent server and model makes one cell. In the tables a dataset
answered by an agent server is named `<dataset>.<agent server>`, here
`support-questions.helpdesk`, so the same questions through two agents are two
columns. That name must be free: openarena refuses a dataset that already has
it, and a name longer than 128 characters.

Without `agent_servers`, the same datasets go to the models alone. Running
both tells you what the agent adds to each model.

Two models that would reach an agent under one name are refused, since their
cells could not differ. A model's `params` are not sent, and openarena says so:
the agent calls the model its own way. The models' provider keys stay with the
agent: openarena needs none unless a reward's judge does.

## Which datasets

A dataset with no kind block, or with `generator:`. Any other kind beside
`agent_servers` is refused: write a second evaluation for it. Of the
`generator:` keys:

| key | beside `agent_servers` |
|---|---|
| `instructions` | sent before the row: in the same message, or as a system message before chat messages that have no system prompt of their own |
| `schema`, `return_inputs` | shape what is scored, as for a model |
| `prompt_template`, `prompt_variables`, `examples` | refused: the agent would not be asked what the model alone is asked |
| any other | not sent, and openarena says which |

An output field cannot be named `messages`: that is where the agent's steps go.

## What a row does

Before the first row of a cell, openarena reads the assistant's schemas. The
cell fails when the context schema has no `model_field`, or lists the models it
takes and the one asked for is not among them, and when the server does not
answer within 60 seconds (`timeout_sec`, if that is less). A server that gives no
context schema is warned about and tried.

Each row is then one stateless run (`POST /runs/stream`). A row of chat
messages (a dataset with no `input_schema`) is sent as those messages, as a
model alone gets them: images and audio stay parts of the message (a URL is
downloaded and inlined first), and `instructions` are left out when a row has a
`system` or `developer` message of its own. Any other row is sent as JSON text in
one user message, after `instructions` when there are any.

The answer is the run's `structured_response`, else the text of its last AI
message after the last human one, so that a turn of the row's own history is not
taken for it. With an `output_schema` it is read as JSON, fenced or not.

The agent never sees your `output_schema`. Say the format in the `generator:`
block's `instructions`, which are sent before every row:

```yaml
generator:
  instructions: 'Reply with a JSON object with one string field, answer, and nothing else: {"answer": "..."}'
```

A reply that does not follow the schema is scored as it is. A warning names each
field that is missing or holds another kind of value, once per cell. A number,
`true` or `false` where the schema asks for text needs no quotes: it matches the
same number in your expected answer, so `{"answer": 391}` is right for `"391"`.
`7` is wrong for a code such as `"007"`. Where a list leaves it in doubt which text
a number stands for, it stays a number, with a warning; one that matches no text is
wrong, with none.

A row the agent does not answer (an HTTP error, a run error, an interrupt, a
stream that ends early, no answer, the timeout, a reply that is too large), or
that another model answered, is warned about, predicts nothing and scores 0. A
cell where no row got an answer is `FAILED`, and the next run tries it again.

### How large a reply can be

openarena stops reading a reply that goes past these sizes, and the row fails
saying which:

| what | at most |
|---|---|
| one event of the stream: the run's whole state, the images in its messages included | 64 MB |
| a run's whole stream, which sends the state again after each step | 10 GB |
| the model calls of a run | 10,000 |
| an error, or the assistant's schemas | 10 MB |

Replies are asked for uncompressed, and a compressed one is refused: its size is
not known before it is unpacked.

### The model that answered

A row fails when the replies name models and none is the one asked for: its
score would be another model's. The message names both. A reply names the model
asked for when it gives:

- the name sent, or that name without its provider (`openai:`, `openai/`) or its
  tag (`:nitro`);
- either of these with a version (`-2024-11-20`, `-001`) where the other has none,
  or `-latest`, `:latest` or `-0`. Two versions are two models: `gpt-4o` can be
  answered by `gpt-4o-2024-11-20`, but `gpt-4o-2024-11-20` cannot by
  `gpt-4o-2024-05-13`;
- for a model under the entry's `models:`, the `model` of its `models.yaml` entry
  too, read the same way.

So when a gateway calls the model by a name of its own, make `model` the name the
replies give, and map the gateway's name under `models:`:

```yaml
models:
  gpt-4o-mini: {model: openai/gpt-4o-mini}   # what the replies say
agent_servers:
  helpdesk:
    url: http://localhost:2024
    assistant_id: agent
    models:
      gpt-4o-mini: our-fast-model            # what the agent is asked for
```

A reply that names no model is accepted. An agent that calls a helper model of
its own, beside the one asked for or beside a reply that does not say its model,
is only warned about.

## What gets recorded and scored

- **The answer and the steps.** The run's messages are kept beside the answer,
  in `messages`, as for an [`agent:` dataset](mcp-tools.md#what-gets-recorded-and-scored);
  a file among them is kept as its kind and size. The dataset's `reward` does
  not read the steps: a judge does when its `config` names a mask of its own
  (`out_mask: [output_thinking]`, see [Rewards](rewards.md)). A tool-use judge
  listed under `metrics:` reads them.
- **The model that answered.** The names the agent's replies gave are kept in
  each row of the results as `answered_by`.
- **Tokens and cost.** `metrics: [cost, total_tokens]` count every model call of
  a run once, priced at the price of the model under test, also the calls an
  agent makes to a model of its own.
- **Unknown cost.** A cell has no `cost` and no `avg_cost_per_call`, never 0 or a
  part, once one of its rows cost something openarena cannot tell: the model has
  no known price, the agent did not report the tokens of every model call, or the
  run was cut (the timeout, a dropped connection, a reply too large). openarena
  says which, once. The tokens are those that were reported. A local model costs
  0, and so does a row the server refused with an HTTP error, but for 408, 502, 504
  and 524, which a proxy may answer with once the run has begun. A model with no
  `cost` is left out of a [Pareto frontier](results.md#the-pareto-frontier) with a
  cost axis; in a ranking it cannot break a cost budget, and `cost` carries no
  weight while one cell lacks it.
- **Latency.** `avg_latency` is a run's time over its model calls, the tools'
  time included.

Every row of `result.json` for such a dataset also has `source_dataset` and
`agent_server`, and `meta.agent_servers` lists them by name, so nothing has to
read them out of `<dataset>.<agent server>`. Events, samples and MLflow run
tags carry the same two fields.

## Reruns and the cache

Cells are cached as any other ([Running evaluations](evaluations.md)). A
changed `agent_servers` entry runs its own cells again, and a changed dataset
runs every agent server's cells of it. A change **inside** the agent is not
something openarena can see: run with `--no-cache` after one.

A cell keeps the figures it finished with. One finished on openarena 1.4.0 or
earlier may show a `cost` of 0, or of a part, where the cost was not known, and a
score that another model earned: run with `--no-cache` before you compare its cost.
One finished on 1.5.0 or earlier may score 0 for a right number without quotes
where the schema asks for text: `--no-cache` scores it again.

## Leaderboards

A board names what was scored, so it names the agent server's columns:

```yaml
leaderboards:
  helpdesk:
    title: Models inside the helpdesk agent
    datasets: [support-questions.helpdesk]
```

A board that picks datasets by `dataset_tags` sees the datasets of
`datasets.yaml` only, so it reads the cells of the models run alone.

## Not yet

- The platform does not run these. `openarena push` leaves such an evaluation
  in the folder, says why, and sends the rest. `agent_servers.yaml` is neither
  pushed nor pulled, and `pull --force` replaces `evaluations.yaml` without the
  evaluation, as for any entry the platform does not hold.
- One question and one answer per row: no conversation of several turns, and no
  reply to an interrupt.
- The row is sent as `messages`: its own chat messages, or one user message. An
  agent that wants an input of its own shape is not supported.
