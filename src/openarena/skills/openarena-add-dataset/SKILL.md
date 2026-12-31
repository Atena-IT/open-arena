---
name: openarena-add-dataset
description: Use when a benchmark has to become an openarena dataset (datasets.yaml) — from Hugging Face, a local JSONL/CSV/Parquet file, a folder of files, or an LLM-observability platform — writing its provider config, the Jinja2 input and output templates over the rows, the structured output schemas, the block that says what answers each row (a model, MCP tools, A2A agents, embeddings, tool calls, a Harbor agent), and its reward.
---

# openarena-add-dataset

A dataset entry says where rows come from (`type` + `config`), how each row
becomes a question and an expected answer (two Jinja2 templates in `config`),
what answers it (at most one kind block), and which reward scores it.
Full reference: [Datasets](https://atena-it.github.io/open-arena/guides/datasets/).

## The entry, field by field

```yaml
datasets:
  gsm8k-20:
    type: huggingface                  # the provider, below
    description: GSM8K test split, 20 rows.
    tags: [math]
    config:                            # the provider's settings + templates + schemas
      path: openai/gsm8k
      name: main
      split: test
      limit: 20                        # the FIRST 20 rows; leave out for all
      batch_size: 4                    # rows in flight at once (default 1)
      input_template: '{"question": {{ question | tojson }}}'
      output_template: '{"answer": {{ answer.split(''####'')[-1] | replace('','', '''') | trim | tojson }}}'
      input_schema:
        type: object
        properties:
          question: {type: string, description: The question to answer}
        required: [question]
      output_schema:
        type: object
        properties:
          answer: {type: string, description: "The final number only, no units or commas"}
        required: [answer]
    generator:                         # the kind block: a model answers, in one call
      chain_of_thought: true
      instructions: Solve the problem. Reply with the final number only.
    reward: exact-match                # a rewards.yaml key; required to run
```

`type`, `config`, the kind block, `reward`, `metrics`, `description` and
`tags` are the entry's fields. `reward`, `metrics` and the kind block never go
inside `config` (check refuses it).

Settings every provider takes, in `config`:

- `input_template` (required, except `harbor_tasks`), `output_template`,
  `input_schema`, `output_schema`: below.
- `tools_template` (a `tools:` dataset only): the row's own tool
  declarations, under "What answers each row".
- `limit`: read at most this many rows, the **first** ones in the source's
  order. Nothing samples or shuffles; for a representative subset, make one
  (a `local` file of picked rows, a Phoenix split, an Opik `filter_string`).
- `batch_size` (default `1`): rows in flight at once. An evaluation's
  `batch_size` and `openarena evaluations run --batch-size` override it.
- `repeat` (default `1`): each row is sent this many times, each copy scored
  as a row. For measuring how much a sampled model varies; keep `1` for a
  benchmark score.

## The templates: rows → JSON

Both templates are Jinja2 over one row's columns, and each must render to
**JSON** (an object). Always pipe values through `tojson`, which quotes and
escapes them; never write `"{{ question }}"`.

- `input_template`: what the program receives. `{"question": ...}` for a
  question-answering dataset.
- `output_template`: the reference the reward compares with. Optional when a
  judge scores without one (the dataset is then inputs-only); required for
  `exact_match` and the other deterministic rewards except `harbor_verifier`.
- `tools_template` (a `tools:` dataset): the row's tools, a JSON **list** of
  `{"type": "function", "function": {...}}`, not an object. Only for rows
  that bring their own tools.
- Columns: `{{ question }}`, a field `{{ input.question }}`, an item
  `{{ answers.text[0] }}`, and the whole row as `row` for a name that is not
  an identifier (`{{ row["gold-label"] }}`, `{{ row["Question Text"] }}`).
  Filters: `| tojson`, `| trim`, `| lower`, `| string`, `| replace('a', 'b')`,
  `| join(', ')`, `| fromjson` for a column holding JSON as text,
  `| fromliteral` for a list written as Python writes it (`"['$6', '$7']"`),
  Python string methods (`answer.split('####')[-1]`).
- **Images and audio.** `{{ image | as_image | tojson }}` and
  `{{ audio | as_audio | tojson }}` make a column a part of the message: a
  Hugging Face image or audio column, a URL, or a path inside a `folder`
  dataset (a path that leaves its folder is refused). A local file is read into
  the message when its row is rendered, and over 20 MB is refused (a URL is downloaded by the engine when
  the request is made, up to 50 MiB and for up to 60 seconds);
  a row's own `image_url` or `input_audio` part with a local path or `file:`
  URL is refused, so always go through the filters. A missing, outside or
  oversized file fails the cell before any model call, naming the row and the
  file, and `openarena check` says the same; a batch's files
  are in memory together (a `folder` batch is 1 unless `batch_size` is set),
  so keep it low for large files.
  Samples and traces show an inlined file as its kind and size, not its bytes.
  The input is then `{"messages": [{"role": "user", "content":
  [{"type": "text", "text": ...}, <the parts>]}]}`, with no `input_schema`.
- **Bounded.** A row may use 1 GB of memory and 30 seconds of computing to
  render, and come to 200 MB (a batch's rows to 512 MB together); past a limit
  the cell fails, naming the template and the limit. On native Windows the
  limits do not apply: use WSL.
- **Strict.** A variable the row lacks is an error, not an empty string. For
  an optional column write `{{ hint | default("") | tojson }}`.
- **No metadata template.** What the model should see goes in the input;
  rows you only want to select, select at the source.
- **Quoting.** Write the template as a single-quoted YAML string; a single
  quote inside it is doubled: `split(''####'')` in YAML is `split('####')` in
  Jinja. Double quotes need no escaping inside single quotes.

Lettered multiple choice, the answer an index:

```yaml
datasets:
  mmlu-math:
    type: huggingface
    config:
      path: cais/mmlu
      name: high_school_mathematics
      split: test
      limit: 50
      input_template: '{"question": {{ (question ~ "\n" ~ (choices | map("string") | list | join("\n"))) | tojson }}}'
      output_template: '{"answer": {{ "ABCD"[answer] | tojson }}}'
      input_schema: {type: object, properties: {question: {type: string, description: The question to answer}}, required: [question]}
      output_schema:
        type: object
        properties:
          answer: {type: string, enum: [A, B, C, D], description: The letter of the correct choice}
        required: [answer]
    generator:
      instructions: Answer with the letter of the correct choice only.
    reward: exact-match
```

Look at a few real rows before writing a template; never guess column names.
If you have a tool that samples a source, use it; from a shell with the engine
installed:

```bash
python3 -c "import datasets; print(next(iter(datasets.load_dataset('openai/gsm8k', 'main', split='test', streaming=True))))"
head -n 2 data/rows.jsonl
```

Do not install anything to look.

For a platform, the row variables are the provider's fields (table below),
your data one level down (`{{ input.question | tojson }}`).

### Schemas

`input_schema` / `output_schema` are JSON Schemas of what the templates
render; with `output_schema` the model answers in that structure (an `enum`
stops "Option B" where "B" is expected, a field `description` is the
instruction for that field). List `required`; every object is closed for you
(`additionalProperties: false` unless you set it).

**Give both whenever a template renders anything but chat messages**, which is
nearly always: without `input_schema` a row is read as a list of chat messages
(`{"messages": [...]}`), and without `output_schema` the expected answer as one
chat message (`{"role": ..., "content": ...}`), so `{"question": ...}` and
`{"answer": ...}` fail when the run reads the rows. A free-text answer still
gets a schema: one `string` field, no `enum`. An `output_schema` without an
`output_template` is refused when the rows are read; `check` does not catch it. Retrieval (`embedding`) and `harbor_tasks`
datasets are the exception: their shapes are set for them.

## Providers (`type`) and their `config`

| type | config | row variables |
|---|---|---|
| `huggingface` | `path` (repo), `name` (subset), `split`, `revision` (pin a commit), `streaming` (default true); other keys go to `datasets.load_dataset` | the columns |
| `local` | `path` (.jsonl/.ndjson/.json/.csv/.tsv/.parquet), `format` (only for another extension) | the columns (CSV values are strings) |
| `folder` | `path` (one record per file), `pattern` (glob, default `*`), `recursive`, `format` (json/yaml/text), `encoding` | the file's keys, or `text` / `record`; `_filename`, `_stem`, `_path` |
| `langfuse` | `dataset_name`, `version` (an ISO time), `streaming`, `page_size` | `input`, `expected_output`, `metadata`, `id` |
| `langsmith` | `dataset_name`, `as_of` (a version **tag**; a date does not work) | `inputs`, `outputs`, `metadata`, `id` |
| `opik` | `dataset_name`, `version`, `filter_string` | `input`, `expected_output`, `metadata`, `id` |
| `phoenix` | `dataset_name`, `version_id`, `splits` | `input`, `output`, `metadata`, `id` |
| `braintrust` | `project` or `project_id`, `dataset_name`, `version` (a transaction id), `org_name`, `fetch_batch_size` | `input`, `expected`, `metadata`, `id` |
| `datadog` | `dataset_name`, `project_name` (default `DD_LLMOBS_PROJECT_NAME`, else `default-project`), `version` (an int) | `input_data`, `expected_output`, `metadata`, `id` |
| `mlflow` | `name` or `dataset_id`, `tracking_uri` | `inputs`, `expectations`, `outputs`, `tags`, `record_id` |
| `unity_catalog` | `table` (`catalog.schema.table`), `version` (an int) or `as_of`, `storage_path`, `read_batch_size` | the columns |
| `harbor_tasks` | `path` (folder of Harbor tasks), `tasks` (names); no templates — see openarena-create-harbor-task | fixed |

Pitfalls:

- A relative `local` / `folder` path is read from the directory you run
  `openarena` in: run from the workspace root, or give an absolute path.
- `huggingface` without `split` reads every split in turn, so `limit` takes
  the first rows of the first split (often `train`). Unknown settings are
  passed on, so check cannot catch a misspelled one there.
- `mlflow` reads from `tracking_uri`, else `MLFLOW_SOURCE_TRACKING_URI`, else
  the tracing server (`MLFLOW_TRACKING_URI`). It has no version to pin.
- Braintrust needs `project` (or `project_id`) and `dataset_name`, MLflow
  `name` or `dataset_id`: `check` refuses the entry without them.
- Keys and endpoints are never written out in `datasets.yaml` (the variables
  per provider are in the datasets guide). A value the entry itself must hold
  references one as `${NAME}`, replaced when the run reads its config. The
  variable is set by the user where the run reads its environment (the CLI:
  the shell or the workspace's `.env`; an app: its settings). Never write a
  key's value into any file yourself; say which variable is missing.

The platform providers (`langfuse`, `langsmith`, `opik`, `phoenix`,
`braintrust`, `unity_catalog`) need their SDK: an extra of openarena named
after the provider (`unity-catalog` for Unity Catalog, `all` for every one),
e.g. `uv tool install "open-arena[langfuse]"`.
`mlflow` and `datadog` need none (`datadog` reads Datadog's REST API with `DD_API_KEY`, `DD_APP_KEY`, `DD_SITE`). Without it the run says which extra to install; `check`
does not need it. Tell the user rather than installing packages yourself.

## What answers each row: one kind block at most

| block | answered by | the evaluation's `language_models` are | skill |
|---|---|---|---|
| none or `generator: {...}` | a model, one call (`instructions`, `chain_of_thought`) | `models` keys | — |
| `agent: {mcp_servers: [...]}` | a model calling MCP tools | `models` keys | openarena-add-mcp-tools |
| `a2a: {}` | remote A2A agents | `a2a_agents` keys | openarena-compare-a2a-agents |
| `embedding: {k: 3}` | retrieval with an embedding model | embedding `models` keys | below |
| `tools: {tool_schemas: [...]}` or `tools: {}` + `config.tools_template` | one call with tool declarations, nothing runs | `models` keys | below |
| `harbor: {...}` | an agent the model drives in a sandbox | `models` keys | openarena-create-harbor-task, openarena-add-environment |

Retrieval: the input renders `query` and the `chunks` to search, the output
the gold `chunks`; `retrieval_recall` scores it. No schemas to write.

```yaml
datasets:
  passages:
    type: local
    config:
      path: retrieval.jsonl            # {"query": "...", "passages": [...], "gold": [...]}
      input_template: '{"query": {{ query | tojson }}, "chunks": {{ passages | tojson }}}'
      output_template: '{"chunks": {{ gold | tojson }}}'
    embedding:
      k: 3
    reward: recall                     # a rewards.yaml entry of type retrieval_recall (openarena-add-reward)
```

Tool calls: the output renders the gold `tool_calls` (`{name, arguments}`
each), with an `output_schema` for that target (it shapes only the target: the model's
answer is its chat message, tool calls included); `tool_calls_accuracy` scores it.

```yaml
datasets:
  weather-calls:
    type: local
    config:
      path: calls.jsonl                # {"question": "...", "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}
      input_template: '{"question": {{ question | tojson }}}'
      output_template: '{"tool_calls": {{ calls | tojson }}}'
      input_schema: {type: object, properties: {question: {type: string, description: The question to answer}}, required: [question]}
      output_schema: {type: object, properties: {tool_calls: {type: array, description: The gold calls}}, required: [tool_calls]}
    tools:
      instructions: Call the function that answers the question.
      tool_schemas:
        - type: function
          function:
            name: get_weather
            description: The weather in a city.
            parameters: {type: object, properties: {city: {type: string}}, required: [city]}
    reward: tool-calls                 # type: tool_calls_accuracy
```

Tools that differ per row (a tool-calling benchmark): the row is a Chat
Completions request, `messages` + `tools`. `input_template` renders the
messages (the default input shape, no `input_schema`), `config.tools_template`
the tools, a JSON list of `{"type": "function", "function": {name,
description, parameters}}` as the request sends them. The shapes datasets ship
are put in that one for you: a declaration alone, a bare `{name, description,
parameters}`, and parameters written as typed fields (xLAM's `{"city":
{"type": "str"}}`); tools stored as JSON text are `{{ tools | fromjson |
tojson }}`. A declaration with no name is refused when the row is read. The
row's tools are sent as the request's,
never in the prompt, beside the block's `tool_schemas` (which may then be
left out: `tools: {}`); the row's own system prompt is kept. Refused without
a `tools:` block.

```yaml
datasets:
  row-calls:
    type: local
    config:
      path: calls.jsonl                # {"messages": [{"role": "user", "content": "..."}], "tools": [{"type": "function", "function": {...}}], "calls": [...]}
      input_template: '{"messages": {{ messages | tojson }}}'
      tools_template: '{{ tools | tojson }}'
      output_template: '{"tool_calls": {{ calls | tojson }}}'
      output_schema: {type: object, properties: {tool_calls: {type: array, description: The gold calls}}, required: [tool_calls]}
    tools: {}
    reward: tool-calls                 # type: tool_calls_accuracy
```

## Extra metrics

`metrics:` adds columns to every cell of the dataset, beside `reward`. Each is
a catalog reward type, averaged over the rows (no extra call for a
deterministic one), or a plain metric (`accuracy`, `f1_score`, ...): `accuracy` is averaged over the rows too, while
`f1_score`, `precision` and `recall` count over all the rows together (one pooled count, not a mean of per-row scores).
A plain metric scores the answer alone (not a chain of thought's `thinking` or an agent's
`messages`) unless the entry sets an `in_mask` or `out_mask`. An entry is a bare name or a mapping with
`class`, an `alias` (the column's name, never `reward`), `direction`
(optional, see below), `unit` (24 characters at most, `turns`) and `range`
(`[0, 100]`, lowest then highest), which say what the number is and change no value, and the type's
settings:

```yaml
datasets:
  gsm8k-20:
    # ...
    reward: exact-match
    metrics:
      - answer_accuracy                          # partial credit beside the strict reward
      - {class: lm_as_judge, alias: judged, language_model: gpt-4o-mini}
      - cost                                     # USD spent on the model under test
      - avg_latency                              # seconds per model call
```

Cost, tokens and latency are **not** kept unless listed here (or under the
evaluation's `metrics`): `cost`, `reward_cost`, `embedding_cost`,
`reward_embedding_cost`, `input_tokens`, `output_tokens`, `total_tokens`, `avg_latency`. Without
`direction:`, a cost, tokens or latency measurement is better lower (`min`)
and anything else higher (`max`); write `direction:` only to override that.
See [Running evaluations](https://atena-it.github.io/open-arena/guides/evaluations/).

## Steps

1. Look at a few real rows (above).
2. Write the entry; start from an existing entry of datasets.yaml, or the
   example above (a fresh `openarena init` workspace has `gsm8k-5`), and
   change what differs. Pin a version
   (`revision`, `version`, `as_of` tag, ...) for anything you will compare
   over time.
3. Make sure `reward:` names an entry of `rewards.yaml` (openarena-add-reward).
4. Run `openarena check configs` from the workspace root (it reads no rows),
   then a small first run with `limit: 5` (`openarena evaluations run`; see
   openarena-run-evaluation) before
   the full size. Keep the smoke and full entries under different keys: a
   resumed run reuses cells by dataset key.
