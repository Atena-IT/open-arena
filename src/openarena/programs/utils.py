# License Apache 2.0: (c) 2026 Atena-Reply

"""Helpers shared by the program builders in this package."""

import os
import warnings

# Where the framework calls an `ollama/` model built with no `api_base`.
OLLAMA_DEFAULT_BASE = "http://localhost:11434"


def ollama_base(model_id: str) -> str | None:
    """Where `OLLAMA_API_BASE` says an `ollama/` or `ollama_chat/` model is called; None for any other model, or with no value set.

    A model entry takes no `api_base`: this variable is the only way to put Ollama elsewhere than `OLLAMA_DEFAULT_BASE`.
    Every model the engine builds, and the check before a cell, read it here, so they agree on the address. A value
    with no scheme (`127.0.0.1:11434`, as Ollama's own `OLLAMA_HOST` is written) is read as `http://`: litellm refuses
    it, a call that fails after its retries.
    """
    base = (os.environ.get("OLLAMA_API_BASE") or "").strip()
    if not base or model_id.partition("/")[0] not in ("ollama", "ollama_chat"):
        return None
    return base if "://" in base else f"http://{base}"


def with_ollama_base(model_id: str, kwargs: dict | None) -> dict:
    """`kwargs` for `LanguageModel(model=model_id, ...)` or `EmbeddingModel(...)`, plus the `api_base` an Ollama model is called at."""
    out = dict(kwargs or {})
    if (base := ollama_base(model_id)) and not out.get("api_base"):  # one a caller gives is theirs
        out["api_base"] = base
    return out


def safe_name(model_id: str) -> str:
    """Turn a model id like `vllm/Qwen/Qwen3-4B` into a valid program name."""
    return model_id.replace("/", "_").replace(":", "_")


def with_provider_routing(model_id: str, lm_kwargs: dict | None) -> dict:
    """`lm_kwargs` plus the OpenRouter routing every call needs.

    OpenRouter by default may route to a host that does not support a parameter
    sent and silently drops it: a host ignoring the structured-output format
    (`response_format`, a strict `json_schema`) answers in prose, and one
    dropping tools makes the model imitate the call in text, which fails to
    parse on every retry. `require_parameters` restricts routing to hosts that
    honour every parameter sent, so either they are honoured or the call fails
    at once.

    The block goes in the top-level `provider` argument, never in `extra_body`:
    the framework adds its own `ignore` list there on a structured call (the
    hosts it rules out), and litellm merges `extra_body` into the request last,
    so a `provider` left in it would replace the framework's and its hosts
    would be called after all. A caller's `extra_body["provider"]` is moved up
    and merged; a key set in both keeps the top-level value.

    `reasoning_effort: disable` adds nothing here: the framework sends OpenRouter's
    `reasoning: {"enabled": false}` itself, to a model declared as reasoning.
    """
    kwargs = dict(lm_kwargs or {})
    if model_id.startswith("openrouter/"):
        extra_body = dict(kwargs.get("extra_body") or {})
        provider = {**(extra_body.pop("provider", None) or {}), **(kwargs.get("provider") or {})}
        provider.setdefault("require_parameters", True)
        kwargs["provider"] = provider
        if extra_body:
            kwargs["extra_body"] = extra_body
        else:
            kwargs.pop("extra_body", None)
    return kwargs


# The arena's "off" (`model_types.REASONING_EFFORTS`) is the framework's `none`.
_FRAMEWORK_EFFORT = {"disable": "none"}


def with_streaming(metrics, module_kwargs: dict) -> dict:
    """`module_kwargs` with `streaming` on when `metrics` hold a latency one: only a streamed call is timed.

    A `streaming:` the block writes wins; `false` leaves the latency unmeasured, said so.
    """
    import synalinks

    latency = (synalinks.metrics.AvgTimeToFirstToken, synalinks.metrics.AvgTimeToLastToken, synalinks.metrics.AvgTrajectoryTimeToFirstToken)
    if not any(isinstance(m, latency) for m in metrics or []):
        return module_kwargs
    if not module_kwargs.get("streaming", True):
        warnings.warn("`streaming: false` is set on the block, so its latency is not measured.")
    return {"streaming": True, **module_kwargs}


def with_model_effort(lm_kwargs: dict | None, module_kwargs: dict) -> dict:
    """`module_kwargs` for a Generator-based module, with the model's `reasoning_effort` as the module's own.

    `synalinks.Generator` passes its own `reasoning_effort` on every call (`None`,
    or `"low"` for a `ChainOfThought`), and a value passed per call replaces the
    `LanguageModel`'s default. The level set on the model entry therefore counts
    only if the module is given it too. A value the module's block sets wins,
    and a model with no level adds nothing, so the module keeps its own default.
    The level is passed as given (`max` too), its `disable` as `none`, the
    framework's "off".
    """
    own = module_kwargs.get("reasoning_effort")
    if own is not None:
        # The block's own level, the arena's "off" spelled the framework's way.
        return {**module_kwargs, "reasoning_effort": _FRAMEWORK_EFFORT.get(own, own)}
    effort = (lm_kwargs or {}).get("reasoning_effort")
    if effort is None:
        return module_kwargs
    return {**module_kwargs, "reasoning_effort": _FRAMEWORK_EFFORT.get(effort, effort)}


async def supports_reasoning(model_id: str, lm_kwargs: dict | None = None) -> bool:
    """Whether the model is declared as one that reasons natively, the signal the framework forwards a level on.

    The framework does not find it out: `LanguageModel(supports_reasoning=True)` says so, and the model entry's
    `supports_reasoning` param is what the arena passes. Nothing is asked of the provider or of litellm's table.
    """
    return bool((lm_kwargs or {}).get("supports_reasoning"))


async def keeps_native_trace(model_id: str, lm_kwargs: dict | None, module_kwargs: dict | None) -> bool:
    """Whether the model reasons natively at a level the program asks for, so its trace can fill `thinking`.

    The framework forwards a level only for a model it takes for a reasoning one (`supports_reasoning`). It
    then leaves `thinking` out of the schema it sends and fills it from the reasoning trace the provider
    returns, or with an empty string when it returns none: the request is the same, and the trace is kept.
    The module's level wins over the model's, as in `with_model_effort`.
    """
    level = (module_kwargs or {}).get("reasoning_effort")
    if level is None:
        level = (lm_kwargs or {}).get("reasoning_effort")
    if level in (None, "disable", "none"):
        return False
    return await supports_reasoning(model_id, lm_kwargs)


def language_model(model_id: str, lm_kwargs: dict | None = None, module_kwargs: dict | None = None):
    """What to pass as `language_model=`.

    `module_kwargs` are those of the module the model is built for: a
    `reasoning_effort` they set replaces the model's, as `with_model_effort`
    makes it the module's, so the model's default is the level asked for.
    The arena's `disable` is passed as the framework's `none`.

    the framework resolves a bare id itself, and a `LanguageModel` is only built
    when there are options to carry (per-model `reasoning_effort`, or the
    OpenRouter routing of `with_provider_routing`).
    """
    own = (module_kwargs or {}).get("reasoning_effort")
    if own is not None:
        lm_kwargs = {**(lm_kwargs or {}), "reasoning_effort": own}
    effort = (lm_kwargs or {}).get("reasoning_effort")
    if effort in _FRAMEWORK_EFFORT:
        lm_kwargs = {**lm_kwargs, "reasoning_effort": _FRAMEWORK_EFFORT[effort]}
    lm_kwargs = with_ollama_base(model_id, with_provider_routing(model_id, lm_kwargs))
    if not lm_kwargs:
        return model_id
    import synalinks

    return synalinks.LanguageModel(model=model_id, **lm_kwargs)


def _fields(schema=None, data_model=None) -> list[str]:
    if schema is None and data_model is not None:
        schema = data_model.get_schema()
    return list((schema or {}).get("properties", {}))


def template_keys(template: str | None) -> list[str]:
    """The top-level keys an output template renders: the fields every target has.

    Each `{{ ... }}` is read as a value and the rest parsed as JSON; a
    template that is not JSON around its placeholders (a `{% ... %}` block,
    say) has its keys read off its `"key":` pairs instead. Mirrors
    `topLevelKeys` in the dataset form. `[]` without a template.
    """
    import json
    import re

    if not template:
        return []
    if "{%" not in template:
        try:
            value = json.loads(re.sub(r"{{[\s\S]*?}}", "null", template))
        except ValueError:
            value = None
        if isinstance(value, dict):
            return list(value)
    keys: list[str] = []
    for key in re.findall(r'"([A-Za-z_][\w-]*)"\s*:', template):
        if key not in keys:
            keys.append(key)
    return keys


def answer_layout(dataset, kind: str, block: dict | None) -> tuple[list[str], list[str]]:
    """`(answer fields, fields the program returns beside them)` for a dataset.

    The fields beside the answer are what `return_inputs` (the row's inputs),
    a chain of thought (`thinking`) and an agent's kept trajectory
    (`messages`) add to each prediction. A
    reward comparing whole predictions has to leave them out, and none may
    share a name with an answer field: `ops.concat` would rename the
    answer's copy to `<name>_1`, and a reward would read the wrong value.
    Raises `ValueError` on such a clash.
    """
    import synalinks

    block = block or {}
    chat_message = _fields(data_model=synalinks.ChatMessage)
    added: list[str] = []
    if kind in ("model", "tools"):
        schema = block.get("schema") or (dataset.output_schema if kind == "model" else None)
        answer = _fields(schema, block.get("data_model")) or chat_message
        if kind == "model" and block.get("chain_of_thought"):
            if "thinking" in answer:
                raise ValueError(
                    "chain of thought: the output schema already has a `thinking` field, "
                    "which the chain of thought adds itself. Rename it in the output "
                    "template (and `output_schema`), or turn chain of thought off."
                )
            added.append("thinking")
    elif kind == "agent":
        answer = _fields(
            block.get("schema") or dataset.output_schema,
            block.get("data_model") or dataset.output_data_model,
        )
        if not answer:
            answer = ["messages"]  # no schema: the trajectory is the answer
        elif block.get("return_inputs_with_trajectory", True):
            added.append("messages")
    else:
        return [], []
    if block.get("return_inputs"):
        inputs = _fields(dataset.input_schema, dataset.input_data_model)
        clash = sorted(set(inputs) & set(answer + added))
        if clash:
            beside = "the answer" if set(clash) & set(answer) else "the agent trajectory"
            raise ValueError(
                f"return inputs: input field(s) {clash} have the same name as {beside}, "
                "which would be renamed and scored wrongly. Rename them in the input "
                "template (and `input_schema`), or turn off returning the inputs."
            )
        added = inputs + added
    return answer, added
