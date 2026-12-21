# License Apache 2.0: (c) 2026 Atena-Reply

"""`Config`: what the validated run config hands the sweep, and the references it refuses.

The accessors the sweep reads (`reward_spec` with the masks a kind needs,
the metrics with their models resolved, a model's params, the defaults, an
A2A connection) and the cross-checks on load: every name an entry uses is
declared, of the right type, and of a kind that can share the run.
"""

import pytest

from openarena.config import Config, MetricEntry


def _raw(**overrides):
    raw = {
        "evaluation": {"language_models": ["m"], "datasets": ["qa"]},
        "models": {
            "m": {"model": "openai/gpt-4o-mini"},
            "judge": {"model": "openai/gpt-4o", "params": {"temperature": 0.0, "max_tokens": None}},
            "embed": {"model": "openai/text-embedding-3-small", "type": "embedding", "params": {"dimensions": 64}},
            "jev": {"model": "typesafe/jev-latest", "type": "decision"},
        },
        "rewards": {"exact": {"type": "exact_match"}},
        "mcp_servers": {"calc": {"transport": "stdio", "command": "calc-mcp"}},
        "a2a_agents": {"bot": {"url": "http://agent.example/", "headers": {"Authorization": "Bearer t"}, "timeout_sec": 30}},
        "datasets": {"qa": {"type": "local", "config": {"path": "x.jsonl", "input_template": "{}"}, "reward": "exact"}},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return raw


def _config(**overrides):
    return Config.model_validate(_raw(**overrides))


def _dataset(**fields):
    return {"qa": {"type": "local", "config": {"path": "x.jsonl", "input_template": "{}"}, "reward": "exact", **fields}}


# -- what the sweep reads --------------------------------------------------------------


def test_a_reward_spec_carries_the_kinds_mask_unless_the_entry_sets_one():
    assert _config().reward_spec("qa") == {"name": "exact_match"}
    agent = _config(datasets=_dataset(agent={"mcp_servers": ["calc"]}))
    assert agent.reward_spec("qa") == {"name": "exact_match", "out_mask": ["messages"]}  # the trajectory stays out
    own = _config(rewards={"exact": {"type": "exact_match", "config": {"in_mask": ["answer"]}}}, datasets=_dataset(agent={"mcp_servers": ["calc"]}))
    assert own.reward_spec("qa") == {"name": "exact_match", "in_mask": ["answer"]}  # a mask the user set is theirs
    judged = _config(rewards={"exact": {"type": "lm_as_judge", "config": {"language_model": "judge"}}}, datasets=_dataset(agent={"mcp_servers": ["calc"]}))
    assert judged.reward_spec("qa")["out_mask"] == ["output_messages"]  # a judge's masks name the record's prefixed fields
    assert _config(rewards={"exact": {"type": "exact_match", "direction": "min"}}).reward_direction("qa") == "min"
    assert _config().reward_direction("qa") == "max"


def test_a_harbor_reward_reads_the_answer_and_a_judge_the_question_and_reference_too():
    import synalinks

    from openarena.rewards import get

    def spec(reward):
        harbor = _dataset(harbor={"agent": "terminus-2", "environment": "box"})
        return _config(rewards={"exact": reward}, datasets=harbor, environments={"box": {"dockerfile": "FROM python:3.12-slim"}}).reward_spec("qa")

    assert spec({"type": "exact_match"}) == {"name": "exact_match", "in_mask": ["answer"]}
    assert spec({"type": "harbor_verifier"}) == {"name": "harbor_verifier"}  # it reads the trajectory's `rewards`
    judge = get(spec({"type": "lm_as_judge", "config": {"language_model": "judge"}}))

    def model(**fields):
        return synalinks.JsonDataModel(json=fields, schema={"type": "object", "properties": {k: {} for k in fields}})

    trial = model(answer="4", steps=[{"source": "agent"}], rewards={"reward": 1.0})
    seen = [m.get_json() for m in judge.mask(model(answer="4"), trial, model(question="2+2?"))]
    assert seen == [{"answer": "4"}, {"answer": "4"}, {"question": "2+2?"}]  # the trajectory and the verifier's score stay out


def test_a_model_a_reward_or_a_metric_names_is_its_id_or_its_entry_with_params():
    cfg = _config(
        rewards={"graded": {"type": "lm_as_judge", "config": {"language_model": "judge", "instructions": "Grade."}}, "close": {"type": "cosine_similarity", "config": {"embedding_model": "embed"}}, "bare": {"type": "lm_as_judge", "config": {"language_model": "m"}}},
        datasets={**_dataset(reward="graded", metrics=[{"class": "lm_as_judge", "alias": "judged", "language_model": "judge"}, "exact_match"]), "sim": {"type": "local", "config": {"path": "y.jsonl", "input_template": "{}"}, "reward": "close"}, "plain": {"type": "local", "config": {"path": "y.jsonl", "input_template": "{}"}, "reward": "bare"}},
        evaluation={"language_models": ["m"], "datasets": ["qa"], "metrics": [{"class": "multi_judge_panel", "panel_language_models": ["m", "judge"], "smart_language_model": "judge"}]},
    )
    assert cfg.reward_spec("qa") == {"name": "lm_as_judge", "language_model": {"model": "openai/gpt-4o", "temperature": 0.0}, "instructions": "Grade."}
    assert cfg.reward_spec("sim") == {"name": "cosine_similarity", "embedding_model": {"model": "openai/text-embedding-3-small", "dimensions": 64}}
    assert cfg.reward_spec("plain") == {"name": "lm_as_judge", "language_model": "openai/gpt-4o-mini"}  # no params: the bare id
    fast = _config(rewards={"fast": {"type": "faithfulness", "config": {"decision_model": "jev"}}}, datasets=_dataset(reward="fast", metrics=[{"class": "toxicity", "decision_model": "jev"}]))
    assert fast.reward_spec("qa") == {"name": "faithfulness", "decision_model": "typesafe/jev-latest"}
    assert fast.dataset_metrics("qa")[0].kwargs == {"decision_model": "typesafe/jev-latest"}
    judged, exact = cfg.dataset_metrics("qa")
    assert judged.alias == "judged" and judged.kwargs == {"language_model": {"model": "openai/gpt-4o", "temperature": 0.0}}
    assert exact.class_name == "exact_match" and exact.kwargs == {}
    [panel] = cfg.metrics
    assert panel.kwargs == {"panel_language_models": ["openai/gpt-4o-mini", {"model": "openai/gpt-4o", "temperature": 0.0}], "smart_language_model": {"model": "openai/gpt-4o", "temperature": 0.0}}
    assert isinstance(panel, MetricEntry) and panel.direction == "max"


def test_a_models_params_defaults_and_an_a2a_connection():
    cfg = _config(evaluation={"language_models": ["m"], "datasets": ["qa"], "default_language_model": "judge", "default_embedding_model": "embed"})
    assert cfg.lm_kwargs("judge") == {"temperature": 0.0} and cfg.lm_kwargs("m") == {} and cfg.lm_kwargs("nope") == {}  # a None param is dropped
    assert cfg.model_id("judge") == "openai/gpt-4o" and cfg.model_id("bot") == "bot"
    assert cfg.default_language_model.model == "openai/gpt-4o" and cfg.default_language_model.default_kwargs == {"temperature": 0.0}
    assert cfg.default_embedding_model.default_kwargs == {"dimensions": 64}
    plain = _config(evaluation={"language_models": ["m"], "datasets": ["qa"], "default_language_model": "m"})
    assert plain.default_language_model == "openai/gpt-4o-mini" and plain.default_embedding_model is None
    assert cfg.a2a_connection("bot") == cfg.a2a_agents["bot"].connection()
    assert cfg.a2a_connection("bot")["url"] == "http://agent.example" and cfg.a2a_connection("bot")["headers"] == {"Authorization": "Bearer t"} and cfg.a2a_connection("bot")["timeout_sec"] == 30
    assert cfg.language_models == ["m"] and cfg.selected_dataset_names() == ["qa"] and cfg.seed is None and cfg.batch_size is None
    assert _config(evaluation={"language_models": ["m"], "datasets": ["qa"], "seed": 7, "batch_size": 4}).batch_size == 4


def test_what_a_chat_model_can_do_is_declared_to_the_framework_never_found_out():
    models = {
        **_raw()["models"],
        "thinker": {"model": "openai/o4-mini", "params": {"supports_reasoning": True}, "modalities": ["text", "image", "audio"]},
        "eyes": {"model": "openai/gpt-4o", "modalities": ["image", "text"]},
        "clip": {"model": "openai/clip", "type": "embedding", "modalities": ["image", "text"]},
    }
    cfg = _config(models=models)
    assert cfg.lm_kwargs("thinker") == {"supports_reasoning": True, "supports_vision": True, "supports_audio": True}
    assert cfg.lm_kwargs("eyes") == {"supports_vision": True}
    assert cfg.lm_kwargs("m") == {} and cfg.lm_kwargs("clip") == {}  # a text model and an embedding model are told nothing
    for value in ("yes", 1):
        _refused("supports_reasoning: true or false", models={"bad": {"model": "openai/o4-mini", "params": {"supports_reasoning": value}}})
    _refused("Embedding models take dimensions, not supports_reasoning", models={"vec": {"model": "openai/text-embedding-3-small", "type": "embedding", "params": {"supports_reasoning": True}}})


# -- what is refused on load -------------------------------------------------------------


def _refused(match, **overrides):
    with pytest.raises(ValueError, match=match):
        _config(**overrides)


def test_every_name_an_entry_uses_must_be_declared():
    _refused(r"references unknown dataset\(s\) \['qb'\]; available: \['qa'\]", evaluation={"language_models": ["m"], "datasets": ["qb"]})
    _refused("dataset 'qa' has no `reward:`", datasets={"qa": {"type": "local", "config": {"path": "x", "input_template": "{}"}}})
    _refused("names unknown reward 'exact-mach'; declared in `rewards:`: \\['exact'\\]", datasets=_dataset(reward="exact-mach"))
    _refused(r"`agent.mcp_servers:` references unknown server\(s\) \['ghost'\]", datasets=_dataset(agent={"mcp_servers": ["ghost"]}))
    _refused("'ghost' is not in `models:`; declared: \\['embed', 'jev', 'judge', 'm'\\]", evaluation={"language_models": ["ghost"], "datasets": ["qa"]})
    _refused("rewards.graded.config.language_model: 'ghost' is not in `models:`", rewards={"graded": {"type": "lm_as_judge", "config": {"language_model": "ghost"}}})
    _refused("evaluation.language_model: 'ghost' is not in `models:`", evaluation={"language_models": ["m"], "datasets": ["qa"], "default_language_model": "ghost"})


def test_a_model_must_be_of_the_kind_the_setting_or_the_sweep_needs():
    _refused("'embed' is an embedding model; this sweep needs language models", evaluation={"language_models": ["embed"], "datasets": ["qa"]})
    passages = {"type": "local", "config": {"path": "p.jsonl", "input_template": "{}"}, "embedding": {"k": 1}, "reward": "exact"}
    _refused("'m' is a language model; this sweep needs embedding models", datasets={"qa": passages})
    assert _config(datasets={"qa": passages}, evaluation={"language_models": ["embed"], "datasets": ["qa"]}).dataset_kind("qa") == "embedding"
    _refused("rewards.graded.config.language_model: 'embed' is an embedding model; this setting needs a language model", rewards={"graded": {"type": "lm_as_judge", "config": {"language_model": "embed"}}})
    _refused("datasets.qa.metrics.language_model: 'embed' is an embedding model", datasets=_dataset(metrics=[{"class": "lm_as_judge", "language_model": "embed"}]))
    _refused("rewards.fast.config.decision_model: 'm' is a language model; this setting needs a decision model", rewards={"fast": {"type": "faithfulness", "config": {"decision_model": "m"}}})
    _refused("rewards.graded.config.language_model: 'jev' is a decision model; this setting needs a language model", rewards={"graded": {"type": "lm_as_judge", "config": {"language_model": "jev"}}})
    _refused("'jev' is a decision model; this sweep needs language models", evaluation={"language_models": ["jev"], "datasets": ["qa"]})
    _refused("evaluation.embedding_model: 'm' is a language model; this setting needs an embedding model", evaluation={"language_models": ["m"], "datasets": ["qa"], "default_embedding_model": "m"})


def test_a_run_is_one_kind_of_sweep_and_an_a2a_axis_names_agents():
    a2a = {"type": "local", "config": {"path": "a.jsonl", "input_template": "{}"}, "a2a": {}, "reward": "exact"}
    both = {**_dataset(), "bots": a2a}
    _refused("an A2A dataset cannot share a run", datasets=both, evaluation={"language_models": ["bot"], "datasets": ["qa", "bots"]})
    _refused("'ghost' is not in `a2a_agents:`; declared: \\['bot'\\]", datasets={"bots": a2a}, evaluation={"language_models": ["ghost"], "datasets": ["bots"]})
    cfg = _config(datasets={"bots": a2a}, evaluation={"language_models": ["bot"], "datasets": ["bots"]})
    assert cfg.dataset_kind("bots") == "a2a" and cfg.model_id("bot") == "bot"
    passages = {"type": "local", "config": {"path": "p.jsonl", "input_template": "{}"}, "embedding": {"k": 1}, "reward": "exact"}
    _refused("an embedding dataset cannot share a run", datasets={**_dataset(), "p": passages}, evaluation={"language_models": ["m"], "datasets": ["qa", "p"]})


def test_a_run_refuses_a_model_or_a_dataset_named_twice():
    """What `check` says of an evaluation is what loading the run says: one rule, on `EvaluationSpec`."""
    _refused(r"`datasets:` lists 'qa' more than once", evaluation={"language_models": ["m"], "datasets": ["qa", "qa"]})
    _refused(r"`language_models:` lists 'm' more than once", evaluation={"language_models": ["m", "m"], "datasets": ["qa"]})


def test_the_repeat_of_a_name_is_found_in_one_pass_over_a_long_list():
    """A list of 40,000 names took 29 s to check, in the request's parse: every name was compared with every other.

    Counted, not timed, so it holds on any machine: `Counter` hashes and compares only names that collide.
    """
    from openarena.config import EvaluationSpec
    from openarena.config.errors import Invalid

    class Name(str):
        compared = 0

        def __eq__(self, other):
            Name.compared += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    names = [Name(f"d{i}") for i in range(2000)]
    EvaluationSpec.model_construct(language_models=["m"], datasets=names)._each_name_once()
    assert Name.compared == 0  # `list.count` made 4,000,000
    again = [Name("z"), Name("b"), *names, Name("z"), Name("b"), Name("b")]
    with pytest.raises(Invalid, match=r"`datasets:` lists 'b', 'z' more than once"):
        EvaluationSpec.model_construct(language_models=["m"], datasets=again)._each_name_once()


def test_an_openrouter_model_without_params_keeps_its_routing_as_a_judge():
    cfg = _config(
        models={"or": {"model": "openrouter/acme/judge"}},
        evaluation={"language_models": ["m"], "datasets": ["qa"], "default_language_model": "or"},
    )
    judge = cfg.default_language_model
    assert judge.model == "openrouter/acme/judge"
    assert judge.default_kwargs["provider"] == {"require_parameters": True}
    # Named by a reward or a metric: the same mapping the builders turn into a routed model.
    assert cfg._resolve({"language_model": "or"}, "here") == {"language_model": {"model": "openrouter/acme/judge"}}
    assert cfg.judge_models()["or"] == {"model": "openrouter/acme/judge"}
    assert cfg.judge_models()["m"] == "openai/gpt-4o-mini" and "embed" not in cfg.judge_models()
