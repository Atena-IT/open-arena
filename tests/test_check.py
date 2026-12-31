# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena <registry> check FILE`: every problem of a registry file, where it is and what is wrong."""

import shutil

import pytest
import yaml
from click.testing import CliRunner

from openarena.config import KIND_BLOCKS
from openarena.config.check import check_file, check_folder
from openarena.config.files import load_yaml
from openarena.cli.main import cli, init


def _write(folder, section, entries):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{section}.yaml"
    path.write_text(yaml.safe_dump({section: entries}, sort_keys=False))
    return path


def _problems(report):
    return {(p.level, p.where) for p in report.problems}


def _message(report, where):
    return next(p.message for p in report.problems if p.where == where)


def _fix(report, where):
    return next(p.fix for p in report.problems if p.where == where)


@pytest.fixture
def configs(tmp_path):
    """The default template, which is correct as written."""
    init(tmp_path)
    return tmp_path / "configs"


def test_the_template_is_clean(configs):
    reports = check_folder(configs)
    assert {r.section for r in reports} == {
        "models", "rewards", "datasets", "mcp_servers", "a2a_agents", "agent_servers", "environments", "evaluations", "leaderboards"
    }
    assert [p for r in reports for p in r.problems] == []


def test_a_merge_key_is_read_and_a_key_written_twice_is_still_refused(tmp_path):
    shared = "models:\n  base: &base {model: x/y, params: {temperature: 0}}\n"
    path = tmp_path / "models.yaml"
    path.write_text(shared + "  copy:\n    <<: *base\n    model: x/z\n")
    assert check_file(path).problems == []
    # The merge fills in what the entry does not write; what it writes wins.
    assert load_yaml(path)["models"]["copy"] == {"model": "x/z", "params": {"temperature": 0}}

    path.write_text(shared + "  copy:\n    <<: *base\n    model: x/z\n    model: x/w\n")
    assert "'model' is written twice" in check_file(path).errors[0].message
    path.write_text(shared + "  copy:\n    <<: *base\n    <<: *base\n")
    twice = check_file(path).errors[0]
    assert "'<<' is written twice" in twice.message and "keep only the last" not in twice.message and "list" in twice.fix

    # PyYAML builds a list's items after the mappings around them: the node under a list is merged and checked all the same.
    path.write_text("models:\n  pool:\n    - &fast {<<: &base {model: x/y, temperature: 1}, temperature: 0}\n  quick: {<<: *fast}\n")
    assert load_yaml(path) == yaml.safe_load(path.read_text())
    path.write_text("models:\n  pool:\n    - &fast {model: x/y, model: x/z}\n  quick: {<<: *fast}\n")
    assert "'model' is written twice" in check_file(path).errors[0].message
    path.write_text("models:\n  pool:\n    - &fast {<<: &base {model: x/y}, model: x/z, model: x/w}\n  quick: {<<: *fast}\n")
    assert "'model' is written twice" in check_file(path).errors[0].message


def test_the_file_itself(tmp_path):
    missing = check_file(tmp_path / "nope.yaml")
    assert missing.errors and "no file" in missing.errors[0].message

    twice = tmp_path / "models.yaml"
    twice.write_text("models:\n  a: {model: x/y}\n  a: {model: x/z}\n")
    report = check_file(twice)
    assert "'a' is written twice" in report.errors[0].message
    assert report.errors[0].line == 3 and "keep one 'a'" in report.errors[0].fix

    other = tmp_path / "rewards.yaml"
    other.write_text("models: {}\n")
    wrong = check_file(other).errors[0]
    assert "no `rewards:`" in wrong.message and "rewards:\n  exact-match:" in wrong.fix

    broken = tmp_path / "datasets.yaml"
    broken.write_text("datasets: [a, b\n")
    syntax = check_file(broken).errors[0]
    assert "not valid YAML" in syntax.message and syntax.line == 2 and "close every" in syntax.fix


def test_models(tmp_path):
    report = check_file(
        _write(tmp_path, "models", {"ok": {"model": "ollama/qwen3", "tags": ["local"]}, "no-id": {"temprature": 0}, "bad name": {"model": "a/b"}}))
    assert _problems(report) == {
        ("error", "models.no-id.model"),
        ("error", "models.no-id.temprature"),  # strict: a field the model does not know
        ("error", "models.bad name"),
    }


def test_rewards(configs):
    models = yaml.safe_load((configs / "models.yaml").read_text())["models"]
    models["vectors"] = {"model": "ollama/nomic-embed-text", "type": "embedding"}
    _write(configs, "models", models)
    report = check_file(
        _write(
            configs,
            "rewards",
            {
                "judge": {"type": "lm_as_judge", "config": {"language_model": "vectors", "instruction": "grade"}},
                "typo": {"type": "exact_matsh"},
                "by-id": {"type": "lm_as_judge", "config": {"language_model": "openai/gpt-4o"}},
            },
        ))
    assert _problems(report) == {
        ("error", "rewards.judge.config.language_model"),
        ("error", "rewards.judge.config.instruction"),
        ("error", "rewards.typo.type"),
        ("error", "rewards.by-id.config.language_model"),  # a judge is a models key, never a raw id
    }
    assert _fix(report, "rewards.judge.config.instruction") == "rename `instruction:` to `instructions:` under rewards.judge.config"
    assert _fix(report, "rewards.typo.type") == "change 'exact_matsh' to 'exact_match'"
    assert "an embedding model" in _message(report, "rewards.judge.config.language_model")
    assert _fix(report, "rewards.judge.config.language_model").startswith("name a language model instead: ")
    assert _problems(check_file(_write(configs, "rewards", {"old": {"type": "metric_reward"}}))) == {("error", "rewards.old.type")}


def test_datasets(configs):
    ds = yaml.safe_load((configs / "datasets.yaml").read_text())["datasets"]["gsm8k-5"]
    templates = {k: v for k, v in ds["config"].items() if k.endswith(("_template", "_schema"))}
    (configs / "mcp_servers.yaml").unlink()  # no `mcp_servers` registry beside it
    report = check_file(
        _write(
            configs,
            "datasets",
            {
                "ok": ds,
                "misspelled": {**ds, "type": "local", "config": {**templates, "pth": "rows.jsonl"}},
                "no-template": {**ds, "config": {k: v for k, v in ds["config"].items() if k != "input_template"}},
                "unknown-reward": {**ds, "reward": "exact-mach"},
                "agent": {**{k: v for k, v in ds.items() if k != "generator"}, "agent": {"mcp_servers": ["sandbox"]}},
                "two-kinds": {**ds, "tools": {"tool_schemas": [{"name": "f"}]}},
                "provider": {**ds, "type": "hugingface"},
            },
        ))
    problems = _problems(report)
    # A misspelled required setting is one problem, fixed by the rename.
    assert ("error", "datasets.misspelled.config.path") not in problems
    assert _fix(report, "datasets.misspelled.config.pth") == "rename `pth:` to `path:` under datasets.misspelled.config"
    assert "input_template: '{\"question\": {{ question | tojson }}}'" in _fix(report, "datasets.no-template")
    assert _fix(report, "datasets.unknown-reward.reward") == "change 'exact-mach' to 'exact-match'"
    # No `mcp_servers` registry beside it: said once, the reference left unchecked.
    assert ("warning", "mcp_servers") in problems
    assert not any(p.where.startswith("datasets.agent") for p in report.problems)
    assert any(p.where == "datasets.two-kinds" and "mutually exclusive" in p.message for p in report.problems)
    assert _fix(report, "datasets.provider.type") == "change 'hugingface' to 'huggingface'"
    assert not any(p.where.startswith("datasets.ok") for p in report.problems)


def test_evaluations_check_every_reference_and_the_whole(configs):
    models = yaml.safe_load((configs / "models.yaml").read_text())["models"]
    models["vectors"] = {"model": "ollama/nomic-embed-text", "type": "embedding"}
    _write(configs, "models", models)
    report = check_file(
        _write(
            configs,
            "evaluations",
            {
                "broken": {"language_models": ["qwen25", "gpt-5"], "datasets": ["gsm8k-5", "missing"], "batch_size": 0},
                "wrong-type": {"language_models": ["vectors"], "datasets": ["gsm8k-5"]},
            },
        ))
    assert _problems(report) == {
        ("error", "evaluations.broken.batch_size"),
        ("error", "evaluations.broken.language_models[1]"),
        ("error", "evaluations.broken.datasets[1]"),
        # Validated whole, as a run would: an LLM sweep cannot take an embedding model.
        ("error", "evaluations.wrong-type"),
    }
    assert "embedding model" in _message(report, "evaluations.wrong-type")
    assert _fix(report, "evaluations.broken.batch_size") == "set `batch_size:` to 1 or more"
    assert "use one of the models there" in _fix(report, "evaluations.broken.language_models[1]")


def test_leaderboards_warn_on_what_scores_can_outlive(configs):
    report = check_file(
        _write(configs, "leaderboards", {"old": {"title": "Old", "datasets": ["retired"], "shares": {"reward": 0}}, "untitled": {}}))
    assert _problems(report) == {
        ("warning", "leaderboards.old.datasets[0]"),
        ("error", "leaderboards.old.shares"),
        ("error", "leaderboards.untitled.title"),
    }


def test_mcp_servers_and_a2a_agents(tmp_path):
    mcp = check_file(
        _write(
            tmp_path,
            "mcp_servers",
            {
                "ok": {"transport": "stdio", "command": "python", "args": ["server.py"]},
                "no-url": {"transport": "sse"},
                "mixed": {"transport": "stdio", "command": "python", "url": "http://x"},
                "odd": {"transport": "carrier-pigeon"},
            },
        ))
    assert _problems(mcp) == {
        ("error", "mcp_servers.no-url"),
        ("error", "mcp_servers.mixed"),
        ("error", "mcp_servers.odd.transport"),
    }
    assert _fix(mcp, "mcp_servers.no-url") == "add `url: https://<host>/mcp`"
    assert _fix(mcp, "mcp_servers.mixed").startswith("remove `url:`, or set `transport:` to one that reads them")
    a2a = check_file(
        _write(
            tmp_path,
            "a2a_agents",
            {"ok": {"url": "http://localhost:9999"}, "bad": {"headers": {"A": 1}}, "ftp": {"url": "ftp://x"}},
        ))
    assert _problems(a2a) == {("error", "a2a_agents.bad.url"), ("error", "a2a_agents.bad.headers.A"), ("error", "a2a_agents.ftp.url")}


def test_cli(configs):
    runner = CliRunner()
    ok = runner.invoke(cli, ["check", str(configs / "datasets.yaml")])
    assert ok.exit_code == 0, ok.output
    assert "3 datasets, no problems" in ok.output
    assert runner.invoke(cli, ["check", str(configs)]).exit_code == 0

    _write(configs, "rewards", {"exact-match": {"type": "exact_matsh"}})
    bad = runner.invoke(cli, ["check", str(configs / "rewards.yaml")])
    assert bad.exit_code == 1
    assert "rewards.exact-match.type" in bad.output and "line 3" in bad.output
    assert "fix" in bad.output and "change 'exact_matsh' to 'exact_match'" in bad.output
    assert runner.invoke(cli, ["check", str(configs)]).exit_code == 1

    # A warning alone does not fail the check: a leaderboard scoped to a dataset since removed.
    _write(configs, "leaderboards", {"old": {"title": "Old", "datasets": ["retired"]}})
    warned = runner.invoke(cli, ["check", str(configs / "leaderboards.yaml")])
    assert warned.exit_code == 0 and "1 warning" in warned.output

    listed = runner.invoke(cli, ["mcp-servers", "list", "--configs", str(configs)])
    assert listed.exit_code == 0


def test_a_decision_model_is_named_only_where_a_rubric_judge_grades_with_one(tmp_path):
    _write(tmp_path, "models", {"jev": {"model": "typesafe/jev-latest", "type": "decision"}, "judge": {"model": "openai/gpt-4o"}})
    assert not check_file(tmp_path / "models.yaml").problems
    report = check_file(
        _write(
            tmp_path,
            "rewards",
            {
                "fast": {"type": "faithfulness", "config": {"decision_model": "jev"}},
                "wrong": {"type": "lm_as_judge", "config": {"language_model": "jev"}},
                "swapped": {"type": "faithfulness", "config": {"decision_model": "judge"}},
                "writer": {"type": "lm_as_judge", "config": {"decision_model": "jev"}},
            },
        )
    )
    assert _problems(report) == {("error", "rewards.wrong.config.language_model"), ("error", "rewards.swapped.config.decision_model"), ("error", "rewards.writer.config.decision_model")}
    assert _message(report, "rewards.wrong.config.language_model") == "'jev' is a decision model; this setting needs a language model"
    assert _fix(report, "rewards.wrong.config.language_model") == "name a language model instead: judge"
    assert _message(report, "rewards.swapped.config.decision_model") == "'judge' is a language model; this setting needs a decision model"
    assert _fix(report, "rewards.swapped.config.decision_model") == "name a decision model instead: jev"
    with_params = check_file(_write(tmp_path, "models", {"jev": {"model": "typesafe/jev-latest", "type": "decision", "params": {"temperature": 0}}}))
    assert _problems(with_params) == {("error", "models.jev")} and "no parameters" in _message(with_params, "models.jev")


def test_models_call_options_belong_under_params(tmp_path):
    report = check_file(_write(tmp_path, "models", {"qwen": {"model": "ollama/qwen3", "temprature": 0}}))
    assert _problems(report) == {("error", "models.qwen.temprature")}
    assert _fix(report, "models.qwen.temprature") == "move it under `params:` (spelled `temperature:`):\nparams:\n  temperature: 0"


def test_every_problem_says_how_to_fix_it_and_where(configs):
    """The point of the check: each problem comes with the change to make, at a line of the file."""
    models = yaml.safe_load((configs / "models.yaml").read_text())["models"]
    _write(configs, "models", {**models, "vectors": {"model": "ollama/nomic", "type": "embedding"}, "bad": {"temprature": 0, "colour": "red"}})
    ds = yaml.safe_load((configs / "datasets.yaml").read_text())["datasets"]["gsm8k-5"]
    _write(
        configs,
        "datasets",
        {
            "a": {**ds, "type": "local", "config": {"pth": "x"}, "reward": "nope"},
            "b": {**ds, "config": {k: v for k, v in ds["config"].items() if k != "input_template"}},
            "c": {**ds, "tools": {"tool_schemas": []}},
            "d": {**ds, "a2a": {"agent": "x"}},
            "e": {**ds, "tools": {"tool_schemas": True}},  # not a list: reported, never a crash of the check
        },
    )
    _write(configs, "rewards", {"j": {"type": "lm_as_judge", "config": {"language_model": "vectors", "colour": 1}}, "k": {"type": "nope"}})
    _write(configs, "evaluations", {"e": {"language_models": ["gpt-5"], "datasets": ["zz"], "batch_size": 0, "seed": "x"}})
    _write(configs, "leaderboards", {"bad name": {"shares": {"reward": -1}}})
    _write(configs, "mcp_servers", {"m": {"transport": "sse", "command": "x", "env": {"A": 1}}, "n": {"transport": "pigeon"}})
    _write(configs, "a2a_agents", {"a": {"url": "x", "timeout_sec": 0}})
    reports = check_folder(configs)
    problems = [p for r in reports for p in r.problems]
    assert len(problems) > 20
    assert [p for p in problems if not p.fix] == []
    assert [p for p in problems if not p.line] == []


def test_tags_the_app_refuses_are_errors_with_the_spelling_it_takes(tmp_path):
    report = check_file(
        _write(
            tmp_path,
            "models",
            {
                "tidy": {"model": "a/b", "tags": ["Local", "local", "Open Weights", "tool_use"]},  # the app only tidies these
                "bad": {"model": "a/b", "tags": ["bad!tag", "Français", "!!!", "x" * 41]},
                "scalar": {"model": "a/b", "tags": "Open Weights"},
                "many": {"model": "a/b", "tags": [f"t{i}" for i in range(33)]},
            },
        ))
    fixes = {p.where: p.fix for p in report.problems}
    assert all(p.level == "error" for p in report.problems)
    assert not any(w.startswith("models.tidy") for w in fixes)
    assert fixes["models.bad.tags[0]"] == "write it as `bad-tag`"
    assert fixes["models.bad.tags[1]"] == "write it as `francais`"
    assert fixes["models.bad.tags[2]"].startswith("remove '!!!'")
    assert fixes["models.bad.tags[3]"] == f"write it as `{'x' * 40}`"
    assert fixes["models.scalar.tags"] == "write it as a list: `tags: [open-weights]`"
    assert fixes["models.many.tags"] == "keep at most 32; remove 1"


def test_the_app_and_the_check_share_the_tag_rule():
    """What `check` refuses is what the app's registries refuse: one rule, `openarena.config.tags`."""
    from openarena.config.tags import normalize_tag, suggest_tag

    for raw in ("bad!tag", "Français", "C#", "x" * 41):
        with pytest.raises(ValueError):
            normalize_tag(raw)
        assert normalize_tag(suggest_tag(raw)) == suggest_tag(raw)


def test_check_registry_needs_no_file():
    """The backend's entry point: a registry it holds, the others to check references against."""
    from openarena.config import check_registry

    alone = check_registry("datasets", {"d": {"type": "local", "config": {"path": "x"}, "generator": {}, "reward": "r"}})
    assert alone.path is None
    assert {p.where for p in alone.problems} == {"datasets.d"}  # no question; no registries given: no reference checked

    report = check_registry(
        "rewards",
        {"judge": {"type": "lm_as_judge", "config": {"language_model": "vectors"}}},
        registries={"models": {"vectors": {"model": "ollama/nomic", "type": "embedding"}}},
    )
    assert [(p.where, p.line) for p in report.problems] == [("rewards.judge.config.language_model", None)]

    missing = check_registry("evaluations", {"e": {"language_models": ["m"], "datasets": ["d"]}}, registries={"models": {"m": {"model": "a/b"}}})
    assert [(p.level, p.where) for p in missing.problems] == [("warning", "datasets")]
    with pytest.raises(ValueError, match="no registry"):
        check_registry("widgets", {})


def test_check_is_one_command_for_a_folder_or_a_file(configs, tmp_path):
    runner = CliRunner()
    assert "check" not in cli.commands["datasets"].commands  # no per-registry check
    ok = runner.invoke(cli, ["check", str(configs / "rewards.yaml")])
    assert ok.exit_code == 0 and "2 rewards, no problems" in ok.output
    assert runner.invoke(cli, ["check", str(tmp_path / "nope")]).exit_code == 1


def test_a_registry_is_read_only_from_its_own_file(configs, tmp_path):
    """The name says the registry: `<registry>.yaml`, holding that one key. Nothing else is read."""
    misnamed = tmp_path / "dataset.yaml"
    misnamed.write_text("datasets: {}\n")
    report = check_file(misnamed)
    assert [(p.level, p.fix) for p in report.problems] == [("error", "rename it to `datasets.yaml`")]
    assert check_file(tmp_path / "notes.yml").errors  # not even there: said so
    # A registry key in another registry's file is not read from there.
    (configs / "rewards.yaml").write_text("rewards:\n  exact-match: {type: exact_match}\nmodels:\n  extra: {model: a/b}\n")
    report = check_file(configs / "rewards.yaml")
    assert [(p.where, p.fix) for p in report.problems] == [("models", "move `models:` and its entries to models.yaml")]
    # A folder names the YAML files nothing reads.
    (configs / "my-models.yaml").write_text("models: {}\n")
    stray = [r for r in check_folder(configs) if r.path.name == "my-models.yaml"]
    assert stray and stray[0].problems[0].fix == "rename it to `models.yaml`"
    # A run reads each registry from its own file only.
    from openarena.config.files import registries

    assert "extra" not in registries(configs)["models"]


def test_an_a2a_sweep_names_a2a_agents_on_its_axis(configs):
    ds = yaml.safe_load((configs / "datasets.yaml").read_text())["datasets"]["gsm8k-5"]
    ds = {k: v for k, v in ds.items() if k not in KIND_BLOCKS}
    _write(configs, "datasets", {"tasks": {**ds, "a2a": {}}})
    _write(configs, "a2a_agents", {"helper": {"url": "http://localhost:9999"}})
    _write(configs, "evaluations", {"e": {"language_models": ["helper", "ghost"], "datasets": ["tasks"]}})
    report = check_file(configs / "evaluations.yaml")
    assert _problems(report) == {("error", "evaluations.e.language_models[1]")}


def test_a_level_on_a_model_that_does_not_say_whether_it_reasons_is_warned(tmp_path):
    """A level is sent only to a declared reasoner: an entry that sets one and says neither is warned, not refused."""
    report = check_file(
        _write(
            tmp_path,
            "models",
            {
                "silent": {"model": "openai/o4-mini", "params": {"reasoning_effort": "high"}},
                "off": {"model": "openrouter/acme/r1", "params": {"reasoning_effort": "disable"}},
                "declared": {"model": "openai/o4-mini", "params": {"reasoning_effort": "high", "supports_reasoning": True}},
                "plain": {"model": "openai/gpt-4o", "params": {"reasoning_effort": "low", "supports_reasoning": False}},
                "no-level": {"model": "openai/gpt-4o", "params": {"temperature": 0}},
            },
        ))
    assert [(p.level, p.where) for p in report.problems] == [
        ("warning", "models.silent.params.reasoning_effort"),
        ("warning", "models.off.params.reasoning_effort"),
    ]
    assert "supports_reasoning: true" in _fix(report, "models.silent.params.reasoning_effort")


def test_a_call_option_is_moved_under_params_only_when_params_takes_it(tmp_path):
    """The fix suggests only what then passes: an option the model's type does not take is said to be unsupported."""
    report = check_file(
        _write(
            tmp_path,
            "models",
            {
                "top-p": {"model": "ollama/qwen3", "top_p": 0.9},
                "seed": {"model": "ollama/qwen3", "seed": 1},
                "base": {"model": "ollama/qwen3", "api_base": "http://gpu:11434"},
                "vectors": {"model": "ollama/nomic", "type": "embedding", "dimensions": 256},
                "vectors-hot": {"model": "ollama/nomic", "type": "embedding", "temperature": 0},
                "base-in-params": {"model": "ollama/qwen3", "params": {"api_base": "http://gpu:11434"}},
            },
        ))
    assert _fix(report, "models.top-p.top_p") == (
        "remove `top_p:`; it is not supported: a chat model takes only reasoning_effort, supports_reasoning, temperature, max_tokens under `params:`"
    )
    assert _fix(report, "models.seed.seed").startswith("remove `seed:`; it is not supported")
    assert _fix(report, "models.base.api_base").startswith("remove `api_base:`; a base URL is not a model setting: set it in the environment")
    assert "OLLAMA_API_BASE" in _fix(report, "models.base.api_base")
    assert _fix(report, "models.vectors.dimensions") == "move it under `params:`:\nparams:\n  dimensions: 256"
    assert _fix(report, "models.vectors-hot.temperature") == (
        "remove `temperature:`; it is not supported: an embedding model takes only dimensions under `params:`"
    )
    assert "`api_base:` is not a param: set it in the environment" in _fix(report, "models.base-in-params")
    # What a `move it under params:` fix suggests then passes.
    moved = check_file(_write(tmp_path, "models", {"vectors": {"model": "ollama/nomic", "type": "embedding", "params": {"dimensions": 256}}}))
    assert moved.problems == []


def test_a2a_fixes_suit_an_a2a_agent(tmp_path):
    report = check_file(_write(tmp_path, "a2a_agents", {"a": {"timeout_sec": 0}}))
    assert _fix(report, "a2a_agents.a.url") == "add `url: http://localhost:9999` to a2a_agents.a"
    assert _fix(report, "a2a_agents.a.timeout_sec") == "set `timeout_sec:` to more than 0"
    # A `ge` bound keeps its "or more".
    evaluations = _registry_fixes("evaluations", {"e": {"language_models": ["m"], "datasets": ["d"], "batch_size": 0}})
    assert evaluations["evaluations.e.batch_size"] == "set `batch_size:` to 1 or more"
    environments = _registry_fixes("environments", {"e": {"docker_image": "x", "build_timeout_sec": 0}})
    assert environments["environments.e.build_timeout_sec"] == "set `build_timeout_sec:` to more than 0"


def _registry_fixes(section, entries):
    from openarena.config import check_registry

    return {p.where: p.fix for p in check_registry(section, entries).problems}


def test_provider_settings_the_provider_refuses_to_load_without(configs):
    ds = yaml.safe_load((configs / "datasets.yaml").read_text())["datasets"]["gsm8k-5"]
    templates = {k: v for k, v in ds["config"].items() if k.endswith(("_template", "_schema"))}
    base = {"generator": {}, "reward": "exact-match"}
    report = check_file(
        _write(
            configs,
            "datasets",
            {
                "bt": {"type": "braintrust", "config": templates, **base},
                "bt-ok": {"type": "braintrust", "config": {**templates, "project_id": "p1", "dataset_name": "qa"}, **base},
                "ml": {"type": "mlflow", "config": templates, **base},
                "ml-ok": {"type": "mlflow", "config": {**templates, "dataset_id": "d-1"}, **base},
                "dd": {"type": "datadog", "config": templates, **base},
                "dd-ok": {"type": "datadog", "config": {**templates, "dataset_name": "qa", "project_name": "sky", "version": 2}, **base},
            },
        ))
    assert _problems(report) == {
        ("error", "datasets.bt.config.project"),
        ("error", "datasets.bt.config.dataset_name"),
        ("error", "datasets.ml.config.name"),
        ("error", "datasets.dd.config.dataset_name"),
    }
    assert _message(report, "datasets.bt.config.project") == "the braintrust provider needs `project` or `project_id`"
    assert _fix(report, "datasets.bt.config.dataset_name") == "add `dataset_name: <dataset name>` under datasets.bt.config"
    assert _message(report, "datasets.ml.config.name") == "the mlflow provider needs `name` or `dataset_id`"
    assert _fix(report, "datasets.ml.config.name") == "add `name: <dataset name>` under datasets.ml.config"


def test_rewards_that_cannot_be_built_without_a_setting(configs):
    report = check_file(
        _write(
            configs,
            "rewards",
            {
                "rubrics": {"type": "rubrics_as_judge", "config": {"language_model": "qwen25"}},
                "rubric-typo": {"type": "rubrics_as_judge", "config": {"language_model": "qwen25", "rubric": ["ok"]}},
                "panel": {"type": "multi_judge_panel", "config": {"panel_language_models": []}},
                "panel-ok": {"type": "multi_judge_panel", "config": {"panel_language_models": ["qwen25"], "smart_language_model": "gpt-4o-mini"}},
            },
        ))
    assert _problems(report) == {
        ("error", "rewards.rubrics.config.rubrics"),
        ("error", "rewards.rubric-typo.config.rubric"),  # said once, as the rename
        ("error", "rewards.panel.config.panel_language_models"),
        ("error", "rewards.panel.config.smart_language_model"),
    }
    assert _message(report, "rewards.rubrics.config.rubrics") == "rubrics_as_judge needs `rubrics`: the criteria it grades"
    assert "rubrics:\n    - The final answer is correct" in _fix(report, "rewards.rubrics.config.rubrics")
    assert _fix(report, "rewards.panel.config.smart_language_model") == (
        "add `smart_language_model: <a models key>` under rewards.panel.config"
    )
    assert "panel_language_models: [<a models key>" in _fix(report, "rewards.panel.config.panel_language_models")


def test_reduction_only_where_the_reward_takes_it(configs):
    from openarena import rewards

    report = check_file(
        _write(
            configs,
            "rewards",
            {
                "judge": {"type": "lm_as_judge", "config": {"language_model": "qwen25", "reduction": "mean"}},
                **{
                    t: {"type": t, "config": {"reduction": "mean"}}
                    for t in ("exact_match", "cosine_similarity", "answer_accuracy", "retrieval_recall", "tool_calls_accuracy", "harbor_verifier")
                },
                "top-judge": {"type": "lm_as_judge", "reduction": "mean", "config": {"language_model": "qwen25"}},
                "top-exact": {"type": "exact_match", "reduction": "mean"},
            },
        ))
    deterministic = {"exact_match", "cosine_similarity", "answer_accuracy", "retrieval_recall", "tool_calls_accuracy", "harbor_verifier"}
    assert _problems(report) == {
        *{("error", f"rewards.{t}.config.reduction") for t in deterministic},
        ("error", "rewards.top-judge.reduction"),
        ("error", "rewards.top-exact.reduction"),
    }
    assert _message(report, "rewards.exact_match.config.reduction") == "exact_match does not take `reduction`"
    assert _fix(report, "rewards.top-judge.reduction") == "move it under `config:`:\nconfig:\n  reduction: 'mean'"
    assert _fix(report, "rewards.top-exact.reduction") == "remove `reduction:`; exact_match does not take it"
    # Every reward whose constructor takes `reduction` still may set it.
    import inspect

    from openarena.config.check import _accepted

    for name, cls in rewards._REWARD_TYPES.items():
        assert ("reduction" in _accepted(name)) == ("reduction" in inspect.signature(cls.__init__).parameters)


def test_agent_as_judge_is_refused_with_what_to_use_instead(configs):
    report = check_file(_write(configs, "rewards", {"agent": {"type": "agent_as_judge", "config": {"language_model": "qwen25"}}}))
    assert _problems(report) == {("error", "rewards.agent.type")}
    assert "needs `tools`, which an entry cannot give" in _message(report, "rewards.agent.type")
    fix = _fix(report, "rewards.agent.type")
    assert "`rlm_as_judge`" in fix and "`deep_agent_as_judge`" in fix and "`messages`" in fix


def test_harbor_tasks_refuse_what_task_folders_ignore(configs):
    ds = yaml.safe_load((configs / "datasets.yaml").read_text())["datasets"]
    tasks = ds["hello-tasks"]
    report = check_file(
        _write(
            configs,
            "datasets",
            {
                **ds,
                "tasks-extra": {**tasks, "harbor": {**tasks["harbor"], "answer_file": "/app/answer.txt", "instructions": "Be brief."}},
                "tasks-blank": {**tasks, "harbor": {**tasks["harbor"], "instructions": "  "}},
            },
        ))
    assert _problems(report) == {("error", "datasets.tasks-extra.harbor.answer_file"), ("error", "datasets.tasks-extra.harbor.instructions")}
    assert "leaves the answer empty" in _message(report, "datasets.tasks-extra.harbor.answer_file")
    assert _fix(report, "datasets.tasks-extra.harbor.instructions").startswith("remove `instructions:` from datasets.tasks-extra.harbor;")
    # A dataset over rows still takes both (the template's `gsm8k-terminal`).
    assert not any(p.where.startswith("datasets.gsm8k-terminal") for p in report.problems)


def test_not_validated_whole_names_the_actual_file(tmp_path):
    folder = tmp_path / "elsewhere"
    init(tmp_path / "ws")
    shutil.copytree(tmp_path / "ws" / "configs", folder)
    models = yaml.safe_load((folder / "models.yaml").read_text())["models"]
    models["qwen25"]["temprature"] = 0
    _write(folder, "models", models)
    report = check_file(folder / "evaluations.yaml")
    warning = next(p for p in report.warnings if "not validated whole" in p.message)
    assert warning.fix == f"fix that registry first: `openarena check {folder / 'models.yaml'}`"
    # Registries held in memory have no file to name.
    from openarena.config import check_registry

    held = check_registry(
        "evaluations",
        {"e": {"language_models": ["qwen25"], "datasets": ["gsm8k-5"]}},
        registries={s: yaml.safe_load((folder / f"{s}.yaml").read_text())[s] for s in ("models", "datasets", "rewards")},
    )
    assert [p.fix for p in held.warnings if "not validated whole" in p.message] == ["fix the `models` registry first"]


def test_leaderboards_run_validates_the_saved_entry(configs, tmp_path):
    runner = CliRunner()
    _write(
        configs,
        "leaderboards",
        {"bad": {"title": "Bad", "shares": {"reward": -1}, "budgets": [{"metric": "cost", "op": "under", "value": 1}]}},
    )
    result = runner.invoke(cli, ["leaderboards", "run", "bad", "--configs", str(configs), "--state-dir", str(tmp_path / "state")])
    assert result.exit_code == 1, result.output
    assert "the leaderboard 'bad' does not validate" in result.output
    assert "leaderboards.bad.shares" in result.output and "leaderboards.bad.budgets[0].op" in result.output
    assert "fix: set `op:` to one of" in result.output


# -- check applies the rules the run applies (ABC-349) -----------------------------------------------------------------


_ROW = {"type": "local", "config": {"path": "x.jsonl", "input_template": "{}"}, "reward": "exact"}
_REGISTRIES = {
    "models": {"m": {"model": "a/b"}, "vec": {"model": "ollama/nomic", "type": "embedding"}},
    "rewards": {"exact": {"type": "exact_match"}},
    "datasets": {
        "qa": {**_ROW, "generator": {}},
        "qb": {**_ROW, "generator": {}},
        "bots": {**_ROW, "a2a": {}},
        "passages": {**_ROW, "embedding": {"k": 1}},
        "no-reward": {key: value for key, value in _ROW.items() if key != "reward"} | {"generator": {}},
    },
    "a2a_agents": {"bot": {"url": "http://agent.example/"}},
}


def _evaluation(**fields):
    from openarena.config import check_registry

    return check_registry("evaluations", {"e": {"language_models": ["m"], "datasets": ["qa"], **fields}}, registries=_REGISTRIES)


def test_a_name_has_one_length_rule_for_check_and_the_run():
    from pydantic import TypeAdapter

    from openarena.config import check_registry
    from openarena.config.entries import Name

    for name, accepted in (("x" * 128, True), ("x" * 129, False), ("a\n", False)):
        report = check_registry("models", {name: {"model": "a/b"}})
        assert (not report.errors) is accepted, name
        # The run refuses what `check` refuses: `Name` is the one rule.
        try:
            TypeAdapter(Name).validate_python(name)
            assert accepted
        except ValueError:
            assert not accepted
    assert check_registry("models", {b"abc": {"model": "a/b"}}).errors  # a key that is not text is not a name



def test_an_evaluation_naming_a_dataset_or_a_model_twice_is_refused():
    assert not _evaluation(datasets=["qa", "qb"], language_models=["m"]).errors
    report = _evaluation(datasets=["qa", "qb", "qa"])
    assert [(p.where, "`datasets:` lists 'qa' more than once" in p.message) for p in report.errors] == [("evaluations.e", True)]
    assert "remove the repeats" in report.errors[0].fix
    report = _evaluation(language_models=["m", "m"], datasets=["qa", "qa"])
    assert "`language_models:` lists 'm' more than once; `datasets:` lists 'qa' more than once" in report.errors[0].message


def test_an_evaluation_key_is_a_name_regression():
    """Already true before ABC-349 (every registry's keys go through the name rule); kept so it stays true.

    The run makes the key a folder name: `..` or a path never reaches it."""
    from openarena.config import check_registry

    for key in ("..", "../x", "a/b"):
        report = check_registry("evaluations", {key: {"language_models": ["m"], "datasets": ["qa"]}}, registries=_REGISTRIES)
        assert [p.where for p in report.errors] == [f"evaluations.{key}"], key


@pytest.mark.parametrize(
    ("fields", "message", "fix"),
    [
        ({"datasets": ["qa", "bots"]}, "cannot share a run", "split it in two evaluations"),
        ({"datasets": ["qa", "passages"]}, "cannot share a run", "split it in two evaluations"),
        ({"language_models": ["vec"]}, "this sweep needs", "list only models of the type the datasets need"),
        ({"datasets": ["no-reward"]}, "has no `reward:`", "set `reward:` on that dataset"),
    ],
)
def test_what_only_shows_validated_whole_says_how_to_fix_it(fields, message, fix):
    (problem,) = _evaluation(**fields).errors
    assert message in problem.message and problem.fix.startswith(fix)


@pytest.mark.parametrize(
    "overrides",
    [
        {"datasets": ["qa", "bots"]},
        {"datasets": ["qa", "passages"]},
        {"language_models": ["vec"]},
        {"datasets": ["no-reward"]},
    ],
)
def test_the_fix_of_a_whole_error_travels_with_the_error(overrides):
    """The hint is set where the error is raised, so rewording the message cannot lose it."""
    from pydantic import ValidationError

    from openarena.config import Config
    from openarena.config.check import gather
    from openarena.config.errors import Invalid

    entry = {"language_models": ["m"], "datasets": ["qa"], **overrides}
    with pytest.raises(ValidationError) as caught:
        Config.model_validate(gather({**_REGISTRIES, "evaluations": {"e": entry}}, "e"))
    (error,) = [e for e in caught.value.errors() if not e["loc"] or e["loc"][0] == "evaluation"]
    cause = error["ctx"]["error"]
    assert isinstance(cause, Invalid) and cause.fix


def test_the_rename_suggested_for_a_key_that_is_not_text_is_quoted():
    """`1:` or a date is a number or a date to YAML: the suggestion is the quoted text, which reads as a name."""
    import datetime

    from openarena.config import check_registry

    for key, quoted in ((1, '"1"'), (datetime.date(2026, 1, 5), '"2026-01-05"')):
        (problem,) = check_registry("models", {key: {"model": "a/b"}}).errors
        assert f"e.g. `{quoted}:`" in problem.fix
        assert yaml.safe_load(f"{quoted}: x") == {quoted.strip('"'): "x"}


@pytest.mark.parametrize("name", ["pass_at_k", "pass_hat_k", "gap_k", "PassAtK"])
def test_a_sampled_metrics_k_is_a_whole_number_of_at_least_one(name):
    from openarena.config import check_registry

    dataset = {"type": "local", "config": {"path": "x"}, "generator": {}, "reward": "r"}
    for section, entry in (("datasets", dataset), ("evaluations", {"language_models": ["m"], "datasets": ["qa"]})):
        where = f"{section}.d.metrics"

        def report(k):
            return check_registry(section, {"d": {**entry, "metrics": [{"class": name, "k": k}]}}, registries=_REGISTRIES)

        assert where not in [p.where for p in report(2).errors]
        for k in (0, -1, 1.5, "two", True, None):
            wrong = report(k)
            assert _message(wrong, where) == f"`k` of `{name}` must be a whole number, 1 or more, not {k!r}", k
            assert _fix(wrong, where) == "write `k:` as a whole number, 1 or more, e.g. `k: 2`"


@pytest.mark.parametrize(
    "wrong, key",
    [({"class": "cost", "direction": "up"}, "direction"), ({"class": "cost", "alias": 3}, "alias"), ({"class": "cost", "objective": "maybe"}, "objective"), ({"alias": "usd"}, "class")],
    ids=["direction", "alias", "objective", "no class"],
)
@pytest.mark.parametrize("section, entry", [("datasets", {"type": "local", "config": {"path": "x"}, "reward": "r"}), ("evaluations", {"language_models": ["m"], "datasets": ["qa"]})])
def test_a_wrong_metric_is_told_from_the_others_by_its_place(section, entry, wrong, key):
    from openarena.config import check_registry

    report = check_registry(section, {"d": {**entry, "metrics": ["total_tokens", {"class": "avg_latency"}, wrong]}}, registries=_REGISTRIES)
    assert [p.where for p in report.errors if ".metrics" in p.where] == [f"{section}.d.metrics[2].{key}"]


def test_a_metrics_unit_is_a_short_text_and_its_range_two_numbers():
    from openarena.config import check_registry

    dataset = {"type": "local", "config": {"path": "x"}, "generator": {}, "reward": "r"}
    for section, entry in (("datasets", dataset), ("evaluations", {"language_models": ["m"], "datasets": ["qa"]})):
        where = f"{section}.d.metrics[2]"

        def report(**said):
            return check_registry(section, {"d": {**entry, "metrics": ["total_tokens", {"class": "avg_latency", "unit": "s"}, {"class": "cost", **said}]}}, registries=_REGISTRIES)

        for said in ({"unit": "turns", "range": [0, 100]}, {"unit": "tokens/second"}, {"unit": "x" * 24}, {"unit": f"  {'x' * 24}\n"}, {"range": [-1.5, 1.5]}, {"unit": None, "range": None}):
            assert not [p for p in report(**said).errors if p.where.startswith(where)], said
        for value in (100, "0-100", [0], [0, 50, 100], [100, 0], [1, 1], [0, "100"], [False, True], [0, float("inf")], [0, float("nan")], {"min": 0}):
            wrong = report(range=value)
            assert _message(wrong, f"{where}.range") == f"`range` must be two numbers, the lowest then the highest, not {value!r}", value
            assert _fix(wrong, f"{where}.range") == "write `range:` as the lowest and the highest value the metric can take, e.g. `range: [0, 100]`"
        for value in (100, True, ["turns"], "", "  ", "turns\nto win", "turns\u2028to win", "turns\tto win", "turns\x1b[31m", "x" * 25, "x" * 10_000):
            wrong = report(unit=value)
            assert _message(wrong, f"{where}.unit") == "`unit` must be printable text on one line, 1 to 24 characters", value
            assert _fix(wrong, f"{where}.unit") == "write what the value counts, e.g. `unit: turns`, or take `unit:` out"


def test_a_metrics_unit_is_read_without_the_spaces_around_it():
    from openarena.config import MetricEntry

    assert MetricEntry.model_validate({"class": "cost", "unit": " ms/token \n"}).scale == {"unit": "ms/token"}


def test_a_folder_datasets_media_is_checked_where_the_check_reads_files(tmp_path):
    from openarena.config import check_registry

    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "1.json").write_text('{"q": "?", "image": "gone.png"}')
    entry = {
        "type": "folder",
        "config": {"path": str(photos), "input_template": '{"messages": [{"role": "user", "content": [{{ image | as_image | tojson }}]}]}'},
        "generator": {},
        "reward": "r",
    }
    _write(tmp_path / "configs", "rewards", {"r": {"type": "exact_match"}})
    path = _write(tmp_path / "configs", "datasets", {"d": entry})
    report = check_file(path)
    assert _message(report, "datasets.d.config.path").startswith("row 1 (1.json): ") and "gone.png" in _message(report, "datasets.d.config.path")
    assert ("error", "datasets.d.config.path") in _problems(report)
    # In memory, as the app holds a registry, no file is read.
    assert not check_registry("datasets", {"d": entry}).errors
    (photos / "gone.png").write_bytes(b"x")
    assert not check_file(path).errors
    # A folder that is not where the check runs is not this check's to report.
    assert not check_file(_write(tmp_path / "configs", "datasets", {"d": {**entry, "config": {**entry["config"], "path": "nowhere"}}})).errors
