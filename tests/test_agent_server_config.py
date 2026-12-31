# License Apache 2.0: (c) 2026 Atena-Reply

"""`agent_servers:` in the registries and in a run's config: the entry, the variants it makes, and what is refused."""

import pytest
from click.testing import CliRunner

from openarena.cli.main import cli
from openarena.config import Config
from openarena.config.check import check_folder, check_registry
from openarena.config.files import gather

AGENT = {"url": "http://agent.example", "assistant_id": "agent"}
ROWS = {"path": "rows.jsonl", "input_template": '{"question": {{ q | tojson }}}', "output_template": '{"answer": {{ a | tojson }}}'}
DATASET = {"type": "local", "config": ROWS, "reward": "exact"}


def _found(**over) -> dict:
    """The registries of a folder with one dataset of questions, two agent servers and two models."""
    found = {
        "models": {
            "mini": {"model": "openai/gpt-5-mini"},
            "nano": {"model": "openai/gpt-5-nano", "params": {"temperature": 0}},
        },
        "rewards": {"exact": {"type": "exact_match", "direction": "max"}},
        "datasets": {"questions": DATASET},
        "agent_servers": {"helpdesk": dict(AGENT), "other": dict(AGENT), "unused": dict(AGENT)},
        "evaluations": {"e": {"datasets": ["questions"], "language_models": ["mini", "nano"], "agent_servers": ["helpdesk", "other"]}},
    }
    for section, entries in over.items():
        found[section] = {**found.get(section, {}), **entries}
    return found


def _config(**over) -> Config:
    return Config.model_validate(gather(_found(**over), "e"))


def _refused(**over) -> list:
    """The errors `check` reports for the evaluation, which validates it as a run does."""
    found = _found(**over)
    return check_registry("evaluations", found["evaluations"], registries=found).errors


def test_each_dataset_is_answered_once_by_each_agent_server():
    cfg = _config()
    assert cfg.variants() == [("questions.helpdesk", "questions", "helpdesk"), ("questions.other", "questions", "other")]
    assert cfg.agent_server_connection("helpdesk") == {
        **AGENT, "headers": {}, "model_field": "model", "models": {}, "timeout_sec": 300,
    }


def test_without_agent_servers_the_variants_are_the_datasets_and_the_run_config_is_as_before():
    found = _found(evaluations={"e": {"datasets": ["questions"], "language_models": ["mini"]}})
    raw = gather(found, "e")
    assert "agent_servers" not in raw
    assert Config.model_validate(raw).variants() == [("questions", "questions", None)]


def test_a_run_config_keeps_only_the_agent_servers_its_evaluation_names():
    assert sorted(gather(_found(), "e")["agent_servers"]) == ["helpdesk", "other"]


def test_a_reward_reads_the_answer_without_the_agent_s_steps():
    cfg = _config()
    assert "out_mask" not in cfg.reward_spec("questions")
    assert cfg.reward_spec("questions", agent_server=True)["out_mask"] == ["messages"]


@pytest.mark.parametrize(
    ("over", "said", "fix"),
    [
        ({"evaluations": {"e": {"datasets": ["questions"], "language_models": ["mini"], "agent_servers": ["gone"]}}},
         "'gone' is not in `agent_servers`", "gone"),
        ({"datasets": {"questions": {**DATASET, "agent": {"mcp_servers": ["sandbox"]}}},
          "mcp_servers": {"sandbox": {"transport": "stdio", "command": "python"}}},
         "`agent:`", "split"),
        ({"datasets": {"questions": {**DATASET, "a2a": {}}}},
         "`a2a:`", "split"),
        ({"datasets": {"questions": {**DATASET, "generator": {"prompt_template": "x"}}}},
         "`prompt_template`", "instructions"),
        ({"datasets": {"questions": {**DATASET, "generator": {"prompt_variables": {"a": "b"}, "examples": []}}}},
         "`examples`, `prompt_variables`", "instructions"),
        ({"agent_servers": {"helpdesk": {**AGENT, "models": {"mini": "one", "nano": "one"}}}},
         "'mini' and 'nano'", "models"),
    ],
)
def test_what_cannot_be_compared_is_refused_with_its_fix(over, said, fix):
    errors = _refused(**over)
    assert errors, "nothing was refused"
    assert said in errors[0].message
    assert fix in errors[0].fix
    with pytest.raises(ValueError, match="(?s).*"):
        _config(**over)


def test_a_variant_named_like_a_dataset_of_the_registry_is_refused():
    # `check` and the run read one dataset each way: the registry holds it, the evaluation does not select it.
    taken = {"questions.helpdesk": DATASET}
    errors = _refused(datasets=taken)
    assert "questions.helpdesk" in errors[0].message and "rename" in errors[0].fix


def test_two_pairs_that_make_one_variant_name_are_refused():
    dataset = DATASET
    errors = _refused(
        datasets={"a.b": dataset, "a": dataset},
        agent_servers={"c": AGENT, "b.c": AGENT},
        evaluations={"e": {"datasets": ["a.b", "a"], "language_models": ["mini"], "agent_servers": ["c", "b.c"]}},
    )
    assert "a.b.c" in errors[0].message


def test_a_variant_name_over_128_characters_is_refused():
    name = "q" * 125
    errors = _refused(
        datasets={name: DATASET},
        evaluations={"e": {"datasets": [name], "language_models": ["mini"], "agent_servers": ["helpdesk"]}},
    )
    assert "128" in errors[0].message


@pytest.mark.parametrize(
    ("entry", "where"),
    [
        ({**AGENT, "url": "agent.example"}, "agent_servers.helpdesk.url"),
        ({"url": "http://agent.example"}, "agent_servers.helpdesk.assistant_id"),
        ({**AGENT, "graph": "x"}, "agent_servers.helpdesk.graph"),
        ({**AGENT, "timeout_sec": 14401}, "agent_servers.helpdesk.timeout_sec"),
        ({**AGENT, "timeout_sec": float("inf")}, "agent_servers.helpdesk.timeout_sec"),
    ],
)
def test_check_reads_an_agent_server_entry_strictly(entry, where):
    assert [p.where for p in check_registry("agent_servers", {"helpdesk": entry}).errors] == [where]


def test_check_warns_of_a_mapped_model_that_is_no_model_and_of_params_that_are_not_sent():
    found = _found(agent_servers={"helpdesk": {**AGENT, "models": {"mimi": "x"}}})
    entry = check_registry("agent_servers", {"helpdesk": found["agent_servers"]["helpdesk"]}, registries=found)
    assert [p.where for p in entry.warnings] == ["agent_servers.helpdesk.models.mimi"]
    evaluation = check_registry("evaluations", found["evaluations"], registries=found)
    assert evaluation.errors == []
    assert any("nano" in p.message and "params" in p.message for p in evaluation.warnings)


def test_a_leaderboard_may_name_a_variant():
    board = {"b": {"title": "B", "datasets": ["questions.helpdesk", "questions.gone"]}}
    report = check_registry("leaderboards", board, registries=_found())
    assert [p.where for p in report.warnings] == ["leaderboards.b.datasets[1]"]


def test_push_keeps_an_evaluation_with_agent_servers_in_the_folder():
    from openarena import sync

    saved = _found()["evaluations"]
    plan = sync.plan("evaluations", {**saved, "plain": {"datasets": ["questions"], "language_models": ["mini"], "agent_servers": []}}, {})
    assert list(plan.add) == ["plain"] and "agent_servers" not in plan.add["plain"]
    assert "agent_servers" in plan.refused["e"]


def test_the_cli_lists_agent_servers_from_the_folder_only(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "agent_servers.yaml").write_text("agent_servers:\n  helpdesk: {url: 'http://agent.example', assistant_id: agent}\n")
    listed = CliRunner().invoke(cli, ["agent-servers", "list", "--configs", str(configs)])
    assert listed.exit_code == 0 and "helpdesk" in listed.output and "http://agent.example" in listed.output
    remote = CliRunner().invoke(cli, ["agent-servers", "list", "--remote"])
    assert remote.exit_code == 2 and "platform" in remote.output


def test_check_lists_a_model_entry_it_cannot_read_beside_agent_servers(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text("models:\n  mini: openai/gpt-5-mini\n")
    (configs / "agent_servers.yaml").write_text("agent_servers:\n  helpdesk: {url: 'http://agent.example', assistant_id: agent}\n")
    (configs / "evaluations.yaml").write_text("evaluations:\n  e: {datasets: [q], language_models: [mini], agent_servers: [helpdesk]}\n")
    reports = check_folder(configs)
    assert any(p.where.startswith("models.mini") for r in reports for p in r.errors)
