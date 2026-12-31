# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena init`, `evaluations run` and `leaderboards run`: the templates it writes are a config the engine accepts, and the commands read them."""

import json
import os
import re

import pytest
import yaml
from click.testing import CliRunner

from openarena.cli.main import cli, init, templates
from openarena.config import Config
from openarena.config.files import evaluation_config


def _read(dest, section):
    return yaml.safe_load((dest / "configs" / f"{section}.yaml").read_text())[section]


@pytest.mark.parametrize("template", templates())
def test_every_saved_evaluation_validates(tmp_path, template):
    init(tmp_path, template=template)
    registries = {s: _read(tmp_path, s) for s in ("models", "rewards", "datasets", "mcp_servers", "a2a_agents", "environments")}
    for name, evaluation in _read(tmp_path, "evaluations").items():
        Config.model_validate({"evaluation": {"name": name, **evaluation}, **registries})


def test_refuses_to_overwrite_without_force(tmp_path):
    init(tmp_path)
    (tmp_path / "configs" / "models.yaml").write_text("models: {}\n")
    with pytest.raises(FileExistsError, match="configs/models.yaml"):
        init(tmp_path)
    assert (tmp_path / "configs" / "models.yaml").read_text() == "models: {}\n"
    init(tmp_path, force=True)
    assert "qwen25" in _read(tmp_path, "models")


def test_cli(tmp_path):
    runner = CliRunner()
    dest = str(tmp_path / "arena")
    ok = runner.invoke(cli, ["init", dest])
    assert ok.exit_code == 0, ok.output
    assert "gsm8k-5" in ok.output
    again = runner.invoke(cli, ["init", dest])
    assert again.exit_code == 1 and "--force" in again.output
    assert runner.invoke(cli, ["init", dest, "--force"]).exit_code == 0
    assert runner.invoke(cli, ["init", str(tmp_path / "other"), "--template", "nope"]).exit_code == 2


def test_init_writes_a_workspace(tmp_path):
    """configs/, a Harbor task the `harbor_tasks` dataset runs, and the build context of the environment it names."""
    init(tmp_path)
    task = tmp_path / "tasks" / "hello-world"
    for path in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh", "solution/solve.sh"):
        assert (task / path).is_file(), path
    assert os.access(task / "tests" / "test.sh", os.X_OK) and os.access(task / "solution" / "solve.sh", os.X_OK)
    assert (tmp_path / "environments" / "python" / "environment" / "requirements.txt").is_file()
    assert _read(tmp_path, "datasets")["hello-tasks"]["config"]["path"] == "tasks"
    assert "python" in _read(tmp_path, "environments")
    # What is optional is there to read, commented: an empty registry still says how to fill it.
    assert _read(tmp_path, "mcp_servers") == {} and "# fetch:" in (tmp_path / "configs" / "mcp_servers.yaml").read_text()
    assert _read(tmp_path, "a2a_agents") == {}


def test_a_harbor_tasks_run_takes_the_task_folders(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        return {"meta": {"models": ["gpt-4o-mini"], "datasets": [], "metrics": []}, "rows": []}

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    state = tmp_path / "state"
    ok = CliRunner().invoke(cli, ["evaluations", "run", "harbor", "--configs", str(tmp_path / "configs"), "--state-dir", str(state)])
    assert ok.exit_code == 0, ok.output
    assert (state / "harbor" / "tasks" / "hello-world" / "task.toml").is_file()
    assert (state / "harbor" / "environments" / "python" / "environment" / "requirements.txt").is_file()


def test_evaluation_config_takes_what_the_evaluation_names(tmp_path):
    init(tmp_path)
    raw = evaluation_config(tmp_path / "configs", "smoke")
    assert raw["evaluation"]["name"] == "smoke"
    assert list(raw["datasets"]) == ["gsm8k-5"]
    assert list(raw["rewards"]) == ["exact-match"]
    Config.model_validate(raw)
    with pytest.raises(KeyError, match="smoke"):
        evaluation_config(tmp_path / "configs", "nope")


def test_run_by_name(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    seen = {}

    async def fake_sweep(config_path, **kwargs):
        seen["config"] = Config.load(config_path)
        seen.update(kwargs)
        return {
            "meta": {"models": ["qwen25"], "datasets": ["gsm8k-5"], "metrics": ["reward"]},
            "rows": [{"model": "qwen25", "dataset": "gsm8k-5", "metric": "reward", "value": 0.75}],
        }

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    runner = CliRunner()
    ok = runner.invoke(cli, ["evaluations", "run", "smoke", "--configs", str(configs), "--state-dir", str(state)])
    assert ok.exit_code == 0, ok.output
    assert "0.7500" in ok.output
    assert seen["config"].evaluation.name == "smoke"
    assert seen["state_dir"] == state / "smoke"
    assert (state / "smoke" / "config.yaml").is_file()
    assert json.loads((state / "smoke" / "result.json").read_text())["rows"][0]["value"] == 0.75

    unknown = runner.invoke(cli, ["evaluations", "run", "nope", "--configs", str(configs)])
    assert unknown.exit_code == 1 and "smoke" in unknown.output


def _workspace(tmp_path, datasets):
    """A configs folder of one model, one reward, the given `datasets.yaml` text and an evaluation `e` on `base` and `copy`."""
    configs = tmp_path / "configs"
    configs.mkdir(exist_ok=True)
    files = {
        "models": "models:\n  m: {model: ollama/qwen3}\n",
        "rewards": "rewards:\n  exact: {type: exact_match}\n",
        "datasets": datasets,
        "evaluations": "evaluations:\n  e: {language_models: [m], datasets: [base, copy]}\n",
    }
    for section, text in files.items():
        (configs / f"{section}.yaml").write_text(text)
    return configs


_BASE = (
    "datasets:\n  base: &base\n    type: local\n    reward: exact\n"
    "    config: {path: rows.jsonl, input_template: '{\"q\": 1}'}\n"
)


def test_a_run_reads_a_merge_key_and_says_in_a_sentence_when_a_file_does_not_read(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        return {"meta": {"models": ["m"], "datasets": [], "metrics": []}, "rows": []}

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)

    def run(configs):
        return CliRunner().invoke(cli, ["evaluations", "run", "e", "--configs", str(configs), "--state-dir", str(tmp_path / "state")])

    merged = run(_workspace(tmp_path, _BASE + "  copy:\n    <<: *base\n"))
    assert merged.exit_code == 0, merged.output
    assert set(yaml.safe_load((tmp_path / "state" / "e" / "config.yaml").read_text())["datasets"]) == {"base", "copy"}

    # A key written twice, and a syntax error, are what `openarena check` says: the file, the line, the fix; no traceback.
    for bad, said in ((_BASE + "  copy:\n    type: local\n    type: local\n", "'type' is written twice"), (_BASE + "  copy: [\n", "not valid YAML")):
        out = run(_workspace(tmp_path, bad))
        assert out.exit_code == 1 and isinstance(out.exception, SystemExit), out.output
        assert "datasets.yaml" in out.output and "line " in out.output and said in out.output and "Traceback" not in out.output


def test_a_harbor_run_takes_its_environments_folder(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        return {"meta": {"models": ["m"], "datasets": ["tasks"], "metrics": ["reward"]}, "rows": []}

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    configs, state = tmp_path / "configs", tmp_path / "state"
    configs.mkdir()
    registries = {
        "models": {"m": {"model": "ollama/qwen3"}},
        "rewards": {"judge": {"type": "lm_as_judge", "config": {"language_model": "m"}}},
        "environments": {"py": {"docker_image": "python:3.12-slim"}},
        "datasets": {"tasks": {"type": "local", "config": {"path": "x.jsonl", "input_template": '{"question": {{ q | tojson }}}'}, "harbor": {"environment": "py"}, "reward": "judge"}},
        "evaluations": {"h": {"language_models": ["m"], "datasets": ["tasks"]}},
    }
    for section, entries in registries.items():
        (configs / f"{section}.yaml").write_text(yaml.safe_dump({section: entries}))
    context = tmp_path / "environments" / "py" / "environment"
    context.mkdir(parents=True)
    (context / "requirements.txt").write_text("numpy\n")

    ok = CliRunner().invoke(cli, ["evaluations", "run", "h", "--configs", str(configs), "--state-dir", str(state)])
    assert ok.exit_code == 0, ok.output
    assert (state / "h" / "environments" / "py" / "environment" / "requirements.txt").read_text() == "numpy\n"


def _result(cells):
    """A `run_sweep` result: `cells` is `{(model, dataset): {metric: value}}`."""
    rows = [
        {"model": m, "dataset": d, "metric": k, "value": v, "direction": "min" if k == "cost" else "max"}
        for (m, d), metrics in cells.items()
        for k, v in metrics.items()
    ]
    return {"meta": {}, "rows": rows}


def _save_run(state, name, cells, models, mtime):
    run = state / name
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"models": {m: {"model": f"ollama/{m}"} for m in models}}))
    (run / "result.json").write_text(json.dumps(_result(cells)))
    os.utime(run / "result.json", (mtime, mtime))


def test_leaderboards_run_prints_shares_that_add_up_to_100(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    (configs / "leaderboards.yaml").write_text(
        yaml.safe_dump({"leaderboards": {"even": {"title": "Even", "datasets": ["gsm8k-5"], "shares": {"reward": 1, "cost": 1, "latency": 1}}}})
    )
    cells = {("a", "gsm8k-5"): {"reward": 0.9, "cost": 2.0, "latency": 3.0}, ("b", "gsm8k-5"): {"reward": 0.6, "cost": 1.0, "latency": 5.0}}
    _save_run(state, "smoke", cells, ["a", "b"], 2_000)
    ok = CliRunner().invoke(cli, ["leaderboards", "run", "even", "--configs", str(configs), "--state-dir", str(state), "--no-eol"])
    assert ok.exit_code == 0, ok.output
    # Three equal thirds: rounding each alone prints 33% three times, 99%; the missing point goes to the first.
    assert "Shares: cost 34%, latency 33%, reward 33%" in ok.output


def test_leaderboards_run(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    # An older run of `a` on gsm8k-5 is replaced by the newer one.
    _save_run(state, "old", {("a", "gsm8k-5"): {"reward": 0.1}}, ["a"], 1_000)
    _save_run(
        state,
        "smoke",
        {
            ("a", "gsm8k-5"): {"reward": 0.9},
            ("b", "gsm8k-5"): {"reward": 0.6},
            ("c", "other"): {"reward": 1.0},
        },
        ["a", "b", "c"],
        2_000,
    )
    runner = CliRunner()
    args = ["--configs", str(configs), "--state-dir", str(state)]
    out = tmp_path / "math.json"
    ok = runner.invoke(cli, ["leaderboards", "run", "math", *args, "--no-eol", "--json", str(out)])
    assert ok.exit_code == 0, ok.output
    ranking = json.loads(out.read_text())
    assert [r["model"] for r in ranking["rows"]] == ["a", "b"]
    assert ranking["rows"][0]["values"]["reward"] == 0.9
    assert ranking["rows"][0]["score"] == 1.0 and ranking["rows"][1]["score"] == pytest.approx(0.05)
    assert ranking["shares"] == {"reward": 100.0}

    # `overall` spans both datasets: nobody is scored on both, so nobody ranks, and each says why.
    ok = runner.invoke(cli, ["leaderboards", "run", "overall", *args, "--no-eol"])
    assert ok.exit_code == 0, ok.output
    assert "not scored on other" in ok.output and "not scored on gsm8k-5" in ok.output

    listed = runner.invoke(cli, ["leaderboards", "list", "--configs", str(configs)])
    assert "overall" in listed.output and "math" in listed.output
    assert "all" in listed.output  # `overall` scopes nothing: every dataset and model
    unknown = runner.invoke(cli, ["leaderboards", "run", "nope", *args])
    assert unknown.exit_code == 1 and "overall" in unknown.output
    empty = runner.invoke(cli, ["leaderboards", "run", "math", "--configs", str(configs), "--state-dir", str(tmp_path / "none")])
    assert empty.exit_code == 1 and "evaluations run" in empty.output


def _fail(state, name, cells):
    """Add to the run `name` a row for each `(model, dataset)` of `cells` as a failed cell writes it: no value, status FAILED."""
    path = state / name / "result.json"
    result = json.loads(path.read_text())
    result["rows"] += [{"model": m, "dataset": d, "metric": "reward", "value": None, "direction": "max", "status": "FAILED"} for m, d in cells]
    path.write_text(json.dumps(result))


def test_a_leaderboard_names_the_models_it_left_out_because_their_cell_failed(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    boards = {"board": {"title": "Board", "models": ["a", "dead", "half"], "datasets": ["gsm8k-5", "other"]}, "narrow": {"title": "Narrow", "datasets": ["gsm8k-5"]}}
    (configs / "leaderboards.yaml").write_text(yaml.safe_dump({"leaderboards": boards}))
    cells = {("a", "gsm8k-5"): {"reward": 0.9}, ("a", "other"): {"reward": 0.5}, ("half", "gsm8k-5"): {"reward": 0.4}}
    _save_run(state, "both", cells, ["a", "dead", "half"], 2_000)
    _fail(state, "both", [("dead", "gsm8k-5"), ("dead", "other"), ("half", "other")])
    args = ["--configs", str(configs), "--state-dir", str(state), "--no-eol"]
    out = tmp_path / "board.json"
    ok = CliRunner().invoke(cli, ["leaderboards", "run", "board", *args, "--json", str(out)])
    assert ok.exit_code == 0, ok.output
    # A model with only failed cells has no row to be skipped from, and a model with one failed cell has a gap: both are said, with why.
    assert "Not ranked dead: failed on gsm8k-5; failed on other" in ok.output and "Not ranked half: failed on other" in ok.output
    ranking = json.loads(out.read_text())
    assert [r["model"] for r in ranking["rows"]] == ["a"] and ranking["skipped"] == ["half", "dead"]
    assert ranking["gaps"]["dead"] == [{"dataset": "gsm8k-5", "missing": None}, {"dataset": "other", "missing": None}]
    # A board that names no model says it too; one that scores none of its models prints the empty table and the lines, as ever.
    assert "Not ranked dead: failed on gsm8k-5" in CliRunner().invoke(cli, ["leaderboards", "run", "narrow", *args]).output
    only_failed = tmp_path / "only-failed"
    _save_run(only_failed, "dead", {}, ["dead"], 3_000)
    _fail(only_failed, "dead", [("dead", "gsm8k-5")])
    none = CliRunner().invoke(cli, ["leaderboards", "run", "board", "--configs", str(configs), "--state-dir", str(only_failed), "--no-eol"])
    assert none.exit_code == 0 and "Not ranked dead: failed on gsm8k-5" in none.output


def test_a_failed_cell_is_named_only_on_a_dataset_the_board_counts(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    boards = {
        "everything": {"title": "Everything"},
        "weighed": {"title": "Weighed", "datasets": ["gsm8k-5", "other"], "dataset_shares": {"other": 0}},
    }
    (configs / "leaderboards.yaml").write_text(yaml.safe_dump({"leaderboards": boards}))
    _save_run(state, "run", {("a", "gsm8k-5"): {"reward": 0.9}}, ["a", "z"], 2_000)
    _fail(state, "run", [("z", "other")])
    runner = CliRunner()
    for name in boards:
        out = tmp_path / f"{name}.json"
        ok = runner.invoke(cli, ["leaderboards", "run", name, "--configs", str(configs), "--state-dir", str(state), "--no-eol", "--json", str(out)])
        # `z` has no cell on a dataset the board ranks on: `other` is no dataset of the scope (nobody scored it, or it weighs 0).
        assert ok.exit_code == 0 and "Not ranked" not in ok.output, ok.output
        ranking = json.loads(out.read_text())
        assert ranking["skipped"] == [] and ranking["gaps"] == {}


def test_a_run_config_that_does_not_read_is_named_by_its_file(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    _save_run(state, "cut", {("a", "gsm8k-5"): {"reward": 0.9}}, ["a"], 2_000)
    (state / "cut" / "config.yaml").write_text("models: {a: [\n")
    ok = CliRunner().invoke(cli, ["leaderboards", "run", "math", "--configs", str(configs), "--state-dir", str(state), "--no-eol"])
    assert ok.exit_code == 1 and "config.yaml" in ok.output and "line " in ok.output and "<unicode string>" not in ok.output



    from openarena.cli.main import _column

    assert _column("score", [0.0, 1.0, 0.125, 2.5]) == ["0.0000", "1.0000", "0.1250", "2.5000"]
    assert _column("days", [365.0, 12345.0]) == ["365", "12,345"]  # a column of whole counts, whole


@pytest.mark.parametrize(
    ("metric", "values", "shown"),
    [
        ("input_tokens", [5333.0, 8265, None], ["5,333", "8,265", "—"]),
        ("output_tokens", [3414.0], ["3,414"]),
        ("cost", [0.18064, 3], ["$0.1806", "$3.0000"]),
        ("sandbox_cost", [0.0117], ["$0.0117"]),
        ("avg_latency", [52.04, 9.5371], ["52.0 s", "9.5 s"]),
        ("p95_ttft_ms", [1509.0635], ["1,509 ms"]),
        # A time, though the name says token: 0.04 s is not 0.
        ("avg_time_to_first_token", [0.0412, None], ["0.04 s", "—"]),
        ("avg_time_to_last_token", [12.5], ["12.50 s"]),
        ("tokens_per_second", [88.7], ["89"]),
        ("reward", [1.0, 0.5], ["1.0000", "0.5000"]),
        ("reward", ["n/a"], ["n/a"]),
    ],
)
def test_one_formatter_per_kind_of_metric(metric, values, shown):
    from openarena.cli.main import _column

    assert _column(metric, values) == shown



def test_a_failed_cell_says_why(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, *, on_event, **kwargs):
        on_event({"event": "dataset_end", "dataset": "gsm8k-5", "errors": {"qwen25": "AuthenticationError: no OPENAI_API_KEY"}})
        return {"meta": {"models": ["qwen25"], "datasets": ["gsm8k-5"], "metrics": ["reward"]}, "rows": []}

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    ok = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state")])
    assert ok.exit_code == 0, ok.output
    assert "qwen25 failed: AuthenticationError: no OPENAI_API_KEY" in " ".join(ok.output.split())


def test_a_model_over_budget_is_named(tmp_path):
    configs, state = tmp_path / "configs", tmp_path / "state"
    init(tmp_path)
    (configs / "leaderboards.yaml").write_text(yaml.safe_dump({"leaderboards": {"cheap": {
        "title": "Cheap", "datasets": ["gsm8k-5"], "budgets": [{"metric": "cost", "op": "lte", "value": 0.05}],
    }}}))
    _save_run(state, "smoke", {("a", "gsm8k-5"): {"reward": 0.9, "cost": 0.2}, ("b", "gsm8k-5"): {"reward": 0.5, "cost": 0.01}}, ["a", "b"], 1_000)
    ok = CliRunner().invoke(cli, ["leaderboards", "run", "cheap", "--configs", str(configs), "--state-dir", str(state), "--no-eol"])
    assert ok.exit_code == 0, ok.output
    assert "Over budget a: cost at most 0.05" in ok.output


def test_init_writes_the_agent_guide_and_skills(tmp_path):
    """Ready for a coding agent: AGENTS.md, CLAUDE.md importing it, and the skills in `.agents/skills/`."""
    from openarena.cli.main import SKILLS

    init(tmp_path)
    # A plain file on every system: a git link in the template ships broken from a Windows checkout.
    assert (tmp_path / "CLAUDE.md").read_text() == "@AGENTS.md\n"
    for path in (".env.template", ".gitignore", "README.md"):
        assert (tmp_path / path).is_file(), path
    copied = sorted(p.name for p in (tmp_path / ".agents" / "skills").iterdir())
    assert copied == sorted(p.name for p in SKILLS.glob("openarena-*")) and len(copied) >= 12
    for name in copied:
        assert (tmp_path / ".agents" / "skills" / name / "SKILL.md").read_text() == (SKILLS / name / "SKILL.md").read_text()
    # Every skill AGENTS.md lists is one the workspace has.
    listed = set(re.findall(r"`(openarena-[a-z0-9-]+)`", (tmp_path / "AGENTS.md").read_text()))
    assert listed == set(copied)


def test_a_run_reads_the_workspace_env(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    seen = {}

    async def fake_sweep(config_path, **kwargs):
        seen["key"] = os.environ.get("ARENA_TEST_KEY")
        seen["kept"] = os.environ.get("ARENA_TEST_KEPT")
        return {"meta": {"models": [], "datasets": [], "metrics": []}, "rows": []}

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    monkeypatch.delenv("ARENA_TEST_KEY", raising=False)
    monkeypatch.setenv("ARENA_TEST_KEPT", "shell")
    init(tmp_path)
    (tmp_path / ".env").write_text("ARENA_TEST_KEY=from-env-file\nARENA_TEST_KEPT=file\n")
    ok = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state")])
    assert ok.exit_code == 0, ok.output
    assert seen == {"key": "from-env-file", "kept": "shell"}  # never over what the shell set
    monkeypatch.delenv("ARENA_TEST_KEY", raising=False)


def test_init_leaves_a_claude_md_already_there_alone(tmp_path):
    """Whatever is at CLAUDE.md, a file or a link leading nowhere, is in the way: nothing is written without --force."""
    (tmp_path / "CLAUDE.md").write_text("my own notes\n")
    with pytest.raises(FileExistsError, match="CLAUDE.md"):
        init(tmp_path)
    assert (tmp_path / "CLAUDE.md").read_text() == "my own notes\n"
    assert not (tmp_path / "AGENTS.md").exists()

    other = tmp_path / "other"
    other.mkdir()
    (other / "CLAUDE.md").symlink_to("nowhere.md")
    with pytest.raises(FileExistsError, match="CLAUDE.md"):
        init(other)
    assert os.readlink(other / "CLAUDE.md") == "nowhere.md"


def test_init_force_replaces_the_old_claude_md_link(tmp_path):
    """A workspace from an older init has CLAUDE.md linked to AGENTS.md: --force replaces the link, AGENTS.md is kept."""
    init(tmp_path)
    guide = (tmp_path / "AGENTS.md").read_text()
    (tmp_path / "CLAUDE.md").unlink()
    (tmp_path / "CLAUDE.md").symlink_to("AGENTS.md")
    init(tmp_path, force=True)
    assert not (tmp_path / "CLAUDE.md").is_symlink()
    assert (tmp_path / "CLAUDE.md").read_text() == "@AGENTS.md\n"
    assert (tmp_path / "AGENTS.md").read_text() == guide


def test_a_character_the_stream_cannot_write_is_a_question_mark_not_a_traceback(monkeypatch):
    import io

    from openarena.cli.main import _printable_streams

    legacy = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("sys.stdout", legacy)
    _printable_streams()
    legacy.write("→ ★")
    legacy.flush()
    assert legacy.buffer.getvalue() == b"? ?"


def test_version_prints_the_installed_one():
    from importlib.metadata import version

    runner = CliRunner()
    ok = runner.invoke(cli, ["--version"])
    assert ok.exit_code == 0, ok.output
    assert ok.output.strip() == f"openarena, version {version('open-arena')}"
    assert "--version" in runner.invoke(cli, ["--help"]).output


def test_ctrl_c_says_the_finished_cells_are_kept_and_exits_130(tmp_path, monkeypatch):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    out = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state")])
    assert out.exit_code == 130, out.output
    assert "Stopped. Finished cells are kept; run the same command to resume." in " ".join(out.output.split())
    assert "Aborted!" not in out.output


@pytest.mark.parametrize(
    ("built", "said"),
    [
        (False, "Stopped before any cell ran; run the same command to start over."),
        (True, "Stopped. Finished cells are kept; run it again without --no-cache to resume."),
    ],
)
def test_ctrl_c_with_no_cache_before_any_cell_ran_says_nothing_is_kept(tmp_path, monkeypatch, built, said):
    import openarena.evaluate as evaluate

    async def fake_sweep(config_path, **kwargs):
        if built:
            kwargs["on_event"]({"event": "cell_build"})
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluate, "run_sweep", fake_sweep)
    init(tmp_path)
    out = CliRunner().invoke(cli, ["evaluations", "run", "smoke", "--configs", str(tmp_path / "configs"), "--state-dir", str(tmp_path / "state"), "--no-cache"])
    assert out.exit_code == 130, out.output
    assert said in " ".join(out.output.split())


def test_a_latency_an_earlier_run_saved_as_zero_is_shown_as_not_measured(capsys):
    from openarena.cli.main import _results

    rows = [{"model": "a", "dataset": "d", "metric": m, "value": v, "status": "COMPLETED"} for m, v in (("reward", 1.0), ("avg_time_to_first_token", 0.0))]
    _results({"meta": {"models": ["a"], "datasets": ["d"], "metrics": ["reward", "avg_time_to_first_token"]}, "rows": rows})
    assert "—" in capsys.readouterr().out


def test_a_run_says_which_cost_may_miss_a_model_call(tmp_path, capsys):
    from openarena.cli.main import _finish

    lines = [("a", "m", "started", None), ("a", "m", "answered", "partial"), ("b", "m", "answered", "calls"), ("c", "whole", "answered", "calls"), ("d", "gone", "failed", "partial")]
    log = tmp_path / "trials.jsonl"
    log.write_text("".join(json.dumps({"trial": t, "dataset": "d", "model": m, "status": s, "usage_source": u}) + "\n" for t, m, s, u in lines) + '{"torn')
    rows = [{"model": m, "dataset": "d", "metric": "cost", "value": 0.5, "status": "COMPLETED"} for m in ("m", "whole")]
    _finish({"meta": {"models": ["m", "whole"], "datasets": ["d"], "metrics": ["cost"]}, "rows": rows}, None, trials=log)
    said = [x for x in capsys.readouterr().out.splitlines() if "at least" in x]
    assert said == ["m × d cost: at least the one shown, 1 trial(s) with a model call that may be missing"]
