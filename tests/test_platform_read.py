# License Apache 2.0: (c) 2026 Atena-Reply

"""What the platform holds, read from the terminal (`<registry> list --remote`, `runs list|show|cancel`, `leaderboards show`),
against a stand-in platform: a local HTTP server that answers what a test tells it, nothing else on the network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from click.testing import CliRunner

from openarena import login, remote
from openarena.cli.main import cli

SECRET = "arena_abc123def456_notarealsecret"


def cell(
    model="m1", dataset="d1", status="succeeded", reward=0.5, usage=None, error=None
):
    return {
        "model": model,
        "dataset": dataset,
        "status": status,
        "reward": reward,
        "usage": usage or {},
        "error": error,
    }


def run(number=1, status="succeeded", cells=None, evaluation="smoke", **extra):
    cells = (
        [cell(usage={"cost": 0.01, "reward_cost": 0.002})] if cells is None else cells
    )
    return {
        "id": f"{evaluation}/{number}",
        "evaluation": evaluation,
        "number": number,
        "status": status,
        "created_at": f"2026-12-1{number}T10:03:00Z",
        "started_at": f"2026-12-1{number}T10:03:05Z",
        "finished_at": f"2026-12-1{number}T10:07:17Z"
        if status not in ("queued", "running")
        else None,
        "elapsed_s": 0,
        "progress": {
            "total": len(cells),
            "done": sum(c["status"] in ("succeeded", "failed") for c in cells),
            "failed": 0,
            "cells": cells,
        },
        **extra,
    }


RESULT = {
    "run_id": "smoke/1",
    "meta": {"models": ["m1"], "datasets": ["d1"], "metrics": ["reward"]},
    "rows": [
        {
            "model": "m1",
            "dataset": "d1",
            "metric": "reward",
            "value": 0.5,
            "status": "SUCCEEDED",
            "direction": "max",
            "on_frontier": True,
        }
    ],
}

RANKING = {
    "leaderboard": "overall",
    "title": "Overall",
    "datasets": ["d1"],
    "shares": {"reward": 100},
    "axes": [{"name": "reward", "direction": "max"}],
    "rows": [
        {
            "rank": 1,
            "model": "m1",
            "score": 0.9,
            "values": {"reward": 0.9},
            "on_frontier": True,
        },
        {
            "rank": 2,
            "model": "m2",
            "score": 0.4,
            "values": {"reward": 0.4},
            "on_frontier": False,
        },
    ],
    "frontier": ["m1"],
    "skipped": ["m3"],
    "gaps": {"m3": [{"dataset": "d1", "missing": None}]},
    "excluded": [],
}

LISTS = {
    "models": [
        {
            "name": "fast",
            "model": "openai/gpt-x",
            "type": "llm",
            "input_price": 1.5,
            "output_price": 6.0,
            "description": "d",
        },
        {
            "name": "local",
            "model": "ollama/q",
            "type": "llm",
            "input_price": None,
            "output_price": None,
        },
    ],
    "rewards": [
        {
            "name": "exact",
            "type": "exact_match",
            "direction": "max",
            "description": "strict",
        }
    ],
    "datasets": [
        {
            "name": "gsm8k",
            "type": "huggingface",
            "reward": "exact",
            "rows": 1319,
            "description": "maths",
        },
        {"name": "mine", "type": "local", "reward": "exact", "rows": None},
    ],
    "mcp-servers": [{"name": "fs", "transport": "stdio", "command": "npx fs"}],
    "a2a-agents": [
        {"name": "bot", "url": "https://bot.example/a2a", "description": "x"}
    ],
    "environments": [
        {
            "name": "py",
            "docker_image": "python:3.12",
            "cpus": 2,
            "memory_mb": 4096,
            "network_mode": "bridge",
        }
    ],
    "evaluations": [
        {
            "name": "smoke",
            "language_models": ["fast", "local"],
            "datasets": ["gsm8k"],
            "description": "quick",
        }
    ],
    "leaderboards": [
        {
            "name": "overall",
            "title": "Overall",
            "datasets": [],
            "models": ["fast"],
            "description": "all",
        },
        {
            "name": "maths",
            "title": "Maths",
            "datasets": [],
            "dataset_tags": {"include": ["math"]},
            "models": [],
        },
    ],
}


class Platform:
    """What the stand-in answers, by `(method, path)` (the path as the platform sees it, without a query), and every request it got."""

    def __init__(self):
        self.routes = {
            ("GET", f"/api/{path}"): (200, rows) for path, rows in LISTS.items()
        }
        self.routes[("GET", "/api/runs")] = (
            200,
            {
                "runs": [
                    run(1),
                    run(2, "running", [cell(status="running", reward=None)]),
                ]
            },
        )
        self.routes[("GET", "/api/evaluations/smoke/runs")] = (200, {"runs": [run(1)]})
        self.routes[("GET", "/api/runs/smoke/1")] = (200, run(1))
        self.routes[("GET", "/api/runs/smoke/1/result")] = (200, RESULT)
        self.routes[("GET", "/api/runs/smoke/2")] = (
            200,
            run(2, "running", [cell(status="running", reward=None)]),
        )
        self.routes[("POST", "/api/runs/smoke/2/cancel")] = (
            200,
            run(2, "cancelled", [cell(status="cancelled", reward=None)]),
        )
        self.routes[("GET", "/api/leaderboards/overall/ranking")] = (200, RANKING)
        self.seen = []  # (method, path, headers)

    def posts(self):
        return [s for s in self.seen if s[0] == "POST"]


@pytest.fixture
def platform(monkeypatch):
    state = Platform()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self, method):
            state.seen.append((method, self.path, dict(self.headers)))
            size = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(size)
            status, body = state.routes.get(
                (method, self.path.split("?")[0]), (404, {"detail": "Not Found"})
            )
            if status == "drop":
                self.connection.close()
                return
            raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                "text/html" if isinstance(body, str) else "application/json",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._answer("GET")

        def do_POST(self):
            self._answer("POST")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("OPENARENA_URL", state.url)
    monkeypatch.setenv("OPENARENA_API_KEY", SECRET)
    monkeypatch.setattr(remote, "PAUSE", 0)
    yield state
    server.shutdown()
    server.server_close()


def invoke(*args, **kwargs):
    return CliRunner().invoke(cli, list(args), **kwargs)


def said(out) -> str:
    return " ".join(out.output.split())


# -- <registry> list --remote ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", list(LISTS))
def test_every_registry_lists_what_the_platform_holds(platform, path):
    out = invoke(path, "list", "--remote")
    assert out.exit_code == 0, out.output
    for entry in LISTS[path]:
        assert entry["name"] in out.output
    assert f"{len(LISTS[path])} " in out.output and "in workspace default of" in said(
        out
    )
    assert platform.seen[0][2]["X-Arena-Workspace"] == "default"
    assert platform.seen[0][2]["Authorization"] == f"Bearer {SECRET}"


def test_models_show_the_prices_that_help_pick_and_datasets_their_rows(platform):
    models = said(invoke("models", "list", "--remote"))
    assert (
        "openai/gpt-x" in models
        and "$1.5" in models
        and "$6" in models
        and "—" in models
    )
    datasets = said(invoke("datasets", "list", "--remote"))
    assert "1,319" in datasets and "huggingface" in datasets


def test_a_tag_scoped_leaderboard_reads_as_its_tags(platform):
    out = invoke("leaderboards", "list", "--remote")
    assert "tagged" in out.output and "math" in out.output and "all" in out.output


def test_the_workspace_is_the_one_chosen_and_json_is_what_the_platform_sent(
    platform, tmp_path
):
    target = tmp_path / "models.json"
    out = invoke(
        "models", "list", "--remote", "--workspace", "research", "--json", str(target)
    )
    assert out.exit_code == 0, out.output
    assert platform.seen[0][2]["X-Arena-Workspace"] == "research"
    assert "in workspace research of" in said(out)
    assert json.loads(target.read_text()) == LISTS["models"]


def test_a_long_row_is_kept_to_a_line(platform, monkeypatch):
    from openarena.cli.main import console

    monkeypatch.setattr(console, "width", 100)
    platform.routes[("GET", "/api/leaderboards")] = (
        200,
        [{"name": "big", "title": "Big", "datasets": [f"d{i}" for i in range(5)], "models": [], "description": "x" * 200}],
    )
    out = invoke("leaderboards", "list", "--remote")
    assert out.exit_code == 0 and "d0, d1, d2 +2 more" in out.output and "d4" not in out.output
    assert "x" * 80 not in out.output and "xxxxxxxxxx…" in out.output
    assert max(len(line) for line in out.output.splitlines()) <= 100


def test_an_empty_registry_says_so(platform):
    platform.routes[("GET", "/api/rewards")] = (200, [])
    out = invoke("rewards", "list", "--remote")
    assert out.exit_code == 0 and "No rewards in workspace default" in said(out)


def test_signed_in_and_listing_a_folder_hints_at_remote_and_signed_out_does_not(
    platform, tmp_path, monkeypatch
):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text("models:\n  a:\n    model: openai/x\n")
    out = invoke("models", "list", "--configs", str(configs))
    assert (
        out.exit_code == 0
        and f"Signed in to {platform.url}: add --remote to list the platform's models"
        in said(out)
    )
    assert platform.seen == []  # the hint asks nothing of the platform
    monkeypatch.delenv("OPENARENA_API_KEY")
    quiet = invoke("models", "list", "--configs", str(configs))
    assert quiet.exit_code == 0 and "--remote" not in quiet.output


def test_a_folder_listing_can_write_json_in_the_platforms_shape(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "models.yaml").write_text("models:\n  a:\n    model: openai/x\n")
    target = tmp_path / "out.json"
    assert (
        invoke(
            "models", "list", "--configs", str(configs), "--json", str(target)
        ).exit_code
        == 0
    )
    assert json.loads(target.read_text()) == [{"name": "a", "model": "openai/x"}]


def test_workspace_without_remote_is_a_usage_error(platform):
    out = invoke("models", "list", "--workspace", "research")
    assert out.exit_code == 2 and "--workspace goes with --remote" in said(out)


def test_an_unknown_workspace_has_its_own_sentence(platform):
    platform.routes[("GET", "/api/models")] = (
        404,
        {"detail": "No workspace named 'nope'.", "hint": "It may have been deleted."},
    )
    out = invoke("models", "list", "--remote", "--workspace", "nope")
    assert (
        out.exit_code == 1
        and "There is no workspace 'nope'" in said(out)
        and "openarena workspaces" in said(out)
    )


def test_an_older_platform_without_the_endpoint_is_said_so(platform):
    platform.routes[("GET", "/api/environments")] = (404, {"detail": "Not Found"})
    out = invoke("environments", "list", "--remote")
    assert (
        out.exit_code == 1
        and "does not serve a list of environments" in said(out)
        and "older platform" in said(out)
    )


@pytest.mark.parametrize(
    ("answer", "expect"),
    [
        ((401, {"detail": "Invalid key"}), "does not accept"),
        ((403, {"detail": "models.view is missing"}), "models.view is missing"),
        ((503, {"detail": "down"}), "not answering properly"),
        ((502, "<html>maintenance</html>"), "web page"),
        ((200, "<html>a site</html>"), "not a list of models"),
        ((200, {"models": []}), "not a list of models"),
    ],
)
def test_what_goes_wrong_is_a_sentence_never_a_traceback(platform, answer, expect):
    platform.routes[("GET", "/api/models")] = answer
    out = invoke("models", "list", "--remote")
    assert out.exit_code == 1 and expect in said(out)
    assert "Traceback" not in out.output and isinstance(out.exception, SystemExit)  # ClickException's own exit, no other


def test_a_platform_that_cannot_be_reached_is_a_sentence(monkeypatch, platform):
    monkeypatch.setenv("OPENARENA_URL", "http://127.0.0.1:9")
    out = invoke("models", "list", "--remote")
    assert (
        out.exit_code == 1
        and "Traceback" not in out.output
        and out.output.startswith("Error:")
    )


def test_names_the_platform_sends_are_text_not_markup_or_escapes(platform):
    platform.routes[("GET", "/api/models")] = (
        200,
        [{"name": "[red]evil[/]\x1b[2J", "model": "x\x07y", "type": "llm"}],
    )
    out = invoke("models", "list", "--remote")
    assert out.exit_code == 0 and "\x1b" not in out.output and "\x07" not in out.output
    assert "[red]evil[/]" in out.output


def test_a_shape_it_cannot_print_is_a_sentence_and_json_still_writes_it(
    platform, tmp_path
):
    odd = [
        {"name": "a", "model": {"nested": 1}, "type": ["x"], "input_price": "free"},
        "not an entry",
        {"name": 3},
    ]
    platform.routes[("GET", "/api/models")] = (200, odd)
    target = tmp_path / "odd.json"
    out = invoke("models", "list", "--remote", "--json", str(target))
    assert (
        out.exit_code == 0 and json.loads(target.read_text()) == odd
    )  # printable, whatever it holds
    platform.routes[("GET", "/api/runs")] = (
        200,
        {"runs": [{"id": "x/1", "status": ["queued"], "progress": "weird"}]},
    )
    out = invoke("runs", "list", "--json", str(tmp_path / "runs.json"))
    assert out.exit_code == 1 and "not in a shape this openarena can print" in said(out)
    assert json.loads((tmp_path / "runs.json").read_text())[0]["id"] == "x/1"


def test_an_unwritable_json_path_is_a_sentence(platform, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    out = invoke("models", "list", "--remote", "--json", str(blocker / "out.json"))
    assert (
        out.exit_code == 1
        and "could not write" in said(out)
        and "Traceback" not in out.output
    )


# -- runs list ------------------------------------------------------------------------------------------------------


def test_runs_list_shows_status_cells_score_cost_and_date(platform):
    out = invoke("runs", "list")
    assert out.exit_code == 0, out.output
    text = said(out)
    assert (
        "smoke/1" in text
        and "smoke/2" in text
        and "succeeded" in text
        and "running" in text
    )
    assert "0.5000" in text and "$0.0120" in text and "2026-12-11 10:03" in text
    assert "2 of 2 runs in workspace default" in text
    assert platform.seen[0][1] == "/api/runs"


def test_runs_list_of_one_evaluation_asks_for_it_and_limits(platform):
    out = invoke("runs", "list", "smoke", "--limit", "1")
    assert (
        out.exit_code == 0
        and platform.seen[0][1] == "/api/evaluations/smoke/runs"
        and "1 of 1 runs of smoke" in said(out)
    )
    platform.routes[("GET", "/api/runs")] = (
        200,
        {"runs": [run(i) for i in range(1, 6)]},
    )
    limited = invoke("runs", "list", "--limit", "2")
    assert "2 of 5 runs" in said(limited) and "--limit shows more" in said(limited)
    assert "smoke/3" not in limited.output


def test_no_runs_says_so(platform):
    platform.routes[("GET", "/api/evaluations/ghost/runs")] = (200, {"runs": []})
    out = invoke("runs", "list", "ghost")
    assert out.exit_code == 0 and "No runs of ghost in workspace default" in said(out)


def test_runs_list_json_is_the_whole_answer_not_only_the_shown(platform, tmp_path):
    target = tmp_path / "runs.json"
    assert invoke("runs", "list", "--limit", "1", "--json", str(target)).exit_code == 0
    assert len(json.loads(target.read_text())) == 2


# -- runs show ------------------------------------------------------------------------------------------------------


def test_runs_show_prints_the_result_and_what_it_cost(platform, tmp_path):
    target = tmp_path / "result.json"
    out = invoke("runs", "show", "smoke/1", "--json", str(target))
    assert out.exit_code == 0, out.output
    text = said(out)
    assert (
        "smoke/1 succeeded" in text
        and "score 0.5000" in text
        and "cost $0.0120" in text
        and "4m12s" in text
    )
    assert "d1" in text and "0.5000" in text  # the result table
    assert "cost (USD)" in text and "judges" in text and "$0.0100" in text
    assert json.loads(target.read_text()) == RESULT  # as received
    assert [s[1] for s in platform.seen] == [
        "/api/runs/smoke/1",
        "/api/runs/smoke/1/result",
    ]


def test_runs_show_of_a_run_without_a_result_shows_its_cells(platform, tmp_path):
    out = invoke("runs", "show", "smoke/2")
    assert out.exit_code == 0, out.output
    assert (
        "smoke/2 running" in said(out)
        and "m1" in out.output
        and "/result" not in "".join(s[1] for s in platform.seen)
    )
    target = tmp_path / "result.json"
    asked = invoke("runs", "show", "smoke/2", "--json", str(target))
    assert (
        asked.exit_code == 1
        and "has no result yet" in said(asked)
        and not target.exists()
    )


def test_a_failed_cell_and_a_failed_run_say_why(platform):
    failed = run(
        3,
        "failed",
        [cell(status="failed", reward=None, error="the key was refused")],
        error="boom",
    )
    platform.routes[("GET", "/api/runs/smoke/3")] = (200, failed)
    out = invoke("runs", "show", "smoke/3")
    assert (
        out.exit_code == 0
        and "the key was refused" in said(out)
        and "error: boom" in said(out)
    )


def test_cancel_of_a_run_with_a_status_it_cannot_read_is_a_sentence_too(platform):
    platform.routes[("GET", "/api/runs/smoke/4")] = (200, {"id": "smoke/4", "status": ["odd"], "progress": 3})
    out = invoke("runs", "cancel", "smoke/4", "--yes")
    assert out.exit_code == 0 and "nothing to cancel" in said(out) and "Traceback" not in out.output


def test_a_cell_error_that_is_the_runs_own_is_said_once(platform):
    failed = run(3, "failed", [cell(status="failed", reward=None, error="boom")], error="boom")
    platform.routes[("GET", "/api/runs/smoke/3")] = (200, failed)
    assert said(invoke("runs", "show", "smoke/3")).count("boom") == 1


def test_a_run_that_is_not_there_is_a_sentence(platform):
    platform.routes[("GET", "/api/runs/smoke/9")] = (
        404,
        {"detail": "No run 'smoke/9'."},
    )
    out = invoke("runs", "show", "smoke/9")
    assert (
        out.exit_code == 1
        and "no run smoke/9" in said(out)
        and "openarena runs list" in said(out)
    )


def test_a_result_the_platform_will_not_give_yet_says_why(platform):
    platform.routes[("GET", "/api/runs/smoke/1/result")] = (
        422,
        {"detail": "Run smoke/1 has not succeeded yet."},
    )
    out = invoke("runs", "show", "smoke/1")
    assert out.exit_code == 1 and "has not succeeded yet" in said(out)


@pytest.mark.parametrize("bad", ["smoke", "smoke/x", "smoke/0", "/3"])
def test_a_run_reference_that_is_not_one_is_a_usage_error(platform, bad):
    for command in ("show", "cancel"):
        out = invoke("runs", command, bad)
        assert out.exit_code == 2 and "is not a run" in said(out)
    assert platform.seen == []


def test_run_names_from_the_platform_are_text(platform):
    hostile = run(1, cells=[cell(model="[red]m\x1b[2J", usage={"cost": 1, "reward_cost": 0.5})])
    platform.routes[("GET", "/api/runs/smoke/1")] = (200, hostile)
    out = invoke("runs", "show", "smoke/1")
    assert out.exit_code == 0 and "\x1b" not in out.output and "[red]m" in out.output


# -- runs cancel ----------------------------------------------------------------------------------------------------


def test_cancel_asks_first_and_does_nothing_when_declined(platform):
    out = invoke("runs", "cancel", "smoke/2", input="n\n")
    assert (
        out.exit_code == 0 and "Not cancelled." in out.output and platform.posts() == []
    )
    assert "Cancel smoke/2 (running, 0/1 cells done)?" in said(out)


def test_cancel_confirmed_or_with_yes_cancels(platform):
    out = invoke("runs", "cancel", "smoke/2", input="y\n")
    assert (
        out.exit_code == 0
        and "Cancelled smoke/2: the platform says it is now cancelled" in said(out)
    )
    assert [p[1] for p in platform.posts()] == ["/api/runs/smoke/2/cancel"]
    again = invoke("runs", "cancel", "smoke/2", "--yes", "--workspace", "research")
    assert again.exit_code == 0 and "[y/N]" not in again.output  # no question with --yes
    assert platform.posts()[-1][2]["X-Arena-Workspace"] == "research"


def test_cancel_of_a_finished_run_sends_nothing(platform):
    out = invoke("runs", "cancel", "smoke/1", "--yes")
    assert (
        out.exit_code == 0
        and "smoke/1 is already succeeded: nothing to cancel." in said(out)
        and platform.posts() == []
    )


def test_cancel_without_a_terminal_and_without_yes_does_not_cancel(platform):
    out = invoke("runs", "cancel", "smoke/2")  # no input: stdin is closed
    assert out.exit_code == 1 and platform.posts() == []


def test_cancel_refused_names_the_permission(platform):
    platform.routes[("POST", "/api/runs/smoke/2/cancel")] = (
        403,
        {"detail": "You lack `evaluations.manage`."},
    )
    out = invoke("runs", "cancel", "smoke/2", "--yes")
    assert (
        out.exit_code == 1
        and "evaluations.manage" in said(out)
        and "openarena login --scope" in said(out)
    )


# -- leaderboards show ----------------------------------------------------------------------------------------------


def test_leaderboards_show_prints_the_ranking_the_page_shows(platform, tmp_path):
    target = tmp_path / "ranking.json"
    out = invoke("leaderboards", "show", "overall", "--json", str(target))
    assert out.exit_code == 0, out.output
    text = said(out)
    assert "Overall" in text and "m1" in text and "0.9000" in text and "★" in text
    assert "Not ranked m3: not scored on d1" in text
    assert json.loads(target.read_text()) == RANKING


def test_a_leaderboard_that_is_not_there_or_has_no_scores_is_a_sentence(platform):
    out = invoke("leaderboards", "show", "ghost")
    assert (
        out.exit_code == 1
        and "no leaderboard 'ghost'" in said(out)
        and "leaderboards list --remote" in said(out)
    )
    platform.routes[("GET", "/api/leaderboards/overall/ranking")] = (
        422,
        {"detail": "No run has succeeded yet: there are no scores to rank."},
    )
    assert "no scores to rank" in said(invoke("leaderboards", "show", "overall"))


def test_a_board_that_ranks_another_way_is_tabulated_not_a_traceback(platform):
    harbor = {
        "leaderboard": "tb",
        "title": "TB",
        "kind": "harbor",
        "rows": [{"rank": 1, "model": "a", "pass_rate": 0.25, "tasks": {"x": 1}}],
    }
    platform.routes[("GET", "/api/leaderboards/tb/ranking")] = (200, harbor)
    out = invoke("leaderboards", "show", "tb")
    assert (
        out.exit_code == 0
        and "pass rate" in out.output
        and "0.2500" in out.output
        and "tasks" not in out.output
    )


def test_a_ranking_in_an_unknown_shape_is_a_sentence(platform):
    platform.routes[("GET", "/api/leaderboards/overall/ranking")] = (
        200,
        {**RANKING, "rows": [{"rank": 1}]},
    )
    out = invoke("leaderboards", "show", "overall")
    assert out.exit_code == 1 and "not in a shape this openarena can print" in said(out)


def test_the_local_ranking_still_escapes_what_it_prints(tmp_path):
    from openarena.cli.main import _ranking

    ranking = {**RANKING, "rows": [{**RANKING["rows"][0], "model": "[red]x[/]"}]}
    _ranking(
        "overall", {"title": "T"}, ranking
    )  # markup in a name is printed, not obeyed: no MarkupError


# -- the sign-in ----------------------------------------------------------------------------------------------------


def test_signed_out_is_a_sentence(monkeypatch):
    out = invoke("runs", "list")
    assert out.exit_code == 1 and "not signed in" in out.output


def test_the_known_address_is_read_without_the_keyring(
    platform, monkeypatch
):
    assert login.known_url() == platform.url
    monkeypatch.delenv("OPENARENA_API_KEY")
    assert login.known_url() is None


# -- how numbers and long lists read ------------------------------------------------------------------------------------


def many_left_out(n=7):
    return {
        **RANKING,
        "skipped": [f"s{i}" for i in range(n)],
        "gaps": {f"s{i}": [{"dataset": "d1", "missing": None}] for i in range(n)},
    }


def test_many_models_left_out_of_a_ranking_are_one_line_unless_asked(platform):
    platform.routes[("GET", "/api/leaderboards/overall/ranking")] = (200, many_left_out())
    out = invoke("leaderboards", "show", "overall")
    assert out.exit_code == 0 and "7 models not ranked" in said(out) and "--verbose" in said(out)
    assert "Not ranked s0" not in out.output
    out = invoke("leaderboards", "show", "overall", "--verbose")
    assert out.exit_code == 0 and out.output.count("Not ranked s") == 7 and "7 models not ranked" not in out.output


def test_a_few_left_out_are_still_listed(platform):
    out = invoke("leaderboards", "show", "overall")
    assert "Not ranked m3: not scored on d1" in said(out)


def test_a_ranking_writes_each_metric_its_own_way(platform):
    ranking = {
        **RANKING,
        "axes": [{"name": "input_tokens", "direction": "min"}, {"name": "cost", "direction": "min"}, {"name": "avg_latency", "direction": "min"}],
        "rows": [
            {"rank": 1, "model": "m1", "score": 0.9, "values": {"input_tokens": 3885.25, "cost": 0.1806, "avg_latency": 52.0}, "on_frontier": True},
            {"rank": 2, "model": "m2", "score": 0.4, "values": {"input_tokens": 8265, "cost": 2, "avg_latency": 9.55}, "on_frontier": False},
        ],
    }
    platform.routes[("GET", "/api/leaderboards/overall/ranking")] = (200, ranking)
    text = invoke("leaderboards", "show", "overall").output
    for shown in ("3,885", "8,265", "$0.1806", "$2.0000", "52.0 s", "9.6 s"):
        assert shown in text
    assert "3885.2500" not in text


def test_a_result_table_writes_tokens_cost_and_latency_by_kind_and_totals_the_cost(platform):
    metrics = ["reward", "input_tokens", "cost", "avg_latency"]
    values = {"reward": 0.5, "input_tokens": 5333.0, "cost": 0.1806, "avg_latency": 52.0}
    result = {
        **RESULT,
        "meta": {"models": ["m1"], "datasets": ["d1"], "metrics": metrics},
        "rows": [{**RESULT["rows"][0], "metric": m, "value": v} for m, v in values.items()],
    }
    platform.routes[("GET", "/api/runs/smoke/1/result")] = (200, result)
    platform.routes[("GET", "/api/runs/smoke/1")] = (200, run(1, cells=[cell(usage={"cost": 0.1806})]))
    out = invoke("runs", "show", "smoke/1")
    assert out.exit_code == 0
    for shown in ("0.5000", "5,333", "$0.1806", "52.0 s", "Total cost: $0.1806"):
        assert shown in out.output
    assert "5333" not in out.output and "cost (USD)" not in out.output


def test_the_cost_split_is_only_shown_when_there_is_a_split(platform):
    split = run(1, cells=[cell(usage={"cost": 0.01, "reward_cost": 0.002})])
    platform.routes[("GET", "/api/runs/smoke/1")] = (200, split)
    out = invoke("runs", "show", "smoke/1")
    assert "cost (USD)" in out.output and "judges" in out.output and "Total cost: $0.0120" in out.output
    platform.routes[("GET", "/api/runs/smoke/1")] = (200, run(1, cells=[cell(usage={"cost": 0.01})]))
    assert "cost (USD)" not in invoke("runs", "show", "smoke/1").output


def test_a_model_name_is_never_folded_in_a_narrow_table(platform):
    name = "claude-haiku-5-5-with-a-very-long-name-indeed"
    rows = [{**RESULT["rows"][0], "model": name, "metric": m, "value": 1.0} for m in ("reward", "input_tokens", "output_tokens", "avg_latency")]
    result = {**RESULT, "meta": {"models": [name], "datasets": ["d1"], "metrics": ["reward", "input_tokens", "output_tokens", "avg_latency"]}, "rows": rows}
    platform.routes[("GET", "/api/runs/smoke/1/result")] = (200, result)
    out = invoke("runs", "show", "smoke/1")
    assert name in out.output


@pytest.mark.parametrize("width", [80, 120])
def test_a_dataset_description_is_one_line_in_a_list(platform, monkeypatch, width):
    from openarena.cli.main import console

    monkeypatch.setattr(console, "width", width)
    platform.routes[("GET", "/api/datasets")] = (
        200,
        [{"name": f"d{i}", "type": "huggingface", "reward": "exact", "rows": 5, "description": "Harbor tasks: 1 of your tasks, worked by Terminus 2 in a sandbox " * 3} for i in range(4)],
    )
    out = invoke("datasets", "list", "--remote")
    body = [line for line in out.output.splitlines() if line.startswith("│")]
    assert out.exit_code == 0 and len(body) == 4
    assert max(len(line) for line in out.output.splitlines()) <= width
    assert "huggingface" in out.output and "5" in body[0] and "exact" in body[0]
