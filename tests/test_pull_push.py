# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena pull` and `openarena push`, against a stand-in platform that keeps the registries it is given: a local HTTP
server holding `{path: {name: entry}}`, answering the registry endpoints the way the platform does (a list, `POST` to
add, `PATCH` to change, `DELETE`), and refusing what a test tells it to."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import unquote

import pytest
import yaml
from click.testing import CliRunner

from openarena import remote, sync
from openarena.cli.main import cli, init
from openarena.config.files import SECTIONS, registries

SECRET = "arena_abc123def456_notarealsecret"
PATHS = remote.REGISTRY_PATHS
# What the platform adds to every entry it serves, and the engine's YAML does not have.
EXTRAS = {"position": 0, "last_check": None}
MCP = {
    "tools": {
        "transport": "streamable_http",
        "url": "https://tools.example/mcp",
        "headers": {"Authorization": "Bearer sk-live-0123456789", "X-Team": "${TEAM}"},
    }
}


@pytest.fixture(scope="module")
def seed(tmp_path_factory):
    """The engine's own starter configs, as `{section: {name: entry}}`, plus one MCP server that holds a key."""
    dest = tmp_path_factory.mktemp("seed")
    init(dest)
    found = registries(dest / "configs")
    found["mcp_servers"] = dict(MCP)
    return found


class Platform:
    def __init__(self, seed):
        self.store = {
            PATHS[s]: {n: {**e, **EXTRAS} for n, e in seed.get(s, {}).items()}
            for s in SECTIONS
            if s in PATHS  # a registry the platform holds
        }
        self.seen = []  # (method, path, workspace, body)
        self.deny = {}  # (method, collection path) -> (status, detail)
        self.drop_after = None  # a write number at which the connection is dropped

    def writes(self):
        return [s for s in self.seen if s[0] != "GET"]

    def entries(self, section):
        return self.store[PATHS[section]]


@pytest.fixture
def platform(monkeypatch, seed, tmp_path):
    state = Platform(seed)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body=None):
            raw = b"" if body is None else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def handle_any(self, method):
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size)) if size else None
            path = unquote(self.path.split("?")[0]).removeprefix("/api")
            workspace = self.headers.get("X-Arena-Workspace")
            state.seen.append((method, path, workspace, body))
            if workspace == "nope":
                return self.reply(404, {"detail": "No workspace named 'nope'."})
            collection, _, name = path[1:].partition("/")
            collection = "/" + collection
            if collection not in state.store:
                return self.reply(404, {"detail": "Not Found"})
            if (method, collection) in state.deny:
                status, detail = state.deny[(method, collection)]
                return self.reply(status, {"detail": detail})
            if (
                state.drop_after is not None
                and len(state.writes()) > state.drop_after
                and method != "GET"
            ):
                self.connection.close()
                return None
            items = state.store[collection]
            if method == "GET":
                return self.reply(200, [{"name": n, **e} for n, e in items.items()])
            if method == "POST":
                if body["name"] in items:
                    return self.reply(409, {"detail": f"{body['name']} exists"})
                items[body["name"]] = {
                    **{k: v for k, v in body.items() if k != "name"},
                    **EXTRAS,
                }
                return self.reply(201, {"name": body["name"], **items[body["name"]]})
            if name not in items:
                return self.reply(404, {"detail": "Not Found"})
            if method == "PATCH":
                items[name].update(body)
                return self.reply(200, {"name": name, **items[name]})
            del items[name]
            return self.reply(204)

        def do_GET(self):
            self.handle_any("GET")

        def do_POST(self):
            self.handle_any("POST")

        def do_PATCH(self):
            self.handle_any("PATCH")

        def do_DELETE(self):
            self.handle_any("DELETE")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENARENA_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("OPENARENA_API_KEY", SECRET)
    monkeypatch.setattr(remote, "PAUSE", 0)
    yield state
    server.shutdown()
    server.server_close()


def invoke(*args, **kwargs):
    return CliRunner().invoke(cli, list(args), **kwargs)


def said(out) -> str:
    return " ".join(out.output.split())


@pytest.fixture
def pulled(platform, tmp_path):
    """A configs folder pulled from the platform."""
    dest = tmp_path / "configs"
    out = invoke("pull", str(dest))
    assert out.exit_code == 0, out.output
    return dest


def edit(dest, section, change):
    """Rewrite a pulled registry file with `change(entries)` applied."""
    path = dest / f"{section}.yaml"
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))[section] or {}
    change(entries)
    path.write_text(sync.dump(section, entries), encoding="utf-8")


# -- the mapping --------------------------------------------------------------------------------------------------------


def test_canonical_keeps_the_engines_fields_and_drops_the_defaults():
    served = {
        "model": "openai/x",
        "type": "llm",
        "tags": [],
        "description": None,
        "position": 3,
        "input_price": 1.0,
        "provider": "openai",
    }
    assert sync.canonical("models", served) == {"model": "openai/x"}


@pytest.mark.parametrize(
    "value, scrubbed",
    [
        ("sk-live-0123456789", "${TOOLS_TOKEN}"),
        ("Bearer sk-live-0123456789", "Bearer ${TOOLS_TOKEN}"),
        ("${TOOLS_TOKEN}", "${TOOLS_TOKEN}"),
        ("Basic ${PW}", "Basic ${PW}"),
        ("••••6789", "${TOOLS_TOKEN}"),
    ],
)
def test_a_header_is_a_reference_never_its_value(value, scrubbed):
    entry = {
        "transport": "streamable_http",
        "url": "https://x.example",
        "headers": {"token": value},
    }
    assert sync.portable("mcp_servers", "tools", entry)["headers"]["token"] == scrubbed
    assert "sk-live" not in json.dumps(sync.portable("mcp_servers", "tools", entry))
    assert "••" not in json.dumps(sync.portable("mcp_servers", "tools", entry))


def test_an_env_value_is_named_after_its_variable_and_a_plain_field_is_left():
    entry = {
        "transport": "stdio",
        "command": "npx",
        "env": {"GITHUB_TOKEN": "ghp_abc"},
        "args": ["--key", "abc"],
    }
    out = sync.portable("mcp_servers", "gh", entry)
    assert out["env"] == {"GITHUB_TOKEN": "${GITHUB_TOKEN}"} and out["args"] == [
        "--key",
        "abc",
    ]


def test_a_column_called_key_is_not_a_secret():
    assert sync.scrub("d", {"config": {"key": "question", "api_key": "sk-1"}})[0] == {
        "config": {"key": "question", "api_key": "${D_API_KEY}"}
    }


# -- pull ---------------------------------------------------------------------------------------------------------------


def test_pull_writes_the_registries_as_the_engines_yaml(platform, tmp_path, seed):
    dest = tmp_path / "configs"
    out = invoke("pull", str(dest))
    assert out.exit_code == 0, out.output
    pulled = registries(dest)
    assert set(pulled["models"]) == set(seed["models"])
    for name, entry in pulled["models"].items():
        assert entry == sync.canonical("models", seed["models"][name])
        assert "position" not in entry and "last_check" not in entry
    assert "Wrote" in out.output and "models.yaml" in out.output
    assert platform.seen[0][2] == "default"
    assert not [s for s in platform.seen if s[0] != "GET"]


def test_pull_never_writes_a_key_and_names_the_variables(platform, tmp_path):
    dest = tmp_path / "configs"
    out = invoke("pull", str(dest))
    text = (dest / "mcp_servers.yaml").read_text(encoding="utf-8")
    assert "sk-live" not in text and "0123456789" not in text
    assert "Bearer ${TOOLS_AUTHORIZATION}" in text and "${TEAM}" in text
    assert "TOOLS_AUTHORIZATION" in out.output and "TEAM" in out.output
    assert all(
        "sk-live" not in p.read_text(encoding="utf-8") for p in dest.glob("*.yaml")
    )


def test_a_pulled_folder_passes_check_and_pushes_nothing(platform, pulled):
    assert invoke("check", str(pulled)).exit_code == 0
    out = invoke("push", str(pulled), "--dry-run")
    assert out.exit_code == 0, out.output
    assert "Nothing to push" in out.output
    assert not platform.writes()


def test_pull_again_is_up_to_date_and_a_local_edit_is_not_overwritten(platform, pulled):
    assert "Up to date" in invoke("pull", str(pulled)).output
    edit(pulled, "models", lambda m: m[next(iter(m))].update(description="mine"))
    out = invoke("pull", str(pulled))
    assert out.exit_code == 1
    assert "differ from the platform's" in said(out) and "nothing was written" in said(
        out
    )
    assert "mine" in (pulled / "models.yaml").read_text(encoding="utf-8")


def test_pull_force_replaces_a_file_that_differs(platform, pulled):
    edit(pulled, "models", lambda m: m[next(iter(m))].update(description="mine"))
    out = invoke("pull", str(pulled), "--force")
    assert out.exit_code == 0 and "Wrote" in out.output
    assert "mine" not in (pulled / "models.yaml").read_text(encoding="utf-8")


def test_pull_does_not_write_a_registry_the_platform_holds_empty(platform, tmp_path):
    platform.store[PATHS["rewards"]].clear()
    out = invoke("pull", str(tmp_path / "c"))
    assert out.exit_code == 0 and not (tmp_path / "c" / "rewards.yaml").exists()


def test_pull_from_a_workspace_and_an_unknown_one(platform, tmp_path):
    assert invoke("pull", str(tmp_path / "a"), "--workspace", "research").exit_code == 0
    assert platform.seen[0][2] == "research"
    out = invoke("pull", str(tmp_path / "b"), "--workspace", "nope")
    assert (
        out.exit_code == 1
        and "no workspace 'nope'" in out.output
        and not (tmp_path / "b").exists()
    )


def test_pull_signed_out_says_to_sign_in(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENARENA_API_KEY", raising=False)
    out = invoke("pull", str(tmp_path / "c"))
    assert out.exit_code == 1 and "not signed in" in out.output


# -- push: the plan -----------------------------------------------------------------------------------------------------


def test_the_plan_lists_what_is_added_changed_and_kept(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    edit(pulled, "models", lambda m: m["gpt-4o-mini"].update(description="changed"))
    edit(pulled, "models", lambda m: m.pop("qwen25"))
    out = invoke("push", str(pulled), "--dry-run")
    text = said(out)
    assert out.exit_code == 0, out.output
    assert "+ models.fresh" in text and "~ models.gpt-4o-mini: description" in text
    assert "1 entry is only on the platform and stays there" in text
    assert "Dry run: 2 change(s) would be made, and none was." in text
    assert not platform.writes()


def test_push_without_yes_asks_and_a_no_changes_nothing(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    out = invoke("push", str(pulled), input="n\n")
    assert out.exit_code == 0 and "Not pushed." in out.output
    assert not platform.writes()


def test_push_with_no_terminal_says_to_add_yes(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    out = invoke("push", str(pulled))
    assert out.exit_code == 1 and "--yes" in out.output and "--dry-run" in out.output
    assert not platform.writes()


def test_push_applies_the_plan_in_dependency_order(platform, pulled):
    edit(
        pulled,
        "evaluations",
        lambda e: e.update(
            more={"language_models": ["fresh"], "datasets": ["gsm8k-5"]}
        ),
    )
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 0, out.output
    assert [(m, p) for m, p, _, _ in platform.writes()] == [
        ("POST", "/models"),
        ("POST", "/evaluations"),
    ]
    assert platform.writes()[0][3] == {"name": "fresh", "model": "openai/fresh"}
    assert "2 added, 0 changed, 0 deleted" in said(out)
    assert "fresh" in platform.entries("models")


def test_a_change_sends_only_the_fields_that_differ(platform, pulled):
    edit(
        pulled,
        "models",
        lambda m: m["gpt-4o-mini"].update(description="changed", tags=["x"]),
    )
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 0, out.output
    (write,) = platform.writes()
    assert write[:2] == ("PATCH", "/models/gpt-4o-mini")
    assert write[3] == {"description": "changed", "tags": ["x"]}
    assert platform.entries("models")["gpt-4o-mini"]["description"] == "changed"


def test_a_field_taken_out_goes_back_to_its_default(platform, pulled):
    edit(pulled, "models", lambda m: m["gpt-4o-mini"].pop("params"))
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    (write,) = platform.writes()
    assert write[3] == {"params": {}}


def test_nothing_is_deleted_without_prune_and_prune_lists_then_deletes(
    platform, pulled
):
    edit(pulled, "models", lambda m: m.pop("qwen25"))
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 0 and "Nothing to push" in out.output
    assert "qwen25" in platform.entries("models")
    out = invoke("push", str(pulled), "--prune", "--dry-run")
    assert "- models.qwen25 (deleted: --prune)" in said(
        out
    ) and "qwen25" in platform.entries("models")
    out = invoke("push", str(pulled), "--prune", "--yes")
    assert out.exit_code == 0 and "0 added, 0 changed, 1 deleted" in said(out)
    assert platform.writes()[0][:2] == ("DELETE", "/models/qwen25")
    assert "qwen25" not in platform.entries("models")


def test_prune_deletes_a_dependent_before_what_it_names(platform, pulled):
    for section in ("models", "datasets", "evaluations"):
        (pulled / f"{section}.yaml").write_text(
            sync.dump(section, {}), encoding="utf-8"
        )
    assert invoke("push", str(pulled), "--prune", "--yes").exit_code == 0
    kinds = [p.split("/")[1] for m, p, _, _ in platform.writes() if m == "DELETE"]
    assert {"evaluations", "datasets", "models"} <= set(kinds)
    assert max(i for i, k in enumerate(kinds) if k == "evaluations") < min(
        i for i, k in enumerate(kinds) if k == "datasets"
    ) < min(i for i, k in enumerate(kinds) if k == "models")


def test_one_registry_file_is_pushed_alone(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    edit(pulled, "rewards", lambda r: r.update(zz={"type": "exact_match"}))
    out = invoke("push", str(pulled / "models.yaml"), "--yes")
    assert out.exit_code == 0, out.output
    assert [p for m, p, _, _ in platform.writes()] == ["/models"]


def test_push_to_a_workspace_sends_its_header(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    before = len(platform.seen)
    assert invoke("push", str(pulled), "--yes", "--workspace", "research").exit_code == 0
    assert {w for _, _, w, _ in platform.seen[before:]} == {"research"}
    assert platform.writes()


# -- push: secrets ------------------------------------------------------------------------------------------------------


def test_a_secret_written_out_is_refused_and_nothing_is_sent(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    edit(
        pulled,
        "mcp_servers",
        lambda m: m["tools"]["headers"].update(
            Authorization="Bearer sk-new-9999999999"
        ),
    )
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 1 and "nothing was pushed" in out.output
    assert "mcp_servers.tools" in said(out) and "written out" in said(out)
    assert "sk-new" not in out.output
    assert not platform.writes()


def test_a_new_entry_may_name_a_variable_and_it_is_sent_as_written(platform, pulled):
    edit(
        pulled,
        "mcp_servers",
        lambda m: m.update(
            other={
                "transport": "streamable_http",
                "url": "https://o.example/mcp",
                "headers": {"Authorization": "Bearer ${OTHER_TOKEN}"},
            }
        ),
    )
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    assert platform.writes()[0][3]["headers"] == {
        "Authorization": "Bearer ${OTHER_TOKEN}"
    }


def test_a_changed_entry_keeps_the_key_the_platform_holds(platform, pulled):
    edit(
        pulled, "mcp_servers", lambda m: m["tools"].update(description="now with words")
    )
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    assert platform.writes()[0][3] == {"description": "now with words"}
    assert (
        platform.entries("mcp_servers")["tools"]["headers"]["Authorization"]
        == "Bearer sk-live-0123456789"
    )


def test_a_changed_header_map_keeps_the_references_it_did_not_touch(platform, pulled):
    edit(
        pulled,
        "mcp_servers",
        lambda m: m["tools"]["headers"].update({"X-Other": "${OTHER}"}),
    )
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    sent = platform.writes()[0][3]["headers"]
    assert sent == {
        "Authorization": "Bearer sk-live-0123456789",
        "X-Team": "${TEAM}",
        "X-Other": "${OTHER}",
    }


# -- push: refusals -----------------------------------------------------------------------------------------------------


def test_a_missing_permission_is_named_and_other_registries_still_go(platform, pulled):
    platform.deny[("POST", "/models")] = (403, "You need models.write in default.")
    edit(
        pulled,
        "models",
        lambda m: m.update(a={"model": "openai/a"}, b={"model": "openai/b"}),
    )
    edit(pulled, "rewards", lambda r: r.update(zz={"type": "exact_match"}))
    out = invoke("push", str(pulled), "--yes")
    text = said(out)
    assert out.exit_code == 1
    assert "models.a" in text and "models.write" in text and "models.b: skipped" in text
    assert (
        "1 added" in text
        and "rewards.zz" not in text.split("were not made")[0].split("✗")[-1]
    )
    assert "zz" in platform.entries("rewards") and "a" not in platform.entries("models")
    assert len([w for w in platform.writes() if w[1] == "/models"]) == 1


def test_a_rejected_entry_is_one_line_and_the_rest_go_on(platform, pulled):
    platform.deny[("POST", "/models")] = (422, "model: unknown provider 'zzz'")
    edit(
        pulled,
        "models",
        lambda m: m.update(a={"model": "zzz/a"}, b={"model": "openai/b"}),
    )
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 1 and "unknown provider" in said(out)
    assert len([w for w in platform.writes() if w[1] == "/models"]) == 2


def test_a_name_taken_meanwhile_is_a_refusal_of_that_entry(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    platform.deny[("POST", "/models")] = (409, "fresh exists")  # made by someone else after the plan was read
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 1 and "fresh exists" in said(out)


def test_a_platform_that_drops_the_connection_stops_the_push_and_says_what_is_left(
    platform, pulled
):
    platform.drop_after = 1
    edit(
        pulled,
        "models",
        lambda m: m.update(
            a={"model": "openai/a"}, b={"model": "openai/b"}, c={"model": "openai/c"}
        ),
    )
    out = invoke("push", str(pulled), "--yes")
    text = said(out)
    assert out.exit_code == 1
    assert (
        "may or may not have been made" in text
        and "models.b" in text
        and "models.c: not tried" in text
    )
    assert (
        len(platform.writes()) == 2
    )  # a, then b which got no answer: one try each, never repeated


def test_check_errors_stop_only_entries_the_push_would_send(platform, pulled):
    # an entry the platform holds that the check refuses is not sent, so it does not block the rest
    entries = platform.entries("models")
    entries["bad name"] = {"model": "openai/odd"}  # a name with a space is an error
    out = invoke("pull", str(pulled), "--force")
    assert out.exit_code == 0
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    edit(pulled, "models", lambda m: m["bad name"].update(description="x"))
    out = invoke("push", str(pulled), "--yes")
    assert (
        out.exit_code == 1
        and "nothing was pushed" in out.output
        and "models.bad name" in out.output
    )


def test_push_names_a_folder_with_no_registries_and_a_file_that_is_not_one(
    platform, tmp_path
):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = invoke("push", str(empty))
    assert out.exit_code == 1 and "no registry files" in out.output
    stray = tmp_path / "stuff.yaml"
    stray.write_text("a: 1\n")
    assert "not a registry file" in invoke("push", str(stray)).output
    assert "nothing at" in invoke("push", str(tmp_path / "missing")).output


def test_a_file_that_is_not_yaml_is_one_sentence(platform, pulled):
    (pulled / "models.yaml").write_text("models: [unclosed\n", encoding="utf-8")
    out = invoke("push", str(pulled), "--yes")
    assert (
        out.exit_code == 1
        and "cannot read" in out.output
        and "Traceback" not in out.output
    )
    assert not platform.writes()


def test_hostile_names_are_printed_as_text(platform, pulled):
    edit(pulled, "models", lambda m: m.update({"x[red]y": {"model": "openai/x"}}))
    out = invoke("push", str(pulled), "--dry-run")
    assert "x[red]y" in out.output and "\x1b" not in out.output


def _no_engine(monkeypatch):
    """What Windows has: the engine's reward and provider catalogs cannot load."""
    from openarena.config import check

    monkeypatch.setattr(check, "engine_catalogs", lambda: None)


def test_push_leaves_the_reward_check_to_the_platform_and_says_so(platform, pulled):
    edit(pulled, "rewards", lambda entries: entries.update({"odd": {"type": "no_such_reward", "direction": "max"}}))
    assert "unknown reward" in invoke("check", str(pulled)).output  # `check` loads the engine, where this is an error
    out = invoke("push", str(pulled), "--dry-run")
    assert out.exit_code == 0, out.output
    assert "Traceback" not in out.output and "rewards.odd" in out.output
    assert "Reward types and dataset providers are checked by the platform" in out.output
    assert not platform.writes()


def test_check_without_the_engine_runs_the_rest_and_says_what_it_skipped(platform, pulled, monkeypatch):
    _no_engine(monkeypatch)
    out = invoke("check", str(pulled))
    assert out.exit_code == 0, out.output
    assert "Reward types and dataset providers were not checked" in out.output


def test_a_machine_with_no_resource_module_still_checks_and_pushes_a_rewards_file(tmp_path):
    """The real thing: `resource` is not there, so the synalinks import fails (its submodules may linger), and a rewards entry is still read."""
    import subprocess
    import sys

    assert invoke("init", str(tmp_path / "ws")).exit_code == 0
    code = (
        "import sys\n"
        "sys.modules['resource'] = None\n"
        "from pathlib import Path\n"
        "from openarena.config.check import check_folder, engine_catalogs\n"
        "reports = check_folder(Path(sys.argv[1]))\n"
        "assert engine_catalogs() is None\n"
        "assert any(r.section == 'rewards' for r in reports), reports\n"
        "assert not [p for r in reports for p in r.errors], reports\n"
        "assert 'synalinks' not in sys.modules\n"
        "print('checked', len(reports))\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "ws" / "configs")], capture_output=True, text=True)
    assert done.returncode == 0 and "checked" in done.stdout, done.stderr


def test_pull_and_push_load_neither_mlflow_nor_the_engine(platform, pulled, tmp_path):
    """They only talk to a platform: loading the framework costs a minute (and mlflow's hint line) for nothing."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from click.testing import CliRunner\n"
        "from openarena.cli.main import cli\n"
        "for args in (['pull', sys.argv[1]], ['push', sys.argv[2], '--dry-run']):\n"
        "    out = CliRunner().invoke(cli, args)\n"
        "    assert out.exit_code == 0, out.output\n"
        "loaded = [m for m in ('mlflow', 'synalinks', 'litellm', 'harbor', 'openarena.rewards', 'openarena.datasets') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "again"), str(pulled)], capture_output=True, text=True
    )
    assert done.returncode == 0 and "ok" in done.stdout, done.stdout + done.stderr


def test_a_command_that_needs_the_engine_says_so_when_it_cannot_load(tmp_path, monkeypatch):
    from openarena.config import check

    def cannot(_):
        raise ModuleNotFoundError("No module named 'resource'", name="resource")

    monkeypatch.setattr(check, "check_folder", cannot)
    (tmp_path / "models.yaml").write_text("models: {}\n")
    out = invoke("check", str(tmp_path))
    assert out.exit_code == 1 and "Traceback" not in out.output
    assert "Unix-only module `resource`" in out.output and "WSL2" in out.output


def test_any_other_missing_module_is_still_a_bug_not_a_message(tmp_path, monkeypatch):
    from openarena.config import check

    def cannot(_):
        raise ModuleNotFoundError("No module named 'nothing'", name="nothing")

    monkeypatch.setattr(check, "check_folder", cannot)
    (tmp_path / "models.yaml").write_text("models: {}\n")
    assert isinstance(invoke("check", str(tmp_path)).exception, ModuleNotFoundError)
