# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena pull` and `openarena push`, against a stand-in platform that keeps the registries it is given: a local HTTP
server holding `{path: {name: entry}}`, answering the registry endpoints the way the platform does (a list, `POST` to
add, `PATCH` to change, `DELETE`), and refusing what a test tells it to."""

import base64
import email
import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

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
# A `harbor:` block as the platform answers it, for a file that says `{agent: terminus-2}`.
HARBOR = {"environment": None, "agent": "terminus-2", "agent_version": None, "agent_env": {}, "instructions": None, "answer_file": None, "timeout_sec": None}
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


def served(entry):
    """`entry` as the platform answers it: a `harbor:` block with every field, a Dockerfile without its last line break."""
    out = dict(entry)
    if "harbor" in out:
        out["harbor"] = {**HARBOR, **out["harbor"]}
    if "dockerfile" in out:
        out["dockerfile"] = out["dockerfile"].strip()
    return out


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
        self.deny_import = None  # why a new task is refused
        self.takes_folders = True  # an older platform has none of the folder endpoints
        self.folders = {"tasks": {}, "environments": {}}  # name -> {path: bytes}, an environment's under `environment/`

    def writes(self):
        return [s for s in self.seen if s[0] != "GET" and not s[1].endswith("/digests")]

    def digest(self, kind, name):
        """The digest as `folder_digest`'s docstring defines it, written again from its words."""
        fed = hashlib.sha256()
        for path, data in sorted(self.folders[kind].get(name, {}).items()):
            if kind == "environments":
                path = path.removeprefix("environment/")
            data = data if b"\0" in data[:8000] else data.replace(b"\r\n", b"\n")
            fed.update(f"{path}\0{hashlib.sha256(data).hexdigest()}\n".encode())
        return fed.hexdigest()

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
            raw = self.rfile.read(size)
            if self.headers.get_content_type() == "multipart/form-data":
                (part,) = email.message_from_bytes(b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + raw).get_payload()
                assert part.get_param("name", header="content-disposition") == "file" and part.get_filename()
                with zipfile.ZipFile(io.BytesIO(part.get_payload(decode=True))) as z:
                    body = {n: z.read(n) for n in z.namelist()}
            else:
                body = json.loads(raw) if size else None
            path = unquote(self.path.split("?")[0]).removeprefix("/api")
            workspace = self.headers.get("X-Arena-Workspace")
            state.seen.append((method, path, workspace, body))
            if workspace == "nope":
                return self.reply(404, {"detail": "No workspace named 'nope'."})
            collection, _, name = path[1:].partition("/")
            collection = "/" + collection
            if collection == "/tasks" or name.endswith(("digests", "/files")):
                return self.folder(method, collection[1:], name, body)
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
                return self.reply(200, [{"name": n, **served(e)} for n, e in items.items()])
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

        def folder(self, method, kind, name, body):
            if not state.takes_folders:
                return self.reply(405, {"detail": "Method Not Allowed"})
            if (method, "/" + kind) in state.deny:
                status, detail = state.deny[(method, "/" + kind)]
                return self.reply(status, {"detail": detail})
            held = state.folders[kind]
            if name == "digests":
                there = held if kind == "tasks" else state.store["/environments"]
                return self.reply(200, {"digests": {n: state.digest(kind, n) for n in body["names"] if n in there}})
            if method == "GET" and not name:
                return self.reply(200, [{"name": n} for n in held])
            if method == "GET":
                files = [{"path": p, "size": len(d), "kind": "file"} for p, d in held.get(name.removesuffix("/files"), {}).items()]
                extra = [{"path": "task.toml", "size": 1, "kind": "generated"}, {"path": "environment/Dockerfile", "size": 1, "kind": "entry"}]
                return self.reply(200, files + (extra if kind == "environments" else []))
            (top,) = {n.split("/", 1)[0] for n in body}
            files = {n.split("/", 1)[1]: d for n, d in body.items()}
            if method == "POST":
                assert name == "import"
                if state.deny_import:
                    return self.reply(403, {"detail": state.deny_import})
                if top in held:
                    return self.reply(409, {"detail": f"A task named {top!r} already exists."})
                held[top] = files
                return self.reply(201, [{"name": top}])
            name = name.removesuffix("/files")
            assert top == name
            if parse_qs(urlsplit(self.path).query)["expected"] != [state.digest(kind, name)]:
                return self.reply(409, {"detail": "changed"})
            held[name] = files
            return self.reply(200, {"name": name})

        def do_GET(self):
            self.handle_any("GET")

        def do_PUT(self):
            self.handle_any("PUT")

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


def test_the_tag_the_platform_keeps_for_a_reasoning_model_is_no_change(platform, pulled):
    # As the platform keeps them: `reasoning` last on a model that declares it, and never on another.
    platform.entries("models").update(
        thinks={"model": "openai/o", "tags": ["openai", "reasoning"], "params": {"supports_reasoning": True}, **EXTRAS},
        plain={"model": "openai/p", "tags": ["openai"], **EXTRAS},
    )
    mine = dict(
        thinks={"model": "openai/o", "tags": ["openai"], "params": {"supports_reasoning": True}},
        plain={"model": "openai/p", "tags": ["reasoning", "openai"]},
    )
    edit(pulled, "models", lambda m: m.update(mine))
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 0 and "Nothing to push" in said(out), out.output
    assert invoke("pull", str(pulled)).exit_code == 0  # nor does the file differ
    # Another tag is still a change, sent with the one the platform would add.
    edit(pulled, "models", lambda m: m["thinks"].update(tags=["fast"]))
    assert invoke("push", str(pulled), "--yes").exit_code == 0
    assert platform.writes()[-1][3] == {"tags": ["fast", "reasoning"]}


def test_an_evaluation_with_agent_servers_stays_in_the_folder_and_the_rest_is_sent(platform, pulled):
    edit(pulled, "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    edit(pulled, "evaluations", lambda e: e.update(helpers={**e["smoke"], "agent_servers": ["helper"]}))
    out = invoke("push", str(pulled), "--yes")
    assert out.exit_code == 0, out.output
    assert "evaluations.helpers" in said(out) and "does not run yet" in said(out)
    assert [(method, path, body["name"]) for method, path, _, body in platform.writes()] == [("POST", PATHS["models"], "fresh")]
    # With nothing else to send, the push still says that something stays here.
    again = invoke("push", str(pulled), "--yes")
    assert again.exit_code == 0 and "what stays here is said above" in said(again)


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


# -- push: task folders and environment files ---------------------------------------------------------------------------

TASK = {"task.toml": "[metadata]\n", "instruction.md": "Do it.\n", "tests/test.sh": "exit 0\n"}


def write(folder, files):
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(text if isinstance(text, bytes) else text.encode())
    return folder


def tasks_dataset(path, **config):
    return {"type": "harbor_tasks", "config": {"path": path, **config}, "harbor": {"agent": "terminus-2"}, "reward": "harbor-tests"}


def calls(platform):
    return [(m, p) for m, p, _, _ in platform.writes()]


@pytest.fixture
def bench(platform, pulled):
    """A folder with one dataset, `bench`, over the tasks `a` and `b` of `tasks/bench/`; nothing of it is on the platform."""
    root = pulled.parent
    for name in ("a", "b"):
        write(root / "tasks" / "bench" / name, {**TASK, "instruction.md": f"Do {name}.\n"})
    edit(pulled, "datasets", lambda d: d.update(bench=tasks_dataset("tasks/bench")))
    return root


def push(bench, *args, code=0):
    out = invoke("push", str(bench / "configs"), *(args or ("--yes",)))
    assert out.exit_code == code, out.output
    return said(out)


def test_the_digest_of_a_folder_is_the_one_written_down(tmp_path):
    from openarena.folders import EMPTY_DIGEST, folder_digest

    assert folder_digest(tmp_path) == EMPTY_DIGEST == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    write(tmp_path, {"b.txt": "x\r\ny\r\n", "a/z.bin": b"\0\r\n", ".DS_Store": "left behind", "__pycache__/m.pyc": "left behind"})
    lines = f"a/z.bin\0{hashlib.sha256(bytes([0, 13, 10])).hexdigest()}\nb.txt\0{hashlib.sha256(b'x' + bytes([10]) + b'y' + bytes([10])).hexdigest()}\n"
    assert folder_digest(tmp_path) == hashlib.sha256(lines.encode()).hexdigest()
    write(tmp_path, {"Dockerfile": "FROM x"})
    assert folder_digest(tmp_path, without=("Dockerfile",)) == hashlib.sha256(lines.encode()).hexdigest()


def test_a_free_name_is_created_before_the_dataset_that_lists_it(platform, bench):
    text = push(bench)
    assert calls(platform) == [("POST", "/tasks/import"), ("POST", "/tasks/import"), ("POST", "/datasets")]
    assert platform.folders["tasks"]["a"] == {p: t.encode() for p, t in {**TASK, "instruction.md": "Do a.\n"}.items()}
    assert platform.entries("datasets")["bench"]["config"] == {"path": "tasks", "tasks": ["a", "b"]}
    assert "+ tasks.a (3 files, " in text and "3 added" in text


def test_a_second_push_writes_nothing_with_crlf_too(platform, bench):
    push(bench)
    before = len(platform.writes())
    assert "Nothing to push" in push(bench)
    file = bench / "tasks/bench/a/instruction.md"
    file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    assert "Nothing to push" in push(bench)
    assert len(platform.writes()) == before


def test_the_same_content_under_the_name_is_used_as_it_is(platform, bench):
    platform.folders["tasks"]["a"] = {p: t.encode() for p, t in {**TASK, "instruction.md": "Do a.\n"}.items()}
    push(bench)
    assert calls(platform) == [("POST", "/tasks/import"), ("POST", "/datasets")]


def test_a_task_the_dataset_uses_there_is_updated_and_what_goes_is_named(platform, bench):
    push(bench)
    platform.folders["tasks"]["a"]["notes/old.txt"] = b"mine"
    write(bench / "tasks/bench/a", {"instruction.md": "Do a, better.\n"})
    before = len(platform.writes())
    text = push(bench, "--dry-run")
    assert "~ tasks.a (3 files, " in text and "notes/old.txt" in text and len(platform.writes()) == before
    push(bench)
    assert calls(platform)[before:] == [("PUT", "/tasks/a")]
    assert platform.folders["tasks"]["a"]["instruction.md"] == b"Do a, better.\n" and "notes/old.txt" not in platform.folders["tasks"]["a"]


def test_a_name_something_else_uses_is_sent_as_folder_task_then_updated_there(platform, bench):
    platform.folders["tasks"]["a"] = {"task.toml": b"someone else's"}
    assert "bench-a" in push(bench)
    assert platform.entries("datasets")["bench"]["config"]["tasks"] == ["bench-a", "b"]
    assert "Nothing to push" in push(bench)
    write(bench / "tasks/bench/a", {"instruction.md": "Again.\n"})
    push(bench)
    assert calls(platform)[-1] == ("PUT", "/tasks/bench-a")
    assert platform.folders["tasks"]["a"] == {"task.toml": b"someone else's"}


def test_two_names_taken_by_other_content_stop_the_push(platform, bench):
    platform.folders["tasks"].update({"a": {"task.toml": b"x"}, "bench-a": {"task.toml": b"y"}})
    text = push(bench, code=1)
    assert "nothing was pushed" in text and "bench-a" in text and "left from an earlier push" in text and not platform.writes()


def test_two_datasets_with_one_task_name_and_other_content(platform, bench):
    write(bench / "tasks/other/a", TASK)
    edit(bench / "configs", "datasets", lambda d: d.update(other=tasks_dataset("tasks/other"), again=tasks_dataset("tasks/bench", tasks=["a"])))
    push(bench)
    lists = {n: platform.entries("datasets")[n]["config"]["tasks"] for n in ("bench", "other", "again")}
    assert lists == {"bench": ["a", "b"], "other": ["other-a"], "again": ["a"]}
    assert "Nothing to push" in push(bench)


def test_a_task_changed_there_meanwhile_is_not_overwritten(platform, bench, monkeypatch):
    push(bench)
    write(bench / "tasks/bench/a", {"instruction.md": "Mine.\n"})
    send = remote.RemoteExecutor.replace_folder

    def meanwhile(self, *args):
        platform.folders["tasks"]["a"]["instruction.md"] = b"Theirs."
        return send(self, *args)

    monkeypatch.setattr(remote.RemoteExecutor, "replace_folder", meanwhile)
    assert "changed on the platform" in push(bench, code=1)
    assert platform.folders["tasks"]["a"]["instruction.md"] == b"Theirs."


def test_a_dataset_whose_task_was_not_sent_is_not_sent(platform, bench):
    platform.deny_import = "You need tasks.write in default."
    text = push(bench, code=1)
    assert "tasks.write" in text and "datasets.bench: not sent" in text
    assert "bench" not in platform.entries("datasets")


def test_a_platform_without_the_endpoints_gets_the_registries_and_says_why(platform, bench):
    platform.takes_folders = False
    write(bench / "environments/python/environment", {"requirements.txt": "x\n"})
    text = push(bench)
    assert calls(platform) == [("POST", "/datasets")]
    assert platform.entries("datasets")["bench"]["config"] == {"path": "tasks/bench"}
    assert text.count("does not take") == 1 and "stay here" in text


def test_a_member_who_may_not_see_tasks_still_pushes_the_registries(platform, bench):
    platform.deny[("POST", "/tasks")] = (403, "You need tasks.view in default.")
    text = push(bench)
    assert calls(platform) == [("POST", "/datasets")] and "tasks.view" in text and "stay here" in text


def test_a_task_that_is_only_on_the_platform_keeps_its_name(platform, bench):
    push(bench)
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(tasks=["a", "far"]))
    assert "far" in push(bench, code=1)
    platform.folders["tasks"]["far"] = {"task.toml": b""}
    push(bench)
    assert platform.entries("datasets")["bench"]["config"]["tasks"] == ["a", "far"]


def test_environment_files_go_after_the_entry_without_what_the_platform_writes(platform, bench):
    edit(bench / "configs", "environments", lambda e: e.update(box={"dockerfile": "FROM x\n"}))
    write(bench / "environments/box", {"task.toml": "mine", "environment/Dockerfile": "FROM y\n", "environment/data/r.txt": "r\n"})
    push(bench)
    assert calls(platform)[-1] == ("PUT", "/environments/box/files")
    assert platform.folders["environments"]["box"] == {"environment/data/r.txt": b"r\n"}
    assert "Nothing to push" in push(bench)
    platform.folders["environments"]["box"]["environment/gone.txt"] = b""
    text = push(bench, "--dry-run")
    assert "gone.txt" in text and "removes environment/gone.txt" in text and "Dockerfile" not in text


def test_the_digest_is_the_one_harbor_gives_a_task(tmp_path):
    from harbor.publisher.packager import Packager

    from openarena.folders import folder_digest

    write(tmp_path, {**TASK, "environment/Dockerfile": "FROM x\n", "environment/B/a.bin": b"\0\1", "environment/b.txt": "b\n", "solution/solve.sh": "true\n"})
    assert folder_digest(tmp_path) == Packager.compute_content_hash(tmp_path)[0]


def theirs(platform, *tasks, name="theirs"):
    """A colleague's dataset on the platform, over `tasks` (none: every task of the workspace)."""
    config = {"path": "tasks", **({"tasks": list(tasks)} if tasks else {})}
    platform.entries("datasets")[name] = {**tasks_dataset("tasks"), "config": config}


def lists(platform, name="bench"):
    return platform.entries("datasets")[name]["config"]["tasks"]


@pytest.mark.parametrize("pulled_too", [False, True])
def test_a_task_shared_with_a_colleague_is_not_updated(platform, bench, pulled_too):
    platform.folders["tasks"]["a"] = {p: t.encode() for p, t in {**TASK, "instruction.md": "Do a.\n"}.items()}
    theirs(platform, "a")
    if pulled_too:
        edit(bench / "configs", "datasets", lambda d: d.update(theirs=tasks_dataset("tasks", tasks=["a"])))
    push(bench)
    assert lists(platform) == ["a", "b"]
    write(bench / "tasks/bench/a", {"instruction.md": "Mine now.\n"})
    text = push(bench)
    assert lists(platform) == ["bench-a", "b"] and lists(platform, "theirs") == ["a"]
    assert platform.folders["tasks"]["a"]["instruction.md"] == b"Do a.\n"
    assert "gains bench-a; no longer runs a" in text
    assert "Nothing to push" in push(bench)


def test_an_update_names_the_datasets_that_run_the_task(platform, bench):
    push(bench)
    theirs(platform, name="everything")
    write(bench / "tasks/bench/a", {"instruction.md": "Again.\n"})
    assert "replaces the task there, run by bench, everything" in push(bench, "--dry-run")


def test_a_dataset_that_listed_no_task_says_what_it_loses(platform, bench):
    platform.folders["tasks"].update({"a": {"task.toml": b"theirs"}, "old": {"task.toml": b""}})
    theirs(platform, name="bench")
    text = push(bench)
    assert "ran every task of the workspace" in text and "gains bench-a, b; no longer runs a, old" in text
    assert platform.folders["tasks"]["a"] == {"task.toml": b"theirs"}


def test_a_dataset_keeps_the_name_it_uses_there(platform, bench):
    platform.folders["tasks"]["a"] = {"task.toml": b"x"}
    push(bench)
    assert lists(platform) == ["bench-a", "b"]
    del platform.folders["tasks"]["a"]  # free now, and still not its name
    assert "Nothing to push" in push(bench)
    platform.folders["tasks"]["a"] = {"task.toml": b"x"}
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(tasks=["a", "b"]))
    (bench / "tasks").rename(bench / "elsewhere")
    assert "Nothing to push" in push(bench)


def test_a_second_name_that_is_another_task_of_the_folder_is_not_used(platform, bench):
    write(bench / "tasks/bench/bench-a", TASK)
    platform.folders["tasks"]["a"] = {"task.toml": b"x"}
    assert "another task of the same folder" in push(bench, code=1) and not platform.writes()


def test_only_what_linux_runs_goes_with_lf(platform, bench):
    crlf, lf = b"#!/bin/bash\r\nexit 0\r\n", b"#!/bin/bash\nexit 0\n"
    files = {"tests/test.sh": crlf, "run": crlf, "environment/Dockerfile": b"FROM x\r\n", "data.csv": b"a\r\nb\n", "x.bin": b"\0\r\n", "odd.sh": b"a\r\r\n"}
    write(bench / "tasks/bench/a", files)
    push(bench)
    held = platform.folders["tasks"]["a"]
    assert {p: held[p] for p in files} == {**files, "tests/test.sh": lf, "run": lf, "environment/Dockerfile": b"FROM x\n"}
    assert "Nothing to push" in push(bench)


@pytest.mark.parametrize("why", ["older", "denied"])
def test_when_the_folders_stay_a_dataset_there_keeps_its_tasks(platform, bench, why):
    push(bench)
    if why == "older":
        platform.takes_folders = False
    else:
        platform.deny[("POST", "/tasks")] = (403, "You need tasks.view in default.")
    edit(bench / "configs", "datasets", lambda d: d["bench"].update(description="new words"))
    text = push(bench)
    assert platform.writes()[-1][3] == {"description": "new words"} and "Not sent, the `path` and `tasks` of datasets.bench" in text


@pytest.mark.parametrize("why", ["older", "denied"])
def test_when_the_folders_stay_the_other_settings_still_go(platform, bench, why):
    push(bench)
    if why == "older":
        platform.takes_folders = False
    else:
        platform.deny[("POST", "/tasks")] = (403, "You need tasks.view in default.")
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(limit=5))
    push(bench)
    assert platform.entries("datasets")["bench"]["config"] == {"path": "tasks", "tasks": ["a", "b"], "limit": 5}
    text = push(bench)
    assert "Nothing else to push" in text and "already has" not in text and "datasets.bench" in text
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(path="tasks", tasks=["a", "b", "c"]))
    text = push(bench)
    assert lists(platform) == (["a", "b", "c"] if why == "older" else ["a", "b"]) and ("Not sent" in text) == (why == "denied")


def test_an_older_platform_gets_the_rest_when_a_path_has_no_task_here(platform, bench):
    platform.takes_folders = False
    (bench / "tasks").rename(bench / "elsewhere")
    edit(bench / "configs", "models", lambda m: m.update(fresh={"model": "openai/fresh"}))
    push(bench)
    assert calls(platform) == [("POST", "/models"), ("POST", "/datasets")]


def test_a_task_only_there_is_not_replaced_by_another_of_its_dataset(platform, bench):
    platform.folders["tasks"].update({"a": {"task.toml": b"x"}, "bench-a": {"task.toml": b"only there"}})
    theirs(platform, "bench-a", name="bench")
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(tasks=["bench-a", "a"]))
    assert "another task of the same folder" in push(bench, code=1) and not platform.writes()
    del platform.folders["tasks"]["a"]
    push(bench)
    assert lists(platform) == ["bench-a", "a"] and platform.folders["tasks"]["bench-a"] == {"task.toml": b"only there"}


def test_a_path_with_no_task_stops_the_push_unless_the_platform_has_it_so(platform, bench):
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(path="tasks/bnech"))
    assert "tasks/bnech` of datasets.bench finds no task folder" in push(bench, code=1) and not platform.writes()
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(path="tasks"))
    theirs(platform, name="bench")
    assert "Nothing to push" in push(bench)


def test_a_path_is_read_with_the_env_file(platform, bench):
    (bench / ".env").write_text("TASKS_DIR=tasks/bench\n")
    edit(bench / "configs", "datasets", lambda d: d["bench"]["config"].update(path="${TASKS_DIR}"))
    push(bench)
    assert lists(platform) == ["a", "b"]


@pytest.mark.parametrize("order", [("first", "second", "far"), ("far", "second", "first")])
def test_the_order_of_the_datasets_changes_nothing(platform, bench, order):
    write(bench / "tasks/one/t", {**TASK, "instruction.md": "One.\n"})
    write(bench / "tasks/two/t", {**TASK, "instruction.md": "Two.\n"})
    entries = {"first": tasks_dataset("tasks/one"), "second": tasks_dataset("tasks/two"), "far": tasks_dataset("nowhere", tasks=["t"])}
    edit(bench / "configs", "datasets", lambda d: d.update({n: entries[n] for n in order}))
    push(bench)
    assert [lists(platform, n) for n in ("first", "second", "far")] == [["t"], ["two-t"], ["t"]]


def test_an_environment_with_no_folder_here_keeps_its_files_there(platform, bench):
    platform.folders["environments"]["python"] = {"environment/requirements.txt": b"x"}
    push(bench)
    assert "/environments/python/files" not in [p for _, p in calls(platform)]


@pytest.mark.parametrize(
    "path, content, why",
    [
        (".env", "A=1", ".env"),
        ("prod.env", "A=1", ".env"),
        (".envrc", "A=1", ".env"),
        (".netrc", "A=1", ".env"),
        (".npmrc", "A=1", ".env"),
        (".pypirc", "A=1", ".env"),
        ("tests/u16.txt", "x hunter2hunter2".encode("utf-16"), "MY_PASSWORD"),
        ("tests/q.json", json.dumps({"a": json.dumps({"p": 'quo"ted\\secret'})}), "QUOTED_TOKEN"),
        ("tests/nl.txt", "a\\nsk-proj-0123456789abcdefghijklmn", "API key"),
        ("tests/arena.txt", "arena_0123456789ab_abcdefghij-klmnopqrst_uvwxyz", "API key"),
        ("tests/pgp.asc", "-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG v2\n\nlQOYBF\n", "private key"),
        ("tests/kube.yaml", "client-key-data: " + base64.b64encode(b"-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAxxxx\n").decode(), "private key"),
        ("tests/.env.local", "A=1", ".env"),
        ("id_ed25519", "x", "private key"),
        ("tests/server.txt", "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n", "private key"),
        ("tests/k.txt", "key = sk-proj-0123456789abcdefghijklmn", "key"),
        ("tests/k.txt", "is hunter2hunter2 it", "MY_PASSWORD"),
        ("tests/k.txt", "is named-in-a-config it", "PLAIN_NAME"),
        ("tests/k.txt", "is only-in-dotenv it", "DOTENV_TOKEN"),
        ("1/2/3/4/5/6/7/8/9/10/11/12/f", "", "12 levels"),
        ("big.bin", None, "20 MB"),
    ],
)
def test_what_may_not_travel_stops_the_push_and_is_named(platform, bench, monkeypatch, path, content, why):
    monkeypatch.setenv("MY_PASSWORD", "hunter2hunter2")
    monkeypatch.setenv("QUOTED_TOKEN", 'quo"ted\\secret')
    monkeypatch.setenv("PLAIN_NAME", "named-in-a-config")
    (bench / ".env").write_text("DOTENV_TOKEN=only-in-dotenv\n")
    edit(bench / "configs", "models", lambda m: m.update(fresh={"model": "openai/x", "description": "${PLAIN_NAME}"}))
    write(bench / "tasks/bench/a", {path: b"\0" * (20 * 2**20 + 1) if content is None else content})
    text = push(bench, code=1)
    assert "nothing was pushed" in text and why in text and path in text.replace(" ", "") and not platform.writes()
    assert "hunter2hunter2" not in text and "0123456789abcdef" not in text


def test_a_template_of_env_and_ordinary_text_travel(platform, bench):
    write(bench / "tasks/bench/a", {".env.example": "A=\n", "c.pem": "-----BEGIN CERTIFICATE-----\nMIIEpAIBAAKCAQEA\n", "k.yaml": "certificate-authority-data: " + base64.b64encode(b"-----BEGIN CERTIFICATE-----\nMIIEpAIBAAKCAQEAxxxx\n").decode(), "s.sh": "grep '-----BEGIN PRIVATE KEY-----' f\n", "u": "postgres://u:postgres@db/x sk-toggleable__content-label"})
    push(bench)


def test_a_link_that_leaves_the_folder_stops_the_push_and_one_inside_travels(platform, bench):
    task = bench / "tasks/bench/a"
    try:
        (task / "same.md").symlink_to(task / "instruction.md")
    except OSError:
        pytest.skip("symlinks are not allowed here")
    push(bench)
    assert platform.folders["tasks"]["a"]["same.md"] == b"Do a.\n"
    before = len(platform.writes())
    (task / "out").symlink_to(bench / "configs")
    assert "link" in push(bench, code=1) and len(platform.writes()) == before


@pytest.mark.parametrize("name", ["x" * 65, "has space"])
def test_a_task_name_the_platform_cannot_hold_stops_the_push(platform, bench, name):
    write(bench / "tasks/bench" / name, TASK)
    assert "64" in push(bench, code=1) and not platform.writes()


# -- push: nothing edited, nothing sent ---------------------------------------------------------------------------------


def test_a_second_push_of_a_new_workspace_finds_no_change(platform, tmp_path):
    for entries in platform.store.values():
        entries.clear()
    init(tmp_path)
    push(tmp_path)
    assert platform.entries("datasets")["hello-tasks"]["harbor"] == {"agent": "terminus-2"}
    before = len(platform.writes())
    assert "Nothing to push" in push(tmp_path)
    assert len(platform.writes()) == before


@pytest.mark.parametrize("agent", ["codex", "terminus-2"])
def test_pull_writes_a_block_without_its_defaults_and_names_the_agent(platform, pulled, agent):
    platform.entries("datasets")["hello-tasks"]["harbor"] = {"agent": agent}
    assert invoke("pull", str(pulled), "--force").exit_code == 0
    assert registries(pulled)["datasets"]["hello-tasks"]["harbor"] == {"agent": agent}
    assert "Up to date" in invoke("pull", str(pulled)).output
    assert "Nothing to push" in push(pulled.parent)


def test_a_field_of_a_block_taken_out_goes_back_to_its_default(platform, pulled):
    platform.entries("datasets")["hello-tasks"]["harbor"] = {"agent": "codex", "timeout_sec": 600}
    edit(pulled, "datasets", lambda d: d["hello-tasks"].update(harbor={"agent": "codex"}))
    assert "~ datasets.hello-tasks: harbor" in push(pulled.parent)
    assert [w[1:] for w in platform.writes()] == [("/datasets/hello-tasks", "default", {"harbor": {"agent": "codex"}})]
    assert "Nothing to push" in push(pulled.parent)


def test_a_misspelled_field_of_a_block_stops_the_push(platform, pulled):
    edit(pulled, "datasets", lambda d: d["hello-tasks"].update(harbor={"agent": "terminus-2", "timeout": 600}))
    assert "timeout" in push(pulled.parent, code=1) and not platform.writes()


ROWS = {"type": "local", "config": {"path": "x.jsonl", "input_template": "{{ q }}\n"}}


@pytest.mark.parametrize(
    "section, file, there",
    [
        ("environments", {"dockerfile": "FROM x\n"}, {"dockerfile": "FROM x"}),
        (
            "environments",
            {"docker_image": "x", "healthcheck": {"command": "true"}},
            {"docker_image": "x", "healthcheck": {"command": "true", "interval_sec": 5.0, "timeout_sec": 30.0, "start_period_sec": 0.0, "start_interval_sec": 5.0, "retries": 3}},
        ),
        (
            "environments",
            {"docker_image": "x", "clock": {"start": "2026-01-05T10:00:00+01:00"}},
            {"docker_image": "x", "clock": {"start": "2026-01-05T09:00:00Z", "rate": 0.0}},
        ),
        (
            "leaderboards",
            {"title": "T", "dataset_tags": {"include": ["Math"]}, "budgets": [{"metric": "cost", "op": "lte", "value": 1}]},
            {"title": "T", "dataset_tags": {"include": ["math"], "exclude": []}, "budgets": [{"metric": "cost", "op": "lte", "value": 1.0}]},
        ),
        ("a2a_agents", {"url": "https://a.example/"}, {"url": "https://a.example", "headers": {}, "card_path": None, "timeout_sec": 300.0}),
        (
            "datasets",
            {**ROWS, "agent": {"mcp_servers": ["tools"], "max_iterations": 5}},
            {**ROWS, "agent": {"type": "function_calling", "mcp_servers": ["tools"], "max_iterations": 5}},
        ),
        # A platform newer than this openarena, and an agent class this computer does not allow.
        ("datasets", {"type": "harbor_tasks", "harbor": {}}, {"type": "harbor_tasks", "harbor": {**HARBOR, "added_since": None}}),
        ("datasets", {"type": "harbor_tasks", "harbor": {"agent": "own.agents:Mine"}}, {"type": "harbor_tasks", "harbor": {**HARBOR, "agent": "own.agents:Mine"}}),
    ],
)
def test_what_the_platform_fills_in_or_tidies_is_no_change(section, file, there):
    plan = sync.plan(section, {"e": file}, {"e": there})
    assert plan.same == ["e"], plan.change


@pytest.mark.parametrize(
    "file, there",
    [
        ({"harbor": {"agent": "codex"}}, {"harbor": HARBOR}),
        ({"harbor": {}}, {"harbor": {**HARBOR, "timeout_sec": 600.0}}),
        ({"harbor": {"timeout_sec": 600}}, {"harbor": HARBOR}),
        ({"harbor": {}}, {"harbor": {**HARBOR, "added_since": 3}}),
        # Text the engine reads as written, and an agent's own settings, where None is a value.
        ({"config": {**ROWS["config"], "input_template": "{{ q }}"}}, {"config": ROWS["config"]}),
        ({"agent": {"mcp_servers": ["tools"], "max_iterations": None}}, {"agent": {"mcp_servers": ["tools"]}}),
    ],
)
def test_a_real_change_in_a_block_is_found(file, there):
    (field,) = file
    base = {"type": "harbor_tasks"} if field == "harbor" else ROWS
    plan = sync.plan("datasets", {"e": {**base, **file}}, {"e": {**base, **there}})
    assert list(plan.change["e"]) == [field]


def test_an_infinite_number_in_a_config_is_not_a_missing_one():
    entry, unset = ({"type": "exact_match", "config": {"max_value": v}} for v in (float("inf"), None))
    assert sync.plan("rewards", {"e": entry}, {}).add == {"e": entry}
    assert sync.plan("rewards", {"e": entry}, {"e": entry}).same == ["e"]
    assert sync.plan("rewards", {"e": entry}, {"e": unset}).change == {"e": {"config": entry["config"]}}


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
