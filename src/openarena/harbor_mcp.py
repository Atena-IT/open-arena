# License Apache 2.0: (c) 2026 Atena-Reply

"""Whether the MCP servers a Harbor task hands its agent can be reached from the sandbox the agent works in.

A task's server is a URL its agent's own client opens, or a command that client starts, inside the sandbox. A URL that
only holds on the arena's machine (`localhost`, a cluster's service name) or a command the image lacks is dead there,
and the agent, told of the server, answers without its tools: a score that says nothing about them.
`check_servers` runs a probe in the sandbox once the agent is installed, before it starts, and raises
`McpServerUnreachable`, which names each server and says why, so the cell fails with that reason.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# The probe exits with this when the image has no `curl`: it cannot say, so the check lets the server through.
NO_CLIENT = 90
# How long the sandbox gets to answer, in seconds; an HTTP server that takes longer is as good as dead to an agent.
PROBE_SECONDS = 10
_INITIALIZE = (
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
    '"capabilities":{},"clientInfo":{"name":"openarena-check","version":"1"}}}'
)


# The same probe for an image with Python and no curl: the same `HTTP <status>`, a refusal on stderr and exit 1.
_PYTHON_PROBE = f"""import sys, urllib.request as r, urllib.error as e
url, body = sys.argv[1], sys.argv[2]
accept = "application/json, text/event-stream" if body else "text/event-stream"
request = r.Request(url, data=body.encode() if body else None, headers={{"Accept": accept, "Content-Type": "application/json"}})
try:
    print("HTTP", r.urlopen(request, timeout={PROBE_SECONDS}).status, end="")
except e.HTTPError as error:
    print("HTTP", error.code, end="")
except Exception as error:
    sys.exit(str(error))
"""


class McpServerUnreachable(RuntimeError):
    """A task's MCP server cannot be reached from its sandbox; the message says which and why."""


def task_servers(task: Path) -> list[Any]:
    """The MCP servers `task`'s `task.toml` hands its agent (Harbor's `MCPServerConfig`s); none without a `task.toml`."""
    from harbor.models.task.config import TaskConfig

    toml = task / "task.toml"
    if not toml.is_file():
        return []
    environment = TaskConfig.model_validate_toml(toml.read_text(encoding="utf-8")).environment
    # The probe is a POSIX shell command: a Windows task is not asked.
    return [] if str(getattr(environment.os, "value", environment.os)).lower() == "windows" else environment.mcp_servers


def probe_command(server: Any) -> str:
    """The shell command that tests `server` from inside the sandbox; a Harbor `MCPServerConfig` in.

    A stdio server is its command found on the `PATH`. An HTTP one is asked the way its transport asks: a streamable
    HTTP server gets MCP's `initialize` posted, an SSE one its event stream opened (it never ends, so `curl` is cut at
    `PROBE_SECONDS`, after the status). It prints `HTTP <status>` (`000` when nothing answered) for `check_servers` to read.
    """
    if server.transport == "stdio":
        return f"command -v {shlex.quote(server.command)} >/dev/null 2>&1"
    body = _INITIALIZE if server.transport == "streamable-http" else ""
    ask = (
        f"-X POST -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' -d {shlex.quote(body)}"
        if body
        else "-H 'Accept: text/event-stream'"
    )
    curl = f"curl -sS -m {PROBE_SECONDS} -o /dev/null -w 'HTTP %{{http_code}}' {ask} {shlex.quote(server.url)}"
    python = f"python3 -c {shlex.quote(_PYTHON_PROBE)} {shlex.quote(server.url)} {shlex.quote(body)}"
    # An image of Harbor's installed agents has curl (their install uses it); terminus-2's may hold only Python.
    return f"if command -v curl >/dev/null 2>&1; then {curl}; elif command -v python3 >/dev/null 2>&1; then {python}; else exit {NO_CLIENT}; fi"


def _shown(url: str) -> str:
    """`url` as the failure names it: no user, password or query, where a key often rides, as the message reaches the run's page."""
    try:
        parts = urlsplit(url)
        host = f"[{parts.hostname}]" if ":" in (parts.hostname or "") else parts.hostname
        return f"{parts.scheme}://{host}{f':{parts.port}' if parts.port else ''}{parts.path}" if host else parts.scheme + "://"
    except ValueError:
        return "(an address that does not parse)"


def _why(server: Any, result: Any) -> str | None:
    """Why `server` cannot be reached, from its probe's `result`; None when it can, or when the sandbox cannot say."""
    if server.transport == "stdio":
        return (
            None
            if result.return_code == 0
            else f"its command `{server.command}` is not in the sandbox's image"
        )
    if result.return_code == NO_CLIENT:
        return None
    said = (result.stdout or "").rsplit("HTTP ", 1)[-1].strip()
    status = int(said) if said.isdigit() else 0
    if status == 0:
        # Some providers hand back both streams as one, so the reason may be on either.
        error = " ".join(f"{result.stderr or ''} {result.stdout or ''}".split())
        return (
            error.removeprefix("curl: ")
            if error
            else f"no answer within {PROBE_SECONDS} s"
        )
    # A key the task hands over as a header is the agent's to send; the probe sends none.
    if status in (401, 403) and server.headers:
        return None
    # Any other answer (400, 405, 406, 415, 421: a server judging the probe's request, not a dead one) proves it is there.
    if status in (401, 403, 404) or status >= 500:
        meaning = {
            401: "it wants credentials the task does not give",
            403: "it wants credentials the task does not give",
            404: "nothing serves MCP at that path",
        }
        return f"it answered HTTP {status}" + (
            f": {meaning[status]}" if status in meaning else ""
        )
    return None


# shortcut: the probe runs under the policy of the setup phase; an environment whose agent phase is stricter (`allowlist`,
# `none`) can pass it and still block the agent. Check the phase's own policy when an allowlisted run reports a silent server.
async def check_servers(environment: Any, servers: list[Any]) -> None:
    """Probe each of `servers` in `environment`; raise `McpServerUnreachable` naming every one that cannot be reached.

    `environment` is the trial's Harbor environment (anything with `exec`), `servers` its task's `MCPServerConfig`s.
    """
    failed = []
    for server in servers:
        try:
            result = await environment.exec(probe_command(server), timeout_sec=PROBE_SECONDS + 5)
            why = _why(server, result)
        except Exception as error:  # noqa: BLE001 - a probe that never finished (a lookup that hangs) is a server that does not answer
            why = f"the sandbox's probe did not finish within {PROBE_SECONDS + 5} s ({type(error).__name__})"
        if why is not None:
            where = server.command if server.transport == "stdio" else _shown(server.url)
            failed.append(
                f"MCP server {server.name!r} ({server.transport} {where}): {why}"
            )
    if failed:
        raise McpServerUnreachable(
            "; ".join(failed)
            + ". The agent would run without its tools: use a URL the sandbox can reach (not `localhost`) "
            "and a command its image holds, or remove the server from `mcp_servers:`."
        )
