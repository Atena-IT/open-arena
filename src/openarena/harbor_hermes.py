# License Apache 2.0: (c) 2026 Atena-Reply

"""Harbor's Hermes agent, with an install today's Hermes passes.

Harbor 0.27 installs Hermes under `~/.hermes` from the installer on Hermes's `main`, runs it under
`HERMES_HOME=/tmp/hermes` and checks it with `hermes version`, a command Hermes dropped (harbor-framework/harbor#3091).
Under that second root today's `hermes chat` fails at once (`No module named 'ruamel'`), and on a 1 GiB sandbox the
installer itself exits 1: its web UI build runs out of memory, a product `hermes chat` does not use and no installer
option skips. So Hermes is installed from a pinned release on the sandbox's disk, `/tmp/hermes` links to it, and the
hermes command, not the installer's exit code, says whether it works. An image that already holds the release asked
for in /opt/hermes, owned by the trial's user (`[ -O ]`: the platform's `hermes` template, as root), skips the install:
the trial links /tmp/hermes to it. `run_trial` runs this class for `hermes`. It also reads the usage Hermes records
in its database, which Harbor reads as 0 tokens and no cost: the run's, its subagents' and its auxiliary calls'.
Remove it once Harbor's own Hermes installs and counts it.
"""

import asyncio
import json
import re
import shlex
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path

from harbor.agents.installed.hermes import Hermes as HarborHermes

from openarena.config.entries import AGENT_VERSIONS
from openarena.harbor_agents import _count, _priced

HOME = "/tmp/hermes"  # the root Harbor's run exports: here a link to the install on the sandbox's disk
# E2B's /tmp is small: a 1 GiB sandbox ran out of space there cloning Hermes. The 3 GB install goes on the disk.
DISK = "$HOME/.hermes"
# Where an image with Hermes already in it keeps it (the platform's `hermes` environment template): its install, its
# command in /usr/local/bin. A trial on such an image skips the install when that Hermes is the release asked for and
# its folder is the trial user's: Hermes refuses a data root another user owns (`unsafe_control_path`). Harbor runs E2B
# commands as root unless the task names a user; a task that does installs as before.
IMAGE = "/opt/hermes"
FOUND = f'{{ [ -d {IMAGE}/hermes-agent ] && [ -O {IMAGE} ] && HERMES_HOME={IMAGE} PATH="/usr/local/bin:$PATH" hermes --version 2>/dev/null | head -n 1; }} || true'
# The commit each pinned release checks out (its tag's), on Hermes's main: bumping `AGENT_VERSIONS["hermes"]` without its
# commit here fails at import, so the two cannot drift apart.
COMMITS = {"v0.23.4": "8fc0374447313e276f6b9a2764bfc750190c966a"}
RELEASE = AGENT_VERSIONS["hermes"]
COMMIT = COMMITS[RELEASE]
INSTALL_SH = f"https://raw.githubusercontent.com/NousResearch/hermes-agent/{RELEASE}/scripts/install.sh"
# The installer's log, where Harbor downloads the agent's logs even when the setup fails or times out; else the home.
LOG_DIR = "/logs/agent"
# The one rule for where the log is, in every command: under `LOG_DIR` when it can be written there, else the home.
LOG = f'log={LOG_DIR}/hermes-install.log; {{ mkdir -p {LOG_DIR} && touch "$log"; }} 2>/dev/null || log="$HOME/.hermes-install.log"'
# Hermes's database, copied into the logs after the run with its write-ahead log (Harbor downloads that folder). It holds
# the usage the session export Harbor reads leaves out: the sessions of the subagents `delegate_task` starts, and the
# auxiliary calls (context compression, titles, vision), kept on their own table.
STATE = "hermes-state"
COPY_STATE = f"mkdir -p {LOG_DIR}/{STATE} && cp {HOME}/state.db* {LOG_DIR}/{STATE}/"
USAGE = "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, estimated_cost_usd, actual_cost_usd"
SPENT = " + ".join(f"COALESCE({c}, 0)" for c in USAGE.split(", ")[:4]) + " > 0"
# The installer, the script that runs it detached, its process and, once it ends, its exit code: removed once read.
INSTALLER, RUNNER = '"$HOME/.hermes-installer.sh"', '"$HOME/.hermes-install-runner.sh"'
PID, RC = '"$HOME/.hermes-install.pid"', '"$HOME/.hermes-install.rc"'
# Seconds between the short commands that ask whether the installer has ended. It runs detached: a staging trial lost E2B's
# command stream about 7 minutes into one long install command, so no command here lasts more than a few seconds.
POLL = 20
# Polls in a row that may fail (the sandbox did not answer) before the install gives up: one transient error is not the install's.
ASK_TRIES = 3
# The installer's last failure lines, each cut to its end (`exited 137`): a platform keeps only the end of an error. Only
# its own marks (`fatal:`, `✗`, `⚠`, `exited N`): a full disk prints `error: unable to write file <name>` per file, and a
# name may hold `fail`.
SAID = (
    "{ grep -E '^[[:space:]]*(fatal:|✗|⚠)|exited [0-9]+' \"$log\" || tail -n 3 \"$log\"; } | tail -n 3 | grep -oE '.{0,200}$'"
)
# A poll's last line: the exit code once the installer ended (the file is the truth), `running` while its process lives and
# is not a zombie (a dead child nobody reaped still answers `kill -0`), `gone` otherwise. POSIX sh, as any sandbox's shell.
ASK = (
    f"if [ -s {RC} ]; then tail -n 1 {RC}; "
    f'elif p=$(cat {PID} 2>/dev/null) && kill -0 "$p" 2>/dev/null && '
    "[ \"$(sed -E 's/.*\\) ([A-Z]).*/\\1/' /proc/$p/stat 2>/dev/null)\" != Z ]; then echo running; "
    "else echo gone; fi"
)


def asked(stdout: str | None) -> str | None:
    """What a poll said, from its last line only (a login shell may print before it): an exit code, `running` or `gone`;
    None for anything else, a poll to ask again."""
    lines = (stdout or "").strip().splitlines()
    last = lines[-1].strip() if lines else ""
    return last if last.isdigit() or last in ("running", "gone") else None


def sessions(path: Path) -> list[dict]:
    """The session records of Hermes's export (`hermes sessions export`, one JSON object a line), or none: no file, unreadable."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return []
    found = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            found.append(record)
    return found


def usage(folder: Path) -> list[dict]:
    """The usage rows of Hermes's database as the run copied it into `folder`: every session's (the run's, its subagents',
    those compression started) and every auxiliary call's (a `task` set: the rows without one repeat a session's own
    calls). A row with no tokens, a session that made no call, is left out. No copy, or one that cannot be read: nothing."""
    path = folder / "state.db"
    try:
        # Read only: the trial's copy is left as copied, never checkpointed (a WAL-mode file still gets its -shm beside it).
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(f"SELECT {USAGE} FROM sessions WHERE {SPENT}").fetchall()
            rows += db.execute(f"SELECT {USAGE} FROM session_model_usage WHERE task != '' AND {SPENT}").fetchall()
    except sqlite3.Error:
        return []
    return [dict(row) for row in rows]


def total(records: list[dict], key: str) -> float | None:
    """`key` summed over the records that say it as a usage number, or None when none does."""
    values = [v for r in records if (v := _count(r.get(key))) is not None]
    return sum(values) if values else None


class Hermes(HarborHermes):
    # The installer took 10 to 11 min on one local core with 1 GiB, and more than Harbor's 1200 s on a 1 vCPU E2B sandbox.
    DEFAULT_SETUP_TIMEOUT_SEC = 1800.0

    def get_version_command(self) -> str | None:
        return f'export PATH="$HOME/.local/bin:$PATH" HERMES_HOME={HOME}; hermes --version'

    def parse_version(self, stdout: str) -> str:
        # `--version` goes on with the install directory, Python and SDK versions: the first line names the release.
        return stdout.strip().splitlines()[0] if stdout.strip() else ""

    async def run(self, instruction, environment, context) -> None:
        try:
            await super().run(instruction, environment, context)
        finally:
            with suppress(Exception):  # as Harbor's own export: a copy that fails leaves the export's usage
                await self.exec_as_agent(environment, command=COPY_STATE, timeout_sec=30)

    # Harbor sums a `usage` on each message of Hermes's session export, and Hermes writes none there: only the
    # session's totals, on its record (`input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens`,
    # `actual_cost_usd`, `estimated_cost_usd`). So every trial read 0 tokens and no cost. Harbor's numbers stand when it
    # found any. The rows are read from Hermes's database when the run copied it, with the subagents and auxiliary calls
    # the export leaves out; else from the export, the run's own sessions. Input counts the cache, as Harbor's does
    # (`n_cache_tokens` the reads). The cost is Hermes's own, actual else its estimate, when every row has one above 0;
    # else the tokens at the arena's price, as SWE-agent's: only the fresh input and the output, since that price has no
    # cache rates and the cache at the full input rate would overcharge (the cache is left out: a floor). So an auxiliary
    # call Hermes could not price sends the whole cost to the arena's price for the trial's model. Nothing reported stays None.
    # shortcut: every session in the database counts, so a Harbor resume of the same session counts its earlier turns
    # again and an image whose Hermes already holds sessions counts theirs too; the arena runs no resume. Check an image's
    # `state.db` before it holds sessions of its own.
    def populate_context_post_run(self, context) -> None:
        super().populate_context_post_run(context)
        records = usage(Path(self.logs_dir) / STATE) or sessions(Path(self.logs_dir) / "hermes-session.jsonl")
        fresh, read, written, out = (total(records, k) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        if not context.n_input_tokens:  # Harbor's 0 is "found none": what the session says, else unknown
            context.n_input_tokens = int(fresh + (read or 0) + (written or 0)) if fresh is not None else None
            if fresh is not None and read is not None:
                context.n_cache_tokens = int(read)
        context.n_output_tokens = context.n_output_tokens or (int(out) if out is not None else None)
        if not context.cost_usd:
            own = [_count(r.get("actual_cost_usd")) or _count(r.get("estimated_cost_usd")) for r in records]
            context.cost_usd = sum(own) if own and all(own) else _priced(self.model_name, int(fresh) if fresh is not None else None, context.n_output_tokens)

    async def install(self, environment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "git", "ripgrep", "xz"))
        # A version asked for in the trial's config is a branch or tag, as in Harbor; else the pinned release. Not `_version`
        # alone: a first setup fills it with what `--version` printed, which a second setup would pass as a branch.
        tree = f"--branch {shlex.quote(self._version)}" if self._version_was_pinned else f"--commit {COMMIT}"
        # Already in the image, at the release asked for: linked and checked, nothing installed (seconds, not 30 minutes).
        wanted = self._version if self._version_was_pinned else RELEASE
        found = ((await self.exec_as_agent(environment, command=FOUND)).stdout or "").strip()
        if re.search(rf"(?<![\w.]){re.escape(wanted)}(?![\w.])", found):
            self.logger.debug(f"Hermes {wanted} is in the image at {IMAGE}: its install is skipped")
            await self.exec_as_agent(environment, command="; ".join((
                "set -uo pipefail",
                f'export HERMES_HOME={IMAGE} PATH="/usr/local/bin:$HOME/.local/bin:$PATH"',
                'rm -f "$HERMES_HOME/.env"',
                'mkdir -p "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories"',
                f'{{ rm -rf {HOME} && ln -s "$HERMES_HOME" {HOME}; }} || {{ echo "could not link {HOME} to the image\'s Hermes in $HERMES_HOME" >&2; exit 1; }}',
                f"export HERMES_HOME={HOME}",
                "hermes sessions list >/dev/null && hermes --version && exit 0",
                f'echo "the Hermes in the image ({IMAGE}, {wanted}) does not run" >&2; exit 1',
            )))
            return
        if found:  # an image with a Hermes that is not the one asked for: said, then installed as ever
            self.logger.debug(f"Hermes in the image at {IMAGE} says {found!r}, not {wanted}: installing {wanted}")
        await self.exec_as_agent(environment, command="; ".join((
            "set -uo pipefail",
            f'export HERMES_HOME={DISK} PATH="$HOME/.local/bin:$PATH"',
            'mkdir -p "$HERMES_HOME" || { echo "cannot create $HERMES_HOME for the Hermes install" >&2; exit 1; }',
            LOG,
            ': >"$log"',
            f"rm -f {PID} {RC} {INSTALLER} {RUNNER}",
            # Downloaded first: a failed download is its own error, with curl's message, and a page that is not a script
            # (empty, a proxy's HTML) is refused before bash runs it.
            f'curl -fsSL -o {INSTALLER} {INSTALL_SH} >>"$log" 2>&1 || {{ rc=$?; rm -f {INSTALLER}; echo "could not download the Hermes installer (curl exit $rc): $(tail -n 2 "$log")" >&2; exit "$rc"; }}',
            f'[ "$(head -c 2 {INSTALLER})" = "#!" ] || {{ echo "the Hermes installer download is empty or not a script; it begins: $(head -n 1 {INSTALLER} | cut -c1-120)" >&2; rm -f {INSTALLER}; exit 1; }}',
            # Detached, into the log only (Harbor names a failed command's error from words anywhere in its output, and the
            # installer prints thousands of file names), its exit code written when it ends.
            "printf '%s\\n' " + shlex.quote('bash "$1" --skip-setup "${@:4}" >>"$2" 2>&1; echo $? > "$3"') + f" > {RUNNER}",
            f'{{ command -v setsid >/dev/null && d=setsid || d=; }}; $d nohup bash {RUNNER} {INSTALLER} "$log" {RC} {tree} </dev/null >/dev/null 2>&1 & echo $! > {PID}',
        )))
        started = time.monotonic()
        said, failed = None, 0
        # Asked until it ends, within the setup's own limit (Harbor's timeout cancels this wait too, as one long command).
        while time.monotonic() - started < self.DEFAULT_SETUP_TIMEOUT_SEC:
            try:
                said = asked((await self.exec_as_agent(environment, command=ASK)).stdout)
                failed = 0
            except Exception:
                failed += 1
                if failed >= ASK_TRIES:
                    raise
                said = None
            if said not in (None, "running"):
                break
            await asyncio.sleep(POLL)
        self.logger.debug(f"Hermes's installer ended after {time.monotonic() - started:.0f} s: {said}")
        await self.exec_as_agent(environment, command="; ".join((
            "set -uo pipefail",
            f'export HERMES_HOME={DISK} PATH="$HOME/.local/bin:$PATH"',
            LOG,
            f"rc=$(tail -n 1 {RC} 2>/dev/null)",
            f"rm -f {PID} {RC} {INSTALLER} {RUNNER}",
            f'case "$rc" in ""|*[!0-9]*) echo "the Hermes installer stopped without an exit code (killed?); it reported:" >&2; {SAID} >&2; exit 1;; esac',
            # The installer's example .env (TERMINAL_TIMEOUT=60, ...) is not Harbor's: the run's config.yaml sets Hermes.
            'rm -f "$HERMES_HOME/.env"',
            'mkdir -p "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories"',
            f'{{ rm -rf {HOME} && ln -s "$HERMES_HOME" {HOME}; }} || {{ echo "could not link {HOME} to the install in $HERMES_HOME" >&2; exit 1; }}',
            f"export HERMES_HOME={HOME}",
            # The hermes command decides, not install.sh: on 1 GiB its web UI build runs out of memory, which `hermes chat` never uses.
            f'if hermes sessions list >/dev/null && hermes --version; then [ "$rc" -eq 0 ] || {{ echo "install.sh exited $rc, but the hermes command runs; it reported:"; {SAID}; }} >&2; exit 0; fi',
            f'echo "the hermes command does not run after install.sh (exit $rc), which reported:" >&2; {SAID} >&2; exit 1',
        )))
