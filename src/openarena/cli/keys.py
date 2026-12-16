# License Apache 2.0: (c) 2026 Atena-Reply

"""`openarena keys list` and `openarena keys revoke`: the API keys the platform holds for the signed-in person."""

from __future__ import annotations

import json
import os

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from openarena import login as signin

console = Console()


def _day(value: str | None) -> str:
    return value[:10] if value else "never"


def _scope(key: dict, named: dict) -> str:
    return signin.scope_name(key.get("scopes"), named)


def _credentials() -> signin.Credentials:
    credentials = signin.current()
    if credentials is None:
        raise click.ClickException("not signed in; run `openarena login`")
    return credentials


@click.group()
def keys() -> None:
    """The API keys the platform holds for you."""


@keys.command("list")
@click.option(
    "--json", "as_json", is_flag=True, help="Print the platform's list as JSON."
)
def list_command(as_json: bool) -> None:
    """List your API keys on the platform; the one this terminal uses is marked with *."""
    try:
        credentials = _credentials()
        found = signin.list_keys(credentials)
    except signin.LoginError as e:
        raise click.ClickException(str(e)) from None
    if as_json:
        click.echo(json.dumps(found, indent=2))
        return
    if not found:
        console.print("No API keys.")
        return
    mine = signin.token_id(credentials)
    # The platform's names for the scopes, asked once, and only when a key is limited.
    named = signin.presets(credentials) if any(key.get("scopes") is not None for key in found) else {}
    table = Table(box=None, pad_edge=False)
    for column in ("", "ID", "NAME", "SCOPE", "CREATED", "EXPIRES", "LAST USED"):
        table.add_column(column)
    for key in found:
        table.add_row(
            "*" if key["id"] == mine else "",
            key["id"],
            escape(key["name"]),
            _scope(key, named),
            _day(key.get("created_at")),
            _day(key.get("expires_at")),
            _day(key.get("last_used_at")),
        )
    console.print(table)


@keys.command("revoke")
@click.argument("key_id", metavar="ID")
def revoke_command(key_id: str) -> None:
    """Revoke the API key ID (see `openarena keys list`): it is refused from the next request on."""
    saved = signin.load()
    if saved is not None and signin.token_id(saved) == key_id:
        raise click.ClickException(
            "That is the API key this terminal is signed in with; `openarena logout` revokes it and forgets it."
        )
    try:
        credentials = _credentials()
        signin.revoke_key(credentials, key_id)
    except signin.LoginError as e:
        raise click.ClickException(str(e)) from None
    console.print(f"Revoked the API key {escape(key_id)}.")
    if os.environ.get(signin.ENV_API_KEY) and signin.token_id(credentials) == key_id:
        console.print(
            f"[yellow]{signin.ENV_API_KEY} is still set in this shell, and that API key no longer works.[/]"
        )
