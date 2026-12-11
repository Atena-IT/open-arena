# Security policy

## Supported versions

Security fixes go into the latest release of `openarena` and into `main`.
Older versions get no fixes: upgrade to the latest release.

## Reporting a vulnerability

Please do not report a vulnerability in a public issue, pull request or
discussion.

Report it privately on GitHub, from this repository's **Security** tab:
**[Report a vulnerability](https://github.com/Atena-IT/open-arena/security/advisories/new)**.
Only the maintainers see the report. Gabriele Durante
([@exdsgift](https://github.com/exdsgift)) and Cosimo Russo
([@kor80](https://github.com/kor80)) handle security reports for openarena.

A useful report says:

- the `open-arena` version (`uv tool list`, or `pip show open-arena`) and how
  you installed it;
- what an attacker can do, and what they need first (a workspace they wrote,
  a dataset they control, a server they run);
- the steps, or the smallest workspace, that show it. Leave your own keys out.

We confirm we received the report, keep you posted while we fix it, agree a
disclosure date with you, and publish a GitHub security advisory with the fix.
The advisory credits you unless you prefer otherwise.

## Scope

In scope: the `openarena` package and command in this repository, and the
workspace `openarena init` writes.

A flaw in a dependency (synalinks, Harbor, litellm, a provider's SDK) goes to
that project, unless openarena's own use of it is what makes it exploitable.

openarena runs what a workspace declares: a stdio MCP server's `command`, the
agents and sandboxes of a Harbor dataset, the providers it reads datasets from.
A workspace from someone you do not trust is code you do not trust. That an
untrusted workspace can run commands is not a vulnerability; a workspace that
does more than it declares is.
