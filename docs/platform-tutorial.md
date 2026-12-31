# Tutorial: the CLI and a platform

This tutorial takes you from a fresh terminal to a run on an Open Arena platform, and back. You sign in, pick a
workspace, look at what is there, run an evaluation, read its results, and keep a configs folder in sync with the
platform. The [CLI reference](cli.md) lists every option; this page shows the path through them, in order.

Where your operating system changes a step, the step has a tab for **macOS**, **Linux** and **Windows**. Pick yours
once: every tab on the page follows.

An Open Arena platform is the arena app a team runs: the engine behind a web app, with members, permissions and
leaderboards. `openarena` talks to it with an API key that acts as you.

!!! note "What the outputs below are"
    Every output on this page is real. It was captured against a platform running on one machine, with test data
    and no sign-in, so the address reads `http://localhost:3001`, the person is `Local user` and the organisation is
    `local`. On your platform you see its address, your name and your organisation. The Windows outputs come from
    PowerShell, the Linux ones from Ubuntu; macOS runs the same code as Linux, so its tabs show the same output.

## 1. Install

openarena is a Python package. Install it with [uv](https://docs.astral.sh/uv/), which also fetches the Python it needs.

=== "macOS"

    In Terminal, install uv, then open a new terminal so that `uv` is on your `PATH`:

    ```shell
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    Then openarena:

    ```shell
    uv tool install open-arena
    openarena --help
    ```

    Every command on this page runs here, local runs included.

=== "Linux"

    In a terminal, install uv, then open a new terminal so that `uv` is on your `PATH`:

    ```shell
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    Then openarena:

    ```shell
    uv tool install open-arena
    openarena --help
    ```

    Every command on this page runs here, local runs included.

=== "Windows"

    In PowerShell, install uv, then open a new PowerShell window so that `uv` is on your `PATH`:

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    Then openarena:

    ```powershell
    uv tool install open-arena
    openarena --help
    ```

    Every command on this page runs in PowerShell. `check` runs too, without the reward types and the dataset
    providers' settings (the platform checks them when you `push`). What runs a configs folder on this machine
    (`evaluations run` without `--remote`, `leaderboards run`) needs WSL2, the Linux that Windows ships, since the
    engine uses Unix-only Python modules: [the quickstart](index.md#1-install) has the steps, and the **Linux** tab
    is yours inside WSL2.

    A sign-in belongs to the shell it was made in. Signing in from WSL2 does not sign in PowerShell, nor the other
    way round: run `openarena login` in each.

To update it later, run `uv tool upgrade open-arena`.

## 2. Sign in

```shell
openarena login
```

With no address, `login` signs in to Open Arena's own platform. For another platform, such as a staging copy or
your company's deployment, give its web app's address:

```shell
openarena login --url https://staging.atena-openarena.com    # the staging platform
openarena login --url https://arena.example.com              # a private deployment
```

`login` also takes the address from `OPENARENA_URL`, and later commands use the platform you signed in to.

The terminal prints a code, alone on its line, then opens the platform's sign-in page in your browser:

```text
     RTPH-XMNQ

Check that your browser shows the same code, then approve.
Waiting for your approval (Ctrl-C to stop)...
```

Sign in to the platform in the browser if you are not already. The page shows the same code in a terminal box,
and what the key will be:

![The platform's "Sign in a terminal" page: the code RTPH-XMNQ in a terminal box, the key's name, where it was asked from, the organisation it acts in, "Full access", 30 days, and the Approve and Deny buttons](assets/tutorial/device-approve.webp){ width="560" }

1. **Check the code.** It must match your terminal's. Approve only a sign-in you started yourself: someone who sends
   you this page or a code is asking for a key to act as you.
2. **Read where it acts.** The key acts in the organisation shown under *Acts in*, as you, with your permissions.
   It never carries an admin role.
3. **Choose what it may do.** *Full access* lets the key do whatever you may. A narrower choice limits it: *read*
   looks, *run* also starts runs, *manage* also cancels and deletes them. `openarena login --scope run` asks for
   that choice up front; the person approving decides.
4. **Choose how long it lasts.** Blank is 30 days, at most 365. When it expires, run `openarena login` again.
5. **Approve.** The page says you can go back to your terminal.

The terminal, waiting meanwhile, is handed the key:

```text
Signed in to http://localhost:3001 as Local user in local.
The API key is in the system keyring; `openarena logout` revokes it.
The API key has no limit of its own: it may do whatever you may.
```

Where the sign-in is kept:

=== "macOS"

    The key is in the macOS Keychain. The address, the expiry and who you are are in
    `~/Library/Application Support/openarena/credentials.json`, readable by you only.

=== "Linux"

    The key is in the Secret Service (GNOME Keyring or KWallet) when your desktop runs one. The address, the expiry
    and who you are are in `~/.config/openarena/credentials.json` (`$XDG_CONFIG_HOME/openarena/` when that is
    set), readable by you only.

    With no keyring (a server with no desktop session, WSL2, a container), the key goes in that file too, and `login`
    says so in place of the keyring line:

    ```text
    No system keyring is available, so the API key is saved in /home/me/.config/openarena/credentials.json (readable by you only).
    Signed in to http://localhost:3001 as Local user in local.
    The API key is in /home/me/.config/openarena/credentials.json; `openarena
    logout` revokes it.
    The API key has no limit of its own: it may do whatever you may.
    ```

=== "Windows"

    The key is in the Windows Credential Manager. The address, the expiry and who you are are in
    `%APPDATA%\openarena\credentials.json`. With no keyring the key goes in that file too, and `login` says so.

The code lives ten minutes. Press Ctrl-C to stop waiting. In a shell with no browser (over SSH, say), add
`--no-browser`: the terminal prints the address to open on any device instead.

Check who the terminal is:

```shell
openarena whoami
```

```text
Local user (no email) in local on http://localhost:3001
The API key has no limit of its own: it may do whatever you may.
Commands use workspace default (none chosen). `openarena workspaces` lists
them.
The API key expires 2027-01-16T12:38:12.589183Z.
```

!!! tip "In CI"
    Make a key on the platform's Profile page and set `OPENARENA_URL` and `OPENARENA_API_KEY` in the job. They win
    over a saved sign-in, and nothing is written to disk.

## 3. Pick a workspace

An organisation keeps its models, datasets and evaluations in workspaces. Every command works in one, `default`
unless you choose another. List them:

```shell
openarena workspaces
```

```text
                       workspaces
┌───┬──────────┬──────────┬────────┬─────────────┬──────┐
│   │ name     │ datasets │ models │ evaluations │ runs │
├───┼──────────┼──────────┼────────┼─────────────┼──────┤
│ → │ default  │        1 │      2 │           1 │    0 │
│   │ research │        0 │      0 │           0 │    0 │
└───┴──────────┴──────────┴────────┴─────────────┴──────┘
Commands use default (→). Choose another with --workspace, OPENARENA_WORKSPACE, or `openarena login --workspace`.
```

`→` marks the one commands use. Choose another in one of three ways, strongest first:

| how | lasts | example |
|---|---|---|
| `--workspace NAME` | one command | `openarena models list --remote --workspace research` |
| `OPENARENA_WORKSPACE` | the shell session | see below |
| `openarena login --workspace NAME` | the sign-in, kept with it | `openarena login --workspace research` |

To set the variable for the shell you are in:

=== "macOS"

    ```shell
    export OPENARENA_WORKSPACE=research
    ```

=== "Linux"

    ```shell
    export OPENARENA_WORKSPACE=research
    ```

=== "Windows"

    ```powershell
    $env:OPENARENA_WORKSPACE = "research"
    ```

`openarena whoami` says which one is in use, and why:

```text
Local user (no email) in local on http://localhost:3001
The API key has no limit of its own: it may do whatever you may.
Commands use workspace research (from OPENARENA_WORKSPACE). `openarena
workspaces` lists them.
The API key expires 2027-01-16T12:38:12.589183Z.
```

The web app shows the workspace its sidebar switcher chose. Choose the same one there to see on a page what a command
did.

## 4. See what is there

The `list` commands read a configs folder on your machine. With `--remote` they read the platform's workspace instead.
The models and the evaluations, for instance:

```shell
openarena models list --remote
openarena datasets list --remote
openarena evaluations list --remote
openarena leaderboards list --remote
```

```text
┌──────────────┬─────────────────────────────────────┬──────┬────────┬────────┐
│              │                                     │      │  input │ output │
│              │                                     │      │    $/M │    $/M │
│ name         │ model                               │ type │ tokens │ tokens │
├──────────────┼─────────────────────────────────────┼──────┼────────┼────────┤
│ ministral-3b │ openrouter/mistralai/ministral-3b-… │ llm  │   $0.1 │   $0.1 │
│ ministral-8b │ openrouter/mistralai/ministral-8b-… │ llm  │  $0.15 │  $0.15 │
└──────────────┴─────────────────────────────────────┴──────┴────────┴────────┘
2 models in workspace default of http://localhost:3001.
```

```text
┌───────┬────────────────────────────┬──────────┬─────────────────────────────┐
│ name  │ language_models            │ datasets │ description                 │
├───────┼────────────────────────────┼──────────┼─────────────────────────────┤
│ smoke │ ministral-3b, ministral-8b │ gsm8k-5  │ A first run, two small mod… │
└───────┴────────────────────────────┴──────────┴─────────────────────────────┘
1 evaluations in workspace default of http://localhost:3001.
```

The first column is the name the other commands take. Add `--json FILE` to keep the platform's full answer for a
script.

## 5. Run an evaluation

An evaluation saved on the platform runs there, with the workspace's own models, datasets and keys. Nothing runs on
your machine, and your `.env` is not read.

### Look before you run

`--dry-run` prints what would run and what it should cost, and queues nothing:

```shell
openarena evaluations run smoke --remote --dry-run
```

```text
Would run smoke (the evaluation saved there): 2 cell(s). Nothing was queued.
                                              models
┌──────────────┬────────────────────────────────────┬──────┬──────────────────┬───────────────────┐
│ name         │ model id                           │ type │ input $/M tokens │ output $/M tokens │
├──────────────┼────────────────────────────────────┼──────┼──────────────────┼───────────────────┤
│ ministral-3b │ openrouter/mistralai/ministral-3b… │ llm  │ $0.1             │ $0.1              │
│ ministral-8b │ openrouter/mistralai/ministral-8b… │ llm  │ $0.15            │ $0.15             │
└──────────────┴────────────────────────────────────┴──────┴──────────────────┴───────────────────┘
                   datasets
┌─────────┬─────────────┬──────┬─────────────┐
│ name    │ type        │ rows │ reward      │
├─────────┼─────────────┼──────┼─────────────┤
│ gsm8k-5 │ huggingface │ —    │ exact-match │
└─────────┴─────────────┴──────┴─────────────┘
Estimated cost: unknown (what each cell cost the last time it succeeded in this workspace); 2 cell(s) have no earlier run to size from
```

A cell is one model on one dataset. The estimate comes from the last time each cell ran in this workspace, so a first
run has none.

### Run it, and follow it

```shell
openarena evaluations run smoke --remote
```

```text
Queued: smoke/1 at http://localhost:3001/evaluations/smoke/1
Following it. Ctrl-C stops following, not the run: `openarena runs follow smoke/1` follows it again.
  ministral-3b × gsm8k-5 running…
  ministral-3b × gsm8k-5 done reward 0.8000
  ministral-8b × gsm8k-5 running…
  ministral-8b × gsm8k-5 done reward 0.8000
                             gsm8k-5
┌──────────────┬────────┬─────────┬──────────────┬───────────────┐
│ model        │ reward │    cost │ input tokens │ output tokens │
├──────────────┼────────┼─────────┼──────────────┼───────────────┤
│ ministral-3b │ 0.8000 │ $0.0001 │          448 │           654 │
│ ministral-8b │ 0.8000 │ $0.0003 │          698 │         1,643 │
└──────────────┴────────┴─────────┴──────────────┴───────────────┘
Total cost: $0.0004
```

`smoke/1` is the run's name: the evaluation, then its number. Every later command takes it. The address is the run's
page on the platform. The command exits 0 when every cell gave a score, and 1 when a cell failed or the run failed or
was cancelled.

The platform must have remote runs turned on, and your key must be allowed to run evaluations (*Full access* or
*run* is). Remote runs reach Open Arena's own platform with its next release; until then, use them on a platform
that has them.

### Stop following, and follow again

Ctrl-C stops following. It never stops the run, which goes on on the platform:

```text
Stopped following. The run is not stopped: it goes on at http://localhost:3001/evaluations/smoke/1. Follow it again with `openarena runs follow smoke/1`, or open that page; running `evaluations run` again would start another run.
```

It exits 130. Pick the run up again from any terminal signed in to the same platform:

```shell
openarena runs follow smoke/1
```

```text
Following smoke/1 at http://localhost:3001/evaluations/smoke/1. Ctrl-C stops following, not the run.
  ministral-3b × gsm8k-5 done reward 0.8000
  ministral-8b × gsm8k-5 done reward 0.8000
```

The cells already done print at once; a finished run prints its tables too. Do not run `evaluations run` again to
see a run: that starts a new one.

### When the connection drops

A run outlives your connection. When the platform stops answering while you follow (a redeploy, a network blip), the
command says so and keeps trying for about five minutes:

| it prints | it means |
|---|---|
| `Connection to the platform lost (...), trying again (1/16). The run goes on there.` | the platform did not answer; it waits 3 s, growing to 30 s, between tries |
| `Still no answer, trying again (2/16).` | one more try failed |
| `Connection to the platform is back.` | it is following again; nothing was lost |
| `... Gave up after about 5 minutes. The run goes on there. Follow it again with ...` | it stopped following. Run `openarena runs follow smoke/1` once the platform is back |

If the request that starts a run got no answer, the run may or may not exist. The command says so, and tells you to
run the same command again within 15 minutes: it asks again with the same key, so you get that run, never a second
one. The [CLI reference](cli.md#when-something-goes-wrong) lists every message and what to do.

## 6. Read the results

### The runs of a workspace

```shell
openarena runs list
```

```text
┌─────────┬───────────┬───────┬────────┬─────────┬──────────────────┐
│ run     │ status    │ cells │  score │    cost │ started          │
├─────────┼───────────┼───────┼────────┼─────────┼──────────────────┤
│ smoke/2 │ cancelled │   0/2 │      — │       — │ 2026-12-17 11:12 │
│ smoke/1 │ succeeded │   2/2 │ 0.8000 │ $0.0004 │ 2026-12-17 11:10 │
└─────────┴───────────┴───────┴────────┴─────────┴──────────────────┘
2 of 2 runs in workspace default. `openarena runs show NAME/N` prints one.
```

Newest first. Name an evaluation to see only its runs (`openarena runs list smoke`), and `--limit N` to see more than 20.

### One run

```shell
openarena runs show smoke/1
```

```text
smoke/1 succeeded · 2/2 cells · score 0.8000 · cost $0.0004 · 2026-12-17 11:10 · 47s
                             gsm8k-5
┌──────────────┬────────┬─────────┬──────────────┬───────────────┐
│ model        │ reward │    cost │ input tokens │ output tokens │
├──────────────┼────────┼─────────┼──────────────┼───────────────┤
│ ministral-3b │ 0.8000 │ $0.0001 │          448 │           654 │
│ ministral-8b │ 0.8000 │ $0.0003 │          698 │         1,643 │
└──────────────┴────────┴─────────┴──────────────┴───────────────┘
Total cost: $0.0004
```

`--json FILE` writes the platform's result as it was sent, for a script or a dashboard. The run's page shows the same
run, with its spend by model and dataset, and charts:

![The run page of smoke #1 on the platform: Succeeded, the spend ($0.00044, 3.4K tokens, mean reward 0.800), the cost per model and dataset, and the results table of both models](assets/tutorial/run-page.webp)

### A leaderboard

```shell
openarena leaderboards show math
```

```text
Math, quality only
Datasets: gsm8k-5
Shares: reward 100%
┌───┬──────────────┬────────┬──────────┬──────────┐
│ # │ model        │  score │ reward ↑ │ frontier │
├───┼──────────────┼────────┼──────────┼──────────┤
│ 1 │ ministral-3b │ 1.0000 │   0.8000 │    ★     │
│ 2 │ ministral-8b │ 1.0000 │   0.8000 │    ★     │
└───┴──────────────┴────────┴──────────┴──────────┘
```

It is the platform's own ranking of the saved leaderboard, as its page ranks it, so it needs no run on your machine.
`↑` says a higher reward is better; `★` marks the models on the Pareto frontier. Models left out are listed below the
table with why (`--verbose` lists each one).

![The leaderboard page "Math, quality only" on the platform: the score bars of both models, the podium, and the weights panel with Reward at 100%](assets/tutorial/leaderboard-page.webp)

### Cancel a run

```shell
openarena runs cancel smoke/2
```

It asks first, saying what the run is and how far it got, since what a running run scored so far is lost. `--yes`
skips the question, as a script must:

```text
Cancelled smoke/2: the platform says it is now cancelled.
```

A queued run is dropped; a running one is stopped. Cancelling needs a key allowed to manage evaluations (*Full
access* or *manage*). A terminal that was following the run stops with an error and exits 1:

```text
Error: The run was cancelled on the platform: http://localhost:3001/evaluations/smoke/2
```

## 7. Keep a configs folder in sync

`pull` and `push` keep a configs folder and a workspace the same, the way `git pull` and `git push` keep two copies of
a repository. Edit in your editor, review the plan, then send it. After a push that sent
task folders, `pull` says that `datasets.yaml` differs and exits 1, since the platform's datasets list its own names for
the tasks; `--force` writes those names in the file.

### Pull

```shell
openarena pull
```

=== "macOS"

    ```text
    Wrote configs/models.yaml: 2 models
    Wrote configs/rewards.yaml: 1 rewards
    Wrote configs/datasets.yaml: 1 datasets
    Wrote configs/evaluations.yaml: 1 evaluations
    Wrote configs/leaderboards.yaml: 1 leaderboards
    Only the registries are pulled: environments' build folders, Harbor tasks and uploads stay on the platform.
    ```

=== "Linux"

    ```text
    Wrote configs/models.yaml: 2 models
    Wrote configs/rewards.yaml: 1 rewards
    Wrote configs/datasets.yaml: 1 datasets
    Wrote configs/evaluations.yaml: 1 evaluations
    Wrote configs/leaderboards.yaml: 1 leaderboards
    Only the registries are pulled: environments' build folders, Harbor tasks and uploads stay on the platform.
    ```

=== "Windows"

    ```text
    Wrote configs\models.yaml: 2 models
    Wrote configs\rewards.yaml: 1 rewards
    Wrote configs\datasets.yaml: 1 datasets
    Wrote configs\evaluations.yaml: 1 evaluations
    Wrote configs\leaderboards.yaml: 1 leaderboards
    Only the registries are pulled: environments' build folders, Harbor tasks and uploads stay on the platform.
    ```

It writes `./configs`, one file per registry, as `openarena init` lays them out. A key the platform holds is written
as a `${NAME}` reference, never its value. A file you already have that differs from the platform's is left alone,
and `pull` lists the differences and exits 1; `--force` replaces it.

### Edit

Add a model, and add it to the evaluation. In `configs/models.yaml`:

```yaml
models:
  gemma-3-4b:
    model: openrouter/google/gemma-3-4b-it
    params:
      temperature: 0.0
      max_tokens: 1024
    description: Google's Gemma 3 4B, through OpenRouter.
```

and `gemma-3-4b` under `language_models` in `configs/evaluations.yaml`.

### Look at the plan

```shell
openarena push --dry-run
```

```text
Reward types and dataset providers are checked by the platform, not here.
Pushing 5 registries of configs to workspace default of http://localhost:3001.
                            push plan
┌──────────────┬─────┬────────┬───────────┬──────────────────────┐
│ registry     │ add │ change │ unchanged │ only on the platform │
├──────────────┼─────┼────────┼───────────┼──────────────────────┤
│ models       │   1 │      0 │         2 │                    0 │
│ rewards      │   0 │      0 │         1 │                    0 │
│ datasets     │   0 │      0 │         1 │                    0 │
│ evaluations  │   0 │      1 │         0 │                    0 │
│ leaderboards │   0 │      0 │         1 │                    0 │
└──────────────┴─────┴────────┴───────────┴──────────────────────┘
  + models.gemma-3-4b
  ~ evaluations.smoke: language_models
Dry run: 2 change(s) would be made, and none was.
```

`+` is an entry to add, `~` one to change (with the fields that differ), `-` one to delete. Nothing changed yet.

Before the plan, `push` checks your files as `openarena check` does, except for the reward types and the dataset
providers' settings: the platform checks those when they arrive, and the first line says so.

### Push

```shell
openarena push
```

It prints the same plan, then asks `Apply 2 change(s) to workspace default of ...?`. Answer `y`. With `--yes` it does
not ask:

```text
  + models.gemma-3-4b
  ~ evaluations.smoke: language_models
  ✓ add models.gemma-3-4b
  ✓ change evaluations.smoke
Pushed to workspace default: 1 added, 1 changed, 0 deleted.
```

- **Nothing is deleted by default.** An entry the platform has and your files do not stays, and the plan counts it
  under *only on the platform*. Add `--prune` to delete those too: they are listed in the plan as `-` lines first.
- **What you may push is what you may write in the web app.** A refusal names the entry and the permission it needs;
  the other registries still go.
- **Folders go too.** The task folders of `harbor_tasks` datasets and the build files of environments are sent, on a
  platform that takes them, when they differ from the platform's, and the plan lists each with its size
  ([how](cli.md#task-folders-and-environment-files)).
- **A key written out in a file is refused**, and nothing is pushed. Write `${NAME}` instead, and set the key on the
  entry's page in the web app.

The [CLI reference](cli.md#pulling-and-pushing-registries) has the rules in full.

## 8. Your keys, and signing out

Every sign-in made a key. List yours:

```shell
openarena keys list
```

```text
   ID            NAME                 SCOPE  CREATED     EXPIRES     LAST USED
   766d083cc205  nightly CI           full   2026-12-17  2027-03-17  never
*  f58ad1d060f6  openarena on         full   2026-12-17  2027-01-16  2026-12-17
                 my-laptop (terminal
                 sign-in,
                 2026-12-17)
```

`*` marks the one this terminal uses. Secrets are never shown. Revoke one you no longer need by its ID; it is refused
from the next request on:

```shell
openarena keys revoke 766d083cc205
```

```text
Revoked the API key 766d083cc205.
```

`keys revoke` refuses the key this terminal uses. To end this terminal's sign-in, sign out: it revokes the key on the
platform, then deletes it from the keyring and the file.

```shell
openarena logout
```

```text
Signed out.
```

You can also revoke any key from the platform: open your **Profile**, then **API keys**, and press the bin icon on
its row. A terminal whose key you revoked there is refused, and `openarena login` signs it in again.

![The API keys section of the Profile page: a form to make a key (name, 90 days, Full access) and the key "openarena on my-laptop", Full access, with when it was made, used, and when it expires, and a bin icon to revoke it](assets/tutorial/profile-api-keys.webp)

A key made on the Profile page lasts 90 days unless you choose otherwise; one made by `openarena login` lasts 30.
Signing in again on the same platform revokes the key it replaces.

## Where next

- [CLI reference](cli.md): every command, option and exit code.
- [Running evaluations](guides/evaluations.md) and [Leaderboards](guides/leaderboards.md): what the YAML of an
  evaluation and a leaderboard holds.
- [Reading results](guides/results.md): what the numbers in a result mean.
