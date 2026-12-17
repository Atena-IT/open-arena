# License Apache 2.0: (c) 2026 Atena-Reply

"""Where an evaluation runs.

An `Executor` takes the name of an evaluation and gives back the engine's result (`meta`, `rows`), calling
`on_event` with what happens on the way. `LocalExecutor` is the run `openarena evaluations run` has always
made: the sweep, in this process, from a `configs/` folder, its state under a state folder.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import yaml

from openarena.config.entries import NAME_PATTERN
from openarena.config.files import evaluation_config, expand

Event = Callable[[dict], None]


class Refused(Exception):
    """The evaluation cannot be run as asked; the message says why and is meant to be shown as it is."""


class Executor(Protocol):
    def run(
        self, name: str, *, batch_size: int | None = None, on_event: Event | None = None
    ) -> dict:
        """Run the evaluation NAME and return the engine's result: `meta` and `rows`."""
        ...


class LocalExecutor:
    """The sweep in this process, over the registries in `configs`; its state is written to `state_dir / NAME`."""

    def __init__(
        self,
        configs: Path,
        state_dir: Path,
        *,
        no_cache: bool = False,
        verbose: int = 0,
    ) -> None:
        self.configs = configs
        self.state_dir = state_dir
        self.no_cache = no_cache
        self.verbose = verbose

    def run(
        self, name: str, *, batch_size: int | None = None, on_event: Event | None = None
    ) -> dict:
        from openarena.config import Config

        say = on_event or (lambda _event: None)
        configs = self.configs
        # The name is the run's folder under the state folder: a key such as `..` would make the run's folder another one.
        if not re.fullmatch(NAME_PATTERN, name) or len(name) > 128:
            raise Refused(
                f"evaluation {name!r} cannot run: its name is the run's folder, and a name starts with a letter or digit "
                "and holds at most 128 letters, digits, `_`, `.` and `-`. Rename its key in evaluations.yaml."
            )
        try:
            raw = evaluation_config(configs, name)
            # As the run will read it, `${NAME}`s replaced: validated, and what the folders below are copied from.
            # The snapshot keeps the references, not the values.
            resolved = expand(raw)
            Config.model_validate(resolved)
        except (FileNotFoundError, ValueError) as e:
            raise Refused(str(e)) from None
        except KeyError as e:
            raise Refused(e.args[0]) from None

        run_dir = self.state_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        # Each environment's task folder beside the config, as the app snapshots it: what the tasks build from.
        for environment in resolved.get("environments") or {}:
            source, copy = (
                configs.parent / "environments" / environment,
                run_dir / "environments" / environment,
            )
            # As it is now: a file removed since the last run must not linger in this one.
            shutil.rmtree(copy, ignore_errors=True)
            if source.is_dir():
                shutil.copytree(source, copy)
        # A `harbor_tasks` dataset's task folders, read from its `path` relative to the config, as the app copies them.
        # The sweep reads them from that same place, so the copy cannot go elsewhere: it must not be on the run's own state.
        reserved = {"config.yaml", "result.json", "harbor", "environments", *(resolved.get("datasets") or {})}
        reserved = {part.casefold() for part in reserved}
        for dataset_name, dataset in (resolved.get("datasets") or {}).items():
            tasks = (
                (dataset.get("config") or {}).get("path")
                if dataset.get("type") == "harbor_tasks"
                else None
            )
            if tasks and not Path(tasks).is_absolute():
                source, copy = configs.parent / tasks, run_dir / tasks
                # The copy is deleted first: a `..` must not make that the run's own state, or another run's.
                if run_dir.resolve() not in copy.resolve().parents:
                    raise Refused(
                        f"dataset {dataset_name!r}: `path: {tasks}` leaves the run folder when copied. "
                        "Use a path inside the project, such as `tasks/my-dataset`, or an absolute path."
                    )
                if copy.resolve().relative_to(run_dir.resolve()).parts[0].casefold() in reserved:
                    raise Refused(
                        f"dataset {dataset_name!r}: `path: {tasks}` is where the run keeps its own state "
                        "(its config, result, Harbor trials, environments, or a dataset's cells). "
                        "Name the folder otherwise, such as `tasks`."
                    )
                shutil.rmtree(copy, ignore_errors=True)
                if source.is_dir():
                    shutil.copytree(source, copy)
        say({"event": "run_start", "name": name, "config": str(config_path)})

        # Imported here: the engine's imports are heavy, and `init` does not need them.
        from openarena.evaluate import run_sweep
        from openarena.hooks.langsmith_prices import price_models
        from openarena.hooks.otel import config_from_env, use_tracing
        from openarena.programs.observability import run_experiment_name

        # The trace destinations the environment names (ARENA_TRACE_DESTINATIONS), the run filed under its name.
        trace = config_from_env()
        # LangSmith prices tokens itself: each model the run calls gets its row there first.
        # The ids the run calls, `${NAME}`s replaced: what its spans carry.
        price_models(
            trace, (m.get("model", "") for m in (resolved.get("models") or {}).values())
        )
        with use_tracing(trace, run=run_experiment_name(name)):
            result = asyncio.run(
                run_sweep(
                    str(config_path),
                    no_cache=self.no_cache,
                    verbose=self.verbose,
                    state_dir=run_dir,
                    on_event=say,
                    batch_size=batch_size,
                )
            )
        (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
