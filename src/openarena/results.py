# License Apache 2.0: (c) 2026 Atena-Reply

"""The result of a sweep, read off its tuners: one row per model, dataset and metric.

Each dataset's tuner holds one trial per model, with the metrics the trial
scored and its status. `SweepResults` gathers them as the sweep finishes a
dataset, keeps the order the metrics were met in, works out each dataset's
Pareto frontier over its objectives, and lays everything out as the long
rows the CLI prints and the leaderboard reads, beside the run's `meta`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from openarena.leaderboard import LATENCY, measured_value, pareto_frontier
from openarena.redaction import clean_error

# A cell's status, as keras-tuner records a trial's.
COMPLETED = "COMPLETED"


class SweepResults:
    """What a sweep scored, cell by cell."""

    def __init__(self, models: list[str], datasets: list[str], origin: dict[str, dict[str, str]] | None = None):
        self.models = list(models)
        self.datasets = list(datasets)
        # Per dataset an agent server answers (`<dataset>.<agent server>`): the `source_dataset` and the `agent_server`.
        self.origin = origin or {}
        self.answered_by: dict[tuple[str, str], list[str]] = {}  # (model, dataset) -> the models the agent's replies named
        self.scores: dict[tuple[str, str], dict[str, float | None]] = {}  # (model, dataset) -> metric -> value
        self.statuses: dict[tuple[str, str], str] = {}
        self.reward_directions: dict[str, str] = {}  # per dataset: the primary metric's
        self.reward_versions: dict[str, str] = {}  # per dataset: the hash of the reward that scored it
        self.verifier_versions: dict[str, dict[str, str]] = {}  # per dataset of Harbor task folders and model: the hash of the tests that scored it
        self.dataset_revisions: dict[str, dict[str, str]] = {}  # per dataset of the Hugging Face Hub and model: the commit its rows were read at
        self.metric_directions: dict[str, str] = {}  # per alias, in the order the aliases were met
        self.objectives: dict[str, list[tuple[str, str]]] = {}  # per dataset: `(alias, direction)` of its tuner's objectives
        self.errors: dict[str, dict[str, str]] = {}  # per dataset: why each cell that did not complete failed
        self.latency: dict[str, set[str]] = {}  # per dataset: the names its latency metrics report under, aliases included
        self.scales: dict[str, dict[str, dict[str, Any]]] = {}  # per dataset, per alias: the `unit` and `range` its entry declares

    @property
    def metrics(self) -> list[str]:
        """The result's metric columns: the reward, then every alias in the order it was met."""
        return ["reward", *self.metric_directions]

    def read(
        self, dataset: str, oracle, metrics: list[tuple[str, str]], reward_direction: str, objectives: list[tuple[str, str]], reward_version: str | None = None,
        verifier_versions: dict[str, str] | None = None, dataset_revisions: dict[str, str] | None = None,
    ) -> None:
        """Take a dataset's cells off its tuner: `metrics` is `(alias, direction)` per metric beside the reward."""
        self.reward_directions[dataset] = reward_direction
        if reward_version:
            self.reward_versions[dataset] = reward_version
        self.verifier_versions[dataset] = verifier_versions or {}
        self.dataset_revisions[dataset] = dataset_revisions or {}
        self.objectives[dataset] = list(objectives)
        for alias, direction in metrics:
            self.metric_directions.setdefault(alias, direction)
        self.errors[dataset] = {}
        for trial in oracle.trials.values():
            model = trial.hyperparameters.values.get("language_model")
            if model is None or model not in self.models:
                continue  # a trial of another search space, or of a model no longer asked for, left in the cache
            self.statuses[model, dataset] = trial.status
            if dataset in self.origin and trial.status == COMPLETED:
                self.answered_by[model, dataset] = _answered_by(getattr(trial, "message", None))
            latency = self.latency.get(dataset, LATENCY)
            self.scores[model, dataset] = {key: measured_value(key, _best(trial, key), latency) for key in ("reward", *(alias for alias, _ in metrics))}
            if trial.status != COMPLETED and getattr(trial, "message", None):
                # Masked before it is cut: an older engine stored the raw text, and half a key is not one to find.
                self.errors[dataset][model] = _last_line(clean_error(trial.message))

    def status(self, model: str, dataset: str) -> str | None:
        return self.statuses.get((model, dataset))

    def value(self, model: str, dataset: str, metric: str = "reward") -> float | None:
        return self.scores.get((model, dataset), {}).get(metric)

    def frontier(self, dataset: str) -> list[str]:
        """The models on the dataset's Pareto frontier, in axis order; none under a single objective, or for a model with a value missing."""
        axes = self.objectives.get(dataset, [])
        if len(axes) < 2:
            return []
        points = {}
        for model in self.models:
            values = {alias: self.value(model, dataset, alias) for alias, _ in axes}
            if None not in values.values():
                points[model] = values
        kept = pareto_frontier(points, axes)
        return [model for model in self.models if model in kept]

    def rows(self) -> list[dict[str, Any]]:
        """One row per dataset, model and metric, each carrying what it takes to read it alone."""
        rows = []
        for dataset in self.datasets:
            frontier = set(self.frontier(dataset))
            version = self.reward_versions.get(dataset)
            for model in self.models:
                tests = self.verifier_versions.get(dataset, {}).get(model)
                commit = self.dataset_revisions.get(dataset, {}).get(model)
                for metric in self.metrics:
                    said = {**self.origin[dataset], "answered_by": self.answered_by.get((model, dataset), [])} if dataset in self.origin else {}
                    rows.append(
                        {
                            **said,
                            "model": model,
                            "dataset": dataset,
                            "metric": metric,
                            "value": self.value(model, dataset, metric),
                            "status": self.status(model, dataset),
                            "direction": self.reward_directions.get(dataset, "max") if metric == "reward" else self.metric_directions.get(metric, "max"),
                            **self.scales.get(dataset, {}).get(metric, {}),
                            "on_frontier": model in frontier,
                            **({"reward_version": version} if version else {}),
                            **({"verifier_version": tests} if tests else {}),
                            **({"dataset_revision": commit} if commit else {}),
                        }
                    )
        return rows

    def meta(self, config_path: str) -> dict[str, Any]:
        return {
            "config": str(config_path),
            "models": list(self.models),
            "datasets": list(self.datasets),
            "metrics": self.metrics,
            "directions": dict(self.reward_directions),
            "metric_directions": dict(self.metric_directions),
            "objectives_by_ds": {dataset: [list(axis) for axis in axes] for dataset, axes in self.objectives.items()},
            "frontier_by_ds": {dataset: self.frontier(dataset) for dataset in self.objectives},
            **({"agent_servers": dict(self.origin)} if self.origin else {}),
        }


def _answered_by(message) -> list[str]:
    """What a completed agent server cell recorded in its trial's `message` (`evaluate._run_cell`)."""
    try:
        return list(json.loads(message)["answered_by"])
    except (TypeError, ValueError, KeyError):
        return []


def _best(trial, metric: str) -> float | None:
    try:
        return trial.metrics.get_best_value(metric)
    except (KeyError, ValueError):
        return None


# What a cell's error keeps of its exception: a message of a few lines (pydantic's names the field on its first lines).
MAX_ERROR = 1000


def _last_line(message: str) -> str:
    """The exception itself, off a trial's traceback: the text after its last frame, on one line, cut at `MAX_ERROR`.

    A multi-line message (a validation error names its field before its last line) is kept whole.
    """
    lines = str(message).splitlines()
    frames = [i for i, line in enumerate(lines) if line.startswith("  File ")]
    rest = lines[frames[-1] + 1 :] if frames else lines
    while frames and rest and rest[0][:1].isspace():  # the frame's source line and its markers
        rest = rest[1:]
    # pydantic quotes the value it refused (`input_value='...', input_type=str`): a row's text, or a secret, stays out of the cell's error.
    said = " ".join(re.sub(r", input_value=.*?(?=, input_type=)", "", " ".join(rest)).split())
    # A cell failed on purpose says why, not the exception's path: `<model> failed: <why>`.
    said = re.sub(r"^(?:[\w.]+\.)?FailedTrialError: ", "", said)
    if not said:
        return str(message)
    return said if len(said) <= MAX_ERROR else said[: MAX_ERROR - 1] + "…"
