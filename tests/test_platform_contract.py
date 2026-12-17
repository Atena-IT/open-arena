# License Apache 2.0: (c) 2026 Atena-Reply

"""The engine names the Open Arena platform imports (ABC-343): a rename or a move here breaks the platform at its next pin bump.

The list is read from the platform (`Atena-IT/atena-arena`), by an AST scan of what its non-test code under `backend/`
takes from `openarena`: `from openarena.x import a`, `import openarena.x as y` then `y.a`, and a submodule read off its
package. A name is read per file, not per scope: a local variable named like an imported module can add a name no
module has, which the test then reports as gone; drop it from the paste. To refresh it, run, from this repository
(the platform's branch you pin against in place of `origin/staging`):

    mkdir -p /tmp/platform && git -C ../atena-arena archive origin/staging backend | tar -x -C /tmp/platform
    uv run python tests/test_platform_contract.py /tmp/platform/backend

then paste what it prints over `PLATFORM_NAMES` and update the commit below. Names only the platform's own tests
reach (`evaluate._ProgressCallback`, `evaluate._scope_to_answer`, `imports._LOADED`) are not in the list: the platform may
follow the engine there. A private name its non-test code uses is, like any other. The registries are listed under
their public names (`datasets.PROVIDERS`, `rewards.REWARD_TYPES`) and under the private ones the platform still reads.
"""

import ast
import importlib
import json
import re
import sys
from pathlib import Path

import openarena

# Taken from atena-arena `origin/staging` at e4d94829d0f2d6b13e1b6e3ea614e3a1067701d4 (2026-12-17).
PLATFORM_NAMES = {
    "openarena": ("harbor", "imports", "masking", "rewards",),
    "openarena.config": ("A2aAgentEntry", "A2aAgentSpec", "ARENA_KEYS", "AgentBlock", "ClockSpec", "Config", "DatasetEntry", "EnvironmentEntry", "EnvironmentSpec", "EvaluationEntry", "EvaluationSpec", "HealthcheckSpec", "LeaderboardEntry", "McpServerEntry", "McpServerSpec", "McpTransport", "MetricEntry", "ModelEntry", "ModelSpec", "Name", "RewardEntry", "TRANSPORT_FIELDS", "TagFilter", "Tags", "dataset_kind", "flatten_dataset", "metric_direction",),
    "openarena.config.entries": ("AGENT_MODULES", "AGENT_VERSION", "Budget", "KIND_BLOCKS", "NetworkMode", "agent_env_refused", "agent_module_allowed", "sandbox_types",),
    "openarena.config.errors": ("Invalid",),
    "openarena.config.files": ("expand", "references",),
    "openarena.config.model_types": ("MODEL_TYPES", "Modality", "ModelKind", "ModelType", "clean_modalities",),
    "openarena.config.tags": ("MAX_TAGS", "TAG_MAX_LENGTH", "TAG_PATTERN", "TagFilter", "describe_tag_filter", "lenient_tags", "matches_tag_filter", "normalize_tag", "normalize_tags",),
    "openarena.datasets": ("PROVIDERS", "_DATASET_TYPES", "load_dataset_from_config",),
    "openarena.datasets.platform": ("PlatformDataset",),
    "openarena.evaluate": ("SweepCancelled", "USAGE_METRICS", "run_sweep",),
    "openarena.harbor": ("LOCAL_SANDBOX", "agents", "arm_task", "environment_problems", "find_trajectory", "mcp_server", "probe", "provider_tables", "sandbox_capabilities", "sandbox_options", "sandbox_slot", "task_clock", "task_files", "trajectory_messages",),
    "openarena.harbor_agents": ("json_events",),
    "openarena.harbor_cli_adapter": ("CliAdapter",),
    "openarena.hooks.langsmith_prices": ("price_models",),
    "openarena.hooks.otel": ("DATADOG_SITE", "LANGSMITH_ENDPOINT", "LANGSMITH_ENVIRONMENTS", "TraceConfig", "attach", "config_from_env", "datadog", "langsmith", "use_tracing",),
    "openarena.import_readers": ("NotRecognised", "read",),
    "openarena.imports": ("ImportFile", "MAX_BYTES", "NothingToExport", "export", "load", "parse", "runs_in",),
    "openarena.leaderboard": ("board", "dataset_weights", "default_datasets", "pareto_frontier", "rank",),
    "openarena.list_price": ("list_priced",),
    "openarena.lookups.eol": ("ARENA_ONLY_PRICE", "fill_from_bundled", "litellm_model_info", "model_eol", "openrouter_catalog", "same_name",),
    "openarena.lookups.prices": ("RoutedPrice", "model_price", "routed_price",),
    "openarena.masking": ("mask", "secrets_of", "trial_secrets",),
    "openarena.programs": ("harbor_program",),
    "openarena.programs.a2a_program": ("describe_card", "http_client", "resolve_card",),
    "openarena.programs.harbor_program": ("COLLECTED_ANSWER", "DEFAULT_SANDBOX", "TRIALS_LOG", "configured_sandbox", "copy_task", "failure", "instruction", "ready", "sandbox", "sandbox_issue", "sandbox_note", "score_answer", "task_reward", "task_toml", "verifier_rewards", "work_root",),
    "openarena.programs.observability": ("enable_observability", "mlflow_reachable", "run_experiment_name", "tracing_wanted", "tracking_uri",),
    "openarena.programs.utils": ("language_model", "template_keys", "with_model_effort", "with_provider_routing",),
    "openarena.rewards": ("HIDDEN_KWARGS", "REWARD_TYPES", "SELF_SCORED", "_REWARD_TYPES", "accepted_kwargs", "category", "get", "needs",),
}


def missing(names: dict[str, tuple[str, ...]]) -> list[str]:
    """Each `module.name` that `from module import name` would not find: no such module, or nothing by that name in it."""
    gone = []
    for module, wanted in names.items():
        try:
            imported = importlib.import_module(module)
        except ImportError as error:
            gone += [f"{module}.{name} ({error})" for name in wanted]
            continue
        for name in wanted:
            if not hasattr(imported, name):
                try:  # `from package import submodule` finds a module no `__init__` imports
                    importlib.import_module(f"{module}.{name}")
                except ImportError:
                    gone.append(f"{module}.{name}")
    return gone


def test_every_name_the_platform_imports_is_still_there():
    gone = missing(PLATFORM_NAMES)
    assert not gone, "The platform imports these names from openarena, and they are gone: " + ", ".join(gone)


def test_the_public_registries_are_the_objects_the_platform_reads():
    from openarena import datasets, rewards

    assert datasets.PROVIDERS is datasets._DATASET_TYPES
    assert rewards.REWARD_TYPES is rewards._REWARD_TYPES


def platform_names(source: str, modules: set[str]) -> dict[str, set[str]]:
    """The `openarena` names a module imports or reads, by the module it takes each from (`modules`: the engine's own)."""
    found: dict[str, set[str]] = {}
    alias: dict[str, str] = {}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "openarena":
            for item in node.names:
                found.setdefault(node.module, set()).add(item.name)
                if f"{node.module}.{item.name}" in modules:
                    alias[item.asname or item.name] = f"{node.module}.{item.name}"
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == "openarena":
                    alias[item.asname or "openarena"] = item.name if item.asname else "openarena"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain, root = [node.attr], node.value
            while isinstance(root, ast.Attribute):
                chain.append(root.attr)
                root = root.value
            if isinstance(root, ast.Name) and root.id in alias:
                parts = [*alias[root.id].split("."), *reversed(chain)]
                for i in range(len(parts) - 1, 0, -1):  # the longest engine module, then the name read off it
                    if ".".join(parts[:i]) in modules:
                        found.setdefault(".".join(parts[:i]), set()).add(parts[i])
                        break
    return found


def test_the_scan_sees_each_form_the_platform_imports_by():
    modules = {"openarena", "openarena.imports", "openarena.config", "openarena.config.tags"}
    source = (
        "from openarena.config import Config, tags\nfrom openarena import imports as imp\nimport openarena.config as c\n"
        "tags.MAX_TAGS\nimp.load(1)\nc.Name\nc.tags.TAG_PATTERN\nopenarena_other.x"
    )
    assert platform_names(source, modules) == {
        "openarena.config": {"Config", "tags", "Name"},
        "openarena": {"imports"},
        "openarena.imports": {"load"},
        "openarena.config.tags": {"MAX_TAGS", "TAG_PATTERN"},
    }


if __name__ == "__main__":
    # `python tests/test_platform_contract.py <platform>/backend`: the list to paste over `PLATFORM_NAMES`.
    src = Path(openarena.__file__).parent
    modules = {".".join((src.name, *path.relative_to(src).with_suffix("").parts)).removesuffix(".__init__") for path in src.rglob("*.py")}
    used: dict[str, set[str]] = {}
    for path in sorted(Path(sys.argv[1]).rglob("*.py")):
        rel = path.relative_to(sys.argv[1])
        if "tests" in rel.parts or re.match(r"(test_.*|conftest)\.py$", path.name):
            continue
        for module, wanted in platform_names(path.read_text(encoding="utf-8"), modules).items():
            used.setdefault(module, set()).update(wanted)
    print("PLATFORM_NAMES = {")
    for module, wanted in sorted(used.items()):
        print(f'    "{module}": ({", ".join(json.dumps(name) for name in sorted(wanted) if not name.startswith("__"))},),')
    print("}")
