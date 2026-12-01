# License Apache 2.0: (c) 2026 Atena-Reply

"""The engine reaches synalinks and MLflow through their public names only (ABC-254): a private one moves without notice."""

import ast
from pathlib import Path

import openarena

FRAMEWORKS = ("synalinks", "mlflow")


def _private_uses(source: str) -> list[str]:
    """Each private name of a framework the module imports (`from synalinks.x import _y`) or reads (`synalinks._y`)."""
    tree = ast.parse(source)
    # The names a framework's modules and objects are bound to here: `synalinks`, `config` of `from synalinks... import config`.
    modules = {
        alias.asname or alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (node.module if isinstance(node, ast.ImportFrom) else node.names[0].name).split(".")[0] in FRAMEWORKS
        for alias in node.names
    }
    found = [
        f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] in FRAMEWORKS
        for alias in node.names
        if alias.name.startswith("_")
    ]
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
        ):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in modules:
                found.append(f"{root.id}...{node.attr}")
    return found


def test_no_engine_module_reaches_a_private_name_of_synalinks_or_mlflow():
    src = Path(openarena.__file__).parent
    uses = {
        str(path.relative_to(src)): found
        for path in sorted(src.rglob("*.py"))
        if (found := _private_uses(path.read_text(encoding="utf-8")))
    }
    assert uses == {}


def test_the_check_sees_an_import_and_a_read_but_not_an_alias():
    assert _private_uses(
        "from synalinks.src.hooks.monitor import _GLOBAL_SPANS_REGISTRY"
    ) == ["synalinks.src.hooks.monitor._GLOBAL_SPANS_REGISTRY"]
    assert _private_uses("import mlflow\nmlflow.tracing._config") == ["mlflow..._config"]
    read = "from synalinks.src.backend import config\nconfig._ENABLE_OBSERVABILITY = False"
    assert _private_uses(read) == ["config..._ENABLE_OBSERVABILITY"]
    assert (
        _private_uses(
            "from synalinks.src.modules.language_models import get as _get_lm"
        )
        == []
    )
