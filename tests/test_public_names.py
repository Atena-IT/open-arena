# License Apache 2.0: (c) 2026 Atena-Reply

"""The engine reaches synalinks and MLflow through their public names only (ABC-254): a private one moves without notice."""

import ast
from pathlib import Path

import openarena

FRAMEWORKS = ("synalinks", "mlflow")


def _private(path: str) -> bool:
    """Whether a dotted path goes through a private module or name (`mlflow.tracing._config`), dunders aside."""
    return any(
        part.startswith("_") and not part.startswith("__") for part in path.split(".")
    )


def private_uses(source: str, frameworks=FRAMEWORKS) -> list[str]:
    """Each private module or name of a framework the module imports (`import mlflow.tracing._config`,
    `from synalinks.x import _y`) or reads (`synalinks._y`, `config._y` after `from synalinks.x import config`),
    however the import is written."""
    tree = ast.parse(source)
    bound, found = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in frameworks:
                    bound.add(alias.asname or alias.name.split(".")[0])
                    found += [alias.name] if _private(alias.name) else []
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in frameworks
        ):
            found += [node.module] if _private(node.module) else []
            for alias in node.names:
                bound.add(alias.asname or alias.name)
                found += [f"{node.module}.{alias.name}"] if _private(alias.name) else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _private(node.attr):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in bound:
                found.append(f"{root.id}...{node.attr}")
    return found


def test_no_engine_module_reaches_a_private_name_of_synalinks_or_mlflow():
    src = Path(openarena.__file__).parent
    uses = {
        str(path.relative_to(src)): found
        for path in sorted(src.rglob("*.py"))
        if (found := private_uses(path.read_text(encoding="utf-8")))
    }
    assert uses == {}


def test_the_check_sees_every_import_form_and_no_alias():
    imported = "from synalinks.src.hooks.monitor import _GLOBAL_SPANS_REGISTRY"
    assert private_uses(imported) == [
        "synalinks.src.hooks.monitor._GLOBAL_SPANS_REGISTRY"
    ]
    assert private_uses("import mlflow\nmlflow.tracing._config") == ["mlflow..._config"]
    read = (
        "from synalinks.src.backend import config\nconfig._ENABLE_OBSERVABILITY = False"
    )
    assert private_uses(read) == ["config..._ENABLE_OBSERVABILITY"]
    # Each name of an `import a, b` on its own: the order hides nothing and blames nothing else.
    assert private_uses("import os, synalinks\nsynalinks._p") == ["synalinks..._p"]
    assert private_uses("import synalinks, os\nos._exit(0)") == []
    assert (
        private_uses("from synalinks.src.modules.language_models import get as _get_lm")
        == []
    )
    # A private module in the dotted path, imported whole or from.
    assert private_uses("import mlflow.tracing._config as config") == [
        "mlflow.tracing._config"
    ]
    assert private_uses("from mlflow.tracing._config import get_config") == [
        "mlflow.tracing._config"
    ]
    # A parenthesized import over lines, and a private name read off an imported module.
    many = "from harbor.environments.factory import (\n    EnvironmentFactory,\n    _load_environment_class,\n)"
    assert private_uses(many, ("harbor",)) == [
        "harbor.environments.factory._load_environment_class"
    ]
    off = "from harbor.environments import factory\nfactory._load_environment_class(t)"
    assert private_uses(off, ("harbor",)) == ["factory..._load_environment_class"]
