import ast
from pathlib import Path

KIT_PACKAGE = "epoch_inspect_kit"
KIT_ROOT = Path(__file__).parents[1] / KIT_PACKAGE


def is_private(name: str) -> bool:
    is_dunder = name.startswith("__") and name.endswith("__")
    return name.startswith("_") and not is_dunder


def private_imports(source: str) -> list[str]:
    """Private modules or names imported from outside the kit, as `line: dotted.name`."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for dotted_name in imported:
            parts = dotted_name.split(".")
            if parts[0] != KIT_PACKAGE and any(is_private(part) for part in parts):
                found.append(f"{node.lineno}: {dotted_name}")
    return found


def test_kit_has_no_private_imports() -> None:
    kit_files = sorted(KIT_ROOT.rglob("*.py"))
    assert kit_files, f"no Python files found under {KIT_ROOT}"

    offenders: list[str] = []
    for path in kit_files:
        for private_import in private_imports(path.read_text()):
            offenders.append(f"{path.relative_to(KIT_ROOT)}:{private_import}")
    assert offenders == []


def test_private_imports_finds_every_import_form() -> None:
    source = """\
from __future__ import annotations
import inspect_ai.model._model
from inspect_ai.model._model import Model
from inspect_ai.model import _private_name, get_model
from epoch_inspect_kit._helpers import helper
from ._helpers import other_helper
def use(model: Model) -> None: ...
"""
    assert private_imports(source) == [
        "2: inspect_ai.model._model",
        "3: inspect_ai.model._model.Model",
        "4: inspect_ai.model._private_name",
    ]
