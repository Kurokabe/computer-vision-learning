"""Check that the code shown in the notebooks is the code of the package."""

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
MODULES = sorted((ROOT / "src" / "fpcv").glob("*.py"))
NOTEBOOKS = sorted(ROOT.glob("*/*.ipynb"))


def definitions(source: str) -> dict[str, str]:
    """Return the code of every function, class and constant defined at the top level."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            found[node.name] = ast.unparse(node)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            found[ast.unparse(target)] = ast.unparse(node)
    return found


PACKAGE = {}
for module in MODULES:
    PACKAGE |= definitions(module.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_matches_package(path: Path) -> None:
    """Compare every definition that exists in both places."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    for name, source in definitions(code).items():
        if name in PACKAGE:
            assert source == PACKAGE[name], f"{name} differs between {path.name} and src/fpcv"
