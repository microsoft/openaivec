import ast
import warnings
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.ipynb")), ids=lambda path: path.name)
def test_documentation_notebook_structure_and_code(path: Path) -> None:
    nbformat = pytest.importorskip("nbformat")
    ipython = pytest.importorskip("IPython.core.inputtransformer2")
    transformer = ipython.TransformerManager()

    with warnings.catch_warnings():
        warnings.simplefilter("error", nbformat.validator.MissingIDFieldWarning)
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
    for number, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type == "code":
            compile(
                transformer.transform_cell(cell.source), f"{path.name}:{number}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
            )
