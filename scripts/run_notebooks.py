"""Execute the notebooks in place so that GitHub shows their tables and figures.

    export VODIWABEKA_PACKAGE=/path/to/cleaned_dataset     # notebooks 01–03
    export HANSEN2024=/path/to/Hansen2024.csv              # notebook 04
    python scripts/run_notebooks.py                        # all notebooks
    python scripts/run_notebooks.py 02_forecasting         # selected ones

Warnings on stderr (they may contain local paths) and execution timestamps are removed before
saving; tables, figures and printed results are kept.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def clean(nb):
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = [o for o in cell.outputs if not (o.output_type == "stream" and o.name == "stderr")]
        cell.metadata.pop("execution", None)
    return nb


def run(path: Path, timeout: int = 3600) -> None:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(clean(nb), path)
    print(f"executed {path.name}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in NOTEBOOKS.glob("*.ipynb"))
    for name in names:
        run(NOTEBOOKS / f"{name.removesuffix('.ipynb')}.ipynb")
