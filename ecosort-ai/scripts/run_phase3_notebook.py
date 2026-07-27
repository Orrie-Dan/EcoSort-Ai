"""Execute notebook setup + Phase 3 training cells only."""

from __future__ import annotations

import nbformat
from nbclient import NotebookClient
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "ecosort_ai_end_to_end_ml_pipeline.ipynb"


def main() -> None:
    nb = nbformat.read(NB_PATH, as_version=4)

    # Keep: setup imports (cell 6) + everything from section 10 onward.
    # Drop heavy EDA/quality cells to avoid re-scanning 2.5k images before training.
    keep_indices = {6}
    for idx, cell in enumerate(nb.cells):
        src = cell.source or ""
        if src.lstrip().startswith("## 10. Baseline CNN") or idx >= 27:
            keep_indices.update(range(idx, len(nb.cells)))
            break

    # Also keep the title markdown for context (optional)
    trimmed = nbformat.v4.new_notebook()
    trimmed.metadata = nb.metadata
    for idx, cell in enumerate(nb.cells):
        if idx in keep_indices or idx >= 27:
            trimmed.cells.append(cell)

    print(f"Executing {len(trimmed.cells)} cells (setup + Phase 3)...")
    client = NotebookClient(
        trimmed,
        timeout=7200,
        kernel_name="python3",
        resources={"metadata": {"path": str((ROOT / "notebooks").resolve())}},
    )
    client.execute()

    # Merge outputs back into the full notebook for cells we ran
    # Map by source equality
    executed_by_source = {
        (c.source or ""): c for c in trimmed.cells if c.cell_type == "code"
    }
    for cell in nb.cells:
        if cell.cell_type == "code" and (cell.source or "") in executed_by_source:
            executed = executed_by_source[cell.source or ""]
            cell.outputs = executed.outputs
            cell.execution_count = executed.execution_count

    nbformat.write(nb, NB_PATH)
    print(f"Wrote outputs back to {NB_PATH}")


if __name__ == "__main__":
    main()
