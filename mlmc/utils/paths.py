from pathlib import Path

# Project root, resolved from this file, so that the scripts read and write the
# same directories no matter which working directory they are called from.
ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data"
PLOT_ROOT = ROOT / "plots"
# PNG copies live here because GitHub does not render PDFs inline
FIGURE_ROOT = ROOT / "docs" / "figures"
