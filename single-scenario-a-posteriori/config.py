
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = PROJECT_ROOT / "data"

SUMMARY_CSV   = DATA_DIR / "summary.csv"
TRANSFER_CSV  = DATA_DIR / "pairwise_transfer_matrix_long.csv"

# Raw input data (only needed for stages 1-3, not for the visualization-only path)
CONSTANTS_CSV   = DATA_DIR / "constants_2025.csv"
MASTER_DATA_CSV = DATA_DIR / "master_data_2025.csv"





