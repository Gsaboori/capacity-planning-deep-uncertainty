
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DH_DATA_DIR", PROJECT_ROOT / "data"))



# Stage 1-3 inputs (model building — not needed for the visualization-only path)
CONSTANTS_CSV   = DATA_DIR / "constants_2025.csv"
MASTER_DATA_CSV = DATA_DIR / "master_data_2025.csv"


# Scenario spike data (stage 2)
# Demand-spike scenario: historical demand and the real DH supply temperature of the same hours
# (columns demand_spike_value, temperature_spike_value). Replaces the old Demand_spike.csv.
DEMAND_SPIKE_CSV = DATA_DIR / "demand_spike_temperatures.csv"
PRICE_SPIKE_CSV  = DATA_DIR / "Electricity_price_spike.csv"

# Model notebook input
#MODEL_PROBLEM_JSON = DATA_DIR / "fixedandvariableO&M_deep_uncertain_problem_january_with_profit_elec_heat.json"


# Outputs 
OUTPUT_DIR     = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PROBLEM_JSON = OUTPUT_DIR / "problem_january.json"

REFERENCE_POINTS_JSON = OUTPUT_DIR / "reference_points.json"

# Stage 4-5 inputs (visualization / analysis only)
SUMMARY_CSV  = DATA_DIR / "Summary.csv"
TRANSFER_CSV = DATA_DIR / "pairwise_transfer_matrix_long.csv"

def check_data_files(required=("Summary", "transfer")):
    """Report which expected data files are present. Call at notebook start."""
    files = {
        "Summary":   SUMMARY_CSV,
        "transfer":  TRANSFER_CSV,
        "constants": CONSTANTS_CSV,
        "master":    MASTER_DATA_CSV,
        "demand_spike": DEMAND_SPIKE_CSV,
        "price_spike":  PRICE_SPIKE_CSV,
    }
    print(f"DATA_DIR = {DATA_DIR}")
    missing = []
    for key, path in files.items():
        ok = path.exists()
        print(f"  [{'OK ' if ok else '   '}] {key:9s} {path.name}")
        if not ok and key in required:
            missing.append(path.name)
    if missing:
        raise FileNotFoundError(
            f"Missing required data file(s): {missing}\n"
            f"Place them in {DATA_DIR}, or set DH_DATA_DIR to their folder."
        )