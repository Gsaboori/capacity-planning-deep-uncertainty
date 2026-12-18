import numpy as np
import pandas as pd
from config import CONSTANTS_CSV, MASTER_DATA_CSV

# -------------------- load scalar constants --------------------
def load_constants_csv(path):
    import csv, io

    # ── Step 1: detect separator ───────────────────────────────────────────────
    raw = open(path, encoding="utf-8-sig").read(2048)
    dialect = csv.Sniffer().sniff(raw, delimiters=";,\t")
    detected_sep = dialect.delimiter

    # ── Step 2: try skiprows=2 first, fall back to 0 and 1 ────────────────────
    df = None
    for skip in [2, 1, 0]:
        candidate = pd.read_csv(
            path,
            sep=detected_sep,
            decimal=",",
            skiprows=skip,
            encoding="utf-8-sig",
        )
        candidate.columns = candidate.columns.str.strip()
        if "Symbol" in candidate.columns and "Value" in candidate.columns:
            df = candidate
            break

    if df is None:
        # Show what the file actually looks like so you can fix it
        print("=== Could not find 'Symbol'/'Value' columns. File preview: ===")
        for skip in [0, 1, 2]:
            trial = pd.read_csv(path, sep=detected_sep, skiprows=skip,
                                encoding="utf-8-sig", nrows=3)
            print(f"\n  skiprows={skip}, columns found: {list(trial.columns)}")
        raise KeyError(
            f"'Symbol' column not found in {path}. "
            "See preview above to identify the correct skiprows value."
        )

    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Value"]  = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna(subset=["Symbol", "Value"])
    return dict(zip(df["Symbol"], df["Value"]))

C = load_constants_csv(CONSTANTS_CSV)

def getC(symbol):
    if symbol not in C:
        raise KeyError(f"'{symbol}' not found in constants_2025.csv")
    return float(C[symbol])



# -------------------- load full-year hourly data --------------------
def load_master_year(path):
    df = pd.read_csv(
        path,
        sep=",",
        decimal=".",
        skiprows=[1, 2],
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    df["timestamp_local"] = pd.to_datetime(
        df["timestamp_local"],
        dayfirst=True,
        errors="coerce"
    )

    numeric_cols = [
        "year", "month", "day", "hour",
        "T_t_sup", "T_t_ret", "T_TES_C", "T_t_source_in", "T_t_source_out",
        "T_high_C", "T_low_C", "COP_t_HP", "gamma_t",
        "EF_t_el", "c_t_el_buy", "c_t_el_sell", "D_t_DH",
        "p_t_DC_MW", "F_t_bio", "c_t_bio_EUR_MWhfuel", "c_t_CO2"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("timestamp_local").reset_index(drop=True)
    return df


def series(df, col):
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in master_data_2025.csv")
    return pd.to_numeric(df[col], errors="coerce").tolist()

# Seasons
def month_to_season(m):
    if m in [12, 1, 2]:
        return "winter"
    elif m in [3, 4, 5]:
        return "spring"
    elif m in [6, 7, 8]:
        return "summer"
    else:
        return "fall"
    
#ts["season"] = ts["month"].apply(month_to_season)

# ----------------- put n_steps to just January -------------------
ts_full = load_master_year(MASTER_DATA_CSV)


# Keep only January
ts = ts_full.loc[ts_full["month"] == 1].copy()
ts = ts.sort_values("timestamp_local").reset_index(drop=True)

ts["season"] = ts["month"].apply(month_to_season)

n_steps = len(ts)
N_STEPS = n_steps

print("January model")
print("n_steps =", n_steps)
print(ts[["timestamp_local", "month"]].head())
print(ts[["timestamp_local", "month"]].tail())



# full-year baseline profiles
BASE = {
    "D": series(ts, "D_t_DH"),
    "T_sup": series(ts, "T_t_sup"),
    "T_ret": series(ts, "T_t_ret"),
    "T_TES": series(ts, "T_TES_C"),
    "T_source_in": series(ts, "T_t_source_in"),
    "T_source_out": series(ts, "T_t_source_out"),
    "T_high_C": series(ts, "T_high_C"),
    "T_low_C": series(ts, "T_low_C"),
    "el_buy": series(ts, "c_t_el_buy"),
    "el_sell": series(ts, "c_t_el_sell"),
    "EF_el": series(ts, "EF_t_el"),
    "p_DC": series(ts, "p_t_DC_MW"),
    "F_bio": series(ts, "F_t_bio"),
    "c_t_bio": series(ts, "c_t_bio_EUR_MWhfuel"),
    "c_t_CO2": series(ts, "c_t_CO2"),
}

# build full-year profiles
F_bio_profile        = series(ts, "F_t_bio")
c_t_bio              = series(ts, "c_t_bio_EUR_MWhfuel")
co2_price_profile = series(ts, "c_t_CO2")
D_profile            = series(ts, "D_t_DH")
EF_el_profile        = series(ts, "EF_t_el")
el_buy_profile       = series(ts, "c_t_el_buy")
el_sell_profile      = series(ts, "c_t_el_sell")
p_DC_profile         = series(ts, "p_t_DC_MW")

T_sup_profile        = series(ts, "T_t_sup")
T_ret_profile        = series(ts, "T_t_ret")
T_source_in_profile  = series(ts, "T_t_source_in")
T_source_out_profile = series(ts, "T_t_source_out")

T_high_profile       = series(ts, "T_high_C")
T_low_profile        = series(ts, "T_low_C")
gamma_profile        = series(ts, "gamma_t")
cop_profile          = series(ts, "COP_t_HP")



def contiguous_blocks(mask):
    """
    Convert a boolean mask into contiguous index blocks.
    Needed because winter in one calendar year is split into Jan-Feb and Dec.
    """
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []

    blocks = []
    start = prev = int(idx[0])

    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
        else:
            blocks.append(np.arange(start, prev + 1))
            start = prev = i

    blocks.append(np.arange(start, prev + 1))
    return blocks


SEASONS = ["winter", "spring", "summer", "fall"]

SEASON_BLOCKS = {
    s: contiguous_blocks((ts["season"] == s).to_numpy())
    for s in SEASONS
}

#print("Full-year model")
print("January model")
print("n_steps =", n_steps)
print(ts[["timestamp_local", "month"]].head())
print(ts[["timestamp_local", "month"]].tail())


# Shared across scenarios (resrve) = first-stage variables only
SHARED_VAR_SYMBOLS = {"S_new_TES", "Q_new_EB1","Q_new_BB","Q_new_CHP","Q_new_EB2", "Q_new_HP"} # "P_cap_EB2",

# Scenario-dependent constants
UNCERTAIN_TC_SYMBOLS = {
    "D_t_DH", "EF_t_el", "c_t_el_buy", "c_t_el_sell",
    "alpha_t_DC", "F_t_bio","alpha_t_EB1","alpha_t_EB2",
}


# Q_UNMET_UB_FRAC = 0.05   # limit: unmet heat at most 5% of hourly demand (disabled)
Q_UNMET_UB_FRAC = 1.0      # no limit: the heat balance already keeps unmet heat <= hourly demand

OBJECTIVE_SYMBOLS = ("obj1", "obj2", "obj3", "obj4")

STRATEGIC_VAR_SYMBOLS = [
    "S_new_TES",
    "Q_new_EB1",
    "Q_new_BB",
    "Q_new_CHP",
    "Q_new_EB2",
    "Q_new_HP",
]


BASELINE_PARAMS = {
    "elec_price_spike_value": 1.0,
    "elec_price_spike_duration": 0,

    "demand_spike_value": 1.0,
    "demand_spike_duration": 0,
    
    "DC_loss_mult": 1.0,
    "DC_loss_duration": 0,

    "bio_avail_mult": 1.0,
    "bio_avail_duration": 0,

    "grid_import_mult": 1.0,
    "grid_import_duration": 0,

    "eb1_avail_mult": 1.0,
    "eb1_outage_duration": 0,

    "eb2_avail_mult": 1.0,
    "eb2_outage_duration": 0,
}


# ------------------ load price and demand spike historical data --------------
import pandas as pd


def load_electricity_price_spike_csv(path):
    """
    Load electricity buy/sell price spike values.

    Expected columns:
        electricity_buy_price_spike_value
        electricity_sell_price_spike_value
    """
    df = pd.read_csv(
        path,
        sep=",",
        decimal=".",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    required_cols = [
        "electricity_buy_price_spike_value",
        "electricity_sell_price_spike_value",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}. "
            f"Available columns are: {list(df.columns)}"
        )

    historical_el_buy = (
        pd.to_numeric(df["electricity_buy_price_spike_value"], errors="coerce")
        .dropna()
        .tolist()
    )

    historical_el_sell = (
        pd.to_numeric(df["electricity_sell_price_spike_value"], errors="coerce")
        .dropna()
        .tolist()
    )

    if len(historical_el_buy) != len(historical_el_sell):
        raise ValueError(
            "Buy-price and sell-price spike arrays must have the same length."
        )

    return historical_el_buy, historical_el_sell


class DemandSpike(list):
    """
    Historical demand-spike data: the list itself holds the demand values (so len(), indexing and
    np.asarray work as for a plain list), and `.T_sup` holds the DH supply temperature of the same
    hours, or None if the file has no temperature column.
    """

    def __init__(self, demand, T_sup=None):
        super().__init__(demand)
        self.T_sup = None if T_sup is None else list(T_sup)


def load_demand_spike_csv(path):
    """
    Load the historical demand spike: demand and, if present, the supply temperature of the same hours.

    Expected columns:
        demand_spike_value        demand (MW)
        temperature_spike_value   DH supply temperature of the same hour (deg C), optional

    Returns a DemandSpike (a list of the demand values, with the temperatures in `.T_sup`).
    """
    df = pd.read_csv(
        path,
        sep=",",
        decimal=".",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    required_col = "demand_spike_value"

    if required_col not in df.columns:
        raise KeyError(
            f"Missing required column: {required_col}. "
            f"Available columns are: {list(df.columns)}"
        )

    demand = pd.to_numeric(df["demand_spike_value"], errors="coerce")
    rows = demand.notna()

    T_sup = None
    if "temperature_spike_value" in df.columns:
        temps = pd.to_numeric(df["temperature_spike_value"], errors="coerce")[rows]
        if temps.isna().any():
            raise ValueError("temperature_spike_value is missing in rows that have a demand_spike_value.")
        T_sup = temps.tolist()

    return DemandSpike(demand[rows].tolist(), T_sup)