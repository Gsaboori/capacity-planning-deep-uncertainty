# Standalone robustness metrics for visualization notebooks.
# No dependency on base_data1, generate_solutions, or any data CSV files.

import numpy as np
import pandas as pd


def compute_robustness_metrics(transfer_df, objectives_to_minimize, thresholds=None, normalize_regret=True):
    """
    Compute max-regret and domain criterion from a pairwise transfer matrix.

    Parameters
    ----------
    transfer_df : DataFrame with columns:
        source_design_scenario, reference_id, scalarizer,
        target_operation_scenario, obj1, obj2, obj3, obj4, status
    objectives_to_minimize : list of objective column names
    thresholds : dict {obj: threshold_value} for domain criterion, or None
    normalize_regret : bool, default True
        If True, each objective's per-scenario regret is divided by that
        scenario's own achievable spread (worst - best value across all
        designs in that scenario) before taking the max over scenarios.
        This puts every objective's max regret on a comparable [0, 1]
        scale, instead of raw units (EUR, tonnes, MWh, ...) where
        objectives with naturally larger magnitudes (e.g. cost) would
        otherwise dominate any cross-objective comparison.

    Returns
    -------
    dict with keys "max_regret" and optionally "domain_criterion"
    """
    df = transfer_df.copy()

    # ── Max regret (Eq. 2 from Shavazipour et al.) ────────────────────────────
    # z*_ip = best (ideal) value for objective i in scenario p, across ALL designs
    best_per_scenario = (
        df.groupby("target_operation_scenario")[objectives_to_minimize]
        .min()
        .rename(columns={obj: f"{obj}_best" for obj in objectives_to_minimize})
    )
    df = df.merge(best_per_scenario, on="target_operation_scenario", how="left")

    if normalize_regret:
        # w*_ip = worst (nadir) value for objective i in scenario p, across ALL designs
        worst_per_scenario = (
            df.groupby("target_operation_scenario")[objectives_to_minimize]
            .max()
            .rename(columns={obj: f"{obj}_worst" for obj in objectives_to_minimize})
        )
        df = df.merge(worst_per_scenario, on="target_operation_scenario", how="left")

    for obj in objectives_to_minimize:
        raw_gap = df[obj] - df[f"{obj}_best"]
        if normalize_regret:
            spread = df[f"{obj}_worst"] - df[f"{obj}_best"]
            # If every design ties on this objective in this scenario
            # (spread == 0), regret is 0 for everyone there — avoid 0/0.
            df[f"{obj}_regret"] = np.where(spread > 0, raw_gap / spread, 0.0)
        else:
            df[f"{obj}_regret"] = raw_gap

    # Max regret per design: worst (normalized) regret across all scenarios
    id_cols = ["source_design_scenario", "reference_id", "scalarizer"]
    regret_cols = [f"{obj}_regret" for obj in objectives_to_minimize]
    max_regret_df = (
        df.groupby(id_cols)[regret_cols]
        .max()
        .reset_index()
    )
    max_regret_df.columns = id_cols + objectives_to_minimize
    max_regret_df["mean_normalized_regret"] = max_regret_df[objectives_to_minimize].mean(axis=1)

    result = {"max_regret": max_regret_df}

    # ── Domain criterion (Eq. 3) ──────────────────────────────────────────────
    if thresholds is not None:
        n_scenarios = df["target_operation_scenario"].nunique()
        domain_rows = []
        for key, grp in df.groupby(id_cols):
            row = dict(zip(id_cols, key))
            for obj in objectives_to_minimize:
                if obj in thresholds:
                    # Raw count of scenarios meeting threshold (0..n_scenarios) —
                    # not divided by n_scenarios, per Bab's guidance for s=8.
                    row[obj] = (grp[obj] <= thresholds[obj]).sum()
                else:
                    row[obj] = np.nan
            domain_rows.append(row)
        domain_df = pd.DataFrame(domain_rows)
        thresholded_objs = [o for o in objectives_to_minimize if o in thresholds]
        domain_df["mean_domain_criterion"] = domain_df[thresholded_objs].mean(axis=1)
        result["domain_criterion"] = domain_df

    return result
