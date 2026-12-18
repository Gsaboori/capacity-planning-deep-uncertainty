# =============================================================================
#  save_results.py
#  Save every decision variable and objective value from all solved
#  (scenario × reference-point) combinations to:
#
#    results_january.xlsx   — Excel workbook with four kinds of sheets:
#      "Summary"            one row per solve, objectives + strategic vars
#      "Obj_Components"     obj1 decomposition from the sanity check
#      "sc_<name>"          per-scenario operational time-series (wide)
#
#    results_csv/           folder of CSVs for easy Python re-loading
#      summary.csv
#      obj_components.csv
#      operational/<scenario_name>_ref<id>.csv   one file per solve
#
#  HOW TO CALL
#  -----------
#  from save_results import save_all_results
#
#  save_all_results(
#      all_results        = all_results,
#      scenarios_by_name  = scenarios_by_name,
#      sanity_summary_df  = summary_df,          # from run_all_sanity_checks
#      excel_path         = r"C:\...\results_january.xlsx",
#      csv_dir            = r"C:\...\results_csv",
#  )
# =============================================================================

import numpy as np
import pandas as pd
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from base_data1 import OBJECTIVE_SYMBOLS, STRATEGIC_VAR_SYMBOLS


# ── which operational variables to export ─────────────────────────────────────
OPERATIONAL_VARS = [
    # electricity
    "p_t_buy", "p_t_sell", "p_t_CHP", "p_t_EB1", "p_t_EB2", "p_t_HP",
    # heat — device outputs
    "q_t_EB1_out", "q_t_EB1_DH", "q_t_EB1_TES",
    "q_t_BB_out",  "q_t_BB_DH",  "q_t_BB_TES",
    "q_t_CHP_out", "q_t_CHP_DH", "q_t_CHP_TES",
    "q_t_HP_out",  "q_t_HP_DH",  "q_t_HP_TES",
    "q_t_EB2_boost",
    "q_t_DC_used",
    # TES
    "q_t_TES_ch", "q_t_TES_dis", "S_t_TES",
    # fuel
    "F_t_BB", "F_t_CHP",
    # slack
    "q_t_unmet",
]


# =============================================================================
#  helpers
# =============================================================================

def _extract_vars(result):
    for attr in ("optimal_variables", "variables",
                 "decision_variables", "optimal_decision_variables"):
        if hasattr(result, attr):
            d = getattr(result, attr)
            if isinstance(d, dict):
                return d
    return {}


def _get(vars_dict, sym):
    v = vars_dict.get(sym)
    if v is None:
        return None
    if isinstance(v, list):
        return np.array(v, dtype=float)
    return float(v)


# =============================================================================
#  BUILD DATAFRAMES
# =============================================================================

def _resolve_result(entry):
    """
    Extract the DESDEO SolverResults object from an entry, regardless of
    how the entry was created.

    Two structures exist in all_results:
      Structure A (R1-R10, original loop):
        entry["result"] = result_dict  (a plain dict)
        entry["result"]["result"] = SolverResults

      Structure B (R11-R12, DM interactive block):
        entry["result"] = SolverResults  (stored directly)

    This helper returns the SolverResults in both cases.
    """
    r = entry["result"]
    if hasattr(r, "optimal_objectives"):
        # Structure B: entry["result"] IS the SolverResults
        return r
    # Structure A: entry["result"] is a dict wrapping the SolverResults
    return r["result"]


def build_summary_df(all_results):
    """
    One row per (scenario, ref_id).
    Columns: identifiers | objectives | strategic vars | key operational totals.
    """
    rows = []
    for entry in all_results:
        result  = _resolve_result(entry)
        objs    = getattr(result, "optimal_objectives", {})
        vd      = _extract_vars(result)

        row = {
            "scenario":  entry["scenario_name"],
            "ref_id":    entry["ref_id"],
            "scalarizer": entry.get("scalarizer", "unknown")

        }

        # reference point values
        rp = entry["reference_point"]
        for obj in OBJECTIVE_SYMBOLS:
            row[f"rp_{obj}"] = float(rp.get(obj, np.nan))

        # objective values
        for obj in OBJECTIVE_SYMBOLS:
            row[obj] = float(objs.get(obj, np.nan))

        # strategic (scalar) variables
        for sym in STRATEGIC_VAR_SYMBOLS:
            v = _get(vd, sym)
            row[sym] = float(v) if v is not None else np.nan

        # key operational aggregates
        def tot(sym):
            arr = _get(vd, sym)
            return float(np.sum(arr)) if arr is not None else np.nan

        def mx(sym):
            arr = _get(vd, sym)
            return float(np.max(arr)) if arr is not None else np.nan

        row["total_grid_import_MWh"]   = tot("p_t_buy")
        row["total_grid_export_MWh"]   = tot("p_t_sell")
        row["total_CHP_gen_MWh"]       = tot("p_t_CHP")
        row["total_EB1_elec_MWh"]      = tot("p_t_EB1")
        row["total_EB2_elec_MWh"]      = tot("p_t_EB2")
        row["total_HP_elec_MWh"]       = tot("p_t_HP")
        row["total_BB_heat_MWh"]       = tot("q_t_BB_out")
        row["total_CHP_heat_MWh"]      = tot("q_t_CHP_out")
        row["total_HP_heat_MWh"]       = tot("q_t_HP_out")
        row["total_EB1_heat_MWh"]      = tot("q_t_EB1_out")
        row["total_EB2_heat_MWh"]      = tot("q_t_EB2_boost")
        row["total_DC_used_MWh"]       = tot("q_t_DC_used")
        row["total_biomass_BB_MWh"]    = tot("F_t_BB")
        row["total_biomass_CHP_MWh"]   = tot("F_t_CHP")
        row["total_TES_charge_MWh"]    = tot("q_t_TES_ch")
        row["total_TES_discharge_MWh"] = tot("q_t_TES_dis")
        row["max_TES_SoC_MWh"]         = mx("S_t_TES")
        row["total_unmet_MWh"]         = tot("q_t_unmet")
        row["max_hourly_unmet_MWh"]    = mx("q_t_unmet")
        _unmet = _get(vd, "q_t_unmet")
        row["hours_with_unmet"] = int(np.sum(_unmet > 1e-6)) if _unmet is not None else 0

        rows.append(row)

    return pd.DataFrame(rows)


def build_operational_df(entry):
    """
    One DataFrame per (scenario, ref_id): columns = time-series variables,
    rows = timesteps.
    """
    result = _resolve_result(entry)
    vd     = _extract_vars(result)
    _pbuy  = _get(vd, "p_t_buy")
    n      = len(_pbuy) if _pbuy is not None else 0

    df = pd.DataFrame({"timestep": np.arange(1, n + 1)})
    for sym in OPERATIONAL_VARS:
        arr = _get(vd, sym)
        if arr is not None and len(arr) == n:
            df[sym] = arr
        else:
            df[sym] = np.nan

    return df


def build_scenario_wide_df(all_results, scenario_name):
    """
    For one scenario: wide DataFrame with all ref_ids side by side.
    Columns: timestep | <var>_r01 | <var>_r02 | … for every variable.
    """
    entries = [e for e in all_results if e["scenario_name"] == scenario_name]
    if not entries:
        return pd.DataFrame()

    # reference timestep column from first entry
    first_df = build_operational_df(entries[0])
    wide = pd.DataFrame({"timestep": first_df["timestep"]})

    for entry in sorted(entries, key=lambda e: e["ref_id"]):
        rid    = entry["ref_id"]
        op_df  = build_operational_df(entry)
        for sym in OPERATIONAL_VARS:
            if sym in op_df.columns:
                wide[f"{sym}_r{rid:02d}"] = op_df[sym].values

    return wide


# =============================================================================
#  EXCEL WRITER
# =============================================================================

def _header_style(cell, bg="1F4E79"):
    cell.font      = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    cell.fill      = PatternFill("solid", start_color=bg)
    cell.alignment = Alignment(horizontal="center", vertical="center",
                               wrap_text=True)


def _write_df_to_sheet(ws, df, freeze=True, col_width=16):
    # header row
    for c_idx, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=1, column=c_idx, value=col)
        _header_style(cell)
        ws.column_dimensions[get_column_letter(c_idx)].width = col_width

    # data rows
    for r_idx, row in enumerate(df.itertuples(index=False), start=2):
        for c_idx, val in enumerate(row, start=1):
            ws.cell(row=r_idx, column=c_idx, value=(
                None if (isinstance(val, float) and np.isnan(val)) else val
            ))

    if freeze:
        ws.freeze_panes = "A2"


def save_excel(all_results, summary_df, sanity_df, excel_path):
    wb = Workbook()
    wb.remove(wb.active)   # remove default sheet

    scenario_names = list(dict.fromkeys(e["scenario_name"] for e in all_results))

    # ── Sheet 1: Summary ─────────────────────────────────────────────────────
    ws_sum = wb.create_sheet("Summary")
    _write_df_to_sheet(ws_sum, summary_df, col_width=20)
    ws_sum.freeze_panes = "E2"   # freeze up to objectives

    # ── Sheet 2: Sanity check ─────────────────────────────────────────────────
    if sanity_df is not None and not sanity_df.empty:
        ws_san = wb.create_sheet("Sanity_Check")
        _write_df_to_sheet(ws_san, sanity_df.reset_index(drop=True), col_width=18)

    # ── Sheets 3+: per-scenario operational time-series ──────────────────────
    for sc_name in scenario_names:
        # truncate sheet name to Excel's 31-char limit
        sheet_name = f"sc_{sc_name}"[:31]
        ws = wb.create_sheet(sheet_name)

        wide_df = build_scenario_wide_df(all_results, sc_name)
        if wide_df.empty:
            continue

        _write_df_to_sheet(ws, wide_df, col_width=14)

        # group header: colour every block of ref_id columns differently
        n_vars = len(OPERATIONAL_VARS)
        n_refs = len([e for e in all_results if e["scenario_name"] == sc_name])
        colours = ["2E75B6", "70AD47", "ED7D31", "FFC000",
                   "7030A0", "FF0000", "00B0F0", "92D050",
                   "FF6699", "833C00"]

        for r_idx, entry in enumerate(
            sorted([e for e in all_results if e["scenario_name"] == sc_name],
                   key=lambda e: e["ref_id"])
        ):
            rid   = entry["ref_id"]
            c_start = 2 + r_idx * n_vars      # +1 for timestep col, 0-indexed→1-indexed
            colour  = colours[(rid - 1) % len(colours)]
            for c_off in range(n_vars):
                c_idx = c_start + c_off
                if c_idx <= ws.max_column:
                    cell = ws.cell(row=1, column=c_idx)
                    cell.fill = PatternFill("solid", start_color=colour)

    wb.save(excel_path)
    print(f"Excel saved → {excel_path}")


# =============================================================================
#  CSV WRITER
# =============================================================================

def save_csvs(all_results, summary_df, sanity_df, csv_dir):
    base = Path(csv_dir)
    (base / "operational").mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(base / "summary.csv", index=False)
    print(f"summary.csv saved ({len(summary_df)} rows)")

    if sanity_df is not None and not sanity_df.empty:
        sanity_df.to_csv(base / "sanity_check.csv", index=False)
        print(f"sanity_check.csv saved")

    for entry in all_results:
        sc_name = entry["scenario_name"]
        ref_id  = entry["ref_id"]
        op_df   = build_operational_df(entry)
        fname   = base / "operational" / f"{sc_name}_ref{ref_id:02d}.csv"
        op_df.to_csv(fname, index=False)

    print(f"{len(all_results)} operational CSVs saved → {base / 'operational'}")


# =============================================================================
#  PUBLIC ENTRY POINT
# =============================================================================

def save_all_results(
    all_results,
    scenarios_by_name,
    sanity_summary_df=None,
    excel_path=None,
    csv_dir=None,
):
    """
    Save all decision variables and objectives for every
    (scenario × reference-point) combination.

    Parameters
    ----------
    all_results       : list produced by the main solve loop
    scenarios_by_name : dict  scenario_name -> scenario dict
    sanity_summary_df : DataFrame from run_all_sanity_checks (optional)
    excel_path        : str/Path  e.g. r"C:\\...\\results_january.xlsx"
    csv_dir           : str/Path  e.g. r"C:\\...\\results_csv"

    At least one of excel_path or csv_dir must be provided.
    """
    if excel_path is None and csv_dir is None:
        raise ValueError("Provide at least one of excel_path or csv_dir.")

    print("Building summary DataFrame …")
    summary_df = build_summary_df(all_results)
    print(f"  {len(summary_df)} rows, {len(summary_df.columns)} columns")

    if excel_path is not None:
        print("Writing Excel workbook …")
        save_excel(all_results, summary_df, sanity_summary_df,
                   str(excel_path))

    if csv_dir is not None:
        print("Writing CSV files …")
        save_csvs(all_results, summary_df, sanity_summary_df, csv_dir)

    print("Done.")
    return summary_df


# to save the scalarizers 
