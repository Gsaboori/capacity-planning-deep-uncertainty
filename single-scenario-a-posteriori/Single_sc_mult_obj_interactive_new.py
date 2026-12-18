 
from desdeo.problem.schema import Problem
from desdeo.tools import payoff_table_method, PyomoGurobiSolver, add_asf_diff
from base_data1 import (
    OBJECTIVE_SYMBOLS, STRATEGIC_VAR_SYMBOLS, SEASONS,
    BASELINE_PARAMS, BASE,
    load_electricity_price_spike_csv, load_demand_spike_csv,
)
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
from pandas.plotting import parallel_coordinates
import matplotlib.pyplot as plt
import pyomo.environ as pyo   # FIX 2: moved to top (was inside the loop)
from helper_functions1 import build_problem_from_scenario
from scenario_profiles1 import (
    get_variable_values_from_result,
    build_january_disruption_scenario,
)
from sanity_check import (
    print_objective_formula,
    sanity_check_result,
    print_sanity_report,
    run_all_sanity_checks,
)

from save_results import save_all_results

# ADD to the existing import cell:
from generate_solutions import (generate_reference_points,SCALARIZER_CONFIGS,generate_solution_pool,deduplicate_solutions,
    build_objective_matrix,compute_robustness_metrics,find_nearest_solutions,save_robustness_to_excel,)

p = Path(
    r"deep_uncertain_problem_january_with_profit_elec_heat.json"
)

problem = Problem.model_validate_json(p.read_text())




len(problem.constraints)






historical_el_buy, historical_el_sell = load_electricity_price_spike_csv(
    r"data/Electricity_price_spike.csv"
)

historical_demand = load_demand_spike_csv(
    r"data/Demand_spike.csv"
)

print("Price spike length:", len(historical_el_buy))
print("Demand spike length:", len(historical_demand))




print("Number of constraints:", len(problem.constraints))
print("January hours:", len(BASE["D"]))
print("Expected if 27 constraints/hour:", len(BASE["D"]) * 27)





# 8 plausible scenario

baseline_jan = build_january_disruption_scenario(
    params=BASELINE_PARAMS,
    name="baseline_january",
)

price_spike_jan = build_january_disruption_scenario(
    params={
        "elec_price_spike_value": 1.0, # This is ignored because historical arrays are provided.
        "elec_price_spike_duration": len(historical_el_buy),
    },
    event_start="middle",  
    historical_el_buy=historical_el_buy,
    historical_el_sell=historical_el_sell,
    name="price_spike_january",
)

demand_spike_jan = build_january_disruption_scenario(
    params={
        "demand_spike_value": 1.0, # This is ignored because historical arrays are provided.
        "demand_spike_duration": len(historical_demand),
    },
    event_start="middle",
    historical_demand=historical_demand,
    name="demand_spike_january",
)
# I should try other cases like what is the whole month dc does not work 
DC_loss_jan = build_january_disruption_scenario(
    params={
        "DC_loss_mult": 0.5,
        "DC_loss_duration": len(BASE["D"]),
    },
    event_start="middle",
    name="DC_loss_january",  
)

# if it is the whole month, it will be infeasible##
Bio_loss_jan = build_january_disruption_scenario(
    params={
        "bio_avail_mult": 0.0,
        "bio_avail_duration": 48,   
    },
    event_start="middle",
    name="Bio_loss_january",
)

grid_outage_jan = build_january_disruption_scenario(
    params={
        "grid_import_mult": 0.0,
        "grid_import_duration": 12,
    },
    name="grid_outage_january",
)

EB1_outage_jan = build_january_disruption_scenario(
    params={
        "eb1_avail_mult": 0.0,
        "eb1_outage_duration": 48,
    },
    name="EB1_outage_january",
)

EB2_outage_jan = build_january_disruption_scenario(
    params={
        "eb2_avail_mult": 0.0,
        "eb2_outage_duration": 48,
    },
    name="EB2_outage_january",
)

# less bio available but it is not CO2 free: this needs some considerations!
#Bio_less_jan = build_january_disruption_scenario(
#    params={
#        "bio_avail_mult": 0.0,
#        "bio_avail_duration": 744,   
#    },
#    event_start="middle",
#    name="Bio_loss_january",
#)

# EB1 , EB2 less capacities,
# biomass less capacity that CO2 is not free

scenarios = [
    baseline_jan,
    price_spike_jan,
    demand_spike_jan,
    DC_loss_jan,
    Bio_loss_jan,
    grid_outage_jan,
    EB1_outage_jan,
    EB2_outage_jan,
]





def compute_ideal_nadir_table(base_problem, scenarios):
    rows = []
    prepared_scenarios = {}

    for sc in scenarios:
        print(f"\nComputing ideal/nadir for scenario: {sc['name']}")

        # Build deterministic problem for this scenario
        problem_sc = build_problem_from_scenario(
            base_problem=base_problem,
            scenario=sc,
        )

        # Compute ideal and nadir
        ideal, nadir = payoff_table_method(
            problem=problem_sc,
            solver=PyomoGurobiSolver,
        )

        # Store ideal/nadir in the DESDEO problem object
        problem_sc = problem_sc.update_ideal_and_nadir(ideal, nadir)

        row = {
            "scenario": sc["name"],
        }

        for obj in OBJECTIVE_SYMBOLS:
            ideal_val = float(ideal[obj])
            nadir_val = float(nadir[obj])

            row[f"{obj}_ideal"] = ideal_val
            row[f"{obj}_nadir"] = nadir_val

            # Safer lower/upper bounds in case signs or objective definitions are unusual
            #row[f"{obj}_lower"] = min(ideal_val, nadir_val)
            #row[f"{obj}_upper"] = max(ideal_val, nadir_val)

        rows.append(row)

        prepared_scenarios[sc["name"]] = {
            "scenario": sc,
            "problem_sc": problem_sc,
            "ideal": ideal,
            "nadir": nadir,
        }

    ideal_nadir_df = pd.DataFrame(rows)

    return ideal_nadir_df, prepared_scenarios


# run the ideal/nadir computation for all scenarios and store results in a DataFrame
ideal_nadir_df, prepared_scenarios = compute_ideal_nadir_table(
    base_problem=problem,
    scenarios=scenarios,
)

pd.set_option("display.max_columns", None)
print(ideal_nadir_df)





# =============================================================================
# FIX 1 — RP generation cell (the cell with common_ideal / common_nadir)
#
# Problem: the empty-range check from your original notebook is missing.
# If for any objective the worst ideal > best nadir, the reference points
# will be placed outside what any scenario can achieve, causing solver failures.
#
# Replace your current RP cell with this:
# =============================================================================
 
N_RP = 100    # change to 10 for a quick test
SEED = 42
 
common_ideal = {
    obj: ideal_nadir_df[f"{obj}_ideal"].max()   # worst ideal across scenarios
    for obj in OBJECTIVE_SYMBOLS
}
common_nadir = {
    obj: ideal_nadir_df[f"{obj}_nadir"].min()   # best nadir across scenarios
    for obj in OBJECTIVE_SYMBOLS
}
 
# ── safety check (was in original notebook, missing from new version) ────────
empty_objs = [
    obj for obj in OBJECTIVE_SYMBOLS
    if common_ideal[obj] > common_nadir[obj]
]
if empty_objs:
    for obj in empty_objs:
        print(
            f"WARNING: No common range for {obj}: "
            f"worst_ideal={common_ideal[obj]:.4g} > best_nadir={common_nadir[obj]:.4g}"
        )
        # Widen the range slightly so reference points are still placeable
        mid = 0.5 * (common_ideal[obj] + common_nadir[obj])
        span = abs(common_ideal[obj] - common_nadir[obj]) + 1.0
        common_ideal[obj] = mid - 0.5 * span
        common_nadir[obj] = mid + 0.5 * span
        print(f"         Auto-widened to [{common_ideal[obj]:.4g}, {common_nadir[obj]:.4g}]")
 
reference_points = generate_reference_points(
    ideal   = common_ideal,
    nadir   = common_nadir,
    n_total = N_RP,
    seed    = SEED,
)
 
print(f"Reference points generated: {len(reference_points)}")
print("First point:", reference_points[0])






# ===========================================================================
## CELL 3 — generate the full solution pool
#
# By default, uses ALL 8 scalariser configs in SCALARIZER_CONFIGS.
# To use a subset for a quick test, e.g. only the two diff variants:
#
#   subset_scalars = [c for c in SCALARIZER_CONFIGS if "diff_rho1e6" in c["name"]
#                     or "nondiff" in c["name"]]
#
# Estimated wall time (Gurobi on a laptop, January model, 744-h):
#   ~2-5 min per solve → 6400 solves ≈ 5-20 hours total.
# For quick testing, set N_RP = 10 and use 2 scalarisers.
# ===========================================================================

# ── Quick-test mode: reduce to 10 RPs × 2 scalarisers ──────────────────────
"""QUICK_TEST = True   # ← change to False for the full run
 
if QUICK_TEST:
    rps_to_use      = reference_points[:5]        # only 5 RPs for test
    scalars_to_use  = SCALARIZER_CONFIGS[:2]      # only 2 scalarisers
else:
    rps_to_use      = reference_points            # all 100 RPs
    scalars_to_use  = SCALARIZER_CONFIGS          # all 8 scalarisers
 
all_results = generate_solution_pool(
    base_problem       = problem,
    scenarios          = scenarios,
    prepared_scenarios = prepared_scenarios,
    reference_points   = rps_to_use,
    scalarizer_configs = scalars_to_use,
    verbose            = True,
)"""

# CHANGE THESE THREE LINES:
QUICK_TEST = False # for quick test, put this as "true"

if QUICK_TEST:
    rps_to_use     = reference_points[:3]          # 3 RPs — one per main strategy
    scalars_to_use = SCALARIZER_CONFIGS            # ALL 6 — must test each for errors
    scenarios_to_use = scenarios[:2]               # baseline + first disruption only
else:
    rps_to_use       = reference_points
    scalars_to_use   = SCALARIZER_CONFIGS
    scenarios_to_use = scenarios

all_results = generate_solution_pool(
    base_problem       = problem,
    scenarios          = scenarios_to_use,         # ← was: scenarios
    prepared_scenarios = prepared_scenarios,
    reference_points   = rps_to_use,
    scalarizer_configs = scalars_to_use,
    verbose            = True,
)

 
print(f"\nTotal solutions in pool: {len(all_results)}")





# Save reference points to disk for reproducibility
import json
rp_path = Path(r"data/reference_points.json")
with open(rp_path, "w") as f:
    json.dump(reference_points, f)
print(f"Reference points saved: {len(reference_points)} points → {rp_path}")




from sanity_check import (
    print_objective_formula,
    sanity_check_result,
    print_sanity_report,
    run_all_sanity_checks,
)

scenarios_by_name = {sc["name"]: sc for sc in scenarios}

# confirm formula
print_objective_formula(all_results[0]["result"]["problem_sc"], symbol="obj1")

# detailed report on first result
report = sanity_check_result(
    result_dict=all_results[0]["result"],
    scenario=scenarios_by_name[all_results[0]["scenario_name"]],
)
print_sanity_report(report)

# summary table across all 80 results
summary_df = run_all_sanity_checks(all_results, scenarios_by_name)
print(summary_df.to_string())

failed = summary_df[~summary_df["all_pass"]]
print(f"\n{len(failed)} result(s) failed at least one check.")





# ── save everything ───────────────────────────────────────────────────────────
#from save_results import save_all_results

save_all_results(
    all_results       = all_results,
    scenarios_by_name = scenarios_by_name,
    sanity_summary_df = summary_df,
    excel_path = r"data/results_january_threshold_regret.xlsx",
    #csv_dir    = r"data",
    csv_dir    = r"data",
)





# Run this in your notebook and paste the result into dashboard.py line 47
from base_data1 import BASE
total_demand = sum(BASE["D"])
print(f"TOTAL_DEMAND_JAN_MWH = {total_demand:,.0f}")
