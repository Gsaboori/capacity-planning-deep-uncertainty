# scenario generation

from scipy.stats import qmc
import numpy as np
import math
from base_data1 import ts, BASELINE_PARAMS, STRATEGIC_VAR_SYMBOLS, SEASON_BLOCKS, BASE, getC, N_STEPS as n_steps, SEASONS, series, F_bio_profile, c_t_bio, co2_price_profile, D_profile, EF_el_profile, el_buy_profile, el_sell_profile, p_DC_profile, T_sup_profile, T_ret_profile, T_source_in_profile, T_source_out_profile, T_high_profile, T_low_profile, gamma_profile, cop_profile, SHARED_VAR_SYMBOLS, UNCERTAIN_TC_SYMBOLS, Q_UNMET_UB_FRAC
from desdeo.problem import Constant, Constraint, Problem, Variable, Objective, VariableTypeEnum, TensorVariable, TensorConstant, ConstraintTypeEnum
from desdeo.tools import add_asf_diff, add_asf_nondiff, PyomoCBCSolver, PyomoGurobiSolver, ScipyMinimizeSolver, PyomoBonminSolver, PyomoIpoptSolver, GurobipySolver, payoff_table_method 
from desdeo.mcdm.nimbus import generate_starting_point, infer_classifications, solve_sub_problems
from desdeo.mcdm import rpm_solve_solutions
import pandas as pd
from math import log as Ln
from typing import Any, Dict, List
import numbers
import re
import warnings
from itertools import combinations
from helper_functions1 import apply_multiplier_block, apply_price_spike, apply_demand_spike, apply_supply_temperature_spike, _take, get_time_window_indices, get_constant_by_symbol, _normalize_nested, build_problem_from_scenario


# scenario profiles for winter (january) and single scenarios

def recompute_gamma_and_cop(
    T_sup_vals,
    T_ret_vals,
    T_TES_vals,
    T_source_in_vals,
    T_source_out_vals,
):
    eta_HP_val = float(getC("eta_HP"))

    gamma_vals = []
    cop_vals = []

    for t in range(len(T_sup_vals)):
        T_sup_C = T_sup_vals[t]
        T_ret_C = T_ret_vals[t]
        T_TES_C = T_TES_vals[t]
        T_source_in_C = T_source_in_vals[t]
        T_source_out_C = T_source_out_vals[t]

        gamma_t = compute_gama(T_sup_C, T_TES_C, T_ret_C)
        gamma_vals.append(float(gamma_t))

        T_sup_K = T_sup_C + 273.15
        T_ret_K = T_ret_C + 273.15
        T_source_in_K = T_source_in_C + 273.15
        T_source_out_K = T_source_out_C + 273.15

        T_high_K = T_high_m(T_sup_K, T_ret_K)
        T_low_K = T_low_m(T_source_in_K, T_source_out_K)

        cop_theoretical_t = compute_COP_theoretical(T_high_K, T_low_K)
        cop_vals.append(float(eta_HP_val) * float(cop_theoretical_t))

    return gamma_vals, cop_vals

# ------------------- disruption scenarios -------------
def _start_for(event_start, event_key):
    """The start of one event: `event_start` itself, or its entry for `event_key` when it is a dict.

    An event missing from the dict is not active in the scenario (its duration is 0), so the default
    it gets is never used.
    """
    if isinstance(event_start, dict):
        return event_start.get(event_key, "middle")
    return event_start


def build_january_disruption_scenario(
    params=None,
    event_start="middle",
    rng=None,
    historical_demand=None,
    historical_el_buy=None,
    historical_el_sell=None,
    name="january_scenario",
):
    """
    event_start: one start shared by every event (an hour, or "begin" / "middle" / "end" / "random"),
        or a dict {event key: start hour} giving each event its own start, keyed like `event_log`
        ("demand_spike", "elec_price_spike", "DC_loss", "bio_avail_loss", "grid_import_loss",
        "EB1_outage", "EB2_outage"). The dict form is what combined scenarios need.
    historical_demand: from base_data1.load_demand_spike_csv. Its demand values replace the demand over
        the demand-spike hours, and its `.T_sup` (supply temperature of the same historical hours)
        replaces T_sup there; gamma and COP are then recomputed from it below.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    p = dict(BASELINE_PARAMS)
    if params is not None:
        p.update(params)

    # I defined n to the lenght of demand to make sure it uses one months instead of the whole year.
    n = len(D_profile)

    D_vals = list(D_profile)
    T_sup_vals = list(T_sup_profile)
    T_ret_vals = list(T_ret_profile)
    T_TES_vals = list(BASE["T_TES"])
    T_source_in_vals = list(T_source_in_profile)
    T_source_out_vals = list(T_source_out_profile)

    el_buy_vals = list(el_buy_profile)
    el_sell_vals = list(el_sell_profile)
    EF_el_vals = list(EF_el_profile)

    p_DC_vals = list(p_DC_profile)
    F_bio_vals = list(F_bio_profile)

    alpha_DC_vals = [1.0] * n
    alpha_grid_vals = [1.0] * n
    alpha_EB1_vals = [1.0] * n
    alpha_EB2_vals = [1.0] * n

    event_log = {}

    # I applied scenarios in the helper_functions.py file
    # I considered if the historical values for the demand spike, it will be applied for this scenario; otherwise the entered value will be considered. 
    # this is true for the price spikes.
    D_vals, event_log["demand_spike"] = apply_demand_spike(
        D_vals=D_vals,
        demand_spike_value=p["demand_spike_value"],
        demand_spike_duration=p["demand_spike_duration"],
        historical_demand=historical_demand,
        start=_start_for(event_start, "demand_spike"),
        rng=rng,
    )

    # The demand spike comes with the supply temperature of the same historical hours.
    if event_log["demand_spike"] and historical_demand is not None:
        if getattr(historical_demand, "T_sup", None) is not None:
            T_sup_vals = apply_supply_temperature_spike(T_sup_vals, event_log["demand_spike"], historical_demand)
        else:
            warnings.warn(
                f"Scenario '{name}': demand spike applied with the baseline supply temperature "
                "(the demand-spike data has no temperature_spike_value column).",
                stacklevel=2,
            )

    el_buy_vals, el_sell_vals, event_log["elec_price_spike"] = apply_price_spike(
        el_buy_vals=el_buy_vals,
        el_sell_vals=el_sell_vals,
        elec_price_spike_value=p["elec_price_spike_value"],
        elec_price_spike_duration=p["elec_price_spike_duration"],
        historical_el_buy=historical_el_buy,
        historical_el_sell=historical_el_sell,
        start=_start_for(event_start, "elec_price_spike"),
        rng=rng,
    )

    alpha_DC_vals, event_log["DC_loss"] = apply_multiplier_block(
        alpha_DC_vals,
        multiplier=p["DC_loss_mult"],
        duration=p["DC_loss_duration"],
        start=_start_for(event_start, "DC_loss"),
        rng=rng,
    )

    F_bio_vals, event_log["bio_avail_loss"] = apply_multiplier_block(
        F_bio_vals,
        multiplier=p["bio_avail_mult"],
        duration=p["bio_avail_duration"],
        start=_start_for(event_start, "bio_avail_loss"),
        rng=rng,
    )

    alpha_grid_vals, event_log["grid_import_loss"] = apply_multiplier_block(
        alpha_grid_vals,
        multiplier=p["grid_import_mult"],
        duration=p["grid_import_duration"],
        start=_start_for(event_start, "grid_import_loss"),
        rng=rng,
    )

    alpha_EB1_vals, event_log["EB1_outage"] = apply_multiplier_block(
        alpha_EB1_vals,
        multiplier=p["eb1_avail_mult"],
        duration=p["eb1_outage_duration"],
        start=_start_for(event_start, "EB1_outage"),
        rng=rng,
    )

    alpha_EB2_vals, event_log["EB2_outage"] = apply_multiplier_block(
        alpha_EB2_vals,
        multiplier=p["eb2_avail_mult"],
        duration=p["eb2_outage_duration"],
        start=_start_for(event_start, "EB2_outage"),
        rng=rng,
    )

    gamma_vals, cop_vals = recompute_gamma_and_cop(
        T_sup_vals=T_sup_vals,
        T_ret_vals=T_ret_vals,
        T_TES_vals=T_TES_vals,
        T_source_in_vals=T_source_in_vals,
        T_source_out_vals=T_source_out_vals,
    )

    return {
        "name": name,
        "season": "january",
        "n_steps": n,
        "params": p,
        "event_log": event_log,

        "D": D_vals,
        "T_sup": T_sup_vals,
        "T_ret": T_ret_vals,
        "T_source_in": T_source_in_vals,
        "T_source_out": T_source_out_vals,
        "T_high_C": list(T_high_profile),
        "T_low_C": list(T_low_profile),

        "gamma": gamma_vals,
        "COP": cop_vals,

        "el_buy": el_buy_vals,
        "el_sell": el_sell_vals,
        "EF_el": EF_el_vals,
        "c_t_CO2": list(co2_price_profile),

        "p_DC": p_DC_vals,
        "alpha_DC": alpha_DC_vals,

        "F_bio": F_bio_vals,
        "c_t_bio": list(c_t_bio),

        "alpha_grid": alpha_grid_vals,
        "alpha_EB1": alpha_EB1_vals,
        "alpha_EB2": alpha_EB2_vals,
    }
    

# scenario builder for january
def build_january_baseline_scenario(name="baseline_january"):
    n = len(D_profile)

    return {
        "name": name,
        "season": "january",
        "D": D_profile,
        "T_sup": T_sup_profile,
        "T_ret": T_ret_profile,
        "T_source_in": T_source_in_profile,
        "T_source_out": T_source_out_profile,
        "T_high_C": T_high_profile,
        "T_low_C": T_low_profile,
        "gamma": gamma_profile,
        "COP": cop_profile,
        "el_buy": el_buy_profile,
        "el_sell": el_sell_profile,
        "EF_el": EF_el_profile,
        "c_t_CO2": co2_price_profile, 
        "p_DC": p_DC_profile,
        "F_bio": F_bio_profile,
        "c_t_bio": c_t_bio,
        "alpha_DC": [1.0] * n,
        "alpha_grid": [1.0] * n,
        "alpha_EB1": [1.0] * n,
        "alpha_EB2": [1.0] * n,
    }

# ---------------- Pairwise strategic-transfer analysis ----------------
def extract_strategic_solution_from_result(result, strategic_symbols=STRATEGIC_VAR_SYMBOLS):
    """
    Extract only first-stage / strategic capacity variables from a solved result.
    These are the variables that will be fixed when replaying another scenario.
    """
    out = {}

    for sym in strategic_symbols:
        vals = get_variable_values_from_result(result, sym)

        if vals is not None:
            out[sym] = _normalize_nested(vals)

    return out


def summarize_fixed_design_result(
    problem,
    result,
    status,
    design_source,
    operation_scenario,
    shortage_tol=1e-6,
):
    """
    Summarize the result of operating one scenario under a fixed strategic design.
    """
    row = {
        "design_source": design_source,
        "operation_scenario": operation_scenario,
        "status": status,
        "solver_feasible": status == "ok",
        "obj1": None,
        "obj2": None,
        "obj3": None,
        "obj4": None,
        "total_cost_obj1_plus_obj2": None,
        "total_unmet_heat": None,
        "max_hourly_unmet_heat": None,
        "hours_with_unmet": None,
        "full_DH_demand_satisfied": False,
    }

    for sym in STRATEGIC_VAR_SYMBOLS:
        row[f"fixed_{sym}"] = None

    if status != "ok" or result is None:
        return row

    if hasattr(result, "optimal_objectives"):
        row["obj1"] = result.optimal_objectives.get("obj1")
        row["obj2"] = result.optimal_objectives.get("obj2")
        row["obj3"] = result.optimal_objectives.get("obj3")
        row["obj4"] = result.optimal_objectives.get("obj4")

        if row["obj1"] is not None and row["obj2"] is not None:
            row["total_cost_obj1_plus_obj2"] = float(row["obj1"]) + float(row["obj2"])

    # unmet heat
    try:
        dt_const = get_constant_by_symbol(problem.constants, "dt")
        dt_val = float(dt_const.value)
    except Exception:
        dt_val = 1.0

    q_unmet = get_total_unmet_from_result(result)

    if q_unmet is not None:
        q_unmet = np.array(q_unmet, dtype=float)
        row["total_unmet_heat"] = float(dt_val * q_unmet.sum())
        row["max_hourly_unmet_heat"] = float(q_unmet.max())
        row["hours_with_unmet"] = int((q_unmet > shortage_tol).sum())
        row["full_DH_demand_satisfied"] = bool(np.all(q_unmet <= shortage_tol))

    # fixed strategic variables
    for sym in STRATEGIC_VAR_SYMBOLS:
        val = get_variable_values_from_result(result, sym)

        if val is not None:
            val = _normalize_nested(val)

            if isinstance(val, list):
                row[f"fixed_{sym}"] = val
            else:
                row[f"fixed_{sym}"] = float(val)

    return row


def solve_each_scenario_for_designs(
    base_problem,
    scenarios,
    design_target_symbol="obj1",
):
    """
    Step 1:
    Solve every scenario independently and extract its strategic design.

    Returns:
        design_bank: dict
            scenario_name -> strategic solution dict

        design_summary_df: DataFrame
            outcome of each scenario's own optimized design
    """
    design_bank = {}
    rows = []

    for sc in scenarios:
        sc_name = sc["name"]

        p_sc = build_problem_from_scenario(
            base_problem=base_problem,
            scenario=sc,
        )

        res, status = solve_safely(
            p_sc,
            target_symbol=design_target_symbol,
        )

        row = summarize_fixed_design_result(
            problem=p_sc,
            result=res,
            status=status,
            design_source=sc_name,
            operation_scenario=sc_name,
        )

        rows.append(row)

        if status == "ok":
            design_bank[sc_name] = extract_strategic_solution_from_result(res)

    return design_bank, pd.DataFrame(rows)


def solve_operation_with_fixed_design(
    base_problem,
    target_scenario,
    fixed_design,
    operation_target_symbol="obj1",
    eps=1e-6,
):
    """
    Solve one target scenario while fixing only the strategic capacity variables.
    All hourly operational variables remain free.
    """
    p_target = build_problem_from_scenario(
        base_problem=base_problem,
        scenario=target_scenario,
    )

    p_fixed = add_solution_fixing_constraints(
        problem=p_target,
        fixed_solution=fixed_design,
        free_symbols=[],
        eps=eps,
    )

    res, status = solve_safely(
        p_fixed,
        target_symbol=operation_target_symbol,
    )

    return p_fixed, res, status


def evaluate_pairwise_strategic_transfer(
    base_problem,
    scenarios,
    design_target_symbol="obj1",
    operation_target_symbol="obj1",
    eps=1e-6,
    shortage_tol=1e-6,
):
    """
    Full pairwise matrix experiment.

    For every source scenario i:
        solve scenario i and extract strategic capacities.

    For every target scenario j:
        fix capacities from i and re-optimize operation under scenario j.

    Returns:
        pairwise_df:
            long-format table with one row per i -> j pair.

        design_summary_df:
            each scenario's own optimized result.

        design_bank:
            dictionary of extracted strategic designs.
    """
    design_bank, design_summary_df = solve_each_scenario_for_designs(
        base_problem=base_problem,
        scenarios=scenarios,
        design_target_symbol=design_target_symbol,
    )

    rows = []

    for source_name, fixed_design in design_bank.items():
        for target_sc in scenarios:
            target_name = target_sc["name"]

            p_fixed, res, status = solve_operation_with_fixed_design(
                base_problem=base_problem,
                target_scenario=target_sc,
                fixed_design=fixed_design,
                operation_target_symbol=operation_target_symbol,
                eps=eps,
            )

            row = summarize_fixed_design_result(
                problem=p_fixed,
                result=res,
                status=status,
                design_source=source_name,
                operation_scenario=target_name,
                shortage_tol=shortage_tol,
            )

            rows.append(row)

    pairwise_df = pd.DataFrame(rows)

    return pairwise_df, design_summary_df, design_bank


def pairwise_metric_matrix(pairwise_df, metric):
    """
    Convert pairwise long table to matrix form.

    Rows:
        design source scenario

    Columns:
        operation scenario
    """
    return pairwise_df.pivot(
        index="design_source",
        columns="operation_scenario",
        values=metric,
    )


def add_pairwise_regret_columns(
    pairwise_df,
    metrics=(
        "obj1",
        "obj3",
        "obj4",
        "total_cost_obj1_plus_obj2",
        "total_unmet_heat",
        "max_hourly_unmet_heat",
        "hours_with_unmet",
    ),
):
    """
    Adds regret columns.

    For a target scenario j:
        regret(i -> j) =
            performance using design from i under j
            minus
            performance using design from j under j

    This tells how much worse scenario j operates when it cannot use its own
    optimal strategic design.
    """
    df = pairwise_df.copy()

    for metric in metrics:
        regret_col = f"regret_{metric}"
        positive_regret_col = f"positive_regret_{metric}"

        df[regret_col] = np.nan
        df[positive_regret_col] = np.nan

        for target_name in df["operation_scenario"].unique():
            diag = df[
                (df["design_source"] == target_name)
                & (df["operation_scenario"] == target_name)
            ]

            if diag.empty:
                continue

            base_val = diag.iloc[0][metric]

            if pd.isna(base_val):
                continue

            mask = df["operation_scenario"] == target_name
            df.loc[mask, regret_col] = df.loc[mask, metric] - float(base_val)
            df.loc[mask, positive_regret_col] = df.loc[mask, regret_col].clip(lower=0.0)

    return df


def get_total_unmet_from_result(result):
    """
    Hourly unmet heat as counted by obj4: curtailed heat (q_t_unmet) plus heat delivered below
    the supply temperature because EB2 did not boost it (q_t_unmet_boost). None if q_t_unmet is
    missing; results from before q_t_unmet_boost existed contribute no boost part.
    """
    q_unmet = get_variable_values_from_result(result, "q_t_unmet")
    if q_unmet is None:
        return None
    q_unmet = np.array(q_unmet, dtype=float)
    q_boost = get_variable_values_from_result(result, "q_t_unmet_boost")
    if q_boost is not None:
        q_unmet = q_unmet + np.array(q_boost, dtype=float)
    return q_unmet


def get_variable_values_from_result(result, symbol: str):
    """
    Extract a specific variable's values from a result.
    """
    candidate_attrs = [
        "optimal_variables",
        "variables",
        "decision_variables",
        "optimal_decision_variables",
    ]

    for attr in candidate_attrs:
        if not hasattr(result, attr):
            continue
        vals = getattr(result, attr)
        if vals is None:
            continue
        if isinstance(vals, dict) and symbol in vals:
            return _normalize_nested(vals[symbol])

    return None

# eps=1e-5 fixs variables to a small band around their values, instead of exact equality, for numerical stability.
# how tightly to freeze variables during replay / scenario checks.

# Helpers

def solve_safely(problem: Problem, target_symbol: str = "obj1"):
    solver = PyomoGurobiSolver(problem)
    try:
        res = solver.solve(target_symbol)
        return res, "ok"
    except Exception as e:
        return None, str(e)

## -------------------------- Temperature calculations --------------------------

def compute_gama(T_sup_C: float, T_TES_C: float, T_ret_C: float) -> float:
    """
    Boost ratio for EB2.
    Temperatures in Celsius.
    """
    denom = T_TES_C - T_ret_C
    if abs(denom) < 1e-12:
        raise ValueError("T_TES_C - T_ret_C is zero; cannot compute gamma.")
    return max(0.0, (T_sup_C - T_TES_C) / denom)


def T_high_m(T_sup_K: float, T_ret_K: float) -> float:
    """
    Log-mean temperature on the DH side.
    Inputs must be in Kelvin.
    """
    if T_sup_K <= 0 or T_ret_K <= 0:
        raise ValueError("T_sup_K and T_ret_K must be > 0.")
    if abs(T_sup_K - T_ret_K) < 1e-12:
        return T_sup_K

    denom = math.log(T_sup_K / T_ret_K)
    if abs(denom) < 1e-12:
        raise ValueError("ln(T_sup_K / T_ret_K) is zero; cannot compute T_high_m.")

    return (T_sup_K - T_ret_K) / denom


def T_low_m(T_source_in_K: float, T_source_out_K: float) -> float:
    """
    Log-mean temperature on the source side.
    Inputs must be in Kelvin.
    """
    if T_source_in_K <= 0 or T_source_out_K <= 0:
        raise ValueError("T_source_in_K and T_source_out_K must be > 0.")
    if abs(T_source_in_K - T_source_out_K) < 1e-12:
        return T_source_in_K

    denom = math.log(T_source_in_K / T_source_out_K)
    if abs(denom) < 1e-12:
        raise ValueError("ln(T_source_in_K / T_source_out_K) is zero; cannot compute T_low_m.")

    return (T_source_in_K - T_source_out_K) / denom


def compute_COP_theoretical(T_high_K: float, T_low_K: float) -> float:
    """
    Carnot COP for a heat pump.
    Inputs must be in Kelvin.
    """
    denom = T_high_K - T_low_K
    if denom <= 0:
        raise ValueError("T_high_K must be greater than T_low_K to compute COP.")
    return T_high_K / denom

T_high_profile = series(ts, "T_high_C")
T_low_profile  = series(ts, "T_low_C")

## Re-evaluate the 5 candidates on 1000 random scenarios
# step 1: extract one solved solution
def extract_solution_dict(problem: Problem, result, symbols_to_keep=None):
    out = {}
    keep = set(symbols_to_keep) if symbols_to_keep is not None else None

    for v in problem.variables:
        if keep is not None and v.symbol not in keep:
            continue
        vals = get_variable_values_from_result(result, v.symbol)
        if vals is not None:
            out[v.symbol] = _normalize_nested(vals)

    return out


def solve_candidate_set(problem_ms: Problem, reference_points: list):
    candidate_results = []

    for i, rp in enumerate(reference_points, start=1):
        scalarized_problem, target = add_asf_diff(
            problem=problem_ms,
            symbol=f"target_{i}",
            reference_point=rp,
            rho=1e-6,
            delta=1e-6,
        )

        solver = PyomoGurobiSolver(scalarized_problem)
        res = solver.solve(target)

        candidate_results.append({
            "candidate_id": i,
            "reference_point": rp,
            "result": res,
            "objectives": getattr(res, "optimal_objectives", {}),
            "solution": extract_solution_dict(problem_ms, res, symbols_to_keep=SHARED_VAR_SYMBOLS),
        })

    return candidate_results

# # Step 2: freeze variables to a source solution
def add_solution_fixing_constraints(
    problem: Problem,
    fixed_solution: dict,
    free_symbols=None,
    eps: float = 1e-5,
) -> Problem:
    free_symbols = set(free_symbols or [])
    extra_constraints = []
    ctr_id = 100000

    for v in problem.variables:
        if v.symbol in free_symbols:
            continue
        if v.symbol not in fixed_solution:
            continue

        vals = fixed_solution[v.symbol]

        # tensor variables
        if isinstance(vals, list):
            for t, val in enumerate(vals, start=1):
                val = float(val)

                extra_constraints.append(
                    Constraint(
                        name=f"fix_hi_{v.symbol}_{t}",
                        symbol=f"fix_hi_{ctr_id}",
                        func=f"{v.symbol}[{t}] - ({val + eps})",
                        cons_type=ConstraintTypeEnum.LTE,
                        is_linear=True,
                    )
                )
                ctr_id += 1

                extra_constraints.append(
                    Constraint(
                        name=f"fix_lo_{v.symbol}_{t}",
                        symbol=f"fix_lo_{ctr_id}",
                        func=f"({val - eps}) - {v.symbol}[{t}]",
                        cons_type=ConstraintTypeEnum.LTE,
                        is_linear=True,
                    )
                )
                ctr_id += 1

        # scalar variables
        elif isinstance(vals, numbers.Number):
            val = float(vals)

            extra_constraints.append(
                Constraint(
                    name=f"fix_hi_{v.symbol}",
                    symbol=f"fix_hi_{ctr_id}",
                    func=f"{v.symbol} - ({val + eps})",
                    cons_type=ConstraintTypeEnum.LTE,
                    is_linear=True,
                )
            )
            ctr_id += 1

            extra_constraints.append(
                Constraint(
                    name=f"fix_lo_{v.symbol}",
                    symbol=f"fix_lo_{ctr_id}",
                    func=f"({val - eps}) - {v.symbol}",
                    cons_type=ConstraintTypeEnum.LTE,
                    is_linear=True,
                )
            )
            ctr_id += 1

    p_fixed = Problem(
        name=problem.name + " | fixed replay",
        description=problem.description,
        variables=list(problem.variables),
        constants=list(problem.constants),
        objectives=list(problem.objectives),
        constraints=list(problem.constraints) + extra_constraints,
    )

    if problem.get_ideal_point() is not None and problem.get_nadir_point() is not None:
        p_fixed = p_fixed.update_ideal_and_nadir(
            problem.get_ideal_point(),
            problem.get_nadir_point(),
        )

    return p_fixed

# step 3: replay in all
def replay_solution_in_scenario(
    base_problem: Problem,
    target_scenario: dict,
    source_solution: dict,
    eps: float = 1e-5,
    target_symbol: str = "obj1",
):
    p_target = build_problem_from_scenario(
        base_problem=base_problem,
        scenario=target_scenario,
    )

    p_fixed = add_solution_fixing_constraints(
        problem=p_target,
        fixed_solution=source_solution,
        free_symbols=[],
        eps=eps,
    )

    res, status = solve_safely(p_fixed, target_symbol=target_symbol)
    return res, status


## generate reference points: Latin Hypercube sampled
# the function ensures that the same objective function has the same reference points across all scenarios

## “Utopian shift”
def make_utopian(ideal: dict, eps=1e-4):
    z_uto = {}
    for sym, val in ideal.items():
        z_uto[sym] = float(val) - eps   # all your objectives are written as minimization
    return z_uto
    


# ---------------------------------------------------------------------------------------------------------------
# evaluation of the scenarios: this must be set up by the decision-makers not an arbitrary numbers by myself
# ---------------------------------------------------------------------------------------------------------------
def evaluate_candidates_on_scenarios(
    base_problem,
    candidates,
    scenarios,
    eps=1e-6,
    shortage_tol=1e-6,
    total_unmet_heat_max=0.0,
    max_hourly_unmet_max=0.0,
    hours_with_unmet_max=0,
):
    rows = []

    dt_const = get_constant_by_symbol(base_problem.constants, "dt")
    dt_val = float(dt_const.value)

    for cand in candidates:
        fixed_solution = cand["solution"]   # already only SHARED_VAR_SYMBOLS

        for sc in scenarios:
            res, status = replay_solution_in_scenario(
                base_problem=base_problem,
                target_scenario=sc,
                source_solution=fixed_solution,
                eps=eps,
            )

            row = {
                "candidate_id": cand["candidate_id"],
                "scenario": sc["name"],
                "season": sc["season"],
                "status": status,
                "solver_feasible": status == "ok",
                "obj1": None,
                "obj2": None,
                "obj3": None,
                "obj4": None,
                "total_unmet_heat": None,
                "max_hourly_unmet_heat": None,
                "hours_with_unmet": None,
                "full_DH_demand_satisfied": False,
                "survives": False,
            }

            if status == "ok" and hasattr(res, "optimal_objectives"):
                row["obj1"] = res.optimal_objectives.get("obj1")
                row["obj2"] = res.optimal_objectives.get("obj2")
                row["obj3"] = res.optimal_objectives.get("obj3")
                row["obj4"] = res.optimal_objectives.get("obj4")

                q_unmet = get_total_unmet_from_result(res)
                if q_unmet is not None:
                    q_unmet = np.array(q_unmet, dtype=float)
                    row["total_unmet_heat"] = float(dt_val * q_unmet.sum())
                    row["max_hourly_unmet_heat"] = float(q_unmet.max())
                    row["hours_with_unmet"] = int((q_unmet > shortage_tol).sum())
                    row["full_DH_demand_satisfied"] = bool(np.all(q_unmet <= shortage_tol))

                    row["survives"] = bool(
                        row["total_unmet_heat"] <= total_unmet_heat_max
                        and row["max_hourly_unmet_heat"] <= max_hourly_unmet_max
                        and row["hours_with_unmet"] <= hours_with_unmet_max
                    )

            rows.append(row)

    return pd.DataFrame(rows)

## I am not sure

def generate_reference_points_same_objective_across_scenarios(
    z_uto: dict,
    z_nadir: dict,
    n_points: int = 3,
    seed: int = 42,
):
    """
    Generate reference points where the same base objective has the same
    normalized aspiration level across all scenarios.

    Example:
        obj1__sc1, obj1__sc2, obj1__sc3 all use the same alpha_obj1.
        obj3__sc1, obj3__sc2, obj3__sc3 all use the same alpha_obj3.
        obj4__sc1, obj4__sc2, obj4__sc3 all use the same alpha_obj4.
        obj2 appears only once.

    The raw aspiration values may still differ across scenarios because
    each scenario has its own utopian/nadir range.
    """
    syms = list(z_uto.keys())

    base_objs = sorted(
        set(base_objective_symbol(sym) for sym in syms)
    )

    # One sampled preference level per base objective, not per meta-objective
    sampler = qmc.LatinHypercube(d=len(base_objs), seed=seed)
    U = sampler.random(n_points)

    refs = []

    for row in U:
        alpha_by_obj = {
            obj: float(row[j])
            for j, obj in enumerate(base_objs)
        }

        rp = {}

        for sym in syms:
            obj = base_objective_symbol(sym)
            alpha = alpha_by_obj[obj]

            lo = float(z_uto[sym])
            hi = float(z_nadir[sym])

            if abs(hi - lo) < 1e-12:
                rp[sym] = lo
            else:
                rp[sym] = lo + alpha * (hi - lo)

        refs.append(rp)

    return refs

## this must be modified based on the new multipliers

def scenario_feature_vector(sc):
    x = []
    for season in SEASONS:
        p = sc["params"][season]
        x.extend([
            p["demand_mult"],
            p["spike_mult"],
            p["spike_count"],
            p["spike_duration"],
            p["temp_event_shift"],
            p["temp_event_count"],
            p["temp_event_duration"],
            p["dc_recovery_mult"],
            p["bio_avail_mult"],
            p["grid_import_mult"],
            p["eb1_outage_count"],
            p["eb1_outage_duration"],
            p["eb1_avail_mult"],
            p["eb2_outage_count"],
            p["eb2_outage_duration"],
            p["eb2_avail_mult"],
                        
        ])
    return np.array(x, dtype=float)

## this is scenario diversity. needs to be checked
def select_scenarios_diverse(pool, baseline, k=5):
    selected = [baseline]
    remaining = [sc for sc in pool if sc["name"] != baseline["name"]]

    while len(selected) < k:
        best_sc = None
        best_score = -1.0

        for sc in remaining:
            x = scenario_feature_vector(sc)
            min_dist = min(
                np.linalg.norm(x - scenario_feature_vector(s0))
                for s0 in selected
            )
            if min_dist > best_score:
                best_score = min_dist
                best_sc = sc

        selected.append(best_sc)
        remaining = [sc for sc in remaining if sc["name"] != best_sc["name"]]

    return selected

## check if the same objective has the same reference point
# the difference must be zero
def check_same_objective_reference_levels(reference_points, z_uto, z_nadir, tol=1e-8):
    for rp_id, rp in enumerate(reference_points, start=1):
        alpha_groups = {}

        for sym, value in rp.items():
            obj = base_objective_symbol(sym)

            lo = float(z_uto[sym])
            hi = float(z_nadir[sym])

            if abs(hi - lo) < 1e-12:
                alpha = 0.0
            else:
                alpha = (float(value) - lo) / (hi - lo)

            alpha_groups.setdefault(obj, []).append(alpha)

        print(f"Reference point {rp_id}")
        for obj, alphas in alpha_groups.items():
            spread = max(alphas) - min(alphas)
            print(f"  {obj}: alpha spread = {spread:.3e}")

            if spread > tol:
                print(f"    WARNING: {obj} does not have the same normalized level.")
                
                
                
# ----------------------------------------------                
# scenario selection "Eker and Kwakkel"-style: must be checked
# ----------------------------------------------
"""diversity = (1 - w) × minimum pairwise distance
          + w × mean pairwise distance
          where they used w = 0.5"""

def normalize_outcomes(df, outcome_cols):
    """
    Normalize outcome columns to [0, 1] using min/max over
    the policy-relevant scenario set.
    """
    X = df[outcome_cols].astype(float).copy()

    mins = X.min()
    maxs = X.max()
    ranges = (maxs - mins).replace(0, 1.0)

    X_norm = (X - mins) / ranges

    return X_norm.to_numpy(), mins, maxs


def subset_diversity(X, subset_indices, w=0.5):
    """
    Carlsen/Eker-Kwakkel-style diversity metric:
    weighted combination of minimum and mean pairwise distances.
    """
    if len(subset_indices) < 2:
        return 0.0

    distances = []

    for a, b in combinations(subset_indices, 2):
        d = np.linalg.norm(X[a] - X[b])
        distances.append(d)

    distances = np.array(distances, dtype=float)

    min_distance = float(distances.min())
    mean_distance = float(distances.mean())

    return (1.0 - w) * min_distance + w * mean_distance


def select_maximally_diverse_scenarios_eker_kwakkel(
    policy_relevant_df,
    pool,
    outcome_cols,
    K=4,
    w=0.5,
    max_exhaustive_combinations=2_000_000,
):
    """
    Eker-Kwakkel-style scenario selection:
    1. work only on policy-relevant scenarios
    2. normalize outcome indicators
    3. choose K scenarios maximizing diversity

    Uses exhaustive search if possible; otherwise uses greedy fallback.
    """
    df = policy_relevant_df.reset_index(drop=True).copy()

    X, mins, maxs = normalize_outcomes(df, outcome_cols)
    M = len(df)

    if M < K:
        raise ValueError(f"Only {M} policy-relevant scenarios available, but K={K} requested.")

    n_combinations = math.comb(M, K)

    # Exact Eker-Kwakkel style: exhaustive search
    if n_combinations <= max_exhaustive_combinations:
        best_subset = None
        best_score = -np.inf

        for subset in combinations(range(M), K):
            score = subset_diversity(X, subset, w=w)

            if score > best_score:
                best_score = score
                best_subset = subset

        selected_rows = df.iloc[list(best_subset)].copy()
        selected_rows["diversity_score"] = best_score
        method = "exhaustive"

    else:
        # Practical fallback for large M choose K
        selected_indices = []

        # Start from the scenario farthest from the center of outcome space
        center = X.mean(axis=0)
        first = int(np.argmax(np.linalg.norm(X - center, axis=1)))
        selected_indices.append(first)

        while len(selected_indices) < K:
            best_idx = None
            best_score = -np.inf

            for idx in range(M):
                if idx in selected_indices:
                    continue

                trial = selected_indices + [idx]
                score = subset_diversity(X, trial, w=w)

                if score > best_score:
                    best_score = score
                    best_idx = idx

            selected_indices.append(best_idx)

        selected_rows = df.iloc[selected_indices].copy()
        selected_rows["diversity_score"] = subset_diversity(X, selected_indices, w=w)
        method = "greedy_fallback"

    selected_names = selected_rows["scenario"].tolist()
    selected_scenarios = [
        sc for sc in pool
        if sc["name"] in selected_names
    ]

    return selected_scenarios, selected_rows, method


def filter_policy_relevant_scenarios(
    screening_df,
    outcome_cols,
):
    """
    Eker-Kwakkel-style policy-relevance filter.

    For minimization outcomes, keep scenarios whose values are worse than
    or equal to the median for all selected outcome indicators.
    """
    df = screening_df.dropna(subset=outcome_cols).copy()

    medians = df[outcome_cols].median()

    mask = np.ones(len(df), dtype=bool)

    for col in outcome_cols:
        # all chosen indicators here are minimization indicators
        mask &= df[col] >= medians[col]

    policy_relevant_df = df.loc[mask].copy()

    return policy_relevant_df, medians


## scenario discovery

def scenario_discovery_ideal_points(
    base_problem,
    scenarios,
    target_symbols=("obj1", "obj3", "obj4"),
):
    rows = []

    for sc in scenarios:
        row = {
            "scenario": sc["name"],
            "season": sc["season"],
        }

        # store scenario parameters
        for s in SEASONS:
            p = sc["params"][s]
            for k, v in p.items():
                row[f"{s}_{k}"] = v

        # solve ideal problems
        for target in target_symbols:
            try:
                p_sc = build_problem_from_scenario(base_problem, sc)
                solver = PyomoGurobiSolver(p_sc)
                res = solver.solve(target)

                if hasattr(res, "optimal_objectives"):
                    row[f"ideal_solve_{target}__obj1"] = res.optimal_objectives.get("obj1")
                    row[f"ideal_solve_{target}__obj2"] = res.optimal_objectives.get("obj2")
                    row[f"ideal_solve_{target}__obj3"] = res.optimal_objectives.get("obj3")
                    row[f"ideal_solve_{target}__obj4"] = res.optimal_objectives.get("obj4")

                q_unmet = get_total_unmet_from_result(res)
                if q_unmet is not None:
                    q_unmet = np.array(q_unmet, dtype=float)
                    row[f"ideal_solve_{target}__total_unmet_heat"] = float(q_unmet.sum())
                    row[f"ideal_solve_{target}__max_hourly_unmet_heat"] = float(q_unmet.max())
                    row[f"ideal_solve_{target}__hours_with_unmet"] = int((q_unmet > 1e-6).sum())

                row[f"status_{target}"] = "ok"

            except Exception as e:
                row[f"status_{target}"] = str(e)

        rows.append(row)

    return pd.DataFrame(rows)
