from desdeo.problem import Constant, Constraint, Problem, Variable, Objective, VariableTypeEnum, TensorVariable, TensorConstant, ConstraintTypeEnum
import numpy as np
from pprint import pprint
import pandas as pd
import re
from typing import Any, Dict, List
import numbers
from base_data1 import N_STEPS as n_steps, UNCERTAIN_TC_SYMBOLS, SHARED_VAR_SYMBOLS, Q_UNMET_UB_FRAC, SEASON_BLOCKS


# helper for winter (january)
def get_time_window_indices(
    season: str = "winter",
    block_id: int = 0,
    start_in_block: int = 0,
    hours: int = 24 * 30,
):
    """
    Select one time window from SEASON_BLOCKS.
    Default: first 30-day winter window.

    Returns indices into the full-year BASE arrays.
    """
    block = list(SEASON_BLOCKS[season][block_id])

    if start_in_block + hours > len(block):
        raise ValueError(
            f"Requested window [{start_in_block}, {start_in_block + hours}) "
            f"but {season} block has only {len(block)} hours."
        )

    return [int(i) for i in block[start_in_block:start_in_block + hours]]


def _take(vals, idxs):
    """Take a time-window from a full-year list/array."""
    return [vals[int(i)] for i in idxs]


def event_positions(n_window: int, duration: int, start="middle", rng=None):
    """
    Return one contiguous disturbance block inside the one-month window.
    No count is used.
    """
    duration = int(round(float(duration)))

    if duration <= 0:
        return []

    duration = min(duration, n_window)

    if rng is None:
        rng = np.random.default_rng(0)

    if isinstance(start, int):
        s = max(0, min(start, n_window - duration))
    elif start == "begin":
        s = 0
    elif start == "end":
        s = n_window - duration
    elif start == "random":
        s = int(rng.integers(0, n_window - duration + 1))
    else:
        s = (n_window - duration) // 2

    return list(range(s, s + duration))


def apply_multiplier_block(vals, multiplier, duration, start="middle", rng=None, ndigits=3):
    """
    Apply one duration-based multiplier block.
    Example:
        alpha_DC = 0.0 for 24 h means complete DC loss for 24 h.
        bio_avail_mult = 0.3 means only 30% biomass available.
    """
    out = list(vals)
    pos = event_positions(len(out), duration, start=start, rng=rng)

    for i in pos:
        out[i] = round(float(out[i]) * float(multiplier), ndigits)

    return out, pos


# historical worst numbers for demand and price
def worst_block_start(historical_values, duration: int):
    """
    Find the start of the worst historical block using maximum total value
    over a block of length = duration.
    """
    arr = np.asarray(historical_values, dtype=float)
    duration = int(round(float(duration)))

    if duration <= 0:
        return None

    if len(arr) < duration:
        raise ValueError("Historical profile is shorter than the requested duration.")

    scores = np.convolve(arr, np.ones(duration), mode="valid")
    return int(np.argmax(scores))


def apply_demand_spike(
    D_vals,
    demand_spike_value,
    demand_spike_duration,
    historical_demand=None,
    start="middle",
    rng=None,
):
    """
    If historical_demand is given:
        replace the disturbance block by the worst historical demand block.
    Otherwise:
        multiply the base demand by demand_spike_value.
    """
    out = list(D_vals)
    duration = int(round(float(demand_spike_duration)))
    pos = event_positions(len(out), duration, start=start, rng=rng)

    if not pos:
        return out, pos

    if historical_demand is not None:
        h_start = worst_block_start(historical_demand, duration)
        h_block = list(np.asarray(historical_demand, dtype=float)[h_start:h_start + duration])

        for i, v in zip(pos, h_block):
            out[i] = round(float(v), 3)

    else:
        for i in pos:
            out[i] = round(float(out[i]) * float(demand_spike_value), 3)

    return out, pos


def apply_supply_temperature_spike(T_sup_vals, spike_positions, historical_demand):
    """
    Put the real supply temperature of the historical demand-spike hours into the demand-spike hours.

    historical_demand is a base_data1.DemandSpike: its `.T_sup` holds the temperature of each historical
    hour. apply_demand_spike places the worst block of historical_demand at spike_positions; the
    temperatures of that same block go to the same positions.
    """
    duration = len(spike_positions)
    h_start = worst_block_start(historical_demand, duration)
    out = list(T_sup_vals)
    for i, v in zip(spike_positions, historical_demand.T_sup[h_start:h_start + duration]):
        out[i] = round(float(v), 3)
    return out


def apply_price_spike(
    el_buy_vals,
    el_sell_vals,
    elec_price_spike_value,
    elec_price_spike_duration,
    historical_el_buy=None,
    historical_el_sell=None,
    start="middle",
    rng=None,
):
    """
    If historical_el_buy is given:
        replace the disturbance block by the worst historical electricity-price block.
        If historical_el_sell is also given, sell prices are replaced from the same historical hours.
    Otherwise:
        multiply buy and sell prices by elec_price_spike_value.
    """
    buy = list(el_buy_vals)
    sell = list(el_sell_vals)
    # convert duration to an integer number of hours
    duration = int(round(float(elec_price_spike_duration)))
    # chooses the positions inside the January profile
    pos = event_positions(len(buy), duration, start=start, rng=rng)

    if not pos:
        return buy, sell, pos

   
    if historical_el_buy is not None:
        h_buy = np.asarray(historical_el_buy, dtype=float)
        # when I pass to read the historical worst price spike period
        # duration says: Take the worst historical electricity-price block with this many hours.
        h_start = worst_block_start(h_buy, duration)
        h_buy_block = h_buy[h_start:h_start + duration]

        if historical_el_sell is not None:
            h_sell = np.asarray(historical_el_sell, dtype=float)
            h_sell_block = h_sell[h_start:h_start + duration]
        else:
            h_sell_block = None

        for k, i in enumerate(pos):
            old_buy = max(float(buy[i]), 1e-9)
            new_buy = float(h_buy_block[k])

            buy[i] = round(new_buy, 1)

            if h_sell_block is not None:
                sell[i] = round(float(h_sell_block[k]), 1)
            else:
                # keep the original sell/buy ratio if no historical sell profile is provided
                sell[i] = round(float(sell[i]) * new_buy / old_buy, 1)
    # if historical data are not provided, the code reads from the multipliers:
    else:
        for i in pos:
            buy[i] = round(float(buy[i]) * float(elec_price_spike_value), 1)
            sell[i] = round(float(sell[i]) * float(elec_price_spike_value), 1)

    return buy, sell, pos

# -----------------------------------------------------------------------
#                              multiscenario 
# -----------------------------------------------------------------------
def make_full_mapping_for_scenario(base_problem: Problem, suffix: str):
    """
    Rewrite:
    - uncertain constants -> scenario-specific constants
    - nonshared variables -> scenario-specific variables
    Shared variables stay unchanged.
    """
    mapping = {}

    for c in base_problem.constants:
        if c.symbol in UNCERTAIN_TC_SYMBOLS:
            mapping[c.symbol] = f"{c.symbol}{suffix}"

    for v in base_problem.variables:
        if v.symbol not in SHARED_VAR_SYMBOLS:
            mapping[v.symbol] = f"{v.symbol}{suffix}"

    return mapping


def build_multiscenario_problem_shared(
    base_problem: Problem,
    selected_scenarios: list,
) -> Problem:
    new_variables = []
    new_constants = []
    new_constraints = []
    new_objectives = []

    # 1) keep all non-uncertain constants once
    for c in base_problem.constants:
        if c.symbol not in UNCERTAIN_TC_SYMBOLS:
            new_constants.append(c)

    # 2) keep shared variables once
    for v in base_problem.variables:
        if v.symbol in SHARED_VAR_SYMBOLS:
            new_variables.append(v)

    # 3) scenario-specific variables, constants, constraints, and scenario objectives
    for sc_idx, sc in enumerate(selected_scenarios, start=1):
        suffix = f"__sc{sc_idx}"
        mapping = make_full_mapping_for_scenario(base_problem, suffix)

        # scenario-specific variables
        for v in base_problem.variables:
            if v.symbol in SHARED_VAR_SYMBOLS:
                continue

            if isinstance(v, TensorVariable):

                if v.symbol == "q_t_unmet":
                    v_new = TensorVariable(
                        name=f"{v.name} ({suffix})",
                        symbol=f"{v.symbol}{suffix}",
                        shape=[n_steps],
                        variable_type=VariableTypeEnum.real,
                        initial_values=[0.0] * n_steps,
                        lowerbounds=[0.0] * n_steps,
                        upperbounds=[Q_UNMET_UB_FRAC * float(d)for d in sc["D"]],
                    )

                elif v.symbol == "p_t_buy":
                    ub_base = _normalize_nested(v.get_upperbound_values())
                    ub_new = [
                        float(ub_base[t]) * float(sc["alpha_grid"][t])
                        for t in range(n_steps)
                    ]

                    v_new = TensorVariable(
                        name=f"{v.name} ({suffix})",
                        symbol=f"{v.symbol}{suffix}",
                        shape=[n_steps],
                        variable_type=VariableTypeEnum.real,
                        initial_values=[0.0] * n_steps,
                        lowerbounds=[0.0] * n_steps,
                        upperbounds=ub_new,
                    )

                else:
                    v_new = make_scenario_tensor_var(v, suffix, ub_mult=1.0)

                new_variables.append(v_new)

        # scenario-specific uncertain constants
        sc_values = {
            "D_t_DH": sc["D"],
            "EF_t_el": sc["EF_el"],
            "c_t_el_buy": sc["el_buy"],
            "c_t_el_sell": sc["el_sell"],
            "T_t_sup": sc["T_sup"],
            "gamma_t": sc["gamma"],
            "COP_t_HP": sc["COP"],
            "alpha_t_DC": sc["alpha_DC"],
            "F_t_bio": sc["F_bio"],
            "alpha_t_EB1": sc["alpha_EB1"],
            "alpha_t_EB2": sc["alpha_EB2"],
        }

        for c in base_problem.constants:
            if c.symbol in UNCERTAIN_TC_SYMBOLS:
                c_new = make_scenario_tensor_constant(
                    c, suffix, values=sc_values[c.symbol]
                )
                new_constants.append(c_new)

        # scenario-specific constraints
        for con in base_problem.constraints:
            new_constraints.append(make_scenario_constraint(con, suffix, mapping))

        # scenario-specific objectives, except investment objective obj2
        for obj in base_problem.objectives:
            if obj.symbol == "obj2":
                continue

            new_objectives.append(make_scenario_objective(obj, suffix, mapping))

    # 4) add investment objective only once
    for obj in base_problem.objectives:
        if obj.symbol == "obj2":
            new_objectives.append(obj)

    return Problem(
        name="District heating multi-scenario shared-first-stage problem",
        description=(
            "Strategic decisions are shared across scenarios; "
            "operational decisions are scenario-specific; "
            "investment objective is included only once."
        ),
        variables=new_variables,
        constants=new_constants,
        objectives=new_objectives,
        constraints=new_constraints,
    )  
    
    
# ---------- helpers needed by scenario generation ----------

def rewrite_expr(expr: Any, mapping: Dict[str, str]) -> Any:
    """Rewrite symbols inside string expressions. Handles nested lists/dicts too."""
    if isinstance(expr, str):
        out = expr
        for k, v in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
            out = re.sub(rf"\b{re.escape(k)}\b", v, out)
        return out
    if isinstance(expr, list):
        return [rewrite_expr(e, mapping) for e in expr]
    if isinstance(expr, tuple):
        return tuple(rewrite_expr(e, mapping) for e in expr)
    if isinstance(expr, dict):
        return {kk: rewrite_expr(vv, mapping) for kk, vv in expr.items()}
    return expr


def _to_py(x: Any):
    """Convert numpy scalars / numeric types into plain Python values."""
    if x is None:
        return None
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, numbers.Number):
        return float(x)
    return x


def _normalize_nested(vals: Any) -> Any:
    """Convert nested numpy arrays/scalars into Python lists/floats, but keep strings unchanged."""
    if isinstance(vals, np.ndarray):
        return _normalize_nested(vals.tolist())
    if isinstance(vals, (list, tuple)):
        return [_normalize_nested(v) for v in vals]
    if isinstance(vals, np.generic):
        return vals.item()
    if isinstance(vals, numbers.Number):
        return float(vals)
    return vals

def _clean_numeric_sequence(vals: Any) -> Any:
    """
    Remove non-numeric metadata tokens such as 'List' from flat/nested structures.
    Keeps only numeric entries (and nested numeric lists).
    """
    vals = _normalize_nested(vals)

    if isinstance(vals, list):
        cleaned = []

        for v in vals:
            # nested list: clean recursively
            if isinstance(v, list):
                cleaned.append(_clean_numeric_sequence(v))
            # numeric scalar: keep
            elif isinstance(v, numbers.Number):
                cleaned.append(float(v))
            # strings like 'List': drop
            else:
                continue

        return cleaned
    # scalar numeric
    if isinstance(vals, numbers.Number):
        return float(vals)

    return vals

def _scale_nested(vals: Any, mult: float) -> Any:
    vals = _clean_numeric_sequence(vals)
    if isinstance(vals, list):
        return [_scale_nested(v, mult) for v in vals]
    if vals is None:
        return None
    return float(vals) * float(mult)


def _zeros_like(vals: Any) -> Any:
    vals = _clean_numeric_sequence(vals)
    if isinstance(vals, list):
        return [_zeros_like(v) for v in vals]
    if vals is None:
        return None
    return 0.0


def get_constant_by_symbol(constants: List, symbol: str):
    for c in constants:
        if c.symbol == symbol:
            return c
    raise KeyError(f"Constant with symbol '{symbol}' not found.")

def make_scenario_constant(base_c: Constant, suffix: str, value: Any = None) -> Constant:
    val = base_c.value if value is None else _to_py(value)
    return Constant(
        name=f"{base_c.name} ({suffix})",
        symbol=f"{base_c.symbol}{suffix}",
        value=val,
    )


def get_tensor_constant_values(tc: TensorConstant):
    """
    Read the numeric values from a TensorConstant and strip metadata tokens like 'List'.
    """
    # Try direct attributes first
    for attr in ("values", "_values", "value"):
        if hasattr(tc, attr):
            vals = getattr(tc, attr)
            if vals is not None:
                cleaned = _clean_numeric_sequence(vals)
                if isinstance(cleaned, list) and len(cleaned) > 0:
                    return cleaned

    # Fallback to model_dump
    try:
        data = tc.model_dump()
        if isinstance(data, dict) and "values" in data:
            cleaned = _clean_numeric_sequence(data["values"])
            if isinstance(cleaned, list) and len(cleaned) > 0:
                return cleaned
    except Exception:
        pass

    raise ValueError(f"Could not extract numeric values from TensorConstant '{tc.symbol}'.")


def make_scenario_tensor_constant(base_c: TensorConstant, suffix: str, values: Any = None) -> TensorConstant:
    vals = get_tensor_constant_values(base_c) if values is None else _clean_numeric_sequence(values)

    # preserve original shape if available
    if hasattr(base_c, "shape"):
        shape = list(base_c.shape)
    else:
        shape = [len(vals)]

    return TensorConstant(
        name=f"{base_c.name} ({suffix})",
        symbol=f"{base_c.symbol}{suffix}",
        shape=shape,
        values=vals,
    )


def scale_profile(vals: Any, mult: float) -> Any:
    return _scale_nested(vals, mult)


def make_scenario_tensor_var(base_var: TensorVariable, suffix: str, ub_mult: float) -> TensorVariable:
    """
    Create a scenario copy of a TensorVariable with scenario-adjusted bounds.
    """
    ub = _normalize_nested(base_var.get_upperbound_values())
    lb = _normalize_nested(base_var.get_lowerbound_values())
    init = _normalize_nested(base_var.get_initial_values())

    if ub_mult <= 1e-12:
        ub_new = _zeros_like(ub)
        lb_new = _zeros_like(lb)
        init_new = _zeros_like(init)
    elif abs(ub_mult - 1.0) < 1e-12:
        ub_new, lb_new, init_new = ub, lb, init
    else:
        ub_new = _scale_nested(ub, ub_mult)
        lb_new, init_new = lb, init

    data = base_var.model_dump()
    data.update({
        "name": f"{base_var.name} ({suffix})",
        "symbol": f"{base_var.symbol}{suffix}",
        "upperbounds": ub_new,
        "lowerbounds": lb_new,
        "initial_values": init_new,
    })
    return TensorVariable(**data)


def make_scenario_constraint(base_c: Constraint, suffix: str, mapping: Dict[str, str]) -> Constraint:
    expr = rewrite_expr(base_c.func, mapping)

    data = base_c.model_dump()
    data.update({
        "name": f"{base_c.name}{suffix}",
        "symbol": f"{base_c.symbol}{suffix}",
        "func": expr,
    })
    return Constraint(**data)


def make_scenario_objective(base_obj: Objective, suffix: str, mapping: Dict[str, str]) -> Objective:
    expr = rewrite_expr(base_obj.func, mapping)

    data = base_obj.model_dump()
    data.update({
        "name": f"{base_obj.name} ({suffix})",
        "symbol": f"{base_obj.symbol}{suffix}",
        "func": expr,
    })
    return Objective(**data)

def replace_by_symbol(items, new_item):
    out = []
    found = False
    for item in items:
        if item.symbol == new_item.symbol:
            out.append(new_item)
            found = True
        else:
            out.append(item)
    if not found:
        raise KeyError(f"Symbol '{new_item.symbol}' not found for replacement.")
    return out


def build_problem_from_scenario(base_problem: Problem, scenario: dict,
    #y_EB2_value: int = 1,
    #shortage_ub_mult: float = 1.0,
) -> Problem:
    """
    Build one deterministic problem instance for one sampled scenario.

    Reuses the base problem's constraints/objectives as-is, because all symbols
    stay unchanged. Only scenario-sensitive constants and q_t_unmet bounds
    are replaced.
    """
    D_vals = scenario["D"]
    n = len(D_vals)
    T_sup_vals = scenario["T_sup"]
    gamma_vals = scenario["gamma"]
    cop_vals = scenario["COP"]
    el_buy_vals = scenario["el_buy"]
    el_sell_vals = scenario["el_sell"]
    EF_el_vals = scenario["EF_el"]
    co2_price_vals = scenario["c_t_CO2"]
    alpha_DC_vals = scenario["alpha_DC"]
    F_bio_vals = scenario["F_bio"]
    alpha_grid_vals = scenario["alpha_grid"]
    alpha_EB1_vals = scenario["alpha_EB1"]
    alpha_EB2_vals = scenario["alpha_EB2"]
    
    # --- start from base variables/constants ---
    new_variables = list(base_problem.variables)
    new_constants = list(base_problem.constants)

    # ---------------- replace scenario-sensitive constants ----------------
    constant_10_new = TensorConstant(
    name="available biomass fuel",
    symbol="F_t_bio",
    shape=[n],
    values=F_bio_vals,
)
    
    constant_12_new = TensorConstant(
        name="District heat demand at time t",
        symbol="D_t_DH",
        shape=[n],
        values=D_vals,
    )

    constant_13_new = TensorConstant(
        name="Emission factor of electricity",
        symbol="EF_t_el",
        shape=[n],
        values=EF_el_vals,
    )

    constant_15_new = TensorConstant(
        name="Electricity buy",
        symbol="c_t_el_buy",
        shape=[n],
        values=el_buy_vals,
    )

    constant_16_new = TensorConstant(
        name="Electricity sell",
        symbol="c_t_el_sell",
        shape=[n],
        values=el_sell_vals,
    )
    
    constant_20_new = TensorConstant(
    name="Data center waste-heat recovery multiplier",
    symbol="alpha_t_DC",
    shape=[n],
    values=alpha_DC_vals,
    )
    
    constant_21_new = TensorConstant(
        name="DH supply temperature",
        symbol="T_t_sup",
        shape=[n],
        values=T_sup_vals,
    )

    constant_25_new = TensorConstant(
        name="boost temperature rate",
        symbol="gamma_t",
        shape=[n],
        values=gamma_vals,
    )

    constant_26_new = TensorConstant(
        name="COP for Heat pump",
        symbol="COP_t_HP",
        shape=[n],
        values=cop_vals,
    )
    
    constant_38_new = TensorConstant(
    name="Availability multiplier for EB1",
    symbol="alpha_t_EB1",
    shape=[n],
    values=alpha_EB1_vals,
    )

    constant_39_new = TensorConstant(
        name="Availability multiplier for EB2",
        symbol="alpha_t_EB2",
        shape=[n],
        values=alpha_EB2_vals,
    )
    #constant_42_new = Constant(
    #    name="Investment decision for EB2",
    #    symbol="y_EB2",
    #    value=y_EB2_value,
    #)

    # c_t_el_CO2 must be recomputed per scenario since EF_el can change
    el_co2_cost_vals = [
        co2 * ef
        for co2, ef in zip(scenario["c_t_CO2"], EF_el_vals)
    ]
    constant_43_new = TensorConstant(
        name="CO2 cost of imported electricity",
        symbol="c_t_el_CO2",
        shape=[n],
        values=el_co2_cost_vals,
    )

    for c_new in [
        constant_10_new,
        constant_12_new,
        constant_13_new,
        constant_15_new,
        constant_16_new,
        constant_20_new,
        constant_21_new,
        constant_25_new,
        constant_26_new,
        constant_38_new,
        constant_39_new,
        #constant_42_new,
        constant_43_new
    ]:
        new_constants = replace_by_symbol(new_constants, c_new)

    # ---------------- replace q_t_unmet variable ----------------
    # I can change this part for the "upperbounds", and determine how much the maximum shortege must be for the demand
    base_p_buy = next(v for v in new_variables if v.symbol == "p_t_buy")

    variable_p_buy_new = TensorVariable(
        name=base_p_buy.name,
        symbol="p_t_buy",
        shape=[n],
        variable_type=VariableTypeEnum.real,
        initial_values=[0.0] * n,
        lowerbounds=[0.0] * n,
        upperbounds=[
            float(base_p_buy.get_upperbound_values()[t]) * float(alpha_grid_vals[t])
            for t in range(n)
        ],
    )
    
    variable_q_t_unmet = TensorVariable(
        name="unmet DH heat demand",
        symbol="q_t_unmet",
        shape=[n],
        variable_type=VariableTypeEnum.real,
        initial_values=[0.0] * n,
        lowerbounds=[0.0] * n,
        upperbounds=[Q_UNMET_UB_FRAC * float(d) for d in D_vals],
    )

    new_variables = replace_by_symbol(new_variables, variable_q_t_unmet)
    new_variables = replace_by_symbol(new_variables, variable_p_buy_new)

    # ---------------- optional: keep ideal/nadir if already available ----------------
    problem_sc = Problem(
        name=f"{base_problem.name} ({scenario.get('name', 'scenario')})",
        description=f"{base_problem.description} | season={scenario.get('season', 'NA')}",
        variables=new_variables,
        constants=new_constants,
        objectives=list(base_problem.objectives),
        constraints=list(base_problem.constraints),
    )

    return problem_sc


    # ------------------
    # feasibility analysis: these must be based on the decision-makers' preferences and I must not put arbitrary numbers!
    # ------------------
    
    
def get_result_variable_dict(result):
    for attr in [
        "optimal_variables",
        "variables",
        "decision_variables",
        "optimal_decision_variables",
    ]:
        if hasattr(result, attr):
            vals = getattr(result, attr)
            if isinstance(vals, dict):
                return vals
    return {}

def summarize_multiscenario_result_shared(result, selected_scenarios, shortage_tol=1e-6):
    objs = getattr(result, "optimal_objectives", {})
    vardict = get_result_variable_dict(result)

    rows = []
    for j, sc in enumerate(selected_scenarios, start=1):
        suf = f"__sc{j}"

        q_unmet = np.array(vardict.get(f"q_t_unmet{suf}", []), dtype=float)
        p_buy = np.array(vardict.get(f"p_t_buy{suf}", []), dtype=float)
        F_BB = np.array(vardict.get(f"F_t_BB{suf}", []), dtype=float)
        F_CHP = np.array(vardict.get(f"F_t_CHP{suf}", []), dtype=float)
        S_TES = np.array(vardict.get(f"S_t_TES{suf}", []), dtype=float)

        if q_unmet.size > 0:
            total_unmet_heat = float(q_unmet.sum())
            max_unmet_hour = float(q_unmet.max())
            hours_with_unmet = int(np.sum(q_unmet > shortage_tol))
            full_DH_demand_satisfied = bool(np.all(q_unmet <= shortage_tol))
        else:
            total_unmet_heat = None
            max_unmet_hour = None
            hours_with_unmet = None
            full_DH_demand_satisfied = False

        row = {
            "scenario_key": f"sc{j}",
            "scenario_name": sc.get("name"),
            "season": sc.get("season"),

            "obj1": objs.get(f"obj1{suf}"),
            #"obj2": objs.get(f"obj2{suf}"),
            "obj2": objs.get("obj2"),
            "obj3": objs.get(f"obj3{suf}"),
            "obj4": objs.get(f"obj4{suf}"),

            "full_DH_demand_satisfied": full_DH_demand_satisfied,
            "total_q_t_unmet": total_unmet_heat,
            "max_hourly_q_t_unmet": max_unmet_hour,
            "hours_with_unmet": hours_with_unmet,

            "total_grid_import_plan": float(p_buy.sum()) if p_buy.size else None,
            "total_biomass_BB_plan": float(F_BB.sum()) if F_BB.size else None,
            "total_biomass_CHP_plan": float(F_CHP.sum()) if F_CHP.size else None,
            #"min_TES_plan": float(S_TES.min()) if S_TES.size else None,
            "max_TES_plan": float(S_TES.max()) if S_TES.size else None,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_candidate_robustness(results_df):
    return (
        results_df.groupby("candidate_id", as_index=False)
        .agg(
            scenarios_tested=("scenario", "count"),
            solver_feasible_rate=("solver_feasible", "mean"),
            survival_rate=("survives", "mean"),
            worst_total_unmet_heat=("total_unmet_heat", "max"),
            worst_max_hourly_unmet_heat=("max_hourly_unmet_heat", "max"),
            total_hours_with_unmet=("hours_with_unmet", "sum"),
            mean_obj1=("obj1", "mean"),
            mean_obj2=("obj2", "mean"),
            mean_obj3=("obj3", "mean"),
            mean_obj4=("obj4", "mean"),
        )
        .sort_values(["survival_rate", "solver_feasible_rate", "candidate_id"],
                     ascending=[False, False, True])
    )
    
    
    
