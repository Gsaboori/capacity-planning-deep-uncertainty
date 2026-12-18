# =============================================================================
#  sanity_check.py
#  Post-solve sanity checks for the district heating optimization.
#
#  Strategy: since DESDEO's PyomoGurobiSolver does not expose the internal
#  Pyomo model, we recompute every term manually from the extracted decision
#  variable values and the scenario time-series. This is actually MORE
#  transparent than a model-based check — every formula is explicit Python.
#
#  HOW TO USE
#  ----------
#  Step 0  — run print_objective_formula(problem_sc) ONCE to see the exact
#             obj1 string so you can confirm the formula below matches.
#
#  Step 1  — call sanity_check_result(result_dict, scenario) after each solve.
#
#  Step 2  — call print_sanity_report(report) to see the breakdown.
#
#  Step 3  — adjust the two constant names in CHECK 1 (c_unmet symbol) if
#             yours is named differently in constants_2025.csv.
# =============================================================================

import numpy as np
import pandas as pd
from base_data1 import getC
from helper_functions1 import get_tensor_constant_values   # battle-tested extractor


# =============================================================================
#  STEP 0 — inspect the objective formula stored in the DESDEO problem object
# =============================================================================

def print_objective_formula(problem_sc, symbol="obj1"):
    """
    Print the raw expression string that DESDEO uses for one objective.
    Run this once to confirm the formula in CHECK 1 below is correct.
    """
    for obj in problem_sc.objectives:
        if obj.symbol == symbol:
            print(f"\nFormula for {symbol}:")
            print(obj.func)
            return
    print(f"Objective '{symbol}' not found in problem.")


# =============================================================================
#  helper — extract a variable from the DESDEO result object
# =============================================================================

def _get_var(vars_dict, sym):
    """Return a numpy array (or scalar float) for one decision variable."""
    v = vars_dict.get(sym)
    if v is None:
        return None
    if isinstance(v, list):
        return np.array(v, dtype=float)
    return float(v)


def _extract_all_vars(result):
    """Pull the full variable dict from whichever attribute DESDEO uses."""
    for attr in ("optimal_variables", "variables", "decision_variables",
                 "optimal_decision_variables"):
        if hasattr(result, attr):
            d = getattr(result, attr)
            if isinstance(d, dict):
                return d
    return {}


# =============================================================================
#  MAIN SANITY CHECK
# =============================================================================

def sanity_check_result(result_dict, scenario, tol_abs=1e-2, tol_frac=1e-4):
    """
    Run all checks for one (scenario, reference-point) solve.

    Parameters
    ----------
    result_dict : dict returned by solve_one_scenario_with_reference_point
    scenario    : the scenario dict (contains time-series and n_steps)
    tol_abs     : absolute tolerance for balance checks (MWh / MW)
    tol_frac    : fractional tolerance for obj1 reconstruction

    Returns
    -------
    dict with keys: scenario, reference_point_used, all_pass, issues, checks
    """
    result    = result_dict["result"]
    problem_sc = result_dict["problem_sc"]

    reported_objs = getattr(result, "optimal_objectives", {})
    vars_dict     = _extract_all_vars(result)

    def gv(sym):
        return _get_var(vars_dict, sym)

    n = scenario["n_steps"]

    # ── time-series from scenario ─────────────────────────────────────────────
    D       = np.array(scenario["D"],       dtype=float)   # heat demand
    el_buy  = np.array(scenario["el_buy"],  dtype=float)   # buy price
    el_sell = np.array(scenario["el_sell"], dtype=float)   # sell price
    c_bio   = np.array(scenario["c_t_bio"], dtype=float)   # biomass price
    COP     = np.array(scenario["COP"],     dtype=float)   # heat-pump COP
    F_bio   = np.array(scenario["F_bio"],   dtype=float)   # bio fuel availability
    alpha_DC = np.array(scenario["alpha_DC"], dtype=float) # DC availability
    alpha_EB1 = np.array(scenario["alpha_EB1"], dtype=float)
    alpha_EB2 = np.array(scenario["alpha_EB2"], dtype=float)
    alpha_grid = np.array(scenario["alpha_grid"], dtype=float)
    p_DC    = np.array(scenario["p_DC"],    dtype=float)   # DC power

    # ── decision variables ────────────────────────────────────────────────────
    p_buy        = gv("p_t_buy")
    p_sell       = gv("p_t_sell")
    p_CHP        = gv("p_t_CHP")
    p_EB1        = gv("p_t_EB1")
    p_EB2        = gv("p_t_EB2")
    p_HP         = gv("p_t_HP")

    q_EB1_DH     = gv("q_t_EB1_DH")
    q_EB1_TES    = gv("q_t_EB1_TES")
    q_EB1_out    = gv("q_t_EB1_out")
    q_BB_DH      = gv("q_t_BB_DH")
    q_BB_TES     = gv("q_t_BB_TES")
    q_BB_out     = gv("q_t_BB_out")
    q_CHP_DH     = gv("q_t_CHP_DH")
    q_CHP_TES    = gv("q_t_CHP_TES")
    q_CHP_out    = gv("q_t_CHP_out")
    q_HP_DH      = gv("q_t_HP_DH")
    q_HP_TES     = gv("q_t_HP_TES")
    q_HP_out     = gv("q_t_HP_out")
    q_EB2_boost  = gv("q_t_EB2_boost")
    q_DC_used    = gv("q_t_DC_used")
    q_unmet      = gv("q_t_unmet")

    q_TES_ch     = gv("q_t_TES_ch")
    q_TES_dis    = gv("q_t_TES_dis")
    S_TES        = gv("S_t_TES")

    F_BB         = gv("F_t_BB")
    F_CHP        = gv("F_t_CHP")

    S_new_TES    = gv("S_new_TES")
    Q_new_EB1    = gv("Q_new_EB1")
    Q_new_BB     = gv("Q_new_BB")
    Q_new_CHP    = gv("Q_new_CHP")
    Q_new_EB2    = gv("Q_new_EB2")
    Q_new_HP     = gv("Q_new_HP")

    issues = []
    checks = {}

    # =========================================================================
    # CHECK 1  obj1 component decomposition
    # =========================================================================
    # Confirmed formula (from print_objective_formula output):
    #
    #   obj1 = Σ_t [ c_t_el_buy[t]  · p_t_buy[t] ]   electricity energy cost
    #        + Σ_t [ c_t_el_CO2[t]  · p_t_buy[t] ]   CO2 cost on electricity ← was missing
    #        + Σ_t [ c_t_bio[t]     · F_t_BB[t]  ]   biomass boiler fuel cost
    #        + Σ_t [ c_t_bio[t]     · F_t_CHP[t] ]   CHP biomass fuel cost
    #        + VOLL · Σ_t [ q_t_unmet[t] ]            value-of-lost-load penalty ← was named c_unmet
    #        - Σ_t [ c_t_el_sell[t] · p_t_sell[t]]   electricity sell revenue
    # =========================================================================

    el_purchase_cost = float(np.sum(el_buy * p_buy))
    el_sell_revenue  = float(np.sum(el_sell * p_sell))
    bio_cost         = float(np.sum(c_bio * (F_BB + F_CHP)))

    # ── CO2 cost on electricity: extract c_t_el_CO2 from problem constants ────
    # Uses the same get_tensor_constant_values() already used throughout the
    # codebase (helper_functions1.py) — handles DESDEO's TensorConstant quirks.
    c_t_el_CO2 = None
    for const in problem_sc.constants:
        if const.symbol == "c_t_el_CO2":
            try:
                vals = get_tensor_constant_values(const)
                arr  = np.array(vals, dtype=float)
                if len(arr) == n:
                    c_t_el_CO2 = arr
                else:
                    issues.append(
                        f"CHECK 1 WARNING — c_t_el_CO2 has length {len(arr)}, "
                        f"expected {n}; CO2 cost excluded."
                    )
            except Exception as e:
                issues.append(
                    f"CHECK 1 WARNING — get_tensor_constant_values failed "
                    f"for c_t_el_CO2: {e}; CO2 cost excluded."
                )
            break
    else:
        issues.append(
            "CHECK 1 WARNING — 'c_t_el_CO2' not found in problem constants; "
            "CO2 cost excluded. Available CO2-related symbols: "
            + str([c.symbol for c in problem_sc.constants if "co2" in c.symbol.lower() or "CO2" in c.symbol])
        )

    if c_t_el_CO2 is not None:
        co2_el_cost = float(np.sum(c_t_el_CO2 * p_buy))
    else:
        co2_el_cost = float("nan")

    # ── VOLL: Value of Lost Load — penalty constant name confirmed from formula ─
    try:
        VOLL = float(getC("VOLL"))
    except KeyError:
        VOLL = 0.0
        issues.append(
            "CHECK 1 WARNING — 'VOLL' not found in constants_2025.csv; "
            "unmet demand penalty set to 0."
        )

    unmet_penalty = VOLL * float(np.sum(q_unmet))

    # ── full reconstruction ───────────────────────────────────────────────────
    co2_term            = co2_el_cost if np.isfinite(co2_el_cost) else 0.0
    obj1_reconstructed  = el_purchase_cost + co2_term - el_sell_revenue + bio_cost + unmet_penalty
    obj1_reported       = float(reported_objs.get("obj1", np.nan))
    obj1_diff           = abs(obj1_reconstructed - obj1_reported)
    obj1_ok             = obj1_diff <= max(tol_abs, tol_frac * abs(obj1_reported))

    checks["1_obj1_decomposition"] = {
        "electricity_purchase_cost":  el_purchase_cost,
        "co2_cost_on_electricity":    co2_el_cost,
        "electricity_sell_revenue":   el_sell_revenue,
        "biomass_fuel_cost":          bio_cost,
        "unmet_demand_penalty":       unmet_penalty,
        "VOLL_used":                  VOLL,
        "obj1_reconstructed":         obj1_reconstructed,
        "obj1_reported":              obj1_reported,
        "difference":                 obj1_diff,
        "pass":                       obj1_ok,
    }
    if not obj1_ok:
        issues.append(
            f"CHECK 1 FAIL — obj1 mismatch: "
            f"reported={obj1_reported:.6g}, "
            f"reconstructed={obj1_reconstructed:.6g}, "
            f"diff={obj1_diff:.4g}"
        )

    # =========================================================================
    # CHECK 2  Heat balance at every timestep
    # Supply (all sources + unmet slack) must equal demand exactly.
    # =========================================================================
    heat_supply = (
        q_EB1_DH + q_BB_DH + q_CHP_DH
        + q_HP_DH + q_EB2_boost
        + q_TES_dis
        + q_unmet
    )
    heat_err    = heat_supply - D
    max_heat_t  = int(np.argmax(np.abs(heat_err)))
    max_heat_e  = float(np.abs(heat_err[max_heat_t]))
    heat_ok     = max_heat_e <= tol_abs

    checks["2_heat_balance"] = {
        "max_abs_error_MWh":  max_heat_e,
        "worst_timestep":     max_heat_t,
        "supply_at_worst":    float(heat_supply[max_heat_t]),
        "demand_at_worst":    float(D[max_heat_t]),
        "unmet_at_worst":     float(q_unmet[max_heat_t]),
        "total_unmet_MWh":    float(np.sum(q_unmet)),
        "hours_with_unmet":   int(np.sum(q_unmet > tol_abs)),
        "pass":               heat_ok,
    }
    if not heat_ok:
        issues.append(
            f"CHECK 2 FAIL — heat balance error {max_heat_e:.4g} MWh at t={max_heat_t}"
        )

    # =========================================================================
    # CHECK 3  Electricity balance at every timestep
    # In: p_buy + p_CHP_gen
    # Out: p_EB1 + p_EB2 + p_HP + p_sell
    # =========================================================================
    el_in      = p_buy + p_CHP
    el_out     = p_EB1 + p_EB2 + p_HP + p_sell
    el_err     = el_in - el_out
    max_el_t   = int(np.argmax(np.abs(el_err)))
    max_el_e   = float(np.abs(el_err[max_el_t]))
    el_ok      = max_el_e <= tol_abs

    checks["3_electricity_balance"] = {
        "max_abs_error_MW": max_el_e,
        "worst_timestep":   max_el_t,
        "in_at_worst":      float(el_in[max_el_t]),
        "out_at_worst":     float(el_out[max_el_t]),
        "pass":             el_ok,
    }
    if not el_ok:
        issues.append(
            f"CHECK 3 FAIL — electricity balance error {max_el_e:.4g} MW at t={max_el_t}"
        )

    # =========================================================================
    # CHECK 4  TES state-of-charge consistency
    # S[t] = S[t-1]·(1-sigma) + q_TES_ch[t]·eta_ch - q_TES_dis[t]/eta_dis
    # =========================================================================
    try:
        sigma_TES = float(getC("sigma_TES"))
        eta_ch    = float(getC("eta_TES_ch"))
        eta_dis   = float(getC("eta_TES_dis"))
    except KeyError:
        sigma_TES, eta_ch, eta_dis = 0.0, 1.0, 1.0   # safe fallback

    TES_err = np.zeros(n)
    for t in range(1, n):
        expected    = (S_TES[t - 1] * (1.0 - sigma_TES)
                       + q_TES_ch[t] * eta_ch
                       - q_TES_dis[t] / eta_dis)
        TES_err[t]  = float(S_TES[t]) - expected

    max_TES_t    = int(np.argmax(np.abs(TES_err)))
    max_TES_e    = float(np.abs(TES_err[max_TES_t]))
    n_TES_viol   = int(np.sum(np.abs(TES_err) > tol_abs))
    TES_ok       = n_TES_viol == 0

    checks["4_TES_SoC_consistency"] = {
        "n_violations":       n_TES_viol,
        "max_abs_error_MWh":  max_TES_e,
        "worst_timestep":     max_TES_t,
        "S_TES_at_worst":     float(S_TES[max_TES_t]),
        "expected_at_worst":  float(S_TES[max_TES_t]) - float(TES_err[max_TES_t]),
        "sigma_TES_used":     sigma_TES,
        "eta_ch_used":        eta_ch,
        "eta_dis_used":       eta_dis,
        "pass":               TES_ok,
    }
    if not TES_ok:
        issues.append(
            f"CHECK 4 FAIL — TES SoC inconsistency at {n_TES_viol} timesteps; "
            f"max error={max_TES_e:.4g} MWh at t={max_TES_t}"
        )

    # =========================================================================
    # CHECK 5  TES charging sources add up to q_TES_ch
    # q_TES_ch[t] = q_EB1_TES[t] + q_BB_TES[t] + q_CHP_TES[t] + q_HP_TES[t]
    # =========================================================================
    TES_ch_sum  = q_EB1_TES + q_BB_TES + q_CHP_TES + q_HP_TES
    TES_ch_err  = np.abs(q_TES_ch - TES_ch_sum)
    max_TCh_e   = float(np.max(TES_ch_err))
    TES_ch_ok   = max_TCh_e <= tol_abs

    checks["5_TES_charge_sources"] = {
        "max_abs_error_MWh": max_TCh_e,
        "pass":              TES_ch_ok,
    }
    if not TES_ch_ok:
        issues.append(
            f"CHECK 5 FAIL — TES charging sources don't sum to q_TES_ch: "
            f"max error={max_TCh_e:.4g} MWh"
        )

    # =========================================================================
    # CHECK 6  Biomass fuel availability
    # F_BB[t] + F_CHP[t] <= F_bio[t]  at every t
    # =========================================================================
    fuel_over   = (F_BB + F_CHP) - F_bio
    n_fuel_viol = int(np.sum(fuel_over > tol_abs))
    max_fuel_ov = float(np.max(fuel_over))
    fuel_ok     = n_fuel_viol == 0

    checks["6_biomass_availability"] = {
        "n_violations":          n_fuel_viol,
        "max_overuse_MWh_fuel":  max_fuel_ov,
        "pass":                  fuel_ok,
    }
    if not fuel_ok:
        issues.append(
            f"CHECK 6 FAIL — biomass overuse at {n_fuel_viol} timesteps; "
            f"max overuse={max_fuel_ov:.4g} MWh_fuel"
        )

    # =========================================================================
    # CHECK 7  Non-negativity of all flow variables
    # =========================================================================
    flow_vars = {
        "p_t_buy":    p_buy,    "p_t_sell":    p_sell,
        "p_t_CHP":    p_CHP,    "p_t_EB1":     p_EB1,
        "p_t_EB2":    p_EB2,    "p_t_HP":      p_HP,
        "q_t_EB1_DH": q_EB1_DH,"q_t_EB1_TES": q_EB1_TES,
        "q_t_BB_DH":  q_BB_DH, "q_t_BB_TES":  q_BB_TES,
        "q_t_CHP_DH": q_CHP_DH,"q_t_CHP_TES": q_CHP_TES,
        "q_t_HP_DH":  q_HP_DH, "q_t_HP_TES":  q_HP_TES,
        "q_t_EB2_boost": q_EB2_boost,
        "q_t_TES_ch": q_TES_ch,"q_t_TES_dis": q_TES_dis,
        "S_t_TES":    S_TES,   "q_t_unmet":   q_unmet,
        "F_t_BB":     F_BB,    "F_t_CHP":     F_CHP,
    }
    neg_violations = {
        sym: float(np.min(arr))
        for sym, arr in flow_vars.items()
        if arr is not None and float(np.min(arr)) < -tol_abs
    }
    neg_ok = len(neg_violations) == 0

    checks["7_non_negativity"] = {
        "violations": neg_violations,
        "pass":       neg_ok,
    }
    if not neg_ok:
        issues.append(f"CHECK 7 FAIL — negative variable values: {neg_violations}")

    # =========================================================================
    # CHECK 8  q_unmet should be zero (unless grid/supply is constrained)
    # This is a warning, not a hard fail.
    # =========================================================================
    total_unmet = float(np.sum(q_unmet))
    has_unmet   = total_unmet > tol_abs

    checks["8_unmet_demand"] = {
        "total_unmet_MWh":   total_unmet,
        "max_hourly_unmet":  float(np.max(q_unmet)),
        "hours_with_unmet":  int(np.sum(q_unmet > tol_abs)),
        "pass":              not has_unmet,   # warning only
    }
    if has_unmet:
        issues.append(
            f"CHECK 8 WARNING — unmet demand present: "
            f"total={total_unmet:.2f} MWh over "
            f"{int(np.sum(q_unmet > tol_abs))} hours"
        )

    # =========================================================================
    # CHECK 9  Device efficiency relations
    # EB1: q_EB1_out[t] = eta_EB1 * p_EB1[t]
    # BB:  q_BB_out[t]  = eta_BB  * F_BB[t]
    # CHP: q_CHP_out[t] = eta_CHP_th * F_CHP[t]
    #      p_CHP[t]     = eta_CHP_el * F_CHP[t]
    # HP:  q_HP_out[t]  = COP[t] * p_HP[t]
    # =========================================================================
    try:
        eta_EB1    = float(getC("eta_EB1"))
        eta_BB     = float(getC("eta_BB"))
        eta_CHP_th = float(getC("eta_CHP_th"))
        eta_CHP_el = float(getC("eta_CHP_el"))
    except KeyError as e:
        eta_EB1 = eta_BB = eta_CHP_th = eta_CHP_el = None
        issues.append(f"CHECK 9 SKIP — constant not found: {e}")

    eff_checks = {}

    if eta_EB1 is not None and q_EB1_out is not None:
        eb1_eff_err    = np.abs(q_EB1_out - eta_EB1 * p_EB1)
        eff_checks["EB1_efficiency"] = {
            "max_err": float(np.max(eb1_eff_err)),
            "pass":    float(np.max(eb1_eff_err)) <= tol_abs,
        }
        if float(np.max(eb1_eff_err)) > tol_abs:
            issues.append(
                f"CHECK 9 FAIL — EB1 efficiency: "
                f"max |q_EB1_out - eta_EB1*p_EB1| = {float(np.max(eb1_eff_err)):.4g}"
            )

    if eta_BB is not None and q_BB_out is not None:
        bb_eff_err     = np.abs(q_BB_out - eta_BB * F_BB)
        eff_checks["BB_efficiency"] = {
            "max_err": float(np.max(bb_eff_err)),
            "pass":    float(np.max(bb_eff_err)) <= tol_abs,
        }
        if float(np.max(bb_eff_err)) > tol_abs:
            issues.append(
                f"CHECK 9 FAIL — BB efficiency: "
                f"max |q_BB_out - eta_BB*F_BB| = {float(np.max(bb_eff_err)):.4g}"
            )

    if eta_CHP_th is not None and q_CHP_out is not None:
        chp_th_err     = np.abs(q_CHP_out - eta_CHP_th * F_CHP)
        eff_checks["CHP_thermal_efficiency"] = {
            "max_err": float(np.max(chp_th_err)),
            "pass":    float(np.max(chp_th_err)) <= tol_abs,
        }
        if float(np.max(chp_th_err)) > tol_abs:
            issues.append(
                f"CHECK 9 FAIL — CHP thermal efficiency: "
                f"max |q_CHP_out - eta_CHP_th*F_CHP| = {float(np.max(chp_th_err)):.4g}"
            )

    if eta_CHP_el is not None and p_CHP is not None:
        chp_el_err     = np.abs(p_CHP - eta_CHP_el * F_CHP)
        eff_checks["CHP_electrical_efficiency"] = {
            "max_err": float(np.max(chp_el_err)),
            "pass":    float(np.max(chp_el_err)) <= tol_abs,
        }
        if float(np.max(chp_el_err)) > tol_abs:
            issues.append(
                f"CHECK 9 FAIL — CHP electrical efficiency: "
                f"max |p_CHP - eta_CHP_el*F_CHP| = {float(np.max(chp_el_err)):.4g}"
            )

    if q_HP_out is not None and p_HP is not None:
        hp_eff_err     = np.abs(q_HP_out - COP * p_HP)
        eff_checks["HP_efficiency"] = {
            "max_err": float(np.max(hp_eff_err)),
            "pass":    float(np.max(hp_eff_err)) <= tol_abs,
        }
        if float(np.max(hp_eff_err)) > tol_abs:
            issues.append(
                f"CHECK 9 FAIL — HP efficiency: "
                f"max |q_HP_out - COP*p_HP| = {float(np.max(hp_eff_err)):.4g}"
            )

    checks["9_device_efficiencies"] = eff_checks

    # =========================================================================
    # CHECK 10  Device split consistency
    # q_EB1_out = q_EB1_DH + q_EB1_TES
    # q_BB_out  = q_BB_DH  + q_BB_TES
    # q_CHP_out = q_CHP_DH + q_CHP_TES
    # q_HP_out  = q_HP_DH  + q_HP_TES
    # =========================================================================
    split_checks = {}
    for out_var, dh_var, tes_var, label in [
        (q_EB1_out, q_EB1_DH, q_EB1_TES, "EB1"),
        (q_BB_out,  q_BB_DH,  q_BB_TES,  "BB"),
        (q_CHP_out, q_CHP_DH, q_CHP_TES, "CHP"),
        (q_HP_out,  q_HP_DH,  q_HP_TES,  "HP"),
    ]:
        if out_var is None or dh_var is None or tes_var is None:
            continue
        err     = np.abs(out_var - (dh_var + tes_var))
        max_err = float(np.max(err))
        ok      = max_err <= tol_abs
        split_checks[f"{label}_split"] = {"max_err": max_err, "pass": ok}
        if not ok:
            issues.append(
                f"CHECK 10 FAIL — {label} split: "
                f"max |q_out - q_DH - q_TES| = {max_err:.4g}"
            )

    checks["10_device_heat_splits"] = split_checks

    # =========================================================================
    # SUMMARY
    # =========================================================================
    all_pass = all(
        v.get("pass", True) if isinstance(v, dict) else True
        for v in checks.values()
    )

    return {
        "scenario":             scenario["name"],
        "reference_point_used": result_dict.get("reference_point_used", {}),
        "all_pass":             all_pass,
        "issues":               issues,
        "checks":               checks,
    }


# =============================================================================
#  PRETTY PRINTER
# =============================================================================

def print_sanity_report(report, show_all_checks=True):
    sc  = report["scenario"]
    rp  = report["reference_point_used"]
    sep = "=" * 65

    print(f"\n{sep}")
    print(f"  SANITY CHECK  |  scenario: {sc}")
    if rp:
        print(f"  Reference point: { {k: f'{v:.3g}' for k,v in rp.items()} }")
    print(sep)

    # ── always show obj1 decomposition ───────────────────────────────────────
    c = report["checks"].get("1_obj1_decomposition", {})
    if c:
        print("\n  obj1 COMPONENT BREAKDOWN")
        print(f"  {'Electricity purchase cost':40s}: {c['electricity_purchase_cost']:>15.2f} EUR")
        print(f"  {'CO2 cost on electricity':40s}: {c['co2_cost_on_electricity']:>15.2f} EUR")
        print(f"  {'Electricity sell revenue':40s}: {c['electricity_sell_revenue']:>15.2f} EUR  (subtracted)")
        print(f"  {'Biomass fuel cost':40s}: {c['biomass_fuel_cost']:>15.2f} EUR")
        print(f"  {'Unmet demand penalty (VOLL={:.0f})'.format(c['VOLL_used']):40s}: {c['unmet_demand_penalty']:>15.2f} EUR")
        print(f"  {'-'*60}")
        print(f"  {'Reconstructed obj1':40s}: {c['obj1_reconstructed']:>15.2f} EUR")
        print(f"  {'Reported obj1':40s}: {c['obj1_reported']:>15.2f} EUR")
        diff_flag = "✓" if c["pass"] else "✗  ← MISMATCH"
        print(f"  {'Difference':40s}: {c['difference']:>15.4g} EUR  {diff_flag}")

    if not show_all_checks:
        if report["issues"]:
            print("\n  ISSUES:")
            for iss in report["issues"]:
                print(f"    ✗ {iss}")
        else:
            print("\n  ✓ All checks passed.")
        return

    # ── all other checks ─────────────────────────────────────────────────────
    print()
    for name, check in report["checks"].items():
        if name == "1_obj1_decomposition":
            continue
        if isinstance(check, dict) and "pass" in check:
            status = "✓" if check["pass"] else "✗ FAIL"
            print(f"  {name}: {status}")
            for k, v in check.items():
                if k in ("pass", "violations") or v is None:
                    continue
                if isinstance(v, float):
                    print(f"      {k}: {v:.6g}")
                else:
                    print(f"      {k}: {v}")
            if "violations" in check and check["violations"]:
                print(f"      violations: {check['violations']}")
        elif isinstance(check, dict):
            # nested (device efficiencies, splits)
            for sub_name, sub in check.items():
                if isinstance(sub, dict) and "pass" in sub:
                    status = "✓" if sub["pass"] else "✗ FAIL"
                    print(f"  {name} / {sub_name}: {status}  "
                          f"max_err={sub.get('max_err', 'N/A'):.4g}")

    print()
    if report["issues"]:
        print("  ISSUES FOUND:")
        for iss in report["issues"]:
            print(f"    ✗ {iss}")
    else:
        print("  ✓ All checks passed.")
    print(sep)


# =============================================================================
#  BATCH RUNNER  — run checks across all results and return a summary DataFrame
# =============================================================================

def run_all_sanity_checks(all_results, scenarios_by_name, tol_abs=1e-2, tol_frac=1e-4):
    """
    Run sanity_check_result for every entry in all_results and collect
    the obj1 components and pass/fail flags into a summary DataFrame.

    Parameters
    ----------
    all_results       : the list built in the main solve loop
    scenarios_by_name : dict  scenario_name -> scenario dict
    """
    rows = []
    for entry in all_results:
        sc_name = entry["scenario_name"]
        sc      = scenarios_by_name[sc_name]
        report  = sanity_check_result(
            result_dict=entry["result"],
            scenario=sc,
            tol_abs=tol_abs,
            tol_frac=tol_frac,
        )

        c   = report["checks"].get("1_obj1_decomposition", {})
        hb  = report["checks"].get("2_heat_balance",       {})
        eb  = report["checks"].get("3_electricity_balance", {})
        tes = report["checks"].get("4_TES_SoC_consistency", {})
        ud  = report["checks"].get("8_unmet_demand",        {})

        rows.append({
            "scenario":            sc_name,
            "ref_id":              entry["ref_id"],
            "all_pass":            report["all_pass"],
            "n_issues":            len(report["issues"]),
            # obj1 decomposition
            "el_purchase_cost":    c.get("electricity_purchase_cost"),
            "co2_cost_on_elec":    c.get("co2_cost_on_electricity"),
            "el_sell_revenue":     c.get("electricity_sell_revenue"),
            "bio_cost":            c.get("biomass_fuel_cost"),
            "unmet_penalty":       c.get("unmet_demand_penalty"),
            "VOLL":                c.get("VOLL_used"),
            "obj1_reconstructed":  c.get("obj1_reconstructed"),
            "obj1_reported":       c.get("obj1_reported"),
            "obj1_diff":           c.get("difference"),
            "obj1_check_pass":     c.get("pass"),
            # physical checks
            "heat_balance_err":    hb.get("max_abs_error_MWh"),
            "heat_balance_pass":   hb.get("pass"),
            "elec_balance_err":    eb.get("max_abs_error_MW"),
            "elec_balance_pass":   eb.get("pass"),
            "TES_SoC_err":         tes.get("max_abs_error_MWh"),
            "TES_SoC_pass":        tes.get("pass"),
            "total_unmet_MWh":     ud.get("total_unmet_MWh"),
            "hours_with_unmet":    ud.get("hours_with_unmet"),
        })

    return pd.DataFrame(rows)
