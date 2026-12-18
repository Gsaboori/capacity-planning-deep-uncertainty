"""
generate_solutions.py
=====================
A drop-in replacement for the reference-point generation and solve section
of Single_sc_mult_obj_threshold_regret.ipynb.

What this module adds over the original 10-RP / single-scalarizer approach
---------------------------------------------------------------------------
1. ~100 reference points sampled from four complementary strategies
   (Das-Dennis structured, Latin Hypercube, random uniform, corner points).
2. Multiple scalarising functions per reference point:
   - AASF-diff  (ρ small)   → standard augmented Chebyshev
   - AASF-diff  (ρ large)   → approaches weighted-sum behaviour
   - AASF-nondiff            → pure Chebyshev (Gurobi handles the max)
   - Weighted-ASF            → scale the normalised gap by objective weights
   Plug-in stubs for add_guess / add_generic are shown if your DESDEO
   version exposes them.
3. Deduplication of solutions that map to the same strategic design.
4. Robustness metrics (Mean/SD, Maximum Regret, Domain Criterion)
   matching the paper attached to your request.
5. A posteriori DM matching: given a new reference point from the
   decision-maker, rank all pre-computed solutions by their ASF distance
   in normalised objective space — NO re-solve needed.

On what "nearest solution to the Pareto front" means here
----------------------------------------------------------
You are correct.  In the interactive session you describe:
  • The Pareto front is *approximated in advance* by the solution pool.
  • When the DM gives a reference point q (aspirations), we compute
        ASF(f_j, q, ideal, nadir)  for every pre-solved solution j
    and return the solution(s) with the smallest ASF value.
  • The model is NOT re-solved.  Preference navigation is done purely
    by re-scoring the existing solution database.
This is an *a posteriori* preference articulation approach, distinct from
truly interactive methods (NIMBUS, RPM-interactive) that re-solve at each
iteration.  The trade-off: it is fast but limited to the coverage of the
pre-generated pool — hence the importance of generating many diverse solutions.

Usage (paste into your notebook cells)
---------------------------------------
from generate_solutions import (
    generate_reference_points,
    SCALARIZER_CONFIGS,
    generate_solution_pool,
    deduplicate_solutions,
    build_objective_matrix,
    compute_robustness_metrics,
    find_nearest_solutions,
)
"""

from __future__ import annotations

import warnings
import re
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from scipy.stats import qmc

# DESDEO imports — adjust if your version differs
from desdeo.tools import (
    add_asf_diff,
    add_asf_generic_diff,     # ← NEW: Generic ASF with explicit weights
    add_guess_sf_diff,         # ← NEW: GUESS method
    PyomoGurobiSolver,
    payoff_table_method,
)
from desdeo.problem import Problem
from helper_functions1 import build_problem_from_scenario
from base_data1 import OBJECTIVE_SYMBOLS, STRATEGIC_VAR_SYMBOLS


# ─────────────────────────────────────────────────────────────────────────────
# 1. REFERENCE POINT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def _das_dennis_points(n_dim: int, n_points_approx: int) -> np.ndarray:
    """Structured Das-Dennis reference directions (uses pymoo)."""
    try:
        from pymoo.util.ref_dirs import get_reference_directions
        rp = get_reference_directions("das-dennis", n_dim=n_dim, n_points=n_points_approx)
    except ImportError:
        warnings.warn("pymoo not available — using random uniform instead.")
        rng = np.random.default_rng(0)
        rp = rng.dirichlet(np.ones(n_dim), n_points_approx)
    return rp


def generate_reference_points(
    ideal: Dict[str, float],
    nadir: Dict[str, float],
    n_total: int = 100,
    seed: int = 42,
    das_dennis_fraction: float = 0.20,
    lhs_fraction: float = 0.35,
    uniform_fraction: float = 0.30,
    corner_fraction: float = 0.15,
) -> List[Dict[str, float]]:
    """
    Generate n_total reference points in the original objective space using
    four complementary strategies, then map each unit-simplex direction to
    the [ideal, nadir] box.

    Parameters
    ----------
    ideal, nadir : dicts  symbol → float  (from problem.get_ideal/nadir_point)
    n_total      : total reference points to generate (100 recommended)
    seed         : random seed for reproducibility
    *_fraction   : how the budget is split across strategies (must sum to 1)

    Returns
    -------
    List of dicts  {obj_symbol: float}  — one dict per reference point
    """
    assert abs(das_dennis_fraction + lhs_fraction + uniform_fraction + corner_fraction - 1.0) < 1e-9

    objs = list(OBJECTIVE_SYMBOLS)
    n_dim = len(objs)
    rng = np.random.default_rng(seed)

    # Quota per strategy
    n_dd     = max(1, round(n_total * das_dennis_fraction))
    n_lhs    = max(1, round(n_total * lhs_fraction))
    n_corner = n_dim                              # one point per objective corner
    n_uni    = max(1, n_total - n_dd - n_lhs - n_corner)

    # ── Strategy A: Das-Dennis structured ─────────────────────────────────────
    dd_normalised = _das_dennis_points(n_dim, n_dd)          # (M, n_dim), rows sum to 1

    # ── Strategy B: Latin Hypercube Sampling ──────────────────────────────────
    sampler = qmc.LatinHypercube(d=n_dim, seed=seed)
    lhs_raw = sampler.random(n=n_lhs)                        # (n_lhs, n_dim) in [0,1]
    # Normalise each row to the unit simplex
    lhs_normalised = lhs_raw / lhs_raw.sum(axis=1, keepdims=True)

    # ── Strategy C: Random uniform on the simplex ─────────────────────────────
    uni_raw = rng.exponential(1.0, size=(n_uni, n_dim))
    uni_normalised = uni_raw / uni_raw.sum(axis=1, keepdims=True)

    # ── Strategy D: Corner points — stress each objective individually ─────────
    corner_normalised = []
    for k in range(n_dim):
        row = np.full(n_dim, 0.01 / (n_dim - 1))            # small weight elsewhere
        row[k] = 1.0 - 0.01
        corner_normalised.append(row)
    corner_normalised = np.array(corner_normalised)

    # ── Stack and map to original objective space ──────────────────────────────
    all_normalised = np.vstack([dd_normalised, lhs_normalised,
                                uni_normalised, corner_normalised])

    reference_points = []
    for i, row in enumerate(all_normalised):
        rp = {}
        for j, obj in enumerate(objs):
            lo = float(ideal[obj])
            hi = float(nadir[obj])
            rp[obj] = lo + float(row[j]) * (hi - lo)
        reference_points.append(rp)

    print(
        f"Generated {len(reference_points)} reference points "
        f"(DasDennis={n_dd}, LHS={n_lhs}, uniform={n_uni}, corner={n_corner})"
    )
    return reference_points


# ─────────────────────────────────────────────────────────────────────────────
# 2. SCALARISER CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────────────

"""
SCALARIZER_CONFIGS is a list of dicts, each describing one scalariser variant.

Keys
----
name   : human-readable label stored in results
fn     : callable(problem, symbol, reference_point, **kwargs) → (scalarized, target)
kwargs : extra keyword arguments forwarded to fn

Mathematical notes
------------------
AASF (Augmented Achievement Scalarising Function):
    s(f, q) = max_i { (f_i - q_i) / (nadir_i - ideal_i) } + ρ · Σ_i { (f_i - q_i) / (nadir_i - ideal_i) }

• ρ → 0   : pure Chebyshev / L∞ — best for spreading solutions across Pareto front
• ρ → 0.5 : balanced — moderate aggregation
• ρ → 1   : approaches a weighted-sum behaviour in the normalised space

Weighted-ASF: multiply each normalised gap by a weight w_i before taking the max.
We implement this by scaling the reference point so that the standard AASF
formula implicitly applies the desired weights.  Specifically, if we want
weight w_i on objective i, we shift q_i toward ideal:
    q_i' = ideal_i + (q_i - ideal_i) / w_i
so that (f_i - q_i') / (nadir_i - ideal_i) ≈ w_i · (f_i - q_i) / (nadir_i - ideal_i).

GUESS method and add_generic (plug-in stubs)
--------------------------------------------
If your DESDEO version exports add_guess or add_generic_scalarization, uncomment
the entries in SCALARIZER_CONFIGS below.

from desdeo.tools import add_guess
SCALARIZER_CONFIGS.append({
    "name": "guess",
    "fn":   add_guess,
    "kwargs": {}
})
"""

def _weighted_asf_diff(
    problem: Problem,
    symbol: str,
    reference_point: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
    rho: float = 1e-6,
    delta: float = 1e-6,
) -> Tuple[Any, Any]:
    """
    Weighted AASF: scale each normalised gap by w_i before taking the max.
    Implemented by shifting the reference point toward the ideal point.
    """
    ideal = problem.get_ideal_point()
    nadir = problem.get_nadir_point()

    if weights is None:
        # Equal weights → same as standard AASF
        weights = {obj: 1.0 for obj in OBJECTIVE_SYMBOLS}

    shifted_rp = {}
    for obj in OBJECTIVE_SYMBOLS:
        q  = float(reference_point[obj])
        lo = float(ideal[obj])
        w  = float(weights.get(obj, 1.0))
        if w < 1e-12:
            w = 1e-12
        shifted_rp[obj] = lo + (q - lo) / w

    return add_asf_diff(
        problem=problem,
        symbol=symbol,
        reference_point=shifted_rp,
        rho=rho,
        delta=delta,
    )


# Default weight sets to cycle through
_WEIGHT_PRESETS = [
    {"obj1": 2.0, "obj2": 1.0, "obj3": 1.0, "obj4": 1.0},   # cost emphasis
    {"obj1": 1.0, "obj2": 2.0, "obj3": 1.0, "obj4": 1.0},   # investment emphasis
    {"obj1": 1.0, "obj2": 1.0, "obj3": 2.0, "obj4": 1.0},   # emissions emphasis
    {"obj1": 1.0, "obj2": 1.0, "obj3": 1.0, "obj4": 2.0},   # unmet-heat emphasis
]


def _make_weighted_asf(weights: Dict[str, float]):
    """Factory: returns a scalariser callable with fixed weights baked in."""
    def _fn(problem, symbol, reference_point, rho=1e-6, delta=1e-6):
        return _weighted_asf_diff(problem, symbol, reference_point, weights, rho, delta)
    return _fn


#def _build_guess_reservation(reference_point, nadir, gap_fraction=0.20):
#    """Reservation = aspiration + gap_fraction × (nadir − aspiration)."""
#    from base_data1 import OBJECTIVE_SYMBOLS
#    return {
#        obj: float(reference_point[obj])
#             + gap_fraction * (float(nadir[obj]) - float(reference_point[obj]))
#        for obj in OBJECTIVE_SYMBOLS
#    }


SCALARIZER_CONFIGS = [

    # ── A: AASF-diff — balanced, broad spread ─────────────────────────────
    {
        "name":   "aasf_diff_rho1e3",        # was rho1e6 → changed to 1e-3
        "fn":     add_asf_diff,
        "kwargs": {"rho": 1e-3, "delta": 1e-6},
    },
    {
        "name":   "aasf_diff_rho01",
        "fn":     add_asf_diff,
        "kwargs": {"rho": 0.1, "delta": 1e-6},
    },

    # ── B: Generic ASF — extreme preference per relevant objective ─────────
    {
        "name":   "generic_asf_cost",
        "fn":     add_asf_generic_diff,
        "kwargs": {
            "weights": {"obj1": 3.0, "obj2": 1.0, "obj3": 1.0, "obj4": 1.0},
            "rho": 1e-3,
        },
    },
    {
        "name":   "generic_asf_emissions",
        "fn":     add_asf_generic_diff,
        "kwargs": {
            "weights": {"obj1": 1.0, "obj2": 1.0, "obj3": 3.0, "obj4": 1.0},
            "rho": 1e-3,
        },
    },
    {
        "name":   "generic_asf_unmet",
        "fn":     add_asf_generic_diff,
        "kwargs": {
            "weights": {"obj1": 1.0, "obj2": 1.0, "obj3": 1.0, "obj4": 3.0},
            "rho": 1e-3,
        },
    },

    # ── C: GUESS-diff — aspiration + reservation for DM meetings ──────────
    {
        "name":   "guess_diff_tight",
        "fn":     add_guess_sf_diff,
        "kwargs": {"rho": 1e-3, "delta": 1e-6},
    },
]
    # ── Plug-in stubs — uncomment if your DESDEO version has these: ─────────
    # {
    #     "name":   "guess",
    #     "fn":     add_guess,           # from desdeo.tools import add_guess
    #     "kwargs": {},
    # },
    # {
    #     "name":   "generic",
    #     "fn":     add_generic_scalarization,  # from desdeo.tools import ...
    #     "kwargs": {},
    # },



# ─────────────────────────────────────────────────────────────────────────────
# 3. MAIN SOLVE LOOP
# ─────────────────────────────────────────────────────────────────────────────

def _safe_symbol(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(text))


def _solve_one(
    base_problem: Problem,
    scenario: dict,
    ideal: dict,
    nadir: dict,
    reference_point: dict,
    rp_id: int,
    scalarizer_cfg: dict,
    scalar_id: int,
) -> Optional[dict]:
    """
    Build the scenario-specific problem, attach ideal/nadir, scalarise,
    and solve.  Returns None on failure.
    """
    symbol = f"tgt_rp{rp_id}_sc{scalar_id}"

    # Build deterministic problem for this scenario
    problem_sc = build_problem_from_scenario(
        base_problem=base_problem,
        scenario=scenario,
    )
    problem_sc = problem_sc.update_ideal_and_nadir(ideal, nadir)

    # Scalarise
    fn     = scalarizer_cfg["fn"]
    kwargs = scalarizer_cfg.get("kwargs", {}).copy()
    try:
        rp_clean = {obj: float(reference_point[obj]) for obj in OBJECTIVE_SYMBOLS}

        scalarized, target = fn(
        problem=problem_sc,
        symbol=symbol,
        reference_point=rp_clean,
        **kwargs,)
 
    except Exception as e:
        warnings.warn(f"Scalariser '{scalarizer_cfg['name']}' failed to build: {e}")
        return None

    # Solve
    try:
        solver = PyomoGurobiSolver(scalarized)
        result = solver.solve(target)
    except Exception as e:
        warnings.warn(f"Solver failed for rp={rp_id}, scalar={scalarizer_cfg['name']}: {e}")
        return None

    return {
        "scenario_name":      scenario["name"],
        "ref_id":             rp_id,
        "scalarizer":         scalarizer_cfg["name"],
        "reference_point":    {obj: float(reference_point[obj]) for obj in OBJECTIVE_SYMBOLS},
        "result": {
            "result":                  result,
            "problem_sc":              problem_sc,
            "ideal":                   ideal,
            "nadir":                   nadir,
            "reference_point_used":    {obj: float(reference_point[obj]) for obj in OBJECTIVE_SYMBOLS},
        },
    }


def generate_solution_pool(
    base_problem: Problem,
    scenarios: List[dict],
    prepared_scenarios: Dict[str, dict],
    reference_points: Optional[List[Dict[str, float]]] = None,
    scalarizer_configs: Optional[List[dict]] = None,
    n_reference_points: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> List[dict]:
    """
    Generate a diverse pool of solutions across all (scenario, reference point,
    scalariser) combinations.

    Parameters
    ----------
    base_problem         : the DESDEO Problem object loaded from JSON
    scenarios            : list of scenario dicts (same as in notebook)
    prepared_scenarios   : dict from compute_ideal_nadir_table()
    reference_points     : pre-built list of RPs; if None, auto-generated
    scalarizer_configs   : list of scalariser configs; defaults to SCALARIZER_CONFIGS
    n_reference_points   : how many RPs to generate per scenario if not supplied
    seed                 : random seed
    verbose              : print progress

    Returns
    -------
    all_results : list of result dicts, compatible with the rest of the notebook
    """
    if scalarizer_configs is None:
        scalarizer_configs = SCALARIZER_CONFIGS

    all_results = []
    total_scenarios = len(scenarios)

    for sc_idx, scenario in enumerate(scenarios):
        sc_name = scenario["name"]
        sc_data = prepared_scenarios[sc_name]
        ideal   = sc_data["ideal"]
        nadir   = sc_data["nadir"]

        # Generate reference points if not provided (per-scenario ideal/nadir)
        if reference_points is None:
            rps = generate_reference_points(
                ideal=ideal,
                nadir=nadir,
                n_total=n_reference_points,
                seed=seed,
            )
        else:
            rps = reference_points

        n_rps    = len(rps)
        n_scalar = len(scalarizer_configs)
        total_solves = n_rps * n_scalar
        completed = 0

        if verbose:
            print(f"\n[{sc_idx+1}/{total_scenarios}] Scenario: {sc_name}")
            print(f"  {n_rps} reference points × {n_scalar} scalarisers = {total_solves} solves")

        for rp_id, rp in enumerate(rps, start=1):
            for sc_id, scalar_cfg in enumerate(scalarizer_configs, start=1):
                entry = _solve_one(
                    base_problem     = base_problem,
                    scenario         = scenario,
                    ideal            = ideal,
                    nadir            = nadir,
                    reference_point  = rp,
                    rp_id            = rp_id,
                    scalarizer_cfg   = scalar_cfg,
                    scalar_id        = sc_id,
                )
                completed += 1
                if entry is not None:
                    all_results.append(entry)

                if verbose and completed % 50 == 0:
                    print(f"    {completed}/{total_solves} done, {len(all_results)} successful so far")

        if verbose:
            print(f"  ✓ Scenario {sc_name}: {completed} attempted, "
                  f"{len([r for r in all_results if r['scenario_name'] == sc_name])} succeeded")

    print(f"\nTotal solutions generated: {len(all_results)}")
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# 4. DEDUPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def _get_strategic_vector(result_entry: dict) -> Optional[np.ndarray]:
    """Extract the 6 strategic variable values as a numpy vector."""
    result_obj = result_entry.get("result", {}).get("result")
    if result_obj is None:
        return None

    vals = []
    for sym in STRATEGIC_VAR_SYMBOLS:
        # Try optimal_variables or variables attribute
        for attr in ("optimal_variables", "variables", "decision_variables"):
            vd = getattr(result_obj, attr, None)
            if isinstance(vd, dict) and sym in vd:
                v = vd[sym]
                if isinstance(v, list):
                    v = v[0] if len(v) == 1 else float(np.mean(v))
                vals.append(float(v))
                break
        else:
            return None  # symbol not found

    return np.array(vals, dtype=float)


def deduplicate_solutions(
    all_results: List[dict],
    atol: float = 1.0,        # MW — two capacities closer than this are "same"
    per_scenario: bool = True, # deduplicate within each scenario separately
) -> Tuple[List[dict], pd.DataFrame]:
    """
    Remove solutions whose strategic variable vectors are near-identical.

    Returns
    -------
    unique_results : deduplicated list (keeps first occurrence of each cluster)
    dedup_report   : DataFrame logging what was kept / dropped
    """
    rows = []
    unique_results = []

    if per_scenario:
        scenarios = list(dict.fromkeys(r["scenario_name"] for r in all_results))
        for sc in scenarios:
            sc_entries = [r for r in all_results if r["scenario_name"] == sc]
            kept, dropped = _dedup_entries(sc_entries, atol)
            unique_results.extend(kept)
            for k in kept:
                rows.append({"scenario": sc, "status": "kept",
                             "scalarizer": k["scalarizer"], "ref_id": k["ref_id"]})
            for d in dropped:
                rows.append({"scenario": sc, "status": "dropped",
                             "scalarizer": d["scalarizer"], "ref_id": d["ref_id"]})
    else:
        kept, dropped = _dedup_entries(all_results, atol)
        unique_results = kept

    report = pd.DataFrame(rows)
    n_in  = len(all_results)
    n_out = len(unique_results)
    print(f"Deduplication: {n_in} → {n_out} unique solutions "
          f"(removed {n_in - n_out} duplicates, atol={atol} MW)")
    return unique_results, report


def _dedup_entries(entries: List[dict], atol: float) -> Tuple[List[dict], List[dict]]:
    """Greedy deduplication within a list of entries."""
    kept_vecs: List[np.ndarray] = []
    kept: List[dict] = []
    dropped: List[dict] = []

    for entry in entries:
        vec = _get_strategic_vector(entry)
        if vec is None:
            dropped.append(entry)
            continue

        is_dup = any(np.max(np.abs(vec - kv)) < atol for kv in kept_vecs)
        if is_dup:
            dropped.append(entry)
        else:
            kept_vecs.append(vec)
            kept.append(entry)

    return kept, dropped


# ─────────────────────────────────────────────────────────────────────────────
# 5. OBJECTIVE MATRIX — needed for robustness metrics
# ─────────────────────────────────────────────────────────────────────────────

def _get_objectives(entry: dict) -> Optional[Dict[str, float]]:
    result_obj = entry.get("result", {}).get("result")
    if result_obj is None:
        return None
    objs = getattr(result_obj, "optimal_objectives", {})
    return {obj: float(objs[obj]) for obj in OBJECTIVE_SYMBOLS if obj in objs}


def build_objective_matrix(
    all_results: List[dict],
    transfer_rows: Optional[List[dict]] = None,
) -> pd.DataFrame:
    """
    Build a DataFrame with one row per solution and columns:
        solution_id, scenario_name, ref_id, scalarizer, obj1, obj2, obj3, obj4,
        S_new_TES, Q_new_EB1, ...

    If transfer_rows (from the pairwise matrix) are supplied, those objective
    values are used instead (evaluation under target scenario).
    """
    rows = []
    for sol_id, entry in enumerate(all_results):
        objs = _get_objectives(entry)
        vec  = _get_strategic_vector(entry)
        if objs is None or vec is None:
            continue
        row = {
            "solution_id":   sol_id,
            "scenario_name": entry["scenario_name"],
            "ref_id":        entry["ref_id"],
            "scalarizer":    entry.get("scalarizer", "unknown"),
        }
        row.update(objs)
        for sym, v in zip(STRATEGIC_VAR_SYMBOLS, vec):
            row[sym] = v
        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 6. ROBUSTNESS METRICS
# ─────────────────────────────────────────────────────────────────────────────
#
# For a pairwise transfer matrix (each design evaluated under every scenario),
# the robustness metrics are computed across the "target scenario" dimension.
#
# Input expected: transfer_df — DataFrame produced by the pairwise-matrix block
# with columns [source_design_scenario, reference_id, scalarizer,
#               target_operation_scenario, obj1, obj2, obj3, obj4]
#
# The metrics follow Shavazipour et al. (the paper you attached):
#   A. Mean/SD  — Eq.(1) in the paper
#   B. Maximum Regret — Eq.(2)
#   C. Domain Criterion — Eq.(3)
# ─────────────────────────────────────────────────────────────────────────────

def compute_robustness_metrics(
    transfer_df: pd.DataFrame,
    objectives_to_minimize: Optional[List[str]] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Compute all three robustness metrics for every design in transfer_df.

    Parameters
    ----------
    transfer_df              : the pairwise long-format DataFrame from Block 5
    objectives_to_minimize   : list of objective symbols that are minimised;
                               defaults to all four (cost, investment, emissions, unmet)
    thresholds               : for the Domain Criterion — {obj_symbol: threshold_value}
                               E.g. {"obj1": 500_000, "obj3": 1000}
                               Values are upper bounds for minimisation objectives.

    Returns
    -------
    dict with keys "mean_sd", "max_regret", "domain_criterion"
    each mapping to a DataFrame indexed by (source_design_scenario, reference_id,
    scalarizer) with one column per objective.
    """
    if objectives_to_minimize is None:
        objectives_to_minimize = list(OBJECTIVE_SYMBOLS)   # all minimised here

    # ── Group key: each unique design (source scenario + ref_id + scalarizer) ─
    group_keys = ["source_design_scenario", "reference_id"]
    if "scalarizer" in transfer_df.columns:
        group_keys.append("scalarizer")

    # Pivot: index = design, columns = (target_scenario, objective)
    # We work objective-by-objective.
    results: Dict[str, Dict[str, pd.DataFrame]] = {
        "mean_sd":        {},
        "max_regret":     {},
        "domain_criterion": {},
    }

    for obj in OBJECTIVE_SYMBOLS:
        if obj not in transfer_df.columns:
            continue

        # Pivot table: rows = designs, columns = target scenarios
        pivot = transfer_df.pivot_table(
            index=group_keys,
            columns="target_operation_scenario",
            values=obj,
            aggfunc="first",
        )

        vals = pivot.values.astype(float)      # (n_designs, n_scenarios)

        # ── A. Mean/SD (Eq. 1 in Shavazipour et al.) ──────────────────────────
        # For minimisation: M_ij = mu(f + 1) × sigma(f + 1)
        # A smaller product → better (lower mean, lower variance)
        mu    = np.nanmean(vals, axis=1)
        sigma = np.nanstd(vals, axis=1)
        mean_sd = (mu + 1) * (sigma + 1)        # lower is better for minimisation
        results["mean_sd"][obj] = pd.Series(mean_sd, index=pivot.index, name=obj)

        # ── B. Maximum Regret (Eq. 2) ─────────────────────────────────────────
        # Zero-regret = best achieved per scenario (column minimum for minimisation)
        z_star = np.nanmin(vals, axis=0)         # (n_scenarios,)
        regret = vals - z_star[np.newaxis, :]    # |f_ijp - z*_ip|, already ≥ 0
        max_regret = np.nanmax(regret, axis=1)
        results["max_regret"][obj] = pd.Series(max_regret, index=pivot.index, name=obj)

        # ── C. Domain Criterion (Eq. 3) ───────────────────────────────────────
        if thresholds and obj in thresholds:
            threshold = float(thresholds[obj])
            # For minimisation: satisfied if f ≤ threshold
            satisfied = (vals <= threshold).astype(float)
            domain = np.nanmean(satisfied, axis=1)   # fraction of scenarios satisfied
        else:
            domain = np.full(len(pivot), np.nan)
        results["domain_criterion"][obj] = pd.Series(domain, index=pivot.index, name=obj)

    # Assemble into DataFrames
    mean_sd_df    = pd.DataFrame(results["mean_sd"]).reset_index()
    max_regret_df = pd.DataFrame(results["max_regret"]).reset_index()
    domain_df     = pd.DataFrame(results["domain_criterion"]).reset_index()

    # Add a composite column: max regret summed across objectives (scalar ranking)
    for df in (max_regret_df,):
        obj_cols = [c for c in df.columns if c in OBJECTIVE_SYMBOLS]
        df["total_max_regret"] = df[obj_cols].sum(axis=1)

    print("Robustness metrics computed.")
    print(f"  Designs evaluated: {len(mean_sd_df)}")
    print(f"  Objectives covered: {[obj for obj in OBJECTIVE_SYMBOLS if obj in mean_sd_df.columns]}")
    if thresholds:
        print(f"  Domain criterion thresholds: {thresholds}")
    else:
        print("  Domain criterion: no thresholds supplied — column will be NaN. "
              "Supply thresholds={'obj1': ..., 'obj2': ..., ...} to activate.")

    return {
        "mean_sd":           mean_sd_df,
        "max_regret":        max_regret_df,
        "domain_criterion":  domain_df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. A POSTERIORI DM MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def find_nearest_solutions(
    solution_pool: List[dict],
    dm_reference_point: Dict[str, float],
    ideal: Dict[str, float],
    nadir: Dict[str, float],
    top_k: int = 5,
    scenario_filter: Optional[str] = None,
) -> pd.DataFrame:
    """
    Given a reference point from the decision-maker (their aspiration levels),
    rank all pre-computed solutions by their ASF distance in normalised
    objective space.  NO re-solve is performed.

    This implements the a posteriori preference articulation step:
    the DM navigates the pre-generated Pareto front approximation by
    adjusting q and seeing which design ranks nearest.

    ASF distance used:
        d(f_j, q) = max_i { (f_i^j - q_i) / (nadir_i - ideal_i) }
                    + ρ · Σ_i { (f_i^j - q_i) / (nadir_i - ideal_i) }
    where ρ = 1e-6.

    Parameters
    ----------
    solution_pool       : list from generate_solution_pool (or after dedup)
    dm_reference_point  : {obj_symbol: float} — DM's aspiration levels
    ideal, nadir        : objective bounds (use the common ones across scenarios)
    top_k               : how many top solutions to return
    scenario_filter     : if given, only consider solutions from this scenario name

    Returns
    -------
    DataFrame with top_k rows sorted by ASF distance (closest first)
    """
    rho = 1e-3
    rows = []

    for entry in solution_pool:
        if scenario_filter and entry["scenario_name"] != scenario_filter:
            continue

        objs = _get_objectives(entry)
        if objs is None:
            continue

        # Normalised gaps: (f_i - q_i) / (nadir_i - ideal_i)
        gaps = []
        for obj in OBJECTIVE_SYMBOLS:
            f_i   = objs.get(obj, np.nan)
            q_i   = float(dm_reference_point.get(obj, float(ideal[obj])))
            lo    = float(ideal[obj])
            hi    = float(nadir[obj])
            denom = hi - lo if abs(hi - lo) > 1e-12 else 1.0
            gaps.append((f_i - q_i) / denom)

        gaps_arr = np.array(gaps, dtype=float)
        asf_dist = float(np.nanmax(gaps_arr)) + rho * float(np.nansum(gaps_arr))

        vec = _get_strategic_vector(entry)
        row = {
            "asf_distance":  asf_dist,
            "scenario_name": entry["scenario_name"],
            "ref_id":        entry["ref_id"],
            "scalarizer":    entry.get("scalarizer", ""),
        }
        row.update(objs)
        if vec is not None:
            for sym, v in zip(STRATEGIC_VAR_SYMBOLS, vec):
                row[sym] = v
        rows.append(row)

    if not rows:
        print("No solutions matched the filter.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("asf_distance").reset_index(drop=True)
    return df.head(top_k)


# ─────────────────────────────────────────────────────────────────────────────
# 8. CONVENIENCE: save robustness metrics to Excel
# ─────────────────────────────────────────────────────────────────────────────

def save_robustness_to_excel(
    robustness: Dict[str, pd.DataFrame],
    path: str,
) -> None:
    """Write the three robustness DataFrames to one Excel workbook."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in robustness.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    print(f"Robustness metrics saved → {path}")
