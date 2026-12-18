"""Vectorized (tensor) formulation of the district heating problem.

This module rebuilds the exact same optimization problem defined in the
"Parameters / Objectives / Constraints" cell of
``deep_uncertain_DH_january_with_profit_elec_heat.ipynb``, but expresses
every per-timestep constraint as a *single* vector constraint acting on
whole ``TensorVariable``/``TensorConstant`` symbols, instead of unrolling
each constraint family into ``n_steps`` separate scalar ``Constraint``
objects inside a Python ``for t in range(1, n_steps + 1)`` loop.

Why this matters
-----------------
The original notebook cell builds roughly ``26 * n_steps + 1`` scalar
``Constraint`` objects (for January, ``n_steps = 744`` -> ~19,345
constraints). Every one of those constraints has to be parsed, translated
and added to the solver's model individually, which is what makes model
building (and, for MILP backends like Gurobi, model *setup* time) so slow.

Here the same constraint families are written once each, as a MathJSON-like
functional expression operating on the whole ``[n_steps]``-shaped tensor
symbols (e.g. ``["Subtract", "q_t_HP_out", ["Add", "q_t_HP_DH", "q_t_HP_TES"]]``
instead of writing ``q_t_HP_out[t] - q_t_HP_DH[t] - q_t_HP_TES[t]`` for every
``t``). This collapses the constraint count down to ~27 total, regardless of
the length of the time horizon, which is dramatically faster to build and
solve while representing the exact same feasible region (the underlying
solver backends -- see ``desdeo.problem.json_parser`` -- evaluate these
tensor operations elementwise, so the resulting linear system is identical
to the unrolled version).

The only constraint families that need special handling are the ones that
couple adjacent timesteps (the TES state-of-charge dynamics, which relate
``S_t_TES[t]`` to ``S_t_TES[t-1]``): these are split into one constraint for
``t = 1`` (which refers to the initial storage constant ``S_init_TES``) and
one vector constraint for ``t = 2..n_steps`` (using ``Extract``/``Tuple`` to
grab the shifted sub-vectors), following the same pattern used for battery
state-of-charge dynamics in
``desdeo/problem/testproblems/summer_cabin_electricity.py``.

All variable/constant/objective/constraint *symbols* are identical to the
original notebook cell, so this is a drop-in replacement: any code that
consumes the resulting ``Problem`` (solvers, ``replace_by_symbol``-based
scenario builders in ``helper_functions1.py``, ``problem.save_to_json``,
etc.) works unchanged.
"""

from desdeo.problem import (
    Constant,
    Constraint,
    ConstraintTypeEnum,
    Objective,
    Problem,
    TensorConstant,
    TensorVariable,
    VariableTypeEnum,
)
from desdeo.problem.scenario import Scenario, ScenarioModel

from base_data1 import (
    getC,
    BASE,
    BASELINE_PARAMS,
    Q_UNMET_UB_FRAC,
    SHARED_VAR_SYMBOLS,
    F_bio_profile as _F_bio_profile,
    c_t_bio as _c_t_bio,
    co2_price_profile as _co2_price_profile,
    D_profile as _D_profile,
    EF_el_profile as _EF_el_profile,
    el_buy_profile as _el_buy_profile,
    el_sell_profile as _el_sell_profile,
    p_DC_profile as _p_DC_profile,
    T_sup_profile as _T_sup_profile,
    T_ret_profile as _T_ret_profile,
    T_source_in_profile as _T_source_in_profile,
    T_source_out_profile as _T_source_out_profile,
    T_high_profile as _T_high_profile,
    T_low_profile as _T_low_profile,
    gamma_profile as _gamma_profile,
    cop_profile as _cop_profile,
)
from variable_specs1 import variables as _default_variables


def build_dh_problem(  # noqa: PLR0913, PLR0915
    variables=None,
    *,
    n_steps: int | None = None,
    maximize_profit: bool = False,
    F_bio_profile=_F_bio_profile,
    c_t_bio=_c_t_bio,
    co2_price_profile=_co2_price_profile,
    D_profile=_D_profile,
    EF_el_profile=_EF_el_profile,
    el_buy_profile=_el_buy_profile,
    el_sell_profile=_el_sell_profile,
    p_DC_profile=_p_DC_profile,
    T_sup_profile=_T_sup_profile,
    T_ret_profile=_T_ret_profile,
    T_source_in_profile=_T_source_in_profile,
    T_source_out_profile=_T_source_out_profile,
    T_high_profile=_T_high_profile,
    T_low_profile=_T_low_profile,
    gamma_profile=_gamma_profile,
    cop_profile=_cop_profile,
) -> Problem:
    """Build the district heating ``Problem`` using vectorized constraints.

    All arguments default to the module-level profiles/constants loaded by
    ``base_data1`` (i.e. the January dataset), matching what the original
    notebook cell used. Pass overrides (e.g. scenario-perturbed profiles) to
    build a variant problem directly, without needing a separate
    "unrolled" base problem to patch afterwards.

    Args:
        variables: the list of decision variables (``Variable``/
            ``TensorVariable``). Defaults to ``variable_specs1.variables``.
            Must be sized for ``n_steps``.
        n_steps: number of timesteps. Defaults to ``len(D_profile)``.
        maximize_profit: emit ``obj1`` as net operational *profit* (maximized) instead of net
            operational *cost* (minimized). The two are the same expression negated, so this
            does not change the feasible set, the optimal solutions or the Pareto set -- only
            the sign of the reported ``obj1`` value and its optimization direction. Defaults to
            ``False`` so every existing caller keeps the cost convention.
        F_bio_profile: available biomass fuel per timestep.
        c_t_bio: biomass fuel price per timestep.
        co2_price_profile: CO2 price per timestep (EUR/tCO2).
        D_profile: district heat demand per timestep.
        EF_el_profile: emission factor of electricity per timestep.
        el_buy_profile: electricity buy price per timestep.
        el_sell_profile: electricity sell price per timestep.
        p_DC_profile: data center electricity consumption per timestep.
        T_sup_profile: DH supply temperature per timestep.
        T_ret_profile: DH return temperature per timestep.
        T_source_in_profile: DC source-in temperature per timestep.
        T_source_out_profile: DC source-out temperature per timestep.
        T_high_profile: log-mean DH-side temperature per timestep.
        T_low_profile: log-mean source-side temperature per timestep.
        gamma_profile: EB2 boost ratio per timestep.
        cop_profile: heat pump COP per timestep.

    Returns:
        A ``desdeo.problem.Problem`` instance equivalent to the one built by
        the unrolled per-timestep loop, but with vectorized constraints.
    """
    if variables is None:
        variables = _default_variables
    if n_steps is None:
        n_steps = len(D_profile)

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    # -- time-invariant scalars --
    eta_EB1 = Constant(name="Efficiency for electric boiler 1", symbol="eta_EB1", value=getC("eta_EB1"))
    eta_BB = Constant(name="Thermal efficiency of biomass boiler", symbol="eta_BB", value=getC("eta_BB"))
    eta_CHP_th = Constant(name="Thermal efficiency of CHP", symbol="eta_CHP_th", value=getC("eta_CHP_th"))
    eta_CHP_el = Constant(name="Electrical efficiency of CHP", symbol="eta_CHP_el", value=getC("eta_CHP_el"))
    S_min_TES = Constant(name="Min TES storage capacity", symbol="S_min_TES", value=getC("S_min_TES"))
    eta_TES_store = Constant(name="Thermal efficiency of TES", symbol="eta_TES_store", value=getC("eta_TES_store"))
    eta_EB2 = Constant(name="Efficiency for electric boiler 2", symbol="eta_EB2", value=getC("eta_EB2"))
    EF_bio = Constant(name="Emission factor of fuel combustion", symbol="EF_bio", value=getC("EF_bio"))
    S_init_TES = Constant(name="Initial TES storage", symbol="S_init_TES", value=getC("S_init_TES"))
    eta_HP = Constant(name="Efficiency for heat pump", symbol="eta_HP", value=getC("eta_HP"))
    eta_DC = Constant(name="Efficiency for data center", symbol="eta_DC", value=getC("eta_DC"))
    dt = Constant(name="delta t", symbol="dt", value=getC("dt"))
    c_cap_TES = Constant(name="Unit investment cost of TES capacity", symbol="c_cap_TES", value=getC("c_cap_TES"))
    c_cap_EB1 = Constant(name="Unit investment cost of EB1 capacity", symbol="c_cap_EB1", value=getC("c_cap_EB1"))
    c_cap_BB = Constant(name="Unit investment cost of BB capacity", symbol="c_cap_BB", value=getC("c_cap_BB"))
    c_cap_CHP = Constant(name="Unit investment cost of CHP capacity", symbol="c_cap_CHP", value=getC("c_cap_CHP"))
    c_cap_EB2 = Constant(name="Unit investment cost of EB2 capacity", symbol="c_cap_EB2", value=getC("c_cap_EB2"))
    c_cap_HP = Constant(name="Unit investment cost of HP capacity", symbol="c_cap_HP", value=getC("c_cap_HP"))
    Q_exist_HP = Constant(name="Existing capacity of HP", symbol="Q_exist_HP", value=getC("Q_exist_HP"))
    Q_exist_EB1 = Constant(name="Existing capacity of EB1", symbol="Q_exist_EB1", value=getC("Q_exist_EB1"))
    Q_exist_EB2 = Constant(name="Existing capacity of EB2", symbol="Q_exist_EB2", value=getC("Q_exist_EB2"))
    Q_exist_BB = Constant(name="Existing capacity of BB", symbol="Q_exist_BB", value=getC("Q_exist_BB"))
    Q_exist_CHP = Constant(name="Existing capacity of CHP", symbol="Q_exist_CHP", value=getC("Q_exist_CHP"))
    S_exist_TES = Constant(name="Existing capacity of TES", symbol="S_exist_TES", value=getC("S_exist_TES"))
    c_heat_sell = Constant(name="selling price for heat in January", symbol="c_heat_sell", value=getC("c_heat_sell"))
    c_om_HP = Constant(name="Variable O&M cost of HP", symbol="c_om_HP", value=getC("c_om_HP"))
    c_om_EB1 = Constant(name="Variable O&M cost of EB1", symbol="c_om_EB1", value=getC("c_om_EB1"))
    c_om_EB2 = Constant(name="Variable O&M cost of EB2", symbol="c_om_EB2", value=getC("c_om_EB2"))
    c_om_BB = Constant(name="Variable O&M cost of BB", symbol="c_om_BB", value=getC("c_om_BB"))
    c_om_CHP = Constant(name="Variable O&M cost of CHP", symbol="c_om_CHP", value=getC("c_om_CHP"))

    # -- time-varying (tensor) constants --
    F_t_bio = TensorConstant(name="available biomass fuel", symbol="F_t_bio", shape=[n_steps], values=F_bio_profile)
    c_t_bio_c = TensorConstant(name="Biomass fuel price", symbol="c_t_bio", shape=[n_steps], values=c_t_bio)
    D_t_DH = TensorConstant(name="District heat demand at time t", symbol="D_t_DH", shape=[n_steps], values=D_profile)
    EF_t_el = TensorConstant(
        name="Emission factor of electricity", symbol="EF_t_el", shape=[n_steps], values=EF_el_profile
    )
    c_t_el_buy = TensorConstant(name="Electricity buy", symbol="c_t_el_buy", shape=[n_steps], values=el_buy_profile)
    c_t_el_sell = TensorConstant(
        name="Electricity sell", symbol="c_t_el_sell", shape=[n_steps], values=el_sell_profile
    )
    alpha_t_DC = TensorConstant(
        name="Data center waste-heat recovery multiplier",
        symbol="alpha_t_DC",
        shape=[n_steps],
        values=[1.0] * n_steps,
    )
    T_t_sup = TensorConstant(name="DH supply temperature", symbol="T_t_sup", shape=[n_steps], values=T_sup_profile)
    T_t_ret = TensorConstant(name="DH return temperature", symbol="T_t_ret", shape=[n_steps], values=T_ret_profile)
    T_t_source_in = TensorConstant(
        name="DC source in temperature", symbol="T_t_source_in", shape=[n_steps], values=T_source_in_profile
    )
    T_t_source_out = TensorConstant(
        name="DC source out temperature", symbol="T_t_source_out", shape=[n_steps], values=T_source_out_profile
    )
    gamma_t = TensorConstant(name="boost temperature rate", symbol="gamma_t", shape=[n_steps], values=gamma_profile)
    COP_t_HP = TensorConstant(name="COP for Heat pump", symbol="COP_t_HP", shape=[n_steps], values=cop_profile)
    T_high_C = TensorConstant(
        name="T_high_placeholder", symbol="T_high_C", shape=[n_steps], values=T_high_profile
    )
    T_low_C = TensorConstant(name="T_low_placeholder", symbol="T_low_C", shape=[n_steps], values=T_low_profile)
    p_t_DC = TensorConstant(
        name="Electricity consumption of DC", symbol="p_t_DC", shape=[n_steps], values=p_DC_profile
    )
    alpha_t_EB1 = TensorConstant(
        name="Availability multiplier for EB1", symbol="alpha_t_EB1", shape=[n_steps], values=[1.0] * n_steps
    )
    alpha_t_EB2 = TensorConstant(
        name="Availability multiplier for EB2", symbol="alpha_t_EB2", shape=[n_steps], values=[1.0] * n_steps
    )

    # euro/tCO2 * tCO2/MWh = euro/MWh
    el_co2_cost_profile = [
        co2_price_t * EF_el_t for co2_price_t, EF_el_t in zip(co2_price_profile, EF_el_profile)
    ]
    c_t_el_CO2 = TensorConstant(
        name="CO2 cost of imported electricity", symbol="c_t_el_CO2", shape=[n_steps], values=el_co2_cost_profile
    )

    constants = [
        eta_EB1,
        eta_BB,
        eta_CHP_th,
        eta_CHP_el,
        S_min_TES,
        eta_TES_store,
        eta_EB2,
        F_t_bio,
        c_t_bio_c,
        D_t_DH,
        EF_t_el,
        EF_bio,
        c_t_el_buy,
        c_t_el_sell,
        S_init_TES,
        eta_HP,
        eta_DC,
        alpha_t_DC,
        T_t_sup,
        T_t_ret,
        T_t_source_in,
        T_t_source_out,
        gamma_t,
        COP_t_HP,
        T_high_C,
        T_low_C,
        dt,
        p_t_DC,
        c_cap_TES,
        c_cap_EB1,
        c_cap_BB,
        c_cap_CHP,
        c_cap_EB2,
        c_cap_HP,
        alpha_t_EB1,
        alpha_t_EB2,
        Q_exist_HP,
        Q_exist_EB1,
        Q_exist_EB2,
        Q_exist_BB,
        Q_exist_CHP,
        S_exist_TES,
        c_t_el_CO2,
        c_heat_sell,
        c_om_HP,
        c_om_EB1,
        c_om_EB2,
        c_om_BB,
        c_om_CHP,
    ]

    # ------------------------------------------------------------------
    # Objectives
    # ------------------------------------------------------------------
    # These were already vectorized in the original notebook cell (single
    # infix expressions using "@" for MatMul and "Sum(...)"), so they are
    # carried over unchanged.
    # obj1 is the net operating margin. The cost form (the default) and the profit form below are
    # the same expression with opposite signs -- profit = -cost, term for term -- so they have the
    # same feasible set, the same optimal solutions and the same Pareto set. Only the sign of the
    # reported number, and the direction it is optimized in, differ.
    obj1_cost_func = (
        "(c_t_el_buy @ p_t_buy) + (c_t_bio @ F_t_BB) + (c_t_bio @ F_t_CHP) + (c_t_el_CO2 @ p_t_buy) "
        "- (c_t_el_sell @ p_t_sell) - c_heat_sell * Sum(D_t_DH) + c_heat_sell * Sum(q_t_unmet) "
        "+ c_heat_sell * Sum(q_t_unmet_boost) "
        "+ c_om_HP * Sum(q_t_HP_out) + c_om_EB1 * Sum(q_t_EB1_out) + c_om_EB2 * Sum(q_t_EB2_boost) "
        "+ c_om_BB * Sum(F_t_BB) + c_om_CHP * Sum(p_t_CHP)"
    )
    obj1_profit_func = (
        "(c_t_el_sell @ p_t_sell) + c_heat_sell * Sum(D_t_DH) - c_heat_sell * Sum(q_t_unmet) "
        "- c_heat_sell * Sum(q_t_unmet_boost) "
        "- (c_t_el_buy @ p_t_buy) - (c_t_el_CO2 @ p_t_buy) "
        "- (c_t_bio @ F_t_BB) - (c_t_bio @ F_t_CHP) "
        "- c_om_HP * Sum(q_t_HP_out) - c_om_EB1 * Sum(q_t_EB1_out) - c_om_EB2 * Sum(q_t_EB2_boost) "
        "- c_om_BB * Sum(F_t_BB) - c_om_CHP * Sum(p_t_CHP)"
    )
    objective_1 = Objective(
        name="Max total net operational profit" if maximize_profit else "Min total net operational cost",
        symbol="obj1",
        func=obj1_profit_func if maximize_profit else obj1_cost_func,
        maximize=maximize_profit,
        is_linear=True,
    )
    objective_2 = Objective(
        name="Min monthly annualized investment + fixed O&M cost",
        symbol="obj2",
        func=" ((c_cap_TES * S_new_TES) + (c_cap_EB1 * Q_new_EB1) + (c_cap_BB * Q_new_BB)"
        "+ (c_cap_CHP * Q_new_CHP) + (c_cap_EB2 * Q_new_EB2) + (c_cap_HP * Q_new_HP))",
        maximize=False,
        is_linear=True,
    )
    # electricity sold by CHP is not attributed emissions here; biomass is treated as
    # carbon-neutral, so its emission factor is zero.
    objective_3 = Objective(
        name="Min CO2 emission", symbol="obj3", func="(EF_t_el @ p_t_buy)", maximize=False, is_linear=True
    )
    # resilience reserve
    objective_4 = Objective(
        name="Min unmet district heating demand",
        symbol="obj4",
        func=" Sum(q_t_unmet) + Sum(q_t_unmet_boost)",
        maximize=False,
        is_linear=True,
    )

    # ------------------------------------------------------------------
    # Constraints -- vectorized: one Constraint per constraint *family*,
    # acting on the full [n_steps] tensors at once, instead of one
    # Constraint per family per timestep.
    # ------------------------------------------------------------------
    constraints = [
        # DH heat balance (eq. 4): sum of all heat sources + unmet slack == demand
        Constraint(
            name="DH_1",
            symbol="c_1",
            func=[
                "Subtract",
                [
                    "Add",
                    "q_t_HP_DH",
                    "q_t_EB1_DH",
                    "q_t_BB_DH",
                    "q_t_CHP_DH",
                    "q_t_TES_dis",
                    "q_t_EB2_boost",
                    "q_t_unmet",
                    "q_t_unmet_boost",
                ],
                "D_t_DH",
            ],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Electricity balance
        Constraint(
            name="Electricity_1",
            symbol="c_2",
            func=[
                "Subtract",
                ["Add", "p_t_buy", "p_t_CHP"],
                ["Add", "p_t_HP", "p_t_EB1", "p_t_EB2", "p_t_sell"],
            ],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # TES charging balance
        Constraint(
            name="TES_1",
            symbol="c_3",
            func=["Subtract", "q_t_TES_ch", ["Add", "q_t_HP_TES", "q_t_EB1_TES", "q_t_BB_TES", "q_t_CHP_TES"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # TES storage dynamics, t = 1 (references the initial storage constant)
        Constraint(
            name="TES_2_t1",
            symbol="c_4_1",
            func=[
                "Add",
                ["At", "S_t_TES", 1],
                ["Negate", ["Multiply", "eta_TES_store", "S_init_TES"]],
                ["Negate", ["Multiply", "dt", ["At", "q_t_TES_ch", 1]]],
                ["Multiply", "dt", ["At", "q_t_TES_dis", 1]],
            ],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # TES min storage capacity.
        # NB: written as (-S_t_TES + S_min_TES) rather than Subtract(S_min_TES, S_t_TES):
        # DESDEO's pyomo backend has a sign-flip bug in Subtract(scalar, vector) -- when only
        # the *second* operand is indexed it silently evaluates as (vector - scalar) instead of
        # (scalar - vector). Add(Negate(vector), scalar) sidesteps it (verified against both the
        # gurobipy and pyomo backends; see summer_cabin_electricity.py's own use of `-initial_soc`
        # as a literal negative term inside an Add for the same reason).
        Constraint(
            name="TES_3",
            symbol="c_5",
            func=["Add", ["Negate", "S_t_TES"], "S_min_TES"],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # TES capacity limit (existing + new)
        Constraint(
            name="TES_4",
            symbol="c_6",
            func=["Subtract", "S_t_TES", ["Add", "S_exist_TES", "S_new_TES"]],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # Heat pump: output split into DH/TES
        Constraint(
            name="HP_1",
            symbol="c_7",
            func=["Subtract", "q_t_HP_out", ["Add", "q_t_HP_DH", "q_t_HP_TES"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Heat pump: capacity limit (existing + new)
        Constraint(
            name="HP_2",
            symbol="c_8",
            func=["Subtract", "q_t_HP_out", ["Add", "Q_exist_HP", "Q_new_HP"]],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # Heat pump: COP relation to data-center waste heat used
        Constraint(
            name="HP_3",
            symbol="c_9",
            func=["Subtract", ["Multiply", ["Subtract", "COP_t_HP", 1], "p_t_HP"], "q_t_DC_used"],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Heat pump: output balance
        Constraint(
            name="HP_4",
            symbol="c_10",
            func=["Subtract", "q_t_HP_out", ["Add", "q_t_DC_used", "p_t_HP"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # EB1: output split into DH/TES
        Constraint(
            name="EB1_1",
            symbol="c_11",
            func=["Subtract", "q_t_EB1_out", ["Add", "q_t_EB1_DH", "q_t_EB1_TES"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # EB1: capacity limit. The availability (outage) multiplier scales only the existing
        # capacity; newly invested capacity Q_new_EB1 stays available during an EB1 outage.
        # Written as (q - alpha*Q_exist) - Q_new <= 0: the gurobipy backend can't add a tensor
        # constant to a *combined* scalar (constant + variable) expression, but it can subtract
        # a bare scalar Variable from an hourly expression.
        Constraint(
            name="EB1_2",
            symbol="c_12",
            func=[
                "Subtract",
                ["Subtract", "q_t_EB1_out", ["Multiply", "alpha_t_EB1", "Q_exist_EB1"]],
                "Q_new_EB1",
            ],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # EB1: output-to-electricity conversion
        Constraint(
            name="EB1_3",
            symbol="c_13",
            func=["Subtract", "q_t_EB1_out", ["Multiply", "eta_EB1", "p_t_EB1"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # EB2: capacity limit; the outage scales only existing capacity, new Q_new_EB2 stays available (see EB1_2).
        Constraint(
            name="EB2_4",
            symbol="c_14",
            func=[
                "Subtract",
                ["Subtract", "q_t_EB2_boost", ["Multiply", "alpha_t_EB2", "Q_exist_EB2"]],
                "Q_new_EB2",
            ],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # EB2: boost ratio -- only boosts the heat that is actually flowing to DH.
        # q_t_unmet_boost is the boost EB2 did not deliver (heat reaches DH below T_sup). It is
        # penalised in obj1 and obj4, so EB2 is mandatory unless the system accepts that penalty.
        Constraint(
            name="EB2_5",
            symbol="c_15",
            func=[
                "Subtract",
                ["Add", "q_t_EB2_boost", "q_t_unmet_boost"],
                ["Multiply", "gamma_t", ["Add", "q_t_HP_DH", "q_t_EB1_DH", "q_t_BB_DH", "q_t_CHP_DH", "q_t_TES_dis"]],
            ],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # EB2: output-to-electricity conversion
        Constraint(
            name="EB2_6",
            symbol="c_16",
            func=["Subtract", "q_t_EB2_boost", ["Multiply", "eta_EB2", "p_t_EB2"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Biomass boiler: output split into DH/TES
        Constraint(
            name="BB_1",
            symbol="c_17",
            func=["Subtract", "q_t_BB_out", ["Add", "q_t_BB_DH", "q_t_BB_TES"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Biomass boiler: capacity limit (existing + new)
        Constraint(
            name="BB_2",
            symbol="c_18",
            func=["Subtract", "q_t_BB_out", ["Add", "Q_exist_BB", "Q_new_BB"]],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # Biomass boiler: output-to-fuel conversion
        Constraint(
            name="BB_3",
            symbol="c_19",
            func=["Subtract", "q_t_BB_out", ["Multiply", "eta_BB", "F_t_BB"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # CHP: output split into DH/TES
        Constraint(
            name="CHP_1",
            symbol="c_20",
            func=["Subtract", "q_t_CHP_out", ["Add", "q_t_CHP_TES", "q_t_CHP_DH"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # CHP: capacity limit (existing + new)
        Constraint(
            name="CHP_2",
            symbol="c_21",
            func=["Subtract", "q_t_CHP_out", ["Add", "Q_exist_CHP", "Q_new_CHP"]],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # CHP: heat output-to-fuel conversion
        Constraint(
            name="CHP_3",
            symbol="c_22",
            func=["Subtract", "q_t_CHP_out", ["Multiply", "eta_CHP_th", "F_t_CHP"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # CHP: electricity output-to-fuel conversion
        Constraint(
            name="CHP_4",
            symbol="c_23",
            func=["Subtract", "p_t_CHP", ["Multiply", "eta_CHP_el", "F_t_CHP"]],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
        # Shared biomass fuel limit between BB and CHP
        Constraint(
            name="CHP_5",
            symbol="c_24",
            func=["Subtract", ["Add", "F_t_BB", "F_t_CHP"], "F_t_bio"],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # Data center waste heat used by HP is capped by what the DC can supply
        Constraint(
            name="HP_5",
            symbol="c_25",
            func=["Subtract", "q_t_DC_used", ["Multiply", "eta_DC", "alpha_t_DC", "p_t_DC"]],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # CHP electricity export cannot exceed CHP electricity generation
        Constraint(
            name="CHP_6",
            symbol="c_26",
            func=["Subtract", "p_t_sell", "p_t_CHP"],
            cons_type=ConstraintTypeEnum.LTE,
            is_linear=True,
        ),
        # TES storage is cyclic: final state of charge equals the initial one
        Constraint(
            name="TES_cyclic",
            symbol="c_TES_cyclic",
            func=["Subtract", ["At", "S_t_TES", n_steps], "S_init_TES"],
            cons_type=ConstraintTypeEnum.EQ,
            is_linear=True,
        ),
    ]

    # TES storage dynamics, t = 2..n_steps, as a single vector constraint
    # (mirrors the SOC-dynamics pattern from summer_cabin_electricity.py).
    # Only needed if there is more than one timestep.
    if n_steps > 1:
        constraints.insert(
            4,  # keep constraints in roughly the same order as the original loop
            Constraint(
                name="TES_2_t2plus",
                symbol="c_4_2",
                func=[
                    "Add",
                    ["Extract", "S_t_TES", ["Tuple", 2, n_steps]],
                    ["Negate", ["Multiply", "eta_TES_store", ["Extract", "S_t_TES", ["Tuple", 1, n_steps - 1]]]],
                    ["Negate", ["Multiply", "dt", ["Extract", "q_t_TES_ch", ["Tuple", 2, n_steps]]]],
                    ["Multiply", "dt", ["Extract", "q_t_TES_dis", ["Tuple", 2, n_steps]]],
                ],
                cons_type=ConstraintTypeEnum.EQ,
                is_linear=True,
            ),
        )

    return Problem(
        name="District heating problem",
        description="DH problem (vectorized constraints)",
        variables=variables,
        constants=constants,
        objectives=[objective_1, objective_2, objective_3, objective_4],
        constraints=constraints,
    )


# ----------------------------------------------------------------------------
# Deep-uncertainty scenarios
# ----------------------------------------------------------------------------
# Which parts of the problem are "uncertain"/scenario-dependent vs. fixed once
# and shared across every scenario. This mirrors the split already made by
# `build_problem_from_scenario` in helper_functions1.py:
#   - the 12 uncertain TensorConstants below get one value-set per scenario.
#   - the two operational TensorVariables below get scenario-adjusted bounds
#     (q_t_unmet's upperbound tracks demand, p_t_buy's upperbound is scaled by
#     a grid-outage multiplier).
#   - everything else -- most importantly the six strategic capacity variables
#     in SHARED_VAR_SYMBOLS (S_new_TES, Q_new_EB1, Q_new_BB, Q_new_CHP,
#     Q_new_EB2, Q_new_HP) plus every Constraint/Objective -- is the *same*
#     object across every scenario, so it never needs duplicating.
_SCENARIO_CONSTANT_KEYS = (
    "D_t_DH",
    "EF_t_el",
    "c_t_el_buy",
    "c_t_el_sell",
    "T_t_sup",
    "gamma_t",
    "COP_t_HP",
    "alpha_t_DC",
    "F_t_bio",
    "alpha_t_EB1",
    "alpha_t_EB2",
    "c_t_el_CO2",
)


def _scenario_constants(name: str, sc: dict, n: int) -> dict[str, TensorConstant]:
    """Build the per-scenario replacement TensorConstants for one scenario dict.

    ``sc`` is expected to follow the schema produced by
    ``scenario_profiles1.build_january_disruption_scenario`` /
    ``build_january_baseline_scenario`` (keys: "D", "EF_el", "el_buy",
    "el_sell", "T_sup", "gamma", "COP", "alpha_DC", "F_bio", "alpha_EB1",
    "alpha_EB2", "c_t_CO2").
    """
    # euro/tCO2 * tCO2/MWh = euro/MWh, recomputed per scenario since EF_el varies.
    el_co2_cost = [co2 * ef for co2, ef in zip(sc["c_t_CO2"], sc["EF_el"])]

    values_by_symbol = {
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
        "c_t_el_CO2": el_co2_cost,
    }
    return {
        symbol: TensorConstant(
            name=f"{symbol} ({name})",
            symbol=symbol,
            shape=[n],
            values=values_by_symbol[symbol],
        )
        for symbol in _SCENARIO_CONSTANT_KEYS
    }


def _scenario_variables(name: str, sc: dict, n: int, base_p_buy_ub: list[float]) -> dict[str, TensorVariable]:
    """Build the per-scenario replacement TensorVariables (bounds only) for one scenario dict."""
    return {
        "q_t_unmet": TensorVariable(
            name=f"unmet DH heat demand ({name})",
            symbol="q_t_unmet",
            shape=[n],
            variable_type=VariableTypeEnum.real,
            lowerbounds=[0.0] * n,
            upperbounds=[Q_UNMET_UB_FRAC * float(d) for d in sc["D"]],
            initial_values=[0.0] * n,
        ),
        "p_t_buy": TensorVariable(
            name=f"Net electricity import from the electricity grid ({name})",
            symbol="p_t_buy",
            shape=[n],
            variable_type=VariableTypeEnum.real,
            lowerbounds=[0.0] * n,
            upperbounds=[base_p_buy_ub[t] * float(sc["alpha_grid"][t]) for t in range(n)],
            initial_values=[0.0] * n,
        ),
    }


def build_dh_scenario_model(
    scenarios: list[dict],
    *,
    base_problem: Problem | None = None,
    scenario_probabilities: dict[str, float] | None = None,
) -> ScenarioModel:
    """Build a `ScenarioModel` for the district heating problem under deep uncertainty.

    This is the `ScenarioModel`-based counterpart of
    `helper_functions1.build_problem_from_scenario`: instead of manually
    assembling one standalone `Problem` per scenario, it builds a single
    `desdeo.problem.scenario.ScenarioModel` describing a flat, one-level
    scenario tree (`"ROOT" -> [scenario names]`) -- the same structural
    pattern as `summer_cabin_battery_problem_split_scenario` in
    `summer_cabin_electricity.py`, minus the multi-stage branching (this
    problem makes its strategic investment decision once, "here-and-now",
    then each scenario plays out the whole January horizon independently, so
    there is only one non-ROOT level).

    Each scenario dict in `scenarios` is expected to follow the schema
    produced by `scenario_profiles1.build_january_disruption_scenario` /
    `build_january_baseline_scenario` (keys "name", "D", "EF_el", "el_buy",
    "el_sell", "T_sup", "gamma", "COP", "alpha_DC", "F_bio", "alpha_grid",
    "alpha_EB1", "alpha_EB2", "c_t_CO2", all of length `n_steps`).

    For each scenario, the model's pools gain one replacement TensorConstant
    for every uncertain profile (demand, prices, emission factor, EB2 boost
    ratio, HP COP, DC/EB1/EB2/biomass availability, CO2 cost) and one
    replacement TensorVariable for `q_t_unmet` and `p_t_buy` (whose bounds
    depend on demand/grid availability). Everything else -- notably the six
    strategic capacity variables (`S_new_TES`, `Q_new_EB1`, `Q_new_BB`,
    `Q_new_CHP`, `Q_new_EB2`, `Q_new_HP`) and every constraint/objective --
    is left untouched, so it is implicitly shared and non-anticipative across
    all scenarios; `anticipation_stop["ROOT"]` records this explicitly.

    Args:
        scenarios: a list of scenario dicts (see schema above). Names
            (`sc["name"]`, defaulting to `"scenario_{i}"`) must be unique.
        base_problem: the deterministic base problem to build scenarios on
            top of. Defaults to `build_dh_problem()` (the full January
            horizon with baseline/no-disruption profiles).
        scenario_probabilities: optional `{scenario_name: probability}`
            mapping (must sum to 1.0 across all scenario names; `"ROOT"`
            defaults to `1.0` if omitted). If not given, `ScenarioModel`
            treats every scenario as equally likely.

    Returns:
        A `ScenarioModel`. Use `.get_scenario_problem(name)` (equivalent to
        `build_problem_from_scenario`) to get a standalone deterministic
        `Problem` for one scenario, or
        `desdeo.tools.scenarios.solve_all_scenarios(model, solver_callable)`
        to solve every scenario in one call. To turn this into a *single*
        joint multiobjective problem across scenarios (e.g. minimizing
        expected cost or worst-case cost while keeping the six strategic
        variables shared), feed the returned model into
        `desdeo.tools.scenarios.build_combined_scenario_problem` and
        `desdeo.tools.add_expected_value` / `add_worst_case_robust`, the same
        way `summer_cabin_battery_robust_ev_problem` does.
    """
    if base_problem is None:
        base_problem = build_dh_problem()

    if not scenarios:
        msg = "At least one scenario dict must be given."
        raise ValueError(msg)

    names = [sc.get("name", f"scenario_{i}") for i, sc in enumerate(scenarios, start=1)]
    if len(set(names)) != len(names):
        msg = f"Scenario names must be unique, got: {names}"
        raise ValueError(msg)

    base_p_buy = next(v for v in base_problem.variables if v.symbol == "p_t_buy")
    base_p_buy_ub = [float(x) for x in base_p_buy.get_upperbound_values()]

    constants_pool: list[TensorConstant] = []
    variables_pool: list[TensorVariable] = []
    scenario_map: dict[str, Scenario] = {}

    for name, sc in zip(names, scenarios):
        n = len(sc["D"])
        if n != len(base_p_buy_ub):
            msg = (
                f"Scenario '{name}' has {n} timesteps, but base_problem's 'p_t_buy' variable "
                f"has {len(base_p_buy_ub)}. Build base_problem with a matching n_steps."
            )
            raise ValueError(msg)

        constants_by_symbol = _scenario_constants(name, sc, n)
        variables_by_symbol = _scenario_variables(name, sc, n, base_p_buy_ub)

        constants_idx = {}
        for symbol, const in constants_by_symbol.items():
            constants_idx[symbol] = len(constants_pool)
            constants_pool.append(const)

        variables_idx = {}
        for symbol, var in variables_by_symbol.items():
            variables_idx[symbol] = len(variables_pool)
            variables_pool.append(var)

        scenario_map[name] = Scenario(constants=constants_idx, variables=variables_idx)

    return ScenarioModel(
        scenario_tree={"ROOT": names},
        scenario_probabilities=scenario_probabilities or {},
        base_problem=base_problem,
        constants=tuple(constants_pool),
        variables=tuple(variables_pool),
        scenarios=scenario_map,
        anticipation_stop={"ROOT": sorted(SHARED_VAR_SYMBOLS)},
    )


# ----------------------------------------------------------------------------
# The standard 8-scenario January deep-uncertainty set
# ----------------------------------------------------------------------------
def build_default_scenarios(
    historical_el_buy: list[float],
    historical_el_sell: list[float],
    historical_demand: list[float],
) -> list[dict]:
    """Build the 8 standard January disruption scenario dicts.

    One scenario per disruption channel (price spike, demand spike, DC loss, biomass loss,
    grid outage, EB1 outage, EB2 outage) plus an undisturbed baseline, with the start hours of
    `scenario_timeline.EVENT_START` (the same timeline as the combined problem). No warnings: each
    scenario is solved on its own. This generates the raw
    uncertain profile data (via `scenario_profiles1.build_january_disruption_scenario`) that
    `build_default_scenario_model` then wraps into a `ScenarioModel` -- a step that has to
    happen somewhere, since `ScenarioModel.get_scenario_problem` only assembles a `Problem` out
    of scenario data that already exists; it can't generate disruption profiles itself.

    Args:
        historical_el_buy: historical electricity buy-price spike series (from
            `base_data1.load_electricity_price_spike_csv`).
        historical_el_sell: historical electricity sell-price spike series (same source).
        historical_demand: historical demand spike, demand and supply temperature of the same
            hours (from `base_data1.load_demand_spike_csv`).

    Returns:
        A list of 8 scenario dicts, ready to pass to `build_dh_scenario_model`.
    """
    from scenario_profiles1 import build_january_disruption_scenario
    from scenario_timeline import EVENT_START  # start hours: the same timeline as every other scenario set

    baseline_jan = build_january_disruption_scenario(
        params=BASELINE_PARAMS,
        name="baseline_january",
    )

    price_spike_jan = build_january_disruption_scenario(
        params={
            "elec_price_spike_value": 1.0,  # ignored because historical arrays are provided
            "elec_price_spike_duration": len(historical_el_buy),
        },
        event_start=EVENT_START["price_spike_january"],
        historical_el_buy=historical_el_buy,
        historical_el_sell=historical_el_sell,
        name="price_spike_january",
    )

    demand_spike_jan = build_january_disruption_scenario(
        params={
            "demand_spike_value": 1.0,  # ignored because historical arrays are provided
            "demand_spike_duration": len(historical_demand),
        },
        event_start=EVENT_START["demand_spike_january"],
        historical_demand=historical_demand,
        name="demand_spike_january",
    )

    # DC_loss spans the whole month (its own n_steps), independent of the historical series.
    DC_loss_jan = build_january_disruption_scenario(
        params={
            "DC_loss_mult": 0.5,
            "DC_loss_duration": len(BASE["D"]),
        },
        event_start=EVENT_START["DC_loss_january"],
        name="DC_loss_january",
    )

    Bio_loss_jan = build_january_disruption_scenario(
        params={
            "bio_avail_mult": 0.0,
            "bio_avail_duration": 48,
        },
        event_start=EVENT_START["Bio_loss_january"],
        name="Bio_loss_january",
    )

    grid_outage_jan = build_january_disruption_scenario(
        params={
            "grid_import_mult": 0.0,
            "grid_import_duration": 12,
        },
        event_start=EVENT_START["grid_outage_january"],
        name="grid_outage_january",
    )

    EB1_outage_jan = build_january_disruption_scenario(
        params={
            "eb1_avail_mult": 0.0,
            "eb1_outage_duration": 48,
        },
        event_start=EVENT_START["EB1_outage_january"],
        name="EB1_outage_january",
    )

    EB2_outage_jan = build_january_disruption_scenario(
        params={
            "eb2_avail_mult": 0.0,
            "eb2_outage_duration": 48,
        },
        event_start=EVENT_START["EB2_outage_january"],
        name="EB2_outage_january",
    )

    return [
        baseline_jan,
        price_spike_jan,
        demand_spike_jan,
        DC_loss_jan,
        Bio_loss_jan,
        grid_outage_jan,
        EB1_outage_jan,
        EB2_outage_jan,
    ]


def build_default_scenario_model(
    historical_el_buy: list[float],
    historical_el_sell: list[float],
    historical_demand: list[float],
    *,
    base_problem: Problem | None = None,
    scenario_probabilities: dict[str, float] | None = None,
) -> tuple[ScenarioModel, list[dict]]:
    """Build the `ScenarioModel` for the standard 8-scenario January deep-uncertainty set.

    One call that generates the standard scenarios (`build_default_scenarios`) and immediately
    wraps them into a `ScenarioModel` (`build_dh_scenario_model`), so callers don't need to
    juggle the raw scenario dicts and the model-building step separately.

    Args:
        historical_el_buy: forwarded to `build_default_scenarios`.
        historical_el_sell: forwarded to `build_default_scenarios`.
        historical_demand: forwarded to `build_default_scenarios`.
        base_problem: forwarded to `build_dh_scenario_model` (defaults to `build_dh_problem()`).
        scenario_probabilities: forwarded to `build_dh_scenario_model`.

    Returns:
        (scenario_model, scenarios): the `ScenarioModel`, and the list of 8 scenario dicts it
        was built from. The scenario dicts are still needed downstream by anything that reads
        raw profile data (e.g. `sanity_check.sanity_check_result`); `ScenarioModel` itself only
        stores derived `TensorConstant`/`TensorVariable` pool entries, not the original dicts.
    """
    scenarios = build_default_scenarios(historical_el_buy, historical_el_sell, historical_demand)
    scenario_model = build_dh_scenario_model(
        scenarios, base_problem=base_problem, scenario_probabilities=scenario_probabilities
    )
    return scenario_model, scenarios
