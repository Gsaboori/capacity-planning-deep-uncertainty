from desdeo.problem import Variable, TensorVariable, VariableTypeEnum
from base_data1 import BASE, N_STEPS as n_steps, Q_UNMET_UB_FRAC



variables = [
    TensorVariable(
        name="heat delivered from the electric boiler 1 to the DH network",
        symbol="q_t_EB1_DH",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat delivered from the electric boiler 1 to the TES (charging).",
        symbol="q_t_EB1_TES",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Electricity consumption of the electric boiler 1 from the grid.", 
        symbol="p_t_EB1",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Total heat from the electric boiler 1 to the DH network.",
        symbol="q_t_EB1_out",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat delivered from the biomass boiler to the DH network.",       
        symbol="q_t_BB_DH",
        shape=[n_steps],    
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat delivered from the biomass boiler to the TES (charging).",
        symbol="q_t_BB_TES",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat to TES and DH from BB",
        symbol="q_t_BB_out",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Biomass fuel consumption in the biomass boiler.",
        symbol="F_t_BB",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    
    # ---------------------------- consumed fuel in CHP ---------------------------
    TensorVariable(
    name="Hourly biomass fuel consumption in the CHP plant",
    symbol="F_t_CHP",
    shape=[n_steps],
    variable_type=VariableTypeEnum.real,
    lowerbounds=[0] * n_steps,
    ),
    # -----------------------------------------------------------------------------
    TensorVariable(
        name="Heat to TES and DH from CHP",
        symbol="q_t_CHP_out",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat from CHP to DH.",
        symbol="q_t_CHP_DH",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat from CHP to TES (charging).",
        symbol="q_t_CHP_TES",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Total CHP electricity generation",
        symbol="p_t_CHP",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Net electricity import from the electricity grid",
        symbol="p_t_buy",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real, 
        lowerbounds=[0] * n_steps,
        upperbounds=[2000] * n_steps # it was 450. this is considered here because we have a electricity outage scenario, where we put the upper bound as zero. this upper bound is obtained feom the sum of heat capacity of all units work with electriciy on their efficiency and/or COP (for heat pump).
    ),
    TensorVariable(
        name="Electricity export to grid",
        symbol="p_t_sell",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Stored thermal energy in the TES (state of charge).",
        symbol="S_t_TES",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="TES charging heat flow",
        symbol="q_t_TES_ch",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="TES discharging heat flow",
        symbol="q_t_TES_dis",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="extra heat added by EB2 to DH",
        symbol="q_t_EB2_boost",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Electricity consumption of EB2",
        symbol="p_t_EB2",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat to DH from HP",
        symbol="q_t_HP_DH",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat to TES from HP",
        symbol="q_t_HP_TES",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Heat to TES and DH from HP",
        symbol="q_t_HP_out",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Electricity consumption of HP",
        symbol="p_t_HP",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    TensorVariable(
        name="Used data center waste-heat to heat pump",
        symbol="q_t_DC_used",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0] * n_steps
    ),
    
    TensorVariable(
        name="unmet DH heat demand",
        symbol="q_t_unmet",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        #initial_value=[0.0] * n_steps,
        lowerbounds=[0.0] * n_steps,
        upperbounds=[Q_UNMET_UB_FRAC * float(d) for d in BASE["D"]],
    ),

    # Unmet DH demand caused by insufficient temperature: the boost EB2 did not deliver
    # (model eq. 21). No upper bound: it is penalised in obj1 (lost heat revenue) and obj4, and
    # eq. 21 with q_t_EB2_boost >= 0 already caps it at gamma * (heat to DH), so it is zero
    # whenever gamma == 0.
    TensorVariable(
        name="unmet boost: heat delivered below T_sup",
        symbol="q_t_unmet_boost",
        shape=[n_steps],
        variable_type=VariableTypeEnum.real,
        lowerbounds=[0.0] * n_steps,
    ),

    ## ------------------------- scalar variables ---------------------------
    Variable(
        name="New TES thermal storage capacity",
        symbol="S_new_TES",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=858   # if S_exist_TES = 858
    ),
    Variable(
        name="New heat capacity of electric boiler 1",
        symbol="Q_new_EB1",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=100    # if Q_exist_EB1 = 100
    ),
    Variable(
        name="New heat capacity of biomass boiler",
        symbol="Q_new_BB",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=58    # if Q_exist_BB = 58
    ),
    Variable(
        name="New heat capacity of CHP",
        symbol="Q_new_CHP",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=289    # if Q_exist_CHP = 289 and q_t_CHP_out ub stays ?
    ),
    Variable(
        name="New heat capacity of electric boiler 2",
        symbol="Q_new_EB2",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=100
    ),
    Variable(
        name="New heat capacity of heat pump",
        symbol="Q_new_HP",
        variable_type=VariableTypeEnum.real,
        lowerbound=0, 
        upperbound=82    # if Q_exist_HP = 82 and q_t_HP_out ub stays ?
    ),
#    Variable(
#        name="Biomass fuel consumption in the CHP plant.",
#        symbol="F_CHP",
#        variable_type=VariableTypeEnum.real,
#        lowerbound=0, 
#        upperbound=630 # I got this number by adding up the input fuel in the CHP plant: from the article "Data center waste heat utilization in district heating in a volatile low-carbon electricity market".
#    ),
]


