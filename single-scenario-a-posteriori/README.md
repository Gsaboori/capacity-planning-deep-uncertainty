# A posteriori multiobjective capacity planning of a district heating system under disruptions

Single-scenario, single-stage multiobjective optimization of a district heating (DH) system, solved
**a posteriori**:

1. A large pool of Pareto-optimal designs is generated for each disruption scenario.
2. Every design is re-evaluated in all the other scenarios.
3. Trade-offs and robustness are then explored without solving anything again, including an interactive
   session in which a decision-maker steers by reference points.

Each design consists of six capacity decisions: thermal storage (`S_new_TES`), electric boilers (`Q_new_EB1`,
`Q_new_EB2`), biomass boiler (`Q_new_BB`), CHP (`Q_new_CHP`) and data-center waste-heat pump (`Q_new_HP`).
It is evaluated on four objectives: operational cost, investment and fixed O&M cost, CO2 emissions and unmet
heat demand. The model covers January (744 hours) and eight scenarios: baseline, electricity price spike,
demand spike, data-center heat loss, biomass shortage, grid outage, and outages of electric boilers 1 and 2.

Each scenario is optimized on its own, knowing its future in full. There is no shared first stage and no
non-anticipativity. For the two-stage, non-anticipative version of this problem, see
[`two-stage-multiscenario`](../two-stage-multiscenario) in this repository.

## Quick start: the results, with no solver

The solved pool is included in `data/`:

- `summary.csv`: 4,800 solves (8 scenarios × 100 reference points × 6 scalarizers). Each row holds the
  objectives, the six capacities and the monthly energy totals.
- `pairwise_transfer_matrix_long.csv`: the 1,702 unique designs, each re-evaluated in all 8 scenarios
  (13,616 rows).

You need Python (tested with 3.12) and four packages:

```bash
cd single-scenario-a-posteriori
pip install -r requirements.txt     # pandas, numpy, plotly, ipywidgets (+ jupyter)
jupyter notebook
```

Run the notebooks in this order, from this folder:

| # | notebook | what it shows |
|---|---|---|
| 1 | `Objective_space_trade_offs.ipynb` | parallel coordinates of the 1,702 designs across the 4 objectives and 8 scenarios |
| 2 | `Phase_robustenss_analysis.ipynb` | max-regret and domain-criterion robustness of every design. Writes `data/design_id_lookup.csv`, which notebooks 3 and 4 use for consistent Design IDs |
| 3 | `Vis_strategic_decisions.ipynb` | interactive explorer of the designs, and a Design ID lookup widget (needs notebook 2 first) |
| 4 | `the_DM_session.ipynb` | interactive decision-maker session (see below). Its "Save session state" cell writes `dm_session_state.pkl` |
| 5 | `stage_2c_analysis.ipynb` | robustness of the designs the decision-maker put on the wish list (reads `dm_session_state.pkl`) |

`dm_session_state.pkl` is included, saved from an actual session, so notebook 5 runs without notebook 4.

### The decision-maker session (notebook 4)

The decision-maker gives one reference point over the four objectives, and all eight scenarios are always
considered together. The notebook finds the already-computed designs that match it best, so nothing is solved
again. It scores every design that is feasible in all eight scenarios (1,273 of the 1,702) with several
scalarizing functions, evaluated as formulas on the stored values. Each scalarizer must return a different
design, and a design shown in an earlier round is not shown again. Favorite designs go on a wish list, which
notebook 5 analyses.

## Regenerating the data (stages 1–3)

These steps produced `summary.csv` and `pairwise_transfer_matrix_long.csv`. They are included so that you can
see how the results were made. **They are not needed for the quick start, and they were not re-run for this
release.** They require:

- [DESDEO](https://github.com/industrial-optimization-group/DESDEO) and a Gurobi license (free for academics);
- the raw input files in `data/`, which are not included: `constants_2025.csv`, `master_data_2025.csv`,
  `Electricity_price_spike.csv` and `Demand_spike.csv`;
- several hours of computing time for stages 2 and 3.

| stage | file | produces |
|---|---|---|
| 1 | `deep_uncertain_DH_january_with_profit_elec_heat.ipynb` | the model as a DESDEO problem (`deep_uncertain_problem_january_with_profit_elec_heat.json`) |
| 2 | `Single_sc_mult_obj_interactive_new.py` | the pool: payoff table per scenario, 100 reference points between a common ideal and nadir, 6 scalarizers → `data/summary.csv` |
| 3 | `Pairwise_matrix_interactive_MOO.ipynb` | deduplicates the pool to unique designs (capacities within 1 MW count as the same design). Re-evaluates each design in every scenario with its capacities fixed (about 109,000 LPs) → `data/pairwise_transfer_matrix_long.csv` |

Supporting modules: `base_data1.py`, `variable_specs1.py`, `helper_functions1.py` and `scenario_profiles1.py`
(the model and scenarios), `generate_solutions.py` and `save_results.py` (the pool), `sanity_check.py` (checks
the objective values against the model), `robustness_metrics.py` (max regret, domain criterion),
`pipeline_constants.py` and `config.py` (names and paths).

## License

The code is released under the [MIT license](../LICENSE). The result files in `data/` were generated by this code
and may be reused with attribution.

If you use this code or these results in academic work, please cite this repository. A paper describing the
model is in preparation.
