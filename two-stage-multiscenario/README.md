# Two-stage multi-scenario optimization of a district heating system

Code for designing a district heating (DH) system under disruptions, modeled as a **two-stage
multi-scenario multiobjective problem** with [DESDEO](https://github.com/industrial-optimization-group/DESDEO).

- **First stage (here-and-now):** six capacity investments shared by every scenario: thermal storage
  (`S_new_TES`), electric boilers (`Q_new_EB1`, `Q_new_EB2`), biomass boiler (`Q_new_BB`), CHP
  (`Q_new_CHP`) and data-center waste-heat pump (`Q_new_HP`).
- **Second stage (recourse):** hourly operation over January (744 h), with one copy for each scenario.

The model is a linear programme. It has four objectives:

| symbol | objective |
|---|---|
| `obj1` | net operational cost (minimized) |
| `obj2` | monthly annualized investment + fixed O&M cost |
| `obj3` | CO2 emissions |
| `obj4` | unmet heat demand |

## Scenarios

One baseline and seven disruptions in January 2025. Start hours and warnings are set in
[scenario_timeline.py](scenario_timeline.py).

| scenario | disruption | warning |
|---|---|---|
| `EB2_outage_january` | electric boiler 2 unavailable for 48 h from 3 Jan | none (sudden) |
| `Bio_loss_january` | no biomass for 48 h from 10 Jan | 1 week |
| `price_spike_january` | historical electricity price spike from 13 Jan | 9 h |
| `demand_spike_january` | historical cold-spell demand from 15 Jan | 72 h |
| `grid_outage_january` | no grid import for 12 h from 17 Jan | none (sudden) |
| `EB1_outage_january` | electric boiler 1 unavailable for 48 h from 17 Jan | none (sudden) |
| `DC_loss_january` | data-center waste heat halved for the whole month | known from the start |

## The two notebooks

| notebook | how the scenarios are combined | information in the second stage |
|---|---|---|
| [only-combined-multiscenario-multiobjective-warning.ipynb](only-combined-multiscenario-multiobjective-warning.ipynb) | **multi-scenario**: every (objective, scenario) pair is its own objective (25 in total; `obj2` is shared), solved with an achievement scalarizing function (ASF) | **non-anticipative**: a scenario must take the baseline's hourly decisions until its disruption becomes known (its start, or its advance warning), and may re-plan from then on |
| [multi_scenario_multiobjective.ipynb](multi_scenario_multiobjective.ipynb) | **worst case**: four objectives `robust_obj1..4`, each the maximum of that objective over the scenarios, solved with an ASF | full foresight: each scenario plans its whole January knowing its own disruption |

The non-anticipative notebook also solves the same problem in three versions and compares them, to show
what the warning is worth:

- **A, no warning:** every scenario is known only when its disruption starts.
- **B, with warnings:** the main model.
- **C, full foresight:** no non-anticipativity.

Each version removes constraints from the previous one, so the ASF optimum must satisfy A ≥ B ≥ C.
The non-anticipativity constraints are added by [nonanticipative_multiscenario.py](nonanticipative_multiscenario.py).

The worst-case notebook solves with tighter Gurobi tolerances (`OptimalityTol=1e-9`, `FeasibilityTol=1e-9`,
`NumericFocus=3`). Its values range from about 1e-2 to 5e8. With the default tolerances the ASF solve stops
at a slightly suboptimal point, and which point it stops at depends on the DESDEO version. The results of the
non-anticipative notebook are the same with default and tight tolerances.

## Files

| file | contents |
|---|---|
| `dh_problem_vectorized.py` | the DH model as a DESDEO `Problem`, and the `ScenarioModel` with the six shared capacities |
| `nonanticipative_multiscenario.py` | non-anticipativity constraints and their check |
| `scenario_profiles1.py`, `scenario_timeline.py` | the scenario profiles and their timing |
| `base_data1.py`, `variable_specs1.py`, `helper_functions1.py` | input data loading, variable bounds, helpers |
| `config.py` | data and output paths |

## Installation

You need Python 3.12 or 3.13.

```bash
cd two-stage-multiscenario
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

**Gurobi license.** The notebooks solve with Gurobi through DESDEO's `GurobipySolver`. The model is too
large for the size-limited license that comes with `pip install gurobipy`, so you need a full license.
[Academic licenses](https://www.gurobi.com/academia/academic-program-and-licenses/) are free.
A Gurobi license works only with its own major version. If you see `Version number is 14.0, license is for
version 13.0`, install the matching version, for example `pip install "gurobipy>=13,<14"`.

**Data.** The model reads four files from `data/` (or from the folder named by the environment variable
`DH_DATA_DIR`):

- `constants_2025.csv`: technical and economic constants
- `master_data_2025.csv`: hourly profiles for 2025 (temperatures, prices, demand, emission factors, ...)
- `demand_spike_temperatures.csv`: historical demand and supply temperature for the demand-spike scenario
- `Electricity_price_spike.csv`: historical electricity buy and sell prices for the price-spike scenario

## Running

```bash
jupyter notebook
```

Open one of the two notebooks and run all cells. Each notebook first computes a payoff table (one solve
for each objective), which takes a few minutes. The non-anticipative notebook caches it in
`results/warning/payoff_cache.json`. Delete that file after you change the scenario timing.

## License

The code is released under the [MIT license](../LICENSE).

If you use this code in academic work, please cite this repository. A paper describing the model is in
preparation.
