"""Non-anticipativity constraints for the combined multi-scenario district heating problem.

`build_combined_scenario_problem` shares only the variables listed in ``anticipation_stop`` (the six
capacities) and gives every hourly dispatch variable one independent copy per scenario. Each scenario's
operation then optimises January knowing its own future, including when its disruption starts.

This module adds the missing information constraints. Two scenarios that cannot be told apart at hour t must
take identical decisions at hour t:

    x_s[t] == x_r[t]   for every dispatch variable x and every t < h(s, r)

where h(s, r) is the hour from which the operator can distinguish s from r. Without warnings this is the first
hour at which any hourly profile of s and r differs. With ``observe_current_hour=True`` (default) the operator
sees hour t's data before deciding hour t, so the decisions may differ from that hour on. With ``False`` they
must still be identical at that hour (a stricter, one-hour-delayed information model, which can be infeasible
for hard shocks such as a grid outage).

Advance warnings (``warning_hours``): a scenario whose disruption starts at hour d and is announced w hours
earlier becomes known at hour d - w. Before that it follows the same plan as the reference scenario (the
baseline); between d - w and d it may prepare. For two scenarios, h(s, r) is the earliest of their first
data difference and either scenario's information time. The warning is perfect: once announced, the start,
duration and size of the disruption are known.

The scenarios form a scenario tree: before a scenario is known, one shared plan must serve every scenario that
is still possible (it can hedge against shocks that *might* come, but cannot prepare for the one that *will*
come); once it is known, that scenario's branch is known in full. Uncertainty about a shock's duration or size
after that point is only represented if the scenario set contains variants of the same shock.

Only a maximum spanning tree of the pairwise h(s, r) values is linked (n_scenarios - 1 links). Because the
information histories are prefix-consistent, chains of these links imply every pairwise equality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from desdeo.problem import Constraint, ConstraintTypeEnum, Problem

_NON_PROFILE_KEYS = {"name", "season", "n_steps", "params", "event_log"}


@dataclass(frozen=True)
class Link:
    """Scenarios `a` and `b` share every dispatch decision in hours 0 .. shared_hours - 1 (0-based).

    `first_difference` is the first hour at which their data differ; `information_hour` is the hour from which
    the operator can tell them apart (equal to `first_difference` unless a warning announces a disruption earlier).
    """

    a: str
    b: str
    first_difference: int
    shared_hours: int
    information_hour: int


def first_difference_hour(sc_a: dict, sc_b: dict) -> int:
    """First 0-based hour at which any hourly profile of two scenario dicts differs (n if never)."""
    n = len(sc_a["D"])
    first = n
    for key, values in sc_a.items():
        if key in _NON_PROFILE_KEYS or not isinstance(values, (list, tuple, np.ndarray)) or len(values) != n:
            continue
        a = np.asarray(values, dtype=float)
        b = np.asarray(sc_b[key], dtype=float)
        differs = np.flatnonzero(~np.isclose(a, b, rtol=0.0, atol=1e-9))
        if len(differs):
            first = min(first, int(differs[0]))
    return first


def information_hours(scenarios: list[dict], warning_hours: dict[str, int], reference: str) -> dict[str, int]:
    """Hour at which each scenario becomes known: its first difference from `reference` minus its warning.

    Scenarios identical to the reference (including the reference itself) are never announced (n).
    """
    names = [sc["name"] for sc in scenarios]
    unknown = set(warning_hours) - set(names)
    if unknown:
        msg = f"warning_hours names scenarios that do not exist: {sorted(unknown)}"
        raise ValueError(msg)
    if reference not in names:
        msg = f"reference scenario '{reference}' not found among {names}"
        raise ValueError(msg)
    ref = scenarios[names.index(reference)]
    n = len(ref["D"])
    out = {}
    for sc in scenarios:
        onset = first_difference_hour(sc, ref)
        out[sc["name"]] = n if onset >= n else max(onset - int(warning_hours.get(sc["name"], 0)), 0)
    return out


def information_links(
    scenarios: list[dict],
    *,
    observe_current_hour: bool = True,
    warning_hours: dict[str, int] | None = None,
    reference: str | None = None,
) -> list[Link]:
    """Maximum spanning tree (Kruskal) of the scenarios, weighted by how long they stay indistinguishable.

    Args:
        scenarios: scenario dicts (see `add_nonanticipativity`).
        observe_current_hour: see the module docstring.
        warning_hours: optional {scenario name: hours of advance warning before its disruption starts}.
        reference: name of the undisturbed scenario the warnings are measured against; required with
            `warning_hours`.
    """
    names = [sc["name"] for sc in scenarios]
    n = len(scenarios[0]["D"])
    if warning_hours:
        if reference is None:
            msg = "`reference` (e.g. 'baseline_january') is required when `warning_hours` is given."
            raise ValueError(msg)
        known_at = information_hours(scenarios, warning_hours, reference)
    else:
        known_at = dict.fromkeys(names, n)

    pairs = []
    for i in range(len(scenarios)):
        for j in range(i + 1, len(scenarios)):
            data_difference = first_difference_hour(scenarios[i], scenarios[j])
            information = min(data_difference, known_at[names[i]], known_at[names[j]])
            pairs.append((information, data_difference, names[i], names[j]))
    pairs.sort(key=lambda p: -p[0])

    parent = {name: name for name in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = []
    for information, data_difference, a, b in pairs:
        root_a, root_b = find(a), find(b)
        if root_a == root_b:
            continue
        parent[root_a] = root_b
        shared = information if observe_current_hour else min(information + 1, n)
        if shared > 0:
            links.append(Link(a=a, b=b, first_difference=data_difference, shared_hours=shared,
                              information_hour=information))
    return links


def add_nonanticipativity(
    combined: Problem,
    symbol_maps: dict,
    scenarios: list[dict],
    *,
    observe_current_hour: bool = True,
    warning_hours: dict[str, int] | None = None,
    reference: str | None = None,
) -> tuple[Problem, list[Link]]:
    """Return a copy of `combined` with non-anticipativity constraints, and the links that were added.

    Args:
        combined: the problem from `build_combined_scenario_problem` (ideal/nadir may already be set).
        symbol_maps: the symbol maps returned alongside it.
        scenarios: the scenario dicts the ScenarioModel was built from (`build_default_scenario_model`
            returns them as its second value).
        observe_current_hour: see the module docstring.
        warning_hours: optional {scenario name: hours of advance warning}; see the module docstring.
        reference: the undisturbed scenario the warnings are measured against (required with `warning_hours`).
    """
    leaves = {sc["name"] for sc in scenarios}
    per_leaf_vars = {
        symbol: per_leaf
        for symbol, per_leaf in symbol_maps["variables"].items()
        if len(set(per_leaf.values())) > 1  # shared (here-and-now) variables need no constraint
    }
    missing = leaves - set(next(iter(per_leaf_vars.values())))
    if missing:
        msg = f"scenario dicts not found among the combined problem's leaves: {sorted(missing)}"
        raise ValueError(msg)

    links = information_links(
        scenarios, observe_current_hour=observe_current_hour, warning_hours=warning_hours, reference=reference
    )
    constraints = []
    for link in links:
        index = ["Tuple", 1, link.shared_hours]  # 1-based, inclusive
        for symbol, per_leaf in sorted(per_leaf_vars.items()):
            constraints.append(
                Constraint(
                    name=f"non-anticipativity {symbol}: {link.a} = {link.b} for hours 1..{link.shared_hours}",
                    symbol=f"NA_{link.a}__{link.b}__{symbol}",
                    func=[
                        "Subtract",
                        ["Extract", per_leaf[link.a], index],
                        ["Extract", per_leaf[link.b], index],
                    ],
                    cons_type=ConstraintTypeEnum.EQ,
                    is_linear=True,
                )
            )
    return combined.add_constraints(constraints), links


def nonanticipativity_violation(optimal_variables: dict, symbol_maps: dict, links: list[Link]) -> dict[str, float]:
    """Largest |x_a[t] - x_b[t]| over the shared hours of each link, in a solved result."""
    out = {}
    for link in links:
        worst = 0.0
        for per_leaf in symbol_maps["variables"].values():
            if len(set(per_leaf.values())) == 1:
                continue
            a = np.asarray(optimal_variables[per_leaf[link.a]], dtype=float)[: link.shared_hours]
            b = np.asarray(optimal_variables[per_leaf[link.b]], dtype=float)[: link.shared_hours]
            worst = max(worst, float(np.max(np.abs(a - b))))
        out[f"{link.a} = {link.b}"] = worst
    return out
