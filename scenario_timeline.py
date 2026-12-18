"""The single source of the January disruption timeline: when each disruption starts, and how far ahead
it is announced.

Every scenario set reads its start hours from EVENT_START here -- the combined (two-stage) problem in
dh_scenarios_warning.py, the single-scenario set in dh_problem_vectorized.build_default_scenarios,
and every notebook -- so a date changed here changes everywhere. WARNING_HOURS is used only where
the operator's information matters (the combined problem's non-anticipativity); a single-scenario
solve already knows its own future.
"""

# 0-based hour of January at which each disruption starts (day d 00:00 = (d - 1) * 24).
# The unit outages sit where the unit is actually in use: an outage of an idle unit leaves the
# solution unchanged and would read as spurious resilience.
EVENT_START = {
    "Bio_loss_january": 9 * 24,       # 10 Jan 00:00
    "price_spike_january": 12 * 24,   # 13 Jan 00:00
    "EB2_outage_january": 2 * 24,     # 3 Jan 00:00, sudden: EB2 boost is only needed on cold days (gamma > 0 before hour 289)
    "demand_spike_january": 14 * 24,  # 15 Jan 00:00
    "grid_outage_january": 16 * 24,   # 17 Jan 00:00, sudden
    "EB1_outage_january": 16 * 24,    # 17 Jan 00:00, sudden: EB1's heaviest 48 h in the baseline dispatch
    "DC_loss_january": 0,             # whole month
}

# Hours before its start that a disruption becomes known (missing = known when it starts).
WARNING_HOURS = {
    "Bio_loss_january": 7 * 24,       # announced 3 Jan 00:00
    "price_spike_january": 9,         # announced 12 Jan 15:00
    "demand_spike_january": 72,       # announced 12 Jan 00:00
}
