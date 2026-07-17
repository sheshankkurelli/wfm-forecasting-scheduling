"""
Erlang C Scheduling Engine
Pure-Python implementation of the Erlang C queuing model used to translate
forecasted volume + AHT into required staffing at 30-minute interval granularity.
"""

import math

INTERVAL_SECONDS = 1800  # 30-minute interval


def traffic_intensity(volume: float, aht_seconds: float, interval_seconds: int = INTERVAL_SECONDS) -> float:
    """A = offered load in Erlangs = (volume * AHT) / interval duration."""
    if interval_seconds <= 0:
        return 0.0
    return (volume * aht_seconds) / interval_seconds


def erlang_c_probability(agents: int, intensity: float) -> float:
    """
    Probability that an arriving contact must wait (Erlang C formula).
    Returns 1.0 (certain wait / unstable queue) when agents <= intensity.
    """
    if agents <= 0:
        return 1.0
    if intensity <= 0:
        return 0.0
    if agents <= intensity:
        # System is unstable (queue grows unbounded) -> effectively 100% chance of waiting.
        return 1.0

    # Sum_{i=0}^{N-1} A^i / i!
    sum_terms = 0.0
    term = 1.0  # i = 0 term: A^0 / 0! = 1
    sum_terms += term
    for i in range(1, agents):
        term *= intensity / i
        sum_terms += term

    # Erlang B first, then convert to Erlang C for numerical stability.
    # erlang_b_term = A^N / N!  (computed iteratively from the last `term`)
    erlang_b_term = term * (intensity / agents)

    numerator = erlang_b_term * agents / (agents - intensity)
    denominator = sum_terms + numerator

    if denominator == 0:
        return 1.0
    return numerator / denominator


def service_level(agents: int, intensity: float, aht_seconds: float, target_seconds: float) -> float:
    """
    Probability that a contact is answered within `target_seconds`.
    SL = 1 - Pc * e^(-(N - A) * t / AHT)
    """
    if agents <= 0:
        return 0.0
    if agents <= intensity:
        return 0.0  # unstable queue -> cannot guarantee any bounded wait

    pc = erlang_c_probability(agents, intensity)
    if aht_seconds <= 0:
        return 1.0 - pc

    exponent = -(agents - intensity) * (target_seconds / aht_seconds)
    sl = 1 - pc * math.exp(exponent)
    return max(0.0, min(1.0, sl))


def occupancy(agents: int, intensity: float) -> float:
    """Agent occupancy = offered load / staffed agents."""
    if agents <= 0:
        return 0.0
    return min(intensity / agents, 1.0)


def average_speed_of_answer(agents: int, intensity: float, aht_seconds: float) -> float:
    """Expected wait time (ASA) in seconds for those who wait, weighted by Pc."""
    if agents <= intensity or agents <= 0:
        return float("inf")
    pc = erlang_c_probability(agents, intensity)
    asa = (pc * aht_seconds) / (agents - intensity)
    return asa


def required_agents(
    volume: float,
    aht_seconds: float,
    target_sl: float,
    target_seconds: float,
    max_occupancy: float,
    interval_seconds: int = INTERVAL_SECONDS,
    max_agents_cap: int = 2000,
) -> dict:
    """
    Find the minimum number of agents (Raw Agents Required) that satisfies BOTH:
      1. Achieved Service Level >= target_sl
      2. Occupancy <= max_occupancy

    Returns a dict with raw_agents, achieved_sl, achieved_occupancy, intensity.
    """
    intensity = traffic_intensity(volume, aht_seconds, interval_seconds)

    if intensity <= 0:
        return {
            "raw_agents": 0,
            "achieved_sl": 1.0,
            "achieved_occupancy": 0.0,
            "intensity": 0.0,
        }

    # Start the search just above the stability threshold.
    agents = max(1, math.floor(intensity) + 1)

    # Occupancy-driven floor: agents must be at least intensity / max_occupancy
    if max_occupancy > 0:
        occ_floor = math.ceil(intensity / max_occupancy)
        agents = max(agents, occ_floor)

    while agents <= max_agents_cap:
        sl = service_level(agents, intensity, aht_seconds, target_seconds)
        occ = occupancy(agents, intensity)
        if sl >= target_sl and occ <= max_occupancy:
            return {
                "raw_agents": agents,
                "achieved_sl": round(sl, 4),
                "achieved_occupancy": round(occ, 4),
                "intensity": round(intensity, 3),
            }
        agents += 1

    # Could not satisfy constraints within cap; return best-effort at cap.
    sl = service_level(max_agents_cap, intensity, aht_seconds, target_seconds)
    occ = occupancy(max_agents_cap, intensity)
    return {
        "raw_agents": max_agents_cap,
        "achieved_sl": round(sl, 4),
        "achieved_occupancy": round(occ, 4),
        "intensity": round(intensity, 3),
    }


def scheduled_agents(raw_agents: float, shrinkage: float) -> float:
    """Scheduled Agents = Raw Agents / (1 - Shrinkage)."""
    if shrinkage >= 1:
        return float("inf")
    return raw_agents / (1 - shrinkage)


def calculate_interval_staffing(
    volume: float,
    aht_seconds: float,
    target_sl: float,
    target_seconds: float,
    max_occupancy: float,
    shrinkage: float,
    interval_seconds: int = INTERVAL_SECONDS,
) -> dict:
    """Full staffing calculation for a single interval."""
    result = required_agents(
        volume, aht_seconds, target_sl, target_seconds, max_occupancy, interval_seconds
    )
    sched = scheduled_agents(result["raw_agents"], shrinkage)
    result["scheduled_agents"] = math.ceil(sched) if math.isfinite(sched) else None
    result["scheduled_agents_exact"] = round(sched, 2) if math.isfinite(sched) else None
    return result


def hourly_psl_grid(
    timestamps: list,
    volumes: list,
    ahts: list,
    target_sl: float,
    target_seconds: float,
    max_occupancy: float,
    shrinkage: float,
    variations: tuple = (-2, -1, 0, 1, 2),
) -> dict:
    """
    Re-derive staffing at true 60-minute granularity (not just averaging two
    30-min agent counts) across an entire forecast horizon, and lay it out as
    hour-of-day rows x date columns — the PSL view. Each cell carries the
    achieved Service Level for every headcount variation so the frontend can
    switch scenarios instantly with no extra request.
    """
    buckets = {}
    for ts, vol, aht in zip(timestamps, volumes, ahts):
        key = (ts.date().isoformat(), ts.hour)
        b = buckets.setdefault(key, {"volume": 0.0, "vol_aht_sum": 0.0})
        b["volume"] += vol
        b["vol_aht_sum"] += vol * aht

    dates = sorted({k[0] for k in buckets})
    rows = []
    for hour in range(24):
        cells = []
        for d in dates:
            b = buckets.get((d, hour))
            if b is None:
                cells.append({"date": d, "volume": 0, "scheduled_agents": 0, "variations": {}})
                continue
            vol = b["volume"]
            aht = (b["vol_aht_sum"] / vol) if vol > 0 else 0.0
            staffing = calculate_interval_staffing(
                volume=vol,
                aht_seconds=aht,
                target_sl=target_sl,
                target_seconds=target_seconds,
                max_occupancy=max_occupancy,
                shrinkage=shrinkage,
                interval_seconds=3600,
            )
            base_sched = staffing["scheduled_agents"] or 0
            variation_row = psl_heatmap_row(
                volume=vol,
                aht_seconds=aht,
                base_scheduled_agents=base_sched,
                shrinkage=shrinkage,
                target_seconds=target_seconds,
                variations=variations,
                interval_seconds=3600,
            )
            cells.append(
                {
                    "date": d,
                    "volume": round(vol, 1),
                    "scheduled_agents": base_sched,
                    "variations": variation_row,
                }
            )
        rows.append({"hour_label": f"{hour:02d}:00", "cells": cells})

    return {"dates": dates, "rows": rows}


def psl_heatmap_row(
    volume: float,
    aht_seconds: float,
    base_scheduled_agents: int,
    shrinkage: float,
    target_seconds: float,
    variations: tuple = (-2, -1, 0, 1, 2),
    interval_seconds: int = INTERVAL_SECONDS,
) -> dict:
    """
    For a single interval, compute achieved Service Level for base_scheduled_agents
    plus/minus a set of headcount variations, converting scheduled agents back to
    "raw" (on-phone) agents by applying shrinkage in reverse.
    """
    intensity = traffic_intensity(volume, aht_seconds, interval_seconds)
    row = {}
    for delta in variations:
        sched = max(base_scheduled_agents + delta, 0)
        raw_equiv = sched * (1 - shrinkage)
        raw_equiv_int = max(0, round(raw_equiv))
        sl = service_level(raw_equiv_int, intensity, aht_seconds, target_seconds) if raw_equiv_int > 0 else 0.0
        row[str(delta)] = {
            "scheduled_agents": sched,
            "achieved_sl": round(sl, 4),
        }
    return row
