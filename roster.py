"""
Shift Roster Generator
Given the scheduled-agent requirement curve for a single day (the output of
the Erlang C staffing calc in erlang_c.py), builds a set of full-length agent
shifts — "blank slots", not assigned to named people — that cover that
requirement curve, then places the standard break pattern (two 15-minute
breaks + one 30-minute break) inside each shift.

Coverage is solved as a genuine integer program: minimize the total number of
shifts subject to covering every interval's required headcount, over the set
of every feasible shift start time. The problem is always small (one day,
<=48 intervals, at most a few dozen feasible start times), so an exact MILP
solve via scipy is instant and avoids the systematic over-staffing simple
greedy covering heuristics produce on wide demand plateaus. A simple greedy
is kept as a fallback in the rare case the solver is unavailable or fails.
"""

from datetime import timedelta

import numpy as np


def _snap_to_15(minutes: float) -> int:
    return int(round(minutes / 15.0) * 15)


def _place_breaks(duration_minutes: int) -> dict:
    """Two 15-min breaks + one 30-min break at roughly the 25% / 50% / 75%
    marks of the shift, snapped to the 15-minute grid and kept clear of the
    first/last stretch of the shift."""
    buffer = max(30, min(60, duration_minutes // 4))
    break1 = max(buffer, _snap_to_15(duration_minutes * 0.25))
    lunch = max(break1 + 45, _snap_to_15(duration_minutes * 0.50))
    break2 = max(lunch + 45, _snap_to_15(duration_minutes * 0.75))
    break2 = min(break2, duration_minutes - buffer)
    lunch = min(lunch, break2 - 45)
    break1 = min(break1, max(lunch - 45, buffer))
    return {"break1_offset": break1, "lunch_offset": lunch, "break2_offset": break2}


def _solve_min_shift_cover(required: list, candidate_starts: list, shift_length_intervals: int, n: int) -> list:
    """
    Minimize total shift count subject to: for every interval i, the number
    of shifts whose span includes i is >= required[i]. One integer variable
    per candidate start time (how many shifts to place there); the coverage
    constraint matrix is 0/1 (does that candidate's span include interval i).
    """
    if not candidate_starts or max(required, default=0) == 0:
        return [0] * len(candidate_starts)

    try:
        from scipy.optimize import Bounds, LinearConstraint, milp

        num_vars = len(candidate_starts)
        coverage_matrix = np.zeros((n, num_vars))
        for k, s in enumerate(candidate_starts):
            e = min(s + shift_length_intervals, n)
            coverage_matrix[s:e, k] = 1

        result = milp(
            c=np.ones(num_vars),
            constraints=LinearConstraint(coverage_matrix, lb=np.array(required, dtype=float), ub=np.inf),
            bounds=Bounds(lb=0, ub=np.inf),
            integrality=np.ones(num_vars),
        )
        if result.success:
            return [int(round(v)) for v in result.x]
    except Exception:
        pass  # fall through to the greedy heuristic below

    # Fallback: maximum-coverage greedy (used only if scipy's MILP solver is
    # unavailable or fails to converge — not the primary path).
    coverage = [0] * n
    counts = [0] * len(candidate_starts)
    for _round in range(2000):
        deficits = [required[i] - coverage[i] for i in range(n)]
        if max(deficits, default=0) <= 0:
            break
        best_idx, best_score = 0, -1
        for k, s in enumerate(candidate_starts):
            e = min(s + shift_length_intervals, n)
            score = sum(d for d in deficits[s:e] if d > 0)
            if score > best_score:
                best_idx, best_score = k, score
        s = candidate_starts[best_idx]
        e = min(s + shift_length_intervals, n)
        for j in range(s, e):
            coverage[j] += 1
        counts[best_idx] += 1
    return counts


def generate_shift_roster(
    intervals: list,
    shift_hours: float,
    interval_minutes: int = 30,
    min_start_idx: int = None,
    max_end_idx: int = None,
) -> dict:
    """
    intervals: list of dicts sorted by time, each with a 'timestamp' (datetime)
               and 'required_agents' (number), for a single day.
    min_start_idx / max_end_idx: restrict shifts to start no earlier than
    min_start_idx and end no later than max_end_idx (e.g. the site's
    operating window) — otherwise a peak near closing time can produce a
    shift that runs past close just to fit a full shift length in.
    """
    n = len(intervals)
    if n == 0:
        return {"shifts": [], "coverage": [], "required": [], "total_slots": 0, "total_paid_hours": 0.0}

    min_start_idx = 0 if min_start_idx is None else max(0, min_start_idx)
    max_end_idx = n if max_end_idx is None else min(n, max_end_idx)

    shift_length_intervals = max(1, round(shift_hours * 60 / interval_minutes))
    required = [max(0, int(round(iv.get("required_agents", 0)))) for iv in intervals]

    if max_end_idx - min_start_idx >= shift_length_intervals:
        candidate_starts = list(range(min_start_idx, max_end_idx - shift_length_intervals + 1))
    else:
        # The operating window itself is shorter than one shift — only one
        # placement is possible, anchored at open (it'll run past close).
        candidate_starts = [min_start_idx]

    counts = _solve_min_shift_cover(required, candidate_starts, shift_length_intervals, n)

    coverage = [0] * n
    shifts = []
    for start, count in zip(candidate_starts, counts):
        end = min(start + shift_length_intervals, n)
        duration_minutes = (end - start) * interval_minutes
        breaks = _place_breaks(duration_minutes)
        start_ts = intervals[start]["timestamp"]
        end_ts = intervals[end - 1]["timestamp"] + timedelta(minutes=interval_minutes)
        for _ in range(count):
            for j in range(start, end):
                coverage[j] += 1
            shifts.append(
                {
                    "slot": len(shifts) + 1,
                    "shift_start": start_ts.strftime("%H:%M"),
                    "shift_end": end_ts.strftime("%H:%M"),
                    "duration_hours": round(duration_minutes / 60, 2),
                    "break_1": (start_ts + timedelta(minutes=breaks["break1_offset"])).strftime("%H:%M"),
                    "lunch_break": (start_ts + timedelta(minutes=breaks["lunch_offset"])).strftime("%H:%M"),
                    "break_2": (start_ts + timedelta(minutes=breaks["break2_offset"])).strftime("%H:%M"),
                }
            )
    shifts.sort(key=lambda s: s["shift_start"])
    for idx, s in enumerate(shifts, start=1):
        s["slot"] = idx

    total_paid_hours = sum(s["duration_hours"] for s in shifts)
    overstaffed = sum(max(0, c - r) for c, r in zip(coverage, required))

    return {
        "shifts": shifts,
        "coverage": coverage,
        "required": required,
        "total_slots": len(shifts),
        "total_paid_hours": round(total_paid_hours, 1),
        "shift_length_hours": shift_hours,
        "overstaffed_agent_intervals": overstaffed,
    }
