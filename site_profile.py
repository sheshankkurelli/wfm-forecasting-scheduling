"""
Site Operating-Hours Profile
Per-day-of-week production hours + standard shift length, used to (a) bound
FTE calculations to when the site is actually open and (b) pick the shift
length the roster generator builds around. Different sites run different
hours, so this is exposed as an editable profile rather than a hardcoded
constant — stored one-per-browser-session (no multi-tenant DB here; swap
profiles by re-saving if you're switching between sites).
"""

from datetime import date, datetime

DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DEFAULT_PROFILE = {
    day: {"operating_start": "08:00", "operating_end": "20:00", "shift_hours": 8.0} for day in DAYS_OF_WEEK
}
# Weekends default to a shorter production window / shorter shift, a common
# real-world pattern — still fully editable from the Site Hours tab.
DEFAULT_PROFILE["Saturday"] = {"operating_start": "09:00", "operating_end": "17:00", "shift_hours": 8.0}
DEFAULT_PROFILE["Sunday"] = {"operating_start": "09:00", "operating_end": "17:00", "shift_hours": 8.0}


def weekday_name(ts) -> str:
    return DAYS_OF_WEEK[ts.weekday()]


def _parse_hhmm(value: str):
    h, m = value.split(":")
    h, m = int(h), int(m)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"'{value}' is not a valid HH:MM time.")
    return h, m


def validate_profile(raw: dict) -> dict:
    """Validate & normalize a user-submitted profile, filling any gaps from the default."""
    if not isinstance(raw, dict):
        raise ValueError("Profile payload must be an object keyed by day of week.")

    cleaned = {}
    for day in DAYS_OF_WEEK:
        entry = raw.get(day) or {}
        start = entry.get("operating_start", DEFAULT_PROFILE[day]["operating_start"])
        end = entry.get("operating_end", DEFAULT_PROFILE[day]["operating_end"])
        shift_hours = entry.get("shift_hours", DEFAULT_PROFILE[day]["shift_hours"])

        start_h, start_m = _parse_hhmm(start)
        end_h, end_m = _parse_hhmm(end)
        if (end_h, end_m) <= (start_h, start_m):
            raise ValueError(f"{day}: operating end must be after operating start.")

        try:
            shift_hours = float(shift_hours)
        except (TypeError, ValueError):
            raise ValueError(f"{day}: shift hours must be a number.")
        if not (1 <= shift_hours <= 12):
            raise ValueError(f"{day}: shift hours must be between 1 and 12 (got {shift_hours}).")

        operating_minutes = (end_h * 60 + end_m) - (start_h * 60 + start_m)
        if shift_hours * 60 > operating_minutes:
            raise ValueError(
                f"{day}: a {shift_hours}h shift doesn't fit inside the "
                f"{start:0>5}-{end:0>5} operating window."
            )

        cleaned[day] = {
            "operating_start": f"{start_h:02d}:{start_m:02d}",
            "operating_end": f"{end_h:02d}:{end_m:02d}",
            "shift_hours": round(shift_hours, 2),
        }
    return cleaned


def is_within_operating_hours(ts, profile: dict) -> bool:
    entry = profile.get(weekday_name(ts), DEFAULT_PROFILE[weekday_name(ts)])
    start_h, start_m = _parse_hhmm(entry["operating_start"])
    end_h, end_m = _parse_hhmm(entry["operating_end"])
    minute_of_day = ts.hour * 60 + ts.minute
    return (start_h * 60 + start_m) <= minute_of_day < (end_h * 60 + end_m)


def shift_hours_for(ts, profile: dict) -> float:
    return profile.get(weekday_name(ts), DEFAULT_PROFILE[weekday_name(ts)])["shift_hours"]


# ---------------------------------------------------------------------------
# FTE rollup
# ---------------------------------------------------------------------------
def compute_fte_rollup(intervals: list, profile: dict, interval_minutes: int = 30) -> dict:
    """
    intervals: list of dicts with 'timestamp' (datetime) and 'scheduled_agents'
               spanning the whole forecasted horizon (not just one day).

    Day FTE = that day's total required agent-hours (clipped to the site's
    operating hours) / that weekday's configured shift length. Week/period
    FTE divide the same way over totals, so a day with a shorter shift (e.g.
    a half-day Saturday) is correctly weighted rather than just averaged.
    """
    daily = {}
    for iv in intervals:
        ts = iv["timestamp"]
        date_key = ts.date().isoformat()
        if date_key not in daily:
            daily[date_key] = {
                "agent_hours": 0.0,
                "shift_hours": shift_hours_for(ts, profile),
                "weekday": weekday_name(ts),
            }
        if is_within_operating_hours(ts, profile):
            daily[date_key]["agent_hours"] += (iv.get("scheduled_agents") or 0) * (interval_minutes / 60.0)

    ordered_dates = sorted(daily.keys())
    daily_list = []
    for d in ordered_dates:
        entry = daily[d]
        fte = entry["agent_hours"] / entry["shift_hours"] if entry["shift_hours"] > 0 else 0.0
        daily_list.append(
            {
                "date": d,
                "weekday": entry["weekday"],
                "agent_hours": round(entry["agent_hours"], 1),
                "shift_hours": entry["shift_hours"],
                "fte": round(fte, 2),
            }
        )

    weekly_list = []
    for i in range(0, len(daily_list), 7):
        chunk = daily_list[i : i + 7]
        total_hours = sum(c["agent_hours"] for c in chunk)
        total_standard = sum(c["shift_hours"] for c in chunk)
        fte = total_hours / total_standard if total_standard > 0 else 0.0
        weekly_list.append(
            {
                "label": f"{chunk[0]['date']} → {chunk[-1]['date']}",
                "agent_hours": round(total_hours, 1),
                "fte": round(fte, 2),
            }
        )

    total_hours = sum(c["agent_hours"] for c in daily_list)
    total_standard = sum(c["shift_hours"] for c in daily_list)
    period_fte = round(total_hours / total_standard, 2) if total_standard > 0 else 0.0

    return {
        "daily": daily_list,
        "weekly": weekly_list,
        "period_total": {"agent_hours": round(total_hours, 1), "fte": period_fte, "days": len(daily_list)},
    }
