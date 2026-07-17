"""
WFM Forecasting & Scheduling Web Application
Main Flask entry point. Wires together the synthetic/uploaded historical
dataset, the forecasting engine (forecasting.py), and the Erlang C
scheduling engine (erlang_c.py) behind a small JSON API consumed by the
Tailwind + Chart.js frontend in templates/.
"""

import os
import traceback
from datetime import datetime, timedelta

import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

import erlang_c
import forecasting
import roster
import site_profile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "historical_data.csv")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

REQUIRED_COLUMNS = {"timestamp", "channel", "volume", "actual_aht"}
VALID_CHANNELS = {"Calls", "Chat", "Email"}

app = Flask(__name__)
app.secret_key = os.environ.get("WFM_SECRET_KEY", "dev-secret-key-change-in-production")

# Simple in-process cache so we don't re-read/parse the CSV on every request.
_DATA_CACHE = {"path": None, "mtime": None, "df": None}


def get_active_data_path() -> str:
    path = session.get("data_path")
    if path and os.path.exists(path):
        return path
    return DEFAULT_DATA_PATH


def load_dataframe(path: str) -> pd.DataFrame:
    mtime = os.path.getmtime(path)
    if _DATA_CACHE["path"] == path and _DATA_CACHE["mtime"] == mtime:
        return _DATA_CACHE["df"]

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df["actual_aht"] = pd.to_numeric(df["actual_aht"], errors="coerce")
    df = df.dropna(subset=["timestamp", "channel", "actual_aht"])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    _DATA_CACHE.update({"path": path, "mtime": mtime, "df": df})
    return df


def get_active_dataframe() -> pd.DataFrame:
    return load_dataframe(get_active_data_path())


def data_summary(df: pd.DataFrame) -> dict:
    ts = pd.to_datetime(df["timestamp"])
    channels = sorted(c for c in df["channel"].unique() if c in VALID_CHANNELS)
    if not channels:
        channels = sorted(df["channel"].unique().tolist())
    return {
        "min_date": ts.min().strftime("%Y-%m-%d"),
        "max_date": ts.max().strftime("%Y-%m-%d"),
        "channels": channels,
        "row_count": int(len(df)),
    }


def resolve_horizon(horizon: str, custom_start: str, custom_end: str, df: pd.DataFrame):
    """Translate a horizon selector (week/month/custom) into concrete start/end dates."""
    last_date = pd.to_datetime(df["timestamp"]).max().normalize()
    forecast_start = (last_date + timedelta(days=1)).date()

    if horizon == "week":
        start = forecast_start
        end = start + timedelta(days=6)
    elif horizon == "month":
        start = forecast_start
        end = start + timedelta(days=29)
    elif horizon == "custom":
        if not custom_start or not custom_end:
            raise ValueError("Custom range requires both start_date and end_date.")
        start = pd.to_datetime(custom_start).date()
        end = pd.to_datetime(custom_end).date()
        if end < start:
            raise ValueError("end_date must be on or after start_date.")
        if (end - start).days > 90:
            raise ValueError("Custom range cannot exceed 90 days.")
    else:
        raise ValueError(f"Unknown horizon type: {horizon}")

    return start, end


def get_active_site_profile() -> dict:
    stored = session.get("site_profile")
    if stored:
        return stored
    return site_profile.DEFAULT_PROFILE


ERLANG_C_INFO = {
    "name": "Erlang C",
    "description": (
        "Staffing is solved with the Erlang C queuing formula: for each interval, "
        "traffic intensity A = (Volume x AHT) / interval length, and the minimum "
        "agent count N is found such that the probability of waiting (Pc) yields "
        "a Service Level >= target within the target answer time, without pushing "
        "occupancy above the configured maximum."
    ),
}


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():
    try:
        df = get_active_dataframe()
        summary = data_summary(df)
        error = None
    except Exception as exc:
        summary = {"min_date": "", "max_date": "", "channels": sorted(VALID_CHANNELS), "row_count": 0}
        error = str(exc)

    return render_template(
        "dashboard.html",
        summary=summary,
        models=forecasting.MODEL_LABELS,
        data_error=error,
        using_upload=bool(session.get("data_path")),
    )


@app.route("/scheduling")
def scheduling():
    try:
        df = get_active_dataframe()
        summary = data_summary(df)
        error = None
    except Exception as exc:
        summary = {"min_date": "", "max_date": "", "channels": sorted(VALID_CHANNELS), "row_count": 0}
        error = str(exc)

    return render_template(
        "scheduling.html",
        summary=summary,
        models=forecasting.MODEL_LABELS,
        data_error=error,
        using_upload=bool(session.get("data_path")),
    )


# ---------------------------------------------------------------------------
# Data upload / reset
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def upload_data():
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"success": False, "error": "File must be a .csv"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)

    try:
        df = load_dataframe(save_path)
        summary = data_summary(df)
    except Exception as exc:
        if os.path.exists(save_path):
            os.remove(save_path)
        return jsonify({"success": False, "error": f"Invalid file: {exc}"}), 400

    session["data_path"] = save_path
    return jsonify({"success": True, "summary": summary})


@app.route("/api/reset-data", methods=["POST"])
def reset_data():
    session.pop("data_path", None)
    df = get_active_dataframe()
    return jsonify({"success": True, "summary": data_summary(df)})


# ---------------------------------------------------------------------------
# Forecasting API
# ---------------------------------------------------------------------------
@app.route("/api/forecast", methods=["POST"])
def api_forecast():
    payload = request.get_json(force=True, silent=True) or {}
    channel = payload.get("channel", "Calls")
    model_name = payload.get("model", "prophet")
    horizon = payload.get("horizon", "week")
    custom_start = payload.get("start_date")
    custom_end = payload.get("end_date")

    try:
        df = get_active_dataframe()
        start, end = resolve_horizon(horizon, custom_start, custom_end, df)
        result = forecasting.generate_forecast(df, channel, model_name, start, end)

        volumes = result["volume_forecast"]
        ahts = result["aht_forecast"]
        peak_vol_idx = max(range(len(volumes)), key=lambda i: volumes[i]) if volumes else None
        peak_aht_idx = max(range(len(ahts)), key=lambda i: ahts[i]) if ahts else None

        result["kpis"] = {
            "total_volume": round(sum(volumes), 1),
            "peak_interval_volume": volumes[peak_vol_idx] if peak_vol_idx is not None else 0,
            "peak_interval_volume_time": result["forecast_index"][peak_vol_idx] if peak_vol_idx is not None else None,
            "peak_interval_aht": ahts[peak_aht_idx] if peak_aht_idx is not None else 0,
            "peak_interval_aht_time": result["forecast_index"][peak_aht_idx] if peak_aht_idx is not None else None,
            "avg_aht": round(sum(ahts) / len(ahts), 1) if ahts else 0,
        }
        result["start_date"] = str(start)
        result["end_date"] = str(end)
        return jsonify({"success": True, "data": result})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    """
    Historicals (training) is a custom user-picked range. Actuals to score
    against is always the week (horizon='week') or month (horizon='month')
    immediately following the end of that range — never the tail of the
    dataset, so you can pick any historicals window that still has enough
    real actuals after it.
    """
    payload = request.get_json(force=True, silent=True) or {}
    channel = payload.get("channel", "Calls")
    horizon = payload.get("horizon", "week")
    train_start = payload.get("train_start")
    train_end = payload.get("train_end")

    if not train_start or not train_end:
        return jsonify({"success": False, "error": "Both train_start and train_end are required."}), 400

    try:
        df = get_active_dataframe()
        train_start_date = pd.to_datetime(train_start).date()
        train_end_date = pd.to_datetime(train_end).date()

        if (train_end_date - train_start_date).days > 365:
            return jsonify({"success": False, "error": "Historicals range cannot exceed 365 days."}), 400

        result = forecasting.run_backtest(df, channel, train_start_date, train_end_date, horizon)
        return jsonify({"success": True, "data": result})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 400


# ---------------------------------------------------------------------------
# Site operating-hours profile
# ---------------------------------------------------------------------------
@app.route("/api/site-profile", methods=["GET"])
def get_site_profile():
    return jsonify({"success": True, "profile": get_active_site_profile(), "days_of_week": site_profile.DAYS_OF_WEEK})


@app.route("/api/site-profile", methods=["POST"])
def save_site_profile():
    payload = request.get_json(force=True, silent=True) or {}
    try:
        cleaned = site_profile.validate_profile(payload)
        session["site_profile"] = cleaned
        return jsonify({"success": True, "profile": cleaned})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


# ---------------------------------------------------------------------------
# Scheduling / Erlang C API
# ---------------------------------------------------------------------------
def _compute_intervals(df, channel, model_name, start, end, target_sl, target_seconds, max_occupancy, shrinkage, manual_aht_seconds):
    """Shared by /api/schedule and /api/generate-schedule: forecast + per-interval
    Erlang C staffing across the whole requested horizon."""
    fc = forecasting.generate_forecast(df, channel, model_name, start, end)

    timestamps = [datetime.strptime(t, "%Y-%m-%d %H:%M") for t in fc["forecast_index"]]
    volumes = fc["volume_forecast"]
    if manual_aht_seconds and manual_aht_seconds > 0:
        ahts = [manual_aht_seconds] * len(timestamps)
    else:
        ahts = fc["aht_forecast"]

    intervals = []
    for ts, vol, aht in zip(timestamps, volumes, ahts):
        staffing = erlang_c.calculate_interval_staffing(
            volume=vol,
            aht_seconds=aht,
            target_sl=target_sl,
            target_seconds=target_seconds,
            max_occupancy=max_occupancy,
            shrinkage=shrinkage,
        )
        intervals.append(
            {
                "timestamp_obj": ts,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
                "time_label": ts.strftime("%H:%M"),
                "day": ts.strftime("%Y-%m-%d"),
                "volume": vol,
                "aht": aht,
                **staffing,
            }
        )
    return fc, timestamps, volumes, ahts, intervals


@app.route("/api/schedule", methods=["POST"])
def api_schedule():
    payload = request.get_json(force=True, silent=True) or {}
    channel = payload.get("channel", "Calls")
    model_name = payload.get("model", "prophet")
    horizon = payload.get("horizon", "week")
    custom_start = payload.get("start_date")
    custom_end = payload.get("end_date")
    selected_day = payload.get("selected_day")
    manual_aht_seconds = payload.get("manual_aht_seconds")

    target_sl = float(payload.get("target_sl", 80)) / 100.0
    target_seconds = float(payload.get("target_seconds", 20))
    max_occupancy = float(payload.get("max_occupancy", 85)) / 100.0
    shrinkage = float(payload.get("shrinkage", 30)) / 100.0

    if not (0 < target_sl <= 1):
        return jsonify({"success": False, "error": "Target service level must be between 1 and 100."}), 400
    if not (0 < max_occupancy <= 1):
        return jsonify({"success": False, "error": "Max occupancy must be between 1 and 100."}), 400
    if not (0 <= shrinkage < 1):
        return jsonify({"success": False, "error": "Shrinkage must be between 0 and 99."}), 400
    if manual_aht_seconds is not None:
        try:
            manual_aht_seconds = float(manual_aht_seconds) if manual_aht_seconds != "" else None
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Manual AHT must be a number of seconds."}), 400
        if manual_aht_seconds is not None and not (1 <= manual_aht_seconds <= 7200):
            return jsonify({"success": False, "error": "Manual AHT must be between 1 and 7200 seconds."}), 400

    try:
        df = get_active_dataframe()
        start, end = resolve_horizon(horizon, custom_start, custom_end, df)
        fc, timestamps, volumes, ahts, intervals = _compute_intervals(
            df, channel, model_name, start, end, target_sl, target_seconds, max_occupancy, shrinkage, manual_aht_seconds
        )

        available_days = sorted({i["day"] for i in intervals})
        if not selected_day or selected_day not in available_days:
            selected_day = available_days[0]

        day_intervals = [{k: v for k, v in i.items() if k != "timestamp_obj"} for i in intervals if i["day"] == selected_day]

        total_scheduled = sum(i["scheduled_agents"] or 0 for i in intervals) / max(len(intervals), 1)
        peak_agents_row = max(intervals, key=lambda i: i["scheduled_agents"] or 0) if intervals else None
        total_demand = sum(i["volume"] for i in day_intervals)

        profile = get_active_site_profile()
        fte_input = [{"timestamp": i["timestamp_obj"], "scheduled_agents": i["scheduled_agents"]} for i in intervals]
        fte = site_profile.compute_fte_rollup(fte_input, profile)

        psl = erlang_c.hourly_psl_grid(
            timestamps=timestamps,
            volumes=volumes,
            ahts=ahts,
            target_sl=target_sl,
            target_seconds=target_seconds,
            max_occupancy=max_occupancy,
            shrinkage=shrinkage,
        )

        return jsonify(
            {
                "success": True,
                "data": {
                    "channel": channel,
                    "model_label": fc["model_label"],
                    "available_days": available_days,
                    "selected_day": selected_day,
                    "day_intervals": day_intervals,
                    "day_total_demand": round(total_demand, 1),
                    "psl": psl,
                    "fte": fte,
                    "erlang_c_info": ERLANG_C_INFO,
                    "manual_aht_seconds": manual_aht_seconds,
                    "summary": {
                        "avg_scheduled_agents": round(total_scheduled, 1),
                        "peak_scheduled_agents": peak_agents_row["scheduled_agents"] if peak_agents_row else 0,
                        "peak_time": peak_agents_row["timestamp"] if peak_agents_row else None,
                        "target_sl": target_sl,
                        "target_seconds": target_seconds,
                        "max_occupancy": max_occupancy,
                        "shrinkage": shrinkage,
                    },
                    "start_date": str(start),
                    "end_date": str(end),
                },
            }
        )
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/generate-schedule", methods=["POST"])
def api_generate_schedule():
    """Build a shift roster (blank slots + break placement) that covers the
    required-agents curve for a single selected day."""
    payload = request.get_json(force=True, silent=True) or {}
    channel = payload.get("channel", "Calls")
    model_name = payload.get("model", "prophet")
    horizon = payload.get("horizon", "week")
    custom_start = payload.get("start_date")
    custom_end = payload.get("end_date")
    selected_day = payload.get("selected_day")
    manual_aht_seconds = payload.get("manual_aht_seconds")
    shift_hours_override = payload.get("shift_hours")

    target_sl = float(payload.get("target_sl", 80)) / 100.0
    target_seconds = float(payload.get("target_seconds", 20))
    max_occupancy = float(payload.get("max_occupancy", 85)) / 100.0
    shrinkage = float(payload.get("shrinkage", 30)) / 100.0

    try:
        if manual_aht_seconds not in (None, ""):
            manual_aht_seconds = float(manual_aht_seconds)
        else:
            manual_aht_seconds = None

        df = get_active_dataframe()
        start, end = resolve_horizon(horizon, custom_start, custom_end, df)
        fc, timestamps, volumes, ahts, intervals = _compute_intervals(
            df, channel, model_name, start, end, target_sl, target_seconds, max_occupancy, shrinkage, manual_aht_seconds
        )

        available_days = sorted({i["day"] for i in intervals})
        if not selected_day or selected_day not in available_days:
            selected_day = available_days[0]
        day_intervals = [i for i in intervals if i["day"] == selected_day]

        profile = get_active_site_profile()
        if shift_hours_override:
            shift_hours = float(shift_hours_override)
            if not (1 <= shift_hours <= 12):
                return jsonify({"success": False, "error": "Shift hours must be between 1 and 12."}), 400
        else:
            shift_hours = site_profile.shift_hours_for(day_intervals[0]["timestamp_obj"], profile)

        # Zero out requirement outside the site's configured operating hours so
        # the roster doesn't anchor "phantom" shifts to cover trace overnight
        # volume the site isn't even staffed to take, and bound where shifts
        # can start/end to the same window so a peak near closing doesn't
        # produce a shift that runs past close.
        within_hours = [site_profile.is_within_operating_hours(i["timestamp_obj"], profile) for i in day_intervals]
        open_indices = [idx for idx, within in enumerate(within_hours) if within]
        min_start_idx = open_indices[0] if open_indices else 0
        max_end_idx = (open_indices[-1] + 1) if open_indices else len(day_intervals)

        roster_intervals = [
            {"timestamp": i["timestamp_obj"], "required_agents": (i["scheduled_agents"] or 0) if within else 0}
            for i, within in zip(day_intervals, within_hours)
        ]
        result = roster.generate_shift_roster(
            roster_intervals, shift_hours=shift_hours, interval_minutes=30,
            min_start_idx=min_start_idx, max_end_idx=max_end_idx,
        )
        result["selected_day"] = selected_day
        result["available_days"] = available_days
        result["channel"] = channel
        result["shift_hours_used"] = shift_hours
        result["operating_hours"] = profile.get(site_profile.weekday_name(day_intervals[0]["timestamp_obj"]))

        return jsonify({"success": True, "data": result})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 400


if __name__ == "__main__":
    if not os.path.exists(DEFAULT_DATA_PATH):
        print("historical_data.csv not found — run `python generate_data.py` first.")
    app.run(debug=True, host="127.0.0.1", port=5000, threaded=True)
