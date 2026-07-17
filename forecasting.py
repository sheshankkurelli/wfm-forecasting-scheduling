"""
Forecasting Engine
Implements interval-level (30-minute) volume forecasting using five models:
ARIMA, SARIMA, Prophet, Random Forest, and XGBoost. Also provides a
lightweight seasonal-average AHT forecaster and a backtesting harness that
compares all five models on a historical hold-out window (MAPE / RMSE).
"""

import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

INTERVALS_PER_DAY = 48
FREQ = "30min"

# ---------------------------------------------------------------------------
# Windows/Prophet on this machine ships a prebuilt cmdstan binary whose Stan
# TBB dependency isn't discoverable via the default DLL search path unless it
# sits next to the executable. Self-heal it once at import time so a fresh
# `pip install -r requirements.txt` keeps working without manual steps.
# ---------------------------------------------------------------------------
def _fix_prophet_windows_dll():
    if os.name != "nt":
        return
    try:
        import prophet

        stan_model_dir = os.path.join(os.path.dirname(prophet.__file__), "stan_model")
        target_dll = os.path.join(stan_model_dir, "tbb.dll")
        if os.path.exists(target_dll):
            return
        for root, _dirs, files in os.walk(stan_model_dir):
            if "tbb.dll" in files:
                import shutil

                shutil.copy(os.path.join(root, "tbb.dll"), target_dll)
                break
    except Exception:
        pass  # Prophet will surface its own error if fitting fails


_fix_prophet_windows_dll()


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------
def prepare_series(df: pd.DataFrame, channel: str, target_col: str = "volume") -> pd.Series:
    """Return a continuous, gap-filled interval-level series for a channel."""
    sub = df[df["channel"] == channel].copy()
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])
    sub = sub.sort_values("timestamp").drop_duplicates(subset="timestamp")
    sub = sub.set_index("timestamp")[target_col]

    if len(sub) == 0:
        return sub

    full_index = pd.date_range(sub.index.min(), sub.index.max(), freq=FREQ)
    sub = sub.reindex(full_index)
    if target_col == "volume":
        sub = sub.fillna(0)
    else:
        sub = sub.interpolate(limit_direction="both")
    sub.index.name = "timestamp"
    return sub


def make_future_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Interval-level (30-min) index spanning [start, end] inclusive of end's day."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() + pd.Timedelta(hours=23, minutes=30)
    return pd.date_range(start, end, freq=FREQ)


def _recent_window(series: pd.Series, days: int) -> pd.Series:
    if len(series) == 0:
        return series
    cutoff = series.index.max() - pd.Timedelta(days=days)
    return series[series.index >= cutoff]


# ---------------------------------------------------------------------------
# AHT forecasting (lightweight seasonal average — AHT is far less volatile
# than volume, so a robust interval-of-week average is standard WFM practice
# and keeps compute bounded regardless of which volume model is selected).
# ---------------------------------------------------------------------------
def forecast_aht(df: pd.DataFrame, channel: str, future_index: pd.DatetimeIndex) -> pd.Series:
    series = prepare_series(df, channel, "actual_aht")
    if len(series) == 0:
        return pd.Series(300.0, index=future_index)

    profile = series.groupby([series.index.dayofweek, series.index.hour, series.index.minute]).mean()
    overall_mean = series.mean()

    values = []
    for ts in future_index:
        key = (ts.dayofweek, ts.hour, ts.minute)
        values.append(profile.get(key, overall_mean))
    return pd.Series(values, index=future_index)


# ---------------------------------------------------------------------------
# Feature engineering shared by the ML models (Random Forest / XGBoost)
# ---------------------------------------------------------------------------
def _build_time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    minute_of_day = index.hour * 60 + index.minute
    dow = index.dayofweek
    feats = pd.DataFrame(index=index)
    feats["minute_of_day"] = minute_of_day
    feats["dow"] = dow
    feats["is_weekend"] = (dow >= 5).astype(int)
    feats["day_of_year"] = index.dayofyear
    feats["hour_sin"] = np.sin(2 * np.pi * minute_of_day / (24 * 60))
    feats["hour_cos"] = np.cos(2 * np.pi * minute_of_day / (24 * 60))
    feats["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    feats["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    feats["doy_sin"] = np.sin(2 * np.pi * index.dayofyear / 365)
    feats["doy_cos"] = np.cos(2 * np.pi * index.dayofyear / 365)
    return feats


LAG_STEPS = (INTERVALS_PER_DAY, INTERVALS_PER_DAY * 7)  # 1 day, 1 week
ROLL_WINDOW = INTERVALS_PER_DAY


def _build_training_frame(series: pd.Series) -> pd.DataFrame:
    feats = _build_time_features(series.index)
    feats["y"] = series.values
    for lag in LAG_STEPS:
        feats[f"lag_{lag}"] = series.shift(lag).values
    feats["roll_mean"] = series.shift(1).rolling(ROLL_WINDOW).mean().values
    return feats.dropna()


def _fit_tree_model(model_cls, series: pd.Series, future_index: pd.DatetimeIndex, **kwargs) -> pd.Series:
    train_frame = _build_training_frame(series)
    feature_cols = [c for c in train_frame.columns if c != "y"]
    model = model_cls(**kwargs)
    model.fit(train_frame[feature_cols], train_frame["y"])

    # Recursive multi-step forecast: extend the working series with each
    # prediction so subsequent lag/rolling features can be computed.
    working = series.copy()
    predictions = []
    for ts in future_index:
        row_index = pd.DatetimeIndex([ts])
        row = _build_time_features(row_index)
        for lag in LAG_STEPS:
            lag_ts = ts - pd.Timedelta(minutes=30 * lag)
            row[f"lag_{lag}"] = working.get(lag_ts, working.mean())
        window_start = ts - pd.Timedelta(minutes=30 * ROLL_WINDOW)
        window_vals = working[(working.index >= window_start) & (working.index < ts)]
        row["roll_mean"] = window_vals.mean() if len(window_vals) > 0 else working.mean()
        row = row[feature_cols]
        pred = float(model.predict(row)[0])
        pred = max(pred, 0.0)
        predictions.append(pred)
        working.loc[ts] = pred

    return pd.Series(predictions, index=future_index)


def forecast_random_forest(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    from sklearn.ensemble import RandomForestRegressor

    train_series = _recent_window(series, days=180)
    return _fit_tree_model(
        RandomForestRegressor,
        train_series,
        future_index,
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )


def forecast_xgboost(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    from xgboost import XGBRegressor

    train_series = _recent_window(series, days=180)
    return _fit_tree_model(
        XGBRegressor,
        train_series,
        future_index,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    )


# ---------------------------------------------------------------------------
# Statistical models: ARIMA / SARIMA
# ---------------------------------------------------------------------------
def _forecast_from_fitted(fitted, train_series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """
    Shared multi-step extraction for any statsmodels model exposing .forecast(steps).
    Always forecasts through to the far end of future_index, then reindexes onto
    the exact requested (possibly non-contiguous, e.g. custom future range) grid.
    """
    last_ts = train_series.index.max()
    total_steps = int(round((future_index.max() - last_ts) / pd.Timedelta(minutes=30)))
    fc = fitted.forecast(steps=total_steps)
    full_index = pd.date_range(last_ts + pd.Timedelta(minutes=30), periods=total_steps, freq=FREQ)
    fc = pd.Series(np.asarray(fc), index=full_index)
    return fc.reindex(future_index).ffill().fillna(0.0).clip(lower=0)


def forecast_arima(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    train_series = _recent_window(series, days=21)
    # Interval volume is bounded/mean-reverting rather than trending, so no
    # differencing (d=0) with a constant trend keeps multi-step forecasts
    # anchored near the historical mean instead of drifting to/through zero.
    # ARIMA carries no seasonal term, so it's expected to underperform
    # SARIMA/Prophet on this strongly time-of-day-seasonal data.
    model = SARIMAX(
        train_series,
        order=(4, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=50, method="lbfgs")
    return _forecast_from_fitted(fitted, train_series, future_index)


def forecast_sarima(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    train_series = _recent_window(series, days=21)
    model = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, INTERVALS_PER_DAY),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=50, method="lbfgs")
    return _forecast_from_fitted(fitted, train_series, future_index)


# ---------------------------------------------------------------------------
# Moving averages (classic WFM "trailing N-week same-interval" forecasting —
# average history at the matching day-of-week / time-of-day rather than a
# plain sequential trailing window, which would ignore the daily/weekly
# seasonality entirely and never be used in real interval-level WFM planning)
# ---------------------------------------------------------------------------
MA_LOOKBACK_WEEKS = 6


def _seasonal_moving_average(series: pd.Series, future_index: pd.DatetimeIndex, weighted: bool) -> pd.Series:
    working = series.copy()
    overall_mean = series.mean()
    predictions = []
    for ts in future_index:
        vals, weights = [], []
        for k in range(1, MA_LOOKBACK_WEEKS + 1):
            lookup_ts = ts - pd.Timedelta(days=7 * k)
            v = working.get(lookup_ts)
            if v is not None and pd.notna(v):
                vals.append(v)
                weights.append((MA_LOOKBACK_WEEKS - k + 1) if weighted else 1)
        pred = float(np.average(vals, weights=weights)) if vals else float(overall_mean)
        pred = max(pred, 0.0)
        predictions.append(pred)
        working.loc[ts] = pred
    return pd.Series(predictions, index=future_index)


def forecast_sma(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Simple Moving Average: equal-weight mean of the same interval across the last N weeks."""
    return _seasonal_moving_average(series, future_index, weighted=False)


def forecast_wma(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Weighted Moving Average: same lookback as SMA, with linearly recency-weighted terms."""
    return _seasonal_moving_average(series, future_index, weighted=True)


# ---------------------------------------------------------------------------
# Exponential smoothing family (statsmodels Holt-Winters implementation)
# ---------------------------------------------------------------------------
def forecast_ses(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Simple Exponential Smoothing: no trend, no seasonality — a flat continuation
    of the smoothed level. Expected to underperform on this seasonal data; included
    as the textbook baseline the Holt / Holt-Winters variants build on."""
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    train_series = _recent_window(series, days=21)
    model = SimpleExpSmoothing(train_series, initialization_method="estimated")
    fitted = model.fit(optimized=True)
    return _forecast_from_fitted(fitted, train_series, future_index)


def forecast_holt(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Holt's Linear Trend (double exponential smoothing): adds a damped trend
    component on top of SES, still with no seasonal term."""
    from statsmodels.tsa.holtwinters import Holt

    train_series = _recent_window(series, days=21)
    model = Holt(train_series, damped_trend=True, initialization_method="estimated")
    fitted = model.fit(optimized=True)
    return _forecast_from_fitted(fitted, train_series, future_index)


def forecast_holt_winters(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Holt-Winters Triple Exponential Smoothing: level + damped trend + additive
    daily seasonality (period = 48 intervals) — the full classical smoothing model."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    train_series = _recent_window(series, days=28)
    model = ExponentialSmoothing(
        train_series,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=INTERVALS_PER_DAY,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    return _forecast_from_fitted(fitted, train_series, future_index)


# ---------------------------------------------------------------------------
# Prophet
# ---------------------------------------------------------------------------
def forecast_prophet(series: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    from prophet import Prophet

    train_series = _recent_window(series, days=180)
    train_df = pd.DataFrame({"ds": train_series.index, "y": train_series.values})

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        interval_width=0.8,
    )
    model.fit(train_df)

    future_df = pd.DataFrame({"ds": future_index})
    forecast = model.predict(future_df)
    result = pd.Series(forecast["yhat"].values, index=future_index)
    return result.clip(lower=0)


MODEL_REGISTRY = {
    "arima": forecast_arima,
    "sarima": forecast_sarima,
    "prophet": forecast_prophet,
    "random_forest": forecast_random_forest,
    "xgboost": forecast_xgboost,
    "sma": forecast_sma,
    "wma": forecast_wma,
    "ses": forecast_ses,
    "holt": forecast_holt,
    "holt_winters": forecast_holt_winters,
}

MODEL_LABELS = {
    "arima": "ARIMA",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "sma": "Simple Moving Average",
    "wma": "Weighted Moving Average",
    "ses": "Exponential Smoothing (SES)",
    "holt": "Holt's Linear Trend",
    "holt_winters": "Holt-Winters (Triple Exponential Smoothing)",
}


def generate_forecast(df: pd.DataFrame, channel: str, model_name: str, start_date, end_date) -> dict:
    """Produce a volume + AHT forecast for [start_date, end_date] using the given model."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    series = prepare_series(df, channel, "volume")
    if len(series) == 0:
        raise ValueError(f"No historical data available for channel '{channel}'")

    future_index = make_future_index(start_date, end_date)

    t0 = time.time()
    volume_forecast = MODEL_REGISTRY[model_name](series, future_index)
    train_time = time.time() - t0

    volume_forecast = volume_forecast.clip(lower=0).round(1)
    aht_forecast = forecast_aht(df, channel, future_index).round(1)

    history_cutoff = series.index.max() - pd.Timedelta(days=14)
    recent_history = series[series.index >= history_cutoff]

    return {
        "model": model_name,
        "model_label": MODEL_LABELS[model_name],
        "channel": channel,
        "train_time_seconds": round(train_time, 2),
        "forecast_index": [ts.strftime("%Y-%m-%d %H:%M") for ts in future_index],
        "volume_forecast": volume_forecast.tolist(),
        "aht_forecast": aht_forecast.tolist(),
        "history_index": [ts.strftime("%Y-%m-%d %H:%M") for ts in recent_history.index],
        "history_volume": recent_history.round(1).tolist(),
    }


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------
def wmape(actual, predicted) -> float:
    """Weighted MAPE = sum(|actual-predicted|) / sum(actual). Unlike plain MAPE,
    it doesn't blow up on near-zero interval volumes, which is exactly the
    failure mode 30-min interval count data hits constantly."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denom = np.sum(np.abs(actual))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(actual - predicted)) / denom * 100)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def compute_wmape_levels(actual: pd.Series, predicted: pd.Series) -> dict:
    """
    WMAPE rolled up from raw interval-level absolute error to day, week, and
    month totals. This is the standard WFM way of reporting accuracy: interval
    error always looks worst because over/under misses within a day haven't
    had a chance to cancel out yet — rolling up to day/week/month shows how
    much of that error is noise that a scheduler never actually feels.
    """
    levels = {"interval": round(wmape(actual.values, predicted.values), 2)}

    day_actual = actual.resample("D").sum()
    day_pred = predicted.resample("D").sum()
    levels["day"] = round(wmape(day_actual.values, day_pred.values), 2)

    origin = actual.index.min()
    week_actual = actual.resample("7D", origin=origin).sum()
    week_pred = predicted.resample("7D", origin=origin).sum()
    levels["week"] = round(wmape(week_actual.values, week_pred.values), 2)

    month_actual = actual.resample("30D", origin=origin).sum()
    month_pred = predicted.resample("30D", origin=origin).sum()
    levels["month"] = round(wmape(month_actual.values, month_pred.values), 2)

    return levels


def run_backtest(df: pd.DataFrame, channel: str, train_start, train_end, horizon: str = "week") -> dict:
    """
    Train each of the 10 models on a user-selected historicals window
    [train_start, train_end], then score against the real observed values for
    the week (horizon='week') or month (horizon='month') immediately following
    train_end — i.e. "how would this model have done on the actuals that came
    in right after the data I trained it on."
    """
    series = prepare_series(df, channel, "volume")
    if len(series) == 0:
        raise ValueError(f"No historical data available for channel '{channel}'")

    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end) + pd.Timedelta(hours=23, minutes=30)
    if train_end_ts <= train_start_ts:
        raise ValueError("Historicals end date must be after the start date.")

    train_series = series[(series.index >= train_start_ts) & (series.index <= train_end_ts)]
    if len(train_series) < INTERVALS_PER_DAY * 7:
        raise ValueError("Historicals range must span at least 7 days of data.")

    test_days = 30 if horizon == "month" else 7
    test_start = (pd.Timestamp(train_end) + pd.Timedelta(days=1)).normalize()
    test_end = test_start + pd.Timedelta(days=test_days - 1)
    test_index = make_future_index(test_start.date(), test_end.date())

    if test_index.max() > series.index.max():
        raise ValueError(
            f"Not enough actual data after the historicals range to score against "
            f"(need actuals through {test_index.max().date()}, dataset ends "
            f"{series.index.max().date()}). Pick an earlier historicals range."
        )

    actual = series.reindex(test_index).fillna(0)

    results = {}
    predictions_by_model = {}
    for model_name, fn in MODEL_REGISTRY.items():
        try:
            t0 = time.time()
            pred = fn(train_series, test_index)
            elapsed = time.time() - t0
            pred = pred.reindex(test_index).fillna(0).clip(lower=0)

            results[model_name] = {
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                "wmape": compute_wmape_levels(actual, pred),
                "rmse": round(rmse(actual.values, pred.values), 2),
                "train_time_seconds": round(elapsed, 2),
                "error": None,
            }
            predictions_by_model[model_name] = pred.round(1).tolist()
        except Exception as exc:  # keep other models running even if one fails
            results[model_name] = {
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                "wmape": None,
                "rmse": None,
                "train_time_seconds": None,
                "error": str(exc),
            }
            predictions_by_model[model_name] = [None] * len(test_index)

    return {
        "channel": channel,
        "train_start": str(train_start),
        "train_end": str(train_end),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "test_index": [ts.strftime("%Y-%m-%d %H:%M") for ts in test_index],
        "actual": actual.round(1).tolist(),
        "predictions": predictions_by_model,
        "metrics": list(results.values()),
    }
