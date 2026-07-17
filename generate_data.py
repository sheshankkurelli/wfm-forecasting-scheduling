"""
Synthetic WFM Data Generator
Generates 1 full year of realistic interval-level (30-minute) historical
Workforce Management data across three channels: Calls, Chat, Email.

Output: historical_data.csv with columns:
    timestamp, channel, volume, actual_aht

Run directly:
    python generate_data.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Reproducible output
RNG = np.random.default_rng(42)

INTERVALS_PER_DAY = 48  # 30-minute intervals
INTERVAL_MINUTES = 30
DAYS_IN_YEAR = 365

# Channel base configuration
CHANNEL_CONFIG = {
    "Calls": {
        "base_volume": 18,          # baseline volume per interval during business hours
        "aht_range": (180, 300),    # seconds
        "night_floor": 1,           # near-zero overnight volume
    },
    "Chat": {
        "base_volume": 9,
        "aht_range": (300, 600),
        "night_floor": 1,
    },
    "Email": {
        "base_volume": 6,
        "aht_range": (600, 1200),
        "night_floor": 2,
    },
}

# Day-of-week multipliers (Monday=0 ... Sunday=6)
# Calls peak Monday, dip on weekends. Chat/Email steadier but still lighter on weekends.
DOW_MULTIPLIERS = {
    "Calls": [1.25, 1.10, 1.05, 1.00, 0.95, 0.55, 0.45],
    "Chat": [1.10, 1.05, 1.02, 1.00, 0.98, 0.70, 0.60],
    "Email": [1.05, 1.03, 1.02, 1.00, 1.00, 0.80, 0.75],
}

# Yearly seasonality: mild sinusoidal drift plus a holiday-season bump (Nov-Dec)
def yearly_seasonality_factor(day_of_year: int) -> float:
    seasonal = 1.0 + 0.08 * np.sin(2 * np.pi * (day_of_year / 365.0))
    if day_of_year >= 330 or day_of_year <= 5:  # holiday bump late Nov - early Jan
        seasonal *= 1.20
    return seasonal


def intraday_shape_calls(hour: float) -> float:
    """Business-hours bell curve for Calls: 08:00-18:00 high, overnight near zero."""
    if 8.0 <= hour < 18.0:
        # Bell curve centered at 12:00 (lunch dip) blended with 10:00/15:00 double peak
        peak1 = np.exp(-((hour - 10.0) ** 2) / (2 * 2.2 ** 2))
        peak2 = np.exp(-((hour - 15.0) ** 2) / (2 * 2.2 ** 2))
        shape = 0.55 * peak1 + 0.55 * peak2 + 0.15
        return shape
    elif 6.0 <= hour < 8.0 or 18.0 <= hour < 21.0:
        # ramp up / wind down
        return 0.15
    else:
        return 0.02


def intraday_shape_chat(hour: float) -> float:
    """Moderate volume, steadier through the day, peak in the afternoon."""
    if 7.0 <= hour < 22.0:
        peak = np.exp(-((hour - 15.0) ** 2) / (2 * 4.0 ** 2))
        return 0.35 + 0.65 * peak
    else:
        return 0.05


def intraday_shape_email(hour: float) -> float:
    """Fairly uniform across the day with a morning spike."""
    if 0.0 <= hour < 24.0:
        morning_spike = np.exp(-((hour - 8.5) ** 2) / (2 * 1.5 ** 2))
        baseline = 0.45
        return baseline + 0.55 * morning_spike
    return baseline


SHAPE_FUNCS = {
    "Calls": intraday_shape_calls,
    "Chat": intraday_shape_chat,
    "Email": intraday_shape_email,
}


def generate_channel_data(channel: str, start_date: datetime) -> pd.DataFrame:
    cfg = CHANNEL_CONFIG[channel]
    shape_func = SHAPE_FUNCS[channel]
    dow_mult = DOW_MULTIPLIERS[channel]
    aht_low, aht_high = cfg["aht_range"]
    aht_mid = (aht_low + aht_high) / 2.0
    aht_span = (aht_high - aht_low) / 2.0

    records = []
    for day_idx in range(DAYS_IN_YEAR):
        current_day = start_date + timedelta(days=day_idx)
        day_of_year = current_day.timetuple().tm_yday
        dow = current_day.weekday()
        seasonal_factor = yearly_seasonality_factor(day_of_year)
        weekday_factor = dow_mult[dow]

        for interval_idx in range(INTERVALS_PER_DAY):
            minutes_from_midnight = interval_idx * INTERVAL_MINUTES
            hour = minutes_from_midnight / 60.0
            ts = current_day.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
                minutes=minutes_from_midnight
            )

            shape = shape_func(hour)
            expected_volume = (
                cfg["base_volume"] * shape * weekday_factor * seasonal_factor
            )
            expected_volume = max(expected_volume, cfg["night_floor"] * 0.3)

            # Poisson-like arrival noise for volume (integer, realistic count noise)
            noisy_volume = RNG.poisson(lam=max(expected_volume, 0.05))
            volume = int(max(noisy_volume, 0))

            # AHT: oscillates mildly around midpoint with volume-driven strain
            # (higher volume -> slightly higher AHT, simulating agent fatigue/queue pressure)
            strain = min(volume / (cfg["base_volume"] * 2.0 + 1e-6), 1.5)
            aht_center = aht_mid + strain * (aht_span * 0.25)
            aht_noise = RNG.normal(loc=0, scale=aht_span * 0.18)
            actual_aht = aht_center + aht_noise
            actual_aht = float(np.clip(actual_aht, aht_low, aht_high))

            records.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
                    "channel": channel,
                    "volume": volume,
                    "actual_aht": round(actual_aht, 1),
                }
            )

    return pd.DataFrame.from_records(records)


def main():
    start_date = datetime(2025, 7, 1)  # one full year of history ending just before "today"
    frames = [generate_channel_data(channel, start_date) for channel in CHANNEL_CONFIG]
    full_df = pd.concat(frames, ignore_index=True)
    full_df.sort_values(["timestamp", "channel"], inplace=True)
    full_df.reset_index(drop=True, inplace=True)

    output_path = "historical_data.csv"
    full_df.to_csv(output_path, index=False)
    print(f"Generated {len(full_df):,} rows across {len(CHANNEL_CONFIG)} channels.")
    print(f"Date range: {full_df['timestamp'].min()} -> {full_df['timestamp'].max()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
