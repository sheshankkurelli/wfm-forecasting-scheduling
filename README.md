# WFM Forecasting & Scheduling

A full-stack Workforce Management (WFM) web app for interval-level demand forecasting, model backtesting, and Erlang C-based staffing — built with Flask, Pandas, Statsmodels, Prophet, scikit-learn, and XGBoost, with a Tailwind + Chart.js frontend.

## Features

**Forecasting** — 10 models at 30-minute interval granularity: ARIMA, SARIMA, Prophet, Random Forest, XGBoost, Simple/Weighted Moving Average, Simple Exponential Smoothing, Holt's Linear Trend, and Holt-Winters. Forecast an upcoming week, month, or custom date range.

**Backtesting** — pick a custom historicals (training) range; the app automatically scores every model against the real actuals for the week or month immediately following it. Accuracy is reported as WMAPE, rolled up from raw interval-level error to day, week, and month totals — showing how much apparent error is just noise that cancels out at coarser planning grains.

**Scheduling (Erlang C)** — interval-level staffing (raw agents, scheduled agents with shrinkage, achieved service level and occupancy) driven by the classic Erlang C queuing formula. Includes:
- Demand + staffing detail tables and charts
- Day / Week / Month FTE rollups tied to a configurable site-hours profile
- An hourly PSL (predictive service level) heatmap across the whole forecast horizon, with a headcount-scenario selector (±2)
- Manual AHT override for scenario testing
- **Schedule Generator**: builds an actual shift roster (blank, unnamed slots) that covers the required-agent curve for a day, each shift carrying two 15-minute breaks and one 30-minute break. Coverage is solved as an exact integer program (`scipy.optimize.milp`), not a heuristic.
- **Site Hours**: per-day-of-week operating hours and shift length (e.g. 8h vs 9h across different sites), saved per session.

**Data** — ships with a synthetic 1-year, 30-minute-interval dataset (`generate_data.py`) across Calls / Chat / Email, or upload your own CSV with the same schema.

## Tech stack

- **Backend:** Flask, Pandas, NumPy
- **Forecasting:** Statsmodels (ARIMA/SARIMA/Exponential Smoothing), Prophet, scikit-learn, XGBoost
- **Scheduling:** custom Erlang C implementation, SciPy MILP for shift-cover optimization
- **Frontend:** Tailwind CSS (CDN), Chart.js

## Project structure

```
wfm_app/
├── app.py               # Flask routes / JSON API
├── generate_data.py     # synthetic dataset generator
├── forecasting.py       # 10-model forecasting engine + WMAPE backtesting
├── erlang_c.py          # Erlang C staffing + PSL heatmap
├── roster.py            # shift roster generator (MILP shift-cover + breaks)
├── site_profile.py      # site operating-hours profile + FTE rollup
├── templates/
│   ├── base.html
│   ├── dashboard.html   # Forecast + Backtesting tabs
│   └── scheduling.html  # Staffing & PSL / Schedule Generator / Site Hours tabs
└── static/
```

## Running it locally

```bash
cd wfm_app
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
python generate_data.py        # generates historical_data.csv
python app.py
```

Then open http://127.0.0.1:5000.

> **Windows + Prophet note:** the prebuilt cmdstan binary Prophet ships on Windows can fail with a `STATUS_ENTRYPOINT_NOT_FOUND` DLL error unless `tbb.dll` sits next to it. `forecasting.py` self-heals this automatically on import.

## Disclaimer

This is a demo/portfolio project built to explore forecasting model comparison and Erlang C scheduling mechanics — not a production WFM system. The shift-covering optimizer assumes a single fixed shift length per day; real rostering with mixed shift lengths, agent skills, and time-off constraints needs a proper workforce-scheduling solver.
