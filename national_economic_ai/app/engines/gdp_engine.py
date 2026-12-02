"""
gdp_engine.py - "Economic calculations and simulations".

Works on a pandas table with columns: sector, year, gdp_value.

Three jobs live here:
  1. FORECASTING   - predict each sector, choosing the model that has been MOST ACCURATE
                     on the sector's own past (back-testing), and give an uncertainty band.
  2. SCENARIOS     - turn policy actions into a "with plan" GDP path next to the
                     "business as usual" (baseline) path.
  3. SIMPLE TOOLS  - totals, growth rates, target gap, quick what-if shocks.

Every function is small and does ONE thing.
"""
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import FORECAST_YEARS, MAX_SECTOR_UPLIFT_PCT, OVERLAP_DISCOUNT

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAVE_STATSMODELS = True
except ImportError:          # the other models still work without it
    HAVE_STATSMODELS = False

MIN_TRAIN_YEARS = 5          # smallest history used when back-testing
BACKTEST_HORIZON = 5         # back-test predictions up to 5 years ahead
INTERVAL_Z = 1.28            # 1.28 standard deviations = an 80% uncertainty band
MIN_SIGMA = 0.025            # never claim less than 0.5% uncertainty per year


# =====================================================================
# 1. Basic tools
# =====================================================================
def total_gdp_by_year(df: pd.DataFrame) -> pd.Series:
    """National GDP = sum of all sectors, for each year."""
    return df.groupby("year")["gdp_value"].sum().sort_index()


def growth_rates(series: pd.Series) -> pd.Series:
    """Year-on-year growth in percent."""
    return series.pct_change().dropna() * 100


def sector_series(df: pd.DataFrame, sector: str) -> pd.Series:
    """The GDP values of one sector, indexed by year."""
    rows = df[df["sector"] == sector].sort_values("year")
    return pd.Series(rows["gdp_value"].values, index=rows["year"].values)


def average_growth(series: pd.Series, years: int = 3) -> float:
    """Average growth (percent) over the most recent `years` years."""
    return float(growth_rates(series).tail(years).mean())


def cagr_pct(start: float, end: float, years: int) -> float:
    """Compound annual growth rate in percent between two values `years` apart."""
    if start <= 0 or years <= 0:
        return 0.0
    return float(((end / start) ** (1 / years) - 1) * 100)


# =====================================================================
# 2. Forecasting: several candidate models, the best one wins a back-test
# =====================================================================
# Every model has the same shape: (years, values, steps) -> predicted values.
def _future_years(years, steps):
    return years[-1] + np.arange(1, steps + 1)


def _linear_trend(years, values, steps):
    """Straight line through ALL history (adds the same amount every year)."""
    slope, intercept = np.polyfit(years, values, 1)
    return slope * _future_years(years, steps) + intercept


def _exponential_trend(years, values, steps):
    """Straight line through the LOGS: constant % growth fitted to all history."""
    slope, intercept = np.polyfit(years, np.log(values), 1)
    return np.exp(slope * _future_years(years, steps) + intercept)


def _drift(years, values, steps):
    """Start at the last value, add the average yearly change."""
    step = (values[-1] - values[0]) / (len(values) - 1)
    return values[-1] + step * np.arange(1, steps + 1)


def _cagr(years, values, steps):
    """Start at the last value, grow at the long-run compound rate."""
    rate = (values[-1] / values[0]) ** (1 / (len(values) - 1))
    return values[-1] * rate ** np.arange(1, steps + 1)


def _recent_cagr(years, values, steps):
    """Start at the last value, grow at the compound rate of the last 3 years."""
    window = values[-4:]
    rate = (window[-1] / window[0]) ** (1 / (len(window) - 1))
    return values[-1] * rate ** np.arange(1, steps + 1)


def _holt_damped(years, values, steps):
    """Holt's damped trend (statsmodels): the trend slowly fades, which is often realistic."""
    if not HAVE_STATSMODELS:
        raise RuntimeError("statsmodels not installed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(values, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
    return np.asarray(fit.forecast(steps), dtype=float)


# name -> function.  The order is also the tie-break order (simpler first).
MODELS = {
    "drift": _drift,
    "cagr": _cagr,
    "recent_cagr": _recent_cagr,
    "linear_trend": _linear_trend,
    "exponential_trend": _exponential_trend,
    "holt_damped": _holt_damped,
}


# Friendly names for the dashboard.
MODEL_LABELS = {
    "drift": "average yearly change", "cagr": "long-run compound growth",
    "recent_cagr": "recent compound growth", "linear_trend": "linear trend",
    "exponential_trend": "exponential trend", "holt_damped": "damped Holt trend",
}


def _backtest(model, years, values) -> list[tuple[int, float]]:
    """
    Pretend we are standing in the past: fit on the first k years, predict the next
    few, and compare with what really happened.  Returns [(horizon, error_fraction), ...].
    Raises if the model cannot be fitted, so the caller can drop it.
    """
    errors = []
    for k in range(MIN_TRAIN_YEARS, len(values)):
        horizon = min(BACKTEST_HORIZON, len(values) - k)
        predicted = model(years[:k], values[:k], horizon)
        for h in range(1, horizon + 1):
            actual = values[k + h - 1]
            errors.append((h, (actual - predicted[h - 1]) / actual))
    return errors


@lru_cache(maxsize=256)
def _project(years: tuple, values: tuple, steps: int) -> tuple:
    """The real work of forecast_with_bands (cached, because back-tests repeat)."""
    y, v = np.array(years, dtype=float), np.array(values, dtype=float)

    scores = {}                          # model name -> (mape, errors)
    for name, model in MODELS.items():
        try:
            errors = _backtest(model, y, v)
            if errors:
                scores[name] = (float(np.mean([abs(e) for _, e in errors])), errors)
        except Exception:                # a model that fails is simply not a candidate
            continue

    if scores:
        best = min(scores, key=lambda n: scores[n][0])      # min() keeps the first on ties
        mape, errors = scores[best]
        sigma = float(np.sqrt(np.mean([(e / np.sqrt(h)) ** 2 for h, e in errors])))
    else:                                # history too short to back-test
        best, mape, sigma = "drift", None, 0.03

    sigma = max(sigma, MIN_SIGMA)
    mean = np.asarray(MODELS[best](y, v, steps), dtype=float)
    spread = INTERVAL_Z * sigma * np.sqrt(np.arange(1, steps + 1))      # grows with distance
    lower = np.maximum(mean * (1 - spread), 0)
    upper = mean * (1 + spread)

    return (
        best,
        None if mape is None else round(mape * 100, 2),
        tuple(int(x) for x in _future_years(np.array(years, dtype=int), steps)),
        tuple(mean), tuple(lower), tuple(upper),
        tuple((n, round(s[0] * 100, 2)) for n, s in scores.items()),
    )


def forecast_with_bands(series: pd.Series, steps: int = FORECAST_YEARS) -> dict:
    """
    Predict the next `steps` years of one series.
    Returns the winning model, its back-test error (MAPE %), the forecast
    and an 80% uncertainty band (lower / upper).
    """
    model, mape, years, mean, lower, upper, candidates = _project(
        tuple(int(i) for i in series.index), tuple(float(x) for x in series.values), steps)
    return {
        "model": model, "backtest_mape_pct": mape,
        "years": list(years), "mean": [float(x) for x in mean],
        "lower": [float(x) for x in lower], "upper": [float(x) for x in upper],
        "model_label": MODEL_LABELS[model], "candidates": dict(candidates),
    }


def forecast(series: pd.Series, steps: int = 3) -> pd.Series:
    """Predict the next `steps` years (just the central forecast)."""
    p = forecast_with_bands(series, steps)
    return pd.Series(p["mean"], index=p["years"])


def project_sectors(df: pd.DataFrame, steps: int = FORECAST_YEARS) -> dict:
    """Forecast every sector.  Returns {sector: projection}."""
    return {s: forecast_with_bands(sector_series(df, s), steps) for s in sorted(df["sector"].unique())}


def sum_projections(projections: list[dict]) -> dict:
    """
    Add sector projections into a national one (bottom-up).
    Bands are added too, which assumes sectors miss together: a deliberately cautious choice.
    """
    first = projections[0]
    return {
        "years": list(first["years"]),
        "mean": [float(sum(p["mean"][i] for p in projections)) for i in range(len(first["years"]))],
        "lower": [float(sum(p["lower"][i] for p in projections)) for i in range(len(first["years"]))],
        "upper": [float(sum(p["upper"][i] for p in projections)) for i in range(len(first["years"]))],
    }


def national_forecast(df: pd.DataFrame, steps: int = 3) -> pd.Series:
    """Forecast every sector, then add them up."""
    total = sum_projections(list(project_sectors(df, steps).values()))
    return pd.Series(total["mean"], index=total["years"])


# =====================================================================
# 3. Scenarios: "business as usual" versus "if the agents' plans are carried out"
# =====================================================================
def ramp(h: int, lag_years: int, ramp_years: int) -> float:
    """
    How much of a policy's effect is working in forecast year `h` (1 = first year ahead)?
    Nothing during the `lag_years`, then it phases in evenly over `ramp_years` up to 100%.
    """
    active = h - lag_years
    if active <= 0:
        return 0.0
    return min(1.0, active / max(ramp_years, 1))


def growth_uplift(actions: list[dict], steps: int = FORECAST_YEARS) -> list[float]:
    """
    Extra sector growth (percentage points) in each forecast year from a list of actions.
    Each action: lift_pct (full effect), confidence (0-1), lag_years, ramp_years.

    Realism built in:
      * expected value  -> lift x confidence (a 60%-sure policy counts 60%)
      * phasing         -> lag and ramp (nothing happens overnight)
      * overlap         -> the biggest action counts fully, the next 85%, then 72% ...
      * safety cap      -> never more than MAX_SECTOR_UPLIFT_PCT points
    """
    out = []
    for h in range(1, steps + 1):
        effects = sorted(
            (a["lift_pct"] * a["confidence"] * ramp(h, a["lag_years"], a["ramp_years"]) for a in actions),
            reverse=True,
        )
        total = sum(e * OVERLAP_DISCOUNT ** i for i, e in enumerate(effects))
        out.append(round(min(total, MAX_SECTOR_UPLIFT_PCT), 4))
    return out


def apply_uplift(path: list[float], last_actual: float, uplift_pp: list[float]) -> list[float]:
    """
    Re-grow a baseline path with extra growth added every year.
    Growth compounds, so a small yearly lift keeps widening the gap.
    """
    out, previous_new, previous_base = [], last_actual, last_actual
    for base_value, extra in zip(path, uplift_pp):
        if np.isclose(previous_base, 0.0, atol=1e-12, rtol=0.0):
            base_growth = 0.0
        else:
            base_growth = base_value / previous_base - 1
        new_value = previous_new * (1 + base_growth + extra / 100)
        out.append(new_value)
        previous_new, previous_base = new_value, base_value
    return out


def apply_plan(projection: dict, last_actual: float, actions: list[dict]) -> dict:
    """The 'with plan' version of a sector projection (mean, lower and upper)."""
    uplift = growth_uplift(actions, len(projection["years"]))
    return {
        "years": list(projection["years"]),
        "mean": apply_uplift(projection["mean"], last_actual, uplift),
        "lower": apply_uplift(projection["lower"], last_actual, uplift),
        "upper": apply_uplift(projection["upper"], last_actual, uplift),
        "uplift_pp": uplift,
    }


def target_path(last_value: float, target_pct: float, steps: int = FORECAST_YEARS) -> list[float]:
    """Where GDP would be if it grew exactly at the target rate."""
    return [last_value * (1 + target_pct / 100) ** h for h in range(1, steps + 1)]


# =====================================================================
# 4. Target gap and quick what-if
# =====================================================================
def target_gap(df: pd.DataFrame, target_pct: float) -> dict:
    """How far is national growth (recent history AND the baseline forecast) from the target?"""
    total = total_gdp_by_year(df)
    recent = average_growth(total)
    national = sum_projections(list(project_sectors(df).values()))
    ahead = cagr_pct(float(total.iloc[-1]), national["mean"][-1], len(national["mean"]))
    return {
        "recent_growth_pct": round(recent, 2),
        "baseline_growth_pct": round(ahead, 2),
        "target_pct": target_pct,
        "gap_pct": round(target_pct - recent, 2),
        "on_track": recent >= target_pct,
    }


def simulate(df: pd.DataFrame, shocks: dict, year: int | None = None) -> dict:
    """
    What-if: change selected sectors by X percent and see the effect on national GDP.
    Example shocks: {"tourism": 10, "agriculture": -5}
    """
    year = year or int(df["year"].max())
    latest = df[df["year"] == year].set_index("sector")["gdp_value"]
    new = latest.copy()
    for sector, pct in shocks.items():
        if sector in new.index:
            new[sector] = new[sector] * (1 + pct / 100)
    before, after = float(latest.sum()), float(new.sum())
    return {
        "year": year,
        "gdp_before": round(before, 1),
        "gdp_after": round(after, 1),
        "change_pct": round((after - before) / before * 100, 2),
    }
