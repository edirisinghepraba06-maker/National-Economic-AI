"""
base_agent.py - the blueprint every sector agent follows.

An agent does three things:
  1. analyze()   - study ITS sector: growth, momentum, risk, and a back-tested forecast
  2. plan()      - if the sector is forecast to grow slower than the national target, pick the
                   most cost-effective policy actions until the gap is closed (or actions run out)
  3. recommend() - turn that plan into recommendations for the ministry

HOW THE AGENT DECIDES (the "accurate" part):
  * It compares the sector's FORECAST growth (not just last year's) with the target.
  * The forecast model is chosen by back-testing, see gdp_engine.py.
  * Actions are ranked by  (lift x confidence) / cost  and added best-first,
    each one counted with diminishing returns (policies overlap).

To make a new agent, copy a class in sector_agents.py and change the actions.
"""
from dataclasses import dataclass

import pandas as pd

from app.config import FORECAST_YEARS, MAX_SECTOR_UPLIFT_PCT, MINISTRIES, OVERLAP_DISCOUNT
from app.engines import gdp_engine


@dataclass(frozen=True)
class PolicyAction:
    """One thing a ministry could do.  The numbers are ESTIMATES to be replaced by the ministry's own."""
    title: str
    details: str
    lift_pct: float      # extra sector growth (percentage points) once fully working
    confidence: float    # 0-1: how sure are we that the lift will really happen
    lag_years: int       # years before any effect appears
    ramp_years: int      # years to reach the full effect after the lag
    cost_index: int      # 1 (cheap) ... 5 (very expensive)

    @property
    def efficiency(self) -> float:
        """Expected growth lift per unit of cost.  Higher = better value."""
        return self.lift_pct * self.confidence / self.cost_index


class SectorAgent:
    sector = "unknown"
    actions: list[PolicyAction] = []

    @property
    def name(self) -> str:
        return f"{self.sector.title()} AI Agent"

    @property
    def ministry(self) -> str:
        return MINISTRIES.get(self.sector, f"Ministry of {self.sector.title()}")

    # ------------------------------------------------------------------ analyze
    def analyze(self, df: pd.DataFrame, steps: int = FORECAST_YEARS) -> dict:
        series = gdp_engine.sector_series(df, self.sector)
        total_latest = gdp_engine.total_gdp_by_year(df).iloc[-1]
        growth = gdp_engine.growth_rates(series)
        projection = gdp_engine.forecast_with_bands(series, steps)

        recent = float(growth.tail(3).mean())
        long_run = gdp_engine.cagr_pct(float(series.iloc[0]), float(series.iloc[-1]), len(series) - 1)
        baseline_growth = gdp_engine.cagr_pct(float(series.iloc[-1]), projection["mean"][-1], steps)
        volatility = float(growth.std()) if len(growth) > 1 else 0.0
        momentum = recent - long_run                      # positive = speeding up

        return {
            "sector": self.sector,
            "ministry": self.ministry,
            "latest_value": round(float(series.iloc[-1]), 1),
            "share_of_gdp_pct": round(float(series.iloc[-1] / total_latest * 100), 1),
            "recent_growth_pct": round(recent, 2),
            "long_run_growth_pct": round(long_run, 2),
            "baseline_growth_pct": round(baseline_growth, 2),
            "momentum_pp": round(momentum, 2),
            "volatility_pp": round(volatility, 2),
            "trend": "accelerating" if momentum > 0.3 else "slowing" if momentum < -0.3 else "steady",
            "risk": self._risk(volatility, projection["backtest_mape_pct"]),
            "model": projection["model"],
            "model_label": projection["model_label"],
            "backtest_mape_pct": projection["backtest_mape_pct"],
            "forecast": {int(y): round(float(v), 1) for y, v in zip(projection["years"], projection["mean"])},
            "projection": projection,                     # full detail, used by the scenario graphs
        }

    @staticmethod
    def _risk(volatility: float, mape: float | None) -> str:
        """Bumpy history or a hard-to-predict sector = higher risk."""
        score = volatility + (mape or 3.0)
        return "high" if score > 5 else "medium" if score > 2.5 else "low"

    # --------------------------------------------------------------------- plan
    def plan(self, analysis: dict, target_pct: float) -> dict:
        """Choose actions, best value first, until the growth gap is closed."""
        gap = round(target_pct - analysis["baseline_growth_pct"], 2)
        chosen: list[PolicyAction] = []
        if gap > 0:
            for action in sorted(self.actions, key=lambda a: a.efficiency, reverse=True):
                chosen.append(action)
                if self._steady_state_uplift(chosen) >= gap:
                    break
        uplift = self._steady_state_uplift(chosen)
        return {
            "gap_pct": float(gap),
            "actions": chosen,
            "expected_uplift_pct": round(uplift, 2),
            "residual_gap_pct": round(max(gap - uplift, 0), 2),
            "on_track": bool(gap <= 0),
        }

    @staticmethod
    def _steady_state_uplift(actions: list[PolicyAction]) -> float:
        """Total lift once every chosen action is fully working (same rules as the scenario)."""
        effects = sorted((a.lift_pct * a.confidence for a in actions), reverse=True)
        return min(sum(e * OVERLAP_DISCOUNT ** i for i, e in enumerate(effects)), MAX_SECTOR_UPLIFT_PCT)

    # ---------------------------------------------------------------- recommend
    def recommend(self, analysis: dict, target_pct: float) -> list[dict]:
        """Recommendations for the ministry (empty if the sector already beats the target)."""
        plan = self.plan(analysis, target_pct)
        return [
            {
                "sector": self.sector,
                "ministry": self.ministry,
                "title": a.title,
                "details": (f"{a.details} (Forecast sector growth {analysis['baseline_growth_pct']}% is "
                            f"{plan['gap_pct']} points below the {target_pct}% target; "
                            f"priority #{rank} by expected impact per unit cost.)"),
                "expected_impact_pct": a.lift_pct,
                "confidence": a.confidence,
                "lag_years": a.lag_years,
                "ramp_years": a.ramp_years,
                "cost_index": a.cost_index,
                "priority": rank,
            }
            for rank, a in enumerate(plan["actions"], start=1)
        ]

    # ---------------------------------------------------------------- narrative
    def narrative(self, analysis: dict, plan: dict, plan_growth_pct: float, target_pct: float) -> str:
        """A plain-language summary the dashboard shows next to the sector graph."""
        a, name = analysis, self.sector.title()
        text = (f"{name} is {a['share_of_gdp_pct']}% of GDP. It has grown {a['recent_growth_pct']}% a year "
                f"recently against a {a['long_run_growth_pct']}% long-run average, so momentum is {a['trend']}. "
                f"The best-scoring forecast ({a['model_label']}, back-test error "
                f"{a['backtest_mape_pct']}%) gives {a['baseline_growth_pct']}% a year without new policy. ")
        if plan["on_track"]:
            text += (f"That already beats the {target_pct}% target, so no intervention is needed; "
                     f"the {self.ministry} should protect this growth and watch the {a['risk']} forecast risk.")
        else:
            text += (f"That is {plan['gap_pct']} points below the {target_pct}% target. The agent proposes "
                     f"{len(plan['actions'])} action(s) that lift growth to about {plan_growth_pct}% a year, "
                     f"leaving {round(max(target_pct - plan_growth_pct, 0), 2)} points of gap for "
                     f"other measures.")
        return text
