"""
national_ai.py - the top box of the reference design: "NATIONAL ECONOMIC AI".

It coordinates everything:
  Data Engine  -> clean data
  GDP Engine   -> national numbers, forecasts, scenarios
  6 Agents     -> sector analysis + recommendations
It returns plain dictionaries, so it does not depend on the web or database.

The key output is build_scenario(): for the nation and for each sector it gives
  * history
  * BASELINE  = what happens normally (current trend, no new decisions)
  * PLAN      = what happens if the agents' recommended actions are carried out
so the dashboard can draw both lines on the same graph.
"""
import pandas as pd

from app.agents.sector_agents import ALL_AGENTS
from app.config import FORECAST_YEARS, GDP_GROWTH_TARGET
from app.engines import gdp_engine


def _r(values, digits=1):
    return [round(float(v), digits) for v in values]


def national_summary(df: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard."""
    total = gdp_engine.total_gdp_by_year(df)
    forecast = gdp_engine.national_forecast(df, FORECAST_YEARS)
    return {
        "latest_year": int(total.index[-1]),
        "latest_gdp": round(float(total.iloc[-1]), 1),
        "history": {int(y): round(float(v), 1) for y, v in total.items()},
        "forecast": {int(y): round(float(v), 1) for y, v in forecast.items()},
        "target": gdp_engine.target_gap(df, GDP_GROWTH_TARGET),
    }


def run_all_agents(df: pd.DataFrame) -> dict:
    """Ask every sector agent to analyse and recommend."""
    analyses, recommendations = [], []
    for agent in ALL_AGENTS:
        analysis = agent.analyze(df)
        analyses.append(analysis)
        recommendations += agent.recommend(analysis, GDP_GROWTH_TARGET)
    return {"analyses": analyses, "recommendations": recommendations}


def _path(p: dict) -> dict:
    """Keep only the numbers a graph needs (rounded)."""
    out = {"years": list(p["years"]), "mean": _r(p["mean"]), "lower": _r(p["lower"]), "upper": _r(p["upper"])}
    if "uplift_pp" in p:
        out["uplift_pp"] = _r(p["uplift_pp"], 3)
    return out


def _block(history_years, history_values, baseline, plan, last, steps, target_pct) -> dict:
    """Graph data + headline numbers for ONE series (a sector, or the whole nation)."""
    base_growth = gdp_engine.cagr_pct(last, baseline["mean"][-1], steps)
    plan_growth = gdp_engine.cagr_pct(last, plan["mean"][-1], steps)
    gain = [p - b for p, b in zip(plan["mean"], baseline["mean"])]
    gap_before = target_pct - base_growth
    return {
        "history": {"years": [int(y) for y in history_years], "values": _r(history_values)},
        "baseline": _path(baseline),
        "plan": _path(plan),
        "stats": {
            "baseline_growth_pct": round(base_growth, 2),
            "plan_growth_pct": round(plan_growth, 2),
            "target_pct": target_pct,
            "gain_final": round(gain[-1], 1),
            "gain_final_pct": round(gain[-1] / baseline["mean"][-1] * 100, 2),
            "gain_cumulative": round(sum(gain), 1),
            "gap_before_pct": round(gap_before, 2),
            "gap_after_pct": round(target_pct - plan_growth, 2),
            "gap_closed_pct": round(min((plan_growth - base_growth) / gap_before * 100, 100), 1) if gap_before > 0 else None,
        },
    }


def build_scenario(df: pd.DataFrame, actions: list[dict] | None = None, steps: int = FORECAST_YEARS) -> dict:
    """
    Baseline versus plan, for the nation and for every sector.

    actions=None  -> use every action the agents would recommend right now.
    actions=[...] -> use exactly these (e.g. only the ones humans have approved).
                     Each: {sector, lift_pct, confidence, lag_years, ramp_years, ...}
    """
    target = GDP_GROWTH_TARGET
    analyses = {a.sector: a.analyze(df, steps) for a in ALL_AGENTS}
    if actions is None:
        actions = [r | {"lift_pct": r["expected_impact_pct"]}
                   for a in ALL_AGENTS for r in a.recommend(analyses[a.sector], target)]

    sectors, plans = {}, []
    for agent in ALL_AGENTS:
        s = agent.sector
        analysis = analyses[s]
        series = gdp_engine.sector_series(df, s)
        last = float(series.iloc[-1])
        mine = [a for a in actions if a["sector"] == s]
        plan_path = gdp_engine.apply_plan(analysis["projection"], last, mine)
        plans.append(plan_path)
        block = _block(series.index, series.values, analysis["projection"], plan_path, last, steps, target)

        agent_plan = agent.plan(analysis, target)
        block["analysis"] = {k: v for k, v in analysis.items() if k not in ("projection", "forecast")}
        block["analysis"]["narrative"] = agent.narrative(
            analysis, agent_plan, block["stats"]["plan_growth_pct"], target)
        block["analysis"]["on_track"] = agent_plan["on_track"]
        block["analysis"]["gap_pct"] = agent_plan["gap_pct"]
        block["actions"] = [
            {"title": a.get("title"), "lift_pct": a["lift_pct"], "confidence": a["confidence"],
             "lag_years": a["lag_years"], "ramp_years": a["ramp_years"]} for a in mine]
        block["ministry"] = agent.ministry
        sectors[s] = block

    # Nation = sum of the sectors (bottom-up), for baseline and plan alike.
    total = gdp_engine.total_gdp_by_year(df)
    last_total = float(total.iloc[-1])
    baseline_nat = gdp_engine.sum_projections([analyses[s]["projection"] for s in sectors])
    plan_nat = gdp_engine.sum_projections(plans)
    plan_nat["uplift_pp"] = [round((p / b - 1) * 100, 3) for p, b in zip(plan_nat["mean"], baseline_nat["mean"])]
    national = _block(total.index, total.values, baseline_nat, plan_nat, last_total, steps, target)
    national["target_path"] = {"years": baseline_nat["years"],
                               "values": _r(gdp_engine.target_path(last_total, target, steps))}
    national["contribution"] = {s: sectors[s]["stats"]["gain_final"] for s in sectors}

    return {
        "target_pct": target, "last_year": int(total.index[-1]), "steps": steps,
        "national": national, "sectors": sectors,
    }
