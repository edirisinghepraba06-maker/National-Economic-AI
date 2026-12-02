"""Run with:  pytest -q"""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from app.agents.sector_agents import ALL_AGENTS
from app.config import DATA_DIR
from app.engines import ai_engine
from app.engines import data_engine, gdp_engine
from app.national_ai import build_scenario, national_summary, run_all_agents
from app.workflow import WorkflowError, next_step

df = data_engine.load_csv(DATA_DIR / "sample_economic_data.csv")


def test_data_validation_rejects_negative():
    bad = df.copy()
    bad.loc[0, "gdp_value"] = -5
    with pytest.raises(data_engine.DataValidationError):
        data_engine.validate(bad)


def test_total_gdp_is_sum_of_sectors():
    total = gdp_engine.total_gdp_by_year(df)
    year = int(total.index[-1])
    assert round(total.iloc[-1], 1) == round(df[df.year == year].gdp_value.sum(), 1)


def test_forecast_length():
    assert len(gdp_engine.national_forecast(df, steps=3)) == 3


def test_simulation_positive_shock_raises_gdp():
    assert gdp_engine.simulate(df, {"tourism": 10})["change_pct"] > 0


def test_every_agent_analyses():
    assert len(run_all_agents(df)["analyses"]) == len(ALL_AGENTS) == 6
    assert "target" in national_summary(df)


def test_workflow_needs_correct_role():
    assert next_step("recommended", "official") == "validated"
    with pytest.raises(WorkflowError):
        next_step("validated", "official")      # only an approver may approve


# ---------- forecasting accuracy ----------
def test_forecast_bands_are_ordered_and_backtested():
    p = gdp_engine.forecast_with_bands(gdp_engine.sector_series(df, "industry"))
    assert p["backtest_mape_pct"] is not None and p["backtest_mape_pct"] < 5
    for lo, mid, hi in zip(p["lower"], p["mean"], p["upper"]):
        assert lo <= mid <= hi
    assert p["model"] in p["candidates"]
    # the chosen model must be the best-scoring candidate
    assert p["candidates"][p["model"]] == min(p["candidates"].values())


def test_band_widens_with_distance():
    p = gdp_engine.forecast_with_bands(gdp_engine.sector_series(df, "tourism"))
    widths = [u - l for l, u in zip(p["lower"], p["upper"])]
    assert widths == sorted(widths)


# ---------- scenario maths ----------
ACTION = {"sector": "agriculture", "lift_pct": 1.0, "confidence": 0.8, "lag_years": 1, "ramp_years": 2}


def test_ramp_phases_in():
    assert gdp_engine.ramp(1, 1, 2) == 0
    assert gdp_engine.ramp(2, 1, 2) == 0.5
    assert gdp_engine.ramp(5, 1, 2) == 1.0


def test_no_actions_means_plan_equals_baseline():
    p = gdp_engine.forecast_with_bands(gdp_engine.sector_series(df, "energy"))
    plan = gdp_engine.apply_plan(p, 435.7, [])
    assert [round(x, 6) for x in plan["mean"]] == [round(x, 6) for x in p["mean"]]


def test_zero_baseline_does_not_divide_by_zero():
    plan = gdp_engine.apply_plan(
        {"years": [2026, 2027, 2028], "mean": [0.0, 0.0, 0.0], "lower": [0.0, 0.0, 0.0], "upper": [0.0, 0.0, 0.0]},
        500.0,
        [],
    )
    assert plan["mean"] == [0.0, 0.0, 0.0]
    assert plan["lower"] == [0.0, 0.0, 0.0]


def test_plan_beats_baseline_and_uplift_is_capped():
    p = gdp_engine.forecast_with_bands(gdp_engine.sector_series(df, "agriculture"))
    plan = gdp_engine.apply_plan(p, 943.2, [ACTION])
    assert all(a > b for a, b in zip(plan["mean"][1:], p["mean"][1:]))
    huge = [dict(ACTION, lift_pct=50.0)] * 3
    assert max(gdp_engine.growth_uplift(huge)) <= 3.0


def test_overlapping_actions_count_less_than_their_sum():
    one = gdp_engine.growth_uplift([ACTION])[-1]
    two = gdp_engine.growth_uplift([ACTION, ACTION])[-1]
    assert one < two < 2 * one


def test_scenario_structure_and_national_is_sum_of_sectors():
    sc = build_scenario(df)
    assert set(sc["sectors"]) == set(df.sector.unique())
    nat, secs = sc["national"], sc["sectors"].values()
    assert nat["plan"]["mean"][-1] >= nat["baseline"]["mean"][-1]
    # sectors are rounded to 0.1 each, so allow a small rounding difference
    assert abs(sum(s["baseline"]["mean"][-1] for s in secs) - nat["baseline"]["mean"][-1]) < 1
    assert abs(sum(s["plan"]["mean"][-1] for s in secs) - nat["plan"]["mean"][-1]) < 1


def test_approved_only_scenario_with_nothing_approved_is_baseline():
    sc = build_scenario(df, actions=[])
    assert sc["national"]["stats"]["gain_final"] == 0


def test_agents_skip_sectors_already_above_target():
    analyses = {a["sector"]: a for a in run_all_agents(df)["analyses"]}
    tourism = next(a for a in ALL_AGENTS if a.sector == "tourism")
    assert analyses["tourism"]["baseline_growth_pct"] > 5
    assert tourism.recommend(analyses["tourism"], 5.0) == []


def test_recommendations_carry_ministry_and_priority():
    recs = run_all_agents(df)["recommendations"]
    assert recs and all(r["ministry"] and r["priority"] >= 1 and 0 < r["confidence"] <= 1 for r in recs)


def test_validation_rejects_missing_year():
    bad = df.drop(df[(df.sector == "energy") & (df.year == 2020)].index)
    with pytest.raises(data_engine.DataValidationError):
        data_engine.validate(bad)


def test_ai_engine_uses_groq(monkeypatch):
    request = {}

    class FakeGroq:
        def __init__(self, api_key):
            request["api_key"] = api_key

        @property
        def chat(self):
            return SimpleNamespace(
                completions=SimpleNamespace(create=self.create_completion)
            )

        @staticmethod
        def create_completion(**kwargs):
            request.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Groq answer"))]
            )

    groq_module = ModuleType("groq")
    groq_module.Groq = FakeGroq
    monkeypatch.setitem(sys.modules, "groq", groq_module)
    monkeypatch.setattr(ai_engine, "GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(ai_engine, "LLM_MODEL", "test-groq-model")

    result = ai_engine.ask("What is the outlook?")

    assert result["answer"] == "Groq answer"
    assert request["api_key"] == "test-groq-key"
    assert request["model"] == "test-groq-model"
    assert request["messages"][0]["role"] == "user"
