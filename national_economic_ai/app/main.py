"""
main.py - the Backend (FastAPI): REST API, authentication, permissions, orchestration.

Start it with:   uvicorn app.main:app --reload
Then open:       http://localhost:8000          (dashboard)
                 http://localhost:8000/docs     (interactive API docs)
"""
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app import national_ai, workflow
from app.config import BASE_DIR, DATA_DIR, MINISTRIES
from app.database import Base, engine, get_db, migrate_schema
from app.engines import ai_engine, data_engine, gdp_engine
from app.models import Observation, Recommendation
from app.schemas import AdvanceRequest, AskRequest, SimulationRequest
from app.security import current_role

Base.metadata.create_all(bind=engine)      # create tables if they do not exist
migrate_schema()                           # add new columns to an older economy.db

app = FastAPI(title="National Economic AI")
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
app.mount("/images", StaticFiles(directory=BASE_DIR / "images"), name="images")


# ---------- helpers ----------
def load_df(db: Session) -> pd.DataFrame:
    """Read all observations from the database into a pandas table."""
    rows = db.query(Observation).all()
    if not rows:
        raise HTTPException(400, "No data yet. Call POST /data/load first.")
    return pd.DataFrame([{"sector": r.sector, "year": r.year, "gdp_value": r.gdp_value} for r in rows])


def rec_to_dict(r: Recommendation) -> dict:
    return {
        "id": r.id, "sector": r.sector, "title": r.title, "details": r.details,
        "expected_impact_pct": r.expected_impact_pct, "status": r.status, "history": r.history,
        "ministry": r.ministry or MINISTRIES.get(r.sector, r.sector),
        "confidence": r.confidence, "lag_years": r.lag_years, "ramp_years": r.ramp_years,
        "cost_index": r.cost_index, "priority": r.priority,
    }


def rec_to_action(r: Recommendation) -> dict:
    """A saved recommendation -> the action format the scenario maths uses (old rows get safe defaults)."""
    return {
        "sector": r.sector, "title": r.title, "lift_pct": r.expected_impact_pct or 0.0,
        "confidence": r.confidence if r.confidence is not None else 0.7,
        "lag_years": r.lag_years if r.lag_years is not None else 1,
        "ramp_years": r.ramp_years if r.ramp_years is not None else 2,
    }


# ---------- pages ----------
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(BASE_DIR / "app" / "static" / "dashboard.html")


# ---------- Data Engine ----------
@app.post("/data/load")
def load_sample_data(db: Session = Depends(get_db), role: str = Depends(current_role)):
    """Validate the CSV and store it in the database (replaces old data)."""
    df = data_engine.load_csv(DATA_DIR / "sample_economic_data.csv")
    db.query(Observation).delete()
    for r in df.itertuples():
        db.add(Observation(sector=r.sector, year=int(r.year), gdp_value=float(r.gdp_value), source=r.source))
    db.commit()
    return {"rows_loaded": len(df)}


# ---------- GDP Engine ----------
@app.get("/gdp/summary")
def gdp_summary(db: Session = Depends(get_db), role: str = Depends(current_role)):
    return national_ai.national_summary(load_df(db))


@app.get("/gdp/scenario")
def gdp_scenario(scope: str = "all", db: Session = Depends(get_db), role: str = Depends(current_role)):
    """
    Baseline (normal) GDP path versus the path if the plans are carried out, for the nation and every sector.
      scope=all       every action the agents recommend
      scope=approved  only actions humans have approved (approved / implemented / monitoring)
    """
    if scope not in ("all", "approved"):
        raise HTTPException(400, "scope must be 'all' or 'approved'.")
    df = load_df(db)
    actions = None
    if scope == "approved":
        rows = db.query(Recommendation).filter(Recommendation.status.in_(workflow.APPROVED_STATUSES)).all()
        actions = [rec_to_action(r) for r in rows]
    return {**national_ai.build_scenario(df, actions), "scope": scope}


@app.post("/gdp/simulate")
def gdp_simulate(body: SimulationRequest, db: Session = Depends(get_db), role: str = Depends(current_role)):
    return gdp_engine.simulate(load_df(db), body.shocks)


# ---------- Sector agents ----------
@app.post("/agents/run")
def run_agents(db: Session = Depends(get_db), role: str = Depends(current_role)):
    """All six agents analyse their sector and save recommendations (status: recommended)."""
    result = national_ai.run_all_agents(load_df(db))
    db.query(Recommendation).filter(Recommendation.status == "recommended").delete()   # replace unreviewed ones
    in_progress = {(r.sector, r.title) for r in db.query(Recommendation)}             # already moving through the workflow
    for rec in result["recommendations"]:
        if (rec["sector"], rec["title"]) not in in_progress:
            db.add(Recommendation(**rec))
    db.commit()
    analyses = [{k: v for k, v in a.items() if k != "projection"} for a in result["analyses"]]
    return {"analyses": analyses, "new_recommendations": len(result["recommendations"])}


# ---------- AI Engine ----------
@app.post("/ask")
def ask(body: AskRequest, db: Session = Depends(get_db), role: str = Depends(current_role)):
    df = load_df(db)
    summary = national_ai.national_summary(df)
    scenario = national_ai.build_scenario(df)
    lines = [f"Latest GDP {summary['latest_gdp']} ({summary['latest_year']}); target gap: {summary['target']}",
             f"National growth outlook: {scenario['national']['stats']['baseline_growth_pct']}% a year with no new policy, "
             f"{scenario['national']['stats']['plan_growth_pct']}% if the agents' plans are carried out."]
    for name, sec in scenario["sectors"].items():
        lines.append(f"{name}: baseline {sec['stats']['baseline_growth_pct']}%, with plan {sec['stats']['plan_growth_pct']}%")
    text = "\n".join(lines)
    return ai_engine.ask(body.question, text)


# ---------- Government Decision Dashboard workflow ----------
@app.get("/recommendations")
def list_recommendations(db: Session = Depends(get_db), role: str = Depends(current_role)):
    return [rec_to_dict(r) for r in db.query(Recommendation).order_by(Recommendation.id)]


@app.post("/recommendations/{rec_id}/advance")
def advance(rec_id: int, body: AdvanceRequest, db: Session = Depends(get_db), role: str = Depends(current_role)):
    """Move a recommendation one step forward. The role in your token decides if you may."""
    rec = db.get(Recommendation, rec_id)
    if rec is None:
        raise HTTPException(404, "Recommendation not found.")
    try:
        new_status = workflow.next_step(rec.status, role)
    except workflow.WorkflowError as e:
        raise HTTPException(403, str(e))
    rec.history = (rec.history or "") + f"{rec.status} -> {new_status} by {role}. {body.note}\n"
    rec.status = new_status
    db.commit()
    return rec_to_dict(rec)
