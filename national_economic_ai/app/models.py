"""
models.py - the database tables.

Two tables are enough for this project:
  * Observation    = one economic data point (sector, year, GDP value)
  * Recommendation = one policy suggestion moving through the approval workflow
"""
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class Observation(Base):
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True)
    sector = Column(String, index=True)
    year = Column(Integer, index=True)
    gdp_value = Column(Float)          # sector contribution to GDP
    source = Column(String)            # e.g. "DCS", "CBSL"


class Recommendation(Base):
    __tablename__ = "recommendations"

    id = Column(Integer, primary_key=True)
    sector = Column(String, index=True)
    title = Column(String)
    details = Column(Text)
    expected_impact_pct = Column(Float)     # estimated lift to sector growth
    status = Column(String, default="recommended")
    history = Column(Text, default="")      # simple audit trail (who did what)
    # --- added for the scenario graphs (older databases get these via migrate_schema) ---
    ministry = Column(String)               # which ministry should act
    confidence = Column(Float)              # 0-1, how sure the lift is
    lag_years = Column(Integer)             # years before any effect
    ramp_years = Column(Integer)            # years to reach the full effect
    cost_index = Column(Integer)            # 1 cheap ... 5 expensive
    priority = Column(Integer)              # rank inside its sector (1 = best value)
    created_at = Column(DateTime, default=datetime.utcnow)
