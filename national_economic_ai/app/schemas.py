"""
schemas.py - the shapes of JSON sent to / returned from the API.
"""
from typing import Dict, Optional

from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class SimulationRequest(BaseModel):
    # Example: {"tourism": 10, "agriculture": -5}  (percent change per sector)
    shocks: Dict[str, float]


class AdvanceRequest(BaseModel):
    note: Optional[str] = ""
