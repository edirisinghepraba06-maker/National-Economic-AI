"""
sector_agents.py - the six agents from the reference design.
Each one only needs a sector name and a list of possible policy actions.

IMPORTANT: every number below (lift, confidence, lag, ramp, cost) is an ILLUSTRATIVE ESTIMATE.
Replace them with figures from the ministry, studies, or past programme evaluations.

PolicyAction(title, details, lift_pct, confidence, lag_years, ramp_years, cost_index)
   lift_pct    extra growth (points per year) once fully working
   confidence  0-1, how likely the lift is to really happen
   lag_years   years before anything happens
   ramp_years  years to reach full effect after the lag
   cost_index  1 = cheap ... 5 = very expensive
"""
from app.agents.base_agent import PolicyAction as A
from app.agents.base_agent import SectorAgent


class AgricultureAgent(SectorAgent):
    sector = "agriculture"
    actions = [
        A("Expand irrigation coverage", "Rehabilitate tanks and canals to stabilise yields in dry-zone farming.", 0.6, 0.75, 2, 3, 4),
        A("Build post-harvest storage", "Cold chains and storage cut fruit and vegetable losses.", 0.4, 0.80, 1, 2, 3),
        A("Improve seed and extension services", "Certified high-yield seed plus field advisory for farmers.", 0.5, 0.70, 1, 3, 2),
        A("Link farms to agro-processing", "Contract farming and value addition raise farm-gate prices.", 0.5, 0.60, 2, 3, 3),
    ]


class IndustryAgent(SectorAgent):
    sector = "industry"
    actions = [
        A("Support export manufacturing", "Simplify export procedures and cut input tariffs.", 0.8, 0.70, 1, 2, 2),
        A("Develop industrial zones and SME clusters", "Serviced land, shared facilities and utilities.", 0.6, 0.65, 2, 3, 4),
        A("Run a productivity and technology programme", "Co-fund automation and quality upgrades for factories.", 0.5, 0.70, 1, 3, 2),
        A("Align vocational skills with industry", "Train workers for the skills factories report missing.", 0.3, 0.60, 2, 3, 2),
    ]


class TourismAgent(SectorAgent):
    sector = "tourism"
    actions = [
        A("Improve air connectivity", "Negotiate more direct flights and visa facilitation.", 1.0, 0.70, 1, 2, 3),
        A("Promote eco and cultural tourism", "Reduce seasonality and spread visitors across regions.", 0.5, 0.75, 1, 3, 2),
        A("Target high-yield source markets", "Focused destination marketing in higher-spending markets.", 0.6, 0.65, 0, 2, 2),
        A("Raise hospitality skills and standards", "Certification and training to lift service quality.", 0.3, 0.70, 1, 3, 1),
    ]


class FinanceAgent(SectorAgent):
    sector = "finance"
    actions = [
        A("Widen SME credit access", "Credit guarantee schemes for small businesses.", 0.7, 0.70, 1, 2, 3),
        A("Scale digital payments and fintech", "Regulatory sandbox and interoperable payments.", 0.5, 0.75, 1, 2, 2),
        A("Deepen capital markets", "Corporate bond market and wider investor base.", 0.4, 0.55, 2, 3, 2),
        A("Extend rural financial inclusion", "Mobile banking and agent networks in rural areas.", 0.3, 0.65, 1, 3, 2),
    ]


class EnergyAgent(SectorAgent):
    sector = "energy"
    actions = [
        A("Expand renewable capacity", "Solar and wind reduce fuel imports.", 0.6, 0.70, 2, 3, 4),
        A("Modernise the grid and cut losses", "Smart metering and transmission upgrades.", 0.4, 0.75, 1, 3, 3),
        A("Industrial energy-efficiency programme", "Audits and incentives for large energy users.", 0.3, 0.80, 0, 2, 1),
        A("Reform to cost-reflective tariffs", "Predictable pricing attracts investment in generation.", 0.3, 0.60, 1, 2, 1),
    ]


class TransportAgent(SectorAgent):
    sector = "transport"
    actions = [
        A("Upgrade freight corridors", "Faster ports and rail lower logistics cost.", 0.5, 0.70, 2, 3, 4),
        A("Digitise logistics and customs", "Single window and cargo tracking cut waiting time.", 0.4, 0.75, 1, 2, 2),
        A("Expand rail and public transport", "Move people and goods more reliably.", 0.4, 0.65, 2, 4, 5),
        A("Maintain key arterial roads", "Fewer breakdowns and delays on main routes.", 0.3, 0.80, 0, 2, 3),
    ]


ALL_AGENTS = [
    AgricultureAgent(), IndustryAgent(), TourismAgent(),
    FinanceAgent(), EnergyAgent(), TransportAgent(),
]
