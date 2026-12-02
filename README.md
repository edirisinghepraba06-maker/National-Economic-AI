# National Economic AI

A beginner-friendly implementation of the reference design: a coordinating **National Economic AI**
with a Data Engine, GDP Engine and AI Engine, six sector agents, and a human-approval decision workflow.

> The sample data in `data/` is **illustrative, not official statistics**. Replace it with real DCS / CBSL / Treasury data.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # optional: add GROQ_API_KEY for Groq-powered answers
uvicorn app.main:app --reload
```
Open http://localhost:8000 and press **Run full analysis** (or use *Load data* then *Run agents*).
API docs: http://localhost:8000/docs. Tests: `pytest -q`. With PostgreSQL: `docker compose up --build`.

The default Groq model is `openai/gpt-oss-120b`. Override it with `LLM_MODEL` in `.env` if needed.

## Where each part of the reference design lives

| Reference design box              | File                              |
|-----------------------------------|-----------------------------------|
| National Economic AI              | `app/national_ai.py`              |
| Data Engine                       | `app/engines/data_engine.py`      |
| GDP Engine                        | `app/engines/gdp_engine.py`       |
| AI Engine (RAG + LLM)             | `app/engines/rag.py`, `ai_engine.py` |
| Six sector agents                 | `app/agents/base_agent.py`, `sector_agents.py` |
| Government Decision Dashboard     | `app/workflow.py`, `app/static/dashboard.html` |
| FastAPI backend, auth, permissions| `app/main.py`, `app/security.py`  |
| PostgreSQL / SQLite               | `app/database.py`, `app/models.py`, `app/config.py` |

## What the dashboard shows
1. **National graph** - one plane, two futures: the *normal path* (current trend, no new decisions) and the path
   *with the agents' plans*, plus a target-growth line. Switch between *All agent plans* and *Approved only*:
   in the second view the green line only rises as people approve recommendations.
2. **Sector analysis** - pick any sector for its own normal-vs-plan graph, the agent's reading of it
   (trend, risk, chosen forecast model, back-test error). "All sectors" shows six small graphs; click one to drill in.
3. **Suggestions for each ministry** - below the graphs, one card per ministry with ranked actions,
   impact, confidence, start year, cost and the approval workflow.

## How the sector agents work (accuracy)
* **Forecasting:** each sector is forecast by six candidate models (average change, compound growth, recent growth,
  linear trend, exponential trend, damped Holt if statsmodels is installed). The model that predicted that sector's own
  past best in a rolling **back-test** wins. The back-test error also sets the 80% **uncertainty band**.
* **Decision rule:** an agent compares *forecast* growth (not just last year's) with the target and only plans when below it.
* **Action choice:** actions are ranked by `lift x confidence / cost` and added best-first until the gap is closed.
* **Scenario maths** (`gdp_engine.py`): effects are weighted by confidence, delayed by `lag_years`, phased in over
  `ramp_years`, discounted when actions overlap (`OVERLAP_DISCOUNT`) and capped (`MAX_SECTOR_UPLIFT_PCT`).
  The extra growth compounds year by year on top of the baseline.
* **Honest limits:** the lift, confidence, lag and cost numbers in `sector_agents.py` are **illustrative assumptions**.
  Replace them with ministry estimates or programme evaluations; the graph is only as good as those inputs.
  Ministry names are in `MINISTRIES` in `config.py`.

## Reading order for beginners
`config.py` -> `data_engine.py` -> `gdp_engine.py` -> `base_agent.py` -> `sector_agents.py` -> `national_ai.py` (`build_scenario`) -> `workflow.py` -> `main.py`

## How to extend
- **New sector agent:** add a class in `sector_agents.py`, add its name to `SECTORS` and `MINISTRIES` in `config.py`.
- **Existing database:** an older `economy.db` is upgraded automatically on start (new columns are added).
- **Real data:** put a CSV with columns `sector,year,gdp_value,source` in `data/`.
- **More documents for RAG:** drop `.md` / `.txt` files into `documents/`.
- **Real login:** replace `security.py` with OAuth/JWT.
- **Next.js frontend:** call the same REST endpoints that `dashboard.html` uses.

## Safety rule built into the design
AI can only create *recommendations*. Validation, approval and implementation each require a human
with the right role (`workflow.py`), so the system never approves its own suggestions.
