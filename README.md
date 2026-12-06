# AI Guardian

**Continuous Risk Intelligence for Autonomous Monitoring and Governance of Post-Deployment Artificial Intelligence Systems.**

## Architecture Overview

AI Guardian is structured as a modular monolith:
- **Backend (`backend/`)**: FastAPI, async SQLAlchemy 2.0, Alembic, Pydantic v2, and five independent monitoring engines (`drift`, `performance`, `fairness`, `safety`, `governance`).
- **Database (`infra/docker-compose.yml`)**: PostgreSQL 18 storing registered AI systems, raw telemetry events with data-quality metadata, and immutable historical metric snapshots.
- **Frontend (`frontend/`)**: React + TypeScript + Vite dashboard for risk monitoring, dimension breakdown, historical trends, and synthetic telemetry simulation.

## Local Development

### 1. Start PostgreSQL
```bash
docker compose -f infra/docker-compose.yml up -d
```

### 2. Backend Setup
```bash
cd backend
uv venv --python 3.12 .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
