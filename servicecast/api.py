"""FastAPI service over the pipeline artifacts, with the planning dashboard served at ``/``.

    uvicorn servicecast.api:app --reload

Set ``SERVICECAST_ARTIFACTS`` to point at a different artifacts directory.
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .montecarlo import plan
from .survival import Weibull

STATIC = Path(__file__).parent / "static"


class Store:
    """Everything the API needs, loaded once from the artifacts directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not (self.root / "summary.json").exists():
            raise FileNotFoundError(f"no artifacts in {self.root.resolve()}; run `python -m servicecast.pipeline` first")
        self.summary = json.loads((self.root / "summary.json").read_text())
        self.groups = json.loads((self.root / "model_groups.json").read_text())
        raw = json.loads((self.root / "weibull_params.json").read_text())
        self.weibull = {g: Weibull(**{k: v["full"][k] for k in ("k", "lam", "n", "events", "method")}) for g, v in raw.items()}
        self.weibull_age_only = {g: Weibull(**{k: v["age_only"][k] for k in ("k", "lam", "n", "events", "method")}) for g, v in raw.items()}
        self.km = pd.read_csv(self.root / "km_curves.csv")
        self.risk = pd.read_parquet(self.root / "fleet_risk.parquet")
        self.montecarlo = json.loads((self.root / "montecarlo.json").read_text())
        self.backtest = {
            "by_week": pd.read_csv(self.root / "backtest_by_week.csv").to_dict(orient="records"),
            "by_model": pd.read_csv(self.root / "backtest_by_model.csv").to_dict(orient="records"),
            **self.summary["backtest"],
        }
        self.cox = pd.read_csv(self.root / "cox_coefficients_stratified.csv", index_col=0)

    def risk_for_horizon(self, horizon_days: int) -> pd.DataFrame:
        """Recompute every drive's failure probability for another horizon from its age, model curve and
        hazard ratio: p = 1 - exp(-HR * (H(age + h) - H(age)))."""
        r = self.risk.copy()
        if horizon_days == int(r["horizon_days"].iloc[0]):
            return r.sort_values("p_fail", ascending=False).reset_index(drop=True)
        pooled = self.weibull["__pooled__"]
        k = r["model_group"].map(lambda g: self.weibull.get(g, pooled).k).to_numpy(float)
        lam = r["model_group"].map(lambda g: self.weibull.get(g, pooled).lam).to_numpy(float)
        a = r["age"].to_numpy(float)
        hr = r["hazard_ratio"].to_numpy(float)
        r["p_fail"] = 1 - np.exp(-hr * (((a + horizon_days) / lam) ** k - (a / lam) ** k))
        r["horizon_days"] = horizon_days
        return r.sort_values("p_fail", ascending=False).reset_index(drop=True)


store: Store | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store
    store = Store(os.environ.get("SERVICECAST_ARTIFACTS", "artifacts"))
    yield


app = FastAPI(
    title="ServiceCast",
    version=__version__,
    description="Hard-drive failure forecasting: survival models, monthly forecast, Monte Carlo planning.",
    lifespan=lifespan,
)


def _store() -> Store:
    if store is None:
        raise HTTPException(503, "artifacts not loaded")
    return store


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> str:
    return (STATIC / "dashboard.html").read_text()


@app.get("/api/health")
def health() -> dict:
    s = _store()
    return {"status": "ok", "version": __version__, "fleet_size": int(len(s.risk)), "generated_at": s.summary["generated_at"]}


@app.get("/api/summary")
def summary() -> dict:
    return _store().summary


@app.get("/api/models")
def models() -> dict:
    s = _store()
    rows = []
    for g in s.groups["groups"]:
        w = s.weibull[g["model_group"]]
        wa = s.weibull_age_only[g["model_group"]]
        rows.append(
            {
                **g,
                "weibull_shape_k": w.k,
                "weibull_scale_days": w.lam,
                "weibull_method": w.method,
                "age_only_shape_k": wa.k,
                "age_only_scale_days": wa.lam,
                "median_life_days": wa.median,
                "hazard_regime": "infant mortality" if wa.k < 0.9 else ("constant" if wa.k <= 1.1 else "wear-out"),
            }
        )
    return {"reference_model": s.groups["reference_model"], "models": rows, "pooled": s.weibull_age_only["__pooled__"].to_dict()}


@app.get("/api/survival/{model_group}")
def survival(model_group: str, max_age: int = Query(2500, ge=100, le=6000)) -> dict:
    s = _store()
    km = s.km[(s.km["model_group"] == model_group) & (s.km["age_days"] <= max_age)]
    if km.empty and model_group not in s.weibull_age_only:
        raise HTTPException(404, f"unknown model group {model_group!r}")
    w = s.weibull_age_only.get(model_group, s.weibull_age_only["__pooled__"])
    grid = np.arange(0, max_age + 1, 10.0)
    from_age = float(km["from_age"].iloc[0]) if not km.empty else 0.0
    return {
        "model_group": model_group,
        "kaplan_meier": {"age_days": km["age_days"].tolist(), "survival": km["survival"].round(5).tolist(), "at_risk": km["at_risk"].tolist(), "from_age": from_age},
        "weibull": {
            "k": w.k,
            "lam": w.lam,
            "age_days": grid.tolist(),
            "survival": (w.survival(grid) / w.survival(from_age)).round(5).tolist(),
            "hazard_per_1000_drive_days": (w.hazard(np.maximum(grid, 1.0)) * 1000).round(4).tolist(),
        },
    }


@app.get("/api/forecast")
def forecast(horizon: int = Query(30, ge=1, le=365)) -> dict:
    s = _store()
    r = s.risk_for_horizon(horizon)
    by_model = (
        r.groupby("model_group")
        .agg(drives=("p_fail", "size"), expected=("p_fail", "sum"), expected_age_only=("p_fail_age_only", "sum"))
        .sort_values("expected", ascending=False)
        .reset_index()
    )
    return {
        "fleet_date": s.summary["live_forecast"]["fleet_date"],
        "horizon_days": horizon,
        "fleet_size": int(len(r)),
        "expected_failures": float(r["p_fail"].sum()),
        "by_model": by_model.to_dict(orient="records"),
    }


class SimulateRequest(BaseModel):
    horizon_days: int = Field(30, ge=1, le=365)
    n_sims: int = Field(5000, ge=100, le=20000)
    unit_cost: float = Field(260.0, ge=0)
    labor_cost: float = Field(45.0, ge=0)
    threshold: float = Field(0.004, ge=0, le=1)
    seed: int = 0


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict:
    s = _store()
    r = s.risk_for_horizon(req.horizon_days)
    return plan(r, n_sims=req.n_sims, unit_cost=req.unit_cost, labor_cost=req.labor_cost, threshold=req.threshold, seed=req.seed)


@app.get("/api/drives/top")
def top_drives(n: int = Query(50, ge=1, le=1000), horizon: int = Query(30, ge=1, le=365)) -> dict:
    s = _store()
    r = s.risk_for_horizon(horizon).head(n)
    return {"horizon_days": horizon, "drives": r.round({"age": 0, "hazard_ratio": 3, "p_fail": 6, "p_fail_age_only": 6}).to_dict(orient="records")}


@app.get("/api/backtest")
def backtest() -> dict:
    return _store().backtest


@app.get("/api/cox")
def cox() -> dict:
    s = _store()
    return {"coefficients": s.cox.reset_index().rename(columns={"covariate": "feature", "index": "feature"}).to_dict(orient="records")}
