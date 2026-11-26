import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """A tiny synthetic artifacts directory with every file the API reads."""
    rng = np.random.default_rng(0)
    n = 500
    groups = np.where(np.arange(n) < 400, "ST4000DM000", "Other")
    risk = pd.DataFrame(
        {
            "serial_number": [f"S{i:04d}" for i in range(n)],
            "model": groups,
            "age": rng.uniform(100, 1500, n),
            "capacity_tb": 4.0,
            "model_group": groups,
            "hazard_ratio": np.exp(rng.normal(0, 0.3, n)),
            "p_fail": rng.uniform(0.0005, 0.01, n),
            "p_fail_age_only": rng.uniform(0.0005, 0.01, n),
            "horizon_days": 30,
        }
    )
    risk.to_parquet(tmp_path / "fleet_risk.parquet", index=False)
    w = {"k": 1.3, "lam": 5000.0, "n": 400, "events": 10, "method": "mle"}
    json.dump({g: {"full": w, "age_only": w} for g in ["__pooled__", "ST4000DM000", "Other"]}, open(tmp_path / "weibull_params.json", "w"))
    json.dump(
        {
            "top_models": ["ST4000DM000"],
            "reference_model": "ST4000DM000",
            "groups": [
                {"model_group": "ST4000DM000", "drives": 400, "failures": 10, "drive_days": 8000.0, "capacity_tb": 4.0},
                {"model_group": "Other", "drives": 100, "failures": 2, "drive_days": 2000.0, "capacity_tb": 3.0},
            ],
        },
        open(tmp_path / "model_groups.json", "w"),
    )
    grid = np.arange(0, 2001, 10.0)
    km = pd.concat(
        [pd.DataFrame({"age_days": grid, "survival": np.exp(-(grid / 5000) ** 1.3), "at_risk": 300, "model_group": g, "from_age": 100.0, "to_age": 1900.0, "min_at_risk": 100}) for g in ["ST4000DM000", "Other"]]
    )
    km.to_csv(tmp_path / "km_curves.csv", index=False)
    json.dump({"expected_failures": 2.5, "p50": 2, "p90": 5}, open(tmp_path / "montecarlo.json", "w"))
    pd.DataFrame({"week": [1, 2], "actual": [3, 4], "baseline_pooled_rate": [3.2, 3.2], "baseline_model_rate": [3.1, 3.1], "weibull_age_only": [3.5, 3.6], "servicecast": [3.4, 3.7]}).to_csv(tmp_path / "backtest_by_week.csv", index=False)
    pd.DataFrame({"model_group": ["ST4000DM000", "Other"], "actual": [6, 1], "baseline_pooled_rate": [5, 1.4], "baseline_model_rate": [5.2, 1.0], "weibull_age_only": [6.1, 1.0], "servicecast": [6.3, 0.8]}).to_csv(tmp_path / "backtest_by_model.csv", index=False)
    pd.DataFrame({"covariate": ["pending_flag"], "coef": [1.0], "hazard_ratio": [2.7], "hr_lo95": [1.8], "hr_hi95": [4.0], "p": [1e-6]}).set_index("covariate").to_csv(tmp_path / "cox_coefficients_stratified.csv")
    json.dump(
        {
            "generated_at": "2026-01-01T00:00:00",
            "config": {"min_events": 8, "horizon_days": 30},
            "data": {"drive_day_rows": 1000, "days": 5, "first_date": "2016-01-01", "last_date": "2016-01-05", "drives": n, "models": 2, "failures": 12, "annualized_failure_rate": 0.02},
            "backtest": {"forecast_date": "2016-01-03", "weeks": 2, "fleet_size": n, "horizon_total": {"actual": 7}, "mae": {}, "mae_reduction_vs_pooled_rate": {}, "c_index": {"servicecast": 0.8}},
            "live_forecast": {"fleet_date": "2016-01-05", "fleet_size": n, "horizon_days": 30, "expected_failures": 2.5, "p50": 2, "p90": 5, "service_cost_p90": 1525.0, "drives_flagged": 3},
        },
        open(tmp_path / "summary.json", "w"),
    )
    monkeypatch.setenv("SERVICECAST_ARTIFACTS", str(tmp_path))
    return tmp_path


def test_endpoints_round_trip(artifacts):
    from servicecast.api import app

    with TestClient(app) as c:
        assert c.get("/api/health").json()["fleet_size"] == 500
        assert "<title>ServiceCast dashboard</title>" in c.get("/").text
        models = c.get("/api/models").json()
        assert {m["model_group"] for m in models["models"]} == {"ST4000DM000", "Other"}
        assert models["models"][0]["hazard_regime"] == "wear-out"
        surv = c.get("/api/survival/Other?max_age=1500").json()
        assert len(surv["kaplan_meier"]["age_days"]) == 151 and surv["weibull"]["k"] == 1.3
        assert c.get("/api/survival/nope").status_code == 404

        f30 = c.get("/api/forecast").json()
        f60 = c.get("/api/forecast?horizon=60").json()
        assert f60["expected_failures"] > f30["expected_failures"] > 0
        assert sum(r["expected"] for r in f30["by_model"]) == pytest.approx(f30["expected_failures"])

        sim = c.post("/api/simulate", json={"n_sims": 1000, "horizon_days": 30, "threshold": 0.009, "unit_cost": 100, "labor_cost": 0}).json()
        assert sim["n_sims"] == 1000 and sim["p50"] <= sim["p90"]
        assert sim["service_cost_p90"] == sim["p90"] * 100
        assert sim["proactive"]["drives_flagged"] > 0
        assert c.post("/api/simulate", json={"n_sims": 10**7}).status_code == 422

        top = c.get("/api/drives/top?n=5").json()["drives"]
        assert len(top) == 5 and top[0]["p_fail"] >= top[-1]["p_fail"]
        bt = c.get("/api/backtest").json()
        assert len(bt["by_week"]) == 2 and bt["c_index"]["servicecast"] == 0.8
        assert c.get("/api/cox").json()["coefficients"][0]["hazard_ratio"] == 2.7
