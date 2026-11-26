import numpy as np
import pandas as pd

from servicecast.montecarlo import histogram, plan, simulate_failures


def test_simulation_mean_matches_expected_and_groups_add_up():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.01, 5000)
    groups = np.where(np.arange(5000) % 3 == 0, "A", "B")
    totals, per_group = simulate_failures(p, groups, n_sims=3000, seed=1, chunk=500)
    assert totals.shape == (3000,)
    assert abs(totals.mean() - p.sum()) < 3 * np.sqrt(p.sum()) / np.sqrt(3000) * 3
    assert np.array_equal(per_group.sum(axis=1).to_numpy(), totals)
    assert abs(per_group["A"].mean() - p[groups == "A"].sum()) < 1.0


def test_plan_reports_quantiles_costs_and_candidates():
    risk = pd.DataFrame(
        {
            "serial_number": [f"S{i}" for i in range(2000)],
            "model": "M",
            "model_group": np.where(np.arange(2000) < 1500, "M", "Other"),
            "age": 500.0,
            "hazard_ratio": 1.0,
            "p_fail": np.r_[np.full(1990, 0.002), np.full(10, 0.3)],
            "horizon_days": 30,
        }
    )
    out = plan(risk, n_sims=2000, unit_cost=200, labor_cost=50, threshold=0.1, seed=0)
    assert out["fleet_size"] == 2000 and out["horizon_days"] == 30
    assert abs(out["expected_failures"] - (1990 * 0.002 + 3.0)) < 1e-6
    assert out["p50"] <= out["p90"] <= out["p95"]
    assert out["service_cost_p90"] == out["p90"] * 250
    assert out["proactive"]["drives_flagged"] == 10
    assert out["proactive"]["cost_to_replace_now"] == 2000.0
    assert 0 < out["proactive"]["share_of_expected_failures"] < 1
    assert [r["model_group"] for r in out["by_model"]] == ["M", "Other"] or len(out["by_model"]) == 2
    assert len(out["top_drives"]) == 10 or len(out["top_drives"]) == 25
    h = histogram(np.array([1, 2, 2, 3, 3, 3]))
    assert sum(h["counts"]) == 6
