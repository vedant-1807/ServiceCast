"""Monte Carlo over per-drive failure probabilities: from 'expect 140 failures' to 'stock 165 spares'.

Each drive's fate over the horizon is a Bernoulli draw with its own probability. Thousands of fleet-wide
draws give the distribution of the failure count, per hardware model, which is what parts planning needs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_failures(
    p, groups, n_sims: int = 5000, seed: int = 0, chunk: int = 256
) -> tuple[np.ndarray, pd.DataFrame]:
    """Draw every drive's fate ``n_sims`` times. Returns fleet totals (n_sims,) and per-group counts
    (n_sims x groups). Vectorised in chunks so 65k drives x 5k runs stays in a few hundred MB."""
    p = np.asarray(p, dtype=np.float32)
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    onehot = np.zeros((len(p), len(uniq)), dtype=np.float32)
    onehot[np.arange(len(p)), codes] = 1.0
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_sims, dtype=np.int64)
    per_group = np.zeros((n_sims, len(uniq)), dtype=np.int64)
    for start in range(0, n_sims, chunk):
        c = min(chunk, n_sims - start)
        u = rng.random((c, len(p)), dtype=np.float32) < p
        totals[start : start + c] = u.sum(axis=1)
        per_group[start : start + c] = np.rint(u.astype(np.float32) @ onehot).astype(np.int64)
    return totals, pd.DataFrame(per_group, columns=list(uniq))


def histogram(totals: np.ndarray, max_bins: int = 40) -> dict:
    lo, hi = int(totals.min()), int(totals.max())
    nb = min(max_bins, hi - lo + 1)
    counts, edges = np.histogram(totals, bins=nb, range=(lo - 0.5, hi + 0.5))
    centers = (edges[:-1] + edges[1:]) / 2
    return {"centers": centers.round(2).tolist(), "counts": counts.tolist()}


def plan(
    risk: pd.DataFrame,
    n_sims: int = 5000,
    unit_cost: float = 260.0,
    labor_cost: float = 45.0,
    threshold: float = 0.004,
    seed: int = 0,
    top_n: int = 25,
) -> dict:
    """Run the simulation on a risk table (needs ``p_fail`` and ``model_group``) and summarise it for planners:
    expected and P50/P90/P95 failures, service cost at P90, parts demand per model to stock at P90, and the
    proactive-replacement candidates above ``threshold``."""
    p = risk["p_fail"].to_numpy(float)
    groups = risk["model_group"].to_numpy()
    totals, per_group = simulate_failures(p, groups, n_sims=n_sims, seed=seed)
    q = lambda a, pct: float(np.percentile(a, pct))  # noqa: E731
    expected = float(p.sum())
    p50, p90, p95 = q(totals, 50), q(totals, 90), q(totals, 95)

    by_model = []
    for g in per_group.columns:
        m = groups == g
        by_model.append(
            {
                "model_group": g,
                "drives": int(m.sum()),
                "expected": float(p[m].sum()),
                "p50": q(per_group[g].to_numpy(), 50),
                "p90": q(per_group[g].to_numpy(), 90),
            }
        )
    by_model = sorted(by_model, key=lambda r: -r["expected"])

    flagged = p >= threshold
    expected_flagged = float(p[flagged].sum())
    top = risk.sort_values("p_fail", ascending=False).head(top_n)
    cols = [c for c in ["serial_number", "model", "age", "hazard_ratio", "p_fail"] if c in top]
    return {
        "n_sims": int(n_sims),
        "fleet_size": int(len(p)),
        "horizon_days": int(risk["horizon_days"].iloc[0]) if "horizon_days" in risk else None,
        "expected_failures": expected,
        "p05": q(totals, 5),
        "p50": p50,
        "p90": p90,
        "p95": p95,
        "histogram": histogram(totals),
        "unit_cost": unit_cost,
        "labor_cost": labor_cost,
        "expected_service_cost": expected * (unit_cost + labor_cost),
        "service_cost_p90": p90 * (unit_cost + labor_cost),
        "by_model": by_model,
        "proactive": {
            "threshold": threshold,
            "drives_flagged": int(flagged.sum()),
            "expected_failures_among_flagged": expected_flagged,
            "share_of_expected_failures": expected_flagged / expected if expected > 0 else 0.0,
            "cost_to_replace_now": float(flagged.sum()) * unit_cost,
        },
        "top_drives": top[cols].round({"age": 0, "hazard_ratio": 2, "p_fail": 5}).to_dict(orient="records"),
    }
