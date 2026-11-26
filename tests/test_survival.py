import numpy as np
import pandas as pd

from servicecast.survival import (
    Weibull,
    at_risk,
    c_index,
    fit_km,
    fit_weibull,
    fit_weibull_by_group,
    pairwise_concordance,
    weibull_loglik,
)
from tests.conftest import weibull_cohort


def test_weibull_mle_recovers_shape_and_scale(cohort):
    w = fit_weibull(cohort["entry"], cohort["exit"], cohort["event"])
    assert w.method == "mle"
    assert abs(w.k - 1.5) < 0.25
    assert abs(w.lam - 2000) / 2000 < 0.15


def test_weibull_matches_lifelines_without_truncation():
    from lifelines import WeibullFitter

    rng = np.random.default_rng(0)
    life = 900 * (-np.log(1 - rng.random(3000))) ** (1 / 0.8)
    event = life <= 700
    exit = np.where(event, life, 700.0)
    ours = fit_weibull(np.zeros_like(exit), exit, event)
    ll = WeibullFitter().fit(exit, event)
    assert abs(ours.k - ll.rho_) < 0.02
    assert abs(ours.lam - ll.lambda_) / ll.lambda_ < 0.02


def test_fixed_shape_scale_is_closed_form():
    entry = np.array([0.0, 100.0, 50.0])
    exit = np.array([200.0, 300.0, 80.0])
    event = np.array([1, 0, 1])
    w = fit_weibull(entry, exit, event, k_fixed=1.0)
    assert w.method == "shared_shape"
    assert np.isclose(w.lam, (exit - entry).sum() / 2)  # exponential: total exposure / events


def test_offsets_scale_the_baseline():
    """Doubling every hazard ratio must halve the fitted baseline hazard (lam^k doubles)."""
    c = weibull_cohort(seed=3)
    w1 = fit_weibull(c["entry"], c["exit"], c["event"], k_fixed=1.5)
    w2 = fit_weibull(c["entry"], c["exit"], c["event"], offset=np.full(len(c), 2.0), k_fixed=1.5)
    assert np.isclose(w2.lam**1.5, 2 * w1.lam**1.5)


def test_interval_prob_is_a_conditional_probability():
    w = Weibull(k=1.4, lam=3000, n=1, events=1, method="mle")
    a = np.array([100.0, 1000.0, 2500.0])
    p = w.interval_prob(a, 0, 30)
    s = w.survival
    assert np.allclose(p, 1 - s(a + 30) / s(a))
    assert np.all(np.diff(p) > 0)  # wear-out: older drives are riskier
    # splitting the horizon into weeks adds up to the whole
    weeks = sum(w.interval_prob(a, 7 * i, 7 * (i + 1)) for i in range(4))
    assert np.allclose(weeks, w.interval_prob(a, 0, 28))
    # a hazard ratio of 2 doubles the cumulative hazard
    assert np.allclose(w.interval_prob(a, 0, 30, hazard_ratio=2.0), 1 - (s(a + 30) / s(a)) ** 2)


def test_loglik_prefers_truth():
    c = weibull_cohort(seed=5)
    args = (c["entry"], c["exit"], c["event"])
    assert weibull_loglik(1.5, 2000, *args) > weibull_loglik(0.8, 2000, *args)
    assert weibull_loglik(1.5, 2000, *args) > weibull_loglik(1.5, 600, *args)


def test_group_fit_falls_back_to_shared_shape_for_rare_failures():
    big = weibull_cohort(n=4000, seed=7, model="A")
    small = weibull_cohort(n=60, seed=8, model="B")
    df = pd.concat([big, small], ignore_index=True)
    df["model_group"] = df["model"]
    fits = fit_weibull_by_group(df, "model_group", min_events=8)
    assert fits["A"].method == "mle"
    assert fits["B"].method == "shared_shape"
    assert fits["B"].k == fits["__pooled__"].k


def test_km_with_truncation_and_at_risk(cohort):
    kmf = fit_km(cohort["entry"], cohort["exit"], cohort["event"], from_age=100)
    s = kmf.survival_function_at_times([100, 800, 1500]).to_numpy()
    assert s[0] == 1.0 and s[0] >= s[1] >= s[2] > 0
    n = at_risk(cohort["entry"], cohort["exit"], [0, 750, 5000])
    assert n[0] == 0 and n[1] > 0 and n[2] == 0


def test_concordance_index_basics():
    time = [40, 95, 120, 180, 230, 260, 320, 365]
    event = [1, 1, 0, 1, 0, 1, 1, 0]
    perfect = [1 - t / 400 for t in time]
    assert c_index(time, perfect, event) == 1.0
    res = pairwise_concordance(time, perfect, event)
    assert res["c_index"] == 1.0 and res["pairs"] == 7 + 6 + 4 + 2 + 1
    assert abs(c_index(time, [0.5] * 8, event) - 0.5) < 1e-9
