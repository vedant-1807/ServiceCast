"""From survival curves to a failure forecast, with baselines and a time-based backtest.

For a drive alive at age a, the chance it fails inside the next horizon h is 1 - S(a+h)/S(a). ServiceCast
uses each hardware model's Weibull curve for S and scales the hazard by the drive's Cox hazard ratio from its
SMART counters. Summing those probabilities over the fleet gives the expected failure count; the Monte Carlo
module turns the same probabilities into a distribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from .data import assign_model_group, smart_design
from .survival import Weibull, c_index, fit_cox, fit_weibull_by_group, hazard_ratio


@dataclass
class ServiceCastModel:
    """Per-model Weibull baseline x Cox SMART hazard ratios, fitted on left-truncated per-drive records."""

    cox: CoxPHFitter
    features: list[str]
    weibull: dict[str, Weibull]  # with SMART offsets: the calibrated baseline for the full model
    weibull_age_only: dict[str, Weibull]  # no offsets: the age-only comparison model
    top_models: list[str]
    other_label: str = "Other"
    meta: dict = field(default_factory=dict)

    # ---- fitting
    @classmethod
    def fit(cls, train: pd.DataFrame, top_models: list[str], penalizer: float = 0.1, min_events: int = 8) -> "ServiceCastModel":
        train = train.reset_index(drop=True).copy()
        train["model_group"] = assign_model_group(train["model"], top_models)
        X = smart_design(train)
        feats = list(X.columns)
        d = pd.concat([X, train[["entry", "exit", "event", "model_group"]]], axis=1)
        cox = fit_cox(d, feats, penalizer=penalizer, strata="model_group")
        hr = hazard_ratio(cox, X)
        weib = fit_weibull_by_group(train, "model_group", offset=hr, min_events=min_events)
        weib_age = fit_weibull_by_group(train, "model_group", offset=None, min_events=min_events)
        meta = {
            "n_drives": int(len(train)),
            "events": int(train["event"].sum()),
            "exposure_drive_days": float(train["duration"].sum()),
            "flat_rate_per_drive_day": float(train["event"].sum() / train["duration"].sum()),
            "penalizer": penalizer,
            "min_events": min_events,
        }
        return cls(cox, feats, weib, weib_age, list(top_models), meta=meta)

    def own_window_prob(self, drives: pd.DataFrame) -> np.ndarray:
        """P(fail during its own observed window | alive at entry) for per-drive records: the quantity whose
        Bernoulli log-loss we use for model selection."""
        snap = drives.rename(columns={"entry": "age"})
        p = np.empty(len(snap))
        d = snap["duration"].to_numpy(float)
        # interval_prob takes scalar horizons; group by duration to stay vectorised
        for dur in np.unique(d):
            m = d == dur
            p[m] = self.interval_prob(snap.loc[m], 0.0, float(dur), use_smart=True)
        return p

    # ---- helpers
    def groups(self, df: pd.DataFrame) -> pd.Series:
        return assign_model_group(df["model"], self.top_models, self.other_label)

    def _params(self, groups: pd.Series, table: dict[str, Weibull]) -> tuple[np.ndarray, np.ndarray]:
        pooled = table["__pooled__"]
        k = groups.map(lambda g: table.get(g, pooled).k).to_numpy(float)
        lam = groups.map(lambda g: table.get(g, pooled).lam).to_numpy(float)
        return k, lam

    def hazard_ratios(self, snap: pd.DataFrame) -> np.ndarray:
        return hazard_ratio(self.cox, smart_design(snap))

    def interval_prob(self, snap: pd.DataFrame, t0: float, t1: float, use_smart: bool = True) -> np.ndarray:
        """P(fail in (age+t0, age+t1] | alive at age) for every drive in a fleet snapshot."""
        groups = self.groups(snap)
        k, lam = self._params(groups, self.weibull if use_smart else self.weibull_age_only)
        hr = self.hazard_ratios(snap) if use_smart else np.ones(len(snap))
        a = snap["age"].to_numpy(float)
        base = (a / lam) ** k
        return np.exp(-hr * (((a + t0) / lam) ** k - base)) - np.exp(-hr * (((a + t1) / lam) ** k - base))

    def prob_by_week(self, snap: pd.DataFrame, weeks: int, week_len: int = 7, use_smart: bool = True) -> np.ndarray:
        return np.column_stack([self.interval_prob(snap, w * week_len, (w + 1) * week_len, use_smart) for w in range(weeks)])

    def risk_table(self, snap: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
        """One row per drive: age, model, hazard ratio, failure probability over the horizon."""
        out = snap[["serial_number", "model", "age", "capacity_tb"]].copy()
        out["model_group"] = self.groups(snap).to_numpy()
        out["hazard_ratio"] = self.hazard_ratios(snap)
        out["p_fail"] = self.interval_prob(snap, 0, horizon_days, use_smart=True)
        out["p_fail_age_only"] = self.interval_prob(snap, 0, horizon_days, use_smart=False)
        out["horizon_days"] = horizon_days
        return out.sort_values("p_fail", ascending=False).reset_index(drop=True)


def bernoulli_log_loss(event, p, eps: float = 1e-9) -> float:
    e = np.asarray(event, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-(e * np.log(p) + (1 - e) * np.log(1 - p)).mean())


def cv_penalizer(
    train: pd.DataFrame,
    top_models: list[str],
    penalizers=(0.01, 0.03, 0.1, 0.3, 1.0),
    k: int = 5,
    seed: int = 0,
    min_events: int = 8,
) -> pd.DataFrame:
    """Pick the Cox L2 penalty by k-fold cross-validation *inside the training window*: fit on k-1 folds of
    drives, score the held-out drives' failure probability over their own observed window by Bernoulli
    log-loss. Returns one row per penalizer with the mean held-out log-loss (lower is better)."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, k, len(train))
    rows = []
    for pen in penalizers:
        losses = []
        for f in range(k):
            fit_df = train[folds != f]
            hold = train[folds == f]
            m = ServiceCastModel.fit(fit_df, top_models, penalizer=pen, min_events=min_events)
            losses.append(bernoulli_log_loss(hold["event"], m.own_window_prob(hold)))
        rows.append({"penalizer": pen, "cv_log_loss": float(np.mean(losses)), "cv_log_loss_sd": float(np.std(losses))})
    out = pd.DataFrame(rows).sort_values("penalizer").reset_index(drop=True)
    out["best"] = out["cv_log_loss"] == out["cv_log_loss"].min()
    return out


# --------------------------------------------------------------------------- baselines
def flat_rate(train: pd.DataFrame) -> float:
    """Failures per drive-day over the training window: the 'we lost X% last year' planner's number."""
    return float(train["event"].sum() / train["duration"].sum())


def flat_rate_by_group(train: pd.DataFrame, group_col: str = "model_group") -> pd.Series:
    g = train.groupby(group_col)
    return g["event"].sum() / g["duration"].sum()


# --------------------------------------------------------------------------- backtest
def weekly_actuals(outcomes: pd.DataFrame, weeks: int, week_len: int = 7) -> np.ndarray:
    """Failures per week among the fleet, from the per-drive outcomes table (time is days from window start)."""
    t = outcomes["time"].to_numpy(int)
    e = outcomes["event"].to_numpy(int) == 1
    return np.array([int(((t > w * week_len) & (t <= (w + 1) * week_len) & e).sum()) for w in range(weeks)])


def backtest(
    model: ServiceCastModel,
    snap: pd.DataFrame,
    outcomes: pd.DataFrame,
    train: pd.DataFrame,
    weeks: int = 4,
    week_len: int = 7,
) -> dict:
    """Score a forecast made from ``snap`` (the fleet on the forecast date) against what actually happened.

    Cells are hardware model x week. Four forecasters are compared on every cell:
    the pooled flat rate, the per-model flat rate, the age-only Weibull and the full ServiceCast model.
    """
    snap = snap.reset_index(drop=True)
    outcomes = outcomes.set_index("serial_number").loc[snap["serial_number"]].reset_index()
    groups = model.groups(snap)
    train = train.copy()
    train["model_group"] = assign_model_group(train["model"], model.top_models, model.other_label)
    rate = flat_rate(train)
    rate_g = flat_rate_by_group(train)

    p_full = model.prob_by_week(snap, weeks, week_len, use_smart=True)
    p_age = model.prob_by_week(snap, weeks, week_len, use_smart=False)
    t = outcomes["time"].to_numpy(int)
    e = outcomes["event"].to_numpy(int) == 1

    rows = []
    for g in list(model.top_models) + [model.other_label]:
        m = (groups == g).to_numpy()
        n = int(m.sum())
        if n == 0:
            continue
        for w in range(weeks):
            in_week = (t > w * week_len) & (t <= (w + 1) * week_len) & e
            rows.append(
                {
                    "model_group": g,
                    "week": w + 1,
                    "drives": n,
                    "actual": int((in_week & m).sum()),
                    "baseline_pooled_rate": rate * n * week_len,
                    "baseline_model_rate": float(rate_g.get(g, rate)) * n * week_len,
                    "weibull_age_only": float(p_age[m, w].sum()),
                    "servicecast": float(p_full[m, w].sum()),
                }
            )
    cells = pd.DataFrame(rows)
    forecasters = ["baseline_pooled_rate", "baseline_model_rate", "weibull_age_only", "servicecast"]

    def mae(df: pd.DataFrame) -> dict:
        return {f: float((df[f] - df["actual"]).abs().mean()) for f in forecasters}

    by_week = cells.groupby("week")[["actual"] + forecasters].sum().reset_index()
    by_model = cells.groupby("model_group")[["actual"] + forecasters].sum().reset_index()
    horizon = horizon_total = {f: float(cells[f].sum()) for f in forecasters}
    horizon_total = {"actual": int(cells["actual"].sum()), **horizon}

    # ranking quality over the whole window
    h = weeks * week_len
    score_full = model.interval_prob(snap, 0, h, use_smart=True)
    score_age = model.interval_prob(snap, 0, h, use_smart=False)
    score_smart = model.hazard_ratios(snap)
    cidx = {
        "servicecast": c_index(t, score_full, e),
        "weibull_age_only": c_index(t, score_age, e),
        "smart_hazard_ratio_only": c_index(t, score_smart, e),
    }
    mae_tables = {"model_x_week": mae(cells), "week_totals": mae(by_week), "model_totals": mae(by_model)}
    improvement = {
        level: {f: 1 - m[f] / m["baseline_pooled_rate"] if m["baseline_pooled_rate"] > 0 else float("nan") for f in forecasters}
        for level, m in mae_tables.items()
    }
    return {
        "cells": cells,
        "by_week": by_week,
        "by_model": by_model,
        "horizon_total": horizon_total,
        "mae": mae_tables,
        "mae_reduction_vs_pooled_rate": improvement,
        "c_index": cidx,
        "weeks": weeks,
        "week_len": week_len,
        "fleet_size": int(len(snap)),
        "flat_rate_per_drive_day": rate,
    }
