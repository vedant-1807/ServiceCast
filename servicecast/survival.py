"""Survival models on the drive-age scale with left truncation.

* Kaplan-Meier: non-parametric S(t), the honest first look.
* Weibull: S(t) = exp(-(t/lam)^k). Shape k < 1 is infant mortality, k > 1 is wear-out. Fitted by maximum
  likelihood with left truncation, optionally with per-drive hazard-ratio offsets so it can serve as the
  smooth baseline of a proportional-hazards model.
* Cox proportional hazards: h(t | x) = h0(t) exp(beta . x), ranks individual drives.
* Concordance index: the share of comparable pairs where the drive that failed first had the higher risk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy.optimize import minimize_scalar

SURVIVAL_COLS = ["entry", "exit", "event"]


# --------------------------------------------------------------------------- Kaplan-Meier
def fit_km(entry, exit, event, label: str | None = None, from_age: float = 0.0, to_age: float | None = None) -> KaplanMeierFitter:
    """Kaplan-Meier with left truncation: a drive first seen at age `entry` joins the risk set there.

    The curve can be restricted to the age range [from_age, to_age]: survival is then *conditional on reaching
    from_age* (earlier entries move up to it, drives gone before it are dropped) and drives still alive at
    to_age are censored there. That is the standard remedy when the risk set at some ages is a handful of
    drives, where one failure would otherwise send S(t) to zero.
    """
    entry, exit, event = (np.asarray(v, float) for v in (entry, exit, event))
    if to_age is not None:
        event = np.where(exit > to_age, 0.0, event)
        exit = np.minimum(exit, to_age)
    entry = np.maximum(entry, from_age)
    keep = exit > entry
    kmf = KaplanMeierFitter(label=label)
    kmf.fit(durations=exit[keep], event_observed=event[keep].astype(int), entry=entry[keep])
    kmf.from_age = float(from_age)
    kmf.to_age = float(to_age) if to_age is not None else float(exit.max())
    return kmf


def supported_age_range(entry, exit, min_at_risk: int = 100, step: float = 1.0) -> tuple[float, float, int]:
    """Longest contiguous age range over which at least ``min_at_risk`` drives are under observation.
    Groups that never reach the threshold use half their peak risk set (at least 10)."""
    entry, exit = np.asarray(entry, float), np.asarray(exit, float)
    grid = np.arange(np.floor(entry.min()), np.ceil(exit.max()) + step, step)
    n = at_risk(entry, exit, grid)
    thr = int(min_at_risk if n.max() >= min_at_risk else max(10, n.max() // 2))
    ok = np.r_[n >= thr, False]
    best, start = (0, 0), None
    for i, v in enumerate(ok):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    lo, hi = float(grid[best[0]]), float(grid[max(best[1] - 1, best[0])])
    return lo, hi, thr


def km_by_group(df: pd.DataFrame, group_col: str = "model_group", min_at_risk: int = 100) -> dict[str, KaplanMeierFitter]:
    """One conditional Kaplan-Meier per group over the age range its data actually supports."""
    out = {}
    for g, sub in df.groupby(group_col):
        lo, hi, thr = supported_age_range(sub["entry"], sub["exit"], min_at_risk)
        kmf = fit_km(sub["entry"], sub["exit"], sub["event"], label=str(g), from_age=lo, to_age=hi)
        kmf.min_at_risk = thr
        out[str(g)] = kmf
    return out


def at_risk(entry, exit, t) -> np.ndarray:
    """Number of drives under observation at each age in ``t`` (entry < t <= exit)."""
    entry = np.sort(np.asarray(entry, float))
    exit = np.sort(np.asarray(exit, float))
    t = np.asarray(t, float)
    entered = np.searchsorted(entry, t, side="left")  # entry < t
    left = np.searchsorted(exit, t, side="left")  # exit < t
    return entered - left


def km_curve(kmf: KaplanMeierFitter, grid, entry=None, exit=None) -> pd.DataFrame:
    """S(t) on a grid (NaN before the age the curve is conditioned on), with the at-risk count if the
    survival triple is given."""
    grid = np.asarray(grid, float)
    s = kmf.survival_function_at_times(grid).to_numpy(float)
    from_age, to_age = getattr(kmf, "from_age", 0.0), getattr(kmf, "to_age", np.inf)
    s = np.where((grid >= from_age) & (grid <= to_age), s, np.nan)
    out = pd.DataFrame({"age_days": grid, "survival": s})
    if entry is not None and exit is not None:
        out["at_risk"] = at_risk(entry, exit, grid)
    return out


def first_age_with_at_risk(entry, exit, min_at_risk: int = 100, grid=None) -> float:
    grid = np.arange(0, float(np.max(exit)) + 1, 1.0) if grid is None else np.asarray(grid, float)
    n = at_risk(entry, exit, grid)
    hit = np.nonzero(n >= min_at_risk)[0]
    return float(grid[hit[0]]) if len(hit) else float(grid[-1])


# --------------------------------------------------------------------------- Weibull
@dataclass
class Weibull:
    k: float  # shape
    lam: float  # scale, days
    n: int
    events: int
    method: str  # "mle" or "shared_shape"

    def cumhaz(self, t):
        return (np.asarray(t, float) / self.lam) ** self.k

    def survival(self, t):
        return np.exp(-self.cumhaz(t))

    def hazard(self, t):
        t = np.asarray(t, float)
        return (self.k / self.lam) * (t / self.lam) ** (self.k - 1)

    @property
    def median(self) -> float:
        return float(self.lam * np.log(2) ** (1 / self.k))

    def interval_prob(self, age, t0: float, t1: float, hazard_ratio=1.0):
        """P(fail in (age+t0, age+t1] | alive at age), with an optional multiplicative hazard ratio."""
        a = np.asarray(age, float)
        hr = np.asarray(hazard_ratio, float)
        base = self.cumhaz(a)
        return np.exp(-hr * (self.cumhaz(a + t0) - base)) - np.exp(-hr * (self.cumhaz(a + t1) - base))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["median_days"] = self.median
        d["annualized_failure_rate_at_1y"] = float(1 - self.survival(365 + 365) / self.survival(365))
        return d


def weibull_loglik(k: float, lam: float, entry, exit, event, offset=None) -> float:
    entry, exit, event = (np.asarray(v, float) for v in (entry, exit, event))
    off = np.ones_like(exit) if offset is None else np.asarray(offset, float)
    H = lambda t: (t / lam) ** k  # noqa: E731
    ll_event = event * (np.log(off) + np.log(k / lam) + (k - 1) * np.log(exit / lam))
    return float(ll_event.sum() - (off * (H(exit) - H(entry))).sum())


def fit_weibull(
    entry,
    exit,
    event,
    offset=None,
    k_fixed: float | None = None,
    prior_events: float = 0.0,
    k_bounds: tuple[float, float] = (0.2, 6.0),
) -> Weibull:
    """Maximum-likelihood Weibull for left-truncated, right-censored data.

    ``offset`` holds known per-drive hazard ratios (from a Cox model), turning this into the baseline of a
    Weibull proportional-hazards model. For a fixed shape the scale is closed form:
    lam^k = sum_i off_i (exit_i^k - entry_i^k) / (events + prior_events); ``prior_events`` adds a weak
    pseudo-count so groups with very few failures do not get an infinite scale.
    """
    entry, exit, event = (np.asarray(v, float) for v in (entry, exit, event))
    off = np.ones_like(exit) if offset is None else np.asarray(offset, float)
    d = float(event.sum())
    n = int(len(exit))

    def lam_for(k: float) -> float:
        return float(((off * (exit**k - entry**k)).sum() / (d + prior_events)) ** (1.0 / k))

    if k_fixed is not None:
        return Weibull(float(k_fixed), lam_for(k_fixed), n, int(d), "shared_shape")
    if d < 1:
        raise ValueError("need at least one event to fit the shape; pass k_fixed instead")

    def nll(k: float) -> float:
        return -weibull_loglik(k, lam_for(k), entry, exit, event, off)

    res = minimize_scalar(nll, bounds=k_bounds, method="bounded", options={"xatol": 1e-4})
    k = float(res.x)
    return Weibull(k, lam_for(k), n, int(d), "mle")


def fit_weibull_by_group(
    df: pd.DataFrame,
    group_col: str = "model_group",
    offset=None,
    min_events: int = 8,
    prior_events: float = 0.5,
) -> dict[str, Weibull]:
    """One Weibull per group. Groups with fewer than ``min_events`` failures borrow the pooled shape and
    get their own scale (closed form), which is far more stable than a free fit on two failures.
    The pooled fit is stored under the key ``"__pooled__"``."""
    off = None if offset is None else np.asarray(offset, float)
    pooled = fit_weibull(df["entry"], df["exit"], df["event"], off)
    out: dict[str, Weibull] = {"__pooled__": pooled}
    for g, idx in df.groupby(group_col).indices.items():
        sub = df.iloc[idx]
        sub_off = None if off is None else off[idx]
        w = None
        if sub["event"].sum() >= min_events:
            try:
                w = fit_weibull(sub["entry"], sub["exit"], sub["event"], sub_off)
            except Exception:  # pragma: no cover - numerical edge cases fall back below
                w = None
        if w is None:
            w = fit_weibull(sub["entry"], sub["exit"], sub["event"], sub_off, k_fixed=pooled.k, prior_events=prior_events)
        out[str(g)] = w
    return out


# --------------------------------------------------------------------------- Cox
def fit_cox(
    df: pd.DataFrame, features: list[str], penalizer: float = 0.01, strata: str | None = None, truncated: bool = True
) -> CoxPHFitter:
    """Cox proportional hazards with left truncation (``entry_col``). ``strata`` lets every hardware model keep
    its own baseline hazard, which is how we avoid assuming proportional hazards *across* models.
    ``truncated=False`` fits on a clock where every drive enters at time 0 (no entry column), which is what
    lifelines' residual-based diagnostics require."""
    cols = list(features) + ["exit", "event"] + (["entry"] if truncated else []) + ([strata] if strata else [])
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(
        df[cols],
        duration_col="exit",
        event_col="event",
        entry_col="entry" if truncated else None,
        strata=[strata] if strata else None,
    )
    return cph


def hazard_ratio(cph: CoxPHFitter, X: pd.DataFrame) -> np.ndarray:
    """exp(beta . x), un-centred, so a drive with no SMART warnings and 30 C has ratio 1."""
    params = cph.params_
    return np.exp(X[params.index].to_numpy(float) @ params.to_numpy(float))


def cox_table(cph: CoxPHFitter) -> pd.DataFrame:
    s = cph.summary
    return s[["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].rename(
        columns={"exp(coef)": "hazard_ratio", "exp(coef) lower 95%": "hr_lo95", "exp(coef) upper 95%": "hr_hi95"}
    )


def step_eval(times: np.ndarray, values: np.ndarray, t) -> np.ndarray:
    """Right-continuous step function lookup: value at the last time <= t, 0 before the first time."""
    idx = np.searchsorted(times, np.asarray(t, float), side="right") - 1
    return np.where(idx >= 0, values[np.clip(idx, 0, len(values) - 1)], 0.0)


def cox_breslow_interval_prob(cph: CoxPHFitter, X: pd.DataFrame, age, t0: float, t1: float) -> np.ndarray:
    """P(fail in (age+t0, age+t1] | alive at age) from an *unstratified* Cox fit using its Breslow baseline.
    Exact but lumpy: the baseline only jumps where a training failure happened."""
    ph = cph.predict_partial_hazard(X).to_numpy(float).ravel()
    bch = cph.baseline_cumulative_hazard_
    times = bch.index.to_numpy(float)
    H = bch.iloc[:, 0].to_numpy(float)
    a = np.asarray(age, float)
    base = step_eval(times, H, a)
    d0 = step_eval(times, H, a + t0) - base
    d1 = step_eval(times, H, a + t1) - base
    return np.exp(-ph * d0) - np.exp(-ph * d1)


def proportional_hazards_test(cph: CoxPHFitter, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Schoenfeld-residual test of the proportional-hazards assumption, one row per covariate."""
    from lifelines.statistics import proportional_hazard_test

    cols = list(features) + ["exit", "event"]
    res = proportional_hazard_test(cph, df[cols], time_transform="rank")
    return res.summary


# --------------------------------------------------------------------------- concordance
def c_index(time, risk_score, event) -> float:
    """Concordance index for a *risk* score (higher = fails sooner). Censoring-aware: only pairs where the
    earlier time is an observed failure are compared."""
    return float(concordance_index(np.asarray(time, float), -np.asarray(risk_score, float), np.asarray(event, int)))


def pairwise_concordance(time, risk_score, event) -> dict:
    """Small-data version that also returns the pair counts, for teaching."""
    t, r, e = (np.asarray(v, float) for v in (time, risk_score, event))
    pairs = conc = ties = 0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        later = t > t[i]
        pairs += int(later.sum())
        conc += int((r[later] < r[i]).sum())
        ties += int((r[later] == r[i]).sum())
    return {"pairs": pairs, "concordant": conc, "ties": ties, "c_index": (conc + 0.5 * ties) / pairs if pairs else float("nan")}
