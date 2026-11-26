"""Build notebooks/ServiceCast.ipynb from source cells, then execute it with:

    python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/ServiceCast.ipynb
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r"""
# ServiceCast: forecasting hard-drive failures with survival analysis

**Question.** A data center with tens of thousands of drives loses some every day. How many will fail next month, which ones, and what should the spares budget be?

**Approach.** Treat each drive's lifetime as a *time-to-event* problem. Most drives have not failed yet (right-censoring) and most were installed before the data starts (left truncation), so ordinary regression and classification throw away or distort the information. Survival analysis uses it correctly:

1. **Kaplan-Meier** describes survival by hardware model without assuming a formula.
2. **Weibull** gives each model a smooth curve that extrapolates past the data, with a shape parameter that says whether failures are infant mortality or wear-out.
3. **Cox proportional hazards** ranks individual drives from their SMART health counters.
4. The per-drive probability `1 - S(t+h)/S(t)`, scaled by the Cox hazard ratio, summed over the fleet is the **monthly forecast**; drawn thousands of times it is a **Monte Carlo** distribution for cost, parts demand and proactive replacement.

**Data.** [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) via the Kaggle mirror [`backblaze/hard-drive-test-data`](https://www.kaggle.com/datasets/backblaze/hard-drive-test-data): one row per drive per day with model, failure flag and 90 SMART columns. The Kaggle snapshot holds 3.18M drive-day rows from 50 days of early 2016 (January 1-21 and April 1-29). The code loads any set of Backblaze quarterly files, so the same pipeline scales to the full year (25M+ rows) by passing `--source backblaze`.

The notebook mirrors the labs of the ServiceCast teaching page: data and censoring, Kaplan-Meier, Weibull, Cox and the concordance index, the forecast backtest, Monte Carlo planning, and the serving layer.
""")

code(r"""
import os, json, warnings, datetime as dt
from pathlib import Path
warnings.filterwarnings("ignore")
if Path.cwd().name == "notebooks":  # run from the repository root
    os.chdir(Path.cwd().parent)

import numpy as np, pandas as pd, polars as pl
import matplotlib as mpl, matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

from servicecast import data as D
from servicecast.survival import (fit_km, km_by_group, km_curve, supported_age_range, fit_weibull, fit_weibull_by_group,
                                  fit_cox, cox_table, hazard_ratio, proportional_hazards_test, c_index, pairwise_concordance)
from servicecast.forecast import ServiceCastModel, backtest, cv_penalizer, flat_rate, flat_rate_by_group
from servicecast.montecarlo import plan
from servicecast.pipeline import load_drive_days, DEFAULTS

FIG = Path("docs/figures"); FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, BAD, OK = "#15222b", "#5b6b75", "#b4231c", "#1f7a4d"
SERIES = ["#1079a3", "#c2410c", "#6d28d9", "#9a6b00"]  # fixed categorical order, validated for colour-vision deficiency
mpl.rcParams.update({"figure.dpi": 110, "figure.figsize": (9, 4.3), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "legend.frameon": False, "font.size": 10,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 4)
TRAIN_END, TEST_START = dt.date.fromisoformat(DEFAULTS["train_end"]), dt.date.fromisoformat(DEFAULTS["test_start"])
print("ready")
""")

md(r"""
## The data: drive-days

`load_drive_days` downloads the Kaggle snapshot once with `kagglehub` (it is public, no credentials needed), scans it lazily with Polars and caches a tidy parquet. Three quirks of the file are handled on the way in: missing SMART values are the string `NA`, the first day of each block is duplicated row-for-row, and `capacity_bytes` was written as the *bit pattern* of an int64 read as a double, so 4 TB appears as `1.98e-311`.
""")

code(r"""
dd = load_drive_days("kaggle")
dates = sorted(dd["date"].unique().to_list())
pd.Series({
    "drive-day rows": f"{len(dd):,}", "days present": len(dates), "first day": dates[0], "last day": dates[-1],
    "drives (serial numbers)": f"{dd['serial_number'].n_unique():,}", "hardware models": dd["model"].n_unique(),
    "failure rows": int(dd["failure"].sum()),
}).to_frame("value")
""")

code(r"""
bits = np.array([4000787030016], dtype=np.int64).view(np.float64)[0]
print(f"4 TB as the Kaggle file stores it: {bits!r} -> reinterpreted: {np.float64(bits).view(np.int64):,} bytes")
per_day = dd.group_by("date").agg(pl.len().alias("drives"), pl.col("failure").sum().alias("failures")).sort("date").to_pandas()
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(per_day["date"], per_day["failures"], width=0.8, color=SERIES[0])
ax.set(title="Failures per day. Two blocks: January 1-21 (training) and April 1-29 (held-out forecast month)", ylabel="failures")
ax.set_xlim(dt.date(2015, 12, 29), dt.date(2016, 5, 2)); plt.show()
print(f"drives present per day: {per_day.drives.min():,} to {per_day.drives.max():,}")
""")

md(r"""
## Lab 1. From drive-days to drives: censoring and left truncation

Survival analysis needs one record per drive: when we started watching it, when we stopped, and whether the stop was a failure. The natural clock is the drive's **age** (SMART 9, power-on hours / 24), not the calendar: a 3-year-old drive and a 3-week-old drive face different hazards.

* **Right-censoring**: a drive still running when the data ends did not fail, but we know it survived *at least* that long.
* **Left truncation**: a drive we first see at age 900 days tells us nothing about ages 0 to 899. It joins the risk set at 900. Ignoring this would make old survivors look immortal.

Covariates are taken from a drive's *first* day in the window, so nothing from its future leaks into its own record.
""")

code(r"""
drives = D.aggregate_drives(dd)
top = D.top_models(drives, 15)
drives["model_group"] = D.assign_model_group(drives["model"], top)
n_fail = int(drives["event"].sum())
print(f"{len(drives):,} drives: {n_fail} failed, {len(drives) - n_fail:,} censored. Exposure {drives['duration'].sum():,.0f} drive-days, "
      f"annualized failure rate {n_fail / drives['duration'].sum() * 365:.2%}. Dropped for bad age readings: {drives.attrs['dropped_bad_age']}")
drives[["serial_number", "model", "first_date", "last_date", "n_obs", "entry", "exit", "duration", "event", "smart_5", "smart_197"]].head(8)
""")

code(r"""
# sixteen drives on the age axis: a bar from entry to exit, x = failed, o = censored
rng = np.random.default_rng(4)
big = drives[drives["model"] == top[0]]
show = pd.concat([big[big.event == 1].sample(8, random_state=1), big[big.event == 0].sample(8, random_state=2)]).sort_values("entry")
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (_, d) in enumerate(show.iterrows()):
    ax.hlines(i, d.entry, d.exit, color=SERIES[0], lw=4, alpha=0.9)
    ax.plot(d.exit, i, marker="x" if d.event else "o", color=BAD if d.event else SERIES[0], ms=8, mfc="white" if not d.event else BAD, mew=2)
ax.set_yticks(range(len(show))); ax.set_yticklabels(show.serial_number, fontfamily="monospace", fontsize=8)
ax.set(xlabel="drive age (days)", title=f"Sixteen {top[0]} drives: observed only for the bar, x = failed, o = still running (censored)")
ax.grid(axis="y", alpha=0); plt.tight_layout(); plt.show()
""")

code(r"""
by_model = (drives.groupby("model_group").agg(drives=("serial_number", "size"), failures=("event", "sum"), drive_days=("duration", "sum"),
                                              median_age_days=("entry", "median"), capacity_tb=("capacity_tb", "median"))
            .assign(afr=lambda t: t.failures / t.drive_days * 365).sort_values("drives", ascending=False))
by_model.style.format({"drive_days": "{:,.0f}", "median_age_days": "{:,.0f}", "capacity_tb": "{:.1f}", "afr": "{:.2%}"})
""")

md(r"""
## Lab 2. Kaplan-Meier: the survival curve, done right and done wrong

Kaplan-Meier estimates `S(t)` = P(drive survives past age t) with no formula: at each failure age multiply by (1 - failures / drives at risk). Censored drives leave the risk set without counting as failures; left-truncated drives join it when first seen.

First, the two tempting shortcuts, on the calendar clock of the January window (21 days):
""")

code(r"""
jan = D.aggregate_drives(dd, end=TRAIN_END)
T, E = jan["duration"].to_numpy(), jan["event"].to_numpy()
s21 = lambda t, e: float(KaplanMeierFitter().fit(t, e).survival_function_at_times([21]).iloc[0])
pd.DataFrame({"method": ["Kaplan-Meier (censoring handled)", "Count every censored drive as a failure", "Drop censored drives, keep only failures"],
              "S(21 days)": [s21(T, E), s21(T, np.ones_like(E)), s21(T[E == 1], E[E == 1])],
              "drives used": [len(T), len(T), int(E.sum())]})
""")

md(r"""
Both shortcuts are catastrophically wrong: counting survivors as deaths says every drive dies within three weeks, and keeping only the failed drives says the same thing from the other direction. Only Kaplan-Meier uses the 57,000 survivors for what they are: evidence of survival.

Now the real curves, on the age axis by hardware model. With left truncation the risk set at some ages is tiny (a batch installed last week gives hundreds of drives at age 5 days and almost none at age 40), so each curve is shown **conditional on reaching the first age where at least 100 drives are under observation**, over the age range that stays above that threshold.
""")

code(r"""
kms = km_by_group(drives, min_at_risk=100)
grid = np.arange(0, drives["exit"].max() + 1, 5.0)
ranges = pd.DataFrame({g: {"from_age": k.from_age, "to_age": k.to_age, "min_at_risk": k.min_at_risk} for g, k in kms.items()}).T
fig, ax = plt.subplots(figsize=(9, 4.6))
shown = [g for g in by_model.index if g != "Other"][:6]
for i, g in enumerate(shown):
    c = km_curve(kms[g], grid).dropna()
    ax.step(c.age_days, c.survival, where="post", color=(SERIES + ["#555", "#999"])[i], lw=2, label=f"{g} (from age {kms[g].from_age:.0f})")
ax.set(xlabel="drive age (days)", ylabel="S(t) conditional on reaching the start age", title="Kaplan-Meier by hardware model, left truncation handled")
ax.set_ylim(0.9, 1.001); ax.legend(fontsize=8.5, loc="lower left"); plt.tight_layout(); plt.savefig(FIG / "km_by_model.png", bbox_inches="tight"); plt.show()
ranges.loc[shown]
""")

md(r"""
Even over a few hundred days the models separate: the Seagate 4 TB workhorse (`ST4000DM000`, 35,000 drives) loses about 5% of a cohort over its first 1,000 days while the HGST 4 TB drives lose a few tenths of a percent. That difference, not the fleet average, is what a parts planner needs per model.
""")

md(r"""
## Lab 3. Weibull: a formula for the curve, so you can extrapolate

Kaplan-Meier stops where the data stops. To forecast next month for a drive that is already 1,200 days old you need a curve that extends. Weibull is

$$S(t) = \exp\!\left(-(t/\lambda)^k\right), \qquad h(t) = \frac{k}{\lambda}\left(\frac{t}{\lambda}\right)^{k-1}$$

The shape `k` says how risk changes with age: `k < 1` infant mortality, `k = 1` constant hazard (the flat-rate assumption), `k > 1` wear-out. The scale `λ` sets the time units. It is fitted by maximum likelihood with left truncation: a failed drive contributes the density at its failure age, a censored drive its survival, and every drive is conditioned on having survived to its entry age.

Models with fewer than 8 failures cannot support a free shape, so they borrow the pooled shape and get their own scale in closed form, with half a pseudo-failure so a model with zero failures in the window does not get zero risk.
""")

code(r"""
wb = fit_weibull_by_group(drives, "model_group", min_events=8)
regime = lambda k: "infant mortality" if k < 0.9 else ("roughly constant" if k <= 1.1 else "wear-out")
wtab = pd.DataFrame({g: {"shape_k": w.k, "scale_days": w.lam, "drives": w.n, "failures": w.events, "method": w.method,
                         "median_life_years": w.median / 365, "hazard_regime": regime(w.k)} for g, w in wb.items()}).T
wtab = wtab.loc[["__pooled__"] + list(by_model.index)]
wtab.style.format({"shape_k": "{:.2f}", "scale_days": "{:,.0f}", "median_life_years": "{:.1f}"})
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
t = np.arange(1, 2001, 5.0)
for i, g in enumerate(shown[:4]):
    w, k = wb[g], kms[g]
    c = km_curve(k, grid).dropna()
    axes[0].step(c.age_days, c.survival, where="post", color=SERIES[i], lw=1.4, alpha=0.6)
    axes[0].plot(t[t >= k.from_age], w.survival(t[t >= k.from_age]) / w.survival(k.from_age), color=SERIES[i], lw=2.2, label=f"{g}  k={w.k:.2f}")
    axes[1].plot(t, w.hazard(t) * 1000, color=SERIES[i], lw=2.2, label=g)
km_end = kms[top[0]].to_age
for ax in axes:
    ax.set_xlim(0, 2000); ax.axvline(km_end, color=MUTED, ls="--", lw=1)
axes[0].text(km_end, 0.93, f" KM ends ({top[0]})", color=MUTED, fontsize=8)
axes[0].set(title="Weibull (solid) over Kaplan-Meier (thin), same start age", xlabel="age (days)", ylabel="S(t)")
axes[0].set_ylim(0.88, 1.002); axes[0].legend(fontsize=8.5, loc="lower left")
axes[1].set(title="Weibull hazard per 1,000 drive-days, given alive", xlabel="age (days)", ylabel="h(t) x 1000")
axes[1].set_ylim(0, min(1.0, axes[1].get_ylim()[1]))
plt.tight_layout(); plt.savefig(FIG / "weibull_hazard.png", bbox_inches="tight"); plt.show()
""")

md(r"""
The Weibull fit is where the forecast gets its ability to look past the observed ages: the Kaplan-Meier curve ends at the oldest observed age, the Weibull curve continues. The shapes are all above 1, i.e. hazard rising with age (wear-out), which a flat annual rate cannot represent. The fit is not perfect: the Seagate 4 TB curve drops in the first weeks (infant mortality) and then wears out, a bathtub that a single Weibull shape cannot bend into, so it understates the Kaplan-Meier curve by about a point at 1,000 days. A piecewise or two-component hazard is the natural refinement; for a 30-day forecast of drives that are mostly months or years old, the smooth curve is adequate and the per-drive SMART ratios do the rest.
""")

md(r"""
## Lab 4. Cox proportional hazards and the concordance index

Kaplan-Meier and Weibull describe a *population*. The Cox model ranks *individual* drives:

$$h(t \mid x) = h_0(t)\,\exp(\beta \cdot x)$$

The baseline hazard `h0` is left unspecified; the model learns `β`, and `exp(β·x)` is the drive's **hazard ratio** relative to a drive with no warnings. The covariates are SMART health flags observed at the start of the window: any reallocated sectors (SMART 5), reported uncorrectable errors (187), command timeouts (188), pending sectors (197), offline-uncorrectable sectors (198), plus temperature (194).

Everything from here on is fitted on the **January window only** and judged on **April**, so the evaluation is a true time-based holdout.
""")

code(r"""
train = jan.copy()
train["model_group"] = D.assign_model_group(train["model"], top)
X = pd.concat([D.smart_design(train), D.model_dummies(train["model_group"], top, reference=top[0])], axis=1)
d_full = pd.concat([X, train[["entry", "exit", "event"]]], axis=1)
cox_full = fit_cox(d_full, list(X.columns), penalizer=0.1)
print(f"training window: {len(train):,} drives, {int(train.event.sum())} failures, in-sample concordance {cox_full.concordance_index_:.3f}")
cox_table(cox_full).style.format({"coef": "{:.2f}", "hazard_ratio": "{:.2f}", "hr_lo95": "{:.2f}", "hr_hi95": "{:.2f}", "p": "{:.2g}"}) \
    .background_gradient(subset=["hazard_ratio"], cmap="Blues", vmin=0.5, vmax=6)
""")

md(r"""
**Why flags and not raw counts, and why a penalty?** The first version used `log1p` of the counters. On a three-week window the pending-sector count almost perfectly separates the drives that fail, so the fit ran toward infinity: the coefficient on log-pending hit 7, and a drive with 100 pending sectors got a hazard ratio of 10¹³. Those few drives then swallowed the whole fleet's exposure in the baseline estimate, and every ordinary drive was predicted to have zero risk (the forecast for April came out at 18 failures against 122 actual). Flags bound each hazard ratio by `exp(β)`, and the L2 penalty is chosen by 5-fold cross-validation **inside the training window**, scoring held-out drives by the log-loss of their predicted failure probability over their own observed window:
""")

code(r"""
# the cautionary tale, reproduced: log-counts with a weak penalty
Xlog = pd.DataFrame({f"log_{c}": np.log1p(train[c].fillna(0).clip(lower=0)) for c in ["smart_5", "smart_187", "smart_197", "smart_198"]})
d_log = pd.concat([Xlog, train[["entry", "exit", "event", "model_group"]]], axis=1)
cox_log = fit_cox(d_log, list(Xlog.columns), penalizer=0.01, strata="model_group")
print("log-count features, penalty 0.01: coefficients", dict(cox_log.params_.round(2)))
print(f"  -> largest hazard ratio in the training fleet: {hazard_ratio(cox_log, Xlog).max():.3g}")
cv = cv_penalizer(train, top, penalizers=(0.01, 0.03, 0.1, 0.3, 1.0), k=5)
PEN = float(cv.loc[cv.best, "penalizer"].iloc[0])
print(f"\ncross-validated L2 penalty (flags): {PEN}")
cv.style.format({"cv_log_loss": "{:.4f}", "cv_log_loss_sd": "{:.4f}"})
""")

code(r"""
# the production fit: Cox stratified by hardware model (each model keeps its own baseline hazard) with the SMART flags
model = ServiceCastModel.fit(train, top, penalizer=PEN, min_events=8)
tab = cox_table(model.cox)
tab.style.format({"coef": "{:.2f}", "hazard_ratio": "{:.2f}", "hr_lo95": "{:.2f}", "hr_hi95": "{:.2f}", "p": "{:.2g}"})
""")

md(r"""
Pending sectors roughly triple the hazard and offline-uncorrectable sectors multiply it by about five; reallocated sectors and temperature add little once those are known. The hazard ratios multiply, so a drive with both warnings is about fifteen times riskier than a clean drive of the same model and age.

**Checking proportional hazards.** The Schoenfeld-residual test in `lifelines` is not implemented for left-truncated fits, so it is run on the same covariates on the calendar clock of the window (every drive enters at day 0, no truncation). The per-model Weibull *shapes* above are the cross-model check: different shapes mean hazards are not proportional across models, which is exactly why the production model is **stratified by model** instead of using model dummies.
""")

code(r"""
cal = pd.concat([D.smart_design(train), pd.DataFrame({"entry": 0.0, "exit": train["duration"], "event": train["event"]})], axis=1)
cox_cal = fit_cox(cal, model.features, penalizer=PEN, truncated=False)  # calendar clock: no entry times
ph = proportional_hazards_test(cox_cal, cal, model.features)
ph.round(3)
""")

md(r"""
### The concordance index

Take every pair of drives where you know which failed first. The C-index is the share of those pairs where the model gave the earlier failure the higher risk: 0.5 is coin-flipping, 1.0 is perfect. Censoring matters: a pair whose earlier time is a censored drive is not comparable, because you do not know when it would have failed. On eight toy drives:
""")

code(r"""
toy = pd.DataFrame({"drive": [f"D{i}" for i in range(1, 9)], "observed_days": [40, 95, 120, 180, 230, 260, 320, 365],
                    "failed": [1, 1, 0, 1, 0, 1, 1, 0], "model_risk": [0.82, 0.61, 0.70, 0.55, 0.30, 0.48, 0.25, 0.20]})
toy["perfect_risk"] = 1 - toy.observed_days / 400
toy["shuffled_risk"] = np.random.default_rng(5).permutation(toy.model_risk)
rows = {c: pairwise_concordance(toy.observed_days, toy[c], toy.failed) for c in ["model_risk", "shuffled_risk", "perfect_risk"]}
display(toy); pd.DataFrame(rows).T
""")

md(r"""
## Lab 5. The forecast, and a backtest on the held-out month

For a drive alive at age `a`, the probability it fails within the next `h` days is

$$p = 1 - \frac{S(a+h)}{S(a)} = 1 - \exp\!\big(-\mathrm{HR}\,[H_m(a+h) - H_m(a)]\big)$$

with `H_m` the cumulative hazard of its model's Weibull curve and `HR` its Cox hazard ratio. The Weibull scale of each model is re-estimated *given* the hazard ratios (they enter the likelihood as offsets), so the hazard ratios redistribute risk among drives without inflating the total. Summing `p` over the fleet gives the expected failures; splitting the horizon into weeks gives a weekly forecast per model.

**Backtest design.** The forecast is made on **April 1** from that day's fleet snapshot (62,952 drives and their SMART values that morning) with the model fitted on January. It is scored against the failures that actually occurred over the following four weeks, in model x week cells, against three alternatives:

* *pooled flat rate*: January failures per drive-day x drives x days (the "we lost 1.2% last year" planner),
* *per-model flat rate*: the same, per hardware model,
* *Weibull, age only*: the per-model curves without SMART.
""")

code(r"""
snap = D.fleet_snapshot(dd, TEST_START)
outcomes = D.outcomes_after(dd, TEST_START, 28, snap["serial_number"])
bt = backtest(model, snap, outcomes, train, weeks=4)
print(f"fleet on {TEST_START}: {bt['fleet_size']:,} drives; failures in the next 4 weeks: {bt['horizon_total']['actual']}")
print("4-week totals:", {k: round(v, 1) for k, v in bt["horizon_total"].items()})
bt["by_week"].round(1)
""")

code(r"""
mae = pd.DataFrame(bt["mae"]).T
red = pd.DataFrame(bt["mae_reduction_vs_pooled_rate"]).T
display(mae.style.format("{:.2f}").set_caption("Mean absolute error of the forecast (failures) at three granularities"))
display(red.style.format("{:.0%}").set_caption("MAE reduction versus the pooled flat rate"))
pd.Series(bt["c_index"]).to_frame("C-index on the held-out month").round(3)
""")

code(r"""
w = bt["by_week"]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(w.week, w.baseline_pooled_rate, color=MUTED, ls="--", lw=2, label="pooled flat-rate baseline")
ax.plot(w.week, w.weibull_age_only, color=SERIES[1], lw=2, label="Weibull, age only")
ax.plot(w.week, w.servicecast, color=SERIES[0], lw=2.4, label="ServiceCast (age + SMART)")
ax.plot(w.week, w.actual, color=INK, marker="o", lw=1.5, label="actual")
for _, r in w.iterrows(): ax.annotate(int(r.actual), (r.week, r.actual), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=INK)
ax.set(xticks=w.week, xlabel="week after the April 1 forecast", ylabel="failures", title="Backtest: failures per week among the April 1 fleet, forecast made from January data")
ax.set_ylim(0, w[["actual", "servicecast", "baseline_pooled_rate"]].to_numpy().max() * 1.3); ax.legend(ncol=2, fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "backtest_weekly.png", bbox_inches="tight"); plt.show()
""")

code(r"""
bm = bt["by_model"].set_index("model_group").reindex([g for g in by_model.index if g in bt["by_model"].model_group.values]).head(9).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 4.8)); y = np.arange(len(bm)); h = 0.26
ax.barh(y + h, bm.baseline_pooled_rate, h, color=MUTED, alpha=0.6, label="pooled flat rate")
ax.barh(y, bm.servicecast, h, color=SERIES[0], label="ServiceCast")
ax.barh(y - h, bm.actual, h, color=INK, label="actual")
ax.set_yticks(y); ax.set_yticklabels(bm.index, fontsize=8.5); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0)
ax.set(xlabel="failures in the 4 weeks after April 1", title="Where the flat rate goes wrong: it spreads failures by drive count, not by model")
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading the backtest honestly.** Per model the survival forecast cuts the error of the pooled flat rate by a third to a half: the flat rate predicts 13 HGST failures (there were 0) and 63 Seagate 4 TB failures (there were 78). At the *fleet* level four weekly totals are too few to separate anything from Poisson noise, and a per-model flat rate is a strong competitor on counts over a 50-day snapshot where fleet aging barely moves. The SMART flags do not change the per-model totals (that is by construction) but they change **which** drives carry the risk, which is what the concordance index and the lift curve below measure.
""")

code(r"""
# lift: sort the April 1 fleet by predicted 28-day risk; what share of the month's failures sits in the riskiest x% of drives?
p_full = model.interval_prob(snap, 0, 28, use_smart=True); p_age = model.interval_prob(snap, 0, 28, use_smart=False)
ev = outcomes.set_index("serial_number").loc[snap.serial_number, "event"].to_numpy()
def lift(score):
    order = np.argsort(-score); c = np.cumsum(ev[order]) / ev.sum(); x = np.arange(1, len(score) + 1) / len(score); return x, c
fig, ax = plt.subplots(figsize=(9, 4.4))
for s, lab, col in [(p_full, "ServiceCast (age + SMART)", SERIES[0]), (p_age, "Weibull, age only", SERIES[1])]:
    x, c = lift(s); ax.plot(x * 100, c * 100, color=col, lw=2.2, label=lab)
ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1.2, label="random order")
ax.set(xscale="log", xlabel="share of fleet, riskiest first (%)", ylabel="share of the month's failures captured (%)", title="Lift: the riskiest few percent of drives hold a large share of next month's failures")
ax.set_xlim(0.05, 100); ax.legend(fontsize=9, loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "lift_curve.png", bbox_inches="tight"); plt.show()
rows = []
for pct in [0.5, 1, 2, 5, 10]:
    k = int(len(snap) * pct / 100)
    rows.append({"riskiest % of fleet": pct, "drives": k, "failures captured (ServiceCast)": int(ev[np.argsort(-p_full)][:k].sum()),
                 "failures captured (age only)": int(ev[np.argsort(-p_age)][:k].sum()), "of total failures": int(ev.sum())})
pd.DataFrame(rows)
""")

code(r"""
# calibration: group the fleet by predicted risk and compare with the observed failure rate
dec = pd.DataFrame({"p": p_full, "event": ev})
dec["bin"] = pd.qcut(dec.p.rank(method="first"), 10, labels=[f"decile {i}" for i in range(1, 11)])
cal_tab = dec.groupby("bin", observed=True).agg(drives=("p", "size"), predicted_failures=("p", "sum"), actual_failures=("event", "sum"))
cal_tab.loc["top 1%"] = [int(len(dec) * 0.01), dec.nlargest(int(len(dec) * 0.01), "p").p.sum(), dec.nlargest(int(len(dec) * 0.01), "p").event.sum()]
cal_tab.round(1)
""")

md(r"""
## Lab 6. Monte Carlo: from an expected count to a plan

An expected value is not a plan. Each drive's fate over the horizon is a Bernoulli draw with its own probability; drawing the whole fleet thousands of times gives the distribution of the failure count, overall and per model. Planners read off the P90 ("90% chance we need no more than this many spares"), the cost at P90, and the list of drives whose risk justifies a proactive swap.

First, a check against the held-out month: simulate the April 1 fleet over 28 days and see where the 122 actual failures fall.
""")

code(r"""
risk_apr1 = model.risk_table(snap, horizon_days=28)
mc_bt = plan(risk_apr1, n_sims=5000, seed=1)
print(f"April 1 fleet, 28 days: expected {mc_bt['expected_failures']:.1f}, P05 {mc_bt['p05']:.0f}, P50 {mc_bt['p50']:.0f}, P90 {mc_bt['p90']:.0f}, P95 {mc_bt['p95']:.0f}  |  actual {int(ev.sum())}")
""")

md(r"""
Now the live forecast: refit on every drive-day we have (January and April) and forecast the 30 days after the last observed day, April 29, 2016, for the 64,562 drives running that day.
""")

code(r"""
model_live = ServiceCastModel.fit(drives, top, penalizer=PEN, min_events=8)
snap_live = D.fleet_snapshot(dd, dates[-1])
risk = model_live.risk_table(snap_live, horizon_days=30)
mc = plan(risk, n_sims=5000, unit_cost=260, labor_cost=45, threshold=0.02, seed=0)
hist = mc["histogram"]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar(hist["centers"], hist["counts"], width=np.diff(hist["centers"]).mean() * 0.9 if len(hist["centers"]) > 1 else 0.9, color=SERIES[0])
for q, col, lab in [(mc["p50"], INK, "P50"), (mc["p90"], "#b45309", "P90")]:
    ax.axvline(q, color=col, ls="--", lw=1.5); ax.text(q, ax.get_ylim()[1] * 0.95, f" {lab} = {q:.0f}", color=col, fontsize=9, va="top")
ax.set(xlabel=f"failures in the 30 days after {dates[-1]}", ylabel="simulations", title=f"Monte Carlo over {mc['fleet_size']:,} drives, {mc['n_sims']:,} runs: expected {mc['expected_failures']:.1f}")
plt.tight_layout(); plt.savefig(FIG / "montecarlo_hist.png", bbox_inches="tight"); plt.show()
pd.Series({"expected failures": round(mc["expected_failures"], 1), "P50": mc["p50"], "P90 (plan to this)": mc["p90"], "P95": mc["p95"],
           "expected service cost ($260 part + $45 labor)": f"${mc['expected_service_cost']:,.0f}", "service cost at P90": f"${mc['service_cost_p90']:,.0f}"}).to_frame("value")
""")

code(r"""
parts = pd.DataFrame(mc["by_model"]).set_index("model_group")
display(parts.style.format({"expected": "{:.1f}", "p50": "{:.0f}", "p90": "{:.0f}"}).set_caption("Parts demand per model: stock to P90"))
pr = mc["proactive"]
print(f"Proactive replacement at a 30-day risk threshold of {pr['threshold']:.1%}: {pr['drives_flagged']} drives flagged, "
      f"carrying {pr['expected_failures_among_flagged']:.1f} of the {mc['expected_failures']:.1f} expected failures ({pr['share_of_expected_failures']:.0%}); "
      f"replacing them now costs ${pr['cost_to_replace_now']:,.0f}.")
pd.DataFrame(mc["top_drives"]).head(10)
""")

code(r"""
# the planner's trade-off: tighten or loosen the threshold
rows = []
for thr in [0.1, 0.05, 0.02, 0.01, 0.005, 0.002]:
    f = risk.p_fail >= thr
    rows.append({"threshold": f"{thr:.1%}", "drives flagged": int(f.sum()), "expected failures among them": risk.p_fail[f].sum(),
                 "share of expected failures": risk.p_fail[f].sum() / risk.p_fail.sum(), "cost to replace now": f.sum() * 260,
                 "cost per failure pre-empted": (f.sum() * 260 / risk.p_fail[f].sum()) if f.sum() else np.nan})
pd.DataFrame(rows).style.format({"expected failures among them": "{:.1f}", "share of expected failures": "{:.0%}", "cost to replace now": "${:,.0f}", "cost per failure pre-empted": "${:,.0f}"})
""")

md(r"""
At the top of the list the trade-off is easy: a handful of drives with pending and offline-uncorrectable sectors each carry a 20-60% chance of dying this month, and a $260 planned swap beats an unplanned failure with a rebuild. Further down the cost per failure pre-empted climbs into the thousands of dollars, and the right threshold depends on what an unplanned failure costs the operation, which is exactly the number the dashboard lets a planner dial in.

## System flow and the serving layer

```
raw drive-day CSVs (Kaggle / Backblaze)  ->  polars scan: dedupe, NA, capacity fix
      -> one record per drive (entry age, exit age, event, first-day SMART)
      -> Kaplan-Meier by model | Weibull by model | Cox (SMART flags, stratified by model)
      -> per-drive p = 1 - exp(-HR [H(a+h) - H(a)])
      -> monthly forecast (sum) + Monte Carlo (draws) -> cost, parts demand, replacement list
      -> artifacts/ -> FastAPI (servicecast.api) -> dashboard at /
```

`python -m servicecast.pipeline` writes every artifact; `uvicorn servicecast.api:app` serves them. The dashboard at `/` has the same controls as this notebook's Lab 6 (horizon, runs, costs, threshold) and recomputes every drive's probability for a new horizon from its stored age, model curve and hazard ratio. A quick in-process call:
""")

code(r"""
from fastapi.testclient import TestClient
from servicecast.api import app
if Path("artifacts/summary.json").exists():
    with TestClient(app) as client:
        f = client.get("/api/forecast", params={"horizon": 30}).json()
        print(f"GET /api/forecast?horizon=30 -> fleet {f['fleet_size']:,} on {f['fleet_date']}, expected failures {f['expected_failures']:.1f}; top models:",
              [(r['model_group'], round(r['expected'], 1)) for r in f['by_model'][:3]])
        s = client.post("/api/simulate", json={"horizon_days": 30, "n_sims": 2000, "threshold": 0.02}).json()
        print(f"POST /api/simulate -> P50 {s['p50']:.0f}, P90 {s['p90']:.0f}, cost at P90 ${s['service_cost_p90']:,.0f}, {s['proactive']['drives_flagged']} drives flagged")
else:
    print("run `python -m servicecast.pipeline` first to create the artifacts the API serves")
""")

md(r"""
## Limitations and next steps

* **Fifty days of data.** The Kaggle snapshot is two short blocks. Fleet aging barely moves between January and April, so on *counts* a per-model historical rate is as good as the survival forecast here; the survival framing earns its keep as the horizon lengthens and the fleet ages, and in the drive-level ranking (C-index 0.83 vs 0.70 for SMART alone and 0.77 for age alone). The same code runs on the full Backblaze year (`--source backblaze --names data_Q1_2016 ... data_Q4_2016`, 25M+ rows) for a twelve-month backtest.
* **SMART semantics differ by manufacturer.** Flags are robust but coarse; per-manufacturer thresholds and time-varying covariates (the counters' trajectories, not just their level at the forecast date) are the obvious upgrade.
* **Proportional hazards across models does not hold** (the Weibull shapes differ), hence the stratified fit. Within a model the Schoenfeld test on the calendar clock is the check shown above.
* **Calibration at the top.** Drives with several warnings get probabilities of 20-60%; with a handful of such drives per month the calibration there is uncertain. The decile table is the check to keep watching as more data arrives.

**References.** Backblaze Drive Stats (data and documentation); Kaggle mirror `backblaze/hard-drive-test-data`; Davidson-Pilon, *lifelines* (survival analysis in Python); Klein & Moeschberger, *Survival Analysis: Techniques for Censored and Truncated Data*.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
out = Path("notebooks/ServiceCast.ipynb")
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"wrote {out} with {len(cells)} cells")
