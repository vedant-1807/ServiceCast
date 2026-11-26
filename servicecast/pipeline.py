"""End-to-end run: raw drive-days -> per-drive records -> survival models -> backtest -> live forecast
-> Monte Carlo -> artifacts the API and notebook read.

    python -m servicecast.pipeline --source kaggle
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from . import data as D
from .forecast import ServiceCastModel, backtest, cv_penalizer
from .montecarlo import plan
from .survival import cox_table, fit_cox, km_by_group, km_curve

DEFAULTS = dict(
    train_end="2016-01-21",  # last day of the January block in the Kaggle snapshot
    test_start="2016-04-01",  # forecast date: first day of the April block
    weeks=4,
    horizon_days=30,
    top_k=15,
    n_sims=5000,
    unit_cost=260.0,
    labor_cost=45.0,
    threshold=0.004,
    min_events=8,
    penalizer=None,  # None = choose by cross-validation inside the training window
    penalizer_grid=(0.01, 0.03, 0.1, 0.3, 1.0),
    cv_folds=5,
)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)[:10]
    raise TypeError(f"not serialisable: {type(o)}")


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def load_drive_days(source: str = "kaggle", cache: str | Path = "data/interim/drive_days.parquet", names=None) -> pl.DataFrame:
    """Kaggle snapshot by default; ``source='backblaze'`` with ``names=['data_Q1_2016', ...]`` for more quarters."""
    paths = D.kaggle_csv_paths() if source == "kaggle" else D.backblaze_csv_paths(names or ["data_Q1_2016"])
    return D.collect_drive_days(paths, cache=cache)


def run(dd: pl.DataFrame, out_dir: str | Path = "artifacts", processed_dir: str | Path = "data/processed", **cfg) -> dict:
    cfg = {**DEFAULTS, **cfg}
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = Path(processed_dir)
    proc.mkdir(parents=True, exist_ok=True)
    train_end = dt.date.fromisoformat(cfg["train_end"])
    test_start = dt.date.fromisoformat(cfg["test_start"])
    dates = sorted(dd["date"].unique().to_list())
    last_date = dates[-1]

    # ---- 1. drive-days -> drives
    train = D.aggregate_drives(dd, end=train_end)
    drives = D.aggregate_drives(dd)
    top = D.top_models(drives, cfg["top_k"])
    for frame in (train, drives):
        frame["model_group"] = D.assign_model_group(frame["model"], top)
    train.to_parquet(proc / "drives_train.parquet", index=False)
    drives.to_parquet(proc / "drives_all.parquet", index=False)

    # ---- 2. models on the training window, scored on the held-out month
    if cfg["penalizer"] is None:
        cv = cv_penalizer(train, top, penalizers=cfg["penalizer_grid"], k=cfg["cv_folds"], min_events=cfg["min_events"])
        cv.to_csv(out / "cv_penalizer.csv", index=False)
        cfg["penalizer"] = float(cv.loc[cv["best"], "penalizer"].iloc[0])
    model = ServiceCastModel.fit(train, top, penalizer=cfg["penalizer"], min_events=cfg["min_events"])
    snap_test = D.fleet_snapshot(dd, test_start)
    snap_test.to_parquet(proc / f"fleet_{test_start}.parquet", index=False)
    outcomes = D.outcomes_after(dd, test_start, cfg["weeks"] * 7, snap_test["serial_number"])
    outcomes.to_parquet(proc / f"outcomes_{test_start}.parquet", index=False)
    bt = backtest(model, snap_test, outcomes, train, weeks=cfg["weeks"])
    bt["cells"].to_csv(out / "backtest_cells.csv", index=False)
    bt["by_week"].to_csv(out / "backtest_by_week.csv", index=False)
    bt["by_model"].to_csv(out / "backtest_by_model.csv", index=False)

    # unstratified Cox with model dummies, for interpretable per-model hazard ratios
    X = pd.concat([D.smart_design(train), D.model_dummies(train["model_group"], top, reference=top[0])], axis=1)
    cox_full = fit_cox(pd.concat([X, train[["entry", "exit", "event"]]], axis=1), list(X.columns), penalizer=cfg["penalizer"])
    cox_table(cox_full).to_csv(out / "cox_coefficients_with_model_dummies.csv")
    cox_table(model.cox).to_csv(out / "cox_coefficients_stratified.csv")

    # ---- 3. refit on everything, forecast the next month for the latest fleet, simulate
    model_live = ServiceCastModel.fit(drives, top, penalizer=cfg["penalizer"], min_events=cfg["min_events"])
    snap_live = D.fleet_snapshot(dd, last_date)
    snap_live.to_parquet(proc / f"fleet_{last_date}.parquet", index=False)
    risk = model_live.risk_table(snap_live, horizon_days=cfg["horizon_days"])
    risk.to_parquet(out / "fleet_risk.parquet", index=False)
    mc = plan(risk, n_sims=cfg["n_sims"], unit_cost=cfg["unit_cost"], labor_cost=cfg["labor_cost"], threshold=cfg["threshold"])
    dump_json(mc, out / "montecarlo.json")

    # ---- 4. descriptive curves for the API and notebook
    grid = np.arange(0, float(drives["exit"].max()) + 1, 10.0)
    kms = km_by_group(drives, min_at_risk=100)
    rows = []
    for g, kmf in kms.items():
        sub = drives[drives["model_group"] == g]
        c = km_curve(kmf, grid, sub["entry"], sub["exit"])
        c["model_group"] = g
        c["from_age"] = kmf.from_age
        c["to_age"] = kmf.to_age
        c["min_at_risk"] = kmf.min_at_risk
        rows.append(c)
    km_all = pd.concat(rows).dropna(subset=["survival"])
    km_all.to_csv(out / "km_curves.csv", index=False)
    weib = {
        g: {"full": model_live.weibull[g].to_dict(), "age_only": model_live.weibull_age_only[g].to_dict()}
        for g in model_live.weibull
    }
    dump_json(weib, out / "weibull_params.json")
    dump_json(
        {
            "top_models": top,
            "reference_model": top[0],
            "groups": [
                {
                    "model_group": g,
                    "drives": int((drives["model_group"] == g).sum()),
                    "failures": int(drives.loc[drives["model_group"] == g, "event"].sum()),
                    "drive_days": float(drives.loc[drives["model_group"] == g, "duration"].sum()),
                    "capacity_tb": float(drives.loc[drives["model_group"] == g, "capacity_tb"].median()),
                }
                for g in top + ["Other"]
            ],
        },
        out / "model_groups.json",
    )

    # ---- 5. summary
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "data": {
            "source": "Kaggle backblaze/hard-drive-test-data (Backblaze Drive Stats, 2016)",
            "drive_day_rows": int(len(dd)),
            "days": len(dates),
            "first_date": str(dates[0]),
            "last_date": str(last_date),
            "drives": int(len(drives)),
            "models": int(drives["model"].nunique()),
            "failures": int(drives["event"].sum()),
            "exposure_drive_days": float(drives["duration"].sum()),
            "annualized_failure_rate": float(drives["event"].sum() / drives["duration"].sum() * 365),
            "dropped_bad_age": drives.attrs.get("dropped_bad_age", 0),
        },
        "train": {**model.meta, "window": [str(dates[0]), str(train_end)]},
        "backtest": {
            "forecast_date": str(test_start),
            "weeks": cfg["weeks"],
            "fleet_size": bt["fleet_size"],
            "horizon_total": bt["horizon_total"],
            "mae": bt["mae"],
            "mae_reduction_vs_pooled_rate": bt["mae_reduction_vs_pooled_rate"],
            "c_index": bt["c_index"],
        },
        "live_forecast": {
            "fleet_date": str(last_date),
            "fleet_size": int(len(risk)),
            "horizon_days": cfg["horizon_days"],
            "expected_failures": mc["expected_failures"],
            "p50": mc["p50"],
            "p90": mc["p90"],
            "service_cost_p90": mc["service_cost_p90"],
            "drives_flagged": mc["proactive"]["drives_flagged"],
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    dump_json(summary, out / "summary.json")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run the ServiceCast pipeline.")
    ap.add_argument("--source", choices=["kaggle", "backblaze"], default="kaggle")
    ap.add_argument("--names", nargs="*", help="Backblaze archive names, e.g. data_Q1_2016 data_Q2_2016")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--n-sims", type=int, default=DEFAULTS["n_sims"])
    args = ap.parse_args(argv)
    dd = load_drive_days(args.source, names=args.names)
    summary = run(dd, out_dir=args.out, n_sims=args.n_sims)
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
