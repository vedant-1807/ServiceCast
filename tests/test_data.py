import datetime as dt

import numpy as np
import polars as pl

from servicecast import data as D


def _drive_days():
    rows = []
    days = [dt.date(2016, 1, 1) + dt.timedelta(days=i) for i in range(5)]
    for i, day in enumerate(days):
        rows.append({"date": day, "serial_number": "A", "model": "M1", "capacity_bytes": 4e12, "failure": 0, "smart_9": 24.0 * (100 + i), "smart_5": 0.0, "smart_187": None, "smart_188": 0.0, "smart_194": 30.0, "smart_197": float(i), "smart_198": 0.0})
    for i, day in enumerate(days[:3]):  # B fails on day 3
        rows.append({"date": day, "serial_number": "B", "model": "M2", "capacity_bytes": 2e12, "failure": int(i == 2), "smart_9": 24.0 * (500 + i), "smart_5": 8.0, "smart_187": 2.0, "smart_188": 1.0, "smart_194": 40.0, "smart_197": 0.0, "smart_198": 0.0})
    for i, day in enumerate(days[:2]):  # C vanishes without a failure flag: censored
        rows.append({"date": day, "serial_number": "C", "model": "M1", "capacity_bytes": 4e12, "failure": 0, "smart_9": 24.0 * 10, "smart_5": 0.0, "smart_187": 0.0, "smart_188": 0.0, "smart_194": 30.0, "smart_197": 0.0, "smart_198": 0.0})
    return pl.DataFrame(rows).with_columns(pl.col("failure").cast(pl.Int8))


def test_aggregate_drives_builds_survival_triple():
    df = D.aggregate_drives(_drive_days()).set_index("serial_number")
    assert df.loc["A", "event"] == 0 and df.loc["B", "event"] == 1 and df.loc["C", "event"] == 0
    assert df.loc["A", "entry"] == 100 and df.loc["A", "exit"] == 105  # 5 days observed
    assert df.loc["B", "exit"] - df.loc["B", "entry"] == 3
    assert df.loc["A", "smart_197"] == 0.0  # first-day covariate, not the later value
    assert np.isclose(df.loc["A", "capacity_tb"], 4.0)


def test_window_filters_and_snapshot_and_outcomes():
    dd = _drive_days()
    train = D.aggregate_drives(dd, end=dt.date(2016, 1, 2))
    assert set(train["serial_number"]) == {"A", "B", "C"} and train["event"].sum() == 0
    snap = D.fleet_snapshot(dd, dt.date(2016, 1, 1))
    assert len(snap) == 3 and "age" in snap
    out = D.outcomes_after(dd, dt.date(2016, 1, 1), 5, snap["serial_number"]).set_index("serial_number")
    assert out.loc["B", "event"] == 1 and out.loc["B", "time"] == 3
    assert out.loc["C", "event"] == 0 and out.loc["C", "time"] == 2
    assert out.loc["A", "event"] == 0 and out.loc["A", "time"] == 5


def test_capacity_recovery_from_denormal_floats():
    bits = np.array([4000787030016], dtype=np.int64).view(np.float64)[0]
    lf = pl.DataFrame({"capacity_bytes": [bits, 2e12, None]}).lazy()
    out = lf.with_columns(D._recover_capacity(pl.col("capacity_bytes")).alias("c")).collect()["c"].to_list()
    assert out[0] == 4000787030016.0 and out[1] == 2e12 and (out[2] is None or np.isnan(out[2]))


def test_design_and_groups():
    import pandas as pd

    df = pd.DataFrame({"model": ["M1", "M1", "M2", "M3"], "smart_5": [0, 10, np.nan, 3], "smart_187": [0, 0, 1, 0], "smart_188": [0, 5, 0, 0], "smart_194": [25, 80, 35, np.nan], "smart_197": [0, 2, 0, 0], "smart_198": [0, 0, 0, 1]})
    top = D.top_models(df, 1)
    assert top == ["M1"]
    groups = D.assign_model_group(df["model"], top)
    assert groups.tolist() == ["M1", "M1", "Other", "Other"]
    X = D.smart_design(df)
    assert (X.to_numpy() >= 0).sum() >= 0 and X.shape[0] == 4
    assert X.loc[1, "cmd_timeout_flag"] == 1.0 and X.loc[0, "cmd_timeout_flag"] == 0.0
    dummies = D.model_dummies(groups, top, reference="M1")
    assert list(dummies.columns) == ["model_Other"]
