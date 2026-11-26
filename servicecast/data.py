"""Load Backblaze drive-day records and collapse them to one row per drive.

The raw data has one row per drive per day. Survival analysis needs one row per drive:
how old it was when we first saw it (entry), how old it was when we last saw it (exit),
and whether that last day was a failure (event). Because drives were installed long before
the data starts, the age scale is *left-truncated*: a drive observed at age 900 days tells us
nothing about ages 0-899, so it only enters the risk set at 900.
"""
from __future__ import annotations

import datetime as dt
import os
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl

KAGGLE_DATASET = "backblaze/hard-drive-test-data"
BACKBLAZE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/{name}.zip"

#: SMART attributes kept from the raw files (raw values). Names are the conventional meanings.
SMART_RAW: dict[int, str] = {
    1: "read_error_rate",
    3: "spin_up_time",
    4: "start_stop_count",
    5: "reallocated_sectors",
    7: "seek_error_rate",
    9: "power_on_hours",
    10: "spin_retry_count",
    12: "power_cycle_count",
    187: "reported_uncorrectable",
    188: "command_timeout",
    190: "airflow_temperature",
    192: "power_off_retract",
    193: "load_cycle_count",
    194: "temperature_c",
    197: "pending_sectors",
    198: "offline_uncorrectable",
    199: "udma_crc_errors",
    240: "head_flying_hours",
    241: "total_lbas_written",
    242: "total_lbas_read",
}
BASE_COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
MAX_AGE_DAYS = 15 * 365  # anything older is a bad SMART 9 reading


# --------------------------------------------------------------------------- downloads
def kaggle_csv_paths(cache_dir: str | Path = "data/raw/kagglehub") -> list[Path]:
    """Download the Kaggle snapshot once (public dataset, no credentials needed) and list its CSVs."""
    import kagglehub

    os.environ.setdefault("KAGGLEHUB_CACHE", str(Path(cache_dir).resolve()))
    root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    paths = sorted(root.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no CSV files under {root}")
    return paths


def backblaze_csv_paths(names: Sequence[str], dest: str | Path = "data/raw/backblaze") -> list[Path]:
    """Download Backblaze zips such as ``data_Q2_2016`` straight from Backblaze and list their daily CSVs.

    Use this to extend beyond the Kaggle snapshot: every quarter since 2016 is published at the same URL
    pattern, so the pipeline scales to the full 25M+ drive-day year with no code changes.
    """
    import requests

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for name in names:
        folder = dest / name
        if not any(folder.rglob("*.csv")):
            zpath = dest / f"{name}.zip"
            if not zpath.exists():
                with requests.get(BACKBLAZE_URL.format(name=name), stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(zpath, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(folder)
        out += sorted(folder.rglob("*.csv"))
    return out


# --------------------------------------------------------------------------- scanning
def _recover_capacity(col: pl.Expr) -> pl.Expr:
    """The Kaggle export stored int64 byte counts as the *bit pattern* of a float64, so 4 TB shows up as
    1.98e-311. Reinterpret those denormals back to integers; leave sane values alone."""

    def fix(s: pl.Series) -> pl.Series:
        v = s.cast(pl.Float64).fill_null(float("nan")).to_numpy().copy()
        tiny = np.isfinite(v) & (np.abs(v) < 1e-300) & (v != 0)
        out = v.copy()
        out[tiny] = np.ascontiguousarray(v[tiny]).view(np.int64).astype(np.float64)
        return pl.Series(out)

    return col.map_batches(fix, return_dtype=pl.Float64)


def scan_drive_days(paths: Sequence[str | Path], smart: dict[int, str] | None = None) -> pl.LazyFrame:
    """Lazily scan one or more Backblaze-format CSVs into a tidy drive-day frame.

    Handles the quirks of the files: ``NA`` strings for missing SMART values, exact duplicate rows
    (the first day of each block in the Kaggle file is doubled), schema drift between quarters
    (missing columns become nulls) and the corrupted ``capacity_bytes`` encoding.
    """
    smart = smart or SMART_RAW
    wanted = BASE_COLS + [f"smart_{k}_raw" for k in smart]
    frames = []
    for p in paths:
        lf = pl.scan_csv(str(p), infer_schema_length=0, null_values=["NA", ""])
        cols = set(lf.collect_schema().names())
        exprs = []
        for c in wanted:
            if c in ("date", "serial_number", "model"):
                exprs.append(pl.col(c).cast(pl.Utf8))
            elif c in cols:
                exprs.append(pl.col(c).cast(pl.Float64, strict=False).alias(c))
            else:
                exprs.append(pl.lit(None, dtype=pl.Float64).alias(c))
        frames.append(lf.select(exprs))
    lf = pl.concat(frames, how="vertical")
    lf = (
        lf.unique(subset=["serial_number", "date"], keep="first")
        .with_columns(
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            pl.col("failure").fill_null(0).cast(pl.Int8),
            pl.col("model").str.strip_chars(),
            _recover_capacity(pl.col("capacity_bytes")).alias("capacity_bytes"),
        )
        .rename({f"smart_{k}_raw": f"smart_{k}" for k in smart})
    )
    return lf


def collect_drive_days(paths: Sequence[str | Path], cache: str | Path | None = None) -> pl.DataFrame:
    """Materialise the drive-day frame, caching it as parquet when ``cache`` is given."""
    if cache is not None and Path(cache).exists():
        return pl.read_parquet(cache)
    df = scan_drive_days(paths).collect()
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache)
    return df


# --------------------------------------------------------------------------- per-drive records
def aggregate_drives(
    dd: pl.DataFrame | pl.LazyFrame,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> pd.DataFrame:
    """Collapse drive-days to one record per drive for the window [start, end].

    Returns a pandas frame with the survival triple (``entry``, ``exit``, ``event``) on the age scale
    in days, the covariates observed on the drive's *first* day in the window (so nothing from a
    drive's future leaks into its own record), and bookkeeping columns.
    """
    lf = dd.lazy()
    if start is not None:
        lf = lf.filter(pl.col("date") >= start)
    if end is not None:
        lf = lf.filter(pl.col("date") <= end)
    smart_cols = [c for c in lf.collect_schema().names() if c.startswith("smart_")]
    agg = lf.group_by("serial_number").agg(
        pl.col("model").first(),
        pl.col("capacity_bytes").max().alias("capacity_bytes"),
        pl.col("date").min().alias("first_date"),
        pl.col("date").max().alias("last_date"),
        pl.len().alias("n_obs"),
        pl.col("failure").max().alias("event"),
        pl.col("smart_9").sort_by("date").last().alias("power_on_hours_last"),
        *[pl.col(c).sort_by("date").first().alias(c) for c in smart_cols],
    )
    df = agg.collect().to_pandas()
    df["first_date"] = pd.to_datetime(df["first_date"])
    df["last_date"] = pd.to_datetime(df["last_date"])
    df["event"] = df["event"].astype(int)
    df["capacity_tb"] = df["capacity_bytes"] / 1e12
    df["age_entry"] = df["smart_9"] / 24.0
    elapsed = (df["last_date"] - df["first_date"]).dt.days.astype(float)
    df["entry"] = df["age_entry"]
    df["exit"] = df["age_entry"] + elapsed + 1.0  # survived at least through the last observed day
    df["duration"] = df["exit"] - df["entry"]
    ok = df["age_entry"].notna() & (df["age_entry"] >= 0) & (df["age_entry"] <= MAX_AGE_DAYS)
    df.attrs["dropped_bad_age"] = int((~ok).sum())
    return df.loc[ok].reset_index(drop=True)


def fleet_snapshot(dd: pl.DataFrame | pl.LazyFrame, date: dt.date) -> pd.DataFrame:
    """Every drive present on ``date`` with the covariates it reported that day: the information a
    forecast made that morning is allowed to use."""
    df = dd.lazy().filter(pl.col("date") == date).collect().to_pandas()
    df["age"] = df["smart_9"] / 24.0
    df["capacity_tb"] = df["capacity_bytes"] / 1e12
    ok = df["age"].notna() & (df["age"] >= 0) & (df["age"] <= MAX_AGE_DAYS)
    return df.loc[ok].reset_index(drop=True)


def outcomes_after(
    dd: pl.DataFrame | pl.LazyFrame, start: dt.date, horizon_days: int, serials: Sequence[str]
) -> pd.DataFrame:
    """What happened to ``serials`` during the ``horizon_days`` starting on ``start`` (inclusive).

    ``time`` is days from the window start to failure or to the last day the drive was seen (1..horizon),
    ``event`` is 1 for a failure inside the window. Drives that vanish without a failure flag are censored.
    """
    end = start + dt.timedelta(days=horizon_days - 1)
    w = (
        dd.lazy()
        .filter((pl.col("date") >= start) & (pl.col("date") <= end) & pl.col("serial_number").is_in(list(serials)))
        .group_by("serial_number")
        .agg(
            pl.col("date").max().alias("last_seen"),
            pl.col("failure").max().alias("event"),
            pl.col("date").filter(pl.col("failure") == 1).min().alias("failure_date"),
        )
        .collect()
        .to_pandas()
    )
    w["last_seen"] = pd.to_datetime(w["last_seen"])
    w["failure_date"] = pd.to_datetime(w["failure_date"])
    w["event"] = w["event"].fillna(0).astype(int)
    w["time"] = (w["last_seen"] - pd.Timestamp(start)).dt.days + 1
    out = pd.DataFrame({"serial_number": list(serials)}).merge(w, on="serial_number", how="left")
    out["event"] = out["event"].fillna(0).astype(int)
    out["time"] = out["time"].fillna(1).astype(int)  # seen on the start day only
    return out


# --------------------------------------------------------------------------- features
def top_models(df: pd.DataFrame, k: int = 15, col: str = "model") -> list[str]:
    """The ``k`` most common hardware models by drive count, largest first."""
    return df[col].value_counts().index[:k].tolist()


def assign_model_group(models: pd.Series, top: Sequence[str], other: str = "Other") -> pd.Series:
    return models.where(models.isin(list(top)), other)


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


SMART_FEATURES = {
    "reallocated_flag": ("smart_5", "flag"),
    "uncorrectable_flag": ("smart_187", "flag"),
    "cmd_timeout_flag": ("smart_188", "flag"),
    "pending_flag": ("smart_197", "flag"),
    "offline_uncorr_flag": ("smart_198", "flag"),
    "temp_c_centered": ("smart_194", "temp"),
}


def smart_design(df: pd.DataFrame) -> pd.DataFrame:
    """SMART covariates for the Cox model.

    Error counters become *flags* (any reallocated, reported-uncorrectable, pending or offline-uncorrectable
    sector, any command timeout). Flags keep every hazard ratio bounded by exp(beta): with log-scaled counts
    the fit was near-separable on a three-week window and a drive with 100 pending sectors got a hazard ratio
    of 1e13, which wrecked the baseline for everyone else. Temperature is centred at 30 C per 10 C.
    Attributes a model does not report (NA) are treated as 0 = no warning.
    """
    X = pd.DataFrame(index=df.index)
    for name, (col, kind) in SMART_FEATURES.items():
        s = df[col] if col in df else pd.Series(np.nan, index=df.index)
        if kind == "flag":
            X[name] = (s.fillna(0) > 0).astype(float)
        elif kind == "log1p":
            X[name] = np.log1p(s.fillna(0).clip(lower=0))
        elif kind == "temp":
            t = s.where((s >= 10) & (s <= 70))
            X[name] = ((t - 30.0) / 10.0).fillna(0.0)
    return X


def model_dummies(groups: pd.Series, top: Sequence[str], reference: str, other: str = "Other") -> pd.DataFrame:
    """One-hot columns for every model group except the reference (the largest model)."""
    X = pd.DataFrame(index=groups.index)
    for m in list(top) + [other]:
        if m == reference:
            continue
        X[f"model_{slug(m)}"] = (groups == m).astype(float)
    return X
