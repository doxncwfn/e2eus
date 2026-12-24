"""Phase 2 Step 2: Feature extraction, factor baselines, Ridge & LightGBM walk-forward, trial logger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from e2eus.config import (
    COMP_RAW_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    SHORTINT_RAW_FEATURE_COLUMNS,
    VSCALED_RETURN_COLUMNS,
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *[f"gr_{c}" for c in RAW_FEATURE_COLUMNS],
    *[f"vscaled_{c}" for c in VSCALED_RETURN_COLUMNS],
)

COMPUSTAT_RAW_COLS: tuple[str, ...] = COMP_RAW_FEATURE_COLUMNS
COMPUSTAT_GR_COLS: tuple[str, ...] = tuple(f"gr_{c}" for c in COMPUSTAT_RAW_COLS)
SI_RAW_COLS: tuple[str, ...] = SHORTINT_RAW_FEATURE_COLUMNS
SI_GR_COLS: tuple[str, ...] = tuple(f"gr_{c}" for c in SI_RAW_COLS)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "ohlcv": MODEL_FEATURE_COLUMNS,
    "ohlcv_comp": MODEL_FEATURE_COLUMNS + COMPUSTAT_RAW_COLS + COMPUSTAT_GR_COLS,
    "ohlcv_si": MODEL_FEATURE_COLUMNS + SI_RAW_COLS + SI_GR_COLS,
    "ohlcv_comp_si": (
        MODEL_FEATURE_COLUMNS
        + COMPUSTAT_RAW_COLS
        + COMPUSTAT_GR_COLS
        + SI_RAW_COLS
        + SI_GR_COLS
    ),
}
for _fs_name, _fs_cols in FEATURE_SETS.items():
    assert "has_shortint" not in _fs_cols, f"has_shortint forbidden in feature set {_fs_name}"

TARGETS: tuple[str, ...] = ("y_rank", "y_vol")
RIDGE_ALPHAS: tuple[float, ...] = (1e2, 1e3, 1e4, 1e5)
LGBM_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "max_depth": d,
        "learning_rate": lr,
        "min_child_samples": mcs,
    }
    for d in (3, 5)
    for lr in (0.03, 0.05)
    for mcs in (200, 500)
)


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    test_year: int
    train_start: date
    train_end: date
    seed_val_start: date  # last train year used for OOS calibration seed
    val_start: date
    val_end: date
    test_start: date
    test_end: date


def build_walk_forward_folds(
    first_test_year: int = 2005,
    last_test_year: int = 2017,
    allow_locked_test: bool = False,
) -> list[WalkForwardFold]:
    """Build 10y rolling train / 2y validation / 1y test annual folds (Vault >= 2024 permanently blocked)."""
    if last_test_year >= 2024:
        raise ValueError(f"Vault period (>= 2024) is permanently locked: last_test_year={last_test_year}")
    if not allow_locked_test and last_test_year >= 2018:
        raise ValueError(f"Locked test period blocked: last_test_year={last_test_year} >= 2018")
    folds: list[WalkForwardFold] = []
    for idx, ty in enumerate(range(first_test_year, last_test_year + 1)):
        folds.append(
            WalkForwardFold(
                fold_id=idx,
                test_year=ty,
                train_start=date(ty - 12, 1, 1),
                train_end=date(ty - 3, 12, 31),
                seed_val_start=date(ty - 3, 1, 1),
                val_start=date(ty - 2, 1, 1),
                val_end=date(ty - 1, 12, 31),
                test_start=date(ty, 1, 1),
                test_end=date(ty, 12, 31),
            )
        )
    return folds


def get_feature_matrix(
    df: pl.DataFrame,
    cols: tuple[str, ...] = MODEL_FEATURE_COLUMNS,
    impute_for_linear: bool = False,
) -> np.ndarray:
    """Extract float64 feature matrix with model-appropriate missing-value handling.

    - Strictly forbids ``has_shortint`` (hidden exchange proxy in 1993-2002).
    - ``impute_for_linear=False`` (LightGBM): preserves ``np.nan`` natively; replaces only ``±inf`` with ``np.nan``.
    - ``impute_for_linear=True`` (Ridge): strictly causal per-date imputation.
      ``gr_*`` nulls/non-finite -> ``0.0`` (cross-sectional median);
      raw non-``gr_*`` nulls/non-finite -> same-date cross-sectional median on ``can_open``
      rows (falling back to ``0.0`` if the entire date is null).
    """
    if "has_shortint" in cols:
        raise ValueError("has_shortint is forbidden in model feature matrices")

    n = len(df)
    p = len(cols)
    if n == 0:
        return np.empty((0, p), dtype=np.float64)

    arr = np.empty((n, p), dtype=np.float64)
    for j, c in enumerate(cols):
        v = np.array(df[c].cast(pl.Float64).to_numpy(), dtype=np.float64, copy=True)
        v[~np.isfinite(v)] = np.nan
        arr[:, j] = v

    if not impute_for_linear:
        return arr

    # Strictly causal per-date imputation for linear models (Ridge)
    has_date = "dlycaldt" in df.columns
    has_mask = "can_open" in df.columns
    mask_all = df["can_open"].fill_null(False).to_numpy().astype(bool) if has_mask else np.ones(n, dtype=bool)

    if has_date:
        dates_np = df["dlycaldt"].to_numpy()
        # Preserve input row order even if df is unsorted
        order = np.argsort(dates_np, kind="stable")
        sorted_dates = dates_np[order]
        boundaries = [0]
        if n > 1:
            boundaries.extend((np.flatnonzero(sorted_dates[1:] != sorted_dates[:-1]) + 1).tolist())
        boundaries.append(n)
        date_groups = [order[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1)]
    else:
        date_groups = [np.arange(n)]

    for j, c in enumerate(cols):
        col = arr[:, j]
        if not np.isnan(col).any():
            continue
        if c.startswith("gr_"):
            col[np.isnan(col)] = 0.0
            continue
        for idx in date_groups:
            sub = col[idx]
            na = np.isnan(sub)
            if not na.any():
                continue
            ref = sub[mask_all[idx] & ~na]
            med = float(np.median(ref)) if ref.size > 0 else 0.0
            sub[na] = med
            col[idx] = sub

    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def fit_and_predict_model(
    model_type: str,
    params: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_pred_list: list[np.ndarray],
) -> list[np.ndarray]:
    """Fit deterministic Ridge or LightGBM (L2) and return predictions for each matrix in ``x_pred_list``."""
    if model_type == "ridge":
        # Train-only winsorization ([0.5%, 99.5%]) + StandardScaler (zero leakage)
        if np.isnan(x_train).any():
            lo = np.nanpercentile(x_train, 0.5, axis=0)
            hi = np.nanpercentile(x_train, 99.5, axis=0)
            xt = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            lo = np.percentile(x_train, 0.5, axis=0)
            hi = np.percentile(x_train, 99.5, axis=0)
            xt = x_train
        lo = np.where(np.isfinite(lo), lo, 0.0)
        hi = np.where(np.isfinite(hi), hi, 0.0)
        xt = np.clip(xt, lo, hi)
        scaler = StandardScaler()
        xt_s = scaler.fit_transform(xt)
        model = Ridge(alpha=float(params["alpha"]), random_state=42)
        model.fit(xt_s, y_train)
        preds: list[np.ndarray] = []
        for x in x_pred_list:
            xp = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), lo, hi)
            preds.append(model.predict(scaler.transform(xp)).astype(np.float64))
        return preds

    if model_type == "lgbm":
        model = lgb.LGBMRegressor(
            objective="regression",
            deterministic=True,
            force_row_wise=True,
            random_state=42,
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params["max_depth"]),
            num_leaves=min(31, 2 ** int(params["max_depth"]) - 1),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            n_jobs=8,
            verbose=-1,
        )
        model.fit(x_train, y_train)
        return [model.predict(x).astype(np.float64) for x in x_pred_list]

    raise ValueError(f"Unknown model_type: {model_type}")


def compute_daily_rank_ic(
    df: pl.DataFrame,
    pred_col: str,
    label_col: str = "r_res",
    mask_col: str = "can_open",
    min_cross_section: int = 20,
) -> tuple[pl.DataFrame, float]:
    """Compute daily cross-sectional Spearman Rank IC against raw residual return."""
    sub = (
        df.filter(
            pl.col(mask_col).fill_null(False)
            & pl.col(pred_col).is_not_null()
            & pl.col(pred_col).is_finite()
            & pl.col(label_col).is_not_null()
            & pl.col(label_col).is_finite()
        )
        .select(["dlycaldt", pred_col, label_col])
        .sort("dlycaldt")
    )
    if len(sub) == 0:
        return pl.DataFrame(schema={"dlycaldt": pl.Date, "rank_ic": pl.Float64}), 0.0

    dates_np = sub["dlycaldt"].to_numpy()
    p_arr = sub[pred_col].to_numpy()
    y_arr = sub[label_col].to_numpy()
    b = [0]
    if len(sub) > 1:
        b.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    b.append(len(sub))

    dts: list[date] = []
    ics: list[float] = []
    for i in range(len(b) - 1):
        s, e = b[i], b[i + 1]
        if e - s < min_cross_section:
            continue
        pv = p_arr[s:e]
        yv = y_arr[s:e]
        if np.std(pv) < 1e-12 or np.std(yv) < 1e-12:
            continue
        ic = spearmanr(pv, yv).statistic
        if np.isfinite(ic):
            dts.append(sub["dlycaldt"][s])
            ics.append(float(ic))

    ic_df = pl.DataFrame({"dlycaldt": dts, "rank_ic": ics}, schema={"dlycaldt": pl.Date, "rank_ic": pl.Float64})
    mean_ic = float(np.mean(ics)) if ics else 0.0
    return ic_df, mean_ic


def build_simple_factor_scores(df_panel: pl.DataFrame) -> pl.DataFrame:
    """Attach simple factor baselines: ``z_rev_5d = -ret_5d``, ``z_mom_12_2 = mom_12_2``, and equal-weight ``z_rev_mom``."""
    from e2eus.calibration import standardize_z_daily

    out = df_panel.with_columns(
        (-pl.col("ret_5d")).alias("__rev_5d_raw__"),
        pl.col("mom_12_2").alias("__mom_12_2_raw__"),
    )
    out = standardize_z_daily(out, "__rev_5d_raw__", "z_rev_5d")
    out = standardize_z_daily(out, "__mom_12_2_raw__", "z_mom_12_2")
    out = out.with_columns(
        (
            pl.col("z_rev_5d").fill_null(0.0) + pl.col("z_mom_12_2").fill_null(0.0)
        ).alias("__rev_mom_raw__")
    )
    out = standardize_z_daily(out, "__rev_mom_raw__", "z_rev_mom")
    return out.drop(["__rev_5d_raw__", "__mom_12_2_raw__", "__rev_mom_raw__"])


class TrialLogger:
    """Append-only JSONL trial logger from the very first run."""

    def __init__(self, path: str | Path, resume: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume and self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                self.count = sum(1 for line in fh if line.strip())
        else:
            self.count = 0

    def reset(self) -> None:
        self.path.write_text("", encoding="utf-8")
        self.count = 0

    def log(self, record: dict[str, Any]) -> None:
        self.count += 1
        entry = {"trial_id": self.count, **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
