"""Zero-ML baselines, purged 8-fold annual walk-forward, Ridge/LightGBM & TrialLogger for src/cn."""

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

from cn.alpha.calibration import standardize_z_clipped_day
from cn.config import ALL_FEATURES, DEFAULT_HORIZON, TRADING_DAYS_PER_YEAR, VAULT_START


def build_zero_ml_baselines(df: pl.DataFrame) -> pl.DataFrame:
    """Attach interpretable zero-ML cross-sectional baselines oriented to A-share priors."""
    out = df.with_columns(
        (-pl.col("gr_ret_20d")).alias("__rev__"),
        (-pl.col("gr_turn_ratio_5_20")).alias("__turn__"),
        (-pl.col("gr_idio_vol_20d")).alias("__ivol__"),
    ).with_columns(
        (
            pl.sum_horizontal(
                pl.col("__rev__").fill_null(0.0),
                pl.col("__turn__").fill_null(0.0),
                pl.col("__ivol__").fill_null(0.0),
            )
            / pl.sum_horizontal(
                pl.col("__rev__").is_not_null().cast(pl.Float64),
                pl.col("__turn__").is_not_null().cast(pl.Float64),
                pl.col("__ivol__").is_not_null().cast(pl.Float64),
            ).clip(lower_bound=1.0)
        ).alias("__comp__")
    )
    for raw_c, out_c in (
        ("__rev__", "z_rev_20d"),
        ("__turn__", "z_turn_abnormal"),
        ("__ivol__", "z_vol_idio"),
        ("__comp__", "z_composite_ew"),
    ):
        out = standardize_z_clipped_day(out, raw_c, out_c, "can_buy", clip=3.5)
    return out.drop(["__rev__", "__turn__", "__ivol__", "__comp__"])


@dataclass(frozen=True)
class CnFold:
    fold_id: int
    train_start: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date


def build_cn_annual_folds(allow_vault: bool = False) -> list[CnFold]:
    """8 purged annual walk-forward folds (2017..2024H1, max 5y rolling Train / 1y Val / 1y Test)."""
    specs: tuple[tuple[date, date, date, date, date, date], ...] = (
        (date(2015, 6, 1), date(2015, 12, 31), date(2016, 1, 1), date(2016, 12, 31), date(2017, 1, 1), date(2017, 12, 31)),
        (date(2015, 6, 1), date(2016, 12, 31), date(2017, 1, 1), date(2017, 12, 31), date(2018, 1, 1), date(2018, 12, 31)),
        (date(2015, 6, 1), date(2017, 12, 31), date(2018, 1, 1), date(2018, 12, 31), date(2019, 1, 1), date(2019, 12, 31)),
        (date(2015, 6, 1), date(2018, 12, 31), date(2019, 1, 1), date(2019, 12, 31), date(2020, 1, 1), date(2020, 12, 31)),
        (date(2015, 1, 1), date(2019, 12, 31), date(2020, 1, 1), date(2020, 12, 31), date(2021, 1, 1), date(2021, 12, 31)),
        (date(2016, 1, 1), date(2020, 12, 31), date(2021, 1, 1), date(2021, 12, 31), date(2022, 1, 1), date(2022, 12, 31)),
        (date(2017, 1, 1), date(2021, 12, 31), date(2022, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31)),
        (date(2018, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31), date(2024, 1, 1), date(2024, 6, 30)),
    )
    folds: list[CnFold] = []
    for fid, (trs, tre, vs, ve, tes, tee) in enumerate(specs):
        # Clamp earliest train_start to official CSI 1000 launch window (2015-06-01)
        trs_eff = max(trs, date(2015, 6, 1))
        if not allow_vault and tee >= VAULT_START:
            raise ValueError(f"CN VAULT LOCKED: fold test_end={tee} >= {VAULT_START}")
        folds.append(CnFold(fid, trs_eff, tre, vs, ve, tes, tee))
    return folds


def purge_split_df(
    df: pl.DataFrame,
    split_start: date,
    sorted_dates: list[date],
    horizon: int = DEFAULT_HORIZON,
) -> pl.DataFrame:
    """Drop rows violating H+1 trading-day purge gap OR exit_date >= split_start."""
    if len(df) == 0:
        return df
    # Find first trading day >= split_start
    idx = 0
    while idx < len(sorted_dates) and sorted_dates[idx] < split_start:
        idx += 1
    cut_idx = idx - (int(horizon) + 1)
    if cut_idx < 0:
        return df.head(0)
    cutoff_dt = sorted_dates[cut_idx]
    return df.filter(
        (pl.col("trade_date") <= pl.lit(cutoff_dt))
        & pl.col("exit_date").is_not_null()
        & (pl.col("exit_date") < pl.lit(split_start))
    )


def get_cn_feature_matrix(
    df: pl.DataFrame,
    cols: tuple[str, ...] = ALL_FEATURES,
    impute_for_linear: bool = False,
) -> np.ndarray:
    """Extract feature matrix as float32 (LightGBM native NaN) or imputed float64 (Ridge)."""
    n, p = len(df), len(cols)
    if n == 0:
        return np.empty((0, p), dtype=np.float64 if impute_for_linear else np.float32)

    if impute_for_linear:
        # gr_* columns impute cleanly to 0.0; raw columns use causal same-date can_buy median
        arr = np.empty((n, p), dtype=np.float64)
        raw_needed = [c for c in cols if not c.startswith("gr_")]
        med_df: pl.DataFrame | None = None
        if raw_needed and "trade_date" in df.columns:
            mask = pl.col("can_buy").fill_null(False) if "can_buy" in df.columns else pl.lit(True)
            med_df = df.filter(mask).group_by("trade_date").agg([pl.col(c).median().alias(f"__med_{c}__") for c in raw_needed])
            df_tmp = df.join(med_df, on="trade_date", how="left")
        else:
            df_tmp = df
        for j, c in enumerate(cols):
            if c.startswith("gr_"):
                v = np.array(df_tmp[c].cast(pl.Float64).fill_null(0.0).to_numpy(), dtype=np.float64, copy=True)
            elif med_df is not None:
                v = np.array(
                    df_tmp.select(pl.coalesce(pl.col(c), pl.col(f"__med_{c}__"), pl.lit(0.0)).cast(pl.Float64))[c].to_numpy(),
                    dtype=np.float64,
                    copy=True,
                )
            else:
                v = np.array(df_tmp[c].cast(pl.Float64).fill_null(0.0).to_numpy(), dtype=np.float64, copy=True)
            np.nan_to_num(v, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            arr[:, j] = v
        return arr

    arr = np.empty((n, p), dtype=np.float32)
    for j, c in enumerate(cols):
        v = np.array(df[c].cast(pl.Float64).to_numpy(), dtype=np.float64, copy=True)
        v[~np.isfinite(v)] = np.nan
        arr[:, j] = v.astype(np.float32, copy=False)
    return arr


def fit_and_predict_cn(
    model_type: str,
    params: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_pred_list: list[np.ndarray],
) -> list[np.ndarray]:
    if model_type == "ridge":
        lo = np.percentile(x_train, 0.5, axis=0)
        hi = np.percentile(x_train, 99.5, axis=0)
        xt = np.clip(x_train, lo, hi)
        scaler = StandardScaler()
        xt_s = scaler.fit_transform(xt)
        model = Ridge(alpha=float(params["alpha"]), random_state=42)
        model.fit(xt_s, y_train)
        return [model.predict(scaler.transform(np.clip(x, lo, hi))).astype(np.float64) for x in x_pred_list]

    if model_type in ("lgbm_huber", "lgbm_rank"):
        obj = "huber" if model_type == "lgbm_huber" else "regression"
        kwargs: dict[str, Any] = {
            "objective": obj,
            "deterministic": True,
            "force_row_wise": True,
            "random_state": 42,
            "n_estimators": int(params.get("n_estimators", 200)),
            "max_depth": int(params["max_depth"]),
            "num_leaves": min(31, 2 ** int(params["max_depth"]) - 1),
            "learning_rate": float(params["learning_rate"]),
            "min_child_samples": int(params["min_child_samples"]),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "n_jobs": int(params.get("n_jobs", 8)),
            "verbose": -1,
        }
        if obj == "huber":
            kwargs["alpha"] = float(params.get("huber_alpha", 1.5))
        model = lgb.LGBMRegressor(**kwargs)
        model.fit(x_train, y_train)
        return [model.predict(x).astype(np.float64) for x in x_pred_list]

    raise ValueError(f"Unknown model_type: {model_type}")


def newey_west_tstat(x: np.ndarray, lags: int = 4) -> float:
    """Bartlett-kernel Newey-West HAC t-statistic for mean(x) == 0."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return 0.0
    mu = float(np.mean(arr))
    e = arr - mu
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    l_max = min(max(0, int(lags)), n - 1)
    for k in range(1, l_max + 1):
        w = 1.0 - float(k) / float(l_max + 1)
        gk = float(np.dot(e[k:], e[:-k]) / n)
        var += 2.0 * w * gk
    if var <= 1e-24:
        return 0.0
    se = float(np.sqrt(var / n))
    return float(mu / se)


def compute_daily_ic_metrics(
    df: pl.DataFrame,
    pred_col: str,
    label_col: str = "r_res",
    mask_col: str = "can_buy",
    horizon: int = DEFAULT_HORIZON,
    min_cs: int = 30,
) -> dict[str, Any]:
    """Compute daily Spearman IC, Pearson IC (with NW t-stats at lags=H-1), and Q5-Q1 spread."""
    sub = (
        df.filter(
            pl.col(mask_col).fill_null(False)
            & pl.col(pred_col).is_not_null()
            & pl.col(pred_col).is_finite()
            & pl.col(label_col).is_not_null()
            & pl.col(label_col).is_finite()
        )
        .select(["trade_date", pred_col, label_col])
        .sort(["trade_date", pred_col])
    )
    if len(sub) == 0:
        return {
            "n_days": 0,
            "mean_sp": 0.0,
            "sp_nw_t": 0.0,
            "sp_ir": 0.0,
            "mean_pe": 0.0,
            "pe_nw_t": 0.0,
            "pe_ir": 0.0,
            "q5_q1_mean": 0.0,
            "q5_q1_ann": 0.0,
            "q5_q1_sr": 0.0,
            "dates": [],
            "sp": np.zeros(0),
            "pe": np.zeros(0),
            "q5_q1": np.zeros(0),
        }

    dt_arr = sub["trade_date"].to_physical().to_numpy()
    pv = sub[pred_col].to_numpy().astype(np.float64, copy=False)
    yv = sub[label_col].to_numpy().astype(np.float64, copy=False)
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(dt_arr[1:] != dt_arr[:-1]) + 1).tolist())
    bounds.append(len(sub))

    dts_out = []
    sps, pes, qs = [], [], []
    dt_vals = sub["trade_date"].to_list()
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        n = e - s
        if n < min_cs:
            continue
        pa, ya = pv[s:e], yv[s:e]
        if float(np.std(pa)) > 1e-12 and float(np.std(ya)) > 1e-12:
            sps.append(float(spearmanr(pa, ya).statistic))
            pes.append(float(np.corrcoef(pa, ya)[0, 1]))
            k5 = max(1, n // 5)
            qs.append(float(np.mean(ya[-k5:]) - np.mean(ya[:k5])))
            dts_out.append(dt_vals[s])

    spa = np.asarray(sps, dtype=np.float64)
    pea = np.asarray(pes, dtype=np.float64)
    qa = np.asarray(qs, dtype=np.float64)
    lags = max(0, int(horizon) - 1)
    ann_fac = float(TRADING_DAYS_PER_YEAR) / float(max(1, horizon))

    sp_std = float(np.std(spa, ddof=1)) if len(spa) > 1 else 0.0
    pe_std = float(np.std(pea, ddof=1)) if len(pea) > 1 else 0.0
    q_std = float(np.std(qa, ddof=1)) if len(qa) > 1 else 0.0

    return {
        "n_days": len(spa),
        "mean_sp": float(np.mean(spa)) if len(spa) else 0.0,
        "sp_nw_t": newey_west_tstat(spa, lags=lags),
        "sp_ir": float(np.mean(spa) / sp_std) if sp_std > 1e-12 else 0.0,
        "mean_pe": float(np.mean(pea)) if len(pea) else 0.0,
        "pe_nw_t": newey_west_tstat(pea, lags=lags),
        "pe_ir": float(np.mean(pea) / pe_std) if pe_std > 1e-12 else 0.0,
        "q5_q1_mean": float(np.mean(qa)) if len(qa) else 0.0,
        "q5_q1_ann": float(np.mean(qa) * ann_fac) if len(qa) else 0.0,
        "q5_q1_sr": float((np.mean(qa) / q_std) * np.sqrt(ann_fac)) if q_std > 1e-12 else 0.0,
        "dates": dts_out,
        "sp": spa,
        "pe": pea,
        "q5_q1": qa,
    }


class CnTrialLogger:
    """Append-only JSONL trial ledger for cumulative DSR/DIR tracking."""

    def __init__(self, path: str | Path, resume: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume and self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                self.count = sum(1 for line in fh if line.strip())
        else:
            self.path.write_text("", encoding="utf-8")
            self.count = 0

    def log(self, record: dict[str, Any]) -> None:
        self.count += 1
        entry = {"trial_id": self.count, **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
