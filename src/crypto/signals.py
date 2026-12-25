"""Zero-ML baselines, quarterly purged walk-forward, Ridge & Huber LightGBM, and TrialLogger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from crypto.calibration import standardize_z_clipped_bar
from crypto.config import ALL_FEATURES, VAULT_START


def build_zero_ml_baselines(df: pl.DataFrame) -> pl.DataFrame:
    """Attach interpretable zero-ML cross-sectional baselines (using gr_* columns)."""
    # Sign convention oriented to hypothesized alpha direction:
    #   Carry: high positive funding & basis -> crowded longs -> SHORT (-funding, -basis)
    #   Positioning: smart_minus_retail_ls (+), high d_oi_72h with falling price or extreme retail -> fade
    #   Mom/Rev: medium-term BTC residual trend (+7d/+14d) + short-term 8h/24h reversal (-ret_8h/-ret_24h)
    def _avg(cols: list[str]) -> pl.Expr:
        present = [c for c in cols if c in df.columns]
        if not present:
            return pl.lit(0.0, dtype=pl.Float64)
        s = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in present])
        cnt = pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Float64) for c in present]).clip(lower_bound=1.0)
        return s / cnt

    out = df.with_columns(
        (-_avg(["gr_funding_24h", "gr_funding_72h", "gr_funding_z_30d", "gr_basis_24h", "gr_basis_7d"])).alias("__carry__"),
        _avg(["gr_smart_minus_retail_ls", "gr_d_top_pos_ls_24h", "gr_d_oi_72h"]).alias("__pos__"),
        (
            0.5 * _avg(["gr_btc_res_mom_7d", "gr_btc_res_mom_14d"])
            - 0.5 * _avg(["gr_ret_8h", "gr_ret_24h"])
        ).alias("__momrev__"),
        (
            0.5 * _avg(["gr_taker_buy_ratio_24h", "gr_vol_imb_24h"])
            - 0.5 * _avg(["gr_parkinson_vol_7d"])
        ).alias("__oflow__"),
    ).with_columns(
        (
            pl.col("__carry__") + pl.col("__pos__") + pl.col("__momrev__") + pl.col("__oflow__")
        ).alias("__comp__")
    )
    for raw_c, out_c in (
        ("__carry__", "z_carry_only"),
        ("__pos__", "z_positioning_only"),
        ("__momrev__", "z_mom_rev"),
        ("__oflow__", "z_orderflow_only"),
        ("__comp__", "z_composite_ew"),
    ):
        out = standardize_z_clipped_bar(out, raw_c, out_c, "can_open", clip=3.5)
    return out.drop(["__carry__", "__pos__", "__momrev__", "__oflow__", "__comp__"])


@dataclass(frozen=True)
class CryptoFold:
    fold_id: int
    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime
    test_end: datetime


def build_quarterly_folds(
    first_test_year: int = 2021,
    last_test_quarter: tuple[int, int] = (2025, 2),  # 2025-Q2 ends 2025-06-30
    allow_vault: bool = False,
) -> list[CryptoFold]:
    """Rolling 12m Train / 6m Val / 3m Test quarterly folds (Vault >= 2025-07-01 hard-blocked)."""
    def _q_start(y: int, q: int) -> datetime:
        return datetime(y, (q - 1) * 3 + 1, 1, 0, 0, tzinfo=UTC)

    def _add_months(dt: datetime, m: int) -> datetime:
        nm = dt.month - 1 + m
        ny = dt.year + nm // 12
        return datetime(ny, (nm % 12) + 1, 1, 0, 0, tzinfo=UTC)

    folds: list[CryptoFold] = []
    y, q = first_test_year, 1
    fid = 0
    while (y, q) <= last_test_quarter:
        te_s = _q_start(y, q)
        te_e = _add_months(te_s, 3) - timedelta(seconds=1)
        if not allow_vault and te_e >= VAULT_START:
            raise ValueError(f"CRYPTO VAULT LOCKED: fold test_end={te_e} >= {VAULT_START}")
        val_s = _add_months(te_s, -6)
        val_e = te_s - timedelta(seconds=1)
        tr_s = _add_months(val_s, -12)
        tr_e = val_s - timedelta(seconds=1)
        folds.append(CryptoFold(fid, tr_s, tr_e, val_s, val_e, te_s, te_e))
        fid += 1
        q += 1
        if q == 5:
            q = 1
            y += 1
    return folds


def get_crypto_feature_matrix(
    df: pl.DataFrame,
    cols: tuple[str, ...] = ALL_FEATURES,
    impute_for_linear: bool = False,
) -> np.ndarray:
    n, p = len(df), len(cols)
    if n == 0:
        return np.empty((0, p), dtype=np.float32 if not impute_for_linear else np.float64)
    arr = np.empty((n, p), dtype=np.float64)
    for j, c in enumerate(cols):
        v = np.array(df[c].cast(pl.Float64).to_numpy(), dtype=np.float64, copy=True)
        v[~np.isfinite(v)] = np.nan
        arr[:, j] = v
    if not impute_for_linear:
        return arr.astype(np.float32, copy=False)
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def fit_and_predict_crypto(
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

    if model_type == "lgbm_huber":
        model = lgb.LGBMRegressor(
            objective="huber",
            alpha=float(params.get("huber_alpha", 1.5)),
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


def compute_bar_ic_metrics(
    df: pl.DataFrame,
    pred_col: str,
    label_col: str = "r_res",
    mask_col: str = "can_open",
    min_cs: int = 15,
) -> dict[str, Any]:
    """Compute BOTH Spearman IC & Pearson IC per bar, plus D5-D1 total-return spread."""
    sub = (
        df.filter(
            pl.col(mask_col).fill_null(False)
            & pl.col(pred_col).is_not_null()
            & pl.col(pred_col).is_finite()
            & pl.col(label_col).is_not_null()
            & pl.col(label_col).is_finite()
        )
        .select(["bar_open_ts", pred_col, label_col])
        .sort(["bar_open_ts", pred_col])
    )
    if len(sub) == 0:
        return {"sp": np.zeros(0), "pe": np.zeros(0), "q5_q1": np.zeros(0), "mean_sp": 0.0, "mean_pe": 0.0, "mean_q5_q1": 0.0}

    ts_arr = sub["bar_open_ts"].to_numpy()
    pv = sub[pred_col].to_numpy().astype(np.float64, copy=False)
    yv = sub[label_col].to_numpy().astype(np.float64, copy=False)
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(len(sub))

    sps, pes, qs = [], [], []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        n = e - s
        if n < min_cs:
            continue
        pa, ya = pv[s:e], yv[s:e]
        if np.std(pa) > 1e-12 and np.std(ya) > 1e-12:
            sps.append(float(spearmanr(pa, ya).statistic))
            pes.append(float(np.corrcoef(pa, ya)[0, 1]))
            k5 = max(1, n // 5)
            qs.append(float(np.mean(ya[-k5:]) - np.mean(ya[:k5])))
    spa = np.asarray(sps, dtype=np.float64)
    pea = np.asarray(pes, dtype=np.float64)
    qa = np.asarray(qs, dtype=np.float64)
    return {
        "sp": spa,
        "pe": pea,
        "q5_q1": qa,
        "mean_sp": float(np.mean(spa)) if len(spa) else 0.0,
        "mean_pe": float(np.mean(pea)) if len(pea) else 0.0,
        "mean_q5_q1": float(np.mean(qa)) if len(qa) else 0.0,
    }


class CryptoTrialLogger:
    """Append-only JSONL trial logger for DSR tracking."""

    def __init__(self, path: str | Path, resume: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume and self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                self.count = sum(1 for line in fh if line.strip())
        else:
            self.count = 0

    def log(self, record: dict[str, Any]) -> None:
        self.count += 1
        entry = {"trial_id": self.count, **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
