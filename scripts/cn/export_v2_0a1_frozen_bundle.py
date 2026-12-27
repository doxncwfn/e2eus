"""Export frozen v2.0a.1 (track2_mh_eq_e5_l16) models & rolling warmup state for GitHub Actions paper trading.

Artifacts saved under gitignored ``data/cn/frozen_v2_0a1/``:
  - lgbm_h5.txt, lgbm_h10.txt, lgbm_h20.txt, manifest.json
  - v2_0a1_models_20261221.tar.gz   (immutable -> GitHub Release tag `cn-v2-0a1-frozen-models`)
  - v2_0a1_rolling_state.tar.gz     (rolling   -> GitHub Release tag `cn-v2-0a1-rolling-state`)
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from cn.config import (
    ALL_FEATURES,
    BENCHMARK_PATH,
    CACHE_DIR,
    DEFAULT_AUM,
    INTRADAY_5M_PATH,
    INTRADAY_FEATURES,
    INTRADAY_RAW_FEATURES,
    RAW_PANEL_PATH,
)
from cn.alpha.features import compute_cn_features
from cn.alpha.labels import compute_cn_exposures, compute_cn_forward_returns, residualize_cn_targets
from cn.data.loader import load_cn_panel
from cn.sim.optimizer import compute_cs_half_spread
from cn.alpha.signals import compute_daily_ic_metrics, get_cn_feature_matrix, purge_split_df
from cn.data.universe import build_cn_universe
from cn.alpha.v2_pipeline import (
    apply_track1a_lite_overlay,
    attach_intraday_features_causal,
    build_multi_horizon_blends,
)

OUT_DIR = Path("data/cn/frozen_v2_0a1")
LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 200},
    {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 250},
    {"max_depth": 5, "n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 300},
)
FEATURE_COLS: tuple[str, ...] = ALL_FEATURES + INTRADAY_FEATURES
assert len(FEATURE_COLS) == 51


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _fit_lgbm_rank_booster(params: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="regression",
        deterministic=True,
        force_row_wise=True,
        random_state=42,
        n_estimators=int(params["n_estimators"]),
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
    return model


def _build_panel_for_horizon(df_bench: pl.DataFrame, horizon: int, cutoff_dt: date | None = None) -> pl.DataFrame:
    df_raw = load_cn_panel(RAW_PANEL_PATH, allow_vault=True)
    df_raw = apply_track1a_lite_overlay(df_raw, use_true_turn=True)
    df_univ = build_cn_universe(df_raw)
    df_exp = compute_cn_exposures(df_univ, df_bench)
    df_lbl = compute_cn_forward_returns(df_exp, horizon=horizon)
    df_res = residualize_cn_targets(
        df_lbl,
        horizon=horizon,
        as_of_date=cutoff_dt,
        exclude_rolled_forward_from_fit=True,
    )
    df_feat = compute_cn_features(df_res)
    df_feat, _ = attach_intraday_features_causal(df_feat, INTRADAY_5M_PATH)
    return compute_cs_half_spread(df_feat)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_bench = pl.read_parquet(BENCHMARK_PATH)

    cutoff_dt = date(2026, 12, 21)
    tr_start, tr_end = date(2021, 1, 1), date(2025, 12, 31)
    va_start, va_end = date(2026, 1, 1), cutoff_dt

    model_info: dict[str, Any] = {}
    model_files: list[Path] = []
    for h in (5, 10, 20):
        print(f"[Export] Building panel & training frozen lgbm_rank H={h} (<= {cutoff_dt})...", flush=True)
        df_h = _build_panel_for_horizon(df_bench, horizon=h, cutoff_dt=cutoff_dt)
        sorted_dates = sorted(df_h["trade_date"].unique().to_list())
        df_cb = df_h.filter(pl.col("can_buy") & pl.col("y_rank").is_not_null())

        tr_raw = df_cb.filter((pl.col("trade_date") >= tr_start) & (pl.col("trade_date") <= tr_end))
        tr_df = purge_split_df(tr_raw, va_start, sorted_dates, horizon=h)
        va_raw = df_cb.filter((pl.col("trade_date") >= va_start) & (pl.col("trade_date") <= va_end))
        va_df = va_raw.filter(pl.col("exit_date").is_not_null() & (pl.col("exit_date") <= cutoff_dt))

        x_tr = get_cn_feature_matrix(tr_df, FEATURE_COLS, impute_for_linear=False)
        y_tr = tr_df["y_rank"].to_numpy().astype(np.float64)
        x_va = get_cn_feature_matrix(va_df, FEATURE_COLS, impute_for_linear=False)

        best_ic = -999.0
        best_p = LGBM_GRID[0]
        best_model: lgb.LGBMRegressor | None = None
        for params in LGBM_GRID:
            m = _fit_lgbm_rank_booster(params, x_tr, y_tr)
            va_p = m.predict(x_va).astype(np.float64)
            va_ev = va_df.select(["trade_date", "can_buy", "r_res"]).with_columns(pl.Series("pred", va_p, dtype=pl.Float64))
            ic_v = compute_daily_ic_metrics(va_ev, "pred", "r_res", "can_buy", horizon=h)["mean_sp"]
            if ic_v > best_ic:
                best_ic = ic_v
                best_p = params
                best_model = m

        assert best_model is not None
        out_txt = OUT_DIR / f"lgbm_h{h}.txt"
        best_model.booster_.save_model(str(out_txt))
        model_files.append(out_txt)
        model_info[f"h{h}"] = {
            "file": out_txt.name,
            "sha256": _sha256_file(out_txt),
            "size_bytes": out_txt.stat().st_size,
            "best_params": best_p,
            "train_rows": int(len(tr_df)),
            "val_rows": int(len(va_df)),
            "val_sp_ic": round(float(best_ic), 5),
        }
        print(
            f"[Export] Saved {out_txt.name}: d={best_p['max_depth']} n={best_p['n_estimators']} "
            f"val_sp={best_ic:+.4f} tr={len(tr_df):,} va={len(va_df):,} ({out_txt.stat().st_size/1e3:.1f} KB)",
            flush=True,
        )

    manifest = {
        "strategy": "src/cn v2.0a.2 (forensic-fixed track2_mh_eq_e5_l16)",
        "benchmark": "CSI 1000 Total Return (bench_ret_tr primary, SH000852 bench_ret_price secondary)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_cutoff": cutoff_dt.isoformat(),
        "train_window": [tr_start.isoformat(), tr_end.isoformat()],
        "val_window": [va_start.isoformat(), va_end.isoformat()],
        "feature_cols": list(FEATURE_COLS),
        "n_features": len(FEATURE_COLS),
        "frozen_config": {
            "blend": "mh_eq (1/3 H=5 + 1/3 H=10 + 1/3 H=20)",
            "ema_span": 5,
            "ema_max_gap_days": 5,
            "ema_clip": 3.5,
            "calibration": "Rank-IC x WStd (242d/726d shrink=0.5, purge=6, exit_date<=t)",
            "lam": 16.0,
            "n_factors": 20,
            "w_active_max": 0.005,
            "opt_c": 1.0,
            "aum_cont": DEFAULT_AUM,
            "aum_indie": 3_000_000.0,
            "k_hold_indie": 200,
            "lot_size": 100,
        },
        "models": model_info,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Package immutable models archive
    models_tar = OUT_DIR / "v2_0a1_models_20261221.tar.gz"
    with tarfile.open(models_tar, "w:gz") as tf:
        tf.add(manifest_path, arcname="manifest.json")
        for mf in model_files:
            tf.add(mf, arcname=mf.name)
    print(f"[Export] Packaged {models_tar} ({models_tar.stat().st_size/1e6:.2f} MB)", flush=True)

    # Export rolling warmup state (300d raw daily + 10 raw 5m, 300d bench, 750d blended OOF)
    state_dir = OUT_DIR / "state_staging"
    state_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_cn_panel(RAW_PANEL_PATH, allow_vault=True)
    df_raw = apply_track1a_lite_overlay(df_raw, use_true_turn=True)
    raw_dates = sorted(df_raw["trade_date"].unique().to_list())
    keep_300_dt = raw_dates[-300]
    raw_cols = [
        "symbol", "trade_date", "listing_days",
        "raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose",
        "adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap",
        "factor", "volume", "amount_rmb", "tradestatus", "is_st",
        "float_mktcap", "in_csi1000", "bench_weight", "turn",
    ]
    df_daily_300 = df_raw.filter(pl.col("trade_date") >= keep_300_dt).select(raw_cols)
    df_intra_raw = (
        pl.read_parquet(INTRADAY_5M_PATH, columns=["symbol", "trade_date", "n_5m_bars", *INTRADAY_RAW_FEATURES])
        .filter(pl.col("trade_date") >= keep_300_dt)
        .unique(subset=["symbol", "trade_date"], keep="last")
    )
    df_state_daily = df_daily_300.join(df_intra_raw, on=["symbol", "trade_date"], how="left").sort(["trade_date", "symbol"])
    df_state_daily.write_parquet(state_dir / "rolling_daily_300d.parquet", compression="zstd")

    df_bench_300 = df_bench.filter(pl.col("trade_date") >= keep_300_dt).sort("trade_date")
    df_bench_300.write_parquet(state_dir / "rolling_bench_300d.parquet", compression="zstd")

    def _load_oof(h: int) -> pl.DataFrame:
        clean_p = CACHE_DIR / f"v2_0a2_oof_h{h}.parquet"
        return pl.read_parquet(clean_p if clean_p.exists() else CACHE_DIR / f"v2_track2_oof_h{h}.parquet")

    o5 = _load_oof(5)
    o10 = _load_oof(10)
    o20 = _load_oof(20)
    blends = build_multi_horizon_blends(o5, o10, o20)
    oof_dates = sorted(blends["trade_date"].unique().to_list())
    keep_750_dt = oof_dates[-750] if len(oof_dates) > 750 else oof_dates[0]
    df_oof_750 = (
        blends.filter(pl.col("trade_date") >= keep_750_dt)
        .select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", "z_mh_eq"])
        .sort(["trade_date", "symbol"])
    )
    df_oof_750.write_parquet(state_dir / "rolling_oof_750d.parquet", compression="zstd")

    # Save last known active CSI1000 symbols & meta
    last_dt = df_state_daily["trade_date"].max()
    state_meta = {
        "last_trade_date": str(last_dt),
        "daily_window_start": str(keep_300_dt),
        "oof_window_start": str(keep_750_dt),
        "n_daily_rows": int(len(df_state_daily)),
        "n_oof_rows": int(len(df_oof_750)),
        "initialized_utc": datetime.now(timezone.utc).isoformat(),
    }
    (state_dir / "state_meta.json").write_text(json.dumps(state_meta, indent=2), encoding="utf-8")

    state_tar = OUT_DIR / "v2_0a1_rolling_state.tar.gz"
    with tarfile.open(state_tar, "w:gz") as tf:
        for f in sorted(state_dir.iterdir()):
            tf.add(f, arcname=f.name)
    print(f"[Export] Packaged {state_tar} ({state_tar.stat().st_size/1e6:.2f} MB) | elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
