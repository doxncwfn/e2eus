"""Phase 2 runner: Zero-ML -> Ridge -> LightGBM walk-forward, H=5/10/20 & EMA/WStd/MAD ablations."""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cn.alpha.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
    standardize_z_clipped_day,
)
from cn.config import (
    ALL_FEATURES,
    CACHE_DIR,
    DEV_END,
    DEV_PANEL_H5_PATH,
    DEV_START,
    ML_OOS_START,
    REPORTS_DIR,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from cn.alpha.labels import compute_cn_forward_returns, residualize_cn_targets
from cn.data.loader import assert_vault_locked, drop_vault_exit_labels
from cn.alpha.signals import (
    CnTrialLogger,
    build_cn_annual_folds,
    build_zero_ml_baselines,
    compute_daily_ic_metrics,
    fit_and_predict_cn,
    get_cn_feature_matrix,
    purge_split_df,
)

GR_FEATURES: tuple[str, ...] = tuple(f"gr_{c}" for c in ALL_FEATURES)
RIDGE_ALPHAS: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0)
LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 200, "huber_alpha": 1.5},
    {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 250, "huber_alpha": 1.5},
    {"max_depth": 5, "n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 300, "huber_alpha": 1.5},
)
LABEL_COLS = [
    "trade_date", "symbol", "fwd_ret", "r_res", "y_huber", "y_rank", "exit_date",
    "label_status", "label_unfilled", "label_rolled_forward", "label_delist_truncated", "label_censored",
]


def _load_or_build_horizon_labels(df_h5: pl.DataFrame, horizon: int) -> pl.DataFrame:
    if horizon == 5:
        return df_h5.select(LABEL_COLS)
    cache_p = CACHE_DIR / f"cn_dev_labels_h{horizon}.parquet"
    if cache_p.exists():
        lbl = pl.read_parquet(cache_p)
        assert_vault_locked(lbl, "trade_date", VAULT_START)
        return lbl

    print(f"[Phase 2] Building H={horizon} Dev labels (Vault locked < {VAULT_START})...", flush=True)
    t0 = time.time()
    min_cols = [
        "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
        "can_buy", "beta_252d", "log_float_mktcap", "vol_60d", "sigma_res_20d", "industry_l1",
    ]
    sub = df_h5.select(min_cols)
    lbl = compute_cn_forward_returns(sub, horizon=horizon)
    lbl = drop_vault_exit_labels(lbl, exit_col="exit_date", cutoff=VAULT_START)
    res = residualize_cn_targets(lbl, horizon=horizon).select(LABEL_COLS)
    assert_vault_locked(res, "trade_date", VAULT_START)
    res.write_parquet(cache_p)
    print(f"[Phase 2] Saved {cache_p} ({len(res):,} rows, {time.time()-t0:.1f}s)", flush=True)
    return res


def _attach_horizon_labels(df_base: pl.DataFrame, lbl: pl.DataFrame, horizon: int) -> pl.DataFrame:
    if horizon == 5:
        return df_base
    return df_base.drop(LABEL_COLS[2:]).join(lbl, on=["trade_date", "symbol"], how="left")


def _run_walk_forward(
    df_h: pl.DataFrame,
    sorted_dates: list[date],
    model_type: str,
    target_col: str,
    horizon: int,
    logger: CnTrialLogger,
    stage: str,
    name: str,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    folds = build_cn_annual_folds(allow_vault=False)
    is_linear = model_type == "ridge"
    feat_cols = GR_FEATURES if is_linear else ALL_FEATURES
    grid = ([{"alpha": a} for a in RIDGE_ALPHAS] if is_linear else list(LGBM_GRID))

    # Filter strictly to can_buy rows for training/val/test modeling
    df_cb = df_h.filter(pl.col("can_buy") & (pl.col("trade_date") >= DEV_START))
    oof_parts: list[pl.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []

    t0 = time.time()
    for fold in folds:
        tr_raw = df_cb.filter(
            (pl.col("trade_date") >= fold.train_start)
            & (pl.col("trade_date") <= fold.train_end)
            & pl.col(target_col).is_not_null()
        )
        tr_df = purge_split_df(tr_raw, fold.val_start, sorted_dates, horizon=horizon)

        va_raw = df_cb.filter(
            (pl.col("trade_date") >= fold.val_start)
            & (pl.col("trade_date") <= fold.val_end)
            & pl.col(target_col).is_not_null()
        )
        va_df = purge_split_df(va_raw, fold.test_start, sorted_dates, horizon=horizon)

        te_df = df_cb.filter(
            (pl.col("trade_date") >= fold.test_start)
            & (pl.col("trade_date") <= fold.test_end)
        )

        x_tr = get_cn_feature_matrix(tr_df, feat_cols, impute_for_linear=is_linear)
        y_tr = tr_df[target_col].to_numpy().astype(np.float64)
        x_va = get_cn_feature_matrix(va_df, feat_cols, impute_for_linear=is_linear)
        x_te = get_cn_feature_matrix(te_df, feat_cols, impute_for_linear=is_linear)

        best_val_ic = -999.0
        best_params: dict[str, Any] = grid[0]
        best_te_pred = np.zeros(len(te_df), dtype=np.float64)
        best_va_pred = np.zeros(len(va_df), dtype=np.float64)

        for params in grid:
            va_p, te_p = fit_and_predict_cn(model_type, params, x_tr, y_tr, [x_va, x_te])
            va_eval = va_df.select(["trade_date", "can_buy", "r_res"]).with_columns(
                pl.Series("pred", va_p, dtype=pl.Float64)
            )
            ic_m = compute_daily_ic_metrics(va_eval, "pred", "r_res", "can_buy", horizon=horizon)
            score = ic_m["mean_sp"]
            logger.log({
                "stage": f"{stage}_val",
                "name": f"{name}_f{fold.fold_id}",
                "horizon": horizon,
                "fold": fold.fold_id,
                "params": params,
                "val_sp_ic": score,
                "val_pe_ic": ic_m["mean_pe"],
                "n_train": len(tr_df),
                "n_val": len(va_df),
            })
            if score > best_val_ic:
                best_val_ic = score
                best_params = params
                best_te_pred = te_p
                best_va_pred = va_p

        fold_logs.append({
            "fold": fold.fold_id,
            "test_year": str(fold.test_start.year),
            "best_params": best_params,
            "val_sp_ic": best_val_ic,
            "n_train": len(tr_df),
        })
        oof_parts.append(
            te_df.select(["trade_date", "symbol"]).with_columns(
                pl.Series("z_raw", best_te_pred, dtype=pl.Float64)
            )
        )

    oof_df = pl.concat(oof_parts).sort(["trade_date", "symbol"])
    print(f"[WF] {name} H={horizon} done in {time.time()-t0:.1f}s ({len(oof_df):,} OOS rows)", flush=True)
    return oof_df, fold_logs


def _eval_and_log(
    df_eval: pl.DataFrame,
    pred_col: str,
    label_col: str,
    horizon: int,
    logger: CnTrialLogger,
    stage: str,
    name: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = compute_daily_ic_metrics(df_eval, pred_col, label_col, "can_buy", horizon=horizon)
    rec: dict[str, Any] = {
        "stage": stage,
        "name": name,
        "horizon": horizon,
        "mean_sp": m["mean_sp"],
        "sp_nw_t": m["sp_nw_t"],
        "sp_ir": m["sp_ir"],
        "mean_pe": m["mean_pe"],
        "pe_nw_t": m["pe_nw_t"],
        "pe_ir": m["pe_ir"],
        "q5_q1_mean": m["q5_q1_mean"],
        "q5_q1_ann": m["q5_q1_ann"],
        "q5_q1_sr": m["q5_q1_sr"],
        "n_days": m["n_days"],
    }
    if extra:
        rec.update(extra)
    logger.log(rec)
    return m


def _yearly_ic_table(df_eval: pl.DataFrame, pred_col: str, horizon: int) -> list[tuple[int, int, float, float, float]]:
    rows = []
    yrs = sorted(df_eval["trade_date"].dt.year().unique().to_list())
    for y in yrs:
        sub = df_eval.filter(pl.col("trade_date").dt.year() == y)
        m = compute_daily_ic_metrics(sub, pred_col, "r_res", "can_buy", horizon=horizon)
        rows.append((y, m["n_days"], m["mean_sp"], m["mean_pe"], m["q5_q1_ann"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-trials", action="store_true")
    args = parser.parse_args()

    logger = CnTrialLogger(TRIALS_LOG_PATH, resume=args.resume_trials)
    t_start = time.time()

    print(f"[Phase 2] Loading {DEV_PANEL_H5_PATH} (Vault locked < {VAULT_START})...", flush=True)
    df_h5 = pl.read_parquet(DEV_PANEL_H5_PATH)
    assert_vault_locked(df_h5, "trade_date", VAULT_START)
    max_ex = df_h5["exit_date"].max()
    assert max_ex is None or max_ex < VAULT_START, f"exit_date leak: {max_ex}"

    sorted_dates = sorted(df_h5["trade_date"].unique().to_list())
    df_base = build_zero_ml_baselines(df_h5)

    horizons = (5, 10, 20)
    labels_by_h: dict[int, pl.DataFrame] = {h: _load_or_build_horizon_labels(df_h5, h) for h in horizons}

    # --- Stage A: Zero-ML Baselines (Full Dev 2015-06..2024-06 & ML-Aligned 2017-01..2024-06) ---
    zero_cols = ("z_rev_20d", "z_turn_abnormal", "z_vol_idio", "z_composite_ew")
    zero_rows: list[str] = []
    for h in horizons:
        df_h = _attach_horizon_labels(df_base, labels_by_h[h], h)
        df_full_dev = df_h.filter((pl.col("trade_date") >= DEV_START) & (pl.col("trade_date") <= DEV_END))
        df_ml_dev = df_h.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END))
        for col in zero_cols:
            lbl = col.replace("z_", "")
            mf = _eval_and_log(df_full_dev, col, "r_res", h, logger, "phase2_zero_ml_full", f"{lbl}_h{h}")
            mm = _eval_and_log(df_ml_dev, col, "r_res", h, logger, "phase2_zero_ml_2017", f"{lbl}_h{h}")
            zero_rows.append(
                f"| `{lbl}` | {h} | `{mf['mean_sp']:+.4f}` ({mf['sp_nw_t']:+.2f}) | `{mf['mean_pe']:+.4f}` ({mf['pe_nw_t']:+.2f}) "
                f"| `{mm['mean_sp']:+.4f}` ({mm['sp_nw_t']:+.2f}) | `{mm['mean_pe']:+.4f}` ({mm['pe_nw_t']:+.2f}) | `{100*mm['q5_q1_ann']:+.1f}%` |"
            )

    # --- Stage B: Purged 8-Fold Walk-Forward ML (2017-01..2024-06) ---
    ml_rows: list[str] = []
    best_by_h: dict[int, tuple[str, str, float, pl.DataFrame]] = {}
    oof_store: dict[int, pl.DataFrame] = {}

    for h in horizons:
        df_h = _attach_horizon_labels(df_base, labels_by_h[h], h)
        df_oos_base = df_h.filter(
            pl.col("can_buy") & (pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END)
        ).select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", "z_composite_ew"])

        oof_h = df_oos_base
        model_specs: list[tuple[str, str, str]] = [
            ("ridge", "y_huber", "z_ridge"),
            ("lgbm_huber", "y_huber", "z_lgbm_huber"),
        ]
        if h == 5:
            model_specs.append(("lgbm_rank", "y_rank", "z_lgbm_rank"))

        best_h_ic = -999.0
        best_h_info: tuple[str, str, float, pl.DataFrame] | None = None

        for mtype, tcol, zname in model_specs:
            oof_raw, _ = _run_walk_forward(df_h, sorted_dates, mtype, tcol, h, logger, "phase2_ml", f"{mtype}_h{h}")
            oof_std = standardize_z_clipped_day(
                df_oos_base.select(["trade_date", "symbol", "can_buy"]).join(oof_raw, on=["trade_date", "symbol"], how="left"),
                z_col="z_raw",
                out_col=zname,
                mask_col="can_buy",
                clip=3.5,
            ).select(["trade_date", "symbol", zname])
            oof_h = oof_h.join(oof_std, on=["trade_date", "symbol"], how="left")

            m = _eval_and_log(oof_h, zname, "r_res", h, logger, "phase2_ml_oos", f"{mtype}_h{h}")
            ml_rows.append(
                f"| `{mtype}` | {h} | `{tcol}` | `{m['mean_sp']:+.4f}` | `{m['sp_nw_t']:+.2f}` "
                f"| `{m['mean_pe']:+.4f}` | `{m['pe_nw_t']:+.2f}` | `{100*m['q5_q1_ann']:+.1f}%` | `{m['q5_q1_sr']:+.2f}` |"
            )
            if m["mean_sp"] > best_h_ic:
                best_h_ic = m["mean_sp"]
                best_h_info = (mtype, zname, best_h_ic, oof_h)

        assert best_h_info is not None
        best_by_h[h] = best_h_info
        oof_store[h] = oof_h

    # --- Stage C: EMA span x WStd/MAD Calibration Ablation ---
    best_overall_h = max(best_by_h.keys(), key=lambda hh: best_by_h[hh][2])
    cal_horizons = [5] if best_overall_h == 5 else [5, best_overall_h]
    cal_rows: list[str] = []
    best_cal_by_h: dict[int, tuple[int, str, float, pl.DataFrame]] = {}

    for h in cal_horizons:
        mtype, zname, _, oof_h = best_by_h[h]
        target_type = "y_rank" if mtype == "lgbm_rank" else "y_huber"
        best_score = -999.0
        best_cfg: tuple[int, str, float, pl.DataFrame] | None = None

        for span in (1, 3, 5):
            sm = smooth_signal_ema_causal(oof_h, z_col=zname, out_col="z_ema", mask_col="can_buy", span=span, max_gap_days=5, clip=3.5)
            for scale_mode in ("wstd", "mad"):
                cal = calibrate_mu_robust_causal(
                    sm,
                    z_col="z_ema",
                    r_res_col="r_res",
                    sigma_col="sigma_res_20d",
                    exit_col="exit_date",
                    target_type=target_type,
                    horizon=h,
                    window_days=242,
                    prior_window_days=726,
                    purge_days=h + 1,
                    shrink=0.5,
                    scale_mode=scale_mode,
                    min_cs=30,
                    enforce_exit_date=True,
                )
                # Exclude initial burn-in (first H+1 days where no label matured) from freeze-rate check
                cal_days = cal.group_by("trade_date").agg(pl.col("cal_beta").first().alias("cb")).sort("trade_date")
                after_burn = cal_days.slice(h + 1)
                zero_pct = 100.0 * float((after_burn["cb"] <= 1e-12).mean()) if len(after_burn) > 0 else 0.0
                mean_cb = float(after_burn["cb"].mean()) if len(after_burn) > 0 else 0.0

                m_z = compute_daily_ic_metrics(cal, "z_ema", "r_res", "can_buy", horizon=h)
                m_mu = _eval_and_log(
                    cal, "mu", "r_res", h, logger, "phase2_cal_ablation",
                    f"{mtype}_h{h}_ema{span}_{scale_mode}",
                    extra={"zero_cb_pct": zero_pct, "mean_cb": mean_cb, "z_ema_sp_ic": m_z["mean_sp"]},
                )
                cal_rows.append(
                    f"| `{mtype}` | {h} | {span} | `{scale_mode}` | `{m_z['mean_sp']:+.4f}` (`{m_z['sp_nw_t']:+.2f}`) "
                    f"| `{m_mu['mean_sp']:+.4f}` (`{m_mu['sp_nw_t']:+.2f}`) | `{m_mu['mean_pe']:+.4f}` (`{m_mu['pe_nw_t']:+.2f}`) "
                    f"| `{zero_pct:.2f}%` | `{mean_cb:.4f}` |"
                )
                if m_z["mean_sp"] > best_score:
                    best_score = m_z["mean_sp"]
                    best_cfg = (span, scale_mode, best_score, cal)

        assert best_cfg is not None
        best_cal_by_h[h] = best_cfg

    # Save OOS prediction panels for Phase 3
    for h in horizons:
        out_p = CACHE_DIR / f"cn_dev_oof_h{h}.parquet"
        if h in best_cal_by_h:
            sp_best, sm_best, _, df_cal = best_cal_by_h[h]
            df_save = df_cal
            print(f"[Phase 2] Saved calibrated OOS {out_p} (best EMA={sp_best}, {sm_best}, {len(df_save):,} rows)", flush=True)
        else:
            mtype, zname, _, oof_h = best_by_h[h]
            target_type = "y_rank" if mtype == "lgbm_rank" else "y_huber"
            sm = smooth_signal_ema_causal(oof_h, z_col=zname, out_col="z_ema", mask_col="can_buy", span=3, max_gap_days=5, clip=3.5)
            df_save = calibrate_mu_robust_causal(
                sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
                target_type=target_type, horizon=h, purge_days=h + 1, scale_mode="wstd",
            )
            print(f"[Phase 2] Saved calibrated OOS {out_p} (default EMA=3, wstd, {len(df_save):,} rows)", flush=True)
        assert_vault_locked(df_save, "trade_date", VAULT_START)
        df_save.write_parquet(out_p)

    # Yearly breakdown for best overall model (both raw z_ema and best H=5)
    yr_lines: list[str] = []
    for h in cal_horizons:
        mtype, zname, _, _ = best_by_h[h]
        sp_b, sm_b, _, df_cal = best_cal_by_h[h]
        yr_lines.append(f"### Best `H={h}` (`{mtype}`, EMA=`{sp_b}`, `{sm_b}`) — Per-Year OOS IC")
        yr_lines.append("")
        yr_lines.append("| Year | Days | Spearman IC (`z_ema`) | Pearson IC (`z_ema`) | `Q5 - Q1` Ann |")
        yr_lines.append("|---:|---:|---:|---:|---:|")
        for yr, nd, spv, pev, qa in _yearly_ic_table(df_cal, "z_ema", h):
            yr_lines.append(f"| {yr} | {nd} | `{spv:+.4f}` | `{pev:+.4f}` | `{100*qa:+.1f}%` |")
        yr_lines.append("")

    md = [
        "# Phase 2 Signal Ablation & Purged Walk-Forward Report — `src/cn/` v1.0",
        "",
        f"- **Data:** Pure Qlib + DoltHub CSI 1000 weights (`36` causal features, `cn_dev_panel_h5.parquet`).",
        f"- **Vault Lock:** Strictly enforced (`trade_date < {VAULT_START}`, `exit_date < {VAULT_START}`).",
        f"- **Walk-Forward:** `8` purged annual folds (`2017-01..2024-06`, max `5y` rolling Train / `1y` Val / `1y` Test, purge = `H + 1` trading days + `exit_date < split_start`).",
        f"- **Cumulative Logged Trials (`docs/reports/cn/trials.jsonl`):** `{logger.count}`",
        f"- **Elapsed:** `{time.time()-t_start:.1f}s`",
        "",
        "## Stage A — Zero-ML Baselines (Full Dev `2015-06..2024-06` vs ML-Aligned `2017-01..2024-06`)",
        "",
        "| Factor | H | Full Dev Sp IC (NW `t`) | Full Dev Pe IC (NW `t`) | `2017+` Sp IC (NW `t`) | `2017+` Pe IC (NW `t`) | `2017+` Q5-Q1 Ann |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *zero_rows,
        "",
        "## Stage B — Purged 8-Fold Walk-Forward ML Ladder (`2017-01..2024-06`)",
        "",
        "| Model | H | Target | Sp IC | NW `t` | Pe IC | NW `t` | Q5-Q1 Ann | Q5-Q1 SR |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *ml_rows,
        "",
        "## Stage C — Causal EMA Smoothing × Calibration (`WStd` vs `MAD`, `s <= t-(H+1)` & `exit_date <= t`)",
        "",
        "| Model | H | EMA | Scale | `z_ema` Sp IC (`t`) | `mu` Sp IC (`t`) | `mu` Pe IC (`t`) | `cal_beta==0` % | Mean `cal_beta` |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        *cal_rows,
        "",
        "## Per-Year OOS IC Breakdown",
        "",
        *yr_lines,
    ]
    report_path = REPORTS_DIR / "phase2_ablation.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[Phase 2] Wrote {report_path} (total trials={logger.count})", flush=True)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
