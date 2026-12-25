"""Phase 2: 41-feature panel, zero-ML baselines, 5-family orthogonal ablation, Ridge & Huber-LGBM (Dev 2021-01..2025-06)."""

from __future__ import annotations

import gc
import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal, standardize_z_clipped_bar
from crypto.config import (
    ALL_FEATURES,
    BARS_PER_YEAR,
    CACHE_DIR,
    DEV_END,
    DEV_START,
    FEATURE_GROUPS,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    TRIALS_LOG_PATH,
)
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.loader import assert_vault_locked, drop_vault_exit_labels, load_um_8h_panel
from crypto.signals import (
    CryptoTrialLogger,
    build_quarterly_folds,
    build_zero_ml_baselines,
    compute_bar_ic_metrics,
    fit_and_predict_crypto,
    get_crypto_feature_matrix,
)
from crypto.universe import build_crypto_universe, mark_terminal_bars
from e2eus.gates import newey_west_t_stat

PHASE2_CACHE_H3 = CACHE_DIR / "dev_panel_h3.parquet"
PHASE2_CACHE_H9 = CACHE_DIR / "dev_panel_h9.parquet"
OOS_PREDS_DIR = CACHE_DIR / "phase2_preds"


def _build_dev_panel(horizon: int, cache_path: Path) -> pl.DataFrame:
    if cache_path.exists():
        df = pl.read_parquet(str(cache_path))
        assert_vault_locked(df, "bar_open_ts")
        return df

    print(f"Building Dev panel (H={horizon} bars = {horizon*8}h, allow_vault=False)...", flush=True)
    t0 = time.perf_counter()
    df_raw = load_um_8h_panel(RAW_PANEL_PATH, allow_vault=False)
    df_term = mark_terminal_bars(df_raw)
    df_univ = build_crypto_universe(df_term)
    df_exp = compute_crypto_exposures(df_univ, horizon=horizon)
    df_feat = compute_crypto_features(df_exp)
    df_gr = add_cross_sectional_gauss_rank(df_feat, cols=ALL_FEATURES, mask_col="can_open")
    df_fwd = compute_crypto_forward_returns(df_gr, horizon=horizon)
    df_res, qr_stats = residualize_crypto_targets(df_fwd)
    df_res = drop_vault_exit_labels(df_res)
    df_res = build_zero_ml_baselines(df_res)
    assert qr_stats["max_orth_err"] < 1e-8
    assert qr_stats["max_dollar_err"] < 1e-9
    assert_vault_locked(df_res, "bar_open_ts")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.write_parquet(str(cache_path))
    print(f"  Cached {cache_path}: {len(df_res):,} rows ({time.perf_counter()-t0:.1f}s)", flush=True)
    return df_res


def _eval_signal(df: pl.DataFrame, col: str, horizon: int, logger: CryptoTrialLogger, stage: str, name: str) -> dict[str, Any]:
    dev = df.filter((pl.col("bar_open_ts") >= DEV_START) & (pl.col("bar_open_ts") <= DEV_END))
    m = compute_bar_ic_metrics(dev, col, "r_res", "can_open")
    lags = max(horizon, 6)
    sp_t = newey_west_t_stat(m["sp"], lags=lags)
    pe_t = newey_west_t_stat(m["pe"], lags=lags)
    q_ann = m["mean_q5_q1"] * (BARS_PER_YEAR / float(horizon))
    q_sd = float(np.std(m["q5_q1"], ddof=1)) if len(m["q5_q1"]) > 1 else 0.0
    q_sr = (m["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / float(horizon))) if q_sd > 1e-12 else 0.0
    rec = {
        "stage": stage,
        "name": name,
        "horizon": horizon,
        "mean_sp": m["mean_sp"],
        "sp_nw_t": sp_t,
        "mean_pe": m["mean_pe"],
        "pe_nw_t": pe_t,
        "q5_q1_ann": q_ann,
        "q5_q1_sr": q_sr,
        "n_bars": int(len(m["sp"])),
    }
    logger.log(rec)
    return rec


def _run_wf(
    df_panel: pl.DataFrame,
    name: str,
    model_type: str,
    feat_cols: tuple[str, ...],
    target_col: str,
    grid: list[dict[str, Any]],
    horizon: int,
    logger: CryptoTrialLogger,
    impute_for_linear: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    OOS_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    df_co = df_panel.filter(pl.col("can_open")).sort(["bar_open_ts", "symbol"])
    x_all = get_crypto_feature_matrix(df_co, cols=feat_cols, impute_for_linear=impute_for_linear)
    ts_all = df_co["bar_open_ts"].to_numpy()
    ex_all = df_co["exit_ts"].to_numpy()
    ex_nn = df_co["exit_ts"].is_not_null().to_numpy()
    y_all = np.asarray(df_co[target_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    y_ok = np.isfinite(y_all)
    purge_dt = timedelta(hours=8 * (horizon + 1))

    folds = build_quarterly_folds(2021, (2025, 2), allow_vault=False)
    meta_cols = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "r_res", "exit_ts", "beta_btc_30d", "beta_eth_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est", "block_new_short",
    ]
    meta_df = df_co.select(meta_cols)

    oos_parts: list[pl.DataFrame] = []
    for f in folds:
        tr_cut = np.datetime64(f.train_end - purge_dt)
        val_cut = np.datetime64(f.val_end - purge_dt)
        tr_m = (ts_all >= np.datetime64(f.train_start)) & (ts_all <= tr_cut) & ex_nn & (ex_all < np.datetime64(f.val_start)) & y_ok
        val_full = (ts_all >= np.datetime64(f.val_start)) & (ts_all <= np.datetime64(f.val_end))
        val_sc = (ts_all[val_full] <= val_cut) & ex_nn[val_full] & (ex_all[val_full] < np.datetime64(f.test_start))
        te_m = (ts_all >= np.datetime64(f.test_start)) & (ts_all <= np.datetime64(f.test_end))

        if int(np.sum(tr_m)) < 500 or int(np.sum(te_m)) == 0:
            continue

        x_val, x_te = x_all[val_full], x_all[te_m]
        v_meta = meta_df.filter(pl.Series(val_full)).filter(pl.Series(val_sc))
        t_meta = meta_df.filter(pl.Series(te_m))

        best = None
        for ci, params in enumerate(grid):
            p_val, p_te = fit_and_predict_crypto(model_type, params, x_all[tr_m], y_all[tr_m], [x_val, x_te])
            vm = compute_bar_ic_metrics(v_meta.with_columns(pl.Series("z", p_val[val_sc], dtype=pl.Float64)), "z", "r_res", "can_open")
            # Select strictly by blend of Pearson + Spearman IC on purged Val (anti-right-tail blindness!)
            score = 0.5 * vm["mean_pe"] + 0.5 * vm["mean_sp"]
            if best is None or score > best["score"]:
                best = {"ci": ci, "params": params, "score": score, "p_te": p_te}
            logger.log({"stage": f"phase2_wf_cand_{name}", "fold": f.fold_id, "params": params, "val_sp": vm["mean_sp"], "val_pe": vm["mean_pe"]})

        assert best is not None
        t_std = standardize_z_clipped_bar(
            t_meta.with_columns(pl.Series("z_raw", best["p_te"], dtype=pl.Float64)), "z_raw", "z_std", "can_open", clip=3.5
        ).drop("z_raw")
        oos_parts.append(t_std)

    oos_df = pl.concat(oos_parts).sort(["bar_open_ts", "symbol"])
    assert_vault_locked(oos_df, "bar_open_ts")
    oos_df.write_parquet(str(OOS_PREDS_DIR / f"oos_{name}_h{horizon}.parquet"))
    rec = _eval_signal(oos_df, "z_std", horizon, logger, "phase2_oos_summary", f"{name}_h{horizon}")
    return oos_df, rec


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=False)

    df_h3 = _build_dev_panel(3, PHASE2_CACHE_H3)
    df_h9 = _build_dev_panel(9, PHASE2_CACHE_H9)

    results: list[dict[str, Any]] = []

    print("\n=== ZERO-ML BASELINES (Dev 2021-01..2025-06, Vault Locked) ===", flush=True)
    for hz, dfp in ((3, df_h3), (9, df_h9)):
        for col, lbl in (
            ("z_carry_only", "carry_only"),
            ("z_positioning_only", "positioning_only"),
            ("z_orderflow_only", "orderflow_only"),
            ("z_mom_rev", "mom_rev"),
            ("z_composite_ew", "composite_ew"),
        ):
            r = _eval_signal(dfp, col, hz, logger, "phase2_zero_ml", f"{lbl}_h{hz}")
            results.append(r)
            print(f"  {r['name']:24s}: SpIC={r['mean_sp']:+.5f}(t={r['sp_nw_t']:+.2f}) PeIC={r['mean_pe']:+.5f}(t={r['pe_nw_t']:+.2f}) Q5-Q1={r['q5_q1_ann']:+.1%}(S={r['q5_q1_sr']:+.2f})", flush=True)

    # 5-family orthogonal ablation + target check on H=3 (24h) and H=9 (72h)
    gr_all = tuple(f"gr_{c}" for c in ALL_FEATURES)
    lgbm_grid = [
        {"max_depth": 4, "learning_rate": 0.04, "min_child_samples": 150, "huber_alpha": 1.5},
        {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 250, "huber_alpha": 1.5},
    ]
    ridge_grid = [{"alpha": 1e2}, {"alpha": 1e3}, {"alpha": 1e4}]

    print("\n=== PURGED QUARTERLY WALK-FORWARD MODELS (18 folds, 2021-01..2025-06) ===", flush=True)
    for hz, dfp in ((3, df_h3), (9, df_h9)):
        _, r_rdg = _run_wf(dfp, "ridge_all", "ridge", gr_all, "y_huber", ridge_grid, hz, logger, impute_for_linear=True)
        results.append(r_rdg)
        print(f"  {r_rdg['name']:24s}: SpIC={r_rdg['mean_sp']:+.5f}(t={r_rdg['sp_nw_t']:+.2f}) PeIC={r_rdg['mean_pe']:+.5f}(t={r_rdg['pe_nw_t']:+.2f}) Q5-Q1={r_rdg['q5_q1_ann']:+.1%}(S={r_rdg['q5_q1_sr']:+.2f})", flush=True)

        _, r_lgb = _run_wf(dfp, "lgbm_huber_all", "lgbm_huber", ALL_FEATURES, "y_huber", lgbm_grid, hz, logger, impute_for_linear=False)
        results.append(r_lgb)
        print(f"  {r_lgb['name']:24s}: SpIC={r_lgb['mean_sp']:+.5f}(t={r_lgb['sp_nw_t']:+.2f}) PeIC={r_lgb['mean_pe']:+.5f}(t={r_lgb['pe_nw_t']:+.2f}) Q5-Q1={r_lgb['q5_q1_ann']:+.1%}(S={r_lgb['q5_q1_sr']:+.2f})", flush=True)

        # Also compare y_rank target vs y_huber on H=3 (1-shot target ablation)
        if hz == 3:
            _, r_rk = _run_wf(dfp, "lgbm_huber_yrank", "lgbm_huber", ALL_FEATURES, "y_rank", lgbm_grid, hz, logger, impute_for_linear=False)
            results.append(r_rk)
            print(f"  {r_rk['name']:24s}: SpIC={r_rk['mean_sp']:+.5f}(t={r_rk['sp_nw_t']:+.2f}) PeIC={r_rk['mean_pe']:+.5f}(t={r_rk['pe_nw_t']:+.2f}) Q5-Q1={r_rk['q5_q1_ann']:+.1%}(S={r_rk['q5_q1_sr']:+.2f})", flush=True)

    # Save report
    lines = [
        "# Crypto Phase 2: Baselines, Feature Ablation & Purged Walk-Forward (`Dev 2021-01..2025-06`, Vault Locked)",
        "",
        "| Signal / Model | H (bars) | Spearman IC (NW t) | Pearson IC (NW t) | Q5–Q1 Ann (S) | Bars |",
        "|---|---:|---|---|---|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['name']}` | {r['horizon']} | {r['mean_sp']:+.5f} ({r['sp_nw_t']:+.2f}) | {r['mean_pe']:+.5f} ({r['pe_nw_t']:+.2f}) | {r['q5_q1_ann']:+.1%} ({r['q5_q1_sr']:+.2f}) | {r['n_bars']} |"
        )
    lines.extend(["", f"Trials logged: `{logger.count}` (`{TRIALS_LOG_PATH}`). Elapsed: `{time.perf_counter()-t0:.1f}s`."])
    (REPORTS_DIR / "phase2_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "phase2_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nPhase 2 complete in {time.perf_counter()-t0:.1f}s -> docs/reports/crypto/phase2_ablation.md", flush=True)


if __name__ == "__main__":
    main()
