"""Step 5: Re-run corrected Phase 2 & Phase 3 baseline on patched funding + zombie/gap-cleaned archive (Vault Locked)."""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from crypto.backtest import btc_eth_regression, compute_crypto_dsr, run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal, standardize_z_clipped_bar
from crypto.config import (
    ALL_FEATURES,
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_START,
    MAKER_FEE,
    POSITIONING_FEATURES,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
    TRIALS_LOG_PATH,
)
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.loader import assert_vault_locked, drop_vault_exit_labels, load_um_8h_panel
from crypto.optimizer import CryptoReturnMatrix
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

CLEAN_H3 = CACHE_DIR / "dev_panel_h3_clean.parquet"
CLEAN_H9 = CACHE_DIR / "dev_panel_h9_clean.parquet"
PREDS_CLEAN = CACHE_DIR / "phase2_preds_clean"
ART_DIR = REPORTS_DIR / "artifacts_v1_0_corrected"

_W_RM: CryptoReturnMatrix | None = None
_W_SIGS: dict[str, pl.DataFrame] = {}


def _init_worker(rm_path: str, sig_paths: dict[str, str]) -> None:
    global _W_RM, _W_SIGS
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    df_rm = pl.read_parquet(rm_path)
    assert_vault_locked(df_rm, "bar_open_ts")
    _W_RM = CryptoReturnMatrix(df_rm)
    _W_SIGS = {k: pl.read_parquet(p) for k, p in sig_paths.items()}


def _run_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    assert _W_RM is not None
    sig = _W_SIGS[task["sig_key"]]
    ddf, summ = run_crypto_backtest(
        df_sig=sig,
        risk_matrix=_W_RM,
        eval_start=DEV_START,
        eval_end=DEV_END,
        lam=float(task.get("lam", 2.0)),
        rho=float(task.get("rho", 5.0)),
        aum=float(task.get("aum", DEFAULT_AUM)),
        fee_rate=float(task.get("fee_rate", TAKER_FEE)),
        spread_floor=float(task.get("spread_floor", SPREAD_FLOOR)),
        use_spread=bool(task.get("use_spread", True)),
        cost_mult=float(task.get("cost_mult", 1.0)),
        horizon=int(task.get("horizon", 3)),
        rebalance_every=int(task.get("rebalance_every", 1)),
    )
    return task["key"], ddf, summ


def _ext(sub: pl.DataFrame) -> dict[str, Any]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def _build_clean_panel(horizon: int, cache_path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    print(f"Building CLEAN Dev panel (H={horizon}, allow_vault=False)...", flush=True)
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

    # Hygiene stats
    btc = df_res.filter(pl.col("symbol") == "BTCUSDT")
    btc_fc1_pct = float((btc["funding_count"] == 1).mean()) * 100.0
    z_in_u = int(df_res.filter(pl.col("in_universe") & (pl.col("quote_volume") <= 0.0)).height)
    n_term = int(df_res.filter(pl.col("is_terminal_bar")).height)
    n_relist_rows = int(df_res.filter(pl.col("segment_id") > 0).height)
    ftt = df_res.filter(pl.col("symbol") == "FTTUSDT").sort("bar_open_ts")
    ftt_info = {
        "rows": len(ftt),
        "last_ts": str(ftt["bar_open_ts"].max()) if len(ftt) else "none",
        "terminal_count": int(ftt["is_terminal_bar"].sum()) if len(ftt) else 0,
    }
    stats = {
        "dropped_raw_rows": int(len(df_raw) - len(df_term)),
        "dev_rows": int(len(df_res)),
        "btc_fc1_pct": btc_fc1_pct,
        "zero_vol_in_univ": z_in_u,
        "terminal_bars": n_term,
        "relist_segment_rows": n_relist_rows,
        "ftt": ftt_info,
        "qr": qr_stats,
        "delist_trunc_univ": int(df_res.filter(pl.col("in_universe") & pl.col("label_delist_truncated")).height),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.write_parquet(str(cache_path))
    print(f"  Cached {cache_path}: {len(df_res):,} rows ({time.perf_counter()-t0:.1f}s) | {stats}", flush=True)
    return df_res, stats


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
    PREDS_CLEAN.mkdir(parents=True, exist_ok=True)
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
            score = 0.5 * vm["mean_pe"] + 0.5 * vm["mean_sp"]
            if best is None or score > best["score"]:
                best = {"ci": ci, "params": params, "score": score, "p_te": p_te}
            logger.log({"stage": f"v1_0_clean_wf_cand_{name}", "fold": f.fold_id, "params": params, "val_sp": vm["mean_sp"], "val_pe": vm["mean_pe"]})

        assert best is not None
        t_std = standardize_z_clipped_bar(
            t_meta.with_columns(pl.Series("z_raw", best["p_te"], dtype=pl.Float64)), "z_raw", "z_std", "can_open", clip=3.5
        ).drop("z_raw")
        oos_parts.append(t_std)

    oos_df = pl.concat(oos_parts).sort(["bar_open_ts", "symbol"])
    assert_vault_locked(oos_df, "bar_open_ts")
    oos_df.write_parquet(str(PREDS_CLEAN / f"oos_{name}_h{horizon}.parquet"))
    rec = _eval_signal(oos_df, "z_std", horizon, logger, "v1_0_clean_oos_summary", f"{name}_h{horizon}")
    return oos_df, rec


def _prep_cal(df: pl.DataFrame, z_col: str, horizon: int, ema_span: int, cal_method: str, out_path: Path) -> str:
    sm = smooth_signal_ema_causal(df, z_col, "__ze__", "can_open", span=ema_span, max_gap_bars=3, clip=3.5)
    cal = calibrate_mu_huber_causal(
        sm, "__ze__", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=horizon + 1,
        shrink=0.5, method=cal_method, enforce_exit_ts=True,
    )
    assert_vault_locked(cal, "bar_open_ts")
    cal.write_parquet(str(out_path))
    return str(out_path)


def main() -> None:
    t0 = time.perf_counter()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)

    df_h3, stats_h3 = _build_clean_panel(3, CLEAN_H3)
    df_h9, stats_h9 = _build_clean_panel(9, CLEAN_H9)

    assert stats_h3["btc_fc1_pct"] > 99.5, f"BTCUSDT fc==1 failed: {stats_h3['btc_fc1_pct']}"
    # Only allow isolated < gap_bars (1-2 bar) terminal halts (e.g. LUNAUSDT 2022-05-12..13 collapse tail)
    z_rem = df_h3.filter(pl.col("in_universe") & (pl.col("quote_volume") <= 0.0)).select(["symbol", "bar_open_ts", "is_terminal_bar"])
    assert len(z_rem) <= 2 and set(z_rem["symbol"].to_list()).issubset({"LUNAUSDT"}), f"Unexpected zero-vol in universe: {z_rem}"
    assert stats_h3["ftt"]["terminal_count"] >= 1, f"FTTUSDT terminal not flagged: {stats_h3['ftt']}"

    # Zero-ML baselines
    p2_results: list[dict[str, Any]] = []
    print("\n=== CLEAN ZERO-ML BASELINES (Dev 2021-01..2025-06, Vault Locked) ===", flush=True)
    for hz, dfp in ((3, df_h3), (9, df_h9)):
        for col, lbl in (
            ("z_carry_only", "carry_only"),
            ("z_positioning_only", "positioning_only"),
            ("z_orderflow_only", "orderflow_only"),
            ("z_mom_rev", "mom_rev"),
            ("z_composite_ew", "composite_ew"),
        ):
            r = _eval_signal(dfp, col, hz, logger, "v1_0_clean_zero_ml", f"{lbl}_h{hz}")
            p2_results.append(r)
            print(f"  {r['name']:24s}: SpIC={r['mean_sp']:+.5f}(t={r['sp_nw_t']:+.2f}) PeIC={r['mean_pe']:+.5f}(t={r['pe_nw_t']:+.2f}) Q5-Q1={r['q5_q1_ann']:+.1%}(S={r['q5_q1_sr']:+.2f})", flush=True)

    # Walk-forward ML models (incl. ridge_no_pos_h9 check for Step 0 Check #3)
    gr_all = tuple(f"gr_{c}" for c in ALL_FEATURES)
    no_pos_feats = tuple(c for c in ALL_FEATURES if c not in POSITIONING_FEATURES)
    gr_no_pos = tuple(f"gr_{c}" for c in no_pos_feats)
    lgbm_grid = [
        {"max_depth": 4, "learning_rate": 0.04, "min_child_samples": 150, "huber_alpha": 1.5},
        {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 250, "huber_alpha": 1.5},
    ]
    ridge_grid = [{"alpha": 1e2}, {"alpha": 1e3}, {"alpha": 1e4}]

    print("\n=== CLEAN PURGED QUARTERLY WALK-FORWARD (18 folds, 2021-01..2025-06) ===", flush=True)
    ml_oos_recs: list[dict[str, Any]] = []
    for hz, dfp in ((3, df_h3), (9, df_h9)):
        _, r_rdg = _run_wf(dfp, "ridge_all", "ridge", gr_all, "y_huber", ridge_grid, hz, logger, impute_for_linear=True)
        p2_results.append(r_rdg)
        ml_oos_recs.append(r_rdg)
        print(f"  {r_rdg['name']:24s}: SpIC={r_rdg['mean_sp']:+.5f}(t={r_rdg['sp_nw_t']:+.2f}) PeIC={r_rdg['mean_pe']:+.5f}(t={r_rdg['pe_nw_t']:+.2f}) Q5-Q1={r_rdg['q5_q1_ann']:+.1%}(S={r_rdg['q5_q1_sr']:+.2f})", flush=True)

        _, r_lgb = _run_wf(dfp, "lgbm_huber_all", "lgbm_huber", ALL_FEATURES, "y_huber", lgbm_grid, hz, logger, impute_for_linear=False)
        p2_results.append(r_lgb)
        ml_oos_recs.append(r_lgb)
        print(f"  {r_lgb['name']:24s}: SpIC={r_lgb['mean_sp']:+.5f}(t={r_lgb['sp_nw_t']:+.2f}) PeIC={r_lgb['mean_pe']:+.5f}(t={r_lgb['pe_nw_t']:+.2f}) Q5-Q1={r_lgb['q5_q1_ann']:+.1%}(S={r_lgb['q5_q1_sr']:+.2f})", flush=True)

    _, r_nopos = _run_wf(df_h9, "ridge_no_pos", "ridge", gr_no_pos, "y_huber", ridge_grid, 9, logger, impute_for_linear=True)
    p2_results.append(r_nopos)
    print(f"  {r_nopos['name']:24s}: SpIC={r_nopos['mean_sp']:+.5f}(t={r_nopos['sp_nw_t']:+.2f}) PeIC={r_nopos['mean_pe']:+.5f}(t={r_nopos['pe_nw_t']:+.2f}) Q5-Q1={r_nopos['q5_q1_ann']:+.1%}(S={r_nopos['q5_q1_sr']:+.2f})", flush=True)

    # Pick winner among the 4 standard models strictly by PeIC (same rule as Phase 3)
    best_ml = max(ml_oos_recs, key=lambda r: (r["mean_pe"], r["q5_q1_sr"]))
    hz_win = int(best_ml["horizon"])
    ml_base = best_ml["name"].rsplit("_h", 1)[0]
    print(f"\nClean Phase 2 Winner (by PeIC): {best_ml['name']} (H={hz_win}, Sp={best_ml['mean_sp']:+.5f}, Pe={best_ml['mean_pe']:+.5f})", flush=True)

    # Prepare calibrated signals & return matrix
    btc = df_h3.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_h3.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")
    rm_path = CACHE_DIR / "dev_ret_mat_clean.parquet"
    df_h3.select(["bar_open_ts", "symbol", "ret_bar"]).write_parquet(str(rm_path))

    df_ml = pl.read_parquet(str(PREDS_CLEAN / f"oos_{ml_base}_h{hz_win}.parquet"))
    df_nopos = pl.read_parquet(str(PREDS_CLEAN / "oos_ridge_no_pos_h9.parquet"))
    df_src = df_h3 if hz_win == 3 else df_h9
    base_cols = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "r_res", "exit_ts", "beta_btc_30d", "beta_eth_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est", "block_new_short",
    ]
    sig_paths = {
        "ml_winsor": _prep_cal(df_ml, "z_std", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_clean_ml_winsor.parquet"),
        "ml_rankmad": _prep_cal(df_ml, "z_std", hz_win, 3, "rank_mad", CACHE_DIR / "cal_clean_ml_rankmad.parquet"),
        "comp_ew": _prep_cal(df_src.select(base_cols + ["z_composite_ew"]), "z_composite_ew", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_clean_comp_ew.parquet"),
        "carry_only": _prep_cal(df_src.select(base_cols + ["z_carry_only"]), "z_carry_only", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_clean_carry_only.parquet"),
        "orderflow_only": _prep_cal(df_src.select(base_cols + ["z_orderflow_only"]), "z_orderflow_only", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_clean_orderflow_only.parquet"),
        "ridge_no_pos_rankmad": _prep_cal(df_nopos, "z_std", 9, 3, "rank_mad", CACHE_DIR / "cal_clean_nopos_rankmad.parquet"),
    }

    tasks = [
        {"key": "ml_taker_5bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_24h_taker_5bps", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 3, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_maker_2bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": MAKER_FEE, "use_spread": False, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_2x_10bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 2.0, "aum": DEFAULT_AUM},
        {"key": "ml_rankmad_ablation", "sig_key": "ml_rankmad", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "comp_ew_taker_5bps", "sig_key": "comp_ew", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "carry_taker_5bps", "sig_key": "carry_only", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "orderflow_taker_5bps", "sig_key": "orderflow_only", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ridge_no_pos_rankmad", "sig_key": "ridge_no_pos_rankmad", "horizon": 9, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
    ]

    print(f"\n=== Running {len(tasks)} Clean Clarabel Backtests (8 workers) ===", flush=True)
    tb = time.perf_counter()
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(rm_path), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks):
            bt_out[k] = (ddf, summ)
    print(f"Clean backtests done in {time.perf_counter()-tb:.1f}s", flush=True)

    # Compare against pre-fix phase3_summary.json
    p3_old = json.loads((CACHE_DIR / "phase3_summary.json").read_text(encoding="utf-8"))["summaries"]

    regs: dict[str, Any] = {}
    yearly_all: list[dict[str, Any]] = []
    daily_exports = []
    strat_srs: list[float] = []
    ex21_summs: dict[str, Any] = {}

    for t in tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        reg = btc_eth_regression(ddf, bench, lags=max(hz_win, 12))
        regs[k] = reg
        strat_srs.append(summ["net_sharpe"])
        ex_df = ddf.filter(pl.col("bar_open_ts").dt.year() >= 2022)
        ex_s = _ext(ex_df)
        ex21_summs[k] = ex_s
        full_s = _ext(ddf)
        summ["dd_vol"] = full_s["dd_vol"]
        summ["calmar"] = full_s["calmar"]

        logger.log({
            "stage": "v1_0_corrected_baseline",
            "scenario": k,
            "net_sharpe": summ["net_sharpe"],
            "ex21_net_sharpe": ex_s["net_sharpe"],
            "gross_sharpe": summ["gross_sharpe"],
            "ann_turnover": summ["ann_turnover"],
            "max_drawdown": summ["max_drawdown"],
            "dd_vol": summ["dd_vol"],
            "calmar": summ["calmar"],
            "cost_coverage": summ["cost_coverage"],
            "beta_btc": reg["beta_btc"],
            "beta_eth": reg["beta_eth"],
            "r2": reg["r2"],
            "n_failed": summ["diagnostics"]["n_failed"],
            "n_infeasible": summ["diagnostics"]["n_infeasible"],
        })
        for yr in (2021, 2022, 2023, 2024, 2025):
            sub = ddf.filter(pl.col("bar_open_ts").dt.year() == yr)
            if len(sub) == 0:
                continue
            yearly_all.append({"scenario": k, "year": yr, **_ext(sub)})
        daily_exports.append(ddf.with_columns(pl.lit(k).alias("scenario")))

    daily_cat = pl.concat(daily_exports).sort(["scenario", "bar_open_ts"])
    daily_cat.write_parquet(str(ART_DIR / "daily_pnl.parquet"))
    pl.DataFrame(yearly_all).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))

    # Daily return correlations (carry, orderflow, ml_rankmad)
    corr_cols = ["carry_taker_5bps", "orderflow_taker_5bps", "ml_rankmad_ablation"]
    piv = (
        daily_cat.filter(pl.col("scenario").is_in(corr_cols))
        .with_columns(pl.col("bar_open_ts").dt.date().alias("dt"))
        .group_by(["dt", "scenario"])
        .agg(pl.col("net_ret").sum().alias("dret"))
        .pivot(values="dret", index="dt", on="scenario")
        .sort("dt")
    )
    cmat_full = np.corrcoef(np.column_stack([piv[c].fill_null(0.0).to_numpy() for c in corr_cols]).T)
    piv_ex = piv.filter(pl.col("dt").dt.year() >= 2022)
    cmat_ex = np.corrcoef(np.column_stack([piv_ex[c].fill_null(0.0).to_numpy() for c in corr_cols]).T)

    # DSR
    var_bar = float(np.var(np.array(strat_srs) / math.sqrt(BARS_PER_YEAR), ddof=1)) if len(strat_srs) > 1 else 0.0
    prim_ddf, prim_s = bt_out["ml_taker_5bps_100k"]
    dsr_strat = compute_crypto_dsr(prim_ddf["net_ret"].to_numpy(), len(strat_srs), var_bar)
    dsr_all = compute_crypto_dsr(prim_ddf["net_ret"].to_numpy(), logger.count, var_bar)
    rm_ddf, _ = bt_out["ml_rankmad_ablation"]
    dsr_rm_all = compute_crypto_dsr(rm_ddf["net_ret"].to_numpy(), logger.count, var_bar)

    # Build Markdown Report
    lines = [
        "# Crypto `v1.0` Corrected Baseline (Post-Fix Bug #1 Funding Jitter + Bug #2 Zombie/Gap Clean, Vault Strictly Locked)",
        "",
        f"> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).",
        f"> **Clean Winner (by PeIC):** `{best_ml['name']}` (`H = {hz_win}` bars, `SpIC = {best_ml['mean_sp']:+.5f}` `t={best_ml['sp_nw_t']:+.2f}`, `PeIC = {best_ml['mean_pe']:+.5f}` `t={best_ml['pe_nw_t']:+.2f}`).",
        "> **DECISION GATE STATUS:** **STOP** — Corrected baseline reported below; awaiting approval before proceeding to `v1.1`.",
        "",
        "## 1. Clean Archive Hygiene Verification",
        f"- **Zero-volume zombie bars dropped (`>= 3` consecutive):** `{stats_h3['dropped_raw_rows']:,}` Dev rows removed.",
        f"- **`BTCUSDT` Dev `funding_count == 1`:** **`{stats_h3['btc_fc1_pct']:.2f}%`** (was `63.4%` pre-fix due to `+2ms` jitter).",
        f"- **Zero-volume bars inside `in_universe`:** **`{stats_h3['zero_vol_in_univ']}`** (was `248` pre-fix; remaining 2 are `LUNAUSDT` `2022-05-12 16:00` & `2022-05-13 00:00` final 2-bar delisting tail `< gap_bars=3`, `is_terminal_bar=True`).",
        f"- **`FTTUSDT` cleaned:** `{stats_h3['ftt']['rows']}` active rows, last bar `{stats_h3['ftt']['last_ts']}`, `terminal_count = {stats_h3['ftt']['terminal_count']}` (was `terminal=0` with `2,879` zombie bars).",
        f"- **Terminal bars flagged (delist or mid-history `>= 24h` gap):** `{stats_h3['terminal_bars']:,}` (`delist_trunc_univ = {stats_h3['delist_trunc_univ']}`, re-listed `segment_id > 0` rows = `{stats_h3['relist_segment_rows']:,}`).",
        f"- **QR orthogonality (`H=3 / H=9`):** `max_orth_err = {stats_h3['qr']['max_orth_err']:.3e} / {stats_h9['qr']['max_orth_err']:.3e}`.",
        "",
        "## 2. Clean Phase 2 Signal Quality (`Dev 2021-01..2025-06`)",
        "",
        "| Signal / Model | H | Spearman IC (NW t) | Pearson IC (NW t) | Q5–Q1 Ann (S) | Bars |",
        "|---|---:|---|---|---|---:|",
    ]
    for r in p2_results:
        lines.append(
            f"| `{r['name']}` | {r['horizon']} | {r['mean_sp']:+.5f} ({r['sp_nw_t']:+.2f}) | {r['mean_pe']:+.5f} ({r['pe_nw_t']:+.2f}) | {r['q5_q1_ann']:+.1%} ({r['q5_q1_sr']:+.2f}) | {r['n_bars']} |"
        )

    lines.extend([
        "",
        "## 3. Pre-Fix vs. Post-Fix Delta (`Full Dev 2021–2025H1`, `$100k` VIP0 Taker `5 bps`)",
        "",
        "| Scenario | Pre-Fix Net S | Post-Fix Net S | Δ Net S | Pre-Fix Fund Ann | Post-Fix Fund Ann | Pre-Fix Max DD | Post-Fix Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in ("carry_taker_5bps", "comp_ew_taker_5bps", "ml_taker_5bps_100k", "ml_rankmad_ablation", "ml_2x_10bps_100k", "ml_maker_2bps_100k"):
        if k in p3_old and k in bt_out:
            o = p3_old[k]
            n = bt_out[k][1]
            lines.append(
                f"| `{k}` | {o['net_sharpe']:+.3f} | {n['net_sharpe']:+.3f} | {n['net_sharpe']-o['net_sharpe']:+.3f} "
                f"| {o['funding_ann_ret']:+.1%} | {n['funding_ann_ret']:+.1%} | {o['max_drawdown']:.1%} | {n['max_drawdown']:.1%} |"
            )

    lines.extend([
        "",
        "## 4. Clean Portfolio Performance — Full (`2021–2025H1`) & Ex-2021 (`2022–2025H1`)",
        "",
        "| Scenario | Window | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | DD/Vol | Calmar | Ann TO | Cov | β_BTC / β_ETH | R² | Solver |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        ex = ex21_summs[k]
        r = regs[k]
        d = s["diagnostics"]
        lines.append(
            f"| `{k}` | Full (21–25H1) | {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['net_ann_ret']:+.1%} "
            f"| {s['price_ann_ret']:+.1%} / {s['funding_ann_ret']:+.1%} | {s['ann_vol']:.1%} | {s['max_drawdown']:.1%} "
            f"| {s['dd_vol']:.2f} | {s['calmar']:+.2f} | {s['ann_turnover']:.1f}x | {s['cost_coverage']:.2f}x "
            f"| {r['beta_btc']:+.3f} / {r['beta_eth']:+.3f} | {r['r2']:.4f} | {d['n_optimal']}/{d['n_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
        lines.append(
            f"| `{k}` | Ex-2021 (22–25H1) | {ex['net_sharpe']:+.3f} | {ex['gross_sharpe']:+.3f} | {ex['net_ann_ret']:+.1%} "
            f"| {ex['price_ann_ret']:+.1%} / {ex['funding_ann_ret']:+.1%} | {ex['ann_vol']:.1%} | {ex['max_drawdown']:.1%} "
            f"| {ex['dd_vol']:.2f} | {ex['calmar']:+.2f} | {ex['ann_turnover']:.1f}x | {ex['cost_coverage']:.2f}x | — | — | — |"
        )

    lines.extend(["", "## 5. Year-by-Year Breakdown (`carry`, `orderflow`, `ml_taker`, `ml_rankmad`, `ridge_no_pos`)", "",
                  "| Scenario | Yr | Net S | Price / Fund | Vol | Max DD | DD/Vol | Ann TO |",
                  "|---|---:|---:|---|---:|---:|---:|---:|"])
    for sc in ("carry_taker_5bps", "orderflow_taker_5bps", "ml_taker_5bps_100k", "ml_rankmad_ablation", "ridge_no_pos_rankmad"):
        for r in [x for x in yearly_all if x["scenario"] == sc]:
            lines.append(
                f"| `{sc}` | {r['year']} | {r['net_sharpe']:+.2f} | {r['price_ann_ret']:+.1%} / {r['funding_ann_ret']:+.1%} "
                f"| {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} | {r['dd_vol']:.2f} | {r['ann_turnover']:.1f}x |"
            )

    lines.extend(["", "## 6. Daily Return Correlations (Clean Archive)", "", "### Full Dev (`2021–2025H1`)",
                  "| | `carry_taker_5bps` | `orderflow_taker_5bps` | `ml_rankmad_ablation` |", "|---|---:|---:|---:|"])
    for i, c in enumerate(corr_cols):
        lines.append(f"| `{c}` | {cmat_full[i,0]:+.3f} | {cmat_full[i,1]:+.3f} | {cmat_full[i,2]:+.3f} |")
    lines.extend(["", "### Ex-2021 (`2022–2025H1`)",
                  "| | `carry_taker_5bps` | `orderflow_taker_5bps` | `ml_rankmad_ablation` |", "|---|---:|---:|---:|"])
    for i, c in enumerate(corr_cols):
        lines.append(f"| `{c}` | {cmat_ex[i,0]:+.3f} | {cmat_ex[i,1]:+.3f} | {cmat_ex[i,2]:+.3f} |")

    lines.extend([
        "",
        "## 7. Cumulative DSR & `positioning` Check",
        f"- Total cumulative trials logged (`{TRIALS_LOG_PATH}`): **`{logger.count}`**.",
        f"- `ml_taker_5bps_100k`: `DSR (strat, N={len(strat_srs)}) = {dsr_strat['dsr']:.4f}` | `DSR (all trials, N={logger.count}) = {dsr_all['dsr']:.4f}`.",
        f"- `ml_rankmad_ablation`: `DSR (all trials, N={logger.count}) = {dsr_rm_all['dsr']:.4f}`.",
        f"- `ridge_no_pos_rankmad` (`H=9`, 31 features, dropping 10 `positioning` features): Full Net S **`{bt_out['ridge_no_pos_rankmad'][1]['net_sharpe']:+.3f}`**, Ex-2021 Net S **`{ex21_summs['ridge_no_pos_rankmad']['net_sharpe']:+.3f}`** vs `ml_rankmad_ablation` Full **`{bt_out['ml_rankmad_ablation'][1]['net_sharpe']:+.3f}`**, Ex-2021 **`{ex21_summs['ml_rankmad_ablation']['net_sharpe']:+.3f}`**.",
        f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.",
    ])

    out_md = REPORTS_DIR / "v1_0_corrected_baseline.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "v1_0_corrected_summary.json").write_text(
        json.dumps({
            "stats_h3": stats_h3,
            "stats_h9": stats_h9,
            "best_ml": best_ml,
            "summaries": {k: bt_out[k][1] for k in bt_out},
            "ex21": ex21_summs,
            "regs": regs,
            "dsr_strat": dsr_strat,
            "dsr_all": dsr_all,
            "dsr_rm_all": dsr_rm_all,
            "total_trials": logger.count,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nCorrected baseline saved to {out_md} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
