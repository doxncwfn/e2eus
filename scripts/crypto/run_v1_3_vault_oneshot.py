"""One-Shot Untouched Crypto Vault Unseal (2025-07-01..2026-12-24) — Frozen v1_3_lgbm_h3_wstd_5bps.

STRICTLY ONE-SHOT: Zero tuning, zero edits to src/crypto/ or frozen Dev reports.
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from crypto.backtest import btc_eth_regression, run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal, standardize_z_clipped_bar
from crypto.config import (
    ALL_FEATURES,
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    MAKER_FEE,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.loader import load_um_8h_panel
from crypto.optimizer import CryptoReturnMatrix, build_neutrality_matrix, solve_crypto_bar
from crypto.signals import (
    CryptoTrialLogger,
    build_quarterly_folds,
    compute_bar_ic_metrics,
    fit_and_predict_crypto,
    get_crypto_feature_matrix,
)
from crypto.universe import build_crypto_universe, mark_terminal_bars
from e2eus.gates import newey_west_t_stat

ART_DIR = REPORTS_DIR / "artifacts_vault_oneshot"
PREDS_DEV_H3 = CACHE_DIR / "phase2_preds_clean" / "oos_lgbm_huber_all_h3.parquet"
WARMUP_START = datetime(2025, 5, 1, 0, 0, tzinfo=UTC)
VAULT_COMPLETED_END = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)

# Exact frozen v1.3 hyperparameters (DO NOT CHANGE)
FROZEN_GRID = [
    {"max_depth": 4, "learning_rate": 0.04, "min_child_samples": 150, "huber_alpha": 1.5},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 250, "huber_alpha": 1.5},
]
FROZEN_LAM = 4.0
FROZEN_W_MAX = 0.03
FROZEN_RHO = 5.0
FROZEN_HORIZON = 3

_W_RM: CryptoReturnMatrix | None = None
_W_SIG: pl.DataFrame | None = None
_W_MKT: pl.DataFrame | None = None
_W_END: datetime | None = None


def _init_worker(rm_path: str, cal_path: str, mkt_path: str, vault_end: datetime) -> None:
    global _W_RM, _W_SIG, _W_MKT, _W_END
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _W_RM = CryptoReturnMatrix(pl.read_parquet(rm_path))
    _W_SIG = pl.read_parquet(cal_path)
    _W_MKT = pl.read_parquet(mkt_path)
    _W_END = vault_end


def _run_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    assert _W_RM is not None and _W_SIG is not None and _W_MKT is not None and _W_END is not None
    ddf, summ = run_crypto_backtest(
        df_sig=_W_SIG,
        df_mkt=_W_MKT,
        risk_matrix=_W_RM,
        eval_start=WARMUP_START,
        eval_end=_W_END,
        lam=FROZEN_LAM,
        rho=FROZEN_RHO,
        aum=float(task["aum"]),
        fee_rate=float(task["fee_rate"]),
        spread_floor=SPREAD_FLOOR,
        use_spread=bool(task["use_spread"]),
        cost_mult=float(task["cost_mult"]),
        horizon=FROZEN_HORIZON,
        w_max=FROZEN_W_MAX,
        rebalance_every=1,
        opt_c=1.0,
        funding_carry_mult=float(task["fc_mult"]),
    )
    # Slice strictly to untouched Vault window (>= 2025-07-01 00:00 UTC)
    v_ddf = ddf.filter(pl.col("bar_open_ts") >= VAULT_START).sort("bar_open_ts")
    v_ext = _ext(v_ddf)
    v_ext["diagnostics"] = summ["diagnostics"]
    return task["key"], v_ddf, v_ext


def _ext(sub: pl.DataFrame) -> dict[str, Any]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def _vault_detractors(df_cal: pl.DataFrame, df_mkt: pl.DataFrame, rm: CryptoReturnMatrix, vault_end: datetime) -> list[dict[str, Any]]:
    sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "mu", "beta_btc_30d", "beta_eth_30d", "log_qvol_14d", "vol_14d",
        "quote_volume", "half_spread_est", "block_new_short",
    ]
    sub = df_cal.select(sel).filter(pl.col("bar_open_ts") >= WARMUP_START - timedelta(days=2)).sort(["bar_open_ts", "symbol"])
    mkt_sub = df_mkt.select(["bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar"]).filter(
        pl.col("bar_open_ts") >= WARMUP_START - timedelta(days=2)
    ).sort(["bar_open_ts", "symbol"])
    mts_arr = mkt_sub["bar_open_ts"].to_numpy()
    mbounds = [0]
    if len(mkt_sub) > 1:
        mbounds.extend((np.flatnonzero(mts_arr[1:] != mts_arr[:-1]) + 1).tolist())
    mbounds.append(len(mkt_sub))
    mkt_slices = {
        mkt_sub.slice(mbounds[i], mbounds[i + 1] - mbounds[i])["bar_open_ts"][0]: mkt_sub.slice(mbounds[i], mbounds[i + 1] - mbounds[i])
        for i in range(len(mbounds) - 1)
    }
    all_ts = sub["bar_open_ts"].unique().sort().to_list()
    ts_arr = sub["bar_open_ts"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(len(sub))
    bar_slices = {
        sub.slice(bounds[i], bounds[i + 1] - bounds[i])["bar_open_ts"][0]: sub.slice(bounds[i], bounds[i + 1] - bounds[i])
        for i in range(len(bounds) - 1)
    }

    w_old: dict[str, float] = {}
    last_attr: dict[str, tuple[float, float, float, float, float, float, bool]] = {}
    sym_pnl: dict[str, list[float]] = {}  # [tot, long, short, price, fund, tc, bars]

    for idx in range(len(all_ts) - 1):
        sig_ts, exec_ts = all_ts[idx], all_ts[idx + 1]
        if exec_ts < WARMUP_START:
            continue
        if exec_ts > vault_end:
            break
        sig_sl, exec_sl = bar_slices.get(sig_ts), mkt_slices.get(exec_ts)
        if sig_sl is None or exec_sl is None:
            continue

        co = sig_sl.filter(pl.col("can_open"))
        s_open = [str(s) for s in co["symbol"].to_list()]
        n_open = len(s_open)
        mu_o = np.asarray(co["mu"].fill_null(0.0).to_numpy(), dtype=np.float64)
        f_sig = np.asarray(co["funding_sum"].fill_null(0.0).to_numpy(), dtype=np.float64)
        mu_o = mu_o - 0.5 * float(FROZEN_HORIZON) * np.clip(f_sig, -0.01, 0.01)
        bb_o = np.asarray(co["beta_btc_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        be_o = np.asarray(co["beta_eth_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        lq_o = np.asarray(co["log_qvol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        vl_o = np.asarray(co["vol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        qv_o = np.asarray(co["quote_volume"].fill_null(0.0).to_numpy(), dtype=np.float64)
        hs_o = np.asarray(co["half_spread_est"].fill_null(SPREAD_FLOOR).to_numpy(), dtype=np.float64)
        sq_o = co["block_new_short"].fill_null(False).to_numpy().astype(bool)
        for j in range(n_open):
            last_attr[s_open[j]] = (float(bb_o[j]), float(be_o[j]), float(lq_o[j]), float(vl_o[j]), float(qv_o[j]), float(hs_o[j]), bool(sq_o[j]))

        open_set = set(s_open)
        exits = sorted(s for s, wv in w_old.items() if abs(wv) > 1e-12 and s not in open_set)
        n_ex = len(exits)
        if n_ex > 0:
            dflt = (np.nan, np.nan, np.nan, 0.03, 0.0, SPREAD_FLOOR, True)
            syms = s_open + exits
            mu_v = np.concatenate([mu_o, np.zeros(n_ex)])
            bb_v = np.concatenate([bb_o, [last_attr.get(s, dflt)[0] for s in exits]])
            be_v = np.concatenate([be_o, [last_attr.get(s, dflt)[1] for s in exits]])
            lq_v = np.concatenate([lq_o, [last_attr.get(s, dflt)[2] for s in exits]])
            vl_v = np.concatenate([vl_o, [last_attr.get(s, dflt)[3] for s in exits]])
            qv_v = np.concatenate([qv_o, [last_attr.get(s, dflt)[4] for s in exits]])
            hs_v = np.concatenate([hs_o, [last_attr.get(s, dflt)[5] for s in exits]])
            sq_v = np.concatenate([sq_o, np.ones(n_ex, dtype=bool)])
            co_m = np.zeros(n_open + n_ex, dtype=bool)
            co_m[:n_open] = True
            ex_m = ~co_m
        else:
            syms, mu_v, bb_v, be_v, lq_v, vl_v, qv_v, hs_v, sq_v = s_open, mu_o, bb_o, be_o, lq_o, vl_o, qv_o, hs_o, sq_o
            co_m = np.ones(n_open, dtype=bool)
            ex_m = np.zeros(n_open, dtype=bool)

        wo_vec = np.array([w_old.get(s, 0.0) for s in syms], dtype=np.float64)
        c_lin = TAKER_FEE + np.maximum(hs_v, SPREAD_FLOOR)
        vl_safe = np.where(np.isfinite(vl_v) & (vl_v > 0.0), vl_v, 0.02)
        k_imp = np.where(np.isfinite(qv_v) & (qv_v > 0.0), 0.5 * vl_safe * np.sqrt(DEFAULT_AUM / np.maximum(qv_v, 1.0)), 0.0)
        b_mat, f_sh, d_sh = rm.compute_pca_risk(sig_ts, syms, horizon=FROZEN_HORIZON)
        x_z = build_neutrality_matrix(bb_v, be_v, lq_v, vl_v, co_m)
        sol = solve_crypto_bar(
            mu=mu_v, w_old=wo_vec, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
            c_lin=c_lin, k_imp=k_imp, qvol_8h=qv_v, block_new_short=sq_v, exit_only=ex_m,
            lam=FROZEN_LAM, rho=FROZEN_RHO, aum=DEFAULT_AUM, w_max=FROZEN_W_MAX, horizon=FROZEN_HORIZON, opt_c=1.0,
        )
        w_target = {syms[j]: float(sol.w[j]) for j in range(len(syms)) if abs(sol.w[j]) > 1e-12}
        cost_map = {syms[j]: (float(c_lin[j]), float(k_imp[j])) for j in range(len(syms))}

        mkt = {
            str(s): (float(o), float(c), float(f), bool(tm))
            for s, o, c, f, tm in zip(
                exec_sl["symbol"].to_list(),
                exec_sl["open"].to_numpy(),
                exec_sl["close"].to_numpy(),
                exec_sl["funding_sum"].fill_null(0.0).to_numpy(),
                exec_sl["is_terminal_bar"].fill_null(False).to_numpy(),
            )
        }
        in_v = exec_ts >= VAULT_START
        price_bar = fund_bar = tc_bar = 0.0
        w_next: dict[str, float] = {}
        for s in set(w_old) | set(w_target):
            wo, wt_s = w_old.get(s, 0.0), w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    pv = -abs(wo) * 0.005
                    price_bar += pv
                    if in_v:
                        rec = sym_pnl.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        rec[0] += pv; rec[1 if wo > 0 else 2] += pv; rec[3] += pv
                continue
            o_px, c_px, f_sum, is_term = info
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px) and c_px > 0.0):
                continue
            adw = abs(wt_s - wo)
            tc_s = 0.0
            if adw > 1e-12:
                ci, ki = cost_map.get(s, (TAKER_FEE + SPREAD_FLOOR, 0.0))
                tc_s = ci * adw + ki * (adw ** 1.5)
                tc_bar += tc_s
            r_p = (c_px / o_px - 1.0)
            pv = wt_s * r_p - (abs(wt_s) * 0.005 if is_term else 0.0)
            fv = -wt_s * f_sum
            tot = pv + fv
            price_bar += pv; fund_bar += fv
            if in_v and (abs(wt_s) > 1e-12 or tc_s > 0.0):
                rec = sym_pnl.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                rec[0] += tot; rec[1 if wt_s > 0 else 2] += tot; rec[3] += pv; rec[4] += fv; rec[5] += tc_s
                if abs(wt_s) > 1e-12:
                    rec[6] += 1.0
            if abs(wt_s) > 1e-12 and not is_term:
                w_next[s] = wt_s
        denom = max(1e-12, 1.0 + price_bar + fund_bar - tc_bar)
        w_old = {s: wp * (1.0 + ((mkt[s][1] / mkt[s][0] - 1.0) - mkt[s][2])) / denom for s, wp in w_next.items()}

    return [
        {"symbol": s, "total": v[0], "long": v[1], "short": v[2], "price": v[3], "funding": v[4], "tc": v[5], "bars": int(v[6])}
        for s, v in sorted(sym_pnl.items(), key=lambda kv: kv[1][0])[:10]
    ]


def main() -> None:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=UserWarning)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)

    # =========================================================================
    # Step 0: Build Full Causal Panel & Audit Vault Hygiene (2025-07..2026-12)
    # =========================================================================
    print("=== STEP 0: UNSEALING ARCHIVE (ONE-SHOT, 2020-01..2026-12) ===", flush=True)
    df_raw = load_um_8h_panel(RAW_PANEL_PATH, allow_vault=True)
    vault_end = df_raw["bar_open_ts"].max()
    n_raw_v = int(df_raw.filter(pl.col("bar_open_ts") >= VAULT_START).height)

    df_term = mark_terminal_bars(df_raw)
    n_clean_v = int(df_term.filter(pl.col("bar_open_ts") >= VAULT_START).height)
    df_univ = build_crypto_universe(df_term)
    df_exp = compute_crypto_exposures(df_univ, horizon=FROZEN_HORIZON)
    df_feat = compute_crypto_features(df_exp)
    df_gr = add_cross_sectional_gauss_rank(df_feat, cols=ALL_FEATURES, mask_col="can_open")
    df_fwd = compute_crypto_forward_returns(df_gr, horizon=FROZEN_HORIZON)
    df_res, qr_stats = residualize_crypto_targets(df_fwd)

    # Vault hygiene metrics
    v_df = df_res.filter(pl.col("bar_open_ts") >= VAULT_START)
    v_u = v_df.filter(pl.col("in_universe"))
    btc_v = v_df.filter(pl.col("symbol") == "BTCUSDT")
    btc_vc = btc_v.filter(pl.col("bar_open_ts") <= VAULT_COMPLETED_END)
    btc_fc1_all = float((btc_v["funding_count"] == 1).mean()) * 100.0
    btc_fc1_cmp = float((btc_vc["funding_count"] == 1).mean()) * 100.0
    breadth = v_u.group_by("bar_open_ts").len()["len"]
    hygiene = {
        "vault_start": str(VAULT_START),
        "vault_end": str(vault_end),
        "vault_bars": int(v_df["bar_open_ts"].n_unique()),
        "vault_rows": int(len(v_df)),
        "vault_unique_syms": int(v_df["symbol"].n_unique()),
        "zombie_rows_dropped_vault": n_raw_v - n_clean_v,
        "zero_vol_in_univ_vault": int(v_u.filter(pl.col("quote_volume") <= 0.0).height),
        "btc_fc1_pct_all_vault": btc_fc1_all,
        "btc_fc1_pct_2025_07_to_2026_11": btc_fc1_cmp,
        "breadth_mean": float(breadth.mean()),
        "breadth_min": int(breadth.min()),
        "breadth_max": int(breadth.max()),
        "terminal_bars_vault": int(v_df.filter(pl.col("is_terminal_bar")).height),
        "relist_seg_rows_vault": int(v_df.filter(pl.col("segment_id") > 0).height),
        "delist_trunc_univ_vault": int(v_u.filter(pl.col("label_delist_truncated")).height),
        "premium_close_cov": float(v_u["premium_close"].is_not_null().mean()) * 100.0,
        "oi_usd_cov": float(v_u["oi_usd"].is_not_null().mean()) * 100.0,
        "qr_max_orth_err_all": float(qr_stats["max_orth_err"]),
        "qr_max_dollar_err_all": float(qr_stats["max_dollar_err"]),
    }
    print(f"Vault Hygiene: {hygiene}", flush=True)
    assert btc_fc1_cmp >= 99.0, f"Vault BTCUSDT fc==1 (completed months) too low: {btc_fc1_cmp:.2f}%"
    assert qr_stats["max_orth_err"] < 1e-8, f"QR orth err too large: {qr_stats['max_orth_err']}"

    # =========================================================================
    # Step 1: Frozen Walk-Forward Continuation (2025Q3..2026Q4, 6 new folds)
    # =========================================================================
    print("\n=== STEP 1: FROZEN LGBM_HUBER_ALL_H3 WALK-FORWARD (2025Q3..2026Q4) ===", flush=True)
    df_co = df_res.filter(pl.col("can_open")).sort(["bar_open_ts", "symbol"])
    x_all = get_crypto_feature_matrix(df_co, cols=ALL_FEATURES, impute_for_linear=False)
    ts_all = df_co["bar_open_ts"].to_numpy()
    ex_all = df_co["exit_ts"].to_numpy()
    ex_nn = df_co["exit_ts"].is_not_null().to_numpy()
    y_all = np.asarray(df_co["y_huber"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    y_ok = np.isfinite(y_all)
    purge_dt = timedelta(hours=8 * (FROZEN_HORIZON + 1))
    meta_cols = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "r_res", "exit_ts", "beta_btc_30d", "beta_eth_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est", "block_new_short",
    ]
    meta_df = df_co.select(meta_cols)

    vault_folds = [f for f in build_quarterly_folds(2025, (2026, 4), allow_vault=True) if f.test_start >= VAULT_START]
    oos_vault_parts: list[pl.DataFrame] = []
    for f in vault_folds:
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
        for ci, params in enumerate(FROZEN_GRID):
            p_val, p_te = fit_and_predict_crypto("lgbm_huber", params, x_all[tr_m], y_all[tr_m], [x_val, x_te])
            vm = compute_bar_ic_metrics(v_meta.with_columns(pl.Series("z", p_val[val_sc], dtype=pl.Float64)), "z", "r_res", "can_open")
            score = 0.5 * vm["mean_pe"] + 0.5 * vm["mean_sp"]
            if best is None or score > best["score"]:
                best = {"ci": ci, "params": params, "score": score, "p_te": p_te}
        assert best is not None
        t_std = standardize_z_clipped_bar(
            t_meta.with_columns(pl.Series("z_raw", best["p_te"], dtype=pl.Float64)), "z_raw", "z_std", "can_open", clip=3.5
        ).drop("z_raw")
        oos_vault_parts.append(t_std)
        print(f"  Fold {f.test_start.date()}..{f.test_end.date()}: chosen cfg={best['ci']} ({best['params']}), val_score={best['score']:+.5f}, test_rows={len(t_std):,}", flush=True)

    df_oos_vault = pl.concat(oos_vault_parts).sort(["bar_open_ts", "symbol"])
    df_oos_dev = pl.read_parquet(str(PREDS_DEV_H3))
    df_oos_all = pl.concat([df_oos_dev.select(df_oos_vault.columns), df_oos_vault]).sort(["bar_open_ts", "symbol"])
    df_oos_all.write_parquet(str(CACHE_DIR / "oos_lgbm_h3_dev_plus_vault.parquet"))

    # Vault signal quality table (Full Vault + Quarterly 2025Q3..2026Q4)
    sig_rows: list[str] = []
    for lbl, filt in [
        ("2025Q3", (pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.quarter() == 3)),
        ("2025Q4", (pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.quarter() == 4)),
        ("2026Q1", (pl.col("bar_open_ts").dt.year() == 2026) & (pl.col("bar_open_ts").dt.quarter() == 1)),
        ("2026Q2", (pl.col("bar_open_ts").dt.year() == 2026) & (pl.col("bar_open_ts").dt.quarter() == 2)),
        ("2026Q3", (pl.col("bar_open_ts").dt.year() == 2026) & (pl.col("bar_open_ts").dt.quarter() == 3)),
        ("2026Q4", (pl.col("bar_open_ts").dt.year() == 2026) & (pl.col("bar_open_ts").dt.quarter() == 4)),
        ("Full Vault", pl.lit(True)),
    ]:
        sub = df_oos_vault.filter(filt)
        m = compute_bar_ic_metrics(sub, "z_std", "r_res", "can_open")
        sp_t = newey_west_t_stat(m["sp"], lags=6)
        pe_t = newey_west_t_stat(m["pe"], lags=6)
        q_ann = m["mean_q5_q1"] * (BARS_PER_YEAR / 3.0)
        q_sd = float(np.std(m["q5_q1"], ddof=1)) if len(m["q5_q1"]) > 1 else 0.0
        q_sr = (m["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / 3.0)) if q_sd > 1e-12 else 0.0
        sig_rows.append(f"| {lbl} | {m['mean_sp']:+.5f} ({sp_t:+.2f}) | {m['mean_pe']:+.5f} ({pe_t:+.2f}) | {q_ann:+.1%} ({q_sr:+.2f}) | {len(m['sp'])} |")

    # Causal WStd calibration stitched cleanly across Dev -> Vault
    df_cal = calibrate_mu_huber_causal(
        df_oos_all, "z_std", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=4,
        shrink=0.5, method="rank_mad", scale_mode="wstd", enforce_exit_ts=True,
    )
    cal_path = CACHE_DIR / "cal_v1_3_vault_oneshot.parquet"
    df_cal.write_parquet(str(cal_path))

    rm_path = CACHE_DIR / "ret_mat_dev_plus_vault.parquet"
    df_res.select(["bar_open_ts", "symbol", "ret_bar"]).write_parquet(str(rm_path))
    mkt_path = CACHE_DIR / "mkt_dev_plus_vault.parquet"
    df_mkt = df_res.select(["bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar"])
    df_mkt.write_parquet(str(mkt_path))
    btc = df_res.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_res.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")

    tasks = [
        {"key": "vault_primary_5bps_100k", "aum": DEFAULT_AUM, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "fc_mult": 0.5},
        {"key": "vault_2x_10bps_100k", "aum": DEFAULT_AUM, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 2.0, "fc_mult": 0.5},
        {"key": "vault_aum1m_5bps", "aum": 1_000_000.0, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "fc_mult": 0.5},
        {"key": "vault_maker_2bps_100k", "aum": DEFAULT_AUM, "fee_rate": MAKER_FEE, "use_spread": False, "cost_mult": 1.0, "fc_mult": 0.5},
        {"key": "vault_diag_fc0_100k", "aum": DEFAULT_AUM, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "fc_mult": 0.0},
    ]

    print(f"\n=== RUNNING {len(tasks)} ONE-SHOT VAULT BACKTESTS (2025-07-01..{vault_end}) ===", flush=True)
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=5, initializer=_init_worker, initargs=(str(rm_path), str(cal_path), str(mkt_path), vault_end)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks):
            bt_out[k] = (ddf, summ)
            print(f"  {k:24s}: NetS={summ['net_sharpe']:+.3f} GrsS={summ['gross_sharpe']:+.3f} Price={summ['price_ann_ret']:+.1%} Fund={summ['funding_ann_ret']:+.1%} DD={summ['max_drawdown']:.1%} DD/V={summ['dd_vol']:.2f} TO={summ['ann_turnover']:.1f}x", flush=True)

    # Top-10 detractors on primary
    detractors = _vault_detractors(df_cal, df_mkt, CryptoReturnMatrix(pl.read_parquet(str(rm_path))), vault_end)

    regs, quarterly_all, monthly_all, daily_exports = {}, [], [], []
    for t in tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        reg = btc_eth_regression(ddf, bench, lags=12)
        regs[k] = reg
        logger.log({
            "stage": "v1_3_vault_oneshot",
            "scenario": k,
            "net_sharpe": summ["net_sharpe"],
            "gross_sharpe": summ["gross_sharpe"],
            "price_ann_ret": summ["price_ann_ret"],
            "funding_ann_ret": summ["funding_ann_ret"],
            "lin_tc_ann_ret": summ["lin_tc_ann_ret"],
            "imp_tc_ann_ret": summ["imp_tc_ann_ret"],
            "ann_vol": summ["ann_vol"],
            "max_drawdown": summ["max_drawdown"],
            "dd_vol": summ["dd_vol"],
            "calmar": summ["calmar"],
            "ann_turnover": summ["ann_turnover"],
            "cost_coverage": summ["cost_coverage"],
            "mean_w_ic": summ["mean_w_ic"],
            "beta_btc": reg["beta_btc"],
            "beta_eth": reg["beta_eth"],
            "r2": reg["r2"],
            "n_failed": summ["diagnostics"]["n_failed"],
            "n_infeasible": summ["diagnostics"]["n_infeasible"],
        })
        for y, q in ((2025, 3), (2025, 4), (2026, 1), (2026, 2), (2026, 3), (2026, 4)):
            sub = ddf.filter((pl.col("bar_open_ts").dt.year() == y) & (pl.col("bar_open_ts").dt.quarter() == q))
            if len(sub) > 0:
                quarterly_all.append({"scenario": k, "quarter": f"{y}Q{q}", **_ext(sub)})
        for y, mo in [(2025, m) for m in range(7, 13)] + [(2026, m) for m in range(1, 13)]:
            sub = ddf.filter((pl.col("bar_open_ts").dt.year() == y) & (pl.col("bar_open_ts").dt.month() == mo))
            if len(sub) > 0:
                monthly_all.append({"scenario": k, "month": f"{y}-{mo:02d}", **_ext(sub)})
        daily_exports.append(ddf.with_columns(pl.lit(k).alias("scenario")))

    pl.concat(daily_exports).sort(["scenario", "bar_open_ts"]).write_parquet(str(ART_DIR / "daily_pnl.parquet"))
    pl.DataFrame(quarterly_all).sort(["scenario", "quarter"]).write_csv(str(ART_DIR / "quarterly_summary.csv"))
    pl.DataFrame(monthly_all).sort(["scenario", "month"]).write_csv(str(ART_DIR / "monthly_summary.csv"))

    # Load Dev Ex-2021 reference from v1_3_summary.json
    dev_ex = json.loads((CACHE_DIR / "v1_3_summary.json").read_text(encoding="utf-8"))["ex21"]["v1_3_lgbm_h3_wstd_5bps"]

    # Official Pre-Registered Verdict (vault_primary_5bps_100k ONLY)
    p = bt_out["vault_primary_5bps_100k"][1]
    pr = regs["vault_primary_5bps_100k"]
    pd_diag = p["diagnostics"]
    zero_fail = pd_diag["n_failed"] == 0 and pd_diag["n_infeasible"] == 0

    if p["net_sharpe"] >= 1.00 and p["dd_vol"] <= 1.50 and pr["r2"] <= 0.05 and p["price_ann_ret"] > 0.0 and zero_fail:
        verdict = "TAKER DEPLOY PASS"
    elif 0.50 <= p["net_sharpe"] < 1.00 and p["gross_sharpe"] >= 2.00 and p["price_ann_ret"] > 0.0 and pr["r2"] <= 0.05:
        verdict = "MAKER PAPER-TRADE PASS"
    else:
        verdict = "HARD KILL"

    # Build report
    lines = [
        "# Crypto `v1.3` ONE-SHOT Untouched Vault Evaluation (`2025-07-01..2026-12-24`)",
        "",
        f"> **Vault Status:** **NOW UNSEALED / BURNED** (`2025-07-01 00:00 UTC` .. `{vault_end}`, `~1.5y`). Zero tuning, exact frozen `v1_3_lgbm_h3_wstd_5bps`.",
        f"> **PRE-REGISTERED FINAL VERDICT (`vault_primary_5bps_100k` ONLY):** **`{verdict}`**",
        "",
        "## 1. Step 0: Vault Data Hygiene Audit (`2025-07-01..2026-12-23`)",
        f"- **Vault Bars / Rows / Unique Symbols:** `{hygiene['vault_bars']:,}` bars | `{hygiene['vault_rows']:,}` cleaned rows | `{hygiene['vault_unique_syms']}` symbols",
        f"- **Universe Breadth (`60/80` hysteresis):** mean `{hygiene['breadth_mean']:.1f}` (min `{hygiene['breadth_min']}`, max `{hygiene['breadth_max']}`)",
        f"- **`BTCUSDT` `funding_count == 1`:** `{hygiene['btc_fc1_pct_2025_07_to_2026_11']:.2f}%` (completed `2025-07..2026-11`) | `{hygiene['btc_fc1_pct_all_vault']:.2f}%` (incl. incomplete `2026-12`)",
        f"- **Zombies / Gaps / Delists:** dropped `{hygiene['zombie_rows_dropped_vault']:,}` zombie rows | remaining `zero_vol_in_univ = {hygiene['zero_vol_in_univ_vault']}` | `terminal_bars = {hygiene['terminal_bars_vault']}` | `relist_seg_rows = {hygiene['relist_seg_rows_vault']:,}` | `delist_trunc_univ = {hygiene['delist_trunc_univ_vault']}`",
        f"- **Coverage inside Vault Universe:** `premium_close = {hygiene['premium_close_cov']:.2f}%`, `oi_usd = {hygiene['oi_usd_cov']:.2f}%`",
        f"- **QR Orthogonality (Full Panel):** `max_orth_err = {hygiene['qr_max_orth_err_all']:.3e}`, `max_dollar_err = {hygiene['qr_max_dollar_err_all']:.3e}`",
        "",
        "## 2. Vault Signal Quality (`lgbm_huber_all_h3`, Frozen `12m/6m/3m` WF)",
        "| Period | SpIC (NW t) | PeIC (NW t) | Q5–Q1 Ann (S) | Bars |",
        "|---|---|---|---|---:|",
        *sig_rows,
        "",
        "## 3. Vault Scenario Table vs. `Dev Ex-2021` (`2022–2025H1`)",
        "",
        "| Scenario | Net S | Grs S | Net Ann | Price / Fund / LinTC / Imp | Vol | Max DD | DD/Vol | Calmar | TO | Cov | `w*` IC | β_BTC / β_ETH | R² | Solver |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        f"| *Ref: Dev Ex-2021 (`v1_3`)* | {dev_ex['net_sharpe']:+.3f} | {dev_ex['gross_sharpe']:+.3f} | {dev_ex['net_ann_ret']:+.1%} | {dev_ex['price_ann_ret']:+.1%} / {dev_ex['funding_ann_ret']:+.1%} / {dev_ex['lin_tc_ann_ret']:.1%} / {dev_ex['imp_tc_ann_ret']:.1%} | {dev_ex['ann_vol']:.1%} | {dev_ex['max_drawdown']:.1%} | {dev_ex['dd_vol']:.2f} | {dev_ex['calmar']:+.2f} | {dev_ex['ann_turnover']:.1f}x | {dev_ex['cost_coverage']:.2f}x | {dev_ex['mean_w_ic']:+.5f} | — | — | — |",
    ]
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        r = regs[k]
        d = s["diagnostics"]
        note = " *(upper bound)*" if "maker" in k else (" *(diag only)*" if "diag" in k else "")
        lines.append(
            f"| **`{k}`**{note} | {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['net_ann_ret']:+.1%} "
            f"| {s['price_ann_ret']:+.1%} / {s['funding_ann_ret']:+.1%} / {s['lin_tc_ann_ret']:.1%} / {s['imp_tc_ann_ret']:.1%} "
            f"| {s['ann_vol']:.1%} | {s['max_drawdown']:.1%} | {s['dd_vol']:.2f} | {s['calmar']:+.2f} "
            f"| {s['ann_turnover']:.1f}x | {s['cost_coverage']:.2f}x | {s['mean_w_ic']:+.5f} "
            f"| {r['beta_btc']:+.3f} / {r['beta_eth']:+.3f} | {r['r2']:.4f} | {d['n_optimal']}/{d['n_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )

    lines.extend(["", "## 4. Quarterly Breakdown (`vault_primary_5bps_100k`)", "", "| Quarter | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | DD/Vol | TO | Cov |", "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"])
    for r in [x for x in quarterly_all if x["scenario"] == "vault_primary_5bps_100k"]:
        lines.append(f"| {r['quarter']} | {r['net_sharpe']:+.2f} | {r['gross_sharpe']:+.2f} | {r['net_ann_ret']:+.1%} | {r['price_ann_ret']:+.1%} / {r['funding_ann_ret']:+.1%} | {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} | {r['dd_vol']:.2f} | {r['ann_turnover']:.1f}x | {r['cost_coverage']:.2f}x |")

    lines.extend(["", "## 5. Monthly Breakdown (`vault_primary_5bps_100k`)", "", "| Month | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | TO | Cov |", "|---|---:|---:|---:|---|---:|---:|---:|---:|"])
    for r in [x for x in monthly_all if x["scenario"] == "vault_primary_5bps_100k"]:
        lines.append(f"| {r['month']} | {r['net_sharpe']:+.2f} | {r['gross_sharpe']:+.2f} | {r['net_ann_ret']:+.1%} | {r['price_ann_ret']:+.1%} / {r['funding_ann_ret']:+.1%} | {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} | {r['ann_turnover']:.1f}x | {r['cost_coverage']:.2f}x |")

    lines.extend(["", "## 6. Top-10 Worst Single-Symbol Detractors (`vault_primary_5bps_100k`)", "", "| Rank | Symbol | Total Gross | Long | Short | Price | Funding | TC | Bars |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for idx, d in enumerate(detractors, start=1):
        lines.append(f"| {idx} | `{d['symbol']}` | {d['total']:+.2%} | {d['long']:+.2%} | {d['short']:+.2%} | {d['price']:+.2%} | {d['funding']:+.2%} | {d['tc']:.2%} | {d['bars']} |")

    lines.extend([
        "",
        "## 7. Pre-Registered Verdict Check (`vault_primary_5bps_100k` ONLY)",
        f"- `net_sharpe = {p['net_sharpe']:+.3f}` | `gross_sharpe = {p['gross_sharpe']:+.3f}` | `price_ann_ret = {p['price_ann_ret']:+.1%}` | `dd_vol = {p['dd_vol']:.2f}` | `r2 = {pr['r2']:.4f}` | `solver_fails = {pd_diag['n_failed']}/{pd_diag['n_infeasible']}`.",
        f"- **FINAL VERDICT:** **`{verdict}`** *(ONE-SHOT FINAL — STOP HERE; do not tune or modify code on Vault results.)*",
        f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.",
    ])

    out_md = REPORTS_DIR / "v1_3_vault_oneshot.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "v1_3_vault_summary.json").write_text(
        json.dumps({"verdict": verdict, "hygiene": hygiene, "summaries": {k: bt_out[k][1] for k in bt_out}, "regs": regs, "detractors": detractors, "total_trials": logger.count}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n=== ONE-SHOT VAULT COMPLETE ({time.perf_counter()-t0:.1f}s) | VERDICT: {verdict} ===", flush=True)


if __name__ == "__main__":
    main()
