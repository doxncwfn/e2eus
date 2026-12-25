"""Crypto v1.1: Ex-2021 Step 0 signal check, 2024 detractor autopsy & 7 lean Clarabel backtests (Vault strictly locked)."""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from crypto.backtest import btc_eth_regression, compute_crypto_dsr, run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal, standardize_z_clipped_bar
from crypto.config import (
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_START,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
    TRIALS_LOG_PATH,
    W_MAX,
)
from crypto.loader import assert_vault_locked
from crypto.optimizer import CryptoReturnMatrix, build_neutrality_matrix, solve_crypto_bar
from crypto.signals import CryptoTrialLogger, compute_bar_ic_metrics
from e2eus.gates import newey_west_t_stat

PREDS_CLEAN = CACHE_DIR / "phase2_preds_clean"
ART_DIR = REPORTS_DIR / "artifacts_v1_1"
V11_LAM = 4.0
V11_RHO = 5.0
V11_W_MAX = 0.03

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
        lam=float(task.get("lam", V11_LAM)),
        rho=float(task.get("rho", V11_RHO)),
        aum=float(task.get("aum", DEFAULT_AUM)),
        fee_rate=float(task.get("fee_rate", TAKER_FEE)),
        spread_floor=float(task.get("spread_floor", SPREAD_FLOOR)),
        use_spread=True,
        cost_mult=float(task.get("cost_mult", 1.0)),
        horizon=int(task.get("horizon", 3)),
        w_max=float(task.get("w_max", V11_W_MAX)),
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


def _signal_yearly_table(df: pl.DataFrame, col: str, hz: int, label: str) -> list[dict[str, Any]]:
    assert_vault_locked(df, "bar_open_ts")
    rows: list[dict[str, Any]] = []
    lags = max(hz, 6)
    for name, filt in [
        ("2021", pl.col("bar_open_ts").dt.year() == 2021),
        ("2022", pl.col("bar_open_ts").dt.year() == 2022),
        ("2023", pl.col("bar_open_ts").dt.year() == 2023),
        ("2024", pl.col("bar_open_ts").dt.year() == 2024),
        ("2025H1", pl.col("bar_open_ts").dt.year() == 2025),
        ("Ex-2021", pl.col("bar_open_ts").dt.year() >= 2022),
        ("Full", pl.lit(True)),
    ]:
        sub = df.filter((pl.col("bar_open_ts") >= DEV_START) & (pl.col("bar_open_ts") <= DEV_END) & filt)
        m = compute_bar_ic_metrics(sub, col, "r_res", "can_open")
        sp_t = newey_west_t_stat(m["sp"], lags=lags)
        pe_t = newey_west_t_stat(m["pe"], lags=lags)
        q_ann = m["mean_q5_q1"] * (BARS_PER_YEAR / float(hz))
        q_sd = float(np.std(m["q5_q1"], ddof=1)) if len(m["q5_q1"]) > 1 else 0.0
        q_sr = (m["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / float(hz))) if q_sd > 1e-12 else 0.0
        rows.append({
            "signal": label,
            "horizon": hz,
            "window": name,
            "sp": m["mean_sp"],
            "sp_t": sp_t,
            "pe": m["mean_pe"],
            "pe_t": pe_t,
            "q_ann": q_ann,
            "q_sr": q_sr,
            "n_bars": int(len(m["sp"])),
        })
    return rows


def _replay_2024_detractors(df_sig: pl.DataFrame, risk_matrix: CryptoReturnMatrix, lam: float = 2.0, w_max: float = W_MAX) -> dict[str, Any]:
    """Replay 2024 on cal_clean_ml_rankmad (lam=2.0, w_max=0.03) to attribute Long vs Short & top-10 detractors."""
    eval_start = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    eval_end = datetime(2024, 12, 31, 16, 0, tzinfo=UTC)
    sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "mu", "beta_btc_30d", "beta_eth_30d", "log_qvol_14d", "vol_14d",
        "quote_volume", "half_spread_est", "block_new_short",
    ]
    sub = df_sig.select(sel).sort(["bar_open_ts", "symbol"])
    all_ts = sub["bar_open_ts"].unique().sort().to_list()
    ts_arr = sub["bar_open_ts"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(len(sub))
    bar_slices = {sub.slice(bounds[i], bounds[i + 1] - bounds[i])["bar_open_ts"][0]: sub.slice(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)}

    w_old: dict[str, float] = {}
    last_attr: dict[str, tuple[float, float, float, float, float, float, bool]] = {}
    sym_pnl: dict[str, list[float]] = {}  # [total_gross, long_gross, short_gross, price_gross, fund_gross, n_bars_held]
    long_tot = 0.0
    short_tot = 0.0
    tc_tot = 0.0

    for idx in range(len(all_ts) - 1):
        sig_ts, exec_ts = all_ts[idx], all_ts[idx + 1]
        if exec_ts < eval_start:
            continue
        if exec_ts > eval_end:
            break
        sig_sl = bar_slices.get(sig_ts)
        exec_sl = bar_slices.get(exec_ts)
        if sig_sl is None or exec_sl is None:
            continue

        co = sig_sl.filter(pl.col("can_open"))
        s_open = [str(s) for s in co["symbol"].to_list()]
        n_open = len(s_open)
        mu_o = np.asarray(co["mu"].fill_null(0.0).to_numpy(), dtype=np.float64)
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

        w_old_vec = np.array([w_old.get(s, 0.0) for s in syms], dtype=np.float64)
        half_sp = np.maximum(hs_v, SPREAD_FLOOR)
        c_lin = TAKER_FEE + half_sp
        vl_safe = np.where(np.isfinite(vl_v) & (vl_v > 0.0), vl_v, 0.02)
        k_imp = np.where(np.isfinite(qv_v) & (qv_v > 0.0), 0.5 * vl_safe * np.sqrt(DEFAULT_AUM / np.maximum(qv_v, 1.0)), 0.0)
        b_mat, f_sh, d_sh = risk_matrix.compute_pca_risk(sig_ts, syms, horizon=9)
        x_z = build_neutrality_matrix(bb_v, be_v, lq_v, vl_v, co_m)
        sol = solve_crypto_bar(
            mu=mu_v, w_old=w_old_vec, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
            c_lin=c_lin, k_imp=k_imp, qvol_8h=qv_v, block_new_short=sq_v, exit_only=ex_m,
            lam=lam, rho=V11_RHO, aum=DEFAULT_AUM, w_max=w_max, horizon=9,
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
        price_bar = 0.0
        fund_bar = 0.0
        tc_bar = 0.0
        w_next: dict[str, float] = {}
        for s in set(w_old) | set(w_target):
            wo, wt = w_old.get(s, 0.0), w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    pv = -abs(wo) * 0.005
                    price_bar += pv
                    if wo > 0:
                        long_tot += pv
                    else:
                        short_tot += pv
                continue
            o_px, c_px, f_sum, is_term = info
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px) and c_px > 0.0):
                continue
            adw = abs(wt - wo)
            if adw > 1e-12:
                ci, ki = cost_map.get(s, (TAKER_FEE + SPREAD_FLOOR, 0.0))
                tc_bar += ci * adw + ki * (adw ** 1.5)
            r_p = ((c_px * 0.995) / o_px - 1.0) if is_term else (c_px / o_px - 1.0)
            pv = wt * r_p
            fv = -wt * f_sum
            tot = pv + fv
            price_bar += pv
            fund_bar += fv
            if abs(wt) > 1e-12:
                rec = sym_pnl.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                rec[0] += tot
                if wt > 0:
                    rec[1] += tot
                    long_tot += tot
                else:
                    rec[2] += tot
                    short_tot += tot
                rec[3] += pv
                rec[4] += fv
                rec[5] += 1.0
                if not is_term:
                    w_next[s] = wt
        tc_tot += tc_bar
        denom = max(1e-12, 1.0 + price_bar + fund_bar - tc_bar)
        w_old = {s: wp * (1.0 + ((mkt[s][1] / mkt[s][0] - 1.0) - mkt[s][2])) / denom for s, wp in w_next.items() if abs(wp) > 1e-12}

    detractors = sorted(sym_pnl.items(), key=lambda kv: kv[1][0])[:10]
    return {
        "w_max": w_max,
        "lam": lam,
        "long_gross": long_tot,
        "short_gross": short_tot,
        "total_gross": long_tot + short_tot,
        "total_tc": tc_tot,
        "total_net": long_tot + short_tot - tc_tot,
        "top10_detractors": [
            {
                "symbol": s,
                "total": v[0],
                "long": v[1],
                "short": v[2],
                "price": v[3],
                "funding": v[4],
                "bars_held": int(v[5]),
            }
            for s, v in detractors
        ],
    }


def _prep_rankmad(df: pl.DataFrame, z_col: str, horizon: int, out_path: Path) -> str:
    sm = smooth_signal_ema_causal(df, z_col, "__ze__", "can_open", span=3, max_gap_bars=3, clip=3.5)
    cal = calibrate_mu_huber_causal(
        sm, "__ze__", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=horizon + 1,
        shrink=0.5, method="rank_mad", enforce_exit_ts=True,
    )
    assert_vault_locked(cal, "bar_open_ts")
    cal.write_parquet(str(out_path))
    return str(out_path)


def main() -> None:
    t0 = time.perf_counter()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)

    df_lgb_h3 = pl.read_parquet(str(PREDS_CLEAN / "oos_lgbm_huber_all_h3.parquet"))
    df_rdg_h9 = pl.read_parquet(str(PREDS_CLEAN / "oos_ridge_all_h9.parquet"))
    df_h3 = pl.read_parquet(str(CACHE_DIR / "dev_panel_h3_clean.parquet"))
    for d in (df_lgb_h3, df_rdg_h9, df_h3):
        assert_vault_locked(d, "bar_open_ts")

    # =========================================================================
    # Step 0: Ex-2021 signal table + 2024 detractor autopsy
    # =========================================================================
    sig_rows: list[dict[str, Any]] = []
    sig_rows.extend(_signal_yearly_table(df_lgb_h3, "z_std", 3, "lgbm_huber_all_h3"))
    sig_rows.extend(_signal_yearly_table(df_h3, "z_orderflow_only", 3, "orderflow_only_h3"))
    sig_rows.extend(_signal_yearly_table(df_rdg_h9, "z_std", 9, "ridge_all_h9"))

    lgb_ex21 = [r for r in sig_rows if r["signal"] == "lgbm_huber_all_h3" and r["window"] == "Ex-2021"][0]
    print(f"Step 0 lgbm_huber_all_h3 Ex-2021: Sp={lgb_ex21['sp']:+.5f}(t={lgb_ex21['sp_t']:+.2f}) Pe={lgb_ex21['pe']:+.5f}(t={lgb_ex21['pe_t']:+.2f}) Q5-Q1={lgb_ex21['q_ann']:+.1%}(S={lgb_ex21['q_sr']:+.2f})", flush=True)
    if lgb_ex21["q_sr"] < 1.0:
        raise RuntimeError(f"EARLY-STOP: lgbm_huber_all_h3 Ex-2021 Q5-Q1 Sharpe {lgb_ex21['q_sr']:.2f} < 1.0")

    rm_path = CACHE_DIR / "dev_ret_mat_clean.parquet"
    rm = CryptoReturnMatrix(pl.read_parquet(str(rm_path)))
    cal_ridge_h9_path = CACHE_DIR / "cal_clean_ml_rankmad.parquet"
    df_cal_ridge_h9 = pl.read_parquet(str(cal_ridge_h9_path))
    assert_vault_locked(df_cal_ridge_h9, "bar_open_ts")

    print("Running 2024 detractor autopsy on ml_rankmad_ablation (lam=2.0, w_max=0.03)...", flush=True)
    autopsy_2024 = _replay_2024_detractors(df_cal_ridge_h9, rm, lam=2.0, w_max=W_MAX)
    print(f"  2024 Long={autopsy_2024['long_gross']:+.2%} Short={autopsy_2024['short_gross']:+.2%} TC={autopsy_2024['total_tc']:.2%} Net={autopsy_2024['total_net']:+.2%}", flush=True)
    for d in autopsy_2024["top10_detractors"][:5]:
        print(f"    {d['symbol']:12s}: tot={d['total']:+.2%} (L={d['long']:+.2%}, S={d['short']:+.2%}, p={d['price']:+.2%}, f={d['funding']:+.2%}, bars={d['bars_held']})", flush=True)

    # =========================================================================
    # Step 1: Prepare calibrated Rank-IC x MAD signals (zero retraining)
    # =========================================================================
    sig_paths: dict[str, str] = {}
    sig_paths["lgbm_h3_rankmad"] = _prep_rankmad(df_lgb_h3, "z_std", 3, CACHE_DIR / "cal_v1_1_lgbm_h3_rankmad.parquet")
    sig_paths["ridge_h9_rankmad"] = str(cal_ridge_h9_path)

    df_blend_raw = (
        df_lgb_h3.join(
            df_rdg_h9.select(["bar_open_ts", "symbol", pl.col("z_std").alias("__z_rdg__")]),
            on=["bar_open_ts", "symbol"],
            how="inner",
        )
        .with_columns((0.5 * pl.col("z_std") + 0.5 * pl.col("__z_rdg__")).alias("__z_blend_raw__"))
        .drop("__z_rdg__")
    )
    df_blend_std = standardize_z_clipped_bar(df_blend_raw, "__z_blend_raw__", "z_blend", "can_open", clip=3.5).drop("__z_blend_raw__")
    sig_paths["blend_lgbm_ridge"] = _prep_rankmad(df_blend_std, "z_blend", 3, CACHE_DIR / "cal_v1_1_blend_rankmad.parquet")

    # Benchmark returns
    btc = df_h3.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_h3.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")

    # Phase A: 4 parallel runs
    tasks_a = [
        {"key": "lgbm_h3_8h_5bps", "sig_key": "lgbm_h3_rankmad", "horizon": 3, "rebalance_every": 1, "aum": DEFAULT_AUM, "cost_mult": 1.0},
        {"key": "lgbm_h3_24h_5bps", "sig_key": "lgbm_h3_rankmad", "horizon": 3, "rebalance_every": 3, "aum": DEFAULT_AUM, "cost_mult": 1.0},
        {"key": "ridge_h9_tight_5bps", "sig_key": "ridge_h9_rankmad", "horizon": 9, "rebalance_every": 1, "aum": DEFAULT_AUM, "cost_mult": 1.0},
        {"key": "blend_lgbm_ridge_5bps", "sig_key": "blend_lgbm_ridge", "horizon": 3, "rebalance_every": 1, "aum": DEFAULT_AUM, "cost_mult": 1.0},
    ]
    print(f"\n=== Phase A: Running {len(tasks_a)} Clarabel backtests (lam={V11_LAM}, w_max={V11_W_MAX}) ===", flush=True)
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(str(rm_path), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_a):
            bt_out[k] = (ddf, summ)
            print(f"  {k:24s}: Full Net S={summ['net_sharpe']:+.3f} Vol={summ['ann_vol']:.1%} DD={summ['max_drawdown']:.1%} TO={summ['ann_turnover']:.1f}x", flush=True)

    # Pick better cadence between 8h and 24h by Full Net Sharpe
    s_8h = bt_out["lgbm_h3_8h_5bps"][1]["net_sharpe"]
    s_24h = bt_out["lgbm_h3_24h_5bps"][1]["net_sharpe"]
    best_cad = 1 if s_8h >= s_24h else 3
    best_cad_lbl = "8h" if best_cad == 1 else "24h"
    print(f"  Selected lgbm_h3 cadence for stress tests: {best_cad_lbl} (8h={s_8h:+.3f} vs 24h={s_24h:+.3f})", flush=True)

    # Phase B: 3 parallel stress runs (total = exactly 7 runs)
    tasks_b = [
        {"key": "lgbm_h3_2x_10bps", "sig_key": "lgbm_h3_rankmad", "horizon": 3, "rebalance_every": best_cad, "aum": DEFAULT_AUM, "cost_mult": 2.0},
        {"key": "lgbm_h3_aum1m", "sig_key": "lgbm_h3_rankmad", "horizon": 3, "rebalance_every": best_cad, "aum": 1_000_000.0, "cost_mult": 1.0},
        {"key": "blend_lgbm_ridge_2x_10bps", "sig_key": "blend_lgbm_ridge", "horizon": 3, "rebalance_every": 1, "aum": DEFAULT_AUM, "cost_mult": 2.0},
    ]
    print(f"\n=== Phase B: Running {len(tasks_b)} stress backtests ===", flush=True)
    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker, initargs=(str(rm_path), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_b):
            bt_out[k] = (ddf, summ)
            print(f"  {k:24s}: Full Net S={summ['net_sharpe']:+.3f} Vol={summ['ann_vol']:.1%} DD={summ['max_drawdown']:.1%} TO={summ['ann_turnover']:.1f}x", flush=True)

    all_tasks = tasks_a + tasks_b
    regs: dict[str, Any] = {}
    ex21_summs: dict[str, Any] = {}
    yearly_all: list[dict[str, Any]] = []
    daily_exports = []
    strat_srs: list[float] = []

    for t in all_tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        hz = int(t["horizon"])
        reg = btc_eth_regression(ddf, bench, lags=max(hz, 12))
        regs[k] = reg
        full_ext = _ext(ddf)
        summ["dd_vol"] = full_ext["dd_vol"]
        summ["calmar"] = full_ext["calmar"]
        ex_ext = _ext(ddf.filter(pl.col("bar_open_ts").dt.year() >= 2022))
        ex21_summs[k] = ex_ext
        strat_srs.append(summ["net_sharpe"])

        logger.log({
            "stage": "v1_1_backtest",
            "scenario": k,
            "lam": V11_LAM,
            "w_max": V11_W_MAX,
            "horizon": hz,
            "rebalance_every": int(t["rebalance_every"]),
            "aum": float(t["aum"]),
            "cost_mult": float(t["cost_mult"]),
            "net_sharpe": summ["net_sharpe"],
            "ex21_net_sharpe": ex_ext["net_sharpe"],
            "gross_sharpe": summ["gross_sharpe"],
            "ann_vol": summ["ann_vol"],
            "max_drawdown": summ["max_drawdown"],
            "dd_vol": summ["dd_vol"],
            "ex21_dd_vol": ex_ext["dd_vol"],
            "calmar": summ["calmar"],
            "ann_turnover": summ["ann_turnover"],
            "cost_coverage": summ["cost_coverage"],
            "beta_btc": reg["beta_btc"],
            "beta_eth": reg["beta_eth"],
            "r2": reg["r2"],
            "n_failed": summ["diagnostics"]["n_failed"],
            "n_infeasible": summ["diagnostics"]["n_infeasible"],
        })
        for yr in (2021, 2022, 2023, 2024, 2025):
            sub = ddf.filter(pl.col("bar_open_ts").dt.year() == yr)
            if len(sub) > 0:
                yearly_all.append({"scenario": k, "year": yr, **_ext(sub)})
        daily_exports.append(ddf.with_columns(pl.lit(k).alias("scenario")))

    pl.concat(daily_exports).sort(["scenario", "bar_open_ts"]).write_parquet(str(ART_DIR / "daily_pnl.parquet"))
    pl.DataFrame(yearly_all).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))

    # Pick winning $100k 5bps candidate by Full Net Sharpe
    primary_cands = ["lgbm_h3_8h_5bps", "lgbm_h3_24h_5bps", "ridge_h9_tight_5bps", "blend_lgbm_ridge_5bps"]
    winner_k = max(primary_cands, key=lambda k: bt_out[k][1]["net_sharpe"])
    win_ddf, win_s = bt_out[winner_k]
    win_ex = ex21_summs[winner_k]
    win_reg = regs[winner_k]

    # Paired 2x stress for winner
    if winner_k.startswith("blend"):
        w_2x_k = "blend_lgbm_ridge_2x_10bps"
    elif winner_k.startswith("lgbm"):
        w_2x_k = "lgbm_h3_2x_10bps"
    else:
        w_2x_k = "lgbm_h3_2x_10bps"  # fallback note
    w_2x_s = bt_out[w_2x_k][1]

    var_bar = float(np.var(np.array(strat_srs) / math.sqrt(BARS_PER_YEAR), ddof=1)) if len(strat_srs) > 1 else 0.0
    dsr_strat = compute_crypto_dsr(win_ddf["net_ret"].to_numpy(), len(all_tasks), var_bar)
    dsr_all = compute_crypto_dsr(win_ddf["net_ret"].to_numpy(), logger.count, var_bar)

    win_yrs = [r for r in yearly_all if r["scenario"] == winner_k]
    pos_yrs = sum(1 for r in win_yrs if r["net_ann_ret"] > 0.0)
    win_sig_row = lgb_ex21 if "lgbm" in winner_k else [r for r in sig_rows if r["signal"] == "ridge_all_h9" and r["window"] == "Full"][0]
    win_full_sig = [r for r in sig_rows if r["signal"] == ("lgbm_huber_all_h3" if "lgbm" in winner_k else "ridge_all_h9") and r["window"] == "Full"][0]

    gates = {
        "net_sharpe_5bps_ge_1_50": win_s["net_sharpe"] >= 1.50,
        "net_sharpe_2x_ge_0_75": w_2x_s["net_sharpe"] >= 0.75,
        "abs_beta_btc_le_0_05": abs(win_reg["beta_btc"]) <= 0.05,
        "abs_beta_eth_le_0_05": abs(win_reg["beta_eth"]) <= 0.05,
        "r2_le_0_05": win_reg["r2"] <= 0.05,
        "max_dd_le_15pct": win_s["max_drawdown"] >= -0.15,
        "pos_years_ge_4_of_5": pos_yrs >= 4,
        "cost_coverage_ge_2_0x": win_s["cost_coverage"] >= 2.0,
        "zero_solver_failures": win_s["diagnostics"]["n_failed"] == 0 and win_s["diagnostics"]["n_infeasible"] == 0,
        "sp_and_pe_ic_t_ge_3": (win_full_sig["sp_t"] >= 3.0) and (win_full_sig["pe_t"] >= 3.0),
        "dsr_strat_ge_0_95": dsr_strat["dsr"] >= 0.95,
        "ex21_net_sharpe_ge_1_00": win_ex["net_sharpe"] >= 1.00,
        "ex21_dd_vol_le_1_25": win_ex["dd_vol"] <= 1.25,
    }
    all_pass = all(gates.values())

    # Build report
    lines = [
        "# Crypto `v1.1` Backtest & Strict Kill Gate (`Dev 2021-01..2025-06`, Vault Strictly Locked)",
        "",
        "> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).",
        f"> **Config:** `Rank-IC × MAD` permanent default | `lam = {V11_LAM}` | `w_max = {V11_W_MAX}` (`3%`) | `rho = {V11_RHO}` | VIP0 taker `5 bps` + half-spread (`>= 1 bps`) + sqrt impact (`eta = 0.5`).",
        f"> **Winner (`$100k` `5 bps`):** `{winner_k}` | **2x Stress Pair:** `{w_2x_k}` | **Best `lgbm_h3` cadence:** `{best_cad_lbl}`.",
        f"> **KILL GATE VERDICT (`13/13`):** **{'PASS — ELIGIBLE FOR ONE-SHOT VAULT CHECK' if all_pass else 'FAIL — KEEP VAULT LOCKED & STOP'}**",
        "",
        "## 1. Step 0 Signal Quality (`Ex-2021` Early-Stop Check: PASS)",
        "",
        "| Signal | H | Window | Spearman IC (NW t) | Pearson IC (NW t) | Q5–Q1 Ann | Q5–Q1 S | Bars |",
        "|---|---:|---|---|---|---:|---:|---:|",
    ]
    for r in sig_rows:
        lines.append(
            f"| `{r['signal']}` | {r['horizon']} | {r['window']} | {r['sp']:+.5f} ({r['sp_t']:+.2f}) | {r['pe']:+.5f} ({r['pe_t']:+.2f}) | {r['q_ann']:+.1%} | {r['q_sr']:+.2f} | {r['n_bars']} |"
        )

    lines.extend([
        "",
        f"## 2. `2024` Tail-Risk Autopsy (`ml_rankmad_ablation`, `lam=2.0`, `w_max={autopsy_2024['w_max']}`)",
        f"- **2024 Split:** Long Gross **`{autopsy_2024['long_gross']:+.2%}`** | Short Gross **`{autopsy_2024['short_gross']:+.2%}`** | Total Gross `{autopsy_2024['total_gross']:+.2%}` | TC `{autopsy_2024['total_tc']:.2%}` | Net `{autopsy_2024['total_net']:+.2%}`.",
        "",
        "| Rank | Symbol | Total Gross | Long Leg | Short Leg | Price | Funding | Bars Held |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, d in enumerate(autopsy_2024["top10_detractors"], start=1):
        lines.append(
            f"| {idx} | `{d['symbol']}` | {d['total']:+.2%} | {d['long']:+.2%} | {d['short']:+.2%} | {d['price']:+.2%} | {d['funding']:+.2%} | {d['bars_held']} |"
        )

    lines.extend([
        "",
        "## 3. `v1.1` Scenario Table — Full (`2021–2025H1`) & Ex-2021 (`2022–2025H1`)",
        "",
        "| Scenario | Window | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | DD/Vol | Calmar | Ann TO | Cov | β_BTC / β_ETH | R² | Solver |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for t in all_tasks:
        k = t["key"]
        s = bt_out[k][1]
        ex = ex21_summs[k]
        r = regs[k]
        d = s["diagnostics"]
        lines.append(
            f"| `{k}` | Full | {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['net_ann_ret']:+.1%} "
            f"| {s['price_ann_ret']:+.1%} / {s['funding_ann_ret']:+.1%} | {s['ann_vol']:.1%} | {s['max_drawdown']:.1%} "
            f"| {s['dd_vol']:.2f} | {s['calmar']:+.2f} | {s['ann_turnover']:.1f}x | {s['cost_coverage']:.2f}x "
            f"| {r['beta_btc']:+.3f} / {r['beta_eth']:+.3f} | {r['r2']:.4f} | {d['n_optimal']}/{d['n_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
        lines.append(
            f"| `{k}` | Ex-2021 | {ex['net_sharpe']:+.3f} | {ex['gross_sharpe']:+.3f} | {ex['net_ann_ret']:+.1%} "
            f"| {ex['price_ann_ret']:+.1%} / {ex['funding_ann_ret']:+.1%} | {ex['ann_vol']:.1%} | {ex['max_drawdown']:.1%} "
            f"| {ex['dd_vol']:.2f} | {ex['calmar']:+.2f} | {ex['ann_turnover']:.1f}x | {ex['cost_coverage']:.2f}x | — | — | — |"
        )

    lines.extend([
        "",
        f"## 4. Year-by-Year Breakdown (`{winner_k}`)",
        "",
        "| Yr | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | DD/Vol | Ann TO | Cov |",
        "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in win_yrs:
        lines.append(
            f"| {r['year']} | {r['net_sharpe']:+.2f} | {r['gross_sharpe']:+.2f} | {r['net_ann_ret']:+.1%} "
            f"| {r['price_ann_ret']:+.1%} / {r['funding_ann_ret']:+.1%} | {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} "
            f"| {r['dd_vol']:.2f} | {r['ann_turnover']:.1f}x | {r['cost_coverage']:.2f}x |"
        )

    lines.extend([
        "",
        "## 5. Kill Gates & Cumulative DSR",
        f"- **Cumulative Trials (`{TRIALS_LOG_PATH}`):** **`{logger.count}`** (`+7` added in `v1.1`).",
        f"- **`{winner_k}` DSR:** `DSR (strat, N={len(all_tasks)}) = {dsr_strat['dsr']:.4f}` | `DSR (all trials, N={logger.count}) = {dsr_all['dsr']:.4f}`.",
        "",
    ])
    for gk, gv in gates.items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")
    lines.append(f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.")

    out_md = REPORTS_DIR / "v1_1_backtest.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "v1_1_summary.json").write_text(
        json.dumps({
            "winner": winner_k,
            "best_cadence": best_cad_lbl,
            "all_pass": all_pass,
            "gates": gates,
            "autopsy_2024": autopsy_2024,
            "dsr_strat": dsr_strat,
            "dsr_all": dsr_all,
            "total_trials": logger.count,
            "summaries": {k: bt_out[k][1] for k in bt_out},
            "ex21": ex21_summs,
            "regs": regs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nv1.1 complete ({time.perf_counter()-t0:.1f}s) | Winner={winner_k} | Verdict={'PASS' if all_pass else 'FAIL'}", flush=True)
    print(f"Gates ({sum(gates.values())}/{len(gates)}): {gates}", flush=True)


if __name__ == "__main__":
    main()
