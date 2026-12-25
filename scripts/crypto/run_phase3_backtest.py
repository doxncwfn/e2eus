"""Phase 3: Clarabel Conic Backtests ($100k VIP0 Taker 5 bps, Maker 2 bps, 2x 10 bps, AUM stress) & Kill Gates."""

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
from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal
from crypto.config import (
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_START,
    MAKER_FEE,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
    TRIALS_LOG_PATH,
)
from crypto.loader import assert_vault_locked
from crypto.optimizer import CryptoReturnMatrix
from crypto.signals import CryptoTrialLogger, compute_bar_ic_metrics
from e2eus.gates import newey_west_t_stat

PHASE2_CACHE_H3 = CACHE_DIR / "dev_panel_h3.parquet"
PHASE2_CACHE_H9 = CACHE_DIR / "dev_panel_h9.parquet"
OOS_PREDS_DIR = CACHE_DIR / "phase2_preds"
ART_DIR = REPORTS_DIR / "artifacts"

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


def _prep_cal_signal(df: pl.DataFrame, z_col: str, horizon: int, ema_span: int, cal_method: str, out_path: Path) -> str:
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

    # Pick winning ML model strictly by Pearson IC (avoids y_rank Spearman-only blindness!)
    p2 = json.loads((CACHE_DIR / "phase2_summary.json").read_text(encoding="utf-8"))
    ml_cands = [r for r in p2 if r["stage"] == "phase2_oos_summary"]
    best_ml = max(ml_cands, key=lambda r: (r["mean_pe"], r["q5_q1_sr"]))
    print(f"Selected Phase 2 ML winner (by Pearson IC): {best_ml['name']} (H={best_ml['horizon']}, Sp={best_ml['mean_sp']:+.5f}, Pe={best_ml['mean_pe']:+.5f})", flush=True)

    df_h3 = pl.read_parquet(str(PHASE2_CACHE_H3))
    df_h9 = pl.read_parquet(str(PHASE2_CACHE_H9))
    assert_vault_locked(df_h3, "bar_open_ts")
    assert_vault_locked(df_h9, "bar_open_ts")

    # Build BTC/ETH benchmark return frame
    btc = df_h3.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_h3.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")

    # Compact return matrix parquet
    rm_path = CACHE_DIR / "dev_ret_mat.parquet"
    df_h3.select(["bar_open_ts", "symbol", "ret_bar"]).write_parquet(str(rm_path))

    # Calibrate signals
    sig_paths: dict[str, str] = {}
    hz_win = int(best_ml["horizon"])
    ml_base_name = best_ml["name"].rsplit("_h", 1)[0]
    df_ml = pl.read_parquet(str(OOS_PREDS_DIR / f"oos_{ml_base_name}_h{hz_win}.parquet"))
    sig_paths["ml_winsor"] = _prep_cal_signal(df_ml, "z_std", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_ml_winsor.parquet")
    sig_paths["ml_rankmad"] = _prep_cal_signal(df_ml, "z_std", hz_win, 3, "rank_mad", CACHE_DIR / "cal_ml_rankmad.parquet")

    df_comp_src = df_h3 if hz_win == 3 else df_h9
    comp_sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "r_res", "exit_ts", "beta_btc_30d", "beta_eth_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est", "block_new_short", "z_composite_ew",
    ]
    sig_paths["comp_ew"] = _prep_cal_signal(df_comp_src.select(comp_sel), "z_composite_ew", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_comp_ew.parquet")

    # Carry-only baseline
    carry_sel = comp_sel[:-1] + ["z_carry_only"]
    sig_paths["carry_only"] = _prep_cal_signal(df_comp_src.select(carry_sel), "z_carry_only", hz_win, 3, "winsor_ols", CACHE_DIR / "cal_carry_only.parquet")

    tasks = [
        {"key": "ml_taker_5bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_24h_taker_5bps", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 3, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_maker_2bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": MAKER_FEE, "use_spread": False, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "ml_2x_10bps_100k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 2.0, "aum": DEFAULT_AUM},
        {"key": "ml_taker_50k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": 50_000.0},
        {"key": "ml_taker_250k", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": 250_000.0},
        {"key": "ml_taker_1m", "sig_key": "ml_winsor", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": 1_000_000.0},
        {"key": "ml_rankmad_ablation", "sig_key": "ml_rankmad", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "comp_ew_taker_5bps", "sig_key": "comp_ew", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
        {"key": "carry_taker_5bps", "sig_key": "carry_only", "horizon": hz_win, "rebalance_every": 1, "fee_rate": TAKER_FEE, "use_spread": True, "cost_mult": 1.0, "aum": DEFAULT_AUM},
    ]

    print(f"\n=== Running {len(tasks)} Parallel Clarabel Backtests (8 workers, Dev 2021-01..2025-06) ===", flush=True)
    tb = time.perf_counter()
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(rm_path), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks):
            bt_out[k] = (ddf, summ)
    print(f"Backtests complete in {time.perf_counter()-tb:.1f}s", flush=True)

    # Regressions, yearly breakdown & DSR
    regs: dict[str, Any] = {}
    yearly_all: list[dict[str, Any]] = []
    strat_srs: list[float] = []
    daily_exports = []

    for t in tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        reg = btc_eth_regression(ddf, bench, lags=max(hz_win, 12))
        regs[k] = reg
        strat_srs.append(summ["net_sharpe"])
        logger.log({
            "stage": "phase3_clarabel_backtest",
            "scenario": k,
            "net_sharpe": summ["net_sharpe"],
            "gross_sharpe": summ["gross_sharpe"],
            "ann_turnover": summ["ann_turnover"],
            "max_drawdown": summ["max_drawdown"],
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
            syr = summarize_crypto_backtest(sub)
            yearly_all.append({"scenario": k, "year": yr, **syr})
        daily_exports.append(ddf.with_columns(pl.lit(k).alias("scenario")))

    pl.concat(daily_exports).sort(["scenario", "bar_open_ts"]).write_parquet(str(ART_DIR / "daily_pnl.parquet"))
    pl.DataFrame(yearly_all).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))

    # DSR on strategy trials
    var_bar = float(np.var(np.array(strat_srs) / math.sqrt(BARS_PER_YEAR), ddof=1)) if len(strat_srs) > 1 else 0.0
    prim_ddf, prim_s = bt_out["ml_taker_5bps_100k"]
    s2x_s = bt_out["ml_2x_10bps_100k"][1]
    prim_reg = regs["ml_taker_5bps_100k"]
    dsr_prim = compute_crypto_dsr(prim_ddf["net_ret"].to_numpy(), len(strat_srs), var_bar)
    dsr_all = compute_crypto_dsr(prim_ddf["net_ret"].to_numpy(), logger.count, var_bar)

    prim_yrs = [r for r in yearly_all if r["scenario"] == "ml_taker_5bps_100k"]
    pos_yrs = sum(1 for r in prim_yrs if r["net_ann_ret"] > 0.0)

    gates = {
        "net_sharpe_5bps_ge_1_50": prim_s["net_sharpe"] >= 1.50,
        "net_sharpe_2x_ge_0_75": s2x_s["net_sharpe"] >= 0.75,
        "abs_beta_btc_le_0_05": abs(prim_reg["beta_btc"]) <= 0.05,
        "abs_beta_eth_le_0_05": abs(prim_reg["beta_eth"]) <= 0.05,
        "r2_le_0_05": prim_reg["r2"] <= 0.05,
        "max_dd_le_15pct": prim_s["max_drawdown"] >= -0.15,
        "pos_years_ge_4_of_5": pos_yrs >= 4,
        "cost_coverage_ge_2_0x": prim_s["cost_coverage"] >= 2.0,
        "zero_solver_failures": prim_s["diagnostics"]["n_failed"] == 0 and prim_s["diagnostics"]["n_infeasible"] == 0,
        "sp_and_pe_ic_t_ge_3": (best_ml["sp_nw_t"] >= 3.0) and (best_ml["pe_nw_t"] >= 3.0),
        "dsr_strat_ge_0_95": dsr_prim["dsr"] >= 0.95,
    }
    all_pass = all(gates.values())

    lines = [
        "# Crypto Phase 3: Clarabel Conic Backtest & Kill Gates (`Dev 2021-01..2025-06`, Vault Locked)",
        "",
        f"> **Phase 2 Winner:** `{best_ml['name']}` (`H = {hz_win}` bars, `SpIC = {best_ml['mean_sp']:+.5f}` `t={best_ml['sp_nw_t']:+.2f}`, `PeIC = {best_ml['mean_pe']:+.5f}` `t={best_ml['pe_nw_t']:+.2f}`).",
        f"> **KILL GATE VERDICT:** **{'PASS — UNSEAL VAULT ONCE' if all_pass else 'FAIL — KEEP VAULT LOCKED & STOP'}**",
        "",
        "## 1. Scenario Summary (`Dev 2021-01..2025-06`)",
        "",
        "| Scenario | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | Ann TO | Cov | β_BTC / β_ETH | R² | Solver |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        r = regs[k]
        d = s["diagnostics"]
        lines.append(
            f"| `{k}` | {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['net_ann_ret']:+.1%} "
            f"| {s['price_ann_ret']:+.1%} / {s['funding_ann_ret']:+.1%} | {s['ann_vol']:.1%} | {s['max_drawdown']:.1%} "
            f"| {s['ann_turnover']:.1f}x | {s['cost_coverage']:.2f}x | {r['beta_btc']:+.3f} / {r['beta_eth']:+.3f} | {r['r2']:.4f} "
            f"| {d['n_optimal']}/{d['n_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )

    lines.extend(["", "## 2. Year-by-Year (`ml_taker_5bps_100k`)", "", "| Yr | Net S | Grs S | Net Ann | Vol | Max DD | Ann TO | Cov |", "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in prim_yrs:
        lines.append(f"| {r['year']} | {r['net_sharpe']:+.2f} | {r['gross_sharpe']:+.2f} | {r['net_ann_ret']:+.1%} | {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} | {r['ann_turnover']:.1f}x | {r['cost_coverage']:.2f}x |")

    lines.extend(["", "## 3. Kill Gates & DSR", ""])
    for gk, gv in gates.items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")
    lines.append(f"- `DSR (strat, N={len(strat_srs)}) = {dsr_prim['dsr']:.4f}` | `DSR (all trials, N={logger.count}) = {dsr_all['dsr']:.4f}`")
    lines.append(f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.")

    (REPORTS_DIR / "phase3_backtest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "phase3_summary.json").write_text(
        json.dumps({"all_pass": all_pass, "gates": gates, "best_ml": best_ml, "dsr_strat": dsr_prim, "dsr_all": dsr_all, "summaries": {k: bt_out[k][1] for k in bt_out}, "regs": regs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nPhase 3 complete ({time.perf_counter()-t0:.1f}s) | Verdict: {'PASS' if all_pass else 'FAIL'}", flush=True)
    print(f"Gates: {gates}", flush=True)


if __name__ == "__main__":
    main()
