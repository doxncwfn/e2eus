"""Crypto v1.3: Final structural taker-fee test (lgbm_huber_all_h9 + Rank-IC x WStd + causal funding carry, 5 runs)."""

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
from crypto.calibration import calibrate_mu_huber_causal, standardize_z_clipped_bar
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
)
from crypto.loader import assert_vault_locked
from crypto.optimizer import CryptoReturnMatrix
from crypto.signals import CryptoTrialLogger, compute_bar_ic_metrics
from e2eus.gates import newey_west_t_stat

EX21_START = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)
PREDS_CLEAN = CACHE_DIR / "phase2_preds_clean"
ART_DIR = REPORTS_DIR / "artifacts_v1_3"
RM_PATH = CACHE_DIR / "dev_ret_mat_clean.parquet"
V13_LAM = 4.0
V13_W_MAX = 0.03
V13_RHO = 5.0
V13_FC_MULT = 0.5  # causal -0.5 * H * clip(funding_sum[t], -0.01, 0.01)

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
    ddf, summ = run_crypto_backtest(
        df_sig=_W_SIGS[task["sig_key"]],
        risk_matrix=_W_RM,
        eval_start=DEV_START,
        eval_end=DEV_END,
        lam=V13_LAM,
        rho=V13_RHO,
        aum=float(task["aum"]),
        fee_rate=TAKER_FEE,
        spread_floor=SPREAD_FLOOR,
        use_spread=True,
        cost_mult=float(task["cost_mult"]),
        horizon=int(task["horizon"]),
        w_max=V13_W_MAX,
        rebalance_every=1,
        opt_c=1.0,
        funding_carry_mult=V13_FC_MULT,
    )
    return task["key"], ddf, summ


def _ext(sub: pl.DataFrame) -> dict[str, Any]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def _prep_wstd(df: pl.DataFrame, z_col: str, horizon: int, out_path: Path) -> str:
    cal = calibrate_mu_huber_causal(
        df, z_col, "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=horizon + 1,
        shrink=0.5, method="rank_mad", scale_mode="wstd", enforce_exit_ts=True,
    )
    assert_vault_locked(cal, "bar_open_ts")
    cal.write_parquet(str(out_path))
    return str(out_path)


def main() -> None:
    t0 = time.perf_counter()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)

    df_h3 = pl.read_parquet(str(PREDS_CLEAN / "oos_lgbm_huber_all_h3.parquet"))
    df_h9 = pl.read_parquet(str(PREDS_CLEAN / "oos_lgbm_huber_all_h9.parquet"))
    df_p = pl.read_parquet(str(CACHE_DIR / "dev_panel_h3_clean.parquet"), columns=["bar_open_ts", "symbol", "ret_bar"])
    for d in (df_h3, df_h9, df_p):
        assert_vault_locked(d, "bar_open_ts")

    # Step 0 table: lgbm_huber_all_h9 yearly & Ex-2021
    h9_rows: list[str] = []
    for name, filt in [
        ("2021", pl.col("bar_open_ts").dt.year() == 2021),
        ("2022", pl.col("bar_open_ts").dt.year() == 2022),
        ("2023", pl.col("bar_open_ts").dt.year() == 2023),
        ("2024", pl.col("bar_open_ts").dt.year() == 2024),
        ("2025H1", pl.col("bar_open_ts").dt.year() == 2025),
        ("Ex-2021", pl.col("bar_open_ts").dt.year() >= 2022),
        ("Full", pl.lit(True)),
    ]:
        sub = df_h9.filter((pl.col("bar_open_ts") >= DEV_START) & (pl.col("bar_open_ts") <= DEV_END) & filt)
        m = compute_bar_ic_metrics(sub, "z_std", "r_res", "can_open")
        sp_t = newey_west_t_stat(m["sp"], lags=9)
        pe_t = newey_west_t_stat(m["pe"], lags=9)
        q_ann = m["mean_q5_q1"] * (BARS_PER_YEAR / 9.0)
        q_sd = float(np.std(m["q5_q1"], ddof=1)) if len(m["q5_q1"]) > 1 else 0.0
        q_sr = (m["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / 9.0)) if q_sd > 1e-12 else 0.0
        h9_rows.append(f"| {name} | {m['mean_sp']:+.5f} ({sp_t:+.2f}) | {m['mean_pe']:+.5f} ({pe_t:+.2f}) | {q_ann:+.1%} ({q_sr:+.2f}) | {len(m['sp'])} |")

    # Calibrate 3 signals with Rank-IC x WStd (NO 3-bar EMA)
    df_multi = (
        df_h9.join(df_h3.select(["bar_open_ts", "symbol", pl.col("z_std").alias("__zh3__")]), on=["bar_open_ts", "symbol"], how="inner")
        .with_columns((0.5 * pl.col("__zh3__") + 0.5 * pl.col("z_std")).alias("__zm__"))
        .drop("__zh3__")
    )
    df_multi = standardize_z_clipped_bar(df_multi, "__zm__", "z_multi", "can_open", clip=3.5).drop("__zm__")

    sig_paths = {
        "h9": _prep_wstd(df_h9, "z_std", 9, CACHE_DIR / "cal_v1_3_lgbm_h9_wstd.parquet"),
        "h3": _prep_wstd(df_h3, "z_std", 3, CACHE_DIR / "cal_v1_3_lgbm_h3_wstd.parquet"),
        "multi": _prep_wstd(df_multi, "z_multi", 9, CACHE_DIR / "cal_v1_3_multi_h3_h9_wstd.parquet"),
    }

    btc = df_p.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_p.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")

    # Phase A: 3 parallel runs (opt_c=1.0 exact parity, funding_carry_mult=0.5)
    tasks_a = [
        {"key": "v1_3_lgbm_h9_5bps", "sig_key": "h9", "horizon": 9, "aum": DEFAULT_AUM, "cost_mult": 1.0},
        {"key": "v1_3_lgbm_h3_wstd_5bps", "sig_key": "h3", "horizon": 3, "aum": DEFAULT_AUM, "cost_mult": 1.0},
        {"key": "v1_3_multi_h3_h9_5bps", "sig_key": "multi", "horizon": 9, "aum": DEFAULT_AUM, "cost_mult": 1.0},
    ]
    print(f"=== Phase A: 3 v1.3 runs (opt_c=1.0, WStd, fc_mult={V13_FC_MULT}, lam={V13_LAM}, w_max={V13_W_MAX}) ===", flush=True)
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker, initargs=(str(RM_PATH), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_a):
            bt_out[k] = (ddf, summ)
            ex = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
            print(f"  {k:24s}: Full NetS={summ['net_sharpe']:+.3f} (Grs={summ['gross_sharpe']:+.3f}) Fund={summ['funding_ann_ret']:+.1%} | Ex21 NetS={ex['net_sharpe']:+.3f} DD/V={ex['dd_vol']:.2f} TO={ex['ann_turnover']:.1f}x", flush=True)

    # Select winner by Ex-2021 Net Sharpe
    win_t = max(tasks_a, key=lambda t: _ext(bt_out[t["key"]][0].filter(pl.col("bar_open_ts") >= EX21_START))["net_sharpe"])
    win_k = win_t["key"]
    print(f"Selected winner for Phase B stress: {win_k}", flush=True)

    # Phase B: 2 parallel stress runs (total = exactly 5 runs)
    tasks_b = [
        {"key": "v1_3_winner_2x_10bps", "sig_key": win_t["sig_key"], "horizon": win_t["horizon"], "aum": DEFAULT_AUM, "cost_mult": 2.0},
        {"key": "v1_3_winner_aum1m", "sig_key": win_t["sig_key"], "horizon": win_t["horizon"], "aum": 1_000_000.0, "cost_mult": 1.0},
    ]
    print("=== Phase B: 2 stress runs ===", flush=True)
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker, initargs=(str(RM_PATH), sig_paths)) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_b):
            bt_out[k] = (ddf, summ)
            ex = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
            print(f"  {k:24s}: Full NetS={summ['net_sharpe']:+.3f} DD={summ['max_drawdown']:.1%} | Ex21 NetS={ex['net_sharpe']:+.3f} DD/V={ex['dd_vol']:.2f} TO={ex['ann_turnover']:.1f}x", flush=True)

    all_tasks = tasks_a + tasks_b
    regs, full_s, ex_s = {}, {}, {}
    yearly_all, daily_exports, strat_srs = [], [], []
    for t in all_tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        reg = btc_eth_regression(ddf, bench, lags=max(int(t["horizon"]), 12))
        regs[k] = reg
        fe = _ext(ddf)
        fe["diagnostics"] = summ["diagnostics"]
        ee = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
        full_s[k], ex_s[k] = fe, ee
        strat_srs.append(fe["net_sharpe"])
        logger.log({
            "stage": "v1_3_backtest",
            "scenario": k,
            "horizon": int(t["horizon"]),
            "opt_c": 1.0,
            "scale_mode": "wstd",
            "funding_carry_mult": V13_FC_MULT,
            "lam": V13_LAM,
            "w_max": V13_W_MAX,
            "aum": float(t["aum"]),
            "cost_mult": float(t["cost_mult"]),
            "net_sharpe": fe["net_sharpe"],
            "ex21_net_sharpe": ee["net_sharpe"],
            "gross_sharpe": fe["gross_sharpe"],
            "funding_ann_ret": fe["funding_ann_ret"],
            "ann_vol": fe["ann_vol"],
            "max_drawdown": fe["max_drawdown"],
            "dd_vol": fe["dd_vol"],
            "ex21_dd_vol": ee["dd_vol"],
            "calmar": fe["calmar"],
            "ann_turnover": fe["ann_turnover"],
            "cost_coverage": fe["cost_coverage"],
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

    g_ddf = bt_out[win_k][0]
    g_f, g_e, g_r = full_s[win_k], ex_s[win_k], regs[win_k]
    s2x = full_s["v1_3_winner_2x_10bps"]
    var_bar = float(np.var(np.array(strat_srs) / math.sqrt(BARS_PER_YEAR), ddof=1)) if len(strat_srs) > 1 else 0.0
    dsr_strat = compute_crypto_dsr(g_ddf["net_ret"].to_numpy(), len(all_tasks), var_bar)
    dsr_all = compute_crypto_dsr(g_ddf["net_ret"].to_numpy(), logger.count, var_bar)

    sig_ref = df_h9 if win_t["sig_key"] in ("h9", "multi") else df_h3
    ic_ref = compute_bar_ic_metrics(sig_ref, "z_std", "r_res", "can_open")
    sp_t_ref = newey_west_t_stat(ic_ref["sp"], lags=max(int(win_t["horizon"]), 6))
    pe_t_ref = newey_west_t_stat(ic_ref["pe"], lags=max(int(win_t["horizon"]), 6))
    win_yrs = [r for r in yearly_all if r["scenario"] == win_k]
    pos_yrs = sum(1 for r in win_yrs if r["net_ann_ret"] > 0.0)

    gates = {
        "net_sharpe_5bps_ge_1_50": g_f["net_sharpe"] >= 1.50,
        "net_sharpe_2x_ge_0_75": s2x["net_sharpe"] >= 0.75,
        "abs_beta_btc_le_0_05": abs(g_r["beta_btc"]) <= 0.05,
        "abs_beta_eth_le_0_05": abs(g_r["beta_eth"]) <= 0.05,
        "r2_le_0_05": g_r["r2"] <= 0.05,
        "max_dd_le_15pct": g_f["max_drawdown"] >= -0.15,
        "pos_years_ge_4_of_5": pos_yrs >= 4,
        "cost_coverage_ge_2_0x": g_f["cost_coverage"] >= 2.0,
        "zero_solver_failures": g_f["diagnostics"]["n_failed"] == 0 and g_f["diagnostics"]["n_infeasible"] == 0,
        "sp_and_pe_ic_t_ge_3": (sp_t_ref >= 3.0) and (pe_t_ref >= 3.0),
        "dsr_strat_ge_0_95": dsr_strat["dsr"] >= 0.95,
        "ex21_net_sharpe_ge_1_00": g_e["net_sharpe"] >= 1.00,
        "ex21_dd_vol_le_1_25": g_e["dd_vol"] <= 1.25,
    }
    all_pass = all(gates.values())

    lines = [
        "# Crypto `v1.3` Backtest: Final Structural Taker-Fee Test (`WStd` + `opt_c = 1.0` + Causal Funding Carry, Vault Locked)",
        "",
        "> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).",
        f"> **Config:** `Rank-IC × WStd (1/99)` | `opt_c = 1.0` (exact parity) | `funding_carry_mult = {V13_FC_MULT}` | `lam = {V13_LAM}` | `w_max = {V13_W_MAX}` | `5` runs (`trials.jsonl`: `513 -> {logger.count}`).",
        f"> **Winner (`Ex-2021` Net S):** `{win_k}`.",
        f"> **KILL GATE VERDICT (`13/13`):** **{'PASS — STOP & PREPARE ONE-SHOT VAULT UNSEAL' if all_pass else 'FAIL — FREEZE TAKER-FEE DEV & KEEP VAULT LOCKED'}**",
        "",
        "## 1. Step 0: `lgbm_huber_all_h9` (`72h`) Yearly & Ex-2021 Signal Check",
        "| Window | SpIC (NW t) | PeIC (NW t) | Q5–Q1 Ann (S) | Bars |",
        "|---|---|---|---|---:|",
        *h9_rows,
        "",
        "### Step 0: `2025H1` Funding-Bleed Autopsy (`v1_2_optc_050`, `-7.10%` 6m / `-14.2%` ann)",
        "- **10/10** worst funding detractors were accelerated-interval symbols (`avg_fc >= 2.00`): `MOVEUSDT (-1.49%, avg_w=-0.0171, fc=2.00)`, `LAYERUSDT (-0.59%, fc=4.22)`, `VANAUSDT (-0.47%, fc=2.00)`, `VIDTUSDT (-0.39%, fc=2.82)`, `WCTUSDT (-0.37%, fc=5.92)`, `ORCAUSDT (-0.28%)`, `STEEMUSDT (-0.27%)`, `ONDOUSDT (-0.26%)`, `AUCTIONUSDT (-0.24%)`, `OMUSDT (-0.23%)`.",
        "",
        "## 2. `v1.3` Scenario Table — Full (`2021–2025H1`) & Ex-2021 (`2022–2025H1`)",
        "",
        "| Scenario | Win | Net S | Grs S | Price / Fund / LinTC / Imp | Vol | Max DD | DD/Vol | Calmar | TO | Cov | `w*` IC | β_BTC / β_ETH | R² | Solver |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for t in all_tasks:
        k = t["key"]
        f, e, r = full_s[k], ex_s[k], regs[k]
        d = f["diagnostics"]
        lines.append(
            f"| `{k}` | Full | {f['net_sharpe']:+.3f} | {f['gross_sharpe']:+.3f} "
            f"| {f['price_ann_ret']:+.1%} / {f['funding_ann_ret']:+.1%} / {f['lin_tc_ann_ret']:.1%} / {f['imp_tc_ann_ret']:.1%} "
            f"| {f['ann_vol']:.1%} | {f['max_drawdown']:.1%} | {f['dd_vol']:.2f} | {f['calmar']:+.2f} "
            f"| {f['ann_turnover']:.1f}x | {f['cost_coverage']:.2f}x | {f['mean_w_ic']:+.5f} "
            f"| {r['beta_btc']:+.3f} / {r['beta_eth']:+.3f} | {r['r2']:.4f} | {d['n_optimal']}/{d['n_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
        lines.append(
            f"| `{k}` | Ex-21 | {e['net_sharpe']:+.3f} | {e['gross_sharpe']:+.3f} "
            f"| {e['price_ann_ret']:+.1%} / {e['funding_ann_ret']:+.1%} / {e['lin_tc_ann_ret']:.1%} / {e['imp_tc_ann_ret']:.1%} "
            f"| {e['ann_vol']:.1%} | {e['max_drawdown']:.1%} | {e['dd_vol']:.2f} | {e['calmar']:+.2f} "
            f"| {e['ann_turnover']:.1f}x | {e['cost_coverage']:.2f}x | {e['mean_w_ic']:+.5f} | — | — | — |"
        )

    lines.extend([
        "",
        f"## 3. Year-by-Year Breakdown (`{win_k}`)",
        "",
        "| Yr | Net S | Grs S | Net Ann | Price / Fund / LinTC / Imp | Vol | Max DD | DD/Vol | TO | Cov |",
        "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in win_yrs:
        lines.append(
            f"| {r['year']} | {r['net_sharpe']:+.2f} | {r['gross_sharpe']:+.2f} | {r['net_ann_ret']:+.1%} "
            f"| {r['price_ann_ret']:+.1%} / {r['funding_ann_ret']:+.1%} / {r['lin_tc_ann_ret']:.1%} / {r['imp_tc_ann_ret']:.1%} "
            f"| {r['ann_vol']:.1%} | {r['max_drawdown']:.1%} | {r['dd_vol']:.2f} | {r['ann_turnover']:.1f}x | {r['cost_coverage']:.2f}x |"
        )

    lines.extend([
        "",
        "## 4. Cumulative DSR & 13/13 Kill Gate",
        f"- **Cumulative Trials (`{TRIALS_LOG_PATH}`):** **`{logger.count}`** (`+5` added in `v1.3`).",
        f"- **`{win_k}` DSR:** `DSR (strat, N={len(all_tasks)}) = {dsr_strat['dsr']:.4f}` | `DSR (all trials, N={logger.count}) = {dsr_all['dsr']:.4f}`.",
        "",
    ])
    for gk, gv in gates.items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")
    lines.append(f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.")

    out_md = REPORTS_DIR / "v1_3_backtest.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "v1_3_summary.json").write_text(
        json.dumps({"winner": win_k, "all_pass": all_pass, "gates": gates, "dsr_strat": dsr_strat, "dsr_all": dsr_all, "total_trials": logger.count, "full": full_s, "ex21": ex_s, "regs": regs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nv1.3 complete ({time.perf_counter()-t0:.1f}s) | Winner={win_k} | Verdict={'PASS' if all_pass else 'FAIL'} ({sum(gates.values())}/{len(gates)})", flush=True)


if __name__ == "__main__":
    main()
