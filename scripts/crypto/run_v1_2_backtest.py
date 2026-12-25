"""Crypto v1.2: Surgical L1 dead-zone unlock (opt_c scaling on raw lgbm_huber_all_h3, <= 7 runs, Vault Locked)."""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from crypto.backtest import btc_eth_regression, compute_crypto_dsr, run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal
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

EX21_START = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)
PREDS_CLEAN = CACHE_DIR / "phase2_preds_clean"
ART_DIR = REPORTS_DIR / "artifacts_v1_2"
CAL_PATH = CACHE_DIR / "cal_v1_2_lgbm_h3_raw_rankmad.parquet"
RM_PATH = CACHE_DIR / "dev_ret_mat_clean.parquet"
V12_LAM = 4.0
V12_W_MAX = 0.03
V12_RHO = 5.0

_W_RM: CryptoReturnMatrix | None = None
_W_SIG: pl.DataFrame | None = None


def _init_worker(rm_path: str, cal_path: str) -> None:
    global _W_RM, _W_SIG
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    df_rm = pl.read_parquet(rm_path)
    df_sig = pl.read_parquet(cal_path)
    assert_vault_locked(df_rm, "bar_open_ts")
    assert_vault_locked(df_sig, "bar_open_ts")
    _W_RM = CryptoReturnMatrix(df_rm)
    _W_SIG = df_sig


def _run_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    assert _W_RM is not None and _W_SIG is not None
    ddf, summ = run_crypto_backtest(
        df_sig=_W_SIG,
        risk_matrix=_W_RM,
        eval_start=DEV_START,
        eval_end=DEV_END,
        lam=float(task["lam"]),
        rho=V12_RHO,
        aum=float(task["aum"]),
        fee_rate=TAKER_FEE,
        spread_floor=SPREAD_FLOOR,
        use_spread=True,
        cost_mult=float(task["cost_mult"]),
        horizon=3,
        w_max=V12_W_MAX,
        rebalance_every=1,
        opt_c=float(task["opt_c"]),
    )
    return task["key"], ddf, summ


def _ext(sub: pl.DataFrame) -> dict[str, Any]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def _mad_vs_wstd(df: pl.DataFrame) -> dict[str, float]:
    sub = df.filter((pl.col("bar_open_ts") >= EX21_START) & pl.col("can_open") & pl.col("r_res").is_not_null() & pl.col("r_res").is_finite())
    mads, wstds = [], []
    for _, grp in sub.group_by("bar_open_ts"):
        rv = grp["r_res"].to_numpy().astype(np.float64)
        if len(rv) < 15:
            continue
        med = float(np.median(rv))
        mad = 1.4826 * float(np.median(np.abs(rv - med)))
        lo, hi = np.quantile(rv, [0.01, 0.99])
        wstd = float(np.std(np.clip(rv, lo, hi), ddof=0))
        if wstd > 1e-12:
            mads.append(mad)
            wstds.append(wstd)
    m_arr, w_arr = np.asarray(mads), np.asarray(wstds)
    return {
        "n_bars": int(len(m_arr)),
        "mean_mad": float(np.mean(m_arr)),
        "mean_wstd": float(np.mean(w_arr)),
        "median_ratio": float(np.median(m_arr / w_arr)),
        "mean_ratio": float(np.mean(m_arr / w_arr)),
    }


def main() -> None:
    t0 = time.perf_counter()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)

    df_lgb = pl.read_parquet(str(PREDS_CLEAN / "oos_lgbm_huber_all_h3.parquet"))
    df_h3 = pl.read_parquet(str(CACHE_DIR / "dev_panel_h3_clean.parquet"), columns=["bar_open_ts", "symbol", "ret_bar"])
    assert_vault_locked(df_lgb, "bar_open_ts")
    assert_vault_locked(df_h3, "bar_open_ts")

    # Quick diagnostic: 1.4826 * MAD vs 1%/99% winsorized std on r_res (Ex-2021)
    mad_diag = _mad_vs_wstd(df_lgb)
    print(f"MAD vs WStd (Ex-2021, {mad_diag['n_bars']} bars): mean_mad={mad_diag['mean_mad']:.5f}, mean_wstd={mad_diag['mean_wstd']:.5f}, median_ratio={mad_diag['median_ratio']:.3f}", flush=True)

    # Calibrate raw z_std (NO 3-bar EMA!) with Rank-IC x MAD
    df_cal = calibrate_mu_huber_causal(
        df_lgb, "z_std", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=4,
        shrink=0.5, method="rank_mad", enforce_exit_ts=True,
    )
    assert_vault_locked(df_cal, "bar_open_ts")
    df_cal.write_parquet(str(CAL_PATH))

    # Benchmark returns
    btc = df_h3.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_h3.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    bench = btc.join(eth, on="bar_open_ts", how="inner").sort("bar_open_ts")

    # Phase A: 3-point opt_c sweep
    tasks_a = [
        {"key": "v1_2_optc_010", "opt_c": 0.10, "aum": DEFAULT_AUM, "cost_mult": 1.0, "lam": V12_LAM},
        {"key": "v1_2_optc_025", "opt_c": 0.25, "aum": DEFAULT_AUM, "cost_mult": 1.0, "lam": V12_LAM},
        {"key": "v1_2_optc_050", "opt_c": 0.50, "aum": DEFAULT_AUM, "cost_mult": 1.0, "lam": V12_LAM},
    ]
    print("\n=== Phase A: 3-Point opt_c Sweep (raw z_std, lam=4.0, w_max=0.03, $100k, 5bps) ===", flush=True)
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker, initargs=(str(RM_PATH), str(CAL_PATH))) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_a):
            bt_out[k] = (ddf, summ)
            ex = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
            print(
                f"  {k:22s}: Full NetS={summ['net_sharpe']:+.3f} (Grs={summ['gross_sharpe']:+.3f}) | "
                f"Ex21 NetS={ex['net_sharpe']:+.3f} DD/V={ex['dd_vol']:.2f} TO={ex['ann_turnover']:.1f}x Cov={ex['cost_coverage']:.2f}x",
                flush=True,
            )

    # Pick opt_c*: highest Ex-2021 Net S subject to Ex-2021 DD/Vol <= 1.25 and Cov >= 2.0x
    a_eval = []
    for t in tasks_a:
        k = t["key"]
        ex = _ext(bt_out[k][0].filter(pl.col("bar_open_ts") >= EX21_START))
        a_eval.append((k, t["opt_c"], ex, ex["dd_vol"] <= 1.25 and ex["cost_coverage"] >= 2.0))
    elig = [x for x in a_eval if x[3]]
    win_a = max(elig if elig else a_eval, key=lambda x: x[2]["net_sharpe"])
    win_a_k, opt_c_star = win_a[0], float(win_a[1])
    win_a_vol = float(bt_out[win_a_k][1]["ann_vol"])
    print(f"Selected opt_c* = {opt_c_star} ({win_a_k}, Full vol={win_a_vol:.1%}, elig={bool(elig)})", flush=True)

    # Phase B: 3 or 4 focused stress & vol-sizing checks
    tasks_b = [
        {"key": "v1_2_winner_2x_10bps", "opt_c": opt_c_star, "aum": DEFAULT_AUM, "cost_mult": 2.0, "lam": V12_LAM},
        {"key": "v1_2_winner_aum250k", "opt_c": opt_c_star, "aum": 250_000.0, "cost_mult": 1.0, "lam": V12_LAM},
        {"key": "v1_2_winner_aum1m", "opt_c": opt_c_star, "aum": 1_000_000.0, "cost_mult": 1.0, "lam": V12_LAM},
    ]
    if win_a_vol > 0.14:
        lam_v12 = float(np.clip(round(V12_LAM * (win_a_vol / 0.12), 1), 5.0, 8.0))
        tasks_b.append({"key": "v1_2_winner_vol12", "opt_c": opt_c_star, "aum": DEFAULT_AUM, "cost_mult": 1.0, "lam": lam_v12})

    print(f"\n=== Phase B: Running {len(tasks_b)} focused checks on opt_c*={opt_c_star} ===", flush=True)
    with ProcessPoolExecutor(max_workers=len(tasks_b), initializer=_init_worker, initargs=(str(RM_PATH), str(CAL_PATH))) as pool:
        for k, ddf, summ in pool.map(_run_task, tasks_b):
            bt_out[k] = (ddf, summ)
            ex = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
            print(
                f"  {k:22s}: Full NetS={summ['net_sharpe']:+.3f} Vol={summ['ann_vol']:.1%} DD={summ['max_drawdown']:.1%} | "
                f"Ex21 NetS={ex['net_sharpe']:+.3f} DD/V={ex['dd_vol']:.2f} TO={ex['ann_turnover']:.1f}x",
                flush=True,
            )

    all_tasks = tasks_a + tasks_b
    regs: dict[str, Any] = {}
    full_summs: dict[str, Any] = {}
    ex21_summs: dict[str, Any] = {}
    yearly_all: list[dict[str, Any]] = []
    daily_exports = []
    strat_srs: list[float] = []

    for t in all_tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        reg = btc_eth_regression(ddf, bench, lags=12)
        regs[k] = reg
        f_ext = _ext(ddf)
        f_ext["diagnostics"] = summ["diagnostics"]
        full_summs[k] = f_ext
        e_ext = _ext(ddf.filter(pl.col("bar_open_ts") >= EX21_START))
        ex21_summs[k] = e_ext
        strat_srs.append(f_ext["net_sharpe"])

        logger.log({
            "stage": "v1_2_backtest",
            "scenario": k,
            "opt_c": float(t["opt_c"]),
            "lam": float(t["lam"]),
            "w_max": V12_W_MAX,
            "aum": float(t["aum"]),
            "cost_mult": float(t["cost_mult"]),
            "net_sharpe": f_ext["net_sharpe"],
            "ex21_net_sharpe": e_ext["net_sharpe"],
            "gross_sharpe": f_ext["gross_sharpe"],
            "ex21_gross_sharpe": e_ext["gross_sharpe"],
            "ann_vol": f_ext["ann_vol"],
            "max_drawdown": f_ext["max_drawdown"],
            "dd_vol": f_ext["dd_vol"],
            "ex21_dd_vol": e_ext["dd_vol"],
            "calmar": f_ext["calmar"],
            "ann_turnover": f_ext["ann_turnover"],
            "cost_coverage": f_ext["cost_coverage"],
            "lin_tc_ann_ret": f_ext["lin_tc_ann_ret"],
            "imp_tc_ann_ret": f_ext["imp_tc_ann_ret"],
            "mean_w_ic": f_ext["mean_w_ic"],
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

    # Winning run for 13/13 Kill Gate: prefer v1_2_winner_vol12 if run, else win_a_k
    gate_k = "v1_2_winner_vol12" if "v1_2_winner_vol12" in bt_out else win_a_k
    # Actually compare win_a_k vs vol12 cleanly in report; use win_a_k as primary unless vol12 strictly beats on raw DD while staying >= 1.50
    g_ddf, _ = bt_out[win_a_k]
    g_full, g_ex, g_reg = full_summs[win_a_k], ex21_summs[win_a_k], regs[win_a_k]
    s2x_full = full_summs["v1_2_winner_2x_10bps"]

    var_bar = float(np.var(np.array(strat_srs) / math.sqrt(BARS_PER_YEAR), ddof=1)) if len(strat_srs) > 1 else 0.0
    dsr_strat = compute_crypto_dsr(g_ddf["net_ret"].to_numpy(), len(all_tasks), var_bar)
    dsr_all = compute_crypto_dsr(g_ddf["net_ret"].to_numpy(), logger.count, var_bar)

    # Full-sample signal t-stats for lgbm_huber_all_h3 (verified in v1_1)
    p2_sig = json.loads((CACHE_DIR / "v1_1_summary.json").read_text(encoding="utf-8"))
    ic_full = compute_bar_ic_metrics(df_lgb, "z_std", "r_res", "can_open")
    from e2eus.gates import newey_west_t_stat
    sp_t_full = newey_west_t_stat(ic_full["sp"], lags=6)
    pe_t_full = newey_west_t_stat(ic_full["pe"], lags=6)

    win_yrs = [r for r in yearly_all if r["scenario"] == win_a_k]
    pos_yrs = sum(1 for r in win_yrs if r["net_ann_ret"] > 0.0)

    # 2025H1 monthly breakdown on win_a_k
    m25_rows: list[str] = []
    for mo in range(1, 7):
        sig_m = df_lgb.filter((pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.month() == mo))
        pnl_m = g_ddf.filter((pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.month() == mo))
        icm = compute_bar_ic_metrics(sig_m, "z_std", "r_res", "can_open")
        q_sd = float(np.std(icm["q5_q1"], ddof=1)) if len(icm["q5_q1"]) > 1 else 0.0
        q_sr = (icm["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / 3.0)) if q_sd > 1e-12 else 0.0
        pm = _ext(pnl_m)
        m25_rows.append(
            f"| 2025-{mo:02d} | {icm['mean_sp']:+.5f} | {icm['mean_pe']:+.5f} | {q_sr:+.2f} "
            f"| {pm['net_sharpe']:+.2f} | {pm['net_ann_ret']:+.1%} | {pm['max_drawdown']:.1%} | {pm['ann_turnover']:.1f}x |"
        )

    gates = {
        "net_sharpe_5bps_ge_1_50": g_full["net_sharpe"] >= 1.50,
        "net_sharpe_2x_ge_0_75": s2x_full["net_sharpe"] >= 0.75,
        "abs_beta_btc_le_0_05": abs(g_reg["beta_btc"]) <= 0.05,
        "abs_beta_eth_le_0_05": abs(g_reg["beta_eth"]) <= 0.05,
        "r2_le_0_05": g_reg["r2"] <= 0.05,
        "max_dd_le_15pct": g_full["max_drawdown"] >= -0.15,
        "pos_years_ge_4_of_5": pos_yrs >= 4,
        "cost_coverage_ge_2_0x": g_full["cost_coverage"] >= 2.0,
        "zero_solver_failures": g_full["diagnostics"]["n_failed"] == 0 and g_full["diagnostics"]["n_infeasible"] == 0,
        "sp_and_pe_ic_t_ge_3": (sp_t_full >= 3.0) and (pe_t_full >= 3.0),
        "dsr_strat_ge_0_95": dsr_strat["dsr"] >= 0.95,
        "ex21_net_sharpe_ge_1_00": g_ex["net_sharpe"] >= 1.00,
        "ex21_dd_vol_le_1_25": g_ex["dd_vol"] <= 1.25,
    }
    all_pass = all(gates.values())

    lines = [
        "# Crypto `v1.2` Backtest: Surgical L1 Dead-Zone Unlock (`lgbm_huber_all_h3`, Raw `z_std`, Vault Strictly Locked)",
        "",
        "> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).",
        f"> **Config:** Raw `z_std` (NO `3-bar EMA`) | `Rank-IC × MAD` | `w_max = {V12_W_MAX}` | `rho = {V12_RHO}` | Full un-discounted accounting (`5 bps` taker + spread + `eta=0.5` sqrt impact).",
        f"> **Winner `opt_c*`:** `{opt_c_star}` (`{win_a_k}`) | **Total `v1.2` runs:** `{len(all_tasks)}` (`trials.jsonl`: `506 -> {logger.count}`).",
        f"> **KILL GATE VERDICT (`13/13`):** **{'PASS (STOP — AWAITING EXPLICIT VAULT UNSEAL AUTHORIZATION)' if all_pass else 'FAIL — KEEP VAULT LOCKED & STOP'}**",
        "",
        "## 1. `1.4826 × MAD` vs. Winsorized Std (`1%/99%`) Diagnostic (`Ex-2021`, `r_res_3`)",
        f"- Bars: `{mad_diag['n_bars']}` | Mean `1.4826 × MAD`: **`{mad_diag['mean_mad']:.5f}`** | Mean `WStd (1/99)`: **`{mad_diag['mean_wstd']:.5f}`** | Median ratio `MAD / WStd`: **`{mad_diag['median_ratio']:.3f}`** (mean `{mad_diag['mean_ratio']:.3f}`).",
        "",
        "## 2. `v1.2` Scenario Table — Full (`2021–2025H1`) & Ex-2021 (`2022–2025H1`)",
        "",
        "| Scenario | Win | Net S | Grs S | Price / Fund / LinTC / Imp (ann) | Vol | Max DD | DD/Vol | Calmar | TO | Cov | `w*` IC | β_BTC / β_ETH | R² | Solver |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for t in all_tasks:
        k = t["key"]
        f, e, r = full_summs[k], ex21_summs[k], regs[k]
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
        f"## 3. Year-by-Year Breakdown (`{win_a_k}`)",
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
        f"## 4. `2025H1` Monthly Breakdown (`{win_a_k}`)",
        "",
        "| Month | SpIC | PeIC | Q5–Q1 S | Net S | Net Ann | Max DD | TO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *m25_rows,
        "",
        "## 5. Cumulative DSR & 13/13 Kill Gate",
        f"- **Cumulative Trials (`{TRIALS_LOG_PATH}`):** **`{logger.count}`** (`+{len(all_tasks)}` added in `v1.2`).",
        f"- **`{win_a_k}` DSR:** `DSR (strat, N={len(all_tasks)}) = {dsr_strat['dsr']:.4f}` | `DSR (all trials, N={logger.count}) = {dsr_all['dsr']:.4f}`.",
        f"- **Note:** Full `lgbm_huber_all_h3` IC NW t-stats: `Sp t = {sp_t_full:+.2f}`, `Pe t = {pe_t_full:+.2f}`.",
        "",
    ])
    for gk, gv in gates.items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")

    if "v1_2_winner_vol12" in full_summs:
        v12f, v12e = full_summs["v1_2_winner_vol12"], ex21_summs["v1_2_winner_vol12"]
        lines.append(
            f"\n*(Vol-12 check `v1_2_winner_vol12` at `lam={tasks_b[-1]['lam']}`: Full Net S `{v12f['net_sharpe']:+.3f}`, Vol `{v12f['ann_vol']:.1%}`, Max DD `{v12f['max_drawdown']:.1%}`, Ex-21 Net S `{v12e['net_sharpe']:+.3f}`, Ex-21 DD/Vol `{v12e['dd_vol']:.2f}`.)*"
        )
    lines.append(f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.")

    out_md = REPORTS_DIR / "v1_2_backtest.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CACHE_DIR / "v1_2_summary.json").write_text(
        json.dumps({
            "opt_c_star": opt_c_star,
            "winner": win_a_k,
            "mad_vs_wstd": mad_diag,
            "all_pass": all_pass,
            "gates": gates,
            "dsr_strat": dsr_strat,
            "dsr_all": dsr_all,
            "total_trials": logger.count,
            "full": full_summs,
            "ex21": ex21_summs,
            "regs": regs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nv1.2 complete ({time.perf_counter()-t0:.1f}s) | Winner={win_a_k} (opt_c*={opt_c_star}) | Verdict={'PASS' if all_pass else 'FAIL'} ({sum(gates.values())}/{len(gates)})", flush=True)


if __name__ == "__main__":
    main()
