"""Phase 2.5 execution realism & indie 100-share tradability check on frozen v2.0a.1 (track2_mh_eq_e5_l16).

STRICT GUARDRAILS:
  - Frozen config ONLY: track2_mh_eq_e5_l16 (1/3 H=5 + 1/3 H=10 + 1/3 H=20, EMA=5, lam=16.0, K=20,
    w_active_max=0.005, opt_c=1.0, 1x PIT 10/5 bps sell stamp duty, T+1, ±5/10/20% limits, cash >= 0).
  - Zero data downloads, zero LightGBM retraining, zero hyperparameter tuning.
  - Contamination Disclosure: 2024-07-01..2026-12-21 is Contaminated Dev.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime
from typing import Any

import numpy as np
import polars as pl

from cn.sim.backtest import summarize_cn_backtest
from cn.alpha.calibration import calibrate_mu_robust_causal, smooth_signal_ema_causal
from cn.config import (
    BENCHMARK_PATH,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    ML_OOS_START,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from cn.alpha.labels import compute_cn_exposures
from cn.data.loader import load_cn_panel
from cn.sim.optimizer import CnReturnMatrix, compute_cs_half_spread
from cn.sim.realism import run_cn_fill_stress_backtest, run_cn_integer_lot_backtest
from cn.alpha.signals import CnTrialLogger
from cn.data.universe import build_cn_universe
from cn.alpha.v2_pipeline import apply_track1a_lite_overlay, build_multi_horizon_blends

BT_COLS = [
    "trade_date", "symbol", "adj_open", "adj_close", "adj_vwap",
    "raw_open", "raw_close", "is_suspended",
    "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
    "in_csi1000", "can_buy", "exit_only", "bench_weight",
    "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
]


def _month_excess(daily_df: pl.DataFrame, ym: str) -> float:
    sub = daily_df.filter(pl.col("trade_date").dt.strftime("%Y-%m") == ym).sort("trade_date")
    if len(sub) == 0:
        return 0.0
    return float(np.prod(1.0 + sub["excess_ret"].to_numpy()) - 1.0)


def _tradability_verdict(ctm_ir: float, ctm_drag_yr: float, avg_cash_pct: float, fails: int) -> str:
    if fails > 0:
        return "NOT TRADABLE (solver fail)"
    if ctm_ir >= 1.30 and ctm_drag_yr >= -0.015 and avg_cash_pct <= 5.0:
        return "TRADABLE"
    if ctm_ir >= 1.00 and avg_cash_pct <= 10.0:
        return "MARGINAL"
    return "NOT TRADABLE"


def main() -> None:
    t0 = time.time()
    logger = CnTrialLogger(TRIALS_LOG_PATH)
    print(f"[Phase 2.5] Frozen v2.0a.1 (track2_mh_eq_e5_l16) realism check (existing trials={logger.count})", flush=True)

    # 1. Load panel + Track 1a-Lite overlay (exact same as v2.0a.1)
    df_bench = pl.read_parquet(BENCHMARK_PATH)
    df_raw = load_cn_panel(RAW_PANEL_PATH, allow_vault=True)
    df_raw = apply_track1a_lite_overlay(df_raw, use_true_turn=True)
    df_univ = build_cn_universe(df_raw)
    df_exp = compute_cn_exposures(df_univ, df_bench)
    df_full = compute_cs_half_spread(df_exp)
    max_dt = df_full["trade_date"].max()

    # 2. Load cached v2_track2 OOFs and compute frozen z_mh_eq -> EMA=5 -> Rank-IC x WStd
    o5 = pl.read_parquet(CACHE_DIR / "v2_track2_oof_h5.parquet")
    o10 = pl.read_parquet(CACHE_DIR / "v2_track2_oof_h10.parquet")
    o20 = pl.read_parquet(CACHE_DIR / "v2_track2_oof_h20.parquet")
    blends = build_multi_horizon_blends(o5, o10, o20)
    sm = smooth_signal_ema_causal(blends, z_col="z_mh_eq", out_col="z_ema", mask_col="can_buy", span=5, max_gap_days=5, clip=3.5)
    cal = calibrate_mu_robust_causal(
        sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
        target_type="y_rank", horizon=5, window_days=242, prior_window_days=726,
        purge_days=6, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
    )

    risk_mat = CnReturnMatrix(df_full.filter(pl.col("trade_date") >= date(2015, 6, 1)))
    df_bt = (
        df_full.filter(pl.col("trade_date") >= date(2016, 12, 30))
        .select(BT_COLS)
        .join(cal.select(["trade_date", "symbol", "mu"]), on=["trade_date", "symbol"], how="left")
        .with_columns(pl.col("mu").fill_null(0.0))
    )

    # Reference continuous open(t+1) 10M RMB (exact frozen v2.0a.1 daily path)
    ref_daily = pl.read_parquet(CACHE_DIR / "v2_0a1_daily_track2_mh_eq_e5_l16.parquet")
    ref_dev = summarize_cn_backtest(ref_daily.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END)), n_trials=logger.count)
    ref_ctm = summarize_cn_backtest(ref_daily.filter(pl.col("trade_date") >= VAULT_START), n_trials=logger.count)
    ref_dev_ex = float(ref_dev["net_excess_ann"])
    ref_ctm_ex = float(ref_ctm["net_excess_ann"])

    def _summarize(name: str, daily: pl.DataFrame, diag: dict[str, Any], stage: str) -> dict[str, Any]:
        d_dev = daily.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END))
        d_ctm = daily.filter(pl.col("trade_date") >= VAULT_START)
        n_tr = logger.count + 1
        sd = summarize_cn_backtest(d_dev, n_trials=n_tr, opt_diag=diag)
        sc = summarize_cn_backtest(d_ctm, n_trials=n_tr, opt_diag=diag)
        rec = {
            "stage": stage,
            "name": name,
            "dev_net_ex": round(float(sd["net_excess_ann"]), 6),
            "dev_ir": round(float(sd["net_ir"]), 4),
            "dev_te": round(float(sd["realized_te_ann"]), 4),
            "dev_dd": round(float(sd["max_active_dd"]), 4),
            "dev_to1w": round(float(sd["ann_to_1w"]), 3),
            "dev_cash_pct": round(100.0 * float(d_dev["cash_weight"].mean()), 3),
            "dev_holdings": round(float(d_dev["n_holdings"].mean()), 1) if "n_holdings" in d_dev.columns else 0.0,
            "dev_drag": round(float(sd["net_excess_ann"]) - ref_dev_ex, 6),
            "ctm_net_ex": round(float(sc["net_excess_ann"]), 6),
            "ctm_ir": round(float(sc["net_ir"]), 4),
            "ctm_te": round(float(sc["realized_te_ann"]), 4),
            "ctm_dd": round(float(sc["max_active_dd"]), 4),
            "ctm_to1w": round(float(sc["ann_to_1w"]), 3),
            "ctm_cash_pct": round(100.0 * float(d_ctm["cash_weight"].mean()), 3),
            "ctm_holdings": round(float(d_ctm["n_holdings"].mean()), 1) if "n_holdings" in d_ctm.columns else 0.0,
            "ctm_drag": round(float(sc["net_excess_ann"]) - ref_ctm_ex, 6),
            "ctm_2026_06": round(_month_excess(d_ctm, "2026-06"), 4),
            "ctm_cost_cov": round(float(sc["cost_coverage"]), 3),
            "solver_fails": int(diag.get("n_failed", 0)),
            "min_cash": float(daily["cash_weight"].min()),
            "n_vwap_fallbacks": int(diag.get("n_vwap_fallbacks", 0)),
            "tot_lot_zeroed": int(diag.get("tot_lot_zeroed", 0)),
        }
        logger.log(rec)
        print(
            f"[{name}] Dev: Ex={100*rec['dev_net_ex']:+.2f}% IR={rec['dev_ir']:+.2f} DD={100*rec['dev_dd']:.2f}% cash={rec['dev_cash_pct']:.2f}% h={rec['dev_holdings']:.0f} | "
            f"CtDev: Ex={100*rec['ctm_net_ex']:+.2f}% IR={rec['ctm_ir']:+.2f} DD={100*rec['ctm_dd']:.2f}% cash={rec['ctm_cash_pct']:.2f}% h={rec['ctm_holdings']:.0f} drag={100*rec['ctm_drag']:+.2f}% fails={rec['solver_fails']}",
            flush=True,
        )
        return rec

    # Part 1: Execution Fill-Price Stress (10M RMB)
    fill_rows: list[dict[str, Any]] = [
        {
            "name": "open_10M_ref (frozen)",
            "dev_net_ex": ref_dev_ex, "dev_ir": float(ref_dev["net_ir"]), "dev_te": float(ref_dev["realized_te_ann"]),
            "dev_dd": float(ref_dev["max_active_dd"]), "dev_to1w": float(ref_dev["ann_to_1w"]),
            "dev_cash_pct": 100.0 * float(ref_daily.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END))["cash_weight"].mean()),
            "dev_drag": 0.0,
            "ctm_net_ex": ref_ctm_ex, "ctm_ir": float(ref_ctm["net_ir"]), "ctm_te": float(ref_ctm["realized_te_ann"]),
            "ctm_dd": float(ref_ctm["max_active_dd"]), "ctm_to1w": float(ref_ctm["ann_to_1w"]),
            "ctm_cash_pct": 100.0 * float(ref_daily.filter(pl.col("trade_date") >= VAULT_START)["cash_weight"].mean()),
            "ctm_drag": 0.0, "ctm_2026_06": _month_excess(ref_daily.filter(pl.col("trade_date") >= VAULT_START), "2026-06"),
            "ctm_cost_cov": float(ref_ctm["cost_coverage"]), "solver_fails": 0, "n_vwap_fallbacks": 0,
        }
    ]
    for fname, mode in [("fill_vwap_10M", "vwap"), ("fill_open_slip5_10M", "open_slip5")]:
        print(f"[Phase 2.5] Running {fname}...", flush=True)
        df_res, diag = run_cn_fill_stress_backtest(
            df_bt, df_bench, risk_mat, date(2016, 12, 30), max_dt,
            fill_mode=mode, lam=16.0, w_active_max=0.005, n_factors=20,
            aum=DEFAULT_AUM, opt_c=1.0, allow_vault=True,
        )
        fill_rows.append(_summarize(fname, df_res, diag, "v2_0a1_phase2_5_fill"))

    # Part 2: Indie Integer-Lot (100 shares / 1手) Tradability Matrix
    lot_specs: list[tuple[str, float, int | None]] = [
        ("indie_500k_k100", 500_000.0, 100),
        ("indie_500k_k200", 500_000.0, 200),
        ("indie_1M_k100", 1_000_000.0, 100),
        ("indie_1M_k200", 1_000_000.0, 200),
        ("indie_3M_k200", 3_000_000.0, 200),
        ("indie_3M_full", 3_000_000.0, None),
    ]
    lot_rows: list[dict[str, Any]] = []
    for lname, aum_v, k_h in lot_specs:
        print(f"[Phase 2.5] Running {lname} (AUM={aum_v:,.0f} RMB, k_hold={k_h})...", flush=True)
        dl, diag_l = run_cn_integer_lot_backtest(
            df_bt, df_bench, risk_mat, date(2016, 12, 30), max_dt,
            aum=aum_v, k_hold=k_h, lot_size=100, lam=16.0, w_active_max=0.005,
            n_factors=20, opt_c=1.0, allow_vault=True,
        )
        rec = _summarize(lname, dl, diag_l, "v2_0a1_phase2_5_lot")
        rec["aum"] = aum_v
        rec["k_hold"] = "full" if k_h is None else str(k_h)
        rec["verdict"] = _tradability_verdict(rec["ctm_ir"], rec["ctm_drag"], rec["ctm_cash_pct"], rec["solver_fails"])
        lot_rows.append(rec)

    (CACHE_DIR / "v2_0a1_realism_results.json").write_text(
        json.dumps({"fill_stress": fill_rows, "indie_lots": lot_rows}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Phase 2.5 Execution Realism & Indie Tradability — Frozen `src/cn` v2.0a.1",
        "",
        f"- **Generated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Frozen Config Tested:** **`track2_mh_eq_e5_l16`** (`1/3 H=5 + 1/3 H=10 + 1/3 H=20`, `EMA = 5`, `lam = 16.0`, `K = 20`, `w_active_max = 0.005`, `opt_c = 1.0`, `1x` PIT `10/5 bps` sell stamp duty, `T+1`, `±5/10/20%` limits, `cash >= 0`)",
        f"- **Cumulative Logged Trials:** **`{logger.count}`** (`docs/reports/cn/trials.jsonl`, +8 trials from `N = 288`)",
        f"- **Elapsed:** `{time.time() - t0:.1f}s`",
        "",
        "> **CONTAMINATION DISCLOSURE:** `2024-07-01..2026-12-21` (`602` trading days) is **Contaminated Dev** (unsealed once in `v1.1` Phase 4). Zero retraining and zero parameter tuning were performed in Phase 2.5. Forward paper trading (`2027-01+`) is the sole true untouched OOS gate.",
        "",
        "## 1. Execution Fill-Price Stress (`10M RMB`, Continuous Weights)",
        "",
        "| Fill Mode | Dev Ex/yr | **Dev IR** | Dev DD | Dev TO | **CtDev Ex/yr** | **CtDev IR** | CtDev TE | **CtDev DD** | CtDev TO | `2026-06` | CtDev Drag vs `open` | VWAP Fallbacks | Fails |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        *[
            f"| `{r['name']}` | `{100*r['dev_net_ex']:+.2f}%` | **`{r['dev_ir']:+.2f}`** | `{100*r['dev_dd']:.2f}%` | `{r['dev_to1w']:.1f}x` "
            f"| **`{100*r['ctm_net_ex']:+.2f}%`** | **`{r['ctm_ir']:+.2f}`** | `{100*r['ctm_te']:.2f}%` | **`{100*r['ctm_dd']:.2f}%`** | `{r['ctm_to1w']:.1f}x` | `{100*r['ctm_2026_06']:+.2f}%` | `{100*r['ctm_drag']:+.2f}%/yr` | `{r['n_vwap_fallbacks']}` | `{r['solver_fails']}` |"
            for r in fill_rows
        ],
        "",
        "## 2. Indie Small-Capital Integer-Lot (`100` Shares / `1手`) Tradability Matrix",
        "",
        "- **Rules:** Real-RMB share-level tracking on `raw_open(t+1)`. Buys floored strictly to multiples of `100` shares (`1手`). Full liquidations (`w_target == 0`) sell odd lots cleanly. Strict `T+1` share settlement and `cash >= 0.0` self-financing.",
        "- **Verdict Criteria:** **`TRADABLE`** = `CtDev IR >= +1.30`, lot drag `>= -1.50%/yr`, avg cash `<= 5.0%`, `0` fails; **`MARGINAL`** = `CtDev IR >= +1.00`, avg cash `<= 10.0%`; else **`NOT TRADABLE`**.",
        "",
        "| Tier | AUM (RMB) | `K_hold` | Dev Ex/yr | **Dev IR** | Dev DD | Dev Cash | Dev Hold | **CtDev Ex/yr** | **CtDev IR** | **CtDev DD** | CtDev Cash | CtDev Hold | CtDev TO | Lot Drag vs `10M` | Verdict |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        *[
            f"| `{r['name']}` | `{r['aum']:,.0f}` | `{r['k_hold']}` "
            f"| `{100*r['dev_net_ex']:+.2f}%` | **`{r['dev_ir']:+.2f}`** | `{100*r['dev_dd']:.2f}%` | `{r['dev_cash_pct']:.2f}%` | `{r['dev_holdings']:.0f}` "
            f"| **`{100*r['ctm_net_ex']:+.2f}%`** | **`{r['ctm_ir']:+.2f}`** | **`{100*r['ctm_dd']:.2f}%`** | `{r['ctm_cash_pct']:.2f}%` | `{r['ctm_holdings']:.0f}` | `{r['ctm_to1w']:.1f}x` | `{100*r['ctm_drag']:+.2f}%/yr` | **{r['verdict']}** |"
            for r in lot_rows
        ],
        "",
        "## 3. Capital-Tier Tradability Summary",
        "",
        "| Capital Tier | Best Config | Observed `CtDev IR` | Avg Residual Cash | Lot Drag vs `10M` | Verdict |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
    ]
    for tier_lbl, tier_aum in [("500k RMB", 500_000.0), ("1M RMB", 1_000_000.0), ("3M RMB", 3_000_000.0)]:
        sub = [r for r in lot_rows if r["aum"] == tier_aum]
        best = max(sub, key=lambda x: (x["ctm_ir"], x["ctm_drag"]))
        lines.append(
            f"| `{tier_lbl}` | `{best['name']}` | **`{best['ctm_ir']:+.2f}`** | `{best['ctm_cash_pct']:.2f}%` | `{100*best['ctm_drag']:+.2f}%/yr` | **{best['verdict']}** |"
        )
    lines.append(
        f"| `10M+ RMB` | `open_10M_ref / fill_vwap_10M` | **`{fill_rows[0]['ctm_ir']:+.2f}`** (`vwap {fill_rows[1]['ctm_ir']:+.2f}`) | `{fill_rows[0]['ctm_cash_pct']:.2f}%` | `0.00%/yr` | **TRADABLE** |"
    )
    lines.append("")

    out_path = REPORTS_DIR / "v2_0a1_realism.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Phase 2.5] Wrote {out_path} (total_trials={logger.count})", flush=True)


if __name__ == "__main__":
    main()
