"""Crypto Perps v2.0 Stage 1 (Zero-ML Rule & Ridge) + Stage 2 (H=9/21 LGBM) Ablation Runner.

Contamination Disclosure:
  - Dev: 2022-01-01..2025-06-30
  - Contaminated Dev (CtDev): 2025-07-01..2026-12-23 (previously unsealed in v1.3)
  - True untouched OOS: 2027-01+ forward paper trading (gated on Stage 1/2 clearing thresholds).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm, skew
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from crypto.calibration import calibrate_mu_huber_causal, standardize_z_clipped_bar
from crypto.config import (
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    MAKER_FEE,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from crypto.labels import compute_crypto_forward_returns, residualize_crypto_targets
from crypto.optimizer import CryptoReturnMatrix
from crypto.signals import CryptoTrialLogger, build_quarterly_folds, get_crypto_feature_matrix
from crypto.universe import mark_terminal_bars
from crypto.v2_optimizer import run_crypto_v2_backtest
from crypto.v2_pipeline import (
    TRADFI_EXCLUDED_SYMBOLS,
    V2_ALL_FEATURES,
    build_crypto_v2_universe,
    build_v2_rule_baseline,
    compute_crypto_v2_exposures,
    compute_crypto_v2_features,
)

V2_DEV_START = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)
REPORT_PATH = REPORTS_DIR / "v2_0_ablation.md"
SUMMARY_JSON = CACHE_DIR / "v2_0_ablation_summary.json"
V2_LAM = 12.0
V2_RHO = 20.0
V2_MAX_GROSS = 1.6
V2_W_SHORT_MAX = 0.015
V2_DEADBAND = 0.002


def _dsr(rets: np.ndarray, n_trials: int) -> float:
    n = len(rets)
    if n < 30 or np.std(rets, ddof=1) <= 1e-12:
        return 0.0
    sr = float(np.mean(rets) / np.std(rets, ddof=1))
    sk = float(skew(rets))
    ku = float(kurtosis(rets, fisher=False))
    sr_star = math.sqrt(2.0 * math.log(max(2, n_trials))) / math.sqrt(float(n))
    denom = math.sqrt(max(1e-12, 1.0 - sk * sr + 0.25 * (ku - 1.0) * sr * sr))
    z = (sr - sr_star) * math.sqrt(float(n - 1)) / denom
    return float(norm.cdf(z))


def _factor_betas(ddf: pl.DataFrame, bench: pl.DataFrame) -> dict[str, float]:
    left = ddf.select([pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")), "net_ret"])
    right = bench.with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    j = left.join(right, on="bar_open_ts", how="inner")
    if len(j) < 30:
        return {"beta_btc": 0.0, "beta_eth": 0.0, "beta_ew_alt": 0.0}
    y = j["net_ret"].to_numpy().astype(np.float64)
    x = np.column_stack([
        np.ones(len(y)),
        j["btc_ret"].fill_null(0.0).to_numpy().astype(np.float64),
        j["eth_ret"].fill_null(0.0).to_numpy().astype(np.float64),
        j["ew_alt_ret"].fill_null(0.0).to_numpy().astype(np.float64),
    ])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return {"beta_btc": float(coef[1]), "beta_eth": float(coef[2]), "beta_ew_alt": float(coef[3])}


def _fit_predict_purged(
    df_h: pl.DataFrame,
    horizon: int,
    model_type: str,
    folds: list[Any],
    feature_cols: tuple[str, ...] = V2_ALL_FEATURES,
) -> pl.DataFrame:
    df_co = df_h.filter(pl.col("can_open")).sort(["bar_open_ts", "symbol"])
    ts_all = df_co["bar_open_ts"].to_numpy()
    ex_all = df_co["exit_ts"].to_numpy()
    ex_nn = df_co["exit_ts"].is_not_null().to_numpy()
    y_all = np.asarray(df_co["y_huber"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    y_ok = np.isfinite(y_all)
    purge_dt = timedelta(hours=8 * (horizon + 1))
    impute = model_type == "ridge"
    x_all = get_crypto_feature_matrix(df_co, cols=feature_cols, impute_for_linear=impute)

    parts: list[pl.DataFrame] = []
    for f in folds:
        tr_cap = f.val_start - purge_dt
        va_cap = f.test_start - purge_dt
        tr_m = (ts_all >= np.datetime64(f.train_start)) & (ts_all <= np.datetime64(tr_cap)) & ex_nn & (ex_all < np.datetime64(f.val_start)) & y_ok
        va_m = (ts_all >= np.datetime64(f.val_start)) & (ts_all <= np.datetime64(va_cap)) & ex_nn & (ex_all < np.datetime64(f.test_start)) & y_ok
        te_m = (ts_all >= np.datetime64(f.test_start)) & (ts_all <= np.datetime64(f.test_end))
        if int(np.sum(tr_m)) < 500 or int(np.sum(te_m)) == 0:
            continue

        if model_type == "ridge":
            trv_m = tr_m | va_m
            sc = StandardScaler()
            x_trv = np.clip(sc.fit_transform(x_all[trv_m]), -5.0, 5.0)
            x_te = np.clip(sc.transform(x_all[te_m]), -5.0, 5.0)
            reg = Ridge(alpha=500.0, random_state=42)
            reg.fit(x_trv, y_all[trv_m])
            p_te = reg.predict(x_te).astype(np.float64)
        else:
            trv_m = (ts_all >= np.datetime64(f.train_start)) & (ts_all <= np.datetime64(va_cap)) & ex_nn & (ex_all < np.datetime64(f.test_start)) & y_ok
            mdl = lgb.LGBMRegressor(
                objective="huber", alpha=1.5, deterministic=True, force_row_wise=True, random_state=42,
                n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_lambda=25.0, n_jobs=8, verbose=-1,
            )
            mdl.fit(x_all[trv_m], y_all[trv_m])
            p_te = mdl.predict(x_all[te_m]).astype(np.float64)

        sub = df_co.filter(pl.Series(te_m)).select([
            "bar_open_ts", "symbol", "can_open", "can_long", "block_new_long",
            "can_short", "block_new_short", "r_res", "exit_ts",
            "open", "close", "funding_sum", "is_terminal_bar",
            "beta_btc_30d", "beta_eth_30d", "beta_ew_alt_30d",
            "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est",
        ]).with_columns(pl.Series("z_raw", p_te, dtype=pl.Float64))
        sub = standardize_z_clipped_bar(sub, "z_raw", "z_std", "can_open", clip=3.5).drop("z_raw")
        parts.append(sub)

    return pl.concat(parts).sort(["bar_open_ts", "symbol"])


def _orient_asymmetric_mu(df_cal: pl.DataFrame) -> pl.DataFrame:
    return df_cal


_G_RM: CryptoReturnMatrix | None = None
_G_MKT: pl.DataFrame | None = None
_G_SIGS: dict[str, pl.DataFrame] = {}
_G_END: datetime | None = None


def _init_bt(rm_path: str, mkt_path: str, sig_paths: dict[str, str], end_ts: datetime) -> None:
    global _G_RM, _G_MKT, _G_SIGS, _G_END
    warnings.filterwarnings("ignore")
    _G_RM = CryptoReturnMatrix(pl.read_parquet(rm_path))
    _G_MKT = pl.read_parquet(mkt_path)
    _G_SIGS = {k: pl.read_parquet(v) for k, v in sig_paths.items()}
    _G_END = end_ts


def _run_bt_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    assert _G_RM is not None and _G_MKT is not None and _G_END is not None
    ddf, summ = run_crypto_v2_backtest(
        df_sig=_G_SIGS[task["sig_key"]],
        df_mkt=_G_MKT,
        risk_matrix=_G_RM,
        eval_start=V2_DEV_START,
        eval_end=_G_END,
        lam=V2_LAM,
        rho=V2_RHO,
        aum=DEFAULT_AUM,
        fee_rate=float(task["fee_rate"]),
        spread_floor=SPREAD_FLOOR,
        use_spread=bool(task["use_spread"]),
        cost_mult=float(task["cost_mult"]),
        horizon=int(task["horizon"]),
        w_short_max=V2_W_SHORT_MAX,
        max_gross_lev=V2_MAX_GROSS,
        rebalance_every=int(task["reb"]),
        deadband=V2_DEADBAND,
        opt_c=1.0,
    )
    return task["key"], ddf, summ


def _blend_and_cal(o9: pl.DataFrame, o21: pl.DataFrame, out_path: Path) -> str:
    j = (
        o9.join(o21.select(["bar_open_ts", "symbol", pl.col("z_std").alias("__z21__")]), on=["bar_open_ts", "symbol"], how="inner")
        .with_columns((0.5 * pl.col("z_std") + 0.5 * pl.col("__z21__")).alias("__zm__"))
        .drop("__z21__")
    )
    j = standardize_z_clipped_bar(j, "__zm__", "z_mh", "can_open", clip=3.5).drop("__zm__")
    cal = calibrate_mu_huber_causal(
        j, "z_mh", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=10,
        shrink=0.5, method="rank_mad", scale_mode="wstd", enforce_exit_ts=True,
    )
    cal.write_parquet(str(out_path))
    return str(out_path)


def main() -> None:
    t0 = time.time()
    warnings.filterwarnings("ignore", category=UserWarning)
    logger = CryptoTrialLogger(TRIALS_LOG_PATH, resume=True)
    print(f"=== CRYPTO v2.0 ABLATION (existing trials={logger.count}) ===", flush=True)

    df_raw = pl.read_parquet(RAW_PANEL_PATH)
    df_term = mark_terminal_bars(df_raw)
    end_ts = df_term["bar_open_ts"].max()

    df_univ = build_crypto_v2_universe(df_term)
    tradfi_hits = sorted(set(df_univ["symbol"].unique().to_list()) & set(TRADFI_EXCLUDED_SYMBOLS))
    assert len(tradfi_hits) == 0, f"TradFi leak in v2 universe: {tradfi_hits}"
    v_u = df_univ.filter(pl.col("bar_open_ts") >= V2_DEV_START)
    b_long = float(v_u.group_by("bar_open_ts").agg(pl.col("can_long").sum().alias("n"))["n"].mean())
    b_short = float(v_u.group_by("bar_open_ts").agg(pl.col("can_short").sum().alias("n"))["n"].mean())
    print(f"Universe verified: 0 TradFi leaks | mean can_long={b_long:.1f} | mean can_short={b_short:.1f} | end={end_ts}", flush=True)

    df_exp9 = compute_crypto_v2_exposures(df_univ, horizon=9)
    df_f = compute_crypto_v2_features(df_exp9)
    df_rule = build_v2_rule_baseline(df_f)

    # Labels H=9 (3d) and H=21 (7d)
    df_h9, _ = residualize_crypto_targets(compute_crypto_forward_returns(df_rule, horizon=9))
    df_h21, _ = residualize_crypto_targets(compute_crypto_forward_returns(df_rule, horizon=21))

    # Persist shared market / risk / benchmark tables
    rm_path = str(CACHE_DIR / "v2_ret_mat.parquet")
    df_exp9.select(["bar_open_ts", "symbol", "ret_bar"]).write_parquet(rm_path)
    mkt_path = str(CACHE_DIR / "v2_df_mkt.parquet")
    df_term.select(["bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar"]).write_parquet(mkt_path)

    btc = df_exp9.filter(pl.col("symbol") == "BTCUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("btc_ret")])
    eth = df_exp9.filter(pl.col("symbol") == "ETHUSDT").select(["bar_open_ts", pl.col("ret_bar").alias("eth_ret")])
    ewa = df_exp9.select(["bar_open_ts", pl.col("__ew_alt_ret__").alias("ew_alt_ret")]).unique(subset=["bar_open_ts"], keep="last")
    bench = btc.join(eth, on="bar_open_ts", how="inner").join(ewa, on="bar_open_ts", how="inner").sort("bar_open_ts")

    # Stage 1a: Rule baseline calibrated causally
    rule_cal = calibrate_mu_huber_causal(
        df_h9.filter(pl.col("can_open")), "z_v2_rule", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=10,
        shrink=0.5, method="rank_mad", scale_mode="wstd", enforce_exit_ts=True,
    )
    sig_paths = {}
    p_rule = CACHE_DIR / "v2_cal_rule.parquet"
    rule_cal.write_parquet(str(p_rule))
    sig_paths["rule"] = str(p_rule)

    # Purged quarterly folds 2022Q1..2026Q4
    folds = build_quarterly_folds(2022, (2026, 4), allow_vault=True)

    # Stage 1b: Purged Linear Ridge (H=9 & H=21 blended)
    print("Training Stage 1b: Purged Ridge (H=9 & H=21)...", flush=True)
    rg9 = _fit_predict_purged(df_h9, 9, "ridge", folds)
    rg21 = _fit_predict_purged(df_h21, 21, "ridge", folds)
    sig_paths["ridge"] = _blend_and_cal(rg9, rg21, CACHE_DIR / "v2_cal_ridge_mh.parquet")

    # Stage 2: Purged LightGBM Huber (H=9 & H=21 blended)
    print("Training Stage 2: Purged LightGBM Huber (H=9 & H=21)...", flush=True)
    lg9 = _fit_predict_purged(df_h9, 9, "lgbm", folds)
    lg21 = _fit_predict_purged(df_h21, 21, "lgbm", folds)
    sig_paths["lgbm"] = _blend_and_cal(lg9, lg21, CACHE_DIR / "v2_cal_lgbm_mh.parquet")

    # Build 18 evaluation tasks: 3 signals x 2 cadences (24h, 72h) x 3 cost scenarios (1x, 2x, maker)
    tasks = []
    for sig_key in ("rule", "ridge", "lgbm"):
        for reb, rlbl in ((3, "24h"), (9, "72h")):
            for cname, fee, use_sp, cmult in (
                ("1x", TAKER_FEE, True, 1.0),
                ("2x", TAKER_FEE, True, 2.0),
                ("mk2", MAKER_FEE, False, 1.0),
            ):
                tasks.append({
                    "key": f"v2_{sig_key}_{rlbl}_{cname}",
                    "sig_key": sig_key,
                    "horizon": 9,
                    "reb": reb,
                    "fee_rate": fee,
                    "use_spread": use_sp,
                    "cost_mult": cmult,
                })

    print(f"Running {len(tasks)} clean v2.0 backtests (df_mkt + sym delist + gap + fc=0)...", flush=True)
    from crypto.backtest import summarize_crypto_backtest

    rows_out = []
    with ProcessPoolExecutor(max_workers=6, initializer=_init_bt, initargs=(rm_path, mkt_path, sig_paths, end_ts)) as pool:
        for key, ddf, summ in pool.map(_run_bt_task, tasks):
            dev_df = ddf.filter((pl.col("bar_open_ts") >= V2_DEV_START) & (pl.col("bar_open_ts") <= DEV_END))
            ctm_df = ddf.filter(pl.col("bar_open_ts") >= VAULT_START)
            sd = summarize_crypto_backtest(dev_df)
            sc = summarize_crypto_backtest(ctm_df)
            bd = _factor_betas(dev_df, bench)
            bc = _factor_betas(ctm_df, bench)
            n_tr = logger.count + 1
            dsr_dev = _dsr(dev_df["net_ret"].to_numpy(), n_tr)
            dsr_ctm = _dsr(ctm_df["net_ret"].to_numpy(), n_tr)
            rec = {
                "stage": "v2_0_ablation",
                "scenario": key,
                "dev_net_sr": round(sd["net_sharpe"], 3),
                "dev_grs_sr": round(sd["gross_sharpe"], 3),
                "dev_net_ann": round(sd["net_ann_ret"], 4),
                "dev_long_ann": round(sd["long_ann_ret"], 4),
                "dev_short_ann": round(sd["short_ann_ret"], 4),
                "dev_fund_ann": round(sd["funding_ann_ret"], 4),
                "dev_to": round(sd["ann_turnover"], 1),
                "dev_tc_ann": round(sd["lin_tc_ann_ret"] + sd["imp_tc_ann_ret"], 4),
                "dev_mdd": round(sd["max_drawdown"], 4),
                "dev_dsr": round(dsr_dev, 3),
                "ctm_net_sr": round(sc["net_sharpe"], 3),
                "ctm_grs_sr": round(sc["gross_sharpe"], 3),
                "ctm_net_ann": round(sc["net_ann_ret"], 4),
                "ctm_long_ann": round(sc["long_ann_ret"], 4),
                "ctm_short_ann": round(sc["short_ann_ret"], 4),
                "ctm_fund_ann": round(sc["funding_ann_ret"], 4),
                "ctm_to": round(sc["ann_turnover"], 1),
                "ctm_tc_ann": round(sc["lin_tc_ann_ret"] + sc["imp_tc_ann_ret"], 4),
                "ctm_mdd": round(sc["max_drawdown"], 4),
                "ctm_dsr": round(dsr_ctm, 3),
                "ctm_beta_btc": round(bc["beta_btc"], 3),
                "ctm_beta_eth": round(bc["beta_eth"], 3),
                "ctm_beta_alt": round(bc["beta_ew_alt"], 3),
                "max_abs_short_w": round(summ["diagnostics"]["max_abs_short_w"], 4),
                "n_failed": int(summ["diagnostics"]["n_failed"]),
                "mean_ex_vol": round(summ["diagnostics"]["mean_ex_ante_vol"], 3),
            }
            logger.log(rec)
            rows_out.append(rec)
            print(
                f"  {key:20s} | Dev SR={rec['dev_net_sr']:+6.3f} (L={100*rec['dev_long_ann']:+5.1f}% S={100*rec['dev_short_ann']:+5.1f}% TO={rec['dev_to']:4.1f}x) "
                f"| CtDev SR={rec['ctm_net_sr']:+6.3f} (L={100*rec['ctm_long_ann']:+5.1f}% S={100*rec['ctm_short_ann']:+5.1f}% F={100*rec['ctm_fund_ann']:+5.1f}% TO={rec['ctm_to']:4.1f}x DSR={rec['ctm_dsr']:.3f}) fail={rec['n_failed']}",
                flush=True,
            )

    SUMMARY_JSON.write_text(json.dumps(rows_out, indent=2), encoding="utf-8")

    # Render markdown report
    md = [
        "# Crypto Perps `v2.0` Ablation Report — Asymmetric Structural L/S",
        "",
        f"- **Data:** `um_8h_raw_2020_2026.parquet` (`0` TradFi leaks; mean `can_long={b_long:.1f}`, `can_short={b_short:.1f}`)",
        "- **Contamination Disclosure:** `2025-07-01..2026-12-23` is **Contaminated Dev (CtDev)** (unsealed in `v1.3`). True untouched OOS is `2027-01+`.",
        f"- **Total Trials Logged (`trials.jsonl`):** `{logger.count}`",
        "- **Accounting Invariants:** Full-panel `df_mkt`, symmetric `-|w|*50bps` delist penalty, `include_interbar_gap=True`, `funding_carry_mult=0.0`, `opt_c=1.0`.",
        "",
        "## Full Ablation Scorecard",
        "",
        "| Scenario | Dev NetSR | Dev L/S Ann | Dev TO | **CtDev NetSR** | CtDev Ann | CtDev L / S / Fund | CtDev TO / TC | CtDev DD | `beta_alt` | `DSR(N)` | Fails |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows_out:
        md.append(
            f"| `{r['scenario']}` | `{r['dev_net_sr']:+.3f}` | `{100*r['dev_long_ann']:+.1f}%/{100*r['dev_short_ann']:+.1f}%` | `{r['dev_to']:.1f}x` "
            f"| **`{r['ctm_net_sr']:+.3f}`** | `{100*r['ctm_net_ann']:+.1f}%` | `{100*r['ctm_long_ann']:+.1f}%/{100*r['ctm_short_ann']:+.1f}%/{100*r['ctm_fund_ann']:+.1f}%` "
            f"| `{r['ctm_to']:.1f}x/{100*r['ctm_tc_ann']:.2f}%` | `{100*r['ctm_mdd']:.1f}%` | `{r['ctm_beta_alt']:+.2f}` | `{r['ctm_dsr']:.3f}` | `{r['n_failed']}` |"
        )

    # Check Stage 3 deployment gates on primary 1x runs
    gate_pass = []
    by_k = {r["scenario"]: r for r in rows_out}
    for sig in ("rule", "ridge", "lgbm"):
        for reb in ("24h", "72h"):
            r1 = by_k[f"v2_{sig}_{reb}_1x"]
            r2 = by_k[f"v2_{sig}_{reb}_2x"]
            ok = (
                r1["dev_net_sr"] >= 1.00
                and r1["ctm_net_sr"] >= 0.80
                and r2["ctm_net_sr"] >= 0.50
                and r1["ctm_to"] <= 40.0
                and r1["n_failed"] == 0
            )
            if ok:
                gate_pass.append(f"v2_{sig}_{reb}_1x")

    md.extend([
        "",
        "## Stage 3 (`2027-01+` Paper Trading) Gate Verdict",
        f"- **Criteria:** `Dev NetSR >= +1.00`, `CtDev NetSR >= +0.80`, `2x CtDev NetSR >= +0.50`, `TO <= 40x/yr`, `0` Clarabel fails.",
        f"- **Passing Candidates:** `{gate_pass if gate_pass else 'NONE — STOP (do not deploy Stage 3)'}`",
        f"- **Elapsed:** `{time.time() - t0:.1f}s`",
        "",
    ])
    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved {REPORT_PATH} ({time.time() - t0:.1f}s) | Gate pass: {gate_pass}", flush=True)


if __name__ == "__main__":
    main()
