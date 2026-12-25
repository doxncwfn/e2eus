"""Phase 4 Post-Mortem Diagnostic on 2018-2023 (POST-MORTEM DIAGNOSTIC — NOT OOS, Vault >=2024 locked)."""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from e2eus.config import DEFAULT_AUM
from e2eus.gates import newey_west_t_stat
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest

LOCKED_START = date(2018, 1, 1)
LOCKED_END = date(2023, 12, 31)
VAULT_START = date(2024, 1, 1)

P2_SIG = Path("data/cache/phase2_ablation_tmp/oos_lgbm_ohlcv_comp_si_fix1.parquet")
P4_SIG = Path("data/cache/phase4_locked/oos_lgbm_2018_2023_cal.parquet")
CLEAN_CACHE = Path("data/cache/phase4_locked/clean_aux_1992_2023_univ.parquet")
P4_DAILY = Path("docs/reports/artifacts/phase4_locked_test/daily_pnl.parquet")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
REPORT_MD = Path("docs/reports/phase4_postmortem_diagnostic.md")

SQRT_252 = math.sqrt(252.0)

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    df_c = pl.read_parquet(clean_path)
    assert df_c["dlycaldt"].max() < VAULT_START
    _W_CLEAN = df_c
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_run_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = pl.read_parquet(str(P4_SIG))
    assert sig_df["dlycaldt"].max() < VAULT_START
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=2.0,
        rho=1.0,
        eval_start=LOCKED_START,
        eval_end=LOCKED_END,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        htb_col=str(task["htb_col"]),
        spread_floor=float(task["spread_floor"]),
        commission=float(task["commission"]),
        linear_cost_decay=1.0,
        opt_linear_cost_mult=1.0,
    )
    return task["key"], daily_df, summ


def _sharpe_ann(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * SQRT_252) if sd > 1e-12 else 0.0


def _ols_nw_regression(y: np.ndarray, ff_df: pl.DataFrame, lags: int = 5) -> dict[str, Any]:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    x_raw = np.column_stack([ff_df[c].to_numpy().astype(np.float64) for c in cols])
    n = len(y)
    k = len(cols) + 1
    x = np.column_stack([np.ones(n, dtype=np.float64), x_raw])
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    y_dm = y - np.mean(y)
    r2 = float(1.0 - np.dot(resid, resid) / np.dot(y_dm, y_dm)) if np.dot(y_dm, y_dm) > 1e-18 else 0.0
    xe = x * resid[:, None]
    s_mat = xe.T @ xe
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        g_l = xe[lag:].T @ xe[:-lag]
        s_mat += w * (g_l + g_l.T)
    xtx_inv = np.linalg.inv(x.T @ x)
    cov_nw = xtx_inv @ s_mat @ xtx_inv
    se_nw = np.sqrt(np.maximum(np.diag(cov_nw), 1e-24))
    t_nw = beta / se_nw
    return {
        "alpha_ann": float(beta[0] * 252.0),
        "alpha_t_nw": float(t_nw[0]),
        "r2": r2,
        "betas": {c: float(beta[i + 1]) for i, c in enumerate(cols)},
    }


def _decile_quintile_spreads(df: pl.DataFrame) -> dict[str, Any]:
    """Equal-weight D10-D1 and Q5-Q1 gross spread on 5-day residual return r_res (5 overlapping sleeves)."""
    sub = (
        df.filter(pl.col("can_open") & pl.col("z_std").is_not_null() & pl.col("r_res").is_not_null())
        .select(["dlycaldt", "z_std", "r_res"])
        .sort(["dlycaldt", "z_std"])
    )
    dts = sub["dlycaldt"].to_numpy()
    z = sub["z_std"].to_numpy()
    r = sub["r_res"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(dts[1:] != dts[:-1]) + 1).tolist())
    bounds.append(len(sub))

    rows: list[tuple[date, float, float]] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        n = e - s
        if n < 50:
            continue
        rv = r[s:e]
        k10 = max(1, n // 10)
        k5 = max(1, n // 5)
        # 5-day return -> daily equivalent of 5 overlapping sleeves is / 5.0
        d_ls = (float(np.mean(rv[-k10:])) - float(np.mean(rv[:k10]))) / 5.0
        q_ls = (float(np.mean(rv[-k5:])) - float(np.mean(rv[:k5]))) / 5.0
        rows.append((sub["dlycaldt"][s], d_ls, q_ls))

    res_df = pl.DataFrame(rows, schema={"date": pl.Date, "d10_d1": pl.Float64, "q5_q1": pl.Float64}, orient="row")
    d_arr = res_df["d10_d1"].to_numpy()
    q_arr = res_df["q5_q1"].to_numpy()
    # Adjust vol/Sharpe with Newey-West / sleeve overlap note: compute raw overlapping daily stats & 5d NW t
    out = {
        "d10_d1_ann_ret": float(np.mean(d_arr) * 252.0),
        "d10_d1_ann_vol": float(np.std(d_arr, ddof=1) * SQRT_252),
        "d10_d1_sharpe": _sharpe_ann(d_arr),
        "d10_d1_nw_t": newey_west_t_stat(d_arr, lags=5),
        "q5_q1_ann_ret": float(np.mean(q_arr) * 252.0),
        "q5_q1_ann_vol": float(np.std(q_arr, ddof=1) * SQRT_252),
        "q5_q1_sharpe": _sharpe_ann(q_arr),
        "q5_q1_nw_t": newey_west_t_stat(q_arr, lags=5),
        "by_year": [],
    }
    for yr in sorted(res_df["date"].dt.year().unique().to_list()):
        ys = res_df.filter(pl.col("date").dt.year() == yr)
        ya = ys["d10_d1"].to_numpy()
        out["by_year"].append({
            "year": int(yr),
            "d10_d1_ann_ret": float(np.mean(ya) * 252.0),
            "d10_d1_sharpe": _sharpe_ann(ya),
        })
    return out


def _signal_autocorr(df: pl.DataFrame, lags: tuple[int, ...] = (1, 5, 10, 20)) -> dict[int, float]:
    """Mean cross-sectional correlation of z_std with its own lagged value."""
    sub = df.filter(pl.col("can_open") & pl.col("z_std").is_not_null()).select(["dlycaldt", "permno", "z_std"]).sort(["permno", "dlycaldt"])
    out: dict[int, float] = {}
    for lg in lags:
        pair = sub.with_columns(pl.col("z_std").shift(lg).over("permno").alias("z_lag")).drop_nulls()
        out[lg] = float(pair.select(pl.corr("z_std", "z_lag")).item())
    return out


def _ic_decay_curve(df_sig: pl.DataFrame, df_clean: pl.DataFrame, horizons: tuple[int, ...] = (1, 5, 10, 20, 60)) -> dict[int, float]:
    """Compute forward demeaned compounded return IC curve at H=1,5,10,20,60 (strictly <= 2023-12-31)."""
    min_dt = df_sig["dlycaldt"].min()
    max_dt = df_sig["dlycaldt"].max()
    univ_pnos = df_sig["permno"].unique()
    c_sub = (
        df_clean.filter((pl.col("dlycaldt") >= min_dt) & (pl.col("dlycaldt") <= max_dt) & pl.col("permno").is_in(univ_pnos))
        .select(["permno", "dlycaldt", "dlyret_clean"])
        .sort(["permno", "dlycaldt"])
        .with_columns(
            pl.col("dlyret_clean").fill_null(0.0).log1p().cum_sum().over("permno").alias("__cum_log__")
        )
    )
    sig_j = (
        df_sig.filter(pl.col("can_open") & pl.col("z_std").is_not_null())
        .select(["permno", "dlycaldt", "z_std"])
        .join(c_sub.select(["permno", "dlycaldt", "__cum_log__"]), on=["permno", "dlycaldt"], how="left")
        .sort(["permno", "dlycaldt"])
    )
    # Use log1p shifted backward inside each stock (diag only!) to compute exact H-day forward return
    c_fwd = c_sub.select(["permno", "dlycaldt", "__cum_log__"])
    exprs = [(pl.col("__cum_log__").shift(-(h + 1)).over("permno") - pl.col("__cum_log__").shift(-1).over("permno")).alias(f"__f{h}__") for h in horizons]
    c_fwd = c_fwd.with_columns(exprs).drop("__cum_log__")
    joined = sig_j.drop("__cum_log__").join(c_fwd, on=["permno", "dlycaldt"], how="left")

    res: dict[int, float] = {}
    for h in horizons:
        col = f"__f{h}__"
        sub = joined.filter(pl.col(col).is_not_null() & pl.col(col).is_finite()).select(["dlycaldt", "z_std", col]).sort("dlycaldt")
        dts = sub["dlycaldt"].to_numpy()
        zv = sub["z_std"].to_numpy()
        rv = sub[col].to_numpy()
        bounds = [0]
        if len(sub) > 1:
            bounds.extend((np.flatnonzero(dts[1:] != dts[:-1]) + 1).tolist())
        bounds.append(len(sub))
        ics: list[float] = []
        for i in range(len(bounds) - 1):
            s, e = bounds[i], bounds[i + 1]
            if e - s < 50:
                continue
            za, ra = zv[s:e], rv[s:e]
            if np.std(za) < 1e-12 or np.std(ra) < 1e-12:
                continue
            ic = spearmanr(za, ra).statistic
            if np.isfinite(ic):
                ics.append(float(ic))
        res[h] = float(np.mean(ics)) if ics else 0.0
    return res


def main() -> None:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore")

    df_p2 = pl.read_parquet(str(P2_SIG))
    df_p4 = pl.read_parquet(str(P4_SIG))
    df_clean = pl.read_parquet(str(CLEAN_CACHE))
    assert df_p2["dlycaldt"].max() < date(2018, 1, 1)
    assert df_p4["dlycaldt"].max() < VAULT_START
    assert df_clean["dlycaldt"].max() < VAULT_START

    p4_daily = pl.read_parquet(str(P4_DAILY))
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= LOCKED_START) & (pl.col("date") <= LOCKED_END))
        .sort("date")
    )

    # ---- Diagnostic 1: Signal & Cost Anatomy ----
    print("=== DIAGNOSTIC 1: Signal & Cost Anatomy (POST-MORTEM, NOT OOS) ===", flush=True)
    def _anatomy_row(label: str, sub: pl.DataFrame) -> dict[str, Any]:
        s = sub.filter(pl.col("can_open")).with_columns(
            (pl.col("mu").abs() * 1e4).alias("abs_mu_bps"),
            (pl.col("quoted_half_spread_20d").fill_null(0.0) * 1e4).alias("qhs_bps"),
            ((pl.when(pl.col("quoted_half_spread_20d").is_not_null() & (pl.col("quoted_half_spread_20d") > 0)).then(pl.col("quoted_half_spread_20d")).otherwise(0.0003).clip(lower_bound=0.0003) + 0.0002) * 1e4).alias("c_bps"),
        )
        return {
            "label": label,
            "b_med": float(s["cal_beta"].median()),
            "b_p90": float(s["cal_beta"].quantile(0.9)),
            "b_zero_pct": float((s["cal_beta"] == 0).mean() * 100.0),
            "mu_med_bps": float(s["abs_mu_bps"].median()),
            "mu_p90_bps": float(s["abs_mu_bps"].quantile(0.9)),
            "qhs_med_bps": float(s["qhs_bps"].median()),
            "qhs_p90_bps": float(s["qhs_bps"].quantile(0.9)),
            "c_floor_med_bps": float(s["c_bps"].median()),
            "gt_5bps_pct": float((s["abs_mu_bps"] > 5.0).mean() * 100.0),
            "gt_10bps_pct": float((s["abs_mu_bps"] > 10.0).mean() * 100.0),
            "gt_15bps_pct": float((s["abs_mu_bps"] > 15.0).mean() * 100.0),
        }

    diag1_rows = [_anatomy_row("2013-2017 avg", df_p2.filter(pl.col("dlycaldt").dt.year() >= 2013))]
    for yr in range(2018, 2024):
        diag1_rows.append(_anatomy_row(str(yr), df_p4.filter(pl.col("dlycaldt").dt.year() == yr)))

    opt_state_rows: list[dict[str, Any]] = []
    for yr in range(2018, 2024):
        d3 = p4_daily.filter((pl.col("scenario") == "lgbm_mlocked_is_htb") & (pl.col("date").dt.year() == yr))
        d2 = p4_daily.filter((pl.col("scenario") == "lgbm_m20_is_htb") & (pl.col("date").dt.year() == yr))
        opt_state_rows.append({
            "year": yr,
            "m3_gross": float(d3["gross_lev"].mean()),
            "m3_npos": float((d3["n_long"] + d3["n_short"]).mean()),
            "m3_to": float(d3["turnover_2w"].mean()),
            "m3_vol": float(np.std(d3["net_ret"].to_numpy(), ddof=1) * SQRT_252),
            "m2_gross": float(d2["gross_lev"].mean()),
            "m2_npos": float((d2["n_long"] + d2["n_short"]).mean()),
            "m2_to": float(d2["turnover_2w"].mean()),
        })

    # ---- Diagnostic 2: Pure Signal Viability (Zero Optimizer) ----
    print("=== DIAGNOSTIC 2: Pure Signal Viability (D10-D1, Q5-Q1, Autocorr, IC Decay) ===", flush=True)
    sp_p2 = _decile_quintile_spreads(df_p2)
    sp_p4 = _decile_quintile_spreads(df_p4)
    ac_p2 = _signal_autocorr(df_p2)
    ac_p4 = _signal_autocorr(df_p4)
    ic_dec_p2 = _ic_decay_curve(df_p2, df_clean)
    ic_dec_p4 = _ic_decay_curve(df_p4, df_clean)

    # ---- Diagnostic 3: opt_c = 1.0x Clarabel Check (NO Cost Multiplier) ----
    print("=== DIAGNOSTIC 3: Running 4 parallel opt_c=1.0x Clarabel checks (2018-2023) ===", flush=True)
    tasks = [
        {"key": "diag_1x_floor_is_htb", "htb_col": "is_htb", "spread_floor": 0.0003, "commission": 0.0002},
        {"key": "diag_1x_floor_htb_si", "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002},
        {"key": "diag_1x_raw_is_htb", "htb_col": "is_htb", "spread_floor": 0.0, "commission": 0.00015},
        {"key": "diag_1x_raw_htb_si", "htb_col": "htb_shortint", "spread_floor": 0.0, "commission": 0.00015},
    ]
    tb = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        bt_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, tasks)}
    print(f"Diagnostic 3 Clarabel runs done in {time.perf_counter()-tb:.1f}s", flush=True)

    ff5_res: dict[str, Any] = {}
    for k, (d_df, _) in bt_out.items():
        jf = d_df.select([pl.col("dlycaldt").alias("date"), "net_ret"]).join(ff5, on="date", how="inner").sort("date")
        ff5_res[k] = _ols_nw_regression(jf["net_ret"].to_numpy(), jf, lags=5)

    # Yearly breakdown for diag_1x_floor_is_htb & diag_1x_raw_is_htb
    diag3_yearly: list[dict[str, Any]] = []
    for yr in range(2018, 2024):
        sf = bt_out["diag_1x_floor_is_htb"][0].filter(pl.col("dlycaldt").dt.year() == yr)
        sr = bt_out["diag_1x_raw_is_htb"][0].filter(pl.col("dlycaldt").dt.year() == yr)
        diag3_yearly.append({
            "year": yr,
            "fl_net_s": _sharpe_ann(sf["net_ret"].to_numpy()),
            "fl_net_ret": float(np.prod(1.0 + sf["net_ret"].to_numpy()) - 1.0),
            "fl_to": float(sf["turnover"].mean() * 252.0),
            "fl_gross_lev": float(sf["gross_leverage"].mean()),
            "rw_net_s": _sharpe_ann(sr["net_ret"].to_numpy()),
            "rw_net_ret": float(np.prod(1.0 + sr["net_ret"].to_numpy()) - 1.0),
            "rw_to": float(sr["turnover"].mean() * 252.0),
        })

    # Crisp Verdict: Hypothesis A vs Hypothesis B
    s_fl_is = bt_out["diag_1x_floor_is_htb"][1]["net_sharpe"]
    s_rw_is = bt_out["diag_1x_raw_is_htb"][1]["net_sharpe"]
    if s_fl_is >= 0.7 or s_rw_is >= 0.9:
        verdict = "Hypothesis A (Optimizer Dead-Zone Freeze — Signal Viable at 1x Costs)"
    else:
        verdict = "Hypothesis B (Post-2017 Alpha Compression Below Economic Viability at H=5)"

    # Write markdown report (watermarked POST-MORTEM DIAGNOSTIC — NOT OOS)
    lines = [
        "# POST-MORTEM DIAGNOSTIC (NOT OOS): `2018–2023` Optimizer Freeze vs. Alpha Decay",
        "",
        "> **WARNING:** All results below are **POST-MORTEM DIAGNOSTIC (NOT OOS)**. Official Locked One-Shot Test result (`FAIL`, `Net S = +0.138 / -0.016`) remains frozen in `docs/reports/phase4_locked_test_2018_2023.md`. Vault (`2024–2025`) remains **strictly locked** (`max_dt <= 2023-12-31`).",
        "",
        f"## Verdict: **{verdict}**",
        "",
        "## 1. Diagnostic 1 — Signal & Cost Anatomy (`2018–2023` Yearly vs `2013–2017` Ref)",
        "",
        "| Period | `cal_beta` med | p90 | `b==0%` | `|mu|` med (bps) | p90 (bps) | `qhs` med (bps) | p90 (bps) | `c_i` med (bps) | `>5bps` | `>10bps` | `>15bps` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in diag1_rows:
        lines.append(
            f"| {r['label']} | {r['b_med']:.5f} | {r['b_p90']:.5f} | {r['b_zero_pct']:.1f}% "
            f"| {r['mu_med_bps']:.2f} | {r['mu_p90_bps']:.2f} | {r['qhs_med_bps']:.2f} | {r['qhs_p90_bps']:.2f} "
            f"| {r['c_floor_med_bps']:.2f} | {r['gt_5bps_pct']:.1f}% | {r['gt_10bps_pct']:.1f}% | {r['gt_15bps_pct']:.1f}% |"
        )
    lines.extend([
        "",
        "**Optimizer State (`lgbm_mlocked_is_htb` 3.0x vs `lgbm_m20_is_htb` 2.0x — Stale Position Check):**",
        "",
        "| Yr | `3.0x` GrossLev | `3.0x` nPos | `3.0x` 2W TO | `3.0x` Vol | `2.0x` GrossLev | `2.0x` nPos | `2.0x` 2W TO |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in opt_state_rows:
        lines.append(
            f"| {r['year']} | {r['m3_gross']:.3f} | {r['m3_npos']:.1f} | {r['m3_to']:.1f}x | {r['m3_vol']:.2%} "
            f"| {r['m2_gross']:.3f} | {r['m2_npos']:.1f} | {r['m2_to']:.1f}x |"
        )

    lines.extend([
        "",
        "## 2. Diagnostic 2 — Pure Signal Viability (Zero Optimizer, `POST-MORTEM`)",
        "",
        "| Period | D10–D1 Ann Grs | D10–D1 Vol | D10–D1 S (NW t) | Q5–Q1 Ann Grs | Q5–Q1 S (NW t) |",
        "|---|---:|---:|---|---:|---|",
        f"| `2005–2017` | {sp_p2['d10_d1_ann_ret']:+.2%} | {sp_p2['d10_d1_ann_vol']:.2%} | {sp_p2['d10_d1_sharpe']:+.2f} ({sp_p2['d10_d1_nw_t']:+.2f}) | {sp_p2['q5_q1_ann_ret']:+.2%} | {sp_p2['q5_q1_sharpe']:+.2f} ({sp_p2['q5_q1_nw_t']:+.2f}) |",
        f"| `2018–2023` | {sp_p4['d10_d1_ann_ret']:+.2%} | {sp_p4['d10_d1_ann_vol']:.2%} | {sp_p4['d10_d1_sharpe']:+.2f} ({sp_p4['d10_d1_nw_t']:+.2f}) | {sp_p4['q5_q1_ann_ret']:+.2%} | {sp_p4['q5_q1_sharpe']:+.2f} ({sp_p4['q5_q1_nw_t']:+.2f}) |",
        "",
        "**Yearly D10–D1 Gross Spread (`2018–2023`):** "
        + ", ".join(f"`{x['year']}`: {x['d10_d1_ann_ret']:+.1%} (S {x['d10_d1_sharpe']:+.2f})" for x in sp_p4["by_year"]),
        "",
        "**Signal Autocorrelation (`z_std`):**",
        f"- `2005–2017`: `1d={ac_p2[1]:+.3f}`, `5d={ac_p2[5]:+.3f}`, `10d={ac_p2[10]:+.3f}`, `20d={ac_p2[20]:+.3f}`",
        f"- `2018–2023`: `1d={ac_p4[1]:+.3f}`, `5d={ac_p4[5]:+.3f}`, `10d={ac_p4[10]:+.3f}`, `20d={ac_p4[20]:+.3f}`",
        "",
        "**Forward Compounded Return IC Decay Curve (cross-sectional Spearman):**",
        "",
        "| Period | H=1 | H=5 | H=10 | H=20 | H=60 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `2005–2017` | {ic_dec_p2[1]:+.5f} | {ic_dec_p2[5]:+.5f} | {ic_dec_p2[10]:+.5f} | {ic_dec_p2[20]:+.5f} | {ic_dec_p2[60]:+.5f} |",
        f"| `2018–2023` | {ic_dec_p4[1]:+.5f} | {ic_dec_p4[5]:+.5f} | {ic_dec_p4[10]:+.5f} | {ic_dec_p4[20]:+.5f} | {ic_dec_p4[60]:+.5f} |",
        "",
        "## 3. Diagnostic 3 — `opt_c = 1.0x` Clarabel Check (`decay = 1.0`, NO Cost Multiplier, `POST-MORTEM`)",
        "",
        "| Scenario | Period | HTB | Cost Model | Net S | Grs S | 2W TO | Vol | Max DD | Cov | FF5 α (NW t) | R² | Solver |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
        "| `ref_p2_1x_floor_is_htb` | `2005–2017` | `is_htb` | `max(qhs,3)+2bps` | +2.126 | +3.674 | 105.8x | 8.74% | -11.59% | 2.36x | n/a | n/a | 3271/0/0/0 |",
        "| `ref_p2_1x_floor_htb_si` | `2005–2017` | `htb_shortint` | `max(qhs,3)+2bps` | +1.751 | +3.378 | 108.2x | 8.28% | -9.48% | 2.07x | n/a | n/a | 3271/0/0/0 |",
    ])
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        d = s["diagnostics"]
        f = ff5_res[k]
        cov = s["gross_per_unit_traded"] / s["cost_per_unit_traded"] if s["cost_per_unit_traded"] > 1e-12 else 0.0
        cm = "max(qhs,3)+2bps" if t["spread_floor"] > 0 else "raw qhs+1.5bps"
        lines.append(
            f"| `{k}` | `2018–2023` | `{t['htb_col']}` | `{cm}` "
            f"| **{s['net_sharpe']:+.3f}** | {s['gross_sharpe']:+.3f} | {s['ann_turnover']:.1f}x "
            f"| {s['ann_vol']:.2%} | {s['max_drawdown']:.2%} | {cov:.2f}x "
            f"| {f['alpha_ann']:+.2%} ({f['alpha_t_nw']:+.2f}) | {f['r2']:.4f} "
            f"| {d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
    lines.extend([
        "",
        "**Yearly `diag_1x_floor_is_htb` vs `diag_1x_raw_is_htb` (`2018–2023`):**",
        "",
        "| Yr | `1x floor` Net S | Net Ret | 2W TO | GrossLev | `1x raw` Net S | Net Ret | 2W TO |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in diag3_yearly:
        lines.append(
            f"| {r['year']} | {r['fl_net_s']:+.2f} | {r['fl_net_ret']:+.2%} | {r['fl_to']:.1f}x | {r['fl_gross_lev']:.3f} "
            f"| {r['rw_net_s']:+.2f} | {r['rw_net_ret']:+.2%} | {r['rw_to']:.1f}x |"
        )
    lines.extend(["", f"Elapsed: `{time.perf_counter()-t0:.1f}s`."])
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== POST-MORTEM COMPLETE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print(f"Saved: {REPORT_MD}", flush=True)
    print("\n--- KEY NUMBERS ---")
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        f = ff5_res[k]
        print(f"  {k:24s}: NetS={s['net_sharpe']:+.3f}, GrsS={s['gross_sharpe']:+.3f}, TO={s['ann_turnover']:.1f}x, Vol={s['ann_vol']:.2%}, DD={s['max_drawdown']:.2%}, α={f['alpha_ann']:+.2%} ({f['alpha_t_nw']:+.2f})", flush=True)
    print(f"  D10-D1 2005-2017: {sp_p2['d10_d1_ann_ret']:+.2%} (S {sp_p2['d10_d1_sharpe']:+.2f}) | 2018-2023: {sp_p4['d10_d1_ann_ret']:+.2%} (S {sp_p4['d10_d1_sharpe']:+.2f})", flush=True)
    print(f"  IC Decay 2005-2017: {ic_dec_p2}", flush=True)
    print(f"  IC Decay 2018-2023: {ic_dec_p4}", flush=True)


if __name__ == "__main__":
    main()
