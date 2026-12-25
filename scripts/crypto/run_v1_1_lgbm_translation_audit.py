"""Zero-trial read-only translation audit on lgbm_huber_all_h3 (Dev 2021–2025H1, Vault strictly locked)."""

from __future__ import annotations

import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from crypto.backtest import run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import smooth_signal_ema_causal
from crypto.config import (
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_START,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
)
from crypto.loader import assert_vault_locked
from crypto.optimizer import CryptoReturnMatrix, build_neutrality_matrix, solve_crypto_bar
from crypto.signals import compute_bar_ic_metrics
from e2eus.gates import newey_west_t_stat

EX21_START = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)
V11_LAM = 4.0
V11_RHO = 5.0
V11_W_MAX = 0.03


def _ext(sub: pl.DataFrame) -> dict[str, Any]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def _worst_dd_window(ddf: pl.DataFrame) -> tuple[datetime, datetime, float]:
    ts = ddf["bar_open_ts"].to_list()
    nr = ddf["net_ret"].to_numpy()
    eq = np.cumprod(1.0 + nr)
    peak = -1.0
    peak_i = 0
    best_dd = 0.0
    best_pair = (ts[0], ts[0])
    for i, e in enumerate(eq):
        if e >= peak:
            peak = e
            peak_i = i
        dd = e / peak - 1.0 if peak > 0 else 0.0
        if dd < best_dd:
            best_dd = dd
            best_pair = (ts[peak_i], ts[i])
    return best_pair[0], best_pair[1], float(best_dd)


def _sim_heuristic(
    df_sig: pl.DataFrame,
    z_col: str,
    mode: str,  # "q5_q1", "cont_z", "vol_scaled"
    eval_start: datetime = EX21_START,
    eval_end: datetime = DEV_END,
    w_max: float = V11_W_MAX,
    target_gross: float = 2.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Simulate heuristic weights on exact open[t+1]->close[t+1] + funding + terminal accounting."""
    sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", z_col, "beta_btc_30d", "beta_eth_30d", "vol_14d", "half_spread_est",
    ]
    sub = df_sig.select(sel).sort(["bar_open_ts", "symbol"])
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
    records: list[dict[str, Any]] = []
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

        co = sig_sl.filter(pl.col("can_open") & pl.col(z_col).is_not_null() & pl.col(z_col).is_finite())
        n = len(co)
        w_target: dict[str, float] = {}
        if n >= 15:
            syms = [str(s) for s in co["symbol"].to_list()]
            zv = co[z_col].to_numpy().astype(np.float64)
            if mode == "q5_q1":
                order = np.argsort(zv)
                k5 = max(1, n // 5)
                wt = np.zeros(n, dtype=np.float64)
                wt[order[-k5:]] = (target_gross * 0.5) / float(k5)
                wt[order[:k5]] = -(target_gross * 0.5) / float(k5)
            else:
                bb = np.asarray(co["beta_btc_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
                be = np.asarray(co["beta_eth_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
                bb = np.where(np.isfinite(bb), bb, np.nanmedian(bb) if np.any(np.isfinite(bb)) else 1.0)
                be = np.where(np.isfinite(be), be, np.nanmedian(be) if np.any(np.isfinite(be)) else 1.0)
                raw = zv.copy()
                if mode == "vol_scaled":
                    vl = np.asarray(co["vol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
                    med_v = float(np.nanmedian(vl[vl > 0])) if np.any(vl > 0) else 0.02
                    vl = np.where(np.isfinite(vl) & (vl > 1e-4), vl, med_v)
                    raw = zv / vl
                x = np.column_stack([np.ones(n), bb, be])
                beta, _, _, _ = np.linalg.lstsq(x, raw, rcond=None)
                wt = raw - x @ beta
                l1 = float(np.sum(np.abs(wt)))
                if l1 > 1e-12:
                    wt = wt * (target_gross / l1)
                wt = np.clip(wt, -w_max, w_max)
                # Re-center dollar neutrality after clipping (keep <= w_max)
                wt = wt - np.mean(wt)
                wt = np.clip(wt, -w_max, w_max)
            w_target = {syms[j]: float(wt[j]) for j in range(n) if abs(wt[j]) > 1e-12}

        mkt = {
            str(s): (float(o), float(c), float(f), bool(tm), float(hs))
            for s, o, c, f, tm, hs in zip(
                exec_sl["symbol"].to_list(),
                exec_sl["open"].to_numpy(),
                exec_sl["close"].to_numpy(),
                exec_sl["funding_sum"].fill_null(0.0).to_numpy(),
                exec_sl["is_terminal_bar"].fill_null(False).to_numpy(),
                exec_sl["half_spread_est"].fill_null(SPREAD_FLOOR).to_numpy(),
            )
        }
        price_pnl = fund_pnl = long_pnl = short_pnl = tc_tot = to_tot = gross_l = net_l = 0.0
        w_next: dict[str, float] = {}
        for s in set(w_old) | set(w_target):
            wo, wt_s = w_old.get(s, 0.0), w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    pv = -abs(wo) * 0.005
                    price_pnl += pv
                    if wo > 0:
                        long_pnl += pv
                    else:
                        short_pnl += pv
                continue
            o_px, c_px, f_sum, is_term, hs = info
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px) and c_px > 0.0):
                continue
            adw = abs(wt_s - wo)
            if adw > 1e-12:
                to_tot += adw
                tc_tot += (TAKER_FEE + max(hs, SPREAD_FLOOR)) * adw
            r_p = ((c_px * 0.995) / o_px - 1.0) if is_term else (c_px / o_px - 1.0)
            pv = wt_s * r_p
            fv = -wt_s * f_sum
            price_pnl += pv
            fund_pnl += fv
            if wt_s > 0:
                long_pnl += pv + fv
            elif wt_s < 0:
                short_pnl += pv + fv
            if abs(wt_s) > 1e-12:
                gross_l += abs(wt_s)
                net_l += wt_s
                if not is_term:
                    w_next[s] = wt_s

        gr = price_pnl + fund_pnl
        denom = max(1e-12, 1.0 + gr)
        w_old = {s: wp * (1.0 + ((mkt[s][1] / mkt[s][0] - 1.0) - mkt[s][2])) / denom for s, wp in w_next.items()}
        records.append({
            "bar_open_ts": exec_ts,
            "gross_ret": float(gr),
            "net_ret": float(gr - tc_tot),
            "price_pnl": float(price_pnl),
            "funding_pnl": float(fund_pnl),
            "long_pnl": float(long_pnl),
            "short_pnl": float(short_pnl),
            "tc_cost": float(tc_tot),
            "turnover": float(to_tot),
            "gross_leverage": float(gross_l),
            "net_leverage": float(net_l),
            "n_positions": int(len(w_target)),
        })

    out = pl.DataFrame(records).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    return out, _ext(out)


def _replay_clarabel_attr(args: tuple[str, str, str, float, datetime, datetime]) -> tuple[str, dict[str, Any]]:
    """Replay Clarabel run capturing Ex-2021 detractors, DD window, 2025H1, liquidity tiers, |mu|>c_i, w* IC."""
    key, cal_path, rm_path, aum, dd_start, dd_end = args
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    df_sig = pl.read_parquet(cal_path)
    df_rm = pl.read_parquet(rm_path)
    df_h3 = pl.read_parquet(str(CACHE_DIR / "dev_panel_h3_clean.parquet"), columns=["bar_open_ts", "symbol", "adv_rank", "r_res"])
    assert_vault_locked(df_sig, "bar_open_ts")
    assert_vault_locked(df_rm, "bar_open_ts")
    assert_vault_locked(df_h3, "bar_open_ts")
    rm = CryptoReturnMatrix(df_rm)

    sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "mu", "beta_btc_30d", "beta_eth_30d", "log_qvol_14d", "vol_14d",
        "quote_volume", "half_spread_est", "block_new_short",
    ]
    sub = df_sig.select(sel).join(df_h3, on=["bar_open_ts", "symbol"], how="left").sort(["bar_open_ts", "symbol"])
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
    sym_ex21: dict[str, list[float]] = {}  # [tot, long, short, tc, bars]
    sym_dd: dict[str, float] = {}
    sym_25: dict[str, float] = {}
    tiers: dict[str, list[float]] = {"top20": [0.0, 0.0, 0.0, 0.0], "mid21_78": [0.0, 0.0, 0.0, 0.0]}  # [gross, tc, net, sum_abs_w]
    n_mu_gt_c = 0
    n_mu_tot = 0
    w_ics: list[float] = []
    gross_levs: list[float] = []
    ex21_records: list[dict[str, float]] = []
    all_records: list[dict[str, float]] = []

    for idx in range(len(all_ts) - 1):
        sig_ts, exec_ts = all_ts[idx], all_ts[idx + 1]
        if exec_ts < DEV_START:
            continue
        if exec_ts > DEV_END:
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
        rk_o = np.asarray(co["adv_rank"].fill_null(999).to_numpy(), dtype=np.int64)
        rr_o = np.asarray(co["r_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)

        rank_map = {s_open[j]: int(rk_o[j]) for j in range(n_open)}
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
        k_imp = np.where(np.isfinite(qv_v) & (qv_v > 0.0), 0.5 * vl_safe * np.sqrt(aum / np.maximum(qv_v, 1.0)), 0.0)
        b_mat, f_sh, d_sh = rm.compute_pca_risk(sig_ts, syms, horizon=3)
        x_z = build_neutrality_matrix(bb_v, be_v, lq_v, vl_v, co_m)
        sol = solve_crypto_bar(
            mu=mu_v, w_old=w_old_vec, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
            c_lin=c_lin, k_imp=k_imp, qvol_8h=qv_v, block_new_short=sq_v, exit_only=ex_m,
            lam=V11_LAM, rho=V11_RHO, aum=aum, w_max=V11_W_MAX, horizon=3,
        )
        w_target = {syms[j]: float(sol.w[j]) for j in range(len(syms)) if abs(sol.w[j]) > 1e-12}
        cost_map = {syms[j]: (float(c_lin[j]), float(k_imp[j])) for j in range(len(syms))}

        is_ex21 = exec_ts >= EX21_START
        is_dd = (dd_start <= exec_ts <= dd_end)
        is_25 = exec_ts.year == 2025
        if is_ex21 and n_open >= 15:
            n_mu_gt_c += int(np.sum(np.abs(mu_o) > (TAKER_FEE + np.maximum(hs_o, SPREAD_FLOOR))))
            n_mu_tot += n_open
            wo_sub = sol.w[:n_open]
            ok_r = np.isfinite(rr_o)
            if int(np.sum(ok_r)) >= 15 and np.std(wo_sub[ok_r]) > 1e-12 and np.std(rr_o[ok_r]) > 1e-12:
                w_ics.append(float(np.corrcoef(wo_sub[ok_r], rr_o[ok_r])[0, 1]))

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
        price_bar = fund_bar = tc_bar = gl_bar = 0.0
        w_next: dict[str, float] = {}
        for s in set(w_old) | set(w_target):
            wo, wt_s = w_old.get(s, 0.0), w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    pv = -abs(wo) * 0.005
                    price_bar += pv
                    if is_ex21:
                        rec = sym_ex21.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0])
                        rec[0] += pv
                        rec[1 if wo > 0 else 2] += pv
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
            r_p = ((c_px * 0.995) / o_px - 1.0) if is_term else (c_px / o_px - 1.0)
            pv = wt_s * r_p
            fv = -wt_s * f_sum
            tot = pv + fv
            price_bar += pv
            fund_bar += fv
            if is_ex21:
                if abs(wt_s) > 1e-12 or tc_s > 0.0:
                    rec = sym_ex21.setdefault(s, [0.0, 0.0, 0.0, 0.0, 0.0])
                    rec[0] += tot
                    rec[1 if wt_s > 0 else 2] += tot
                    rec[3] += tc_s
                    if abs(wt_s) > 1e-12:
                        rec[4] += 1.0
                    tk = "top20" if rank_map.get(s, 999) <= 20 else "mid21_78"
                    tiers[tk][0] += tot
                    tiers[tk][1] += tc_s
                    tiers[tk][2] += tot - tc_s
                    tiers[tk][3] += abs(wt_s)
                if is_dd and abs(wt_s) > 1e-12:
                    sym_dd[s] = sym_dd.get(s, 0.0) + tot
                if is_25 and abs(wt_s) > 1e-12:
                    sym_25[s] = sym_25.get(s, 0.0) + tot
            if abs(wt_s) > 1e-12:
                gl_bar += abs(wt_s)
                if not is_term:
                    w_next[s] = wt_s

        gr = price_bar + fund_bar
        nr = gr - tc_bar
        all_records.append({"gross_ret": gr, "net_ret": nr})
        if is_ex21:
            gross_levs.append(gl_bar)
            ex21_records.append({"gross_ret": gr, "net_ret": nr})
        denom = max(1e-12, 1.0 + nr)
        w_old = {s: wp * (1.0 + ((mkt[s][1] / mkt[s][0] - 1.0) - mkt[s][2])) / denom for s, wp in w_next.items()}

    nr_all = np.array([r["net_ret"] for r in all_records])
    sr_all = float(np.mean(nr_all) / np.std(nr_all, ddof=1) * math.sqrt(BARS_PER_YEAR))
    nr_ex = np.array([r["net_ret"] for r in ex21_records])
    gr_ex = np.array([r["gross_ret"] for r in ex21_records])
    n_ex_bars = len(ex21_records)
    ann_f = BARS_PER_YEAR / float(n_ex_bars)
    return key, {
        "full_net_sharpe": sr_all,
        "ex21_net_sharpe": float(np.mean(nr_ex) / np.std(nr_ex, ddof=1) * math.sqrt(BARS_PER_YEAR)),
        "ex21_gross_sharpe": float(np.mean(gr_ex) / np.std(gr_ex, ddof=1) * math.sqrt(BARS_PER_YEAR)),
        "mean_gross_lev": float(np.mean(gross_levs)),
        "pct_mu_gt_c": float(100.0 * n_mu_gt_c / max(1, n_mu_tot)),
        "mean_w_ic": float(np.mean(w_ics)) if w_ics else 0.0,
        "tiers": {
            tk: {
                "gross_ann": v[0] * ann_f,
                "tc_ann": v[1] * ann_f,
                "net_ann": v[2] * ann_f,
                "avg_gross_w": v[3] / float(n_ex_bars),
            }
            for tk, v in tiers.items()
        },
        "top10_ex21": sorted(sym_ex21.items(), key=lambda kv: kv[1][0])[:10],
        "top10_dd": sorted(sym_dd.items(), key=lambda kv: kv[1])[:10],
        "top10_25": sorted(sym_25.items(), key=lambda kv: kv[1])[:10],
    }


def main() -> None:
    t0 = time.perf_counter()
    daily_v11 = pl.read_parquet(str(REPORTS_DIR / "artifacts_v1_1" / "daily_pnl.parquet"))
    df_lgb = pl.read_parquet(str(CACHE_DIR / "phase2_preds_clean" / "oos_lgbm_huber_all_h3.parquet"))
    cal_path = str(CACHE_DIR / "cal_v1_1_lgbm_h3_rankmad.parquet")
    rm_path = str(CACHE_DIR / "dev_ret_mat_clean.parquet")
    df_cal = pl.read_parquet(cal_path)
    df_rm = pl.read_parquet(rm_path)
    for d in (daily_v11, df_lgb, df_cal, df_rm):
        assert_vault_locked(d, "bar_open_ts")

    # =========================================================================
    # Diagnostic 1: Yearly & Leg Attribution + 2025H1 Monthly
    # =========================================================================
    yr_rows: list[str] = []
    for sc in ("lgbm_h3_8h_5bps", "lgbm_h3_aum1m"):
        sdf = daily_v11.filter(pl.col("scenario") == sc).sort("bar_open_ts")
        for lbl, filt in [
            ("2021", pl.col("bar_open_ts").dt.year() == 2021),
            ("2022", pl.col("bar_open_ts").dt.year() == 2022),
            ("2023", pl.col("bar_open_ts").dt.year() == 2023),
            ("2024", pl.col("bar_open_ts").dt.year() == 2024),
            ("2025H1", pl.col("bar_open_ts").dt.year() == 2025),
            ("Ex-2021", pl.col("bar_open_ts").dt.year() >= 2022),
            ("Full", pl.lit(True)),
        ]:
            m = _ext(sdf.filter(filt))
            yr_rows.append(
                f"| `{sc}` | {lbl} | {m['net_sharpe']:+.3f} | {m['gross_sharpe']:+.3f} | {m['net_ann_ret']:+.1%} "
                f"| {m['ann_vol']:.1%} | {m['max_drawdown']:.1%} | {m['dd_vol']:.2f} | {m['ann_turnover']:.1f}x "
                f"| {m['cost_coverage']:.2f}x | {m['long_ann_ret']:+.1%} / {m['short_ann_ret']:+.1%} |"
            )

    sdf_100k = daily_v11.filter(pl.col("scenario") == "lgbm_h3_8h_5bps").sort("bar_open_ts")
    dd_s, dd_e, dd_val = _worst_dd_window(sdf_100k.filter(pl.col("bar_open_ts") >= EX21_START))
    print(f"Worst Ex-2021 DD window (lgbm_h3_8h_5bps): {dd_s} .. {dd_e} ({dd_val:.2%})", flush=True)

    # 2025H1 monthly table
    m25_rows: list[str] = []
    for mo in range(1, 7):
        sig_m = df_lgb.filter((pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.month() == mo))
        pnl_m = sdf_100k.filter((pl.col("bar_open_ts").dt.year() == 2025) & (pl.col("bar_open_ts").dt.month() == mo))
        ic = compute_bar_ic_metrics(sig_m, "z_std", "r_res", "can_open")
        q_sd = float(np.std(ic["q5_q1"], ddof=1)) if len(ic["q5_q1"]) > 1 else 0.0
        q_sr = (ic["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / 3.0)) if q_sd > 1e-12 else 0.0
        pm = _ext(pnl_m)
        m25_rows.append(
            f"| 2025-{mo:02d} | {ic['mean_sp']:+.5f} | {ic['mean_pe']:+.5f} | {q_sr:+.2f} "
            f"| {pm['net_sharpe']:+.2f} | {pm['net_ann_ret']:+.1%} | {pm['max_drawdown']:.1%} | {pm['long_ann_ret']:+.1%} / {pm['short_ann_ret']:+.1%} |"
        )

    # Replay $100k and $1M in parallel for exact attribution
    print("Replaying lgbm_h3_8h_5bps ($100k) and lgbm_h3_aum1m ($1M) for attribution...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rep = dict(pool.map(_replay_clarabel_attr, [
            ("100k", cal_path, rm_path, DEFAULT_AUM, dd_s, dd_e),
            ("1m", cal_path, rm_path, 1_000_000.0, dd_s, dd_e),
        ]))

    # Assert exact match against artifacts_v1_1/daily_pnl.parquet
    for key, sc in (("100k", "lgbm_h3_8h_5bps"), ("1m", "lgbm_h3_aum1m")):
        ref_sr = _ext(daily_v11.filter(pl.col("scenario") == sc))["net_sharpe"]
        diff = abs(rep[key]["full_net_sharpe"] - ref_sr)
        print(f"  Replay check {sc}: replay={rep[key]['full_net_sharpe']:+.4f} vs artifact={ref_sr:+.4f} (diff={diff:.6f})", flush=True)
        assert diff <= 0.01, f"Replay mismatch on {sc}: {diff}"

    # =========================================================================
    # Diagnostic 2: 5-Step Ex-2021 Gross & Net Sharpe Waterfall
    # =========================================================================
    print("Computing 5-step Ex-2021 Gross & Net Sharpe waterfall...", flush=True)
    df_lgb_ema = smooth_signal_ema_causal(df_lgb, "z_std", "z_ema", "can_open", span=3, max_gap_bars=3, clip=3.5)

    _, w_a = _sim_heuristic(df_lgb, "z_std", "q5_q1")
    _, w_a2 = _sim_heuristic(df_lgb_ema, "z_ema", "q5_q1")
    _, w_b = _sim_heuristic(df_lgb, "z_std", "cont_z")
    _, w_c = _sim_heuristic(df_lgb, "z_std", "vol_scaled")

    # Step D: Clarabel frictionless (c_lin=0, k_imp=0, lam=4.0, w_max=0.03, rho=5.0, Rank-IC x MAD)
    rm = CryptoReturnMatrix(df_rm)
    ddf_d, _ = run_crypto_backtest(
        df_sig=df_cal, risk_matrix=rm, eval_start=EX21_START, eval_end=DEV_END,
        lam=V11_LAM, rho=V11_RHO, aum=DEFAULT_AUM, fee_rate=0.0, spread_floor=0.0,
        use_spread=False, eta=0.0, cost_mult=1.0, horizon=3, w_max=V11_W_MAX, rebalance_every=1,
    )
    # Apply ex-post 6 bps (5 bps taker + 1 bps floor) linear fee to see frictionless churn drag
    ddf_d_exp = ddf_d.with_columns((pl.col("gross_ret") - 0.0006 * pl.col("turnover")).alias("net_ret"))
    w_d = _ext(ddf_d_exp)
    w_d["gross_sharpe"] = _ext(ddf_d)["gross_sharpe"]
    w_d["net_sharpe"] = _ext(ddf_d_exp)["net_sharpe"]

    # Step E: actual artifacts Ex-2021
    w_e100 = _ext(daily_v11.filter((pl.col("scenario") == "lgbm_h3_8h_5bps") & (pl.col("bar_open_ts") >= EX21_START)))
    w_e1m = _ext(daily_v11.filter((pl.col("scenario") == "lgbm_h3_aum1m") & (pl.col("bar_open_ts") >= EX21_START)))

    # Also compute exact Phase 2 non-overlapping Q5-Q1 H=3 baseline check for reference
    ic_ex = compute_bar_ic_metrics(df_lgb.filter(pl.col("bar_open_ts") >= EX21_START), "z_std", "r_res", "can_open")
    q_sd = float(np.std(ic_ex["q5_q1"], ddof=1))
    p2_q_sr = float(ic_ex["mean_q5_q1"] / q_sd * math.sqrt(BARS_PER_YEAR / 3.0))

    wf_items = [
        ("Phase 2 ref: `Q5–Q1` `H=3` `r_res`", p2_q_sr, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")),
        ("Step A: `Q5–Q1` EW (`8h` rebal, raw `z_std`)", w_a["gross_sharpe"], w_a["net_sharpe"], w_a["ann_vol"], w_a["max_drawdown"], w_a["dd_vol"], w_a["ann_turnover"]),
        ("Step A2: `Q5–Q1` EW (`8h` rebal, `3-bar EMA`)", w_a2["gross_sharpe"], w_a2["net_sharpe"], w_a2["ann_vol"], w_a2["max_drawdown"], w_a2["dd_vol"], w_a2["ann_turnover"]),
        ("Step B: Continuous `z_std` EW (`[1,β_BTC,β_ETH]` neut, `3%` cap)", w_b["gross_sharpe"], w_b["net_sharpe"], w_b["ann_vol"], w_b["max_drawdown"], w_b["dd_vol"], w_b["ann_turnover"]),
        ("Step C: Vol-scaled `z_std / vol_14d` (`[1,β]` neut, `3%` cap)", w_c["gross_sharpe"], w_c["net_sharpe"], w_c["ann_vol"], w_c["max_drawdown"], w_c["dd_vol"], w_c["ann_turnover"]),
        ("Step D: Clarabel frictionless (`c=0, k=0, lam=4, 3%` cap)", w_d["gross_sharpe"], w_d["net_sharpe"], w_d["ann_vol"], w_d["max_drawdown"], w_d["dd_vol"], w_d["ann_turnover"]),
        ("Step E1: Actual `lgbm_h3_8h_5bps` (`$100k`)", w_e100["gross_sharpe"], w_e100["net_sharpe"], w_e100["ann_vol"], w_e100["max_drawdown"], w_e100["dd_vol"], w_e100["ann_turnover"]),
        ("Step E2: Actual `lgbm_h3_aum1m` (`$1M`)", w_e1m["gross_sharpe"], w_e1m["net_sharpe"], w_e1m["ann_vol"], w_e1m["max_drawdown"], w_e1m["dd_vol"], w_e1m["ann_turnover"]),
    ]

    # Build Markdown report
    def _fmt(v: float, fmt: str) -> str:
        return "—" if not math.isfinite(v) else format(v, fmt)

    lines = [
        "# Crypto `v1.1` Zero-Trial Read-Only Translation Audit: `lgbm_huber_all_h3` (`Dev 2021–2025H1`, Vault Locked)",
        "",
        "> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).",
        "> **Zero Trials:** Read-only diagnostic; `docs/reports/crypto/trials.jsonl` untouched (`506` lines).",
        f"> **One-Sentence Root Cause:** *(see Section 4 after waterfall numbers)*",
        "",
        "## 1. Year-by-Year & Leg Attribution (`lgbm_h3_8h_5bps` & `lgbm_h3_aum1m`)",
        "",
        "| Scenario | Window | Net S | Grs S | Net Ann | Vol | Max DD | DD/Vol | Ann TO | Cov | Long / Short Gross Ann |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *yr_rows,
        "",
        "## 2. `2025H1` Monthly Breakdown (`lgbm_huber_all_h3` & `lgbm_h3_8h_5bps`)",
        "",
        "| Month | SpIC | PeIC | Q5–Q1 S | Net S | Net Ann | Max DD | Long / Short Gross Ann |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        *m25_rows,
        "",
        "## 3. Ex-2021 Gross & Net Sharpe Waterfall (`2022-01..2025-06`, `lgbm_huber_all_h3`)",
        "",
        "| Step | Gross S | Net S (`5bps`+sp) | Vol | Max DD | DD/Vol | Ann TO |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, gs, ns, vol, mdd, ddv, to in wf_items:
        lines.append(f"| {name} | {_fmt(gs, '+.3f')} | {_fmt(ns, '+.3f')} | {_fmt(vol, '.1%')} | {_fmt(mdd, '.1%')} | {_fmt(ddv, '.2f')} | {_fmt(to, '.1f')}x |")

    lines.extend([
        "",
        f"## 4. Optimizer Diagnostics & Liquidity-Tier Attribution (`Ex-2021`, `$100k` vs `$1M`)",
        "",
        "| AUM | Avg Gross Lev | `% (bar,sym) |mu| > c_i` | Mean `w*` Realized IC (`r_res_3`) | Top-20 Gross / TC / Net Ann (Avg W) | Rank 21–78 Gross / TC / Net Ann (Avg W) |",
        "|---|---:|---:|---:|---|---|",
    ])
    for key, lbl in (("100k", "`$100k` (`lgbm_h3_8h_5bps`)"), ("1m", "`$1M` (`lgbm_h3_aum1m`)")):
        d = rep[key]
        t20, tm = d["tiers"]["top20"], d["tiers"]["mid21_78"]
        lines.append(
            f"| {lbl} | {d['mean_gross_lev']:.2f} | {d['pct_mu_gt_c']:.1f}% | {d['mean_w_ic']:+.5f} "
            f"| {t20['gross_ann']:+.1%} / {t20['tc_ann']:.1%} / {t20['net_ann']:+.1%} ({t20['avg_gross_w']:.2f}) "
            f"| {tm['gross_ann']:+.1%} / {tm['tc_ann']:.1%} / {tm['net_ann']:+.1%} ({tm['avg_gross_w']:.2f}) |"
        )

    lines.extend([
        "",
        "## 5. Top-10 Worst Single-Symbol Detractors (`lgbm_h3_8h_5bps`, `$100k`)",
        "",
        "### Ex-2021 Full (`2022–2025H1`)",
        "| Rank | Symbol | Total Gross | Long | Short | TC | Bars |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for i, (s, v) in enumerate(rep["100k"]["top10_ex21"], start=1):
        lines.append(f"| {i} | `{s}` | {v[0]:+.2%} | {v[1]:+.2%} | {v[2]:+.2%} | {v[3]:.2%} | {int(v[4])} |")

    lines.extend([
        "",
        f"### Worst Ex-2021 Drawdown Window (`{dd_s}` .. `{dd_e}`, `{dd_val:.2%}`)",
        "| Rank | Symbol | Total Gross |",
        "|---:|---|---:|",
    ])
    for i, (s, v) in enumerate(rep["100k"]["top10_dd"], start=1):
        lines.append(f"| {i} | `{s}` | {v:+.2%} |")

    lines.extend([
        "",
        "### `2025H1` Only",
        "| Rank | Symbol | Total Gross |",
        "|---:|---|---:|",
    ])
    for i, (s, v) in enumerate(rep["100k"]["top10_25"], start=1):
        lines.append(f"| {i} | `{s}` | {v:+.2%} |")

    lines.append(f"\nElapsed: `{time.perf_counter()-t0:.1f}s`.")
    out_md = REPORTS_DIR / "v1_1_lgbm_translation_audit.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
