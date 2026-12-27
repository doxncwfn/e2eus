"""Exact 8h/24h perpetual backtest engine (price + funding + fees/impact + BTC/ETH alpha + DSR)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm, skew

from crypto.config import (
    BARS_PER_YEAR,
    DEFAULT_AUM,
    DEFAULT_ETA,
    DELIST_STRESS_PENALTY,
    MAX_GROSS_LEV,
    MAX_PARTICIPATION,
    SPREAD_FLOOR,
    TAKER_FEE,
    W_MAX,
)
from crypto.optimizer import (
    CryptoOptDiagnostics,
    CryptoReturnMatrix,
    build_neutrality_matrix,
    solve_crypto_bar,
)

EULER_GAMMA = 0.5772156649015329


def summarize_crypto_backtest(daily_df: pl.DataFrame, bars_per_year: float = BARS_PER_YEAR) -> dict[str, Any]:
    if len(daily_df) == 0:
        return {"n_bars": 0, "net_sharpe": 0.0, "gross_sharpe": 0.0, "ann_vol": 0.0, "max_drawdown": 0.0, "ann_turnover": 0.0, "cost_coverage": 0.0}
    gr = daily_df["gross_ret"].to_numpy()
    nr = daily_df["net_ret"].to_numpy()
    tc = daily_df["tc_cost"].to_numpy()
    to = daily_df["turnover"].to_numpy()
    ann = math.sqrt(bars_per_year)
    gsd = float(np.std(gr, ddof=1)) if len(gr) > 1 else 0.0
    nsd = float(np.std(nr, ddof=1)) if len(nr) > 1 else 0.0
    eq = np.cumprod(1.0 + nr)
    pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    mdd = float(np.min(eq / np.where(pk > 0.0, pk, 1.0) - 1.0))
    tot_to = float(np.sum(to))
    tot_gr = float(np.sum(gr))
    tot_tc = float(np.sum(tc))
    lin_tc_ann = float(daily_df["tc_lin_cost"].mean() * bars_per_year) if "tc_lin_cost" in daily_df.columns else 0.0
    imp_tc_ann = float(daily_df["tc_imp_cost"].mean() * bars_per_year) if "tc_imp_cost" in daily_df.columns else 0.0
    if "w_ic" in daily_df.columns:
        wic_arr = daily_df["w_ic"].to_numpy().astype(np.float64)
        wic_ok = np.isfinite(wic_arr)
        mean_w_ic = float(np.mean(wic_arr[wic_ok])) if np.any(wic_ok) else 0.0
    else:
        mean_w_ic = 0.0
    return {
        "n_bars": len(daily_df),
        "gross_sharpe": float(np.mean(gr) / gsd * ann) if gsd > 1e-12 else 0.0,
        "net_sharpe": float(np.mean(nr) / nsd * ann) if nsd > 1e-12 else 0.0,
        "gross_ann_ret": float(np.mean(gr) * bars_per_year),
        "net_ann_ret": float(np.mean(nr) * bars_per_year),
        "price_ann_ret": float(daily_df["price_pnl"].mean() * bars_per_year),
        "funding_ann_ret": float(daily_df["funding_pnl"].mean() * bars_per_year),
        "long_ann_ret": float(daily_df["long_pnl"].mean() * bars_per_year),
        "short_ann_ret": float(daily_df["short_pnl"].mean() * bars_per_year),
        "lin_tc_ann_ret": lin_tc_ann,
        "imp_tc_ann_ret": imp_tc_ann,
        "mean_w_ic": mean_w_ic,
        "ann_vol": float(nsd * ann),
        "max_drawdown": mdd,
        "ann_turnover": float(np.mean(to) * bars_per_year),
        "total_tc": tot_tc,
        "cost_coverage": (tot_gr / tot_tc) if tot_tc > 1e-12 else 0.0,
    }


def run_crypto_backtest(
    df_sig: pl.DataFrame,
    risk_matrix: CryptoReturnMatrix,
    eval_start: datetime,
    eval_end: datetime,
    lam: float = 2.0,
    rho: float = 5.0,
    aum: float = DEFAULT_AUM,
    fee_rate: float = TAKER_FEE,
    spread_floor: float = SPREAD_FLOOR,
    use_spread: bool = True,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    horizon: int = 3,
    w_max: float = W_MAX,
    max_gross_lev: float = MAX_GROSS_LEV,
    participation: float = MAX_PARTICIPATION,
    rebalance_every: int = 1,
    delist_penalty: float = DELIST_STRESS_PENALTY,
    initial_weights: dict[str, float] | None = None,
    opt_c: float = 1.0,
    funding_carry_mult: float = 0.0,
    df_mkt: pl.DataFrame | None = None,
    include_interbar_gap: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run closed-loop bar-by-bar conic optimization + exact perpetual price & funding accounting."""
    has_r_res = "r_res" in df_sig.columns
    sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "mu", "beta_btc_30d", "beta_eth_30d", "log_qvol_14d", "vol_14d",
        "quote_volume", "half_spread_est", "block_new_short",
    ]
    if has_r_res:
        sel.append("r_res")
    sub = df_sig.select(sel).sort(["bar_open_ts", "symbol"])
    all_ts = sub["bar_open_ts"].unique().sort().to_list()

    ts_arr = sub["bar_open_ts"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(len(sub))

    bar_slices: dict[datetime, pl.DataFrame] = {}
    for i in range(len(bounds) - 1):
        sl = sub.slice(bounds[i], bounds[i + 1] - bounds[i])
        bar_slices[sl["bar_open_ts"][0]] = sl

    # Combine full-panel execution market prices (avoid spurious delist penalties when held symbols leave can_open)
    mkt_src = df_mkt if df_mkt is not None else df_sig
    if df_mkt is None and "can_open" in df_sig.columns and len(df_sig) > 0 and bool(df_sig["can_open"].fill_null(False).all()):
        import warnings
        warnings.warn(
            "run_crypto_backtest called with can_open-only df_sig and no df_mkt; normal universe exits may be penalized as delistings.",
            RuntimeWarning,
            stacklevel=2,
        )
    mkt_cols = ["bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar"]
    mkt_sub = mkt_src.select(mkt_cols).sort(["bar_open_ts", "symbol"])
    mts_arr = mkt_sub["bar_open_ts"].to_numpy()
    mbounds = [0]
    if len(mkt_sub) > 1:
        mbounds.extend((np.flatnonzero(mts_arr[1:] != mts_arr[:-1]) + 1).tolist())
    mbounds.append(len(mkt_sub))
    mkt_slices: dict[datetime, pl.DataFrame] = {}
    for i in range(len(mbounds) - 1):
        sl = mkt_sub.slice(mbounds[i], mbounds[i + 1] - mbounds[i])
        mkt_slices[sl["bar_open_ts"][0]] = sl

    w_old: dict[str, float] = dict(initial_weights) if initial_weights else {}
    prev_close_map: dict[str, float] = {}
    last_attr: dict[str, tuple[float, float, float, float, float, float, bool]] = {}
    diag = CryptoOptDiagnostics()
    records: list[dict[str, Any]] = []
    step_count = 0

    for idx in range(len(all_ts) - 1):
        sig_ts = all_ts[idx]
        exec_ts = all_ts[idx + 1]
        if exec_ts < eval_start:
            continue
        if exec_ts > eval_end:
            break

        sig_sl = bar_slices.get(sig_ts)
        exec_sl = mkt_slices.get(exec_ts)
        if sig_sl is None or exec_sl is None:
            continue

        # Market lookup for execution bar [exec_ts, exec_ts+8h)
        mkt: dict[str, tuple[float, float, float, bool]] = {}
        e_syms = exec_sl["symbol"].to_list()
        e_o = exec_sl["open"].to_numpy()
        e_c = exec_sl["close"].to_numpy()
        e_f = exec_sl["funding_sum"].fill_null(0.0).to_numpy()
        e_tm = exec_sl["is_terminal_bar"].fill_null(False).to_numpy()
        for j, s in enumerate(e_syms):
            mkt[str(s)] = (float(e_o[j]), float(e_c[j]), float(e_f[j]), bool(e_tm[j]))

        # Decide whether to re-optimize this bar (supports 8h = 1, 24h = 3)
        do_opt = (step_count % int(rebalance_every)) == 0
        step_count += 1

        if do_opt:
            co = sig_sl.filter(pl.col("can_open"))
            s_open = [str(s) for s in co["symbol"].to_list()]
            n_open = len(s_open)
            mu_o = np.asarray(co["mu"].fill_null(0.0).to_numpy(), dtype=np.float64)
            if float(funding_carry_mult) > 0.0:
                f_sig = np.asarray(co["funding_sum"].fill_null(0.0).to_numpy(), dtype=np.float64)
                # Causal expected funding carry: funding_sum > 0 means long pays short
                mu_o = mu_o - float(funding_carry_mult) * float(horizon) * np.clip(f_sig, -0.01, 0.01)
            bb_o = np.asarray(co["beta_btc_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            be_o = np.asarray(co["beta_eth_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            lq_o = np.asarray(co["log_qvol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            vl_o = np.asarray(co["vol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            qv_o = np.asarray(co["quote_volume"].fill_null(0.0).to_numpy(), dtype=np.float64)
            hs_o = np.asarray(co["half_spread_est"].fill_null(spread_floor).to_numpy(), dtype=np.float64)
            sq_o = co["block_new_short"].fill_null(False).to_numpy().astype(bool)

            for j in range(n_open):
                last_attr[s_open[j]] = (float(bb_o[j]), float(be_o[j]), float(lq_o[j]), float(vl_o[j]), float(qv_o[j]), float(hs_o[j]), bool(sq_o[j]))

            open_set = set(s_open)
            exits = sorted(s for s, wv in w_old.items() if abs(wv) > 1e-12 and s not in open_set)
            n_ex = len(exits)
            if n_ex > 0:
                dflt = (np.nan, np.nan, np.nan, 0.03, 0.0, spread_floor, True)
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
            half_sp = np.maximum(hs_v, spread_floor) if use_spread else np.zeros_like(hs_v)
            c_lin = float(cost_mult) * (float(fee_rate) + half_sp)
            vl_safe = np.where(np.isfinite(vl_v) & (vl_v > 0.0), vl_v, 0.02)
            k_imp = np.where(
                np.isfinite(qv_v) & (qv_v > 0.0),
                float(cost_mult) * float(eta) * vl_safe * np.sqrt(float(aum) / np.maximum(qv_v, 1.0)),
                0.0,
            )

            b_mat, f_sh, d_sh = risk_matrix.compute_pca_risk(sig_ts, syms, horizon=horizon)
            x_z = build_neutrality_matrix(bb_v, be_v, lq_v, vl_v, co_m)
            sol = solve_crypto_bar(
                mu=mu_v, w_old=w_old_vec, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
                c_lin=c_lin, k_imp=k_imp, qvol_8h=qv_v, block_new_short=sq_v, exit_only=ex_m,
                lam=lam, rho=rho, aum=aum, participation=participation, w_max=w_max,
                max_gross_lev=max_gross_lev, horizon=horizon, opt_c=opt_c,
            )
            w_ic_bar = float("nan")
            if has_r_res and n_open >= 15:
                rr_o = np.asarray(co["r_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)
                wo_sub = sol.w[:n_open]
                ok_r = np.isfinite(rr_o)
                if int(np.sum(ok_r)) >= 15 and np.std(wo_sub[ok_r]) > 1e-12 and np.std(rr_o[ok_r]) > 1e-12:
                    w_ic_bar = float(np.corrcoef(wo_sub[ok_r], rr_o[ok_r])[0, 1])
            diag.n_solves += 1
            if sol.is_optimal:
                diag.n_optimal += 1
                diag.ex_ante_vols.append(sol.ex_ante_vol_ann)
                diag.max_exps.append(sol.max_exp)
            elif sol.is_inaccurate:
                diag.n_inaccurate += 1
                diag.ex_ante_vols.append(sol.ex_ante_vol_ann)
                diag.max_exps.append(sol.max_exp)
            else:
                diag.n_failed += 1
                if "infeasible" in sol.status.lower():
                    diag.n_infeasible += 1
            w_target = {syms[j]: float(sol.w[j]) for j in range(len(syms)) if abs(sol.w[j]) > 1e-12}
            cost_map = {syms[j]: (float(c_lin[j]), float(k_imp[j])) for j in range(len(syms))}
        else:
            w_target = w_old
            cost_map = {}
            w_ic_bar = float("nan")

        # Execute at open of exec_ts, hold across [exec_ts, exec_ts+8h) paying funding_sum
        all_names = set(w_old.keys()) | set(w_target.keys())
        tc_lin_tot = 0.0
        tc_imp_tot = 0.0
        tc_tot = 0.0
        to_tot = 0.0
        price_pnl = 0.0
        fund_pnl = 0.0
        long_pnl = 0.0
        short_pnl = 0.0
        w_next: dict[str, float] = {}
        gross_l = 0.0
        net_l = 0.0
        n_pos = 0

        # Update prev_close_map from signal bar market slice for inter-bar gap accounting
        if include_interbar_gap:
            ms_sig = mkt_slices.get(sig_ts)
            if ms_sig is not None:
                for sj, cj in zip(ms_sig["symbol"].to_list(), ms_sig["close"].to_numpy()):
                    if np.isfinite(cj) and cj > 0.0:
                        prev_close_map[str(sj)] = float(cj)

        for s in all_names:
            wo = w_old.get(s, 0.0)
            wt = w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    # Vanished / halted symbol: charge forced-liquidation penalty and drop position
                    p_val = -abs(wo) * float(delist_penalty)
                    price_pnl += p_val
                    if wo > 0:
                        long_pnl += p_val
                    else:
                        short_pnl += p_val
                continue
            o_px, c_px, f_sum, is_term = info
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px) and c_px > 0.0):
                continue

            # Inter-bar gap close(t) -> open(t+1) applied strictly to carried position w_old
            if include_interbar_gap and abs(wo) > 1e-12:
                pc = prev_close_map.get(s)
                if pc is not None and np.isfinite(pc) and pc > 0.0:
                    g_val = wo * (o_px / pc - 1.0)
                    price_pnl += g_val
                    if wo > 0:
                        long_pnl += g_val
                    else:
                        short_pnl += g_val

            dw = wt - wo
            if abs(dw) > 1e-12:
                adw = abs(dw)
                to_tot += adw
                ci, ki = cost_map.get(s, (float(cost_mult) * (fee_rate + (spread_floor if use_spread else 0.0)), 0.0))
                cl = ci * adw
                kim = ki * (adw ** 1.5)
                tc_lin_tot += cl
                tc_imp_tot += kim
                tc_tot += cl + kim

            if is_term:
                # Symmetric forced-liquidation penalty for both longs AND shorts (never reward shorts!)
                r_p = c_px / o_px - 1.0
                p_val = wt * r_p - abs(wt) * float(delist_penalty)
                f_val = -wt * f_sum
                price_pnl += p_val
                fund_pnl += f_val
                if wt > 0:
                    long_pnl += p_val + f_val
                elif wt < 0:
                    short_pnl += p_val + f_val
                continue

            r_p = c_px / o_px - 1.0
            p_val = wt * r_p
            f_val = -wt * f_sum
            price_pnl += p_val
            fund_pnl += f_val
            if wt > 0:
                long_pnl += p_val + f_val
            elif wt < 0:
                short_pnl += p_val + f_val
            if abs(wt) > 1e-12:
                gross_l += abs(wt)
                net_l += wt
                n_pos += 1
                w_next[s] = wt

        # Drift weights by bar return
        denom = 1.0 + price_pnl + fund_pnl - tc_tot
        if abs(denom) < 1e-12:
            denom = 1e-12
        w_old = {}
        for s, wp in w_next.items():
            o_px, c_px, f_sum, _ = mkt[s]
            r_bar = (c_px / o_px - 1.0) - f_sum
            wn = wp * (1.0 + r_bar) / denom
            if abs(wn) > 1e-12:
                w_old[s] = wn

        gr = price_pnl + fund_pnl
        records.append({
            "bar_open_ts": exec_ts,
            "gross_ret": float(gr),
            "net_ret": float(gr - tc_tot),
            "price_pnl": float(price_pnl),
            "funding_pnl": float(fund_pnl),
            "long_pnl": float(long_pnl),
            "short_pnl": float(short_pnl),
            "tc_cost": float(tc_tot),
            "tc_lin_cost": float(tc_lin_tot),
            "tc_imp_cost": float(tc_imp_tot),
            "turnover": float(to_tot),
            "gross_leverage": float(gross_l),
            "net_leverage": float(net_l),
            "n_positions": int(n_pos),
            "w_ic": float(w_ic_bar),
        })

    out_df = pl.DataFrame(records).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    summ = summarize_crypto_backtest(out_df)
    summ["diagnostics"] = diag.to_dict()
    return out_df, summ


def btc_eth_regression(bar_df: pl.DataFrame, bench_df: pl.DataFrame, lags: int = 12) -> dict[str, Any]:
    """Regress strategy net returns on BTC & ETH bar returns with Newey-West SE."""
    j = (
        bar_df.select([pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")), "net_ret"])
        .join(bench_df.with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC"))), on="bar_open_ts", how="inner")
        .sort("bar_open_ts")
    )
    y = j["net_ret"].to_numpy().astype(np.float64)
    x_raw = np.column_stack([j["btc_ret"].to_numpy().astype(np.float64), j["eth_ret"].to_numpy().astype(np.float64)])
    ok = np.isfinite(y) & np.all(np.isfinite(x_raw), axis=1)
    y, x_raw = y[ok], x_raw[ok]
    n = len(y)
    if n < 20:
        return {"alpha_ann": 0.0, "alpha_t_nw": 0.0, "beta_btc": 0.0, "beta_eth": 0.0, "r2": 0.0}
    x = np.column_stack([np.ones(n), x_raw])
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    ydm = y - np.mean(y)
    r2 = float(1.0 - np.dot(resid, resid) / np.dot(ydm, ydm)) if np.dot(ydm, ydm) > 1e-18 else 0.0
    xe = x * resid[:, None]
    s_mat = xe.T @ xe
    ml = min(lags, n - 1)
    for lag in range(1, ml + 1):
        w = 1.0 - float(lag) / float(ml + 1)
        g = xe[lag:].T @ xe[:-lag]
        s_mat += w * (g + g.T)
    xtxi = np.linalg.inv(x.T @ x)
    cov = xtxi @ s_mat @ xtxi
    se = np.sqrt(np.maximum(np.diag(cov), 1e-24))
    t = beta / se
    return {
        "n_obs": int(n),
        "alpha_ann": float(beta[0] * BARS_PER_YEAR),
        "alpha_t_nw": float(t[0]),
        "beta_btc": float(beta[1]),
        "beta_eth": float(beta[2]),
        "r2": r2,
    }


def compute_crypto_dsr(ret: np.ndarray, n_trials: int, var_per_bar: float) -> dict[str, Any]:
    r = ret[np.isfinite(ret)]
    t = len(r)
    sd = float(np.std(r, ddof=1)) if t > 1 else 0.0
    sr = float(np.mean(r) / sd) if sd > 1e-12 else 0.0
    g3 = float(skew(r, bias=False)) if t > 2 else 0.0
    k4 = float(kurtosis(r, fisher=False, bias=False)) if t > 3 else 3.0
    n = max(2, int(n_trials))
    sr0 = math.sqrt(max(var_per_bar, 0.0)) * (
        (1.0 - EULER_GAMMA) * float(norm.ppf(1.0 - 1.0 / n))
        + EULER_GAMMA * float(norm.ppf(1.0 - 1.0 / (n * math.e)))
    )
    denom = math.sqrt(max(1.0 - g3 * sr + ((k4 - 1.0) / 4.0) * (sr ** 2), 1e-12))
    z = (sr - sr0) * math.sqrt(max(t - 1, 1)) / denom
    ann = math.sqrt(BARS_PER_YEAR)
    return {
        "n_obs": int(t),
        "n_trials": int(n_trials),
        "sr_ann": sr * ann,
        "sr0_ann": sr0 * ann,
        "z_stat": float(z),
        "dsr": float(norm.cdf(z)),
    }
