"""Crypto Perps v2.0 asymmetric conic optimizer & clean slow-cadence backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cvxpy as cp
import numpy as np
import polars as pl

from crypto.config import (
    BARS_PER_YEAR,
    DEFAULT_AUM,
    DEFAULT_ETA,
    DELIST_STRESS_PENALTY,
    MAX_PARTICIPATION,
    SPREAD_FLOOR,
    TAKER_FEE,
)
from crypto.optimizer import CryptoReturnMatrix
from crypto.v2_pipeline import CORE_MAJORS


def build_v2_neutrality_matrix(
    beta_btc: np.ndarray,
    beta_eth: np.ndarray,
    beta_ew_alt: np.ndarray,
    log_qvol: np.ndarray,
    can_open: np.ndarray,
) -> np.ndarray:
    """Build [1, z(beta_btc), z(beta_eth), z(beta_ew_alt), z(log_qvol)] exposure matrix."""
    n = len(beta_btc)
    cols = [np.ones(n, dtype=np.float64)]
    for raw in (beta_btc, beta_eth, beta_ew_alt, log_qvol):
        arr = np.asarray(raw, dtype=np.float64)
        ref = arr[can_open & np.isfinite(arr)]
        if len(ref) >= 2:
            mu, sd = float(np.mean(ref)), float(np.std(ref, ddof=0))
        else:
            mu, sd = 0.0, 1.0
        z = np.zeros(n, dtype=np.float64)
        ok = np.isfinite(arr)
        if sd > 1e-12:
            z[ok] = np.clip((arr[ok] - mu) / sd, -5.0, 5.0)
        cols.append(z)
    return np.column_stack(cols)


@dataclass
class CryptoV2SolveResult:
    w: np.ndarray
    status: str
    is_optimal: bool
    is_inaccurate: bool
    is_failed: bool
    ex_ante_vol_ann: float
    max_exp: float


def solve_crypto_v2_bar(
    symbols: list[str],
    mu: np.ndarray,
    w_old: np.ndarray,
    b_mat: np.ndarray,
    f_sqrt_h: np.ndarray,
    d_sqrt_h: np.ndarray,
    x_z: np.ndarray,
    c_lin: np.ndarray,
    k_imp: np.ndarray,
    qvol_8h: np.ndarray,
    vol_14d: np.ndarray,
    can_long: np.ndarray,
    block_new_long: np.ndarray,
    can_short: np.ndarray,
    block_new_short: np.ndarray,
    exit_only: np.ndarray,
    lam: float = 12.0,
    rho: float = 20.0,
    aum: float = DEFAULT_AUM,
    participation: float = MAX_PARTICIPATION,
    w_long_major_max: float = 0.25,
    w_long_other_max: float = 0.10,
    w_short_max: float = 0.015,
    target_short_risk_ann: float = 0.010,  # inverse-vol cap: 1.0% ann risk contribution max
    max_gross_lev: float = 1.6,
    horizon: int = 9,
    opt_c: float = 1.0,
    deadband: float = 0.002,  # 20 bps no-trade deadband
) -> CryptoV2SolveResult:
    """Solve asymmetric conic optimization with hard long/short caps, squeeze/bleed guards & deadband."""
    n = len(symbols)
    if n == 0:
        return CryptoV2SolveResult(np.zeros(0), "empty", True, False, False, 0.0, 0.0)

    mu_eff = np.where(exit_only | (~np.isfinite(mu)), 0.0, mu)
    w_prev = np.where(np.isfinite(w_old), w_old, 0.0)
    qv_safe = np.where(np.isfinite(qvol_8h) & (qvol_8h > 0.0), qvol_8h, 0.0)
    tau = float(participation) * qv_safe / float(aum)

    vol_bar = np.where(np.isfinite(vol_14d) & (vol_14d > 1e-4), vol_14d, 0.03)
    vol_ann = vol_bar * np.sqrt(float(BARS_PER_YEAR))

    core_set = set(CORE_MAJORS)
    is_core = np.array([s in core_set for s in symbols], dtype=bool)
    long_cap_raw = np.where(is_core, float(w_long_major_max), float(w_long_other_max))
    # Inverse-vol scale short cap, strictly bounded above by w_short_max (1.5%)
    short_cap_raw = np.minimum(float(w_short_max), float(target_short_risk_ann) / np.maximum(vol_ann, 0.10))

    # Allow existing positions above cap to unwind smoothly within participation tau
    long_cap = np.maximum(long_cap_raw, np.maximum(0.0, w_prev) - tau)
    short_cap = np.maximum(short_cap_raw, np.maximum(0.0, -w_prev) - tau)

    lb = np.maximum(-short_cap, w_prev - tau)
    ub = np.minimum(long_cap, w_prev + tau)

    # Hard long eligibility & bleed guard: block new/increased longs
    no_new_long = (~can_long) | block_new_long
    ub = np.where(no_new_long, np.minimum(ub, np.maximum(0.0, w_prev)), ub)

    # Hard short eligibility & squeeze guard: block new/increased shorts
    no_new_short = (~can_short) | block_new_short
    lb = np.where(no_new_short, np.maximum(lb, np.minimum(0.0, w_prev)), lb)

    for i in np.flatnonzero(exit_only):
        wo, ti = w_prev[i], tau[i]
        if wo > 0.0:
            lb[i] = ub[i] = max(0.0, wo - ti)
        elif wo < 0.0:
            lb[i] = ub[i] = min(0.0, wo + ti)
        else:
            lb[i] = ub[i] = 0.0

    # Safety clamp for tiny numerical inversions
    inv = lb > ub
    if np.any(inv):
        mid = np.where(np.abs(w_prev[inv]) > 1e-12, np.clip(w_prev[inv], ub[inv], lb[inv]), 0.0)
        lb[inv] = ub[inv] = mid

    gross_cap = float(max(max_gross_lev, np.sum(np.maximum(np.abs(w_prev) - tau, 0.0))))

    w = cp.Variable(n)
    t_abs = cp.Variable(n, nonneg=True)
    dw = w - w_prev
    risk = 0.5 * float(lam) * (
        cp.sum_squares(cp.multiply(f_sqrt_h, b_mat.T @ w))
        + cp.sum_squares(cp.multiply(d_sqrt_h, w))
    )
    cost = cp.sum(cp.multiply(float(opt_c) * c_lin, t_abs) + cp.multiply(k_imp, cp.power(t_abs, 1.5)))
    neut = 0.5 * float(rho) * cp.sum_squares(x_z.T @ w)
    prob = cp.Problem(
        cp.Minimize(-mu_eff @ w + risk + cost + neut),
        [t_abs >= dw, t_abs >= -dw, w >= lb, w <= ub, cp.norm1(w) <= gross_cap],
    )
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7, max_iter=250)
        status = str(prob.status)
    except Exception:
        return CryptoV2SolveResult(w_prev.copy(), "solver_error", False, False, True, 0.0, 0.0)

    is_opt = status == cp.OPTIMAL
    is_inacc = status == cp.OPTIMAL_INACCURATE
    if (is_opt or is_inacc) and w.value is not None and np.all(np.isfinite(w.value)):
        ws = np.clip(np.asarray(w.value, dtype=np.float64), lb, ub)
        ws = np.where(np.abs(ws) < 1e-7, 0.0, ws)
        # Apply no-trade deadband (preserve previous weight when |dw| < deadband and feasible)
        if deadband > 0.0:
            small = (
                (np.abs(ws - w_prev) < float(deadband))
                & (~exit_only)
                & (w_prev >= lb - 1e-12)
                & (w_prev <= ub + 1e-12)
            )
            ws = np.where(small, w_prev, ws)
            # Re-verify gross_cap after deadband; if breached, revert to Clarabel solution
            if float(np.sum(np.abs(ws))) > gross_cap + 1e-6:
                ws = np.asarray(w.value, dtype=np.float64)

        fw = f_sqrt_h * (b_mat.T @ ws)
        dv = d_sqrt_h * ws
        var_h = float(np.dot(fw, fw) + np.dot(dv, dv))
        ex_vol = float(np.sqrt(max(0.0, var_h)) * np.sqrt(BARS_PER_YEAR / float(horizon)))
        max_exp = float(np.max(np.abs(x_z.T @ ws)))
        return CryptoV2SolveResult(ws, status, is_opt, is_inacc, False, ex_vol, max_exp)
    return CryptoV2SolveResult(w_prev.copy(), status, False, False, True, 0.0, 0.0)


@dataclass
class CryptoV2Diagnostics:
    n_solves: int = 0
    n_optimal: int = 0
    n_inaccurate: int = 0
    n_failed: int = 0
    ex_ante_vols: list[float] = field(default_factory=list)
    max_exps: list[float] = field(default_factory=list)
    max_abs_short_w: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_solves": self.n_solves,
            "n_optimal": self.n_optimal,
            "n_inaccurate": self.n_inaccurate,
            "n_failed": self.n_failed,
            "mean_ex_ante_vol": float(np.mean(self.ex_ante_vols)) if self.ex_ante_vols else 0.0,
            "max_exp": float(np.max(self.max_exps)) if self.max_exps else 0.0,
            "max_abs_short_w": float(self.max_abs_short_w),
        }


def run_crypto_v2_backtest(
    df_sig: pl.DataFrame,
    df_mkt: pl.DataFrame,
    risk_matrix: CryptoReturnMatrix,
    eval_start: datetime,
    eval_end: datetime,
    lam: float = 12.0,
    rho: float = 20.0,
    aum: float = DEFAULT_AUM,
    fee_rate: float = TAKER_FEE,
    spread_floor: float = SPREAD_FLOOR,
    use_spread: bool = True,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    horizon: int = 9,
    w_long_major_max: float = 0.25,
    w_long_other_max: float = 0.10,
    w_short_max: float = 0.015,
    target_short_risk_ann: float = 0.010,
    max_gross_lev: float = 1.6,
    participation: float = MAX_PARTICIPATION,
    rebalance_every: int = 9,
    deadband: float = 0.002,
    delist_penalty: float = DELIST_STRESS_PENALTY,
    opt_c: float = 1.0,
    include_interbar_gap: bool = True,
    initial_weights: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run clean asymmetric v2.0 backtest (mandatory df_mkt, symmetric delist, zero funding_carry_mult)."""
    from crypto.backtest import summarize_crypto_backtest

    sig_cols = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "can_long", "block_new_long", "can_short", "block_new_short",
        "mu", "beta_btc_30d", "beta_eth_30d", "beta_ew_alt_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est",
    ]
    sub = df_sig.select(sig_cols).sort(["bar_open_ts", "symbol"])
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

    mkt_sub = df_mkt.select(["bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar"]).sort(["bar_open_ts", "symbol"])
    mts_arr = mkt_sub["bar_open_ts"].to_numpy()
    mbounds = [0]
    if len(mkt_sub) > 1:
        mbounds.extend((np.flatnonzero(mts_arr[1:] != mts_arr[:-1]) + 1).tolist())
    mbounds.append(len(mkt_sub))
    mkt_slices = {
        mkt_sub.slice(mbounds[i], mbounds[i + 1] - mbounds[i])["bar_open_ts"][0]: mkt_sub.slice(mbounds[i], mbounds[i + 1] - mbounds[i])
        for i in range(len(mbounds) - 1)
    }

    w_old: dict[str, float] = dict(initial_weights) if initial_weights else {}
    prev_close_map: dict[str, float] = {}
    last_attr: dict[str, tuple[float, float, float, float, float, float, float]] = {}
    diag = CryptoV2Diagnostics()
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

        do_opt = (step_count % max(1, int(rebalance_every))) == 0
        step_count += 1

        if do_opt:
            co = sig_sl.filter(pl.col("can_open"))
            s_open = [str(s) for s in co["symbol"].to_list()]
            n_open = len(s_open)
            mu_o = np.asarray(co["mu"].fill_null(0.0).to_numpy(), dtype=np.float64)
            bb_o = np.asarray(co["beta_btc_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            be_o = np.asarray(co["beta_eth_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            ba_o = np.asarray(co["beta_ew_alt_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            lq_o = np.asarray(co["log_qvol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            vl_o = np.asarray(co["vol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
            qv_o = np.asarray(co["quote_volume"].fill_null(0.0).to_numpy(), dtype=np.float64)
            hs_o = np.asarray(co["half_spread_est"].fill_null(spread_floor).to_numpy(), dtype=np.float64)
            cl_o = co["can_long"].fill_null(False).to_numpy().astype(bool)
            bl_o = co["block_new_long"].fill_null(False).to_numpy().astype(bool)
            cs_o = co["can_short"].fill_null(False).to_numpy().astype(bool)
            bs_o = co["block_new_short"].fill_null(False).to_numpy().astype(bool)

            for j in range(n_open):
                last_attr[s_open[j]] = (float(bb_o[j]), float(be_o[j]), float(ba_o[j]), float(lq_o[j]), float(vl_o[j]), float(qv_o[j]), float(hs_o[j]))

            open_set = set(s_open)
            exits = sorted(s for s, wv in w_old.items() if abs(wv) > 1e-12 and s not in open_set)
            n_ex = len(exits)
            if n_ex > 0:
                dflt = (np.nan, np.nan, np.nan, np.nan, 0.03, 0.0, spread_floor)
                syms = s_open + exits
                mu_v = np.concatenate([mu_o, np.zeros(n_ex)])
                bb_v = np.concatenate([bb_o, [last_attr.get(s, dflt)[0] for s in exits]])
                be_v = np.concatenate([be_o, [last_attr.get(s, dflt)[1] for s in exits]])
                ba_v = np.concatenate([ba_o, [last_attr.get(s, dflt)[2] for s in exits]])
                lq_v = np.concatenate([lq_o, [last_attr.get(s, dflt)[3] for s in exits]])
                vl_v = np.concatenate([vl_o, [last_attr.get(s, dflt)[4] for s in exits]])
                qv_v = np.concatenate([qv_o, [last_attr.get(s, dflt)[5] for s in exits]])
                hs_v = np.concatenate([hs_o, [last_attr.get(s, dflt)[6] for s in exits]])
                cl_v = np.concatenate([cl_o, np.zeros(n_ex, dtype=bool)])
                bl_v = np.concatenate([bl_o, np.ones(n_ex, dtype=bool)])
                cs_v = np.concatenate([cs_o, np.zeros(n_ex, dtype=bool)])
                bs_v = np.concatenate([bs_o, np.ones(n_ex, dtype=bool)])
                co_m = np.zeros(n_open + n_ex, dtype=bool)
                co_m[:n_open] = True
                ex_m = ~co_m
            else:
                syms, mu_v, bb_v, be_v, ba_v, lq_v, vl_v, qv_v, hs_v = s_open, mu_o, bb_o, be_o, ba_o, lq_o, vl_o, qv_o, hs_o
                cl_v, bl_v, cs_v, bs_v = cl_o, bl_o, cs_o, bs_o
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
            x_z = build_v2_neutrality_matrix(bb_v, be_v, ba_v, lq_v, co_m)
            sol = solve_crypto_v2_bar(
                symbols=syms, mu=mu_v, w_old=w_old_vec, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
                x_z=x_z, c_lin=c_lin, k_imp=k_imp, qvol_8h=qv_v, vol_14d=vl_v,
                can_long=cl_v, block_new_long=bl_v, can_short=cs_v, block_new_short=bs_v, exit_only=ex_m,
                lam=lam, rho=rho, aum=aum, participation=participation,
                w_long_major_max=w_long_major_max, w_long_other_max=w_long_other_max,
                w_short_max=w_short_max, target_short_risk_ann=target_short_risk_ann,
                max_gross_lev=max_gross_lev, horizon=horizon, opt_c=opt_c, deadband=deadband,
            )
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
            w_target = {syms[j]: float(sol.w[j]) for j in range(len(syms)) if abs(sol.w[j]) > 1e-12}
            cost_map = {syms[j]: (float(c_lin[j]), float(k_imp[j])) for j in range(len(syms))}
        else:
            w_target = w_old
            cost_map = {}

        if include_interbar_gap:
            ms_sig = mkt_slices.get(sig_ts)
            if ms_sig is not None:
                for sj, cj in zip(ms_sig["symbol"].to_list(), ms_sig["close"].to_numpy()):
                    if np.isfinite(cj) and cj > 0.0:
                        prev_close_map[str(sj)] = float(cj)

        price_pnl = fund_pnl = long_pnl = short_pnl = tc_lin_tot = tc_imp_tot = to_tot = 0.0
        gross_l = net_l = 0.0
        n_pos = n_long = n_short = 0
        w_next: dict[str, float] = {}

        for s in set(w_old.keys()) | set(w_target.keys()):
            wo = w_old.get(s, 0.0)
            wt = w_target.get(s, 0.0)
            info = mkt.get(s)
            if info is None:
                if abs(wo) > 1e-12:
                    pv = -abs(wo) * float(delist_penalty)
                    price_pnl += pv
                    if wo > 0:
                        long_pnl += pv
                    else:
                        short_pnl += pv
                continue
            o_px, c_px, f_sum, is_term = info
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px) and c_px > 0.0):
                continue

            if include_interbar_gap and abs(wo) > 1e-12:
                pc = prev_close_map.get(s)
                if pc is not None and np.isfinite(pc) and pc > 0.0:
                    gv = wo * (o_px / pc - 1.0)
                    price_pnl += gv
                    if wo > 0:
                        long_pnl += gv
                    else:
                        short_pnl += gv

            dw = wt - wo
            if abs(dw) > 1e-12:
                adw = abs(dw)
                to_tot += adw
                ci, ki = cost_map.get(s, (float(cost_mult) * (fee_rate + (spread_floor if use_spread else 0.0)), 0.0))
                tc_lin_tot += ci * adw
                tc_imp_tot += ki * (adw ** 1.5)

            if wt < -diag.max_abs_short_w:
                diag.max_abs_short_w = float(-wt)

            r_p = c_px / o_px - 1.0
            pv = wt * r_p - (abs(wt) * float(delist_penalty) if is_term else 0.0)
            fv = -wt * f_sum
            price_pnl += pv
            fund_pnl += fv
            if wt > 0:
                long_pnl += pv + fv
                n_long += 1
            elif wt < 0:
                short_pnl += pv + fv
                n_short += 1

            if not is_term and abs(wt) > 1e-12:
                gross_l += abs(wt)
                net_l += wt
                n_pos += 1
                w_next[s] = wt

        tc_tot = tc_lin_tot + tc_imp_tot
        denom = max(1e-12, 1.0 + price_pnl + fund_pnl - tc_tot)
        w_old = {}
        for s, wp in w_next.items():
            o_px, c_px, f_sum, _ = mkt[s]
            wn = wp * (1.0 + (c_px / o_px - 1.0) - f_sum) / denom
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
            "n_long": int(n_long),
            "n_short": int(n_short),
            "w_ic": float("nan"),
        })

    ddf = pl.DataFrame(records).sort("bar_open_ts") if records else pl.DataFrame()
    summ = summarize_crypto_backtest(ddf)
    summ["diagnostics"] = diag.to_dict()
    return ddf, summ
