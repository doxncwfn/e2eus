"""Phase 2.5 execution realism & indie 100-share integer-lot backtest engines for src/cn v2.0a.1."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

import numpy as np
import polars as pl

from cn.sim.backtest import _apply_open_execution, _build_day_lookup, _slice_by_date
from cn.config import (
    DEFAULT_AUM,
    DEFAULT_ETA,
    DEFAULT_HORIZON,
    DELIST_STRESS_PENALTY,
    MAX_ACTIVE_WEIGHT,
    MAX_PARTICIPATION,
    VAULT_START,
)
from cn.data.loader import assert_vault_locked
from cn.sim.optimizer import (
    CnOptDiagnostics,
    CnReturnMatrix,
    build_cn_neutrality_matrix,
    compute_cn_cost_vectors,
    solve_cn_index_enhanced,
)


def prune_target_weights_topk(
    w_target: np.ndarray,
    w_open: np.ndarray,
    is_susp_e: np.ndarray,
    is_dn_e: np.ndarray,
    k_hold: int | None,
) -> np.ndarray:
    """Prune continuous optimizer weights to top ``k_hold`` names while preserving locked holdings."""
    wt = np.where(np.isfinite(w_target) & (w_target > 0.0), w_target, 0.0).copy()
    if k_hold is None:
        return wt
    k = max(1, int(k_hold))
    n = len(wt)
    tot_target = float(np.sum(wt))
    if tot_target <= 1e-12:
        return wt

    locked = (w_open > 1e-12) & (is_susp_e | is_dn_e)
    out = np.zeros(n, dtype=np.float64)
    out[locked] = w_open[locked]
    rem_budget = max(0.0, tot_target - float(np.sum(out)))

    free_idx = np.flatnonzero(~locked)
    if len(free_idx) == 0 or rem_budget <= 1e-12:
        return out

    order = free_idx[np.argsort(-wt[free_idx], kind="mergesort")]
    n_keep = max(0, k - int(np.sum(locked)))
    keep_idx = order[:n_keep]
    keep_sum = float(np.sum(wt[keep_idx]))
    if keep_sum > 1e-12:
        out[keep_idx] = wt[keep_idx] * (rem_budget / keep_sum)
    return out


def run_cn_fill_stress_backtest(
    df_panel: pl.DataFrame,
    df_bench: pl.DataFrame,
    risk_matrix: CnReturnMatrix,
    eval_start: date,
    eval_end: date,
    fill_mode: Literal["open", "vwap", "open_slip5"] = "open",
    extra_slip_bps: float = 0.0,
    lam: float = 16.0,
    rho: float = 25.0,
    aum: float = DEFAULT_AUM,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    flat_stamp_10bps: bool = False,
    participation: float = MAX_PARTICIPATION,
    w_active_max: float = MAX_ACTIVE_WEIGHT,
    n_factors: int = 20,
    horizon: int = DEFAULT_HORIZON,
    opt_c: float = 1.0,
    delist_penalty: float = DELIST_STRESS_PENALTY,
    allow_vault: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run continuous execution stress backtest with ``open``, ``adj_vwap``, or ``open + slip`` fills."""
    if not allow_vault:
        assert_vault_locked(df_panel.filter(pl.col("trade_date") <= eval_end), "trade_date", VAULT_START)

    if fill_mode not in ("open", "vwap", "open_slip5"):
        raise ValueError(f"Unknown fill_mode: {fill_mode!r}")
    eff_extra_slip = float(extra_slip_bps) / 1e4
    if fill_mode == "open_slip5" and eff_extra_slip == 0.0:
        eff_extra_slip = 0.0005

    bench_sub = df_bench.select(["trade_date", "bench_ret"]).sort("trade_date")
    bench_map: dict[date, float | None] = {
        r[0]: (float(r[1]) if r[1] is not None else None) for r in bench_sub.iter_rows()
    }

    day_map = _slice_by_date(df_panel)
    all_dates = sorted(d for d in day_map if eval_start <= d <= eval_end)
    if len(all_dates) < 2:
        return pl.DataFrame(), {"n_solves": 0, "n_failed": 0, "n_vwap_fallbacks": 0}

    sig_cols = (
        "adj_close", "in_csi1000", "can_buy", "exit_only", "is_suspended",
        "bench_weight", "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est", "mu",
    )
    exec_cols = (
        "adj_open", "adj_close", "adj_vwap", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
    )

    w_close: dict[str, float] = {}
    cash_close = 1.0
    last_buy_date: dict[str, date] = {}
    diag = CnOptDiagnostics()
    n_vwap_fallbacks = 0
    out_rows: list[dict[str, Any]] = []

    for step_i in range(len(all_dates) - 1):
        t_sig = all_dates[step_i]
        t_exec = all_dates[step_i + 1]
        sub = day_map[t_sig]
        exec_sub = day_map[t_exec]

        sig_lk = _build_day_lookup(sub, sig_cols)
        exec_lk = _build_day_lookup(exec_sub, exec_cols)
        # Match backtest.py 1,000-symbol CSI 1000 PCA universe (+ currently held)
        held_syms = [s for s, w in w_close.items() if w > 1e-10]
        csi_syms = sub.filter(pl.col("in_csi1000").fill_null(False))["symbol"].to_list()
        syms = sorted(set(csi_syms) | set(held_syms))
        n = len(syms)
        if n == 0:
            continue

        adj_c_t = np.zeros(n, dtype=np.float64)
        in_idx = np.zeros(n, dtype=bool)
        can_buy = np.zeros(n, dtype=bool)
        exit_only = np.ones(n, dtype=bool)
        is_susp_t = np.ones(n, dtype=bool)
        wb = np.zeros(n, dtype=np.float64)
        beta = np.full(n, np.nan, dtype=np.float64)
        lsize = np.full(n, np.nan, dtype=np.float64)
        vol20 = np.full(n, 0.02, dtype=np.float64)
        adv20 = np.zeros(n, dtype=np.float64)
        hs = np.full(n, 0.0003, dtype=np.float64)
        mu = np.zeros(n, dtype=np.float64)
        w_prev = np.zeros(n, dtype=np.float64)

        for i, sym in enumerate(syms):
            w_prev[i] = w_close.get(sym, 0.0)
            row = sig_lk.get(sym)
            if row is not None:
                adj_c_t[i] = float(row[0]) if row[0] is not None else 0.0
                in_idx[i] = bool(row[1]) if row[1] is not None else False
                can_buy[i] = bool(row[2]) if row[2] is not None else False
                exit_only[i] = bool(row[3]) if row[3] is not None else True
                is_susp_t[i] = bool(row[4]) if row[4] is not None else True
                wb[i] = float(row[5]) if row[5] is not None else 0.0
                beta[i] = float(row[6]) if row[6] is not None else np.nan
                lsize[i] = float(row[7]) if row[7] is not None else np.nan
                vol20[i] = float(row[8]) if row[8] is not None else 0.02
                adv20[i] = float(row[9]) if row[9] is not None else 0.0
                hs[i] = float(row[10]) if row[10] is not None else 0.0003
                if row[11] is not None:
                    mu[i] = float(row[11])

        wb_sum = float(np.sum(wb))
        if wb_sum > 0.0:
            wb = wb / wb_sum

        adj_o_e = np.zeros(n, dtype=np.float64)
        adj_c_e = np.zeros(n, dtype=np.float64)
        adj_v_e = np.zeros(n, dtype=np.float64)
        is_susp_e = np.ones(n, dtype=bool)
        is_up_e = np.zeros(n, dtype=bool)
        is_dn_e = np.zeros(n, dtype=bool)
        is_term_e = np.zeros(n, dtype=bool)
        for i, sym in enumerate(syms):
            er = exec_lk.get(sym)
            if er is not None:
                adj_o_e[i] = float(er[0]) if er[0] is not None else 0.0
                adj_c_e[i] = float(er[1]) if er[1] is not None else 0.0
                adj_v_e[i] = float(er[2]) if er[2] is not None else 0.0
                is_susp_e[i] = bool(er[3]) if er[3] is not None else True
                is_up_e[i] = bool(er[4]) if er[4] is not None else False
                is_dn_e[i] = bool(er[5]) if er[5] is not None else False
                is_term_e[i] = bool(er[6]) if er[6] is not None else False

        if fill_mode == "vwap":
            valid_v = (~is_susp_e) & np.isfinite(adj_v_e) & (adj_v_e > 0.0)
            fallback_mask = (~is_susp_e) & (~valid_v) & (adj_o_e > 0.0)
            n_vwap_fallbacks += int(np.sum(fallback_mask))
            adj_fill_e = np.where(valid_v, adj_v_e, adj_o_e)
        else:
            adj_fill_e = adj_o_e

        # Pre-trade drift close[t] -> fill[t+1]
        r_pre = np.where(
            (~is_susp_e) & (adj_fill_e > 0.0) & (adj_c_t > 0.0),
            adj_fill_e / adj_c_t - 1.0,
            0.0,
        )
        v_fill = float(cash_close + np.sum(w_prev * (1.0 + r_pre)))
        w_open = (w_prev * (1.0 + r_pre)) / v_fill
        cash_open = float(cash_close) / v_fill

        c_buy, c_sell, k_imp = compute_cn_cost_vectors(
            t_exec, hs, vol20, adv20, aum=aum, eta=eta, cost_mult=cost_mult, flat_stamp_10bps=flat_stamp_10bps
        )
        x_z = build_cn_neutrality_matrix(beta, lsize, in_idx)
        b_mat, f_sh, d_sh = risk_matrix.compute_pca_risk(t_sig, syms, window=242, n_factors=int(n_factors), horizon=horizon)
        res = solve_cn_index_enhanced(
            mu=mu, w_b=wb, w_prev=w_prev, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
            x_z=x_z, c_buy=c_buy, c_sell=c_sell, k_imp=k_imp, adv_20_rmb=adv20,
            can_buy=can_buy, exit_only=exit_only, is_suspended=is_susp_t,
            lam=lam, rho=rho, aum=aum, participation=participation,
            w_active_max=w_active_max, horizon=horizon, opt_c=opt_c,
        )
        diag.n_solves += 1
        if res.is_failed:
            diag.n_failed += 1
        elif res.is_inaccurate:
            diag.n_inaccurate += 1
        else:
            diag.n_optimal += 1
        diag.ex_ante_tes.append(res.ex_ante_te_ann)
        diag.beta_actives.append(res.beta_active)
        diag.size_actives.append(res.size_active)

        # Realized execution cost adds extra adverse open-auction slippage when fill_mode == "open_slip5"
        c_buy_exec = c_buy + eff_extra_slip
        c_sell_exec = c_sell + eff_extra_slip
        w_post, cash_post, u_buy, u_sell, tc_lin, tc_imp, n_blk_b, n_blk_s = _apply_open_execution(
            syms, w_open, cash_open, res.w, c_buy_exec, c_sell_exec, k_imp,
            is_susp_e, is_up_e, is_dn_e, t_exec, last_buy_date,
        )
        tc_tot = tc_lin + tc_imp
        to_1w = 0.5 * float(np.sum(u_buy + u_sell))

        # Post-trade drift fill[t+1] -> close[t+1]
        r_post = np.where(
            (~is_susp_e) & (adj_fill_e > 0.0) & (adj_c_e > 0.0),
            adj_c_e / adj_fill_e - 1.0,
            0.0,
        )
        end_w_raw = w_post * (1.0 + r_post)
        delist_loss = float(np.sum(end_w_raw[is_term_e]) * float(delist_penalty))
        delist_cash = float(np.sum(end_w_raw[is_term_e]) * (1.0 - float(delist_penalty)))
        end_w_keep = np.where(is_term_e, 0.0, end_w_raw)

        v_close_net = float(cash_post + delist_cash + np.sum(end_w_keep))
        net_ret = v_fill * v_close_net - 1.0
        gross_ret = v_fill * (v_close_net + tc_tot) - 1.0
        if t_exec not in bench_map or bench_map[t_exec] is None:
            raise ValueError(f"Missing/null benchmark return on execution date {t_exec}")
        bench_ret = float(bench_map[t_exec])
        a_post = w_post - wb
        exp_post = x_z.T @ a_post

        w_close = {syms[i]: float(end_w_keep[i] / v_close_net) for i in range(n) if end_w_keep[i] > 1e-12}
        cash_close = float((cash_post + delist_cash) / v_close_net)

        out_rows.append({
            "trade_date": t_exec,
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "bench_ret": bench_ret,
            "excess_ret": net_ret - bench_ret,
            "gross_excess": gross_ret - bench_ret,
            "tc_cost": v_fill * tc_tot,
            "tc_lin_cost": v_fill * tc_lin,
            "tc_imp_cost": v_fill * tc_imp,
            "turnover_1w": to_1w,
            "cash_weight": cash_close,
            "n_holdings": int(np.sum(w_post > 1e-8)),
            "n_blocked_buy": n_blk_b,
            "n_blocked_sell": n_blk_s,
            "ex_ante_te_ann": res.ex_ante_te_ann,
            "beta_active": float(exp_post[0]),
            "size_active": float(exp_post[1]),
            "delist_loss": delist_loss,
            "solver_status": res.status,
        })

    d_out = diag.to_dict()
    d_out["n_vwap_fallbacks"] = n_vwap_fallbacks
    return pl.DataFrame(out_rows), d_out


def run_cn_integer_lot_backtest(
    df_panel: pl.DataFrame,
    df_bench: pl.DataFrame,
    risk_matrix: CnReturnMatrix,
    eval_start: date,
    eval_end: date,
    aum: float = 1_000_000.0,
    k_hold: int | None = 200,
    lot_size: int = 100,
    lam: float = 16.0,
    rho: float = 25.0,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    flat_stamp_10bps: bool = False,
    participation: float = MAX_PARTICIPATION,
    w_active_max: float = MAX_ACTIVE_WEIGHT,
    n_factors: int = 20,
    horizon: int = DEFAULT_HORIZON,
    opt_c: float = 1.0,
    delist_penalty: float = DELIST_STRESS_PENALTY,
    allow_vault: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Exact real-RMB integer-lot (100 shares / 1手) backtest with odd-lot full sell, T+1, and cash >= 0."""
    if not allow_vault:
        assert_vault_locked(df_panel.filter(pl.col("trade_date") <= eval_end), "trade_date", VAULT_START)

    bench_sub = df_bench.select(["trade_date", "bench_ret"]).sort("trade_date")
    bench_map: dict[date, float | None] = {
        r[0]: (float(r[1]) if r[1] is not None else None) for r in bench_sub.iter_rows()
    }

    day_map = _slice_by_date(df_panel)
    all_dates = sorted(d for d in day_map if eval_start <= d <= eval_end)
    if len(all_dates) < 2:
        return pl.DataFrame(), {"n_solves": 0, "n_failed": 0}

    sig_cols = (
        "adj_close", "raw_close", "in_csi1000", "can_buy", "exit_only", "is_suspended",
        "bench_weight", "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est", "mu",
    )
    exec_cols = (
        "adj_open", "adj_close", "raw_open", "raw_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
    )

    held_shares: dict[str, int] = {}
    last_close_adj: dict[str, float] = {}
    last_close_raw: dict[str, float] = {}
    last_buy_date: dict[str, date] = {}
    cash_rmb = float(aum)
    nav_prev_close = float(aum)
    diag = CnOptDiagnostics()
    tot_lot_zeroed = 0
    out_rows: list[dict[str, Any]] = []

    for step_i in range(len(all_dates) - 1):
        t_sig = all_dates[step_i]
        t_exec = all_dates[step_i + 1]
        sub = day_map[t_sig]
        exec_sub = day_map[t_exec]

        sig_lk = _build_day_lookup(sub, sig_cols)
        exec_lk = _build_day_lookup(exec_sub, exec_cols)
        # Match backtest.py 1,000-symbol CSI 1000 PCA universe (+ currently held)
        held_syms = [s for s, sh in held_shares.items() if sh > 0]
        csi_syms = sub.filter(pl.col("in_csi1000").fill_null(False))["symbol"].to_list()
        syms = sorted(set(csi_syms) | set(held_syms))
        n = len(syms)
        if n == 0:
            continue

        adj_c_t = np.zeros(n, dtype=np.float64)
        raw_c_t = np.zeros(n, dtype=np.float64)
        in_idx = np.zeros(n, dtype=bool)
        can_buy = np.zeros(n, dtype=bool)
        exit_only = np.ones(n, dtype=bool)
        is_susp_t = np.ones(n, dtype=bool)
        wb = np.zeros(n, dtype=np.float64)
        beta = np.full(n, np.nan, dtype=np.float64)
        lsize = np.full(n, np.nan, dtype=np.float64)
        vol20 = np.full(n, 0.02, dtype=np.float64)
        adv20 = np.zeros(n, dtype=np.float64)
        hs = np.full(n, 0.0003, dtype=np.float64)
        mu = np.zeros(n, dtype=np.float64)
        sh_arr = np.zeros(n, dtype=np.int64)

        for i, sym in enumerate(syms):
            sh_arr[i] = int(held_shares.get(sym, 0))
            adj_c_t[i] = last_close_adj.get(sym, 0.0)
            raw_c_t[i] = last_close_raw.get(sym, 0.0)
            row = sig_lk.get(sym)
            if row is not None:
                if row[0] is not None and float(row[0]) > 0.0:
                    adj_c_t[i] = float(row[0])
                if row[1] is not None and float(row[1]) > 0.0:
                    raw_c_t[i] = float(row[1])
                in_idx[i] = bool(row[2]) if row[2] is not None else False
                can_buy[i] = bool(row[3]) if row[3] is not None else False
                exit_only[i] = bool(row[4]) if row[4] is not None else True
                is_susp_t[i] = bool(row[5]) if row[5] is not None else True
                wb[i] = float(row[6]) if row[6] is not None else 0.0
                beta[i] = float(row[7]) if row[7] is not None else np.nan
                lsize[i] = float(row[8]) if row[8] is not None else np.nan
                vol20[i] = float(row[9]) if row[9] is not None else 0.02
                adv20[i] = float(row[10]) if row[10] is not None else 0.0
                hs[i] = float(row[11]) if row[11] is not None else 0.0003
                if row[12] is not None:
                    mu[i] = float(row[12])

        wb_sum = float(np.sum(wb))
        if wb_sum > 0.0:
            wb = wb / wb_sum

        adj_o_e = np.zeros(n, dtype=np.float64)
        adj_c_e = np.zeros(n, dtype=np.float64)
        raw_o_e = np.zeros(n, dtype=np.float64)
        raw_c_e = np.zeros(n, dtype=np.float64)
        is_susp_e = np.ones(n, dtype=bool)
        is_up_e = np.zeros(n, dtype=bool)
        is_dn_e = np.zeros(n, dtype=bool)
        is_term_e = np.zeros(n, dtype=bool)
        for i, sym in enumerate(syms):
            er = exec_lk.get(sym)
            if er is not None:
                adj_o_e[i] = float(er[0]) if er[0] is not None else 0.0
                adj_c_e[i] = float(er[1]) if er[1] is not None else 0.0
                raw_o_e[i] = float(er[2]) if er[2] is not None else 0.0
                raw_c_e[i] = float(er[3]) if er[3] is not None else 0.0
                is_susp_e[i] = bool(er[4]) if er[4] is not None else True
                is_up_e[i] = bool(er[5]) if er[5] is not None else False
                is_dn_e[i] = bool(er[6]) if er[6] is not None else False
                is_term_e[i] = bool(er[7]) if er[7] is not None else False

        # Open valuation: exact share-level accounting; adjust shares only on real corporate action (split/div factor jump)
        px_open = np.where((~is_susp_e) & (raw_o_e > 0.0), raw_o_e, raw_c_t)
        div_cash_add = 0.0
        for i in range(n):
            if sh_arr[i] <= 0 or is_susp_e[i] or adj_c_t[i] <= 0.0 or adj_o_e[i] <= 0.0 or raw_c_t[i] <= 0.0 or raw_o_e[i] <= 0.0:
                continue
            adj_ratio = adj_o_e[i] / adj_c_t[i]
            raw_ratio = raw_o_e[i] / raw_c_t[i]
            if raw_ratio > 0.0 and abs(adj_ratio / raw_ratio - 1.0) > 1e-4:
                # Corporate action (ex-dividend or split): preserve exact total-return RMB value
                econ_val = float(sh_arr[i]) * raw_c_t[i] * adj_ratio
                new_sh = int(econ_val // raw_o_e[i])
                div_cash_add += econ_val - float(new_sh) * raw_o_e[i]
                sh_arr[i] = new_sh

        cash_open_rmb = cash_rmb + div_cash_add
        held_val_open = sh_arr.astype(np.float64) * px_open
        nav_open = float(cash_open_rmb + np.sum(held_val_open))
        if nav_open <= 0.0:
            raise AssertionError(f"Non-positive NAV on {t_exec}: {nav_open}")
        w_open = held_val_open / nav_open

        # Strictly causal close[t] portfolio valuation for optimizer inputs (zero t+1 look-ahead)
        held_val_close_t = sh_arr.astype(np.float64) * raw_c_t
        nav_close_t = float(cash_rmb + np.sum(held_val_close_t))
        if nav_close_t <= 0.0:
            raise AssertionError(f"Non-positive close NAV on {t_sig}: {nav_close_t}")
        w_close_t = held_val_close_t / nav_close_t

        # Solve continuous optimizer targets strictly causally at close[t], then prune to top K_hold
        c_buy, c_sell, k_imp = compute_cn_cost_vectors(
            t_exec, hs, vol20, adv20, aum=nav_close_t, eta=eta, cost_mult=cost_mult, flat_stamp_10bps=flat_stamp_10bps
        )
        x_z = build_cn_neutrality_matrix(beta, lsize, in_idx)
        b_mat, f_sh, d_sh = risk_matrix.compute_pca_risk(t_sig, syms, window=242, n_factors=int(n_factors), horizon=horizon)
        res = solve_cn_index_enhanced(
            mu=mu, w_b=wb, w_prev=w_close_t, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
            x_z=x_z, c_buy=c_buy, c_sell=c_sell, k_imp=k_imp, adv_20_rmb=adv20,
            can_buy=can_buy, exit_only=exit_only, is_suspended=is_susp_t,
            lam=lam, rho=rho, aum=nav_close_t, participation=participation,
            w_active_max=w_active_max, horizon=horizon, opt_c=opt_c,
        )
        diag.n_solves += 1
        if res.is_failed:
            diag.n_failed += 1
        elif res.is_inaccurate:
            diag.n_inaccurate += 1
        else:
            diag.n_optimal += 1
        diag.ex_ante_tes.append(res.ex_ante_te_ann)
        diag.beta_actives.append(res.beta_active)
        diag.size_actives.append(res.size_active)

        w_target = prune_target_weights_topk(res.w, w_close_t, is_susp_t, np.zeros(n, dtype=bool), k_hold=k_hold)
        target_val = w_target * nav_open

        # Sells first (odd-lot full liquidation allowed when w_target == 0; partial sells floored to lot_size)
        sell_sh = np.zeros(n, dtype=np.int64)
        buy_sh = np.zeros(n, dtype=np.int64)
        n_blk_buy = 0
        n_blk_sell = 0
        n_lot_zeroed = 0

        for i, sym in enumerate(syms):
            px_i = px_open[i]
            if px_i <= 0.0:
                continue
            delta_val = target_val[i] - held_val_open[i]
            if delta_val < -1e-6 and sh_arr[i] > 0:
                if is_susp_e[i] or is_dn_e[i]:
                    n_blk_sell += 1
                    continue
                if sym in last_buy_date and t_exec <= last_buy_date[sym]:
                    raise AssertionError(f"T+1 VIOLATION on {sym}: sell on {t_exec} <= last_buy_date {last_buy_date[sym]}")
                if w_target[i] <= 1e-12:
                    sell_sh[i] = sh_arr[i]  # A-share allows full odd-lot liquidation
                else:
                    raw_q = int((-delta_val) // px_i)
                    sell_sh[i] = min(sh_arr[i], (raw_q // lot_size) * lot_size)
            elif delta_val > 1e-6:
                if is_susp_e[i] or is_up_e[i]:
                    n_blk_buy += 1
                    continue
                raw_q = int(delta_val // px_i)
                q_lot = (raw_q // lot_size) * lot_size
                if q_lot == 0 and raw_q > 0:
                    n_lot_zeroed += 1
                buy_sh[i] = q_lot

        gross_sell = sell_sh.astype(np.float64) * px_open
        u_sell_w = gross_sell / nav_open
        tc_sell_lin_rmb = float(np.sum(c_sell * gross_sell))
        tc_sell_imp_rmb = float(np.sum(k_imp * (u_sell_w ** 1.5)) * nav_open)
        avail_cash_rmb = max(0.0, cash_open_rmb + float(np.sum(gross_sell)) - tc_sell_lin_rmb - tc_sell_imp_rmb)

        def _buy_spend(bsh: np.ndarray) -> tuple[float, float, float, float]:
            gb = bsh.astype(np.float64) * px_open
            ub = gb / nav_open
            lin = float(np.sum(c_buy * gb))
            imp = float(np.sum(k_imp * (ub ** 1.5)) * nav_open)
            return float(np.sum(gb)), lin, imp, float(np.sum(gb)) + lin + imp

        # Scale buys proportionally floored to 100-share lots until avail_cash_rmb is respected
        gross_buy_tot, tc_buy_lin_rmb, tc_buy_imp_rmb, spend_tot = _buy_spend(buy_sh)
        if spend_tot > avail_cash_rmb + 1e-9:
            for _ in range(4):
                if spend_tot <= avail_cash_rmb:
                    break
                scale = max(0.0, (avail_cash_rmb * (1.0 - 1e-6)) / spend_tot)
                buy_sh = ((buy_sh.astype(np.float64) * scale).astype(np.int64) // lot_size) * lot_size
                gross_buy_tot, tc_buy_lin_rmb, tc_buy_imp_rmb, spend_tot = _buy_spend(buy_sh)
            # Fine-grained 1-lot trim loop guaranteeing strict cash >= 0
            while spend_tot > avail_cash_rmb and int(np.sum(buy_sh)) > 0:
                cand = np.flatnonzero(buy_sh >= lot_size)
                # Drop 1 lot from the largest planned buy RMB order
                drop_i = int(cand[np.argmax(buy_sh[cand].astype(np.float64) * px_open[cand])])
                buy_sh[drop_i] -= lot_size
                gross_buy_tot, tc_buy_lin_rmb, tc_buy_imp_rmb, spend_tot = _buy_spend(buy_sh)

        # Hard 100-share buy rounding invariant
        if np.any(buy_sh % lot_size != 0):
            raise AssertionError("Non-integer 100-share buy lot detected!")

        cash_post_rmb = avail_cash_rmb - spend_tot
        if cash_post_rmb < 0.0 and cash_post_rmb >= -1e-6:
            cash_post_rmb = 0.0
        if cash_post_rmb < -1e-6:
            raise AssertionError(f"Self-financing violated on {t_exec}: cash_post_rmb={cash_post_rmb:.3e}")

        sh_post = sh_arr - sell_sh + buy_sh
        for i, sym in enumerate(syms):
            if buy_sh[i] > 0:
                last_buy_date[sym] = t_exec

        gross_buy_vec = buy_sh.astype(np.float64) * px_open
        tc_tot_rmb = tc_sell_lin_rmb + tc_sell_imp_rmb + tc_buy_lin_rmb + tc_buy_imp_rmb
        to_1w = 0.5 * float(np.sum(gross_buy_vec + gross_sell)) / nav_open

        w_post = (sh_post.astype(np.float64) * px_open) / nav_open
        a_post = w_post - wb
        exp_post = x_z.T @ a_post
        tot_lot_zeroed += n_lot_zeroed

        # Close[t+1] mark-to-market + terminal delisting liquidation (-50 bps)
        px_close_e = np.where((~is_susp_e) & (raw_c_e > 0.0), raw_c_e, px_open)
        end_val_raw = sh_post.astype(np.float64) * px_close_e
        delist_val = float(np.sum(end_val_raw[is_term_e]))
        delist_loss_rmb = delist_val * float(delist_penalty)
        delist_cash_rmb = delist_val * (1.0 - float(delist_penalty))

        new_held: dict[str, int] = {}
        new_adj_c: dict[str, float] = {}
        new_raw_c: dict[str, float] = {}
        kept_val = 0.0
        for i, sym in enumerate(syms):
            if is_term_e[i] or sh_post[i] <= 0:
                continue
            new_held[sym] = int(sh_post[i])
            new_adj_c[sym] = adj_c_e[i] if (not is_susp_e[i] and adj_c_e[i] > 0.0) else adj_c_t[i]
            new_raw_c[sym] = px_close_e[i]
            kept_val += float(end_val_raw[i])

        cash_rmb = float(cash_post_rmb + delist_cash_rmb)
        nav_close = float(cash_rmb + kept_val)
        net_ret = nav_close / nav_prev_close - 1.0
        gross_ret = (nav_close + tc_tot_rmb) / nav_prev_close - 1.0
        if t_exec not in bench_map or bench_map[t_exec] is None:
            raise ValueError(f"Missing/null benchmark return on execution date {t_exec}")
        bench_ret = float(bench_map[t_exec])

        held_shares = new_held
        last_close_adj = new_adj_c
        last_close_raw = new_raw_c
        nav_prev_close = nav_close

        out_rows.append({
            "trade_date": t_exec,
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "bench_ret": bench_ret,
            "excess_ret": net_ret - bench_ret,
            "gross_excess": gross_ret - bench_ret,
            "tc_cost": tc_tot_rmb / (nav_open if nav_open > 0 else 1.0),
            "tc_lin_cost": (tc_sell_lin_rmb + tc_buy_lin_rmb) / nav_open,
            "tc_imp_cost": (tc_sell_imp_rmb + tc_buy_imp_rmb) / nav_open,
            "turnover_1w": to_1w,
            "cash_weight": cash_rmb / nav_close,
            "n_holdings": int(len(new_held)),
            "n_lot_zeroed": n_lot_zeroed,
            "n_blocked_buy": n_blk_buy,
            "n_blocked_sell": n_blk_sell,
            "ex_ante_te_ann": res.ex_ante_te_ann,
            "beta_active": float(exp_post[0]),
            "size_active": float(exp_post[1]),
            "delist_loss": delist_loss_rmb / nav_open,
            "nav_rmb": nav_close,
            "solver_status": res.status,
        })

    d_out = diag.to_dict()
    d_out["tot_lot_zeroed"] = tot_lot_zeroed
    return pl.DataFrame(out_rows), d_out
