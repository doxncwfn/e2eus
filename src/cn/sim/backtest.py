"""Self-financing T+1 / limit-up-down open-(t+1) backtest engine & DSR/DIR for src/cn."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm, skew

from cn.config import (
    DEFAULT_AUM,
    DEFAULT_ETA,
    DEFAULT_HORIZON,
    DELIST_STRESS_PENALTY,
    MAX_ACTIVE_WEIGHT,
    MAX_PARTICIPATION,
    TRADING_DAYS_PER_YEAR,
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

EULER_GAMMA = 0.5772156649015329


def deflated_ir(
    excess_rets: np.ndarray,
    n_trials: int,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe / Information Ratio probability."""
    r = np.asarray(excess_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 30:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_hat = float(np.mean(r) / sd)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))
    n = max(1, int(n_trials))
    if n <= 1:
        sr_star = 0.0
    else:
        # Approximate cross-trial SR variance on non-annualized scale (conservative 1/sqrt(T))
        v_sr = 1.0 / float(t_len - 1)
        z1 = norm.ppf(1.0 - 1.0 / float(n))
        z2 = norm.ppf(1.0 - 1.0 / (float(n) * math.e))
        sr_star = float(math.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))
    denom_sq = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 1e-12:
        return 0.0
    z = (sr_hat - sr_star) * math.sqrt(float(t_len - 1)) / math.sqrt(denom_sq)
    return float(norm.cdf(z))


def _apply_open_execution(
    syms: list[str],
    w_open: np.ndarray,
    cash_open: float,
    w_target: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    k_imp: np.ndarray,
    is_susp_exec: np.ndarray,
    is_up_exec: np.ndarray,
    is_dn_exec: np.ndarray,
    t_exec: date,
    last_buy_date: dict[str, date],
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float, float, int, int]:
    """Execute planned trades at open-(t+1) with limit-up/down, T+1 & strict self-financing cash."""
    dw_plan = w_target - w_open
    u_buy = np.maximum(dw_plan, 0.0)
    u_sell = np.maximum(-dw_plan, 0.0)

    n_blk_buy = int(np.sum((u_buy > 1e-9) & (is_susp_exec | is_up_exec)))
    n_blk_sell = int(np.sum((u_sell > 1e-9) & (is_susp_exec | is_dn_exec)))

    u_buy = np.where(is_susp_exec | is_up_exec, 0.0, u_buy)
    u_sell = np.where(is_susp_exec | is_dn_exec, 0.0, u_sell)

    # Strict T+1 assertion: cannot sell shares bought on the same day
    for i, sym in enumerate(syms):
        if u_sell[i] > 1e-12 and sym in last_buy_date:
            if t_exec <= last_buy_date[sym]:
                raise AssertionError(
                    f"T+1 VIOLATION on {sym}: attempted sell on {t_exec} <= last_buy_date {last_buy_date[sym]}"
                )

    sell_gross = float(np.sum(u_sell))
    tc_sell_lin = float(np.sum(c_sell * u_sell))
    tc_sell_imp = float(np.sum(k_imp * (u_sell ** 1.5)))
    avail_cash = max(0.0, float(cash_open) + sell_gross - tc_sell_lin - tc_sell_imp)

    # Proportional buy scaling (3-step fixed-point) for 100% self-financing cash_post_open >= 0
    for _ in range(3):
        buy_gross = float(np.sum(u_buy))
        if buy_gross <= 1e-15:
            break
        tc_buy_lin = float(np.sum(c_buy * u_buy))
        tc_buy_imp = float(np.sum(k_imp * (u_buy ** 1.5)))
        buy_spend = buy_gross + tc_buy_lin + tc_buy_imp
        if buy_spend <= avail_cash + 1e-12:
            break
        scale = max(0.0, (avail_cash * (1.0 - 1e-10)) / buy_spend)
        u_buy = u_buy * scale

    buy_gross = float(np.sum(u_buy))
    tc_buy_lin = float(np.sum(c_buy * u_buy))
    tc_buy_imp = float(np.sum(k_imp * (u_buy ** 1.5)))
    tc_lin = tc_buy_lin + tc_sell_lin
    tc_imp = tc_buy_imp + tc_sell_imp
    tc_tot = tc_lin + tc_imp

    w_post = np.maximum(0.0, w_open + u_buy - u_sell)
    cash_post = float(cash_open) + sell_gross - buy_gross - tc_tot
    if cash_post < 0.0 and cash_post >= -1e-9:
        cash_post = 0.0
    if cash_post < -1e-9:
        raise AssertionError(f"Self-financing violated on {t_exec}: cash_post={cash_post:.3e}")

    for i, sym in enumerate(syms):
        if u_buy[i] > 1e-12:
            last_buy_date[sym] = t_exec

    return w_post, cash_post, u_buy, u_sell, tc_lin, tc_imp, n_blk_buy, n_blk_sell


def _slice_by_date(df: pl.DataFrame) -> dict[date, pl.DataFrame]:
    s = df.sort(["trade_date", "symbol"])
    if len(s) == 0:
        return {}
    dt_arr = s["trade_date"].to_physical().to_numpy()
    dt_vals = s["trade_date"].to_list()
    bounds = [0]
    if len(s) > 1:
        bounds.extend((np.flatnonzero(dt_arr[1:] != dt_arr[:-1]) + 1).tolist())
    bounds.append(len(s))
    return {dt_vals[bounds[i]]: s.slice(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)}


def _build_day_lookup(day_df: pl.DataFrame, cols: tuple[str, ...]) -> dict[str, tuple[Any, ...]]:
    syms = day_df["symbol"].to_list()
    col_lists = [day_df[c].to_list() for c in cols]
    return {str(sym): tuple(cl[i] for cl in col_lists) for i, sym in enumerate(syms)}


def _run_engine(
    df_panel: pl.DataFrame,
    df_bench: pl.DataFrame,
    risk_matrix: CnReturnMatrix | None,
    eval_start: date,
    eval_end: date,
    mode: str,
    lam: float = 2.0,
    rho: float = 25.0,
    aum: float = DEFAULT_AUM,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    flat_stamp_10bps: bool = False,
    horizon: int = DEFAULT_HORIZON,
    opt_c: float = 1.0,
    participation: float = MAX_PARTICIPATION,
    w_active_max: float = MAX_ACTIVE_WEIGHT,
    n_factors: int = 20,
    rebalance_every: int = 1,
    delist_penalty: float = DELIST_STRESS_PENALTY,
    allow_vault: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    if not allow_vault:
        assert_vault_locked(df_panel, "trade_date", VAULT_START)
        if eval_end >= VAULT_START:
            raise ValueError(f"CN VAULT LOCKED: eval_end={eval_end} >= {VAULT_START}")

    need_cols = [
        "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
        "in_csi1000", "can_buy", "exit_only", "bench_weight",
        "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
    ]
    if "mu" in df_panel.columns:
        need_cols.append("mu")
    sub = df_panel.select(need_cols).filter(pl.col("trade_date") <= pl.lit(eval_end)).sort(["trade_date", "symbol"])
    slices = _slice_by_date(sub)
    all_dates = sorted(slices.keys())
    eval_dates = [d for d in all_dates if eval_start <= d <= eval_end]

    b_sub = df_bench.select(["trade_date", "bench_ret"]).filter(
        (pl.col("trade_date") >= eval_start) & (pl.col("trade_date") <= eval_end)
    )
    bench_map: dict[date, float | None] = {
        r["trade_date"]: (float(r["bench_ret"]) if r["bench_ret"] is not None else None)
        for r in b_sub.iter_rows(named=True)
    }

    w_close: dict[str, float] = {}
    cash_close = 1.0
    last_buy_date: dict[str, date] = {}
    diag = CnOptDiagnostics()
    out_rows: list[dict[str, Any]] = []

    sig_cols = (
        "adj_close", "in_csi1000", "can_buy", "exit_only", "is_suspended",
        "bench_weight", "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb",
        "half_spread_est", "mu",
    ) if "mu" in sub.columns else (
        "adj_close", "in_csi1000", "can_buy", "exit_only", "is_suspended",
        "bench_weight", "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb",
        "half_spread_est",
    )
    exec_cols = ("adj_open", "adj_close", "is_suspended", "is_open_limit_up", "is_open_limit_down", "is_terminal_day")

    for step_i in range(len(eval_dates) - 1):
        t_sig = eval_dates[step_i]
        t_exec = eval_dates[step_i + 1]
        d_sig = slices[t_sig]
        d_exec = slices[t_exec]
        sig_lk = _build_day_lookup(d_sig, sig_cols)
        exec_lk = _build_day_lookup(d_exec, exec_cols)

        # Active symbol union: in_csi1000 today OR currently held
        held_syms = [s for s, w in w_close.items() if w > 1e-10]
        csi_syms = d_sig.filter(pl.col("in_csi1000").fill_null(False))["symbol"].to_list()
        syms = sorted(set(csi_syms) | set(held_syms))
        n = len(syms)
        if n == 0:
            continue

        # Extract signal-day vectors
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
        has_mu = "mu" in sub.columns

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
                if has_mu and row[11] is not None:
                    mu[i] = float(row[11])

        wb_sum = float(np.sum(wb))
        if wb_sum > 0.0:
            wb = wb / wb_sum

        # Extract execution-day (open t+1 -> close t+1) vectors
        adj_o_e = np.zeros(n, dtype=np.float64)
        adj_c_e = np.zeros(n, dtype=np.float64)
        is_susp_e = np.ones(n, dtype=bool)
        is_up_e = np.zeros(n, dtype=bool)
        is_dn_e = np.zeros(n, dtype=bool)
        is_term_e = np.zeros(n, dtype=bool)
        for i, sym in enumerate(syms):
            er = exec_lk.get(sym)
            if er is not None:
                adj_o_e[i] = float(er[0]) if er[0] is not None else 0.0
                adj_c_e[i] = float(er[1]) if er[1] is not None else 0.0
                is_susp_e[i] = bool(er[2]) if er[2] is not None else True
                is_up_e[i] = bool(er[3]) if er[3] is not None else False
                is_dn_e[i] = bool(er[4]) if er[4] is not None else False
                is_term_e[i] = bool(er[5]) if er[5] is not None else False

        # Overnight drift close[t] -> open[t+1]
        r_on = np.where(
            (~is_susp_e) & (adj_o_e > 0.0) & (adj_c_t > 0.0),
            adj_o_e / adj_c_t - 1.0,
            0.0,
        )
        v_open = float(cash_close + np.sum(w_prev * (1.0 + r_on)))
        w_open = (w_prev * (1.0 + r_on)) / v_open
        cash_open = float(cash_close) / v_open

        # Asymmetric cost vectors (exact parity between optimizer and backtest)
        c_buy, c_sell, k_imp = compute_cn_cost_vectors(
            t_exec, hs, vol20, adv20, aum=aum, eta=eta, cost_mult=cost_mult, flat_stamp_10bps=flat_stamp_10bps
        )

        # Target weights
        ex_te = 0.0
        b_act = 0.0
        s_act = 0.0
        status = "skip"
        x_z = build_cn_neutrality_matrix(beta, lsize, in_idx)
        if mode == "index_enhanced":
            if step_i % max(1, int(rebalance_every)) == 0:
                assert risk_matrix is not None
                b_mat, f_sh, d_sh = risk_matrix.compute_pca_risk(t_sig, syms, window=242, n_factors=int(n_factors), horizon=horizon)
                res = solve_cn_index_enhanced(
                    mu=mu, w_b=wb, w_prev=w_prev, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
                    x_z=x_z, c_buy=c_buy, c_sell=c_sell, k_imp=k_imp, adv_20_rmb=adv20,
                    can_buy=can_buy, exit_only=exit_only, is_suspended=is_susp_t,
                    lam=lam, rho=rho, aum=aum, participation=participation,
                    w_active_max=w_active_max, horizon=horizon, opt_c=opt_c,
                )
                w_target = res.w
                status = res.status
                ex_te = res.ex_ante_te_ann
                b_act = res.beta_active
                s_act = res.size_active
                diag.n_solves += 1
                if res.is_failed:
                    diag.n_failed += 1
                elif res.is_inaccurate:
                    diag.n_inaccurate += 1
                else:
                    diag.n_optimal += 1
                diag.ex_ante_tes.append(ex_te)
                diag.beta_actives.append(b_act)
                diag.size_actives.append(s_act)
            else:
                w_target = w_open.copy()
        elif mode == "equal_weight":
            if step_i % max(1, int(rebalance_every)) == 0:
                ew_mask = in_idx & can_buy & (~is_susp_t)
                cnt = float(np.sum(ew_mask))
                w_target = np.where(ew_mask, 1.0 / cnt if cnt > 0.0 else 0.0, 0.0)
                status = "equal_weight"
            else:
                w_target = w_open.copy()
        else:
            raise ValueError(f"Unknown backtest mode: {mode!r}")

        # Open-(t+1) execution with T+1, limits & strict self-financing cash
        w_post, cash_post, u_buy, u_sell, tc_lin, tc_imp, n_blk_b, n_blk_s = _apply_open_execution(
            syms, w_open, cash_open, w_target, c_buy, c_sell, k_imp,
            is_susp_e, is_up_e, is_dn_e, t_exec, last_buy_date,
        )
        tc_tot = tc_lin + tc_imp
        to_1w = 0.5 * float(np.sum(u_buy + u_sell))

        # Intraday drift open[t+1] -> close[t+1] + delisting terminal liquidation
        r_id = np.where(
            (~is_susp_e) & (adj_o_e > 0.0) & (adj_c_e > 0.0),
            adj_c_e / adj_o_e - 1.0,
            0.0,
        )
        end_w_raw = w_post * (1.0 + r_id)
        delist_loss = float(np.sum(end_w_raw[is_term_e]) * float(delist_penalty))
        delist_cash = float(np.sum(end_w_raw[is_term_e]) * (1.0 - float(delist_penalty)))
        end_w_keep = np.where(is_term_e, 0.0, end_w_raw)

        v_close_net = float(cash_post + delist_cash + np.sum(end_w_keep))
        net_ret = v_open * v_close_net - 1.0
        gross_ret = v_open * (v_close_net + tc_tot) - 1.0
        if t_exec not in bench_map or bench_map[t_exec] is None:
            raise ValueError(f"Missing/null benchmark return on execution date {t_exec}")
        bench_ret = float(bench_map[t_exec])
        excess_ret = net_ret - bench_ret
        gross_excess = gross_ret - bench_ret

        # Compute realized active exposures post-execution
        a_post = w_post - wb
        exp_post = x_z.T @ a_post
        w_close = {syms[i]: float(end_w_keep[i] / v_close_net) for i in range(n) if end_w_keep[i] > 1e-12}
        cash_close = float((cash_post + delist_cash) / v_close_net)

        out_rows.append({
            "trade_date": t_exec,
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "bench_ret": bench_ret,
            "excess_ret": excess_ret,
            "gross_excess": gross_excess,
            "tc_cost": v_open * tc_tot,
            "tc_lin_cost": v_open * tc_lin,
            "tc_imp_cost": v_open * tc_imp,
            "turnover_1w": to_1w,
            "cash_weight": cash_close,
            "n_blocked_buy": n_blk_b,
            "n_blocked_sell": n_blk_s,
            "ex_ante_te_ann": ex_te,
            "beta_active": float(exp_post[0]),
            "size_active": float(exp_post[1]),
            "delist_loss": delist_loss,
            "solver_status": status,
        })

    return pl.DataFrame(out_rows), diag.to_dict()


def run_cn_backtest(
    df_panel: pl.DataFrame,
    df_bench: pl.DataFrame,
    risk_matrix: CnReturnMatrix,
    eval_start: date,
    eval_end: date,
    **kwargs: Any,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    return _run_engine(df_panel, df_bench, risk_matrix, eval_start, eval_end, mode="index_enhanced", **kwargs)


def run_cn_equal_weight_baseline(
    df_panel: pl.DataFrame,
    df_bench: pl.DataFrame,
    eval_start: date,
    eval_end: date,
    rebalance_every: int = 20,
    **kwargs: Any,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    return _run_engine(
        df_panel, df_bench, None, eval_start, eval_end,
        mode="equal_weight", rebalance_every=rebalance_every, **kwargs,
    )


def summarize_cn_backtest(
    daily_df: pl.DataFrame,
    n_trials: int = 1,
    opt_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(daily_df) == 0:
        return {"n_days": 0, "net_ir": 0.0, "net_excess_ann": 0.0, "realized_te_ann": 0.0, "max_active_dd": 0.0}

    ex_net = daily_df["excess_ret"].to_numpy().astype(np.float64)
    ex_gr = daily_df["gross_excess"].to_numpy().astype(np.float64)
    tc = daily_df["tc_cost"].to_numpy().astype(np.float64)
    to = daily_df["turnover_1w"].to_numpy().astype(np.float64)
    ann_sq = math.sqrt(TRADING_DAYS_PER_YEAR)

    sd_n = float(np.std(ex_net, ddof=1)) if len(ex_net) > 1 else 0.0
    sd_g = float(np.std(ex_gr, ddof=1)) if len(ex_gr) > 1 else 0.0
    net_ir = float(np.mean(ex_net) / sd_n * ann_sq) if sd_n > 1e-12 else 0.0
    gr_ir = float(np.mean(ex_gr) / sd_g * ann_sq) if sd_g > 1e-12 else 0.0

    eq_ex = np.cumprod(1.0 + ex_net)
    pk = np.maximum.accumulate(np.concatenate(([1.0], eq_ex)))[1:]
    max_active_dd = float(np.min(eq_ex / np.where(pk > 0.0, pk, 1.0) - 1.0))

    yr_tbl = (
        daily_df.with_columns(pl.col("trade_date").dt.year().alias("yr"))
        .group_by("yr")
        .agg(pl.col("excess_ret").sum().alias("yr_ex"))
    )
    n_yrs = len(yr_tbl)
    pos_yrs = int((yr_tbl["yr_ex"] > 0.0).sum()) if n_yrs > 0 else 0

    tot_gr = float(np.sum(ex_gr))
    tot_tc = float(np.sum(tc))

    return {
        "n_days": len(daily_df),
        "gross_excess_ann": float(np.mean(ex_gr) * TRADING_DAYS_PER_YEAR),
        "net_excess_ann": float(np.mean(ex_net) * TRADING_DAYS_PER_YEAR),
        "cum_excess_ret": float(eq_ex[-1] - 1.0),
        "gross_ir": gr_ir,
        "net_ir": net_ir,
        "realized_te_ann": float(sd_n * ann_sq),
        "max_active_dd": max_active_dd,
        "ann_to_1w": float(np.mean(to) * TRADING_DAYS_PER_YEAR),
        "ann_to_2w": float(2.0 * np.mean(to) * TRADING_DAYS_PER_YEAR),
        "tc_ann": float(np.mean(tc) * TRADING_DAYS_PER_YEAR),
        "tc_lin_ann": float(daily_df["tc_lin_cost"].mean() * TRADING_DAYS_PER_YEAR),
        "tc_imp_ann": float(daily_df["tc_imp_cost"].mean() * TRADING_DAYS_PER_YEAR),
        "cost_coverage": (tot_gr / tot_tc) if tot_tc > 1e-12 else 0.0,
        "pos_years": pos_yrs,
        "total_years": n_yrs,
        "pos_years_pct": (100.0 * pos_yrs / n_yrs) if n_yrs > 0 else 0.0,
        "mean_abs_beta_active": float(np.mean(np.abs(daily_df["beta_active"].to_numpy()))),
        "mean_abs_size_active": float(np.mean(np.abs(daily_df["size_active"].to_numpy()))),
        "min_cash_weight": float(daily_df["cash_weight"].min()),
        "mean_ex_ante_te": float(daily_df["ex_ante_te_ann"].mean()),
        "n_solver_fail": int(opt_diag.get("n_failed", 0)) if opt_diag else 0,
        "dsr": deflated_ir(ex_net, n_trials=n_trials),
    }
