"""Phase 2 Step 1: Exact daily open-execution backtest engine (excess returns, cash = 0)."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import polars as pl

from e2eus.config import (
    COMMISSION_RATE,
    DEFAULT_AUM,
    DEFAULT_BORROW_ANNUAL,
    DEFAULT_ETA,
    LINEAR_SPREAD_FLOOR,
    TRADING_DAYS_PER_YEAR,
)

_SQRT_252 = float(np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_cost_params(
    df_panel: pl.DataFrame,
    aum: float = DEFAULT_AUM,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    spread_floor: float = LINEAR_SPREAD_FLOOR,
    commission: float = COMMISSION_RATE,
    cost_mode: str = "quoted",
) -> pl.DataFrame:
    """Compute close-t linear cost ``c_i`` and 3/2-power market impact coeff ``k_i``.

    Spec v3.2.1 (default ``cost_mode="quoted"``):
      - ``c_i = cost_mult * (max(20d median quoted half-spread, 3 bps) + 2 bps)``
    Legacy stress (``cost_mode="cs_spread"``):
      - ``c_i = cost_mult * (max(0.5 * cs_spread, 3 bps) + 2 bps)``
    Impact coefficient:
      - ``k_i = cost_mult * eta * sigma_daily * sqrt(aum / adv_20)``
    """
    if cost_mode == "quoted":
        col_name = "quoted_half_spread_20d" if "quoted_half_spread_20d" in df_panel.columns else "cs_spread"
        scale = 1.0 if col_name == "quoted_half_spread_20d" else 0.5
        half_spread = pl.when(pl.col(col_name).is_not_null() & (pl.col(col_name) > 0.0)).then(
            scale * pl.col(col_name)
        ).otherwise(pl.lit(spread_floor))
    elif cost_mode == "cs_spread":
        half_spread = pl.when(pl.col("cs_spread").is_not_null() & (pl.col("cs_spread") > 0.0)).then(
            0.5 * pl.col("cs_spread")
        ).otherwise(pl.lit(spread_floor))
    else:
        raise ValueError(f"Unknown cost_mode: {cost_mode}")

    c_expr = (pl.max_horizontal(half_spread, pl.lit(spread_floor)) + pl.lit(commission)) * float(cost_mult)

    sigma_daily = (
        pl.when(pl.col("vol_20_ann").is_not_null() & (pl.col("vol_20_ann") > 0.0))
        .then(pl.col("vol_20_ann") / _SQRT_252)
        .otherwise(pl.lit(0.0))
    )
    k_expr = (
        pl.when(pl.col("adv_20").is_not_null() & (pl.col("adv_20") > 0.0))
        .then(
            float(cost_mult)
            * float(eta)
            * sigma_daily
            * (pl.lit(float(aum)) / pl.col("adv_20")).sqrt()
        )
        .otherwise(pl.lit(0.0))
    )

    return df_panel.select(
        [
            "dlycaldt",
            "permno",
            c_expr.alias("cost_c"),
            k_expr.alias("impact_k"),
        ]
    )


def summarize_backtest(daily_df: pl.DataFrame) -> dict[str, Any]:
    """Compute standard excess-return performance metrics from daily backtest output."""
    if len(daily_df) == 0:
        return {
            "n_days": 0,
            "gross_sharpe": 0.0,
            "net_sharpe": 0.0,
            "gross_ann_ret": 0.0,
            "net_ann_ret": 0.0,
            "ann_vol": 0.0,
            "max_drawdown": 0.0,
            "ann_turnover": 0.0,
            "total_tc": 0.0,
            "total_borrow": 0.0,
            "gross_per_unit_traded": 0.0,
            "cost_per_unit_traded": 0.0,
            "total_unfilled": 0,
        }

    gross = daily_df["gross_ret"].to_numpy()
    net = daily_df["net_ret"].to_numpy()
    tc = daily_df["tc_cost"].to_numpy()
    borrow = daily_df["borrow_cost"].to_numpy()
    to = daily_df["turnover"].to_numpy()

    g_std = float(np.std(gross, ddof=1)) if len(gross) > 1 else 0.0
    n_std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    gross_sharpe = float(np.mean(gross) / g_std * _SQRT_252) if g_std > 1e-12 else 0.0
    net_sharpe = float(np.mean(net) / n_std * _SQRT_252) if n_std > 1e-12 else 0.0

    # Cumulative equity & max drawdown on net excess returns
    eq = np.cumprod(1.0 + net)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = eq / peaks - 1.0
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

    total_to = float(np.sum(to))
    total_gross = float(np.sum(gross))
    total_tc = float(np.sum(tc))
    total_borrow = float(np.sum(borrow))
    total_cost = total_tc + total_borrow

    return {
        "n_days": len(daily_df),
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "gross_ann_ret": float(np.mean(gross) * TRADING_DAYS_PER_YEAR),
        "net_ann_ret": float(np.mean(net) * TRADING_DAYS_PER_YEAR),
        "ann_vol": float(n_std * _SQRT_252),
        "max_drawdown": max_dd,
        "ann_turnover": float(np.mean(to) * TRADING_DAYS_PER_YEAR),
        "total_tc": total_tc,
        "total_borrow": total_borrow,
        "gross_per_unit_traded": (total_gross / total_to) if total_to > 1e-12 else 0.0,
        "cost_per_unit_traded": (total_cost / total_to) if total_to > 1e-12 else 0.0,
        "total_unfilled": int(daily_df["n_unfilled"].sum()),
    }


def _build_day_market_index(
    market_df: pl.DataFrame,
) -> tuple[list[date], dict[date, dict[int, tuple[float, float, bool, bool]]]]:
    """Pre-index market data per date: ``permno -> (r_co, r_oc, has_open, is_delist)``.

    Exact Step 1 split:
      - Tradable open exists (``dlyopen > 0``, ``dlyclose > 0``, ``dlydelflg == 'N'``, ``dlyprcflg != 'BA'``):
        ``r_co = (1 + dlyret_clean) / (dlyclose / dlyopen) - 1``
        ``r_oc = dlyclose / dlyopen - 1``
      - No open (halt, missing open, BA, or delisting day):
        ``r_co = dlyret_clean`` (or ``0.0`` if null)
        ``r_oc = 0.0``
    """
    ordered = market_df.select(
        [
            "dlycaldt",
            "permno",
            "dlyopen",
            "dlyclose",
            "dlyret_clean",
            "dlydelflg",
            "dlyprcflg",
        ]
    ).sort(["dlycaldt", "permno"])

    has_open_expr = (
        pl.col("dlyopen").is_not_null()
        & (pl.col("dlyopen") > 0.0)
        & pl.col("dlyclose").is_not_null()
        & (pl.col("dlyclose") > 0.0)
        & (pl.col("dlydelflg") == "N")
        & (pl.col("dlyprcflg") != "BA")
    )
    ret_safe = pl.col("dlyret_clean").fill_null(0.0)
    co_ratio = pl.col("dlyclose") / pl.col("dlyopen")

    prepped = ordered.with_columns(
        has_open_expr.fill_null(False).alias("__has_open__"),
        (pl.col("dlydelflg") == "Y").fill_null(False).alias("__is_delist__"),
    ).with_columns(
        pl.when(pl.col("__has_open__"))
        .then((1.0 + ret_safe) / co_ratio - 1.0)
        .otherwise(ret_safe)
        .alias("__r_co__"),
        pl.when(pl.col("__has_open__"))
        .then(co_ratio - 1.0)
        .otherwise(pl.lit(0.0))
        .alias("__r_oc__"),
    )

    dates_np = prepped["dlycaldt"].to_numpy()
    pnos = prepped["permno"].to_numpy()
    r_co = prepped["__r_co__"].to_numpy()
    r_oc = prepped["__r_oc__"].to_numpy()
    h_op = prepped["__has_open__"].to_numpy()
    i_dl = prepped["__is_delist__"].to_numpy()

    n = len(prepped)
    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    boundaries.append(n)

    all_dates: list[date] = []
    mkt_by_date: dict[date, dict[int, tuple[float, float, bool, bool]]] = {}
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        dt = prepped["dlycaldt"][s]
        all_dates.append(dt)
        mkt_by_date[dt] = {
            int(pnos[k]): (float(r_co[k]), float(r_oc[k]), bool(h_op[k]), bool(i_dl[k]))
            for k in range(s, e)
        }
    return all_dates, mkt_by_date


def _index_by_date(
    df: pl.DataFrame,
    val_cols: tuple[str, ...],
) -> dict[date, dict[int, tuple[float, ...]]]:
    if len(df) == 0:
        return {}
    ordered = df.sort(["dlycaldt", "permno"])
    dates_np = ordered["dlycaldt"].to_numpy()
    pnos = ordered["permno"].to_numpy()
    arrays = [np.asarray(ordered[c].fill_null(0.0).to_numpy(), dtype=np.float64) for c in val_cols]

    n = len(ordered)
    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    boundaries.append(n)

    out: dict[date, dict[int, tuple[float, ...]]] = {}
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        dt = ordered["dlycaldt"][s]
        if len(val_cols) == 1:
            a0 = arrays[0]
            out[dt] = {int(pnos[k]): (float(a0[k]),) for k in range(s, e)}
        else:
            out[dt] = {
                int(pnos[k]): tuple(float(a[k]) for a in arrays)
                for k in range(s, e)
            }
    return out


def run_backtest(
    market_df: pl.DataFrame,
    weights_df: pl.DataFrame,
    cost_df: pl.DataFrame | None = None,
    borrow_annual: float = DEFAULT_BORROW_ANNUAL,
    default_c: float = LINEAR_SPREAD_FLOOR + COMMISSION_RATE,
    default_k: float = 0.0,
    eval_start: date | None = None,
    eval_end: date | None = None,
    initial_weights: dict[int, float] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run exact daily open-execution backtest on excess returns (cash = 0, no extra dividends).

    Timing:
      - Orders are sized from weights and data at close ``t``: ``dw_plan = w_target(t) - w_old(t)``.
      - Orders execute at open ``t+1``. If a name has no open (halt / missing / BA / delisting),
        its executed trade is ``0`` with NO re-optimization of other names.
      - Daily return on ``t+1``:
          ``gross = sum(w_old * r_co) + sum(w_post * r_oc)``
          ``net = gross - tc - borrow``
        with exact weight drift overnight (``w_old -> w_open``) and intraday (``w_post -> w_close``).
    """
    all_dates, mkt_by_date = _build_day_market_index(market_df)
    if len(all_dates) < 2:
        empty = pl.DataFrame(
            schema={
                "dlycaldt": pl.Date,
                "gross_ret": pl.Float64,
                "net_ret": pl.Float64,
                "pnl_co": pl.Float64,
                "pnl_oc": pl.Float64,
                "tc_cost": pl.Float64,
                "borrow_cost": pl.Float64,
                "turnover": pl.Float64,
                "gross_leverage": pl.Float64,
                "net_leverage": pl.Float64,
                "n_positions": pl.Int32,
                "n_unfilled": pl.Int32,
            }
        )
        return empty, summarize_backtest(empty)

    targets_by_sig_date = _index_by_date(weights_df, ("weight",))
    costs_by_sig_date = (
        _index_by_date(cost_df, ("cost_c", "impact_k")) if cost_df is not None else {}
    )
    daily_borrow_rate = float(borrow_annual) / TRADING_DAYS_PER_YEAR

    w_old: dict[int, float] = dict(initial_weights) if initial_weights else {}
    records: list[dict[str, Any]] = []

    for idx in range(len(all_dates) - 1):
        sig_dt = all_dates[idx]
        exec_dt = all_dates[idx + 1]

        if eval_start is not None and exec_dt < eval_start:
            # Allow initial position alignment strictly before eval_start if needed
            if sig_dt in targets_by_sig_date:
                w_old = {p: v[0] for p, v in targets_by_sig_date[sig_dt].items() if abs(v[0]) > 1e-15}
            continue
        if eval_end is not None and exec_dt > eval_end:
            break

        mkt_today = mkt_by_date[exec_dt]
        tgt_map = targets_by_sig_date.get(sig_dt)
        cost_map = costs_by_sig_date.get(sig_dt, {})

        # Orders sized at close t: dw_plan = w_target - w_old
        if tgt_map is not None:
            all_names = set(w_old.keys()) | set(tgt_map.keys())
        else:
            # No new target snapshot on sig_dt -> hold existing weights (no planned trades)
            all_names = set(w_old.keys())

        # 1) Overnight P&L on close-t weights w_old
        pnl_co = 0.0
        for p, wo in w_old.items():
            info = mkt_today.get(p)
            r_co_i = info[0] if info is not None else 0.0
            pnl_co += wo * r_co_i

        # 2) Drift w_old through overnight to open t+1
        denom_co = 1.0 + pnl_co
        if abs(denom_co) < 1e-12:
            denom_co = 1e-12

        w_post: dict[int, float] = {}
        tc_total = 0.0
        turnover = 0.0
        n_unfilled = 0

        for p in all_names:
            wo = w_old.get(p, 0.0)
            wt = tgt_map[p][0] if (tgt_map is not None and p in tgt_map) else wo
            dw_plan = wt - wo

            info = mkt_today.get(p)
            if info is None:
                # Name absent from market data on t+1 -> treat as no open, zero return
                r_co_i, r_oc_i, has_open, is_delist = 0.0, 0.0, False, False
            else:
                r_co_i, r_oc_i, has_open, is_delist = info

            if is_delist:
                # Delisted on day t+1: cashed out at r_co, no open trade, post-trade weight = 0
                if abs(dw_plan) > 1e-15:
                    n_unfilled += 1
                continue

            w_open_i = wo * (1.0 + r_co_i) / denom_co

            if has_open:
                dw_exec = dw_plan
                wp = w_open_i + dw_exec
                if abs(dw_exec) > 1e-15:
                    abs_dw = abs(dw_exec)
                    turnover += abs_dw
                    c_i, k_i = cost_map.get(p, (default_c, default_k))
                    tc_total += c_i * abs_dw + k_i * (abs_dw ** 1.5)
            else:
                # Halt / missing open / BA: trade is 0, no re-optimization of other names
                if abs(dw_plan) > 1e-15:
                    n_unfilled += 1
                wp = w_open_i

            if abs(wp) > 1e-15:
                w_post[p] = wp

        # 3) Daily borrow on post-trade short weights & intraday P&L
        borrow_total = 0.0
        pnl_oc = 0.0
        gross_lev = 0.0
        net_lev = 0.0
        for p, wp in w_post.items():
            if wp < 0.0:
                borrow_total += daily_borrow_rate * (-wp)
            info = mkt_today.get(p)
            r_oc_i = info[1] if info is not None else 0.0
            pnl_oc += wp * r_oc_i
            gross_lev += abs(wp)
            net_lev += wp

        gross_ret = pnl_co + pnl_oc
        net_ret = gross_ret - tc_total - borrow_total

        records.append(
            {
                "dlycaldt": exec_dt,
                "gross_ret": float(gross_ret),
                "net_ret": float(net_ret),
                "pnl_co": float(pnl_co),
                "pnl_oc": float(pnl_oc),
                "tc_cost": float(tc_total),
                "borrow_cost": float(borrow_total),
                "turnover": float(turnover),
                "gross_leverage": float(gross_lev),
                "net_leverage": float(net_lev),
                "n_positions": len(w_post),
                "n_unfilled": n_unfilled,
            }
        )

        # 4) Drift w_post through intraday (net of costs/borrow) to close t+1
        denom_oc = 1.0 + pnl_oc - tc_total - borrow_total
        if abs(denom_oc) < 1e-12:
            denom_oc = 1e-12
        w_next: dict[int, float] = {}
        for p, wp in w_post.items():
            info = mkt_today.get(p)
            r_oc_i = info[1] if info is not None else 0.0
            wn = wp * (1.0 + r_oc_i) / denom_oc
            if abs(wn) > 1e-15:
                w_next[p] = wn
        w_old = w_next

    daily_df = pl.DataFrame(
        records,
        schema={
            "dlycaldt": pl.Date,
            "gross_ret": pl.Float64,
            "net_ret": pl.Float64,
            "pnl_co": pl.Float64,
            "pnl_oc": pl.Float64,
            "tc_cost": pl.Float64,
            "borrow_cost": pl.Float64,
            "turnover": pl.Float64,
            "gross_leverage": pl.Float64,
            "net_leverage": pl.Float64,
            "n_positions": pl.Int32,
            "n_unfilled": pl.Int32,
        },
    )
    return daily_df, summarize_backtest(daily_df)
