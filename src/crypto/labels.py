"""Exact open-to-open perpetual total-return labels (price + funding) & QR residualization."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from crypto.config import (
    BETA_MIN_OBS,
    BETA_WINDOW_BARS,
    DELIST_STRESS_PENALTY,
    HUBER_CLIP,
    VOL_WINDOW_BARS,
)


def compute_crypto_forward_returns(
    df_univ: pl.DataFrame,
    horizon: int = 3,
    delist_penalty: float = DELIST_STRESS_PENALTY,
) -> pl.DataFrame:
    """Compute exact open-to-open total perpetual return for ``horizon`` 8h bars.

    Timeline for signal observed at close of bar ``t``:
      - Enter at ``open[t+1]`` (start of bar ``t+1``).
      - Hold across bars ``t+1 .. t+H`` (paying ``funding_sum[t+1 .. t+H]``).
      - Exit at ``open[t+H+1]`` (start of bar ``t+H+1``).
      - Sign convention: Binance ``funding_rate > 0`` means LONG pays SHORT.
        So long total return = ``(O[t+H+1] / O[t+1] - 1) - sum_{s=t+1}^{t+H} funding[s]``.
      - Delisting truncation: if symbol ends at ``tau`` in ``[t+1, t+H]``, exit at
        ``close[tau] * (1 - delist_penalty)`` and record ``exit_ts = bar_close_ts[tau]``.
    """
    has_seg = "segment_id" in df_univ.columns
    sort_cols = ["symbol", "segment_id", "bar_open_ts"] if has_seg else ["symbol", "bar_open_ts"]
    ordered = df_univ.sort(sort_cols)
    n = len(ordered)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    fwd_price = np.full(n, np.nan, dtype=np.float64)
    fwd_fund = np.full(n, np.nan, dtype=np.float64)
    delist_trunc = np.zeros(n, dtype=bool)
    censored = np.zeros(n, dtype=bool)
    exit_ns = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)

    if n == 0:
        return ordered.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fwd_ret_total"),
            pl.lit(None, dtype=pl.Float64).alias("fwd_ret_price"),
            pl.lit(None, dtype=pl.Float64).alias("fwd_funding_cost"),
            pl.lit(False).alias("label_delist_truncated"),
            pl.lit(False).alias("label_censored"),
            pl.lit(None, dtype=ordered.schema["bar_open_ts"]).alias("exit_ts"),
        )

    sym_arr = ordered["symbol"].to_numpy()
    seg_arr = ordered["segment_id"].fill_null(0).to_numpy() if has_seg else np.zeros(n, dtype=np.int32)
    open_arr = np.asarray(ordered["open"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    close_arr = np.asarray(ordered["close"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    fund_arr = np.asarray(
        ordered["funding_sum"].fill_null(0.0).to_numpy() if "funding_sum" in ordered.columns else np.zeros(n),
        dtype=np.float64,
    )
    term_arr = (
        ordered["is_terminal_bar"].fill_null(False).to_numpy().astype(bool, copy=False)
        if "is_terminal_bar" in ordered.columns
        else np.zeros(n, dtype=bool)
    )
    ts_dtype = ordered.schema["bar_open_ts"]
    ts_int = ordered["bar_open_ts"].to_physical().to_numpy().astype(np.int64, copy=False)
    ts_ms = ordered["bar_open_ts"].dt.epoch("ms").to_numpy().astype(np.int64, copy=False)
    close_ts_int = (
        ordered["bar_close_ts"].to_physical().to_numpy().astype(np.int64, copy=False)
        if "bar_close_ts" in ordered.columns
        else ts_int
    )

    gap_ms_thresh = 24 * 3600 * 1000
    starts = [0]
    if n > 1:
        brk = (
            (sym_arr[1:] != sym_arr[:-1])
            | (seg_arr[1:] != seg_arr[:-1])
            | ((ts_ms[1:] - ts_ms[:-1]) >= gap_ms_thresh)
        )
        starts.extend((np.flatnonzero(brk) + 1).tolist())
    ends = starts[1:] + [n]

    h = int(horizon)
    for s0, s1 in zip(starts, ends):
        o = open_arr[s0:s1]
        c = close_arr[s0:s1]
        f = fund_arr[s0:s1]
        tm = term_arr[s0:s1]
        ti = ts_int[s0:s1]
        cti = close_ts_int[s0:s1]
        seg_len = s1 - s0

        for t in range(seg_len):
            g = s0 + t
            if tm[t]:
                # Cannot enter on/after a terminal bar
                continue
            entry = t + 1
            if entry >= seg_len:
                censored[g] = True
                continue
            o_in = o[entry]
            if not np.isfinite(o_in) or o_in <= 0.0:
                continue

            target_exit = t + h + 1
            if target_exit < seg_len and not np.any(tm[entry:target_exit]):
                o_out = o[target_exit]
                if not np.isfinite(o_out) or o_out <= 0.0:
                    continue
                p_ret = o_out / o_in - 1.0
                f_cost = float(np.sum(f[entry:target_exit]))
                fwd_price[g] = p_ret
                fwd_fund[g] = f_cost
                fwd_ret[g] = p_ret - f_cost
                exit_ns[g] = int(ti[target_exit])
            else:
                # Check if delisted inside [entry, min(target_exit, seg_len-1)]
                hi = min(target_exit, seg_len)
                term_hits = np.flatnonzero(tm[entry:hi])
                if term_hits.size > 0:
                    tau = entry + int(term_hits[0])
                    c_out = c[tau]
                    if np.isfinite(c_out) and c_out > 0.0:
                        p_ret = (c_out * (1.0 - float(delist_penalty))) / o_in - 1.0
                        f_cost = float(np.sum(f[entry : tau + 1]))
                        fwd_price[g] = p_ret
                        fwd_fund[g] = f_cost
                        fwd_ret[g] = p_ret - f_cost
                        delist_trunc[g] = True
                        exit_ns[g] = int(cti[tau])
                else:
                    censored[g] = True

    min_i64 = np.iinfo(np.int64).min
    out = ordered.with_columns(
        pl.Series("fwd_ret_total", fwd_ret, dtype=pl.Float64).fill_nan(None),
        pl.Series("fwd_ret_price", fwd_price, dtype=pl.Float64).fill_nan(None),
        pl.Series("fwd_funding_cost", fwd_fund, dtype=pl.Float64).fill_nan(None),
        pl.Series("label_delist_truncated", delist_trunc, dtype=pl.Boolean),
        pl.Series("label_censored", censored, dtype=pl.Boolean),
        pl.when(pl.Series(exit_ns != min_i64))
        .then(pl.Series(exit_ns, dtype=pl.Int64).cast(ts_dtype))
        .otherwise(pl.lit(None, dtype=ts_dtype))
        .alias("exit_ts"),
    )
    return out.sort(["bar_open_ts", "symbol"])


def compute_crypto_exposures(
    df: pl.DataFrame,
    horizon: int = 3,
    beta_window: int = BETA_WINDOW_BARS,
    beta_min_obs: int = BETA_MIN_OBS,
    vol_window: int = VOL_WINDOW_BARS,
) -> pl.DataFrame:
    """Attach strictly causal BTC/ETH betas, log_qvol_14d, vol_14d, and sigma_res_H."""
    btc = (
        df.filter(pl.col("symbol") == "BTCUSDT")
        .select(["bar_open_ts", pl.col("ret_bar").alias("__btc_ret__")])
        .unique(subset=["bar_open_ts"], keep="last")
    )
    eth = (
        df.filter(pl.col("symbol") == "ETHUSDT")
        .select(["bar_open_ts", pl.col("ret_bar").alias("__eth_ret__")])
        .unique(subset=["bar_open_ts"], keep="last")
    )
    sqrt_h = float(np.sqrt(float(horizon)))
    part_cols = ["symbol", "segment_id"] if "segment_id" in df.columns else ["symbol"]
    out = (
        df.join(btc, on="bar_open_ts", how="left")
        .join(eth, on="bar_open_ts", how="left")
        .sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.rolling_cov("ret_bar", "__btc_ret__", window_size=beta_window, min_samples=beta_min_obs)
            .over(part_cols)
            .alias("__cb__"),
            pl.col("__btc_ret__").rolling_var(window_size=beta_window, min_samples=beta_min_obs).over(part_cols).alias("__vb__"),
            pl.rolling_cov("ret_bar", "__eth_ret__", window_size=beta_window, min_samples=beta_min_obs)
            .over(part_cols)
            .alias("__ce__"),
            pl.col("__eth_ret__").rolling_var(window_size=beta_window, min_samples=beta_min_obs).over(part_cols).alias("__ve__"),
            pl.col("ret_bar").rolling_std(window_size=vol_window, min_samples=max(12, vol_window // 3)).over(part_cols).alias("vol_14d"),
            pl.when(pl.col("adv_usd_14d").is_not_null() & (pl.col("adv_usd_14d") > 0.0))
            .then(pl.col("adv_usd_14d").log())
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("log_qvol_14d"),
        )
        .with_columns(
            pl.when(pl.col("__vb__").is_not_null() & (pl.col("__vb__") > 1e-12))
            .then((pl.col("__cb__") / pl.col("__vb__")).clip(-3.0, 5.0))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("beta_btc_30d"),
            pl.when(pl.col("__ve__").is_not_null() & (pl.col("__ve__") > 1e-12))
            .then((pl.col("__ce__") / pl.col("__ve__")).clip(-3.0, 5.0))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("beta_eth_30d"),
            (pl.col("vol_14d") * sqrt_h).alias("sigma_res_h"),
        )
        .drop(["__cb__", "__vb__", "__ce__", "__ve__"])
        .sort(["bar_open_ts", "symbol"])
    )
    return out


def residualize_crypto_targets(
    df: pl.DataFrame,
    huber_clip: float = HUBER_CLIP,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Bar-by-bar QR residualization against [1, beta_btc_30d, beta_eth_30d, log_qvol_14d, vol_14d]."""
    ordered = df.sort(["bar_open_ts", "symbol"])
    n = len(ordered)
    r_res = np.full(n, np.nan, dtype=np.float64)
    y_huber = np.full(n, np.nan, dtype=np.float64)
    y_rank = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return ordered.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("r_res"),
            pl.lit(None, dtype=pl.Float64).alias("y_huber"),
            pl.lit(None, dtype=pl.Float64).alias("y_rank"),
        ), {"max_orth_err": 0.0, "max_dollar_err": 0.0, "n_bars": 0}

    ts_arr = ordered["bar_open_ts"].to_numpy()
    in_u = ordered["in_universe"].fill_null(False).to_numpy().astype(bool, copy=False)
    yr = np.asarray(ordered["fwd_ret_total"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    bb = np.asarray(ordered["beta_btc_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    be = np.asarray(ordered["beta_eth_30d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    lq = np.asarray(ordered["log_qvol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    vl = np.asarray(ordered["vol_14d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    sig_h = np.asarray(ordered["sigma_res_h"].fill_null(np.nan).to_numpy(), dtype=np.float64)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(n)

    max_orth = 0.0
    max_dol = 0.0
    n_bars = 0

    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        m = in_u[s:e] & np.isfinite(yr[s:e]) & np.isfinite(bb[s:e]) & np.isfinite(be[s:e]) & np.isfinite(lq[s:e]) & np.isfinite(vl[s:e])
        loc = np.flatnonzero(m)
        if len(loc) <= 8:
            continue
        gi = s + loc
        x = np.column_stack([np.ones(len(gi)), bb[gi], be[gi], lq[gi], vl[gi]])
        y = yr[gi]
        theta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        res = y - x @ theta
        r_res[gi] = res
        max_orth = max(max_orth, float(np.max(np.abs(x.T @ res))))
        max_dol = max(max_dol, float(abs(np.sum(res))))

        sh = sig_h[gi]
        ok_s = np.isfinite(sh) & (sh > 1e-8)
        yh = np.full(len(res), np.nan, dtype=np.float64)
        yh[ok_s] = np.clip(res[ok_s] / sh[ok_s], -float(huber_clip), float(huber_clip))
        y_huber[gi] = yh

        rk = rankdata(res, method="average")
        u = np.clip((rk - 0.5) / float(len(res)), 1e-4, 1.0 - 1e-4)
        y_rank[gi] = norm.ppf(u)
        n_bars += 1

    out = ordered.with_columns(
        pl.Series("r_res", r_res, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_huber", y_huber, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_rank", y_rank, dtype=pl.Float64).fill_nan(None),
    )
    return out, {"max_orth_err": max_orth, "max_dollar_err": max_dol, "n_bars": n_bars}
