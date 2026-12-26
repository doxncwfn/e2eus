"""36 strictly causal A-share cross-sectional features across 5 orthogonal families."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from cn.config import ALL_FEATURES


def _rolling_corr_and_skew_numpy(
    sym_arr: np.ndarray,
    ret_arr: np.ndarray,
    vol_arr: np.ndarray,
    window: int = 20,
    min_obs: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling corr(ret, log(vol+1)), skewness(ret), and downside_vol_ratio."""
    n = len(sym_arr)
    corr_out = np.full(n, np.nan, dtype=np.float64)
    skew_out = np.full(n, np.nan, dtype=np.float64)
    dvr_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return corr_out, skew_out, dvr_out

    starts = [0]
    if n > 1:
        starts.extend((np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1).tolist())
    ends = starts[1:] + [n]

    w = int(window)
    for s0, s1 in zip(starts, ends):
        rs = ret_arr[s0:s1]
        vs = vol_arr[s0:s1]
        lv = np.where(np.isfinite(vs) & (vs >= 0.0), np.log1p(vs), np.nan)
        m = len(rs)
        for i in range(m):
            lo = max(0, i - w + 1)
            rw = rs[lo : i + 1]
            ok_r = np.isfinite(rw)
            nr = int(np.sum(ok_r))
            if nr >= min_obs:
                rv = rw[ok_r]
                mu = float(np.mean(rv))
                dv = rv - mu
                var = float(np.mean(dv * dv))
                if var > 1e-16:
                    sd = float(np.sqrt(var))
                    skew_out[s0 + i] = float(np.mean((dv / sd) ** 3))
                    neg = rv[rv < 0.0]
                    neg_rms = float(np.sqrt(np.mean(neg * neg))) if len(neg) > 0 else 0.0
                    dvr_out[s0 + i] = neg_rms / sd
                else:
                    skew_out[s0 + i] = 0.0
                    dvr_out[s0 + i] = 0.0

            vw = lv[lo : i + 1]
            ok_c = ok_r & np.isfinite(vw)
            if int(np.sum(ok_c)) >= min_obs:
                rx = rw[ok_c]
                vx = vw[ok_c]
                rxc = rx - float(np.mean(rx))
                vxc = vx - float(np.mean(vx))
                dr = float(np.dot(rxc, rxc))
                dv2 = float(np.dot(vxc, vxc))
                if dr > 1e-16 and dv2 > 1e-16:
                    corr_out[s0 + i] = float(np.dot(rxc, vxc) / np.sqrt(dr * dv2))
                else:
                    corr_out[s0 + i] = 0.0

    return corr_out, skew_out, dvr_out


def compute_cn_features(df_exp: pl.DataFrame) -> pl.DataFrame:
    """Compute all 36 strictly causal A-share features (<= close_t) without any future leakage."""
    ordered = df_exp.sort(["symbol", "trade_date"])

    # Ensure optional columns exist
    for opt in ("turn", "adj_vwap", "bench_ret"):
        if opt not in ordered.columns:
            ordered = ordered.with_columns(pl.lit(None, dtype=pl.Float64).alias(opt))

    active = ~pl.col("is_suspended").fill_null(False)
    adj_c_act = pl.when(active & (pl.col("adj_close") > 0.0)).then(pl.col("adj_close")).otherwise(pl.lit(None, dtype=pl.Float64))
    adj_o_act = pl.when(active & (pl.col("adj_open") > 0.0)).then(pl.col("adj_open")).otherwise(pl.lit(None, dtype=pl.Float64))
    adj_h_act = pl.when(active & (pl.col("adj_high") > 0.0)).then(pl.col("adj_high")).otherwise(pl.lit(None, dtype=pl.Float64))
    adj_l_act = pl.when(active & (pl.col("adj_low") > 0.0)).then(pl.col("adj_low")).otherwise(pl.lit(None, dtype=pl.Float64))
    adj_v_act = pl.when(active & (pl.col("adj_vwap") > 0.0)).then(pl.col("adj_vwap")).otherwise(pl.lit(None, dtype=pl.Float64))
    turn_act = pl.when(active & pl.col("turn").is_not_null() & (pl.col("turn") >= 0.0)).then(pl.col("turn")).otherwise(pl.lit(None, dtype=pl.Float64))
    amt_act = pl.when(active & pl.col("amount_rmb").is_not_null() & (pl.col("amount_rmb") > 0.0)).then(pl.col("amount_rmb")).otherwise(pl.lit(None, dtype=pl.Float64))
    vol_act = pl.when(active & pl.col("volume").is_not_null() & (pl.col("volume") > 0.0)).then(pl.col("volume")).otherwise(pl.lit(None, dtype=pl.Float64))

    base = ordered.with_columns(
        adj_c_act.alias("__c__"),
        adj_o_act.alias("__o__"),
        adj_h_act.alias("__h__"),
        adj_l_act.alias("__l__"),
        adj_v_act.alias("__vwap__"),
        turn_act.alias("__turn__"),
        amt_act.alias("__amt__"),
        vol_act.alias("__vol__"),
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("__r1_raw__"),
    ).with_columns(
        pl.when(active & (~pl.col("is_suspended").shift(1).over("symbol").fill_null(True)))
        .then(pl.col("__r1_raw__"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__r1__"),
        pl.when(active & pl.col("adj_open").is_not_null() & (pl.col("adj_open") > 0.0) & pl.col("adj_close").shift(1).over("symbol").is_not_null() & (pl.col("adj_close").shift(1).over("symbol") > 0.0))
        .then((pl.col("adj_open") / pl.col("adj_close").shift(1).over("symbol")).log())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__on__"),
        pl.when(active & (pl.col("__o__") > 0.0) & (pl.col("__c__") > 0.0))
        .then((pl.col("__c__") / pl.col("__o__")).log())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__id__"),
        (pl.col("__h__") - pl.col("__l__")).alias("__rng__"),
    ).with_columns(
        # Family 1: Reversal & Overnight-Intraday (10)
        pl.col("__r1__").alias("ret_1d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(3).over("symbol") - 1.0).alias("ret_3d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(5).over("symbol") - 1.0).alias("ret_5d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(10).over("symbol") - 1.0).alias("ret_10d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0).alias("ret_20d"),
        (pl.col("adj_close") / pl.col("adj_close").shift(60).over("symbol") - 1.0).alias("ret_60d"),
        (pl.col("adj_close").shift(20).over("symbol") / pl.col("adj_close").shift(120).over("symbol") - 1.0).alias("ret_120_20d"),
        pl.col("__on__").rolling_sum(window_size=5, min_samples=2).over("symbol").alias("overnight_ret_5d"),
        pl.col("__id__").rolling_sum(window_size=5, min_samples=2).over("symbol").alias("intraday_ret_5d"),
        (pl.col("__r1__") - pl.col("beta_252d").fill_null(1.0) * pl.col("bench_ret").fill_null(0.0))
        .rolling_sum(window_size=20, min_samples=10)
        .over("symbol")
        .alias("res_mom_20d"),
        # Family 2: Turnover, Volume & Attention (9 here + vol_price_corr_20d below)
        pl.col("__turn__").rolling_mean(window_size=5, min_samples=2).over("symbol").alias("turn_5d"),
        pl.col("__turn__").rolling_mean(window_size=20, min_samples=5).over("symbol").alias("turn_20d"),
        pl.col("__turn__").rolling_std(window_size=20, min_samples=5).over("symbol").alias("turn_vol_20d"),
        pl.when(pl.col("adv_20_rmb").is_not_null() & (pl.col("adv_20_rmb") > 0.0))
        .then(pl.col("adv_20_rmb").log())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("log_adv_20d"),
        (pl.col("__r1__").abs() / pl.col("__amt__").clip(lower_bound=1.0))
        .rolling_mean(window_size=20, min_samples=5)
        .over("symbol")
        .mul(1e8)
        .alias("amihud_20d"),
        pl.when((pl.col("__vwap__") > 0.0) & (pl.col("__c__") > 0.0))
        .then(pl.col("__vwap__") / pl.col("__c__") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .rolling_mean(window_size=5, min_samples=2)
        .over("symbol")
        .alias("vwap_close_ratio_5d"),
        pl.when((pl.col("__vwap__") > 0.0) & (pl.col("__o__") > 0.0))
        .then(pl.col("__vwap__") / pl.col("__o__") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .rolling_mean(window_size=5, min_samples=2)
        .over("symbol")
        .alias("vwap_open_ratio_5d"),
        (
            pl.col("__r1__") / pl.col("__vol__").sqrt().clip(lower_bound=1.0)
        ).rolling_mean(window_size=20, min_samples=5).over("symbol").mul(1e4).alias("smart_money_proxy_20d"),
        # Family 3: Vol, Skew & Lottery (6 here + ret_skew_20d + downside_vol_ratio_20d below)
        pl.col("sigma_res_20d").alias("idio_vol_20d"),
        pl.when((pl.col("__h__") > 0.0) & (pl.col("__l__") > 0.0) & (pl.col("__h__") >= pl.col("__l__")))
        .then(((pl.col("__h__") / pl.col("__l__")).log().pow(2) / (4.0 * np.log(2.0))))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .rolling_mean(window_size=20, min_samples=5)
        .over("symbol")
        .sqrt()
        .alias("parkinson_vol_20d"),
        pl.col("__r1__").rolling_max(window_size=20, min_samples=5).over("symbol").alias("max_ret_20d"),
        # Family 4: Limit & Bar Microstructure (6)
        pl.col("is_close_limit_up").cast(pl.Float64).rolling_sum(window_size=20, min_samples=1).over("symbol").alias("limit_up_cnt_20d"),
        pl.col("is_close_limit_down").cast(pl.Float64).rolling_sum(window_size=20, min_samples=1).over("symbol").alias("limit_down_cnt_20d"),
        pl.when(pl.col("__h__").rolling_max(window_size=20, min_samples=5).over("symbol") > 0.0)
        .then(pl.col("__c__") / pl.col("__h__").rolling_max(window_size=20, min_samples=5).over("symbol") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("dist_to_high_20d"),
        pl.when(pl.col("__rng__") > 1e-8)
        .then((pl.col("__h__") - pl.max_horizontal(pl.col("__o__"), pl.col("__c__"))) / pl.col("__rng__"))
        .otherwise(pl.lit(0.0))
        .rolling_mean(window_size=5, min_samples=2)
        .over("symbol")
        .alias("upper_shadow_5d"),
        pl.when(pl.col("__rng__") > 1e-8)
        .then((pl.min_horizontal(pl.col("__o__"), pl.col("__c__")) - pl.col("__l__")) / pl.col("__rng__"))
        .otherwise(pl.lit(0.0))
        .rolling_mean(window_size=5, min_samples=2)
        .over("symbol")
        .alias("lower_shadow_5d"),
        pl.when(pl.col("__rng__") > 1e-8)
        .then((pl.col("__c__") - pl.col("__l__")) / pl.col("__rng__"))
        .otherwise(pl.lit(0.5))
        .rolling_mean(window_size=5, min_samples=2)
        .over("symbol")
        .alias("close_pos_in_bar_5d"),
    ).with_columns(
        pl.when(pl.col("turn_20d").is_not_null() & (pl.col("turn_20d") > 1e-6))
        .then(pl.col("turn_5d") / pl.col("turn_20d"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("turn_ratio_5_20"),
        pl.when(pl.col("vol_60d").is_not_null() & (pl.col("vol_60d") > 1e-6))
        .then(pl.col("vol_20d") / pl.col("vol_60d"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("vol_ratio_20_60"),
        (pl.col("log_float_mktcap") * pl.col("ret_20d")).alias("size_x_mom_20d"),
    )

    sym_arr = base["symbol"].to_numpy()
    r_arr = np.asarray(base["__r1__"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    v_arr = np.asarray(base["__vol__"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    corr_arr, skew_arr, dvr_arr = _rolling_corr_and_skew_numpy(sym_arr, r_arr, v_arr, window=20, min_obs=10)

    out = base.with_columns(
        pl.Series("vol_price_corr_20d", corr_arr, dtype=pl.Float64).fill_nan(None),
        pl.Series("ret_skew_20d", skew_arr, dtype=pl.Float64).fill_nan(None),
        pl.Series("downside_vol_ratio_20d", dvr_arr, dtype=pl.Float64).fill_nan(None),
    ).drop([
        "__c__", "__o__", "__h__", "__l__", "__vwap__", "__turn__", "__amt__", "__vol__",
        "__r1_raw__", "__r1__", "__on__", "__id__", "__rng__",
    ])

    missing = [c for c in ALL_FEATURES if c not in out.columns]
    if missing:
        raise AssertionError(f"Missing features: {missing}")
    return out.sort(["trade_date", "symbol"])


def add_cross_sectional_gauss_rank(
    df: pl.DataFrame,
    cols: tuple[str, ...] = ALL_FEATURES,
    mask_col: str = "can_buy",
) -> pl.DataFrame:
    """Add cross-sectional GaussRank ``gr_<col>`` per ``trade_date`` on ``mask_col``."""
    ordered = df.sort(["trade_date", "symbol"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns([pl.lit(None, dtype=pl.Float64).alias(f"gr_{c}") for c in cols])

    dt_int = ordered["trade_date"].to_physical().to_numpy().astype(np.int32, copy=False)
    mask = ordered[mask_col].fill_null(False).to_numpy().astype(bool, copy=False)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(dt_int[1:] != dt_int[:-1]) + 1).tolist())
    bounds.append(n)

    gr_exprs: list[pl.Series] = []
    for c in cols:
        arr = np.asarray(ordered[c].fill_null(np.nan).to_numpy(), dtype=np.float64)
        out_arr = np.full(n, np.nan, dtype=np.float64)
        for bi in range(len(bounds) - 1):
            s, e = bounds[bi], bounds[bi + 1]
            sub_m = mask[s:e] & np.isfinite(arr[s:e])
            cnt = int(np.sum(sub_m))
            if cnt >= 3:
                vals = arr[s:e][sub_m]
                ranks = rankdata(vals, method="average")
                u = np.clip(ranks / (float(cnt) + 1.0), 1e-6, 1.0 - 1e-6)
                idx = np.flatnonzero(sub_m)
                out_arr[s + idx] = norm.ppf(u)
        gr_exprs.append(pl.Series(f"gr_{c}", out_arr, dtype=pl.Float64).fill_nan(None))

    return ordered.with_columns(gr_exprs)
