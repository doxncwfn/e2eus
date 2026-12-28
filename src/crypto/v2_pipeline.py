"""Crypto Perps v2.0 strictly causal asymmetric pipeline (Long Majors vs Short Crowded/Weak Alts)."""

from __future__ import annotations

import numpy as np
import polars as pl

from crypto.calibration import standardize_z_clipped_bar
from crypto.config import (
    ALL_FEATURES,
    BARS_PER_DAY,
    BETA_MIN_OBS,
    BETA_WINDOW_BARS,
    EXCLUDED_SYMBOLS,
    MIN_HISTORY_BARS,
    ADV_WINDOW_BARS,
    VOL_WINDOW_BARS,
)
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.labels import compute_crypto_exposures

CORE_MAJORS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
LONG_ONLY_MAJORS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")

# Binance 2026 TradFi equity, ETF, leveraged-stock, commodity, FX & pre-IPO perpetual contracts
TRADFI_EXCLUDED_SYMBOLS: frozenset[str] = frozenset(
    {
        "SOXLUSDT", "SNDKUSDT", "SKHYNIXUSDT", "CLUSDT", "KORUUSDT", "SKHYUSDT",
        "MUUSDT", "SPCXUSDT", "BZUSDT", "SOXSUSDT", "SNXXUSDT", "DRAMUSDT",
        "SAMSUNGUSDT", "QQQUSDT", "CRCLUSDT", "EWYUSDT", "NVDAUSDT", "MSTRUSDT",
        "MRVLUSDT", "MUUUSDT", "INTCUSDT", "TSLAUSDT", "NBISUSDT", "AMDUSDT",
        "SPYUSDT", "TQQQUSDT", "XAUTUSDT", "LITEUSDT", "GOOGLUSDT", "AAOIUSDT",
        "NATGASUSDT", "MVLLUSDT", "COINUSDT", "HOODUSDT", "ORCLUSDT", "AAPLUSDT",
        "AXTIUSDT", "ARMUSDT", "BEUSDT", "WDCUSDT", "RKLBUSDT", "BMNRUSDT",
        "SQQQUSDT", "METAUSDT", "ZHIPUUSDT", "MSFTUSDT", "DELLUSDT", "INTWUSDT",
        "AVGOUSDT", "CSOPSKHYNIX2LUSDT", "CRWVUSDT", "UNITREEUSDT", "PLTRUSDT",
        "TSMUSDT", "XPTUSDT", "MSTUUSDT", "COPPERUSDT", "GLWUSDT", "QCOMUSDT",
        "AMZNUSDT", "CXMTUSDT", "COHRUSDT", "ZHONGJIUSDT", "BABAUSDT", "MRNAUSDT",
        "MINIMAXUSDT", "IRENUSDT", "SOXXUSDT", "OPENAIUSDT", "SKDDUSDT", "XPDUSDT",
        "ANTHROPICUSDT", "SKUUUSDT", "AMATUSDT", "NOKUSDT", "CRDOUSDT", "ASTSUSDT",
        "ASMLUSDT", "IBMUSDT", "SMCIUSDT", "CSOPSAMSUNG2LUSDT", "UVXYUSDT", "CRWDUSDT",
        "NFLXUSDT", "LLYUSDT", "LRCXUSDT", "IONQUSDT", "APPUSDT", "AMDLUSDT",
        "NOWUSDT", "HIMSUSDT", "DJTUSDT", "HYUNDAIUSDT", "HPEUSDT", "ONDSUSDT",
        "NVDLUSDT", "KLACUSDT", "RDDTUSDT", "TSLLUSDT", "MCDUSDT", "USDBRLUSDT",
        "ADBEUSDT", "EIDOUSDT", "TENCENTUSDT", "TEMUSDT", "EWJUSDT", "TTWOUSDT",
        "CIENUSDT", "SMHUSDT", "SNOWUSDT", "XOMUSDT", "PANWUSDT", "VRTUSDT",
        "NETUSDT", "GEVUSDT", "IBKRUSDT", "CRMUSDT", "NKEUSDT", "KOUSDT",
        "MARAUSDT", "EWZSUSDT", "WMTUSDT", "SAMSUNGEMUSDT", "OKLOUSDT", "BRKBUSDT",
        "GMEUSDT", "PDDUSDT", "CSCOUSDT", "TWSTUSDT", "ZMUSDT", "COSTUSDT",
        "TMFUSDT", "HUTUSDT", "APLDUSDT", "BXUSDT", "SOFIUSDT", "WENUSDT",
        "DKNGUSDT", "URNMUSDT", "CATUSDT", "XIAOMIUSDT", "JPMUSDT", "NIOUSDT",
        "VSTUSDT", "RIVNUSDT", "TXNUSDT", "UBERUSDT", "IWMUSDT", "NVOUSDT",
        "SMRUSDT", "BACUSDT", "DISUSDT", "SHOPUSDT", "BYDUSDT", "PFEUSDT",
        "TZAUSDT", "MDBUSDT", "FLEXUSDT", "CVNAUSDT", "POPMARTUSDT", "GDXUSDT",
        "EWZUSDT", "GTLBUSDT", "VUSDT", "RDWUSDT", "TEAMUSDT", "XLEUSDT",
        "ACNUSDT", "EBAYUSDT", "IBITUSDT", "SONYUSDT", "HDUSDT", "VKTXUSDT",
        "XBIUSDT", "HK0992USDT", "HK1810USDT", "HK0700USDT", "HK1888USDT",
        "HK0625USDT", "ANETUSDT", "DDOGUSDT", "LGELECTRONICSUSDT", "HANMIUSDT",
        "MPUSDT", "ZSUSDT", "MOONSHOTUSDT", "SNPSUSDT", "GSUSDT", "RUMUSDT",
        "KUAISHOUUSDT", "JNJUSDT", "MEITUANUSDT", "STMUSDT", "OXYUSDT", "UNHUSDT",
        "BITOUSDT", "ETNUSDT", "CEGUSDT", "AKAMUSDT", "PYPLUSDT", "ARTYUSDT",
        "TBTUSDT", "MRKUSDT", "NAVERUSDT", "MELIUSDT", "EQTUSDT", "PATHUSDT",
        "OURAUSDT", "KODEX200USDT", "ABBVUSDT", "AMGNUSDT", "IGVUSDT", "CCJUSDT",
        "XAUUSDT", "XAGUSDT",
    }
)

V2_EXCLUDED_SYMBOLS: frozenset[str] = EXCLUDED_SYMBOLS | TRADFI_EXCLUDED_SYMBOLS

# 6 new asymmetric structural features (41 + 6 = 47 total)
V2_EXTRA_FEATURES: tuple[str, ...] = (
    "funding_pos_72h",
    "funding_neg_72h",
    "crowded_long_72h",
    "post_pump_exhaustion",
    "dd_from_high_14d",
    "majors_trend_14_30",
)
V2_ALL_FEATURES: tuple[str, ...] = ALL_FEATURES + V2_EXTRA_FEATURES


def build_crypto_v2_universe(
    df_term: pl.DataFrame,
    min_history_bars: int = MIN_HISTORY_BARS,
    adv_window: int = ADV_WINDOW_BARS,
    long_entry_rank: int = 10,
    min_adv_long: float = 50_000_000.0,
    short_entry_rank: int = 60,
    short_exit_rank: int = 80,
    min_adv_short: float = 15_000_000.0,
    exit_adv_short: float = 7_500_000.0,
    block_long_funding: float = -0.0001,   # -1 bp / 8h
    block_long_ret_7d: float = -0.15,      # -15% 7d drawdown
    block_short_funding: float = -0.0001,  # -1 bp / 8h
    block_short_ret_24h: float = 0.20,     # +20% 24h pump
) -> pl.DataFrame:
    """Build strictly causal asymmetric Long-Majors vs Short-Alts eligibility masks."""
    has_seg = "segment_id" in df_term.columns
    part_cols = ["symbol", "segment_id"] if has_seg else ["symbol"]
    base = (
        df_term.filter(~pl.col("symbol").is_in(list(V2_EXCLUDED_SYMBOLS)))
        .sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.int_range(1, pl.len() + 1).over(part_cols).alias("hist_bars"),
            (
                pl.col("quote_volume")
                .rolling_median(window_size=adv_window, min_samples=min(adv_window, max(1, adv_window // 3)))
                .over(part_cols)
                * float(BARS_PER_DAY)
            ).alias("adv_usd_14d"),
            (pl.col("close") / pl.col("close").shift(1).over(part_cols) - 1.0).alias("ret_bar"),
            (pl.col("close") / pl.col("close").shift(3).over(part_cols) - 1.0).alias("ret_24h_raw"),
            (pl.col("close") / pl.col("close").shift(21).over(part_cols) - 1.0).alias("ret_7d_raw"),
        )
        .with_columns(
            (
                (pl.col("hist_bars") >= int(min_history_bars))
                & pl.col("adv_usd_14d").is_not_null()
                & pl.col("adv_usd_14d").is_finite()
                & (pl.col("adv_usd_14d") >= float(exit_adv_short))
                & pl.col("open").is_not_null()
                & (pl.col("open") > 0.0)
                & pl.col("close").is_not_null()
                & (pl.col("close") > 0.0)
            ).alias("liq_ok")
        )
    )

    ranked = base.with_columns(
        pl.when(pl.col("liq_ok"))
        .then(pl.col("adv_usd_14d").rank(method="ordinal", descending=True).over(["bar_open_ts", "liq_ok"]))
        .otherwise(pl.lit(None, dtype=pl.UInt32))
        .alias("adv_rank")
    ).sort(["bar_open_ts", "symbol"])

    n = len(ranked)
    if n == 0:
        return ranked.with_columns(
            pl.lit(False).alias("in_short_univ"),
            pl.lit(False).alias("can_long"),
            pl.lit(False).alias("block_new_long"),
            pl.lit(False).alias("can_short"),
            pl.lit(False).alias("block_new_short"),
            pl.lit(False).alias("can_open"),
            pl.lit(False).alias("in_universe"),
            pl.lit(False).alias("is_exiting"),
        )

    ts_arr = ranked["bar_open_ts"].to_numpy()
    sym_arr = ranked["symbol"].to_numpy()
    adv_arr = np.asarray(ranked["adv_usd_14d"].fill_null(0.0).to_numpy(), dtype=np.float64)
    rank_arr = np.asarray(ranked["adv_rank"].fill_null(999999).to_numpy(), dtype=np.int64)
    liq_arr = ranked["liq_ok"].fill_null(False).to_numpy().astype(bool, copy=False)

    in_short = np.zeros(n, dtype=bool)
    is_exiting = np.zeros(n, dtype=bool)
    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(n)

    active: set[str] = set()
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        nxt: set[str] = set()
        for j in range(s, e):
            sym = str(sym_arr[j])
            rk = int(rank_arr[j])
            adv = float(adv_arr[j])
            ok = bool(liq_arr[j])
            if sym in active:
                if ok and rk <= short_exit_rank and adv >= exit_adv_short:
                    in_short[j] = True
                    nxt.add(sym)
                else:
                    is_exiting[j] = True
            else:
                if ok and rk <= short_entry_rank and adv >= min_adv_short:
                    in_short[j] = True
                    nxt.add(sym)
        active = nxt

    valid_px = (
        (pl.col("hist_bars") >= int(min_history_bars))
        & pl.col("open").is_not_null() & (pl.col("open") > 0.0)
        & pl.col("close").is_not_null() & (pl.col("close") > 0.0)
    )
    can_long_expr = valid_px & (
        pl.col("symbol").is_in(list(CORE_MAJORS))
        | (
            pl.col("adv_rank").is_not_null()
            & (pl.col("adv_rank") <= int(long_entry_rank))
            & (pl.col("adv_usd_14d").fill_null(0.0) >= float(min_adv_long))
        )
    )
    f_col = pl.col("funding_sum").fill_null(0.0) if "funding_sum" in ranked.columns else pl.lit(0.0)
    block_long_expr = (f_col < float(block_long_funding)) | (pl.col("ret_7d_raw").fill_null(0.0) < float(block_long_ret_7d))
    block_short_expr = (f_col < float(block_short_funding)) | (pl.col("ret_24h_raw").fill_null(0.0) > float(block_short_ret_24h))

    return (
        ranked.with_columns(
            pl.Series("in_short_univ", in_short, dtype=pl.Boolean),
            pl.Series("is_exiting", is_exiting, dtype=pl.Boolean),
            can_long_expr.alias("can_long"),
            block_long_expr.alias("block_new_long"),
            block_short_expr.alias("block_new_short"),
        )
        .with_columns(
            (pl.col("in_short_univ") & (~pl.col("symbol").is_in(list(LONG_ONLY_MAJORS)))).alias("can_short"),
        )
        .with_columns(
            (pl.col("can_long") | pl.col("can_short")).alias("can_open"),
            (pl.col("can_long") | pl.col("can_short")).alias("in_universe"),
        )
    )


def compute_crypto_v2_exposures(
    df_univ: pl.DataFrame,
    horizon: int = 9,
    beta_window: int = BETA_WINDOW_BARS,
    beta_min_obs: int = BETA_MIN_OBS,
    vol_window: int = VOL_WINDOW_BARS,
) -> pl.DataFrame:
    """Wrap v1 exposures and add strictly causal equal-weight altcoin factor beta (beta_ew_alt_30d)."""
    df_exp = compute_crypto_exposures(
        df_univ, horizon=horizon, beta_window=beta_window, beta_min_obs=beta_min_obs, vol_window=vol_window
    )
    ew_alt = (
        df_exp.filter(pl.col("can_short").fill_null(False) & pl.col("ret_bar").is_finite())
        .group_by("bar_open_ts")
        .agg(pl.col("ret_bar").mean().alias("__ew_alt_ret__"))
    )
    part_cols = ["symbol", "segment_id"] if "segment_id" in df_exp.columns else ["symbol"]
    return (
        df_exp.join(ew_alt, on="bar_open_ts", how="left")
        .sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.rolling_cov("ret_bar", "__ew_alt_ret__", window_size=beta_window, min_samples=beta_min_obs)
            .over(part_cols)
            .alias("__cov_alt__"),
            pl.col("__ew_alt_ret__").rolling_var(window_size=beta_window, min_samples=beta_min_obs).over(part_cols).alias("__var_alt__"),
        )
        .with_columns(
            pl.when(pl.col("__var_alt__").is_not_null() & (pl.col("__var_alt__") > 1e-12))
            .then((pl.col("__cov_alt__") / pl.col("__var_alt__")).clip(-3.0, 5.0))
            .otherwise(pl.lit(1.0, dtype=pl.Float64))
            .alias("beta_ew_alt_30d")
        )
        .drop(["__cov_alt__", "__var_alt__"])
        .sort(["bar_open_ts", "symbol"])
    )


def compute_crypto_v2_features(df_exp: pl.DataFrame) -> pl.DataFrame:
    """Compute 41 v1 features + 6 asymmetric structural features + per-bar GaussRank over can_open."""
    df_f = compute_crypto_features(df_exp)
    part_cols = ["symbol", "segment_id"] if "segment_id" in df_f.columns else ["symbol"]
    df_f = (
        df_f.sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.col("funding_72h").fill_null(0.0).clip(lower_bound=0.0).alias("funding_pos_72h"),
            pl.col("funding_72h").fill_null(0.0).clip(upper_bound=0.0).alias("funding_neg_72h"),
            (
                pl.col("funding_72h").fill_null(0.0).clip(lower_bound=0.0)
                * pl.col("d_oi_72h").fill_null(0.0).clip(0.0, 2.0)
            ).alias("crowded_long_72h"),
            (
                pl.col("ret_7d").fill_null(0.0).clip(lower_bound=0.0)
                * (-pl.col("taker_buy_ratio_24h").fill_null(0.5))
            ).alias("post_pump_exhaustion"),
            (
                pl.col("close") / pl.col("high").rolling_max(window_size=42, min_samples=14).over(part_cols).clip(lower_bound=1e-12) - 1.0
            ).alias("dd_from_high_14d"),
            (
                0.5 * pl.col("ret_14d").fill_null(0.0) + 0.5 * pl.col("ret_30d").fill_null(0.0)
            ).alias("majors_trend_14_30"),
        )
        .with_columns([
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c)
            for c in V2_EXTRA_FEATURES
        ])
        .sort(["bar_open_ts", "symbol"])
    )
    return add_cross_sectional_gauss_rank(df_f, cols=V2_ALL_FEATURES, mask_col="can_open", prefix="gr_")


def build_v2_rule_baseline(df_feat: pl.DataFrame) -> pl.DataFrame:
    """Zero-ML asymmetric rule baseline: quality-trend longs vs crowded/exhausted alt shorts."""
    long_raw = (
        0.50 * pl.col("gr_majors_trend_14_30").fill_null(0.0)
        + 0.30 * pl.col("gr_btc_res_mom_14d").fill_null(0.0)
        - 0.20 * pl.col("gr_idio_vol_14d").fill_null(0.0)
    )
    short_raw = -(
        0.35 * pl.col("gr_funding_pos_72h").fill_null(0.0)
        + 0.25 * pl.col("gr_basis_7d").fill_null(0.0)
        + 0.20 * pl.col("gr_crowded_long_72h").fill_null(0.0)
        + 0.20 * pl.col("gr_post_pump_exhaustion").fill_null(0.0)
    )
    # Orient strictly asymmetrically: positive bias on eligible majors, negative on crowded eligible alts
    long_score = pl.when(pl.col("can_long") & (~pl.col("block_new_long"))).then(
        (long_raw + 1.0).clip(0.05, 4.0)
    ).otherwise(0.0)
    short_score = pl.when(pl.col("can_short") & (~pl.col("block_new_short"))).then(
        (short_raw - 0.5).clip(-4.0, -0.05)
    ).otherwise(0.0)

    # Combine: if eligible for both (e.g. SOL/BNB), prefer long score unless heavily crowded (short_raw < -1.0)
    comb = (
        pl.when(pl.col("can_long") & (~pl.col("block_new_long")) & (short_raw >= -1.0))
        .then(long_score)
        .when(pl.col("can_short") & (~pl.col("block_new_short")))
        .then(short_score)
        .otherwise(0.0)
    )
    out = df_feat.with_columns(comb.alias("__v2_rule_raw__"))
    return standardize_z_clipped_bar(out, "__v2_rule_raw__", "z_v2_rule", "can_open", clip=3.5).drop("__v2_rule_raw__")
