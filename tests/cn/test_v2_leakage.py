"""Mandatory v2.0a prefix-invariance (rtol=1e-12) and planted-leak CI tests for src/cn."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.alpha.calibration import calibrate_mu_robust_causal, standardize_z_clipped_day
from cn.config import INTRADAY_FEATURES, INTRADAY_RAW_FEATURES
from cn.data.intraday import add_intraday_causal_ma5, aggregate_1m_to_daily_5m_features
from cn.alpha.labels import compute_cn_exposures, residualize_cn_targets


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_synthetic_1m(
    symbols: list[str], dates: list[date], seed: int = 42
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    minutes = [570] + list(range(571, 691)) + list(range(781, 901))
    rows: dict[str, list] = {
        "symbol": [],
        "date": [],
        "minute": [],
        "open": [],
        "high": [],
        "low": [],
        "close": [],
        "shares": [],
        "value_fen": [],
        "flags": [],
    }
    for sym in symbols:
        px = int(rng.integers(800, 3000))
        for d in dates:
            for m in minutes:
                step = int(rng.integers(-8, 9))
                op = max(100, px)
                cl = max(100, op + step)
                hi = max(op, cl) + int(rng.integers(0, 4))
                lo = max(100, min(op, cl) - int(rng.integers(0, 4)))
                sh = int(rng.integers(500, 50_000))
                # Inject realistic flags on a tiny slice to test fallback path
                flag = 8 if m == 570 else (64 if m >= 897 else 0)
                if rng.random() < 0.03 and m != 570:
                    flag |= 2
                    val_fen = None
                else:
                    val_fen = int(((op + hi + lo + cl) / 4.0) * sh)
                rows["symbol"].append(sym)
                rows["date"].append(d)
                rows["minute"].append(m)
                rows["open"].append(op)
                rows["high"].append(hi)
                rows["low"].append(lo)
                rows["close"].append(cl)
                rows["shares"].append(sh)
                rows["value_fen"].append(val_fen)
                rows["flags"].append(flag)
                px = cl
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String,
            "date": pl.Date,
            "minute": pl.Int16,
            "open": pl.Int32,
            "high": pl.Int32,
            "low": pl.Int32,
            "close": pl.Int32,
            "shares": pl.Int64,
            "value_fen": pl.Int64,
            "flags": pl.UInt8,
        },
    )


def _assert_frames_close(
    a: pl.DataFrame, b: pl.DataFrame, cols: tuple[str, ...], rtol: float = 1e-12
) -> None:
    aj = a.sort(["symbol", "trade_date"])
    bj = b.sort(["symbol", "trade_date"])
    assert aj.height == bj.height, f"Row count mismatch: {aj.height} != {bj.height}"
    assert aj["symbol"].to_list() == bj["symbol"].to_list()
    assert aj["trade_date"].to_list() == bj["trade_date"].to_list()
    for c in cols:
        va = np.asarray(aj[c].fill_null(np.nan).to_numpy(), dtype=np.float64)
        vb = np.asarray(bj[c].fill_null(np.nan).to_numpy(), dtype=np.float64)
        if not np.allclose(va, vb, rtol=rtol, atol=1e-12, equal_nan=True):
            max_diff = (
                float(np.nanmax(np.abs(va - vb)))
                if np.any(np.isfinite(va - vb))
                else np.inf
            )
            raise AssertionError(
                f"Prefix-invariance violated on {c}: max_abs_diff={max_diff}"
            )


def test_intraday_prefix_invariance_rtol_1e12() -> None:
    dates = _make_weekdays(date(2024, 1, 2), 20)
    raw = _make_synthetic_1m(["SH600001", "SZ000001", "SZ300001"], dates, seed=7)
    cutoff = dates[11]

    full_daily = add_intraday_causal_ma5(aggregate_1m_to_daily_5m_features(raw))
    trunc_daily = add_intraday_causal_ma5(
        aggregate_1m_to_daily_5m_features(raw.filter(pl.col("date") <= pl.lit(cutoff)))
    )
    _assert_frames_close(
        trunc_daily,
        full_daily.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        INTRADAY_FEATURES,
        rtol=1e-12,
    )
    # Sanity: non-trivial coverage on raw & ma5
    assert full_daily["open_30m_ret"].null_count() == 0
    assert full_daily["open_30m_ret_ma5"].drop_nulls().len() > 0


def test_planted_intraday_future_bar_leak_fails() -> None:
    dates = _make_weekdays(date(2024, 3, 4), 10)
    raw = _make_synthetic_1m(["SH600001", "SZ000002"], dates, seed=11)
    cutoff = dates[4]

    # Clean aggregator ignores massive shock on day T+1
    mutated = raw.with_columns(
        pl.when(pl.col("date") > pl.lit(cutoff))
        .then(pl.col("close") * 3)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when(pl.col("date") > pl.lit(cutoff))
        .then(pl.col("open") * 3)
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("date") > pl.lit(cutoff))
        .then(pl.col("high") * 3)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("date") > pl.lit(cutoff))
        .then(pl.col("low") * 3)
        .otherwise(pl.col("low"))
        .alias("low"),
    )
    clean_base = add_intraday_causal_ma5(aggregate_1m_to_daily_5m_features(raw)).filter(
        pl.col("trade_date") <= pl.lit(cutoff)
    )
    clean_mut = add_intraday_causal_ma5(
        aggregate_1m_to_daily_5m_features(mutated)
    ).filter(pl.col("trade_date") <= pl.lit(cutoff))
    _assert_frames_close(clean_base, clean_mut, INTRADAY_FEATURES, rtol=1e-12)

    # Planted leaky aggregator: injects next-day 09:30 bar into date t as minute 900
    def _leaky_agg(df_1m: pl.DataFrame) -> pl.DataFrame:
        nxt = (
            df_1m.filter(pl.col("minute") == 570)
            .sort(["symbol", "date"])
            .with_columns(
                pl.col("date").shift(1).over("symbol").alias("prev_dt"),
                pl.lit(900, dtype=pl.Int16).alias("minute"),
            )
            .filter(pl.col("prev_dt").is_not_null())
            .with_columns(pl.col("prev_dt").alias("date"))
            .drop("prev_dt")
        )
        return aggregate_1m_to_daily_5m_features(
            pl.concat([df_1m, nxt], how="vertical")
        )

    leak_trunc = _leaky_agg(raw.filter(pl.col("date") <= pl.lit(cutoff)))
    leak_full = _leaky_agg(raw).filter(pl.col("trade_date") <= pl.lit(cutoff))
    with pytest.raises(AssertionError, match="Prefix-invariance violated"):
        _assert_frames_close(leak_trunc, leak_full, INTRADAY_RAW_FEATURES, rtol=1e-12)


def test_v2_qr_residualization_and_mh_blend_prefix_invariance() -> None:
    rng = np.random.default_rng(123)
    dates = _make_weekdays(date(2023, 1, 2), 90)
    syms = [f"SH60{i:04d}" for i in range(60)]
    rows = []
    for d_i, d in enumerate(dates):
        for s_i, sym in enumerate(syms):
            r = float(rng.normal(0.0, 0.02))
            px = float(10.0 * (1.0 + 0.001 * d_i + 0.01 * np.sin(s_i + 0.1 * d_i)))
            circ = float(1e9 * (1.0 + 0.05 * s_i + 0.002 * d_i))
            rows.append(
                {
                    "trade_date": d,
                    "symbol": sym,
                    "adj_close": px,
                    "raw_close": px,
                    "is_suspended": False,
                    "can_buy": True,
                    "in_csi1000": True,
                    "bench_weight": 1.0 / len(syms),
                    "float_mktcap": circ,
                    "fwd_ret": r,
                    # Roll-forward exit_date beyond nominal H+1=6 trading days so exit_date gate actively matters
                    "exit_date": dates[min(d_i + 15, len(dates) - 1)],
                    "s5": 0.5 * (r / 0.02) + float(rng.normal(0.0, 0.5)),
                    "s10": 0.3 * (r / 0.02) + float(rng.normal(0.0, 0.7)),
                    "s20": 0.2 * (r / 0.02) + float(rng.normal(0.0, 0.8)),
                }
            )
    df = pl.DataFrame(rows)
    cutoff = dates[70]

    def _run_pipeline(inp: pl.DataFrame) -> pl.DataFrame:
        exp = compute_cn_exposures(
            inp, beta_window=40, beta_min_obs=20, vol_60_window=20, vol_20_window=10
        )
        res = residualize_cn_targets(exp, min_cs=20)
        # Multi-horizon blends (mh_eq & mh_5_10_20) using daily cross-sectional standardized scores
        z5 = standardize_z_clipped_day(
            res, z_col="s5", out_col="z5", mask_col="can_buy"
        )
        z10 = standardize_z_clipped_day(
            z5, z_col="s10", out_col="z10", mask_col="can_buy"
        )
        z20 = standardize_z_clipped_day(
            z10, z_col="s20", out_col="z20", mask_col="can_buy"
        )
        bl = z20.with_columns(
            ((pl.col("z5") + pl.col("z10") + pl.col("z20")) / 3.0).alias("mh_eq"),
            (0.50 * pl.col("z5") + 0.30 * pl.col("z10") + 0.20 * pl.col("z20")).alias(
                "mh_5_10_20"
            ),
        )
        return calibrate_mu_robust_causal(
            bl,
            z_col="mh_5_10_20",
            r_res_col="r_res",
            sigma_col="sigma_res_20d",
            exit_col="exit_date",
            target_type="y_huber",
            horizon=5,
            min_cs=20,
            enforce_exit_date=True,
        )

    full = _run_pipeline(df)
    trunc = _run_pipeline(df.filter(pl.col("trade_date") <= pl.lit(cutoff)))
    _assert_frames_close(
        trunc,
        full.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        ("r_res", "mh_eq", "mh_5_10_20", "mu"),
        rtol=1e-12,
    )

    # Planted exit_date leak (forcing exit_date <= trade_date violates purge)
    leaky_df = df.with_columns(pl.col("trade_date").alias("exit_date"))
    lf = _run_pipeline(leaky_df).filter(pl.col("trade_date") <= pl.lit(cutoff))
    with pytest.raises(AssertionError, match="Prefix-invariance violated"):
        _assert_frames_close(trunc, lf, ("mu",), rtol=1e-12)


def test_track1a_overlay_and_attach_intraday_prefix_invariance() -> None:
    from cn.alpha.v2_pipeline import (
        apply_track1a_lite_overlay,
        attach_intraday_features_causal,
    )

    rng = np.random.default_rng(99)
    dates = _make_weekdays(date(2024, 1, 2), 12)
    syms = [f"SH60{i:04d}" for i in range(45)]
    base_rows = []
    val_rows = []
    intra_rows = []
    for di, d in enumerate(dates):
        for si, sym in enumerate(syms):
            base_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "is_st": 0,
                    "bench_weight": 1.0 / len(syms),
                    "float_mktcap": 1.0 / len(syms),
                    "turn": 0.02,
                    "in_csi1000": True,
                    "log_float_mktcap": float(np.log(1e9 + 1e7 * si)),
                    "beta_252d": float(0.8 + 0.01 * si),
                }
            )
            # Drop last day from val + drop circ_mv on si==1 to exercise scale-consistent RMB fallback
            if di < len(dates) - 1:
                val_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d,
                        "is_st": 1 if (si == 0 and di >= 6) else 0,
                        "circ_mv": None
                        if si == 1
                        else float(1e9 + 2e7 * si + 1e6 * di),
                        "turn": float(0.01 + 0.001 * si),
                    }
                )
            ir = {"symbol": sym, "trade_date": d}
            for col in INTRADAY_FEATURES:
                ir[col] = float(rng.normal(0.0, 0.01))
            intra_rows.append(ir)

    df_base = pl.DataFrame(base_rows)
    df_val = pl.DataFrame(val_rows)
    df_intra = pl.DataFrame(intra_rows)
    cutoff = dates[7]

    ov_full = apply_track1a_lite_overlay(df_base, df_val=df_val, use_true_turn=True)
    ov_trunc = apply_track1a_lite_overlay(
        df_base.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        df_val=df_val.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        use_true_turn=True,
    )
    _assert_frames_close(
        ov_trunc,
        ov_full.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        ("is_st", "float_mktcap", "turn"),
        rtol=1e-12,
    )

    in_full, cols = attach_intraday_features_causal(
        ov_full, df_intra=df_intra, min_cs=20
    )
    in_trunc, _ = attach_intraday_features_causal(
        ov_trunc,
        df_intra=df_intra.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        min_cs=20,
    )
    _assert_frames_close(
        in_trunc,
        in_full.filter(pl.col("trade_date") <= pl.lit(cutoff)),
        tuple(cols) + tuple(f"gr_{c}" for c in cols),
        rtol=1e-12,
    )
