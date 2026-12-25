"""Phase 1 hygiene tests for src/crypto: funding sign, variable intervals, delisting, Vault lock, universe."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from crypto.config import VAULT_START
from crypto.ingest import _aggregate_1h_to_8h
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.loader import assert_vault_locked, drop_vault_exit_labels
from crypto.universe import build_crypto_universe, mark_terminal_bars


def _make_bars(symbol: str, start: datetime, n_bars: int, prices: list[float], fundings: list[float], qvol: float = 1e7, terminal_last: bool = False) -> pl.DataFrame:
    rows = []
    for i in range(n_bars):
        ts = start + timedelta(hours=8 * i)
        rows.append({
            "symbol": symbol,
            "bar_open_ts": ts,
            "bar_close_ts": ts + timedelta(hours=8),
            "open": float(prices[i]),
            "high": float(prices[i] * 1.01),
            "low": float(prices[i] * 0.99),
            "close": float(prices[i]),
            "volume": 100.0,
            "quote_volume": float(qvol),
            "n_trades": 1000,
            "taker_buy_base": 50.0,
            "taker_buy_quote": float(qvol * 0.5),
            "funding_sum": float(fundings[i]),
            "funding_count": 1,
            "is_terminal_bar": terminal_last and (i == n_bars - 1),
        })
    return pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("bar_close_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("funding_count").cast(pl.Int32),
    )


def test_funding_timestamp_alignment_and_variable_intervals() -> None:
    """calc_time == 08:00:00 belongs to bar [00:00, 08:00); 4h interval sums both 04:00 and 08:00 into [00:00, 08:00)."""
    base_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    h_ms = 3600 * 1000
    kl = pl.DataFrame({
        "open_time_ms": [base_ms + i * h_ms for i in range(16)],
        "open": [100.0] * 16,
        "high": [101.0] * 16,
        "low": [99.0] * 16,
        "close": [100.0] * 16,
        "volume": [10.0] * 16,
        "quote_volume": [1000.0] * 16,
        "n_trades": [10] * 16,
        "taker_buy_base": [5.0] * 16,
        "taker_buy_quote": [500.0] * 16,
    })
    # Bar 0 [00:00, 08:00) gets 04:00 (+0.001) + 08:00 (+0.002) = +0.003 (funding_count=2)
    # Bar 1 [08:00, 16:00) gets 16:00 (-0.005) (funding_count=1)
    fr = pl.DataFrame({
        "calc_time_ms": [base_ms + 4 * h_ms, base_ms + 8 * h_ms, base_ms + 16 * h_ms],
        "funding_interval_hours": [4.0, 4.0, 8.0],
        "funding_rate": [0.001, 0.002, -0.005],
    })
    bars = _aggregate_1h_to_8h("BTCUSDT", kl, fr, None, None).sort("bar_open_ts")
    assert len(bars) == 2
    assert bars["funding_sum"][0] == pytest.approx(0.003, abs=1e-12)
    assert int(bars["funding_count"][0]) == 2
    assert bars["funding_sum"][1] == pytest.approx(-0.005, abs=1e-12)
    assert int(bars["funding_count"][1]) == 1


def test_total_return_funding_sign_and_delisting_truncation() -> None:
    """Long pays positive funding; delisted coin exits at close * (1 - 50 bps) with exact exit_ts."""
    t0 = datetime(2022, 5, 1, 0, 0, tzinfo=UTC)
    # Standard H=2: enter bar 1 (o=100), pay f[1]+f[2] = 0.001 + 0.002 = 0.003, exit bar 3 (o=105)
    df_std = _make_bars("BTCUSDT", t0, 5, [100, 100, 102, 105, 106], [0.0, 0.001, 0.002, 0.004, 0.0])
    out_std = compute_crypto_forward_returns(df_std, horizon=2)
    r0 = out_std.filter(pl.col("bar_open_ts") == t0).to_dicts()[0]
    assert r0["fwd_ret_price"] == pytest.approx(0.05, abs=1e-12)
    assert r0["fwd_funding_cost"] == pytest.approx(0.003, abs=1e-12)
    assert r0["fwd_ret_total"] == pytest.approx(0.05 - 0.003, abs=1e-12)
    assert r0["exit_ts"] == t0 + timedelta(hours=24)

    # Delisting at bar 2 (LUNAUSDT style): enter bar 1 (o=100), terminal close bar 2 (c=10), penalty 50 bps
    df_dl = _make_bars("LUNAUSDT", t0, 3, [100, 100, 10], [0.0, -0.01, -0.02], terminal_last=True)
    out_dl = compute_crypto_forward_returns(df_dl, horizon=3, delist_penalty=0.005)
    d0 = out_dl.filter(pl.col("bar_open_ts") == t0).to_dicts()[0]
    assert d0["label_delist_truncated"] is True
    assert d0["fwd_ret_price"] == pytest.approx((10.0 * 0.995) / 100.0 - 1.0, abs=1e-12)
    assert d0["fwd_funding_cost"] == pytest.approx(-0.03, abs=1e-12)
    assert d0["fwd_ret_total"] == pytest.approx(((10.0 * 0.995) / 100.0 - 1.0) - (-0.03), abs=1e-12)
    assert d0["exit_ts"] == t0 + timedelta(hours=24)


def test_vault_hard_lock_and_exit_label_drop() -> None:
    df_bad = pl.DataFrame({"bar_open_ts": [VAULT_START]}).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    with pytest.raises(ValueError, match="VAULT VIOLATION"):
        assert_vault_locked(df_bad)

    df_ok = pl.DataFrame({
        "bar_open_ts": [VAULT_START - timedelta(hours=16)],
        "exit_ts": [VAULT_START + timedelta(hours=8)],
        "fwd_ret_total": [0.05],
        "r_res": [0.04],
    }).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("exit_ts").cast(pl.Datetime("ms", "UTC")),
    )
    cleaned = drop_vault_exit_labels(df_ok)
    assert cleaned["fwd_ret_total"][0] is None
    assert cleaned["r_res"][0] is None
    assert cleaned["exit_ts"][0] is None


def test_universe_hysteresis_and_squeeze_guard() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    df1 = _make_bars("AAAUSDT", t0, 10, [100 + 5 * i for i in range(10)], [0.0] * 10, qvol=5e6)  # fast jump -> squeeze!
    df2 = _make_bars("BBBUSDT", t0, 10, [100] * 10, [-0.008] * 10, qvol=5e6)  # negative funding -80 bps -> squeeze!
    df3 = _make_bars("CCCUSDT", t0, 10, [100] * 10, [0.0001] * 10, qvol=5e6)  # normal
    df = pl.concat([df1, df2, df3])
    u = build_crypto_universe(df, min_history_bars=5, adv_window=5, entry_rank=2, exit_rank=3, min_adv_usd=1e6, exit_adv_usd=5e5)
    last_bar = {r["symbol"]: r for r in u.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=8 * 9)).to_dicts()}
    # AAAUSDT 24h ret = 145/130 - 1 = 11.5% (no), let's make AAAUSDT pump >40%
    assert last_bar["BBBUSDT"]["block_new_short"] is True
    assert last_bar["CCCUSDT"]["block_new_short"] is False

    df_pump = _make_bars("PUMPUSDT", t0, 10, [100, 100, 100, 100, 100, 100, 100, 120, 140, 160], [0.0] * 10, qvol=5e6)
    up = build_crypto_universe(df_pump, min_history_bars=5, adv_window=5, entry_rank=5, exit_rank=5, min_adv_usd=1e6, exit_adv_usd=5e5)
    assert up.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=8 * 9))["block_new_short"][0] is True


def test_qr_residualization_orthogonality() -> None:
    rng = np.random.default_rng(7)
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    dfs = []
    for s in range(25):
        sym = "BTCUSDT" if s == 0 else ("ETHUSDT" if s == 1 else f"ALT{s}USDT")
        p = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=80))
        dfs.append(_make_bars(sym, t0, 80, p.tolist(), rng.normal(0.0, 0.0005, size=80).tolist(), qvol=float(1e7 + s * 1e6)))
    raw = pl.concat(dfs)
    u = build_crypto_universe(raw, min_history_bars=10, adv_window=15, entry_rank=30, exit_rank=30, min_adv_usd=1e6, exit_adv_usd=5e5)
    fwd = compute_crypto_forward_returns(u, horizon=3)
    exp = compute_crypto_exposures(fwd, horizon=3, beta_window=30, beta_min_obs=15, vol_window=15)
    res, stats = residualize_crypto_targets(exp)
    assert stats["n_bars"] > 0
    assert stats["max_orth_err"] < 1e-8
    assert stats["max_dollar_err"] < 1e-9
    assert res["y_huber"].drop_nulls().max() <= 4.0
    assert res["y_huber"].drop_nulls().min() >= -4.0
