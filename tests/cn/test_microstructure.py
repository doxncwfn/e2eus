"""Mandatory Phase 3 microstructure tests: 10/5 bps stamp duty, limit-up/down self-financing, T+1."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.sim.backtest import _apply_open_execution, run_cn_equal_weight_baseline
from cn.sim.optimizer import compute_cn_cost_vectors, get_stamp_duty_sell


def test_stamp_duty_regime_switch_2023_08_28() -> None:
    hs = np.array([0.0003])
    sig = np.array([0.02])
    adv = np.array([5e7])
    cb_pre, cs_pre, _ = compute_cn_cost_vectors(date(2023, 8, 25), hs, sig, adv)
    cb_post, cs_post, _ = compute_cn_cost_vectors(date(2023, 8, 28), hs, sig, adv)
    cb_flat, cs_flat, _ = compute_cn_cost_vectors(date(2023, 8, 28), hs, sig, adv, flat_stamp_10bps=True)

    assert get_stamp_duty_sell(date(2023, 8, 25)) == pytest.approx(0.0010)
    assert get_stamp_duty_sell(date(2023, 8, 28)) == pytest.approx(0.0005)
    assert cb_pre[0] == pytest.approx(0.0005)       # 2 bps comm + 3 bps half-spread
    assert cb_post[0] == pytest.approx(0.0005)
    assert cs_pre[0] == pytest.approx(0.0015)       # 2 + 10 + 3 bps
    assert cs_post[0] == pytest.approx(0.0010)      # 2 + 5 + 3 bps
    assert cs_flat[0] == pytest.approx(0.0015)


def test_limit_up_buy_block_and_limit_down_sell_block_self_financing() -> None:
    syms = ["SH600001", "SH600002", "SH600003"]
    w_open = np.array([0.50, 0.50, 0.00])
    cash_open = 0.0
    w_target = np.array([0.00, 0.50, 0.50])  # sell sym0 -> buy sym2
    c_buy = np.full(3, 0.0005)
    c_sell = np.full(3, 0.0015)
    k_imp = np.full(3, 0.0010)
    t_exec = date(2023, 5, 10)
    last_buy = {"SH600001": date(2023, 5, 5)}

    # Sym 0 hits LIMIT-DOWN (cannot sell!), so sym 2 buy MUST scale to 0 -> cash_post >= 0
    w_post, cash_post, ub, us, _, _, nb, ns = _apply_open_execution(
        syms, w_open, cash_open, w_target, c_buy, c_sell, k_imp,
        is_susp_exec=np.array([False, False, False]),
        is_up_exec=np.array([False, False, False]),
        is_dn_exec=np.array([True, False, False]),
        t_exec=t_exec, last_buy_date=last_buy,
    )
    assert us[0] == 0.0
    assert ub[2] == 0.0
    assert ns == 1
    assert cash_post >= 0.0
    assert np.all(w_post >= 0.0)

    # Sym 2 hits LIMIT-UP (cannot buy!), so sym 0 sell leaves residual cash > 0
    w_post2, cash_post2, ub2, us2, _, _, nb2, ns2 = _apply_open_execution(
        syms, w_open, cash_open, w_target, c_buy, c_sell, k_imp,
        is_susp_exec=np.array([False, False, False]),
        is_up_exec=np.array([False, False, True]),
        is_dn_exec=np.array([False, False, False]),
        t_exec=t_exec, last_buy_date=last_buy,
    )
    assert ub2[2] == 0.0
    assert us2[0] == pytest.approx(0.50)
    assert nb2 == 1
    assert cash_post2 > 0.49

    # T+1 violation MUST raise AssertionError
    with pytest.raises(AssertionError, match="T\\+1 VIOLATION"):
        _apply_open_execution(
            syms, w_open, cash_open, w_target, c_buy, c_sell, k_imp,
            is_susp_exec=np.array([False, False, False]),
            is_up_exec=np.array([False, False, False]),
            is_dn_exec=np.array([False, False, False]),
            t_exec=date(2023, 5, 5), last_buy_date=last_buy,
        )


def test_equal_weight_synthetic_backtest_self_financing() -> None:
    dates = []
    cur = date(2022, 1, 4)
    while len(dates) < 15:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    rows = []
    for d_i, d in enumerate(dates):
        for s in range(5):
            px = 10.0 * (1.0 + 0.005 * (d_i + s * 0.1))
            rows.append({
                "trade_date": d,
                "symbol": f"SH60000{s}",
                "adj_open": px,
                "adj_close": px * 1.001,
                "is_suspended": False,
                "is_open_limit_up": (d_i == 1 and s == 0),
                "is_open_limit_down": False,
                "is_terminal_day": False,
                "in_csi1000": True,
                "can_buy": True,
                "exit_only": False,
                "bench_weight": 0.2,
                "beta_252d": 1.0,
                "log_float_mktcap": 22.0,
                "vol_20d": 0.02,
                "adv_20_rmb": 5e7,
                "half_spread_est": 0.0003,
            })
    df_bench = pl.DataFrame({"trade_date": dates, "bench_ret": [0.004] * len(dates)})
    res_df, _ = run_cn_equal_weight_baseline(pl.DataFrame(rows), df_bench, dates[0], dates[-1], rebalance_every=1)
    assert len(res_df) == len(dates) - 1
    assert float(res_df["cash_weight"].min()) >= -1e-9
    assert int(res_df["n_blocked_buy"][0]) == 1
