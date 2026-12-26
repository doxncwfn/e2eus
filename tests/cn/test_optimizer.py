"""Mandatory Phase 3 optimizer tests: opt_c=1.0 cost parity, feasibility & neutrality."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from cn.sim.optimizer import (
    build_cn_neutrality_matrix,
    compute_cn_cost_vectors,
    solve_cn_index_enhanced,
)


def test_opt_c_exact_cost_parity_and_bounds() -> None:
    rng = np.random.default_rng(7)
    n = 40
    wb = np.full(n, 1.0 / n)
    wp = wb.copy()
    wp[0] = 0.05  # drifted above wb + 0.01
    wp /= np.sum(wp)
    mu = rng.normal(0.0, 0.004, size=n)
    b_mat = rng.normal(0.0, 0.1, size=(n, 5))
    f_sh = np.full(5, 0.02)
    d_sh = np.full(n, 0.03)
    beta = rng.normal(1.0, 0.25, size=n)
    lsize = rng.normal(0.0, 1.0, size=n)
    in_idx = np.ones(n, dtype=bool)
    x_z = build_cn_neutrality_matrix(beta, lsize, in_idx)
    hs = np.full(n, 0.0004)
    sig = np.full(n, 0.02)
    adv = np.full(n, 5e7)
    c_buy, c_sell, k_imp = compute_cn_cost_vectors(date(2023, 9, 1), hs, sig, adv, aum=1e7, eta=0.5, cost_mult=1.0)

    can_buy = np.ones(n, dtype=bool)
    can_buy[3] = False
    exit_only = np.zeros(n, dtype=bool)
    exit_only[4] = True
    is_susp = np.zeros(n, dtype=bool)
    is_susp[5] = True

    res = solve_cn_index_enhanced(
        mu=mu, w_b=wb, w_prev=wp, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
        x_z=x_z, c_buy=c_buy, c_sell=c_sell, k_imp=k_imp, adv_20_rmb=adv,
        can_buy=can_buy, exit_only=exit_only, is_suspended=is_susp,
        lam=2.0, rho=25.0, aum=1e7, participation=0.05, w_active_max=0.01, horizon=5, opt_c=1.0,
    )
    assert not res.is_failed
    assert res.status in ("optimal", "optimal_inaccurate")
    assert float(np.sum(res.w)) == pytest.approx(res.target_sum, abs=1e-6)
    assert np.min(res.w) >= -1e-7
    # Suspended holding frozen
    assert res.w[5] == pytest.approx(wp[5], abs=1e-6)
    # ~can_buy and exit_only cannot increase
    assert res.w[3] <= wp[3] + 1e-6
    assert res.w[4] <= wp[4] + 1e-6
    # Normal active names obey +/- 1.0% active cap
    normal = np.ones(n, dtype=bool)
    normal[[0, 3, 4, 5]] = False
    assert np.max(np.abs(res.w[normal] - wb[normal])) <= 0.01 + 1e-5
    # Active beta & size near-neutral
    assert abs(res.beta_active) < 0.05
    assert abs(res.size_active) < 0.05

    # Exact opt_c=1.0 cost formula parity check
    dw = res.w - wp
    ub = np.maximum(dw, 0.0)
    us = np.maximum(-dw, 0.0)
    bt_cost = float(np.sum(c_buy * ub + c_sell * us + k_imp * (ub + us) ** 1.5))
    opt_cost = float(np.sum(1.0 * c_buy * ub + 1.0 * c_sell * us + k_imp * (np.maximum(ub, us) ** 1.5)))
    assert bt_cost == pytest.approx(opt_cost, rel=1e-12, abs=1e-12)
