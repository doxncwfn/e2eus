"""Phase 2 Step 4: Conic optimizer constraint & solver tests (no 2018+ data)."""

from __future__ import annotations

import numpy as np
import pytest

from e2eus.optimizer import build_zscored_exposure_matrix, solve_daily_portfolio


def test_optimizer_constraints_htb_exit_only_and_neutrality() -> None:
    rng = np.random.default_rng(42)
    n = 120
    k = 10
    mu = rng.normal(0.0, 0.005, size=n)
    w_old = np.zeros(n, dtype=np.float64)
    w_old[0] = 0.015   # exit_only long -> must wind down by tau
    w_old[1] = -0.012  # exit_only short -> must wind down by tau
    w_old[2] = -0.008  # HTB existing short -> can cover or hold, cannot short more
    w_old[3] = 0.005   # normal

    b_mat = rng.normal(0.0, 0.1, size=(n, k))
    f_sqrt_h = np.linspace(0.03, 0.005, k)
    d_sqrt_h = np.full(n, 0.04)

    beta = rng.normal(1.0, 0.3, size=n)
    lmc = rng.normal(22.0, 1.5, size=n)
    v60 = rng.uniform(0.15, 0.50, size=n)
    ff48 = rng.choice(np.array([1, 2, 10, 48], dtype=np.int16), size=n)
    can_open = np.ones(n, dtype=bool)
    can_open[0] = False
    can_open[1] = False
    exit_only = ~can_open

    is_htb = np.zeros(n, dtype=bool)
    is_htb[2] = True
    is_htb[5] = True  # HTB with w_old == 0 -> w_i >= 0

    adv_20 = np.full(n, 10_000_000.0)
    aum = 25_000_000.0
    participation = 0.05
    tau = participation * adv_20 / aum  # 0.02
    # Give exit_only smaller tau so partial wind-down is verified
    tau_custom = tau.copy()
    adv_20[0] = 2_000_000.0  # tau = 0.004 -> w[0] must be 0.011
    adv_20[1] = 2_500_000.0  # tau = 0.005 -> w[1] must be -0.007

    c_lin = np.full(n, 0.0005)
    k_imp = np.full(n, 0.005)
    x_z = build_zscored_exposure_matrix(beta, lmc, v60, ff48, can_open)

    res = solve_daily_portfolio(
        mu=mu,
        w_old=w_old,
        b_mat=b_mat,
        f_sqrt_h=f_sqrt_h,
        d_sqrt_h=d_sqrt_h,
        x_z=x_z,
        c_lin=c_lin,
        k_imp=k_imp,
        adv_20=adv_20,
        is_htb=is_htb,
        exit_only=exit_only,
        lam=10.0,
        rho=100.0,
        aum=aum,
        participation=participation,
    )
    assert res.is_optimal or res.is_inaccurate
    assert not res.is_failed
    w = res.w

    # exit_only exact wind-down
    assert w[0] == pytest.approx(0.015 - 0.004, abs=1e-6)
    assert w[1] == pytest.approx(-0.012 + 0.005, abs=1e-6)

    # HTB restrictions
    assert w[2] >= min(0.0, -0.008 + 0.02) - 1e-6
    assert w[5] >= -1e-6

    # Participation & caps
    dw = w - w_old
    tau_actual = participation * adv_20 / aum
    assert np.all(np.abs(dw) <= tau_actual + 1e-6)
    assert np.all(np.abs(w) <= np.maximum(0.02, np.abs(w_old) - tau_actual) + 1e-6)
    assert np.sum(np.abs(w)) <= max(2.0, np.sum(np.maximum(np.abs(w_old) - tau_actual, 0.0))) + 1e-6
    assert res.ex_ante_vol_ann > 0.0


def test_optimizer_mu_zero_decays_toward_zero() -> None:
    """Spec v3.3: with mu = 0, replacing |w - w_old| with |w - 0.8*w_old| decays positions toward zero."""
    rng = np.random.default_rng(7)
    n = 40
    k = 5
    mu = np.zeros(n, dtype=np.float64)
    w_start = np.zeros(n, dtype=np.float64)
    w_start[:10] = 0.01
    w_start[10:20] = -0.01

    b_mat = rng.normal(0.0, 0.05, size=(n, k))
    f_sqrt_h = np.linspace(0.02, 0.005, k)
    d_sqrt_h = np.full(n, 0.03)
    beta = rng.normal(1.0, 0.2, size=n)
    lmc = rng.normal(22.0, 1.0, size=n)
    v60 = np.full(n, 0.25)
    ff48 = np.array([1, 2, 3, 4] * (n // 4), dtype=np.int16)
    can_open = np.ones(n, dtype=bool)
    exit_only = np.zeros(n, dtype=bool)
    is_htb = np.zeros(n, dtype=bool)
    adv_20 = np.full(n, 20_000_000.0)
    c_lin = np.full(n, 0.001)
    k_imp = np.full(n, 0.002)
    x_z = build_zscored_exposure_matrix(beta, lmc, v60, ff48, can_open)

    w_cur = w_start.copy()
    gross_path = [float(np.sum(np.abs(w_cur)))]
    for _ in range(5):
        res = solve_daily_portfolio(
            mu=mu,
            w_old=w_cur,
            b_mat=b_mat,
            f_sqrt_h=f_sqrt_h,
            d_sqrt_h=d_sqrt_h,
            x_z=x_z,
            c_lin=c_lin,
            k_imp=k_imp,
            adv_20=adv_20,
            is_htb=is_htb,
            exit_only=exit_only,
            lam=1.0,
            rho=1.0,
            linear_cost_decay=0.8,
        )
        assert res.is_optimal or res.is_inaccurate
        w_cur = res.w
        gross_path.append(float(np.sum(np.abs(w_cur))))

    assert gross_path[1] < gross_path[0]
    assert gross_path[-1] < 0.5 * gross_path[0]
