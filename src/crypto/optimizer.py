"""Trailing K=8 PCA risk model + CVXPY/Clarabel conic optimizer for Binance USD-M Perps."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cvxpy as cp
import numpy as np
import polars as pl

from crypto.config import (
    BARS_PER_YEAR,
    DEFAULT_AUM,
    DEFAULT_ETA,
    MAX_GROSS_LEV,
    MAX_PARTICIPATION,
    W_MAX,
)


class CryptoReturnMatrix:
    """Compact (n_bars, n_symbols) matrix of 8h bar close-to-close returns for fast trailing PCA."""

    def __init__(self, df: pl.DataFrame) -> None:
        sub = df.select(["bar_open_ts", "symbol", "ret_bar"])
        all_ts_s = sub["bar_open_ts"].unique().sort()
        all_ts = all_ts_s.to_list()
        all_ts_phys = all_ts_s.to_physical().to_numpy()
        all_syms = sub["symbol"].unique().sort().to_list()
        self.ts_list = all_ts
        self.ts_to_idx: dict[datetime, int] = {t: i for i, t in enumerate(all_ts)}
        self.sym_to_col: dict[str, int] = {str(s): i for i, s in enumerate(all_syms)}

        mat = np.full((len(all_ts), len(all_syms)), np.nan, dtype=np.float32)
        ti = np.searchsorted(all_ts_phys, sub["bar_open_ts"].to_physical().to_numpy()).astype(np.int32)
        sc = sub["symbol"].replace_strict(self.sym_to_col).to_numpy().astype(np.int32)
        rv = np.asarray(sub["ret_bar"].fill_null(np.nan).to_numpy(), dtype=np.float32)
        mat[ti, sc] = rv
        self.mat = mat

    def compute_pca_risk(
        self,
        ts: datetime,
        symbols: list[str],
        window: int = 90,
        n_factors: int = 8,
        horizon: int = 3,
        idio_floor: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(symbols)
        ti = self.ts_to_idx.get(ts)
        if ti is None or n == 0:
            k0 = min(n_factors, max(1, n))
            return np.zeros((n, k0)), np.zeros(k0), np.full(n, np.sqrt(horizon * 1e-4))

        s = max(0, ti - window + 1)
        e = ti + 1
        cols = np.array([self.sym_to_col.get(sym, -1) for sym in symbols], dtype=np.int32)
        valid_c = cols >= 0
        t_len = e - s
        r_win = np.zeros((t_len, n), dtype=np.float64)
        if np.any(valid_c):
            sl = self.mat[s:e, :][:, cols[valid_c]].astype(np.float64)
            obs = np.sum(np.isfinite(sl), axis=0)
            cm = np.nanmean(sl, axis=0)
            cm = np.where(np.isfinite(cm), cm, 0.0)
            r_win[:, valid_c] = np.where(np.isfinite(sl), sl - cm, 0.0)
        else:
            obs = np.zeros(0, dtype=np.int32)

        if t_len < 12:
            k0 = min(n_factors, max(1, n))
            return np.zeros((n, k0)), np.zeros(k0), np.full(n, np.sqrt(horizon * 4e-4))

        u, sv, vt = np.linalg.svd(r_win, full_matrices=False)
        k = min(n_factors, len(sv), n)
        denom = float(max(1, t_len - 1))
        b_mat = vt[:k, :].T.copy()
        f_sqrt_h = np.sqrt(float(horizon) * (sv[:k] ** 2) / denom)
        resid = r_win - (u[:, :k] * sv[:k]) @ vt[:k, :]
        d_var = np.sum(resid ** 2, axis=0) / denom
        if np.any(valid_c):
            sparse = np.zeros(n, dtype=bool)
            sparse[valid_c] = obs < 20
            d_var[sparse] = np.maximum(d_var[sparse], 1e-3)
        d_var = np.maximum(d_var, idio_floor)
        return b_mat, f_sqrt_h, np.sqrt(float(horizon) * d_var)


def build_neutrality_matrix(
    beta_btc: np.ndarray,
    beta_eth: np.ndarray,
    log_qvol: np.ndarray,
    vol_14d: np.ndarray,
    can_open: np.ndarray,
) -> np.ndarray:
    """Build [1, z(beta_btc), z(beta_eth), z(log_qvol), z(vol_14d)] exposure matrix."""
    n = len(beta_btc)
    cols = [np.ones(n, dtype=np.float64)]
    for raw in (beta_btc, beta_eth, log_qvol, vol_14d):
        arr = np.asarray(raw, dtype=np.float64)
        ref = arr[can_open & np.isfinite(arr)]
        if len(ref) >= 2:
            mu, sd = float(np.mean(ref)), float(np.std(ref, ddof=0))
        else:
            mu, sd = 0.0, 1.0
        z = np.zeros(n, dtype=np.float64)
        ok = np.isfinite(arr)
        if sd > 1e-12:
            z[ok] = np.clip((arr[ok] - mu) / sd, -5.0, 5.0)
        cols.append(z)
    return np.column_stack(cols)


@dataclass
class CryptoSolveResult:
    w: np.ndarray
    status: str
    is_optimal: bool
    is_inaccurate: bool
    is_failed: bool
    ex_ante_vol_ann: float
    max_exp: float


def solve_crypto_bar(
    mu: np.ndarray,
    w_old: np.ndarray,
    b_mat: np.ndarray,
    f_sqrt_h: np.ndarray,
    d_sqrt_h: np.ndarray,
    x_z: np.ndarray,
    c_lin: np.ndarray,
    k_imp: np.ndarray,
    qvol_8h: np.ndarray,
    block_new_short: np.ndarray,
    exit_only: np.ndarray,
    lam: float = 2.0,
    rho: float = 5.0,
    aum: float = DEFAULT_AUM,
    participation: float = MAX_PARTICIPATION,
    w_max: float = W_MAX,
    max_gross_lev: float = MAX_GROSS_LEV,
    horizon: int = 3,
    opt_c: float = 1.0,
) -> CryptoSolveResult:
    n = len(mu)
    if n == 0:
        return CryptoSolveResult(np.zeros(0), "empty", True, False, False, 0.0, 0.0)

    mu_eff = np.where(exit_only | (~np.isfinite(mu)), 0.0, mu)
    w_prev = np.where(np.isfinite(w_old), w_old, 0.0)
    qv_safe = np.where(np.isfinite(qvol_8h) & (qvol_8h > 0.0), qvol_8h, 0.0)
    tau = float(participation) * qv_safe / float(aum)

    cap_i = np.maximum(w_max, np.abs(w_prev) - tau)
    lb = np.maximum(-cap_i, w_prev - tau)
    ub = np.minimum(cap_i, w_prev + tau)

    # Short-squeeze guard: block new shorts (existing short can only cover/hold)
    sq_lb = np.minimum(0.0, w_prev)
    lb = np.where(block_new_short, np.maximum(lb, sq_lb), lb)

    for i in np.flatnonzero(exit_only):
        wo, ti = w_prev[i], tau[i]
        if wo > 0.0:
            lb[i] = ub[i] = max(0.0, wo - ti)
        elif wo < 0.0:
            lb[i] = ub[i] = min(0.0, wo + ti)
        else:
            lb[i] = ub[i] = 0.0

    eps = (lb > ub) & (lb - ub <= 1e-12)
    if np.any(eps):
        mid = 0.5 * (lb[eps] + ub[eps])
        lb[eps] = ub[eps] = mid

    gross_cap = float(max(max_gross_lev, np.sum(np.maximum(np.abs(w_prev) - tau, 0.0))))

    w = cp.Variable(n)
    t_abs = cp.Variable(n, nonneg=True)
    dw = w - w_prev
    risk = 0.5 * float(lam) * (cp.sum_squares(cp.multiply(f_sqrt_h, b_mat.T @ w)) + cp.sum_squares(cp.multiply(d_sqrt_h, w)))
    cost = cp.sum(cp.multiply(float(opt_c) * c_lin, t_abs) + cp.multiply(k_imp, cp.power(t_abs, 1.5)))
    neut = 0.5 * float(rho) * cp.sum_squares(x_z.T @ w)
    prob = cp.Problem(
        cp.Minimize(-mu_eff @ w + risk + cost + neut),
        [t_abs >= dw, t_abs >= -dw, w >= lb, w <= ub, cp.norm1(w) <= gross_cap],
    )
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7, max_iter=200)
        status = str(prob.status)
    except Exception:
        return CryptoSolveResult(w_prev.copy(), "solver_error", False, False, True, 0.0, 0.0)

    is_opt = status == cp.OPTIMAL
    is_inacc = status == cp.OPTIMAL_INACCURATE
    if (is_opt or is_inacc) and w.value is not None and np.all(np.isfinite(w.value)):
        ws = np.asarray(w.value, dtype=np.float64)
        fw = f_sqrt_h * (b_mat.T @ ws)
        dv = d_sqrt_h * ws
        var_h = float(np.dot(fw, fw) + np.dot(dv, dv))
        ex_vol = float(np.sqrt(max(0.0, var_h)) * np.sqrt(BARS_PER_YEAR / float(horizon)))
        max_exp = float(np.max(np.abs(x_z.T @ ws)))
        return CryptoSolveResult(ws, status, is_opt, is_inacc, False, ex_vol, max_exp)
    return CryptoSolveResult(w_prev.copy(), status, False, False, True, 0.0, 0.0)


@dataclass
class CryptoOptDiagnostics:
    n_solves: int = 0
    n_optimal: int = 0
    n_inaccurate: int = 0
    n_infeasible: int = 0
    n_failed: int = 0
    ex_ante_vols: list[float] = field(default_factory=list)
    max_exps: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_solves": self.n_solves,
            "n_optimal": self.n_optimal,
            "n_inaccurate": self.n_inaccurate,
            "n_infeasible": self.n_infeasible,
            "n_failed": self.n_failed,
            "mean_ex_ante_vol": float(np.mean(self.ex_ante_vols)) if self.ex_ante_vols else 0.0,
            "max_exp": float(np.max(self.max_exps)) if self.max_exps else 0.0,
        }
