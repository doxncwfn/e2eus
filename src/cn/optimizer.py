"""Trailing K=20 PCA risk model + CVXPY/Clarabel Long-Only Index-Enhanced optimizer for src/cn."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import cvxpy as cp
import numpy as np
import polars as pl

from cn.config import (
    COMMISSION_RATE,
    DEFAULT_AUM,
    DEFAULT_ETA,
    DEFAULT_HORIZON,
    MAX_ACTIVE_WEIGHT,
    MAX_PARTICIPATION,
    SPREAD_FLOOR,
    STAMP_CUT_DATE,
    STAMP_POST,
    STAMP_PRE,
    TRADING_DAYS_PER_YEAR,
)


class CnReturnMatrix:
    """Compact (n_days, n_symbols) matrix of daily adjusted close-to-close returns for trailing PCA."""

    def __init__(self, df: pl.DataFrame) -> None:
        sub = (
            df.select(["trade_date", "symbol", "adj_close", "is_suspended"])
            .sort(["symbol", "trade_date"])
            .with_columns(
                pl.col("is_suspended").shift(1).over("symbol").fill_null(True).alias("__ps__"),
                pl.col("adj_close").shift(1).over("symbol").alias("__pc__"),
            )
            .with_columns(
                pl.when(
                    (~pl.col("is_suspended").fill_null(False))
                    & (~pl.col("__ps__"))
                    & pl.col("adj_close").is_not_null()
                    & (pl.col("adj_close") > 0.0)
                    & pl.col("__pc__").is_not_null()
                    & (pl.col("__pc__") > 0.0)
                )
                .then(pl.col("adj_close") / pl.col("__pc__") - 1.0)
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias("__ret__")
            )
            .select(["trade_date", "symbol", "__ret__"])
        )
        all_dt_s = sub["trade_date"].unique().sort()
        all_dt = all_dt_s.to_list()
        all_dt_phys = all_dt_s.to_physical().to_numpy()
        all_syms = sub["symbol"].unique().sort().to_list()
        self.dates = all_dt
        self.dt_to_idx: dict[date, int] = {d: i for i, d in enumerate(all_dt)}
        self.sym_to_col: dict[str, int] = {str(s): i for i, s in enumerate(all_syms)}

        mat = np.full((len(all_dt), len(all_syms)), np.nan, dtype=np.float32)
        di = np.searchsorted(all_dt_phys, sub["trade_date"].to_physical().to_numpy()).astype(np.int32)
        sc = sub["symbol"].replace_strict(self.sym_to_col).to_numpy().astype(np.int32)
        rv = np.asarray(sub["__ret__"].fill_null(np.nan).to_numpy(), dtype=np.float32)
        mat[di, sc] = rv
        self.mat = mat

    def compute_pca_risk(
        self,
        trade_date: date,
        symbols: list[str],
        window: int = 242,
        n_factors: int = 20,
        horizon: int = DEFAULT_HORIZON,
        idio_floor: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(symbols)
        di = self.dt_to_idx.get(trade_date)
        if di is None or n == 0:
            k0 = min(n_factors, max(1, n))
            return np.zeros((n, k0)), np.zeros(k0), np.full(n, np.sqrt(horizon * 4e-4))

        s = max(0, di - int(window) + 1)
        e = di + 1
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

        if t_len < 20:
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
            sparse[valid_c] = obs < 30
            d_var[sparse] = np.maximum(d_var[sparse], 4e-4)
        d_var = np.maximum(d_var, idio_floor)
        return b_mat, f_sqrt_h, np.sqrt(float(horizon) * d_var)


def compute_cs_half_spread(df: pl.DataFrame, spread_floor: float = SPREAD_FLOOR) -> pl.DataFrame:
    """Strictly causal Corwin-Schultz (2012) high-low 20d median half-spread estimator."""
    ordered = df.sort(["symbol", "trade_date"])
    active = (
        (~pl.col("is_suspended").fill_null(False))
        & pl.col("raw_high").is_not_null()
        & pl.col("raw_low").is_not_null()
        & (pl.col("raw_low") > 0.0)
        & (pl.col("raw_high") > pl.col("raw_low"))
    )
    k2 = float(3.0 - 2.0 * np.sqrt(2.0))
    c_beta = float(np.sqrt(2.0) - 1.0)
    c_gamma = float(np.sqrt(2.0) / k2)

    cs = (
        ordered.with_columns(
            pl.when(active).then(pl.col("raw_high")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("__h__"),
            pl.when(active).then(pl.col("raw_low")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("__l__"),
        )
        .with_columns(
            (pl.col("__h__") / pl.col("__l__")).log().pow(2).alias("__hl2__"),
            pl.max_horizontal(pl.col("__h__"), pl.col("__h__").shift(1).over("symbol")).alias("__h2__"),
            pl.min_horizontal(pl.col("__l__"), pl.col("__l__").shift(1).over("symbol")).alias("__l2__"),
        )
        .with_columns(
            (pl.col("__hl2__") + pl.col("__hl2__").shift(1).over("symbol")).alias("__beta__"),
            (pl.col("__h2__") / pl.col("__l2__")).log().pow(2).alias("__gamma__"),
        )
        .with_columns(
            (c_beta * pl.col("__beta__").sqrt() / k2 - c_gamma * pl.col("__gamma__").sqrt()).alias("__alpha__")
        )
        .with_columns(
            (2.0 * (pl.col("__alpha__").exp() - 1.0) / (1.0 + pl.col("__alpha__").exp()))
            .clip(0.0, 0.05)
            .alias("__cs_s__")
        )
        .with_columns(
            pl.col("__cs_s__")
            .rolling_median(window_size=20, min_samples=5)
            .over("symbol")
            .alias("cs_spread_20d")
        )
        .with_columns(
            pl.when(pl.col("cs_spread_20d").is_not_null() & (pl.col("cs_spread_20d") > 0.0))
            .then((0.5 * pl.col("cs_spread_20d")).clip(float(spread_floor), 0.0050))
            .otherwise(pl.lit(float(spread_floor)))
            .alias("half_spread_est")
        )
        .drop(["__h__", "__l__", "__hl2__", "__h2__", "__l2__", "__beta__", "__gamma__", "__alpha__", "__cs_s__"])
        .sort(["trade_date", "symbol"])
    )
    return cs


def get_stamp_duty_sell(trade_date_exec: date, flat_stamp_10bps: bool = False) -> float:
    """Exact PIT China A-share sell-only stamp duty (10 bps pre-2023-08-28, 5 bps on/after)."""
    if flat_stamp_10bps or trade_date_exec < STAMP_CUT_DATE:
        return STAMP_PRE
    return STAMP_POST


def compute_cn_cost_vectors(
    trade_date_exec: date,
    half_spread: np.ndarray,
    sigma_daily: np.ndarray,
    adv_20_rmb: np.ndarray,
    aum: float = DEFAULT_AUM,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    flat_stamp_10bps: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute asymmetric buy/sell linear cost and 3/2-power impact coeff (exact parity)."""
    hs = np.where(np.isfinite(half_spread) & (half_spread > 0.0), half_spread, SPREAD_FLOOR)
    stamp = get_stamp_duty_sell(trade_date_exec, flat_stamp_10bps=flat_stamp_10bps)
    cm = float(cost_mult)
    c_buy = cm * (COMMISSION_RATE + hs)
    c_sell = cm * (COMMISSION_RATE + stamp + hs)

    sig = np.where(np.isfinite(sigma_daily) & (sigma_daily > 0.0), sigma_daily, 0.0)
    adv = np.where(np.isfinite(adv_20_rmb) & (adv_20_rmb > 0.0), adv_20_rmb, np.nan)
    k_imp = np.where(
        np.isfinite(adv),
        cm * float(eta) * sig * np.sqrt(float(aum) / adv),
        0.0,
    )
    return c_buy, c_sell, k_imp


def build_cn_neutrality_matrix(
    beta_252d: np.ndarray,
    log_float_mktcap: np.ndarray,
    in_csi1000: np.ndarray,
) -> np.ndarray:
    """Build (n, 2) matrix ``[z(beta_252d), z(log_float_mktcap)]`` z-scored on ``in_csi1000``."""
    n = len(beta_252d)
    cols: list[np.ndarray] = []
    for raw in (beta_252d, log_float_mktcap):
        arr = np.asarray(raw, dtype=np.float64)
        ref = arr[in_csi1000 & np.isfinite(arr)]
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
class CnSolveResult:
    w: np.ndarray
    status: str
    is_optimal: bool
    is_inaccurate: bool
    is_failed: bool
    ex_ante_te_ann: float
    beta_active: float
    size_active: float
    target_sum: float


def solve_cn_index_enhanced(
    mu: np.ndarray,
    w_b: np.ndarray,
    w_prev: np.ndarray,
    b_mat: np.ndarray,
    f_sqrt_h: np.ndarray,
    d_sqrt_h: np.ndarray,
    x_z: np.ndarray,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    k_imp: np.ndarray,
    adv_20_rmb: np.ndarray,
    can_buy: np.ndarray,
    exit_only: np.ndarray,
    is_suspended: np.ndarray,
    lam: float = 2.0,
    rho: float = 25.0,
    aum: float = DEFAULT_AUM,
    participation: float = MAX_PARTICIPATION,
    w_active_max: float = MAX_ACTIVE_WEIGHT,
    horizon: int = DEFAULT_HORIZON,
    opt_c: float = 1.0,
) -> CnSolveResult:
    """Solve Long-Only Index-Enhanced conic program via CVXPY + Clarabel (opt_c=1.0 exact parity)."""
    n = len(mu)
    if n == 0:
        return CnSolveResult(np.zeros(0), "empty", True, False, False, 0.0, 0.0, 0.0, 0.0)

    wb = np.where(np.isfinite(w_b) & (w_b > 0.0), w_b, 0.0)
    wp = np.where(np.isfinite(w_prev) & (w_prev > 0.0), w_prev, 0.0)
    mu_eff = np.where(can_buy & (~exit_only) & (~is_suspended) & np.isfinite(mu), mu, 0.0)
    adv_safe = np.where(np.isfinite(adv_20_rmb) & (adv_20_rmb > 0.0), adv_20_rmb, 0.0)
    tau = float(participation) * adv_safe / float(aum)

    # Feasibility-guaranteed per-stock bounds
    lb = np.zeros(n, dtype=np.float64)
    ub = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if is_suspended[i]:
            lb[i] = ub[i] = wp[i]
        elif exit_only[i]:
            ub[i] = wp[i]
            lb[i] = max(0.0, wp[i] - tau[i])
        elif not can_buy[i]:
            ub[i] = wp[i]
            lb[i] = max(0.0, wb[i] - w_active_max, wp[i] - tau[i])
            if lb[i] > ub[i]:
                lb[i] = ub[i] = wp[i]
        else:
            hi = max(wb[i] + w_active_max, wp[i] - tau[i])
            lo = min(max(0.0, wb[i] - w_active_max), wp[i] + tau[i])
            lb[i] = max(0.0, lo, wp[i] - tau[i])
            ub[i] = min(hi, wp[i] + tau[i])
            if lb[i] > ub[i]:
                mid = 0.5 * (lb[i] + ub[i])
                lb[i] = ub[i] = max(0.0, mid)

    sum_lb = float(np.sum(lb))
    sum_ub = float(np.sum(ub))
    target_sum = float(min(1.0, max(sum_lb, min(1.0, sum_ub))))

    # Handle degenerate case where lb == ub everywhere
    if sum_ub - sum_lb <= 1e-12:
        ws = lb.copy()
        a_s = ws - wb
        fw = f_sqrt_h * (b_mat.T @ a_s)
        dv = d_sqrt_h * a_s
        te = float(np.sqrt(max(0.0, float(np.dot(fw, fw) + np.dot(dv, dv)))) * np.sqrt(TRADING_DAYS_PER_YEAR / float(horizon)))
        ex = x_z.T @ a_s
        return CnSolveResult(ws, "fixed", True, False, False, te, float(ex[0]), float(ex[1]), target_sum)

    w = cp.Variable(n, nonneg=True)
    u_pos = cp.Variable(n, nonneg=True)
    u_neg = cp.Variable(n, nonneg=True)
    a = w - wb

    risk = 0.5 * float(lam) * (
        cp.sum_squares(cp.multiply(f_sqrt_h, b_mat.T @ a))
        + cp.sum_squares(cp.multiply(d_sqrt_h, a))
    )
    cost = cp.sum(
        cp.multiply(float(opt_c) * c_buy, u_pos)
        + cp.multiply(float(opt_c) * c_sell, u_neg)
        + cp.multiply(k_imp, cp.power(u_pos + u_neg, 1.5))
    )
    neut = 0.5 * float(rho) * cp.sum_squares(x_z.T @ a)

    prob = cp.Problem(
        cp.Minimize(-mu_eff @ a + risk + cost + neut),
        [w - wp == u_pos - u_neg, w >= lb, w <= ub, cp.sum(w) == target_sum],
    )
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6, max_iter=200)
        status = str(prob.status)
    except Exception:
        return CnSolveResult(wp.copy(), "solver_error", False, False, True, 0.0, 0.0, 0.0, target_sum)

    is_opt = status == cp.OPTIMAL
    is_inacc = status == cp.OPTIMAL_INACCURATE
    if (is_opt or is_inacc) and w.value is not None and np.all(np.isfinite(w.value)):
        ws = np.maximum(0.0, np.asarray(w.value, dtype=np.float64))
        a_s = ws - wb
        fw = f_sqrt_h * (b_mat.T @ a_s)
        dv = d_sqrt_h * a_s
        var_h = float(np.dot(fw, fw) + np.dot(dv, dv))
        te_ann = float(np.sqrt(max(0.0, var_h)) * np.sqrt(TRADING_DAYS_PER_YEAR / float(horizon)))
        ex = x_z.T @ a_s
        return CnSolveResult(ws, status, is_opt, is_inacc, False, te_ann, float(ex[0]), float(ex[1]), target_sum)
    return CnSolveResult(wp.copy(), status, False, False, True, 0.0, 0.0, 0.0, target_sum)


@dataclass
class CnOptDiagnostics:
    n_solves: int = 0
    n_optimal: int = 0
    n_inaccurate: int = 0
    n_failed: int = 0
    ex_ante_tes: list[float] = field(default_factory=list)
    beta_actives: list[float] = field(default_factory=list)
    size_actives: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_solves": self.n_solves,
            "n_optimal": self.n_optimal,
            "n_inaccurate": self.n_inaccurate,
            "n_failed": self.n_failed,
            "mean_ex_ante_te": float(np.mean(self.ex_ante_tes)) if self.ex_ante_tes else 0.0,
            "mean_abs_beta_active": float(np.mean(np.abs(self.beta_actives))) if self.beta_actives else 0.0,
            "mean_abs_size_active": float(np.mean(np.abs(self.size_actives))) if self.size_actives else 0.0,
        }
