"""Phase 2 Step 4: 30-factor PCA risk model + CVXPY/Clarabel conic optimizer + closed-loop backtest."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import cvxpy as cp
import numpy as np
import polars as pl

from e2eus.backtest import summarize_backtest
from e2eus.config import (
    COMMISSION_RATE,
    DEFAULT_AUM,
    DEFAULT_BORROW_ANNUAL,
    DEFAULT_ETA,
    DEFAULT_PARTICIPATION,
    HORIZON,
    LINEAR_SPREAD_FLOOR,
    TRADING_DAYS_PER_YEAR,
)

_SQRT_252 = float(np.sqrt(TRADING_DAYS_PER_YEAR))
_ANN_FACTOR_H = float(np.sqrt(TRADING_DAYS_PER_YEAR / HORIZON))
_SQRT_H = float(np.sqrt(HORIZON))


class DailyReturnMatrix:
    """Compact (n_dates, n_permnos) matrix of raw daily total returns for fast trailing PCA."""

    def __init__(self, df_clean: pl.DataFrame) -> None:
        sub = df_clean.filter(pl.col("dlydelflg") == "N").select(
            ["dlycaldt", "permno", "dlyret_clean"]
        )
        all_dates = sub["dlycaldt"].unique().sort().to_list()
        all_permnos = sub["permno"].unique().sort().to_list()

        self.dates = all_dates
        self.date_to_idx: dict[date, int] = {d: i for i, d in enumerate(all_dates)}
        self.permno_to_col: dict[int, int] = {int(p): i for i, p in enumerate(all_permnos)}

        n_d = len(all_dates)
        n_p = len(all_permnos)
        mat = np.full((n_d, n_p), np.nan, dtype=np.float32)

        d_idx = sub["dlycaldt"].replace_strict(self.date_to_idx).to_numpy().astype(np.int32)
        p_idx = sub["permno"].replace_strict(self.permno_to_col).to_numpy().astype(np.int32)
        vals = np.asarray(sub["dlyret_clean"].fill_null(np.nan).to_numpy(), dtype=np.float32)
        mat[d_idx, p_idx] = vals
        self.mat = mat

    def compute_pca_risk(
        self,
        dt: date,
        permnos: np.ndarray,
        window: int = 252,
        n_factors: int = 30,
        horizon: int = HORIZON,
        idio_floor_daily: float = 1e-8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate K-factor PCA risk model on trailing ``window`` days of raw total returns.

        Returns horizon-scaled components (``Sigma_H = B @ diag(f_sqrt_h^2) @ B^T + diag(d_sqrt_h^2)``):
          - ``B``: shape ``(n_assets, k)``
          - ``f_sqrt_h``: shape ``(k,)``
          - ``d_sqrt_h``: shape ``(n_assets,)``
        """
        n = len(permnos)
        di = self.date_to_idx.get(dt)
        if di is None or n == 0:
            k_empty = min(n_factors, max(1, n))
            return (
                np.zeros((n, k_empty), dtype=np.float64),
                np.zeros(k_empty, dtype=np.float64),
                np.full(n, np.sqrt(horizon * 1e-4), dtype=np.float64),
            )

        s = max(0, di - window + 1)
        e = di + 1
        cols = np.array([self.permno_to_col.get(int(p), -1) for p in permnos], dtype=np.int32)
        valid_col = cols >= 0

        t_len = e - s
        r_win = np.zeros((t_len, n), dtype=np.float64)
        if np.any(valid_col):
            raw_slice = self.mat[s:e, :][:, cols[valid_col]].astype(np.float64)
            # Track per-column valid observations before zero-filling missing returns
            obs_count = np.sum(np.isfinite(raw_slice), axis=0)
            col_mean = np.nanmean(raw_slice, axis=0)
            col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
            centered = np.where(np.isfinite(raw_slice), raw_slice - col_mean, 0.0)
            r_win[:, valid_col] = centered
        else:
            obs_count = np.zeros(0, dtype=np.int32)

        if t_len < 10:
            k_empty = min(n_factors, max(1, n))
            d_var = np.full(n, max(idio_floor_daily, 1e-4), dtype=np.float64)
            return (
                np.zeros((n, k_empty), dtype=np.float64),
                np.zeros(k_empty, dtype=np.float64),
                np.sqrt(horizon * d_var),
            )

        # Economy SVD on (T x N) demeaned daily return matrix
        u, sv, vt = np.linalg.svd(r_win, full_matrices=False)
        k = min(n_factors, len(sv), n)
        denom = float(max(1, t_len - 1))

        b_mat = vt[:k, :].T.copy()  # (n, k)
        f_var_daily = (sv[:k] ** 2) / denom
        f_sqrt_h = np.sqrt(float(horizon) * f_var_daily)

        # Residual idiosyncratic variance
        resid = r_win - (u[:, :k] * sv[:k]) @ vt[:k, :]
        d_var_daily = np.sum(resid ** 2, axis=0) / denom
        # Floor names with very sparse observations to avoid unrealistically tiny variance
        if np.any(valid_col):
            sparse = np.zeros(n, dtype=bool)
            sparse[valid_col] = obs_count < 60
            d_var_daily[sparse] = np.maximum(d_var_daily[sparse], 4e-4)
        d_var_daily = np.maximum(d_var_daily, idio_floor_daily)
        d_sqrt_h = np.sqrt(float(horizon) * d_var_daily)

        return b_mat, f_sqrt_h, d_sqrt_h


def build_zscored_exposure_matrix(
    beta: np.ndarray,
    log_mktcap: np.ndarray,
    vol_60d: np.ndarray,
    ff48: np.ndarray,
    can_open: np.ndarray,
) -> np.ndarray:
    """Build exposure matrix ``X_z`` with continuous columns z-scored on ``can_open`` + FF48 dummies (no intercept)."""
    n = len(beta)
    cont_list: list[np.ndarray] = []
    for col in (beta, log_mktcap, vol_60d):
        arr = np.asarray(col, dtype=np.float64)
        ref = arr[can_open & np.isfinite(arr)]
        if len(ref) >= 2:
            mu = float(np.mean(ref))
            sd = float(np.std(ref, ddof=0))
        else:
            mu, sd = 0.0, 1.0
        z = np.zeros(n, dtype=np.float64)
        ok = np.isfinite(arr)
        if sd > 1e-12:
            z[ok] = np.clip((arr[ok] - mu) / sd, -5.0, 5.0)
        cont_list.append(z)

    present_ff48 = np.unique(ff48)
    k_ind = len(present_ff48)
    x = np.zeros((n, 3 + k_ind), dtype=np.float64)
    x[:, 0] = cont_list[0]
    x[:, 1] = cont_list[1]
    x[:, 2] = cont_list[2]
    col_idx = np.searchsorted(present_ff48, ff48)
    x[np.arange(n), 3 + col_idx] = 1.0
    return x


@dataclass
class SolveResult:
    w: np.ndarray
    status: str
    is_optimal: bool
    is_inaccurate: bool
    is_failed: bool
    ex_ante_vol_ann: float
    max_factor_exp: float
    solve_error: str | None = None


def solve_daily_portfolio(
    mu: np.ndarray,
    w_old: np.ndarray,
    b_mat: np.ndarray,
    f_sqrt_h: np.ndarray,
    d_sqrt_h: np.ndarray,
    x_z: np.ndarray,
    c_lin: np.ndarray,
    k_imp: np.ndarray,
    adv_20: np.ndarray,
    is_htb: np.ndarray,
    exit_only: np.ndarray,
    lam: float,
    rho: float,
    aum: float = DEFAULT_AUM,
    participation: float = DEFAULT_PARTICIPATION,
    borrow_annual: float = DEFAULT_BORROW_ANNUAL,
    max_name_weight: float = 0.02,
    max_gross_lev: float = 2.0,
    horizon: int = HORIZON,
    linear_cost_decay: float = 0.8,
) -> SolveResult:
    """Solve single-day conic portfolio optimization via CVXPY + Clarabel (Phase 2 Step 4).

    Never silently relaxes constraints or skips failures; returns exact solver status.
    """
    n = len(mu)
    if n == 0:
        return SolveResult(
            w=np.zeros(0, dtype=np.float64),
            status="empty",
            is_optimal=True,
            is_inaccurate=False,
            is_failed=False,
            ex_ante_vol_ann=0.0,
            max_factor_exp=0.0,
        )

    mu_eff = np.where(exit_only | (~np.isfinite(mu)), 0.0, mu)
    w_prev = np.where(np.isfinite(w_old), w_old, 0.0)
    adv_safe = np.where(np.isfinite(adv_20) & (adv_20 > 0.0), adv_20, 0.0)
    tau = float(participation) * adv_safe / float(aum)

    # Box bounds per asset combining:
    #   |dw_i| <= tau_i
    #   |w_i| <= max(0.02, |w_old_i| - tau_i)
    #   HTB: w_i >= min(0, w_old_i + tau_i)
    #   exit_only: same sign as w_old_i, |w_i| <= max(0, |w_old_i| - tau_i)
    cap_i = np.maximum(max_name_weight, np.abs(w_prev) - tau)
    lb = np.maximum(-cap_i, w_prev - tau)
    ub = np.minimum(cap_i, w_prev + tau)

    # HTB short restriction
    htb_lb = np.minimum(0.0, w_prev + tau)
    lb = np.where(is_htb, np.maximum(lb, htb_lb), lb)

    # exit_only wind-down toward 0 (same sign, |w| <= max(0, |w_old| - tau))
    for i in np.flatnonzero(exit_only):
        wo = w_prev[i]
        t_i = tau[i]
        if wo > 0.0:
            target_hi = max(0.0, wo - t_i)
            lb[i] = max(0.0, wo - t_i)
            ub[i] = target_hi
        elif wo < 0.0:
            target_lo = min(0.0, wo + t_i)
            lb[i] = target_lo
            ub[i] = min(0.0, wo + t_i)
        else:
            lb[i] = 0.0
            ub[i] = 0.0

    # Guard tiny floating-point inversion lb > ub from rounding
    eps_inv = (lb > ub) & (lb - ub <= 1e-12)
    if np.any(eps_inv):
        mid = 0.5 * (lb[eps_inv] + ub[eps_inv])
        lb[eps_inv] = mid
        ub[eps_inv] = mid

    gross_cap = float(max(max_gross_lev, np.sum(np.maximum(np.abs(w_prev) - tau, 0.0))))
    b_rate = float(borrow_annual) * float(horizon) / TRADING_DAYS_PER_YEAR

    w = cp.Variable(n)
    t_abs = cp.Variable(n, nonneg=True)  # t_abs >= |w - w_prev| (actual trade for impact cost)
    t_lin = cp.Variable(n, nonneg=True)  # t_lin >= |w - 0.8 * w_prev| (Spec v3.3 linear cost only)
    dw = w - w_prev
    dw_lin = w - float(linear_cost_decay) * w_prev

    # Factor + idiosyncratic variance terms (horizon-scaled H=5)
    factor_term = cp.sum_squares(cp.multiply(f_sqrt_h, b_mat.T @ w))
    idio_term = cp.sum_squares(cp.multiply(d_sqrt_h, w))
    risk_term = 0.5 * float(lam) * (factor_term + idio_term)

    # Linear (v3.3 decay) + 3/2 market impact (actual trade) + short borrow
    cost_term = cp.sum(
        cp.multiply(c_lin, t_lin) + cp.multiply(k_imp, cp.power(t_abs, 1.5))
    )
    borrow_term = b_rate * cp.sum(cp.pos(-w))

    # Quadratic neutrality penalty on X_z^T w
    neut_term = 0.5 * float(rho) * cp.sum_squares(x_z.T @ w)

    obj = cp.Minimize(-mu_eff @ w + risk_term + cost_term + borrow_term + neut_term)
    cons = [
        t_abs >= dw,
        t_abs >= -dw,
        t_lin >= dw_lin,
        t_lin >= -dw_lin,
        w >= lb,
        w <= ub,
        cp.norm1(w) <= gross_cap,
    ]
    prob = cp.Problem(obj, cons)

    try:
        prob.solve(
            solver=cp.CLARABEL,
            tol_gap_abs=1e-7,
            tol_gap_rel=1e-7,
            tol_feas=1e-7,
            max_iter=200,
        )
        status = str(prob.status)
    except Exception as exc:
        return SolveResult(
            w=w_prev.copy(),
            status=f"solver_error:{type(exc).__name__}",
            is_optimal=False,
            is_inaccurate=False,
            is_failed=True,
            ex_ante_vol_ann=0.0,
            max_factor_exp=0.0,
            solve_error=str(exc),
        )

    is_opt = status in (cp.OPTIMAL,)
    is_inacc = status in (cp.OPTIMAL_INACCURATE,)
    if (is_opt or is_inacc) and w.value is not None and np.all(np.isfinite(w.value)):
        w_sol = np.asarray(w.value, dtype=np.float64)
        # Compute ex-ante annualized volatility & max factor exposure
        fw = f_sqrt_h * (b_mat.T @ w_sol)
        dw_v = d_sqrt_h * w_sol
        var_h = float(np.dot(fw, fw) + np.dot(dw_v, dw_v))
        ex_ante_vol = float(np.sqrt(max(0.0, var_h)) * np.sqrt(TRADING_DAYS_PER_YEAR / float(horizon)))
        max_exp = float(np.max(np.abs(x_z.T @ w_sol))) if x_z.size > 0 else 0.0
        return SolveResult(
            w=w_sol,
            status=status,
            is_optimal=is_opt,
            is_inaccurate=is_inacc,
            is_failed=False,
            ex_ante_vol_ann=ex_ante_vol,
            max_factor_exp=max_exp,
        )

    return SolveResult(
        w=w_prev.copy(),
        status=status,
        is_optimal=False,
        is_inaccurate=False,
        is_failed=True,
        ex_ante_vol_ann=0.0,
        max_factor_exp=0.0,
        solve_error=f"Non-optimal status: {status}",
    )


@dataclass
class OptimizerDiagnostics:
    n_solves: int = 0
    n_optimal: int = 0
    n_optimal_inaccurate: int = 0
    n_infeasible: int = 0
    n_failed: int = 0
    failure_records: list[dict[str, Any]] = field(default_factory=list)
    ex_ante_vols: list[float] = field(default_factory=list)
    max_factor_exps: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_solves": self.n_solves,
            "n_optimal": self.n_optimal,
            "n_optimal_inaccurate": self.n_optimal_inaccurate,
            "n_infeasible": self.n_infeasible,
            "n_failed": self.n_failed,
            "failure_dates": self.failure_records[:50],
            "mean_ex_ante_vol": float(np.mean(self.ex_ante_vols)) if self.ex_ante_vols else 0.0,
            "max_factor_exp": float(np.max(self.max_factor_exps)) if self.max_factor_exps else 0.0,
            "p95_factor_exp": float(np.percentile(self.max_factor_exps, 95)) if self.max_factor_exps else 0.0,
        }


def _build_market_lookup(
    market_df: pl.DataFrame,
) -> tuple[list[date], dict[date, dict[int, tuple[float, float, bool, bool]]]]:
    from e2eus.backtest import _build_day_market_index

    return _build_day_market_index(market_df)


def run_optimized_backtest(
    df_sig: pl.DataFrame,
    df_clean_aux: pl.DataFrame,
    risk_matrix: DailyReturnMatrix,
    lam: float,
    rho: float,
    eval_start: date,
    eval_end: date,
    aum: float = DEFAULT_AUM,
    eta: float = DEFAULT_ETA,
    cost_mult: float = 1.0,
    cost_mode: str = "quoted",
    borrow_annual: float = DEFAULT_BORROW_ANNUAL,
    participation: float = DEFAULT_PARTICIPATION,
    spread_floor: float = LINEAR_SPREAD_FLOOR,
    commission: float = COMMISSION_RATE,
    initial_weights: dict[int, float] | None = None,
    record_weights: bool = False,
    linear_cost_decay: float = 0.8,
    htb_col: str = "is_htb",
    opt_linear_cost_mult: float = 1.0,
    horizon: int = HORIZON,
    max_name_weight: float = 0.02,
) -> tuple[pl.DataFrame, dict[str, Any], dict[str, Any]]:
    """Closed-loop daily optimization + exact Step 1 open-execution backtest.

    Spec v3.2.1: ``cost_mode="quoted"`` (default) uses ``quoted_half_spread_20d``;
    ``cost_mode="cs_spread"`` uses ``0.5 * cs_spread`` for legacy stress comparison.
    ``htb_col`` selects which boolean HTB column to enforce (default ``"is_htb"``).
    ``opt_linear_cost_mult`` scales ONLY the optimizer's linear turnover penalty (realized
    backtest execution costs remain at exact ``c_lin``).
    """
    if htb_col not in df_sig.columns:
        raise KeyError(f"htb_col={htb_col!r} not found in df_sig")
    all_dates, mkt_by_date = _build_market_lookup(df_clean_aux)

    # Index close-t cross-section features (mu, exposures, costs, HTB, adv_20)
    has_qhs = "quoted_half_spread_20d" in df_sig.columns
    sel_sig = [
        "dlycaldt",
        "permno",
        "mu",
        "beta_252d",
        "log_mktcap",
        "vol_60d",
        "ff48",
        "adv_20",
        "vol_20_ann",
        "cs_spread",
        htb_col,
    ]
    if has_qhs:
        sel_sig.append("quoted_half_spread_20d")
    sig_sub = df_sig.filter(pl.col("can_open")).select(sel_sig).sort(["dlycaldt", "permno"])

    sig_dates_np = sig_sub["dlycaldt"].to_numpy()
    sig_by_date: dict[date, dict[str, np.ndarray]] = {}
    if len(sig_sub) > 0:
        b = [0]
        if len(sig_sub) > 1:
            b.extend((np.flatnonzero(sig_dates_np[1:] != sig_dates_np[:-1]) + 1).tolist())
        b.append(len(sig_sub))
        for i in range(len(b) - 1):
            s, e = b[i], b[i + 1]
            dt = sig_sub["dlycaldt"][s]
            sl = sig_sub.slice(s, e - s)
            qhs_arr = (
                np.asarray(sl["quoted_half_spread_20d"].fill_null(0.0).to_numpy(), dtype=np.float64)
                if has_qhs
                else np.zeros(e - s, dtype=np.float64)
            )
            sig_by_date[dt] = {
                "permno": sl["permno"].to_numpy().astype(np.int32),
                "mu": np.asarray(sl["mu"].fill_null(0.0).to_numpy(), dtype=np.float64),
                "beta": np.asarray(sl["beta_252d"].fill_null(np.nan).to_numpy(), dtype=np.float64),
                "log_mc": np.asarray(sl["log_mktcap"].fill_null(np.nan).to_numpy(), dtype=np.float64),
                "vol60": np.asarray(sl["vol_60d"].fill_null(np.nan).to_numpy(), dtype=np.float64),
                "ff48": sl["ff48"].fill_null(48).to_numpy().astype(np.int16),
                "adv_20": np.asarray(sl["adv_20"].fill_null(0.0).to_numpy(), dtype=np.float64),
                "vol_20_ann": np.asarray(sl["vol_20_ann"].fill_null(0.0).to_numpy(), dtype=np.float64),
                "cs_spread": np.asarray(sl["cs_spread"].fill_null(0.0).to_numpy(), dtype=np.float64),
                "qhs_20d": qhs_arr,
                "is_htb": sl[htb_col].fill_null(False).to_numpy().astype(bool),
            }

    # Cache last known per-permno attributes for held exit_only names
    last_attr: dict[int, tuple[float, float, float, int, float, float, float, float, bool]] = {}

    w_old: dict[int, float] = dict(initial_weights) if initial_weights else {}
    daily_borrow_rate = float(borrow_annual) / TRADING_DAYS_PER_YEAR
    diag = OptimizerDiagnostics()
    records: list[dict[str, Any]] = []
    weight_history: list[tuple[date, dict[int, float]]] = []

    for idx in range(len(all_dates) - 1):
        sig_dt = all_dates[idx]
        exec_dt = all_dates[idx + 1]
        if exec_dt < eval_start:
            continue
        if exec_dt > eval_end:
            break

        day_data = sig_by_date.get(sig_dt)
        if day_data is None:
            continue

        p_open = day_data["permno"]
        n_open = len(p_open)
        # Update last known attributes from today's can_open rows
        for j in range(n_open):
            last_attr[int(p_open[j])] = (
                float(day_data["beta"][j]),
                float(day_data["log_mc"][j]),
                float(day_data["vol60"][j]),
                int(day_data["ff48"][j]),
                float(day_data["adv_20"][j]),
                float(day_data["vol_20_ann"][j]),
                float(day_data["cs_spread"][j]),
                float(day_data["qhs_20d"][j]),
                bool(day_data["is_htb"][j]),
            )

        open_set = set(int(p) for p in p_open)
        exit_only_pnos = sorted(p for p, wv in w_old.items() if abs(wv) > 1e-12 and p not in open_set)
        n_exit = len(exit_only_pnos)
        n_tot = n_open + n_exit

        if n_exit > 0:
            dflt_attr = (np.nan, np.nan, np.nan, 48, 0.0, 0.0, 0.0, 0.0, False)
            pnos = np.concatenate([p_open, np.array(exit_only_pnos, dtype=np.int32)])
            mu_v = np.concatenate([day_data["mu"], np.zeros(n_exit, dtype=np.float64)])
            beta_v = np.concatenate([day_data["beta"], np.array([last_attr.get(p, dflt_attr)[0] for p in exit_only_pnos])])
            lmc_v = np.concatenate([day_data["log_mc"], np.array([last_attr.get(p, dflt_attr)[1] for p in exit_only_pnos])])
            v60_v = np.concatenate([day_data["vol60"], np.array([last_attr.get(p, dflt_attr)[2] for p in exit_only_pnos])])
            ff48_v = np.concatenate([day_data["ff48"], np.array([last_attr.get(p, dflt_attr)[3] for p in exit_only_pnos], dtype=np.int16)])
            adv_v = np.concatenate([day_data["adv_20"], np.array([last_attr.get(p, dflt_attr)[4] for p in exit_only_pnos])])
            v20_v = np.concatenate([day_data["vol_20_ann"], np.array([last_attr.get(p, dflt_attr)[5] for p in exit_only_pnos])])
            cs_v = np.concatenate([day_data["cs_spread"], np.array([last_attr.get(p, dflt_attr)[6] for p in exit_only_pnos])])
            qhs_v = np.concatenate([day_data["qhs_20d"], np.array([last_attr.get(p, dflt_attr)[7] for p in exit_only_pnos])])
            htb_v = np.concatenate([day_data["is_htb"], np.array([last_attr.get(p, dflt_attr)[8] for p in exit_only_pnos], dtype=bool)])
            can_open_mask = np.zeros(n_tot, dtype=bool)
            can_open_mask[:n_open] = True
            exit_only_mask = ~can_open_mask
        else:
            pnos = p_open
            mu_v = day_data["mu"]
            beta_v = day_data["beta"]
            lmc_v = day_data["log_mc"]
            v60_v = day_data["vol60"]
            ff48_v = day_data["ff48"]
            adv_v = day_data["adv_20"]
            v20_v = day_data["vol_20_ann"]
            cs_v = day_data["cs_spread"]
            qhs_v = day_data["qhs_20d"]
            htb_v = day_data["is_htb"]
            can_open_mask = np.ones(n_tot, dtype=bool)
            exit_only_mask = np.zeros(n_tot, dtype=bool)

        w_old_vec = np.array([w_old.get(int(p), 0.0) for p in pnos], dtype=np.float64)

        # Cost parameters c_i and k_i from close t (Spec v3.2.1 quoted half-spread default, cs_spread stress)
        if cost_mode == "quoted":
            half_sp = np.where(np.isfinite(qhs_v) & (qhs_v > 0.0), qhs_v, spread_floor)
        elif cost_mode == "cs_spread":
            half_sp = np.where(np.isfinite(cs_v) & (cs_v > 0.0), 0.5 * cs_v, spread_floor)
        else:
            raise ValueError(f"Unknown cost_mode: {cost_mode}")
        c_lin = float(cost_mult) * (np.maximum(half_sp, spread_floor) + float(commission))
        sig_daily = np.where(np.isfinite(v20_v) & (v20_v > 0.0), v20_v / _SQRT_252, 0.0)
        k_imp = np.where(
            np.isfinite(adv_v) & (adv_v > 0.0),
            float(cost_mult) * float(eta) * sig_daily * np.sqrt(float(aum) / np.maximum(adv_v, 1.0)),
            0.0,
        )

        # 30-factor PCA risk model strictly <= sig_dt
        b_mat, f_sqrt_h, d_sqrt_h = risk_matrix.compute_pca_risk(sig_dt, pnos, horizon=horizon)
        x_z = build_zscored_exposure_matrix(beta_v, lmc_v, v60_v, ff48_v, can_open_mask)

        c_lin_opt = float(opt_linear_cost_mult) * c_lin
        sol = solve_daily_portfolio(
            mu=mu_v,
            w_old=w_old_vec,
            b_mat=b_mat,
            f_sqrt_h=f_sqrt_h,
            d_sqrt_h=d_sqrt_h,
            x_z=x_z,
            c_lin=c_lin_opt,
            k_imp=k_imp,
            adv_20=adv_v,
            is_htb=htb_v,
            exit_only=exit_only_mask,
            lam=lam,
            rho=rho,
            aum=aum,
            participation=participation,
            borrow_annual=borrow_annual,
            max_name_weight=max_name_weight,
            horizon=horizon,
            linear_cost_decay=linear_cost_decay,
        )

        diag.n_solves += 1
        if sol.is_optimal:
            diag.n_optimal += 1
            diag.ex_ante_vols.append(sol.ex_ante_vol_ann)
            diag.max_factor_exps.append(sol.max_factor_exp)
        elif sol.is_inaccurate:
            diag.n_optimal_inaccurate += 1
            diag.ex_ante_vols.append(sol.ex_ante_vol_ann)
            diag.max_factor_exps.append(sol.max_factor_exp)
        else:
            diag.n_failed += 1
            if "infeasible" in sol.status.lower():
                diag.n_infeasible += 1
            diag.failure_records.append(
                {"sig_date": str(sig_dt), "status": sol.status, "error": sol.solve_error}
            )

        # Target weights & cost lookup from close t
        w_target_map = {int(pnos[j]): float(sol.w[j]) for j in range(n_tot) if abs(sol.w[j]) > 1e-12}
        cost_map = {int(pnos[j]): (float(c_lin[j]), float(k_imp[j])) for j in range(n_tot)}

        # Execute at open t+1 (EXACT Step 1 accounting + long/short attribution)
        mkt_today = mkt_by_date[exec_dt]
        pnl_co = 0.0
        long_pnl_co = 0.0
        short_pnl_co = 0.0
        for p, wo in w_old.items():
            info = mkt_today.get(p)
            r_co_i = info[0] if info is not None else 0.0
            c_val = wo * r_co_i
            pnl_co += c_val
            if wo > 0.0:
                long_pnl_co += c_val
            elif wo < 0.0:
                short_pnl_co += c_val

        denom_co = 1.0 + pnl_co
        if abs(denom_co) < 1e-12:
            denom_co = 1e-12

        all_names = set(w_old.keys()) | set(w_target_map.keys())
        w_post: dict[int, float] = {}
        tc_total = 0.0
        long_tc_cost = 0.0
        short_tc_cost = 0.0
        turnover = 0.0
        n_unfilled = 0

        for p in all_names:
            wo = w_old.get(p, 0.0)
            wt = w_target_map.get(p, 0.0)
            dw_plan = wt - wo

            info = mkt_today.get(p)
            if info is None:
                r_co_i, r_oc_i, has_open, is_delist = 0.0, 0.0, False, False
            else:
                r_co_i, r_oc_i, has_open, is_delist = info

            if is_delist:
                if abs(dw_plan) > 1e-12:
                    n_unfilled += 1
                continue

            w_open_i = wo * (1.0 + r_co_i) / denom_co
            if has_open:
                dw_exec = dw_plan
                wp = w_open_i + dw_exec
                if abs(dw_exec) > 1e-12:
                    abs_dw = abs(dw_exec)
                    turnover += abs_dw
                    c_i, k_i = cost_map.get(p, (float(cost_mult) * (spread_floor + commission), 0.0))
                    tc_i = c_i * abs_dw + k_i * (abs_dw ** 1.5)
                    tc_total += tc_i
                    if (wo + wt) >= 0.0:
                        long_tc_cost += tc_i
                    else:
                        short_tc_cost += tc_i
            else:
                if abs(dw_plan) > 1e-12:
                    n_unfilled += 1
                wp = w_open_i

            if abs(wp) > 1e-12:
                w_post[p] = wp

        borrow_total = 0.0
        pnl_oc = 0.0
        long_pnl_oc = 0.0
        short_pnl_oc = 0.0
        gross_lev = 0.0
        net_lev = 0.0
        n_long = 0
        n_short = 0
        for p, wp in w_post.items():
            info = mkt_today.get(p)
            r_oc_i = info[1] if info is not None else 0.0
            c_val = wp * r_oc_i
            pnl_oc += c_val
            if wp > 0.0:
                long_pnl_oc += c_val
                n_long += 1
            elif wp < 0.0:
                short_pnl_oc += c_val
                borrow_total += daily_borrow_rate * (-wp)
                n_short += 1
            gross_lev += abs(wp)
            net_lev += wp

        gross_ret = pnl_co + pnl_oc
        long_gross_ret = long_pnl_co + long_pnl_oc
        short_gross_ret = short_pnl_co + short_pnl_oc
        net_ret = gross_ret - tc_total - borrow_total

        records.append(
            {
                "dlycaldt": exec_dt,
                "gross_ret": float(gross_ret),
                "net_ret": float(net_ret),
                "long_gross_ret": float(long_gross_ret),
                "short_gross_ret": float(short_gross_ret),
                "pnl_co": float(pnl_co),
                "pnl_oc": float(pnl_oc),
                "tc_cost": float(tc_total),
                "long_tc_cost": float(long_tc_cost),
                "short_tc_cost": float(short_tc_cost),
                "borrow_cost": float(borrow_total),
                "turnover": float(turnover),
                "gross_leverage": float(gross_lev),
                "net_leverage": float(net_lev),
                "n_positions": len(w_post),
                "n_long": n_long,
                "n_short": n_short,
                "n_unfilled": n_unfilled,
            }
        )

        if record_weights:
            weight_history.append((exec_dt, dict(w_post)))

        denom_oc = 1.0 + pnl_oc - tc_total - borrow_total
        if abs(denom_oc) < 1e-12:
            denom_oc = 1e-12
        w_next: dict[int, float] = {}
        for p, wp in w_post.items():
            info = mkt_today.get(p)
            r_oc_i = info[1] if info is not None else 0.0
            wn = wp * (1.0 + r_oc_i) / denom_oc
            if abs(wn) > 1e-12:
                w_next[p] = wn
        w_old = w_next

    daily_df = pl.DataFrame(
        records,
        schema={
            "dlycaldt": pl.Date,
            "gross_ret": pl.Float64,
            "net_ret": pl.Float64,
            "long_gross_ret": pl.Float64,
            "short_gross_ret": pl.Float64,
            "pnl_co": pl.Float64,
            "pnl_oc": pl.Float64,
            "tc_cost": pl.Float64,
            "long_tc_cost": pl.Float64,
            "short_tc_cost": pl.Float64,
            "borrow_cost": pl.Float64,
            "turnover": pl.Float64,
            "gross_leverage": pl.Float64,
            "net_leverage": pl.Float64,
            "n_positions": pl.Int32,
            "n_long": pl.Int32,
            "n_short": pl.Int32,
            "n_unfilled": pl.Int32,
        },
    )
    summary = summarize_backtest(daily_df)
    summary["diagnostics"] = diag.to_dict()
    return daily_df, summary, {"diagnostics": diag.to_dict(), "weight_history": weight_history, "end_weights": w_old}
